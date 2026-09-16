"""Matched live-encoder frozen/LoRA short runs. Not a production training recipe."""
import argparse,copy,json,random,resource,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from transformers import AutoModel,AutoTokenizer
from decisionmaking.adaptation import AdaptableDecisionModel
from decisionmaking.adapters import adapter_state
from decisionmaking.data import load_records,file_hash,audit_splits
from decisionmaking.encoder import synchronize
from decisionmaking.model import DecisionHead,HeadConfig
ROOT=Path(__file__).resolve().parents[1]


def balanced_validation(rows,per_group):
    groups={}
    for r in rows:groups.setdefault((r.source,r.language),[]).append(r)
    return [r for key in sorted(groups) for r in sorted(groups[key],key=lambda r:r.id)[:per_group]]


@torch.no_grad()
def evaluate(model,rows,batch_size):
    model.eval();records=[]
    for offset in range(0,len(rows),batch_size):
        batch=rows[offset:offset+batch_size]
        logits,target=model(batch)
        for r,z,t in zip(batch,logits.cpu(),target.cpu()):
            z=z[:len(r.target)];t=t[:len(r.target)]
            records.append({'id':r.id,'source':r.source,'language':r.language,'nll':float(-(t*z.log_softmax(-1)).sum()),'correct':bool(z.argmax()==t.argmax())})
    groups={}
    for r in records:groups.setdefault(r['source']+'/'+r['language'],[]).append(r)
    metrics={k:{'n':len(rs),'nll':sum(r['nll'] for r in rs)/len(rs),'accuracy':sum(r['correct'] for r in rs)/len(rs)} for k,rs in groups.items()}
    return {'macro_source_language_nll':sum(v['nll'] for v in metrics.values())/len(metrics),'groups':metrics,'records':records}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['frozen','lora'],default='lora')
    p.add_argument('--device',default='mps')
    p.add_argument('--steps',type=int,default=8)
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--validation-per-group',type=int,default=4)
    p.add_argument('--data-dir',default='data/revision-v2')
    p.add_argument('--initial',default='checkpoints/revision-v2.pt')
    p.add_argument('--output',default='checkpoints/adaptation-probe.pt')
    p.add_argument('--lr',type=float,default=0.00002)
    p.add_argument('--head-lr',type=float,default=0.00003)
    p.add_argument('--rank',type=int,default=8)
    args=p.parse_args()
    if args.steps<1:raise ValueError('At least one training step required')
    torch.manual_seed(42);torch.set_num_threads(4);rng=random.Random(42)
    device=torch.device(args.device)
    assets=json.loads((ROOT/'data/assets.json').read_text())
    initial=torch.load(ROOT/args.initial,weights_only=True,map_location='cpu')
    if initial['metadata'].get('adapter'):raise ValueError('Start both controls from the same adapter-free checkpoint')
    if initial['metadata']['model_revision']!=assets['model_revision']:raise ValueError('Backbone revision mismatch')
    paths={s:ROOT/args.data_dir/f'{s}.jsonl' for s in ['train','validation','calibration','test']}
    audit=audit_splits(paths)
    rows=load_records(paths['train']);val=balanced_validation(load_records(paths['validation']),args.validation_per_group)
    buckets={}
    for r in rows:buckets.setdefault((r.source,r.language),[]).append(r)
    keys=sorted(buckets);schedule=[]
    # Source/language-balanced sampling; public NLI cannot be drowned by template count.
    for step in range(args.steps):
        batch=[]
        for j in range(args.batch_size):
            key=keys[(step*args.batch_size+j)%len(keys)]
            row=copy.deepcopy(rng.choice(buckets[key]));order=list(range(len(row.target)));rng.shuffle(order)
            row.question.options=[row.question.options[k] for k in order];row.target=[row.target[k] for k in order]
            batch.append(row)
        schedule.append(batch)
    start=time.perf_counter()
    tokenizer=AutoTokenizer.from_pretrained(assets['model_path'],local_files_only=True,padding_side='right')
    backbone=AutoModel.from_pretrained(assets['model_path'],local_files_only=True,dtype=torch.float32,attn_implementation='sdpa')
    head=DecisionHead(HeadConfig(**initial['metadata']['head_config']));head.load_state_dict(initial['state_dict'])
    adapter={'rank':args.rank,'alpha':2*args.rank,'targets':['q_proj','v_proj']} if args.mode=='lora' else None
    model=AdaptableDecisionModel(backbone,tokenizer,head,adapter).to(device)
    params=[p for p in model.parameters() if p.requires_grad]
    groups=[{'params':list(model.head.parameters()),'lr':args.head_lr}]
    if adapter:groups.append({'params':[p for p in model.backbone.parameters() if p.requires_grad],'lr':args.lr})
    optimizer=torch.optim.AdamW(groups,weight_decay=.01)
    report={'mode':args.mode,'device':str(device),'dtype':'float32','args':vars(args),'dataset_audit':audit,'initial_sha256':file_hash(ROOT/args.initial),'trainable_parameters':sum(p.numel() for p in params),'validation_note':'Small fixed development subset, not held-out acceptance','before':evaluate(model,val,args.batch_size)}
    print(json.dumps({'before_nll':report['before']['macro_source_language_nll'],'trainable':report['trainable_parameters']}),flush=True)
    history=[]
    for step,batch in enumerate(schedule):
        model.train();synchronize(device);begin=time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        logits,target=model(batch);loss=-(target*logits.log_softmax(-1)).sum(-1).mean()
        if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
        loss.backward()
        grad_norm=torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
        optimizer.step();synchronize(device)
        item={'step':step+1,'loss':float(loss.detach()),'grad_norm':float(grad_norm),'seconds':time.perf_counter()-begin,'record_ids':[r.id for r in batch]}
        if device.type=='mps':item.update(mps_allocated_bytes=torch.mps.current_allocated_memory(),mps_driver_bytes=torch.mps.driver_allocated_memory())
        history.append(item);print(json.dumps(item),flush=True)
    report.update(history=history,after=evaluate(model,val,args.batch_size),process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,total_seconds=time.perf_counter()-start)
    report['adapter_update_norm']=sum(float(v.norm()) for k,v in adapter_state(model.backbone).items() if k.endswith('lora_B'))
    meta={**initial['metadata'],'status':'adaptation_probe','adapter':adapter,'temperatures':{},'scope':f'{args.mode} adaptation feasibility run, {args.steps} steps; uncalibrated and not accepted','adaptation_report':report,'dataset_audit':audit}
    # Old test metrics do not describe these changed weights.
    for k in ['metrics_raw','metrics_calibrated','source_metrics','cosine_baseline_uncalibrated','cosine_baseline_calibrated','history']:
        meta.pop(k,None)
    meta.update(device=str(device), dtype='float32', trainable_parameters=report['trainable_parameters'],
                training_seconds=sum(s['seconds'] for s in history), history=history)
    payload={'state_dict':{k:v.detach().cpu().clone() for k,v in model.head.state_dict().items()},'metadata':meta}
    if adapter:payload['adapter_state']=adapter_state(model.backbone)
    out=ROOT/args.output;out.parent.mkdir(exist_ok=True,parents=True);torch.save(payload,out)
    report['checkpoint_sha256']=file_hash(out)
    (ROOT/f'reports/{out.stem}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({'checkpoint':str(out),'before_nll':report['before']['macro_source_language_nll'],'after_nll':report['after']['macro_source_language_nll'],'seconds':report['total_seconds'],'adapter_update_norm':report['adapter_update_norm']}),flush=True)


if __name__=='__main__':main()
