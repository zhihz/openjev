"""Evaluate the frozen generalization challenge; never fit or select weights here."""
import argparse,json,sys,time,resource,platform
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from decisionmaking.data import file_hash,load_records
from decisionmaking.runtime import DecisionRuntime
from decisionmaking.schema import DecisionRequest
ROOT=Path(__file__).resolve().parents[1]


def summarize(results):
    groups=defaultdict(list)
    for r in results:
        groups[r['task_family']+'/'+r['state_language']+'->'+r['query_language']].append(r)
    return {k:{'n':len(rs),'families':len({r['group_id'] for r in rs}),'accuracy':sum(r['correct'] for r in rs)/len(rs)} for k,rs in groups.items()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',default='checkpoints/revision-v2.pt')
    p.add_argument('--backend',choices=['shared','reranker','instruction'],default='shared')
    p.add_argument('--device',default='cpu')
    p.add_argument('--assets',default='data/instruction-assets.json')
    p.add_argument('--suite',default='data/generalization-v1/suite.jsonl')
    p.add_argument('--dtype',choices=['float32','float16','bfloat16'],default='float32')
    p.add_argument('--out',default='reports/generalization-before.json')
    p.add_argument('--require-screening',action='store_true')
    args=p.parse_args();torch.set_num_threads(4)
    started=time.perf_counter()
    max_driver_bytes=0
    if (ROOT/args.out).exists():raise ValueError('Report exists; choose a new output path')
    dtype=getattr(torch,args.dtype)
    path=ROOT/args.suite
    manifest=json.loads((path.parent/'manifest.json').read_text())
    if file_hash(path)!=manifest['suite_sha256']:raise ValueError('Suite changed after protocol freeze')
    cases=[json.loads(l) for l in path.read_text().splitlines()]
    if args.backend=='shared':
        rt=DecisionRuntime(ROOT/args.checkpoint,ROOT/'data/assets.json',args.device,dtype=dtype)
        checkpoint=rt.checkpoint_sha256
    elif args.backend=='reranker':
        from decisionmaking.reranker import RerankerBaseline
        rt=RerankerBaseline(ROOT/'data/reranker-assets.json',args.device,dtype=dtype)
        checkpoint=rt.assets['model_revision']
    else:
        from decisionmaking.instruction import InstructionBaseline
        rt=InstructionBaseline(ROOT/args.assets,args.device,dtype=dtype)
        checkpoint=rt.assets['model_revision']
    results=[]
    for i,c in enumerate(cases):
        result=rt.decide(DecisionRequest.model_validate(c['request']))
        if args.device=='mps':max_driver_bytes=max(max_driver_bytes,torch.mps.driver_allocated_memory())
        pred=result['results'][0]
        results.append({**c,'prediction':pred,'correct':pred['choice']==c['expected'],'elapsed_ms':result['elapsed_ms']})
        if (i+1)%20==0:print(f'{i+1}/{len(cases)}',flush=True)
    groups=summarize(results)
    screening=all(v['accuracy']>=manifest['minimum_screening_accuracy'] for v in groups.values())
    report={'backend':args.backend,'device':args.device,'dtype':args.dtype,'checkpoint_sha256_or_revision':checkpoint,'suite_sha256':manifest['suite_sha256'],'groups':groups,'n':len(results),'correct':sum(r['correct'] for r in results),'family_count':manifest['families'],'screening_passed':screening,'accepted':False,'note':manifest['limitations'],'results':results}
    report['resources']={'wall_seconds_including_load':time.perf_counter()-started,'inference_seconds':sum(r['elapsed_ms'] for r in results)/1000,'max_observed_mps_driver_bytes':max_driver_bytes,'process_max_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if platform.system()=='Darwin' else 1024),'note':'Driver allocation sampled after each request; not whole-system peak memory.'}
    if args.backend=='instruction':
        report.update(protocol=rt.protocol,protocol_sha256=rt.protocol_sha256,project_training=False,model_repo=rt.assets["model_repo"],
                      provenance='Development diagnostics only; public data may occur in backbone pretraining.')
    (ROOT/args.out).write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='results'},ensure_ascii=False,indent=2),flush=True)
    if args.require_screening and not screening:raise SystemExit(1)


if __name__=='__main__':main()
