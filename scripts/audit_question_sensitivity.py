"""Development counterfactual: same text/claims, support vs contradiction question.

Expected answers differ by original NLI annotation; changing top1 alone is not success.
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from decisionmaking.data import load_records,file_hash
from decisionmaking.runtime import DecisionRuntime
from decisionmaking.schema import DecisionRequest
ROOT=Path(__file__).resolve().parents[1]


def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',default='checkpoints/semantic-lora-56.pt');p.add_argument('--backend',choices=['shared','reranker','instruction'],default='shared');p.add_argument('--device',default='cpu');p.add_argument('--assets',default='data/instruction-assets.json');p.add_argument('--dtype',choices=['float32','float16','bfloat16'],default='float32');p.add_argument('--out',default='reports/question-sensitivity.json');args=p.parse_args();torch.set_num_threads(4)
 if (ROOT/args.out).exists():raise ValueError('Report exists; choose a new output path')
 path=ROOT/'data/semantic-v1/validation.jsonl';rows=load_records(path)
 selected=[r for lang in ['en','zh'] for r in sorted([x for x in rows if x.source=='XNLI dynamic/support' and x.language==lang],key=lambda x:x.id)[:6]]
 if args.backend=='shared':rt=DecisionRuntime(ROOT/args.checkpoint,ROOT/'data/assets.json',args.device,dtype=getattr(torch,args.dtype));revision=rt.checkpoint_sha256
 elif args.backend=='reranker':
  from decisionmaking.reranker import RerankerBaseline
  rt=RerankerBaseline(ROOT/'data/reranker-assets.json',args.device,dtype=getattr(torch,args.dtype));revision=rt.assets['model_revision']
 else:
  from decisionmaking.instruction import InstructionBaseline
  rt=InstructionBaseline(ROOT/args.assets,args.device,dtype=getattr(torch,args.dtype));revision=rt.assets['model_revision']
 results=[]
 for r in selected:
  q=r.question.model_copy(deep=True);qlang=r.id.rsplit(':',1)[-1]
  a=rt.decide(DecisionRequest(state=r.state,questions=[q]))['results'][0]
  q.question='哪个说法与资料矛盾？' if qlang=='zh' else 'Which claim contradicts the text?'
  b=rt.decide(DecisionRequest(state=r.state,questions=[q]))['results'][0]
  results.append({'id':r.id,'state_language':r.language,'query_language':qlang,'state':r.state,'options':[o.model_dump() for o in q.options],'support':a,'contradiction':b,'top1_changed':a['choice']!=b['choice'],'both_correct':a['choice']=='claim0' and b['choice']=='claim2','max_probability_change':max(abs(a['probabilities'][k]-b['probabilities'][k]) for k in a['probabilities'])})
 report={'checkpoint_sha256_or_revision':revision,'backend':args.backend,'device':args.device,'dtype':args.dtype,'validation_sha256':file_hash(path),'n_pairs':len(results),'top1_changed':sum(r['top1_changed'] for r in results),'both_correct':sum(r['both_correct'] for r in results),'results':results,'note':'Development-only matched question perturbation, not independent acceptance. Switching an answer is insufficient; both must match original NLI labels.'}
 if args.backend=='instruction':report.update(protocol=rt.protocol,protocol_sha256=rt.protocol_sha256,project_training=False)
 (ROOT/args.out).write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='results'},indent=2),flush=True)


if __name__=='__main__':main()
