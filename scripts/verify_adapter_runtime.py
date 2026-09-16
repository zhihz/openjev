"""Check saved-adapter loading, live training/inference parity and structural invariants."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from decisionmaking.adaptation import AdaptableDecisionModel
from decisionmaking.data import load_records
from decisionmaking.runtime import DecisionRuntime
from decisionmaking.schema import DecisionRequest,Question,Option
ROOT=Path(__file__).resolve().parents[1]


def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',default='checkpoints/lora-80.pt');p.add_argument('--device',default='cpu');p.add_argument('--out',default='reports/adapter-runtime.json');args=p.parse_args()
 torch.set_num_threads(4)
 rt=DecisionRuntime(ROOT/args.checkpoint,ROOT/'data/assets.json',args.device,dtype=torch.float32)
 assert rt.metadata.get('adapter')
 assert not any(p.requires_grad for p in rt.encoder.model.parameters())
 model=AdaptableDecisionModel(rt.encoder.model,rt.encoder.tokenizer,rt.head).eval()
 rows=load_records(ROOT/'data/revision-v2/validation.jsonl')
 samples=[next(r for r in rows if r.language==lang and r.question.type==kind) for lang in ['en','zh'] for kind in ['choice','binary']]
 errors=[];permutations=[];extensions=[]
 with torch.no_grad():
  for r in samples:
   z,_=model([r]);probs=z[0,:len(r.target)].softmax(-1).cpu().tolist()
   req=DecisionRequest(state=r.state,questions=[r.question])
   pred=rt.decide(req)['results'][0]['probabilities']
   errors.append(max(abs(probs[i]-pred[o.id]) for i,o in enumerate(r.question.options)))
   shuffled=r.question.model_copy(deep=True);shuffled.options.reverse()
   pp=rt.decide(DecisionRequest(state=r.state,questions=[shuffled]))['results'][0]['probabilities']
   permutations.append(max(abs(pp[k]-v) for k,v in pred.items()))
   extra=Question(id='unrelated-check',type='choice',question='Which color is mentioned?',options=[Option(id='red',description='Red'),Option(id='blue',description='Blue')])
   extended=rt.decide(DecisionRequest(state=r.state,questions=[r.question,extra]))['results'][0]['probabilities']
   extensions.append(max(abs(extended[k]-v) for k,v in pred.items()))
 assert max(errors)<1e-4 and max(permutations)<1e-4 and max(extensions)<1e-4
 report={'checkpoint_sha256':rt.checkpoint_sha256,'device':args.device,'dtype':'float32','records':len(samples),'live_train_runtime_max_abs_probability_error':max(errors),'candidate_permutation_error':max(permutations),'question_extension_error':max(extensions),'all_encoder_weights_frozen_for_inference':True,'note':'Structure and loading checks, not semantic quality acceptance'}
 (ROOT/args.out).write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
