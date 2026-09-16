"""Live structural checks with actual frozen weights, not language acceptance."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from decisionmaking.instruction import InstructionBaseline
from decisionmaking.schema import DecisionRequest

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--assets',default='data/instruction-assets.json');p.add_argument('--dtype',default='float32',choices=['float32','float16','bfloat16']);p.add_argument('--device',default='mps');p.add_argument('--out',default='reports/instruction-runtime.json');args=p.parse_args()
if (ROOT/args.out).exists():raise ValueError('Choose a new report path')
torch.set_num_threads(4)
rt=InstructionBaseline(ROOT/args.assets,args.device,dtype=getattr(torch,args.dtype))
cases=[json.loads(l) for l in (ROOT/'data/generalization-v1/suite.jsonl').read_text().splitlines()]
results=[]
for lang in ['en','zh']:
    case=next(c for c in cases if c['state_language']==lang and c['query_language']==lang)
    req=DecisionRequest.model_validate(case['request'])
    a=rt.decide(req)['results'][0]
    modified=req.model_copy(deep=True);modified.questions[0].options.reverse()
    b=rt.decide(modified)['results'][0]
    permutation=max(abs(a['probabilities'][k]-b['probabilities'][k]) for k in a['probabilities'])
    modified.questions.append(modified.questions[0].model_copy(update={'id':'unrelated-check'}))
    c=rt.decide(modified)['results'][0]
    extension=max(abs(a['probabilities'][k]-c['probabilities'][k]) for k in a['probabilities'])
    renamed=req.model_copy(deep=True);mapping={}
    for i,o in enumerate(renamed.questions[0].options):mapping[o.id]=f'new-{i}';o.id=f'new-{i}'
    if renamed.questions[0].positive_id:renamed.questions[0].positive_id=mapping[renamed.questions[0].positive_id]
    d=rt.decide(renamed)['results'][0]
    identity=max(abs(a['probabilities'][k]-d['probabilities'][v]) for k,v in mapping.items())
    assert max(permutation,extension,identity)<1e-5
    results.append({'language':lang,'permutation_max_abs':permutation,'question_extension_max_abs':extension,'id_rename_max_abs':identity})
assert all(not p.requires_grad for p in rt.model.parameters())
report={'model_revision':rt.assets['model_revision'],'protocol_sha256':rt.protocol_sha256,'device':args.device,'dtype':args.dtype,'passed':True,'all_weights_frozen':True,'results':results,'note':'Structural verification only; no language quality claim.'}
(ROOT/args.out).write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,indent=2))
