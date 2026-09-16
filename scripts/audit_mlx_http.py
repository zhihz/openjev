"""Validate the quantized engine against fixed full-precision reports."""
import collections,hashlib,json,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for source,output in [('generalization-instruction-4b.json','generalization-instruction-mlx8.json'),('reading-instruction-4b.json','reading-instruction-mlx8.json')]:
 baseline=json.loads((ROOT/'reports'/source).read_text());out=ROOT/'reports'/output
 if out.exists():raise ValueError('Report exists')
 results=[];changes=[];max_delta=0;max_memory=0
 for i,row in enumerate(baseline['results']):
  request=urllib.request.Request('http://127.0.0.1:8766/decide',data=json.dumps(row['request']).encode(),headers={'Content-Type':'application/json'})
  with urllib.request.urlopen(request,timeout=180) as response:body=json.load(response)
  assert body['implementation']=='mlx-int8-v1'
  assert body['model_revision']==baseline['checkpoint_sha256_or_revision']
  assert body['protocol_sha256']==baseline['protocol_sha256']
  pred=body['results'][0];old=row['prediction']
  assert pred['input_tokens']==old['input_tokens']
  max_delta=max(max_delta,max(abs(pred['probabilities'][k]-old['probabilities'][k]) for k in old['probabilities']))
  if pred['choice']!=old['choice']:changes.append({'id':row['id'],'before_correct':row['correct'],'after_correct':pred['choice']==row['expected']})
  results.append({**row,'prediction':pred,'correct':pred['choice']==row['expected'],'elapsed_ms':body['elapsed_ms']})
  max_memory=max(max_memory,body['peak_memory_bytes'])
  if (i+1)%40==0:print(source,i+1,flush=True)
 groups=collections.defaultdict(list)
 for row in results:groups[row['task_family']+'/'+row['state_language']+'->'+row['query_language']].append(row)
 groups={k:{'n':len(v),'families':len({r['group_id'] for r in v}),'accuracy':sum(r['correct'] for r in v)/len(v)} for k,v in groups.items()}
 report={k:v for k,v in baseline.items() if k not in ['results','groups','resources']}
 report.update(backend='instruction_mlx8',device='mlx',dtype='int8-float16',artifact_sha256=body['artifact_sha256'],results=results,groups=groups,correct=sum(r['correct'] for r in results),screening_passed=all(v['accuracy']>=.85 for v in groups.values()),comparison={'source':source,'source_sha256':hashlib.sha256((ROOT/'reports'/source).read_bytes()).hexdigest(),'max_probability_delta':max_delta,'top1_changes':changes,'peak_mlx_memory_bytes':max_memory})
 out.write_text(json.dumps(report,ensure_ascii=False,indent=2));print(output,report['correct'],len(results),'changes',len(changes),'memory',max_memory,flush=True)
