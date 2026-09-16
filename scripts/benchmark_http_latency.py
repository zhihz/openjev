"""Eight fixed, distinct HTTP requests; no answer cache or model warmup excluded."""
import json,time,urllib.request,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
rows=[json.loads(x) for x in (ROOT/'data/generalization-v1/suite.jsonl').read_text().splitlines()]
if Path(sys.argv[1]).exists():raise ValueError('Choose a new output path')
indices=[0,1,48,49,96,97,180,181]
results=[]
for i in indices:
 req=rows[i]['request'];start=time.perf_counter()
 with urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8766/decide',data=json.dumps(req).encode(),headers={'Content-Type':'application/json'}),timeout=180) as r:body=json.load(r)
 results.append({'id':rows[i]['id'],'request':req,'wall_ms':(time.perf_counter()-start)*1000,'response':body})
 print(i,round(results[-1]['wall_ms']),flush=True)
 Path(sys.argv[1]).write_text(json.dumps({'results':results},ensure_ascii=False,indent=2))
