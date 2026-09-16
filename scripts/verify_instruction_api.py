"""Real HTTP verification, reusing a loaded local instruction server."""
import argparse
import copy
import json
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--url',default='http://127.0.0.1:8766');p.add_argument('--out',required=True)
    args=p.parse_args();out=ROOT/args.out
    if out.exists():raise ValueError('Choose a new report path')
    def call(path, body=None):
        req=urllib.request.Request(args.url+path,data=json.dumps(body).encode() if body is not None else None,
            headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=180) as response:return json.load(response)
    metadata=call('/report')
    assert metadata['status']=='instruction_baseline' and metadata['project_training'] is False
    cases=[json.loads(l) for l in (ROOT/'data/generalization-v1/suite.jsonl').read_text().splitlines()]
    structural=[]
    for lang in ['en','zh']:
        case=next(c for c in cases if c['state_language']==lang and c['query_language']==lang)
        request=copy.deepcopy(case['request']);a=call('/decide',request)['results'][0]
        request['questions'][0]['options'].reverse();b=call('/decide',request)['results'][0]
        extra=copy.deepcopy(cases[-1]['request']['questions'][0]);extra['id']='additional-question'
        request['questions'].append(extra);c=call('/decide',request)['results'][0]
        errors=[max(abs(a['probabilities'][k]-other['probabilities'][k]) for k in a['probabilities']) for other in [b,c]]
        assert max(errors)<1e-5
        structural.append({'language':lang,'permutation_max_abs':errors[0],'extension_max_abs':errors[1]})
    rows=[json.loads(l) for l in (ROOT/'data/semantic-v1/validation.jsonl').read_text().splitlines()]
    selected=[r for lang in ['en','zh'] for r in sorted([r for r in rows if r['source']=='XNLI dynamic/support' and r['language']==lang],key=lambda r:r['id'])[:6]]
    pairs=[]
    for row in selected:
        question=copy.deepcopy(row['question']);a=call('/decide',{'state':row['state'],'questions':[question]})['results'][0]
        question['question']='哪个说法与资料矛盾？' if row['id'].rsplit(':',1)[-1]=='zh' else 'Which claim contradicts the text?'
        b=call('/decide',{'state':row['state'],'questions':[question]})['results'][0]
        pairs.append({'id':row['id'],'state':row['state'],'original_question':row['question'],'changed_question':question,
            'support':a,'contradiction':b,'both_correct':a['choice']=='claim0' and b['choice']=='claim2','top1_changed':a['choice']!=b['choice']})
    report={'metadata':metadata,'structural':structural,'passed_structural':True,'n_pairs':len(pairs),
            'both_correct':sum(r['both_correct'] for r in pairs),'top1_changed':sum(r['top1_changed'] for r in pairs),
            'pairs':pairs,'note':'Known development diagnostics via real HTTP; not sealed acceptance. No training.'}
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ['metadata','pairs']},indent=2))


if __name__=='__main__':main()
