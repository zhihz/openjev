"""Deterministic test-only Belebele slice, with four aligned language views.

Never use this dataset for training, calibration, prompt tuning or early stopping.
"""
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from decisionmaking.data import file_hash
from decisionmaking.schema import DecisionRequest

ROOT=Path(__file__).resolve().parents[1]
SEED='open-decision-reading-v1-2026-09-16'


def main():
    assets=json.loads((ROOT/'data/belebele-assets.json').read_text())
    datasets={}
    for lang,code in [('en','eng_Latn'),('zh','zho_Hans')]:
        entry=assets['files'][f'data/{code}.jsonl'];path=ROOT/entry['path']
        if file_hash(path)!=entry['sha256']:raise ValueError('Source changed')
        rows=[json.loads(l) for l in path.read_text().splitlines()]
        datasets[lang]={(r['link'],r['question_number']):r for r in rows}
        if len(datasets[lang])!=len(rows):raise ValueError('Duplicate source keys')
    if set(datasets['en'])!=set(datasets['zh']):raise ValueError('Unaligned language sources')
    for key in datasets['en']:
        if datasets['en'][key]['correct_answer_num']!=datasets['zh'][key]['correct_answer_num']:
            raise ValueError('Parallel answers disagree')
    # Select passages before inspecting model predictions, one question per passage.
    links=sorted({k[0] for k in datasets['en']},key=lambda k:hashlib.sha256((SEED+k).encode()).hexdigest())[:32]
    keys=[min((k for k in datasets['en'] if k[0]==link),key=lambda k:k[1]) for link in links]
    train_states=set()
    for directory in ['processed','revision','revision-v2','semantic-v1']:
        path=ROOT/f'data/{directory}/train.jsonl'
        if path.exists():
            train_states.update(json.loads(l)['state'].strip().casefold() for l in path.read_text().splitlines())
    cases=[]
    for key in keys:
        group=hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
        for state_lang in ['en','zh']:
            for query_lang in ['en','zh']:
                state=datasets[state_lang][key]['flores_passage'];q=datasets[query_lang][key]
                if state.strip().casefold() in train_states:raise ValueError('Exact training overlap')
                request=DecisionRequest.model_validate({'state':state,'questions':[{
                    'id':'reading','type':'choice','question':q['question'],
                    'options':[{'id':str(i),'description':q[f'mc_answer{i}']} for i in range(1,5)]}]})
                cases.append({'id':f'{group}:{state_lang}:{query_lang}','group_id':group,
                    'task_family':'reading_comprehension','state_language':state_lang,'query_language':query_lang,
                    'request':request.model_dump(exclude_none=True),'expected':str(q['correct_answer_num']),
                    'source_link':key[0],'source_question_number':key[1]})
    folder=ROOT/'data/reading-v1';folder.mkdir(exist_ok=True)
    path=folder/'suite.jsonl';content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in cases)
    if path.exists() and path.read_text()!=content:raise ValueError('Frozen suite changed; use a new version')
    path.write_text(content)
    manifest={'suite_sha256':file_hash(path),'n':len(cases),'families':len(keys),
        'seed':SEED,'selection':'32 passages sorted by SHA256(seed+source link), smallest question number per passage',
        'source':assets,'license':'CC-BY-SA-4.0','modification':'Subset selection, schema conversion, cross-language passage/question recombination',
        'minimum_screening_accuracy':.85,'usage':'test_only_no_training_validation_calibration_or_prompt_selection',
        'limitations':'Public Belebele test subset; possible base-model pretraining exposure. 32 passage families, four correlated language views. Not a full benchmark result or sealed independent acceptance.'}
    (folder/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in manifest.items() if k!='source'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
