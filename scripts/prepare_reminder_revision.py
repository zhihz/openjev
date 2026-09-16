"""Agent-reviewed public reminder requests. No user regression labels used as training.

These IDs were read in both languages, excluding incomplete queries, mistranslations,
explicit calendar creation, and ambiguous cancellation. Reannotation is not original
MASSIVE ground truth nor a human independent review.
"""
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from decisionmaking.data import load_records,audit_splits
from decisionmaking.schema import Record,Question,Option
ROOT=Path(__file__).resolve().parents[1]
SPLITS=['train','validation','calibration','test']
# Exact reviewed IDs; never derive new labels from keyword rules at inference.
IDS=[3601,5945,6756,6757,6758,6763,6766,6767,6768,6803,6804,6810,6812,6813,6814,6822,6825,6832,6833,6844,6900,6907,6922,6938,6940,6941,6949,6951,6960,6961,6975,6987,6988,6989,7032,7060,7081,7082,7084,7085,7094,7095,7102,7126,7127,7150,7160,7162,7172,7180,7191,7192,7195,7197,7207,7210,7212,7228,7259,7261,7274,7286,7299,7366,7417,7454,7456,7462]
rows={s:load_records(ROOT/f'data/revision/{s}.jsonl') for s in SPLITS}
raw={lang:{int(r['id']):r for r in map(json.loads,(ROOT/f'data/raw/{locale}.jsonl').read_text().splitlines())} for lang,locale in [('en','en-US'),('zh','zh-CN')]}
base={lang:next(r.question for r in rows['train'] if r.language==lang and r.source.startswith('Amazon')) for lang in ['en','zh']}
review=[]
for i in IDS:
    bucket=int(hashlib.sha256(f'reviewed-reminder:{i}'.encode()).hexdigest()[:8],16)%10
    split='train' if bucket<6 else 'validation' if bucket==6 else 'calibration' if bucket==7 else 'test'
    review.append({'massive_id':i,'split':split,'original_label':'calendar_set','reviewed_label':'alarm_set','basis':'Explicit reminder request; no explicit calendar creation request','reviewer':'AI assistant, not independent human annotation'})
    for lang in ['en','zh']:
        original=raw[lang][i]
        assert original['intent']=='calendar_set' and original['partition']=='train'
        q=base[lang].model_copy(deep=True)
        binary=Question(id='reminder',type='binary',question='用户是否想要：设置闹钟或定时提醒？' if lang=='zh' else 'Does the user want to: Set an alarm or timed reminder?',positive_id='yes',options=[Option(id='yes',description='是，用户提出了该请求。' if lang=='zh' else 'Yes, the user requests this.'),Option(id='no',description='否，用户没有提出该请求。' if lang=='zh' else 'No, the user does not request this.')])
        for question,answer in [(q,'alarm_set'),(binary,'yes')]:
            rows[split].append(Record(id=f'reviewed:{i}:{lang}:{question.type}',group_id=f'reviewed:{i}',language=lang,source='MASSIVE reminders reannotated by assistant',state=original['utt'],question=question,target=[float(o.id==answer) for o in question.options]))
# Exact duplicates across any splits are removed from all, including original anchors.
seen={}
for s,rs in rows.items():
    for r in rs:seen.setdefault(r.state.strip().casefold(),set()).add(s)
bad={t for t,ss in seen.items() if len(ss)>1}
regressions={json.loads(l)['request']['state'].strip().casefold() for l in (ROOT/'data/behavior-suite.jsonl').read_text().splitlines()}
out=ROOT/'data/revision-v2';out.mkdir(exist_ok=True)
for s in SPLITS:
    rows[s]=[r for r in rows[s] if r.state.strip().casefold() not in bad|regressions]
    (out/f'{s}.jsonl').write_text('\n'.join(r.model_dump_json() for r in rows[s])+'\n')
manifest={'audit':audit_splits({s:out/f'{s}.jsonl' for s in SPLITS}),'review':review,'removed_duplicate_states':len(bad),'note':'Small assistant-reannotated sample; independent human validation pending; not original MASSIVE labels'}
(out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print(json.dumps(manifest['audit'],indent=2))
