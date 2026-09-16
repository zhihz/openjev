"""Dynamic semantic candidates from official bilingual NLI premise families.

Four query types share a premise, and all their language views stay in one split.
No arbitrary intent-label absence is used as a negative fact.
"""
import argparse,hashlib,json,sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from decisionmaking.data import load_records,audit_splits,file_hash
from decisionmaking.schema import Record,Question,Option,candidate_text
ROOT=Path(__file__).resolve().parents[1]
SPLITS=['train','validation','calibration','test']


def main():
    p=argparse.ArgumentParser();p.add_argument('--train-families',type=int,default=1000);p.add_argument('--eval-families',type=int,default=120);args=p.parse_args()
    assets=json.loads((ROOT/'data/assets.json').read_text())
    tok=AutoTokenizer.from_pretrained(assets['model_path'],local_files_only=True)
    rows={s:[r for r in load_records(ROOT/f'data/revision-v2/{s}.jsonl') if not r.source.startswith('XNLI')] for s in SPLITS}
    reserved=set()
    for path in [ROOT/'data/behavior-suite.jsonl',ROOT/'data/generalization-v1/suite.jsonl']:
        reserved.update(json.loads(l)['request']['state'].strip().casefold() for l in path.read_text().splitlines())
    stats={};directions=Counter()
    for source_split in ['train','validation','test']:
        table=pq.read_table(ROOT/f'data/raw/xnli/en/{source_split}-00000-of-00001.parquet')
        zh=pq.read_table(ROOT/f'data/raw/xnli/zh/{source_split}-00000-of-00001.parquet')
        assert len(table)==len(zh)
        premises=table['premise'].to_pylist();labels=table['label'].to_pylist()
        groups={}
        for i,(premise,label) in enumerate(zip(premises,labels)):
            groups.setdefault(premise,{}).setdefault(label,i)
        complete=[(premise,indices) for premise,indices in groups.items() if set(indices)=={0,1,2}]
        complete.sort(key=lambda x:hashlib.sha256(x[0].encode()).hexdigest())
        counts=Counter();considered=0
        for premise,indices in complete:
            digest=hashlib.sha256(premise.encode()).hexdigest()
            split=('validation' if int(digest[:8],16)%2==0 else 'calibration') if source_split=='validation' else source_split
            limit=args.train_families if split=='train' else args.eval_families
            if counts[split]>=limit:continue
            considered+=1
            ix=[indices[k] for k in [0,1,2]]
            samples={'en':table.take(pa.array(ix)).to_pylist(),'zh':zh.take(pa.array(ix)).to_pylist()}
            if any([r['label'] for r in ss]!=[0,1,2] for ss in samples.values()):raise ValueError('NLI translation alignment mismatch')
            if len({r['premise'] for r in samples['zh']})!=1:continue
            states={lang:ss[0]['premise'] for lang,ss in samples.items()}
            if any(s.strip().casefold() in reserved or len(tok.encode(s))>512 for s in states.values()):continue
            group=f'dynamic-nli:{digest[:24]}'
            prepared=[]
            for pattern in ['support','contradict','none_supported','support_binary']:
                for lang in ['en','zh']:
                    # Both directions occur in each split; paired families remain indivisible.
                    cross=(int(digest[8:16],16)+['support','contradict','none_supported','support_binary'].index(pattern))%2==0
                    qlang=('zh' if lang=='en' else 'en') if cross else lang
                    hypotheses=[r['hypothesis'] for r in samples[qlang]]
                    if pattern=='support_binary':
                        label=int(digest[16:24],16)%3
                        query=(f'资料是否足以支持这个说法：{hypotheses[label]}' if qlang=='zh' else f'Does the text provide sufficient support for this claim: {hypotheses[label]}')
                        descriptions=['资料足以支持该说法。','资料不支持该说法，或信息不足。'] if qlang=='zh' else ['The text supports the claim.','The text contradicts the claim or provides insufficient support.']
                        question=Question(id=pattern,type='binary',positive_id='yes',question=query,options=[Option(id=k,description=d) for k,d in zip(['yes','no'],descriptions)])
                        answer='yes' if label==0 else 'no'
                    else:
                        allowed=[1,2] if pattern=='none_supported' else [0,1,2]
                        opts=[Option(id=f'claim{k}',description=hypotheses[k]) for k in allowed]
                        if pattern=='none_supported':opts.append(Option(id='none',description='以上说法均不能由资料支持。' if qlang=='zh' else 'None of these claims is supported by the text.'))
                        query=('哪个说法与资料矛盾？' if qlang=='zh' else 'Which claim contradicts the text?') if pattern=='contradict' else ('哪个候选能够由资料支持？' if qlang=='zh' else 'Which option is supported by the text?')
                        question=Question(id=pattern,type='choice',question=query,options=opts)
                        answer='none' if pattern=='none_supported' else 'claim2' if pattern=='contradict' else 'claim0'
                    if any(len(tok.encode(candidate_text(question,o)))>96 for o in question.options):continue
                    record=Record(id=f'{group}:{pattern}:{lang}:{qlang}',group_id=group,language=lang,source=f'XNLI dynamic/{pattern}',state=states[lang],question=question,target=[float(o.id==answer) for o in question.options])
                    prepared.append(record)
                    directions[f'{split}:{lang}->{qlang}']+=1
            if len(prepared)!=8:continue
            rows[split].extend(prepared);counts[split]+=1
            if source_split!='validation' and counts[split]>=limit:break
            if source_split=='validation' and counts['validation']>=args.eval_families and counts['calibration']>=args.eval_families:break
        stats[source_split]={'available_complete_premise_families':len(complete),'selected':dict(counts),'considered':considered}
        del table,zh,premises,labels,groups,complete
    texts={}
    for s,rs in rows.items():
        for r in rs:texts.setdefault(r.state.strip().casefold(),set()).add(s)
    duplicate={t for t,ss in texts.items() if len(ss)>1}
    out=ROOT/'data/semantic-v1';out.mkdir(exist_ok=True)
    for s in SPLITS:
        rows[s]=[r for r in rows[s] if r.state.strip().casefold() not in duplicate|reserved]
        (out/f'{s}.jsonl').write_text('\n'.join(r.model_dump_json() for r in rows[s])+'\n')
    audit=audit_splits({s:out/f'{s}.jsonl' for s in SPLITS})
    manifest={'audit':audit,'selection':stats,'language_directions':{s:dict(Counter(':'.join(r.id.rsplit(':',2)[-2:]) for r in rs if r.source.startswith('XNLI dynamic/'))) for s,rs in rows.items()},'sources':{s:dict(Counter(r.source for r in rs)) for s,rs in rows.items()},'removed_cross_split_states':len(duplicate),'reserved_generalization_sha256':file_hash(ROOT/'data/generalization-v1/suite.jsonl'),'limitations':'Derived from original NLI labels, including their annotation/translation noise. None-supported means not entailed, not necessarily false. XNLI redistribution terms remain unverified. No independent human label review.'}
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print(json.dumps(manifest,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
