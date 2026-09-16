import json
from pathlib import Path
import pytest
from decisionmaking.data import file_hash,load_records

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('dataset',['revision-v2','semantic-v1'])
def test_frozen_generalization_families_not_in_training(dataset):
    path=ROOT/'data/generalization-v1/suite.jsonl'
    if not path.exists():pytest.skip('Generate optional generalization suite first')
    manifest=json.loads((path.parent/'manifest.json').read_text())
    assert file_hash(path)==manifest['suite_sha256']
    cases=[json.loads(l) for l in path.read_text().splitlines()]
    train_path=ROOT/f'data/{dataset}/train.jsonl'
    if not train_path.exists():pytest.skip('Generate optional curriculum first')
    train=load_records(train_path)
    states={r.state.strip().casefold() for r in train}
    assert all(c['request']['state'].strip().casefold() not in states for c in cases)
    train_labels={o.id for r in train for o in r.question.options}
    assert not train_labels.intersection(manifest['excluded_training_labels'])
    families={}
    for c in cases:families.setdefault(c['group_id'],set()).add((c['state_language'],c['query_language']))
    assert all(v=={('en','en'),('en','zh'),('zh','en'),('zh','zh')} for v in families.values())


def test_semantic_curriculum_keeps_family_and_none_supported_contract():
    from decisionmaking.data import audit_splits
    paths={s:ROOT/f'data/semantic-v1/{s}.jsonl' for s in ['train','validation','calibration','test']}
    if not all(p.exists() for p in paths.values()):pytest.skip('Generate curriculum first')
    audit_splits(paths)
    rows=load_records(paths['train'])
    unseen=[r for r in rows if r.source=='XNLI dynamic/none_supported']
    assert len(unseen)>100
    assert all(r.question.options[-1].id=='none' and r.target==[0,0,1] for r in unseen)
    binary=[r for r in rows if r.source=='XNLI dynamic/support_binary']
    assert {tuple(r.target) for r in binary}=={(1,0),(0,1)}
    dynamic=[r for r in rows if r.source.startswith('XNLI dynamic/')]
    assert {tuple(r.id.rsplit(':',2)[-2:]) for r in dynamic}=={('en','en'),('zh','zh'),('en','zh'),('zh','en')}
