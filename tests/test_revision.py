"""Quality safeguards independent of learned weights; model errors remain in audit reports."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import pytest
from fastapi.testclient import TestClient
from decisionmaking import server
from decisionmaking.data import audit_splits, load_records
from scripts.train import report_metrics

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('dataset', ['revision', 'revision-v2'])
def test_revision_excludes_regressions_and_cross_split_families(dataset):
    paths = {s: ROOT / f'data/{dataset}/{s}.jsonl' for s in ['train','validation','calibration','test']}
    if not all(p.exists() for p in paths.values()):
        pytest.skip('Generate the optional revision dataset first')
    audit_splits(paths)
    regressions = {json.loads(l)['request']['state'].strip().casefold()
                   for l in (ROOT/'data/behavior-suite.jsonl').read_text().splitlines()}
    for path in paths.values():
        assert not regressions.intersection(r.state.strip().casefold() for r in load_records(path))


def test_multiple_requests_are_not_forced_to_one_positive():
    if not (ROOT/'data/revision/train.jsonl').exists():
        pytest.skip('Generate the optional revision dataset first')
    rows = load_records(ROOT/'data/revision/train.jsonl')
    groups = {}
    for r in rows:
        if r.source == 'authored_request_contrasts_v1' and r.question.type == 'binary':
            groups.setdefault((r.group_id, r.language), []).append(r)
    multiple = [rs for rs in groups.values() if len(rs)==2 and all(r.target==[1,0] for r in rs)]
    assert len(multiple) >= 100
    # The known source-label absence mistake must not survive as original binary labels.
    assert all(r.question.type != 'binary' for r in rows if r.source != 'authored_request_contrasts_v1')


def test_mixed_schemas_do_not_report_pooled_index_f1():
    if not (ROOT/'data/revision/test.jsonl').exists():
        pytest.skip('Generate the optional revision dataset first')
    rows=load_records(ROOT/'data/revision/test.jsonl')
    chosen=[]
    for source in ['authored_request_contrasts_v1', 'XNLI public translated NLI']:
        chosen.append(next(r for r in rows if r.source==source and r.language=='zh' and r.question.type=='choice'))
    logits=[torch.tensor(r.target)*5 for r in chosen]
    result=report_metrics(chosen,logits,{})['zh/choice']
    assert result['accuracy']==1
    assert result['macro_f1'] is None


def test_quality_evidence_cannot_follow_a_different_checkpoint(monkeypatch):
    monkeypatch.setattr(server,'runtime',SimpleNamespace(checkpoint_sha256='not-an-evaluated-checkpoint'))
    for route in ['/quality','/generalization']:
        q=TestClient(server.app).get(route).json()
        assert q['accepted'] is False
        assert 'correct' not in q
