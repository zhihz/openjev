import json
from types import SimpleNamespace
import torch
from fastapi.testclient import TestClient
from decisionmaking import server
from decisionmaking.data import file_hash


def test_instruction_evidence_requires_exact_protocol_precision_and_model(monkeypatch,tmp_path):
    runtime=SimpleNamespace(protocol_sha256='protocol', assets={'model_revision':'rev','model_repo':'test'},
                            model=torch.nn.Linear(1,1).half(),device=torch.device('cpu'),protocol={})
    monkeypatch.setattr(server,'runtime',runtime)
    monkeypatch.setattr(server,'ROOT',tmp_path)
    suite=tmp_path/'data/generalization-v1/suite.jsonl';suite.parent.mkdir(parents=True);suite.write_text('fixture')
    reports=tmp_path/'reports';reports.mkdir()
    evidence={'checkpoint_sha256_or_revision':'rev','suite_sha256':file_hash(suite),
              'backend':'instruction','dtype':'float32','protocol_sha256':'protocol',
              'correct':3,'n':4,'family_count':1,'groups':{},'note':'fixture','accepted':False,'screening_passed':False}
    path=reports/'generalization-fixture.json';path.write_text(json.dumps(evidence))
    client=TestClient(server.app)
    assert client.get('/status').json()['status']=='instruction_baseline'
    assert client.get('/report').json()['project_training'] is False
    assert 'n' not in client.get('/generalization').json()
    evidence['dtype']='float16';evidence['protocol_sha256']='other';path.write_text(json.dumps(evidence))
    assert 'n' not in client.get('/generalization').json()
    evidence['protocol_sha256']='protocol';path.write_text(json.dumps(evidence))
    assert client.get('/generalization').json()['correct']==3
    evidence['checkpoint_sha256_or_revision']='other';path.write_text(json.dumps(evidence))
    assert 'n' not in client.get('/generalization').json()
    assert client.get('/quality').json()['accepted'] is False


def test_mlx_report_does_not_assume_torch_parameter_api(monkeypatch):
    runtime=SimpleNamespace(protocol_sha256='protocol', protocol={}, device='mlx',
        runtime_dtype='int8-float16', evaluation_backend='instruction_mlx8', model=object(),
        assets={'model_revision':'rev','model_repo':'test','artifact_sha256':'quantized-weights'})
    monkeypatch.setattr(server,'runtime',runtime)
    response=TestClient(server.app).get('/report').json()
    assert response['dtype']=='int8-float16'
    assert response['artifact_sha256']=='quantized-weights'
    assert response['backend']=='instruction_mlx8'
