from fastapi.testclient import TestClient
from decisionmaking.legacy_server import app


def test_retired_endpoint_never_silently_scores_with_old_weights():
    client=TestClient(app)
    assert client.get('/',follow_redirects=False).headers['location']=='http://127.0.0.1:8766/'
    assert client.get('/status').json()['ready'] is False
    assert client.post('/decide',json={}).status_code==410
