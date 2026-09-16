from fastapi.testclient import TestClient
from decisionmaking import server


def test_untrained_server_never_returns_random_predictions(monkeypatch):
    monkeypatch.setattr(server, "runtime", None)
    client = TestClient(server.app)
    assert client.get("/status").json()["ready"] is False
    body = {"state": "hello", "questions": [{"id": "q", "type": "choice", "question": "Intent?", "options": [{"id": "a", "description": "greet"}, {"id": "b", "description": "bye"}]}]}
    assert client.post("/decide", json=body).status_code == 503
    body["state"] = " "
    assert client.post("/decide", json=body).status_code == 422
    assert client.get("/").status_code == 200
