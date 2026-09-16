import json
import pytest
import torch
from pydantic import ValidationError

from decisionmaking.schema import Question, Option, DecisionRequest, Record, candidate_text
from decisionmaking.metrics import classification_metrics
from decisionmaking.data import audit_splits
from decisionmaking.training import fit_temperatures


def question():
    return Question(id="q", type="choice", question="要退款吗？", options=[Option(id="a", description="退款"), Option(id="b", description="物流")])


def test_ids_not_in_candidate_text():
    q = question()
    original = candidate_text(q, q.options[0])
    q.id, q.options[0].id = "new", "new-option"
    assert candidate_text(q, q.options[0]) == original


def test_duplicate_and_binary_validation():
    q = question()
    with pytest.raises(ValidationError):
        DecisionRequest(state="abc", questions=[q, q])
    payload = q.model_dump()
    payload["type"] = "binary"
    with pytest.raises(ValidationError):
        Question(**payload)
    payload["positive_id"] = "a"
    assert Question(**payload).positive_id == "a"
    payload["options"][1]["id"] = "a"
    with pytest.raises(ValidationError):
        Question(**payload)


def test_score_and_blank_validation():
    with pytest.raises(ValidationError):
        DecisionRequest(state="  ", questions=[question()])
    with pytest.raises(ValidationError):
        Question(id="s", type="score", question="等级", options=[Option(id="a", description="低", value=float("nan")), Option(id="b", description="高", value=2)])


def test_known_metrics():
    metrics = classification_metrics([[1, 0], [0, 1]], [0, 1])
    assert metrics["accuracy"] == metrics["macro_f1"] == 1
    assert metrics["brier"] == metrics["nll"] == metrics["ece"] == 0
    m = classification_metrics([[.5, .5], [.5, .5]], [0, 1])
    assert m["brier"] == .5
    assert m["ece"] == 0


def test_group_and_text_leakage_rejected(tmp_path):
    record = Record(id="r", group_id="g", language="zh", source="test", state="退款", question=question(), target=[1, 0])
    a, b = tmp_path/"a.jsonl", tmp_path/"b.jsonl"
    a.write_text(record.model_dump_json()+"\n")
    record.id = "r2"
    record.state = "refund"  # Translation must remain in the same split.
    b.write_text(record.model_dump_json()+"\n")
    with pytest.raises(ValueError, match="leakage"):
        audit_splits({"train": a, "test": b})
    record.group_id = "g2"
    record.state = "退款"
    b.write_text(record.model_dump_json()+"\n")
    with pytest.raises(ValueError, match="leakage"):
        audit_splits({"train": a, "test": b})


def test_calibration_improves_overconfident_errors():
    rows = [Record(id=str(i), group_id=str(i), language="zh", source="t", state="t", question=question(), target=t) for i, t in enumerate([[1, 0], [0, 1]])]
    t = fit_temperatures(rows, [torch.tensor([10., 0.]), torch.tensor([10., 0.])])
    assert t["choice"] > 1
