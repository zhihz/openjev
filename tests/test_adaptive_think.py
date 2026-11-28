"""Pure-local unit tests for eval/adaptive_think.py (no torch required)."""
import math
from types import SimpleNamespace

from eval.adaptive_think import (
    AdaptiveThinkRunner,
    compute_uncertainty_score,
    should_escalate,
)
from eval.runners import BaseRunner, LABELS, MAX_INPUT_TOKENS


class DummyTokenizer:
    """Minimal word-level tokenizer supporting chat templates and decode."""

    def __init__(self):
        self.eos_token_id = 0
        self.pad_token_id = 0
        self.vocab = {"<eos>": 0}
        self.inv_vocab = {0: "<eos>"}
        for ch in LABELS:
            self._add_token(ch)
        for tok in ["Check", "rule", "one.", "Answer:", "A", "B", "C", "D"]:
            self._add_token(tok)

    def _add_token(self, tok):
        if tok not in self.vocab:
            idx = len(self.vocab)
            self.vocab[tok] = idx
            self.inv_vocab[idx] = tok
        return self.vocab[tok]

    def apply_chat_template(self, chat, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        parts = [f"[{m['role']}] {m['content']}" for m in chat]
        if add_generation_prompt:
            parts.append("[assistant]")
        return "\n".join(parts)

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        ids = [self._add_token(w) for w in text.split()]
        return {"input_ids": [ids]}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(self.inv_vocab.get(int(i), "") for i in ids)


class DummyQwenModel:
    """Dummy model simulating generate() with early Answer: stop and single-step forward."""

    def __init__(self, tok, generated_tokens, forward_logits_by_label):
        self.tok = tok
        self.generated_tokens = generated_tokens
        self.forward_logits_by_label = forward_logits_by_label
        self.generate_calls = []
        self.forward_calls = []

    def generate(self, input_ids, max_new_tokens=96, do_sample=False, stopping_criteria=None, **kwargs):
        prompt_ids = list(input_ids[0])
        cur = list(prompt_ids)
        stopped_early = False
        for word in self.generated_tokens[:max_new_tokens]:
            cur.append(self.tok._add_token(word))
            if stopping_criteria:
                if any(crit([cur], None) for crit in stopping_criteria):
                    stopped_early = True
                    break
        self.generate_calls.append({
            "prompt_len": len(prompt_ids),
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "stopped_early": stopped_early,
            "generated_len": len(cur) - len(prompt_ids),
        })
        return [cur]

    def __call__(self, input_ids, use_cache=False, logits_to_keep=1, **kwargs):
        self.forward_calls.append({
            "len": len(input_ids[0]),
            "use_cache": use_cache,
            "logits_to_keep": logits_to_keep,
        })
        vocab_size = max(len(self.tok.vocab), 32)
        logits_vec = [-10.0] * vocab_size
        for label, val in self.forward_logits_by_label.items():
            logits_vec[self.tok.vocab[label]] = float(val)
        return SimpleNamespace(logits=[[logits_vec]])


class DummyBaseQwenRunner(BaseRunner):
    name = "dummy-qwen"

    def __init__(self, tok, model):
        self.tok = tok
        self.model = model
        self.torch = None
        self.device = "cpu"
        self.label_ids = [tok.vocab[ch] for ch in LABELS]
        self.load_calls = 0

    def load(self):
        self.load_calls += 1


class MockFastRunner(BaseRunner):
    name = "mock-fast"

    def __init__(self, preds_by_id, base_runner=None):
        self.preds_by_id = preds_by_id
        self.base_runner = base_runner
        self.model = object()
        self.multi_calls = []

    def predict_one(self, item, canonical_sort=True):
        return dict(self.preds_by_id[item["id"]])

    def predict_multi(self, state, questions):
        self.multi_calls.append((state, len(questions)))
        return {"elapsed_ms": 1.2, "n": len(questions)}


def _make_item(item_id="q1", state="short state"):
    return {
        "id": item_id,
        "state": state,
        "question": "Which option satisfies all clauses?",
        "options": [
            {"id": "opt_a", "description": "Alpha"},
            {"id": "opt_b", "description": "Beta"},
            {"id": "opt_c", "description": "Gamma"},
            {"id": "opt_d", "description": "Delta"},
        ],
    }


def test_uncertainty_and_should_escalate_rules():
    confident = {
        "probabilities": {"a": 0.9999, "b": 0.00004, "c": 0.00003, "d": 0.00003},
        "raw_logits": {"a": 20.0, "b": 0.0, "c": 0.0, "d": 0.0},
        "perm_tv_distance": 0.01,
    }
    uncertain = {
        "probabilities": {"a": 0.30, "b": 0.28, "c": 0.22, "d": 0.20},
        "raw_logits": {"a": 1.2, "b": 1.1, "c": 0.9, "d": 0.8},
        "perm_tv_distance": 0.02,
    }
    high_tv = {
        "probabilities": {"a": 0.95, "b": 0.03, "c": 0.01, "d": 0.01},
        "raw_logits": {"a": 12.0, "b": 1.0, "c": 0.0, "d": 0.0},
        "perm_tv_distance": 0.15,
    }

    assert compute_uncertainty_score(confident) < 0.35
    assert not should_escalate(confident, threshold=0.35, min_margin=0.20, tv_threshold=0.08)

    assert compute_uncertainty_score(uncertain) > 0.35
    assert should_escalate(uncertain, threshold=0.35)

    # Low margin triggers even with higher threshold
    assert should_escalate(uncertain, threshold=0.99, min_margin=0.10)

    # High perm_tv_distance triggers escalation
    assert should_escalate(high_tv, threshold=0.99, tv_threshold=0.08)

    # Fallback to probabilities when raw_logits is absent
    prob_only = {"probabilities": {"a": 0.25, "b": 0.25, "c": 0.25, "d": 0.25}}
    assert math.isclose(compute_uncertainty_score(prob_only), 1.0, rel_tol=1e-6)


def test_confident_item_stays_system1_with_zero_extra_forward():
    tok = DummyTokenizer()
    model = DummyQwenModel(tok, ["Check", "rule", "one.", "Answer:", "B"], {"A": 0.0, "B": 5.0})
    base = DummyBaseQwenRunner(tok, model)
    fast = MockFastRunner({
        "q1": {
            "choice": "opt_a",
            "probabilities": {"opt_a": 0.9999, "opt_b": 0.00004, "opt_c": 0.00003, "opt_d": 0.00003},
            "raw_logits": {"opt_a": 20.0, "opt_b": 0.0, "opt_c": 0.0, "opt_d": 0.0},
            "perm_tv_distance": 0.01,
            "elapsed_ms": 5.0,
        }
    })
    runner = AdaptiveThinkRunner(fast, base_qwen_runner=base)
    res = runner.predict_one(_make_item("q1"))

    assert res["escalated"] is False
    assert res["thinking_tokens"] == 0
    assert res["choice"] == "opt_a"
    assert len(model.generate_calls) == 0
    assert len(model.forward_calls) == 0
    assert runner.stats() == {
        "total": 1,
        "escalated": 0,
        "escalation_rate": 0.0,
        "avg_thinking_tokens": 0.0,
    }


def test_uncertain_item_escalates_stops_early_and_reads_logits():
    tok = DummyTokenizer()
    # Includes trailing tokens after "Answer:" that must NOT be generated due to early stopping
    model = DummyQwenModel(
        tok,
        ["Check", "rule", "one.", "Answer:", "B", "extra", "ignored"],
        {"A": 1.0, "B": 4.0, "C": 0.5, "D": -1.0},
    )
    base = DummyBaseQwenRunner(tok, model)
    fast = MockFastRunner({
        "q1": {
            "choice": "opt_a",
            "probabilities": {"opt_a": 0.30, "opt_b": 0.28, "opt_c": 0.22, "opt_d": 0.20},
            "raw_logits": {"opt_a": 1.2, "opt_b": 1.1, "opt_c": 0.9, "opt_d": 0.8},
            "perm_tv_distance": 0.02,
            "elapsed_ms": 4.0,
        },
        "q2": {
            "choice": "opt_a",
            "probabilities": {"opt_a": 0.98, "opt_b": 0.01, "opt_c": 0.005, "opt_d": 0.005},
            "raw_logits": {"opt_a": 14.0, "opt_b": 0.0, "opt_c": 0.0, "opt_d": 0.0},
            "perm_tv_distance": 0.0,
            "elapsed_ms": 3.0,
        },
    })
    runner = AdaptiveThinkRunner(fast, base_qwen_runner=base, max_think_tokens=96)
    res1 = runner.predict_one(_make_item("q1"))
    res2 = runner.predict_one(_make_item("q2"))

    assert res1["escalated"] is True
    assert res1["choice"] == "opt_b"
    assert res1["thinking_tokens"] == 4  # ["Check", "rule", "one.", "Answer:"]
    assert model.generate_calls[0]["stopped_early"] is True
    assert model.generate_calls[0]["do_sample"] is False
    assert len(model.forward_calls) == 1
    assert model.forward_calls[0]["logits_to_keep"] == 1
    assert math.isclose(sum(res1["probabilities"].values()), 1.0, rel_tol=1e-9)
    assert set(res1["raw_logits"]) == {"opt_a", "opt_b", "opt_c", "opt_d"}
    assert 0.0 < res1["candidate_token_mass"] <= 1.0

    assert res2["escalated"] is False
    assert res2["thinking_tokens"] == 0

    st = runner.stats()
    assert st["total"] == 2
    assert st["escalated"] == 1
    assert math.isclose(st["escalation_rate"], 0.5)
    assert math.isclose(st["avg_thinking_tokens"], 2.0)

    runner.reset_stats()
    assert runner.stats()["total"] == 0

    multi = runner.predict_multi("state", [{"id": "a"}, {"id": "b"}])
    assert multi["n"] == 2
    assert fast.multi_calls == [("state", 2)]


def test_overlong_input_falls_back_safely_to_fast_pred():
    tok = DummyTokenizer()
    model = DummyQwenModel(tok, ["Answer:", "B"], {"A": 0.0, "B": 5.0})
    base = DummyBaseQwenRunner(tok, model)
    fast = MockFastRunner({
        "q_long": {
            "choice": "opt_a",
            "probabilities": {"opt_a": 0.30, "opt_b": 0.28, "opt_c": 0.22, "opt_d": 0.20},
            "raw_logits": {"opt_a": 1.2, "opt_b": 1.1, "opt_c": 0.9, "opt_d": 0.8},
            "elapsed_ms": 4.0,
        }
    })
    runner = AdaptiveThinkRunner(fast, base_qwen_runner=base)
    long_state = " ".join(["clause"] * (MAX_INPUT_TOKENS + 50))
    res = runner.predict_one(_make_item("q_long", state=long_state))

    assert res["escalated"] is False
    assert res["thinking_tokens"] == 0
    assert res["choice"] == "opt_a"
    assert res["fallback_reason"] == "input_exceeds_max_tokens"
    assert len(model.generate_calls) == 0
    assert len(model.forward_calls) == 0
