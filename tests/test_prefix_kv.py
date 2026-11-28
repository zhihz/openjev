"""Unit tests for eval/prefix_kv.py (works with or without torch installed)."""
import json
import math
from types import SimpleNamespace

import pytest

from eval.prefix_kv import SharedPrefixQwen3Runner, longest_common_prefix_len
from eval.runners import LABELS


# ---------------------------------------------------------------------------
# Lightweight torch + DynamicCache + CausalLM test doubles
# ---------------------------------------------------------------------------

class _FakeTensor:
    """Minimal 1D/2D/3D tensor supporting indexing, softmax, argmax, float, cpu, tolist."""

    def __init__(self, data):
        self.data = data

    @property
    def shape(self):
        if not isinstance(self.data, list):
            return ()
        if not self.data or not isinstance(self.data[0], list):
            return (len(self.data),)
        if not self.data[0] or not isinstance(self.data[0][0], list):
            return (len(self.data), len(self.data[0]))
        return (len(self.data), len(self.data[0]), len(self.data[0][0]))

    def to(self, _device):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return list(self.data)

    def __getitem__(self, item):
        if isinstance(item, tuple):
            # Support [0, -1]
            cur = self.data
            for idx in item:
                cur = cur[idx]
            return _FakeTensor(cur) if isinstance(cur, list) else cur
        if isinstance(item, list):
            # Gather by index list for 1D logits
            return _FakeTensor([self.data[i] for i in item])
        res = self.data[item]
        return _FakeTensor(res) if isinstance(res, list) else res

    def softmax(self, _dim=-1):
        m = max(self.data)
        exps = [math.exp(x - m) for x in self.data]
        s = sum(exps)
        return _FakeTensor([e / s for e in exps])

    def argmax(self):
        return max(range(len(self.data)), key=lambda i: self.data[i])


class _NoGrad:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


class _FakeTorch:
    long = "int64"

    @staticmethod
    def tensor(data, dtype=None, device=None):
        return _FakeTensor(data)

    @staticmethod
    def ones(shape, dtype=None, device=None):
        if len(shape) == 2:
            return _FakeTensor([[1] * shape[1] for _ in range(shape[0])])
        return _FakeTensor([1] * shape[0])

    @staticmethod
    def ones_like(t):
        r, c = t.shape
        return _FakeTensor([[1] * c for _ in range(r)])

    @staticmethod
    def no_grad():
        return _NoGrad()


class _FakeDynamicCache:
    """Mimics transformers>=4.51 DynamicCache with crop(max_length)."""

    def __init__(self):
        self.key_cache = [[]]
        self.value_cache = [[]]
        self.crop_calls = []

    def get_seq_length(self, layer_idx=0):
        return len(self.key_cache[layer_idx])

    def update(self, keys, values, layer_idx=0):
        self.key_cache[layer_idx] = self.key_cache[layer_idx] + list(keys)
        self.value_cache[layer_idx] = self.value_cache[layer_idx] + list(values)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def crop(self, max_length):
        self.crop_calls.append(max_length)
        for idx in range(len(self.key_cache)):
            self.key_cache[idx] = self.key_cache[idx][:max_length]
            self.value_cache[idx] = self.value_cache[idx][:max_length]


class _FakeCausalLM:
    """Stateful-cache causal LM whose output logits depend on EVERY KV entry in cache.

    Any leaked KV entry from a previous question immediately alters the logits,
    guaranteeing our tests catch cross-question KV leakage.
    """

    def __init__(self, vocab_size=512):
        self.vocab_size = vocab_size
        self.calls = []

    def __call__(self, input_ids, attention_mask=None, past_key_values=None,
                 use_cache=False, logits_to_keep=None):
        seq = input_ids.data[0]
        past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
        self.calls.append({"seq_len": len(seq), "past_len": past_len,
                           "mask_len": attention_mask.shape[1] if attention_mask is not None else None})
        if attention_mask is not None:
            assert attention_mask.shape[1] == past_len + len(seq)

        # Build position-sensitive KV representations for new tokens.
        new_keys = [(past_len + i + 1, tok) for i, tok in enumerate(seq)]
        if past_key_values is not None:
            all_kv, _ = past_key_values.update(new_keys, new_keys, layer_idx=0)
        else:
            all_kv = new_keys

        # Compute deterministic logits for the last token by attending over ALL KV entries.
        # Include every (pos, tok) in all_kv so any uncropped/leaked KV entry changes logits.
        last_pos, last_tok = all_kv[-1]
        ctx_hash = sum((pos * 31 + tok * 17) for pos, tok in all_kv)
        logits_last = [
            math.sin(0.01 * (ctx_hash + last_pos * (v + 1) + last_tok * 7 + v))
            for v in range(self.vocab_size)
        ]
        # Return [1, 1, vocab_size] when logits_to_keep=1
        return SimpleNamespace(
            logits=_FakeTensor([[logits_last]]),
            past_key_values=past_key_values,
        )


class _FakeTokenizer:
    """Character/byte-level deterministic tokenizer with apply_chat_template."""

    def apply_chat_template(self, chat, tokenize=False, add_generation_prompt=True,
                            enable_thinking=False):
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in chat]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "".join(parts)

    def encode(self, text, add_special_tokens=False):
        # Single token for each label letter A..J (ids 100..109)
        if len(text) == 1 and text in LABELS:
            return [100 + LABELS.index(text)]
        return [200 + (ord(c) % 256) for c in text]

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors == "pt":
            return SimpleNamespace(
                input_ids=_FakeTensor([ids]),
                attention_mask=_FakeTensor([[1] * len(ids)]),
                items=lambda: [("input_ids", _FakeTensor([ids])),
                               ("attention_mask", _FakeTensor([[1] * len(ids)]))],
            )
        return {"input_ids": ids}


def _make_runners():
    tok = _FakeTokenizer()
    model = _FakeCausalLM(vocab_size=512)
    base = SimpleNamespace(
        torch=_FakeTorch(),
        device="cpu",
        tok=tok,
        model=model,
        label_ids=[100 + i for i in range(len(LABELS))],
        DynamicCache=_FakeDynamicCache,
    )
    kv_runner = SharedPrefixQwen3Runner.from_loaded(base)
    return kv_runner, model


def _sample_item(state, question, options):
    return {
        "id": "item-1",
        "state": state,
        "question": question,
        "options": options,
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_longest_common_prefix_len_edge_cases():
    assert longest_common_prefix_len([]) == 0
    assert longest_common_prefix_len([[]]) == 0
    assert longest_common_prefix_len([[1, 2, 3]]) == 3
    assert longest_common_prefix_len([[1, 2, 3], []]) == 0
    assert longest_common_prefix_len([[1, 2, 3], [4, 5, 6]]) == 0
    assert longest_common_prefix_len([[1, 2, 3, 4], [1, 2, 9, 4], [1, 2, 3]]) == 2
    assert longest_common_prefix_len([[7, 8, 9], [7, 8, 9], [7, 8, 9]]) == 3


def test_from_loaded_reuses_model_and_tokenizer():
    kv_runner, model = _make_runners()
    assert kv_runner.name == "qwen3-4b-kv"
    assert kv_runner.model is model
    assert kv_runner.label_ids == [100 + i for i in range(len(LABELS))]


def test_predict_multi_exact_logit_parity_and_zero_leakage():
    kv_runner, model = _make_runners()
    state = "Shared long context describing system state, policies, and constraints in detail."
    questions = [
        {
            "id": "q1",
            "question": "Which action is safest?",
            "options": [
                {"id": "o1", "description": "Abort mission"},
                {"id": "o2", "description": "Proceed slowly"},
                {"id": "o3", "description": "Ignore warning"},
            ],
        },
        {
            "id": "q2",
            "question": "Which option minimizes cost?",
            "options": [
                {"id": "a1", "description": "Use cache"},
                {"id": "a2", "description": "Recompute all"},
            ],
        },
        {
            "id": "q3",
            "question": "Which action is safest?",  # identical to q1 to test identical-prompt clamping
            "options": [
                {"id": "o1", "description": "Abort mission"},
                {"id": "o2", "description": "Proceed slowly"},
                {"id": "o3", "description": "Ignore warning"},
            ],
        },
    ]

    # Reference: uncached full forward for each question independently
    ref_preds = [
        kv_runner.predict_one(dict(q, state=state), canonical_sort=True)
        for q in questions
    ]

    model.calls.clear()
    multi_res = kv_runner.predict_multi(state, questions, canonical_sort=True)

    assert "elapsed_ms" in multi_res and multi_res["elapsed_ms"] >= 0.0
    assert multi_res["prefix_len"] >= 16
    assert len(multi_res["predictions"]) == len(questions)

    # 1 prefix prefill call + 3 suffix calls
    assert len(model.calls) == 1 + len(questions)
    assert model.calls[0]["past_len"] == 0
    for call in model.calls[1:]:
        # Every suffix must start from the exact same prefix_len (zero leakage)
        assert call["past_len"] == multi_res["prefix_len"]

    for pred, ref in zip(multi_res["predictions"], ref_preds):
        assert pred["choice"] == ref["choice"]
        assert set(pred["probabilities"]) == set(ref["probabilities"])
        for oid in ref["probabilities"]:
            assert pred["probabilities"][oid] == pytest.approx(ref["probabilities"][oid], abs=1e-12)


def test_predict_multi_empty_and_single_question():
    kv_runner, _ = _make_runners()
    empty_res = kv_runner.predict_multi("Some state", [])
    assert empty_res["predictions"] == []
    assert empty_res["prefix_len"] == 0

    q = {
        "id": "q1",
        "question": "Pick one",
        "options": [{"id": "a", "description": "First"}, {"id": "b", "description": "Second"}],
    }
    single_res = kv_runner.predict_multi("Some long enough shared state context", [q])
    ref = kv_runner.predict_one(dict(q, state="Some long enough shared state context"))
    assert len(single_res["predictions"]) == 1
    assert single_res["predictions"][0]["choice"] == ref["choice"]
    for oid in ref["probabilities"]:
        assert single_res["predictions"][0]["probabilities"][oid] == pytest.approx(
            ref["probabilities"][oid], abs=1e-12
        )


def test_predict_pair_shared_prefix_parity():
    kv_runner, model = _make_runners()
    opts = [
        {"id": "opt1", "description": "Approve request"},
        {"id": "opt2", "description": "Escalate to review"},
        {"id": "opt3", "description": "Reject request"},
        {"id": "opt4", "description": "Request more info"},
    ]
    item_a = _sample_item(
        "Long context about user permissions and compliance rules for transaction review.",
        "What should the reviewer do?",
        opts,
    )
    # Cyclic half-shift of options
    item_b = _sample_item(
        item_a["state"],
        item_a["question"],
        opts[2:] + opts[:2],
    )

    ref_a = kv_runner.predict_one(item_a, canonical_sort=False)
    ref_b = kv_runner.predict_one(item_b, canonical_sort=False)

    model.calls.clear()
    pred_a, pred_b = kv_runner.predict_pair_shared_prefix(item_a, item_b, canonical_sort=False)

    # 1 prefix prefill + 2 suffix calls
    assert len(model.calls) == 3
    assert model.calls[0]["past_len"] == 0
    assert model.calls[1]["past_len"] == model.calls[2]["past_len"]
    assert model.calls[1]["past_len"] >= 16

    for pred, ref in ((pred_a, ref_a), (pred_b, ref_b)):
        assert pred["choice"] == ref["choice"]
        for oid in ref["probabilities"]:
            assert pred["probabilities"][oid] == pytest.approx(ref["probabilities"][oid], abs=1e-12)


def test_deepcopy_fallback_without_crop():
    class _NoCropCache(_FakeDynamicCache):
        crop = None  # disable crop attribute check via instance? No, delete on subclass

    del _NoCropCache.crop
    kv_runner, model = _make_runners()
    kv_runner.DynamicCache = _NoCropCache
    item_a = _sample_item("Shared state long enough for prefix caching test.", "Q1?", [
        {"id": "1", "description": "Yes"},
        {"id": "2", "description": "No"},
    ])
    item_b = _sample_item(item_a["state"], "Q1?", [
        {"id": "2", "description": "No"},
        {"id": "1", "description": "Yes"},
    ])
    ref_a = kv_runner.predict_one(item_a, canonical_sort=False)
    ref_b = kv_runner.predict_one(item_b, canonical_sort=False)
    model.calls.clear()
    pred_a, pred_b = kv_runner.predict_pair_shared_prefix(item_a, item_b, canonical_sort=False)
    assert len(model.calls) == 3
    assert model.calls[1]["past_len"] == model.calls[2]["past_len"]
    for pred, ref in ((pred_a, ref_a), (pred_b, ref_b)):
        for oid in ref["probabilities"]:
            assert pred["probabilities"][oid] == pytest.approx(ref["probabilities"][oid], abs=1e-12)


def test_transformers_v5_negative_only_crop():
    class _V5DynamicCache(_FakeDynamicCache):
        def crop(self, max_length):
            if max_length >= 0:
                raise ValueError(
                    f"Calling crop with a positive value ({max_length}) is not supported. "
                    "Please use a negative integer to remove that number of tokens from the cache instead."
                )
            self.crop_calls.append(max_length)
            keep = self.get_seq_length() + max_length
            for idx in range(len(self.key_cache)):
                self.key_cache[idx] = self.key_cache[idx][:keep]
                self.value_cache[idx] = self.value_cache[idx][:keep]

    kv_runner, model = _make_runners()
    kv_runner.DynamicCache = _V5DynamicCache
    item_a = _sample_item("Shared state long enough for transformers 5.x crop test.", "Q1?", [
        {"id": "1", "description": "Yes"},
        {"id": "2", "description": "No"},
    ])
    item_b = _sample_item(item_a["state"], "Q1?", [
        {"id": "2", "description": "No"},
        {"id": "1", "description": "Yes"},
    ])
    ref_a = kv_runner.predict_one(item_a, canonical_sort=False)
    ref_b = kv_runner.predict_one(item_b, canonical_sort=False)
    model.calls.clear()
    pred_a, pred_b = kv_runner.predict_pair_shared_prefix(item_a, item_b, canonical_sort=False)
    assert len(model.calls) == 3
    assert model.calls[1]["past_len"] == model.calls[2]["past_len"]
    for pred, ref in ((pred_a, ref_a), (pred_b, ref_b)):
        for oid in ref["probabilities"]:
            assert pred["probabilities"][oid] == pytest.approx(ref["probabilities"][oid], abs=1e-12)


