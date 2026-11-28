import math
import sys
import types
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.competitors import (  # noqa: E402
    COMPETITOR_REGISTRY,
    BgeRerankerRunner,
    GLiClassLargeRunner,
    GLiClassRunner,
    Kev08BRunner,
    KevRunner,
    LayaRunner,
)
from eval.runners import BaseRunner  # noqa: E402


def _sample_item(item_id="q1"):
    return {
        "id": item_id,
        "state": "Customer reports damaged parcel on arrival.",
        "question": "Which action should the agent take?",
        "options": [
            {"id": "opt_b", "description": "Escalate to supervisor"},
            {"id": "opt_a", "description": "Approve full refund"},
            {"id": "opt_c", "description": "Close ticket without reply"},
        ],
    }


def _fake_torch(major=7, minor=5, cuda_available=True):
    mod = types.ModuleType("torch")
    mod.float16 = "fp16"
    mod.bfloat16 = "bf16"
    mod.float32 = "fp32"
    mod.cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        get_device_capability=lambda: (major, minor),
        synchronize=lambda: None,
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 512 * (2 ** 20),
        empty_cache=lambda: None,
    )
    mod.no_grad = lambda: nullcontext()
    return mod


class _FakeTensor:
    def __init__(self, data):
        self.data = data
        self.ndim = 2 if isinstance(data[0], list) else 1
        self.shape = (len(data), len(data[0])) if self.ndim == 2 else (len(data),)

    def to(self, device):
        return self

    def view(self, *args):
        if args == (-1,) and self.ndim == 2:
            flat = [x for row in self.data for x in row]
            return _FakeTensor(flat)
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return list(self.data)


def test_registry_and_lazy_imports():
    expected = {
        "bge-reranker-v2-m3",
        "laya-421m",
        "gliclass-multilang",
        "gliclass-large-v3",
        "kev-4b",
        "kev-0.8b",
    }
    assert set(COMPETITOR_REGISTRY) == expected
    for cls in COMPETITOR_REGISTRY.values():
        assert issubclass(cls, BaseRunner)


def test_bge_reranker_batch_softmax_and_raw_logits(monkeypatch):
    captured = {}

    class FakeTok:
        model_max_length = 8192

        def __call__(self, pairs, padding=True, truncation="only_first", max_length=8192, return_tensors="pt"):
            captured["pairs"] = pairs
            captured["truncation"] = truncation
            captured["max_length"] = max_length
            return {"input_ids": _FakeTensor([[1, 2]] * len(pairs))}

    class FakeModel:
        config = types.SimpleNamespace(max_position_embeddings=8194)

        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, **inputs):
            # Canonical sort order of descriptions:
            # "Approve full refund" (opt_a), "Close ticket without reply" (opt_c), "Escalate to supervisor" (opt_b)
            return types.SimpleNamespace(logits=_FakeTensor([[2.0], [0.0], [1.0]]))

    fake_torch = _fake_torch(major=7, minor=5, cuda_available=True)
    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda repo: FakeTok())

    def _from_pretrained(repo, **kwargs):
        captured["dtype"] = kwargs.get("dtype", kwargs.get("torch_dtype"))
        return FakeModel()

    fake_tf.AutoModelForSequenceClassification = types.SimpleNamespace(from_pretrained=_from_pretrained)

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    runner = BgeRerankerRunner()
    runner.load()
    assert captured["dtype"] == "fp16"  # T4 SM 7.5 must use float16

    out = runner.predict_one(_sample_item(), canonical_sort=True)
    assert set(out) == {"choice", "probabilities", "raw_logits", "elapsed_ms"}
    assert out["choice"] == "opt_a"
    assert math.isclose(sum(out["probabilities"].values()), 1.0, rel_tol=1e-9)
    assert out["raw_logits"] == {"opt_a": 2.0, "opt_c": 0.0, "opt_b": 1.0}
    assert math.isclose(out["probabilities"]["opt_a"], math.exp(2.0) / (math.exp(2.0) + math.exp(1.0) + 1.0))
    assert runner.peak_vram_mb() == 512.0


def test_bge_reranker_truncation_fallback(monkeypatch):
    calls = []

    class FallbackTok:
        def __call__(self, pairs, **kwargs):
            calls.append(kwargs["truncation"])
            if kwargs["truncation"] == "only_first":
                raise ValueError("second sequence too long")
            return {"input_ids": _FakeTensor([[1, 2]] * len(pairs))}

    runner = BgeRerankerRunner()
    runner.torch = _fake_torch(cuda_available=False)
    runner.device = "cpu"
    runner.tok = FallbackTok()
    runner.max_length = 512
    runner.model = lambda **inputs: types.SimpleNamespace(logits=_FakeTensor([[0.5], [1.5], [-0.5]]))

    out = runner.predict_one(_sample_item(), canonical_sort=False)
    assert calls == ["only_first", True]
    assert out["choice"] == "opt_a"
    assert math.isclose(sum(out["probabilities"].values()), 1.0, rel_tol=1e-9)


def test_laya_runner_single_and_multi_and_parsing(monkeypatch):
    seen_calls = []

    class FakeAgent:
        def __init__(self, mode):
            self.mode = mode

        def predict(self, state, questions):
            seen_calls.append((state, questions))
            if self.mode == "answers_probs":
                return {"answers": {"q1": {"probabilities": {"o0": 0.7, "o1": 0.1, "o2": 0.2}}}}
            if self.mode == "nested":
                return {"answers": {"q1": {"o0": {"probability": 0.1}, "o1": {"probability": 0.6}, "o2": {"p": 0.3}}}}
            if self.mode == "fallback":
                return {"raw": {"o0": 2.0, "o1": 2.0, "o2": 4.0}}
            return {"answers": {qid: {"probabilities": {"o0": 1.0, "o1": 0.0, "o2": 0.0}} for qid in questions}}

    fake_torch = _fake_torch(cuda_available=False)
    fake_laya = types.ModuleType("laya")
    fake_laya.load = lambda repo: FakeAgent("answers_probs")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "laya", fake_laya)

    runner = LayaRunner()
    runner.load()
    item = _sample_item("q1")

    out1 = runner.predict_one(item, canonical_sort=True)
    assert set(out1) == {"choice", "probabilities", "raw_logits", "elapsed_ms"}
    assert out1["choice"] == "opt_a"  # o0 after canonical sort is "Approve full refund" (opt_a)
    assert math.isclose(sum(out1["probabilities"].values()), 1.0, rel_tol=1e-9)
    q_sent = seen_calls[-1][1]["q1"]
    assert q_sent["type"] == "choice" and q_sent["instructions"] == item["question"]
    assert set(q_sent["criteria"]) == {"o0", "o1", "o2"}

    runner.agent = FakeAgent("nested")
    out2 = runner.predict_one(item, canonical_sort=True)
    assert out2["choice"] == "opt_c"  # o1 after canonical sort is "Close ticket without reply" (opt_c)

    runner.agent = FakeAgent("fallback")
    out3 = runner.predict_one(item, canonical_sort=True)
    assert out3["choice"] == "opt_b"  # o2 after canonical sort is "Escalate to supervisor" (opt_b)
    assert math.isclose(out3["probabilities"]["opt_b"], 0.5, rel_tol=1e-9)

    runner.agent = FakeAgent("multi")
    seen_calls.clear()
    qs = [dict(_sample_item("x"), id="orig_%d" % i) for i in range(8)]
    multi_out = runner.predict_multi("shared state", qs)
    assert "elapsed_ms" in multi_out
    assert len(seen_calls) == 1
    assert set(seen_calls[0][1]) == {"q%d" % i for i in range(8)}


def test_gliclass_runner_mapping_normalization_and_fallback():
    runner = GLiClassRunner()
    runner.torch = _fake_torch(cuda_available=False)
    runner.device = "cpu"

    # Missing one label ("Close ticket without reply") -> safe fallback to 0.0 and normalize
    runner.pipe = lambda text, labels, threshold=0.0: [[
        {"label": "Escalate to supervisor", "score": 0.6},
        {"label": "Approve full refund", "score": 0.2},
    ]]
    out = runner.predict_one(_sample_item(), canonical_sort=True)
    assert set(out) == {"choice", "probabilities", "raw_logits", "elapsed_ms"}
    assert out["choice"] == "opt_b"
    assert math.isclose(out["probabilities"]["opt_b"], 0.75, rel_tol=1e-9)
    assert math.isclose(out["probabilities"]["opt_a"], 0.25, rel_tol=1e-9)
    assert out["probabilities"]["opt_c"] == 0.0
    assert math.isclose(sum(out["probabilities"].values()), 1.0, rel_tol=1e-9)

    # All-zero scores -> uniform fallback
    runner.pipe = lambda text, labels, threshold=0.0: []
    out_zero = runner.predict_one(_sample_item(), canonical_sort=True)
    assert math.isclose(sum(out_zero["probabilities"].values()), 1.0, rel_tol=1e-9)
    assert math.isclose(out_zero["probabilities"]["opt_a"], 1.0 / 3.0, rel_tol=1e-9)

    assert GLiClassLargeRunner.name == "gliclass-large-v3"
    assert GLiClassLargeRunner.repo == "knowledgator/gliclass-large-v3.0"


def test_kev_runner_payload_dtype_and_parsing(monkeypatch):
    seen_env = {}

    class FakeProc:
        returncode = None

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    def fake_popen(cmd, **kwargs):
        seen_env["cmd"] = cmd
        seen_env["KEV_DTYPE"] = kwargs["env"].get("KEV_DTYPE")
        return FakeProc()

    posted = []

    class FakeResp:
        def __init__(self, status_code, data):
            self.status_code = status_code
            self._data = data
            self.text = ""

        def json(self):
            return self._data

    def fake_get(url, timeout=2):
        return FakeResp(200, {})

    def fake_post(url, json=None, timeout=300):
        posted.append((url, json))
        if "q0" in json["questions"]:
            return FakeResp(200, {"ok": True})
        return FakeResp(200, {"questions": {"q1": {"o0": 0.1, "o1": 0.2, "o2": 0.7}}})

    fake_requests = types.ModuleType("requests")
    fake_requests.get = fake_get
    fake_requests.post = fake_post
    fake_torch = _fake_torch(major=7, minor=5, cuda_available=True)

    monkeypatch.setenv("KEV_DTYPE", "bf16")  # Verify T4 overrides inherited bf16 -> fp16
    monkeypatch.setitem(sys.modules, "requests", fake_requests)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr("eval.competitors.subprocess.Popen", fake_popen)

    runner = Kev08BRunner()
    runner.load()
    assert seen_env["KEV_DTYPE"] == "fp16"
    assert "jaredpalmer/kev-0.8b" in seen_env["cmd"]
    assert KevRunner.port != Kev08BRunner.port

    out = runner.predict_one(_sample_item("q1"), canonical_sort=True)
    assert set(out) == {"choice", "probabilities", "raw_logits", "elapsed_ms"}
    assert out["choice"] == "opt_b"  # o2 after canonical sort
    assert math.isclose(sum(out["probabilities"].values()), 1.0, rel_tol=1e-9)

    multi = runner.predict_multi("shared", [_sample_item("a"), _sample_item("b")])
    assert "elapsed_ms" in multi
    assert set(posted[-1][1]["questions"]) == {"q0", "q1"}

    runner.unload()


def test_gliclass_load_uses_multi_label_pipeline(monkeypatch):
    captured = {}

    class FakeTok:
        pass

    class FakeModel:
        def to(self, *args, **kwargs):
            return self

        def eval(self):
            return self

    class FakePipeline:
        def __init__(self, model, tok, classification_type=None, device=None):
            captured["classification_type"] = classification_type
            captured["device"] = device

        def __call__(self, text, labels, threshold=0.0):
            return [[
                {"label": "Approve full refund", "score": 0.5},
                {"label": "Escalate to supervisor", "score": 0.3},
                {"label": "Close ticket without reply", "score": 0.2},
            ]]

    fake_torch = _fake_torch(cuda_available=False)
    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda repo: FakeTok())

    fake_gliclass = types.ModuleType("gliclass")
    fake_gliclass.GLiClassModel = types.SimpleNamespace(from_pretrained=lambda repo, **kwargs: FakeModel())
    fake_gliclass.ZeroShotClassificationPipeline = FakePipeline

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "gliclass", fake_gliclass)

    runner = GLiClassRunner()
    runner.load()
    assert captured["classification_type"] == "multi-label"

    out = runner.predict_one(_sample_item(), canonical_sort=True)
    assert out["choice"] == "opt_a"
    assert math.isclose(out["probabilities"]["opt_a"], 0.5, rel_tol=1e-9)
    assert math.isclose(out["probabilities"]["opt_b"], 0.3, rel_tol=1e-9)
    assert math.isclose(out["probabilities"]["opt_c"], 0.2, rel_tol=1e-9)
    assert math.isclose(sum(out["probabilities"].values()), 1.0, rel_tol=1e-9)
