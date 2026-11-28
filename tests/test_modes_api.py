"""Tests for Open JEV inference modes (base, kv-debias+dyncal, adaptive-think+dyncal).

Runs with lightweight mocks in minimal Python environments without requiring real `torch`,
`mlx`, `transformers`, or `fastapi`. If `fastapi` is installed, also exercises
`TestClient` against `decisionmaking.server`.
"""
import importlib
import json
import math
import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

import pytest
from pydantic import ValidationError

from decisionmaking.modes import (
    DEFAULT_MODE,
    SUPPORTED_MODES,
    apply_dynamic_calibration,
    build_cyclic_pair_messages,
    build_think_messages,
    check_escalation,
    format_question_result,
    fuse_debiased_pair,
    load_calibrator,
)
from decisionmaking.schema import DecisionRequest


def _sample_request(mode=None, n_questions=1):
    questions = []
    for i in range(n_questions):
        questions.append({
            "id": f"q{i}",
            "type": "binary" if i == 0 else "choice",
            "question": f"Question {i}: is the box empty?",
            "positive_id": "yes" if i == 0 else None,
            "options": [
                {"id": "yes", "description": "Alpha: empty box"},
                {"id": "no", "description": "Beta: has three balls"},
            ],
        })
    payload = {
        "state": "The blue box contains three balls and no empty space. " * 4,
        "questions": questions,
    }
    if mode is not None:
        payload["mode"] = mode
    return DecisionRequest.model_validate(payload)


# ---------------------------------------------------------------------------
# 1. Schema validation
# ---------------------------------------------------------------------------


def test_schema_mode_validation():
    req_default = _sample_request()
    assert req_default.mode == "base"

    for m in SUPPORTED_MODES:
        req = _sample_request(mode=m)
        assert req.mode == m

    with pytest.raises(ValidationError):
        _sample_request(mode="invalid-mode")


# ---------------------------------------------------------------------------
# 2. modes.py unit tests
# ---------------------------------------------------------------------------


def test_modes_constants_and_presets(tmp_path, monkeypatch):
    assert SUPPORTED_MODES == ("base", "kv-debias+dyncal", "adaptive-think+dyncal")
    assert DEFAULT_MODE == "base"

    cal_base, src_base, priors_base = load_calibrator("base")
    assert cal_base is None
    assert src_base == "none"
    assert priors_base == {}

    cal_kv, src_kv, priors_kv = load_calibrator("kv-debias+dyncal")
    assert src_kv == "preset:kv-debias+dyncal"
    assert 2 in priors_kv and len(priors_kv[2]) == 2
    t_kv = cal_kv.predict_temperature({"probabilities": {"a": 0.7, "b": 0.3}})
    assert 0.5 <= t_kv <= 25.0

    cal_ad, src_ad, priors_ad = load_calibrator("adaptive-think+dyncal")
    assert src_ad == "preset:adaptive-think+dyncal"
    assert 2 in priors_ad and len(priors_ad[2]) == 2
    t_ad = cal_ad.predict_temperature({"probabilities": {"a": 0.7, "b": 0.3}})
    assert 0.5 <= t_ad <= 25.0

    # Custom JSON via DECISION_CALIBRATOR env var
    custom_cfg = {
        "weights": [0.0] * 6,
        "bias": math.log(5.5),
        "feature_mean": [0.0] * 6,
        "feature_std": [1.0] * 6,
        "priors": {"2": [0.6, 0.4]},
    }
    cfg_path = tmp_path / "cal.json"
    cfg_path.write_text(json.dumps(custom_cfg))
    monkeypatch.setenv("DECISION_CALIBRATOR", str(cfg_path))
    cal_env, src_env, priors_env = load_calibrator("kv-debias+dyncal")
    assert src_env.startswith("env:")
    assert cal_env.predict_temperature({"probabilities": {"a": 0.7, "b": 0.3}}) == pytest.approx(5.5, rel=1e-3)
    assert priors_env == {2: [0.6, 0.4]}


def test_cyclic_pair_and_think_messages():
    req = _sample_request()
    q = req.questions[0]
    (chat_a, ord_a), (chat_b, ord_b) = build_cyclic_pair_messages(req.state, q)
    assert [o.id for o in ord_a] == ["yes", "no"]
    assert [o.id for o in ord_b] == ["no", "yes"]
    assert chat_a[0]["role"] == "system"
    assert chat_b[0]["role"] == "system"

    think_chat = build_think_messages(req.state, ord_a)
    assert think_chat[0]["role"] == "system"
    assert "Answer:" in think_chat[0]["content"]
    payload = json.loads(think_chat[1]["content"])
    assert list(payload["candidates"].keys()) == ["A", "B"]


def test_fuse_debias_calibration_and_escalation():
    req = _sample_request()
    q = req.questions[0]
    (_, ord_a), (_, ord_b) = build_cyclic_pair_messages(req.state, q)

    # Confident consistent pair -> low TV, no escalation
    fused_conf = fuse_debiased_pair(
        [12.0, 0.0], ord_a,
        [0.0, 12.0], ord_b,
        cand_mass_a=0.9, cand_mass_b=0.9, input_tokens=42,
    )
    assert fused_conf["choice"] == "yes"
    assert fused_conf["perm_tv_distance"] == pytest.approx(0.0, abs=1e-6)
    esc_conf, unc_conf = check_escalation(fused_conf)
    assert esc_conf is False
    assert unc_conf < 0.35

    # Calibration preserves top-1 ordering
    cal, _, _ = load_calibrator("kv-debias+dyncal")
    calibrated = apply_dynamic_calibration(fused_conf, cal)
    assert calibrated["choice"] == "yes"
    assert calibrated["probabilities"]["yes"] > calibrated["probabilities"]["no"]
    assert 0.5 <= calibrated["temperature"] <= 25.0
    assert calibrated["is_dynamic_temperature"] is True

    formatted = format_question_result(q, calibrated, "kv-debias+dyncal")
    assert formatted["mode"] == "kv-debias+dyncal"
    assert formatted["probability"] == formatted["probabilities"]["yes"]
    assert formatted["perm_tv_distance"] == pytest.approx(0.0, abs=1e-6)

    # Uncertain / inconsistent pair -> high TV -> triggers escalation
    fused_unc = fuse_debiased_pair(
        [2.0, 0.0], ord_a,
        [2.0, 0.0], ord_b,
        cand_mass_a=0.8, cand_mass_b=0.8, input_tokens=42,
    )
    assert fused_unc["perm_tv_distance"] > 0.5
    esc_unc, _ = check_escalation(fused_unc)
    assert esc_unc is True


# ---------------------------------------------------------------------------
# 3. Lightweight torch / mlx mocks (isolated via contextmanager)
# ---------------------------------------------------------------------------


class _FakeTensor:
    def __init__(self, data):
        self._data = data

    @property
    def shape(self):
        if isinstance(self._data, list) and self._data and isinstance(self._data[0], list):
            if self._data[0] and isinstance(self._data[0][0], list):
                return (len(self._data), len(self._data[0]), len(self._data[0][0]))
            return (len(self._data), len(self._data[0]))
        return (len(self._data),)

    def float(self):
        return self

    def cpu(self):
        return self

    def to(self, _device):
        return self

    def astype(self, _dtype):
        return self

    def tolist(self):
        return self._data

    def item(self):
        return self._data

    def argmax(self):
        return _FakeTensor(max(range(len(self._data)), key=lambda i: self._data[i]))

    def softmax(self, dim=-1):
        m = max(self._data)
        exps = [math.exp(x - m) for x in self._data]
        s = sum(exps)
        return _FakeTensor([e / s for e in exps])

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            cur = self._data
            for part in idx:
                cur = cur[part]
            return _FakeTensor(cur) if isinstance(cur, list) else cur
        if isinstance(idx, list):
            return _FakeTensor([self._data[i] for i in idx])
        if isinstance(idx, _FakeTensor):
            return _FakeTensor([self._data[i] for i in idx._data])
        val = self._data[idx]
        return _FakeTensor(val) if isinstance(val, list) else val


def _make_fake_torch():
    mod = ModuleType("torch")
    mod.float32 = "float32"
    mod.float16 = "float16"
    mod.bfloat16 = "bfloat16"
    mod.long = "long"

    class _NoGrad:
        def __call__(self, fn):
            return fn
        def __enter__(self):
            return None
        def __exit__(self, *args):
            return False

    mod.no_grad = lambda: _NoGrad()
    mod.device = lambda d: str(d)
    mod.tensor = lambda data, dtype=None, device=None: _FakeTensor(data)
    mod.ones = lambda shape, dtype=None, device=None: _FakeTensor([[1] * shape[1]])
    mod.ones_like = lambda t: _FakeTensor([[1] * t.shape[1]])
    mod.isfinite = lambda t: SimpleNamespace(all=lambda: all(math.isfinite(x) for x in t.tolist()))
    mod.logsumexp = lambda t, dim=0: (
        max(t.tolist()) + math.log(sum(math.exp(x - max(t.tolist())) for x in t.tolist()))
    )
    mod.exp = lambda x: math.exp(x)
    return mod


def _make_fake_mlx():
    mlx_pkg = ModuleType("mlx")
    mx = ModuleType("mlx.core")
    mx.float32 = "float32"
    mx.array = lambda data: _FakeTensor(data)
    mx.softmax = lambda z: z.softmax()
    mx.logsumexp = lambda t: max(t.tolist()) + math.log(sum(math.exp(x - max(t.tolist())) for x in t.tolist()))
    mx.exp = lambda x: _FakeTensor(math.exp(x)) if not isinstance(x, _FakeTensor) else _FakeTensor([math.exp(v) for v in x.tolist()])
    mx.isfinite = lambda t: _FakeTensor(all(math.isfinite(x) for x in t.tolist()))
    mx.all = lambda t: t
    mx.argmax = lambda t: t.argmax()
    mx.eval = lambda *args: None
    mx.set_cache_limit = lambda *args: None
    mx.get_active_memory = lambda: 1024
    mx.get_peak_memory = lambda: 2048
    mlx_pkg.core = mx

    mlx_lm = ModuleType("mlx_lm")
    mlx_lm.load = lambda *args, **kwargs: (None, None)
    return mlx_pkg, mx, mlx_lm


@contextmanager
def _patched_modules(mapping):
    saved = {}
    for k, v in mapping.items():
        saved[k] = sys.modules.get(k)
        if v is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = v
    try:
        yield
    finally:
        for k, old in saved.items():
            if old is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = old


class _DummyInputs(dict):
    @property
    def input_ids(self):
        return self["input_ids"]


class _DummyTokenizer:
    eos_token_id = 99
    pad_token_id = 99

    def __init__(self, forced_len=None):
        self.forced_len = forced_len

    def apply_chat_template(self, chat, **kwargs):
        return json.dumps(chat, ensure_ascii=False)

    def encode(self, text, add_special_tokens=False):
        if self.forced_len is not None:
            return [10] * self.forced_len
        # Shared prefix comes from system + context; suffix differs on candidates.
        return [100 + (ord(c) % 50) for c in text[:80]] + [200 + (ord(c) % 50) for c in text[80:]]

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        return _DummyInputs(input_ids=_FakeTensor([ids]))

    def decode(self, ids, skip_special_tokens=True):
        return "Quick check. Answer: A"


# ---------------------------------------------------------------------------
# 4. InstructionBaseline 3-mode + >4096 tests
# ---------------------------------------------------------------------------


def test_instruction_baseline_all_modes_and_length_guard():
    fake_torch = _make_fake_torch()
    with _patched_modules({"torch": fake_torch}):
        mod = importlib.import_module("decisionmaking.instruction")
        importlib.reload(mod)
        InstructionBaseline = mod.InstructionBaseline

        rt = InstructionBaseline.__new__(InstructionBaseline)
        rt.device = SimpleNamespace(type="cpu")
        rt.tokenizer = _DummyTokenizer()
        rt.label_ids = [1, 2, 3, 4, 5, 6, 7, 8]
        rt.assets = {"model_revision": "mock-rev"}
        rt.protocol_sha256 = "mock-sha"
        rt.protocol = {"max_input_tokens": 4096}

        call_count = {"forward": 0, "generate": 0}

        class _MockTorchModel:
            def __call__(self, **kwargs):
                call_count["forward"] += 1
                # Label A (idx 1) has highest logit -> different winner on cyclic shift => high TV
                return SimpleNamespace(logits=_FakeTensor([[[0.0, 3.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]]))

            def generate(self, **kwargs):
                call_count["generate"] += 1
                in_ids = kwargs["input_ids"].tolist()[0]
                return [in_ids + [11, 12, 13]]

        rt.model = _MockTorchModel()

        # Mode 1: base
        out_base = rt.decide(_sample_request(mode="base"))
        assert out_base["mode"] == "base"
        assert out_base["supported_modes"] == list(SUPPORTED_MODES)
        assert out_base["results"][0]["mode"] == "base"
        assert out_base["results"][0]["choice"] == "yes"

        # Mode 2: kv-debias+dyncal
        out_kv = rt.decide(_sample_request(mode="kv-debias+dyncal"))
        assert out_kv["mode"] == "kv-debias+dyncal"
        assert "shared_prefix_tokens" in out_kv
        r_kv = out_kv["results"][0]
        assert r_kv["mode"] == "kv-debias+dyncal"
        assert 0.5 <= r_kv["temperature"] <= 25.0
        assert r_kv["pride_applied"] is True
        assert r_kv["calibration"].startswith("dynamic temperature scaling")
        assert r_kv["perm_tv_distance"] > 0.0

        # Mode 3: adaptive-think+dyncal (escalates due to high TV)
        out_ad = rt.decide(_sample_request(mode="adaptive-think+dyncal"))
        assert out_ad["mode"] == "adaptive-think+dyncal"
        r_ad = out_ad["results"][0]
        assert r_ad["escalated"] is True
        assert r_ad["thinking_tokens"] == 3
        assert 0.5 <= r_ad["temperature"] <= 25.0
        assert r_ad["calibration"].startswith("dynamic temperature scaling")
        assert call_count["generate"] == 1

        # Length > 4096 rejected before any model forward
        rt.tokenizer = _DummyTokenizer(forced_len=4097)
        prev_fwd = call_count["forward"]
        for m in SUPPORTED_MODES:
            with pytest.raises(ValueError, match="no truncation"):
                rt.decide(_sample_request(mode=m))
        assert call_count["forward"] == prev_fwd


# ---------------------------------------------------------------------------
# 5. MLXInstruction 3-mode + >4096 tests
# ---------------------------------------------------------------------------


def test_mlx_instruction_all_modes_and_length_guard():
    mlx_pkg, mx, mlx_lm = _make_fake_mlx()
    with _patched_modules({"mlx": mlx_pkg, "mlx.core": mx, "mlx_lm": mlx_lm}):
        mod = importlib.import_module("decisionmaking.mlx_instruction")
        importlib.reload(mod)
        MLXInstruction = mod.MLXInstruction

        rt = MLXInstruction.__new__(MLXInstruction)
        rt.tokenizer = _DummyTokenizer()
        rt.label_ids = [1, 2, 3, 4, 5, 6, 7, 8]
        rt.assets = {"model_revision": "mock-mlx", "artifact_sha256": "mock-art"}
        rt.protocol_sha256 = "mock-sha"
        rt.protocol = {"max_input_tokens": 4096}

        fwd_calls = {"n": 0}

        class _MockMLXInner:
            def __call__(self, arr, cache=None):
                fwd_calls["n"] += 1
                return _FakeTensor([[[0.0] * 10]])

        class _MockMLXModel:
            args = SimpleNamespace(tie_word_embeddings=False)
            model = _MockMLXInner()

            def lm_head(self, h):
                return _FakeTensor([[[0.0, 3.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]])

        rt.model = _MockMLXModel()

        out_base = rt.decide(_sample_request(mode="base"))
        assert out_base["mode"] == "base"
        assert out_base["results"][0]["mode"] == "base"

        out_kv = rt.decide(_sample_request(mode="kv-debias+dyncal"))
        assert out_kv["mode"] == "kv-debias+dyncal"
        assert 0.5 <= out_kv["results"][0]["temperature"] <= 25.0
        assert out_kv["results"][0]["pride_applied"] is True

        out_ad = rt.decide(_sample_request(mode="adaptive-think+dyncal"))
        assert out_ad["mode"] == "adaptive-think+dyncal"
        r_ad = out_ad["results"][0]
        assert r_ad["escalated"] is True
        assert r_ad["thinking_tokens"] >= 1
        assert 0.5 <= r_ad["temperature"] <= 25.0

        rt.tokenizer = _DummyTokenizer(forced_len=4097)
        prev_n = fwd_calls["n"]
        for m in SUPPORTED_MODES:
            with pytest.raises(ValueError, match="no truncation"):
                rt.decide(_sample_request(mode=m))
        assert fwd_calls["n"] == prev_n


# ---------------------------------------------------------------------------
# 6. Server endpoint tests (real TestClient if fastapi installed, else stub)
# ---------------------------------------------------------------------------


def test_server_status_report_and_legacy_decide_rejection():
    try:
        from fastapi.testclient import TestClient  # type: ignore
        import decisionmaking.server as srv
        has_real_fastapi = True
    except ImportError:
        has_real_fastapi = False

    if has_real_fastapi:
        srv.runtime = SimpleNamespace(
            protocol_sha256="sha",
            device="cpu",
            assets={"model_repo": "Qwen/Qwen3-4B", "model_revision": "rev"},
            protocol={"max_input_tokens": 4096},
            runtime_dtype="float32",
            decide=lambda req: {"results": [], "mode": req.mode},
        )
        client = TestClient(srv.app)
        assert client.get("/status").json()["supported_modes"] == list(SUPPORTED_MODES)
        assert client.get("/status").json()["default_mode"] == "base"
        assert client.get("/report").json()["supported_modes"] == list(SUPPORTED_MODES)

        # Legacy runtime rejects non-base mode with 422
        srv.runtime = SimpleNamespace(
            metadata={"status": "trained", "scope": "legacy"},
            encoder=SimpleNamespace(device="cpu"),
            decide=lambda req: {"results": []},
        )
        resp = client.post("/decide", json=_sample_request(mode="kv-debias+dyncal").model_dump())
        assert resp.status_code == 422
        return

    # Minimal FastAPI stub when fastapi is not installed
    fastapi_mod = ModuleType("fastapi")

    class _HTTPException(Exception):
        def __init__(self, status_code, detail):
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail

    class _FakeApp:
        def __init__(self, **kwargs):
            pass
        def mount(self, *args, **kwargs):
            pass
        def get(self, *args, **kwargs):
            return lambda fn: fn
        def post(self, *args, **kwargs):
            return lambda fn: fn

    fastapi_mod.FastAPI = _FakeApp
    fastapi_mod.HTTPException = _HTTPException
    responses_mod = ModuleType("fastapi.responses")
    responses_mod.FileResponse = lambda *a, **kw: None
    static_mod = ModuleType("fastapi.staticfiles")
    static_mod.StaticFiles = lambda *a, **kw: None

    with _patched_modules({
        "fastapi": fastapi_mod,
        "fastapi.responses": responses_mod,
        "fastapi.staticfiles": static_mod,
    }):
        srv = importlib.import_module("decisionmaking.server")
        importlib.reload(srv)

        srv.runtime = SimpleNamespace(
            protocol_sha256="sha",
            device="cpu",
            assets={"model_repo": "Qwen/Qwen3-4B", "model_revision": "rev"},
            protocol={"max_input_tokens": 4096},
            runtime_dtype="float32",
        )
        st = srv.status()
        assert st["supported_modes"] == list(SUPPORTED_MODES)
        assert st["default_mode"] == "base"
        rp = srv.report()
        assert rp["supported_modes"] == list(SUPPORTED_MODES)
        assert rp["supported_calibration_modes"] == {
            "base": "none",
            "kv-debias+dyncal": "dynamic_temperature",
            "adaptive-think+dyncal": "dynamic_temperature",
        }
        assert rp["default_mode"] == "base"

        srv.runtime = SimpleNamespace(
            metadata={"status": "trained", "scope": "legacy"},
            encoder=SimpleNamespace(device="cpu"),
            decide=lambda req: {"results": []},
        )
        with pytest.raises(_HTTPException) as exc_info:
            srv.decide(_sample_request(mode="kv-debias+dyncal"))
        assert exc_info.value.status_code == 422
        assert "legacy checkpoint backend" in exc_info.value.detail


def test_default_presets_have_nonzero_dynamic_weights_and_pride_priors():
    from decisionmaking.modes import (
        DEFAULT_CALIBRATOR_PRESETS,
        apply_dynamic_calibration,
        format_question_result,
        load_calibrator,
    )
    from eval.calibrator import DynamicTempCalibrator

    for mode in ("kv-debias+dyncal", "adaptive-think+dyncal"):
        cfg = DEFAULT_CALIBRATOR_PRESETS[mode]
        assert len(cfg["weights"]) == 6
        assert any(abs(w) > 1e-3 for w in cfg["weights"])
        assert "2" in cfg["priors"] and len(cfg["priors"]["2"]) == 2

        cal, src, priors = load_calibrator(mode)
        assert src == f"preset:{mode}"
        assert 2 in priors

        # Different diagnostic features must yield genuinely different temperatures
        confident_row = {
            "choice": "yes",
            "probabilities": {"yes": 0.99, "no": 0.01},
            "raw_logits": {"yes": 12.0, "no": -12.0},
            "candidate_token_mass": 0.9999,
            "input_tokens": 120,
            "perm_tv_distance": 0.0,
            "pride_applied": True,
        }
        uncertain_row = {
            "choice": "yes",
            "probabilities": {"yes": 0.52, "no": 0.48},
            "raw_logits": {"yes": 0.5, "no": 0.4},
            "candidate_token_mass": 0.95,
            "input_tokens": 1500,
            "perm_tv_distance": 0.45,
            "pride_applied": True,
        }
        cal_hi = apply_dynamic_calibration(confident_row, cal)
        cal_lo = apply_dynamic_calibration(uncertain_row, cal)
        assert abs(cal_hi["temperature"] - cal_lo["temperature"]) > 0.5
        assert cal_hi["is_dynamic_temperature"] is True

        q = _sample_request(mode=mode).questions[0]
        res_dyn = format_question_result(q, cal_hi, mode)
        assert res_dyn["pride_applied"] is True
        assert res_dyn["log_probs"] == res_dyn["raw_label_logits"]
        assert res_dyn["calibration"].startswith("dynamic temperature scaling")

    # Zero-weight custom calibrator must report static global temperature scaling
    static_cal = DynamicTempCalibrator()
    static_cal.weights_ = [0.0] * 6
    static_cal.bias_ = math.log(8.68)
    res_static = format_question_result(
        _sample_request(mode="kv-debias+dyncal").questions[0],
        apply_dynamic_calibration({"choice": "yes", "probabilities": {"yes": 0.8, "no": 0.2}, "pride_applied": False}, static_cal),
        "kv-debias+dyncal",
    )
    assert res_static["pride_applied"] is False
    assert res_static["calibration"].startswith("static global temperature scaling")


def test_mlx_adaptive_think_uses_incremental_kv_cache():
    mlx_pkg, mx, mlx_lm = _make_fake_mlx()
    cache_mod = ModuleType("mlx_lm.models.cache")
    seen_seq_lens = []
    cache_obj = object()
    cache_mod.make_prompt_cache = lambda model: cache_obj
    cache_mod.trim_prompt_cache = lambda cache, n: None

    with _patched_modules({
        "mlx": mlx_pkg,
        "mlx.core": mx,
        "mlx_lm": mlx_lm,
        "mlx_lm.models": ModuleType("mlx_lm.models"),
        "mlx_lm.models.cache": cache_mod,
    }):
        mod = importlib.import_module("decisionmaking.mlx_instruction")
        importlib.reload(mod)
        MLXInstruction = mod.MLXInstruction

        rt = MLXInstruction.__new__(MLXInstruction)
        rt.tokenizer = _DummyTokenizer()
        rt.label_ids = [1, 2, 3, 4, 5, 6, 7, 8]
        rt.assets = {"model_revision": "rev", "artifact_sha256": "art"}
        rt.protocol_sha256 = "sha"
        rt.protocol = {"max_input_tokens": 4096}

        class _FakeInnerModel:
            def __call__(self, arr, cache=None):
                seen_seq_lens.append((len(arr._data[0]), cache is cache_obj))
                return _FakeTensor([[[0.0, 2.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]])

        rt.model = SimpleNamespace(
            args=SimpleNamespace(tie_word_embeddings=False),
            model=_FakeInnerModel(),
            lm_head=lambda h: h,
        )
        req = _sample_request(mode="adaptive-think+dyncal")
        q = req.questions[0]
        ordered_a = sorted(q.options, key=lambda o: o.description)
        s2_pred, think_toks = rt._run_adaptive_think(req.state, q, ordered_a, 4096)
        assert s2_pred is not None
        assert think_toks >= 1
        # Step 0 prefill (>1 token) with cache, followed by 1-token incremental decode or final pass
        assert seen_seq_lens[0][0] > 1 and seen_seq_lens[0][1] is True
        if len(seen_seq_lens) >= 3:
            assert seen_seq_lens[1] == (1, True)
