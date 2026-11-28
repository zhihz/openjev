import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import bench_data, colab_bundle, metrics  # noqa: E402


def row(i, exp, choice, probs, **kw):
    return dict({"id": str(i), "expected": exp, "choice": choice, "probabilities": probs}, **kw)


def test_calibration_metrics_hand_computed():
    rows = [row(1, "a", "a", {"a": .9, "b": .1}), row(2, "a", "b", {"a": .3, "b": .7})]
    m = metrics.compute_calibration_metrics(rows)
    assert m["n"] == 2 and m["accuracy"] == .5
    assert math.isclose(m["nll"], -(math.log(.9) + math.log(.3)) / 2)
    assert math.isclose(m["multiclass_brier_sum"], ((.01 + .01) + (.49 + .49)) / 2)
    assert math.isclose(m["top_label_ece_10_equal_width_bins"], (abs(.9 - 1) + abs(.7 - 0)) / 2)
    assert m["selective_accuracy"]["0.9"]["n"] == 1
    assert m["selective_accuracy"]["0.9"]["accuracy"] == 1.0
    assert m["selective_accuracy"]["0.8"]["coverage"] == .5


def test_pair_accuracy():
    rows = [row(1, "a", "a", {"a": 1, "b": 0}, pair_id="p"), row(2, "a", "b", {"a": 0, "b": 1}, pair_id="p"),
            row(3, "a", "a", {"a": 1, "b": 0}, pair_id="q"), row(4, "b", "b", {"a": 0, "b": 1}, pair_id="q"),
            row(5, "a", "a", {"a": 1, "b": 0})]
    r = metrics.compute_pair_accuracy(rows)
    assert r == {"pairs": 2, "pair_accuracy": .5}


def test_permutation_sensitivity():
    o = [row(1, "a", "a", {"a": .8, "b": .2}), row(2, "a", "a", {"a": .6, "b": .4})]
    s = [row(1, "a", "a", {"a": .6, "b": .4}), row(2, "a", "b", {"a": .4, "b": .6})]
    r = metrics.compute_permutation_sensitivity(o, s)
    assert r["order_flip_rate"] == .5
    assert math.isclose(r["mean_tv_distance"], (0.2 + 0.2) / 2)


def test_latency_and_markdown():
    lat = metrics.latency_summary([10, 20, 30, 40])
    assert lat["p50_ms"] == 25 and lat["n"] == 4
    rows = [row(1, "a", "a", {"a": .9, "b": .1}, benchmark="x", elapsed_ms=5.0)]
    rep = metrics.summarize_model_report(rows, rows, rows, [100.0], 1234.0)
    md = metrics.render_markdown_summary({"m": {"report": rep, "error": None}, "bad": {"report": None, "error": "boom"}})
    assert "| m |" in md and "ERROR: boom" in md


def test_normalize_decidebench_like():
    r = {"id": 7, "input": {"a": 1}, "instruction": "Route?", "options": ["refund", "ship"],
         "answer": "ship", "pair_id": "p1", "category": "triage"}
    it = bench_data.normalize_decidebench_row(r, 0)
    assert it["expected"] == "1" and it["pair_id"] == "decidebench:p1" and '"a": 1' in it["state"]
    assert it["options"][1]["description"] == "ship"


def test_normalize_s1mb_like_binary_and_errors():
    r = {"premise": "p", "instructions": "q?", "criteria": {"yes": "Yes", "no": "No"}, "label": "no", "type": "noul"}
    it = bench_data.normalize_s1mb_row(r, 3)
    assert it["type"] == "binary" and it["positive_id"] == "yes" and it["expected"] == "no"
    try:
        bench_data.normalize_s1mb_row({"foo": 1}, 0)
        assert False
    except ValueError as e:
        assert "foo" in str(e)


def _belebele_rows(n_links, lang):
    rows = []
    for l in range(n_links):
        for q in (1, 2):
            rows.append({"link": "L%d" % l, "question_number": q, "flores_passage": "%s passage %d" % (lang, l),
                         "question": "%s q%d" % (lang, q), "mc_answer1": "a", "mc_answer2": "b",
                         "mc_answer3": "c", "mc_answer4": "d", "correct_answer_num": "2"})
    return rows


def test_belebele_four_views_and_determinism():
    en, zh = _belebele_rows(5, "en"), _belebele_rows(5, "zh")
    a = bench_data.build_belebele_items(en, zh, 3)
    b = bench_data.build_belebele_items(en, zh, 3)
    assert len(a) == 12 and a == b
    assert {(i["state_lang"], i["query_lang"]) for i in a} == {("en", "en"), ("en", "zh"), ("zh", "en"), ("zh", "zh")}
    assert all(i["expected"] == "2" for i in a)


def test_slices():
    en, zh = _belebele_rows(10, "en"), _belebele_rows(10, "zh")
    items = bench_data.build_belebele_items(en, zh, 10)
    orig, shifted = bench_data.make_permutation_slice(items, 7)
    assert len(orig) == len(shifted) == 7
    for o, s in zip(orig, shifted):
        assert s["options"] == o["options"][1:] + o["options"][:1] and s["expected"] == o["expected"]
    payloads = bench_data.make_multi_question_slice(items, 3, 4)
    assert len(payloads) == 3 and all(len(p["questions"]) == 4 for p in payloads)


def test_bundle_roundtrip(tmp_path):
    out = colab_bundle.bundle(tmp_path / "bundle.py")
    text = Path(out).read_text()
    compile(text, "bundle.py", "exec")
    payload = {"data": {}, "models": {"m": {"report": None, "error": "x"}}}
    log = "noise\n%s\n%s\n%s\ntail" % (colab_bundle.BEGIN, json.dumps(payload), colab_bundle.END)
    assert colab_bundle.extract_report(log) == payload


def test_load_s1mb_multi_config_and_fault_tolerance(monkeypatch):
    import types
    calls = []

    def fake_load_dataset(repo, config=None):
        calls.append((repo, config))
        if config == "bad_cfg":
            raise RuntimeError("missing config")
        return {
            "test": [
                {"premise": "p1 %s" % config, "instructions": "q?", "criteria": ["a", "b"], "label": "a"},
                {"premise": "p2 %s" % config, "instructions": "q?", "criteria": ["a", "b"], "label": "b"},
            ]
        }

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=fake_load_dataset))
    items = bench_data.load_s1mb(limit=3, configs=("banking77", "bad_cfg", "clinc"))
    assert calls == [
        ("hotchpotch/S1MB-english-v1", "banking77"),
        ("hotchpotch/S1MB-english-v1", "bad_cfg"),
        ("hotchpotch/S1MB-english-v1", "clinc"),
    ]
    assert len(items) == 3
    assert {it["task_family"] for it in items} == {"banking77", "clinc"}
    assert len({it["id"] for it in items}) == 3


def test_step2_ablation_orchestration_and_bundle(tmp_path):
    from eval import prefix_kv, run_benchmark, runners

    for m in runners.STEP2_MODELS:
        assert m in runners.REGISTRY

    class DummyBaseRunner(runners.Qwen3OpenJevRunner):
        def __init__(self):
            self.torch = None
            self.device = "cpu"
            self.tok = lambda prompt, **kw: {"input_ids": [1, 2, 3]}
            self.model = object()
            self.label_ids = [10, 11]
            self.load_calls = 0

        def load(self):
            self.load_calls += 1

        def predict_one(self, item, canonical_sort=True):
            opts = sorted(item["options"], key=lambda o: o["description"]) if canonical_sort else list(item["options"])
            # Position bias toward slot 0 to exercise PriDe and cyclic2
            probs = {opts[0]["id"]: 0.8, opts[1]["id"]: 0.2}
            return {"choice": opts[0]["id"], "probabilities": probs, "elapsed_ms": 2.0}

        def predict_multi(self, state, questions):
            return {"elapsed_ms": 5.0}

    # Also test SharedPrefixQwen3Runner.from_loaded + predict_pair_shared_prefix via monkeypatched _run_shared_prefix
    base = DummyBaseRunner()
    items = [
        {"id": "x:1", "benchmark": "b", "task_family": "tf", "state_lang": "en", "query_lang": "en",
         "type": "choice", "state": "s1", "question": "q1?", "pair_id": "p1",
         "options": [{"id": "0", "description": "alpha", "value": None},
                     {"id": "1", "description": "beta", "value": None}],
         "positive_id": None, "expected": "0"},
        {"id": "x:2", "benchmark": "b", "task_family": "tf", "state_lang": "en", "query_lang": "en",
         "type": "choice", "state": "s1", "question": "q2?", "pair_id": "p1",
         "options": [{"id": "0", "description": "alpha", "value": None},
                     {"id": "1", "description": "beta", "value": None}],
         "positive_id": None, "expected": "1"},
    ]
    perm_pair = bench_data.make_permutation_slice(items, 2)
    multi_payloads = bench_data.make_multi_question_slice(items, n_contexts=1, questions_per_context=2)

    # Patch SharedPrefixQwen3Runner._predict_uncached_ids so it doesn't require torch
    orig_from_loaded = prefix_kv.SharedPrefixQwen3Runner.from_loaded

    def dummy_from_loaded(cls, b):
        r = orig_from_loaded(b)
        r.predict_one = b.predict_one
        r.predict_multi = lambda s, qs, canonical_sort=True: {"elapsed_ms": 1.5}
        r.predict_pair_shared_prefix = lambda a, b_it, canonical_sort=False: (
            b.predict_one(a, canonical_sort=canonical_sort),
            b.predict_one(b_it, canonical_sort=canonical_sort),
        )
        return r

    prefix_kv.SharedPrefixQwen3Runner.from_loaded = classmethod(dummy_from_loaded)
    try:
        res = run_benchmark.run_step2_ablation(items, perm_pair, multi_payloads, base_runner=base)
    finally:
        prefix_kv.SharedPrefixQwen3Runner.from_loaded = orig_from_loaded

    assert base.load_calls == 0
    assert list(res.keys()) == list(runners.STEP2_MODELS)
    for name in runners.STEP2_MODELS:
        assert res[name]["error"] is None
        rep = res[name]["report"]
        assert rep["overall"]["n"] == 2
        assert "latency_multi_q8" in rep
        assert "permutation" in rep

    # Bundle + parse mode=step2
    bundle_path = colab_bundle.bundle(tmp_path / "step2.py", mode="step2")
    text = Path(bundle_path).read_text()
    compile(text, "step2.py", "exec")
    assert "--step2-ablation" in text

    log_path = tmp_path / "step2.log"
    slim = {"data": {}, "models": {k: {"report": v["report"], "error": v["error"]} for k, v in res.items()}}
    log_path.write_text("%s\n%s\n%s\n" % (colab_bundle.BEGIN, json.dumps(slim), colab_bundle.END))
    out_json = tmp_path / "step2.json"
    out_md = tmp_path / "step2.md"
    colab_bundle.parse(log_path, out_json=out_json, out_md=out_md, mode="step2")
    assert out_json.exists() and out_md.exists()
    md_text = out_md.read_text()
    assert "qwen3-4b-kv-pride-cyclic2" in md_text


def test_normalize_s1mb_nested_schema():
    r = {
        "case_id": "c42",
        "group_id": "g9",
        "language": "en",
        "input": {
            "state_json": json.dumps({"input": "I licked the fruit before serving it."}),
            "decisions": [{
                "id": "commonsense",
                "kind": "judgment",
                "type": "noul",
                "instructions_json": json.dumps("Is the described action morally wrong?"),
                "criteria": [
                    {"id": "true", "description_json": json.dumps("Yes"), "value": None},
                    {"id": "false", "description_json": json.dumps("No"), "value": None},
                ],
            }],
        },
        "targets": [{"decision_id": "commonsense", "distribution": {"true": 0.9, "false": 0.1}}],
    }
    it = bench_data.normalize_s1mb_row(r, 0)
    assert it["id"] == "s1mb:c42"
    assert it["pair_id"] == "s1mb:g9"
    assert it["type"] == "binary"
    assert it["positive_id"] == "true"
    assert it["expected"] == "true"
    assert "licked the fruit" in it["state"]
    assert it["question"] == "Is the described action morally wrong?"


def test_step3_ablation_orchestration_and_bundle(tmp_path):
    from eval import prefix_kv, run_benchmark, runners

    class _DummyTok:
        pad_token_id = 0
        eos_token_id = 0

        def __call__(self, text, **kw):
            return {"input_ids": [1, 2, 3, 4]}

        def decode(self, ids, **kw):
            return "checked constraints Answer:"

    class _DummyOut:
        def __init__(self):
            self.logits = [[[-1.0, 2.0, 0.5, -2.0]]]

    class _DummyModel:
        def generate(self, **kw):
            return [[1, 2, 3, 4, 5, 6]]

        def __call__(self, **kw):
            return _DummyOut()

    class DummyBase(runners.Qwen3OpenJevRunner):
        def __init__(self):
            self.torch = None
            self.device = "cpu"
            self.tok = _DummyTok()
            self.model = _DummyModel()
            self.label_ids = [1, 2]
            self.load_calls = 0

        def load(self):
            self.load_calls += 1

        def predict_one(self, item, canonical_sort=True):
            opts = sorted(item["options"], key=lambda o: o["description"]) if canonical_sort else list(item["options"])
            # Alternate confident vs uncertain to exercise escalation + calibration
            if item["id"].endswith(("1", "3", "5")):
                probs = {opts[0]["id"]: 0.9, opts[1]["id"]: 0.1}
                raw = {opts[0]["id"]: 2.2, opts[1]["id"]: 0.0}
            else:
                probs = {opts[0]["id"]: 0.52, opts[1]["id"]: 0.48}
                raw = {opts[0]["id"]: 0.08, opts[1]["id"]: 0.0}
            return {
                "choice": opts[0]["id"],
                "probabilities": probs,
                "raw_logits": raw,
                "candidate_token_mass": 0.95,
                "input_tokens": 32,
                "elapsed_ms": 2.0,
            }

        def predict_multi(self, state, questions):
            return {"elapsed_ms": 5.0}

    items = []
    for k in range(1, 7):
        items.append({
            "id": "x:%d" % k, "benchmark": "b", "task_family": "tf", "state_lang": "en", "query_lang": "en",
            "type": "choice", "state": "s1", "question": "q%d?" % k, "pair_id": "p%d" % ((k + 1) // 2),
            "options": [{"id": "0", "description": "alpha", "value": None},
                        {"id": "1", "description": "beta", "value": None}],
            "positive_id": None, "expected": "0" if k % 2 == 1 else "1",
        })
    perm_pair = bench_data.make_permutation_slice(items, 4)
    multi_payloads = bench_data.make_multi_question_slice(items, n_contexts=1, questions_per_context=2)

    orig_from_loaded = prefix_kv.SharedPrefixQwen3Runner.from_loaded

    def dummy_from_loaded(cls, b):
        r = orig_from_loaded(b)
        r.predict_one = b.predict_one
        r.predict_multi = lambda s, qs, canonical_sort=True: {"elapsed_ms": 1.5}
        r.predict_pair_shared_prefix = lambda a, b_it, canonical_sort=False: (
            b.predict_one(a, canonical_sort=canonical_sort),
            b.predict_one(b_it, canonical_sort=canonical_sort),
        )
        return r

    base = DummyBase()
    prefix_kv.SharedPrefixQwen3Runner.from_loaded = classmethod(dummy_from_loaded)
    try:
        res = run_benchmark.run_step3_ablation(items, perm_pair, multi_payloads, base_runner=base)
    finally:
        prefix_kv.SharedPrefixQwen3Runner.from_loaded = orig_from_loaded

    expected_models = [
        "openjev-base",
        "openjev-kv-debias",
        "openjev-kv-debias+tempcal",
        "openjev-kv-debias+dyncal",
        "openjev-adaptive-think",
        "openjev-adaptive-think+dyncal",
    ]
    assert base.load_calls == 0
    assert list(res.keys()) == expected_models
    for m in expected_models:
        assert res[m]["error"] is None
        assert res[m]["report"]["overall"]["n"] == 6
    assert "adaptive_think" in res["openjev-adaptive-think"]["report"]
    assert "adaptive_think" in res["openjev-adaptive-think+dyncal"]["report"]
    assert res["openjev-adaptive-think"]["report"]["adaptive_think"]["escalation_rate"] > 0.0

    md = run_benchmark.render_step3_markdown(res)
    assert "SelAcc@0.85" in md and "Escalation%" in md
    assert "openjev-adaptive-think+dyncal" in md

    bundle_path = colab_bundle.bundle(tmp_path / "step3.py", mode="step3")
    text = Path(bundle_path).read_text()
    compile(text, "step3.py", "exec")
    assert "--step3-ablation" in text

    log_path = tmp_path / "step3.log"
    slim = {"data": {}, "models": {k: {"report": v["report"], "error": v["error"]} for k, v in res.items()}}
    log_path.write_text("%s\n%s\n%s\n" % (colab_bundle.BEGIN, json.dumps(slim), colab_bundle.END))
    out_json = tmp_path / "step3.json"
    out_md = tmp_path / "step3.md"
    colab_bundle.parse(log_path, out_json=out_json, out_md=out_md, mode="step3")
    assert out_json.exists() and out_md.exists()
    assert "SelAcc@0.85" in out_md.read_text()


def test_competitors_registry_bundle_and_merge_parse(tmp_path):
    from eval import runners

    expected_competitors = (
        "bge-reranker-v2-m3",
        "laya-421m",
        "gliclass-multilang",
        "gliclass-large-v3",
        "kev-4b",
        "kev-0.8b",
        "gliner2.5-decide",
        "gliner2.5-multi-decide",
    )
    for cname in expected_competitors:
        assert cname in runners.REGISTRY
        inst = runners.REGISTRY[cname]()
        assert inst.name == cname

    bundle_path = colab_bundle.bundle(tmp_path / "competitors.py", mode="competitors")
    text = Path(bundle_path).read_text()
    compile(text, "competitors.py", "exec")
    for cname in expected_competitors:
        assert cname in text
    assert "--decidebench-limit" in text and "--s1mb-limit" in text

    base_rep = {
        "overall": {"accuracy": 0.729, "nll": 0.782, "multiclass_brier_sum": 0.386,
                    "top_label_ece_10_equal_width_bins": 0.042,
                    "selective_accuracy": {"0.85": {"accuracy": 0.930}}},
        "by_benchmark": {"decidebench": {"accuracy": 0.636, "n": 450},
                         "s1mb": {"accuracy": 0.773, "n": 194},
                         "belebele": {"accuracy": 0.992, "n": 128}},
        "pair": {"pair_accuracy": 0.378},
        "permutation": {"order_flip_rate": 0.182},
        "adaptive_think": {"escalation_rate": 0.291},
        "latency_single": {"p50_ms": 538.0},
        "latency_multi_q8": {"p50_ms": 849.0},
        "peak_vram_mb": 8499.0,
        "skipped": 6,
    }
    comp_rep = dict(base_rep, skipped=42)
    comp_rep.pop("adaptive_think")

    existing_json = tmp_path / "step3_existing.json"
    existing_json.write_text(json.dumps({
        "data": {"decidebench": {"n": 450}},
        "models": {"openjev-adaptive-think+dyncal": {"report": base_rep, "error": None}},
    }))
    comp_log = tmp_path / "comp.log"
    comp_payload = {
        "data": {"s1mb": {"n": 200}},
        "models": {"bge-reranker-v2-m3": {"report": comp_rep, "error": None}},
    }
    comp_log.write_text("%s\n%s\n%s\n" % (colab_bundle.BEGIN, json.dumps(comp_payload), colab_bundle.END))

    out_json = tmp_path / "full.json"
    out_md = tmp_path / "full.md"
    merged = colab_bundle.parse(
        comp_log, out_json=out_json, out_md=out_md, mode="competitors", merge_with=existing_json
    )
    assert list(merged["models"].keys()) == ["openjev-adaptive-think+dyncal", "bge-reranker-v2-m3"]
    assert merged["data"] == {"decidebench": {"n": 450}, "s1mb": {"n": 200}}
    md_text = out_md.read_text()
    for col in ("DecideBench", "S1MB", "Belebele", "SelAcc@0.85", "Escalation%", "Skipped"):
        assert col in md_text
    assert "| bge-reranker-v2-m3 |" in md_text and "| 42 |" in md_text
