"""Run the Step-1 baseline comparison.

  python -m eval.run_benchmark --models qwen3-4b-openjev --out-json out.json
  python -m eval.run_benchmark --merge a.json b.json --out-json merged.json --out-md merged.md
"""
import argparse
import json
import sys
import traceback

from . import bench_data
from .metrics import render_markdown_summary, summarize_model_report

BEGIN, END = "===OPENJEV_STEP1_REPORT_BEGIN===", "===OPENJEV_STEP1_REPORT_END==="


def load_items(args):
    items, notes = [], {}
    s1mb_configs = None
    if getattr(args, "s1mb_configs", None):
        s1mb_configs = [c.strip() for c in args.s1mb_configs.split(",") if c.strip()]
    loaders = [("decidebench", lambda: bench_data.load_decidebench(args.decidebench_limit or None)),
               ("s1mb", lambda: bench_data.load_s1mb(args.s1mb_limit or None, configs=s1mb_configs)),
               ("belebele", lambda: bench_data.load_belebele(args.belebele_families))]
    for name, fn in loaders:
        try:
            got = fn()
            items += got
            notes[name] = {"n": len(got)}
        except Exception as exc:  # noqa: BLE001
            notes[name] = {"error": str(exc)[:900]}
            print("[data] %s FAILED: %s" % (name, exc), file=sys.stderr, flush=True)
    return items, notes


def _row(item, pred):
    keys = ("id", "benchmark", "task_family", "state_lang", "query_lang", "pair_id", "expected")
    out = dict({k: item[k] for k in keys}, choice=pred["choice"], probabilities=pred["probabilities"],
               elapsed_ms=pred["elapsed_ms"])
    for extra in ("raw_logits", "candidate_token_mass", "input_tokens", "perm_tv_distance",
                  "escalated", "thinking_tokens", "uncertainty_score"):
        if extra in pred and pred[extra] is not None:
            out[extra] = pred[extra]
    return out


def _predict_all(runner, items, canonical_sort):
    rows, skipped = [], 0
    for i, it in enumerate(items):
        try:
            rows.append(_row(it, runner.predict_one(it, canonical_sort=canonical_sort)))
        except ValueError:
            skipped += 1
        if (i + 1) % 50 == 0:
            print("  %d/%d" % (i + 1, len(items)), flush=True)
    return rows, skipped


def eval_runner(runner, items, perm_pair, multi_payloads):
    if items:
        runner.predict_one(items[0])  # warm-up, not timed
    if hasattr(runner, "fit_prior") and getattr(runner, "mode", None) in ("pride", "pride+cyclic2"):
        runner.fit_prior(items)
    rows, skipped = _predict_all(runner, items, True)
    perm_o, _ = _predict_all(runner, perm_pair[0], False)
    perm_s, _ = _predict_all(runner, perm_pair[1], False)
    multi = []
    for p in multi_payloads:
        try:
            multi.append(runner.predict_multi(p["state"], p["questions"])["elapsed_ms"])
        except ValueError:
            pass
    report = summarize_model_report(rows, perm_o, perm_s, multi, runner.peak_vram_mb(), skipped)
    return {"report": report, "error": None, "rows": rows}


def run_model(name, items, perm_pair, multi_payloads):
    from .runners import REGISTRY
    runner = REGISTRY[name]()
    runner.load()
    try:
        return eval_runner(runner, items, perm_pair, multi_payloads)
    finally:
        runner.unload()


def run_step2_ablation(items, perm_pair, multi_payloads, base_runner=None, models=None):
    from .runners import REGISTRY, STEP2_MODELS, build_step2_runners
    target_models = list(models or STEP2_MODELS)
    owns_base = base_runner is None
    if owns_base:
        base_runner = REGISTRY["qwen3-4b-openjev"]()
        base_runner.load()
    results = {}
    try:
        runners = build_step2_runners(base_runner, target_models)
        for name in target_models:
            print("[step2] %s" % name, flush=True)
            try:
                results[name] = eval_runner(runners[name], items, perm_pair, multi_payloads)
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                results[name] = {"report": None, "error": "%s: %s" % (type(exc).__name__, exc), "rows": []}
    finally:
        if owns_base:
            base_runner.unload()
    return results


def _apply_oof_calibration(base_entry, calibrator_cls, perm_pair, multi_payloads, **cal_kwargs):
    from .calibrator import evaluate_oof_calibration
    if base_entry.get("error") or not base_entry.get("report"):
        return {"report": None, "error": base_entry.get("error") or "missing base report", "rows": []}
    rows = base_entry["rows"]
    oof = evaluate_oof_calibration(rows, calibrator_cls, n_splits=5, **cal_kwargs)
    cal_rows = oof["rows"]
    base_rep = base_entry["report"]
    per_row_cal_ms = oof["elapsed_ms"] / max(len(cal_rows), 1)
    cal_rows_timed = [dict(r, elapsed_ms=r["elapsed_ms"] + per_row_cal_ms) for r in cal_rows]
    perm_o = base_entry.get("_perm_o")
    perm_s = base_entry.get("_perm_s")
    if perm_o is not None and perm_s is not None:
        full_cal = calibrator_cls(**cal_kwargs).fit(rows)
        perm_o = [full_cal.transform_row(r) for r in perm_o]
        perm_s = [full_cal.transform_row(r) for r in perm_s]
    multi_lat = base_entry.get("_multi_lat")
    report = summarize_model_report(
        cal_rows_timed, perm_o, perm_s, multi_lat, base_rep.get("peak_vram_mb"), base_rep.get("skipped", 0)
    )
    report["calibration"] = {
        "mean_temperature": oof["mean_temperature"],
        "std_temperature": oof["std_temperature"],
        "min_temperature": oof["min_temperature"],
        "max_temperature": oof["max_temperature"],
        "elapsed_ms": oof["elapsed_ms"],
        "n_splits": oof["n_splits"],
        "n_groups": oof["n_groups"],
    }
    if "adaptive_think" in base_rep:
        report["adaptive_think"] = dict(base_rep["adaptive_think"])
    return {"report": report, "error": None, "rows": cal_rows_timed}


def _eval_runner_with_perm(runner, items, perm_pair, multi_payloads):
    if items:
        runner.predict_one(items[0])  # warm-up, not timed
    if hasattr(runner, "fit_prior") and getattr(runner, "mode", None) in ("pride", "pride+cyclic2"):
        runner.fit_prior(items)
    if hasattr(runner, "reset_stats"):
        runner.reset_stats()
    rows, skipped = _predict_all(runner, items, True)
    adaptive_stats = runner.stats() if hasattr(runner, "stats") else None
    perm_o, _ = _predict_all(runner, perm_pair[0], False)
    perm_s, _ = _predict_all(runner, perm_pair[1], False)
    multi = []
    for p in multi_payloads:
        try:
            multi.append(runner.predict_multi(p["state"], p["questions"])["elapsed_ms"])
        except ValueError:
            pass
    report = summarize_model_report(rows, perm_o, perm_s, multi, runner.peak_vram_mb(), skipped)
    if adaptive_stats is not None:
        report["adaptive_think"] = adaptive_stats
    return {"report": report, "error": None, "rows": rows, "_perm_o": perm_o, "_perm_s": perm_s, "_multi_lat": multi}


def run_step3_ablation(items, perm_pair, multi_payloads, base_runner=None):
    from .adaptive_think import AdaptiveThinkRunner
    from .calibrator import DynamicTempCalibrator, GlobalTempCalibrator
    from .debias import DebiasedRunner
    from .prefix_kv import SharedPrefixQwen3Runner
    from .runners import REGISTRY

    owns_base = base_runner is None
    if owns_base:
        base_runner = REGISTRY["qwen3-4b-openjev"]()
        base_runner.load()

    results = {}
    try:
        kv_runner = SharedPrefixQwen3Runner.from_loaded(base_runner)
        kv_debias_runner = DebiasedRunner(kv_runner, mode="pride+cyclic2", name="openjev-kv-debias")
        adaptive_runner = AdaptiveThinkRunner(
            kv_debias_runner, base_qwen_runner=base_runner, name="openjev-adaptive-think"
        )

        # 1. openjev-base
        print("[step3] openjev-base", flush=True)
        try:
            results["openjev-base"] = _eval_runner_with_perm(base_runner, items, perm_pair, multi_payloads)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            results["openjev-base"] = {"report": None, "error": "%s: %s" % (type(exc).__name__, exc), "rows": []}

        # 2. openjev-kv-debias
        print("[step3] openjev-kv-debias", flush=True)
        try:
            results["openjev-kv-debias"] = _eval_runner_with_perm(kv_debias_runner, items, perm_pair, multi_payloads)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            results["openjev-kv-debias"] = {"report": None, "error": "%s: %s" % (type(exc).__name__, exc), "rows": []}

        # 3. openjev-kv-debias+tempcal (CPU 5-fold GroupKFold)
        print("[step3] openjev-kv-debias+tempcal", flush=True)
        try:
            results["openjev-kv-debias+tempcal"] = _apply_oof_calibration(
                results["openjev-kv-debias"], GlobalTempCalibrator, perm_pair, multi_payloads
            )
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            results["openjev-kv-debias+tempcal"] = {
                "report": None, "error": "%s: %s" % (type(exc).__name__, exc), "rows": []
            }

        # 4. openjev-kv-debias+dyncal (CPU 5-fold GroupKFold)
        print("[step3] openjev-kv-debias+dyncal", flush=True)
        try:
            results["openjev-kv-debias+dyncal"] = _apply_oof_calibration(
                results["openjev-kv-debias"], DynamicTempCalibrator, perm_pair, multi_payloads
            )
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            results["openjev-kv-debias+dyncal"] = {
                "report": None, "error": "%s: %s" % (type(exc).__name__, exc), "rows": []
            }

        # 5. openjev-adaptive-think
        print("[step3] openjev-adaptive-think", flush=True)
        try:
            results["openjev-adaptive-think"] = _eval_runner_with_perm(
                adaptive_runner, items, perm_pair, multi_payloads
            )
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            results["openjev-adaptive-think"] = {
                "report": None, "error": "%s: %s" % (type(exc).__name__, exc), "rows": []
            }

        # 6. openjev-adaptive-think+dyncal (CPU 5-fold GroupKFold)
        print("[step3] openjev-adaptive-think+dyncal", flush=True)
        try:
            results["openjev-adaptive-think+dyncal"] = _apply_oof_calibration(
                results["openjev-adaptive-think"], DynamicTempCalibrator, perm_pair, multi_payloads
            )
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            results["openjev-adaptive-think+dyncal"] = {
                "report": None, "error": "%s: %s" % (type(exc).__name__, exc), "rows": []
            }
    finally:
        if owns_base:
            base_runner.unload()

    for v in results.values():
        v.pop("_perm_o", None)
        v.pop("_perm_s", None)
        v.pop("_multi_lat", None)
    return results


def render_step3_markdown(models):
    """Render Step 3 / competitor comparison table with per-benchmark acc, SelAcc@0.85, Escalation%, and Skipped."""
    def _fmt(v, digits=3, pct=False):
        if v is None:
            return "-"
        return ("%.1f%%" % (v * 100)) if pct else ("%.*f" % (digits, v))

    lines = [
        "| Model | Acc | DecideBench | S1MB | Belebele | Pair acc | SelAcc@0.85 | NLL | Brier | ECE | Order-flip | Escalation% | p50 ms | 8Q p50 ms | VRAM MB | Skipped |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, entry in models.items():
        rep = entry.get("report")
        if not rep:
            lines.append("| %s | ERROR: %s |" % (name, (entry.get("error") or "unknown")[:120]))
            continue
        o = rep["overall"]
        by_b = rep.get("by_benchmark", {})
        p = rep.get("permutation", {})
        sel85 = o.get("selective_accuracy", {}).get("0.85", {}).get("accuracy")
        esc = rep.get("adaptive_think", {}).get("escalation_rate")
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            name,
            _fmt(o.get("accuracy"), pct=True),
            _fmt(by_b.get("decidebench", {}).get("accuracy"), pct=True),
            _fmt(by_b.get("s1mb", {}).get("accuracy"), pct=True),
            _fmt(by_b.get("belebele", {}).get("accuracy"), pct=True),
            _fmt(rep.get("pair", {}).get("pair_accuracy"), pct=True),
            _fmt(sel85, pct=True),
            _fmt(o.get("nll")),
            _fmt(o.get("multiclass_brier_sum")),
            _fmt(o.get("top_label_ece_10_equal_width_bins")),
            _fmt(p.get("order_flip_rate"), pct=True),
            _fmt(esc, pct=True),
            _fmt(rep.get("latency_single", {}).get("p50_ms"), 0),
            _fmt(rep.get("latency_multi_q8", {}).get("p50_ms"), 0),
            _fmt(rep.get("peak_vram_mb"), 0),
            str(rep.get("skipped", 0)),
        ))
    benches = sorted({b for e in models.values() if e.get("report") for b in e["report"]["by_benchmark"]})
    if benches:
        lines += ["", "### Accuracy by benchmark", "", "| Model | " + " | ".join(benches) + " |",
                  "|---|" + "---:|" * len(benches)]
        for name, entry in models.items():
            rep = entry.get("report")
            if rep:
                lines.append("| %s | %s |" % (name, " | ".join(
                    _fmt(rep["by_benchmark"].get(b, {}).get("accuracy"), pct=True) +
                    " (n=%s)" % rep["by_benchmark"].get(b, {}).get("n", 0)
                    for b in benches)))
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="qwen3-4b-openjev")
    p.add_argument("--step2-ablation", action="store_true")
    p.add_argument("--step3-ablation", action="store_true")
    p.add_argument("--decidebench-limit", type=int, default=0)
    p.add_argument("--s1mb-limit", type=int, default=300)
    p.add_argument("--s1mb-configs", default=None)
    p.add_argument("--belebele-families", type=int, default=32)
    p.add_argument("--perm-limit", type=int, default=100)
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-md")
    p.add_argument("--merge", nargs="*")
    p.add_argument("--emit-stdout-json", action="store_true")
    args = p.parse_args(argv)

    if args.merge:
        out = {"models": {}, "data": {}}
        for path in args.merge:
            part = json.load(open(path, encoding="utf-8"))
            out["models"].update(part.get("models", {}))
            out["data"].update(part.get("data", {}))
    else:
        items, notes = load_items(args)
        perm_pair = bench_data.make_permutation_slice(items, args.perm_limit)
        multi_payloads = bench_data.make_multi_question_slice(items)
        out = {"models": {}, "data": notes}
        if args.step3_ablation:
            out["models"] = run_step3_ablation(items, perm_pair, multi_payloads)
        elif args.step2_ablation:
            out["models"] = run_step2_ablation(items, perm_pair, multi_payloads)
        else:
            for name in args.models.split(","):
                print("[model] %s" % name, flush=True)
                try:
                    out["models"][name] = run_model(name, items, perm_pair, multi_payloads)
                except Exception as exc:  # noqa: BLE001
                    traceback.print_exc()
                    out["models"][name] = {"report": None, "error": "%s: %s" % (type(exc).__name__, exc), "rows": []}
    json.dump(out, open(args.out_json, "w", encoding="utf-8"), ensure_ascii=False)
    md = render_step3_markdown(out["models"]) if getattr(args, "step3_ablation", False) else render_markdown_summary(out["models"])
    if args.out_md:
        open(args.out_md, "w", encoding="utf-8").write(md)
    print(md)
    if args.emit_stdout_json:
        slim = {"data": out["data"], "models": {k: {"report": v["report"], "error": v["error"]}
                                                for k, v in out["models"].items()}}
        print(BEGIN)
        print(json.dumps(slim, ensure_ascii=False))
        print(END)


if __name__ == "__main__":
    main()
