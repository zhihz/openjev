"""Metrics on normalized prediction rows.

A row is a dict with at least: id, expected (option id), choice (option id),
probabilities ({option id: p}), and optionally elapsed_ms, benchmark,
task_family, state_lang, query_lang, pair_id.
"""
import math
from collections import defaultdict

SELECTIVE_THRESHOLDS = (0.80, 0.85, 0.90, 0.95)


def _is_correct(row):
    return row["choice"] == row["expected"]


def compute_calibration_metrics(rows):
    """Accuracy, NLL, multiclass Brier (sum over options), 10-bin top-label ECE,
    plus selective accuracy at fixed confidence thresholds."""
    if not rows:
        return {"n": 0}
    n = len(rows)
    nll = brier = 0.0
    bins = defaultdict(list)
    correct = 0
    confidences = []
    for r in rows:
        ps = r["probabilities"]
        exp = r["expected"]
        if exp not in ps:
            raise ValueError("expected id %r not in probabilities" % (exp,))
        if any(not math.isfinite(p) or p < 0 or p > 1 + 1e-6 for p in ps.values()):
            raise ValueError("invalid probability vector")
        nll -= math.log(max(ps[exp], 1e-12))
        brier += sum((p - float(k == exp)) ** 2 for k, p in ps.items())
        top = max(ps, key=ps.get)
        conf = ps[top]
        ok = float(top == exp)
        correct += ok
        confidences.append((conf, ok))
        bins[min(int(conf * 10), 9)].append((conf, ok))
    ece = sum(abs(sum(c - y for c, y in pairs)) for pairs in bins.values()) / n
    selective = {}
    for t in SELECTIVE_THRESHOLDS:
        kept = [ok for c, ok in confidences if c >= t]
        selective[str(t)] = {"n": len(kept), "coverage": len(kept) / n,
                             "accuracy": (sum(kept) / len(kept)) if kept else None}
    return {"n": n, "accuracy": correct / n, "nll": nll / n,
            "multiclass_brier_sum": brier / n,
            "top_label_ece_10_equal_width_bins": ece,
            "bin_counts": {str(i): len(bins.get(i, [])) for i in range(10)},
            "selective_accuracy": selective}


def compute_pair_accuracy(rows):
    """Fraction of pair_id groups (size>=2) whose every item is correct."""
    groups = defaultdict(list)
    for r in rows:
        if r.get("pair_id"):
            groups[r["pair_id"]].append(_is_correct(r))
    full = [g for g in groups.values() if len(g) >= 2]
    if not full:
        return {"pairs": 0, "pair_accuracy": None}
    return {"pairs": len(full), "pair_accuracy": sum(all(g) for g in full) / len(full)}


def compute_permutation_sensitivity(orig_rows, shifted_rows):
    """Compare predictions on original vs cyclically shifted options (aligned by id)."""
    shifted = {r["id"]: r for r in shifted_rows}
    flips = tv = 0.0
    m = 0
    for r in orig_rows:
        s = shifted.get(r["id"])
        if s is None:
            continue
        m += 1
        flips += float(r["choice"] != s["choice"])
        keys = set(r["probabilities"]) | set(s["probabilities"])
        tv += 0.5 * sum(abs(r["probabilities"].get(k, 0.0) - s["probabilities"].get(k, 0.0)) for k in keys)
    if not m:
        return {"n": 0, "order_flip_rate": None, "mean_tv_distance": None}
    return {"n": m, "order_flip_rate": flips / m, "mean_tv_distance": tv / m}


def _percentile(values, q):
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def latency_summary(values_ms):
    if not values_ms:
        return {"n": 0}
    return {"n": len(values_ms), "p50_ms": _percentile(values_ms, .5),
            "p95_ms": _percentile(values_ms, .95), "mean_ms": sum(values_ms) / len(values_ms)}


def _group(rows, keyfn):
    out = defaultdict(list)
    for r in rows:
        out[keyfn(r)].append(r)
    return out


def _brief(rows):
    m = compute_calibration_metrics(rows)
    return {k: m[k] for k in ("n", "accuracy", "nll", "top_label_ece_10_equal_width_bins") if k in m}


def summarize_model_report(rows, perm_orig=None, perm_shifted=None, multi_q_latencies_ms=None,
                           peak_vram_mb=None, skipped=0):
    report = {"overall": compute_calibration_metrics(rows), "skipped": skipped,
              "pair": compute_pair_accuracy(rows),
              "by_benchmark": {k: _brief(v) for k, v in _group(rows, lambda r: r.get("benchmark", "?")).items()},
              "by_task_family": {k: _brief(v) for k, v in _group(
                  rows, lambda r: "%s/%s" % (r.get("benchmark", "?"), r.get("task_family", "?"))).items()},
              "by_language": {k: _brief(v) for k, v in _group(
                  rows, lambda r: "%s->%s" % (r.get("state_lang", "?"), r.get("query_lang", "?"))).items()},
              "latency_single": latency_summary([r["elapsed_ms"] for r in rows if "elapsed_ms" in r]),
              "peak_vram_mb": peak_vram_mb}
    if perm_orig is not None and perm_shifted is not None:
        report["permutation"] = compute_permutation_sensitivity(perm_orig, perm_shifted)
    if multi_q_latencies_ms:
        report["latency_multi_q8"] = latency_summary(multi_q_latencies_ms)
    return report


def _fmt(v, digits=3, pct=False):
    if v is None:
        return "-"
    return ("%.1f%%" % (v * 100)) if pct else ("%.*f" % (digits, v))


def render_markdown_summary(models):
    """models: {name: {"report": report|None, "error": str|None}}"""
    lines = ["| Model | Acc | Pair acc | NLL | Brier | ECE | Order-flip | TV dist | p50 ms | p95 ms | 8Q p50 ms | VRAM MB |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, entry in models.items():
        rep = entry.get("report")
        if not rep:
            lines.append("| %s | ERROR: %s |" % (name, (entry.get("error") or "unknown")[:120]))
            continue
        o, p = rep["overall"], rep.get("permutation", {})
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            name, _fmt(o.get("accuracy"), pct=True), _fmt(rep["pair"].get("pair_accuracy"), pct=True),
            _fmt(o.get("nll")), _fmt(o.get("multiclass_brier_sum")),
            _fmt(o.get("top_label_ece_10_equal_width_bins")),
            _fmt(p.get("order_flip_rate"), pct=True), _fmt(p.get("mean_tv_distance")),
            _fmt(rep["latency_single"].get("p50_ms"), 0), _fmt(rep["latency_single"].get("p95_ms"), 0),
            _fmt(rep.get("latency_multi_q8", {}).get("p50_ms"), 0), _fmt(rep.get("peak_vram_mb"), 0)))
    benches = sorted({b for e in models.values() if e.get("report") for b in e["report"]["by_benchmark"]})
    if benches:
        lines += ["", "### Accuracy by benchmark", "", "| Model | " + " | ".join(benches) + " |",
                  "|---|" + "---:|" * len(benches)]
        for name, entry in models.items():
            rep = entry.get("report")
            if rep:
                lines.append("| %s | %s |" % (name, " | ".join(
                    _fmt(rep["by_benchmark"].get(b, {}).get("accuracy"), pct=True) + " (n=%s)" % rep["by_benchmark"].get(b, {}).get("n", 0)
                    for b in benches)))
    return "\n".join(lines) + "\n"
