"""Unit tests for eval/calibrator.py."""

import math
import random
import time

from eval.calibrator import (
    DynamicTempCalibrator,
    GlobalTempCalibrator,
    evaluate_oof_calibration,
    extract_calibration_features,
    get_group_key,
    iter_group_kfold,
)
from eval.metrics import compute_calibration_metrics


def _softmax_dict(logits):
    m = max(logits.values())
    exps = {k: math.exp(v - m) for k, v in logits.items()}
    total = sum(exps.values())
    return {k: v / total for k, v in exps.items()}


def _make_overconfident_rows(n=200, seed=42):
    """Synthesize overconfident 4-option rows mimicking frozen Qwen3-4B."""
    rng = random.Random(seed)
    rows = []
    opts = ["A", "B", "C", "D"]
    for i in range(n):
        # 70% accuracy, yet raw logits have huge gap -> ~97% confidence
        is_correct = (i % 10) < 7
        top_idx = rng.randrange(4)
        exp_idx = top_idx if is_correct else (top_idx + 1) % 4
        logits = {}
        for j, k in enumerate(opts):
            if j == top_idx:
                logits[k] = 4.2 + rng.uniform(-0.3, 0.3)
            else:
                logits[k] = rng.uniform(-0.5, 0.5)
        probs = _softmax_dict(logits)
        rows.append(
            {
                "id": "decidebench:item_%d" % i,
                "pair_id": "decidebench:pair_%d" % (i // 2),
                "choice": opts[top_idx],
                "expected": opts[exp_idx],
                "probabilities": probs,
                "raw_logits": logits,
                "candidate_token_mass": 0.92,
                "input_tokens": 120 + (i % 50),
                "perm_tv_distance": rng.uniform(0.02, 0.12),
            }
        )
    return rows


def _make_heterogeneous_difficulty_rows(n=240, seed=7):
    """Easy items have small perm_tv & high accuracy; hard items have large perm_tv & low accuracy,
    yet both have similarly overconfident raw logits."""
    rng = random.Random(seed)
    rows = []
    opts = ["1", "2", "3", "4"]
    for i in range(n):
        hard = (i % 2 == 1)
        if hard:
            # 35% accurate, large perm_tv, smaller margin
            is_correct = rng.random() < 0.35
            perm_tv = rng.uniform(0.35, 0.65)
            gap = rng.uniform(2.2, 3.0)
        else:
            # 92% accurate, tiny perm_tv, larger margin
            is_correct = rng.random() < 0.92
            perm_tv = rng.uniform(0.01, 0.08)
            gap = rng.uniform(4.0, 5.5)

        top_idx = rng.randrange(4)
        exp_idx = top_idx if is_correct else (top_idx + 1) % 4
        logits = {
            k: (gap if j == top_idx else rng.uniform(-0.2, 0.2))
            for j, k in enumerate(opts)
        }
        probs = _softmax_dict(logits)
        group = "grp_%02d" % (i // 4)
        rows.append(
            {
                "id": "belebele:%s:en:zh" % group,
                "choice": opts[top_idx],
                "expected": opts[exp_idx],
                "probabilities": probs,
                "raw_logits": logits,
                "candidate_token_mass": 0.85 if hard else 0.98,
                "input_tokens": 250 if hard else 80,
                "perm_tv_distance": perm_tv,
            }
        )
    return rows


def test_extract_calibration_features_with_and_without_optional_fields():
    full_row = {
        "id": "x1",
        "probabilities": {"A": 0.8, "B": 0.2},
        "raw_logits": {"A": 3.5, "B": 1.0},
        "candidate_token_mass": 0.75,
        "input_tokens": 99,
        "perm_tv_distance": 0.22,
    }
    f_full = extract_calibration_features(full_row)
    assert set(f_full) == {"margin", "norm_entropy", "log_m", "cand_mass", "log_len", "perm_tv"}
    assert math.isclose(f_full["margin"], 2.5, rel_tol=1e-6)
    assert 0.0 < f_full["norm_entropy"] < 1.0
    assert math.isclose(f_full["log_m"], math.log(2.0), rel_tol=1e-6)
    assert math.isclose(f_full["cand_mass"], 0.75, rel_tol=1e-6)
    assert math.isclose(f_full["log_len"], math.log(100.0), rel_tol=1e-6)
    assert math.isclose(f_full["perm_tv"], 0.22, rel_tol=1e-6)

    minimal_row = {
        "id": "x2",
        "probabilities": {"A": 0.8, "B": 0.2},
    }
    f_min = extract_calibration_features(minimal_row)
    assert math.isclose(f_min["margin"], math.log(0.8 / 0.2), rel_tol=1e-6)
    assert f_min["cand_mass"] == 1.0
    assert f_min["log_len"] == 0.0
    assert f_min["perm_tv"] == 0.0


def test_global_and_dynamic_calibrators_reduce_ece_nll_brier_and_preserve_top1():
    rows = _make_overconfident_rows(n=200, seed=42)
    raw_metrics = compute_calibration_metrics(rows)
    assert raw_metrics["top_label_ece_10_equal_width_bins"] > 0.20

    for cal_cls in (GlobalTempCalibrator, DynamicTempCalibrator):
        cal = cal_cls().fit(rows)
        cal_rows = [cal.transform_row(r) for r in rows]
        cal_metrics = compute_calibration_metrics(cal_rows)

        assert cal_metrics["accuracy"] == raw_metrics["accuracy"]
        for orig, trans in zip(rows, cal_rows):
            assert trans["choice"] == orig["choice"]
            assert max(trans["probabilities"], key=trans["probabilities"].get) == orig["choice"]
            assert math.isclose(sum(trans["probabilities"].values()), 1.0, rel_tol=1e-6)

        assert cal_metrics["nll"] < raw_metrics["nll"]
        assert cal_metrics["multiclass_brier_sum"] < raw_metrics["multiclass_brier_sum"]
        assert cal_metrics["top_label_ece_10_equal_width_bins"] < 0.05


def test_calibrator_fallback_without_raw_logits():
    rows = _make_overconfident_rows(n=80, seed=11)
    no_logit_rows = []
    for r in rows:
        c = dict(r)
        c.pop("raw_logits", None)
        no_logit_rows.append(c)

    raw_m = compute_calibration_metrics(no_logit_rows)
    cal = DynamicTempCalibrator().fit(no_logit_rows)
    cal_rows = [cal.transform_row(r) for r in no_logit_rows]
    cal_m = compute_calibration_metrics(cal_rows)

    assert cal_m["accuracy"] == raw_m["accuracy"]
    assert cal_m["nll"] < raw_m["nll"]
    assert cal_m["top_label_ece_10_equal_width_bins"] < raw_m["top_label_ece_10_equal_width_bins"]


def test_dynamic_beats_global_on_heterogeneous_difficulty():
    rows = _make_heterogeneous_difficulty_rows(n=240, seed=7)
    g_res = evaluate_oof_calibration(rows, GlobalTempCalibrator, n_splits=5)
    d_res = evaluate_oof_calibration(rows, DynamicTempCalibrator, n_splits=5)

    g_m = compute_calibration_metrics(g_res["rows"])
    d_m = compute_calibration_metrics(d_res["rows"])

    assert d_m["accuracy"] == g_m["accuracy"]
    assert d_m["multiclass_brier_sum"] < g_m["multiclass_brier_sum"]
    assert d_m["top_label_ece_10_equal_width_bins"] < g_m["top_label_ece_10_equal_width_bins"]

    # Hard rows (odd indices, high perm_tv) should receive higher temperature than easy rows
    hard_temps = [r["temperature"] for i, r in enumerate(d_res["rows"]) if i % 2 == 1]
    easy_temps = [r["temperature"] for i, r in enumerate(d_res["rows"]) if i % 2 == 0]
    assert sum(hard_temps) / len(hard_temps) > sum(easy_temps) / len(easy_temps)
    assert all(0.5 <= r["temperature"] <= 25.0 for r in d_res["rows"])


def test_group_kfold_prevents_pair_and_belebele_leakage_and_is_fast():
    decide_rows = _make_overconfident_rows(n=100, seed=1)
    belebele_rows = _make_heterogeneous_difficulty_rows(n=120, seed=2)
    combined = decide_rows + belebele_rows

    for _, train_idx, val_idx in iter_group_kfold(combined, n_splits=5):
        train_groups = {get_group_key(combined[i], i) for i in train_idx}
        val_groups = {get_group_key(combined[i], i) for i in val_idx}
        assert train_groups.isdisjoint(val_groups)

        train_pairs = {combined[i]["pair_id"] for i in train_idx if combined[i].get("pair_id")}
        val_pairs = {combined[i]["pair_id"] for i in val_idx if combined[i].get("pair_id")}
        assert train_pairs.isdisjoint(val_pairs)

        train_bel = {
            combined[i]["id"].split(":")[1]
            for i in train_idx
            if combined[i]["id"].startswith("belebele:")
        }
        val_bel = {
            combined[i]["id"].split(":")[1]
            for i in val_idx
            if combined[i]["id"].startswith("belebele:")
        }
        assert train_bel.isdisjoint(val_bel)

    t0 = time.perf_counter()
    res = evaluate_oof_calibration(combined, DynamicTempCalibrator, n_splits=5)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0
    assert res["n_splits"] == 5
    assert len(res["rows"]) == len(combined)

    raw_m = compute_calibration_metrics(combined)
    oof_m = compute_calibration_metrics(res["rows"])
    assert oof_m["accuracy"] == raw_m["accuracy"]
    assert oof_m["nll"] < raw_m["nll"]
    assert oof_m["multiclass_brier_sum"] < raw_m["multiclass_brier_sum"]
    assert oof_m["top_label_ece_10_equal_width_bins"] < 0.05
