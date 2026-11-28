"""Unit tests for eval/debias.py using synthetic position-biased mock runners."""
import math
import pytest

from eval.debias import (
    DebiasedRunner,
    apply_prior_debias,
    cyclic_shift_options,
    estimate_position_prior,
    fuse_probability_dicts,
)
from eval.metrics import compute_permutation_sensitivity
from eval.runners import BaseRunner


def _softmax(logits):
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


class PositionBiasedMockRunner(BaseRunner):
    """Synthetic runner whose logits equal true_logits[option_id] + pos_bias[pos]."""
    name = "mock-biased"

    def __init__(self, true_logits_by_item, pos_bias_by_m, with_shared_pair=False):
        self.true_logits_by_item = true_logits_by_item
        self.pos_bias_by_m = pos_bias_by_m
        self.calls = []
        self.pair_calls = 0
        self.load_calls = 0
        self.model = object()  # already loaded
        if with_shared_pair:
            self.predict_pair_shared_prefix = self._predict_pair_shared_prefix

    def load(self):
        self.load_calls += 1

    def predict_one(self, item, canonical_sort=True):
        # Never read item["expected"]
        self.calls.append((item["id"], canonical_sort))
        opts = (
            sorted(item["options"], key=lambda o: o["description"])
            if canonical_sort else list(item["options"])
        )
        m = len(opts)
        bias = self.pos_bias_by_m[m]
        true_logits = self.true_logits_by_item[item["id"]]
        logits = [true_logits[o["id"]] + bias[pos] for pos, o in enumerate(opts)]
        ps = _softmax(logits)
        probs = {o["id"]: p for o, p in zip(opts, ps)}
        return {"choice": max(probs, key=probs.get), "probabilities": probs, "elapsed_ms": 1.0}

    def _predict_pair_shared_prefix(self, item_a, item_b, canonical_sort=False):
        self.pair_calls += 1
        return (
            self.predict_one(item_a, canonical_sort=canonical_sort),
            self.predict_one(item_b, canonical_sort=canonical_sort),
        )

    def predict_multi(self, state, questions):
        return {"elapsed_ms": 2.5, "n": len(questions)}


def _make_items(n=12, m=4):
    items = []
    logits_map = {}
    for i in range(n):
        iid = "item-%d" % i
        opts = [{"id": "opt_%d" % j, "description": "desc_%d_%d" % (i, j)} for j in range(m)]
        # Close competition so position bias causes order flips without debiasing
        base = [0.2 * ((j + i) % m) for j in range(m)]
        logits_map[iid] = {opts[j]["id"]: base[j] for j in range(m)}
        # Intentionally omit "expected" on some items or set a dummy to prove it's unused
        items.append({
            "id": iid,
            "state": "ctx %d" % i,
            "question": "q %d" % i,
            "options": opts,
            "expected": opts[0]["id"],
        })
    return items, logits_map


def test_cyclic_shift_options():
    opts = [{"id": "a"}, {"id": "b"}, {"id": "c"}, {"id": "d"}]
    assert [o["id"] for o in cyclic_shift_options(opts)] == ["c", "d", "a", "b"]
    assert [o["id"] for o in cyclic_shift_options(opts, shift=1)] == ["b", "c", "d", "a"]
    assert [o["id"] for o in cyclic_shift_options([{"id": "x"}, {"id": "y"}])] == ["y", "x"]
    assert [o["id"] for o in cyclic_shift_options([{"id": "x"}])] == ["x"]


def test_fuse_probability_dicts_simplex_and_alignment():
    d1 = {"a": 0.8, "b": 0.2}
    d2 = {"b": 0.8, "a": 0.2}
    fused = fuse_probability_dicts([d1, d2])
    assert math.isclose(sum(fused.values()), 1.0, rel_tol=1e-9)
    assert math.isclose(fused["a"], 0.5, rel_tol=1e-6)
    assert math.isclose(fused["b"], 0.5, rel_tol=1e-6)


def test_cyclic2_eliminates_order_flips_on_2_and_4_options():
    # 2-option asymmetric bias + 4-option symmetric primacy/recency bias
    items2, logits2 = _make_items(n=10, m=2)
    bias2 = {2: [1.5, -0.5]}
    base2 = PositionBiasedMockRunner(logits2, bias2)

    orig_rows2 = [dict(it, **base2.predict_one(it, canonical_sort=False)) for it in items2]
    shifted_items2 = [dict(it, options=it["options"][1:] + it["options"][:1]) for it in items2]
    shift_rows2 = [dict(it, **base2.predict_one(it, canonical_sort=False)) for it in shifted_items2]
    assert compute_permutation_sensitivity(orig_rows2, shift_rows2)["order_flip_rate"] > 0.0

    cyc2 = DebiasedRunner(base2, mode="cyclic2")
    cyc_orig2 = [dict(it, **cyc2.predict_one(it, canonical_sort=False)) for it in items2]
    cyc_shift2 = [dict(it, **cyc2.predict_one(it, canonical_sort=False)) for it in shifted_items2]
    sens2 = compute_permutation_sensitivity(cyc_orig2, cyc_shift2)
    assert sens2["order_flip_rate"] == 0.0
    assert math.isclose(sens2["mean_tv_distance"], 0.0, abs_tol=1e-9)

    # 4-option symmetric primacy+recency bias: cyclic2 pairs (0,2) and (1,3) have identical sum
    items4, logits4 = _make_items(n=10, m=4)
    bias4 = {4: [1.2, -0.4, -0.4, 1.2]}
    base4 = PositionBiasedMockRunner(logits4, bias4)
    cyc4 = DebiasedRunner(base4, mode="cyclic2")
    shifted_items4 = [dict(it, options=it["options"][1:] + it["options"][:1]) for it in items4]
    cyc_orig4 = [dict(it, **cyc4.predict_one(it, canonical_sort=False)) for it in items4]
    cyc_shift4 = [dict(it, **cyc4.predict_one(it, canonical_sort=False)) for it in shifted_items4]
    sens4 = compute_permutation_sensitivity(cyc_orig4, cyc_shift4)
    assert sens4["order_flip_rate"] == 0.0


def test_fit_prior_and_apply_prior_debias_recovers_unbiased_probs():
    items, logits_map = _make_items(n=8, m=4)
    # Strong asymmetric position bias
    bias = {4: [2.0, -0.8, 0.5, -1.2]}
    base = PositionBiasedMockRunner(logits_map, bias)
    runner = DebiasedRunner(base, mode="pride")

    # Remove expected labels completely to prove fit_prior never uses them
    unlabeled_items = [{k: v for k, v in it.items() if k != "expected"} for it in items]
    priors = runner.fit_prior(unlabeled_items, max_per_m=6)
    expected_prior = _softmax(bias[4])
    for got, exp in zip(priors[4], expected_prior):
        assert math.isclose(got, exp, rel_tol=1e-6, abs_tol=1e-6)

    # Verify debiased predictions match true unbiased softmax probabilities
    for it in items:
        pred = runner.predict_one(it, canonical_sort=False)
        assert math.isclose(sum(pred["probabilities"].values()), 1.0, rel_tol=1e-9)
        true_ps = _softmax([logits_map[it["id"]][o["id"]] for o in it["options"]])
        for o, tp in zip(it["options"], true_ps):
            assert math.isclose(pred["probabilities"][o["id"]], tp, rel_tol=1e-6, abs_tol=1e-6)
        # Also verify order invariance under pride on arbitrary shift
        shifted = dict(it, options=it["options"][1:] + it["options"][:1])
        pred_s = runner.predict_one(shifted, canonical_sort=False)
        assert pred_s["choice"] == pred["choice"]


def test_pride_cyclic2_alignment_simplex_and_shared_prefix_hook():
    items, logits_map = _make_items(n=6, m=4)
    bias = {4: [1.8, -0.7, 0.3, -1.1]}
    base = PositionBiasedMockRunner(logits_map, bias, with_shared_pair=True)
    runner = DebiasedRunner(base, mode="pride+cyclic2")
    runner.load()
    assert base.load_calls == 0  # does not reload an already-loaded runner

    runner.fit_prior(items, max_per_m=4)
    shifted_items = [dict(it, options=it["options"][1:] + it["options"][:1]) for it in items]

    orig_preds = [dict(it, **runner.predict_one(it, canonical_sort=False)) for it in items]
    shift_preds = [dict(it, **runner.predict_one(it, canonical_sort=False)) for it in shifted_items]
    assert base.pair_calls == len(items) * 2

    for p in orig_preds + shift_preds:
        assert math.isclose(sum(p["probabilities"].values()), 1.0, rel_tol=1e-9)
        assert all(0.0 < v < 1.0 for v in p["probabilities"].values())

    sens = compute_permutation_sensitivity(orig_preds, shift_preds)
    assert sens["order_flip_rate"] == 0.0
    assert math.isclose(sens["mean_tv_distance"], 0.0, abs_tol=1e-6)

    # predict_multi delegates to base_runner
    assert runner.predict_multi("ctx", items[:3]) == {"elapsed_ms": 2.5, "n": 3}


def test_direct_math_helpers_validation():
    with pytest.raises(ValueError):
        fuse_probability_dicts([])
    with pytest.raises(ValueError):
        estimate_position_prior([])
    with pytest.raises(ValueError):
        estimate_position_prior([[0.5, 0.5], [0.3, 0.3, 0.4]])
    with pytest.raises(ValueError):
        apply_prior_debias([0.5, 0.5], [0.3, 0.3, 0.4])
    with pytest.raises(ValueError):
        DebiasedRunner(PositionBiasedMockRunner({}, {}), mode="invalid")
