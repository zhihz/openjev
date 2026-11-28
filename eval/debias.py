"""Zero-training permutation debiasing and PriDe prior calibration.

Pure-Python, torch-free mathematical utilities and a BaseRunner wrapper
(`DebiasedRunner`) supporting:
  - "pride": unlabeled cyclic-permutation position prior calibration (ICLR 2024)
  - "cyclic2": 2-pass cyclic option shift + log-probability geometric-mean fusion
  - "pride+cyclic2": PriDe debiasing on each cyclic pass followed by fusion
"""
import math
import time
from collections import defaultdict

from .runners import BaseRunner

VALID_MODES = ("pride", "cyclic2", "pride+cyclic2")


def cyclic_shift_options(options, shift=None):
    """Return a cyclically shifted copy of `options`.

    Defaults to `max(1, len(options) // 2)` for maximum position separation.
    """
    opts = list(options)
    n = len(opts)
    if n <= 1:
        return opts
    if shift is None:
        shift = max(1, n // 2)
    k = shift % n
    return opts[k:] + opts[:k]


def _log_softmax_normalize(log_scores):
    """Normalize a mapping or sequence of log-scores into probabilities summing to 1."""
    if isinstance(log_scores, dict):
        if not log_scores:
            raise ValueError("log_scores must be non-empty")
        m = max(log_scores.values())
        unnorm = {k: math.exp(v - m) for k, v in log_scores.items()}
        total = sum(unnorm.values())
        return {k: v / total for k, v in unnorm.items()}
    if not log_scores:
        raise ValueError("log_scores must be non-empty")
    m = max(log_scores)
    unnorm = [math.exp(v - m) for v in log_scores]
    total = sum(unnorm)
    return [v / total for v in unnorm]


def fuse_probability_dicts(prob_dicts, eps=1e-12):
    """Geometric-mean fusion in log-probability space aligned by option `id`.

    Returns a newly normalized `{id: p}` dict summing to 1.0.
    """
    if not prob_dicts:
        raise ValueError("prob_dicts must be non-empty")
    keys = list(prob_dicts[0].keys())
    for d in prob_dicts[1:]:
        for k in d:
            if k not in prob_dicts[0]:
                keys.append(k)
    if not keys:
        raise ValueError("probability dicts must be non-empty")
    n = float(len(prob_dicts))
    mean_logs = {
        k: sum(math.log(max(float(d.get(k, 0.0)), eps)) for d in prob_dicts) / n
        for k in keys
    }
    return _log_softmax_normalize(mean_logs)


def estimate_position_prior(prob_lists_by_pos, eps=1e-12):
    """Estimate position prior P_prior(i) from position-ordered probability vectors.

    Each element of `prob_lists_by_pos` is a sequence of length M ordered by
    display position `0..M-1` (typically collected across cyclic permutations
    of unlabeled calibration items).
    """
    if not prob_lists_by_pos:
        raise ValueError("prob_lists_by_pos must be non-empty")
    m = len(prob_lists_by_pos[0])
    if m == 0:
        raise ValueError("probability vectors must be non-empty")
    for vec in prob_lists_by_pos:
        if len(vec) != m:
            raise ValueError("inconsistent option count: expected %d, got %d" % (m, len(vec)))
    n = float(len(prob_lists_by_pos))
    mean_logs = [
        sum(math.log(max(float(vec[pos]), eps)) for vec in prob_lists_by_pos) / n
        for pos in range(m)
    ]
    return _log_softmax_normalize(mean_logs)


def apply_prior_debias(probs_by_pos, prior, eps=1e-12):
    """Subtract log(prior) from log(probs_by_pos) and re-normalize."""
    if not probs_by_pos:
        raise ValueError("probs_by_pos must be non-empty")
    if len(probs_by_pos) != len(prior):
        raise ValueError("length mismatch: %d probs vs %d prior" % (len(probs_by_pos), len(prior)))
    adjusted = [
        math.log(max(float(p), eps)) - math.log(max(float(pr), eps))
        for p, pr in zip(probs_by_pos, prior)
    ]
    return _log_softmax_normalize(adjusted)


class DebiasedRunner(BaseRunner):
    """Zero-training debiasing wrapper around any BaseRunner."""

    def __init__(self, base_runner, mode="pride+cyclic2", name=None):
        if mode not in VALID_MODES:
            raise ValueError("unsupported mode %r; expected one of %s" % (mode, VALID_MODES))
        self.base_runner = base_runner
        self.mode = mode
        base_name = getattr(base_runner, "name", "runner")
        self.name = name or ("%s-%s" % (base_name, mode.replace("+", "-")))
        self.priors = {}

    def _is_base_loaded(self):
        return any(
            getattr(self.base_runner, attr, None) is not None
            for attr in ("model", "clf", "proc")
        )

    def load(self):
        if not self._is_base_loaded():
            self.base_runner.load()

    def unload(self):
        self.base_runner.unload()

    def peak_vram_mb(self):
        return self.base_runner.peak_vram_mb()

    def fit_prior(self, items, max_per_m=16, canonical_sort=True):
        """Calibrate position priors per candidate-count M on unlabeled items.

        Uses all M cyclic permutations per calibration item and never reads
        ground-truth `expected` labels.
        """
        grouped = defaultdict(list)
        for it in items:
            m = len(it["options"])
            if m >= 2 and len(grouped[m]) < max_per_m:
                grouped[m].append(it)

        priors = {}
        for m, subset in grouped.items():
            prob_vecs = []
            for it in subset:
                base_opts = (
                    sorted(it["options"], key=lambda o: o["description"])
                    if canonical_sort else list(it["options"])
                )
                # Strip ground-truth label so calibration is strictly unlabeled.
                unlabeled = {k: v for k, v in it.items() if k != "expected"}
                for shift in range(m):
                    perm_opts = cyclic_shift_options(base_opts, shift=shift)
                    perm_item = dict(unlabeled, options=perm_opts)
                    pred = self.base_runner.predict_one(perm_item, canonical_sort=False)
                    prob_vecs.append([pred["probabilities"][o["id"]] for o in perm_opts])
            priors[m] = estimate_position_prior(prob_vecs)
        self.priors = priors
        return priors

    def _debias_dict(self, probs_dict, ordered_opts):
        m = len(ordered_opts)
        prior = self.priors.get(m)
        if prior is None:
            return fuse_probability_dicts([probs_dict])
        probs_by_pos = [probs_dict[o["id"]] for o in ordered_opts]
        debiased = apply_prior_debias(probs_by_pos, prior)
        return {o["id"]: p for o, p in zip(ordered_opts, debiased)}

    def _predict_pair(self, item_a, item_b):
        if hasattr(self.base_runner, "predict_pair_shared_prefix"):
            return self.base_runner.predict_pair_shared_prefix(item_a, item_b, canonical_sort=False)
        return (
            self.base_runner.predict_one(item_a, canonical_sort=False),
            self.base_runner.predict_one(item_b, canonical_sort=False),
        )

    def predict_one(self, item, canonical_sort=True):
        start = time.perf_counter()
        opts = (
            sorted(item["options"], key=lambda o: o["description"])
            if canonical_sort else list(item["options"])
        )
        item_a = dict(item, options=opts)

        if self.mode == "pride":
            pred = self.base_runner.predict_one(item_a, canonical_sort=False)
            probs = self._debias_dict(pred["probabilities"], opts)
            cand_mass = pred.get("candidate_token_mass")
            in_tokens = pred.get("input_tokens")
            perm_tv = 0.0
        else:
            opts_b = cyclic_shift_options(opts)
            item_b = dict(item, options=opts_b)
            pred_a, pred_b = self._predict_pair(item_a, item_b)
            pa, pb = pred_a["probabilities"], pred_b["probabilities"]
            perm_tv = 0.5 * sum(abs(pa.get(k, 0.0) - pb.get(k, 0.0)) for k in set(pa) | set(pb))
            ma, mb = pred_a.get("candidate_token_mass"), pred_b.get("candidate_token_mass")
            cand_mass = (0.5 * (ma + mb)) if (ma is not None and mb is not None) else (ma if ma is not None else mb)
            ta, tb = pred_a.get("input_tokens"), pred_b.get("input_tokens")
            in_tokens = max(ta, tb) if (ta is not None and tb is not None) else (ta if ta is not None else tb)
            if self.mode == "cyclic2":
                probs = fuse_probability_dicts([pa, pb])
            else:  # "pride+cyclic2"
                probs_a = self._debias_dict(pa, opts)
                probs_b = self._debias_dict(pb, opts_b)
                probs = fuse_probability_dicts([probs_a, probs_b])

        elapsed_ms = (time.perf_counter() - start) * 1000
        raw_logits = {k: math.log(max(float(v), 1e-12)) for k, v in probs.items()}
        out = {
            "choice": max(probs, key=probs.get),
            "probabilities": probs,
            "elapsed_ms": elapsed_ms,
            "raw_logits": raw_logits,
            "perm_tv_distance": perm_tv,
        }
        if cand_mass is not None:
            out["candidate_token_mass"] = float(cand_mass)
        if in_tokens is not None:
            out["input_tokens"] = int(in_tokens)
        return out

    def predict_multi(self, state, questions):
        return self.base_runner.predict_multi(state, questions)
