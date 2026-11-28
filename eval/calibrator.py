"""Zero-LLM-training, pure-Python feature-aware dynamic temperature calibrators.

Supports:
  - `extract_calibration_features(row)`: 6 uncertainty/difficulty features with
    safe fallbacks when optional diagnostic fields are absent.
  - `GlobalTempCalibrator`: 1-parameter global temperature `T > 0` minimizing
    `NLL + brier_weight * Brier`.
  - `DynamicTempCalibrator`: feature-aware dynamic temperature head
    `T(x) = clip(exp(w * x_norm + b), 0.5, 25.0)` with L2 regularization,
    minimizing `NLL + brier_weight * Brier`.
  - `evaluate_oof_calibration(rows, calibrator_cls, n_splits=5, **kwargs)`:
    strict Group K-Fold out-of-fold calibration grouped by `pair_id`,
    `belebele:<group>:`, or `id`, guaranteeing zero data leakage.

Pure Python (standard library `math` / `time` only) so it runs identically in
minimal Python environments and Colab without torch/scipy.
"""

import math
import time
from collections import defaultdict

FEATURE_NAMES = (
    "margin",
    "norm_entropy",
    "log_m",
    "cand_mass",
    "log_len",
    "perm_tv",
)

MIN_TEMP = 0.5
MAX_TEMP = 25.0
_EPS = 1e-12


def _safe_float(val, default):
    if val is None:
        return float(default)
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float(default)
    return f if math.isfinite(f) else float(default)


def _normalized_probs(row):
    probs = row.get("probabilities") or {}
    if not probs:
        raise ValueError("row missing non-empty 'probabilities'")
    cleaned = {}
    total = 0.0
    for k, v in probs.items():
        p = max(_safe_float(v, 0.0), 0.0)
        cleaned[k] = p
        total += p
    if total <= 0.0:
        n = float(len(cleaned))
        return {k: 1.0 / n for k in cleaned}
    return {k: v / total for k, v in cleaned.items()}


def _row_logits(row):
    """Extract ordered option keys, logit vector, and target index (if present)."""
    probs = _normalized_probs(row)
    keys = list(probs.keys())
    raw_logits = row.get("raw_logits")
    if isinstance(raw_logits, dict) and all(k in raw_logits for k in keys):
        logits = [_safe_float(raw_logits[k], -30.0) for k in keys]
    else:
        logits = [math.log(max(probs[k], _EPS)) for k in keys]
    expected = row.get("expected")
    target_idx = keys.index(expected) if expected in keys else None
    return keys, logits, target_idx


def _softmax(logits, temp=1.0):
    inv_t = 1.0 / temp
    scaled = [z * inv_t for z in logits]
    m = max(scaled)
    exps = [math.exp(s - m) for s in scaled]
    total = sum(exps)
    return [e / total for e in exps]


def extract_calibration_features(row):
    """Extract 6 calibration features from a prediction row with safe fallbacks."""
    probs = _normalized_probs(row)
    m = len(probs)
    raw_logits = row.get("raw_logits")
    if isinstance(raw_logits, dict) and len(raw_logits) >= 2:
        vals = sorted((_safe_float(v, -30.0) for v in raw_logits.values()), reverse=True)
        margin = vals[0] - vals[1]
    elif m >= 2:
        pvals = sorted((max(p, _EPS) for p in probs.values()), reverse=True)
        margin = math.log(pvals[0] / pvals[1])
    else:
        margin = 0.0

    if m <= 1:
        norm_entropy = 0.0
    else:
        entropy = -sum(p * math.log(max(p, _EPS)) for p in probs.values() if p > 0.0)
        norm_entropy = max(0.0, min(1.0, entropy / math.log(float(m))))

    log_m = math.log(float(max(m, 1)))
    cand_mass = _safe_float(row.get("candidate_token_mass"), 1.0)
    input_tokens = max(0.0, _safe_float(row.get("input_tokens"), 0.0))
    log_len = math.log1p(input_tokens)
    perm_tv = max(0.0, _safe_float(row.get("perm_tv_distance"), 0.0))

    return {
        "margin": margin,
        "norm_entropy": norm_entropy,
        "log_m": log_m,
        "cand_mass": cand_mass,
        "log_len": log_len,
        "perm_tv": perm_tv,
    }


def _feature_vector(row):
    feats = extract_calibration_features(row)
    return [feats[name] for name in FEATURE_NAMES]


def _sample_loss_and_grad_s(logits, target_idx, s, brier_weight):
    """Return (loss, d_loss/d_s) for a single row where T = exp(s)."""
    temp = math.exp(s)
    probs = _softmax(logits, temp)
    p_y = max(probs[target_idx], _EPS)
    nll = -math.log(p_y)

    brier = 0.0
    for j, p in enumerate(probs):
        err = p - (1.0 if j == target_idx else 0.0)
        brier += err * err

    loss = nll + brier_weight * brier

    # u_j = z_j * exp(-s); d(u_j)/d(s) = -u_j
    # d(NLL)/d(u_j) = p_j - e_j
    # d(Brier)/d(u_j) = 2 * p_j * ((p_j - e_j) - sum_k p_k * (p_k - e_k))
    dot_p_err = 0.0
    if brier_weight != 0.0:
        for j, p in enumerate(probs):
            err = p - (1.0 if j == target_idx else 0.0)
            dot_p_err += p * err

    inv_t = 1.0 / temp
    grad_s = 0.0
    for j, (z, p) in enumerate(zip(logits, probs)):
        err = p - (1.0 if j == target_idx else 0.0)
        g_u = err
        if brier_weight != 0.0:
            g_u += brier_weight * 2.0 * p * (err - dot_p_err)
        grad_s -= g_u * (z * inv_t)

    return loss, grad_s


def _lbfgs_minimize(fn_grad, x0, max_iter=80, m_hist=7, gtol=1e-6):
    """Pure-Python L-BFGS with Armijo backtracking line search."""
    x = list(x0)
    n = len(x)
    loss, g = fn_grad(x)
    s_hist = []
    y_hist = []
    rho_hist = []

    for _ in range(max_iter):
        g_norm = math.sqrt(sum(v * v for v in g))
        if g_norm <= gtol:
            break

        # Two-loop recursion
        q = list(g)
        alphas = [0.0] * len(s_hist)
        for i in range(len(s_hist) - 1, -1, -1):
            alpha = rho_hist[i] * sum(s_hist[i][k] * q[k] for k in range(n))
            alphas[i] = alpha
            for k in range(n):
                q[k] -= alpha * y_hist[i][k]

        if y_hist:
            sy = sum(s_hist[-1][k] * y_hist[-1][k] for k in range(n))
            yy = sum(y_hist[-1][k] * y_hist[-1][k] for k in range(n))
            gamma = sy / yy if yy > 1e-16 else 1.0
        else:
            gamma = 1.0

        r = [gamma * q[k] for k in range(n)]
        for i in range(len(s_hist)):
            beta = rho_hist[i] * sum(y_hist[i][k] * r[k] for k in range(n))
            diff = alphas[i] - beta
            for k in range(n):
                r[k] += s_hist[i][k] * diff

        d = [-r[k] for k in range(n)]
        dg = sum(g[k] * d[k] for k in range(n))
        if dg >= 0.0:
            d = [-g[k] for k in range(n)]
            dg = -sum(g[k] * g[k] for k in range(n))

        # Armijo backtracking line search
        step = 1.0
        accepted = False
        x_new = x
        loss_new = loss
        g_new = g
        for _ in range(25):
            cand = [x[k] + step * d[k] for k in range(n)]
            cand_loss, cand_g = fn_grad(cand)
            if math.isfinite(cand_loss) and cand_loss <= loss + 1e-4 * step * dg:
                x_new, loss_new, g_new = cand, cand_loss, cand_g
                accepted = True
                break
            step *= 0.5

        if not accepted:
            break

        s_vec = [x_new[k] - x[k] for k in range(n)]
        y_vec = [g_new[k] - g[k] for k in range(n)]
        sy = sum(s_vec[k] * y_vec[k] for k in range(n))
        if sy > 1e-12:
            if len(s_hist) >= m_hist:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
            s_hist.append(s_vec)
            y_hist.append(y_vec)
            rho_hist.append(1.0 / sy)

        x, loss, g = x_new, loss_new, g_new
        if math.sqrt(sum(v * v for v in s_vec)) < 1e-9:
            break

    return x


def _apply_temperature(row, temp):
    """Return a calibrated copy of `row` using temperature `temp`, preserving Top-1."""
    keys, logits, _ = _row_logits(row)
    probs_list = _softmax(logits, temp)
    probs_dict = dict(zip(keys, probs_list))
    orig_choice = row.get("choice")
    if orig_choice in probs_dict:
        choice = orig_choice
    else:
        choice = max(probs_dict, key=probs_dict.get)
    out = dict(row)
    out["probabilities"] = probs_dict
    out["choice"] = choice
    out["temperature"] = float(temp)
    return out


class GlobalTempCalibrator:
    """1-parameter global temperature scaling minimizing NLL + brier_weight * Brier."""

    def __init__(self, brier_weight=0.5, min_temp=0.05, max_temp=50.0):
        self.brier_weight = float(brier_weight)
        self.min_temp = float(min_temp)
        self.max_temp = float(max_temp)
        self.temperature_ = 1.0

    def fit(self, rows):
        data = []
        for r in rows:
            _, logits, target_idx = _row_logits(r)
            if target_idx is None:
                raise ValueError("training row missing valid 'expected' label")
            data.append((logits, target_idx))
        if not data:
            raise ValueError("fit() requires at least 1 row")

        s_lo = math.log(self.min_temp)
        s_hi = math.log(self.max_temp)
        n = float(len(data))
        bw = self.brier_weight

        def eval_s(s):
            s_clamped = min(max(s, s_lo), s_hi)
            total = 0.0
            for logits, target_idx in data:
                loss, _ = _sample_loss_and_grad_s(logits, target_idx, s_clamped, bw)
                total += loss
            return total / n

        # Coarse grid + golden-section search in 1D guarantees global optimum
        grid_n = 24
        best_s = 0.0
        best_val = float("inf")
        for i in range(grid_n + 1):
            s = s_lo + (s_hi - s_lo) * (i / float(grid_n))
            val = eval_s(s)
            if val < best_val:
                best_val = val
                best_s = s

        step = (s_hi - s_lo) / float(grid_n)
        a = max(s_lo, best_s - step)
        b = min(s_hi, best_s + step)
        phi = (math.sqrt(5.0) - 1.0) / 2.0
        c = b - phi * (b - a)
        d = a + phi * (b - a)
        fc = eval_s(c)
        fd = eval_s(d)
        for _ in range(35):
            if abs(b - a) < 1e-6:
                break
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - phi * (b - a)
                fc = eval_s(c)
            else:
                a, c, fc = c, d, fd
                d = a + phi * (b - a)
                fd = eval_s(d)

        opt_s = 0.5 * (a + b)
        self.temperature_ = math.exp(min(max(opt_s, s_lo), s_hi))
        return self

    def predict_temperature(self, row):
        return self.temperature_

    def transform_row(self, row):
        return _apply_temperature(row, self.temperature_)


class DynamicTempCalibrator:
    """Feature-aware dynamic temperature calibrator.

    Predicts `T(x) = clip(exp(w · x_norm + b), 0.5, 25.0)` with L2 regularization
    on `w`, minimizing `NLL + brier_weight * Brier`.
    """

    def __init__(self, brier_weight=0.5, l2_reg=0.2, min_temp=MIN_TEMP, max_temp=MAX_TEMP):
        self.brier_weight = float(brier_weight)
        self.l2_reg = float(l2_reg)
        self.min_temp = float(min_temp)
        self.max_temp = float(max_temp)
        self.weights_ = [0.0] * len(FEATURE_NAMES)
        self.bias_ = 0.0
        self.feature_mean_ = [0.0] * len(FEATURE_NAMES)
        self.feature_std_ = [1.0] * len(FEATURE_NAMES)

    def _normalize(self, vec):
        return [
            (v - m) / s
            for v, m, s in zip(vec, self.feature_mean_, self.feature_std_)
        ]

    def fit(self, rows):
        if not rows:
            raise ValueError("fit() requires at least 1 row")

        raw_feats = []
        data = []
        for r in rows:
            _, logits, target_idx = _row_logits(r)
            if target_idx is None:
                raise ValueError("training row missing valid 'expected' label")
            raw_feats.append(_feature_vector(r))
            data.append((logits, target_idx))

        n = float(len(data))
        d_feat = len(FEATURE_NAMES)
        means = [sum(f[j] for f in raw_feats) / n for j in range(d_feat)]
        stds = []
        for j in range(d_feat):
            var = sum((f[j] - means[j]) ** 2 for f in raw_feats) / n
            sd = math.sqrt(var)
            stds.append(sd if sd > 1e-8 else 1.0)
        self.feature_mean_ = means
        self.feature_std_ = stds
        norm_feats = [self._normalize(f) for f in raw_feats]

        # Warm-start bias at global optimal temperature
        global_cal = GlobalTempCalibrator(
            brier_weight=self.brier_weight,
            min_temp=self.min_temp,
            max_temp=self.max_temp,
        ).fit(rows)
        s_lo = math.log(self.min_temp)
        s_hi = math.log(self.max_temp)
        b0 = min(max(math.log(global_cal.temperature_), s_lo), s_hi)

        bw = self.brier_weight
        l2 = self.l2_reg

        def fn_grad(params):
            w = params[:d_feat]
            b = params[d_feat]
            total_loss = 0.0
            grad_w = [0.0] * d_feat
            grad_b = 0.0
            for (logits, target_idx), x in zip(data, norm_feats):
                s_raw = b + sum(wj * xj for wj, xj in zip(w, x))
                if s_raw <= s_lo:
                    s = s_lo
                    active = False
                elif s_raw >= s_hi:
                    s = s_hi
                    active = False
                else:
                    s = s_raw
                    active = True

                loss_i, gs_i = _sample_loss_and_grad_s(logits, target_idx, s, bw)
                total_loss += loss_i
                if active:
                    grad_b += gs_i
                    for j in range(d_feat):
                        grad_w[j] += gs_i * x[j]

            avg_loss = total_loss / n + 0.5 * l2 * sum(wj * wj for wj in w)
            grad = [grad_w[j] / n + l2 * w[j] for j in range(d_feat)]
            grad.append(grad_b / n)
            return avg_loss, grad

        opt = _lbfgs_minimize(fn_grad, [0.0] * d_feat + [b0], max_iter=80)
        self.weights_ = opt[:d_feat]
        self.bias_ = opt[d_feat]
        return self

    def predict_temperature(self, row):
        x = self._normalize(_feature_vector(row))
        s = self.bias_ + sum(w * xj for w, xj in zip(self.weights_, x))
        s = min(max(s, math.log(self.min_temp)), math.log(self.max_temp))
        return math.exp(s)

    def transform_row(self, row):
        temp = self.predict_temperature(row)
        return _apply_temperature(row, temp)


def get_group_key(row, idx=0):
    """Return strict leakage-free group key for Group K-Fold.

    Groups by `pair_id` (DecideBench contrastive pairs), else `belebele:<group>:`
    passage family, else individual `id`.
    """
    pair_id = row.get("pair_id")
    if pair_id:
        return ("pair", str(pair_id))
    row_id = str(row.get("id", idx))
    if row_id.startswith("belebele:"):
        parts = row_id.split(":")
        if len(parts) >= 2 and parts[1]:
            return ("belebele", parts[1])
    return ("id", row_id)


def iter_group_kfold(rows, n_splits=5):
    """Yield `(fold_idx, train_indices, val_indices)` with balanced group assignment."""
    if not rows:
        return
    groups = defaultdict(list)
    for idx, row in enumerate(rows):
        groups[get_group_key(row, idx)].append(idx)

    n_groups = len(groups)
    if n_groups < 2:
        raise ValueError("Group K-Fold requires at least 2 distinct groups, got %d" % n_groups)
    effective_splits = min(int(n_splits), n_groups)
    if effective_splits < 2:
        raise ValueError("n_splits must be >= 2, got %d" % n_splits)

    # Sort largest groups first, tie-breaking deterministically by group key
    sorted_groups = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    folds = [[] for _ in range(effective_splits)]
    for _, indices in sorted_groups:
        target_fold = min(range(effective_splits), key=lambda f: (len(folds[f]), f))
        folds[target_fold].extend(indices)

    all_indices = set(range(len(rows)))
    for f in range(effective_splits):
        val_indices = sorted(folds[f])
        val_set = set(val_indices)
        train_indices = sorted(all_indices - val_set)
        yield f, train_indices, val_indices


def evaluate_oof_calibration(rows, calibrator_cls, n_splits=5, **kwargs):
    """Run strict Group K-Fold out-of-fold calibration.

    Returns a dict with:
      - `rows`: out-of-fold calibrated rows in original order
      - `mean_temperature`, `std_temperature`, `min_temperature`, `max_temperature`
      - `elapsed_ms`: total wall-clock time in milliseconds
      - `n_splits`, `n_groups`
    """
    if not rows:
        return {
            "rows": [],
            "mean_temperature": None,
            "std_temperature": None,
            "min_temperature": None,
            "max_temperature": None,
            "elapsed_ms": 0.0,
            "n_splits": 0,
            "n_groups": 0,
        }

    t0 = time.perf_counter()
    oof_rows = [None] * len(rows)
    temps = [0.0] * len(rows)
    n_groups = len({get_group_key(r, i) for i, r in enumerate(rows)})
    used_splits = 0

    for _, train_idx, val_idx in iter_group_kfold(rows, n_splits=n_splits):
        used_splits += 1
        train_rows = [rows[i] for i in train_idx]
        cal = calibrator_cls(**kwargs)
        cal.fit(train_rows)
        for i in val_idx:
            cal_row = cal.transform_row(rows[i])
            oof_rows[i] = cal_row
            temps[i] = cal_row["temperature"]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    mean_t = sum(temps) / float(len(temps))
    var_t = sum((t - mean_t) ** 2 for t in temps) / float(len(temps))
    return {
        "rows": oof_rows,
        "mean_temperature": mean_t,
        "std_temperature": math.sqrt(var_t),
        "min_temperature": min(temps),
        "max_temperature": max(temps),
        "elapsed_ms": elapsed_ms,
        "n_splits": used_splits,
        "n_groups": n_groups,
    }
