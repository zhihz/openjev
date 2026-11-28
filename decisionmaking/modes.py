"""Inference mode helpers: cyclic KV debiasing, dynamic calibration, and adaptive thinking.

Pure-Python / torch-free wrappers reusing `eval.debias`, `eval.calibrator`,
and `eval.adaptive_think` for the Open JEV `/decide` runtime backends.
"""
import json
import math
import os
from pathlib import Path

from eval.adaptive_think import (
    SYSTEM_THINK,
    compute_uncertainty_score,
    should_escalate,
)
from eval.calibrator import DynamicTempCalibrator
from eval.debias import (
    apply_prior_debias,
    cyclic_shift_options,
    fuse_probability_dicts,
)

from .prompts import LABELS, SYSTEM

SUPPORTED_MODES = ("base", "kv-debias+dyncal", "adaptive-think+dyncal")
SUPPORTED_CALIBRATION_MODES = {
    "base": "none",
    "kv-debias+dyncal": "dynamic_temperature",
    "adaptive-think+dyncal": "dynamic_temperature",
}
DEFAULT_MODE = "base"
MAX_INPUT_TOKENS = 4096

DEFAULT_ESCALATION_THRESHOLD = 0.35
DEFAULT_TV_THRESHOLD = 0.08
DEFAULT_UNCERTAINTY_TEMP = 4.0
DEFAULT_MAX_THINK_TOKENS = 96

# Preset DynamicTempCalibrator + PriDe position priors fitted on the 772-item
# DecideBench + S1MB + Belebele suite using Qwen/Qwen3-4B-Instruct-2507
# (revision cdbee75f17c01a7cc42f958dc650907174af0554, FP16).
DEFAULT_CALIBRATOR_PRESETS = {
    "kv-debias+dyncal": {
        "weights": [
            -0.14545379088626245,
            -0.049812854173740845,
            -0.01936403776970457,
            0.059334013797740275,
            0.1548574648329554,
            -0.08842647255122113,
        ],
        "bias": 2.144316034776244,
        "feature_mean": [
            17.04837106952523,
            0.04872185247336914,
            1.4050719036817712,
            0.9998996108262433,
            6.039531501229106,
            0.1765341689787137,
        ],
        "feature_std": [
            8.754852607038966,
            0.1517098009485339,
            0.42164372149364954,
            0.0016980295722348333,
            0.6133673507050209,
            0.35194321250304816,
        ],
        "brier_weight": 0.5,
        "l2_reg": 0.2,
        "min_temp": 0.5,
        "max_temp": 25.0,
        "priors": {
            "2": [0.13385865389548482, 0.8661413461045151],
            "3": [0.009748300863748869, 0.10065797733867593, 0.8895937217975752],
            "4": [0.13250751241454803, 0.008563693627381169, 0.5714935997258863, 0.28743519423218455],
            "5": [0.07710693410300094, 0.06280813513641052, 0.5537143678829279, 0.16269195906984107, 0.1436786038078195],
            "6": [0.1615531726103756, 0.06388588216735223, 0.39254185274377107, 0.10646107503707476, 0.25116965246615935, 0.024388364975267005],
            "8": [0.008203924772917145, 0.03258060995030066, 0.22645806941846164, 0.18154306349920996, 0.37105028183512095, 0.06921738458229683, 0.055910918151916476, 0.05503574778977625],
            "9": [0.054980893862639255, 0.09809759959416507, 0.27412043419320087, 0.10198933687373798, 0.11178066116257702, 0.10046400658763138, 0.08922183088190368, 0.10211843561403046, 0.06722680123011421],
            "10": [0.06285441910521619, 0.06714369321930495, 0.31317806219622873, 0.10840543965900622, 0.19167497142686368, 0.06190261777353879, 0.04284647638093869, 0.06345394039035739, 0.05221318037624864, 0.036327199472296685],
        },
    },
    "adaptive-think+dyncal": {
        "weights": [
            -0.176700577301209,
            -0.007769529820646454,
            -0.007664493717417703,
            0.0479774033419929,
            0.10826017095893696,
            0.010598968400974242,
        ],
        "bias": 2.184379221185586,
        "feature_mean": [
            18.688665018689978,
            0.017233963408913804,
            1.4050719036817712,
            0.7085719170795615,
            6.09402898476236,
            0.0004859938642950319,
        ],
        "feature_std": [
            7.102123046700631,
            0.08772627107986951,
            0.42164372149364954,
            0.4543952856719806,
            0.6011925765823358,
            0.0035582885699215186,
        ],
        "brier_weight": 0.5,
        "l2_reg": 0.2,
        "min_temp": 0.5,
        "max_temp": 25.0,
        "priors": {
            "2": [0.13385865389548482, 0.8661413461045151],
            "3": [0.009748300863748869, 0.10065797733867593, 0.8895937217975752],
            "4": [0.13250751241454803, 0.008563693627381169, 0.5714935997258863, 0.28743519423218455],
            "5": [0.07710693410300094, 0.06280813513641052, 0.5537143678829279, 0.16269195906984107, 0.1436786038078195],
            "6": [0.1615531726103756, 0.06388588216735223, 0.39254185274377107, 0.10646107503707476, 0.25116965246615935, 0.024388364975267005],
            "8": [0.008203924772917145, 0.03258060995030066, 0.22645806941846164, 0.18154306349920996, 0.37105028183512095, 0.06921738458229683, 0.055910918151916476, 0.05503574778977625],
            "9": [0.054980893862639255, 0.09809759959416507, 0.27412043419320087, 0.10198933687373798, 0.11178066116257702, 0.10046400658763138, 0.08922183088190368, 0.10211843561403046, 0.06722680123011421],
            "10": [0.06285441910521619, 0.06714369321930495, 0.31317806219622873, 0.10840543965900622, 0.19167497142686368, 0.06190261777353879, 0.04284647638093869, 0.06345394039035739, 0.05221318037624864, 0.036327199472296685],
        },
    },
}


def _calibrator_from_dict(cfg):
    cal = DynamicTempCalibrator(
        brier_weight=cfg.get("brier_weight", 0.5),
        l2_reg=cfg.get("l2_reg", 0.2),
        min_temp=cfg.get("min_temp", 0.5),
        max_temp=cfg.get("max_temp", 25.0),
    )
    weights = cfg.get("weights", cfg.get("weights_"))
    bias = cfg.get("bias", cfg.get("bias_"))
    f_mean = cfg.get("feature_mean", cfg.get("feature_mean_"))
    f_std = cfg.get("feature_std", cfg.get("feature_std_"))
    if weights is not None:
        cal.weights_ = [float(x) for x in weights]
    if bias is not None:
        cal.bias_ = float(bias)
    if f_mean is not None:
        cal.feature_mean_ = [float(x) for x in f_mean]
    if f_std is not None:
        cal.feature_std_ = [float(x) if float(x) > 1e-8 else 1.0 for x in f_std]
    raw_priors = cfg.get("priors") or {}
    priors = {int(k): [float(v) for v in vec] for k, vec in raw_priors.items()}
    return cal, priors


def load_calibrator(mode, root=None):
    """Load DynamicTempCalibrator and optional PriDe priors for `mode`.

    Returns `(calibrator, source_label, priors_dict)`.
    """
    if mode == "base":
        return None, "none", {}
    if mode not in DEFAULT_CALIBRATOR_PRESETS:
        raise ValueError(f"Unsupported calibration mode: {mode!r}")

    env_path = os.environ.get("DECISION_CALIBRATOR")
    if env_path:
        p = Path(env_path)
        if p.exists():
            data = json.loads(p.read_text())
            cfg = data.get(mode, data) if isinstance(data, dict) and mode in data else data
            cal, priors = _calibrator_from_dict(cfg)
            return cal, f"env:{p}", priors

    base_root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    data_path = base_root / "data" / f"calibrator-{mode}.json"
    if data_path.exists():
        data = json.loads(data_path.read_text())
        cfg = data.get(mode, data) if isinstance(data, dict) and mode in data else data
        cal, priors = _calibrator_from_dict(cfg)
        return cal, f"file:{data_path.name}", priors

    cal, priors = _calibrator_from_dict(DEFAULT_CALIBRATOR_PRESETS[mode])
    return cal, f"preset:{mode}", priors


def _build_mc_messages(state, question_text, ordered_opts, system_prompt=SYSTEM):
    payload = {
        "context": state,
        "question": question_text,
        "candidates": {LABELS[i]: o.description for i, o in enumerate(ordered_opts)},
    }
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def build_cyclic_pair_messages(state, question):
    """Build two cyclically shifted message lists for `question`.

    Returns `((chat_a, ordered_a), (chat_b, ordered_b))`.
    """
    ordered_a = sorted(question.options, key=lambda o: o.description)
    ordered_b = cyclic_shift_options(ordered_a)
    chat_a = _build_mc_messages(state, question.question, ordered_a, system_prompt=SYSTEM)
    chat_b = _build_mc_messages(state, question.question, ordered_b, system_prompt=SYSTEM)
    return (chat_a, ordered_a), (chat_b, ordered_b)


def build_think_messages(state, question_or_opts, ordered_opts=None):
    """Build System 2 bounded-thinking messages using `SYSTEM_THINK` and `LABELS`."""
    if ordered_opts is None:
        if hasattr(question_or_opts, "options"):
            question_text = question_or_opts.question
            opts = sorted(question_or_opts.options, key=lambda o: o.description)
        else:
            question_text = ""
            opts = list(question_or_opts)
    else:
        question_text = (
            question_or_opts.question
            if hasattr(question_or_opts, "question")
            else str(question_or_opts)
        )
        opts = list(ordered_opts)
    return _build_mc_messages(state, question_text, opts, system_prompt=SYSTEM_THINK)


def _softmax_list(vals):
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    total = sum(exps) or 1.0
    return [e / total for e in exps]


def fuse_debiased_pair(
    logits_a,
    ordered_a,
    logits_b,
    ordered_b,
    priors=None,
    cand_mass_a=None,
    cand_mass_b=None,
    input_tokens=None,
):
    """Fuse two cyclic passes with optional PriDe prior debiasing."""
    ps_a = _softmax_list([float(x) for x in logits_a])
    ps_b = _softmax_list([float(x) for x in logits_b])
    pa = {o.id: p for o, p in zip(ordered_a, ps_a)}
    pb = {o.id: p for o, p in zip(ordered_b, ps_b)}
    perm_tv = 0.5 * sum(abs(pa.get(k, 0.0) - pb.get(k, 0.0)) for k in set(pa) | set(pb))

    m = len(ordered_a)
    pride_applied = bool(priors and m in priors and len(priors[m]) == m)
    if pride_applied:
        deb_a = apply_prior_debias(ps_a, priors[m])
        deb_b = apply_prior_debias(ps_b, priors[m])
        probs_a = {o.id: p for o, p in zip(ordered_a, deb_a)}
        probs_b = {o.id: p for o, p in zip(ordered_b, deb_b)}
    else:
        probs_a, probs_b = pa, pb

    fused_probs = fuse_probability_dicts([probs_a, probs_b])
    raw_logits = {k: math.log(max(float(v), 1e-12)) for k, v in fused_probs.items()}

    if cand_mass_a is not None and cand_mass_b is not None:
        cand_mass = 0.5 * (float(cand_mass_a) + float(cand_mass_b))
    elif cand_mass_a is not None:
        cand_mass = float(cand_mass_a)
    elif cand_mass_b is not None:
        cand_mass = float(cand_mass_b)
    else:
        cand_mass = None

    out = {
        "choice": max(fused_probs, key=fused_probs.get),
        "probabilities": fused_probs,
        "raw_logits": raw_logits,
        "perm_tv_distance": float(perm_tv),
        "pride_applied": pride_applied,
    }
    if cand_mass is not None:
        out["candidate_token_mass"] = cand_mass
    if input_tokens is not None:
        out["input_tokens"] = int(input_tokens)
    return out


def check_escalation(
    pred,
    threshold=DEFAULT_ESCALATION_THRESHOLD,
    min_margin=None,
    tv_threshold=DEFAULT_TV_THRESHOLD,
    temp=DEFAULT_UNCERTAINTY_TEMP,
):
    """Return `(should_escalate_bool, uncertainty_score)` for a System 1 prediction."""
    uncertainty = compute_uncertainty_score(pred, temp=temp)
    escalate = should_escalate(
        pred,
        threshold=threshold,
        min_margin=min_margin,
        tv_threshold=tv_threshold,
        temp=temp,
    )
    return bool(escalate), float(uncertainty)


def apply_dynamic_calibration(pred, calibrator):
    """Apply `DynamicTempCalibrator` to a prediction dict (or identity if None)."""
    if calibrator is None:
        out = dict(pred)
        out.setdefault("temperature", 1.0)
        out["is_dynamic_temperature"] = False
        return out
    out = calibrator.transform_row(pred)
    weights = getattr(calibrator, "weights_", None) or []
    out["is_dynamic_temperature"] = any(abs(float(w)) > 1e-12 for w in weights)
    return out


def format_question_result(question, calibrated_pred, mode, extra=None):
    """Format a calibrated prediction into the Open JEV `/decide` per-question schema."""
    probs = calibrated_pred["probabilities"]
    raw_logits = calibrated_pred.get("raw_logits") or {}
    temp = float(calibrated_pred.get("temperature", 1.0))
    perm_tv = float(calibrated_pred.get("perm_tv_distance", 0.0))
    is_dynamic = bool(calibrated_pred.get("is_dynamic_temperature", False))
    cal_kind = "dynamic temperature scaling" if is_dynamic else "static global temperature scaling"

    # In 2-pass debiased modes `raw_logits` holds fused log-probabilities
    # (exposed explicitly as `log_probs`; `raw_label_logits` is retained for
    # API backwards compatibility).
    log_probs = {
        o.id: float(raw_logits.get(o.id, math.log(max(float(probs[o.id]), 1e-12))))
        for o in question.options
    }
    r = {
        "id": question.id,
        "type": question.type,
        "mode": mode,
        "choice": calibrated_pred["choice"],
        "probabilities": {o.id: float(probs[o.id]) for o in question.options},
        "log_probs": log_probs,
        "raw_label_logits": dict(log_probs),
        "temperature": temp,
        "perm_tv_distance": perm_tv,
        "pride_applied": bool(calibrated_pred.get("pride_applied", False)),
        "calibration": f"{cal_kind} (mode={mode}, T={temp:.2f})",
    }
    if "candidate_token_mass" in calibrated_pred and calibrated_pred["candidate_token_mass"] is not None:
        r["candidate_token_mass"] = float(calibrated_pred["candidate_token_mass"])
    if "input_tokens" in calibrated_pred and calibrated_pred["input_tokens"] is not None:
        r["input_tokens"] = int(calibrated_pred["input_tokens"])
    if question.type == "binary":
        r["probability"] = float(probs[question.positive_id])
    if question.type == "score":
        r["score"] = sum(float(probs[o.id]) * o.value for o in question.options)
    if extra:
        r.update(extra)
    return r
