import numpy as np


def classification_metrics(probabilities, labels, bins=10):
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(labels, dtype=int)
    if not len(y):
        return {"n": 0}
    if p.ndim != 2 or len(p) != len(y) or not np.isfinite(p).all():
        raise ValueError("Invalid probability array")
    pred, confidence = p.argmax(1), p.max(1)
    acc = pred == y
    f1 = []
    for c in range(p.shape[1]):
        tp = ((pred == c) & (y == c)).sum()
        fp = ((pred == c) & (y != c)).sum()
        fn = ((pred != c) & (y == c)).sum()
        f1.append(float(2*tp / (2*tp+fp+fn)) if 2*tp+fp+fn else 0.0)
    ece = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        mask = (confidence >= lo) & (confidence < lo + 1/bins if lo + 1/bins < 1-1e-10 else confidence <= 1)
        if mask.any():
            ece += mask.mean() * abs(acc[mask].mean()-confidence[mask].mean())
    order = np.argsort(-confidence)
    curve = [{"coverage": round(f, 2), "risk": float(1-acc[order[:max(1, int(len(y)*f))]].mean())}
             for f in [.25, .5, .75, 1.0]]
    return {"n": len(y), "accuracy": float(acc.mean()), "macro_f1": float(np.mean(f1)),
            "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()),
            "brier": float(((p-np.eye(p.shape[1])[y])**2).sum(1).mean()),
            "ece": float(ece), "ece_bins": bins, "risk_coverage": curve}
