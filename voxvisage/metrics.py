"""The equal error rate, the challenge's metric."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_curve


def equal_error_rate(labels, scores) -> float:
    """The EER in percent of binary ``labels`` (1: same person) under ``scores`` (higher: more likely the same).

    The point where the false-acceptance and false-rejection rates cross, interpolated linearly between the two
    neighbouring points of the ROC curve when no point has them equal.
    """
    y = np.asarray(labels, dtype=np.float64)
    if (~np.isin(y, (0.0, 1.0))).any():
        raise ValueError("labels must be 0 or 1")
    y = y.astype(int)
    s = np.asarray(scores, dtype=float)
    if not np.all(np.isfinite(s)):
        raise ValueError("EER needs finite scores; got NaN or infinity.")
    if len(np.unique(y)) < 2:
        raise ValueError("labels must contain both genuine (1) and impostor (0) trials.")
    fpr, tpr, _ = roc_curve(y, s, pos_label=1)
    fnr = 1.0 - tpr
    diff = fpr - fnr
    exact = np.where(diff == 0.0)[0]
    if len(exact) > 0:
        return float(fpr[int(exact[0])] * 100.0)
    above = np.where(diff > 0.0)[0]
    if len(above) == 0:
        return float((fpr[-1] + fnr[-1]) / 2.0 * 100.0)
    if above[0] == 0:
        return float((fpr[0] + fnr[0]) / 2.0 * 100.0)
    i2 = int(above[0])
    i1 = i2 - 1
    x1, y1, x2, y2 = float(fpr[i1]), float(fnr[i1]), float(fpr[i2]), float(fnr[i2])
    denom = (y1 - y2) + (x2 - x1)
    if denom > 1e-12:
        alpha = float(np.clip((y1 - x1) / denom, 0.0, 1.0))
        return float((x1 + alpha * (x2 - x1)) * 100.0)
    return float((x1 + y1) / 2.0 * 100.0)


def selection_score(eers: dict[str, float], metric: str = "mean") -> float:
    """The model-selection score (lower is better): 'mean' averages the standard and the same-gender EER, as the
    challenge averages its two conditions; 'standard' or 'same_gender' takes one of them."""
    if metric == "mean":
        return float(0.5 * (eers["standard"] + eers["same_gender"]))
    if metric in ("standard", "same_gender"):
        return float(eers[metric])
    raise ValueError(f"Unknown selection metric '{metric}'.")
