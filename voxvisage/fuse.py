"""Statistics-free fusion of the heads' distances.

A HELM archive holds, per trial, minus its stage-2 score v: a logit trained with balanced binary cross-entropy, so
sigmoid(v) is one minus the model's own probability of a match, a distance with a natural zero. A deep-head archive
holds minus a cosine, so 1 + v is a distance too (0 to 2). Their fusion is the geometric mean sqrt(d_helm * d_deep).

It has no weights and uses no statistic of any trial set: each trial is fused on its own. A constant factor on either
distance scales every fused value alike, so the ranking does not depend on either model's scale.

Two fused archives (two pretraining pools) are fused the same way, sqrt(f_a * f_b): the four heads' geometric mean.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .submission import read_archive, write_files


def _matched(a: dict, b: dict):
    if list(a) != list(b):
        raise ValueError("the two archives hold different files")
    for name in a:
        if a[name][0] != b[name][0]:
            raise ValueError(f"{name}: the pair ids differ")
        yield name, a[name][0], a[name][1], b[name][1]


def fuse_heads(helm_zip: str | Path, deep_zip: str | Path, out_zip: str | Path) -> Path:
    """sqrt(sigmoid(v_helm) * (1 + v_deep)) for every trial of every track."""
    fused = {}
    for name, ids, v_helm, v_deep in _matched(read_archive(helm_zip), read_archive(deep_zip)):
        d_helm = 1.0 / (1.0 + np.exp(-v_helm))
        d_deep = 1.0 + v_deep
        if not (np.isfinite(d_helm).all() and np.isfinite(d_deep).all() and (d_deep >= -1e-6).all()):
            raise ValueError(f"{name}: a distance is not finite or the deep head's is negative")
        fused[name] = (ids, np.sqrt(d_helm * np.clip(d_deep, 0.0, None)))
    return write_files(out_zip, fused)


def fuse_fused(a_zip: str | Path, b_zip: str | Path, out_zip: str | Path) -> Path:
    """sqrt(f_a * f_b) for every trial of every track: the geometric mean of two fused archives."""
    fused = {}
    for name, ids, f_a, f_b in _matched(read_archive(a_zip), read_archive(b_zip)):
        if not (np.isfinite(f_a).all() and np.isfinite(f_b).all() and (f_a >= 0).all() and (f_b >= 0).all()):
            raise ValueError(f"{name}: a fused distance is not finite or is negative")
        fused[name] = (ids, np.sqrt(f_a * f_b))
    return write_files(out_zip, fused)
