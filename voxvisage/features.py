"""Turning cached expert features into a head's input.

Every head sees each expert the same way, at training and at scoring:

1. hand-crafted measurements (experts.STANDARDIZED) are z-scored with the training rows' statistics and clipped;
2. every expert is put on the unit sphere;
3. every expert is centred on the training rows' mean of that expert and put back on the sphere;
4. the experts of a modality are concatenated in the head's order.

The statistics of steps 1 and 3 are fitted on the head's training rows only and saved with it. No statistic of a
scored track is ever used: each trial is processed on its own.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from .cache import FeatureCache
from .experts import OFFICIAL_FEATURES, REPRODUCED_BY, STANDARDIZE_CLIP, STANDARDIZED
from .tracks import Track

# Expert -> (mean, std) over the training rows of the model that uses it.
Standardization = dict[str, tuple[np.ndarray, np.ndarray]]
# (modality, expert) -> the training rows' mean of the expert's unit-norm features.
Centring = dict[tuple[str, str], np.ndarray]


def normalize_l2(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Rows of ``x`` on the unit sphere (computed in float64, returned as float32)."""
    x64 = np.asarray(x, dtype=np.float64)
    norms = np.maximum(np.linalg.norm(x64, axis=-1, keepdims=True), eps)
    return np.asarray(x64 / norms, dtype=np.float32)


def standardize(expert: str, x: np.ndarray, standardization: Standardization | None) -> np.ndarray:
    """z-score and clip one standardised expert with the statistics of the model that uses it."""
    if not standardization or expert not in standardization:
        raise ValueError(f"'{expert}' features are z-scored with the statistics of the model that uses them.")
    mean, std = standardization[expert]
    z = (np.asarray(x, dtype=np.float64) - mean) / np.where(std > 1e-12, std, 1.0)
    return np.clip(z, -STANDARDIZE_CLIP, STANDARDIZE_CLIP).astype(np.float32)


def fit_standardization(experts: Sequence[str], raw: Mapping[str, np.ndarray], rows=None) -> Standardization:
    """The z-score statistics of the standardised experts among ``experts`` over ``rows`` of their raw features."""
    stats: Standardization = {}
    for expert in experts:
        if expert in STANDARDIZED:
            values = np.asarray(raw[expert], dtype=np.float64)
            if rows is not None:
                values = values[np.asarray(rows, dtype=np.int64)]
            stats[expert] = (values.mean(axis=0), values.std(axis=0))
    return stats


def standardization_to_json(standardization: Standardization) -> dict[str, dict[str, list[float]]]:
    return {name: {"mean": mean.tolist(), "std": std.tolist()} for name, (mean, std) in standardization.items()}


def standardization_from_json(data: Mapping | None) -> Standardization:
    return {
        name: (np.asarray(entry["mean"], dtype=np.float64), np.asarray(entry["std"], dtype=np.float64))
        for name, entry in (data or {}).items()
    }


def same_standardization(a: Standardization, b: Standardization) -> bool:
    return a.keys() == b.keys() and all(
        np.shape(a[n][i]) == np.shape(b[n][i]) and np.allclose(a[n][i], b[n][i], rtol=0, atol=1e-9)
        for n in a
        for i in (0, 1)
    )


def unit_blocks(
    experts: Sequence[str], raw: Mapping[str, np.ndarray], standardization: Standardization | None
) -> dict[str, np.ndarray]:
    """Steps 1 and 2: each expert standardised where it is, then on the unit sphere."""
    out = {}
    for expert in experts:
        x = raw[expert]
        if expert in STANDARDIZED:
            x = standardize(expert, x, standardization)
        out[expert] = normalize_l2(np.asarray(x, dtype=np.float32)).astype(np.float32)
    return out


def fit_centring(modality: str, blocks: Mapping[str, np.ndarray], rows=None) -> Centring:
    """The mean of each expert's unit-norm features over ``rows`` (None: every row)."""
    fit = slice(None) if rows is None else np.asarray(rows, dtype=np.int64)
    return {(modality, m): np.asarray(x, dtype=np.float32)[fit].mean(axis=0) for m, x in blocks.items()}


def centre_blocks(blocks: Mapping[str, np.ndarray], modality: str, centring: Centring) -> dict[str, np.ndarray]:
    """Step 3: each expert minus its training mean, back on the unit sphere."""
    return {
        m: normalize_l2((np.asarray(x, dtype=np.float32) - centring[(modality, m)]).astype(np.float32))
        for m, x in blocks.items()
    }


def concat(blocks: Mapping[str, np.ndarray], order: Sequence[str]) -> np.ndarray:
    """Step 4: the experts side by side, in ``order``."""
    return np.concatenate([blocks[m] for m in order], axis=1).astype(np.float32)


def save_centring(path: str | Path, centring: Centring) -> None:
    np.savez(path, **{f"{modality}/{m}": np.asarray(v, dtype=np.float32) for (modality, m), v in centring.items()})


def load_centring(path: str | Path) -> Centring:
    with np.load(path) as z:
        return {tuple(k.split("/", 1)): z[k] for k in z.files}


def _multi_segment(cache: FeatureCache, modality: str, expert: str, split: str) -> object:
    manifest_path = cache.paths(modality, expert, split)[2]
    if not manifest_path.exists():
        return None
    return json.loads(manifest_path.read_text(encoding="utf-8")).get("extra", {}).get("multi_segment")


def track_raw_features(
    experts: Sequence[str],
    modality: str,
    track: Track,
    split: str,
    cache: FeatureCache,
    train_split: str | None = None,
    official_from_cache: bool = False,
) -> dict[str, np.ndarray]:
    """Each expert's raw features of one track, in the track's trial order.

    The organizers' experts are read from the track's CSV files. With ``official_from_cache`` they are read from the
    caches of the extractors that reproduce them instead (for a track that comes without CSV files).
    """
    out: dict[str, np.ndarray] = {}
    for expert in experts:
        if expert in OFFICIAL_FEATURES and not official_from_cache:
            if OFFICIAL_FEATURES[expert] != modality:
                raise ValueError(f"'{expert}' is a {OFFICIAL_FEATURES[expert]} expert, not {modality}.")
            feats = track.face_features if modality == "face" else track.voice_features
            if feats is None:
                raise ValueError(
                    f"Track '{track.key}' has no feature CSV for '{expert}'. Extract {REPRODUCED_BY[expert]} for it "
                    "and pass official_from_cache."
                )
        else:
            name = REPRODUCED_BY.get(expert, expert)
            feats, ids, _ = cache.load(modality, name, split)
            if ids != list(track.pair_ids):
                raise ValueError(f"Cached {modality}/{name}/{split} rows do not match the track's trial order.")
            if train_split is not None and cache.paths(modality, name, train_split)[2].exists():
                if _multi_segment(cache, modality, name, train_split) != _multi_segment(cache, modality, name, split):
                    raise ValueError(f"Cache {modality}/{name}/{split} and its training cache differ in multi_segment.")
        out[expert] = np.asarray(feats)
    return out


def head_input(
    experts: Sequence[str],
    modality: str,
    raw: Mapping[str, np.ndarray],
    standardization: Standardization | None,
    centring: Centring,
) -> np.ndarray:
    """Steps 1 to 4 for one modality: the (n, sum of widths) float32 matrix a head reads."""
    return concat(centre_blocks(unit_blocks(experts, raw, standardization), modality, centring), experts)
