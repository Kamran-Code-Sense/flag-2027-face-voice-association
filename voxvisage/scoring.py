"""Scoring trial lists with a saved head.

Every trial is scored on its own: its face and its voice go through the head's feature processing (features.py) and
the head returns one score. A seed ensemble's distance is the mean of its models' distances. A distance is minus the
head's score, so lower means more likely the same person.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch

from .cache import FeatureCache
from .features import head_input, track_raw_features
from .heads import SavedHead
from .tracks import Track

TRAIN_SPLIT = "train_English"


@torch.no_grad()
def pair_distances(model: torch.nn.Module, kind: str, faces: np.ndarray, voices: np.ndarray, device) -> np.ndarray:
    """Minus one model's score of rows paired elementwise, as float64."""
    f = torch.as_tensor(faces, dtype=torch.float32, device=device)
    v = torch.as_tensor(voices, dtype=torch.float32, device=device)
    scores = model.score_pairs(f, v, 2) if kind == "helm" else model.pair_scores(f, v)
    return (-scores).cpu().numpy().astype(np.float64)


def score_tracks(
    head: SavedHead,
    tracks: Mapping[str, Track],
    cache: FeatureCache,
    split_prefix: str = "eval",
    official_from_cache: bool = False,
) -> dict[str, np.ndarray]:
    """Each track's seed-mean distances, its features processed as the head's training rows were."""
    device = next(head.models[0].parameters()).device
    out: dict[str, np.ndarray] = {}
    for key, track in tracks.items():
        split = track.split_name(split_prefix)
        inputs = []
        for modality, experts in (("face", head.faces), ("voice", head.voices)):
            raw = track_raw_features(experts, modality, track, split, cache, TRAIN_SPLIT, official_from_cache)
            inputs.append(head_input(experts, modality, raw, head.standardization, head.centring))
        faces, voices = inputs
        runs = [pair_distances(m, head.kind, faces, voices, device) for m in head.models]
        out[key] = np.stack(runs).mean(axis=0)
    return out
