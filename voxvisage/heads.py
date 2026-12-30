"""Saved heads: a seed ensemble of one head with the statistics its features need.

A saved head is a folder::

    training_summary.json     the experts in order, the seeds, the settings, the feature standardisation
    centring.npz              each expert's training mean ("<modality>/<expert>")
    seed<s>.pt                HELM: one model's state dict per seed
    seed<s>.npz               deep head: one model's parameters per seed

The summary's ``arch`` key marks a deep head; a HELM head has ``blocks_f`` and ``blocks_v`` instead.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .deep import LinearFOP
from .experts import BIOMETRICS
from .features import Centring, Standardization, load_centring, standardization_from_json
from .helm import HelmModel


@dataclass
class SavedHead:
    kind: str  # "helm" or "deep"
    name: str
    faces: list[str]
    voices: list[str]
    seeds: list[int]
    standardization: Standardization
    centring: Centring
    models: list[torch.nn.Module]
    summary: dict = field(repr=False, default_factory=dict)


def load_head(folder: str | Path, device: str | torch.device = "cpu") -> SavedHead:
    """Load every seed of a saved head, ready to score (evaluation mode)."""
    folder = Path(folder)
    summary = json.loads((folder / "training_summary.json").read_text(encoding="utf-8"))
    faces, voices = list(summary["face_models"]), list(summary["voice_models"])
    seeds = [int(s) for s in summary["settings"]["ensemble_seeds"]]
    centring = load_centring(folder / summary["settings"]["centring"]["file"])
    standardization = standardization_from_json(summary.get("feature_standardization"))
    device = torch.device(device)
    models: list[torch.nn.Module] = []
    if "arch" in summary:
        if summary["arch"] != "LinearFOP":
            raise ValueError(f"{folder.name}: the deep head '{summary['arch']}' is not part of this system.")
        for seed in seeds:
            with np.load(folder / f"seed{seed}.npz") as z:
                model = LinearFOP({k: z[k] for k in z.files})
            if (model.face_dim, model.voice_dim) != (summary["face_dim"], summary["voice_dim"]):
                raise ValueError(f"{folder.name}: seed {seed}'s widths are not the summary's.")
            models.append(model.to(device).eval())
        kind = "deep"
    else:
        for seed in seeds:
            state = torch.load(folder / f"seed{seed}.pt", map_location=device, weights_only=True)
            prototypes = state["prototypes"]
            model = HelmModel(
                summary["blocks_f"],
                summary["blocks_v"],
                summary["n_classes"],
                bio_index=faces.index(BIOMETRICS),
                hyperbolic=summary.get("hyperbolic", False),
                experts=3,
                sub_centers=int(prototypes.shape[1]) if prototypes.dim() == 3 else 1,
            )
            model.load_state_dict(state, strict=True)
            models.append(model.to(device).eval())
        kind = "helm"
    return SavedHead(kind, folder.name, faces, voices, seeds, standardization, centring, models, summary)
