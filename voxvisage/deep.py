"""The deep head (LinearFOP): one linear projection per modality onto a shared unit sphere.

A face and a voice are scored by the cosine of their projections. It is trained with a symmetric, multi-positive
InfoNCE loss over the batch's face x voice similarity matrix.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

PROJ_DIM = 128
PARAM_NAMES = ("w_face", "b_face", "w_voice", "b_voice")


def initial_params(face_dim: int, voice_dim: int, seed: int) -> dict[str, np.ndarray]:
    """The seeded initial parameters: Gaussian projections scaled by 1 / sqrt(input width), zero biases."""
    rng = np.random.default_rng(seed)
    w_face = (rng.standard_normal((PROJ_DIM, face_dim)) / np.sqrt(face_dim)).astype(np.float32)
    w_voice = (rng.standard_normal((PROJ_DIM, voice_dim)) / np.sqrt(voice_dim)).astype(np.float32)
    return {
        "w_face": w_face,
        "b_face": np.zeros(PROJ_DIM, dtype=np.float32),
        "w_voice": w_voice,
        "b_voice": np.zeros(PROJ_DIM, dtype=np.float32),
    }


class LinearFOP(nn.Module):
    """The deep head as a trainable module. Its parameters are saved and loaded as NumPy arrays by name."""

    def __init__(self, params: Mapping[str, np.ndarray]):
        super().__init__()
        missing = sorted(set(PARAM_NAMES) - set(params))
        unexpected = sorted(set(params) - set(PARAM_NAMES))
        if missing or unexpected:
            raise KeyError(f"LinearFOP parameters: missing {missing}, unexpected {unexpected}.")
        self.p = nn.ParameterDict(
            {name: nn.Parameter(torch.tensor(np.asarray(params[name]), dtype=torch.float32)) for name in PARAM_NAMES}
        )

    @classmethod
    def fresh(cls, face_dim: int, voice_dim: int, seed: int) -> LinearFOP:
        return cls(initial_params(face_dim, voice_dim, seed))

    @property
    def face_dim(self) -> int:
        return int(self.p["w_face"].shape[1])

    @property
    def voice_dim(self) -> int:
        return int(self.p["w_voice"].shape[1])

    def export(self) -> dict[str, np.ndarray]:
        """The parameters as float32 NumPy arrays (the saved form)."""
        return {name: param.detach().cpu().numpy().astype(np.float32) for name, param in self.p.items()}

    def load_params(self, params: Mapping[str, np.ndarray]) -> None:
        """Replace every parameter with the saved form's values."""
        with torch.no_grad():
            for name in PARAM_NAMES:
                self.p[name].copy_(torch.as_tensor(np.asarray(params[name]), dtype=torch.float32))

    def _project(self, x: torch.Tensor, side: str) -> torch.Tensor:
        return F.normalize(x @ self.p[f"w_{side}"].t() + self.p[f"b_{side}"], p=2, dim=-1, eps=1e-12)

    def score_matrix(self, faces: torch.Tensor, voices: torch.Tensor) -> torch.Tensor:
        """The similarity of every face (rows) with every voice (columns)."""
        return self._project(faces, "face") @ self._project(voices, "voice").t()

    def pair_scores(self, faces: torch.Tensor, voices: torch.Tensor) -> torch.Tensor:
        """The similarity of rows paired elementwise, in [-1, 1]."""
        return (self._project(faces, "face") * self._project(voices, "voice")).sum(-1).clamp(-1.0, 1.0)


def supervised_infonce(scores: torch.Tensor, labels: torch.Tensor, temperature: float) -> torch.Tensor:
    """Symmetric multi-positive InfoNCE over a face x voice similarity matrix."""
    if not temperature > 0:
        raise ValueError(f"The InfoNCE temperature must be positive, got {temperature}.")
    logits = scores / temperature
    positives = (labels[:, None] == labels[None, :]).float()
    log_prob_f = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    log_prob_v = logits.t() - torch.logsumexp(logits.t(), dim=1, keepdim=True)
    loss_f = -(log_prob_f * positives).sum(1) / positives.sum(1)
    loss_v = -(log_prob_v * positives.t()).sum(1) / positives.t().sum(1)
    return 0.5 * (loss_f.mean() + loss_v.mean())
