"""`redimnet2`: ReDimNet2-B6 speaker encoder (github.com/PalabraAI/redimnet2, MIT), trained on VoxBlink2, VoxCeleb2
and CN-Celeb with large-margin fine-tuning.

Up to the first 60 seconds of each clip, every clip encoded alone. A clip shorter than half a second is repeated to
that length. A clip longer than 20 seconds is encoded in consecutive 20-second windows whose unit embeddings are
averaged.

The code comes through torch.hub at one pinned commit; the weights are the v1.0.0 release file, checked against its
sha256 before the hub's loader reads it.
"""

from __future__ import annotations

import hashlib
import urllib.request
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..features import normalize_l2
from .base import Encoder
from .media import SAMPLE_RATE, load_audio, repeat_to

HUB_REPO = "PalabraAI/redimnet2"
COMMIT = "c5bbe0b76e37df698c403f8844e41304ceab6307"
MODEL = {"model_name": "b6", "train_type": "lm", "dataset": "vb2+vox2+cnc2_v0"}
WEIGHTS_NAME = "b6-vb2+vox2+cnc2_v0-lm.pt"  # the name the hub's loader caches the release file under
WEIGHTS_URL = "https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/b6-vb2%2Bvox2%2Bcnc2_v0-lm.pt"
WEIGHTS_SHA256 = "287365f6f485b19e65e5176554f8f7123bfa8d85185f3d2c040eab51acec9868"
MIN_SAMPLES = SAMPLE_RATE // 2
MAX_SAMPLES = SAMPLE_RATE * 60
WINDOW_SAMPLES = SAMPLE_RATE * 20


def windows(wav: np.ndarray) -> list[np.ndarray]:
    """Consecutive windows of 20 seconds; a last window shorter than half a second joins the one before it."""
    parts = [wav[i : i + WINDOW_SAMPLES] for i in range(0, len(wav), WINDOW_SAMPLES)]
    if len(parts) > 1 and len(parts[-1]) < MIN_SAMPLES:
        parts[-2:] = [np.concatenate(parts[-2:])]
    return parts


def verified_weights(hub_dir: Path) -> Path:
    """The release file in torch's hub cache, downloaded if absent, with its sha256 checked."""
    path = Path(hub_dir) / "checkpoints" / WEIGHTS_NAME
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(WEIGHTS_URL, path)  # noqa: S310 (a fixed https URL)
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            hasher.update(block)
    if hasher.hexdigest() != WEIGHTS_SHA256:
        raise RuntimeError(f"{path} has sha256 {hasher.hexdigest()}, not the release's; delete it and retry")
    return path


class ReDimNet2(Encoder):
    name, modality, dim, batch_size = "redimnet2", "voice", 192, 8

    def __init__(self, device: str = "cpu"):
        super().__init__(device)
        self.model = None

    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        import torchaudio  # noqa: F401 (the hub model's front end needs it)

        verified_weights(Path(torch.hub.get_dir()))
        model = torch.hub.load(f"{HUB_REPO}:{COMMIT}", "redimnet2", **MODEL, pretrained=True, trust_repo=True)
        self.model = model.eval().to(self.device)

    def encode(self, paths: Sequence[Path]) -> np.ndarray:
        import torch

        self.load()
        rows = []
        for path in paths:
            wav = repeat_to(load_audio(path)[:MAX_SAMPLES], MIN_SAMPLES)
            parts = []
            for window in windows(wav):
                x = torch.as_tensor(np.ascontiguousarray(window, dtype=np.float32), device=self.device)[None]
                with torch.inference_mode():
                    parts.append(self.model(x).reshape(-1).float().cpu().numpy())
            rows.append(normalize_l2(np.stack(parts).astype(np.float32)).mean(axis=0))
        return normalize_l2(np.stack(rows).astype(np.float32))
