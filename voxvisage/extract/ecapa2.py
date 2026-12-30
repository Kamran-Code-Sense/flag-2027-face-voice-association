"""`ecapa2`: ECAPA2 speaker encoder (Jenthe/ECAPA2; CC BY-NC 4.0, non-commercial research use).

The published TorchScript module maps a 16 kHz waveform to a 192-d embedding. The first ten seconds of each clip,
every clip encoded alone; a clip shorter than half a second is repeated to that length.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..features import normalize_l2
from .base import Encoder
from .media import SAMPLE_RATE, load_audio, repeat_to

REPO = "Jenthe/ECAPA2"
FILE = "ecapa2.pt"
REVISION = "207cb6d137c671a12ba820ebec3b719549b06c0f"
MAX_SAMPLES = SAMPLE_RATE * 10
MIN_SAMPLES = SAMPLE_RATE // 2


class Ecapa2(Encoder):
    name, modality, dim, batch_size = "ecapa2", "voice", 192, 8

    def __init__(self, device: str = "cpu"):
        super().__init__(device)
        self.model = None

    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(REPO, FILE, revision=REVISION)
        self.model = torch.jit.load(path, map_location=self.device).eval()

    def encode(self, paths: Sequence[Path]) -> np.ndarray:
        import torch

        self.load()
        rows = []
        for path in paths:
            wav = repeat_to(load_audio(path)[:MAX_SAMPLES], MIN_SAMPLES)
            x = torch.as_tensor(np.ascontiguousarray(wav, dtype=np.float32), device=self.device)[None]
            with torch.inference_mode():
                rows.append(self.model(x).reshape(-1).float().cpu().numpy())
        return normalize_l2(np.stack(rows).astype(np.float32))
