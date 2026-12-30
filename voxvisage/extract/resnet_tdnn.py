"""`resnet_tdnn`: SpeechBrain's ResNet-34-TDNN speaker encoder (speechbrain/spkrec-resnet-voxceleb, Apache-2.0).

The first five seconds of each clip. Clips of one batch that all have the same length (in practice: all five
seconds or longer) are encoded together; otherwise each clip is encoded alone, so nothing is ever padded.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..features import normalize_l2
from .base import Encoder, indexed_cuda, limit_cpu_threads, tensors_only_loading
from .media import SAMPLE_RATE, load_audio

SOURCE = "speechbrain/spkrec-resnet-voxceleb"
MAX_SAMPLES = SAMPLE_RATE * 5


class ResNetTdnn(Encoder):
    name, modality, dim, batch_size = "resnet_tdnn", "voice", 256, 8

    def __init__(self, device: str = "cpu"):
        super().__init__(indexed_cuda(device))
        self.model = None

    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        from speechbrain.inference.speaker import EncoderClassifier

        limit_cpu_threads(torch, self.device)
        with tensors_only_loading():
            self.model = EncoderClassifier.from_hparams(source=SOURCE, run_opts={"device": self.device})

    def _embed(self, torch, waves: np.ndarray) -> np.ndarray:
        """(n, samples) -> (n, 256), every row at its full length."""
        x = torch.tensor(waves, dtype=torch.float32, device=self.device)
        lengths = torch.ones(len(waves), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            return self.model.encode_batch(x, wav_lens=lengths).squeeze(1).cpu().numpy()

    def encode(self, paths: Sequence[Path]) -> np.ndarray:
        import torch

        self.load()
        waves = [load_audio(path)[:MAX_SAMPLES] for path in paths]
        if len(waves) > 1 and len({len(w) for w in waves}) == 1:
            return normalize_l2(self._embed(torch, np.stack(waves, axis=0)))
        return normalize_l2(np.stack([self._embed(torch, w[None])[0] for w in waves], axis=0))
