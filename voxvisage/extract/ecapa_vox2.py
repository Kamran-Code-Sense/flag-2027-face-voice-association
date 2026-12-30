"""`ecapa_vox2`: the organizers' ECAPA-TDNN voice features, reproduced.

The organizers' features come from yangwang825/ecapa-tdnn-vox2 (a SpeechBrain ECAPA-TDNN trained on VoxCeleb2;
Apache-2.0): audio at 16 kHz mono, the whole clip, features -> mean and variance normalisation -> embedding. Here
every clip is encoded alone, so no value depends on padding, and the output is put on the unit sphere.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..features import normalize_l2
from .base import Encoder, indexed_cuda, tensors_only_loading
from .media import load_audio

REPO = "yangwang825/ecapa-tdnn-vox2"
REVISION = "c605f57148d4e910d4241eec714d7bc948220adb"


class EcapaVox2(Encoder):
    name, modality, dim, batch_size = "ecapa_vox2", "voice", 192, 8

    def __init__(self, device: str = "cpu"):
        super().__init__(device)
        self.model = None

    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        from huggingface_hub import snapshot_download
        from speechbrain.inference.interfaces import Pretrained
        from speechbrain.utils.fetching import LocalStrategy

        class Model(Pretrained):
            """The encoder class of the model's card."""

            MODULES_NEEDED = ["compute_features", "mean_var_norm", "embedding_model"]

            def encode_batch(self, wavs, wav_lens=None):
                if wav_lens is None:
                    wav_lens = torch.ones(wavs.shape[0], device=self.device)
                wavs, wav_lens = wavs.to(self.device).float(), wav_lens.to(self.device)
                feats = self.mods.mean_var_norm(self.mods.compute_features(wavs), wav_lens)
                return self.mods.embedding_model(feats, wav_lens)

        local = snapshot_download(REPO, revision=REVISION)
        with tensors_only_loading():
            self.model = Model.from_hparams(
                source=local,
                savedir=local,
                run_opts={"device": indexed_cuda(self.device)},
                local_strategy=LocalStrategy.COPY,
            )
        self.model.eval()

    def encode(self, paths: Sequence[Path]) -> np.ndarray:
        import torch

        self.load()
        rows = []
        with torch.no_grad():
            for path in paths:
                wav = torch.from_numpy(np.ascontiguousarray(load_audio(path), dtype=np.float32)).unsqueeze(0)
                rows.append(self.model.encode_batch(wav).squeeze().float().cpu().numpy())
        return normalize_l2(np.stack(rows))
