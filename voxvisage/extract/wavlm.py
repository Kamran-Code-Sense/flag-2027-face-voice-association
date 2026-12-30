"""`wavlm`: WavLM Base+ fine-tuned for speaker verification (microsoft/wavlm-base-plus-sv, CC BY-SA 3.0).

The first five seconds of each clip, every clip encoded alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..features import normalize_l2
from .base import Encoder, limit_cpu_threads
from .media import SAMPLE_RATE, load_audio

MODEL = "microsoft/wavlm-base-plus-sv"
MAX_SAMPLES = SAMPLE_RATE * 5


class WavLM(Encoder):
    name, modality, dim, batch_size = "wavlm", "voice", 512, 8

    def __init__(self, device: str = "cpu"):
        super().__init__(device)
        self.model = None
        self.feature_extractor = None

    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

        limit_cpu_threads(torch, self.device)
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL)
        self.model = AutoModelForAudioXVector.from_pretrained(MODEL).eval().to(self.device)

    def encode(self, paths: Sequence[Path]) -> np.ndarray:
        import torch

        self.load()
        rows = []
        for path in paths:
            wav = load_audio(path)[:MAX_SAMPLES]
            features = self.feature_extractor([wav], sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
            values = features.input_values.to(self.device)
            # A mask is passed only when it masks something: an all-ones mask changes no value.
            mask = getattr(features, "attention_mask", None)
            with torch.inference_mode():
                if mask is not None and not bool(mask.all()):
                    out = self.model(values, attention_mask=mask.to(self.device)).embeddings
                else:
                    out = self.model(values).embeddings
            rows.append(out.cpu().numpy().squeeze(0))
        return normalize_l2(np.stack(rows, axis=0))
