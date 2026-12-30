"""`clip_face`: CLIP ViT-L/14 image embeddings of the face crop (openai/clip-vit-large-patch14, MIT).

Face-recognition embeddings keep identity only, while a voice also carries age, gender, ethnicity and build. CLIP's
image embeddings, trained against free text, encode such attributes. The whole crop is encoded, hair and context
included, with CLIP's own preprocessing (the PIL backend).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..features import normalize_l2
from .base import Encoder
from .media import open_rgb

MODEL = "openai/clip-vit-large-patch14"


class ClipFace(Encoder):
    name, modality, dim, batch_size = "clip_face", "face", 768, 32

    def __init__(self, device: str = "cpu"):
        super().__init__(device)
        self.model = None
        self.processor = None

    def load(self) -> None:
        if self.model is not None:
            return
        from transformers import CLIPImageProcessorPil, CLIPVisionModelWithProjection

        self.processor = CLIPImageProcessorPil.from_pretrained(MODEL)
        self.model = CLIPVisionModelWithProjection.from_pretrained(MODEL, use_safetensors=True).eval().to(self.device)

    def encode(self, paths: Sequence[Path]) -> np.ndarray:
        import torch

        images = [open_rgb(path) for path in paths]
        self.load()
        batch = self.processor(images=images, return_tensors="pt")
        with torch.inference_mode():
            embeddings = self.model(pixel_values=batch["pixel_values"].to(self.device)).image_embeds
        return normalize_l2(embeddings.float().cpu().numpy())
