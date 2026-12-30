"""Extracting the experts' features.

Each expert is a frozen public encoder. Its module here holds everything that decides the values of its features:
which part of a clip or image the encoder sees, how inputs are grouped, how outputs are pooled, and which weights are
loaded. A cache carries its extractor's version (experts.EXTRACTION_VERSIONS), so features of two pipelines never mix.

The encoders need different libraries, so they run in separate environments (requirements/*.txt). An encoder's
libraries are imported only when it is loaded, and this package itself needs NumPy alone::

    python -m voxvisage extract --expert clip_face --cache data/cache --tracks data/raw/eval_set --device cuda
"""

from __future__ import annotations

import importlib

from .base import Encoder

# Extractor -> (its module here, its class, the environment that hosts it: requirements/<environment>.txt).
EXTRACTORS: dict[str, tuple[str, str, str]] = {
    "clip_face": ("clip_face", "ClipFace", "vision"),
    "vggface_dag": ("vggface_dag", "VggFaceDag", "vision"),
    "face_biometrics": ("face_biometrics", "FaceBiometrics", "landmarks"),
    "ecapa_vox2": ("ecapa_vox2", "EcapaVox2", "speechbrain"),
    "resnet_tdnn": ("resnet_tdnn", "ResNetTdnn", "speechbrain"),
    "redimnet2": ("redimnet2", "ReDimNet2", "speechbrain"),
    "wavlm": ("wavlm", "WavLM", "wavlm"),
    "ecapa2": ("ecapa2", "Ecapa2", "vision"),
}


def make_encoder(name: str, device: str = "cpu") -> Encoder:
    """The extractor called ``name``, not yet loaded."""
    if name not in EXTRACTORS:
        raise KeyError(f"'{name}' is not an extractor; choose from {sorted(EXTRACTORS)}")
    module, cls, _ = EXTRACTORS[name]
    return getattr(importlib.import_module(f".{module}", __name__), cls)(device=device)
