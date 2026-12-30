"""The frozen experts of the system and how their features are stored.

Three face experts and five voice experts. Two of them, ``vggface`` and ``ecapa``, are the challenge organizers' own
pre-extracted features: they are read from the organizers' CSV files where those exist (the training set and each
track). For any other media (external speakers, or a track that comes without CSV files) the same features are
computed by the extractors ``vggface_dag`` and ``ecapa_vox2``.
"""

from __future__ import annotations

FACE_EXPERTS = ("clip_face", "face_biometrics", "vggface")
VOICE_EXPERTS = ("ecapa", "resnet_tdnn", "wavlm", "redimnet2", "ecapa2")

# Expert -> its modality, for the two that come as the organizers' CSV features.
OFFICIAL_FEATURES = {"vggface": "face", "ecapa": "voice"}

# Expert -> the extractor that reproduces it where no CSV file exists.
REPRODUCED_BY = {"vggface": "vggface_dag", "ecapa": "ecapa_vox2"}

# Hand-crafted measurements have mixed units, so they are z-scored and clipped before any L2 normalisation, with the
# mean and standard deviation of the training rows of the model that uses them. The statistics travel with the model.
STANDARDIZED = frozenset({"face_biometrics"})
STANDARDIZE_CLIP = 5.0

# The preprocessing version each cache must carry. A cache written by another version of an extractor is refused,
# so features of two pipelines can never be mixed.
EXTRACTION_VERSIONS = {
    "clip_face": 1,
    "face_biometrics": 2,
    "vggface_dag": 1,
    "ecapa_vox2": 1,
    "resnet_tdnn": 1,
    "wavlm": 1,
    "redimnet2": 2,
    "ecapa2": 2,
}

BIOMETRICS = "face_biometrics"  # the target of the HELM head's bridge loss; it must be among the faces


def modality_of(expert: str) -> str:
    """'face' or 'voice' for one of the system's experts or extractors."""
    if expert in FACE_EXPERTS or expert == "vggface_dag":
        return "face"
    if expert in VOICE_EXPERTS or expert == "ecapa_vox2":
        return "voice"
    raise KeyError(f"'{expert}' is not one of this system's experts")
