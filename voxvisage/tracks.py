"""The challenge's trial lists.

A track set (the dev set, or the evaluation phase's test inputs) holds four tracks::

    <root>/{no_gender,gender}/{English,Bangla}_test.txt       one trial per line: <pair id> <voice path> <face path>
    <root>/{no_gender,gender}/features/{English,Bangla}_test_{faces,voices}.csv    the organizers' features, optional

Scores are written to ``<track>/sub_score_v4_<Language>_<heard|unheard>.txt``, the names the scorer expects.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# (key, condition, language as the files name it, cache language, score file), in the order score files are written.
_TRACKS = (
    ("no_gender/english", "no_gender", "English", "english", "no_gender/sub_score_v4_English_heard.txt"),
    ("no_gender/bengali", "no_gender", "Bangla", "bengali", "no_gender/sub_score_v4_Bangla_unheard.txt"),
    ("gender/english", "gender", "English", "english", "gender/sub_score_v4_English_heard.txt"),
    ("gender/bengali", "gender", "Bangla", "bengali", "gender/sub_score_v4_Bangla_unheard.txt"),
)
TRACK_KEYS = tuple(t[0] for t in _TRACKS)


@dataclass
class Track:
    """One track: its trials in list order, and the organizers' features when their CSV files are present."""

    key: str  # "no_gender/english", ...
    condition: str  # "no_gender" or "gender"
    language: str  # "english" or "bengali"
    score_file: str  # the file's name inside a score archive
    pair_ids: list[str]
    voice_paths: list[Path]
    face_paths: list[Path]
    face_features: np.ndarray | None = None  # the organizers' VGG-Face features, (n, 4096)
    voice_features: np.ndarray | None = None  # the organizers' ECAPA features, (n, 192)

    def __len__(self) -> int:
        return len(self.pair_ids)

    def split_name(self, prefix: str) -> str:
        """The cache split of this track: ``<prefix>_<condition>_<language>`` (prefix: 'dev' or 'eval')."""
        return f"{prefix}_{self.condition}_{self.language}"


def read_feature_csv(path: str | Path, speaker_column: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
    """One of the organizers' feature files (no header): float32 features and, with ``speaker_column``, the integer
    class index held in the last column (the training files have one)."""
    import pandas as pd

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Feature CSV not found: {path}")
    data = pd.read_csv(path, header=None).values
    if speaker_column:
        features = data[:, :-1].astype(np.float32)
        labels = data[:, -1].astype(np.float64)
        if not np.all(np.isfinite(labels)) or not np.all(np.equal(labels, np.floor(labels))):
            raise ValueError(f"Non-integer speaker indices in feature CSV '{path}'.")
        speakers = labels.astype(int)
    else:
        features, speakers = data.astype(np.float32), None
    if not np.all(np.isfinite(features)):
        raise ValueError(f"Feature CSV '{path}' holds NaN or infinity.")
    return features, speakers


def read_trial_list(path: str | Path) -> tuple[list[str], list[Path], list[Path]]:
    """A test list's pair ids, voice paths and face paths (the paths relative to the list's folder)."""
    path = Path(path)
    ids, voices, faces = [], [], []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) == 3:
            pair_id, voice, face = parts
        elif len(parts) == 4:  # a labelled list: <pair id> <label> <voice> <face>
            pair_id, _, voice, face = parts
        else:
            raise ValueError(f"{path}, line {number}: expected '<pair id> <voice> <face>', got {len(parts)} fields.")
        ids.append(pair_id)
        voices.append(path.parent / voice)
        faces.append(path.parent / face)
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: pair ids are not unique.")
    return ids, voices, faces


def load_tracks(root: str | Path, load_features: bool = True) -> dict[str, Track]:
    """The four tracks under ``root``, keyed and ordered as TRACK_KEYS."""
    root = Path(root)
    tracks: dict[str, Track] = {}
    for key, condition, title, language, score_file in _TRACKS:
        folder = root / condition
        ids, voices, faces = read_trial_list(folder / f"{title}_test.txt")
        track = Track(key, condition, language, score_file, ids, voices, faces)
        if load_features:
            face_csv = folder / "features" / f"{title}_test_faces.csv"
            voice_csv = folder / "features" / f"{title}_test_voices.csv"
            if face_csv.exists() != voice_csv.exists():
                missing = voice_csv if face_csv.exists() else face_csv
                raise FileNotFoundError(
                    f"The organizers' feature CSVs come as a face and voice pair; missing {missing}."
                )
            if face_csv.exists():
                track.face_features, _ = read_feature_csv(face_csv)
                track.voice_features, _ = read_feature_csv(voice_csv)
                for name, feats in (("face", track.face_features), ("voice", track.voice_features)):
                    if len(feats) != len(ids):
                        raise ValueError(f"Track {key}: {len(feats)} {name} feature rows for {len(ids)} trials.")
        tracks[key] = track
    return tracks
