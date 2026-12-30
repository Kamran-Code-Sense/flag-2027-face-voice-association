"""The challenge's training set.

Layout, under the raw data root::

    train_set/train_set/train_English.txt        <pair id> <label> <voice> <face> <speaker> <class index>
    train_set/features/faces/train_English_faces.csv     the organizers' VGG-Face features, last column the class index
    train_set/features/voices/train_English_voices.csv   the organizers' ECAPA features, last column the class index
    FLAG_Grand_Challenge_2027_15_09_2027/meta_file_train_set.csv    <speaker>,<m|f>
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cache import FeatureCache
from .experts import OFFICIAL_FEATURES
from .tracks import read_feature_csv

TRAIN_SPLIT = "train_English"
TRAIN_LIST = Path("train_set") / "train_set" / "train_English.txt"
SPEAKER_META = Path("FLAG_Grand_Challenge_2027_15_09_2027") / "meta_file_train_set.csv"
OFFICIAL_CSV = {
    "vggface": Path("train_set") / "features" / "faces" / "train_English_faces.csv",
    "ecapa": Path("train_set") / "features" / "voices" / "train_English_voices.csv",
}


@dataclass(frozen=True)
class TrainingSet:
    """The training rows in list order, and every speaker's gender ('female' or 'male')."""

    pair_ids: tuple[str, ...]
    speakers: tuple[str, ...]
    class_idx: np.ndarray
    genders: dict[str, str]

    def __len__(self) -> int:
        return len(self.pair_ids)


def read_speaker_genders(path: str | Path) -> dict[str, str]:
    genders: dict[str, str] = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if not any(cell.strip() for cell in row):
                continue
            speaker, raw = row[0].strip(), row[1].strip().lower()
            if raw not in ("f", "female", "m", "male"):
                raise ValueError(f"Unknown gender '{row[1]}' for speaker '{speaker}' in {path}.")
            genders[speaker] = "female" if raw.startswith("f") else "male"
    return genders


def load_training_set(raw_root: str | Path) -> TrainingSet:
    raw_root = Path(raw_root)
    ids, speakers, classes = [], [], []
    for number, line in enumerate((raw_root / TRAIN_LIST).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 6 or not parts[5].isdigit():
            raise ValueError(f"{TRAIN_LIST}, line {number}: expected six fields ending in the class index.")
        ids.append(parts[0])
        speakers.append(parts[4])
        classes.append(int(parts[5]))
    genders = read_speaker_genders(raw_root / SPEAKER_META)
    missing = sorted(set(speakers) - genders.keys())
    if missing:
        raise ValueError(f"No gender for {len(missing)} training speaker(s), e.g. {missing[:5]}.")
    return TrainingSet(tuple(ids), tuple(speakers), np.asarray(classes, dtype=np.int64), genders)


def training_raw_features(
    experts: Sequence[str], modality: str, training: TrainingSet, raw_root: str | Path, cache: FeatureCache
) -> dict[str, np.ndarray]:
    """Each expert's raw features of the training rows, in list order: the organizers' CSVs or the cache."""
    out: dict[str, np.ndarray] = {}
    for expert in experts:
        if expert in OFFICIAL_FEATURES:
            feats, classes = read_feature_csv(Path(raw_root) / OFFICIAL_CSV[expert], speaker_column=True)
            if classes is None or not np.array_equal(classes, training.class_idx):
                raise ValueError(f"The class column of {OFFICIAL_CSV[expert]} does not match the training list.")
        else:
            feats, ids, _ = cache.load(modality, expert, TRAIN_SPLIT)
            if ids != list(training.pair_ids):
                raise ValueError(f"Cached {modality}/{expert} rows do not match the training list's order.")
        out[expert] = np.asarray(feats)
    return out


def contiguous_labels(row_speakers: Sequence[str], rows) -> tuple[np.ndarray, list[str]]:
    """The speakers of ``rows`` as class indices 0..K-1, in sorted speaker order."""
    classes = sorted({row_speakers[i] for i in rows})
    index = {s: i for i, s in enumerate(classes)}
    return np.array([index[row_speakers[i]] for i in rows], dtype=np.int64), classes
