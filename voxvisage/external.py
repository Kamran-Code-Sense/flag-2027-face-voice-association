"""External speaker sets: the pools the heads are pretrained on.

A set lives under ``<data>/external/<name>/``::

    pairs.txt        one clip a line: <id> <label> <voice> <face> <speaker> ...   (id: <set>_<speaker>-<video>_<clip>)
    speakers.csv     <speaker>,<m|f|u> a line
    manifest.json    must record that the language filter and the identity check have run

and its features in the cache under the split ``ext_<name>``. The two organizers' experts are read from the caches of
the extractors that reproduce them (vggface_dag, ecapa_vox2).
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cache import FeatureCache
from .challenge import contiguous_labels
from .experts import REPRODUCED_BY, STANDARDIZED
from .features import normalize_l2, standardize

# Sets that sample VoxCeleb2's development speakers share people: such a speaker carries the label of the first of
# these sets listed, and a clip an earlier set already holds is left out.
VOX2_DEV_SETS = ("vox2dev", "vox2bil", "vox2dev_b")
VALIDATION_SPEAKERS = 300
TRIAL_KINDS = ("standard", "same_gender")


def load_external_set(data_root: Path, cache: FeatureCache, name: str, faces: Sequence[str], voices: Sequence[str]):
    """Every listed row's raw features per (modality, expert), in pairs.txt order, with the rows' ids and speakers."""
    text = (Path(data_root) / "external" / name / "pairs.txt").read_text(encoding="utf-8")
    rows = [r.split() for r in text.splitlines() if r.strip()]
    ids, speakers = [r[0] for r in rows], [r[4] for r in rows]
    raw: dict[tuple[str, str], np.ndarray] = {}
    for modality, experts in (("face", faces), ("voice", voices)):
        for m in experts:
            feats, cached, _ = cache.load(modality, REPRODUCED_BY.get(m, m), f"ext_{name}")
            pos = {pid: i for i, pid in enumerate(cached)}
            missing = [pid for pid in ids if pid not in pos]
            if missing:
                raise ValueError(f"ext_{name} cache of {modality}/{m} lacks {len(missing)} listed rows")
            raw[(modality, m)] = np.asarray(feats)[[pos[pid] for pid in ids]]
    return raw, ids, speakers


def load_external_sets(data_root: Path, cache: FeatureCache, names: Sequence[str], faces, voices):
    """Several sets stacked in the order given: the features, ids and speakers of every row, and each row's set.

    Every set must have passed the language filter and the identity check. Among VOX2_DEV_SETS, a speaker dropped by
    any listed set's checks is left out of all of them.
    """
    data_root = Path(data_root)
    dropped: set[str] = set()
    for name in names:
        manifest = json.loads((data_root / "external" / name / "manifest.json").read_text(encoding="utf-8"))
        if not manifest.get("language_filtered") or "identity_check" not in manifest:
            raise ValueError(f"{name}: run the language filter and the identity check first")
        if name in VOX2_DEV_SETS:
            for check in ("identity_check", "cross_set_check", "shared_drops"):
                dropped |= {s.removeprefix(f"{name}_") for s in manifest.get(check, {}).get("dropped_speakers", [])}
    first_dev = next((n for n in names if n in VOX2_DEV_SETS), None)
    seen: set[str] = set()
    raws, ids, speakers, sets = [], [], [], []
    for name in names:
        raw, row_ids, row_speakers = load_external_set(data_root, cache, name, faces, voices)
        if name in VOX2_DEV_SETS:
            keep = []
            for r, (pid, spk) in enumerate(zip(row_ids, row_speakers, strict=True)):
                person, clip = spk.removeprefix(f"{name}_"), pid.removeprefix(f"{name}_")
                if person not in dropped and clip not in seen:
                    seen.add(clip)
                    keep.append(r)
            raw = {key: x[keep] for key, x in raw.items()}
            row_ids = [row_ids[r] for r in keep]
            row_speakers = [f"{first_dev}_{row_speakers[r].removeprefix(f'{name}_')}" for r in keep]
        raws.append(raw)
        ids += row_ids
        speakers += row_speakers
        sets += [name] * len(row_ids)
    return {key: np.vstack([r[key] for r in raws]) for key in raws[0]}, ids, speakers, sets


def alignment_groups(sets: Sequence[str], one_group: str = "") -> list[str]:
    """Each row's alignment group: its set, except that every set whose name starts with ``one_group`` forms one
    group (snapshots of one source through one pipeline, where a small snapshot's own statistics are noisy)."""
    if not one_group:
        return list(sets)
    return [one_group if s.startswith(one_group) else s for s in sets]


def read_speaker_marks(data_root: Path, names: Sequence[str]) -> dict[str, str]:
    """speaker -> 'm', 'f' or 'u' over the listed sets' speakers.csv files."""
    marks: dict[str, str] = {}
    for name in names:
        for line in (Path(data_root) / "external" / name / "speakers.csv").read_text(encoding="utf-8").split():
            speaker, mark = line.split(",")
            marks[speaker] = mark
    return marks


@dataclass
class Pool:
    """A pretraining pool, processed and split.

    ``faces`` and ``voices`` hold every kept row's head input. ``train_rows`` index them; ``labels`` are their class
    indices and ``class_female`` each class's gender. ``validation`` maps a trial kind to (face rows, voice rows,
    labels): per held-out clip, one genuine and one impostor trial.
    """

    faces: np.ndarray
    voices: np.ndarray
    blocks_f: list[int]
    blocks_v: list[int]
    train_rows: np.ndarray
    labels: np.ndarray
    class_female: list[bool]
    validation: dict[str, tuple[list[int], list[int], np.ndarray]]
    n_validation_rows: int


def build_pool(
    data_root: Path,
    cache: FeatureCache,
    names: Sequence[str],
    faces: Sequence[str],
    voices: Sequence[str],
    one_group: str = "",
) -> Pool:
    """Load the sets, keep the speakers with a known gender, process each alignment group on its own, hold out the
    validation speakers and draw their trials.

    Each expert of each group is z-scored where it is standardised, put on the unit sphere, centred on the group's own
    rows and put back on the sphere.
    """
    raw, ids, speakers, sets = load_external_sets(data_root, cache, names, faces, voices)
    marks = read_speaker_marks(data_root, names)
    keep = [i for i, s in enumerate(speakers) if marks.get(s) in ("m", "f")]
    raw = {k: np.asarray(x)[keep] for k, x in raw.items()}
    ids, speakers, sets = [ids[i] for i in keep], [speakers[i] for i in keep], [sets[i] for i in keep]
    groups = alignment_groups(sets, one_group)
    groups_arr = np.asarray(groups)
    blocks: dict[tuple[str, str], np.ndarray] = {}
    for (modality, m), x in raw.items():
        x = np.asarray(x, dtype=np.float64)
        out = np.empty(x.shape, dtype=np.float32)
        for g in sorted(set(groups)):
            r = np.flatnonzero(groups_arr == g)
            z = x[r]
            if m in STANDARDIZED:
                z = standardize(m, z, {m: (z.mean(axis=0), z.std(axis=0))})
            z = normalize_l2(np.asarray(z, dtype=np.float32))
            out[r] = normalize_l2((z - z.mean(axis=0)).astype(np.float32))
        blocks[(modality, m)] = out
    f_all = np.hstack([blocks[("face", m)] for m in faces]).astype(np.float32)
    v_all = np.hstack([blocks[("voice", m)] for m in voices]).astype(np.float32)

    speakers_sorted = sorted(set(speakers))
    held_out = set(random.Random(0).sample(speakers_sorted, min(VALIDATION_SPEAKERS, len(speakers_sorted) // 5)))
    train_rows = np.asarray([i for i, s in enumerate(speakers) if s not in held_out], dtype=np.int64)
    val_rows = [i for i, s in enumerate(speakers) if s in held_out]
    labels, classes = contiguous_labels(speakers, train_rows)

    def video_of(pair_id: str) -> str:
        return pair_id.split("-", 1)[1].rsplit("_", 1)[0]

    by_speaker: dict[str, list[int]] = {}
    for r in val_rows:
        by_speaker.setdefault(speakers[r], []).append(int(r))
    val_speakers = sorted(by_speaker)
    validation = {}
    for kind in TRIAL_KINDS:  # per clip and kind: a genuine trial (another video if there is one) and an impostor
        rng = random.Random(f"val:{kind}")
        face_rows, voice_rows, trial_labels = [], [], []
        for s in val_speakers:
            others_ok = [o for o in val_speakers if o != s and (kind == "standard" or marks[o] == marks[s])]
            for r in by_speaker[s]:
                own = [x for x in by_speaker[s] if x != r]
                if not own or not others_ok:
                    continue
                other_video = [x for x in own if video_of(ids[x]) != video_of(ids[r])]
                face_rows += [rng.choice(other_video or own), rng.choice(by_speaker[rng.choice(others_ok)])]
                voice_rows += [r, r]
                trial_labels += [1, 0]
        validation[kind] = (face_rows, voice_rows, np.asarray(trial_labels))
    return Pool(
        faces=f_all,
        voices=v_all,
        blocks_f=[int(blocks[("face", m)].shape[1]) for m in faces],
        blocks_v=[int(blocks[("voice", m)].shape[1]) for m in voices],
        train_rows=train_rows,
        labels=labels,
        class_female=[marks[c] == "f" for c in classes],
        validation=validation,
        n_validation_rows=len(val_rows),
    )
