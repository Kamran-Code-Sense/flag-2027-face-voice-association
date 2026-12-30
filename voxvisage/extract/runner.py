"""Running an extractor over a list of media files and writing the cache.

Three kinds of list are extracted, each into its own cache split:

- a track set's four trial lists, into ``<prefix>_<condition>_<language>`` (``eval_no_gender_bengali``, ...);
- the challenge's training list, into ``train_English``;
- an external set's ``pairs.txt``, into ``ext_<set>``.

A media file that several rows share is encoded once. The files go to the encoder in the order of their first
appearance in the list, ``encoder.batch_size`` at a time; the cache then holds one row per list row, in list order.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from ..cache import FeatureCache
from ..experts import EXTRACTION_VERSIONS
from .base import Encoder

TRAIN_SPLIT = "train_English"
TRAIN_LIST = Path("train_set") / "train_set" / "train_English.txt"
SAVE_EVERY = 20  # batches between two saves of an unfinished run


def read_media_list(path: str | Path) -> tuple[list[str], list[Path], list[Path]]:
    """A list's row ids, voice files and face files.

    A line is ``<id> <voice> <face>`` (a test list) or ``<id> <label> <voice> <face> [...]`` (a training list or an
    external set). The media paths are relative to the list's folder and may not leave it.
    """
    path = Path(path)
    ids, voices, faces = [], [], []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) == 3:
            row_id, voice, face = parts
        elif len(parts) >= 4:
            row_id, _, voice, face = parts[:4]
        else:
            raise ValueError(f"{path}, line {number}: expected at least '<id> <voice> <face>'")
        for media in (voice, face):
            relative = Path(media)
            # anchor: a drive or a root, so "/etc/passwd" is refused on Windows too, where it is not absolute
            if relative.anchor or ".." in relative.parts:
                raise ValueError(f"{path}, line {number}: '{media}' leaves the list's folder")
        ids.append(row_id)
        voices.append(path.parent / voice)
        faces.append(path.parent / face)
    if not ids:
        raise ValueError(f"{path}: no rows")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: row ids are not unique")
    return ids, voices, faces


def track_lists(root: str | Path, prefix: str) -> list[tuple[str, Path]]:
    """(cache split, trial list) of a track set's four tracks, in the order they are extracted."""
    return [
        (f"{prefix}_{condition}_{language}", Path(root) / condition / f"{title}_test.txt")
        for condition in ("gender", "no_gender")
        for title, language in (("English", "english"), ("Bangla", "bengali"))
    ]


def training_list(raw_root: str | Path) -> tuple[str, Path]:
    return TRAIN_SPLIT, Path(raw_root) / TRAIN_LIST


def external_list(data_root: str | Path, name: str) -> tuple[str, Path]:
    if not name or not all(ch.islower() or ch.isdigit() or ch == "_" for ch in name):
        raise ValueError(f"external set names use lower-case letters, digits and '_', got {name!r}")
    return f"ext_{name}", Path(data_root) / "external" / name / "pairs.txt"


def _unfinished(cache: FeatureCache, encoder: Encoder, split: str) -> Path:
    return cache.paths(encoder.modality, encoder.name, split)[0].with_name(f"{split}_partial.npz")


def _run_key(encoder: Encoder, files: Sequence[Path]) -> str:
    """Identifies an unfinished run: the same extractor, version, batch size and files in the same order."""
    listing = "\n".join(str(p) for p in files)
    head = f"{encoder.name}\n{EXTRACTION_VERSIONS[encoder.name]}\n{encoder.batch_size}\n"
    return hashlib.sha256((head + listing).encode("utf-8")).hexdigest()


def _save_unfinished(path: Path, key: str, rows: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
    try:
        with open(part, "wb") as f:
            np.savez(f, key=np.array(key), rows=rows)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def _load_unfinished(path: Path, key: str, batch_size: int, dim: int) -> np.ndarray | None:
    """The rows an interrupted run of exactly this extraction finished, cut back to whole batches."""
    try:
        with np.load(path, allow_pickle=False) as z:
            if str(z["key"]) != key:
                return None
            rows = np.asarray(z["rows"], dtype=np.float32)
    except (OSError, ValueError, KeyError):
        return None
    if rows.ndim != 2 or rows.shape[1] != dim:
        return None
    return rows[: len(rows) - len(rows) % batch_size]


def encode_files(
    encoder: Encoder,
    files: Sequence[Path],
    unfinished: Path | None = None,
    log: Callable[[str], None] = print,
) -> np.ndarray:
    """One feature row per file, in order; the files are encoded ``encoder.batch_size`` at a time.

    With ``unfinished``, the rows are saved there every few batches, and a run that finds the file of an identical
    extraction continues after its last whole batch, so its batches are those of an uninterrupted run.
    """
    size, total = encoder.batch_size, len(files)
    key = _run_key(encoder, files)
    done = np.zeros((0, encoder.dim), dtype=np.float32)
    if unfinished is not None and unfinished.exists():
        kept = _load_unfinished(unfinished, key, size, encoder.dim)
        if kept is not None and len(kept) <= total:
            done = kept
            log(f"[extract] continuing after {len(done)} of {total} files")
    rows, t0, start = [done], time.time(), len(done)
    for number, i in enumerate(range(start, total, size)):
        batch = list(files[i : i + size])
        out = np.asarray(encoder.encode(batch), dtype=np.float32)
        if out.shape != (len(batch), encoder.dim):
            raise ValueError(f"{encoder.name} returned {out.shape} for {len(batch)} files of dimension {encoder.dim}")
        rows.append(out)
        finished = i + len(batch)
        if number % 5 == 0 or finished == total:
            speed = (finished - start) / max(time.time() - t0, 1e-9)
            log(f"  [{finished}/{total}] {speed:.2f} files/s, about {(total - finished) / speed / 60:.1f} min left")
        if unfinished is not None and number % SAVE_EVERY == 0 and finished < total:
            _save_unfinished(unfinished, key, np.concatenate(rows))
    return np.concatenate(rows)


def extract_list(
    encoder: Encoder,
    split: str,
    list_path: str | Path,
    cache: FeatureCache,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> bool:
    """Extract one list into ``cache`` under ``split``. Returns False when a current cache of it already exists."""
    ids, voices, faces = read_media_list(list_path)
    media = faces if encoder.modality == "face" else voices
    where = f"{encoder.modality}/{encoder.name}/{split}"
    if not force and cache.exists(encoder.modality, encoder.name, split):
        try:
            _, cached_ids, _ = cache.load(encoder.modality, encoder.name, split)
        except (ValueError, KeyError, OSError) as err:
            log(f"[extract] {where}: the existing cache is refused ({err}); extracting again")
        else:
            if cached_ids == ids:
                log(f"[extract] {where}: already extracted ({len(ids)} rows)")
                return False
            log(f"[extract] {where}: the existing cache holds other rows; extracting again")
    files = list(dict.fromkeys(media))
    missing = [p for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{where}: {len(missing)} of {len(files)} media files are missing, e.g. {missing[0]}")
    log(f"[extract] {where}: {len(ids)} rows, {len(files)} files")
    unfinished = _unfinished(cache, encoder, split)
    if force:
        unfinished.unlink(missing_ok=True)
    before = encoder.stats
    t0 = time.time()
    rows = encode_files(encoder, files, unfinished, log)
    row_of = {p: i for i, p in enumerate(files)}
    features = np.array([rows[row_of[p]] for p in media], dtype=np.float32)
    extra = {
        "encoder": type(encoder).__name__,
        "num_rows": len(ids),
        "num_files": len(files),
        "list": Path(list_path).name,
    }
    counts = {k: v - before.get(k, 0) for k, v in encoder.stats.items()}
    if counts:
        extra["counts"] = counts
        log(f"[extract] {where}: {json.dumps(counts)}")
    cache.save(encoder.modality, encoder.name, split, features, ids, extra=extra)
    unfinished.unlink(missing_ok=True)
    log(f"[extract] {where}: saved ({time.time() - t0:.0f}s)")
    return True
