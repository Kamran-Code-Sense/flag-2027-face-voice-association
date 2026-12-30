"""Score archives: the zip a scorer reads.

An archive holds one text file per track. Each line is ``<pair id> <value>``, where the value is a distance: lower
means more likely the same person. Values are written exactly as computed, with six decimals; nothing is shifted or
rescaled, since only their order matters and no statistic of a track may be used.
"""

from __future__ import annotations

import zipfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .tracks import Track


def write_archive(path: str | Path, distances: Mapping[str, np.ndarray], tracks: Mapping[str, Track]) -> Path:
    """Validate every track's distances, then write the archive (through a partial file)."""
    path = Path(path)
    checked: dict[str, np.ndarray] = {}
    for key, track in tracks.items():
        if key not in distances:
            raise ValueError(f"No distances for track '{key}'.")
        d = np.asarray(distances[key], dtype=np.float64)
        if d.shape != (len(track),):
            raise ValueError(f"Track '{key}' has {d.size} value(s) for {len(track)} trials.")
        if not np.all(np.isfinite(d)):
            raise ValueError(f"Track '{key}' holds a non-finite value.")
        checked[key] = d
    files = {}
    for key, track in tracks.items():
        lines = [f"{pid} {float(d):.6f}\n" for pid, d in zip(track.pair_ids, checked[key], strict=True)]
        files[track.score_file] = "".join(lines)
    return _write_zip(path, files)


def _write_zip(path: Path, files: Mapping[str, str]) -> Path:
    """Write named text files as a zip, through a partial file. The entries carry a fixed date, so the same scores
    always give the same bytes (and the same sha256)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, text in files.items():
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            zf.writestr(info, text, compress_type=zipfile.ZIP_DEFLATED)
    partial.replace(path)
    return path


def read_archive(path: str | Path) -> dict[str, tuple[list[str], np.ndarray]]:
    """File name -> (pair ids, values) for every text file of an archive, by sorted file name."""
    out: dict[str, tuple[list[str], np.ndarray]] = {}
    with zipfile.ZipFile(path) as z:
        for name in sorted(n for n in z.namelist() if n.endswith(".txt")):
            rows = [line.split() for line in z.read(name).decode("utf-8").splitlines() if line.strip()]
            if any(len(r) != 2 for r in rows):
                raise ValueError(f"{path}: {name}: lines must be '<pair id> <value>'")
            out[name] = ([r[0] for r in rows], np.asarray([float(r[1]) for r in rows], dtype=np.float64))
    return out


def write_files(path: str | Path, files: Mapping[str, tuple[list[str], np.ndarray]]) -> Path:
    """Write already-named score files (a fusion's output) as an archive."""
    texts = {
        name: "".join(f"{i} {x:.6f}\n" for i, x in zip(ids, values, strict=True))
        for name, (ids, values) in files.items()
    }
    return _write_zip(Path(path), texts)


def compare_archives(a: str | Path, b: str | Path) -> dict[str, float]:
    """How far two archives are apart: the largest absolute difference, the share of differing values, and the mean
    per-file Spearman correlation. The files and their pair ids must match."""
    fa, fb = read_archive(a), read_archive(b)
    if list(fa) != list(fb):
        raise ValueError("the two archives hold different files")
    worst, differ, total, rhos = 0.0, 0, 0, []
    for name in fa:
        (ids_a, va), (ids_b, vb) = fa[name], fb[name]
        if ids_a != ids_b:
            raise ValueError(f"{name}: the pair ids differ")
        diff = np.abs(va - vb)
        worst, differ, total = max(worst, float(diff.max(initial=0.0))), differ + int((diff > 0).sum()), total + len(va)
        rhos.append(_spearman(va, vb))
    return {
        "largest_difference": worst,
        "share_differing": differ / max(1, total),
        "mean_spearman": float(np.mean(rhos)),
    }


def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = _ranks(a), _ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])
