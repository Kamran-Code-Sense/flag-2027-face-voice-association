"""Feature caches on disk: one expert's features of one split.

Layout, under the cache's base directory::

    <modality>/<expert>/<split>_embeddings.npy    float32, one row per item
    <modality>/<expert>/<split>_ids.json          the items' ids, in row order
    <modality>/<expert>/<split>_manifest.json     counts, sha256 of both files, the extraction version

A cache is trusted only if both files match the manifest's sha256 and the manifest carries the current extraction
version of its expert.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .experts import EXTRACTION_VERSIONS


def sha256_of(path: str | Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def code_commit() -> str:
    """The commit of the code that writes a cache, recorded in its manifest ('unknown' outside a git checkout)."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(Path(__file__).resolve().parent), stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


def _component(value: str, what: str) -> str:
    if not value or value in (".", "..") or any(ch in value for ch in ("/", "\\", ":")) or "\x00" in value:
        raise ValueError(f"Invalid cache {what} {value!r}: it must be a plain name without path separators.")
    return value


class FeatureCache:
    """Reads and writes the caches under ``base_dir``."""

    def __init__(self, base_dir: str | Path = "data/cache"):
        self.base_dir = Path(base_dir)

    def paths(self, modality: str, expert: str, split: str) -> tuple[Path, Path, Path]:
        """(embeddings, ids, manifest) of one split."""
        folder = self.base_dir / _component(modality, "modality") / _component(expert, "expert")
        split = _component(split, "split")
        return (
            folder / f"{split}_embeddings.npy",
            folder / f"{split}_ids.json",
            folder / f"{split}_manifest.json",
        )

    def exists(self, modality: str, expert: str, split: str) -> bool:
        return all(p.exists() for p in self.paths(modality, expert, split))

    def load(self, modality: str, expert: str, split: str) -> tuple[np.ndarray, list[str], dict[str, Any]]:
        """The verified features, ids and manifest of one split."""
        npy_path, ids_path, manifest_path = self.paths(modality, expert, split)
        for path in (npy_path, ids_path, manifest_path):
            if not path.exists():
                raise FileNotFoundError(f"Missing cache file: {path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        where = f"{modality}/{expert}/{split}"
        for field, expected in (("modality", modality), ("model_name", expert), ("split", split)):
            if manifest.get(field) != expected:
                raise ValueError(f"{manifest_path} was written for {field}='{manifest.get(field)}', not '{expected}'.")
        if sha256_of(npy_path) != manifest["npy_sha256"]:
            raise ValueError(f"Integrity check failed for {npy_path}: its sha256 is not the manifest's.")
        if manifest.get("ids_sha256") is not None and sha256_of(ids_path) != manifest["ids_sha256"]:
            raise ValueError(f"Integrity check failed for {ids_path}: its sha256 is not the manifest's.")
        embeddings = np.load(npy_path)
        ids = json.loads(ids_path.read_text(encoding="utf-8"))
        if len(ids) != embeddings.shape[0] or len(ids) != manifest["num_samples"]:
            raise ValueError(
                f"Cache {where}: {len(ids)} ids, {embeddings.shape[0]} rows, manifest {manifest['num_samples']}."
            )
        expected_version = EXTRACTION_VERSIONS.get(expert)
        found_version = manifest.get("extra", {}).get("extraction_version")
        if expected_version is None:
            raise KeyError(f"No extraction version is known for '{expert}'.")
        if found_version != expected_version:
            raise ValueError(
                f"Cache {where} carries extraction version {found_version}; the current {expert} pipeline is "
                f"version {expected_version}. Extract it again."
            )
        return embeddings, list(ids), manifest

    def save(
        self,
        modality: str,
        expert: str,
        split: str,
        embeddings: np.ndarray,
        ids: list[str],
        multi_segment: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """Write one split's cache (through temporary files, so a crash never leaves half a cache).

        ``extra`` adds fields to the manifest's record of the extraction (counts, the encoder's name).
        """
        stored = np.asarray(embeddings, dtype=np.float32)
        if stored.ndim != 2 or len(ids) != stored.shape[0]:
            raise ValueError(f"Expected (n, d) features and n ids, got {stored.shape} and {len(ids)} ids.")
        if not np.all(np.isfinite(stored)):
            raise ValueError(f"Refusing to cache {modality}/{expert}/{split}: the features hold NaN or infinity.")
        npy_path, ids_path, manifest_path = self.paths(modality, expert, split)
        npy_path.parent.mkdir(parents=True, exist_ok=True)
        tag = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
        npy_part = npy_path.with_name(f"{split}_embeddings.{tag}.part.npy")
        ids_part = ids_path.with_name(f"{split}_ids.{tag}.part.json")
        try:
            with open(npy_part, "wb") as f:
                np.save(f, stored)
            ids_part.write_text(json.dumps(list(ids), indent=2), encoding="utf-8")
            manifest = {
                "model_name": expert,
                "modality": modality,
                "embedding_dim": int(stored.shape[1]),
                "split": split,
                "num_samples": int(stored.shape[0]),
                "npy_sha256": sha256_of(npy_part),
                "ids_sha256": sha256_of(ids_part),
                "git_commit": code_commit(),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "extra": {
                    **(extra or {}),
                    "extraction_version": EXTRACTION_VERSIONS[expert],
                    "multi_segment": bool(multi_segment),
                },
            }
            manifest_path.unlink(missing_ok=True)
            npy_part.replace(npy_path)
            ids_part.replace(ids_path)
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        finally:
            npy_part.unlink(missing_ok=True)
            ids_part.unlink(missing_ok=True)
        return npy_path.parent
