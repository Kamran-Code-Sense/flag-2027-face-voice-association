"""Checking the encoders' weight files against the record of the files the submitted features were made with.

The record (configs/weights.sha256) holds one file a line: ``<sha256>  <size>  <name>``. A name is

- ``<repository>@<revision>/<file>``: a Hugging Face Hub file, looked up in the Hub's cache. Loading with the Hub
  offline reads the revision the cache's ``refs/main`` points to, so that must be the recorded revision too, unless
  one of the cache's ``refs/pr`` entries points to it;
- ``<pack>/<file>``: an InsightFace file, looked up in ``~/.insightface/models``.

Nothing is downloaded or changed.
"""

from __future__ import annotations

import os
from pathlib import Path

from .cache import sha256_of

DEFAULT_RECORD = Path(__file__).resolve().parent.parent / "configs" / "weights.sha256"


def hub_cache() -> Path:
    """The Hugging Face Hub's cache folder, as the Hub's own library resolves it."""
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def read_record(path: str | Path) -> list[tuple[str, int, str]]:
    """(sha256, size, name) of every recorded file."""
    entries = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            digest, size, name = line.split()
            entries.append((digest, int(size), name))
    return entries


def check_weights(
    record: str | Path = DEFAULT_RECORD, hub: str | Path | None = None, insightface: str | Path | None = None
) -> tuple[int, list[str]]:
    """(the number of files that match their record, one line per file that is missing or differs)."""
    hub = Path(hub) if hub is not None else hub_cache()
    insightface = Path(insightface) if insightface is not None else Path.home() / ".insightface" / "models"
    matching, problems = 0, []
    for digest, size, name in read_record(record):
        if "@" in name:
            repository, rest = name.split("@", 1)
            revision, file = rest.split("/", 1)
            folder = hub / f"models--{repository.replace('/', '--')}"
            path = folder / "snapshots" / revision / file
            main = folder / "refs" / "main"
            main_revision = main.read_text(encoding="utf-8").strip() if main.is_file() else None
            on_pr = any(
                p.read_text(encoding="utf-8").strip() == revision
                for p in (folder / "refs").rglob("*")
                if p.is_file() and "pr" in p.parts
            )
            if main_revision != revision and not on_pr:
                problems.append(f"DIFFERS {name}: the cache's refs/main is {main_revision}, not the recorded revision")
                continue
        else:
            path = insightface / name
        if not path.is_file():
            problems.append(f"MISSING {name} ({path})")
        elif path.stat().st_size != size or sha256_of(path) != digest:
            problems.append(f"DIFFERS {name}: its size or sha256 is not the recorded one ({path})")
        else:
            matching += 1
    return matching, problems
