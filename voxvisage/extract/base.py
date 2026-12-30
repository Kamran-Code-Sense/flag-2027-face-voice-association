"""What every extractor shares."""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np


class Encoder:
    """One expert's extractor: media files in, one feature row per file out."""

    name: str
    modality: str  # "face" or "voice"
    dim: int
    # How many files `encode` receives at a time. Part of the recipe: an encoder that processes a batch jointly gives
    # values that depend, in their last digits, on which files share a batch.
    batch_size: int

    def __init__(self, device: str = "cpu"):
        self.device = device

    def load(self) -> None:
        """Load the weights (a no-op once loaded)."""
        raise NotImplementedError

    def encode(self, paths: Sequence[Path]) -> np.ndarray:
        """The features of ``paths``, shape (len(paths), dim), float32."""
        raise NotImplementedError

    @property
    def stats(self) -> dict[str, int]:
        """Counts worth recording in a cache's manifest (for example faces found and not found)."""
        return {}


def resolve_device(requested: str) -> str:
    """``requested``, or 'cpu' when it names CUDA and this environment's PyTorch cannot use it."""
    if not str(requested).startswith("cuda"):
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return requested
    except ImportError:
        pass
    print("[extract] CUDA is not available in this environment; using the CPU.", flush=True)
    return "cpu"


def indexed_cuda(device: str) -> str:
    """'cuda' as 'cuda:0': SpeechBrain selects GPUs by index."""
    return "cuda:0" if device == "cuda" else device


def limit_cpu_threads(torch, device: str) -> None:
    """On the CPU, at most four threads."""
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 4))


@contextmanager
def tensors_only_loading() -> Iterator[None]:
    """Make bare ``torch.load`` calls inside the block read tensors only.

    SpeechBrain reads its checkpoints with a bare ``torch.load``, which can unpickle arbitrary objects under
    PyTorch < 2.6. The files hold plain tensors, so this reads them without running any code from them.
    """
    previous = os.environ.get("TORCH_FORCE_WEIGHTS_ONLY_LOAD")
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    try:
        yield
    finally:
        if previous is None:
            del os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"]
        else:
            os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = previous
