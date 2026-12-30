"""Reading clips and images."""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


def load_audio(path: str | Path) -> np.ndarray:
    """A clip as a float32 mono waveform at 16 kHz: channels averaged, then resampled with a polyphase filter."""
    import soundfile as sf

    data, rate = sf.read(str(path), dtype="float32", always_2d=False)
    wav = np.asarray(data, dtype=np.float32)
    if wav.ndim == 2:  # (samples, channels)
        wav = np.asarray(wav.mean(axis=1), dtype=np.float32)
    elif wav.ndim != 1:
        raise ValueError(f"{path}: expected a 1-D or 2-D waveform, got shape {wav.shape}")
    rate = int(rate)
    if rate != SAMPLE_RATE:
        from scipy.signal import resample_poly

        g = gcd(rate, SAMPLE_RATE)
        wav = np.asarray(resample_poly(wav, SAMPLE_RATE // g, rate // g), dtype=np.float32)
    if wav.size == 0:
        raise ValueError(f"{path}: empty waveform")
    return wav


def repeat_to(wav: np.ndarray, samples: int) -> np.ndarray:
    """``wav`` repeated up to ``samples`` when it is shorter (an encoder's front end needs some frames)."""
    if len(wav) >= samples:
        return wav
    return np.tile(wav, int(np.ceil(samples / len(wav))))[:samples]


def open_rgb(path: str | Path):
    """An image file as an RGB PIL image."""
    from PIL import Image

    with Image.open(path) as img:
        return img.convert("RGB")


def rgb_array(path: str | Path) -> np.ndarray:
    """An image file as an (H, W, 3) uint8 RGB array."""
    return np.asarray(open_rgb(path), dtype=np.uint8)
