"""`face_biometrics`: 32 craniofacial and skin measurements of a face image.

Every image is measured through the 68 three-dimensional landmarks of its primary face (landmarks.py). The 25
geometric features are ratios of distances between landmarks in 3-D, so they do not depend on the image's scale and
depend little on head pose. The 7 skin features are colour and texture statistics of the two upper-cheek regions
that the landmarks outline.

The values are raw measurements (ratios, radians, 8-bit intensities, bits): they are not put on the unit sphere
here. A head z-scores them with its training rows' statistics (features.py).

iBUG landmark indices: jaw 0-16 (8: chin), brows 17-26, nose bridge 27-30 (27: nasion, 30: tip), nostrils 31-35
(33: under the nose), eyes 36-41 and 42-47 (36, 45: outer corners; 39, 42: inner corners), outer lips 48-59
(48, 54: corners; 51, 57: midpoints), inner lips 60-67 (62, 66: midpoints).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .base import Encoder
from .media import rgb_array

FEATURES = (
    # geometry: ratios of 3-D distances between landmarks
    "face_width_to_upper_height",  # cheekbone width / brow to upper lip
    "face_index",  # nasion to chin / cheekbone width
    "upper_face_index",  # nasion to mouth opening / cheekbone width
    "lower_face_ratio",  # under the nose to chin / nasion to chin
    "jaw_taper",  # jaw width / cheekbone width
    "chin_width",  # chin width / jaw width
    "jaw_angle",  # mean angle of the jaw at its two corners (radians)
    "nasal_index",  # nostril width / nose height
    "nose_length",  # nasion to nose tip / nasion to chin
    "nose_projection",  # nose tip to the nostrils' midpoint / nostril width
    "intercanthal",  # inner eye corners / outer eye corners
    "biocular",  # outer eye corners / cheekbone width
    "eye_fissure",  # eye length / outer eye corners
    "eye_aperture",  # eyelid opening / eye length
    "mouth_width",  # mouth corners / cheekbone width
    "mouth_intercanthal",  # mouth width / inner eye corners
    "upper_lip",  # upper lip height / under the nose to chin
    "lower_lip",  # lower lip height / under the nose to chin
    "philtrum",  # under the nose to upper lip / under the nose to chin
    "chin_height",  # lower lip to chin / nasion to chin
    "brow_eye",  # brow to upper eyelid / outer eye corners
    "brow_length",  # brow length / outer eye corners
    "midface_lower_ratio",  # nose height / under the nose to chin
    "midface_width",  # face width at the nose's base / cheekbone width
    "asymmetry",  # mean mismatch of left and right landmarks after reflection / outer eye corners
    # skin: the two upper-cheek regions
    "skin_luminance_mean",
    "skin_luminance_std",
    "skin_cb",
    "skin_cr",
    "skin_cr_cb",
    "wrinkle_density",  # mean |Laplacian| of the luminance / mean luminance
    "texture_entropy",  # entropy (bits) of the luminance's 32-bin histogram
)
MIRROR_PAIRS = (
    [(i, 16 - i) for i in range(8)]
    + [(17, 26), (18, 25), (19, 24), (20, 23), (21, 22), (31, 35), (32, 34)]
    + [(36, 45), (37, 44), (38, 43), (39, 42), (40, 47), (41, 46)]
    + [(48, 54), (49, 53), (50, 52), (59, 55), (58, 56), (60, 64), (61, 63), (67, 65)]
)
MIDLINE = (8, 27, 28, 29, 30, 33, 51, 57, 62, 66)
# The upper-cheek regions (lower eyelid, nostril, face contour), shrunk towards their centre so the masks stay on
# skin and off the eyelids, the nostrils and the background.
CHEEKS = ((41, 40, 31, 2, 1), (46, 47, 35, 14, 15))
CHEEK_SHRINK = 0.7
MIN_SKIN_PIXELS = 20
EPS = 1e-6


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / max(denominator, EPS))


def _angle(lmk: np.ndarray, vertex: int, a: int, b: int) -> float:
    u, v = lmk[a] - lmk[vertex], lmk[b] - lmk[vertex]
    cos = float(u @ v) / max(float(np.linalg.norm(u) * np.linalg.norm(v)), EPS)
    return float(np.arccos(np.clip(cos, -1.0, 1.0)))


def _asymmetry(lmk: np.ndarray, scale: float) -> float:
    """The mean distance between each left landmark and its right partner's reflection, over ``scale``."""
    left = lmk[[a for a, _ in MIRROR_PAIRS]]
    right = lmk[[b for _, b in MIRROR_PAIRS]]
    normal = (left - right).sum(axis=0)
    normal = normal / max(float(np.linalg.norm(normal)), EPS)
    centre = np.vstack([(left + right) / 2.0, lmk[list(MIDLINE)]]).mean(axis=0)
    reflected = right - 2.0 * ((right - centre) @ normal)[:, None] * normal
    return _ratio(float(np.linalg.norm(left - reflected, axis=1).mean()), scale)


def geometry(landmarks: np.ndarray) -> np.ndarray:
    """The 25 geometric features of (68, 3) landmarks."""
    lmk = np.asarray(landmarks, dtype=np.float64)
    if lmk.shape != (68, 3):
        raise ValueError(f"expected (68, 3) landmarks, got {lmk.shape}")

    def d(a, b) -> float:
        pa = lmk[a] if isinstance(a, (int, np.integer)) else a
        pb = lmk[b] if isinstance(b, (int, np.integer)) else b
        return float(np.linalg.norm(np.asarray(pa) - np.asarray(pb)))

    brow_mid, mouth_opening = (lmk[21] + lmk[22]) / 2.0, (lmk[62] + lmk[66]) / 2.0
    nostril_mid = (lmk[31] + lmk[35]) / 2.0
    cheekbones, jaw = d(1, 15), d(4, 12)
    face_height, lower_height = d(27, 8), d(33, 8)
    outer_eyes, inner_eyes = d(36, 45), d(39, 42)
    eye_left, eye_right = d(36, 39), d(42, 45)
    aperture = 0.5 * (
        _ratio(0.5 * (d(37, 41) + d(38, 40)), eye_left) + _ratio(0.5 * (d(43, 47) + d(44, 46)), eye_right)
    )
    mouth = d(48, 54)
    return np.asarray(
        [
            _ratio(cheekbones, d(brow_mid, 51)),
            _ratio(face_height, cheekbones),
            _ratio(d(27, mouth_opening), cheekbones),
            _ratio(lower_height, face_height),
            _ratio(jaw, cheekbones),
            _ratio(d(6, 10), jaw),
            0.5 * (_angle(lmk, 4, 2, 6) + _angle(lmk, 12, 14, 10)),
            _ratio(d(31, 35), d(27, 33)),
            _ratio(d(27, 30), face_height),
            _ratio(d(30, nostril_mid), d(31, 35)),
            _ratio(inner_eyes, outer_eyes),
            _ratio(outer_eyes, cheekbones),
            _ratio(0.5 * (eye_left + eye_right), outer_eyes),
            aperture,
            _ratio(mouth, cheekbones),
            _ratio(mouth, inner_eyes),
            _ratio(d(51, 62), lower_height),
            _ratio(d(66, 57), lower_height),
            _ratio(d(33, 51), lower_height),
            _ratio(d(57, 8), face_height),
            _ratio(0.5 * (d(19, 37) + d(24, 44)), outer_eyes),
            _ratio(0.5 * (d(17, 21) + d(22, 26)), outer_eyes),
            _ratio(d(27, 33), lower_height),
            _ratio(d(3, 13), cheekbones),
            _asymmetry(lmk, outer_eyes),
        ],
        dtype=np.float64,
    )


def skin_mask(shape: tuple[int, ...], landmarks: np.ndarray) -> np.ndarray:
    """The two cheek regions as a boolean mask (the central face instead when they are tiny)."""
    from PIL import Image, ImageDraw

    h, w = shape[:2]
    canvas = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(canvas)
    for region in CHEEKS:
        points = np.asarray(landmarks, dtype=np.float64)[list(region), :2]
        centre = points.mean(axis=0)
        draw.polygon([tuple(p) for p in centre + CHEEK_SHRINK * (points - centre)], fill=1)
    mask = np.asarray(canvas, dtype=bool)
    if mask.sum() >= MIN_SKIN_PIXELS:
        return mask
    points = np.asarray(landmarks, dtype=np.float64)[:, :2]
    x0, y0 = np.clip(points.min(axis=0), 0, [w - 1, h - 1])
    x1, y1 = np.clip(points.max(axis=0), 0, [w - 1, h - 1])
    cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, max((x1 - x0) / 4, 2.0), max((y1 - y0) / 4, 2.0)
    yy, xx = np.mgrid[0:h, 0:w]
    return np.asarray((np.abs(xx - cx) <= hx) & (np.abs(yy - cy) <= hy), dtype=bool)


def skin(rgb: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """The 7 colour and texture features of the cheek regions of an RGB uint8 image."""
    img = np.asarray(rgb, dtype=np.float64)
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    mask = skin_mask(img.shape, landmarks)
    laplacian = np.zeros_like(luma)
    laplacian[1:-1, 1:-1] = np.abs(
        4.0 * luma[1:-1, 1:-1] - luma[:-2, 1:-1] - luma[2:, 1:-1] - luma[1:-1, :-2] - luma[1:-1, 2:]
    )
    y = luma[mask]
    histogram, _ = np.histogram(y, bins=32, range=(0.0, 256.0))
    p = histogram[histogram > 0] / histogram.sum()
    cb_mean, cr_mean = float(cb[mask].mean()), float(cr[mask].mean())
    return np.asarray(
        [
            float(y.mean()),
            float(y.std()),
            cb_mean,
            cr_mean,
            _ratio(cr_mean, cb_mean),
            _ratio(float(laplacian[mask].mean()), float(y.mean()) + 1.0),
            float(-(p * np.log2(p)).sum()),
        ],
        dtype=np.float64,
    )


def measure(rgb: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """All 32 features (in FEATURES' order) of one RGB image and its (68, 3) landmarks."""
    return np.concatenate([geometry(landmarks), skin(rgb, landmarks)]).astype(np.float32)


class FaceBiometrics(Encoder):
    name, modality, dim, batch_size = "face_biometrics", "face", len(FEATURES), 64

    def __init__(self, device: str = "cpu"):
        super().__init__(device)
        self.landmarker = None
        self._stats = {"detected": 0, "fallback": 0}

    @property
    def stats(self) -> dict[str, int]:
        return dict(self._stats)

    def load(self) -> None:
        if self.landmarker is None:
            from .landmarks import Landmarker

            self.landmarker = Landmarker(self.device)

    def encode(self, paths: Sequence[Path]) -> np.ndarray:
        self.load()
        rows = []
        for path in paths:
            rgb = rgb_array(path)
            landmarks, found = self.landmarker(rgb)
            self._stats["detected" if found else "fallback"] += 1
            rows.append(measure(rgb, landmarks))
        return np.stack(rows).astype(np.float32)
