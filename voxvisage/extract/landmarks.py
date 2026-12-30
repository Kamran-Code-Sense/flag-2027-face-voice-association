"""68 three-dimensional landmarks of a face image, from InsightFace's `antelopev2` pack.

The detector is SCRFD and the landmark network is 1k3d68 (iBUG order, image pixel units). The pack's licence allows
non-commercial research only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

PACK = "antelopev2"
DETECTION_SIZE = 320
# Images are zero-padded by this many pixels on every side before detection, so a face that fills the crop is seen
# with context.
PAD = 48
# Where a face sits in the challenge's loose crops, relative to the image's width and height (x1, y1, x2, y2): the
# median detected box over a sample of training and dev images. Used only when the detector finds no face.
CANONICAL_BOX = (0.2384, 0.0165, 0.7603, 0.7147)


def context_id(device: str) -> int:
    """InsightFace's device index: 'cuda' -> 0, 'cuda:1' -> 1, anything else (the CPU) -> -1."""
    backend, _, index = str(device).partition(":")
    return (int(index) if index else 0) if backend == "cuda" else -1


def primary_face(faces, image_shape: tuple[int, ...]):
    """The largest, most central detection (area minus twice the squared offset of its centre), or None.

    ``faces``: detections whose ``bbox`` is in the unpadded image's coordinates.
    """
    cy, cx = image_shape[0] / 2.0, image_shape[1] / 2.0
    best, best_rank = None, None
    for face in faces:
        x1, y1, x2, y2 = (float(v) for v in face["bbox"])
        rank = (x2 - x1) * (y2 - y1) - 2.0 * (((x1 + x2) / 2 - cx) ** 2 + ((y1 + y2) / 2 - cy) ** 2)
        if best_rank is None or rank > best_rank:
            best, best_rank = face, rank
    return best


class Landmarker:
    """``landmarker(rgb) -> ((68, 3) landmarks, found)`` for an (H, W, 3) uint8 RGB image.

    When the detector finds no face, the landmark network is applied to the canonical box instead (found = False),
    so every image gets landmarks estimated from its own pixels.
    """

    def __init__(self, device: str = "cpu"):
        from insightface.app import FaceAnalysis
        from insightface.app.common import Face

        self._face = Face
        self.app = FaceAnalysis(
            name=PACK, root=str(Path.home() / ".insightface"), allowed_modules=["detection", "landmark_3d_68"]
        )
        self.app.prepare(ctx_id=context_id(device), det_size=(DETECTION_SIZE, DETECTION_SIZE))

    def __call__(self, rgb: np.ndarray) -> tuple[np.ndarray, bool]:
        bgr = np.ascontiguousarray(np.pad(rgb[:, :, ::-1], ((PAD, PAD), (PAD, PAD), (0, 0))))  # InsightFace reads BGR
        detections = []
        for found in self.app.get(bgr):
            landmarks = found.get("landmark_3d_68")
            if landmarks is not None:
                landmarks = np.asarray(landmarks, dtype=np.float64).copy()
                landmarks[:, :2] -= float(PAD)
            detections.append({"bbox": np.asarray(found.bbox, dtype=np.float64) - float(PAD), "landmarks": landmarks})
        face = primary_face(detections, rgb.shape)
        if face is not None and face["landmarks"] is not None:
            return face["landmarks"], True
        h, w = rgb.shape[:2]
        bgr = np.ascontiguousarray(np.pad(rgb[:, :, ::-1], ((PAD, PAD), (PAD, PAD), (0, 0))))
        box = np.asarray(CANONICAL_BOX) * [w, h, w, h] + PAD
        network = self.app.models["landmark_3d_68"]
        landmarks = np.asarray(network.get(bgr, self._face(bbox=box, kps=None, det_score=0.0)), dtype=np.float64).copy()
        landmarks[:, :2] -= PAD
        return landmarks, False
