"""Per-video sticker color calibration and classification.

Lighting, white balance and plastic shades differ between videos, so fixed
HSV thresholds are fragile. Instead we sample every detected sticker across
the video, cluster the samples in Lab space into six groups (seeded with
typical cube colors) and name each cluster after the nearest reference
color with a one-to-one assignment. Classification is then nearest cluster
centre, with a confidence from the distance margin to the second best.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path

import cv2
import numpy as np

from .grid import FaceGrid

# Typical sticker colors in BGR, used to seed clustering and name clusters.
REFERENCE_BGR = {
    "W": (235, 235, 235),
    "Y": (40, 220, 235),
    "G": (80, 170, 30),
    "B": (180, 80, 20),
    "R": (40, 30, 200),
    "O": (30, 110, 245),
}
# Lab axis weights: lightness matters less than chroma (shadows change L).
LAB_WEIGHT = np.array([0.5, 1.0, 1.0])


def bgr_to_lab(bgr: np.ndarray) -> np.ndarray:
    px = np.asarray(bgr, np.uint8).reshape(-1, 1, 3)
    return cv2.cvtColor(px, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)


def sample_face(image: np.ndarray, face: FaceGrid, frac: float = 0.22) -> np.ndarray:
    """Median BGR color of a small patch at each cell centre, shape (3, 3, 3).

    The patch follows the face's lattice, so it stays inside the sticker
    when the face is seen at an angle.
    """
    h, w = image.shape[:2]
    offs = np.linspace(-frac, frac, 5)
    uv = np.array([(u, v) for u in offs for v in offs])
    out = np.zeros((3, 3, 3))
    for row in range(3):
        for col in range(3):
            pts = face.cell_center(row, col) + uv[:, :1] * face.a + uv[:, 1:] * face.b
            x = np.clip(np.rint(pts[:, 0]).astype(int), 0, w - 1)
            y = np.clip(np.rint(pts[:, 1]).astype(int), 0, h - 1)
            out[row, col] = np.median(image[y, x].reshape(-1, 3), axis=0)
    return out


@dataclass
class ColorModel:
    names: list[str]  # color letter of each centre
    centers_lab: np.ndarray  # (6, 3)

    def classify(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (letters, confidence) for an (..., 3) array of BGR colors."""
        shape = np.asarray(bgr).shape[:-1]
        lab = bgr_to_lab(bgr) * LAB_WEIGHT
        d = np.linalg.norm(lab[:, None, :] - self.centers_lab[None] * LAB_WEIGHT, axis=2)
        order = np.argsort(d, axis=1)
        best = d[np.arange(len(d)), order[:, 0]]
        second = d[np.arange(len(d)), order[:, 1]]
        conf = 1.0 - best / np.maximum(second, 1e-6)
        letters = np.array(self.names)[order[:, 0]]
        return letters.reshape(shape), conf.reshape(shape)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(
            {"names": self.names, "centers_lab": self.centers_lab.tolist()}, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "ColorModel":
        d = json.loads(Path(path).read_text())
        return cls(d["names"], np.array(d["centers_lab"]))

    @classmethod
    def default(cls) -> "ColorModel":
        names = list(REFERENCE_BGR)
        return cls(names, bgr_to_lab(np.array([REFERENCE_BGR[n] for n in names])))


def calibrate(samples_bgr: np.ndarray, iterations: int = 20) -> ColorModel:
    """Fit a ColorModel to many sticker samples (N, 3) BGR from one video."""
    names = list(REFERENCE_BGR)
    ref = bgr_to_lab(np.array([REFERENCE_BGR[n] for n in names]))
    lab = bgr_to_lab(samples_bgr)
    centers = ref.copy()
    for _ in range(iterations):
        d = np.linalg.norm((lab[:, None] - centers[None]) * LAB_WEIGHT, axis=2)
        lbl = d.argmin(axis=1)
        new = np.array([lab[lbl == k].mean(axis=0) if (lbl == k).any() else centers[k]
                        for k in range(6)])
        if np.allclose(new, centers):
            break
        centers = new
    # Name clusters by the best one-to-one match to the reference colors.
    cost = np.linalg.norm((centers[:, None] - ref[None]) * LAB_WEIGHT, axis=2)
    best = min(permutations(range(6)), key=lambda p: sum(cost[i, p[i]] for i in range(6)))
    return ColorModel([names[best[i]] for i in range(6)], centers)
