"""Find sticker-shaped regions in a frame.

The cube in the reference videos is stickerless: each facelet is a bright
rounded square separated from its neighbours by a thin dark gap. We find
those squares as connected regions bounded by colour edges, at a few edge
settings, and keep the ones that look like a filled, roughly square blob.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# (blur kernel, canny low, canny high). Several settings catch gaps that a
# single threshold misses; duplicates are merged afterwards.
EDGE_SETTINGS = ((3, 10, 30), (5, 20, 60), (5, 10, 40), (7, 15, 45))


@dataclass
class Sticker:
    center: np.ndarray  # (x, y) in pixels
    area: float
    contour: np.ndarray

    @property
    def size(self) -> float:
        return float(np.sqrt(self.area))


def _edges(image: np.ndarray, blur: int, lo: int, hi: int) -> np.ndarray:
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (blur, blur), 0), cv2.COLOR_BGR2LAB)
    e = np.zeros(image.shape[:2], np.uint8)
    for ch in cv2.split(lab):
        e |= cv2.Canny(ch, lo, hi)
    return cv2.dilate(e, np.ones((3, 3), np.uint8))


def detect_stickers(
    image: np.ndarray,
    min_area: float | None = None,
    max_area: float | None = None,
) -> list[Sticker]:
    """Return sticker candidates in a BGR frame, largest first."""
    h, w = image.shape[:2]
    scale = (h * w) / (1280 * 720)
    min_area = min_area if min_area is not None else 250 * scale
    max_area = max_area if max_area is not None else 8000 * scale

    found: list[Sticker] = []
    for blur, lo, hi in EDGE_SETTINGS:
        edges = _edges(image, blur, lo, hi)
        n, lbl, stats, cents = cv2.connectedComponentsWithStats(255 - edges, connectivity=4)
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if not (min_area <= area <= max_area) or not (0.4 < bw / bh < 2.5):
                continue
            mask = (lbl[y : y + bh, x : x + bw] == i).astype(np.uint8)
            contour = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
            hull_area = cv2.contourArea(cv2.convexHull(contour))
            if hull_area <= 0 or area / hull_area < 0.85:
                continue
            rw, rh = cv2.minAreaRect(contour)[1]
            if min(rw, rh) <= 0 or area / (rw * rh) < 0.7 or max(rw, rh) / min(rw, rh) > 1.8:
                continue
            found.append(Sticker(np.array(cents[i]), float(area), contour + [x, y]))

    found.sort(key=lambda s: -s.area)
    keep: list[Sticker] = []
    for s in found:
        if all(np.linalg.norm(s.center - k.center) > 0.5 * k.size for k in keep):
            keep.append(s)
    return keep
