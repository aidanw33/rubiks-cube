"""Find sticker-shaped regions in a frame.

The cube in the reference videos is stickerless: each facelet is a bright
rounded square separated from its neighbours by a thin dark gap. We find
those squares as connected regions bounded by colour edges, at a few edge
settings, and keep the ones that look like a filled, roughly square blob.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# (blur kernel, canny low, canny high). Several settings catch gaps that a
# single threshold misses; duplicates are merged afterwards.
EDGE_SETTINGS = ((3, 10, 30), (5, 20, 60), (5, 10, 40), (7, 15, 45))
MIN_SOLIDITY = 0.88
# Stickers on a face seen at a steep angle are foreshortened; allow up to
# this ratio between the long and short axis.
MAX_ELONGATION = 3.5


@dataclass
class Sticker:
    center: np.ndarray  # (x, y) in pixels
    area: float
    contour: np.ndarray
    cov: np.ndarray = field(default_factory=lambda: np.eye(2))  # 2x2 second moments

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
    min_area = min_area if min_area is not None else 150 * scale
    max_area = max_area if max_area is not None else 8000 * scale

    found: list[Sticker] = []
    for blur, lo, hi in EDGE_SETTINGS:
        edges = _edges(image, blur, lo, hi)
        n, lbl, stats, cents = cv2.connectedComponentsWithStats(255 - edges, connectivity=4)
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if not (min_area <= area <= max_area) or not (0.25 < bw / bh < 4):
                continue
            mask = (lbl[y : y + bh, x : x + bw] == i).astype(np.uint8)
            contour = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
            hull_area = cv2.contourArea(cv2.convexHull(contour))
            if hull_area <= 0 or area / hull_area < MIN_SOLIDITY:
                continue
            m = cv2.moments(mask, binaryImage=True)
            cov = np.array([[m["mu20"], m["mu11"]], [m["mu11"], m["mu02"]]]) / m["m00"]
            det = np.linalg.det(cov)
            if det <= 0:
                continue
            # A filled parallelogram has area = 12 * sqrt(det(cov)) whatever its
            # shape or tilt (an ellipse has 4*pi). Blobs far from that are
            # not compact convex stickers.
            compact = area / np.sqrt(det)
            ev = np.linalg.eigvalsh(cov)
            if not (10.3 <= compact <= 13.2) or ev[1] / ev[0] > MAX_ELONGATION**2:
                continue
            found.append(Sticker(np.array(cents[i]), float(area), contour + [x, y], cov))

    found.sort(key=lambda s: -s.area)
    # Drop near-duplicates (same blob found at several edge settings), but
    # keep overlapping blobs of different size: two stickers merged into one
    # blob must not hide the stickers themselves. The grid fit rejects the
    # merged blob because its centre falls between cells.
    keep: list[Sticker] = []
    for s in found:
        if all(np.linalg.norm(s.center - k.center) > 0.25 * k.size
               or not (0.7 < s.area / k.area < 1.4) for k in keep):
            keep.append(s)
    return keep
