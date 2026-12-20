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
# (blur kernel, canny low, canny high, groove threshold or 0).
# Settings with a groove threshold also cut along thin dark lines, which
# separates same-colored neighbours on a stickerless cube (there is no color
# edge between them, only the groove's shadow).
EDGE_SETTINGS = (
    (3, 10, 30, 0), (5, 20, 60, 0), (5, 10, 40, 0), (7, 15, 45, 0),
    (5, 20, 60, 6), (5, 20, 60, 10),
)
GROOVE_KERNEL = 11
# Max weighted Lab distance from a calibrated color for a pixel to count.
COLOR_MAX_DIST = 32.0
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


def _edges(image: np.ndarray, blur: int, lo: int, hi: int, groove: int = 0) -> np.ndarray:
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (blur, blur), 0), cv2.COLOR_BGR2LAB)
    e = np.zeros(image.shape[:2], np.uint8)
    for ch in cv2.split(lab):
        e |= cv2.Canny(ch, lo, hi)
    if groove:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (GROOVE_KERNEL, GROOVE_KERNEL))
        bh = cv2.morphologyEx(lab[:, :, 0], cv2.MORPH_BLACKHAT, k)
        e |= (bh > groove).astype(np.uint8) * 255
    return cv2.dilate(e, np.ones((3, 3), np.uint8))


def _blob_sticker(mask: np.ndarray, x: int, y: int, area: float) -> Sticker | None:
    """Sticker from a binary blob crop if it is compact and convex enough."""
    contour = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contour:
        return None
    contour = max(contour, key=cv2.contourArea)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    if hull_area <= 0 or area / hull_area < MIN_SOLIDITY:
        return None
    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] <= 0:
        return None
    cov = np.array([[m["mu20"], m["mu11"]], [m["mu11"], m["mu02"]]]) / m["m00"]
    det = np.linalg.det(cov)
    if det <= 0:
        return None
    # A filled parallelogram has area = 12 * sqrt(det(cov)) whatever its
    # shape or tilt (an ellipse has 4*pi). Blobs far from that are not
    # compact convex stickers.
    compact = area / np.sqrt(det)
    ev = np.linalg.eigvalsh(cov)
    if not (10.3 <= compact <= 13.2) or ev[1] / ev[0] > MAX_ELONGATION**2:
        return None
    center = np.array([m["m10"] / m["m00"] + x, m["m01"] / m["m00"] + y])
    return Sticker(center, float(area), contour + [x, y], cov)


def _color_stickers(image: np.ndarray, model, min_area: float, max_area: float) -> list[Sticker]:
    """Stickers from a per-pixel color classification.

    Same-colored neighbours on a stickerless cube are joined by a faint
    groove, so color edges alone merge them. Here each color's mask is split
    with a distance transform: sticker centres are its local maxima, and a
    watershed assigns each pixel to the nearest centre.
    """
    from .colors import LAB_WEIGHT

    lab = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    d = np.stack([np.linalg.norm((lab - c) * LAB_WEIGHT, axis=2) for c in model.centers_lab])
    order = np.sort(d, axis=0)
    cls = d.argmin(axis=0)
    ok = (order[0] < COLOR_MAX_DIST) & (order[0] < 0.75 * order[1])
    barrier = _edges(image, 5, 20, 60, 6) > 0
    found = []
    r_min = 0.25 * np.sqrt(min_area)
    for k in range(len(model.centers_lab)):
        mask = (ok & (cls == k) & ~barrier).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        for c in range(1, n):
            x, y, bw, bh, area = stats[c]
            # Skin and background blobs can take a cube color; a face is at
            # most nine stickers.
            if area < min_area or area > 10 * max_area:
                continue
            blob = (lbl[y:y + bh, x:x + bw] == c).astype(np.uint8)
            found += _split_blob(blob, int(x), int(y), r_min, min_area, max_area)
    return found


def _split_blob(blob, x, y, r_min, min_area, max_area) -> list[Sticker]:
    """Split a blob of touching same-colored stickers at its distance-transform peaks."""
    st = _blob_sticker(blob, x, y, float(blob.sum()))
    if st is not None and st.area <= max_area:
        return [st]
    pad = 2
    blob = cv2.copyMakeBorder(blob, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    dt = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
    if dt.max() < r_min:
        return []
    # One peak per sticker: suppress maxima closer than about one inscribed
    # radius (sticker pitch is ~2.3 radii).
    r = float(np.percentile(dt[dt >= r_min], 90))
    w = max(5, int(2 * r) | 1)
    peaks = (dt >= max(r_min, 0.6 * r)) & (
        dt == cv2.dilate(dt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (w, w))))
    n_pk, markers = cv2.connectedComponents(peaks.astype(np.uint8))
    if n_pk <= 2:
        return []
    markers = markers + 1
    markers[blob == 0] = 1
    markers[(blob > 0) & (markers == 1)] = 0
    relief = cv2.merge([cv2.normalize(-dt, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)] * 3)
    cv2.watershed(relief, markers)
    out = []
    for lab_id in range(2, n_pk + 1):
        region = (markers == lab_id).astype(np.uint8)
        area = float(region.sum())
        if not (min_area <= area <= max_area):
            continue
        ys, xs = np.nonzero(region)
        x0, y0 = xs.min(), ys.min()
        crop = region[y0:ys.max() + 1, x0:xs.max() + 1]
        st = _blob_sticker(crop, int(x0) + x - pad, int(y0) + y - pad, area)
        if st is not None:
            out.append(st)
    return out


def detect_stickers(
    image: np.ndarray,
    min_area: float | None = None,
    max_area: float | None = None,
    model=None,
) -> list[Sticker]:
    """Return sticker candidates in a BGR frame, largest first.

    With a calibrated color model, stickers are also found by color
    (see _color_stickers), which separates same-colored neighbours."""
    h, w = image.shape[:2]
    scale = (h * w) / (1280 * 720)
    min_area = min_area if min_area is not None else 150 * scale
    max_area = max_area if max_area is not None else 8000 * scale

    found: list[Sticker] = []
    for blur, lo, hi, groove in EDGE_SETTINGS:
        edges = _edges(image, blur, lo, hi, groove)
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

    if model is not None:
        found += _color_stickers(image, model, min_area, max_area)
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


# Black-hat kernel and threshold for the dark "star" where four rounded
# stickers meet (an inner corner of a face).
JUNCTION_KERNEL = 15
JUNCTION_THRESHOLD = 35
JUNCTION_SPACING = 13  # minimum distance between two junctions, pixels
MAX_JUNCTIONS = 40


def detect_junctions(image: np.ndarray) -> np.ndarray:
    """(M, 2) image points where four stickers' rounded corners meet.

    Junctions are local maxima of a black-hat filter: the dark "star" where
    four rounded tiles meet is the widest, darkest point of the groove
    network, so it stands out even when the grooves around it connect."""
    L = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 0]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (JUNCTION_KERNEL, JUNCTION_KERNEL))
    bh = cv2.GaussianBlur(cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, k), (5, 5), 0)
    nms = np.ones((JUNCTION_SPACING, JUNCTION_SPACING), np.uint8)
    ys, xs = np.nonzero((bh == cv2.dilate(bh, nms)) & (bh > JUNCTION_THRESHOLD))
    if not len(xs):
        return np.zeros((0, 2))
    # A real junction is surrounded by stickers: saturated colors or bright
    # white. Finger creases are neither, and wood is a saturated orange-brown
    # much darker than the cube's orange, which is at full brightness.
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, w = L.shape
    r = 10
    out = []
    for x, y in zip(xs, ys):
        patch = hsv[max(0, y - r):min(h, y + r + 1), max(0, x - r):min(w, x + r + 1)]
        hue, sat, val = patch[:, :, 0].ravel(), patch[:, :, 1].ravel(), patch[:, :, 2].ravel()
        woody = (hue >= 8) & (hue <= 24) & (val < 215)
        vivid = ((sat > 110) & (val > 90) & ~woody) | ((sat < 60) & (val > 185))
        if vivid.mean() > 0.5:
            out.append((int(bh[y, x]), (float(x), float(y))))
    out.sort(key=lambda t: -t[0])
    return np.array([c for _, c in out[:MAX_JUNCTIONS]]).reshape(-1, 2)
