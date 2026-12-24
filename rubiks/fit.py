"""Fit a posed 3D cube to an image: the measuring core of the tracker.

A guess is a cube state, a pose (rotation and position in front of a pinhole
camera) and one layer (or the two around a middle one) turned by some angle. :func:`score` projects sample
points of every visible sticker into the frame and adds up how much better
"this sticker's color" explains each pixel than "background or hand" does.
:func:`fit` improves pose and angle by random search around a first guess.

Because the whole cube is compared with the picture at once, white faces,
fingers over stickers, steep views and half-finished turns all count as
evidence, instead of having to be read sticker by sticker.
"""

from __future__ import annotations

import cv2
import numpy as np
from numba import njit, prange

from .cube import FACES, NORMALS, POSITIONS, _NORMAL

COLORS = "WYGBRO"
IMAGE_SCALE = 0.5  # frames are compared at this scale
_N = 4  # sample points per sticker side

_c = POSITIONS + 0.5 * NORMALS
_tan = []
for _n in NORMALS:
    k = int(np.argmax(np.abs(_n)))
    _tan.append([np.eye(3)[(k + 1) % 3], np.eye(3)[(k + 2) % 3]])
_off = np.linspace(-0.4, 0.4, _N)
STICKER_CENTERS = _c.astype(np.float64)
STICKER_NORMALS = NORMALS.astype(np.float64)
STICKER_POINTS = np.array([[_c[i] + u * _tan[i][0] + v * _tan[i][1] for u in _off for v in _off]
                           for i in range(54)], dtype=np.float64)
# What can turn: the six faces, and then, for the axes of U, R and F, both outer
# layers together. That is how a middle-layer turn (E, M, S) looks when the
# centers are what the cube's position is measured by.
MIDDLES = ("U", "R", "F")
AXES = np.array([_NORMAL[f] for f in (*FACES, *MIDDLES)], dtype=np.float64)
IN_LAYER = np.array([[int(np.dot(p, _NORMAL[f])) == 1 for p in POSITIONS] for f in FACES]
                    + [[int(np.dot(p, _NORMAL[f])) != 0 for p in POSITIONS] for f in MIDDLES])


@njit(cache=True, fastmath=True)
def rotvec(w0, w1, w2, out):
    """Rotation matrix of a rotation vector (written into out)."""
    a = np.sqrt(w0 * w0 + w1 * w1 + w2 * w2)
    if a < 1e-12:
        out[:] = 0.0
        out[0, 0] = out[1, 1] = out[2, 2] = 1.0
        return
    x, y, z = w0 / a, w1 / a, w2 / a
    c, s = np.cos(a), np.sin(a)
    C = 1 - c
    out[0, 0] = c + x * x * C
    out[0, 1] = x * y * C - z * s
    out[0, 2] = x * z * C + y * s
    out[1, 0] = y * x * C + z * s
    out[1, 1] = c + y * y * C
    out[1, 2] = y * z * C - x * s
    out[2, 0] = z * x * C - y * s
    out[2, 1] = z * y * C + x * s
    out[2, 2] = c + z * z * C


@njit(cache=True, fastmath=True)
def _score(L, state, R, t, layer, theta, f, ref_area, per, P, Cn, Nn, AX, IN):
    """Total evidence. per (54,) receives each sticker's own share.

    L: (H, W, 6) evidence per pixel and color. layer -1 means no turn;
    theta is clockwise (as seen from outside) in radians."""
    H, W = L.shape[0], L.shape[1]
    cx, cy = W / 2.0, H / 2.0
    RT = np.empty((3, 3))
    M = np.empty((3, 3))
    if layer >= 0:
        rotvec(-theta * AX[layer, 0], -theta * AX[layer, 1], -theta * AX[layer, 2], RT)
        for i in range(3):
            for j in range(3):
                M[i, j] = R[i, 0] * RT[0, j] + R[i, 1] * RT[1, j] + R[i, 2] * RT[2, j]
    total = 0.0
    npt = P.shape[1]
    for s in range(54):
        per[s] = 0.0
        A = M if (layer >= 0 and IN[layer, s]) else R
        c0, c1, c2 = Cn[s, 0], Cn[s, 1], Cn[s, 2]
        X = A[0, 0] * c0 + A[0, 1] * c1 + A[0, 2] * c2 + t[0]
        Y = A[1, 0] * c0 + A[1, 1] * c1 + A[1, 2] * c2 + t[1]
        Z = A[2, 0] * c0 + A[2, 1] * c1 + A[2, 2] * c2 + t[2]
        n0, n1, n2 = Nn[s, 0], Nn[s, 1], Nn[s, 2]
        nx = A[0, 0] * n0 + A[0, 1] * n1 + A[0, 2] * n2
        ny = A[1, 0] * n0 + A[1, 1] * n1 + A[1, 2] * n2
        nz = A[2, 0] * n0 + A[2, 1] * n1 + A[2, 2] * n2
        facing = -(nx * X + ny * Y + nz * Z)
        if facing <= 0 or Z < 1:
            continue
        area = facing / Z * (f / Z) ** 2  # projected area of one cell
        col = state[s]
        v = 0.0
        for k in range(npt):
            p0, p1, p2 = P[s, k, 0], P[s, k, 1], P[s, k, 2]
            x = A[0, 0] * p0 + A[0, 1] * p1 + A[0, 2] * p2 + t[0]
            y = A[1, 0] * p0 + A[1, 1] * p1 + A[1, 2] * p2 + t[1]
            z = A[2, 0] * p0 + A[2, 1] * p1 + A[2, 2] * p2 + t[2]
            ix = int(f * x / z + cx)
            iy = int(f * y / z + cy)
            if 0 <= ix < W and 0 <= iy < H:
                v += L[iy, ix, col]
            else:
                v -= 1.0
        per[s] = v / npt * area / ref_area
        total += per[s]
    return total


@njit(cache=True, fastmath=True)
def _prior(w, t, t0, dth, s_rot, s_xy, s_z):
    """Cost of moving away from the predicted pose; grows slowly when far."""
    q = (w[0] ** 2 + w[1] ** 2 + w[2] ** 2) / s_rot ** 2
    q += ((t[0] - t0[0]) ** 2 + (t[1] - t0[1]) ** 2) / s_xy ** 2 + (t[2] - t0[2]) ** 2 / s_z ** 2
    return 1.5 * np.log1p(q / 3.0)


@njit(cache=True, fastmath=True)
def _pose(dR, R0, layer, dth, still, AX, out):
    """dR * R0, followed by the turn that keeps a held layer in place."""
    for a in range(3):
        for b in range(3):
            out[a, b] = dR[a, 0] * R0[0, b] + dR[a, 1] * R0[1, b] + dR[a, 2] * R0[2, b]
    if still and layer >= 0:
        T = np.empty((3, 3))
        rotvec(dth * AX[layer, 0], dth * AX[layer, 1], dth * AX[layer, 2], T)
        for a in range(3):
            x, y, z = out[a, 0], out[a, 1], out[a, 2]
            for b in range(3):
                out[a, b] = x * T[0, b] + y * T[1, b] + z * T[2, b]


@njit(cache=True, fastmath=True)
def _fit(L, state, R0, t0, layer, th0, th_spread, still, f, ref_area, n, iters, seed, P, Cn, Nn, AX, IN):
    """Cross-entropy search around (R0, t0, th0).

    A turn looks the same whether the layer moves and the cube stays, or the
    layer is held and the rest of the cube moves. ``still`` = 1 searches the
    second way: changing theta then turns the pose along, so that the layer
    stays where it is in the picture.
    Returns (value, evidence, R, t, theta)."""
    np.random.seed(seed)
    mean = np.zeros(7)
    mean[3:6] = t0
    mean[6] = th0
    sig = np.array([0.09, 0.09, 0.09, 0.12, 0.12, 0.35, th_spread])
    floor = np.array([0.006, 0.006, 0.006, 0.008, 0.008, 0.04, 0.02])
    dR = np.empty((3, 3))
    R = np.empty((3, 3))
    Rb = np.empty((3, 3))
    per = np.empty(54)
    X = np.empty((n, 7))
    val = np.empty(n)
    best_v, best_e = -1e18, 0.0
    best = mean.copy()
    n_elite = max(6, n // 8)
    for it in range(iters):
        for i in range(n):
            for k in range(7):
                X[i, k] = mean[k] + sig[k] * np.random.standard_normal()
            if i == 0:
                X[i] = mean if it == 0 else best
            if layer < 0:
                X[i, 6] = 0.0
            elif it == 0 and i > 0 and th_spread > 0.5:
                X[i, 6] = th0 + (np.random.random() * 2 - 1) * th_spread
            rotvec(X[i, 0], X[i, 1], X[i, 2], dR)
            _pose(dR, R0, layer, X[i, 6] - th0, still, AX, R)
            e = _score(L, state, R, X[i, 3:6], layer, X[i, 6], f, ref_area, per, P, Cn, Nn, AX, IN)
            val[i] = e - _prior(X[i, :3], X[i, 3:6], t0, 0.0, 0.10, 0.15, 0.4)
            if val[i] > best_v:
                best_v, best_e = val[i], e
                best[:] = X[i]
        order = np.argsort(-val)[:n_elite]
        for k in range(7):
            m = 0.0
            for i in order:
                m += X[i, k]
            m /= n_elite
            s = 0.0
            for i in order:
                s += (X[i, k] - m) ** 2
            mean[k] = m
            sig[k] = max(np.sqrt(s / n_elite) * 1.15, floor[k] * 0.5)
    rotvec(best[0], best[1], best[2], dR)
    _pose(dR, R0, layer, best[6] - th0, still, AX, Rb)
    return best_v, best_e, Rb, best[3:6].copy(), best[6]


@njit(cache=True, parallel=True)
def _fit_many(L, states, Rs, ts, layers, ths, spreads, still, f, ref_area, n, iters, seed, P, Cn, Nn, AX, IN):
    m = len(layers)
    v, e, th = np.empty(m), np.empty(m), np.empty(m)
    Ro, to = np.empty((m, 3, 3)), np.empty((m, 3))
    for i in prange(m):
        a, b, c, d, g = _fit(L, states[i], Rs[i], ts[i], layers[i], ths[i], spreads[i], still[i], f, ref_area,
                             n, iters, seed + i, P, Cn, Nn, AX, IN)
        v[i], e[i], Ro[i], to[i], th[i] = a, b, c, d, g
    return v, e, Ro, to, th


@njit(cache=True, parallel=True)
def _score_many(L, states, Rs, ts, layers, ths, f, ref_area, P, Cn, Nn, AX, IN):
    m = len(layers)
    v = np.empty(m)
    for i in prange(m):
        per = np.empty(54)
        v[i] = _score(L, states[i], Rs[i], ts[i], layers[i], ths[i], f, ref_area, per, P, Cn, Nn, AX, IN)
    return v


_GEO = (STICKER_POINTS, STICKER_CENTERS, STICKER_NORMALS, AXES, IN_LAYER)


def score(L, state, R, t, layer, theta, f, ref_area):
    per = np.empty(54)
    v = _score(L, state, R, t, layer, theta, f, ref_area, per, *_GEO)
    return v, per


def score_many(L, states, Rs, ts, layers, thetas, f, ref_area):
    """Evidence of several guesses as they are, without improving them."""
    return _score_many(L, np.asarray(states, np.int64), np.asarray(Rs, float), np.asarray(ts, float),
                       np.asarray(layers, np.int64), np.asarray(thetas, float), float(f), float(ref_area), *_GEO)


def fit_many(L, states, Rs, ts, layers, thetas, spreads, still, f, ref_area, n=96, iters=7, seed=0):
    """Fit several guesses at once (in parallel). Arrays, one entry per guess."""
    return _fit_many(L, np.asarray(states, np.int64), np.asarray(Rs, float), np.asarray(ts, float),
                     np.asarray(layers, np.int64), np.asarray(thetas, float), np.asarray(spreads, float),
                     np.asarray(still, np.int64),
                     float(f), float(ref_area), n, iters, seed, *_GEO)


# ---------------------------------------------------------------- pixel evidence

def shrink(image: np.ndarray) -> np.ndarray:
    return cv2.resize(image, None, fx=IMAGE_SCALE, fy=IMAGE_SCALE, interpolation=cv2.INTER_AREA)


class PixelModel:
    """How strongly each pixel color speaks for each sticker color.

    A lookup table over quantised BGR: log of (sticker color, or something
    covering it) against (background or hand)."""

    def __init__(self, table: np.ndarray):
        self.table = table.astype(np.float32)  # (32768, 6)

    def evidence(self, small: np.ndarray) -> np.ndarray:
        """(H, W, 6) evidence map of a frame already shrunk to IMAGE_SCALE."""
        return self.table[bin_index(small)]


class ColorLearner:
    """Learns the look of each sticker color from frames that are already
    tracked: there every visible sticker's color is known, in light, shade and
    at a slant, which the first straight-on samples don't cover."""

    def __init__(self, color_samples: list[np.ndarray], background: np.ndarray):
        self.colors = np.stack([_histogram(s) / max(len(s), 1) for s in color_samples])
        self.background = _histogram(background) / max(len(background), 1)
        self.seen = np.zeros((6, 32768))

    def add(self, small, table, state, R, t, layer, theta, f):
        """Add one well-tracked frame (shrunk to IMAGE_SCALE)."""
        h, w = small.shape[:2]
        turn = np.eye(3)
        if layer >= 0:
            rotvec(*(-theta * AXES[layer]), turn)
        for s in range(54):
            A = R @ turn if layer >= 0 and IN_LAYER[layer, s] else R
            c = A @ STICKER_CENTERS[s] + t
            if (A @ STICKER_NORMALS[s]) @ c > -0.12 * np.linalg.norm(c):
                continue  # facing away, or too thin a sliver to trust
            p = (STICKER_CENTERS[s] + 0.8 * (STICKER_POINTS[s] - STICKER_CENTERS[s])) @ A.T + t
            x = (f * p[:, 0] / p[:, 2] + w / 2).astype(int)
            y = (f * p[:, 1] / p[:, 2] + h / 2).astype(int)
            ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            b = bin_index(small[y[ok], x[ok]])
            b = b[table[b].max(axis=1) > -0.5]  # hands in front of the cube
            np.add.at(self.seen[state[s]], b, 1.0)

    def model(self) -> PixelModel:
        n = self.seen.sum(axis=1, keepdims=True)
        share = n / (n + 3000.0)  # little evidence changes little
        mixed = (1 - 0.7 * share) * self.colors + 0.7 * share * self.seen / np.maximum(n, 1)
        return _pixel_model(mixed, self.background)


def _histogram(px: np.ndarray) -> np.ndarray:
    return np.bincount(bin_index(px), minlength=32768).astype(float)


def bin_index(bgr: np.ndarray) -> np.ndarray:
    q = np.asarray(bgr, np.uint8).astype(np.int32) >> 3
    return (q[..., 0] << 10) | (q[..., 1] << 5) | q[..., 2]


def _smooth(hist: np.ndarray, sigma: float) -> np.ndarray:
    h = hist.reshape(32, 32, 32).astype(float)
    r = int(3 * sigma + 1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    for ax in range(3):
        h = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), ax, h)
    return h.ravel()


# Light changes how a sticker looks more than the first samples show: a shiny
# face tilted to a lamp washes out towards white, one turned away goes dark.
_GLARE = ((0.15, 0.05), (0.3, 0.05), (0.45, 0.05), (0.6, 0.03))  # (share of white, weight)
# Phones deepen shadows, which makes colors purer there: orange turns reddish.
_SHADE = ((0.8, 1.0, 0.03), (0.6, 1.0, 0.03), (0.4, 1.0, 0.02),
          (0.8, 1.5, 0.02), (0.6, 1.5, 0.03), (0.45, 1.5, 0.02))  # (brightness, contrast, weight)


def _in_other_light(hist: np.ndarray) -> np.ndarray:
    """A color histogram with some of it moved to how it looks in glare and shade."""
    at = np.flatnonzero(hist)
    bgr = np.stack([at >> 10, (at >> 5) & 31, at & 31], axis=1) * 8.0 + 4
    out = hist * (1 - sum(look[-1] for look in _GLARE + _SHADE))
    for white, w in _GLARE:
        np.add.at(out, bin_index(bgr + white * (255 - bgr)), w * hist[at])
    brightest = bgr.max(axis=1, keepdims=True)
    for k, contrast, w in _SHADE:
        np.add.at(out, bin_index(k * brightest * (bgr / brightest) ** contrast), w * hist[at])
    return out


COVERED = 0.3  # share of sticker pixels with something in front of them
HAND_COVERS = 0.7  # share of those that are a hand
HAND_BESIDE = 0.4  # share of hand among the pixels around the cube


def _skin(hist: np.ndarray) -> np.ndarray:
    """The part of a histogram with the color of skin, of any shade (its hue varies little)."""
    at = np.arange(32768)
    bgr = (np.stack([at >> 10, (at >> 5) & 31, at & 31], axis=1) * 8 + 4).astype(np.uint8)
    _, cr, cb = cv2.cvtColor(bgr[None], cv2.COLOR_BGR2YCrCb)[0].T
    return hist * ((cr >= 145) & (cr <= 175) & (cb >= 80) & (cb <= 127))


def _pixel_model(colors: np.ndarray, background: np.ndarray) -> PixelModel:
    """colors (6, 32768) and background (32768,): histograms that sum to 1.

    Hands are told apart from the rest of the background: they hold the cube,
    so one where a sticker should be says less against the sticker than a
    shirt or a wall there."""
    def density(h, sigma):
        h = 0.7 * _smooth(h, sigma) + 0.3 * _smooth(h, 3 * sigma)
        return (h + 1e-15) / (h.sum() + 32768e-15)

    flat = 1.0 / 32768
    Pc = np.stack([0.98 * density(h, 1.0) + 0.02 * flat for h in map(_in_other_light, colors)])
    rest = 0.95 * density(background, 0.8) + 0.05 * flat
    skin = _skin(background)
    hand = 0.95 * density(skin, 0.8) + 0.05 * flat if skin.sum() > 0.01 else rest
    avg = Pc.mean(axis=0)
    ref = 0.9 * (HAND_BESIDE * hand + (1 - HAND_BESIDE) * rest) + 0.1 * avg
    cover = 0.05 * avg + 0.95 * (HAND_COVERS * hand + (1 - HAND_COVERS) * rest)
    table = np.log(((1 - COVERED) * Pc + COVERED * cover) / ref)
    return PixelModel(np.clip(table, -2.5, 3.0).T)
