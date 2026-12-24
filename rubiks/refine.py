"""A second look at the stretches where the first track was weakly backed.

The first pass learns the colors as it goes and keeps only so many
explanations in play, so in a hard stretch it can settle for a wrong one that
still leads to the right cube. Here each such stretch is followed again, from
a frame in clear view before it to one after it, with everything the first
pass learned and more explanations. The new moves replace the old ones only
if they arrive at the same cube and fit the pictures clearly better.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .fit import fit_many, score_many, shrink
from .follow import _PERM as PERM
from .follow import _OPPOSITE as OPPOSITE
from .follow import SETTLE, Hyp, follow, turning

WEAK = 0.7  # of the usual evidence, averaged over WINDOW frames
CLEAR = 0.85
WINDOW = 15
LONGEST = 450  # frames; more than this is not a stretch but a bad video
BETTER = 10.0  # evidence the new explanation must gain
PER_TURN = 12.0  # and more for every turn it has that the old one didn't


def weak_stretches(track: list[Hyp]) -> list[tuple[int, int]]:
    """Index pairs (a, b) of clear frames with a weak stretch in between."""
    e = np.array([h.evidence for h in track])
    if len(e) < 3 * WINDOW:
        return []
    mean = np.convolve(np.pad(e, WINDOW // 2, "edge"), np.ones(WINDOW) / WINDOW, "valid")
    usual = np.percentile(mean, 60)
    rest = np.array([abs(h.theta) < SETTLE for h in track])
    clear = (mean > CLEAR * usual) & (e > CLEAR * usual) & rest
    out: list[tuple[int, int]] = []
    i = 0
    while i < len(track):
        if mean[i] >= WEAK * usual:
            i += 1
            continue
        before = np.flatnonzero(clear[:i])
        after = np.flatnonzero(clear[i:])
        if not len(before) or not len(after):
            break
        a, b = int(before[-1]), i + int(after[0])
        # A little run-up, and a little beyond, to be sure of the arrival.
        a = int(before[before <= a - WINDOW // 2][-1]) if (before <= a - WINDOW // 2).any() else a
        if out and a <= out[-1][1]:
            a = out.pop()[0]
        out.append((a, b))
        i = b + 1
    return [(a, b) for a, b in out if b - a <= LONGEST]


def _moves(track: list[Hyp]) -> list[tuple]:
    return [q for h in track for q in h.quarters]


def refine(video, setup, track: list[Hyp], beam: int = 180, progress=None) -> list[Hyp]:
    pixels = setup.colors.model()
    changed = 0
    # Last first, so that the indices of the others stay right.
    stretches = weak_stretches(track)
    for a, b in reversed(stretches):
        first, last = track[a], track[b]
        new = follow(video, setup, first.state, first.frame + 1, last.frame, beam=beam,
                     start=first, goal=last, learn=False)
        old = track[a + 1: b + 1]
        if not new or _moves(new) == _moves(old):
            continue
        worth = 0.0
        for (_, small), h in zip(((i, shrink(im)) for i, im in video.read([h.frame for h in old])), old):
            worth += score_many(pixels.evidence(small), [h.state], [h.R], [h.t], [h.layer], [h.theta],
                                setup.f, setup.ref_area)[0] - h.price
        gain = sum(h.evidence - h.price for h in new) - worth
        if gain > BETTER + PER_TURN * max(0, len(_moves(new)) - len(_moves(old))):
            track = track[: a + 1] + new + track[b + 1:]
            changed += 1
            if progress:
                progress(f"better moves found for {first.frame / video.fps:.1f}-{last.frame / video.fps:.1f}s")
    if progress:
        progress(f"looked again at {len(stretches)} hard stretches, corrected {changed}")
    return track


def drop_needless_turns(video, setup, track: list[Hyp], progress=None) -> list[Hyp]:
    """Remove turns that are undone again without anything in the pictures
    asking for them, as happens to a layer that is hidden in the hand."""
    pixels = setup.colors.model()
    track = list(track)
    dropped = 0
    i = 0
    while i < len(track):
        pair = _undone(track, i)
        if pair is None:
            i += 1
            continue
        k, sign, a, b = pair
        while a > 0 and track[a - 1].layer == k and not track[a - 1].quarters:
            a -= 1
        while b + 1 < len(track) and track[b + 1].layer == k and not track[b + 1].quarters:
            b += 1
        plain = [_without(track[n], k, sign, pair[2] <= n < pair[3]) for n in range(a, b + 1)]
        need = 0.0
        for (_, image), h, p in zip(video.read([h.frame for h in plain]), track[a: b + 1], plain):
            L = pixels.evidence(shrink(image))
            both = fit_many(L, [h.state, p.state], [h.R, p.R], [h.t, p.t], [h.layer, p.layer], [h.theta, p.theta],
                            [0.1, 0.0], [0, 0], setup.f, setup.ref_area, n=64, iters=6)
            need += both[1][0] - both[1][1]
            p.R, p.t, p.evidence = both[2][1], both[3][1], float(both[1][1])
        if need < 2 * PER_TURN:
            track[a: b + 1] = plain
            dropped += 1
        i += 1
    if progress and dropped:
        progress(f"dropped {dropped} there-and-back turns the pictures don't show")
    return track


def _undone(track: list[Hyp], i: int):
    """(layer, sign, i, j) if the turn at i is undone at j with nothing but
    turns of the opposite layer in between."""
    if len(track[i].quarters) != 1:
        return None
    k, sign = track[i].quarters[0]
    for j in range(i + 1, len(track)):
        if track[j].layer >= 6 and turning(track[j].layer, k):
            return None
        for layer, s in track[j].quarters:
            if layer == k:
                return (k, sign, i, j) if s == -sign and len(track[j].quarters) == 1 else None
            if layer != OPPOSITE[k]:
                return None
    return None


def _without(h: Hyp, k: int, sign: int, between: bool) -> Hyp:
    """The same moment without the turn of layer k (or its undoing)."""
    return replace(h, state=h.state[PERM[k, -sign]] if between else h.state,
                   layer=-1 if h.layer == k else h.layer, theta=0.0 if h.layer == k else h.theta,
                   quarters=tuple(q for q in h.quarters if q[0] != k), hidden=False, price=0.0)


__all__ = ["drop_needless_turns", "refine", "weak_stretches"]
