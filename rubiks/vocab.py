"""Tracking with a fixed vocabulary of algorithms.

The free-turn beam search (:mod:`rubiks.track`) struggles where a solver runs
long algorithms quickly and few faces are readable. Most solvers, though,
use a small set of memorised algorithms in a phase such as the last layer.
Here each hypothesis is a cube state plus "which algorithm am I in, and how
far": between two segments it can advance through the current algorithm and
start the next one, so mid-algorithm readings are explained by the real
intermediate states. Choosing an algorithm costs log(vocabulary size); turns
are priced by the same Poisson timing prior as the free search.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .algs import BASE_ALGS, _whole_cube_rotations, conjugate, mirror
from .cube import FACES, Cube, invert_alg, move_permutation
from .track import (_face_slots, _mismatches, _obs_faces, _poisson_cost, _scheme_faces,
                    _segment_obs, rotated_slots, state_to_ints, COLOR_TO_INT)

BEGINNER_LL = ("Sune", "Antisune", "beginner corner perm", "D corner twist", "OLL line", "OLL L")
CFOP_LL = ("OLL line", "OLL L", "Sune", "Antisune", "H OLL", "Pi OLL", "Ua perm", "Ub perm",
           "T perm", "J perm", "Y perm", "Aa perm", "H perm", "Z perm")


@dataclass
class Vocab:
    seqs: list[tuple[str, ...]]
    names: list[str]

    def __len__(self) -> int:
        return len(self.seqs)


@lru_cache(maxsize=None)
def build_vocab(alg_names: tuple[str, ...], up_colors: str = "Y", singles: bool = False) -> Vocab:
    """Every listed algorithm, its inverse and mirror, done while holding a
    face of one of ``up_colors`` on top, each optionally preceded by a turn of
    the fixed frame's D layer (the yellow layer: an AUF when yellow is up).
    ``singles`` adds all 18 face turns as one-move entries."""
    rots = [r for r in _whole_cube_rotations() if Cube().apply(r).state[4] in up_colors]
    vocab: dict[tuple[str, ...], str] = {}
    for n in alg_names:
        a = BASE_ALGS[n]
        variants = ((n, a), (n + " inverse", " ".join(invert_alg(a))), (n + " (left)", mirror(a)),
                    (n + " (left) inverse", " ".join(invert_alg(mirror(a)))))
        for vn, va in variants:
            for r in rots:
                mv = tuple(conjugate(va, r))
                for auf in ((), ("D",), ("D'",), ("D2",)):
                    vocab.setdefault(auf + mv, vn + (f" after {auf[0]}" if auf else ""))
    if singles:
        for f in "UDLRFB":
            for s in ("", "'", "2"):
                vocab.setdefault((f + s,), "turn")
    for m in ("D", "D'", "D2"):
        vocab.setdefault((m,), "AUF")
    seqs = list(vocab)
    return Vocab(seqs, [vocab[s] for s in seqs])


@dataclass
class VocabHyp:
    cost: float
    base: np.ndarray  # state when the current algorithm started
    alg: int  # index of the algorithm in progress, or -1
    pos: int  # moves of it done so far
    path: list = field(default_factory=list)  # (segment, alg index) when each algorithm started
    start: int = 0  # index into the start states

    def state(self, pref) -> np.ndarray:
        return self.base[pref[self.alg][self.pos]] if self.alg >= 0 else self.base


@dataclass
class AlignResult:
    history: dict  # segment -> list of (cost, state) of the beam, best first
    final: list  # VocabHyp, best first
    vocab: Vocab
    seqs: list  # the move sequences as applied in search direction
    forward: bool
    prefixes: list

    def steps(self, h: VocabHyp) -> list[tuple[int, str, list[str]]]:
        """(segment, name, moves) in forward time order. For a forward run the
        moves take the start state to h's state; for a backward run they take
        h's state to the start state."""
        out = []
        for j, (si, ai) in enumerate(h.path):
            q = list(self.seqs[ai])
            if j == len(h.path) - 1 and h.alg >= 0 and h.alg == ai:
                q = q[: h.pos]
            if not self.forward:
                q = invert_alg(q)
            if q:
                out.append((si, self.vocab.names[ai], q))
        return out if self.forward else out[::-1]


def align(segments, starts: list[tuple[str, float]], first: int, last: int, vocab: Vocab,
          forward: bool = True, beam: int = 500, rate: float = 3.0,
          anchors: dict | None = None, progress=None) -> AlignResult:
    """Viterbi beam over ``vocab`` through segments first..last (both inclusive).

    starts: (state, prior cost) pairs at the start of the run (the time of
    segment ``first`` going forward, of ``last`` going backward).
    anchors: {segment: (face, nine colors)}: a face known to look like that
    (any rotation) during that segment; hypotheses that disagree pay 30 nats.
    """
    seqs = vocab.seqs if forward else [tuple(invert_alg(list(s))) for s in vocab.seqs]
    lens = np.array([len(s) for s in seqs])
    mp = {m: move_permutation(m) for m in {m for s in seqs for m in s}}
    pref = []
    for s in seqs:
        p = np.arange(54)
        lst = [p]
        for m in s:
            p = p[mp[m]]
            lst.append(p)
        pref.append(np.array(lst))
    fa = np.concatenate([[i] * lens[i] for i in range(len(seqs))])
    fp = np.concatenate([np.arange(1, lens[i] + 1) for i in range(len(seqs))])
    fperm = np.stack([pref[i][p] for i, p in zip(fa, fp)])
    alg_cost = float(np.log(max(len(seqs) / 4, 2)))
    st0 = starts[0][0]
    face_of = _scheme_faces({f: st0[FACES.index(f) * 9 + 4] for f in FACES})
    hyps = [VocabHyp(float(c), state_to_ints(s), -1, 0, [], i) for i, (s, c) in enumerate(starts)]
    order = range(first, last + 1) if forward else range(last, first - 1, -1)
    t_ref = segments[first].t0 if forward else segments[last].t1
    history: dict = {}
    anchors = anchors or {}
    for si in order:
        seg = segments[si]
        obs = _segment_obs(seg, face_of)
        if not obs:
            continue
        gap = max((seg.t0 - t_ref) if forward else (t_ref - seg.t1), 1 / 30)
        lam = rate * gap
        nmax = int(3 + rate * 3 * gap)
        states, costs, meta = [], [], []
        for hi, h in enumerate(hyps):
            a, p = h.alg, h.pos
            if a >= 0:
                qs = np.arange(p, min(lens[a], p + nmax) + 1)
                states.append(h.base[pref[a][qs]])
                costs.append(h.cost + _poisson_cost(qs - p, lam))
                meta += [(hi, a, int(q), 0) for q in qs]
                if lens[a] - p > nmax:
                    continue
                done, cur = lens[a] - p, h.base[pref[a][lens[a]]]
            else:
                done, cur = 0, h.base
                states.append(cur[None])
                costs.append(np.array([h.cost + _poisson_cost(np.array([0]), lam)[0]]))
                meta.append((hi, -1, 0, 0))
            ok = fp + done <= nmax
            states.append(cur[fperm[ok]])
            costs.append(h.cost + alg_cost + _poisson_cost(fp[ok] + done, lam))
            meta += [(hi, int(i), int(q), 1) for i, q in zip(fa[ok], fp[ok])]
        S = np.concatenate(states)
        C = np.concatenate(costs)
        faces = _obs_faces(obs)
        _, nats, _ = _mismatches({f: S[:, _face_slots(f).ravel()] for f in faces}, obs, 2)
        tot = C + nats
        if si in anchors:
            face, pat = anchors[si]
            okm = np.zeros(len(S), bool)
            for r in range(4):
                sub = S[:, rotated_slots(face, r)]
                for pt in (pat, pat[::-1]):
                    okm |= (sub == np.array([COLOR_TO_INT[c] for c in pt])).all(axis=1)
            tot = tot + np.where(okm, 0.0, 30.0)
        new, seen = [], set()
        for k in np.argsort(tot, kind="stable"):
            hi, a, q, isnew = meta[k]
            mid = a >= 0 and q < lens[a]
            key = (S[k].tobytes(), a if mid else -1, q if mid else 0)
            if key in seen:
                continue
            seen.add(key)
            h = hyps[hi]
            if isnew:
                nb = h.base[pref[h.alg][lens[h.alg]]] if h.alg >= 0 else h.base
                path = h.path + [(si, a)]
            else:
                nb, path = h.base, h.path
            if a >= 0 and q == lens[a]:
                nb, a, q = nb[pref[a][q]], -1, 0
            new.append(VocabHyp(float(tot[k]), nb, a, q, path, h.start))
            if len(new) >= beam:
                break
        hyps = new
        t_ref = seg.t0 if forward else seg.t1
        history[si] = [(h.cost, h.state(pref)) for h in hyps]
        if progress:
            progress(f"{'forward' if forward else 'backward'} (algorithms) segment {si} "
                     f"t={seg.t0:.1f}s cost={hyps[0].cost:.1f}")
    return AlignResult(history, hyps, vocab, seqs, forward, pref)
