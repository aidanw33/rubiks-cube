"""Infer a move list from keyframes by constraint search.

The cube state is tracked in a frame fixed to the centers (white on U,
green on F with the standard color scheme), so regrips and whole-cube
rotations change nothing and only face turns matter. The starting state is
unknown: a hypothesis is a move sequence, and every keyframe it must pass
through pins some facelets of the *start* state (pulled back through the
moves so far). A hypothesis survives while those pins agree with each other
and still describe a real cube (every corner and edge a distinct, existing
piece).

Search runs keyframe by keyframe. For each hypothesis it tries 0, 1, 2...
extra turns before the next keyframe, plus the four in-plane rotations of
the keyframe reading, and keeps the shortest consistent hypotheses (a beam).
Several hypotheses usually survive: they are equally good explanations of
what the camera saw, which is how unsure moves are reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from itertools import product

import numpy as np

from .cube import FACES, Cube, move_permutation, parse_move
from .infer import FACE_TURNS
from .keyframes import Keyframe

# One ignored sticker reading costs as much as this many extra turns.
MISREAD_COST = 1.5
COLOR_TO_INT = {c: i for i, c in enumerate("WYGBRO")}
INT_TO_COLOR = "WYGBRO"


def _scheme_faces(scheme: dict[str, str]) -> dict[str, str]:
    """Map center color -> face letter."""
    return {v: k for k, v in scheme.items()}


def _face_slots(face: str) -> np.ndarray:
    return np.arange(9).reshape(3, 3) + FACES.index(face) * 9


def rotated_slots(face: str, k: int) -> np.ndarray:
    """Slot index of each image cell when the reading is the face rotated k
    quarter turns clockwise on screen."""
    return np.rot90(_face_slots(face), -k).ravel()


# ---- piece validity ------------------------------------------------------

def _piece_slots() -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    groups: dict[tuple, list[int]] = {}
    from .cube import POSITIONS

    for i, p in enumerate(POSITIONS):
        groups.setdefault(tuple(p), []).append(i)
    corners = [tuple(g) for g in groups.values() if len(g) == 3]
    edges = [tuple(g) for g in groups.values() if len(g) == 2]
    return corners, edges


CORNER_SLOTS, EDGE_SLOTS = _piece_slots()


def _placements(scheme: dict[str, str]) -> dict[tuple[int, ...], set[tuple[int, ...]]]:
    """Every color tuple each piece slot can show on a legal cube."""
    seen: dict[tuple[int, ...], set[tuple[int, ...]]] = {s: set() for s in CORNER_SLOTS + EDGE_SLOTS}
    frontier = {Cube.solved(scheme).state}
    done: set[str] = set()
    moves = FACE_TURNS
    while frontier and any(len(v) < 24 for v in seen.values()):
        nxt = set()
        for st in frontier:
            for s in seen:
                seen[s].add(tuple(COLOR_TO_INT[st[i]] for i in s))
            done.add(st)
            for m in moves:
                n = Cube(st).move(m).state
                if n not in done:
                    nxt.add(n)
        frontier = nxt
    return seen


@dataclass
class _Checker:
    scheme: dict[str, str]
    placements: dict = field(init=False)

    def __post_init__(self):
        self.placements = _placements(self.scheme)

    def consistent(self, pins: np.ndarray) -> bool:
        """pins: (54,) start-state colors as ints, -1 unknown."""
        for slots_list in (CORNER_SLOTS, EDGE_SLOTS):
            options = []
            for s in slots_list:
                known = pins[list(s)]
                if (known < 0).all():
                    options.append(None)
                    continue
                pieces = {frozenset(t) for t in self.placements[s]
                          if all(k < 0 or k == c for k, c in zip(known, t))}
                if not pieces:
                    return False
                options.append(pieces)
            if not _has_matching([o for o in options if o is not None]):
                return False
        return True


def _has_matching(options: list[set]) -> bool:
    """Can each slot take a distinct piece from its option set?"""
    match: dict = {}

    def augment(i: int, seen: set) -> bool:
        for p in options[i]:
            if p in seen:
                continue
            seen.add(p)
            if p not in match or augment(match[p], seen):
                match[p] = i
                return True
        return False

    order = sorted(range(len(options)), key=lambda i: len(options[i]))
    return all(augment(i, set()) for i in order)


# ---- search ----------------------------------------------------------------

def _redundant(prev: str | None, nxt: str) -> bool:
    if prev is None:
        return False
    p, n = parse_move(prev)[0], parse_move(nxt)[0]
    if p == n:
        return True
    opposite = {"U": "D", "R": "L", "F": "B"}
    return opposite.get(n) == p  # keep only one order of commuting pairs


def _sequences(depth: int) -> list[tuple[str, ...]]:
    out = []
    for seq in product(FACE_TURNS, repeat=depth):
        if all(not _redundant(a, b) for a, b in zip(seq, seq[1:])):
            out.append(seq)
    return out


@dataclass
class Hypothesis:
    moves: list[tuple[str, int]]  # (move, keyframe index it happened before)
    perm: np.ndarray  # slot -> start facelet
    pins: np.ndarray  # start facelet colors, -1 unknown
    rotations: list[int]
    misreads: int = 0  # keyframe cells that had to be ignored

    @property
    def n_moves(self) -> int:
        return len(self.moves)

    @property
    def cost(self) -> float:
        return self.n_moves + MISREAD_COST * self.misreads


def search_moves(
    keyframes: list[Keyframe],
    scheme: dict[str, str] | None = None,
    max_gap_moves: int = 4,
    beam: int = 300,
    min_turn_time: float = 0.03,
    max_misreads: int = 1,
    progress: bool = False,
) -> list[Hypothesis]:
    """Return the best hypotheses (fewest moves first) for the keyframes."""
    from .cube import SOLVED_COLORS

    scheme = scheme or SOLVED_COLORS
    face_of = _scheme_faces(scheme)
    checker = _Checker(scheme)
    seqs = {d: _sequences(d) for d in range(max_gap_moves + 1)}
    seq_perm = {
        d: np.array([_compose(s) for s in seqs[d]]) if d else np.arange(54)[None]
        for d in seqs
    }

    pins0 = np.full(54, -1)
    for f, c in scheme.items():
        pins0[FACES.index(f) * 9 + 4] = COLOR_TO_INT[c]
    hyps = [Hypothesis([], np.arange(54), pins0, [])]

    for ki, kf in enumerate(keyframes):
        face = face_of[kf.face_color]
        cells = [i for i in range(9) if kf.known[i] and kf.colors[i] != "?"]
        want = np.array([COLOR_TO_INT[kf.colors[i]] for i in cells])
        gap = kf.t0 - keyframes[ki - 1].t1 if ki else 0.0
        limit = min(max_gap_moves, max(1, int(gap / min_turn_time))) if ki else 0
        new: dict[bytes, Hypothesis] = {}
        for depth in range(limit + 1):
            for h in hyps:
                perms = h.perm[seq_perm[depth]]  # (N, 54) slot -> start facelet
                for r in range(4):
                    slots = rotated_slots(face, r)[cells]
                    facelets = perms[:, slots]  # (N, len(cells))
                    known = h.pins[facelets]
                    bad = ((known >= 0) & (known != want)).sum(axis=1)
                    for idx in np.flatnonzero(bad <= max_misreads):
                        fl = facelets[idx]
                        keep = h.pins[fl] < 0
                        pins = h.pins.copy()
                        pins[fl[keep]] = want[keep]
                        # The same start facelet can't be asked to show two colors.
                        if (pins[fl[keep]] != want[keep]).any():
                            continue
                        key = perms[idx].tobytes() + pins.tobytes()
                        if not checker.consistent(pins):
                            continue
                        mv = [(m, ki) for m in seqs[depth][idx]] if depth else []
                        cand = Hypothesis(h.moves + mv, perms[idx].copy(), pins,
                                          h.rotations + [r], h.misreads + int(bad[idx]))
                        if key not in new or cand.cost < new[key].cost:
                            new[key] = cand
            if len(new) >= beam:
                break
            found = min((h.cost for h in new.values()), default=None)
            if found is not None and depth >= found - min(h.cost for h in hyps) + 1:
                break  # one level of slack beyond the shortest explanation
        if not new:
            if progress:
                print(f"keyframe {ki} ({kf}) unexplained; skipping it")
            continue
        hyps = sorted(new.values(), key=lambda h: (h.cost, -(h.pins >= 0).sum()))[:beam]
        if progress:
            print(f"keyframe {ki:2d} {kf}  hyps={len(hyps)} best={hyps[0].n_moves} moves, {hyps[0].misreads} misreads")
    return hyps


def _compose(seq: tuple[str, ...]) -> np.ndarray:
    perm = np.arange(54)
    for m in seq:
        perm = perm[move_permutation(m)]
    return perm


def pins_to_state(pins: np.ndarray, unknown: str = "?") -> str:
    return "".join(INT_TO_COLOR[p] if p >= 0 else unknown for p in pins)


# ---- backward search from a known end state ---------------------------------

@dataclass
class BackHypothesis:
    """A fully known cube state at some keyframe plus the moves after it."""

    state: np.ndarray  # (54,) int8 colors at this keyframe
    moves: list[tuple[str, int]]  # forward moves from here to the end, with the
    # index of the keyframe each move comes after
    misreads: int = 0
    skipped: int = 0

    @property
    def cost(self) -> float:
        return len(self.moves) + MISREAD_COST * self.misreads


_SEQ_CACHE: dict[int, tuple[list[tuple[str, ...]], np.ndarray]] = {}


def _seq_table(depth: int) -> tuple[list[tuple[str, ...]], np.ndarray]:
    if depth not in _SEQ_CACHE:
        seqs = _sequences(depth)
        perms = (np.array([_compose(s) for s in seqs]) if depth
                 else np.arange(54)[None]).astype(np.int16)
        _SEQ_CACHE[depth] = (seqs, perms)
    return _SEQ_CACHE[depth]


def _invert_seq(seq: tuple[str, ...]) -> list[str]:
    from .cube import invert_move

    return [invert_move(m) for m in reversed(seq)]


def state_to_ints(state: str) -> np.ndarray:
    return np.array([COLOR_TO_INT[c] for c in state], np.int8)


def search_from_end(
    keyframes: list[Keyframe],
    end_state: str,
    max_gap_moves: int = 4,
    beam: int = 40,
    max_misreads: int = 1,
    progress: bool = False,
) -> list[BackHypothesis]:
    """Walk keyframes from last to first, undoing moves from a known end state.

    Returns hypotheses at the first keyframe, best first; each one's state is
    the cube at the first keyframe (the starting state) and its moves are the
    forward move list. Keyframes no hypothesis can explain within
    max_gap_moves are skipped (counted in ``skipped``) so a misread keyframe
    can't end the search.
    """
    face_of = _scheme_faces({f: end_state[FACES.index(f) * 9 + 4] for f in FACES})
    hyps = [BackHypothesis(state_to_ints(end_state), [])]
    n = len(keyframes)
    pending_skips = 0
    for step, ki in enumerate(range(n - 1, -1, -1)):
        kf = keyframes[ki]
        if kf.face_color not in face_of:
            continue
        face = face_of[kf.face_color]
        cells = [i for i in range(9) if kf.known[i] and kf.colors[i] != "?"]
        want = np.array([COLOR_TO_INT[kf.colors[i]] for i in cells], np.int8)
        slot_sets = [rotated_slots(face, r)[cells] for r in range(4)]
        new: dict[bytes, BackHypothesis] = {}
        best_cost = None
        for depth in range(max_gap_moves + 1):
            if best_cost is not None and depth > best_cost - min(h.cost for h in hyps) + 1:
                break
            seqs, perms = _seq_table(depth)
            for h in hyps:
                states = h.state[perms]  # (N, 54): state at keyframe ki
                bad = np.min(np.stack([(states[:, s] != want).sum(axis=1) for s in slot_sets]),
                             axis=0)
                for idx in np.flatnonzero(bad <= max_misreads):
                    # states = h.state after seq; going forward from ki the cube
                    # undoes it, so the forward moves are the inverse sequence.
                    fwd = [(m, ki) for m in _invert_seq(seqs[idx])]
                    cand = BackHypothesis(states[idx].copy(), fwd + h.moves,
                                          h.misreads + int(bad[idx]), h.skipped)
                    key = cand.state.tobytes()
                    if key not in new or cand.cost < new[key].cost:
                        new[key] = cand
                    if best_cost is None or cand.cost < best_cost:
                        best_cost = cand.cost
        if not new:
            pending_skips += 1
            for h in hyps:
                h.skipped += 1
            if progress:
                print(f"kf {ki:3d} {kf}  unexplained, skipped")
            continue
        pending_skips = 0
        hyps = sorted(new.values(), key=lambda h: h.cost)[:beam]
        if progress:
            print(f"kf {ki:3d} {kf}  hyps={len(new)} best={len(hyps[0].moves)} moves "
                  f"{hyps[0].misreads} misreads")
    return hyps


# ---- segment search with an algorithm library ---------------------------------
#
# Costs are negative log probabilities (nats), so they add up along a
# hypothesis:
# * the number of turns k in a gap of T seconds is Poisson(TURN_RATE * T);
# * which turns: TURN_CHOICE_COST each, or the cost of picking one library
#   algorithm (log of the library size), which is why a burst of turns that
#   matches a known algorithm is cheap;
# * each observed sticker that disagrees with the hypothesis costs
#   MISREAD_NATS (a sticker read wrongly about 4% of the time).

TURN_RATE = 2.0  # turns per second while solving
TURN_CHOICE_COST = float(np.log(15))
MISREAD_NATS = float(-np.log(0.04 / 0.96))


@dataclass
class _StepClass:
    labels: list[tuple[str, tuple[str, ...]]]  # (label, forward moves)
    back: np.ndarray  # (N, 54) int16 permutations of the inverse moves
    nturns: np.ndarray  # (N,) turns in each candidate
    prior: float  # cost of choosing one candidate of this class

    def cost(self, gap: float) -> np.ndarray:
        return self.prior + _poisson_cost(self.nturns, TURN_RATE * max(gap, 1 / 30))

    def min_cost(self, gap: float) -> float:
        return float(self.cost(gap).min())


_LGAMMA = np.array([__import__("math").lgamma(k + 1) for k in range(200)])

# A face reading may be garbage (a misplaced grid, a face read across the
# edge between two faces). Its cost is that of the reading under a "garbage"
# model: GARBAGE_NATS for the reading being garbage at all, plus each sticker
# being any of six colors, measured against a correct sticker (log(0.96 * 6)).
# A garbage face costs more than a few invented turns only when it has many
# stickers, so short readings are cheap to ignore and full faces are not.
GARBAGE_NATS = float(np.log(10))
GARBAGE_PER_STICKER = float(np.log(0.96 * 6))
ROTATION_NATS = 4.0  # reading turned against what its neighbours say


def _poisson_cost(k: np.ndarray, lam: float) -> np.ndarray:
    k = np.asarray(k)
    return lam - k * np.log(lam) + _LGAMMA[np.minimum(k, 199)]


def _perm_of(moves) -> np.ndarray:
    perm = np.arange(54)
    for m in moves:
        perm = perm[move_permutation(m)]
    return perm


def _free_turns(max_turns: int):
    """All non-redundant sequences of up to max_turns face turns, by length:
    [(sequences (N, d) indices into FACE_TURNS, back perms (N, 54))]."""
    from .cube import invert_move

    n = len(FACE_TURNS)
    ok = np.array([[not _redundant(a, b) for b in FACE_TURNS] for a in FACE_TURNS])
    inv_perm = np.array([move_permutation(invert_move(m)) for m in FACE_TURNS], np.int16)
    seqs = np.zeros((1, 0), np.int8)
    backs = np.arange(54, dtype=np.int16)[None]
    out = [(seqs, backs)]
    for _ in range(max_turns):
        if seqs.shape[1]:
            rows, nxt = np.nonzero(ok[seqs[:, -1]])
        else:
            rows, nxt = np.repeat(0, n), np.arange(n)
        # back(seq + m) = P(m^-1)[back(seq)]: undoing m comes first.
        backs = inv_perm[nxt][np.arange(len(nxt))[:, None], backs[rows]]
        seqs = np.concatenate([seqs[rows], nxt[:, None].astype(np.int8)], axis=1)
        out.append((seqs, backs))
    return out


class _LazyLabels:
    """Labels of a free-turn class, built only for the candidates kept."""

    def __init__(self, seqs: np.ndarray):
        self.seqs = seqs

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, i):
        mv = tuple(FACE_TURNS[j] for j in self.seqs[i])
        return " ".join(mv), mv


@lru_cache(maxsize=None)
def step_classes(use_macros: bool = True, max_turns: int = 5, macro_pairs: bool = True) -> list[_StepClass]:
    """Candidate explanations of one gap, grouped by how they are described."""
    from .algs import macro_library

    classes: list[_StepClass] = []

    def add(prior, items):
        if not items:
            return
        back = np.array([_perm_of(_invert_seq(m)) for _, m in items], np.int16)
        nturns = np.array([len(m) for _, m in items])
        classes.append(_StepClass(items, back, nturns, prior))

    for d, (seqs, backs) in enumerate(_free_turns(max_turns)):
        classes.append(_StepClass(_LazyLabels(seqs), backs, np.full(len(seqs), d), d * TURN_CHOICE_COST))
    if use_macros:
        macros = [(m.name, m.moves) for m in macro_library()]
        pick = float(np.log(len(macros)))
        add(pick, macros)
        one = [(" ".join(s), tuple(s)) for s in _sequences(1)]
        mixed = [(f"{a} + {n}", ma + mm) for a, ma in one for n, mm in macros]
        mixed += [(f"{n} + {a}", mm + ma) for a, ma in one for n, mm in macros]
        add(pick + TURN_CHOICE_COST + np.log(2), mixed)
        if macro_pairs:
            add(2 * pick, [(f"{n1} + {n2}", m1 + m2) for n1, m1 in macros for n2, m2 in macros])
    return classes


def _face_columns(cls: _StepClass, face: str) -> np.ndarray:
    """cls.back restricted to one face's nine slots (cached on the class)."""
    cache = cls.__dict__.setdefault("_cols", {})
    if face not in cache:
        cache[face] = np.ascontiguousarray(cls.back[:, _face_slots(face).ravel()])
    return cache[face]


@dataclass
class SegHypothesis:
    state: np.ndarray  # cube at this segment (int8 colors)
    steps: list[tuple[int, str, tuple[str, ...]]]  # (segment index after which
    # the moves happen, label, forward moves), in forward order
    cost: float = 0.0
    misreads: int = 0
    skipped: list[int] = field(default_factory=list)
    t_ref: float = 0.0  # start time of the last segment this hypothesis explained

    @property
    def moves(self) -> list[str]:
        return [m for _, _, mv in self.steps for m in mv]


def neighbour_across(face: str, r: int, side: int) -> str:
    """Cube face beyond a side (0 top, 1 right, 2 bottom, 3 left) of a face
    reading that is the face rotated r quarter turns on screen."""
    from .observe import SIDE_CELLS

    slot = int(rotated_slots(face, r)[SIDE_CELLS[side]])
    for e in EDGE_SLOTS:
        if slot in e:
            other = e[0] if e[1] == slot else e[1]
            return FACES[other // 9]
    raise ValueError("not an edge slot")


def allowed_rotations(seg, color: str, face_of) -> list[int]:
    """Rotations of a face reading consistent with the faces seen beside it."""
    rots = [0, 1, 2, 3]
    for ca, side, cb in getattr(seg, "adjacent", ()):
        if ca != color or cb not in face_of:
            continue
        ok = [r for r in rots if neighbour_across(face_of[ca], r, side) == face_of[cb]]
        if ok:
            rots = ok
    return rots


# A grid can land one row or column off a face, straddling the edge with
# its neighbour: then an edge sticker of the face sits in the middle cell,
# two rows of the reading belong to that face and the third row is the
# neighbouring face's stickers along the shared edge. Each reading is also
# tried that way, at SHIFT_NATS (about 10% of readings, any of four sides).
SHIFT_NATS = float(np.log(40))
_SHIFTS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _across(slot: int, face: str) -> int:
    """The facelet on ``face`` of the piece that holds ``slot``."""
    fi = FACES.index(face)
    for piece in CORNER_SLOTS + EDGE_SLOTS:
        if slot in piece:
            return next(q for q in piece if q // 9 == fi)
    raise ValueError("centre slot")


@lru_cache(maxsize=None)
def _shifted_slots(face: str, r: int, dr: int, dc: int, cells: tuple[int, ...]) -> np.ndarray:
    """Slots seen by reading cells when the grid sits (dr, dc) cells off
    ``face`` (rotated r on screen): true cell (R, C) is reading cell
    (R + dr, C + dc); cells beyond the face show the neighbour across it."""
    rs = rotated_slots(face, r)
    out = []
    for cell in cells:
        R, C = cell // 3 - dr, cell % 3 - dc
        if 0 <= R < 3 and 0 <= C < 3:
            out.append(int(rs[3 * R + C]))
            continue
        side = 0 if R < 0 else 2 if R > 2 else 3 if C < 0 else 1
        edge = int(rs[3 * min(max(R, 0), 2) + min(max(C, 0), 2)])
        out.append(_across(edge, neighbour_across(face, r, side)))
    return np.array(out)


@dataclass
class _Reading:
    garbage: float  # cost of calling the whole reading garbage
    # (slots per rotation (4, k) into the 54-slot state, wanted colors (k,),
    # extra nats per rotation (4,), extra nats for this way of reading it)
    alts: list


def _segment_obs(seg, face_of, min_known: int = 5) -> list[_Reading]:
    """Every readable face of a segment, with the ways it can be explained.
    Rotations the neighbouring faces rule out stay possible at ROTATION_NATS,
    since a neighbour reading can itself be wrong."""
    obs = []
    for color, fo in seg.faces.items():
        known = [fo.known[i] and fo.colors[i] != "?" for i in range(9)]
        cells = [i for i in range(9) if known[i] and i != 4]
        if len(cells) < min_known:
            continue
        alts = []
        if color in face_of:
            face = face_of[color]
            want = np.array([COLOR_TO_INT[fo.colors[i]] for i in cells], np.int8)
            rots = allowed_rotations(seg, color, face_of)
            slots = np.stack([rotated_slots(face, r)[cells] for r in range(4)])
            pen = np.array([0.0 if r in rots else ROTATION_NATS for r in range(4)])
            alts.append((slots, want, pen, 0.0))
        for dr, dc in _SHIFTS:
            mid = 3 * (1 + dr) + (1 + dc)
            # The face is named by the true centre's color, or, when a finger
            # hides it, guessed from the reading's middle cell (often an edge
            # of the same color on a nearly solved face).
            names = {fo.colors[mid]} if known[mid] else {color}
            sc = tuple(i for i in range(9) if known[i] and i != mid)
            want = np.array([COLOR_TO_INT[fo.colors[i]] for i in sc], np.int8)
            for name in names & set(face_of):
                face = face_of[name]
                slots = np.stack([_shifted_slots(face, r, dr, dc, sc) for r in range(4)])
                alts.append((slots, want, np.zeros(4), SHIFT_NATS))
        if alts:
            obs.append(_Reading(GARBAGE_NATS + GARBAGE_PER_STICKER * len(cells), alts))
    return obs


def _obs_faces(obs: list[_Reading]) -> list[str]:
    used = sorted({int(q) // 9 for rd in obs for a in rd.alts for q in a[0].ravel()})
    return [FACES[i] for i in used]


def _mismatches(face_states: dict, obs: list[_Reading], allowed: int):
    """(readings matched, total nats, misread stickers on matched readings) per
    candidate. Each reading takes its cheapest explanation with at most
    ``allowed`` misread stickers, or counts as garbage when that is cheaper.
    face_states[face] holds the candidates' nine colors of that face."""
    faces = list(face_states)
    cols = np.full(54, -1)
    for k, f in enumerate(faces):
        cols[FACES.index(f) * 9: FACES.index(f) * 9 + 9] = np.arange(9) + 9 * k
    allc = np.concatenate([face_states[f] for f in faces], axis=1)
    matched = nats = misread = None
    for rd in obs:
        best_n = best_c = None
        for slots, want, pen, extra in rd.alts:
            per_rot = np.stack([(allc[:, cols[sl]] != want).sum(axis=1) for sl in slots])
            cost = per_rot * MISREAD_NATS + pen[:, None] + extra
            k = cost.argmin(axis=0)
            ar = np.arange(len(allc))
            c, n = per_rot[k, ar], cost[k, ar]
            n = np.where(c <= allowed, n, np.inf)
            if best_n is None:
                best_n, best_c = n, c
            else:
                better = n < best_n
                best_n = np.where(better, n, best_n)
                best_c = np.where(better, c, best_c)
        ok = best_n < rd.garbage
        n = np.where(ok, best_n, rd.garbage)
        c = np.where(ok, best_c, 0)
        matched = ok.astype(np.int32) if matched is None else matched + ok
        nats = n if nats is None else nats + n
        misread = c if misread is None else misread + c
    return matched, nats, misread


def search_segments_from_end(segments, end_state: str, **kw) -> list[SegHypothesis]:
    """Backward search from a known end state (see beam_search)."""
    return beam_search(segments, end_state, forward=False, **kw)[-1]


def search_segments_from_start(segments, start_state: str, **kw) -> list[SegHypothesis]:
    """Forward search from a known start state (see beam_search)."""
    return beam_search(segments, start_state, forward=True, **kw)[-1]


@lru_cache(maxsize=None)
def _macro_names() -> dict[tuple[str, ...], str]:
    from .algs import macro_library

    return {m.moves: m.name for m in macro_library()}


def beam_search(
    segments,
    known_state: str | list[tuple[str, float]],
    forward: bool,
    beam: int = 30,
    max_misreads_per_face: int = 2,
    use_macros: bool = True,
    slack: float = 3.0,
    keep_skips: int = 5,
    on_segment=None,
    macro_pairs: bool = True,
    first: int | None = None,
    last: int | None = None,
    progress: bool = False,
) -> list[list[SegHypothesis]]:
    """Explain segments one by one, starting from a fully known cube.

    forward=False walks from the last segment back to the first, undoing
    moves from known_state (the solved end). forward=True walks from the
    first segment onwards, applying moves to known_state (the scramble).
    Each hypothesis is a fully known cube at the current segment; for each
    segment it tries the candidate step classes cheapest first, keeps the
    best ``beam`` hypotheses, and may call any face reading garbage (see GARBAGE_NATS).

    known_state may also be a list of (state, cost) pairs: several possible
    cubes to start from, each with a prior cost (all must share centres).

    on_segment(si, hyps) is called after each segment; a truthy return stops
    the search there.

    Returns the beam after every processed segment, in processing order, so
    forward and backward runs can be matched segment by segment. Each
    hypothesis's ``steps`` are always in forward time order.
    """
    starts = [(known_state, 0.0)] if isinstance(known_state, str) else list(known_state)
    centre_of = starts[0][0]
    face_of = _scheme_faces({f: centre_of[FACES.index(f) * 9 + 4] for f in FACES})
    classes = step_classes(use_macros, macro_pairs=macro_pairs)
    names = _macro_names()
    first = 0 if first is None else first
    last = len(segments) - 1 if last is None else last
    order = range(first, last + 1) if forward else range(last, first - 1, -1)
    t0 = segments[first].t0 if forward else segments[last].t1
    hyps = [SegHypothesis(state_to_ints(st), [], cost=float(c), t_ref=t0) for st, c in starts]
    history: list[list[SegHypothesis]] = []
    for si in order:
        seg = segments[si]
        obs = _segment_obs(seg, face_of)
        if not obs:
            history.append(hyps)
            continue
        garbage = sum(rd.garbage for rd in obs)
        faces = _obs_faces(obs)
        # Candidates are kept as arrays and only the ones that make the beam
        # become hypotheses: (cost, parent, class, index into class).
        chunks: list[tuple[np.ndarray, int, int, np.ndarray, np.ndarray]] = []
        # Calling every reading garbage is always possible, which bounds how
        # far worth searching (and keeps a segment nothing explains cheap).
        best = min(h.cost for h in hyps) + garbage
        for hi, h in enumerate(hyps):
            gap = (seg.t0 - h.t_ref) if forward else (h.t_ref - seg.t1)
            lbs = sorted(((c.min_cost(gap), ci) for ci, c in enumerate(classes)), key=lambda x: x[0])
            for lb, ci in lbs:
                if h.cost + lb > best + slack:
                    break
                cls = classes[ci]
                face_states = {f: h.state[_face_columns(cls, f)] for f in faces}
                good, bad_nats, nbad = _mismatches(face_states, obs, max_misreads_per_face)
                hits = np.flatnonzero(good > 0)
                if not len(hits):
                    continue
                cost = (h.cost + cls.prior + bad_nats[hits]
                        + _poisson_cost(cls.nturns[hits], TURN_RATE * max(gap, 1 / 30)))
                chunks.append((cost, hi, ci, hits, nbad[hits]))
                best = min(best, float(cost.min()))
        t_new = seg.t1 if forward else seg.t0
        cands: list[tuple[float, int, int, int, int]] = []
        for cost, hi, ci, hits, nbad in chunks:
            keep = np.argsort(cost)[: 4 * beam]
            cands += [(float(cost[k]), hi, ci, int(hits[k]), int(nbad[k])) for k in keep]
        cands.sort(key=lambda c: c[0])
        new: dict[bytes, SegHypothesis] = {}
        for cost, hi, ci, idx, nbad in cands:
            if len(new) >= beam:
                break
            h, cls = hyps[hi], classes[ci]
            st = h.state[cls.back[idx]]
            key = st.tobytes()
            if key in new:
                continue
            label, fwd = cls.labels[idx]
            if forward:
                # back[idx] applies the inverse of fwd, which is what
                # happened going forward in time.
                moves = tuple(_invert_seq(fwd))
                lab = names.get(moves, " ".join(moves)) if fwd else ""
                steps = h.steps + ([(si, lab, moves)] if moves else [])
            else:
                steps = ([(si, label, fwd)] if fwd else []) + h.steps
            new[key] = SegHypothesis(st, steps, cost, h.misreads + nbad, list(h.skipped), t_new)
        # Any segment may be ignored, at a price, so one bad reading can't
        # force invented turns. A misread can usually be "explained" by many
        # different wrong turns, which would crowd the skipping hypotheses
        # out of the beam, so the best few skips always stay.
        skips = []
        for h in hyps:
            key = h.state.tobytes()
            cost = h.cost + garbage
            if key not in new or new[key].cost > cost:
                skips.append((key, SegHypothesis(h.state, h.steps, cost, h.misreads,
                                                 h.skipped + [si], h.t_ref)))
        merged = sorted(list(new.items()) + skips, key=lambda kv: kv[1].cost)
        out: dict[bytes, SegHypothesis] = {}
        for key, hh in merged:
            if key not in out and len(out) < beam:
                out[key] = hh
        for key, hh in skips[:keep_skips]:
            if key not in out:
                out[key] = hh
        hyps = sorted(out.values(), key=lambda h: h.cost)
        history.append(hyps)
        if on_segment is not None and on_segment(si, hyps):
            break  # the caller asked to stop
        if progress:
            b = hyps[0]
            tag = "SKIP" if b.skipped and b.skipped[-1] == si else "-"
            print(f"{'F' if forward else 'B'} seg {si:3d} {seg}  n={len(cands)} cost={b.cost:.1f} "
                  f"moves={len(b.moves)} mis={b.misreads} skip={len(b.skipped)} {tag}", flush=True)
    return history
