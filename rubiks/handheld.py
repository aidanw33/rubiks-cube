"""From a followed cube (:mod:`rubiks.follow`) to a move list as the solver
made it: turns named by the side they were on in the solver's hands, with
x/y/z rotations wherever the solver re-gripped the whole cube.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cube import FACES, _BASE, _NORMAL, _rotation_matrix, format_move, move_permutation
from .follow import Hyp, turning

_OPPOSITE = {"U": "D", "D": "U", "L": "R", "R": "L", "F": "B", "B": "F"}
TOGETHER = 4  # frames; opposite layers turned this close in time are one middle-layer turn
TOO_BRIEF = 12  # frames in which nobody turns a layer and turns it back
SAME_REGRIP = 20  # frames between rotations that count as one movement
ALIGNED = 0.25  # radians: a layer this close to square is not mid-turn


@dataclass
class Event:
    move: str
    f0: int  # frame the motion starts
    f1: int  # frame it ends
    seen: float = 1.0  # share of its frames where the picture backs it


# ---------------------------------------------------------------- turns

def turns(track: list[Hyp], max_pause: int = 2) -> list[Event]:
    """Face turns (fixed frame) of a track. A layer that wavers around the
    halfway point and goes back is no turn; two quarters without a pause in
    between are one half turn."""
    unseen = {i for i, h in enumerate(track) if h.hidden or len({k for k, _ in h.quarters}) < len(h.quarters)}
    quarters = [(i, k, s) for i, h in enumerate(track) for k, s in h.quarters]
    groups: list[list] = []  # [layer, net quarters, first index, last index]
    for i, k, s in quarters:
        # The layer's last turn, unless a turn on another axis came after it.
        n = len(groups) - 1
        while n >= 0 and FACES[groups[n][0]] == _OPPOSITE[FACES[k]]:
            n -= 1
        if n >= 0 and groups[n][0] == k:
            g = groups[n]
            between = track[g[3]:i]
            aligned = sum(1 for h in between if not turning(h.layer, k) or abs(h.theta) < ALIGNED)
            if aligned == 0 or (np.sign(g[1]) == s and aligned <= max_pause):
                g[1] += s
                g[3] = i
                if g[1] == 0:
                    del groups[n]
                continue
        groups.append([k, s, i, i])
    evidence = np.array([h.evidence for h in track])
    faint = set(np.flatnonzero(evidence < 0.5 * np.median(evidence)))
    groups = _drop_unseen_pairs([g for g in groups if g[1] % 4], unseen, faint)
    out = []
    for n, (k, q, a, b) in enumerate(groups):
        lo = groups[n - 1][3] if n else 0
        hi = groups[n + 1][2] if n + 1 < len(groups) else len(track) - 1
        i = a
        while i - 1 > lo and turning(track[i - 1].layer, k) and abs(track[i - 1].theta) > 0.12:
            i -= 1
        j = b
        while j < hi and turning(track[j].layer, k) and abs(track[j].theta) > 0.12:
            j += 1
        i = max(lo, i - 1) if i == a or i > lo else i
        out.append(Event(format_move(FACES[k], q), track[i].frame, max(track[j].frame, track[i].frame + 1)))
    # One turn ends before the next on another axis can begin.
    for a, b in zip(out, out[1:]):
        if b.move[0] != _OPPOSITE[a.move[0]] and a.f1 > b.f0:
            middle = max(a.f0 + 1, min(a.f1, (a.f1 + b.f0 + 1) // 2))
            a.f1, b.f0 = middle, min(max(b.f0, middle), max(b.f1 - 1, middle))
            b.f1 = max(b.f1, b.f0 + 1)
    return out


def _drop_unseen_pairs(groups: list[list], unseen: set[int], faint: set[int] = frozenset()) -> list[list]:
    """Turns out of the camera's sight are inferred from their result. A pair
    of the same layer that comes to nothing has no result, so it goes: the
    second was only ever the correction of the first. An unseen pair that adds
    up to a single turn becomes that turn. A pair that comes to nothing while
    the picture hardly backs the track (``faint``), or faster than a hand could
    turn a layer there and back, goes too."""
    def guessed(g):
        return any(i in unseen for i in range(g[2], g[3] + 1))

    def doubtful(g):
        return guessed(g) or sum(i in faint for i in range(g[2] - 3, g[3] + 4)) > 3

    i = 0
    while i < len(groups):
        j = i + 1
        while j < len(groups) and FACES[groups[j][0]] == _OPPOSITE[FACES[groups[i][0]]]:
            j += 1
        if j < len(groups) and groups[j][0] == groups[i][0]:
            net = groups[i][1] + groups[j][1]
            sure = 2 - guessed(groups[i]) - guessed(groups[j])
            if net % 4 == 0 and (groups[j][2] - groups[i][3] <= TOO_BRIEF or doubtful(groups[i]) or doubtful(groups[j])):
                del groups[j], groups[i]
                i = max(0, i - 2)
                continue
            if sure == 0:
                groups[j] = [groups[j][0], net, *groups[j][2:]]
                del groups[i]
                continue
        i += 1
    return groups


# ---------------------------------------------------------------- how it is held

def _orientations() -> list[np.ndarray]:
    gens = [_rotation_matrix(_NORMAL[f], -1) for f in "RUF"]
    out = [np.eye(3, dtype=int)]
    for m in out:
        for g in gens:
            n = g @ m
            if not any((n == o).all() for o in out):
                out.append(n)
    return out


ORIENTATIONS = _orientations()
_FLAT = np.array([o.ravel() for o in ORIENTATIONS])
_FACE_OF_NORMAL = {v: k for k, v in _NORMAL.items()}
# Held axes (right, up, front as columns) in camera coordinates.
SOLVER_FACES_CAMERA = np.array([[-1.0, 0, 0], [0, -1, 0], [0, 0, 1]])
CAMERA_VIEW = np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]])


def _nearest_rotation(M):
    u, _, vt = np.linalg.svd(M)
    return u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt


def _angles(R, H):
    """Angle between each frame's pose and each of the 24 ways to hold the cube."""
    rel = np.einsum("ji,njk->nik", H, R).reshape(len(R), 9)  # H^T R
    return np.arccos(np.clip((rel @ _FLAT.T - 1) / 2, -1, 1))


def _turn_cost() -> np.ndarray:
    n = len(ORIENTATIONS)
    c = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            c[a, b] = len(rotation_moves(ORIENTATIONS[a], ORIENTATIONS[b]))
    return c


def _rotation_words() -> dict:
    words = {ORIENTATIONS[0].tobytes(): []}
    singles = []
    for m in ("x", "x'", "x2", "y", "y'", "y2", "z", "z'", "z2"):
        turns_ = {"": 1, "'": 3, "2": 2}[m[1:]]
        singles.append((m, _rotation_matrix(_NORMAL[_BASE[m[0]][0]], -turns_)))
    level = [(ORIENTATIONS[0], [])]
    while level:
        nxt = []
        for M, w in level:
            for m, r in singles:
                n = r @ M
                if n.tobytes() not in words:
                    words[n.tobytes()] = w + [m]
                    nxt.append((n, w + [m]))
        level = nxt
    return words


_WORDS = _rotation_words()


def rotation_moves(a: np.ndarray, b: np.ndarray) -> list[str]:
    """x/y/z moves that take holding orientation a to b."""
    return _WORDS[(b @ a.T).astype(int).tobytes()]


# How much a turn's name speaks against a way of holding the cube. Hands turn
# the top and the right layer most, and hardly ever the bottom and the back.
_AWKWARD = {"U": 0.0, "R": 0.0, "F": 1.0, "L": 1.0, "M": 0.5, "D": 2.5, "E": 3.0, "S": 3.0, "B": 4.0}
NAME_COST = 15.0
TILTS = np.radians([-90, -60, -30, 0, 30, 60, 90])  # of the cube towards the camera or away, tried as a start
TILT_COST = 20.0  # for a usual tilt far from upright


@dataclass
class _Slice:
    """A turn of a middle layer. The tracker measures by the centers, which
    such a turn moves, so for the hands the cube's name-giving orientation
    changes although nothing but the middle layer did."""

    after: np.ndarray  # orientation index before -> after
    names: list[str]  # by orientation before


def _slice(first: str, second: str) -> _Slice:
    """The middle-layer turn that two simultaneous outer turns amount to."""
    outer = move_permutation(first)[move_permutation(second)]
    after, names = [], []
    for a in range(len(ORIENTATIONS)):
        for name in (b + s for b in "MES" for s in ("", "'", "2")):
            turned = _PERMUTATIONS[a][move_permutation(name)]
            b = next((b for b, p in enumerate(_PERMUTATIONS) if (outer[p] == turned).all()), None)
            if b is not None:
                after.append(b)
                names.append(name)
                break
    return _Slice(np.array(after), names)


def holding(R: np.ndarray, base: np.ndarray, turned: list[tuple[int, object]] = (), switch: float = 70.0) -> np.ndarray:
    """Index into ORIENTATIONS per frame. The solver's usual tilt towards the
    camera is learned from the video; small wobbles don't count as rotations.

    ``turned``: (index, fixed-frame turn or _Slice) of every turn, in order.
    A cube tilted halfway could be named two ways; the one that calls for the
    turns hands usually make is taken."""
    best = None
    for tilt in TILTS:
        c, s = np.cos(tilt), np.sin(tilt)
        H = base @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        cost, path, H = _holding_near(R, H, turned, switch)
        off = np.arccos(np.clip((np.trace(base.T @ H) - 1) / 2, -1, 1))
        cost += TILT_COST * (off / 0.6) ** 2
        if best is None or cost < best[0] - 1e-6:
            best = (cost, path)
    return best[1]


def _holding_near(R: np.ndarray, base: np.ndarray, turned, switch: float, rounds: int = 4):
    """(cost, orientation per frame, usual tilt), starting from a usual tilt."""
    """Index into ORIENTATIONS per frame. The solver's usual tilt towards the
    camera is learned from the video; small wobbles don't count as rotations."""
    H = base.copy()
    trans = switch * _turn_cost()
    names = np.zeros((len(R), 24))
    slices: dict[int, _Slice] = {}
    for i, move in turned:
        if isinstance(move, _Slice):
            slices[i] = move
            words = move.names
        else:
            words = [rename(move, o) for o in ORIENTATIONS]
        # A slice's name goes by how the cube is held before it.
        names[max(i - 1, 0) if isinstance(move, _Slice) else i] += [NAME_COST * _AWKWARD[w[0]] for w in words]
    path, total = None, 0.0
    for _ in range(rounds):
        cost = (_angles(R, H) / 0.6) ** 2 + names
        n = len(R)
        acc = cost[0].copy()
        back = np.zeros((n, 24), int)
        for i in range(1, n):
            tot = acc[:, None] + (trans[slices[i].after] if i in slices else trans)
            back[i] = tot.argmin(axis=0)
            acc = tot[back[i], np.arange(24)] + cost[i]
        path = np.zeros(n, int)
        path[-1] = acc.argmin()
        total = float(acc.min())
        for i in range(n - 1, 0, -1):
            path[i - 1] = back[i, path[i]]
        new = _nearest_rotation(sum(R[i] @ ORIENTATIONS[path[i]].T for i in range(n)))
        if np.allclose(new, H, atol=1e-3):
            break
        H = new
    return total, path, H


def permutation(o: np.ndarray) -> np.ndarray:
    """Facelet permutation that re-expresses a fixed-frame state as held."""
    p = np.arange(54)
    for m in rotation_moves(ORIENTATIONS[0], o):
        p = p[move_permutation(m)]
    return p


_PERMUTATIONS = [permutation(o) for o in ORIENTATIONS]


def rename(move: str, o: np.ndarray) -> str:
    """A fixed-frame face turn as named in holding orientation o."""
    n = tuple(int(v) for v in o @ np.array(_NORMAL[move[0]]))
    return _FACE_OF_NORMAL[n] + move[1:]


def _join_doubles(events: list[Event], pause: float = 8) -> list[Event]:
    """Two quarter turns of a layer in a row, without letting go, are a half turn."""
    out: list[Event] = []
    for e in events:
        last = out[-1] if out else None
        if (last and last.move == e.move and e.move[0] in FACES and not e.move.endswith("2")
                and e.f0 - last.f1 <= pause):
            out[-1] = Event(e.move[0] + "2", last.f0, e.f1, (last.seen + e.seen) / 2)
        else:
            out.append(e)
    return out


def _as_middle(events: list[Event]) -> list[Event | tuple[Event, Event]]:
    """Pairs up opposite layers that turn together: a middle-layer turn."""
    out: list = []
    for e in events:
        last = out[-1] if out else None
        if (isinstance(last, Event) and e.move[0] == _OPPOSITE[last.move[0]]
                and abs(e.f0 - last.f0) <= TOGETHER and abs(e.f1 - last.f1) <= TOGETHER
                and (e.move[1:], last.move[1:]) in (("", "'"), ("'", ""), ("2", "2"))):
            out[-1] = (last, e)
        else:
            out.append(e)
    return out


def as_held(track: list[Hyp], events: list[Event], solver_faces_camera: bool = True):
    """(start orientation, events with rotations, turns renamed)."""
    R = np.array([h.R for h in track])
    frames = np.array([h.frame for h in track])
    todo = []  # (event, its _Slice if it is one, index of the frame that counts)
    for e in _as_middle(events):
        if isinstance(e, tuple):
            a, b = e
            whole = Event("", min(a.f0, b.f0), max(a.f1, b.f1), (a.seen + b.seen) / 2)
            todo.append((whole, _slice(a.move, b.move)))
        else:
            todo.append((e, None))
    middle, taken = [], 0
    for e, _ in todo:
        i = int(np.searchsorted(frames, (e.f0 + e.f1) / 2))
        taken = min(max(i, taken + 1), len(frames) - 1)  # one turn a frame
        middle.append(taken)
    turned = [(i, s or e.move) for i, (e, s) in zip(middle, todo)]
    hold = holding(R, SOLVER_FACES_CAMERA if solver_faces_camera else CAMERA_VIEW, turned)
    slice_at = {i: s for i, s in turned if isinstance(s, _Slice)}
    out, cur = [], hold[0]
    changes = []
    for i in range(1, len(hold)):
        expected = slice_at[i].after[hold[i - 1]] if i in slice_at else hold[i - 1]
        if hold[i] != expected:
            changes.append((i, hold[i]))
    ci = 0

    def regrip(until, latest):
        """Rotations up to a frame. Ones that run into each other are one
        movement of the hands, so they are written as where it ended up."""
        nonlocal ci, cur
        while ci < len(changes) and changes[ci][0] <= until:
            i, o = changes[ci]
            f0 = f1 = int(frames[i])
            ci += 1
            while ci < len(changes) and changes[ci][0] <= until and frames[changes[ci][0]] <= f1 + SAME_REGRIP:
                i, o = changes[ci]
                f1 = int(frames[i])
                ci += 1
            words = rotation_moves(ORIENTATIONS[cur], ORIENTATIONS[o])
            end = min(f1 + 4, latest)
            start = min(max(f0 - 5, out[-1].f1 if out else 0), end - 1)
            for j, w in enumerate(words):
                a = start + (end - start) * j / len(words)
                b = start + (end - start) * (j + 1) / len(words)
                out.append(Event(w, a, b))
            cur = o

    for i, (e, middle_turn) in zip(middle, todo):
        if middle_turn:
            regrip(i - 1, e.f0)
            out.append(Event(middle_turn.names[cur], e.f0, e.f1, e.seen))
            cur = middle_turn.after[cur]
        else:
            regrip(i, e.f0)
            out.append(Event(rename(e.move, ORIENTATIONS[cur]), e.f0, e.f1, e.seen))
    regrip(len(frames), int(frames[-1]))
    return ORIENTATIONS[hold[0]], _join_doubles(out)
