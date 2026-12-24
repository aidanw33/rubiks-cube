"""The tracker on drawn video: a known cube turned and rotated by known moves."""

import cv2
import numpy as np
import pytest

from rubiks.continuity import check_continuity
from rubiks.cube import Cube, NORMALS, _NORMAL
from rubiks.fit import (AXES, COLORS, IN_LAYER, STICKER_CENTERS, STICKER_NORMALS, ColorLearner, _tan, rotvec)
from rubiks.follow import Hyp, path, step
from rubiks.handheld import ORIENTATIONS, SOLVER_FACES_CAMERA, as_held, permutation, rename, rotation_moves, turns
from rubiks.solvefile import Move, SolveFile

BGR = {"W": (235, 235, 235), "Y": (40, 220, 235), "G": (80, 170, 30), "B": (180, 80, 20),
       "R": (40, 30, 200), "O": (30, 110, 245)}
F, SIZE = 650.0, (360, 640)
AREA = (F / 22) ** 2


def rot(v):
    out = np.empty((3, 3))
    rotvec(*np.asarray(v, float), out)
    return out


def draw(state, R, t, layer=-1, theta=0.0):
    im = np.full((*SIZE, 3), 25, np.uint8)
    T = rot(-theta * AXES[layer]) if layer >= 0 else np.eye(3)
    for s in range(54):
        A = R @ T if layer >= 0 and IN_LAYER[layer, s] else R
        c = A @ STICKER_CENTERS[s] + t
        if (A @ STICKER_NORMALS[s]) @ c >= 0:
            continue
        P = np.array([STICKER_CENTERS[s] + u * _tan[s][0] + v * _tan[s][1]
                      for u, v in ((-.45, -.45), (.45, -.45), (.45, .45), (-.45, .45))]) @ A.T + t
        q = F * P[:, :2] / P[:, 2:] + [SIZE[1] / 2, SIZE[0] / 2]
        cv2.fillConvexPoly(im, q.astype(np.int32), BGR[COLORS[state[s]]])
    return im


@pytest.fixture(scope="module")
def pixels():
    rng = np.random.default_rng(0)
    near = lambda c: np.clip(rng.normal(c, 6, (3000, 3)), 0, 255)
    return ColorLearner([near(BGR[c]) for c in COLORS], near((25, 25, 25))).model()


def test_follows_turns_and_whole_cube_rotation(pixels):
    start = Cube().apply("R U2 F' L D B2 R'")
    state = np.array([COLORS.index(c) for c in start.state])
    R, t = SOLVER_FACES_CAMERA @ rot([0.5, 0.4, 0]), np.array([0.0, 0, 22])
    frames, cur = [], state.copy()

    def turn(face, sign, n=6):
        nonlocal cur
        k = "URFDLB".index(face)
        for i in range(1, n):
            frames.append(draw(cur, R, t, k, sign * np.pi / 2 * i / n))
        from rubiks.cube import move_permutation
        cur = cur[move_permutation(face + ("" if sign > 0 else "'"))]
        frames.extend([draw(cur, R, t)] * 4)

    frames.extend([draw(cur, R, t)] * 4)
    turn("U", 1)
    turn("R", -1)
    R0 = R
    for i in range(1, 13):  # a quarter rotation of the whole cube about its U axis
        R = R0 @ rot(np.array(_NORMAL["U"]) * -np.pi / 2 * i / 12)
        frames.append(draw(cur, R, t))
    frames.extend([draw(cur, R, t)] * 12)
    turn("F", 1)
    hyps = [Hyp(state, R0, t, frame=-1)]
    for i, im in enumerate(frames):
        hyps = step(hyps, pixels.evidence(im), i, F, AREA, beam=40)
    track = path(hyps[0])[1:]
    fixed = turns(track)
    assert [e.move for e in fixed] == ["U", "R'", "F"]
    assert (track[-1].state == cur).all()
    hold, events = as_held(track, fixed)
    held = "".join(np.array(list(start.state))[permutation(hold)])
    names = [e.move for e in events]
    assert "y" in names and names.index("y") == 2 and len(names) == 4
    sf = SolveFile(start_state=held, moves=[Move(e.move, e.f0 / 30, duration=(e.f1 - e.f0) / 30) for e in events])
    sf.fill_states()
    assert check_continuity(sf) == []


def test_renamed_turns_and_rotations_give_the_same_cube():
    start = Cube().apply("L2 D F R' U B")
    for a in ORIENTATIONS[::5]:
        for b in ORIENTATIONS[::7]:
            held = "".join(np.array(list(start.state))[permutation(a)])
            moves = [rename("R", a), *rotation_moves(a, b), rename("D'", b)]
            want = start.copy().apply("R D'").state
            assert Cube(held).apply(moves).state == "".join(np.array(list(want))[permutation(b)])


def test_continuity_catches_made_up_moves():
    def solve(moves):
        return SolveFile(start_state=Cube().state, moves=moves).fill_states()

    ok = [Move("R", 1.0, duration=0.2), Move("U", 1.3, duration=0.2), Move("y", 1.5, duration=0.1)]
    assert check_continuity(solve(ok)) == []
    burst = [Move(m, 1.0 + 0.002 * i) for i, m in enumerate("R U F L D B R U".split())]
    assert any("too fast" in p for p in check_continuity(solve(burst)))
    assert any("not seen" in p for p in check_continuity(solve([Move("R", 1.0, confidence=0.0)])))
    overlap = [Move("R", 1.0, duration=0.5), Move("U", 1.1, duration=0.2)]
    assert any("before R has finished" in p for p in check_continuity(solve(overlap)))
    bad = solve(ok)
    bad.end_state = Cube().state
    assert any("do not lead" in p for p in check_continuity(bad))


def test_turns_that_undo_themselves_unseen_are_dropped():
    from rubiks.cube import FACES
    from rubiks.handheld import _drop_unseen_pairs

    d, r = FACES.index("D"), FACES.index("R")
    seen_slow = [[d, 1, 10, 10], [d, -1, 30, 30]]
    assert _drop_unseen_pairs([list(g) for g in seen_slow], set()) == seen_slow
    assert _drop_unseen_pairs([list(g) for g in seen_slow], {30}) == []
    too_fast = [[r, 1, 5, 5], [d, 1, 10, 10], [d, -1, 14, 14]]
    assert _drop_unseen_pairs(too_fast, set()) == [[r, 1, 5, 5]]


def test_cube_is_picked_up_again_after_a_cut():
    from rubiks.follow import FIND_WITHIN, LOST_FOR, Hyp, _Lost

    state = np.repeat(np.arange(6), 9)
    lost = _Lost()
    hyps = []
    for frame in range(FIND_WITHIN + 60):
        hyps = [Hyp(state, np.eye(3), np.zeros(3), frame=frame, evidence=25.0, cost=-25.0 * frame)]
        lost.saw(hyps)
    pose = (np.diag([1.0, -1.0, -1.0]), np.ones(3))
    assert lost.found(hyps, pose, frame, 1) == []  # never lost, nothing to find
    seen = frame
    for frame in range(seen + 1, seen + 1 + LOST_FOR):
        hyps = [Hyp(state[::-1], np.eye(3), np.zeros(3), frame=frame, evidence=-2.0, cost=hyps[0].cost + 2)]
        lost.saw(hyps)
    again, = lost.found(hyps, pose, frame, 1)
    assert (again.state == state).all() and again.frame == frame
    assert np.allclose(again.R, pose[0]) and again.cost > hyps[0].cost - 60
    steps = 0
    while again.frame > seen:  # one entry per frame in between, none of them a turn
        assert not again.quarters
        again, steps = again.parent, steps + 1
    assert steps == LOST_FOR
