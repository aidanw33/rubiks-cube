"""Finding the solve in a video, reading any kind of video, and tracks made backward."""

import cv2
import numpy as np

from rubiks.bounds import find_scramble, first_view, solved_view
from rubiks.camera import Setup
from rubiks.cube import Cube
from rubiks.fit import COLORS
from rubiks.follow import Hyp, in_reverse
from rubiks.handheld import turns
from rubiks.observe import FaceObs, Segment
from rubiks.reconstruct import from_first_sight, from_inspection, join
from rubiks.track import neighbour_across, rotated_slots
from rubiks.video import Video

FACE_COLOR = dict(zip("URFDLB", "WRGYOB"))


def views(state, t, faces):
    """A second of video showing these faces one after another, each with its
    neighbour, as the reader would report them."""
    out = []
    for i, f in enumerate(faces):
        side_faces = [(s, FACE_COLOR[neighbour_across(f, 0, s)]) for s in range(4)]
        obs = {FACE_COLOR[f]: FaceObs("".join(state[s] for s in rotated_slots(f, 0)), [True] * 9, 5)}
        t0 = t + i / len(faces)
        out.append(Segment(int(t0 * 30), int(t0 * 30) + 4, t0, t0 + 0.12, obs, 5,
                           {(FACE_COLOR[f], s, c) for s, c in side_faces}))
    return out


def test_finds_the_scramble_after_the_scrambling():
    cube, segments = Cube(), []
    for i, m in enumerate("R U2 F' L D B2 R' U F2 L' D' R2".split()):
        segments += views(cube.state, float(i), "URFDLB"[i % 4: i % 4 + 3])
        cube = cube.apply(m)
    scrambled = cube.state
    for i in range(12, 20):
        segments += views(scrambled, float(i), "URFDLB")
    for i, m in enumerate("F R U R' U' F' L D".split()):
        cube = cube.apply(m)
        segments += views(cube.state, 20.0 + i, "URF")
    found = find_scramble(segments)
    assert found.state == scrambled


def _setup(shown):
    eye = (np.eye(3), np.zeros(3))
    return Setup(1.0, 1.0, None, {f: eye for f in shown},
                 {f: [("".join(s[i] for i in rotated_slots(x, 1)), [True] * 9) for x in "UF"]
                  for f, s in shown.items()})


def test_first_view_of_the_scramble():
    scrambled = Cube().apply("R U2 F' L D B2").state
    before = Cube().apply("R U2 F' L D").state
    shown = {f: before for f in range(0, 30, 3)} | {f: scrambled for f in range(30, 90, 3)}
    setup = _setup(shown)
    assert first_view(setup, scrambled, 0.0, 5.0, 30.0) == 30


def test_solved_cube_is_recognised_from_the_pixels():
    from test_follow import AREA, BGR, F, SOLVER_FACES_CAMERA, draw, rot

    from rubiks.fit import ColorLearner

    rng = np.random.default_rng(0)
    near = lambda c: np.clip(rng.normal(c, 6, (3000, 3)), 0, 255)
    colors = ColorLearner([near(BGR[c]) for c in COLORS], near((25, 25, 25)))
    R, t = SOLVER_FACES_CAMERA @ rot([0.5, 0.4, 0]), np.array([0.0, 0, 22])
    states = {300: "", 310: "U", 320: "", 330: "", 340: "R"}  # frame -> turns away from solved

    class Clip:
        fps = 30.0
        n = 0

        def read(self, frames):
            for f in frames:
                near_f = min(states, key=lambda s: abs(s - f))
                state = np.array([COLORS.index(c) for c in Cube().apply(states[near_f]).state])
                yield f, cv2.resize(draw(state, R, t), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)

    def setup(frames):
        # As often happens, the grid reader is sure of few stickers.
        few = [("W" * 9, [False] * 3 + [True] * 2 + [False] * 4), ("G" * 9, [False] * 4 + [True] + [False] * 4)]
        return Setup(F, AREA, colors, {f: (R, t) for f in frames}, {f: few for f in frames})

    assert solved_view(Clip(), setup(states)) == 330
    assert solved_view(Clip(), setup([310, 340])) is None
    # Where no face could be read, the whole cube is still found.
    clip, blind = Clip(), setup([])
    clip.n = 345
    assert 315 <= solved_view(clip, blind) <= 335
    R1, t1 = blind.poses[solved_view(clip, blind)]
    assert np.allclose(R1, R, atol=0.05) and np.allclose(t1[:2], t[:2], atol=0.2)


def _track(moves, wait=20):
    """A track, one Hyp per frame, of quarter turns made instantly."""
    from rubiks.cube import FACES, move_permutation
    state = np.array([COLORS.index(c) for c in Cube().apply("L2 D F R'").state])
    out = [Hyp(state, np.eye(3), np.zeros(3), evidence=20.0, frame=0)]
    for m in moves:
        for i in range(wait):
            q = ()
            if i == wait - 1:
                state, q = state[move_permutation(m)], ((FACES.index(m[0]), -1 if "'" in m else 1),)
            out.append(Hyp(state, np.eye(3), np.zeros(3), evidence=20.0, frame=len(out), quarters=q))
    out += [Hyp(state, np.eye(3), np.zeros(3), evidence=20.0, frame=len(out) + i) for i in range(wait)]
    return out


def test_a_backward_track_reads_the_same_forward():
    forward = _track(["R", "U'", "F"])
    # The same frames as a tracker going backward would report them.
    backward = []
    for i in range(len(forward) - 1, -1, -1):
        nxt = forward[i + 1] if i + 1 < len(forward) else None
        q = tuple((k, -s) for k, s in reversed(nxt.quarters)) if nxt else ()
        h = forward[i]
        backward.append(Hyp(h.state, h.R, h.t, evidence=h.evidence, frame=h.frame, quarters=q))
    again = in_reverse(backward)
    assert [(e.move, e.f0) for e in turns(again)] == [(e.move, e.f0) for e in turns(forward)]
    assert [e.move for e in turns(again)] == ["R", "U'", "F"]


def test_tracks_that_lose_the_cube_are_joined_where_they_agree():
    good = _track(["R", "U'", "F", "D", "L'", "B"], wait=60)
    bad = lambda h, k=1: Hyp(np.roll(h.state, k), h.R, h.t, evidence=1.0, frame=h.frame)
    forward = [h if h.frame < 200 else bad(h) for h in good]
    backward = [bad(h) if h.frame < 150 else h for h in good]
    joined = join(forward, backward, 30.0)
    assert [e.move for e in turns(joined)] == ["R", "U'", "F", "D", "L'", "B"]
    assert join([h if h.frame < 100 else bad(h, 2) for h in good], backward, 30.0) is None


def test_scrambling_is_dropped_when_only_the_end_was_known():
    track = _track(["R", "U'", "F"], wait=10)
    last = track[-1]
    wait = [Hyp(last.state, last.R, last.t, evidence=20.0, frame=last.frame + 1 + i) for i in range(200)]
    solve = [Hyp(h.state, h.R, h.t, evidence=20.0, frame=wait[-1].frame + 1 + h.frame, quarters=h.quarters)
             for h in _track(["D", "L"], wait=10)]
    assert [e.move for e in turns(from_inspection(track + wait + solve, 30.0))] == ["D", "L"]


def test_reads_fast_large_video_as_30_fps_at_a_working_size(tmp_path):
    p = tmp_path / "v.mp4"
    out = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 60, (1080, 1920))
    for i in range(60):
        out.write(np.full((1920, 1080, 3), 4 * i, np.uint8))
    out.release()
    v = Video(p)
    assert (v.n, v.fps, v.stride, v.size) == (30, 30.0, 2, (720, 1280))
    seen = list(v.read(range(3, 9)))
    assert [i for i, _ in seen] == list(range(3, 9)) and seen[0][1].shape == (1280, 720, 3)
    assert all(abs(im.mean() - 8 * i) < 4 for i, im in seen)
    back = list(v.read_back(25, 4, lambda im: im.mean(), chunk=8))
    assert [i for i, _ in back] == list(range(25, 3, -1))
    assert all(abs(m - 8 * i) < 4 for i, m in back)


def test_weak_stretches_are_bracketed_by_clear_frames():
    from rubiks.refine import weak_stretches

    track = _track(["R", "U'", "F"], wait=100)
    for h in track[150:180]:
        h.evidence = 4.0
    [(a, b)] = weak_stretches(track)
    assert 120 < a < 150 and 180 <= b < 200
    assert weak_stretches(_track(["R", "U"], wait=100)) == []


def test_cube_distance_ignores_other_stretches_and_misreadings():
    from rubiks.camera import usual_depth

    rng = np.random.default_rng(0)
    solve = rng.normal(22, 1, 40)
    assert abs(usual_depth(solve) - 22) < 1
    far = rng.normal(45, 1, 30)
    junk = rng.uniform(5, 200, 40)
    assert abs(usual_depth(np.concatenate([solve, far, junk])) - 22) < 2


def test_colors_are_learned_from_the_cube_not_the_room():
    from rubiks.camera import _CENTERS, choose_colors
    from rubiks.follow import _orthonormal

    bgr = {"W": (225, 225, 225), "Y": (40, 215, 230), "G": (80, 160, 30), "B": (175, 80, 20),
           "R": (45, 35, 190), "O": (30, 110, 240)}
    state = Cube().apply("R U2 F' L D B2 R' U F2").state
    rng = np.random.default_rng(3)
    f, records, truth = 0.9 * 1280, [], []
    room = np.array([[90, 120, 190], [60, 80, 140], [120, 150, 215], [40, 60, 90], [150, 120, 90], [70, 70, 75]], float)
    for i in range(240):
        faces = []
        for _ in range(2):  # things in the room that look like grids
            a, b = np.array([rng.uniform(20, 60), 5.0]), np.array([-5.0, rng.uniform(20, 60)])
            faces.append(dict(bgr=room[rng.integers(0, 6, (3, 3))] + rng.normal(0, 12, (3, 3, 3)),
                              detected=np.ones((3, 3), bool), origin=rng.uniform(100, 500, 2), a=a, b=b,
                              certain=True, nj=4))
        records.append((3 * i, i / 10, faces))
    tilt = _orthonormal(np.array([[1, 0, 0], [0, -0.7, 0.7], [0, -0.7, -0.7]]))
    for i in range(240, 320):
        R = _orthonormal(tilt + rng.normal(0, 0.08, (3, 3)))
        faces = []
        for face in "UF":
            slots = rotated_slots(face, 0)
            p = _CENTERS[slots] @ R.T + [0, 0, 22]
            q = (p[:, :2] / p[:, 2:] * f + [640, 360]).reshape(3, 3, 2)
            px = np.array([bgr[state[s]] for s in slots], float).reshape(3, 3, 3) * rng.uniform(0.75, 1.0)
            faces.append(dict(bgr=px + rng.normal(0, 5, px.shape), detected=np.ones((3, 3), bool),
                              origin=q[0, 0], a=(q[0, 2] - q[0, 0]) / 2, b=(q[2, 0] - q[0, 0]) / 2,
                              certain=True, nj=4))
            truth.append((faces[-1]["bgr"], "".join(state[s] for s in slots)))
        records.append((3 * i, i / 10, faces))
    model = choose_colors(records, (1280, 720))
    read = ["".join(model.classify(px)[0].ravel()) for px, _ in truth]
    assert np.mean([a == b for r, (_, w) in zip(read, truth) for a, b in zip(r, w)]) > 0.98


def test_the_solve_starts_where_the_cube_comes_into_view():
    """Not with the turn that settled the picture on the way in."""
    state = np.zeros(54, int)
    def frames(a, b, evidence):
        return [Hyp(state, np.eye(3), np.zeros(3), evidence=evidence, frame=f) for f in range(a, b)]
    away, there = frames(0, 90, -3.0), frames(90, 400, 30.0)
    first = next(i for i, h in enumerate(from_first_sight(away + there, 30.0)) if h.frame >= 90)
    there[first].quarters = ((2, 1),)
    seen = from_first_sight(away + there, 30.0)
    assert 85 <= seen[0].frame <= 95
    assert seen[0].quarters == () and not turns(seen)
