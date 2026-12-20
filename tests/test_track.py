import random

from rubiks.cube import Cube
from rubiks.observe import FaceObs, Segment
from rubiks.track import FACES, _shifted_slots, beam_search, rotated_slots

SCHEME = {"U": "W", "D": "Y", "F": "G", "B": "B", "R": "R", "L": "O"}


def _segments(start: str, moves: list[str], faces: list[str], corrupt: set[int] = frozenset()):
    """One segment after each move, showing one face turned a random way."""
    rnd = random.Random(1)
    cube = Cube(start)
    segs = [Segment(0, 0, 0.0, 0.1, {"W": FaceObs(cube.state[0:9], [True] * 9, 5)})]
    t = 0.1
    for i, (m, face) in enumerate(zip(moves, faces)):
        cube = cube.apply(m)
        t += 0.6
        r = rnd.randrange(4)
        colors = "".join(cube.state[s] for s in rotated_slots(face, r))
        if i in corrupt:
            # A reading shifted one column onto the neighbouring face.
            colors = "".join("R" if j % 3 == 0 else c for j, c in enumerate(colors))
        center = SCHEME[face]
        segs.append(Segment(0, 0, t, t + 0.2, {center: FaceObs(colors, [True] * 9, 5)}))
    return segs


def _scramble() -> str:
    rnd = random.Random(7)
    return Cube().apply(" ".join(rnd.choice("URFDLB") + rnd.choice(["", "'", "2"]) for _ in range(20))).state


def test_forward_search_follows_turns():
    start = _scramble()
    moves = ["R", "U", "R'", "U'", "F2", "L", "D'", "B"]
    faces = ["F", "R", "U", "F", "R", "F", "L", "U"]
    segs = _segments(start, moves, faces)
    best = beam_search(segs, start, forward=True, beam=20)[-1][0]
    assert best.moves == moves
    assert not best.skipped


def test_misread_is_skipped_not_explained_by_turns():
    start = _scramble()
    moves = ["R", "U", "R'", "U'", "F2", "L", "D'", "B", "U", "R2"]
    faces = ["F", "R", "U", "F", "R", "F", "L", "U", "F", "F"]
    segs = _segments(start, moves, faces, corrupt={3})
    best = beam_search(segs, start, forward=True, beam=20, slack=10)[-1][0]
    assert best.moves == moves
    # Segment 0 is the start, so move i is followed by segment i + 1.
    assert 4 in best.skipped or best.misreads >= 2


def test_reading_one_row_off_the_face_is_understood():
    start = _scramble()
    moves = ["R", "U", "R'", "U'", "F2", "L", "D'", "B"]
    faces = ["F", "R", "U", "F", "R", "F", "L", "U"]
    segs = _segments(start, moves, faces)
    # The grid slid down a row off F: the face's middle and bottom rows, then
    # D's row along the shared edge; its middle cell is F's bottom edge.
    state = Cube(start).apply(" ".join(moves[:4])).state
    shifted = "".join(state[q] for q in _shifted_slots("F", 0, -1, 0, tuple(range(9))))
    assert shifted[:6] == state[21:27]
    segs[4].faces = {shifted[4]: FaceObs(shifted, [True] * 9, 5)}
    best = beam_search(segs, start, forward=True, beam=20, slack=10)[-1][0]
    assert best.moves == moves
    assert not best.skipped


def test_faces_constant_matches_cube():
    assert "".join(FACES) == "URFDLB"
