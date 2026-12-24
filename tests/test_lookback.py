import numpy as np

from rubiks.cube import FACES, SOLVED_COLORS, move_permutation
from rubiks.fit import COLORS
from rubiks.follow import Hyp, _turned, _with_turns
from rubiks.lookback import _NAMES, effect, other_turns

START = np.array([COLORS.index(SOLVED_COLORS[f]) for f in FACES for _ in range(9)])


def _pictures(names, frames=40, every=10):
    """A cube held still: what is seen of it if ``names`` are made, one every
    few frames, with nothing but three faces in view."""
    seen, out = START[move_permutation("R")][move_permutation("U")], []
    for i in range(frames):
        if i and i % every == 0 and i // every <= len(names):
            seen = seen[move_permutation(names[i // every - 1])]
        e = np.full((54, 6), 0.0)
        e[:27] = -1.0
        e[np.arange(27), seen[:27]] = 1.0
        out.append(e)
    return out


def _still(frames=40):
    state = START[move_permutation("R")][move_permutation("U")]
    h, out = None, []
    for i in range(frames):
        h = Hyp(state, np.eye(3), np.zeros(3), frame=i, parent=h)
        out.append(h)
    return out


def test_missed_turns_are_put_in():
    for names in (["F2"], ["R", "F'"], ["M"], ["R", "E2", "F"]):
        best, turns = other_turns(_still(), _pictures(names))[0]
        assert [n for _, n in turns] == names
        assert [i for i, _ in turns] == [10 * k + 10 for k in range(len(names))]


def test_nothing_is_put_in_without_need():
    assert other_turns(_still(), _pictures([]))[0][1] == []


def test_the_new_track_shows_the_same_colors_in_the_same_places():
    """However the centers move, the state stays the one relative to them."""
    for name, _ in _NAMES:
        for second in ("F", "M'", "y"):
            track, pictures = _still(), _pictures([name, second])
            end = _with_turns(track, pictures, [(10, name), (20, second)])
            assert [int(end.state[9 * k + 4]) for k in range(6)] == [int(START[9 * k + 4]) for k in range(6)]
            assert end.evidence == 27.0
            # Turning the state the way it is now held gives what is in the picture.
            from rubiks.cube import NORMALS, POSITIONS
            seen = track[0].state[move_permutation(name)][move_permutation(second)]
            where = {(tuple(p), tuple(n)): i for i, (p, n) in enumerate(zip(POSITIONS, NORMALS))}
            for i in range(54):
                j = where[tuple(np.rint(end.R @ POSITIONS[i]).astype(int)), tuple(np.rint(end.R @ NORMALS[i]).astype(int))]
                assert seen[j] == end.state[i]
            h, quarters = end, []
            while h.frame > 9:
                quarters = list(h.quarters) + quarters
                h = h.parent
            assert (_turned(track[0].state, quarters) == end.state).all()
