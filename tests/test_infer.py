from rubiks.cube import Cube
from rubiks.infer import FACE_TURNS, face_observation, search


def _obs(cube: Cube, faces: str) -> dict[int, str]:
    obs = {}
    for f in faces:
        obs.update(face_observation(f, cube.face(f)))
    return obs


def test_finds_single_turn_from_two_faces():
    start = Cube().apply("R U F' L2")
    after = start.copy().apply("R'")
    res = search(start, _obs(after, "FU"), max_depth=2)
    assert res[0] == ["R'"]


def test_finds_two_turns():
    start = Cube().apply("D2 B L' U")
    after = start.copy().apply("F U'")
    res = search(start, _obs(after, "FUR"), max_depth=2, moves=FACE_TURNS)
    assert ["F", "U'"] in res


def test_rotation_explains_regrip():
    start = Cube().apply("R U R' F2")
    after = start.copy().apply("y")
    res = search(start, _obs(after, "FR"), max_depth=1)
    assert res[0] == ["y"]


def test_turn_invisible_to_observation_is_not_found():
    start = Cube().apply("R U F")
    after = start.copy().apply("D")
    # Only the front middle row is visible, which D does not touch, so the
    # shortest explanation is "nothing happened". Hidden turns need more
    # readings (or motion cues) to be recovered.
    obs = {k: v for k, v in face_observation("F", after.face("F")).items() if 21 <= k <= 23}
    assert search(start, obs, max_depth=1) == [[]]


def test_masked_cells_are_ignored():
    start = Cube().apply("L F2 D")
    after = start.copy().apply("B'")
    mask = [True] * 9
    mask[4] = False
    res = search(start, face_observation("U", after.face("U"), mask) |
                 face_observation("R", after.face("R")), max_depth=1)
    assert ["B'"] in res
