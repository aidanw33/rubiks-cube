# rubiks-cube

Track the movements of a Rubik's cube as it is solved: turn a video of a
solve into a **solve file** (starting state + timed move list) for later
algorithm analysis. Everything runs locally with OpenCV, NumPy and Numba.

## Quick start: video to replay

```bash
git clone https://github.com/aidanw33/rubiks-cube && cd rubiks-cube
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m rubiks ~/Documents/Untitled.mov
```

That one command reads the video, reconstructs the scramble and every
turn, writes `out/Untitled/solve.json` and `out/Untitled/replay.html`, and
opens the replay in your browser. Nothing is done by hand and nothing
leaves your machine. Options: `--out DIR`, `--workers N` (frame-reading
processes), `--beam N` (lower is faster, higher follows the cube better),
`--no-open`.

What the video needs:

- **All six faces shown before the first turn** (inspection), **or the
  solved cube held still for a second at the end**. Both is best: if the
  tracker loses the cube on the way from the scramble, it also follows it back
  from the solved cube and joins the two where they agree. If the inspection
  can't be read, the scramble is worked out from the solved cube alone.
- No trimming needed. It finds the inspection itself, so the video may show the
  cube being scrambled first, and it stops once the cube is solved.
- Any ordinary phone setting: 30 or 60 fps, 720p to 4K, either way up.
- Good light, and the cube filling a good part of the frame.
- The camera facing you. If it looks over your shoulder instead, add
  `--camera-behind` so the moves are named from your side of the cube.

Run time on a laptop is roughly 1 minute of reading plus 6–9 minutes of
tracking per minute of video. Running the same video again
reuses the cached frame readings.

How it works: a sparse vision pass reads the scramble, the cube's size and
its colors from clear frames. Then the tracker follows the cube through every
frame in 3D. It keeps a set of explanations, each one a cube state, where the
cube is and how it is held, and which layer is turning and how far. For the
next frame it draws where every sticker would be under each explanation and
scores that against the pixels (`rubiks/fit.py`, `rubiks/follow.py`). A state
can only change by a legal layer turn, so every move follows from the one
before it. Turning the whole cube is seen directly as a change in how it is
held, and is written as an x, y or z move (`rubiks/handheld.py`). Middle
layers (M, E, S) are followed the same way.

Twice a second the tracker also looks back over the last five seconds and asks
whether turns it missed, under a hand for instance, explain the pictures
better than what it has. If so, it carries on from there
(`rubiks/lookback.py`).

Stretches where the picture backs the track only weakly are followed a second
time with the colors learned from the whole video, and corrected if that fits
clearly better (`rubiks/refine.py`).

Nothing is computed to fill a gap. If the cube is lost, the solve file stops
there and says so in its notes. `rubiks/continuity.py` then checks the result:
the moves replay exactly from start to end, no two moves overlap, and none is
faster than a hand could make it.

## Layout

| Path | What |
| --- | --- |
| `rubiks/cube.py` | Cube simulator: face, slice, wide moves and x/y/z rotations |
| `rubiks/solvefile.py` | Solve-file format (JSON), load/save/check, start-from-end |
| `rubiks/infer.py` | Simulator search for the moves that explain an observation |
| `rubiks/vision/` | Sticker detection, grid fitting, color calibration, video reader |
| `rubiks/__main__.py` | `python -m rubiks VIDEO`: the whole pipeline, video to solve file and replay |
| `rubiks/reconstruct.py` | Orchestration: scramble, tracking, solve-file assembly |
| `rubiks/video.py` | Reads any video as 30 fps at a working size |
| `rubiks/bounds.py` | Finds the inspection and the solved cube in the video |
| `rubiks/frames.py` | Parallel, cached vision pass |
| `rubiks/track.py` | Steady runs of face readings, used to read the scramble |
| `rubiks/camera.py` | Camera focal length, cube size and first pose from clear faces |
| `rubiks/fit.py` | Scores a 3D cube against a frame's pixels and refines its pose |
| `rubiks/follow.py` | Follows the cube through every frame: pose, turning layer and state |
| `rubiks/lookback.py` | Finds missed turns once later frames show their result |
| `rubiks/find.py` | Finds a known cube in a frame without any face reading |
| `rubiks/refine.py` | Follows the hard stretches a second time with everything learned from the video |
| `rubiks/handheld.py` | Turns the track into moves as held, with x/y/z rotations |
| `rubiks/continuity.py` | Checks that the moves are continuous and physically possible |
| `scripts/read_video.py` | Run the reader on a video and write debug output |
| `viewer/` | 3D replay viewer for solve files (open `viewer/index.html`) |
| `scripts/build_viewer.py` | Bundle the viewer and one solve file into a single shareable HTML |
| `examples/` | Example solve file |

## Usage

```bash
pip install -r requirements.txt
python -m pytest
python scripts/read_video.py "~/Documents/solving white cross.mov" --out out/cross --step 2
```

`out/cross/` then holds `readings.json`, `colors.json`, `timeline.txt`
(stable front-face readings) and `contact.jpg` (annotated frames). Add
`--video` for a fully annotated `annotated.mp4`. Videos are git-ignored.

## Cube conventions

State is a 54-character string of color letters (`W Y G B R O`) in URFDLB
face order, each face read row by row as you look at it (U with the back
edge on top, D with the front edge on top). It records what is physically
on the cube in its current holding orientation, so rotations change it.

```python
from rubiks.cube import Cube
c = Cube().apply("R U R' U' x y2")
print(c.net())
```

## Solve file

```json
{
  "format": "rubiks-solve",
  "version": 1,
  "source": {"video": "solve.mov", "fps": 30},
  "start_state": "WWWWWWWWW...",
  "end_state": "...",
  "moves": [{"move": "R", "t": 1.23, "frame": 37, "duration": 0.2, "confidence": 0.9, "source": "vision"}],
  "phases": [{"name": "cross", "start_move": 0, "end_move": 7}],
  "notes": ""
}
```

See `rubiks/solvefile.py` for field details. A phase's `end_move` is
inclusive.

## Replay viewer

Open `viewer/index.html` in a browser (double-click works, no server or
internet needed). It starts on the example solve; use **Open solve file** or
drag a `.json` solve file onto the page to load your own.

* The 3D cube turns each layer as the move plays, whole-cube rotations
  included. Drag to look around, scroll to zoom, double-click to reset.
* Play/pause, step forward and back, scrub, or click any move in the list
  to jump there. Keys: Space, Left/Right arrows, Home/End.
* **Recorded timing** replays with each move's own time and duration, so
  pauses and fast bursts look like the real solve.
* The view button switches between the solver's side and the side the camera
  filmed, to compare the replay with the video.
* The side panel groups moves by phase, underlines moves with confidence
  below 50%, and shows all six faces as an unfolded net.
* It warns if replaying the moves from `start_state` does not give
  `end_state`, and fills in `start_state` from `end_state` when only that is
  known.

To get one file you can share or keep next to a video:

```bash
python scripts/build_viewer.py out/solve.json -o out/replay.html
```

`viewer/cube-core.js` mirrors `rubiks/cube.py`; `tests/test_viewer_core.py`
checks they agree (needs Node). After editing the example, regenerate the
viewer's built-in copy with
`python scripts/build_viewer.py examples/example_solve.json --sample`.
