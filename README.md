# rubiks-cube

Track the movements of a Rubik's cube as it is solved: turn a video of a
solve into a **solve file** (starting state + timed move list) for later
algorithm analysis. Everything runs locally with OpenCV and NumPy.

## Pipeline

1. **Detect stickers** in each frame (`rubiks/vision/stickers.py`).
2. **Fit 3x3 face grids** to the stickers, filling in hidden cells
   (`rubiks/vision/grid.py`).
3. **Classify colors** with a model calibrated per video
   (`rubiks/vision/colors.py`).
4. **Infer moves** between clear readings by searching with the cube
   simulator, including x/y/z regrips (`rubiks/infer.py`).
5. *(next)* Track which image face is which cube face over time, and add
   motion cues for fast turns.

The starting state is reconstructed by playing the inverse moves back from
the end state, with visible stickers used as checks.

## Layout

| Path | What |
| --- | --- |
| `rubiks/cube.py` | Cube simulator: face, slice, wide moves and x/y/z rotations |
| `rubiks/solvefile.py` | Solve-file format (JSON), load/save/check, start-from-end |
| `rubiks/infer.py` | Simulator search for the moves that explain an observation |
| `rubiks/vision/` | Sticker detection, grid fitting, color calibration, video reader |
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
  "moves": [{"move": "R", "t": 1.23, "frame": 37, "confidence": 0.9, "source": "vision"}],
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
* **Recorded timing** replays with the gaps from each move's `t`, so pauses
  and fast bursts look like the real solve.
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
