# rubiks-cube

Track the movements of a Rubik's cube as it is solved: turn a video of a
solve into a **solve file** (starting state + timed move list) for later
algorithm analysis. Everything runs locally with OpenCV and NumPy.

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

- **Show all six faces before the first turn** (inspection). The scramble
  is read from those views; without them the command stops with an error.
- **End on the solved cube**, held still for a second or two. That gives a
  known state to track backward from.
- Good light, the cube filling a good part of the frame, and as little
  table or background with cube-like colors as possible.

Run time on a laptop is roughly a few minutes to read the frames and
10–30 minutes to track, depending on the solve's length. The first run
also builds about 70 MB of tables for the two-phase solver (kept in
`~/.cache/rubiks`), which takes a while once. Running the same video again
reuses the cached frame readings.

How it works: the vision pass reads faces in every frame; steady runs of
readings become segments. A beam search follows the turns forward from the
scramble. If the video ends solved, the tool also finds the moment the
first two layers are done (scoring all 62,208 last-layer cases against the
readings), tracks the last layer from there with known algorithms (beginner
corner swaps and twists, or CFOP OLL/PLL), and tracks the first two layers
backward from that moment. Where the two tracks meet, the solve is fully
tracked. Where neither could follow the cube, a short computed path joins
them; those moves have confidence 0 and their phase is named
"not tracked (bridge)", so the replay shows exactly which part is real.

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
| `rubiks/__main__.py` | `python -m rubiks VIDEO`: the whole pipeline, video to solve file and replay |
| `rubiks/reconstruct.py` | Orchestration: scramble, tracks, joining, solve-file assembly |
| `rubiks/frames.py` | Parallel, cached vision pass over every frame |
| `rubiks/track.py` | Beam search over turns between segments of steady readings |
| `rubiks/lastlayer.py` | Finds when the first two layers are done and the last-layer case |
| `rubiks/vocab.py` | Tracking with a fixed vocabulary of algorithms |
| `rubiks/bridge.py` | Two-phase solver path between two states (for untracked gaps) |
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
