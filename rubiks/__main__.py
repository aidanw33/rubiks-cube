"""Reconstruct a solve from a video and open the 3D replay.

    python -m rubiks path/to/solve.mov
    python -m rubiks path/to/solve.mov --out out/mysolve --no-open

Writes, in the output folder (default: out/<video name>):
  solve.json    starting state + timed move list
  replay.html   the 3D replay viewer with the solve built in (opens offline)
  frames.pkl    cached frame readings, reused when you run the same video again
"""

from __future__ import annotations

import argparse
import os
import sys
import webbrowser
from pathlib import Path

from .reconstruct import log, reconstruct
from .replay import build_html


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rubiks", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, help="output folder (default: out/<video name>)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help="processes for reading frames (default: CPU count - 1)")
    ap.add_argument("--beam", type=int, default=90,
                    help="explanations the tracker keeps in play; lower is faster, higher follows the cube better")
    ap.add_argument("--camera-behind", action="store_true",
                    help="the camera looks over the solver's shoulder instead of facing them")
    ap.add_argument("--no-open", action="store_true", help="don't open the replay in a browser")
    args = ap.parse_args(argv)

    if not args.video.exists():
        print(f"no such video: {args.video}", file=sys.stderr)
        return 2
    out = args.out or Path("out") / args.video.stem
    try:
        sf = reconstruct(args.video, out, workers=args.workers, beam=args.beam,
                         solver_faces_camera=not args.camera_behind)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    solve_path = out / "solve.json"
    sf.save(solve_path)
    html_path = out / "replay.html"
    html_path.write_text(build_html(sf.to_json(), solve_path.name))
    log(f"wrote {solve_path} and {html_path}")
    if not args.no_open:
        webbrowser.open(html_path.resolve().as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
