#!/usr/bin/env python3
"""Read cube faces from a solve video and write debug output.

    python scripts/read_video.py "solve.mov" --out out/solve

Writes to the output folder:
  readings.json   per-frame face readings (image-aligned 3x3 colors)
  colors.json     the color model calibrated on this video
  timeline.txt    runs of frames with the same front-face reading
  contact.jpg     a grid of annotated frames
  annotated.mp4   (with --video) every processed frame annotated
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rubiks.vision.reader import draw_reading, iter_frames, read_video  # noqa: E402


def stable_runs(readings, min_len: int = 3, min_conf: float = 0.25):
    """Group consecutive frames whose main face reads the same 9 colors."""
    runs = []
    cur = None
    for fr in readings:
        face = fr.faces[0] if fr.faces else None
        ok = face is not None and face.n_detected >= 5 and face.confidence.min() >= min_conf
        key = face.colors if ok else None
        if cur and key == cur["colors"]:
            cur["end"] = fr.frame
            cur["n"] += 1
        else:
            if cur and cur["colors"] and cur["n"] >= min_len:
                runs.append(cur)
            cur = {"colors": key, "start": fr.frame, "end": fr.frame, "n": 1,
                   "t": fr.t}
    if cur and cur["colors"] and cur["n"] >= min_len:
        runs.append(cur)
    return runs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", default="out")
    ap.add_argument("--step", type=int, default=1, help="process every Nth frame")
    ap.add_argument("--video", action="store_true", help="also write annotated.mp4")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    readings, model = read_video(args.video, step=args.step, progress=True)
    model.save(out / "colors.json")
    (out / "readings.json").write_text(json.dumps([r.to_json() for r in readings]))

    runs = stable_runs(readings)
    with open(out / "timeline.txt", "w") as f:
        for r in runs:
            c = r["colors"]
            f.write(f"{r['t']:6.2f}s  frames {r['start']:4d}-{r['end']:4d}  "
                    f"{c[0:3]}/{c[3:6]}/{c[6:9]}\n")

    seen = sum(1 for r in readings if r.faces)
    print(f"{len(readings)} frames, {seen} with a face, {len(runs)} stable runs")
    print(f"colors: {dict(zip(model.names, np.round(model.centers_lab).astype(int).tolist()))}")

    by_frame = {r.frame: r for r in readings}
    want = set(np.linspace(0, readings[-1].frame, 24).astype(int))
    tiles = []
    writer = None
    for i, t, frame in iter_frames(args.video, args.step):
        r = by_frame.get(i)
        ann = draw_reading(frame, r.faces if r else [])
        cv2.putText(ann, f"{t:5.2f}s #{i}", (20, 40), 0, 1.0, (0, 0, 255), 2)
        if args.video:
            if writer is None:
                h, w = ann.shape[:2]
                writer = cv2.VideoWriter(str(out / "annotated.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), 30 / args.step, (w, h))
            writer.write(ann)
        if min(abs(i - k) for k in want) < args.step / 2 + 0.5:
            want.discard(min(want, key=lambda k: abs(i - k)))
            h, w = ann.shape[:2]
            tiles.append(cv2.resize(ann[h // 4: 3 * h // 4 + h // 8, w // 4: 3 * w // 4], None,
                                    fx=0.5, fy=0.5))
    if writer:
        writer.release()
    if tiles:
        while len(tiles) % 6:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[k:k + 6]) for k in range(0, len(tiles), 6)]
        cv2.imwrite(str(out / "contact.jpg"), np.vstack(rows))


if __name__ == "__main__":
    main()
