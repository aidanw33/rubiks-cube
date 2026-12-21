"""Vision pass over a whole video: per-frame face records and a color model.

Each frame record is a list of dicts, one per fitted face grid, holding the
sampled colors and the grid geometry (see :func:`read_frame_record`). The
pass runs in parallel over chunks of the video and can be cached to disk,
because it is the slowest step after the search.
"""

from __future__ import annotations

import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .vision.colors import ColorModel, calibrate, sample_face
from .vision.grid import fit_faces
from .vision.stickers import detect_junctions, detect_stickers

FrameRecord = tuple[int, float, list[dict]]


def video_info(path: str | Path) -> tuple[int, float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return n, fps


def read_frame_record(image: np.ndarray) -> list[dict]:
    faces = fit_faces(detect_stickers(image), max_faces=3, junctions=detect_junctions(image))
    return [dict(bgr=sample_face(image, g), detected=g.detected.copy(), origin=g.origin.copy(),
                 a=g.a.copy(), b=g.b.copy(), certain=g.window_certain, nj=g.n_junctions)
            for g in faces]


def _read_chunk(args) -> list[FrameRecord]:
    path, frames, fps = args
    cv2.setNumThreads(1)  # the pool already uses every core
    cap = cv2.VideoCapture(str(path))
    at = frames[0]
    cap.set(cv2.CAP_PROP_POS_FRAMES, at)
    out = []
    for i in frames:
        while at < i and cap.grab():
            at += 1
        ok, frame = cap.read()
        if not ok:
            break
        at += 1
        out.append((i, i / fps, read_frame_record(frame)))
    cap.release()
    return out


def read_frames(path: str | Path, frames=None, workers: int = 4, chunk: int = 40,
                progress=None) -> tuple[list[FrameRecord], float]:
    """Read frames of a video (all of them by default) in parallel.
    Returns (records, fps)."""
    n, fps = video_info(path)
    frames = list(range(n)) if frames is None else list(frames)
    jobs = [(str(path), frames[a: a + chunk], fps) for a in range(0, len(frames), chunk)]
    records: list[FrameRecord] = []
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    results = pool.map(_read_chunk, jobs) if pool else map(_read_chunk, jobs)
    try:
        for k, part in enumerate(results):
            records += part
            if progress and (k % 5 == 4 or k == len(jobs) - 1):
                progress(f"read frames {min((k + 1) * chunk, len(frames))}/{len(frames)}")
    finally:
        if pool:
            pool.shutdown()
    records.sort(key=lambda r: r[0])
    return records, fps


def calibrate_colors(records: list[FrameRecord], min_detected: int = 6) -> ColorModel:
    """Color model fitted on well-detected faces of this video."""
    samples = [f["bgr"][f["detected"]] for _, _, rec in records for f in rec
               if f["detected"].sum() >= min_detected]
    return calibrate(np.vstack(samples)) if samples else ColorModel.default()


def cached_frames(path: str | Path, cache: Path, frames=None, workers: int = 4, progress=None):
    """read_frames, reusing ``cache`` when it was made from the same video."""
    p = Path(path)
    key = (p.name, p.stat().st_size, int(p.stat().st_mtime),
           None if frames is None else (len(frames), sum(frames)))
    if cache.exists():
        with open(cache, "rb") as fh:
            data = pickle.load(fh)
        if data.get("key") == key:
            if progress:
                progress("reusing cached frame readings")
            return data["records"], data["fps"]
    records, fps = read_frames(path, frames, workers=workers, progress=progress)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as fh:
        pickle.dump({"key": key, "records": records, "fps": fps}, fh)
    return records, fps
