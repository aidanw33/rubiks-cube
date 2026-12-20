"""Read visible cube faces from every frame of a video.

Pass 1 detects stickers, fits face grids and samples raw colors.
Pass 2 calibrates the color model on well-detected faces from this video
and classifies every sampled cell.

Readings are image-aligned: cell 0 is the top-left of the face as it
appears on screen. Mapping an image face to a cube face (U, F, ...) is the
tracker's job, not the reader's.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .colors import ColorModel, calibrate, sample_face
from .grid import FaceGrid, fit_faces
from .stickers import detect_junctions, detect_stickers


@dataclass
class FaceReading:
    grid: FaceGrid
    bgr: np.ndarray  # (3, 3, 3) sampled colors
    colors: str = ""  # 9 letters, row-major, image-aligned
    confidence: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))

    @property
    def n_detected(self) -> int:
        return self.grid.n_detected

    def to_json(self) -> dict:
        return {
            "colors": self.colors,
            "confidence": np.round(self.confidence, 3).ravel().tolist(),
            "detected": self.grid.detected.astype(int).ravel().tolist(),
            "center": np.round(self.grid.center, 1).tolist(),
            "a": np.round(self.grid.a, 2).tolist(),
            "b": np.round(self.grid.b, 2).tolist(),
        }


@dataclass
class FrameReading:
    frame: int
    t: float
    faces: list[FaceReading]

    def to_json(self) -> dict:
        return {"frame": self.frame, "t": round(self.t, 3),
                "faces": [f.to_json() for f in self.faces]}


def iter_frames(path: str | Path, step: int = 1, max_width: int | None = None):
    """Yield (index, time_s, BGR frame) for every step-th frame."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            if i % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                if max_width and frame.shape[1] > max_width:
                    s = max_width / frame.shape[1]
                    frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                yield i, i / fps, frame
            i += 1
    finally:
        cap.release()


def read_frame(image: np.ndarray, max_faces: int = 2) -> list[FaceReading]:
    faces = fit_faces(detect_stickers(image), max_faces=max_faces,
                      junctions=detect_junctions(image))
    return [FaceReading(f, sample_face(image, f)) for f in faces]


def classify_readings(readings: list[FrameReading], model: ColorModel) -> None:
    for fr in readings:
        for face in fr.faces:
            letters, conf = model.classify(face.bgr)
            face.colors = "".join(letters.ravel())
            face.confidence = conf


def read_video(
    path: str | Path,
    step: int = 1,
    model: ColorModel | None = None,
    min_detected_for_calibration: int = 6,
    progress: bool = False,
) -> tuple[list[FrameReading], ColorModel]:
    readings: list[FrameReading] = []
    for i, t, frame in iter_frames(path, step):
        readings.append(FrameReading(i, t, read_frame(frame)))
        if progress and i % 100 == 0:
            print(f"frame {i}", flush=True)
    if model is None:
        samples = [f.bgr[f.grid.detected] for fr in readings for f in fr.faces
                   if f.n_detected >= min_detected_for_calibration]
        model = calibrate(np.vstack(samples)) if samples else ColorModel.default()
    classify_readings(readings, model)
    return readings, model


def draw_reading(image: np.ndarray, faces: list[FaceReading]) -> np.ndarray:
    """Annotate a frame with fitted grids and classified colors."""
    from .colors import REFERENCE_BGR

    out = image.copy()
    for k, f in enumerate(faces):
        color = [(0, 255, 255), (255, 255, 0), (255, 0, 255)][k % 3]
        cv2.polylines(out, [f.grid.corners().astype(np.int32)], True, color, 2)
        for idx, (r, c) in enumerate((r, c) for r in range(3) for c in range(3)):
            x, y = f.grid.cell_center(r, c).astype(int)
            letter = f.colors[idx] if f.colors else "?"
            fill = REFERENCE_BGR.get(letter, (128, 128, 128))
            cv2.circle(out, (x, y), 9, fill, -1)
            cv2.circle(out, (x, y), 9, (0, 0, 0) if f.grid.detected[r, c] else (0, 0, 255), 2)
            cv2.putText(out, letter, (x - 5, y + 5), 0, 0.45, (0, 0, 0), 1)
    return out
