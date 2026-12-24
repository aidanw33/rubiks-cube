"""Reading video the same way whatever phone or setting it was filmed with.

The rest of the pipeline sees every video as about 30 frames per second and at
most 1280 pixels on the long side. Faster video is thinned out and larger
video is scaled down. Frame numbers are those of the thinned-out video;
``source_frame`` gives the number in the file.
"""

from __future__ import annotations

from pathlib import Path

import cv2

LONG_SIDE = 1280
FPS = 30.0


class Video:
    def __init__(self, path: str | Path):
        self.path = str(path)
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video: {path}")
        self.source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.source_fps = cap.get(cv2.CAP_PROP_FPS) or FPS
        ok, image = cap.read()  # the header can be wrong about phone videos held upright
        cap.release()
        if not ok:
            raise FileNotFoundError(f"cannot read video: {path}")
        self.stride = max(1, round(self.source_fps / FPS))
        self.fps = self.source_fps / self.stride
        self.n = (self.source_frames + self.stride - 1) // self.stride
        h, w = image.shape[:2]
        self.scale = min(1.0, LONG_SIDE / max(h, w))
        self.size = (round(w * self.scale), round(h * self.scale))

    def source_frame(self, frame: float) -> int:
        return int(round(frame * self.stride))

    def read(self, frames):
        """Yield (frame number, image) for increasing frame numbers. Ends
        early if the file does."""
        cap = cv2.VideoCapture(self.path)
        at = 0
        try:
            for i in frames:
                want = i * self.stride
                if want < at or want - at > 60:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, want)
                    at = want
                while at < want:
                    if not cap.grab():
                        return
                    at += 1
                ok, image = cap.read()
                if not ok:
                    return
                at += 1
                if self.scale < 1:
                    image = cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)
                yield i, image
        finally:
            cap.release()

    def read_back(self, first: int, last: int = 0, prepare=lambda image: image, chunk: int = 90):
        """Yield (frame number, prepared image) from ``first`` down to ``last``."""
        while first >= last:
            start = max(last, first - chunk + 1)
            part = [(i, prepare(image)) for i, image in self.read(range(start, first + 1))]
            yield from reversed(part)
            first = start - 1
