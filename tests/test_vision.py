import cv2
import numpy as np
import pytest

from rubiks.vision.colors import REFERENCE_BGR, ColorModel, calibrate
from rubiks.vision.reader import read_frame


def _render_face(colors: str, angle: float = 0.0, cell: int = 48, gap: int = 5) -> np.ndarray:
    """Draw a 3x3 face of rounded squares on a dark cube body over a wood-ish background."""
    img = np.full((720, 1280, 3), (60, 110, 170), np.uint8)
    face = np.full((3 * cell + gap, 3 * cell + gap, 3), 25, np.uint8)
    for k, c in enumerate(colors):
        r, col = divmod(k, 3)
        x0, y0 = gap + col * cell, gap + r * cell
        cv2.rectangle(face, (x0, y0), (x0 + cell - gap - 1, y0 + cell - gap - 1),
                      REFERENCE_BGR[c], -1, lineType=cv2.LINE_AA)
    h, w = face.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rot = cv2.warpAffine(face, M, (w, h), borderValue=(0, 0, 0))
    mask = cv2.warpAffine(np.full((h, w), 255, np.uint8), M, (w, h))
    y, x = 300, 560
    roi = img[y:y + h, x:x + w]
    roi[mask > 0] = rot[mask > 0]
    return img


@pytest.mark.parametrize("angle", [0, 12, -20])
def test_reads_a_face(angle):
    colors = "ORRBWBOGY"
    img = _render_face(colors, angle)
    faces = read_frame(img)
    assert faces, "no face found"
    f = faces[0]
    assert f.n_detected >= 8
    letters, conf = ColorModel.default().classify(f.bgr)
    assert "".join(letters.ravel()) == colors


def test_calibrate_names_shifted_colors():
    rng = np.random.default_rng(0)
    # Simulate a warm white balance: every color shifted towards red/yellow.
    samples, truth = [], []
    for name, bgr in REFERENCE_BGR.items():
        base = np.array(bgr, float) * [0.8, 1.0, 1.1]
        pts = np.clip(base + rng.normal(0, 8, (50, 3)), 0, 255)
        samples.append(pts)
        truth += [name] * 50
    model = calibrate(np.vstack(samples))
    letters, _ = model.classify(np.vstack(samples))
    assert (letters == np.array(truth)).mean() > 0.97
