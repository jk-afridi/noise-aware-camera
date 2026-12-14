"""Frame sources: a webcam, a phone/IP camera stream, a video file, or the
simulator. Every source returns grayscale float32 frames at the working
resolution (B1: acquisition + resize with our own bilinear interpolation).
"""
from __future__ import annotations

import numpy as np

from .dip.interpolation import resize
from .sim import SimCamera, SimConfig, Walk

WORK_SIZE = (320, 240)


def to_gray(frame: np.ndarray) -> np.ndarray:
    """Luminance from BGR: Y = 0.114 B + 0.587 G + 0.299 R."""
    if frame.ndim == 2:
        return frame.astype(np.float32)
    b, g, r = frame[..., 0], frame[..., 1], frame[..., 2]
    return (0.114 * b + 0.587 * g + 0.299 * r).astype(np.float32)


class Source:
    """Base class. ``read()`` returns a float32 gray frame or None at the end."""
    truth: dict = {}

    def read(self) -> np.ndarray | None:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self):
        pass


class CvSource(Source):
    """OpenCV VideoCapture: camera index, stream URL or video file path.

    OpenCV is used here only for camera / file input.
    """

    def __init__(self, spec, size=WORK_SIZE):
        import cv2
        self.cap = cv2.VideoCapture(spec)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video source {spec!r}")
        self.size = size
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 15.0

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return None
        g = to_gray(frame)
        if (g.shape[1], g.shape[0]) != self.size:
            g = resize(g, self.size[0], self.size[1], "bilinear")
        return g

    def close(self):
        self.cap.release()


class SimSource(Source):
    """Simulator wrapped as a Source."""

    def __init__(self, cam: SimCamera):
        self.cam = cam
        self.fps = 15.0

    def read(self):
        f = self.cam.read().astype(np.float32)
        self.truth = self.cam.truth
        return f


def parse_sim(spec: str) -> SimCamera:
    """'sim' or 'sim:light=0.1,seed=3,walks=1' -> SimCamera.

    walks=N adds N people crossing the room, one every 150 frames, starting
    after frame 220 so that calibration (about 105 frames) sees an empty room.
    """
    opts = {}
    if ":" in spec:
        for part in spec.split(":", 1)[1].split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                opts[k.strip()] = v.strip()
    light = float(opts.get("light", 0.15))
    seed = int(opts.get("seed", 0))
    n = int(opts.get("walks", 1000))
    walks = [Walk(220 + 150 * i, 220 + 150 * i + 70, 0.05 if i % 2 == 0 else 0.95,
                  0.95 if i % 2 == 0 else 0.05) for i in range(n)]
    return SimCamera(SimConfig(light=light, seed=seed, walks=walks))


def open_source(spec: str | int) -> Source:
    """'0' -> webcam 0, 'http://...' -> IP camera, 'file.mp4', or 'sim[:opts]'."""
    if isinstance(spec, str) and spec.startswith("sim"):
        return SimSource(parse_sim(spec))
    if isinstance(spec, str) and spec.isdigit():
        spec = int(spec)
    return CvSource(spec)


def grab(source: Source, n: int) -> np.ndarray:
    """Capture a stack of n frames as an (n, H, W) float32 array."""
    frames = []
    for _ in range(n):
        f = source.read()
        if f is None:
            break
        frames.append(f)
    if not frames:
        raise RuntimeError("source returned no frames")
    return np.stack(frames)
