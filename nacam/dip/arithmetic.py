"""Arithmetic, set and logical operations on images (Lectures 5 and 6)."""
from __future__ import annotations

from typing import Iterable

import numpy as np

from ._util import as_float


def scale_to_range(img: np.ndarray, k: float = 255.0) -> np.ndarray:
    """Fit any value range into [0, K], as in the notes:

    f_m = f - min(f);  f_s = K * f_m / max(f_m)
    e.g. [-40, 10, 120, 300] -> [0, 37.5, 120, 255].
    """
    f = np.asarray(img, dtype=np.float64)
    fm = f - f.min()
    top = fm.max()
    if top == 0:
        return np.zeros_like(f, dtype=np.float32)
    return (k * fm / top).astype(np.float32)


def average(frames: Iterable[np.ndarray]) -> np.ndarray:
    """g_bar = (1/K) * sum g_i. Noise std falls by 1/sqrt(K) when the noise is
    uncorrelated and zero-mean and the frames are registered (aligned)."""
    acc = None
    n = 0
    for f in frames:
        f = as_float(f).astype(np.float64)
        acc = f.copy() if acc is None else acc + f
        n += 1
    if acc is None:
        raise ValueError("no frames")
    return (acc / n).astype(np.float32)


def abs_difference(f: np.ndarray, g: np.ndarray) -> np.ndarray:
    """|f - g|: change detection by subtraction."""
    return np.abs(as_float(f) - as_float(g))


def flat_field_correct(g: np.ndarray, h: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Shading correction by division: f = g / h, where h is the shading
    pattern estimated by imaging a target of constant intensity."""
    return (as_float(g) / np.maximum(np.asarray(h, dtype=np.float32), eps)).astype(np.float32)


def roi_mask(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Region of interest by multiplication with a 0/1 mask."""
    return as_float(img) * (np.asarray(mask) > 0)


# Set operations for grayscale images (Lecture 5)
def union(a, b):
    return np.maximum(as_float(a), as_float(b))


def intersection(a, b):
    return np.minimum(as_float(a), as_float(b))


def complement(a, levels: int = 256):
    return (levels - 1) - as_float(a)


def set_difference(a, b):
    return np.maximum(as_float(a) - as_float(b), 0)
