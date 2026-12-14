"""Small helpers shared by the from-scratch DIP algorithms.

Convention used everywhere in ``nacam.dip``: a grayscale image is a 2-D
NumPy array of float32 values on the 0..255 intensity scale.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def as_float(img: np.ndarray) -> np.ndarray:
    """Return a float32 copy-free view of ``img`` when possible."""
    img = np.asarray(img)
    if img.ndim != 2:
        raise ValueError(f"expected a 2-D grayscale image, got shape {img.shape}")
    return img.astype(np.float32, copy=False)


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Clip to 0..255 and round, for display or saving."""
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def pad(img: np.ndarray, r: int, mode: str = "reflect") -> np.ndarray:
    """Pad by ``r`` pixels on every side.

    mode: ``"reflect"`` (mirror, no edge repeat), ``"edge"`` (replicate) or
    ``"zero"`` (constant 0, as in the zero-padding of Lecture 8).
    """
    if r == 0:
        return img
    if mode == "zero":
        return np.pad(img, r, mode="constant", constant_values=0)
    return np.pad(img, r, mode=mode)


def windows(img: np.ndarray, k: int, mode: str = "reflect") -> np.ndarray:
    """All k x k neighbourhoods S_xy as an (H, W, k*k) read-only view.

    This is the "neighbourhood of (x, y)" used by every spatial filter: entry
    [y, x] holds the k*k pixel values centred on (x, y).
    """
    if k % 2 == 0 or k < 1:
        raise ValueError("window size must be an odd positive integer")
    r = k // 2
    v = sliding_window_view(pad(as_float(img), r, mode), (k, k))
    return v.reshape(v.shape[0], v.shape[1], k * k)


def integral(img: np.ndarray) -> np.ndarray:
    """Summed-area table with a leading row and column of zeros (float64)."""
    s = np.zeros((img.shape[0] + 1, img.shape[1] + 1), dtype=np.float64)
    np.cumsum(np.cumsum(img, axis=0, dtype=np.float64), axis=1, out=s[1:, 1:])
    return s


def box_sum(img: np.ndarray, k: int, mode: str = "reflect") -> np.ndarray:
    """Sum over every k x k window, O(1) per pixel via an integral image."""
    r = k // 2
    s = integral(pad(np.asarray(img, dtype=np.float64), r, mode))
    h, w = img.shape
    return s[k:k + h, k:k + w] - s[0:h, k:k + w] - s[k:k + h, 0:w] + s[0:h, 0:w]
