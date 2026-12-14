"""Histogram processing (Lecture 8).

h(r_k) = n_k,  p(r_k) = n_k / MN
Equalization: s_k = T(r_k) = (L - 1) * sum_{j<=k} p(r_j)
Matching:     map r -> z such that G(z) is closest to T(r).
"""
from __future__ import annotations

import numpy as np

from ._util import as_float

L = 256


def histogram(img: np.ndarray, levels: int = L) -> np.ndarray:
    """Unnormalised histogram h(r_k) = n_k for k = 0..levels-1."""
    q = np.clip(np.rint(as_float(img)), 0, levels - 1).astype(np.intp)
    return np.bincount(q.ravel(), minlength=levels).astype(np.float64)


def normalized(hist: np.ndarray) -> np.ndarray:
    """p(r_k) = n_k / MN; sums to 1."""
    hist = np.asarray(hist, dtype=np.float64)
    return hist / hist.sum()


def equalization_lut(hist: np.ndarray, levels: int = L, rounding: bool = True) -> np.ndarray:
    """Transformation T(r_k) = (L - 1) * cumulative sum of p(r_j)."""
    s = (levels - 1) * np.cumsum(normalized(hist))
    return np.rint(s) if rounding else s


def equalize(img: np.ndarray) -> np.ndarray:
    """Histogram-equalise an 8-bit-range image."""
    img = as_float(img)
    lut = equalization_lut(histogram(img)).astype(np.float32)
    return lut[np.clip(np.rint(img), 0, 255).astype(np.intp)]


def matching_lut(src_hist: np.ndarray, target_hist: np.ndarray) -> np.ndarray:
    """Histogram matching (specification).

    1. s = T(r) from the input histogram,
    2. G(z) from the specified histogram,
    3. each r maps to the z whose G(z) is closest to T(r).
    """
    t = equalization_lut(src_hist, rounding=False)
    g = equalization_lut(target_hist, rounding=False)
    idx = np.searchsorted(g, t, side="left").clip(0, len(g) - 1)
    prev = (idx - 1).clip(0, len(g) - 1)
    pick_prev = np.abs(g[prev] - t) < np.abs(g[idx] - t)
    return np.where(pick_prev, prev, idx).astype(np.float64)


def match(img: np.ndarray, target_hist: np.ndarray) -> np.ndarray:
    img = as_float(img)
    lut = matching_lut(histogram(img), target_hist).astype(np.float32)
    return lut[np.clip(np.rint(img), 0, 255).astype(np.intp)]


def stats(img: np.ndarray) -> dict:
    """Mean, variance and standard deviation of the intensities."""
    v = as_float(img).astype(np.float64)
    return {"mean": float(v.mean()), "var": float(v.var()), "std": float(v.std()),
            "min": float(v.min()), "max": float(v.max())}
