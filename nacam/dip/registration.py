"""Image registration by translation search (Lecture 5).

Registration aligns two images of the same scene so that corresponding
pixels show the same physical point. For a camera on a stand, small bumps
mostly shift the image, so we estimate a translation (dx, dy) and undo it
with the affine warp.

Method: coarse-to-fine exhaustive search minimising the mean absolute
difference (sum of absolute differences per pixel) over the overlap.
"""
from __future__ import annotations

import numpy as np

from ._util import as_float


def _downsample(img: np.ndarray, f: int) -> np.ndarray:
    h, w = (img.shape[0] // f) * f, (img.shape[1] // f) * f
    return img[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3))


def _search(ref, img, cx, cy, radius, margin):
    h, w = ref.shape
    r = ref[margin:h - margin, margin:w - margin]
    best = (np.inf, cx, cy)
    for dy in range(cy - radius, cy + radius + 1):
        for dx in range(cx - radius, cx + radius + 1):
            if abs(dx) > margin or abs(dy) > margin:
                continue
            c = img[margin + dy:h - margin + dy, margin + dx:w - margin + dx]
            cost = float(np.mean(np.abs(r - c)))
            if cost < best[0]:
                best = (cost, dx, dy)
    return best


def estimate_shift(ref: np.ndarray, img: np.ndarray, max_shift: int = 8,
                   factor: int = 4) -> tuple[int, int, float]:
    """Find (dx, dy) such that img(x + dx, y + dy) ~= ref(x, y).

    Returns (dx, dy, cost). To align ``img`` to ``ref``, translate it by
    (-dx, -dy).
    """
    ref = as_float(ref)
    img = as_float(img)
    small_r, small_i = _downsample(ref, factor), _downsample(img, factor)
    cm = max(1, -(-max_shift // factor))
    _, cdx, cdy = _search(small_r, small_i, 0, 0, cm, cm + 1)
    cost, dx, dy = _search(ref, img, cdx * factor, cdy * factor, factor, max_shift + factor)
    return dx, dy, cost
