"""Per-frame correction stages shared by calibration and detection."""
from __future__ import annotations

import numpy as np

from ..dip import filters
from ..dip.arithmetic import flat_field_correct


def repair_defects(frame: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """B2: replace each listed hot/dead pixel by the median of its 8 neighbours."""
    if coords is None or len(coords) == 0:
        return frame
    out = frame.copy()
    h, w = frame.shape
    r, c = coords[:, 0], coords[:, 1]
    neigh = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                neigh.append(frame[np.clip(r + dy, 0, h - 1), np.clip(c + dx, 0, w - 1)])
    out[r, c] = np.median(np.stack(neigh), axis=0)
    return out


def correct_shading(frame: np.ndarray, shading: np.ndarray | None) -> np.ndarray:
    """B3: flat-field correction f = g / h."""
    return frame if shading is None else flat_field_correct(frame, shading)


def denoise(frame: np.ndarray, method: str, noise_var: np.ndarray | float | None = None) -> np.ndarray:
    """B7: the restoration filter matched to the measured noise type."""
    if method == "none":
        return frame
    if method == "adaptive_local":
        return filters.adaptive_local(frame, noise_var if noise_var is not None else 0.0, k=5)
    if method == "adaptive_median":
        return filters.adaptive_median(frame, s_max=5)
    if method == "median":
        return filters.median(frame, 3)
    if method == "mean":
        return filters.arithmetic_mean(frame, 5)
    raise ValueError(f"unknown denoise method {method!r}")
