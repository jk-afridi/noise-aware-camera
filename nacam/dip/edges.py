"""Derivatives, edge detection and Laplacian sharpening (Lecture 9).

First derivative:  df/dx  = f(x+1) - f(x)
Second derivative: d2f/dx2 = f(x+1) + f(x-1) - 2 f(x)
"""
from __future__ import annotations

import numpy as np

from .filters import correlate

# Masks laid out over the 3x3 neighbourhood z1..z9 (z5 is the centre).
SOBEL_X = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)   # (z7+2z8+z9)-(z1+2z2+z3)
SOBEL_Y = SOBEL_X.T.copy()                                                     # (z3+2z6+z9)-(z1+2z4+z7)
PREWITT_X = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
PREWITT_Y = PREWITT_X.T.copy()
ROBERTS_X = np.array([[0, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=np.float32)    # z9 - z5
ROBERTS_Y = np.array([[0, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32)    # z8 - z6
LAPLACIAN_4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
LAPLACIAN_8 = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], dtype=np.float32)

OPERATORS = {"sobel": (SOBEL_X, SOBEL_Y), "prewitt": (PREWITT_X, PREWITT_Y),
             "roberts": (ROBERTS_X, ROBERTS_Y)}


def gradient(img: np.ndarray, operator: str = "sobel"):
    """Return (gx, gy, magnitude) with magnitude = |gx| + |gy| as in the notes."""
    kx, ky = OPERATORS[operator]
    gx = correlate(img, kx, mode="edge")
    gy = correlate(img, ky, mode="edge")
    return gx, gy, np.abs(gx) + np.abs(gy)


def laplacian(img: np.ndarray, diagonal: bool = False) -> np.ndarray:
    """Isotropic for 90-degree rotations (4-neighbour) or 45 degrees (8)."""
    return correlate(img, LAPLACIAN_8 if diagonal else LAPLACIAN_4, mode="edge")


def sharpen(img: np.ndarray, diagonal: bool = False, c: float = -1.0) -> np.ndarray:
    """g = f + c * Laplacian(f); c = -1 because the centre coefficient is negative."""
    return (np.asarray(img, dtype=np.float32) + c * laplacian(img, diagonal)).astype(np.float32)


def derivatives_1d(profile) -> tuple[np.ndarray, np.ndarray]:
    """First and second derivative of a 1-D gray-level profile, for the notes'
    'image strip' example (ramp, isolated point, thin line, step)."""
    f = np.asarray(profile, dtype=np.float64)
    first = f[1:] - f[:-1]
    second = f[2:] + f[:-2] - 2 * f[1:-1]
    return first, second
