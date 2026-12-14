"""Spatial filters (Lectures 8, 9, 11 and 12).

* Linear filtering: correlation and convolution with any kernel.
* Mean filters: arithmetic, geometric, harmonic, contra-harmonic.
* Order-statistics (rank) filters: median, max, min, midpoint, alpha-trimmed.
* Adaptive filters: adaptive local noise reduction, adaptive median.

All filters take a float image (0..255) and return a float32 image of the
same size. Borders are handled by mirror padding unless stated otherwise.
"""
from __future__ import annotations

import numpy as np

from ._util import as_float, box_sum, windows


# --------------------------------------------------------------------------
# Linear spatial filtering (Lecture 8)
# --------------------------------------------------------------------------

def correlate(img: np.ndarray, kernel: np.ndarray, mode: str = "reflect") -> np.ndarray:
    """Correlation: g(x, y) = sum_s sum_t w(s, t) f(x + s, y + t).

    Implemented as a sum of shifted copies of the image, one per kernel
    coefficient, which is the definition read term by term.
    """
    img = as_float(img)
    k = np.asarray(kernel, dtype=np.float32)
    kh, kw = k.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("kernel sides must be odd")
    rh, rw = kh // 2, kw // 2
    if mode == "zero":
        p = np.pad(img, ((rh, rh), (rw, rw)), mode="constant")
    else:
        p = np.pad(img, ((rh, rh), (rw, rw)), mode=mode)
    h, w = img.shape
    out = np.zeros((h, w), dtype=np.float32)
    for s in range(kh):
        for t in range(kw):
            c = k[s, t]
            if c != 0:
                out += c * p[s:s + h, t:t + w]
    return out


def convolve(img: np.ndarray, kernel: np.ndarray, mode: str = "reflect") -> np.ndarray:
    """Convolution: correlation with the kernel rotated by 180 degrees."""
    return correlate(img, np.asarray(kernel)[::-1, ::-1], mode)


def correlate_1d(f: list[float] | np.ndarray, w: list[float] | np.ndarray,
                 full: bool = False) -> np.ndarray:
    """1-D correlation with zero padding, as in the notes' 1-D illustration."""
    f = np.asarray(f, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    m = len(w)
    p = np.concatenate([np.zeros(m - 1), f, np.zeros(m - 1)])
    full_out = np.array([np.dot(w, p[i:i + m]) for i in range(len(f) + m - 1)])
    if full:
        return full_out
    start = (m - 1) // 2
    return full_out[start:start + len(f)]


def convolve_1d(f, w, full: bool = False) -> np.ndarray:
    """1-D convolution: correlation with w flipped."""
    return correlate_1d(f, np.asarray(w)[::-1], full)


def gaussian_kernel(k: int, sigma: float) -> np.ndarray:
    r = k // 2
    x = np.arange(-r, r + 1)
    g = np.exp(-(x**2) / (2 * sigma**2))
    g2 = np.outer(g, g)
    return (g2 / g2.sum()).astype(np.float32)


# --------------------------------------------------------------------------
# Mean filters (Lecture 11)
# --------------------------------------------------------------------------

def arithmetic_mean(img: np.ndarray, k: int = 3) -> np.ndarray:
    """f(x,y) = (1/mn) * sum g(s,t). Box filter via an integral image."""
    return (box_sum(as_float(img), k) / (k * k)).astype(np.float32)


def local_mean_var(img: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Local mean m_L and local variance sigma_L^2 over every k x k window."""
    img = as_float(img).astype(np.float64)
    n = k * k
    m = box_sum(img, k) / n
    v = np.maximum(box_sum(img * img, k) / n - m * m, 0.0)
    return m.astype(np.float32), v.astype(np.float32)


def geometric_mean(img: np.ndarray, k: int = 3) -> np.ndarray:
    """f(x,y) = [prod g(s,t)]^(1/mn). A single 0 in the window gives 0."""
    img = as_float(img)
    zeros = box_sum((img <= 0).astype(np.float32), k)
    logs = box_sum(np.log(np.maximum(img, 1e-12)).astype(np.float64), k) / (k * k)
    out = np.exp(logs)
    out[zeros > 0.5] = 0.0
    return out.astype(np.float32)


def harmonic_mean(img: np.ndarray, k: int = 3) -> np.ndarray:
    """f(x,y) = mn / sum(1 / g(s,t)). Works on salt, fails on pepper."""
    img = as_float(img)
    zeros = box_sum((img <= 0).astype(np.float32), k)
    inv = box_sum(1.0 / np.maximum(img.astype(np.float64), 1e-12), k)
    out = (k * k) / inv
    out[zeros > 0.5] = 0.0
    return out.astype(np.float32)


def contraharmonic_mean(img: np.ndarray, k: int = 3, q: float = 1.5) -> np.ndarray:
    """f(x,y) = sum g^(Q+1) / sum g^Q.

    Q > 0 removes pepper noise, Q < 0 removes salt noise, Q = 0 gives the
    arithmetic mean and Q = -1 the harmonic mean.
    """
    g = np.maximum(as_float(img).astype(np.float64), 1e-3)
    num = box_sum(g ** (q + 1), k)
    den = box_sum(g ** q, k)
    return (num / np.maximum(den, 1e-300)).astype(np.float32)


# --------------------------------------------------------------------------
# Order-statistics filters (Lectures 9 and 11)
# --------------------------------------------------------------------------

def median(img: np.ndarray, k: int = 3) -> np.ndarray:
    """Replace each pixel by the median of its k x k neighbourhood."""
    win = windows(img, k)
    mid = (k * k) // 2
    return np.partition(win, mid, axis=-1)[..., mid].astype(np.float32)


def max_filter(img: np.ndarray, k: int = 3) -> np.ndarray:
    """100th percentile filter: removes pepper (dark) noise."""
    return windows(img, k).max(axis=-1).astype(np.float32)


def min_filter(img: np.ndarray, k: int = 3) -> np.ndarray:
    """0th percentile filter: removes salt (bright) noise."""
    return windows(img, k).min(axis=-1).astype(np.float32)


def midpoint(img: np.ndarray, k: int = 3) -> np.ndarray:
    """(max + min) / 2: good for Gaussian or uniform noise."""
    win = windows(img, k)
    return ((win.max(axis=-1) + win.min(axis=-1)) / 2).astype(np.float32)


def alpha_trimmed_mean(img: np.ndarray, k: int = 5, d: int = 4) -> np.ndarray:
    """Drop the d/2 lowest and d/2 highest values, average the rest.

    d = 0 gives the arithmetic mean; d = k*k - 1 gives the median.
    """
    n = k * k
    if d % 2 or not 0 <= d < n:
        raise ValueError("d must be even and smaller than k*k")
    srt = np.sort(windows(img, k), axis=-1)
    h = d // 2
    return srt[..., h:n - h].mean(axis=-1).astype(np.float32)


# --------------------------------------------------------------------------
# Adaptive filters (Lecture 12)
# --------------------------------------------------------------------------

def adaptive_local(img: np.ndarray, noise_var: float | np.ndarray, k: int = 7) -> np.ndarray:
    """Adaptive local noise reduction filter.

    f(x,y) = g(x,y) - (sigma_eta^2 / sigma_L^2) * [g(x,y) - m_L]

    * no noise (sigma_eta^2 = 0): returns g unchanged;
    * high local variance (an edge): keeps g;
    * local variance close to the noise variance: returns the local mean.
    The ratio is capped at 1, as recommended in the lecture.
    ``noise_var`` may be a scalar or a per-pixel map (signal-dependent noise).
    """
    g = as_float(img)
    m, v = local_mean_var(g, k)
    nv = np.asarray(noise_var, dtype=np.float32)
    ratio = np.where(v > 0, np.minimum(nv / np.maximum(v, 1e-12), 1.0), 1.0)
    return (g - ratio * (g - m)).astype(np.float32)


def adaptive_median(img: np.ndarray, s_max: int = 7) -> np.ndarray:
    """Adaptive median filter.

    Level A: A1 = zmed - zmin, A2 = zmed - zmax.
             if A1 > 0 and A2 < 0 go to level B,
             else grow the window; if the window exceeds s_max output zmed.
    Level B: B1 = zxy - zmin, B2 = zxy - zmax.
             if B1 > 0 and B2 < 0 output zxy, else output zmed.
    Vectorised: every window size is computed for every pixel, and each pixel
    keeps the result of the first size where level A succeeded.
    """
    g = as_float(img)
    out = np.empty_like(g)
    done = np.zeros(g.shape, dtype=bool)
    zmed = g
    for k in range(3, s_max + 1, 2):
        win = windows(g, k)
        n = k * k
        zmin = win.min(axis=-1)
        zmax = win.max(axis=-1)
        zmed = np.partition(win, n // 2, axis=-1)[..., n // 2]
        level_a = (zmed > zmin) & (zmed < zmax) & ~done
        level_b = (g > zmin) & (g < zmax)
        out[level_a] = np.where(level_b, g, zmed)[level_a]
        done |= level_a
    out[~done] = zmed[~done]
    return out.astype(np.float32)


# Registry used by the dashboard and the evaluation "filter arena".
NOISE_FILTERS = {
    "arithmetic_mean": arithmetic_mean,
    "geometric_mean": geometric_mean,
    "harmonic_mean": harmonic_mean,
    "contraharmonic_mean": contraharmonic_mean,
    "median": median,
    "max": max_filter,
    "min": min_filter,
    "midpoint": midpoint,
    "alpha_trimmed_mean": alpha_trimmed_mean,
    "adaptive_median": adaptive_median,
}


def binary_median(mask: np.ndarray, k: int = 3) -> np.ndarray:
    """Median filter on a binary mask = majority vote; removes speckle."""
    s = box_sum(mask.astype(np.float32), k, mode="zero")
    return s > (k * k) / 2
