"""Image interpolation, resizing and affine transformation (Lecture 5).

Everything here uses *inverse mapping*: for every pixel of the output image we
compute where it comes from in the input image. That location is usually
fractional, e.g. (1.2, 1.7), so its intensity is estimated from the integer
neighbours with nearest-neighbour, bilinear (2x2) or bicubic (4x4)
interpolation.
"""
from __future__ import annotations

import math

import numpy as np

from ._util import as_float

METHODS = ("nearest", "bilinear", "bicubic")


def cubic_weight(s: np.ndarray | float, a: float = -0.5) -> np.ndarray:
    """Keys cubic kernel w(s) from the lecture notes.

    w(s) = (a+2)|s|^3 - (a+3)|s|^2 + 1          for 0 <= |s| <= 1
         = a|s|^3 - 5a|s|^2 + 8a|s| - 4a        for 1 <  |s| <  2
         = 0                                     otherwise
    a = -0.5 is Catmull-Rom (the notes' default); OpenCV uses a = -0.75.
    """
    r = np.abs(np.asarray(s, dtype=np.float64))
    near = (a + 2) * r**3 - (a + 3) * r**2 + 1
    far = a * r**3 - 5 * a * r**2 + 8 * a * r - 4 * a
    return np.where(r <= 1, near, np.where(r < 2, far, 0.0))


def bilinear_point(f11: float, f21: float, f12: float, f22: float,
                   x1: float, x2: float, y1: float, y2: float,
                   x: float, y: float) -> float:
    """Bilinear formula exactly as written in the notes (one point).

    f11=f(x1,y1), f21=f(x2,y1), f12=f(x1,y2), f22=f(x2,y2).
    """
    den = (x2 - x1) * (y2 - y1)
    return (f11 * (x2 - x) * (y2 - y) + f21 * (x - x1) * (y2 - y)
            + f12 * (x2 - x) * (y - y1) + f22 * (x - x1) * (y - y1)) / den


def bicubic_point(patch: np.ndarray, x: float, y: float, a: float = -0.5) -> float:
    """Bicubic value at (x, y) from a 4x4 patch whose rows are y=0..3 and
    columns are x=0..3, as in the notes' worked example.

    F(x, y) = sum_n sum_m f(m, n) w(x - m) w(y - n)
    """
    patch = np.asarray(patch, dtype=np.float64)
    wx = cubic_weight(x - np.arange(4), a)
    wy = cubic_weight(y - np.arange(4), a)
    return float(wy @ patch @ wx)


def sample(img: np.ndarray, xs: np.ndarray, ys: np.ndarray, method: str = "bilinear",
           a: float = -0.5, fill: float | None = None) -> np.ndarray:
    """Read ``img`` at fractional coordinates (xs, ys) (arrays of equal shape).

    Coordinates outside the image are clamped to the border, or set to
    ``fill`` when it is given (used by the affine warp for empty corners).
    """
    img = as_float(img)
    h, w = img.shape
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)

    def at(yi, xi):
        return img[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)]

    if method == "nearest":
        out = at(np.rint(ys).astype(np.intp), np.rint(xs).astype(np.intp))
    elif method == "bilinear":
        x0 = np.floor(xs).astype(np.intp)
        y0 = np.floor(ys).astype(np.intp)
        dx = (xs - x0).astype(np.float32)
        dy = (ys - y0).astype(np.float32)
        top = at(y0, x0) * (1 - dx) + at(y0, x0 + 1) * dx
        bot = at(y0 + 1, x0) * (1 - dx) + at(y0 + 1, x0 + 1) * dx
        out = top * (1 - dy) + bot * dy
    elif method == "bicubic":
        x0 = np.floor(xs).astype(np.intp)
        y0 = np.floor(ys).astype(np.intp)
        fx = xs - x0
        fy = ys - y0
        out = np.zeros(xs.shape, dtype=np.float64)
        wys = [cubic_weight(fy - n, a) for n in range(-1, 3)]
        wxs = [cubic_weight(fx - m, a) for m in range(-1, 3)]
        for n in range(-1, 3):
            row = np.zeros(xs.shape, dtype=np.float64)
            for m in range(-1, 3):
                row += at(y0 + n, x0 + m) * wxs[m + 1]
            out += row * wys[n + 1]
        out = out.astype(np.float32)
    else:
        raise ValueError(f"method must be one of {METHODS}")

    if fill is not None:
        outside = (xs < -0.5) | (xs > w - 0.5) | (ys < -0.5) | (ys > h - 0.5)
        out = np.where(outside, np.float32(fill), out)
    return out.astype(np.float32, copy=False)


def resize(img: np.ndarray, out_w: int, out_h: int, method: str = "bilinear",
           a: float = -0.5) -> np.ndarray:
    """Zoom or shrink to (out_w, out_h).

    Output pixel (j, i) maps to the input location
    x = (j + 0.5) * W / out_w - 0.5,  y = (i + 0.5) * H / out_h - 0.5
    (pixel centres aligned, the same convention as OpenCV). The notes' simpler
    form x_orig = x_new / scale differs only by this half-pixel shift.
    """
    img = as_float(img)
    h, w = img.shape
    xs = (np.arange(out_w) + 0.5) * (w / out_w) - 0.5
    ys = (np.arange(out_h) + 0.5) * (h / out_h) - 0.5
    gx, gy = np.meshgrid(xs, ys)
    return sample(img, gx, gy, method, a)


def affine_matrix(tx: float = 0.0, ty: float = 0.0, scale: float = 1.0,
                  angle_deg: float = 0.0, shear_x: float = 0.0, shear_y: float = 0.0,
                  center: tuple[float, float] | None = None) -> np.ndarray:
    """3x3 forward affine matrix M with [x', y', 1]^T = M [x, y, 1]^T.

    Built from the five basic transformations in the notes: identity,
    translation, scaling, rotation and shearing. Rotation, scaling and shear
    act about ``center`` (default: the origin). A positive angle rotates
    counter-clockwise on screen (y axis points down).
    """
    t = math.radians(angle_deg)
    c, s = math.cos(t), math.sin(t)
    rot = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], dtype=np.float64)
    scl = np.diag([scale, scale, 1.0])
    shr = np.array([[1, shear_x, 0], [shear_y, 1, 0], [0, 0, 1]], dtype=np.float64)
    m = rot @ shr @ scl
    if center is not None:
        cx, cy = center
        to0 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
        back = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=np.float64)
        m = back @ m @ to0
    trans = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)
    return trans @ m


def warp_affine(img: np.ndarray, m: np.ndarray, out_shape: tuple[int, int] | None = None,
                method: str = "bilinear", fill: float | None = 0.0) -> np.ndarray:
    """Apply forward matrix ``m`` by inverse mapping with interpolation.

    For every output pixel (x', y') we find its source (x, y) = M^-1 (x', y')
    and interpolate the input there. Pixels that come from outside the input
    get ``fill`` (None = replicate the border).
    """
    img = as_float(img)
    oh, ow = out_shape if out_shape is not None else img.shape
    inv = np.linalg.inv(np.asarray(m, dtype=np.float64))
    gx, gy = np.meshgrid(np.arange(ow, dtype=np.float64), np.arange(oh, dtype=np.float64))
    xs = inv[0, 0] * gx + inv[0, 1] * gy + inv[0, 2]
    ys = inv[1, 0] * gx + inv[1, 1] * gy + inv[1, 2]
    return sample(img, xs, ys, method, fill=fill)


def translate(img: np.ndarray, dx: float, dy: float, method: str = "bilinear",
              fill: float | None = None) -> np.ndarray:
    """Shift the image content by (dx, dy) pixels."""
    return warp_affine(img, affine_matrix(tx=dx, ty=dy), method=method, fill=fill)
