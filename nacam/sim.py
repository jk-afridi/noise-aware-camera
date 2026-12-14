"""A simulated camera with a physically motivated sensor model.

Used for unit tests, for repeatable experiments, and as a fallback demo
source when no camera is attached. It models what the lectures describe:

* image formation f(x, y) = i(x, y) * r(x, y)  (illumination x reflectance, Lecture 4);
* lens vignetting h(x, y): the corners receive less light (shading, Lecture 6);
* automatic gain: in dim light the camera amplifies the signal, and the noise with it;
* sensor noise with a read-noise floor plus signal-dependent shot noise;
* hot and dead pixels (impulse noise, Lecture 10);
* 8-bit quantisation (Lecture 4);
* an intruder walking through the scene, camera shake and light switching,
  with ground truth recorded for evaluation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .dip.interpolation import translate


@dataclass
class Walk:
    """One person crossing the scene between two frames."""
    start: int
    end: int
    x0: float
    x1: float
    shade: float = 0.28  # reflectance of the clothing


@dataclass
class SimConfig:
    width: int = 320
    height: int = 240
    light: float = 1.0            # illumination level, 1 = bright room
    target_mean: float = 110.0    # auto-exposure aim (DN)
    max_gain: float = 16.0
    read_noise: float = 1.6       # DN at gain 1
    shot_k: float = 0.18          # shot-noise variance per DN per unit gain
    vignetting: float = 0.45      # corner falloff (0 = none)
    hot_fraction: float = 4e-4
    dead_fraction: float = 2e-4
    seed: int = 0
    walks: list[Walk] = field(default_factory=list)
    shake: list[tuple[int, int, float]] = field(default_factory=list)   # (start, end, pixels)
    light_changes: list[tuple[int, float]] = field(default_factory=list)  # (frame, new light)


class SimCamera:
    """Call ``read()`` repeatedly to get frames; ``truth`` describes the last one."""

    def __init__(self, cfg: SimConfig | None = None, **kw):
        self.cfg = cfg or SimConfig(**kw)
        c = self.cfg
        self.rng = np.random.default_rng(c.seed)
        h, w = c.height, c.width
        self.reflectance = self._scene(h, w)
        y, x = np.mgrid[0:h, 0:w]
        rn2 = ((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2
        self.shading = (1 - c.vignetting * rn2 / 2).astype(np.float32)   # 1 at centre
        n = h * w
        idx = np.random.default_rng(c.seed + 99).permutation(n)
        n_hot = int(n * c.hot_fraction)
        n_dead = int(n * c.dead_fraction)
        self.hot = np.unravel_index(idx[:n_hot], (h, w))
        self.dead = np.unravel_index(idx[n_hot:n_hot + n_dead], (h, w))
        self.mode = "scene"      # "scene" | "dark" | "flat"
        self.locked_gain: float | None = None
        self.t = 0
        self.light = c.light
        self.truth: dict = {}

    # ---- scene -------------------------------------------------------
    @staticmethod
    def _scene(h: int, w: int) -> np.ndarray:
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        r = 0.52 + 0.08 * (x / w) - 0.05 * (y / h)
        r += 0.03 * np.sin(x / 7.0) * np.sin(y / 11.0)           # wall texture
        floor = y > 0.72 * h
        r[floor] = 0.34 + 0.05 * ((np.floor(x[floor] / 24) + np.floor(y[floor] / 12)) % 2)
        r[int(0.12 * h):int(0.72 * h), int(0.08 * w):int(0.24 * w)] = 0.22   # doorway
        r[int(0.18 * h):int(0.45 * h), int(0.55 * w):int(0.80 * w)] = 0.86   # window
        r[int(0.50 * h):int(0.74 * h), int(0.60 * w):int(0.92 * w)] = 0.40   # cabinet
        r[int(0.52 * h):int(0.55 * h), int(0.62 * w):int(0.90 * w)] = 0.15   # cabinet edge
        return np.clip(r, 0.05, 0.95).astype(np.float32)

    def _person(self, refl: np.ndarray, cx: float, shade: float):
        h, w = refl.shape
        feet = 0.86 * h
        bh, bw, head = 0.36 * h, 0.075 * w, 0.045 * h
        y, x = np.mgrid[0:h, 0:w]
        body = ((x - cx) / (bw / 2)) ** 2 + ((y - (feet - bh / 2)) / (bh / 2)) ** 2 <= 1
        hy = feet - bh - head * 0.8
        headm = (x - cx) ** 2 + (y - hy) ** 2 <= head**2
        m = body | headm
        refl[m] = shade
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            return None
        return (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))

    # ---- sensor ------------------------------------------------------
    def gain(self) -> float:
        if self.locked_gain is not None:
            return self.locked_gain
        base = self.light * 255 * float(np.mean(self.reflectance * self.shading))
        return float(np.clip(self.cfg.target_mean / max(base, 1e-6), 1.0, self.cfg.max_gain))

    def lock_gain(self, value: float | None = "auto"):
        """Freeze the current gain (as calibration does) or unlock with None."""
        self.locked_gain = self.gain() if value == "auto" else value

    def read(self) -> np.ndarray:
        c = self.cfg
        for f, lvl in c.light_changes:
            if f == self.t:
                self.light = lvl
        refl = self.reflectance.copy()
        bbox = None
        for wk in c.walks:
            if wk.start <= self.t <= wk.end:
                u = (self.t - wk.start) / max(1, wk.end - wk.start)
                cx = (wk.x0 + (wk.x1 - wk.x0) * u) * c.width
                bbox = self._person(refl, cx, wk.shade) or bbox
        shift = (0.0, 0.0)
        for s0, s1, amp in c.shake:
            if s0 <= self.t <= s1:
                shift = (round(amp * math.sin(self.t * 1.7)), round(amp * math.cos(self.t * 2.3)))
                refl = translate(refl, shift[0], shift[1], method="nearest")

        g = self.gain()
        if self.mode == "dark":
            signal = np.zeros_like(refl)
        elif self.mode == "flat":
            signal = np.full_like(refl, self.light * 255 * 0.5) * self.shading
        else:
            signal = self.light * 255 * refl * self.shading
        v = g * signal
        var = (c.read_noise * g) ** 2 + c.shot_k * g * v
        frame = v + self.rng.normal(0, 1, v.shape) * np.sqrt(var)
        frame[self.hot] += 90 + 20 * g
        frame[self.dead] = 0
        frame = np.clip(np.rint(frame), 0, 255).astype(np.uint8)
        self.truth = {"t": self.t, "person": bbox is not None, "bbox": bbox, "shift": shift,
                      "gain": g, "light": self.light}
        self.t += 1
        return frame

    def expected_sigma(self, intensity: np.ndarray | float) -> np.ndarray:
        """True noise std at a given output intensity, for checking calibration."""
        g = self.gain()
        return np.sqrt((self.cfg.read_noise * g) ** 2 + self.cfg.shot_k * g * np.asarray(intensity))
