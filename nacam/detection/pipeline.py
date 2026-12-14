"""Module B: the noise-aware detection pipeline.

Stage   What it does                                   Lecture
B2      repair hot / dead pixels                       10 (impulse noise)
B3      shading correction f = g / h                   6
B7      restoration filter matched to the noise        11, 12
B4      stabilisation by registration                  5
B5      background model (running average)             6
B6      |frame - background| > threshold               6
        threshold = k * sigma(I) * sqrt(1 + a/(2-a))   calibrated mode
B7      median on the binary mask                      9, 11
B8      connected components, area filter              3
B9      zones (ROI masks) and debounced alerts         6

``mode="baseline"`` runs the same pipeline with a single fixed threshold and
no calibration, which is what we compare against.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from ..calibration.profile import CalibrationProfile
from ..dip import components, filters
from ..dip.interpolation import translate
from ..dip.registration import estimate_shift
from .stages import correct_shading, denoise, repair_defects
from .zones import AlertLogic, Zone


@dataclass
class DetectorConfig:
    mode: str = "calibrated"        # "calibrated" | "baseline"
    alpha: float = 0.04             # background learning rate
    fixed_threshold: float = 25.0   # baseline threshold (grey levels)
    baseline_blur: int = 0          # optional k x k mean pre-filter for the baseline
    k_sigma: float = 2.5            # calibrated threshold in noise standard deviations.
                                    # The mask median and the minimum area reject most
                                    # noise, so a per-pixel 2.5 sigma is enough: C5 found
                                    # no false alarms at k = 2.0-3.0, and k = 3.5 missed
                                    # people with a noisy camera in near darkness.
    min_area: int = 120             # smallest object kept (pixels)
    connectivity: int = 8
    mask_median: int = 3
    stabilize: bool = True
    max_shift: int = 6
    use_shading: bool = True
    use_denoise: bool = True
    use_defects: bool = True
    warmup: int = 25
    on_frames: int = 3
    off_frames: int = 15            # 1 s hold time at 15 fps
    global_change: float = 0.4      # foreground fraction that means "the scene changed"
    light_change: float = 0.12      # relative change of median brightness that means "lights changed"


@dataclass
class FrameResult:
    t: int
    ready: bool
    objects: list = field(default_factory=list)
    active_zones: list = field(default_factory=list)
    shift: tuple = (0, 0)
    relearning: bool = False
    stages: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    foreground: float = 0.0


class Detector:
    def __init__(self, config: DetectorConfig | None = None,
                 profile: CalibrationProfile | None = None, zones: list[Zone] | None = None):
        self.cfg = config or DetectorConfig()
        if self.cfg.mode == "calibrated" and profile is None:
            raise ValueError("calibrated mode needs a calibration profile")
        self.profile = profile if self.cfg.mode == "calibrated" else None
        self.zones = zones or []
        self.alerts = AlertLogic(self.cfg.on_frames, self.cfg.off_frames)
        self.reset()

    # ------------------------------------------------------------------
    def reset(self):
        self.bg = None
        self.t = 0
        self.learn_t = 0
        self.change_count = 0

    def set_zones(self, zones: list[Zone]):
        self.zones = zones
        if self.bg is not None:
            for z in self.zones:
                z.build(self.bg.shape)

    @property
    def defects(self):
        p = self.profile
        if p is None:
            return None
        parts = [a for a in (p.hot_pixels, p.dead_pixels) if len(a)]
        return np.concatenate(parts) if parts else None

    def _threshold(self, bg: np.ndarray) -> np.ndarray | float:
        c = self.cfg
        if c.mode == "baseline":
            return c.fixed_threshold
        p = self.profile
        h = p.shading if c.use_shading else 1.0
        sigma_raw = p.sigma(bg * h, filtered=c.use_denoise and p.denoise != "none")
        sigma = sigma_raw / h
        bg_factor = math.sqrt(1 + c.alpha / (2 - c.alpha))   # noise of the running average
        return c.k_sigma * sigma * bg_factor

    # ------------------------------------------------------------------
    def process(self, frame: np.ndarray) -> FrameResult:
        c = self.cfg
        p = self.profile
        tm = {}
        t0 = time.perf_counter()
        raw = np.asarray(frame, dtype=np.float32)
        stages = {"raw": raw}

        # B2, B3, B7 (frame filter)
        if c.mode == "calibrated":
            work = repair_defects(raw, self.defects) if c.use_defects else raw
            h = p.shading if c.use_shading else None
            work = correct_shading(work, h)
            stages["corrected"] = work
            tm["correct"] = time.perf_counter() - t0
            if c.use_denoise and p.denoise != "none":
                hh = p.shading if c.use_shading else 1.0
                nv = (p.sigma(raw) / hh) ** 2
                work = denoise(work, p.denoise, nv)
            stages["denoised"] = work
        else:
            work = filters.arithmetic_mean(raw, c.baseline_blur) if c.baseline_blur > 1 else raw
            stages["corrected"] = work
        tm["filter"] = time.perf_counter() - t0

        res = FrameResult(self.t, ready=False, stages=stages)

        # B5 warm-up: learn the background as a plain average
        if self.bg is None:
            self.bg = work.copy()
            for z in self.zones:
                z.build(work.shape)
        if self.learn_t < c.warmup:
            self.learn_t += 1
            self.bg += (work - self.bg) / self.learn_t
            self.t += 1
            res.relearning = True
            stages["background"] = self.bg
            return res

        # B4 stabilisation
        t1 = time.perf_counter()
        if c.stabilize:
            dx, dy, _ = estimate_shift(self.bg, work, c.max_shift)
            if dx or dy:
                work = translate(work, -dx, -dy, method="bilinear", fill=None)
            res.shift = (dx, dy)
        tm["stabilize"] = time.perf_counter() - t1

        # B6 difference and threshold
        diff = np.abs(work - self.bg)
        thr = self._threshold(self.bg)
        mask = diff > thr
        if c.mask_median > 1:
            mask = filters.binary_median(mask, c.mask_median)
        stages.update(background=self.bg.copy(), diff=diff,
                      threshold=np.broadcast_to(np.float32(thr), diff.shape) if np.isscalar(thr) else thr,
                      mask=mask)
        res.foreground = float(mask.mean())

        # global change (lights switched, camera moved a lot): re-learn.
        # Brightness is compared by the median, which a person covering less
        # than half of the view cannot move much.
        ratio = float(np.median(work)) / max(float(np.median(self.bg)), 1e-6)
        if res.foreground > c.global_change or abs(ratio - 1) > c.light_change:
            self.change_count += 1
            if self.change_count >= 3:
                self.learn_t = 0
                self.bg = work.copy()
                self.change_count = 0
            res.relearning = True
            self.t += 1
            self.alerts.update(self.t, {z: (0, 0) for z in self._zone_names()})
            return res
        self.change_count = 0

        # B8 objects
        t2 = time.perf_counter()
        labels, n = components.label(mask, c.connectivity)
        objs = [r for r in components.regions(labels, n) if r.area >= c.min_area]
        tm["components"] = time.perf_counter() - t2
        stages["labels"] = labels

        # B9 zones
        keep = np.zeros(n + 1, dtype=bool)
        for o in objs:
            keep[o.label] = True
        hits = {}
        if self.zones:
            for z in self.zones:
                counts = np.bincount(labels[z.mask], minlength=n + 1)
                inside = keep & (counts >= max(1, c.min_area // 3))
                hits[z.name] = (int(inside.sum()), int(counts[inside].sum()))
        else:
            hits["frame"] = (len(objs), int(sum(o.area for o in objs)))
        res.active_zones = self.alerts.update(self.t, hits)

        # B5 selective background update: learn slowly where motion is seen
        a = np.where(mask, c.alpha * 0.1, c.alpha).astype(np.float32)
        self.bg += a * (work - self.bg)

        res.ready = True
        res.objects = objs
        tm["total"] = time.perf_counter() - t0
        res.timings = tm
        self.t += 1
        return res

    def _zone_names(self):
        return [z.name for z in self.zones] if self.zones else ["frame"]

    @property
    def events(self):
        return self.alerts.log
