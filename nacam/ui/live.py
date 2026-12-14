"""Live monitor (Module D, first version) built on OpenCV windows.

Views
  single   : camera | corrected | motion mask | detections   (one detector)
  compare  : baseline and calibrated side by side on the same frames (gala view)
  inspect  : every intermediate stage of the calibrated pipeline (viva view)

Keys
  m  cycle view (single -> compare -> inspect)     space  pause
  b  single view: switch baseline / calibrated      r      re-learn background
  n  night view (histogram equalisation)            + / -  more / less sensitive
  s  stabilisation on/off    d  noise filter on/off  h  shading correction on/off
  x  delete zones (drag with the mouse to draw one)  q / Esc  quit
"""
from __future__ import annotations

import csv
import os
import time

import numpy as np

from ..calibration.profile import CalibrationProfile
from ..detection.pipeline import Detector, DetectorConfig
from ..detection.zones import Zone
from . import draw

WIN = "Noise-aware smart camera"
SCALE = 1.5


class LiveApp:
    def __init__(self, source, profile: CalibrationProfile | None, zones=None, view="compare",
                 events_dir="events"):
        import cv2
        self.cv2 = cv2
        self.src = source
        self.profile = profile
        self.zones = zones or []
        self.view = view if profile is not None else "single"
        self.single = "calibrated" if profile is not None else "baseline"
        self.base = Detector(DetectorConfig(mode="baseline"), zones=self._zones())
        self.cal = Detector(DetectorConfig(), profile, zones=self._zones()) if profile else None
        self.night = False
        self.paused = False
        self.drag = None
        self.events_dir = events_dir
        os.makedirs(events_dir, exist_ok=True)
        self.log_path = os.path.join(events_dir, "events.csv")
        self.seen_events = set()
        self.fps = 0.0

    def _zones(self):
        return [Zone(z.name, list(z.points)) for z in self.zones]

    def _set_zones(self):
        for d in (self.base, self.cal):
            if d is not None:
                d.set_zones(self._zones())

    # ---- mouse: drag to draw a rectangular zone on the left tile -------
    def on_mouse(self, ev, x, y, flags, _):
        cv2 = self.cv2
        fx, fy = (x / SCALE) % 320, (y / SCALE) % 240
        if ev == cv2.EVENT_LBUTTONDOWN:
            self.drag = (fx, fy, fx, fy)
        elif ev == cv2.EVENT_MOUSEMOVE and self.drag:
            self.drag = (*self.drag[:2], fx, fy)
        elif ev == cv2.EVENT_LBUTTONUP and self.drag:
            x0, y0, x1, y1 = self.drag
            self.drag = None
            if abs(x1 - x0) > 8 and abs(y1 - y0) > 8:
                name = f"zone {len(self.zones) + 1}"
                self.zones.append(Zone.rect(name, min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0)))
                self._set_zones()

    # ---- rendering ------------------------------------------------------
    def _detections(self, frame, det, res, label):
        cv2 = self.cv2
        img = draw.gray_bgr(frame, self.night)
        return draw.draw_overlay(cv2, img, res.objects, det.zones, res.active_zones, label)

    def _status(self, width, text):
        bar = np.full((28, width, 3), 24, np.uint8)
        self.cv2.putText(bar, text, (8, 19), self.cv2.FONT_HERSHEY_SIMPLEX, 0.5, draw.WHITE, 1,
                         self.cv2.LINE_AA)
        return bar

    def _log(self, det_name, det, frame):
        for e in det.events:
            key = (det_name, e.zone, e.start)
            if key in self.seen_events:
                continue
            self.seen_events.add(key)
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            snap = os.path.join(self.events_dir, f"{det_name}_{e.zone.replace(' ', '_')}_{e.start}.png")
            self.cv2.imwrite(snap, np.clip(frame, 0, 255).astype(np.uint8))
            new = not os.path.exists(self.log_path)
            with open(self.log_path, "a", newline="") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(["time", "detector", "zone", "frame", "snapshot"])
                w.writerow([stamp, det_name, e.zone, e.start, snap])
            print(f"[{stamp}] ALERT ({det_name}) in {e.zone} at frame {e.start}")

    def render(self, frame, rb, rc):
        cv2 = self.cv2
        if self.view == "compare" and rc is not None:
            tiles = [self._detections(frame, self.base, rb, "baseline: fixed threshold"),
                     self._detections(frame, self.cal, rc, "calibrated: measured noise"),
                     draw.caption(cv2, draw.mask_bgr(rb.stages.get("mask", np.zeros(frame.shape, bool)), frame), "baseline mask"),
                     draw.caption(cv2, draw.mask_bgr(rc.stages.get("mask", np.zeros(frame.shape, bool)), frame), "calibrated mask")]
            out = draw.grid(cv2, tiles, 2, SCALE)
            fa_b = sum(1 for _ in self.base.events)
            fa_c = sum(1 for _ in self.cal.events)
            text = f"COMPARE  alerts: baseline {fa_b}  |  calibrated {fa_c}   fps {self.fps:4.1f}   [m] view  [n] night  [q] quit"
        elif self.view == "inspect" and rc is not None:
            s = rc.stages
            z = np.zeros(frame.shape, np.float32)
            tiles = [draw.caption(cv2, draw.gray_bgr(s.get("raw", z)), "1 raw frame"),
                     draw.caption(cv2, draw.gray_bgr(s.get("corrected", z)), "2 defects repaired, shading g / h"),
                     draw.caption(cv2, draw.gray_bgr(s.get("denoised", z)), f"3 filter: {self.profile.denoise}"),
                     draw.caption(cv2, draw.gray_bgr(s.get("background", z)), "4 background (running avg)"),
                     draw.caption(cv2, draw.normalized_bgr(s.get("diff", z)), "5 difference to background"),
                     draw.caption(cv2, draw.normalized_bgr(s.get("threshold", z)), "6 threshold k sigma(I)"),
                     draw.caption(cv2, draw.mask_bgr(s.get("mask", z > 0)), "7 mask after median"),
                     draw.caption(cv2, draw.labels_bgr(s.get("labels", z.astype(int))), "8 connected components")]
            out = draw.grid(cv2, tiles, 4, 1.0)
            text = f"INSPECT  shift {rc.shift}  foreground {100 * rc.foreground:.2f}%   fps {self.fps:4.1f}   [m] view"
        else:
            det, res = (self.cal, rc) if (self.single == "calibrated" and rc is not None) else (self.base, rb)
            s = res.stages
            z = np.zeros(frame.shape, np.float32)
            tiles = [self._detections(frame, det, res, f"{self.single}"),
                     draw.caption(cv2, draw.gray_bgr(s.get("denoised", s.get("corrected", z)), self.night), "corrected"),
                     draw.caption(cv2, draw.mask_bgr(s.get("mask", z > 0), frame), "motion mask"),
                     draw.caption(cv2, draw.normalized_bgr(s.get("diff", z)), "difference")]
            out = draw.grid(cv2, tiles, 2, SCALE)
            c = det.cfg
            sens = f"k={c.k_sigma:.1f} sigma" if c.mode == "calibrated" else f"T={c.fixed_threshold:.0f}"
            text = (f"{self.single.upper()}  {sens}  objects {len(res.objects)}  fg {100 * res.foreground:.2f}%"
                    f"  stab {'on' if c.stabilize else 'off'}  fps {self.fps:4.1f}  [b] switch  [m] view")
        return np.vstack([out, self._status(out.shape[1], text)])

    # ---- main loop ------------------------------------------------------
    def run(self, max_frames: int | None = None):
        cv2 = self.cv2
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WIN, self.on_mouse)
        n, last, frame, rb, rc = 0, time.perf_counter(), None, None, None
        delay = int(1000 / getattr(self.src, "fps", 15))
        while True:
            if not self.paused or frame is None:
                frame = self.src.read()
                if frame is None:
                    break
                rb = self.base.process(frame)
                rc = self.cal.process(frame) if self.cal else None
                self._log("baseline", self.base, frame)
                if self.cal:
                    self._log("calibrated", self.cal, frame)
                now = time.perf_counter()
                self.fps = 0.9 * self.fps + 0.1 / max(now - last, 1e-6)
                last = now
                n += 1
            img = self.render(frame, rb, rc)
            if self.drag:
                x0, y0, x1, y1 = (int(v * SCALE) for v in self.drag)
                cv2.rectangle(img, (x0, y0), (x1, y1), draw.ACCENT, 1)
            cv2.imshow(WIN, img)
            k = cv2.waitKey(delay) & 0xFF
            if k in (ord("q"), 27) or (max_frames and n >= max_frames):
                break
            self.key(k)
        cv2.destroyAllWindows()

    def key(self, k):
        cal = self.cal.cfg if self.cal else None
        if k == ord("m") and self.cal:
            self.view = {"single": "compare", "compare": "inspect", "inspect": "single"}[self.view]
        elif k == ord("b") and self.cal:
            self.single = "baseline" if self.single == "calibrated" else "calibrated"
        elif k == ord("n"):
            self.night = not self.night
        elif k == ord(" "):
            self.paused = not self.paused
        elif k == ord("r"):
            self.base.reset()
            if self.cal:
                self.cal.reset()
        elif k == ord("x"):
            self.zones = []
            self._set_zones()
        elif k in (ord("+"), ord("=")):
            self.base.cfg.fixed_threshold = max(3, self.base.cfg.fixed_threshold - 3)
            if cal:
                cal.k_sigma = max(1.5, cal.k_sigma - 0.25)
        elif k == ord("-"):
            self.base.cfg.fixed_threshold += 3
            if cal:
                cal.k_sigma += 0.25
        elif cal and k == ord("s"):
            cal.stabilize = not cal.stabilize
        elif cal and k == ord("d"):
            cal.use_denoise = not cal.use_denoise
        elif cal and k == ord("h"):
            cal.use_shading = not cal.use_shading
