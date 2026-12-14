"""Module C: compare the baseline and calibrated detectors with numbers.

Each experiment replays the *same* simulated video (same seed) through every
detector, so the comparison is fair and exactly repeatable. The same metric
code also scores real recordings when a ground-truth CSV is supplied.

Metrics
* false alarms per minute: alert events that overlap no ground-truth entry;
* detection rate: ground-truth entries overlapped by at least one alert;
* delay: frames from an entry's start to the first overlapping alert;
* fragments: alert events per detected entry (1.0 is ideal);
* false foreground: % of pixels flagged as motion in the empty scene.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from ..calibration.analyze import build_profile
from ..detection.pipeline import Detector, DetectorConfig
from ..sim import SimCamera, SimConfig, Walk
from ..sources import SimSource, grab

FPS = 15.0
LIGHTS = {"bright": 1.0, "dim": 0.15, "near dark": 0.04}


def detectors() -> dict[str, DetectorConfig]:
    """The detectors compared in every experiment."""
    return {
        "baseline": DetectorConfig(mode="baseline", fixed_threshold=25),
        "baseline + blur": DetectorConfig(mode="baseline", fixed_threshold=25, baseline_blur=5),
        "calibrated": DetectorConfig(mode="calibrated"),
    }


def make_walks(n: int, first: int = 60, every: int = 150, length: int = 70) -> list[Walk]:
    return [Walk(first + every * i, first + every * i + length,
                 0.04 if i % 2 == 0 else 0.96, 0.96 if i % 2 == 0 else 0.04) for i in range(n)]


SCENARIOS = {
    "empty": dict(frames=1800, walks=0),                                     # 2 minutes
    "walk-through": dict(frames=60 + 150 * 10, walks=10),
    "disturbance": dict(frames=60 + 150 * 6, walks=6,
                        shake=[(300, 330, 3.0), (700, 720, 4.0)], switch=True),
}


def calibrate_sim(light: float, seed: int = 1, n_static: int = 64) -> "CalibrationProfile":  # noqa: F821
    """Run Module A on the simulator, as a user would with the real camera."""
    cam = SimCamera(SimConfig(light=light, seed=seed))
    src = SimSource(cam)
    cam.lock_gain()
    cam.mode = "dark"
    dark = grab(src, 20)
    cam.mode = "flat"
    flat = grab(src, 20)
    cam.mode = "scene"
    static = grab(src, n_static)
    return build_profile(f"simulated, light {light}", flat, static, dark)[0]


@dataclass
class Score:
    detector: str
    light: str
    scenario: str
    minutes: float
    entries: int
    detected: int
    false_alarms: int
    false_alarms_per_min: float
    detection_rate: float | None
    mean_delay_frames: float | None
    fragments_per_entry: float | None
    false_foreground_pct: float
    ms_per_frame: float
    extra: dict = field(default_factory=dict)


def score_events(events, truth_intervals, n_frames, fg_mean, ms, names) -> Score:
    """Match alert events with ground-truth intervals [(start, end), ...]."""
    det_name, light, scen = names
    ev = [(e.start, e.end if e.end is not None else n_frames) for e in events]
    overl = lambda a, b: a[0] <= b[1] and a[1] >= b[0]
    false = [e for e in ev if not any(overl(e, g) for g in truth_intervals)]
    detected, delays, frags = 0, [], []
    for g in truth_intervals:
        hits = [e for e in ev if overl(e, g)]
        if hits:
            detected += 1
            delays.append(max(0, min(h[0] for h in hits) - g[0]))
            frags.append(len(hits))
    minutes = n_frames / FPS / 60
    n = len(truth_intervals)
    return Score(det_name, light, scen, round(minutes, 2), n, detected, len(false),
                 round(len(false) / minutes, 2),
                 round(detected / n, 3) if n else None,
                 round(float(np.mean(delays)), 1) if delays else None,
                 round(float(np.mean(frags)), 2) if frags else None,
                 round(100 * fg_mean, 4), round(ms, 2))


def run_one(light_name: str, scenario: str, det_name: str, cfg: DetectorConfig,
            profile, seed: int = 11) -> Score:
    light = LIGHTS[light_name]
    sc = SCENARIOS[scenario]
    walks = make_walks(sc["walks"])
    changes = []
    if sc.get("switch"):
        changes = [(450, light * 0.6), (800, light)]       # lights dimmed, then restored
    cam = SimCamera(SimConfig(light=light, seed=seed, walks=walks, shake=sc.get("shake", []),
                              light_changes=changes))
    src = SimSource(cam)
    det = Detector(cfg, profile if cfg.mode == "calibrated" else None)
    fg, t0 = [], time.perf_counter()
    for _ in range(sc["frames"]):
        r = det.process(src.read())
        if r.ready:
            fg.append(r.foreground)
    ms = 1000 * (time.perf_counter() - t0) / sc["frames"]
    det.alerts.close(sc["frames"])
    truth = [(w.start, w.end) for w in walks]
    return score_events(det.events, truth, sc["frames"], float(np.mean(fg)) if fg else 0.0, ms,
                        (det_name, light_name, scenario))


def run_all(lights=None, scenarios=None, progress=print) -> list[Score]:
    lights = lights or list(LIGHTS)
    scenarios = scenarios or list(SCENARIOS)
    out = []
    for ln in lights:
        prof = calibrate_sim(LIGHTS[ln])
        for sc in scenarios:
            for name, cfg in detectors().items():
                s = run_one(ln, sc, name, cfg, prof)
                out.append(s)
                progress(f"{ln:>9} | {sc:<12} | {name:<15} | false alarms/min {s.false_alarms_per_min:5.2f}"
                         f" | detected {s.detected}/{s.entries} | delay {s.mean_delay_frames}"
                         f" | fragments {s.fragments_per_entry}")
    return out


def threshold_sweep(light_name: str = "near dark", seed: int = 11) -> dict:
    """C3: false alarms vs detection rate as the threshold changes."""
    prof = calibrate_sim(LIGHTS[light_name])
    curves = {"baseline": [], "baseline + blur": [], "calibrated": []}
    for t in (10, 15, 20, 25, 35, 50, 70):
        for name, blur in (("baseline", 0), ("baseline + blur", 5)):
            cfg = DetectorConfig(mode="baseline", fixed_threshold=t, baseline_blur=blur)
            e = run_one(light_name, "empty", name, cfg, None, seed)
            w = run_one(light_name, "walk-through", name, cfg, None, seed)
            curves[name].append({"param": t, "false_alarms_per_min": e.false_alarms_per_min,
                                 "detection_rate": w.detection_rate})
    for k in (2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0):
        cfg = DetectorConfig(k_sigma=k)
        e = run_one(light_name, "empty", "calibrated", cfg, prof, seed)
        w = run_one(light_name, "walk-through", "calibrated", cfg, prof, seed)
        curves["calibrated"].append({"param": k, "false_alarms_per_min": e.false_alarms_per_min,
                                     "detection_rate": w.detection_rate})
    return curves


def ablation(light_name: str = "near dark", seed: int = 11) -> list[dict]:
    """C4: switch off one calibrated stage at a time."""
    prof = calibrate_sim(LIGHTS[light_name])
    variants = {
        "full pipeline": DetectorConfig(),
        "no shading correction": DetectorConfig(use_shading=False),
        "no noise filter": DetectorConfig(use_denoise=False),
        "no defect repair": DetectorConfig(use_defects=False),
        "no stabilisation": DetectorConfig(stabilize=False),
    }
    rows = []
    for name, cfg in variants.items():
        e = run_one(light_name, "empty", name, cfg, prof, seed)
        w = run_one(light_name, "walk-through", name, cfg, prof, seed)
        d = run_one(light_name, "disturbance", name, cfg, prof, seed)
        rows.append({"variant": name, "false_alarms_per_min_empty": e.false_alarms_per_min,
                     "detection_rate": w.detection_rate, "delay_frames": w.mean_delay_frames,
                     "false_alarms_per_min_disturbance": d.false_alarms_per_min})
    return rows


def save(scores: list[Score], path: str, **extra):
    with open(path, "w") as fh:
        json.dump({"scores": [asdict(s) for s in scores], **extra}, fh, indent=2)
