"""Module C: compare the baseline and calibrated detectors with numbers.

Each experiment replays the *same* simulated video (same seed) through every
detector, so the comparison is fair and exactly repeatable. The same metric
code also scores real recordings when a ground-truth CSV is supplied.

Metrics
* false alarms: alert events that start while nobody is there;
* time in false alarm: % of person-free frames with an alert active
  (an alarm stuck on for minutes is one event but nearly 100 % of the time);
* detection rate: entries during which an alert starts (a stuck alarm does
  not count as detecting anyone);
* delay: frames from an entry's start to its alert;
* fragments: alerts per detected entry (1.0 is ideal);
* false foreground: % of pixels flagged as motion.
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


def make_walks(n: int, first: int = 60, every: int = 150, length: int = 70,
               shade: float = 0.28) -> list[Walk]:
    return [Walk(first + every * i, first + every * i + length,
                 0.04 if i % 2 == 0 else 0.96, 0.96 if i % 2 == 0 else 0.04, shade) for i in range(n)]


SCENARIOS = {
    "empty": dict(frames=1800, walks=0),                                     # 2 minutes
    "walk-through": dict(frames=60 + 150 * 10, walks=10),
    "disturbance": dict(frames=60 + 150 * 6, walks=6,
                        shake=[(300, 330, 3.0), (700, 720, 4.0)], switch=True),
}


def calibrate_sim(light: float, seed: int = 1, n_static: int = 64, **camera) -> "CalibrationProfile":  # noqa: F821
    """Run Module A on the simulator, as a user would with the real camera."""
    cam = SimCamera(SimConfig(light=light, seed=seed, **camera))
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
    false_alarm_time_pct: float
    detection_rate: float | None
    mean_delay_frames: float | None
    fragments_per_entry: float | None
    false_foreground_pct: float
    ms_per_frame: float


def score_events(events, truth_intervals, n_frames, fg_mean, ms, names,
                 lead: int = 5, tail: int = 15) -> Score:
    """Match alert events with ground-truth intervals [(start, end), ...].

    * An entry counts as detected only if an alert *starts* during it (from
      ``lead`` frames before it to its end). An alarm already stuck on from
      earlier does not count: it did not react to the person.
    * A false alarm is an alert that starts outside every entry window.
    * Time in false alarm: % of person-free frames (entry +/- margins
      excluded) during which an alert is active. This catches an alarm
      that stays on for minutes, which counts as only one event.
    """
    det_name, light, scen = names
    ev = [(e.start, e.end if e.end is not None else n_frames) for e in events]
    windows = [(g0 - lead, g1) for g0, g1 in truth_intervals]
    starts_in = lambda e, w: w[0] <= e[0] <= w[1]
    false = [e for e in ev if not any(w[0] <= e[0] <= w[1] + tail for w in windows)]
    detected, delays, frags = 0, [], []
    for (g0, _), w in zip(truth_intervals, windows):
        hits = [e for e in ev if starts_in(e, w)]
        if hits:
            detected += 1
            delays.append(max(0, min(h[0] for h in hits) - g0))
            frags.append(len(hits))
    active = np.zeros(n_frames, dtype=bool)
    for a, b in ev:
        active[max(a, 0):b + 1] = True
    person = np.zeros(n_frames, dtype=bool)
    for g0, g1 in truth_intervals:
        person[max(g0 - lead, 0):g1 + tail] = True
    empty = ~person
    fa_time = 100 * float(active[empty].mean()) if empty.any() else 0.0
    minutes = n_frames / FPS / 60
    n = len(truth_intervals)
    return Score(det_name, light, scen, round(minutes, 2), n, detected, len(false),
                 round(len(false) / minutes, 2), round(fa_time, 1),
                 round(detected / n, 3) if n else None,
                 round(float(np.mean(delays)), 1) if delays else None,
                 round(float(np.mean(frags)), 2) if frags else None,
                 round(100 * fg_mean, 4), round(ms, 2))


_PROFILES: dict = {}


def _profile(light_name):
    if light_name not in _PROFILES:
        _PROFILES[light_name] = calibrate_sim(LIGHTS[light_name])
    return _PROFILES[light_name]


def run_one(light_name: str, scenario: str, det_name: str, cfg: DetectorConfig,
            profile=None, seed: int = 11) -> Score:
    light = LIGHTS[light_name]
    sc = SCENARIOS[scenario]
    walks = make_walks(sc["walks"])
    changes = []
    if sc.get("switch"):
        changes = [(450, light * 0.6), (800, light)]       # lights dimmed, then restored
    cam = SimCamera(SimConfig(light=light, seed=seed, walks=walks, shake=sc.get("shake", []),
                              light_changes=changes))
    src = SimSource(cam)
    if cfg.mode == "calibrated" and profile is None:
        profile = _profile(light_name)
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


def _task(args):
    return run_one(*args)


def _pool_map(tasks, progress=None):
    """Run tasks on every CPU core; results keep the task order."""
    import multiprocessing as mp
    out = []
    with mp.get_context("fork").Pool(min(len(tasks), mp.cpu_count())) as pool:
        for s in pool.imap(_task, tasks):
            out.append(s)
            if progress:
                progress(s)
    return out


def _line(s: Score) -> str:
    return (f"{s.light:>9} | {s.scenario:<12} | {s.detector:<22} | false alarms {s.false_alarms}"
            f" | time in false alarm {s.false_alarm_time_pct:5.1f}% | detected {s.detected}/{s.entries}"
            f" | delay {s.mean_delay_frames} | fragments {s.fragments_per_entry}")


def run_all(lights=None, scenarios=None, progress=print) -> list[Score]:
    lights = lights or list(LIGHTS)
    scenarios = scenarios or list(SCENARIOS)
    tasks = [(ln, sc, name, cfg) for ln in lights for sc in scenarios
             for name, cfg in detectors().items()]
    return _pool_map(tasks, lambda s: progress(_line(s)))


def threshold_sweep(light_name: str = "near dark", seed: int = 11) -> dict:
    """C3: time in false alarm vs detection rate as the threshold changes."""
    tasks, keys = [], []
    for t in (10, 15, 20, 25, 35, 50, 70):
        for name, blur in (("baseline", 0), ("baseline + blur", 5)):
            cfg = DetectorConfig(mode="baseline", fixed_threshold=t, baseline_blur=blur)
            keys.append((name, t))
            tasks += [(light_name, "empty", name, cfg, None, seed),
                      (light_name, "walk-through", name, cfg, None, seed)]
    for k in (2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0):
        keys.append(("calibrated", k))
        cfg = DetectorConfig(k_sigma=k)
        tasks += [(light_name, "empty", "calibrated", cfg, None, seed),
                  (light_name, "walk-through", "calibrated", cfg, None, seed)]
    res = _pool_map(tasks)
    curves = {"baseline": [], "baseline + blur": [], "calibrated": []}
    for i, (name, param) in enumerate(keys):
        e, w = res[2 * i], res[2 * i + 1]
        curves[name].append({"param": param, "false_alarm_time_pct": e.false_alarm_time_pct,
                             "false_alarms_per_min": e.false_alarms_per_min,
                             "detection_rate": w.detection_rate})
    return curves


def ablation(light_name: str = "near dark", seed: int = 11) -> list[dict]:
    """C4: switch off one calibrated stage at a time."""
    variants = {
        "full pipeline": DetectorConfig(),
        "no shading correction": DetectorConfig(use_shading=False),
        "no noise filter": DetectorConfig(use_denoise=False),
        "no defect repair": DetectorConfig(use_defects=False),
        "no stabilisation": DetectorConfig(stabilize=False),
    }
    tasks = [(light_name, sc, name, cfg, None, seed)
             for name, cfg in variants.items() for sc in ("empty", "walk-through", "disturbance")]
    res = _pool_map(tasks)
    rows = []
    for i, name in enumerate(variants):
        e, w, d = res[3 * i:3 * i + 3]
        rows.append({"variant": name, "false_alarm_time_pct_empty": e.false_alarm_time_pct,
                     "false_alarms_empty": e.false_alarms,
                     "detection_rate": w.detection_rate, "delay_frames": w.mean_delay_frames,
                     "fragments": w.fragments_per_entry,
                     "false_alarms_disturbance": d.false_alarms})
    return rows


# --------------------------------------------------------------------------
# C5: robustness grid - one setting across cameras, lighting and contrast
# --------------------------------------------------------------------------

CAMERAS = {"standard camera": {}, "noisier camera": {"read_noise": 3.2, "shot_k": 0.36}}
CONTRASTS = {"dark clothing": 0.28, "low contrast": 0.43}   # wall reflectance is about 0.52


def grid_conditions():
    return [(cam, con, light) for cam in CAMERAS for con in CONTRASTS for light in LIGHTS]


def grid_settings():
    out = {f"fixed T={t}, blur": DetectorConfig(mode="baseline", fixed_threshold=t, baseline_blur=5)
           for t in (8, 15, 25, 40)}
    out["calibrated k=2.5"] = DetectorConfig(mode="calibrated", k_sigma=2.5)
    return out


def _grid_task(args):
    cam_name, con_name, light_name, set_name, cfg, scenario, seed = args
    light = LIGHTS[light_name]
    camera = CAMERAS[cam_name]
    n_walks = 0 if scenario == "empty" else 6
    walks = make_walks(n_walks, shade=CONTRASTS[con_name])
    frames = 900 if scenario == "empty" else 60 + 150 * n_walks
    src = SimSource(SimCamera(SimConfig(light=light, seed=seed, walks=walks, **camera)))
    prof = calibrate_sim(light, **camera) if cfg.mode == "calibrated" else None
    det = Detector(cfg, prof)
    fg = []
    for _ in range(frames):
        r = det.process(src.read())
        if r.ready:
            fg.append(r.foreground)
    det.alerts.close(frames)
    sc = score_events(det.events, [(w.start, w.end) for w in walks], frames,
                      float(np.mean(fg)) if fg else 0.0, 0, (set_name, light_name, scenario))
    return (cam_name, con_name, light_name, set_name, scenario, sc)


def verdict(empty: Score, walk: Score) -> str:
    if empty.false_alarms > 0 or empty.false_alarm_time_pct > 1 or walk.false_alarm_time_pct > 5:
        return "false alarms"
    if (walk.detection_rate or 0) >= 0.99:
        return "works"
    return "misses people"


def robustness_grid(seed: int = 11, progress=print) -> list[dict]:
    """C5: does one setting work for every camera, light level and contrast?"""
    import multiprocessing as mp
    settings = grid_settings()
    tasks = [(c, k, l, n, cfg, sc, seed) for c, k, l in grid_conditions()
             for n, cfg in settings.items() for sc in ("empty", "walk-through")]
    res = {}
    with mp.get_context("fork").Pool(mp.cpu_count()) as pool:
        for c, k, l, n, sc, s in pool.imap(_grid_task, tasks):
            res[(c, k, l, n, sc)] = s
    rows = []
    for c, k, l in grid_conditions():
        for n in settings:
            e, w = res[(c, k, l, n, "empty")], res[(c, k, l, n, "walk-through")]
            v = verdict(e, w)
            rows.append({"camera": c, "contrast": k, "light": l, "setting": n, "verdict": v,
                         "false_alarm_time_pct": e.false_alarm_time_pct, "false_alarms": e.false_alarms,
                         "detection_rate": w.detection_rate, "delay_frames": w.mean_delay_frames})
        progress(f"{c:>15} | {k:<13} | {l:>9} | " + "  ".join(
            f"{r['setting'].split(',')[0]}: {r['verdict']}" for r in rows[-len(settings):]))
    return rows


def save(scores: list[Score], path: str, **extra):
    with open(path, "w") as fh:
        json.dump({"scores": [asdict(s) for s in scores], **extra}, fh, indent=2)
