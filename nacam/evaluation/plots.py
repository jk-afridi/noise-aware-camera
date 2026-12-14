"""Charts for the evaluation results (report and poster)."""
from __future__ import annotations

import numpy as np

COLORS = {"baseline": "#8a8f99", "baseline + blur": "#3b3f46", "calibrated": "#e8550c"}


def _clean(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def plot_comparison(scores: list[dict], path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lights = list(dict.fromkeys(s["light"] for s in scores))
    dets = list(dict.fromkeys(s["detector"] for s in scores))
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    x = np.arange(len(lights))
    w = 0.8 / len(dets)

    def val(det, light, scen, key):
        for s in scores:
            if s["detector"] == det and s["light"] == light and s["scenario"] == scen:
                return s[key]
        return np.nan

    panels = [("empty", "false_alarms_per_min", "False alarms per minute, empty room"),
              ("walk-through", "detection_rate", "Detection rate, people walking in"),
              ("disturbance", "false_alarms_per_min", "False alarms per minute, shake + lights")]
    for a, (scen, key, title) in zip(ax, panels):
        for i, d in enumerate(dets):
            v = [val(d, l, scen, key) for l in lights]
            v = [0 if (x_ is None or (isinstance(x_, float) and np.isnan(x_))) else x_ for x_ in v]
            if key == "detection_rate":
                v = [100 * t for t in v]
            bars = a.bar(x + (i - (len(dets) - 1) / 2) * w, v, w * 0.92, color=COLORS.get(d, "#555"), label=d)
            for b, t in zip(bars, v):
                a.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{t:.0f}" if key == "detection_rate" else f"{t:.1f}",
                       ha="center", va="bottom", fontsize=8)
        a.set_xticks(x)
        a.set_xticklabels(lights)
        a.set_title(title, fontsize=10, loc="left")
        if key == "detection_rate":
            a.set_ylim(0, 110)
            a.set_ylabel("%")
        _clean(a)
    ax[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Simulated camera: baseline vs calibrated detector", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_sweep(curves: dict, path: str, light: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, a = plt.subplots(figsize=(6.4, 4.6))
    for name, pts in curves.items():
        fa = [p["false_alarms_per_min"] for p in pts]
        dr = [100 * (p["detection_rate"] or 0) for p in pts]
        a.plot(fa, dr, "o-", color=COLORS.get(name, "#555"), label=name)
        for p, f_, d_ in zip(pts, fa, dr):
            a.annotate(str(p["param"]), (f_, d_), textcoords="offset points", xytext=(4, -10), fontsize=7,
                       color=COLORS.get(name, "#555"))
    a.set_xlabel("false alarms per minute (empty room)")
    a.set_ylabel("detection rate (%)")
    a.set_title(f"Threshold sweep, {light}: up and to the left is better", fontsize=10, loc="left")
    a.set_xscale("symlog", linthresh=0.5)
    a.legend(frameon=False, fontsize=8)
    _clean(a)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
