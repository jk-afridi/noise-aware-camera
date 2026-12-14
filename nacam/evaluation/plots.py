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

    panels = [("empty", "false_alarm_time_pct", "Time in false alarm, empty room (%)"),
              ("walk-through", "detection_rate", "Detection rate, people walking in (%)"),
              ("walk-through", "fragments_per_entry", "Alerts per person (1 is ideal)")]
    for a, (scen, key, title) in zip(ax, panels):
        for i, d in enumerate(dets):
            v = [val(d, l, scen, key) for l in lights]
            v = [0 if (x_ is None or (isinstance(x_, float) and np.isnan(x_))) else x_ for x_ in v]
            if key == "detection_rate":
                v = [100 * t for t in v]
            bars = a.bar(x + (i - (len(dets) - 1) / 2) * w, v, w * 0.92, color=COLORS.get(d, "#555"), label=d)
            for b, t in zip(bars, v):
                a.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{t:.1f}" if key == "fragments_per_entry" else f"{t:.0f}",
                       ha="center", va="bottom", fontsize=8)
        a.set_xticks(x)
        a.set_xticklabels(lights)
        a.set_title(title, fontsize=10, loc="left")
        if key != "fragments_per_entry":
            a.set_ylim(0, 112)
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
        fa = [p["false_alarm_time_pct"] for p in pts]
        dr = [100 * (p["detection_rate"] or 0) for p in pts]
        a.plot(fa, dr, "o-", color=COLORS.get(name, "#555"), label=name)
        for p, f_, d_ in zip(pts, fa, dr):
            a.annotate(str(p["param"]), (f_, d_), textcoords="offset points", xytext=(4, -10), fontsize=7,
                       color=COLORS.get(name, "#555"))
    a.set_xlabel("time in false alarm, empty room (%)")
    a.set_ylabel("detection rate (%)")
    a.set_title(f"Threshold sweep, {light}: up and to the left is better", fontsize=10, loc="left")
    a.set_xscale("symlog", linthresh=1)
    a.set_ylim(-5, 108)
    a.legend(frameon=False, fontsize=8)
    _clean(a)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


VERDICT_COLORS = {"works": "#2e9e5b", "false alarms": "#e8550c", "misses people": "#9aa0aa"}


def plot_grid(rows: list[dict], path: str):
    """C5 robustness grid: one row per condition, one column per setting."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    settings = list(dict.fromkeys(r["setting"] for r in rows))
    conds = list(dict.fromkeys((r["camera"], r["contrast"], r["light"]) for r in rows))
    cell = {(r["camera"], r["contrast"], r["light"], r["setting"]): r for r in rows}
    fig, ax = plt.subplots(figsize=(1.6 * len(settings) + 3.6, 0.42 * len(conds) + 1.6))
    for i, c in enumerate(conds):
        for j, s in enumerate(settings):
            r = cell[(*c, s)]
            ax.add_patch(plt.Rectangle((j, i), 0.94, 0.88, color=VERDICT_COLORS[r["verdict"]]))
            txt = {"works": "works", "false alarms": "false alarms", "misses people": "misses"}[r["verdict"]]
            ax.text(j + 0.47, i + 0.47, txt, ha="center", va="center", fontsize=8, color="white")
    ax.set_xlim(0, len(settings))
    ax.set_ylim(len(conds), 0)
    ax.set_xticks([j + 0.47 for j in range(len(settings))])
    ax.set_xticklabels(settings, fontsize=8)
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.44 for i in range(len(conds))])
    ax.set_yticklabels([f"{c[0]}, {c[1]}, {c[2]}" for c in conds], fontsize=8)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    wins = {s: sum(cell[(*c, s)]["verdict"] == "works" for c in conds) for s in settings}
    for j, s in enumerate(settings):
        ax.text(j + 0.47, len(conds) + 0.35, f"{wins[s]}/{len(conds)}", ha="center", va="top",
                fontsize=9, fontweight="bold")
    ax.set_ylim(len(conds) + 0.8, 0)
    ax.legend(handles=[Patch(color=v, label=k) for k, v in VERDICT_COLORS.items()],
              loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8)
    fig.suptitle("One setting for every camera, light level and contrast?", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
