"""Calibration report figure: the four results of Module A on one page."""
from __future__ import annotations

import numpy as np

from .profile import CalibrationProfile

INK, ACC, MUTE = "#111111", "#e8550c", "#8a8f99"


def plot_report(profile: CalibrationProfile, details: dict | None, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(11, 8.2))
    s = profile.summary()
    fig.suptitle(f"Calibration report: {profile.name}   ({profile.created})", fontsize=13, x=0.02, ha="left")

    # A2 noise histogram + fitted models
    a = ax[0, 0]
    if details and details.get("noise_report") is not None:
        rep = details["noise_report"]
        e = rep.bin_edges
        c = (e[:-1] + e[1:]) / 2
        a.bar(c, rep.density, width=e[1] - e[0], color="#d9dbe0", label="flat-patch histogram")
        z = np.linspace(e[0], e[-1], 400)
        for f, col in zip(rep.fits[:3], (ACC, INK, MUTE)):
            a.plot(z, f.pdf(z), color=col, lw=2 if col == ACC else 1.2,
                   label=f"{f.model} (fit error {f.error:.3f})")
        a.legend(fontsize=8, frameon=False)
    elif profile.noise_model in ("gaussian",):
        from ..dip.noise import PDFS
        m, sg = profile.noise_params["mean"], profile.noise_params["sigma"]
        z = np.linspace(m - 4 * sg, m + 4 * sg, 300)
        a.plot(z, PDFS["gaussian"](z, m, sg), color=ACC, lw=2, label="fitted PDF (histogram not stored)")
        a.legend(fontsize=8, frameon=False)
    a.set_title(f"Noise model: {s['noise_model']}  (A2, Lectures 10-11)", fontsize=10, loc="left")
    a.set_xlabel("intensity in a flat patch")

    # A3 sigma vs intensity
    a = ax[0, 1]
    if details and details.get("curve") is not None:
        cv = details["curve"]
        a.scatter(cv["levels"], np.sqrt(cv["var"]), s=8, color=MUTE, label="measured (per level)")
    i = np.arange(256)
    a.plot(i, np.sqrt(profile.var_fit[0] + profile.var_fit[1] * i), color=MUTE, lw=1, ls=":",
           label=f"textbook line: var = {profile.var_fit[0]:.1f} + {profile.var_fit[1]:.3f} I")
    a.plot(i, profile.sigma_lut, color=ACC, lw=2, label="used by the detector (measured)")
    if profile.sigma_lut_filtered is not None:
        a.plot(i, profile.sigma_lut_filtered, color=INK, lw=1.2, ls="--",
               label=f"after {profile.denoise} filter")
    a.set_ylim(bottom=0)
    a.legend(fontsize=8, frameon=False)
    a.set_title("Noise vs brightness sigma(I)  (A3, Lecture 4)", fontsize=10, loc="left")
    a.set_xlabel("mean intensity I")
    a.set_ylabel("noise std (grey levels)")

    # A5 shading
    a = ax[1, 0]
    im = a.imshow(profile.shading, cmap="magma", vmin=0.4, vmax=1)
    fig.colorbar(im, ax=a, fraction=0.035)
    if len(profile.hot_pixels):
        a.scatter(profile.hot_pixels[:, 1], profile.hot_pixels[:, 0], s=6, c="#00d0ff", label="hot")
    if len(profile.dead_pixels):
        a.scatter(profile.dead_pixels[:, 1], profile.dead_pixels[:, 0], s=6, c="#7cff7c", label="dead")
    if len(profile.hot_pixels) or len(profile.dead_pixels):
        a.legend(fontsize=8, loc="lower right")
    a.set_title(f"Shading h(x,y): corners {s['corner_falloff_percent']}% darker; "
                f"{s['hot_pixels']} hot, {s['dead_pixels']} dead  (A5-A6)", fontsize=10, loc="left")
    a.axis("off")

    # A4 averaging
    a = ax[1, 1]
    if profile.averaging:
        ks = np.array(sorted(profile.averaging))
        m = np.array([profile.averaging[k] for k in ks])
        a.loglog(ks, m, "o", color=ACC, label="measured")
        a.loglog(ks, m[0] / np.sqrt(ks), color=INK, lw=1, label="theory  sigma / sqrt(K)")
        a.set_xticks(ks)
        a.set_xticklabels([str(k) for k in ks])
        a.legend(fontsize=8, frameon=False)
    a.set_title("Averaging K frames  (A4, Lecture 6)", fontsize=10, loc="left")
    a.set_xlabel("frames averaged K")
    a.set_ylabel("remaining noise std")

    for a in ax.ravel():
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)
