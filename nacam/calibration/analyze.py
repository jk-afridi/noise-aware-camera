"""Module A: turn captured frame stacks into a calibration profile.

Three stacks are used, each a few seconds of video:
* dark stack   - lens covered: reveals hot pixels and the noise floor;
* flat stack   - an evenly lit white card: reveals shading (vignetting),
                 dead pixels, and gives a flat patch for noise-model fitting;
* static stack - the real scene with nothing moving: gives the noise
                 standard deviation at every brightness, sigma(I), for the
                 lighting and gain the detector will actually run in.
"""
from __future__ import annotations

import numpy as np

from ..dip import filters, noise
from ..detection.stages import correct_shading, denoise, repair_defects
from .profile import CalibrationProfile


def robust_std(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def temporal_stats(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel mean and standard deviation across the frames of a stack."""
    s = np.asarray(stack, dtype=np.float64)
    return s.mean(axis=0), s.std(axis=0, ddof=1)


def noise_vs_intensity(mean: np.ndarray, std: np.ndarray, valid: np.ndarray | None = None,
                       min_count: int = 40) -> dict:
    """A3: noise variance against mean intensity, and the straight-line fit
    var(I) = a + b * I  (a = noise floor, b = signal-dependent part).

    Intensities near 0 and 255 are excluded because clipping hides noise there.
    """
    lvl = np.rint(mean).astype(np.intp)
    var = std**2
    ok = (lvl >= 4) & (lvl <= 250)
    if valid is not None:
        ok &= valid
    levels, counts, vbin = [], [], []
    for i in np.unique(lvl[ok]):
        v = var[ok & (lvl == i)]
        if v.size >= min_count:
            # median: pixels on object edges flicker and would inflate a mean
            levels.append(i); counts.append(v.size); vbin.append(float(np.median(v)))
    levels, counts, vbin = map(np.asarray, (levels, counts, vbin))
    # a level closer than 2.5 sigma to 0 or 255 is clipped: its noise is hidden
    sd = np.sqrt(vbin)
    unclipped = (levels - 2.5 * sd > 0) & (levels + 2.5 * sd < 255)
    if unclipped.sum() >= 3:
        levels, counts, vbin = levels[unclipped], counts[unclipped], vbin[unclipped]
    if len(levels) >= 2:
        w = np.sqrt(counts)
        A = np.stack([np.ones_like(levels, dtype=np.float64), levels.astype(np.float64)], axis=1)
        a, b = np.linalg.lstsq(A * w[:, None], vbin * w, rcond=None)[0]
    elif len(levels) == 1:
        a, b = float(vbin[0]), 0.0
    else:
        a, b = float(np.median(var)), 0.0
    b = max(float(b), 0.0)
    a = max(float(a), 0.25)
    return {"levels": levels, "var": vbin, "counts": counts, "a": a, "b": b}


def sigma_lut_from_fit(a: float, b: float) -> np.ndarray:
    return np.sqrt(a + b * np.arange(256, dtype=np.float64)).astype(np.float32)


def sigma_lut_measured(curve: dict, min_sigma: float = 0.5) -> np.ndarray:
    """sigma(I) from the measured points themselves, smoothed across levels.

    Real webcams process their images (gamma, internal denoising), so their
    noise does not follow the textbook straight line var = a + b*I. Where
    enough levels were measured, the measured curve is used; levels outside
    the measured range take the nearest measured value.
    """
    lv, var = curve["levels"], curve["var"]
    if len(lv) < 8:
        return sigma_lut_from_fit(curve["a"], curve["b"])
    sd = np.sqrt(var)
    k = 15                                     # running median over 15 levels
    pad = np.pad(sd, k // 2, mode="edge")
    smooth = np.array([np.median(pad[i:i + k]) for i in range(len(sd))])
    lut = np.interp(np.arange(256), lv, smooth)  # flat beyond the measured ends
    return np.maximum(lut, min_sigma).astype(np.float32)


def shading_map(flat_stack: np.ndarray, k: int = 15, return_gradient: bool = False):
    """A5: lens shading (vignetting) h(x, y), scaled so its brightest point is 1.

    Vignetting is radially symmetric about the image centre, so a radial
    surface is fitted to the mean flat frame by least squares:
        h = c0 + c2 r^2 + c4 r^4
    A white card under a ceiling lamp is also brighter on one side. That
    tilt is a lighting problem, not a lens property, so it is fitted
    separately (terms in x and y) and left out of h; its size is returned
    as a warning when ``return_gradient`` is True.
    """
    flat = np.asarray(flat_stack, dtype=np.float32).mean(axis=0)
    flat = filters.median(flat, 5)               # remove defects and noise spikes
    h, w = flat.shape
    ys, xs = np.mgrid[0:h:4, 0:w:4]
    x = (xs - w / 2) / (w / 2)
    y = (ys - h / 2) / (h / 2)
    r2 = x * x + y * y
    design = np.stack([np.ones_like(x), r2, r2 * r2, x, y, x * y], -1).reshape(-1, 6)
    coef, *_ = np.linalg.lstsq(design, flat[ys, xs].ravel(), rcond=None)
    yy, xx = np.mgrid[0:h, 0:w]
    R2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    radial = coef[0] + coef[1] * R2 + coef[2] * R2 * R2
    hmap = np.clip(radial / max(radial.max(), 1e-6), 0.05, 1.0).astype(np.float32)
    if return_gradient:
        tilt = 100 * (abs(coef[3]) + abs(coef[4])) / max(abs(coef[0]), 1e-6)
        return hmap, float(tilt)
    return hmap


def defect_pixels(dark_stack: np.ndarray | None, flat_stack: np.ndarray,
                  shading: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A6: hot pixels (bright in the dark) and dead pixels (dark on the flat card)."""
    h, w = shading.shape
    if dark_stack is not None and len(dark_stack):
        dark = np.asarray(dark_stack, dtype=np.float32).mean(axis=0)
        thr = np.median(dark) + max(12.0, 8 * robust_std(dark))
        hot = np.argwhere(dark > thr)
    else:
        hot = np.zeros((0, 2), dtype=np.intp)
    flat = np.asarray(flat_stack, dtype=np.float32).mean(axis=0) / shading
    dead = np.argwhere(flat < 0.4 * np.median(flat))
    return hot.astype(np.int32), dead.astype(np.int32)


def flat_patch(flat_stack: np.ndarray, defects: np.ndarray, frac: float = 0.25) -> np.ndarray:
    """Central patch of one flat frame (shading is nearly 1 there), defects removed."""
    f = np.asarray(flat_stack[0], dtype=np.float32)
    h, w = f.shape
    ph, pw = int(h * frac), int(w * frac)
    y0, x0 = (h - ph) // 2, (w - pw) // 2
    keep = np.ones_like(f, dtype=bool)
    if len(defects):
        keep[defects[:, 0], defects[:, 1]] = False
    return f[y0:y0 + ph, x0:x0 + pw][keep[y0:y0 + ph, x0:x0 + pw]]


def choose_filter(report: noise.NoiseReport) -> str:
    """B7 choice, following Lecture 11:
    * impulse (salt-and-pepper) noise -> adaptive median filter;
    * Gaussian, uniform or Erlang noise -> arithmetic mean filter, which the
      notes recommend for these and which best averages out noise over
      person-sized regions. (The adaptive local filter keeps edges sharper,
      but in our near-dark tests it smoothed too little and missed people:
      use build_profile(denoise_method="adaptive_local") to try it.)
    """
    return "adaptive_median" if report.has_impulse else "mean"


def filtered_sigma_lut(static_stack: np.ndarray, method: str, sigma_lut: np.ndarray,
                       shading: np.ndarray, defects: np.ndarray, max_frames: int = 24) -> np.ndarray:
    """Noise std that remains after the chosen filter, per raw intensity.

    The static stack is pushed through the same stages as live frames
    (repair, shading correction, filter); the temporal std of the result
    is compared with the unfiltered std. The 90th percentile of that ratio in
    each intensity bin keeps the threshold on the safe side.
    """
    raw = np.asarray(static_stack[:max_frames], dtype=np.float32)
    mean_raw = raw.mean(axis=0)
    nv = (sigma_lut[np.clip(np.rint(mean_raw), 0, 255).astype(np.intp)] / shading) ** 2
    out = []
    for f in raw:
        g = correct_shading(repair_defects(f, defects), shading)
        out.append(denoise(g, method, nv) * shading)     # back to raw-equivalent units
    out = np.stack(out)
    s_f = out.std(axis=0, ddof=1)
    s_u = np.stack([repair_defects(f, defects) for f in raw]).std(axis=0, ddof=1)
    ratio = s_f / np.maximum(s_u, 1e-3)
    lvl = np.rint(mean_raw).astype(np.intp)
    glob = float(np.percentile(ratio, 90))
    r = np.full(256, glob, dtype=np.float64)
    for i in np.unique(lvl):
        sel = ratio[lvl == i]
        if sel.size >= 40:
            r[i] = np.percentile(sel, 90)
    r = np.convolve(np.pad(r, 4, mode="edge"), np.ones(9) / 9, mode="valid")  # smooth across levels
    return (sigma_lut * np.clip(r, 0.05, 1.0)).astype(np.float32)


def averaging_experiment(static_stack: np.ndarray) -> dict[int, float]:
    """A4: noise left after averaging K frames, measured against an
    independent reference made from the second half of the stack."""
    s = np.asarray(static_stack, dtype=np.float64)
    # Lecture 6: averaging only helps when frames are registered. A webcam's
    # auto-exposure or light flicker shifts the whole frame's brightness, so
    # each frame's mean is aligned first; the size of that drift is reported.
    means = s.mean(axis=(1, 2))
    s = s - (means - means.mean())[:, None, None]
    n = len(s)
    ref = s[n // 2:].mean(axis=0)
    nref = n - n // 2
    var1 = None
    out = {}
    k = 1
    while k <= n // 2:
        d = s[:k].mean(axis=0) - ref
        v = d.var()
        if var1 is None:
            var1 = (v) / (1 + 1 / nref)                     # single-frame variance
        out[k] = float(np.sqrt(max(v - var1 / nref, 1e-9)))
        k *= 2
    return out


def build_profile(name: str, flat_stack: np.ndarray, static_stack: np.ndarray,
                  dark_stack: np.ndarray | None = None, denoise_method: str | None = None
                  ) -> tuple[CalibrationProfile, dict]:
    """Run all of Module A and return (profile, details for plotting)."""
    flat_stack = np.asarray(flat_stack, dtype=np.float32)
    static_stack = np.asarray(static_stack, dtype=np.float32)
    shading, tilt = shading_map(flat_stack, return_gradient=True)
    hot, dead = defect_pixels(dark_stack, flat_stack, shading)
    defects = np.concatenate([hot, dead]) if len(hot) + len(dead) else np.zeros((0, 2), np.int32)

    # A2: noise samples = one flat frame minus the mean flat frame, around the
    # patch's mean level. Subtracting the mean removes the card's texture and
    # the shading, which a single-frame patch would mistake for noise.
    resid = flat_stack[0] - flat_stack.mean(axis=0)
    patch_level = float(np.mean(flat_patch(flat_stack, defects)))
    keep = np.ones(resid.shape, dtype=bool)
    if len(defects):
        keep[defects[:, 0], defects[:, 1]] = False
    n_fr = len(flat_stack)
    scale = np.sqrt(n_fr / (n_fr - 1)) if n_fr > 1 else 1.0   # the mean shares this frame's noise
    rep = noise.estimate(patch_level + scale * resid[keep])

    valid = np.ones(shading.shape, dtype=bool)
    if len(defects):
        valid[defects[:, 0], defects[:, 1]] = False
    mean, std = temporal_stats(static_stack)
    curve = noise_vs_intensity(mean, std, valid)
    lut = sigma_lut_measured(curve)

    method = denoise_method or choose_filter(rep)
    lut_f = filtered_sigma_lut(static_stack, method, lut, shading, defects) if method != "none" else None
    avg = averaging_experiment(static_stack) if len(static_stack) >= 4 else {}
    drift = float(np.ptp(static_stack.mean(axis=(1, 2))))

    prof = CalibrationProfile(
        name=name, width=shading.shape[1], height=shading.shape[0],
        sigma_lut=lut, var_fit=(curve["a"], curve["b"]),
        noise_model=rep.best.model, noise_params={k: float(v) for k, v in rep.best.params.items()},
        noise_fit_error=rep.best.error, impulse_fraction=rep.impulse_fraction,
        shading=shading, hot_pixels=hot, dead_pixels=dead,
        denoise=method, sigma_lut_filtered=lut_f, averaging=avg,
        notes=f"brightness drift during still-scene capture: {drift:.2f} grey levels; "
              f"uneven light on the white card: {tilt:.0f}% side to side"
              + (" (redo the white step with the paper over the lens, facing a bright wall)" if tilt > 15 else ""))
    details = {"noise_report": rep, "curve": curve, "mean": mean, "std": std}
    return prof, details
