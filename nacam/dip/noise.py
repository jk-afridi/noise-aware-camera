"""Noise models, noise generation and noise parameter estimation
(Lectures 10 and 11).

Degradation model (noise only): g(x, y) = f(x, y) + eta(x, y).

The six probability density functions from the notes are implemented, with
their mean and variance, a generator for each, and the estimation method of
Lecture 11: take a patch of nearly constant intensity, compute its histogram,
mean and variance, fit every model by its moments, and keep the model whose
PDF matches the histogram best.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ._util import as_float

SQRT2PI = math.sqrt(2 * math.pi)


# --------------------------------------------------------------------------
# Probability density functions
# --------------------------------------------------------------------------

def pdf_gaussian(z, mean, sigma):
    z = np.asarray(z, dtype=np.float64)
    return np.exp(-((z - mean) ** 2) / (2 * sigma**2)) / (SQRT2PI * sigma)


def pdf_rayleigh(z, a, b):
    z = np.asarray(z, dtype=np.float64)
    d = z - a
    return np.where(d >= 0, (2 / b) * d * np.exp(-(d**2) / b), 0.0)


def pdf_erlang(z, a, b):
    """Erlang (gamma): a^b z^(b-1) e^(-az) / (b-1)!  for z >= 0."""
    z = np.asarray(z, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = b * math.log(a) + (b - 1) * np.log(np.maximum(z, 1e-300)) - a * z - math.lgamma(b)
    return np.where(z >= 0, np.exp(logp), 0.0)


def pdf_exponential(z, a):
    z = np.asarray(z, dtype=np.float64)
    return np.where(z >= 0, a * np.exp(-a * z), 0.0)


def pdf_uniform(z, a, b):
    z = np.asarray(z, dtype=np.float64)
    return np.where((z >= a) & (z <= b), 1.0 / (b - a), 0.0)


PDFS = {
    "gaussian": pdf_gaussian,
    "rayleigh": pdf_rayleigh,
    "erlang": pdf_erlang,
    "exponential": pdf_exponential,
    "uniform": pdf_uniform,
}


def theoretical_moments(model: str, **p) -> tuple[float, float]:
    """(mean, variance) of each model, as tabulated in Lecture 10."""
    if model == "gaussian":
        return p["mean"], p["sigma"] ** 2
    if model == "rayleigh":
        return p["a"] + math.sqrt(math.pi * p["b"] / 4), p["b"] * (4 - math.pi) / 4
    if model == "erlang":
        return p["b"] / p["a"], p["b"] / p["a"] ** 2
    if model == "exponential":
        return 1 / p["a"], 1 / p["a"] ** 2
    if model == "uniform":
        return (p["a"] + p["b"]) / 2, (p["b"] - p["a"]) ** 2 / 12
    raise ValueError(model)


# --------------------------------------------------------------------------
# Generators
# --------------------------------------------------------------------------

def generate(model: str, shape, rng: np.random.Generator, **p) -> np.ndarray:
    """Draw noise samples eta from one of the models."""
    u = rng.random(shape)
    if model == "gaussian":
        return rng.normal(p.get("mean", 0.0), p["sigma"], shape)
    if model == "rayleigh":
        return p.get("a", 0.0) + np.sqrt(-p["b"] * np.log(1 - u))
    if model == "erlang":
        b = int(p["b"])
        return sum(-np.log(1 - rng.random(shape)) for _ in range(b)) / p["a"]
    if model == "exponential":
        return -np.log(1 - u) / p["a"]
    if model == "uniform":
        return p["a"] + (p["b"] - p["a"]) * u
    raise ValueError(model)


def add_salt_pepper(img: np.ndarray, pa: float, pb: float, rng: np.random.Generator,
                    a: float = 0.0, b: float = 255.0) -> np.ndarray:
    """Impulse noise: value a (pepper) with probability Pa, b (salt) with Pb."""
    out = as_float(img).copy()
    u = rng.random(out.shape)
    out[u < pa] = a
    out[u > 1 - pb] = b
    return out


# --------------------------------------------------------------------------
# Estimation from a flat patch (Lecture 11)
# --------------------------------------------------------------------------

@dataclass
class ModelFit:
    model: str
    params: dict
    error: float  # total-variation distance between histogram and PDF, 0..1

    def pdf(self, z):
        return PDFS[self.model](z, **self.params)


@dataclass
class NoiseReport:
    mean: float
    var: float
    std: float
    impulse_fraction: float
    fits: list[ModelFit] = field(default_factory=list)
    bin_edges: np.ndarray | None = None
    density: np.ndarray | None = None

    @property
    def best(self) -> ModelFit:
        return self.fits[0]

    @property
    def has_impulse(self) -> bool:
        return self.impulse_fraction > 0.002


def moment_fits(mean: float, std: float, nonneg: bool) -> dict[str, dict]:
    """Fit each model's parameters from the sample mean and std."""
    var = std**2
    fits = {"gaussian": {"mean": mean, "sigma": max(std, 1e-6)}}
    b = 4 * var / (4 - math.pi)
    if b > 0:
        fits["rayleigh"] = {"a": mean - math.sqrt(math.pi * b / 4), "b": b}
    if nonneg and mean > 0 and var > 0:
        a = mean / var
        fits["erlang"] = {"a": a, "b": max(1, round(mean**2 / var))}
        fits["exponential"] = {"a": 1.0 / mean}
    if std > 0:
        fits["uniform"] = {"a": mean - math.sqrt(3) * std, "b": mean + math.sqrt(3) * std}
    return fits


def estimate(samples: np.ndarray, bins: int | None = None) -> NoiseReport:
    """Estimate the noise model from samples of a flat region (or residuals).

    Impulse pixels (far outliers) are counted first and excluded, so a few
    hot pixels do not distort the fit of the main noise distribution.
    """
    x = np.asarray(samples, dtype=np.float64).ravel()
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med))
    spread = max(mad, 1e-6)
    # 15 robust standard deviations: far beyond any tail of the six models,
    # so only true impulses (stuck or saturated pixels) are excluded
    impulse = np.abs(x - med) > 15 * spread
    core = x[~impulse] if (~impulse).sum() > 10 else x
    mean, std = float(core.mean()), float(core.std())

    lo, hi = np.percentile(core, [0.05, 99.95])
    if hi <= lo:
        hi = lo + 1
    nb = bins or int(np.clip(np.sqrt(core.size), 20, 80))
    if np.allclose(core, np.rint(core)):
        # 8-bit data: bins must be whole grey levels, centred on integers,
        # otherwise some bins catch no level at all and the histogram is spiky
        width = max(1, int(np.ceil((hi - lo) / nb)))
        lo = np.floor(lo) - 0.5
        nb = max(1, int(np.ceil((hi + 0.5 - lo) / width)))
        hi = lo + nb * width
    dens, edges = np.histogram(core, bins=nb, range=(lo, hi), density=True)
    width = edges[1] - edges[0]
    centers = (edges[:-1] + edges[1:]) / 2

    fits = []
    for model, params in moment_fits(mean, std, nonneg=bool(core.min() >= 0)).items():
        p = PDFS[model](centers, **params)
        err = 0.5 * float(np.sum(np.abs(dens - p)) * width)
        fits.append(ModelFit(model, params, err))
    fits.sort(key=lambda f: f.error)
    return NoiseReport(mean, std**2, std, float(impulse.mean()), fits, edges, dens)
