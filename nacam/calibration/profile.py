"""The calibration profile: everything Module A measures about a camera,
saved to one .npz file and loaded by the detector."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class CalibrationProfile:
    name: str
    width: int
    height: int
    sigma_lut: np.ndarray            # (256,) noise std at each raw intensity, unfiltered
    var_fit: tuple[float, float]     # var(I) = a + b * I
    noise_model: str
    noise_params: dict
    noise_fit_error: float
    impulse_fraction: float
    shading: np.ndarray              # (H, W) shading map h(x, y), max 1
    hot_pixels: np.ndarray           # (N, 2) rows, cols
    dead_pixels: np.ndarray          # (M, 2)
    denoise: str = "none"            # filter chosen for this noise
    sigma_lut_filtered: np.ndarray | None = None   # noise std after that filter
    averaging: dict = field(default_factory=dict)   # K -> measured std
    created: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M"))
    notes: str = ""

    # ---- derived values used by the detector ----
    def sigma(self, raw: np.ndarray, filtered: bool = False) -> np.ndarray:
        """Noise std expected at raw intensity ``raw`` (any shape)."""
        lut = self.sigma_lut_filtered if (filtered and self.sigma_lut_filtered is not None) else self.sigma_lut
        idx = np.clip(np.rint(raw), 0, 255).astype(np.intp)
        return lut[idx]

    def summary(self) -> dict:
        h = self.shading
        corner = float(np.mean([h[0, 0], h[0, -1], h[-1, 0], h[-1, -1]]))
        return {
            "name": self.name, "created": self.created, "size": f"{self.width}x{self.height}",
            "noise_model": self.noise_model,
            "noise_params": {k: round(float(v), 3) for k, v in self.noise_params.items()},
            "noise_floor_sigma": round(float(np.sqrt(max(self.var_fit[0], 0))), 2),
            "noise_at_128": round(float(self.sigma_lut[128]), 2),
            "corner_falloff_percent": round(100 * (1 - corner), 1),
            "hot_pixels": int(len(self.hot_pixels)), "dead_pixels": int(len(self.dead_pixels)),
            "impulse_fraction": round(self.impulse_fraction, 5),
            "denoise": self.denoise,
            "notes": self.notes,
        }

    # ---- persistence ----
    def save(self, path: str):
        meta = {k: v for k, v in asdict(self).items()
                if not isinstance(v, np.ndarray) and v is not None}
        meta["var_fit"] = list(self.var_fit)
        meta["averaging"] = {str(k): float(v) for k, v in self.averaging.items()}
        arrays = {"sigma_lut": self.sigma_lut, "shading": self.shading,
                  "hot_pixels": self.hot_pixels, "dead_pixels": self.dead_pixels}
        if self.sigma_lut_filtered is not None:
            arrays["sigma_lut_filtered"] = self.sigma_lut_filtered
        np.savez_compressed(path, meta=json.dumps(meta), **arrays)

    @classmethod
    def load(cls, path: str) -> "CalibrationProfile":
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        meta["var_fit"] = tuple(meta["var_fit"])
        meta["averaging"] = {int(k): v for k, v in meta.get("averaging", {}).items()}
        return cls(sigma_lut=z["sigma_lut"], shading=z["shading"], hot_pixels=z["hot_pixels"],
                   dead_pixels=z["dead_pixels"],
                   sigma_lut_filtered=z["sigma_lut_filtered"] if "sigma_lut_filtered" in z else None,
                   **meta)
