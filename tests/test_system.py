"""End-to-end tests of calibration (Module A) and detection (Module B)
on the simulated camera."""
import numpy as np
import pytest

from nacam.calibration.profile import CalibrationProfile
from nacam.detection.pipeline import Detector, DetectorConfig
from nacam.detection.zones import AlertLogic, Zone, polygon_mask
from nacam.evaluation.experiments import calibrate_sim
from nacam.sim import SimCamera, SimConfig, Walk
from nacam.sources import SimSource


@pytest.fixture(scope="module")
def dim_profile():
    return calibrate_sim(0.15)


def test_calibration_recovers_true_noise(dim_profile):
    cam = SimCamera(SimConfig(light=0.15, seed=1))
    for i in (60, 120, 180):
        assert dim_profile.sigma_lut[i] == pytest.approx(cam.expected_sigma(i), rel=0.08)


def test_calibration_finds_defects(dim_profile):
    cam = SimCamera(SimConfig(light=0.15, seed=1))
    true_hot = set(zip(*cam.hot))
    found = {tuple(p) for p in dim_profile.hot_pixels.tolist()}
    assert true_hot == found
    assert len(dim_profile.dead_pixels) == len(cam.dead[0])


def test_calibration_shading_matches_vignetting(dim_profile):
    cam = SimCamera(SimConfig(light=0.15, seed=1))
    err = np.abs(dim_profile.shading - cam.shading / cam.shading.max())
    assert np.median(err) < 0.03


def test_noise_model_is_gaussian(dim_profile):
    assert dim_profile.noise_model == "gaussian"
    assert dim_profile.denoise == "adaptive_local"


def test_profile_round_trip(tmp_path, dim_profile):
    path = tmp_path / "p.npz"
    dim_profile.save(str(path))
    p2 = CalibrationProfile.load(str(path))
    assert np.allclose(p2.sigma_lut, dim_profile.sigma_lut)
    assert np.allclose(p2.shading, dim_profile.shading)
    assert p2.summary() == dim_profile.summary()


def _run(profile, cfg, walks, frames, seed=5, light=0.15):
    src = SimSource(SimCamera(SimConfig(light=light, seed=seed, walks=walks)))
    det = Detector(cfg, profile if cfg.mode == "calibrated" else None)
    for _ in range(frames):
        det.process(src.read())
    det.alerts.close(frames)
    return det.events


def test_calibrated_detector_quiet_in_empty_room(dim_profile):
    assert _run(dim_profile, DetectorConfig(), [], 300) == []


def test_calibrated_detector_catches_walk(dim_profile):
    ev = _run(dim_profile, DetectorConfig(), [Walk(60, 130, 0.05, 0.95)], 200)
    assert len(ev) == 1 and ev[0].start <= 70 and ev[0].end >= 120


def test_polygon_mask_rectangle_area():
    m = polygon_mask([(10, 10), (30, 10), (30, 20), (10, 20)], (40, 40))
    assert m.sum() == 20 * 10


def test_zone_only_alerts_inside(dim_profile):
    left = Zone.rect("left", 0, 0, 100, 240)
    right = Zone.rect("right", 220, 0, 100, 240)
    src = SimSource(SimCamera(SimConfig(light=0.15, seed=5, walks=[Walk(40, 120, 0.1, 0.25)])))
    det = Detector(DetectorConfig(), dim_profile, zones=[left, right])
    for _ in range(140):
        det.process(src.read())
    zones = {e.zone for e in det.events}
    assert zones == {"left"}


def test_alert_debounce():
    a = AlertLogic(on_frames=3, off_frames=2)
    seq = [1, 1, 0, 1, 1, 1, 1, 0, 0, 0]
    for t, v in enumerate(seq):
        a.update(t, {"z": (v, v)})
    assert len(a.log) == 1
    assert a.log[0].start == 3 and a.log[0].end == 6
