"""Correctness tests for the from-scratch DIP library.

Two kinds of check:
1. The worked examples from the lecture notes give the same numbers.
2. Our implementations agree with OpenCV on the same input.
"""
import numpy as np
import pytest

from nacam.dip import (arithmetic, bitplane, components, edges, filters, histogram,
                       interpolation, noise, registration)

cv2 = pytest.importorskip("cv2")


@pytest.fixture(scope="module")
def img():
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:96, 0:128]
    base = 120 + 60 * np.sin(x / 9.0) * np.cos(y / 13.0) + 0.4 * x
    base[30:60, 40:90] += 50
    return np.clip(base + rng.normal(0, 4, base.shape), 0, 255).astype(np.float32)


# ---------------- Lecture worked examples ----------------

def test_bilinear_example_from_notes():
    # f(1,1)=100, f(2,1)=150, f(1,2)=200, f(2,2)=250 at (1.5, 1.5) -> 175
    v = interpolation.bilinear_point(100, 150, 200, 250, 1, 2, 1, 2, 1.5, 1.5)
    assert v == pytest.approx(175.0)


def test_bicubic_example_from_notes():
    patch = [[52, 55, 61, 59], [62, 59, 55, 90], [63, 65, 66, 113], [58, 54, 52, 80]]
    v = interpolation.bicubic_point(patch, 1.2, 1.7, a=-0.5)
    assert v == pytest.approx(63.646168, abs=1e-5)


def test_histogram_equalization_example_from_notes():
    nk = [790, 1023, 850, 656, 329, 245, 122, 81]   # 3-bit, 64x64 image
    s = equalization_s = 7 * np.cumsum(np.array(nk) / 4096)
    assert np.rint(equalization_s).tolist() == [1, 3, 5, 6, 6, 7, 7, 7]
    assert s[-1] == pytest.approx(7.0)


def test_1d_correlation_and_convolution_example_from_notes():
    f = [0, 0, 0, 1, 0, 0, 0, 0]
    w = [1, 2, 4, 2, 8]
    assert filters.correlate_1d(f, w).tolist() == [0, 8, 2, 4, 2, 1, 0, 0]
    assert filters.convolve_1d(f, w).tolist() == [0, 1, 2, 4, 2, 8, 0, 0]


def test_bitplane_compression_example_from_notes():
    m = np.array([[180, 1, 80, 33, 201, 28], [120, 224, 160, 33, 67, 144],
                  [224, 160, 180, 11, 133, 144]])
    codes, shape = bitplane.msb_compress(m)
    assert codes == [137, 158, 192]
    out = bitplane.msb_decompress(codes, shape)
    assert out.tolist() == [[128, 0, 0, 0, 128, 0], [0, 128, 128, 0, 0, 128],
                            [128, 128, 128, 0, 128, 128]]


def test_scaling_example_from_notes():
    out = arithmetic.scale_to_range(np.array([-40, 10, 120, 300]))
    assert np.floor(out).tolist() == [0, 37, 120, 255]


def test_median_example_from_notes():
    vals = np.array([10, 20, 20, 20, 15, 20, 20, 25, 100], dtype=np.float32).reshape(3, 3)
    assert filters.median(vals, 3)[1, 1] == 20


def test_derivative_strip_example_from_notes():
    strip = [5, 5, 4, 3, 2, 1, 0, 0, 0, 6, 0, 0, 0, 0, 1, 3, 1, 0, 0, 0, 0, 7, 7, 7, 7]
    first, second = edges.derivatives_1d(strip)
    assert first[:9].tolist() == [0, -1, -1, -1, -1, -1, 0, 0, 6]
    assert second[7:10].tolist() == [6, -12, 6]   # isolated point: strong double response


# ---------------- Agreement with OpenCV ----------------

def interior(a, r=4):
    return a[r:-r, r:-r]


def test_resize_bilinear_matches_opencv(img):
    ours = interpolation.resize(img, 200, 150, "bilinear")
    ref = cv2.resize(img, (200, 150), interpolation=cv2.INTER_LINEAR)
    assert np.abs(interior(ours) - interior(ref)).max() < 0.05


def test_resize_bicubic_matches_opencv(img):
    ours = interpolation.resize(img, 200, 150, "bicubic", a=-0.75)  # OpenCV uses a = -0.75
    ref = cv2.resize(img, (200, 150), interpolation=cv2.INTER_CUBIC)
    assert np.abs(interior(ours) - interior(ref)).max() < 0.05


def test_warp_affine_matches_opencv(img):
    h, w = img.shape
    m = interpolation.affine_matrix(tx=3.5, ty=-2, scale=1.1, angle_deg=12, center=(w / 2, h / 2))
    ours = interpolation.warp_affine(img, m, method="bilinear", fill=0)
    ref = cv2.warpAffine(img, m[:2].astype(np.float32), (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    assert np.abs(interior(ours, 16) - interior(ref, 16)).max() < 0.1


def test_box_mean_matches_opencv(img):
    ours = filters.arithmetic_mean(img, 5)
    ref = cv2.blur(img, (5, 5), borderType=cv2.BORDER_REFLECT_101)
    assert np.abs(ours - ref).max() < 1e-3


def test_median_matches_opencv(img):
    u8 = np.rint(img).astype(np.uint8)
    for k in (3, 5):
        ours = filters.median(u8, k)
        ref = cv2.medianBlur(u8, k)
        assert np.array_equal(interior(ours, k), interior(ref, k).astype(np.float32))


def test_min_max_match_opencv(img):
    k = np.ones((3, 3), np.uint8)
    assert np.array_equal(interior(filters.max_filter(img)), interior(cv2.dilate(img, k)))
    assert np.array_equal(interior(filters.min_filter(img)), interior(cv2.erode(img, k)))


def test_correlate_matches_opencv(img):
    k = np.array([[1, 2, 0], [0, -1, 3], [2, 0, -2]], np.float32)
    ours = filters.correlate(img, k, mode="reflect")
    ref = cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT_101)
    assert np.abs(ours - ref).max() < 1e-3


def test_sobel_matches_opencv(img):
    gx, gy, _ = edges.gradient(img, "sobel")
    assert np.abs(interior(gy) - interior(cv2.Sobel(img, cv2.CV_32F, 1, 0))).max() < 1e-3
    assert np.abs(interior(gx) - interior(cv2.Sobel(img, cv2.CV_32F, 0, 1))).max() < 1e-3


def test_laplacian_matches_opencv(img):
    ours = edges.laplacian(img)
    ref = cv2.Laplacian(img, cv2.CV_32F, ksize=1)
    assert np.abs(interior(ours) - interior(ref)).max() < 1e-3


@pytest.mark.parametrize("conn", [4, 8])
def test_connected_components_match_opencv(conn):
    rng = np.random.default_rng(3)
    mask = rng.random((120, 160)) > 0.62
    ours, n = components.label(mask, conn)
    cnt, ref = cv2.connectedComponents(mask.astype(np.uint8), connectivity=conn)
    assert n == cnt - 1
    # same partition: each of our labels maps to exactly one OpenCV label
    pairs = np.unique(np.stack([ours[mask], ref[mask]]), axis=1)
    assert pairs.shape[1] == n


def test_regions_bbox_and_area():
    mask = np.zeros((20, 20), bool)
    mask[2:5, 3:9] = True
    mask[10:18, 10:12] = True
    lab, n = components.label(mask)
    regs = sorted(components.regions(lab, n), key=lambda r: r.area)
    assert [r.area for r in regs] == [16, 18]
    assert regs[1].bbox == (3, 2, 6, 3)


# ---------------- Behaviour checks ----------------

def test_adaptive_median_removes_heavy_salt_pepper(img):
    rng = np.random.default_rng(1)
    noisy = noise.add_salt_pepper(img, 0.2, 0.2, rng)
    out = filters.adaptive_median(noisy, 7)
    med = filters.median(noisy, 3)
    err = lambda a: np.mean(np.abs(a - img))
    assert err(out) < err(med) < err(noisy)


def test_contraharmonic_sign_of_q(img):
    rng = np.random.default_rng(2)
    pepper = noise.add_salt_pepper(img, 0.1, 0.0, rng)
    salt = noise.add_salt_pepper(img, 0.0, 0.1, rng)
    err = lambda a: np.mean(np.abs(interior(a) - interior(img)))
    assert err(filters.contraharmonic_mean(pepper, 3, 1.5)) < err(filters.contraharmonic_mean(pepper, 3, -1.5))
    assert err(filters.contraharmonic_mean(salt, 3, -1.5)) < err(filters.contraharmonic_mean(salt, 3, 1.5))


def test_adaptive_local_with_zero_noise_is_identity(img):
    assert np.allclose(filters.adaptive_local(img, 0.0, 7), img)


def test_alpha_trimmed_limits(img):
    assert np.allclose(filters.alpha_trimmed_mean(img, 3, 0), filters.arithmetic_mean(img, 3), atol=1e-3)
    assert np.allclose(filters.alpha_trimmed_mean(img, 3, 8), filters.median(img, 3))


@pytest.mark.parametrize("model,params", [
    ("gaussian", {"mean": 0.0, "sigma": 6.0}),
    ("rayleigh", {"a": 0.0, "b": 400.0}),
    ("uniform", {"a": -20.0, "b": 20.0}),
    ("exponential", {"a": 0.08}),
])
def test_noise_estimation_identifies_model(model, params):
    rng = np.random.default_rng(5)
    samples = noise.generate(model, 40000, rng, **params)
    if model in ("gaussian", "uniform"):
        samples = samples + 100   # sit on a gray level, like a flat patch
    rep = noise.estimate(samples)
    assert rep.best.model == model
    mean, var = noise.theoretical_moments(model, **params)
    assert rep.var == pytest.approx(var, rel=0.05)


def test_noise_estimation_flags_impulses():
    rng = np.random.default_rng(6)
    patch = 100 + rng.normal(0, 3, (100, 100))
    patch = noise.add_salt_pepper(patch, 0.01, 0.01, rng)
    rep = noise.estimate(patch)
    assert rep.has_impulse and rep.best.model == "gaussian"
    assert rep.std == pytest.approx(3, rel=0.1)


def test_equalize_flattens_cdf(img):
    low = img * 0.3 + 40
    eq = histogram.equalize(low)
    assert eq.max() - eq.min() > 200


def test_histogram_matching_moves_mean(img):
    target = np.exp(-((np.arange(256) - 200.0) ** 2) / (2 * 15.0**2))
    out = histogram.match(img, target)
    assert abs(out.mean() - 200) < 10


def test_registration_recovers_shift(img):
    moved = interpolation.translate(img, 5, -3, method="nearest")
    dx, dy, _ = registration.estimate_shift(img, moved, max_shift=8)
    assert (dx, dy) == (5, -3)


def test_frame_averaging_reduces_noise_by_sqrt_k():
    rng = np.random.default_rng(7)
    clean = np.full((64, 64), 100.0)
    frames = [clean + rng.normal(0, 8, clean.shape) for _ in range(16)]
    avg = arithmetic.average(frames)
    assert np.std(avg - clean) == pytest.approx(8 / 4, rel=0.1)
