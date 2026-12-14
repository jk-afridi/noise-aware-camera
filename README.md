# Noise-aware smart camera

A camera system that **measures its own sensor noise and lens shading first**, then uses those measurements to run an intrusion detector that stays reliable in low light. It's a Digital Image Processing course project, and every image-processing algorithm in it is written from scratch in NumPy.

**The problem.** A standard motion detector subtracts each frame from a background and flags pixels whose difference is above a fixed threshold. In a dim room the camera raises its gain, sensor noise grows, and noise alone crosses that threshold, so the detector fires on an empty room. Lens vignetting also darkens the corners, where intruders can then be missed.

**Our approach.** Replace the guessed threshold with numbers measured from the camera:

1. **Calibrate once** (Module A): capture dark frames, frames of a white card and a still scene. From them we estimate the noise model, the noise standard deviation at every brightness σ(I), the shading map h(x, y) and the hot/dead pixels.
2. **Detect live** (Module B): each frame is repaired, shading-corrected and denoised with the filter that matches the measured noise type. Each pixel then gets its own threshold `T = k · σ_f(I) · √(1 + α/(2 − α))`, where σ_f is the noise measured after that filter and the square root accounts for the noise left in the running-average background.

## Quick start

```bash
pip install -r requirements.txt

# No camera needed: a simulated dark room, calibrated automatically,
# baseline vs calibrated side by side
python -m nacam demo

# With a webcam (index 0) or a phone running an IP-camera app
python -m nacam calibrate --source 0 --name webcam          # guided: dark, white card, still scene
python -m nacam live --source 0 --profile profiles/webcam.npz
python -m nacam live --source http://192.168.1.20:8080/video --profile profiles/phone.npz

# Experiments and tests
python -m nacam evaluate          # simulated experiments, writes results/
python -m pytest                  # 43 tests: lecture examples, agreement with OpenCV, end to end
```

### Live monitor keys

| Key | Action | Key | Action |
| --- | --- | --- | --- |
| `m` | view: single → compare → inspect | `space` | pause |
| `b` | single view: baseline ↔ calibrated | `r` | re-learn background |
| `n` | night view (histogram equalisation) | `+` / `-` | more / less sensitive |
| `s` | stabilisation on/off | `d` | noise filter on/off |
| `h` | shading correction on/off | `x` | delete zones |
| mouse drag | draw a restricted zone | `q` | quit |

The **compare** view is the gala demo: baseline and calibrated detectors watch the same frames. The **inspect** view shows every intermediate stage, which is what we use in the viva.

## How it works

```
Stage 1 (once per camera)            Stage 2 (every frame)
capture dark / flat / still frames   acquire + resize (bilinear)
estimate noise model, σ(I)     ──►   repair defects, divide by h(x,y)
shading map h, bad pixels            noise-matched filter
        │                            stabilise (registration)
        ▼                            background running average
  calibration profile (.npz) ──────► |frame − background| > k·σ(I)
                                     median on the mask
                                     connected components
                                     zones + debounced alerts
```

| Stage | File | What it does |
| --- | --- | --- |
| A1 capture | `ui/wizard.py`, `sources.py` | guided capture from webcam, IP camera, video file or simulator |
| A2 noise model | `dip/noise.py`, `calibration/analyze.py` | flat-patch histogram, moment fit of 5 PDFs, impulse detection |
| A3 σ(I) | `calibration/analyze.py` | per-pixel temporal std vs mean, fit `var = a + b·I` |
| A4 averaging | `calibration/analyze.py` | measured noise after K frames vs σ/√K |
| A5 shading | `calibration/analyze.py` | smoothed flat frame, normalised to max 1 |
| A6 defects | `calibration/analyze.py` | hot pixels from dark frames, dead pixels from flat frames |
| B2–B3 correction | `detection/stages.py` | median repair of defects, `f = g / h` |
| B4 stabilisation | `dip/registration.py` | coarse-to-fine SAD translation search + affine warp |
| B5–B6 detection | `detection/pipeline.py` | selective running-average background, calibrated threshold, re-learning after lighting changes |
| B7 filters | `dip/filters.py` | arithmetic mean for Gaussian-like noise, adaptive median for impulse noise, chosen from A2 (adaptive local available) |
| B8 objects | `dip/components.py` | run-based 4/8-connected labelling, area filter |
| B9 zones | `detection/zones.py` | polygon ROI masks, debounced alerts, event log + snapshots |

## Course coverage (lecture → code)

| Lecture | Topic | Where in the code |
| --- | --- | --- |
| 1 | Applications of image processing | problem statement: surveillance and camera testing |
| 2 | Visual perception, brightness adaptation | night view (`n` key): equalisation for the human eye |
| 3 | Neighbours, adjacency, connectivity | `dip/components.py` (4- vs 8-connectivity) |
| 4 | Sensors, f = i·r, sampling and quantisation | `sim.py` sensor model, σ(I) calibration |
| 5 | Interpolation, affine transforms, registration, set operations | `dip/interpolation.py`, `dip/registration.py`, `dip/arithmetic.py` |
| 6 | Averaging, subtraction, shading correction, ROI, scaling | `dip/arithmetic.py`, background model, `f = g / h`, zones |
| 7 | Bit-plane slicing and compression | `dip/bitplane.py` (MSB codec from the notes) |
| 8 | Histograms, equalisation, matching, correlation, convolution | `dip/histogram.py`, `dip/filters.py` |
| 9 | Median filter, derivatives, Sobel, Prewitt, Roberts, Laplacian | `dip/filters.py`, `dip/edges.py` |
| 10 | Noise models | `dip/noise.py` (PDFs, moments, generators) |
| 11 | Noise estimation, mean and order-statistics filters | `dip/noise.py`, `dip/filters.py` |
| 12 | Adaptive local and adaptive median filters | `dip/filters.py`, used by the detector |

The tests in `tests/test_dip.py` reproduce the worked examples from the notes: bilinear = 175, bicubic at (1.2, 1.7) = 63.646, 3-bit equalisation, 1-D correlation and convolution, MSB codes 137/158/192, the median example, scaling `[-40, 10, 120, 300]` and the derivative strip. They also check every filter against OpenCV.

## Results

Simulated results from `python -m nacam evaluate` (full tables in [`results/results.md`](results/results.md)):

- **Plain fixed threshold in near darkness:** in false alarm 94–99% of the time, 0/10 people detected. **Calibrated:** 0% false-alarm time, 10/10 detected.
- **Robustness grid (2 cameras × 2 clothing contrasts × 3 light levels):** the calibrated detector (one setting, k = 2.5) works in 11/12 conditions. It misses people only with the noisier camera, low-contrast clothing and near darkness.
- **Blurred fixed thresholds:** T = 8 and 15 cause false alarms in the dark, and T = 40 misses people. T = 25 happened to work in all 12 conditions.
- **Honest conclusion:** calibration does not beat a well-chosen fixed threshold. It finds a working threshold automatically from measured noise, with no hand-tuning per camera and light. These are simulator numbers; real recordings (`record` + `score`) are the next step.

![Robustness grid](results/robustness_grid.png)
![Comparison](results/comparison.png)

## Tips for real cameras

- Calibrate in the lighting you will run in. The noise depends on the camera's gain, which follows the light.
- If your camera allows it, turn off auto-exposure during calibration and live use.
- Flat frames: hold a matte white card (or paper over the lens) evenly lit, filling the whole view.
- Still scene: nothing may move for about 5 seconds, including people in view.
- Record real test clips with `python -m nacam record --source 0 --out recordings/dim.mp4`: press `P` when a person enters and again when they leave, and the ground-truth CSV is written for you. Then compare the detectors on it with `python -m nacam score --video recordings/dim.mp4 --truth recordings/dim_truth.csv --profile profiles/webcam.npz`.

## Project layout

```
nacam/
  dip/            from-scratch algorithms (one file per topic)
  calibration/    Module A: analysis, profile, report figure
  detection/      Module B: pipeline, correction stages, zones and alerts
  evaluation/     Module C: experiments and charts
  ui/             Module D: live monitor, calibration wizard
  sim.py          simulated camera with ground truth
  sources.py      webcam / IP camera / file / simulator input
tests/            lecture examples, OpenCV agreement, end-to-end checks
```

## Next steps

- PySide6 dashboard with the calibration wizard, camera profile comparison and experiment screens
- "Test your camera" phone station for the gala
- Edge-based detection mode (Sobel) that ignores slow lighting changes
- Integration hooks for the FYP: `calibrate(camera) -> profile` and `Detector(profile).process(frame)`
