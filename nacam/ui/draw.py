"""Display helpers. OpenCV is used here only to draw and show results."""
from __future__ import annotations

import numpy as np

from ..dip import histogram

ACCENT = (0, 80, 255)      # BGR orange-red for alerts
GOOD = (90, 200, 90)
WHITE = (240, 240, 240)
PALETTE = np.array([[0, 0, 0]] + [[(37 * i) % 200 + 55, (91 * i) % 200 + 55, (151 * i) % 200 + 55]
                                  for i in range(1, 256)], dtype=np.uint8)


def gray_bgr(img: np.ndarray, night: bool = False) -> np.ndarray:
    v = histogram.equalize(img) if night else img
    u = np.clip(np.rint(v), 0, 255).astype(np.uint8)
    return np.dstack([u, u, u])


def normalized_bgr(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img, dtype=np.float32)
    lo, hi = float(a.min()), float(np.percentile(a, 99.5))
    u = np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    return np.dstack([u, u, u])


def mask_bgr(mask: np.ndarray, under: np.ndarray | None = None) -> np.ndarray:
    base = (gray_bgr(under) // 3) if under is not None else np.zeros(mask.shape + (3,), np.uint8)
    base[mask] = ACCENT
    return base


def labels_bgr(labels: np.ndarray) -> np.ndarray:
    return PALETTE[labels % 256]


def draw_overlay(cv2, img_bgr, objects, zones, active, label: str | None = None):
    for z in zones:
        pts = np.array(z.points, dtype=np.int32).reshape(-1, 1, 2)
        color = ACCENT if z.name in active else GOOD
        cv2.polylines(img_bgr, [pts], True, color, 1, cv2.LINE_AA)
        x, y = pts[0, 0]
        cv2.putText(img_bgr, z.name, (int(x) + 3, int(y) + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    for o in objects:
        x, y, w, h = o.bbox
        cv2.rectangle(img_bgr, (x, y), (x + w - 1, y + h - 1), ACCENT if active else GOOD, 1)
    if active:
        cv2.rectangle(img_bgr, (0, 0), (img_bgr.shape[1] - 1, 18), ACCENT, -1)
        cv2.putText(img_bgr, "ALERT: " + ", ".join(active), (4, 13), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, WHITE, 1, cv2.LINE_AA)
    if label:
        y0 = img_bgr.shape[0] - 6
        cv2.putText(img_bgr, label, (5, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img_bgr, label, (5, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
    return img_bgr


def caption(cv2, img_bgr, text):
    cv2.putText(img_bgr, text, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img_bgr, text, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, WHITE, 1, cv2.LINE_AA)
    return img_bgr


def grid(cv2, tiles, cols, scale=1.5):
    h, w = tiles[0].shape[:2]
    blank = np.zeros_like(tiles[0])
    rows = [np.hstack((tiles + [blank] * cols)[i:i + cols]) for i in range(0, len(tiles), cols)]
    out = np.vstack(rows)
    if scale != 1:
        out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    return out
