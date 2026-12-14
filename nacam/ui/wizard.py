"""Calibration wizard: guides the user through the three captures of Module A.

With a real camera a window shows the live feed and an instruction; press
SPACE to capture each stack (S skips the optional dark step). With the
simulator, or with ``interactive=False``, the steps run automatically.
"""
from __future__ import annotations

import numpy as np

from ..calibration.analyze import build_profile
from ..sim import SimCamera
from ..sources import SimSource, grab

SETTLE_FRAMES = 45   # about 1.5-3 s of frames thrown away before each capture

STEPS = [
    ("dark", "Step 1/3  DARK: cover the lens completely", 20, True),
    ("flat", "Step 2/3  FLAT: fill the view with an evenly lit white card", 20, False),
    ("scene", "Step 3/3  SCENE: point at the area to watch; nothing may move", 64, False),
]


def _wait_for_space(cv2, source, text) -> str:
    while True:
        f = source.read()
        if f is None:
            return "end"
        img = np.dstack([np.clip(f, 0, 255).astype(np.uint8)] * 3)
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(img, (0, 0), (img.shape[1], 46), (24, 24, 24), -1)
        cv2.putText(img, text, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(img, "SPACE capture   S skip (dark only)   Q quit", (10, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 160, 255), 1, cv2.LINE_AA)
        cv2.imshow("Calibration", img)
        k = cv2.waitKey(30) & 0xFF
        if k == ord(" "):
            return "go"
        if k in (ord("s"), ord("S")):
            return "skip"
        if k in (ord("q"), 27):
            return "quit"


def run_wizard(source, name: str, interactive: bool = True, n_static: int = 64):
    """Capture the stacks and build the profile. Returns (profile, details)."""
    sim: SimCamera | None = source.cam if isinstance(source, SimSource) else None
    stacks = {}
    cv2 = None
    if interactive and sim is None:
        import cv2
    if sim is not None:
        sim.lock_gain()                       # calibration runs at a fixed gain
    for key, text, n, optional in STEPS:
        if key == "scene":
            n = n_static
        if sim is not None:
            sim.mode = key
        elif cv2 is not None:
            r = _wait_for_space(cv2, source, text)
            if r == "quit" or r == "end":
                raise SystemExit("calibration cancelled")
            if r == "skip" and optional:
                print(f"  skipped {key}")
                continue
        if sim is None:
            print("  hold still, letting the camera's auto-exposure settle ...")
            grab(source, SETTLE_FRAMES)          # discard: exposure is still changing
        print(f"  capturing {n} {key} frames ...")
        stacks[key] = grab(source, n)
    if sim is not None:
        sim.mode = "scene"
        sim.lock_gain(None)
    if cv2 is not None:
        cv2.destroyAllWindows()
    return build_profile(name, stacks["flat"], stacks["scene"], stacks.get("dark"))
