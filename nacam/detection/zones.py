"""Restricted zones (B9): region-of-interest masks and the alert logic."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def polygon_mask(points, shape) -> np.ndarray:
    """Pixels inside a polygon, by the even-odd ray-casting rule.

    For each pixel centre, count how many polygon edges a ray going right
    crosses; an odd count means inside.
    """
    h, w = shape
    y, x = np.mgrid[0:h, 0:w]
    x = x + 0.5
    y = y + 0.5
    inside = np.zeros(shape, dtype=bool)
    pts = [(float(px), float(py)) for px, py in points]
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        if y1 == y2:
            continue
        crosses = (y1 > y) != (y2 > y)
        xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= crosses & (x < xi)
    return inside


@dataclass
class Zone:
    name: str
    points: list[tuple[float, float]]
    mask: np.ndarray | None = None

    @classmethod
    def rect(cls, name, x, y, w, h):
        return cls(name, [(x, y), (x + w, y), (x + w, y + h), (x, y + h)])

    def build(self, shape):
        self.mask = polygon_mask(self.points, shape)
        return self


@dataclass
class Event:
    zone: str
    start: int
    end: int | None = None
    peak_objects: int = 0
    peak_area: int = 0


@dataclass
class ZoneState:
    hits: int = 0
    misses: int = 0
    active: Event | None = None


@dataclass
class AlertLogic:
    """Debounce: an alert starts after ``on_frames`` consecutive frames with an
    object in the zone, and ends after ``off_frames`` consecutive empty frames."""
    on_frames: int = 3
    off_frames: int = 8
    states: dict = field(default_factory=dict)
    log: list[Event] = field(default_factory=list)

    def update(self, t: int, zone_hits: dict[str, tuple[int, int]]) -> list[str]:
        """zone_hits: zone -> (objects in zone, object area in zone). Returns active zones."""
        active = []
        for name, (n_obj, area) in zone_hits.items():
            st = self.states.setdefault(name, ZoneState())
            if n_obj > 0:
                st.hits += 1
                st.misses = 0
                if st.active is None and st.hits >= self.on_frames:
                    st.active = Event(name, t - self.on_frames + 1)
                    self.log.append(st.active)
            else:
                st.misses += 1
                st.hits = 0
                if st.active is not None and st.misses >= self.off_frames:
                    st.active.end = t - self.off_frames
                    st.active = None
            if st.active is not None:
                st.active.peak_objects = max(st.active.peak_objects, n_obj)
                st.active.peak_area = max(st.active.peak_area, area)
                active.append(name)
        return active

    def close(self, t: int):
        for st in self.states.values():
            if st.active is not None:
                st.active.end = t
                st.active = None
