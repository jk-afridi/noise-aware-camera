"""Connected-component labelling (Lecture 3: adjacency and connectivity).

Two foreground pixels p and q are connected if a path of foreground pixels
joins them, where each step goes to a neighbour:
* 4-connectivity: q in N4(p)  (left, right, up, down);
* 8-connectivity: q in N8(p) = N4(p) + ND(p)  (diagonals too).

Algorithm (run-based two-pass labelling, fast enough for live video):
1. Split every row into runs of consecutive foreground pixels.
2. A run touches a run in the row above when their column ranges overlap
   (4-connectivity) or overlap after widening by one pixel (8-connectivity).
3. Merge touching runs with a union-find structure.
4. Number the merged sets 1..n and paint each run with its set's number.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _runs(mask: np.ndarray):
    m = np.asarray(mask, dtype=bool)
    p = np.zeros((m.shape[0], m.shape[1] + 2), dtype=np.int8)
    p[:, 1:-1] = m
    d = np.diff(p, axis=1)
    sr, sc = np.nonzero(d == 1)    # run starts (column of first pixel)
    er, ec = np.nonzero(d == -1)   # run ends (column after last pixel)
    return sr, sc, ec


def label(mask: np.ndarray, connectivity: int = 8) -> tuple[np.ndarray, int]:
    """Return (labels, n): labels is 0 for background and 1..n per component."""
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    rows, starts, ends = _runs(mask)
    n_runs = len(rows)
    labels = np.zeros(np.shape(mask), dtype=np.int32)
    if n_runs == 0:
        return labels, 0

    parent = list(range(n_runs))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    grow = 1 if connectivity == 8 else 0
    # index range of runs belonging to each row
    row_first = np.searchsorted(rows, np.arange(labels.shape[0] + 1))
    rs, rst, ren = rows.tolist(), starts.tolist(), ends.tolist()
    for y in range(1, labels.shape[0]):
        a0, a1 = row_first[y - 1], row_first[y]       # runs in the row above
        b0, b1 = row_first[y], row_first[y + 1]       # runs in this row
        i, j = a0, b0
        while i < a1 and j < b1:
            # overlap test, widened by one pixel for 8-connectivity
            if rst[i] < ren[j] + grow and rst[j] < ren[i] + grow:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
            # advance whichever run ends first
            if ren[i] < ren[j]:
                i += 1
            else:
                j += 1

    roots = np.array([find(i) for i in range(n_runs)])
    _, compact = np.unique(roots, return_inverse=True)
    ids = compact + 1
    for k in range(n_runs):
        labels[rs[k], rst[k]:ren[k]] = ids[k]
    return labels, int(ids.max())


@dataclass
class Region:
    label: int
    area: int
    bbox: tuple[int, int, int, int]  # x, y, width, height
    centroid: tuple[float, float]    # x, y


def regions(labels: np.ndarray, n: int) -> list[Region]:
    """Area, bounding box and centroid of every labelled component."""
    if n == 0:
        return []
    ys, xs = np.nonzero(labels)
    lab = labels[ys, xs]
    area = np.bincount(lab, minlength=n + 1)
    sx = np.bincount(lab, weights=xs, minlength=n + 1)
    sy = np.bincount(lab, weights=ys, minlength=n + 1)
    big = np.iinfo(np.int64).max
    x0 = np.full(n + 1, big); y0 = np.full(n + 1, big)
    x1 = np.full(n + 1, -1); y1 = np.full(n + 1, -1)
    np.minimum.at(x0, lab, xs); np.minimum.at(y0, lab, ys)
    np.maximum.at(x1, lab, xs); np.maximum.at(y1, lab, ys)
    out = []
    for i in range(1, n + 1):
        if area[i]:
            out.append(Region(i, int(area[i]),
                              (int(x0[i]), int(y0[i]), int(x1[i] - x0[i] + 1), int(y1[i] - y0[i] + 1)),
                              (float(sx[i] / area[i]), float(sy[i] / area[i]))))
    return out
