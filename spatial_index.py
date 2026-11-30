# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Fast 3D AABB Spatial Indexing via Sweep-and-Prune (v4.8.0, inspired by `rstar`).

Replaces O(N^2) pairwise piece adjacency, hardware interference, and regional zone
queries with O(N log N) axis-sorted Sweep-and-Prune in pure Python + NumPy.
"""
from typing import List, Sequence, Tuple

import numpy as np


class SpatialAABBIndex:
    """3D Axis-Aligned Bounding Box index supporting fast all-pairs and window queries."""

    def __init__(self, boxes: Sequence[Tuple[Sequence[float], Sequence[float]]]):
        n = len(boxes)
        self.count = n
        if n == 0:
            self.lo = np.zeros((0, 3), dtype=np.float64)
            self.hi = np.zeros((0, 3), dtype=np.float64)
            self.sort_axis = 0
            self.order = np.zeros((0,), dtype=np.int32)
            return

        lo = np.empty((n, 3), dtype=np.float64)
        hi = np.empty((n, 3), dtype=np.float64)
        for i, (bmin, bmax) in enumerate(boxes):
            lo[i, 0], lo[i, 1], lo[i, 2] = float(bmin[0]), float(bmin[1]), float(bmin[2])
            hi[i, 0], hi[i, 1], hi[i, 2] = float(bmax[0]), float(bmax[1]), float(bmax[2])
        self.lo = lo
        self.hi = hi

        # Sweep along the axis with the highest centroid variance for best pruning
        centers = 0.5 * (lo + hi)
        variances = np.var(centers, axis=0)
        self.sort_axis = int(np.argmax(variances))
        self.order = np.argsort(lo[:, self.sort_axis], kind="mergesort").astype(np.int32)

    def query_pairs(self, pad_mm: float = 0.5) -> List[Tuple[int, int]]:
        """Return all `(i, j)` with `i < j` whose padded AABBs intersect."""
        n = self.count
        if n < 2:
            return []

        pad = float(pad_mm)
        ax = self.sort_axis
        ax1 = (ax + 1) % 3
        ax2 = (ax + 2) % 3

        lo = self.lo
        hi = self.hi
        order = self.order
        pairs: List[Tuple[int, int]] = []

        for pos_a in range(n):
            ia = int(order[pos_a])
            max_a = hi[ia, ax] + pad
            lo_a1, hi_a1 = lo[ia, ax1] - pad, hi[ia, ax1] + pad
            lo_a2, hi_a2 = lo[ia, ax2] - pad, hi[ia, ax2] + pad

            for pos_b in range(pos_a + 1, n):
                ib = int(order[pos_b])
                if lo[ib, ax] - pad > max_a:
                    break  # Sweep-and-Prune early exit!
                if hi[ib, ax1] >= lo_a1 and lo[ib, ax1] <= hi_a1:
                    if hi[ib, ax2] >= lo_a2 and lo[ib, ax2] <= hi_a2:
                        pairs.append((ia, ib) if ia < ib else (ib, ia))
        return pairs

    def query_box(
        self,
        bmin: Sequence[float],
        bmax: Sequence[float],
        pad_mm: float = 0.0,
    ) -> List[int]:
        """Return indices of all stored AABBs intersecting `[bmin, bmax]` (with optional padding)."""
        if self.count == 0:
            return []
        pad = float(pad_mm)
        qlo = np.array((float(bmin[0]) - pad, float(bmin[1]) - pad, float(bmin[2]) - pad), dtype=np.float64)
        qhi = np.array((float(bmax[0]) + pad, float(bmax[1]) + pad, float(bmax[2]) + pad), dtype=np.float64)
        mask = np.all((self.hi >= qlo) & (self.lo <= qhi), axis=1)
        return [int(i) for i in np.flatnonzero(mask)]
