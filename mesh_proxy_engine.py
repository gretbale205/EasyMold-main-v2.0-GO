# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Dual-Tier Mesh Analysis Proxy Engine (v4.6.5, inspired by `meshopt`).

For ultra-high-poly STLs (e.g. 1.35M-face `KARTAAAL(2).stl`), builds a fast, scene-free
voxel-clustered triangle proxy (~60k faces) purely in NumPy for directional ray-occlusion,
PCA clustering, and candidate pruning. Final cavity Booleans and strict QA validation
always remain on the exact full-resolution mesh.
"""
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import memory_manager


@dataclass
class AnalysisProxy:
    is_proxy: bool
    orig_poly_count: int
    proxy_tri_count: int
    bvh: Optional[BVHTree]
    co: np.ndarray           # (V, 3) float64 world vertices
    tris: np.ndarray         # (T, 3) int32 triangles
    tri_centers: np.ndarray  # (T, 3) float64
    tri_normals: np.ndarray  # (T, 3) float64 unit normals
    bbox_min: Vector
    bbox_max: Vector

    @property
    def reduction_ratio(self) -> float:
        if self.orig_poly_count <= 0:
            return 1.0
        return float(self.proxy_tri_count) / float(self.orig_poly_count)


_PROXY_CACHE: "OrderedDict[Tuple[Any, ...], AnalysisProxy]" = OrderedDict()
_MAX_PROXY_ENTRIES = 12


def clear_proxy_cache() -> None:
    _PROXY_CACHE.clear()


def _compute_tri_centers_normals(co: np.ndarray, tris: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if len(tris) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    v0 = co[tris[:, 0]]
    v1 = co[tris[:, 1]]
    v2 = co[tris[:, 2]]
    centers = (v0 + v1 + v2) / 3.0
    cross = np.cross(v1 - v0, v2 - v0)
    lens = np.linalg.norm(cross, axis=1, keepdims=True)
    normals = np.divide(cross, lens, out=np.zeros_like(cross), where=lens > 1e-12)
    return centers, normals


def _voxel_cluster_mesh(
    co: np.ndarray,
    tris: np.ndarray,
    target_tris: int = 60000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy spatial vertex-clustering decimation (zero Blender scene mutations).

    Quantizes vertices onto a uniform 3D grid sized to achieve ~`target_tris` triangles,
    welds vertices per occupied voxel via mean position, and drops degenerate/duplicate triangles.
    """
    n_t = len(tris)
    if n_t <= target_tris or len(co) == 0:
        return co, tris

    bmin = co.min(axis=0)
    bmax = co.max(axis=0)
    span = np.maximum(bmax - bmin, 1e-6)
    diag = float(np.linalg.norm(span))

    # Surface-area heuristic: grid resolution scales with sqrt(target_tris)
    grid_res = max(32, min(260, int(round(np.sqrt(target_tris * 1.35)))))
    cell = diag / float(grid_res)
    inv_cell = 1.0 / max(cell, 1e-6)

    q = np.floor((co - bmin) * inv_cell).astype(np.int64)
    # Pack 3D voxel integer coords into a single 64-bit hash key
    qx = q[:, 0]
    qy = q[:, 1]
    qz = q[:, 2]
    keys = (qx << 42) | ((qy & 0x1FFFFF) << 21) | (qz & 0x1FFFFF)

    uniq_keys, inv = np.unique(keys, return_inverse=True)
    n_new = len(uniq_keys)

    # Mean vertex coordinate per voxel cluster
    new_co = np.zeros((n_new, 3), dtype=np.float64)
    counts = np.bincount(inv, minlength=n_new).astype(np.float64)
    for ax in range(3):
        new_co[:, ax] = np.bincount(inv, weights=co[:, ax], minlength=n_new) / np.maximum(counts, 1.0)

    # Remap triangles and drop degenerate (collapsed) triangles
    nt = inv[tris].astype(np.int32)
    valid = (nt[:, 0] != nt[:, 1]) & (nt[:, 1] != nt[:, 2]) & (nt[:, 2] != nt[:, 0])
    nt = nt[valid]
    if len(nt) == 0:
        return co, tris

    # Deduplicate identical vertex-set triangles (preserving first winding)
    sorted_nt = np.sort(nt, axis=1)
    tri_keys = (
        sorted_nt[:, 0].astype(np.int64) * 1000000000000
        + sorted_nt[:, 1].astype(np.int64) * 1000000
        + sorted_nt[:, 2].astype(np.int64)
    )
    _, first_idx = np.unique(tri_keys, return_index=True)
    nt = nt[np.sort(first_idx)]
    return new_co, nt


def get_analysis_proxy(
    obj: Any,
    *,
    proxy_threshold: int = 120000,
    target_tris: int = 60000,
) -> Optional[AnalysisProxy]:
    """Return a cached `AnalysisProxy` (full-res below threshold, voxel-clustered above threshold)."""
    mw = memory_manager.true_matrix_world(obj)
    fp = memory_manager.mesh_fingerprint(obj, mw)
    if fp is None:
        return None
    cache_key = (fp, int(proxy_threshold), int(target_tris))
    cached = _PROXY_CACHE.get(cache_key)
    if cached is not None:
        _PROXY_CACHE.move_to_end(cache_key)
        return cached

    co, _vn, tris = memory_manager.get_world_arrays(obj, matrix_world=mw)
    orig_polys = len(obj.data.polygons)
    if len(tris) == 0:
        return None

    # Handle mirrored objects (negative determinant flips winding)
    if mw.determinant() < 0.0:
        tris = tris[:, [0, 2, 1]]

    is_proxy = orig_polys > proxy_threshold and len(tris) > target_tris
    if is_proxy:
        p_co, p_tris = _voxel_cluster_mesh(co, tris, target_tris=target_tris)
        bvh = BVHTree.FromPolygons(p_co.tolist(), p_tris.tolist()) if len(p_tris) else None
    else:
        p_co, p_tris = co, tris
        bvh = memory_manager.get_bvh(obj, matrix_world=mw)

    centers, normals = _compute_tri_centers_normals(p_co, p_tris)
    bmin = Vector(p_co.min(axis=0)) if len(p_co) else Vector()
    bmax = Vector(p_co.max(axis=0)) if len(p_co) else Vector()

    proxy = AnalysisProxy(
        is_proxy=is_proxy,
        orig_poly_count=orig_polys,
        proxy_tri_count=len(p_tris),
        bvh=bvh,
        co=p_co,
        tris=p_tris,
        tri_centers=centers,
        tri_normals=normals,
        bbox_min=bmin,
        bbox_max=bmax,
    )
    _PROXY_CACHE[cache_key] = proxy
    while len(_PROXY_CACHE) > _MAX_PROXY_ENTRIES:
        _PROXY_CACHE.popitem(last=False)
    return proxy
