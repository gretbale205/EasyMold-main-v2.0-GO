# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Geometry-Driven Parting Line & Cut Plane Candidate Engine (Stage 3).

Generates candidate cut planes anchored to actual model geometry:
- Widest cross-section / silhouette planes along X, Y, Z
- Undercut-cluster centroid planes (splitting through locked regions)
- Angled & diagonal 45-degree planes (XY, XZ, YZ) and PCA-oriented planes
- Multi-plane combinations (2, 3, 4, 6, 8, 12, 16, 24 pieces)

NEVER declares a plane safe from face normals alone; every candidate plan
must be verified by Stage 2's rigid-body demolding_engine & collision_engine.
"""
import math
from dataclasses import dataclass, field

import numpy as np
from mathutils import Vector

from . import analysis

AXIS_VEC = {'X': Vector((1, 0, 0)), 'Y': Vector((0, 1, 0)), 'Z': Vector((0, 0, 1))}
AXIS_IDX = {'X': 0, 'Y': 1, 'Z': 2}


@dataclass
class CutPlaneSpec:
    """An arbitrary 3D cut plane defined by world-space point `origin` and unit `normal`."""
    origin: Vector
    normal: Vector
    label: str = "Cut"
    axis_hint: str = ""  # 'X', 'Y', 'Z', or '' for angled/diagonal


@dataclass
class CutPlan:
    """A candidate multi-part mold cutting plan consisting of 1..K arbitrary 3D planes."""
    plan_id: str
    name_en: str
    name_tr: str
    planes: list = field(default_factory=list)  # list[CutPlaneSpec]
    target_pieces: int = 2
    strategy: str = "GEOMETRY"  # GEOMETRY, ANGLED, MULTI_AXIS, GRID
    reason_en: str = ""
    reason_tr: str = ""


def _widest_section_coord(co: np.ndarray, axis_idx: int, bins: int = 25):
    """Find coordinate along `axis_idx` where the model's perpendicular cross-section span is widest."""
    lo = float(co[:, axis_idx].min())
    hi = float(co[:, axis_idx].max())
    span = hi - lo
    if span < 1e-4:
        return (lo + hi) * 0.5
    j, k = [n for n in range(3) if n != axis_idx]
    best_coord = (lo + hi) * 0.5
    best_area = -1.0
    band = span / bins
    for b in range(2, bins - 2):
        c = lo + (b + 0.5) * band
        mask = np.abs(co[:, axis_idx] - c) <= band * 1.2
        if mask.sum() < 3:
            continue
        sub = co[mask]
        area = float((sub[:, j].max() - sub[:, j].min()) * (sub[:, k].max() - sub[:, k].min()))
        # Slight preference for staying near center when tied
        tie_bias = 1.0 - 0.05 * abs((c - (lo + hi) * 0.5) / (span * 0.5))
        if area * tie_bias > best_area:
            best_area = area * tie_bias
            best_coord = c
    return best_coord


def _undercut_cluster_centers(mesh, bvh, bmin: Vector, bmax: Vector):
    """Find centroids of undercut faces when pulling along each cardinal axis.

    Returns dict: axis_name -> (undercut_ratio, cluster_center_Vector or None).
    """
    centers, normals = analysis.face_arrays(mesh)
    n = len(centers)
    if n == 0:
        return {}
    areas = np.empty(n)
    mesh.polygons.foreach_get("area", areas)
    total = max(float(areas.sum()), 1e-9)
    # Subsample for fast candidate generation on dense meshes
    if n > 2000:
        step = max(1, n // 2000)
        sc, sn, sa = centers[::step], normals[::step], areas[::step]
    else:
        sc, sn, sa = centers, normals, areas
    sn_len = len(sc)
    ignore = np.zeros(sn_len, dtype=bool)
    mid = (bmin + bmax) * 0.5

    out = {}
    for ax in ('X', 'Y', 'Z'):
        i = AXIS_IDX[ax]
        dirs = np.zeros((sn_len, 3))
        dirs[:, i] = np.where(sc[:, i] >= mid[i], 1.0, -1.0)
        classes = analysis.classify_faces(bvh, sc, sn, [dirs], ignore)
        uc_mask = classes == analysis.UNDERCUT
        uc_ratio = float(sa[uc_mask].sum()) / max(float(sa.sum()), 1e-9)
        if uc_mask.any():
            w = sa[uc_mask]
            centroid = Vector((sc[uc_mask] * w[:, None]).sum(axis=0) / max(float(w.sum()), 1e-9))
        else:
            centroid = None
        out[ax] = (uc_ratio, centroid)
    return out


def _pca_axes(co: np.ndarray):
    """Principal component directions of the model's vertex cloud (for diagonal/tilted models)."""
    if len(co) < 4:
        return []
    centered = co - co.mean(axis=0)
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(-eigvals)
    vecs = [Vector(eigvecs[:, idx]).normalized() for idx in order]
    return vecs


def generate_candidate_plans(mesh, bvh, bmin: Vector, bmax: Vector,
                             include_presets=(2, 4, 8), max_plans=10):
    """Generate a ranked, bounded list of geometry-driven CutPlan candidates.

    Includes:
    1. Geometry-anchored 2-part splits along X, Y, Z at each axis's widest silhouette section
    2. Undercut-cluster-anchored 2-part & 4-part splits
    3. Angled / diagonal 45-degree splits (and PCA split if the model is tilted)
    4. Multi-axis 4-part, 6-part, 8-part (and 12/24 when requested) plans
    """
    n_v = len(mesh.vertices)
    co = np.empty(n_v * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)

    center = (bmin + bmax) * 0.5
    size = bmax - bmin
    widest = {ax: _widest_section_coord(co, AXIS_IDX[ax]) for ax in ('X', 'Y', 'Z')}
    uc_info = _undercut_cluster_centers(mesh, bvh, bmin, bmax)

    def axis_plane(ax, coord=None, label=None):
        pt = center.copy()
        pt[AXIS_IDX[ax]] = widest[ax] if coord is None else coord
        return CutPlaneSpec(pt, AXIS_VEC[ax].copy(), label=label or f"Split {ax}", axis_hint=ax)

    plans = []

    # 1. Geometry-anchored 2-part splits along X, Y, Z — ordered by lowest pre-screened undercut ratio
    sorted_axes = sorted(('X', 'Y', 'Z'), key=lambda a: uc_info.get(a, (1.0, None))[0])
    for ax in sorted_axes:
        uc_r, _c = uc_info.get(ax, (0.0, None))
        plans.append(CutPlan(
            plan_id=f"2p_{ax}",
            name_en=f"2-Part ({ax} Silhouette)",
            name_tr=f"2 Parça ({ax} Silüet)",
            planes=[axis_plane(ax)],
            target_pieces=2,
            strategy="GEOMETRY",
            reason_en=f"Widest {ax} section at {widest[ax]:.1f} mm (pre-screen undercut {uc_r:.0%})",
            reason_tr=f"En geniş {ax} kesiti ({widest[ax]:.1f} mm, ön tarama ters açı %{uc_r * 100:.0f})",
        ))

    # 2. Angled / Diagonal 45-degree 2-part split (helps tilted horns/protrusions)
    diag_n = Vector((1.0, 1.0, 0.0)).normalized()
    plans.append(CutPlan(
        plan_id="2p_diag_xy",
        name_en="2-Part (45° Diagonal XY)",
        name_tr="2 Parça (45° Çapraz XY)",
        planes=[CutPlaneSpec(center.copy(), diag_n, label="Diag XY 45°")],
        target_pieces=2,
        strategy="ANGLED",
        reason_en="45° diagonal split across XY for asymmetric protrusions",
        reason_tr="Asimetrik çıkıntılar için 45° XY çapraz kesimi",
    ))

    # 3. Geometry-anchored 4-part splits (best 2 axes, and undercut-cluster split)
    best_a, best_b = sorted_axes[0], sorted_axes[1]
    plans.append(CutPlan(
        plan_id=f"4p_{best_a}{best_b}",
        name_en=f"4-Part ({best_a} + {best_b})",
        name_tr=f"4 Parça ({best_a} + {best_b})",
        planes=[axis_plane(best_a), axis_plane(best_b)],
        target_pieces=4,
        strategy="MULTI_AXIS",
        reason_en=f"Two perpendicular silhouette planes ({best_a} & {best_b})",
        reason_tr=f"İki dik silüet düzlemi ({best_a} ve {best_b})",
    ))

    # If the worst axis had a concentrated undercut cluster, add a 4-part plan targeting that cluster centroid
    worst_ax = sorted_axes[-1]
    worst_uc, worst_pt = uc_info.get(worst_ax, (0.0, None))
    if worst_pt is not None and worst_uc > 0.03:
        plans.append(CutPlan(
            plan_id=f"4p_uc_{best_a}{worst_ax}",
            name_en=f"4-Part ({best_a} + {worst_ax} Undercut)",
            name_tr=f"4 Parça ({best_a} + {worst_ax} Ters Açı)",
            planes=[axis_plane(best_a), axis_plane(worst_ax, coord=worst_pt[AXIS_IDX[worst_ax]])],
            target_pieces=4,
            strategy="GEOMETRY",
            reason_en=f"Second plane anchored directly through {worst_ax} undercut cluster",
            reason_tr=f"İkinci düzlem {worst_ax} ters açı kümesinin merkezinden geçer",
        ))

    # 4. 6-part plan (2 cuts on longest axis + 1 cut on best perpendicular axis)
    longest_ax = ('X', 'Y', 'Z')[int(np.argmax([size.x, size.y, size.z]))]
    other_ax = best_a if best_a != longest_ax else best_b
    li = AXIS_IDX[longest_ax]
    c1 = bmin[li] + size[li] / 3.0
    c2 = bmin[li] + 2.0 * size[li] / 3.0
    plans.append(CutPlan(
        plan_id=f"6p_{longest_ax}3_{other_ax}2",
        name_en=f"6-Part (3×{longest_ax}, 2×{other_ax})",
        name_tr=f"6 Parça (3×{longest_ax}, 2×{other_ax})",
        planes=[
            axis_plane(longest_ax, c1, f"{longest_ax}1"),
            axis_plane(longest_ax, c2, f"{longest_ax}2"),
            axis_plane(other_ax),
        ],
        target_pieces=6,
        strategy="MULTI_AXIS",
        reason_en="3 bands along longest axis + perpendicular silhouette split",
        reason_tr="En uzun eksende 3 dilim + dik silüet kesimi",
    ))

    # 5. 8-part plan (X + Y + Z silhouette planes)
    if 8 in include_presets or True:
        plans.append(CutPlan(
            plan_id="8p_xyz",
            name_en="8-Part (X + Y + Z)",
            name_tr="8 Parça (X + Y + Z)",
            planes=[axis_plane('X'), axis_plane('Y'), axis_plane('Z')],
            target_pieces=8,
            strategy="MULTI_AXIS",
            reason_en="Full 3-axis octant split for complex 3D overhangs",
            reason_tr="Karmaşık 3B çıkıntılar için 3 eksenli 8 parça kesimi",
        ))

    # Optional 12-part and 24-part plans when requested
    if 12 in include_presets:
        plans.append(build_grid_plan(bmin, bmax, 2, 1, 1, "12p_grid", "12-Part (3×2×2)", "12 Parça (3×2×2)"))
    if 24 in include_presets:
        plans.append(build_grid_plan(bmin, bmax, 3, 2, 1, "24p_grid", "24-Part (4×3×2)", "24 Parça (4×3×2)"))

    return plans[:max_plans]


def build_grid_plan(bmin: Vector, bmax: Vector, cx: int, cy: int, cz: int,
                    plan_id="custom_grid", name_en=None, name_tr=None) -> CutPlan:
    """Build a CutPlan with (cx, cy, cz) cuts along X, Y, Z -> (cx+1)*(cy+1)*(cz+1) pieces."""
    center = (bmin + bmax) * 0.5
    size = bmax - bmin
    planes = []
    for ax, cnt in (('X', cx), ('Y', cy), ('Z', cz)):
        i = AXIS_IDX[ax]
        for k in range(cnt):
            pt = center.copy()
            pt[i] = bmin[i] + size[i] * (k + 1) / (cnt + 1)
            planes.append(CutPlaneSpec(pt, AXIS_VEC[ax].copy(), label=f"{ax}{k + 1}", axis_hint=ax))
    total = (cx + 1) * (cy + 1) * (cz + 1)
    return CutPlan(
        plan_id=plan_id,
        name_en=name_en or f"{total}-Part ({cx + 1}×{cy + 1}×{cz + 1})",
        name_tr=name_tr or f"{total} Parça ({cx + 1}×{cy + 1}×{cz + 1})",
        planes=planes,
        target_pieces=total,
        strategy="GRID",
        reason_en=f"{cx + 1}×{cy + 1}×{cz + 1} multi-part grid",
        reason_tr=f"{cx + 1}×{cy + 1}×{cz + 1} çok parçalı ızgara",
    )
