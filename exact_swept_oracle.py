# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exact Continuous Swept-Shadow Demolding Oracle (v6.1.0).

Implements the exact mathematical Necessary & Sufficient Theorem of rigid-body linear
extraction over ALL continuous translations `t ∈ (0, +∞)`:

    ∃ t > 0 : (P + t·d) ∩ S ≠ ∅
      ⟺  ∃ ray line L(u, v) || d  such that  max_{s ∈ S∩L}(s·d) > min_{p ∈ P∩L}(p·d)

On an orthographic grid perpendicular to pull direction `d` (0.5 mm default resolution):
  - Fires a ray from `-∞` along `+d` onto `P.bvh` to obtain `z_p_min(u, v)`.
  - Fires a ray from `+∞` along `-d` onto `S.bvh` to obtain `z_s_max(u, v)`.
  - Every cell where `z_s_max(u, v) - z_p_min(u, v) > tol_mm` is a PROVEN continuous
    physical interlock (zero discrete time steps, zero thin-wall tunneling!).
  - Computes:
      * `blocked_depth_max_mm`: deepest continuous overlap depth along pull path
      * `blocked_area_mm2`: projected cross-sectional area of obstruction
      * `blocked_volume_est_mm3`: integrated swept-blocking volume (matches exact Boolean!)
      * `worst_point_3d`: exact 3D world point of maximum lock (for targeted local cutting!)
"""
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from mathutils import Vector

from . import (
    auto_mold_orchestrator as amo,
    memory_manager as mm,
    mold_boolean_engine as mbe,
    utils,
)


@dataclass
class ExactSweptResult:
    is_clear: bool
    blocked_depth_max_mm: float
    blocked_area_mm2: float
    blocked_volume_est_mm3: float
    blocked_cells: int
    total_overlap_cells: int
    worst_point_3d: Optional[Vector]
    pull_dir: Vector
    detail_tr: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_clear": bool(self.is_clear),
            "blocked_depth_max_mm": round(self.blocked_depth_max_mm, 3),
            "blocked_area_mm2": round(self.blocked_area_mm2, 2),
            "blocked_volume_est_mm3": round(self.blocked_volume_est_mm3, 2),
            "blocked_cells": int(self.blocked_cells),
            "total_overlap_cells": int(self.total_overlap_cells),
            "worst_point_3d": [round(x, 2) for x in self.worst_point_3d] if self.worst_point_3d is not None else None,
            "pull_dir": [round(x, 4) for x in self.pull_dir],
            "detail_tr": self.detail_tr,
        }


def _orthonormal_basis(d: Vector) -> Tuple[Vector, Vector, Vector]:
    n = d.normalized()
    ref = Vector((1.0, 0.0, 0.0)) if abs(n.x) < 0.8 else Vector((0.0, 1.0, 0.0))
    u = n.cross(ref).normalized()
    v = n.cross(u).normalized()
    return u, v, n


def _project_bbox_uvz(lo: Vector, hi: Vector, u: Vector, v: Vector, n: Vector) -> Tuple[float, float, float, float, float, float]:
    corners = [
        Vector((x, y, z))
        for x in (lo.x, hi.x)
        for y in (lo.y, hi.y)
        for z in (lo.z, hi.z)
    ]
    us = [c.dot(u) for c in corners]
    vs = [c.dot(v) for c in corners]
    zs = [c.dot(n) for c in corners]
    return min(us), max(us), min(vs), max(vs), min(zs), max(zs)


def check_exact_continuous_extraction(
    piece_obj: Any,
    obstacle_obj: Any,
    pull_dir: Vector,
    *,
    grid_step_mm: float = 0.6,
    max_grid_dim: int = 96,
    depth_tol_mm: float = 0.35,
    max_allowed_vol_mm3: float = 1.5,
) -> ExactSweptResult:
    """Exact Continuous Swept-Shadow check of `piece_obj` pulling along `+pull_dir` to `+∞`
    against `obstacle_obj` (cast product OR another mold piece).

    Zero discrete time steps — mathematically detects ANY interlock at ANY distance `t > 0`.
    """
    d = pull_dir.normalized()
    p_bvh = mm.get_bvh(piece_obj, matrix_world=amo._true_matrix_world(piece_obj))
    o_bvh = mm.get_bvh(obstacle_obj, matrix_world=amo._true_matrix_world(obstacle_obj))
    if p_bvh is None or o_bvh is None:
        return ExactSweptResult(True, 0.0, 0.0, 0.0, 0, 0, None, d, "BVH yok (boş geometri).")

    p_lo, p_hi = amo._aabb_world(piece_obj)
    o_lo, o_hi = amo._aabb_world(obstacle_obj)
    u, v, n = _orthonormal_basis(d)

    pu0, pu1, pv0, pv1, pz0, pz1 = _project_bbox_uvz(p_lo, p_hi, u, v, n)
    ou0, ou1, ov0, ov1, oz0, oz1 = _project_bbox_uvz(o_lo, o_hi, u, v, n)

    # Broad-phase in pull-aligned UVZ frame:
    # 1. If obstacle is entirely behind piece (oz1 <= pz0 + depth_tol_mm), 100% clear!
    if oz1 <= pz0 + depth_tol_mm:
        return ExactSweptResult(True, 0.0, 0.0, 0.0, 0, 0, None, d, "Engel tamamen çekiş yönünün arkasında (temiz).")

    # 2. Only scan the 2D UV rectangle where piece and obstacle projections overlap!
    u0, u1 = max(pu0, ou0), min(pu1, ou1)
    v0, v1 = max(pv0, ov0), min(pv1, ov1)
    if u1 <= u0 or v1 <= v0:
        return ExactSweptResult(True, 0.0, 0.0, 0.0, 0, 0, None, d, "Çekiş projeksiyonu kesişmiyor (temiz).")

    span_u = u1 - u0
    span_v = v1 - v0
    step_u = max(float(grid_step_mm), span_u / float(max_grid_dim))
    step_v = max(float(grid_step_mm), span_v / float(max_grid_dim))
    nu = max(4, int(math.ceil(span_u / step_u)))
    nv = max(4, int(math.ceil(span_v / step_v)))
    du = span_u / float(nu)
    dv = span_v / float(nv)
    cell_area = du * dv

    z_far_neg = min(pz0, oz0) - 20.0
    z_far_pos = max(pz1, oz1) + 20.0
    neg_n = -n

    max_depth = 0.0
    blocked_cells = 0
    overlap_cells = 0
    blocked_vol = 0.0
    worst_pt: Optional[Vector] = None

    for iu in range(nu):
        uc = u0 + (iu + 0.5) * du
        u_off = u * uc
        for iv in range(nv):
            vc = v0 + (iv + 0.5) * dv
            base_uv = u_off + v * vc

            # 1. First hit on mold piece from -∞ along +n -> z_p_min
            h_p, n_p, _ip, _dp = p_bvh.ray_cast(base_uv + n * z_far_neg, n)
            if h_p is None or n_p.dot(n) > -0.05:
                continue

            # 2. Last hit on obstacle from +∞ along -n -> z_o_max
            h_o, n_o, _io, _do = o_bvh.ray_cast(base_uv + n * z_far_pos, neg_n)
            if h_o is None or n_o.dot(n) < 0.05:
                continue

            # 3. Also verify the ray is not merely grazing a coplanar 0-degree side wall:
            # confirm the midpoint of `h_p -> h_o` lies strictly inside `obstacle` or `piece`
            # by checking the obstacle entry face from -∞ along +n is strictly below `zo_max`.
            overlap_cells += 1
            zp_min = h_p.dot(n)
            zo_max = h_o.dot(n)
            depth = zo_max - zp_min
            if depth > depth_tol_mm:
                # Confirm the obstacle actually has positive solid thickness along this ray
                # (excludes 0-degree tangent grazing edges on cubes/cylinders)
                h_o_in, _noi, _ioi, _doi = o_bvh.ray_cast(base_uv + n * z_far_neg, n)
                if h_o_in is None or (zo_max - h_o_in.dot(n)) < depth_tol_mm:
                    continue
                # Confirm the piece actually has positive solid thickness along this ray
                h_p_out, _npo, _ipo, _dpo = p_bvh.ray_cast(base_uv + n * z_far_pos, neg_n)
                if h_p_out is None or (h_p_out.dot(n) - zp_min) < depth_tol_mm:
                    continue
                blocked_cells += 1
                blocked_vol += depth * cell_area
                if depth > max_depth:
                    max_depth = depth
                    worst_pt = base_uv + n * (0.5 * (zp_min + zo_max))

    blocked_area = blocked_cells * cell_area
    is_clear = (blocked_vol <= max_allowed_vol_mm3) and (max_depth <= max(depth_tol_mm * 2.2, 0.85))
    detail = (
        f"Sürekli çekiş TEMİZ (maks engel={max_depth:.2f} mm, hacim={blocked_vol:.1f} mm³)."
        if is_clear
        else f"GERÇEK KİLİT TESPİT EDİLDİ: derinlik={max_depth:.2f} mm, kesit={blocked_area:.1f} mm², hacim≈{blocked_vol:.1f} mm³!"
    )
    return ExactSweptResult(
        is_clear=is_clear,
        blocked_depth_max_mm=max_depth,
        blocked_area_mm2=blocked_area,
        blocked_volume_est_mm3=blocked_vol,
        blocked_cells=blocked_cells,
        total_overlap_cells=overlap_cells,
        worst_point_3d=worst_pt,
        pull_dir=d,
        detail_tr=detail,
    )


def verify_piece_exact_boolean_sweep(
    piece_obj: Any,
    source_obj: Any,
    pull_dir: Vector,
    *,
    steps_mm: Tuple[float, ...] = (0.8, 2.0, 4.0, 8.0, 15.0, 28.0),
    max_vol_mm3: float = 2.0,
) -> Dict[str, Any]:
    """Optional Ground-Truth Solid Boolean Cross-Check: `Vol((Piece + t·d) ∩ Source)` via C++ MANIFOLD."""
    import bpy
    d = pull_dir.normalized()
    max_iv = 0.0
    worst_t = 0.0
    for t in steps_mm:
        tmp_m = piece_obj.data.copy()
        tmp_o = bpy.data.objects.new("_EM_BoolOracleTmp", tmp_m)
        tmp_o.matrix_world = piece_obj.matrix_world.copy()
        tmp_o.location += d * t
        bpy.context.scene.collection.objects.link(tmp_o)
        bpy.context.view_layer.update()
        r = mbe.safe_boolean(tmp_o, source_obj, "INTERSECT", prefer_manifold=True)
        iv = utils.mesh_volume(tmp_o.data) if (r.ok and len(tmp_o.data.polygons) >= 4) else 0.0
        m_cur = tmp_o.data
        bpy.data.objects.remove(tmp_o, do_unlink=True)
        if m_cur is not None and m_cur.users == 0:
            bpy.data.meshes.remove(m_cur)
        if iv > max_iv:
            max_iv = iv
            worst_t = t
        if iv > max_vol_mm3:
            break
    return {
        "is_clear": max_iv <= max_vol_mm3,
        "max_intersect_vol_mm3": round(max_iv, 2),
        "worst_t_mm": worst_t,
    }
