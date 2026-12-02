# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""EasyMold v7.1.0 – Structured Geometric Failure Diagnostics Engine (`failure_diagnostics.json`).

For every mold collection (passing or failing), inspects EACH mold piece against the
ORIGINAL full-resolution source mesh and against sibling mold pieces to pinpoint exact
geometric root causes:
  - Lock point in 3D world space (`lock_point_3d`)
  - Tried pull directions with blocked depth / area / volume
  - Recorded failed cut planes (if any)
  - Per-piece minimum local wall thickness (`min_wall_mm`)
  - Piece-to-piece BVH intersections & cavity gap/penetration checks
  - Empty cavity-less corner blocks (`is_empty_block`) & thin slivers
  - Exact QA check failure / inconclusive error codes
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import (
    auto_mold_orchestrator as amo,
    exact_swept_oracle as eso,
    memory_manager as mm,
    mold_qa_validator as mqa,
    symmetric_cut_engine as sce,
    utils,
)

ENGINE_VERSION = "7.1.0"

_DIAG_DIRS_14: Tuple[Tuple[float, float, float], ...] = (
    (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
    (0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
    (0.7071, 0.7071, 0.0), (-0.7071, 0.7071, 0.0),
    (0.7071, -0.7071, 0.0), (-0.7071, -0.7071, 0.0),
    (0.7071, 0.0, 0.7071), (-0.7071, 0.0, 0.7071),
    (0.0, 0.7071, 0.7071), (0.0, -0.7071, 0.7071),
)


@dataclass
class PieceFailureDiagnostic:
    piece_name: str
    status: str  # PASS | FAIL | WARNING | INCONCLUSIVE
    volume_mm3: float
    polygon_count: int
    open_edges: int
    island_count: int
    is_empty_block: bool
    is_sliver: bool
    bbox_min_mm: List[float]
    bbox_max_mm: List[float]
    dimensions_mm: List[float]
    min_wall_mm: float
    assigned_pull_dir: Optional[List[float]]
    best_clear_pull_dir: Optional[List[float]]
    lock_point_3d: Optional[List[float]]
    blocked_depth_max_mm: float
    blocked_area_mm2: float
    blocked_volume_est_mm3: float
    tried_pull_directions: List[Dict[str, Any]] = field(default_factory=list)
    failed_cut_planes: List[Dict[str, Any]] = field(default_factory=list)
    piece_intersections: List[Dict[str, Any]] = field(default_factory=list)
    cavity_penetration_risk: bool = False
    qa_error_codes: List[str] = field(default_factory=list)
    root_cause_tr: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _measure_piece_min_wall_mm(
    piece: Any,
    src_bvh: Optional[BVHTree],
    m_lo: Vector,
    m_hi: Vector,
    max_samples: int = 320,
) -> float:
    """Measure local minimum distance from cavity-facing vertices of `piece` to outer mold bounds."""
    if piece is None or getattr(piece, "data", None) is None or len(piece.data.vertices) == 0:
        return 0.0
    mw = amo._true_matrix_world(piece)
    n_v = len(piece.data.vertices)
    step = max(1, n_v // max_samples)
    min_wall = 1e9
    found_cavity_vert = False
    for i in range(0, n_v, step):
        pt = mw @ piece.data.vertices[i].co
        d_out = min(
            pt.x - m_lo.x, m_hi.x - pt.x,
            pt.y - m_lo.y, m_hi.y - pt.y,
            pt.z - m_lo.z, m_hi.z - pt.z,
        )
        if src_bvh is not None:
            _loc, _n, _idx, dist = src_bvh.find_nearest(pt)
            if dist is not None and dist <= 0.85:
                found_cavity_vert = True
                if d_out < min_wall:
                    min_wall = d_out
        else:
            if d_out > 0.25 and d_out < min_wall:
                found_cavity_vert = True
                min_wall = d_out
    if not found_cavity_vert:
        # Pure outer block without cavity faces: report shortest side dimension
        plo, phi = amo._aabb_world(piece)
        psz = phi - plo
        return round(float(min(psz.x, psz.y, psz.z)), 3)
    return round(float(max(0.0, min_wall)), 3) if min_wall < 1e8 else 0.0


def _collect_pieces(coll: Any) -> List[Any]:
    if coll is None:
        return []
    return [
        o for o in coll.objects
        if o.type == "MESH" and (
            o.name.startswith("EM_AutoMold_Part_")
            or o.name.startswith("EM_AutoMold_Core_")
            or o.name.startswith("EM_MotherMold_")
            or o.get("easymold_is_piece")
            or o.get("easymold_tier") is not None
        )
    ]


def analyze_mold_failure_diagnostics(
    source: Any,
    coll: Any,
    props: Any = None,
    *,
    qa_report: Optional[Any] = None,
    failed_cut_history: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    max_dirs_per_locked: int = 10,
    grid_step_mm: float = 0.6,
    max_grid_dim: int = 96,
) -> Dict[str, Any]:
    """Generate a full per-piece geometric failure diagnostic report against `source`."""
    t0 = time.perf_counter()
    if source is None or coll is None:
        return {
            "ok": False,
            "engine_version": ENGINE_VERSION,
            "error": "Kaynak model veya kalıp koleksiyonu bulunamadı.",
            "pieces": [],
        }

    pieces = _collect_pieces(coll)
    qa_obj = qa_report if qa_report is not None else mqa.run_independent_mold_qa(source, coll, props)
    qa_dict = qa_obj.to_dict() if hasattr(qa_obj, "to_dict") else (qa_obj if isinstance(qa_obj, dict) else {})
    global_fail_codes = [
        str(c.get("check_id", ""))
        for c in qa_dict.get("checks", [])
        if str(c.get("status", "")).upper() in ("FAIL", "INCONCLUSIVE")
    ]

    src_bvh = mm.get_bvh(source, matrix_world=amo._true_matrix_world(source))
    p_aabbs = [amo._aabb_world(p) for p in pieces]
    if p_aabbs:
        m_lo = Vector((min(a[0].x for a in p_aabbs), min(a[0].y for a in p_aabbs), min(a[0].z for a in p_aabbs)))
        m_hi = Vector((max(a[1].x for a in p_aabbs), max(a[1].y for a in p_aabbs), max(a[1].z for a in p_aabbs)))
    else:
        m_lo, m_hi = amo._aabb_world(source)
    m_ctr = (m_lo + m_hi) * 0.5

    # Read recorded failed cut attempts from collection custom property if not passed explicitly
    cut_hist: Dict[str, List[Dict[str, Any]]] = dict(failed_cut_history or {})
    raw_hist = coll.get("easymold_failed_cuts_json", "")
    if raw_hist and not cut_hist:
        try:
            parsed = json.loads(str(raw_hist))
            if isinstance(parsed, dict):
                cut_hist = parsed
        except Exception:
            pass

    # Pre-build shrunk BVHs only for pairs whose AABBs deeply overlap (>3.5 mm)
    shrunk_bvhs: Dict[int, Optional[BVHTree]] = {}

    def _get_shrunk_bvh(idx: int) -> Optional[BVHTree]:
        if idx in shrunk_bvhs:
            return shrunk_bvhs[idx]
        try:
            po = pieces[idx]
            bm = bmesh.new()
            bm.from_mesh(po.data)
            bm.transform(amo._true_matrix_world(po))
            for v in bm.verts:
                v.co -= v.normal * 0.35
            tree = BVHTree.FromBMesh(bm)
            bm.free()
            shrunk_bvhs[idx] = tree
            return tree
        except Exception:
            shrunk_bvhs[idx] = None
            return None

    intersections_by_piece: Dict[str, List[Dict[str, Any]]] = {p.name: [] for p in pieces}
    for i in range(len(pieces)):
        lo_i, hi_i = p_aabbs[i]
        for j in range(i + 1, len(pieces)):
            lo_j, hi_j = p_aabbs[j]
            ov_x = min(hi_i.x, hi_j.x) - max(lo_i.x, lo_j.x)
            ov_y = min(hi_i.y, hi_j.y) - max(lo_i.y, lo_j.y)
            ov_z = min(hi_i.z, hi_j.z) - max(lo_i.z, lo_j.z)
            if ov_x > 3.5 and ov_y > 3.5 and ov_z > 3.5:
                ti = _get_shrunk_bvh(i)
                tj = _get_shrunk_bvh(j)
                if ti is not None and tj is not None:
                    ov = ti.overlap(tj)
                    if len(ov) >= 8:
                        rec_i = {"other_piece": pieces[j].name, "overlap_tri_pairs": len(ov)}
                        rec_j = {"other_piece": pieces[i].name, "overlap_tri_pairs": len(ov)}
                        intersections_by_piece[pieces[i].name].append(rec_i)
                        intersections_by_piece[pieces[j].name].append(rec_j)

    piece_diags: List[PieceFailureDiagnostic] = []
    locked_count = 0
    empty_block_count = 0
    sliver_count = 0

    for idx, p in enumerate(pieces):
        plo, phi = p_aabbs[idx]
        psz = phi - plo
        vol = round(float(utils.mesh_volume(p.data)), 2)
        n_polys = int(len(p.data.polygons))
        n_open = int(utils.open_edges(p.data))
        n_isl = int(sce.count_mesh_islands(p.data))
        min_dim = float(min(psz.x, psz.y, psz.z))
        is_empty = (n_polys <= 12)
        is_sliver = (vol < 150.0) or (min_dim < 2.2)
        if is_empty:
            empty_block_count += 1
        if is_sliver:
            sliver_count += 1

        min_wall = _measure_piece_min_wall_mm(p, src_bvh, m_lo, m_hi)

        # Evaluate assigned pull dir first, then up to max_dirs_per_locked candidate directions
        pd_prop = p.get("easymold_pull_dir")
        assigned_dir: Optional[Vector] = None
        if pd_prop is not None and len(pd_prop) == 3:
            v_pd = Vector((float(pd_prop[0]), float(pd_prop[1]), float(pd_prop[2])))
            if v_pd.length > 1e-4:
                assigned_dir = v_pd.normalized()

        outward = ((plo + phi) * 0.5) - m_ctr
        cand_dirs: List[Vector] = []
        if assigned_dir is not None:
            cand_dirs.append(assigned_dir)
        # Sort standard directions by outward bias
        sorted_std = sorted(
            (Vector(d).normalized() for d in _DIAG_DIRS_14),
            key=lambda dv: -dv.dot(outward),
        )
        for dv in sorted_std:
            if all(dv.dot(ex) < 0.985 for ex in cand_dirs):
                cand_dirs.append(dv)
            if len(cand_dirs) >= max(1, int(max_dirs_per_locked)):
                break

        tried_records: List[Dict[str, Any]] = []
        best_clear: Optional[Vector] = None
        best_res: Optional[eso.ExactSweptResult] = None
        assigned_clear = False

        for d_idx, dv in enumerate(cand_dirs):
            er = eso.check_exact_continuous_extraction(
                p, source, dv,
                grid_step_mm=grid_step_mm, max_grid_dim=max_grid_dim,
                depth_tol_mm=0.35, max_allowed_vol_mm3=1.8,
            )
            tried_records.append({
                "direction": [round(float(dv.x), 4), round(float(dv.y), 4), round(float(dv.z), 4)],
                "is_assigned": (d_idx == 0 and assigned_dir is not None),
                "is_clear": bool(er.is_clear),
                "blocked_depth_max_mm": round(float(er.blocked_depth_max_mm), 3),
                "blocked_area_mm2": round(float(er.blocked_area_mm2), 2),
                "blocked_volume_est_mm3": round(float(er.blocked_volume_est_mm3), 2),
                "lock_point_3d": [round(float(x), 2) for x in er.worst_point_3d] if er.worst_point_3d is not None else None,
            })
            if best_res is None or er.blocked_volume_est_mm3 < best_res.blocked_volume_est_mm3:
                best_res = er
            if er.is_clear:
                if best_clear is None:
                    best_clear = dv
                if d_idx == 0 and assigned_dir is not None:
                    assigned_clear = True
                    break
                # Stop searching once we have a clean pull direction
                break

        piece_codes: List[str] = []
        causes: List[str] = []
        if n_open > 0:
            piece_codes.append("MANIFOLD_OPEN_EDGES")
            causes.append(f"{n_open} açık kenar (manifold bozuk)")
        if n_isl > 1:
            piece_codes.append("MULTI_ISLAND_PIECE")
            causes.append(f"{n_isl} ayrık mesh adacığı")
        if is_sliver:
            piece_codes.append("SLIVER_OR_THIN_PIECE")
            causes.append(f"ince/kırıntı parça (hacim={vol:.1f} mm³, min boyut={min_dim:.2f} mm)")
        if min_wall < 2.0 and not is_empty:
            piece_codes.append("THIN_WALL_RISK")
            causes.append(f"düşük yerel cidar kalınlığı ({min_wall:.2f} mm)")
        if intersections_by_piece[p.name]:
            piece_codes.append("PIECE_TO_PIECE_OVERLAP")
            causes.append(f"{len(intersections_by_piece[p.name])} komşu parçayla BVH çakışması")

        is_locked = (best_clear is None)
        if is_locked:
            locked_count += 1
            piece_codes.append("RIGID_DEMOLD_LOCKED")
            if best_res is not None:
                causes.append(
                    f"denenen {len(tried_records)} çekiş yönünde ürüne kilitli "
                    f"(en az engel={best_res.blocked_depth_max_mm:.2f} mm / {best_res.blocked_volume_est_mm3:.1f} mm³)"
                )
        elif assigned_dir is not None and not assigned_clear:
            piece_codes.append("ASSIGNED_PULL_DIR_WRONG")
            causes.append("atanmış çekiş yönü kilitli ama alternatif temiz çekiş yönü bulundu")
        if is_empty:
            piece_codes.append("EMPTY_CAVITYLESS_BLOCK")
            causes.append("ürün boşluğu içermeyen düz dış köşe bloğu (gereksiz bölünme)")

        if any(c in piece_codes for c in ("RIGID_DEMOLD_LOCKED", "MANIFOLD_OPEN_EDGES", "MULTI_ISLAND_PIECE", "PIECE_TO_PIECE_OVERLAP")):
            p_status = "FAIL"
        elif piece_codes:
            p_status = "WARNING"
        else:
            p_status = "PASS"

        lock_pt = (
            [round(float(x), 2) for x in best_res.worst_point_3d]
            if (is_locked and best_res is not None and best_res.worst_point_3d is not None)
            else None
        )

        piece_diags.append(PieceFailureDiagnostic(
            piece_name=p.name,
            status=p_status,
            volume_mm3=vol,
            polygon_count=n_polys,
            open_edges=n_open,
            island_count=n_isl,
            is_empty_block=is_empty,
            is_sliver=is_sliver,
            bbox_min_mm=[round(float(plo.x), 2), round(float(plo.y), 2), round(float(plo.z), 2)],
            bbox_max_mm=[round(float(phi.x), 2), round(float(phi.y), 2), round(float(phi.z), 2)],
            dimensions_mm=[round(float(psz.x), 2), round(float(psz.y), 2), round(float(psz.z), 2)],
            min_wall_mm=min_wall,
            assigned_pull_dir=[round(float(x), 4) for x in assigned_dir] if assigned_dir is not None else None,
            best_clear_pull_dir=[round(float(x), 4) for x in best_clear] if best_clear is not None else None,
            lock_point_3d=lock_pt,
            blocked_depth_max_mm=round(float(best_res.blocked_depth_max_mm), 3) if best_res is not None else 0.0,
            blocked_area_mm2=round(float(best_res.blocked_area_mm2), 2) if best_res is not None else 0.0,
            blocked_volume_est_mm3=round(float(best_res.blocked_volume_est_mm3), 2) if best_res is not None else 0.0,
            tried_pull_directions=tried_records,
            failed_cut_planes=list(cut_hist.get(p.name, [])),
            piece_intersections=intersections_by_piece[p.name],
            cavity_penetration_risk=bool(is_locked),
            qa_error_codes=piece_codes,
            root_cause_tr="; ".join(causes) if causes else "Geometrik kusur veya kilit tespit edilmedi.",
        ))

    failed_pieces = [d for d in piece_diags if d.status == "FAIL"]
    return {
        "ok": True,
        "engine_version": ENGINE_VERSION,
        "source_name": source.name,
        "source_face_count": int(len(source.data.polygons)),
        "source_sha256": mm.compute_mesh_sha256(source),
        "collection_name": coll.name,
        "piece_count": len(pieces),
        "failed_piece_count": len(failed_pieces),
        "locked_piece_count": locked_count,
        "empty_block_count": empty_block_count,
        "sliver_piece_count": sliver_count,
        "qa_overall_status": qa_dict.get("overall_status", "UNKNOWN"),
        "qa_production_ready": bool(qa_dict.get("production_ready", False)),
        "global_qa_error_codes": global_fail_codes,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "memory": mm.get_system_memory_info(),
        "failed_pieces_summary": [
            {
                "piece_name": d.piece_name,
                "lock_point_3d": d.lock_point_3d,
                "blocked_depth_max_mm": d.blocked_depth_max_mm,
                "blocked_volume_est_mm3": d.blocked_volume_est_mm3,
                "qa_error_codes": d.qa_error_codes,
                "root_cause_tr": d.root_cause_tr,
            }
            for d in failed_pieces
        ],
        "pieces": [d.to_dict() for d in piece_diags],
    }


def export_failure_diagnostics(
    source: Any,
    coll: Any,
    out_path: str,
    props: Any = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Run failure diagnostics and write structured `failure_diagnostics.json` to `out_path`."""
    rep = analyze_mold_failure_diagnostics(source, coll, props=props, **kwargs)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    rep["saved_path"] = out_path
    return rep
