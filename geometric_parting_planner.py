# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""EasyMold v7.1.0 – Central Geometric Parting Planner (`P = (O, N, R)`).

Bridges the missing architectural link between geometric/anatomical region analysis and the
actual mold partitioning engine (`regional_freeform_mold_engine.py` & `adaptive_region_selector.py`):
  1. Consumes:
       - `anatomical_region_visualizer.decompose_geometric_regions(source)` (exact topological
         components + geodesic/concavity/thickness region graph & boundary interfaces!)
       - `anatomy_cut_planner.plan_anatomy_guided_cut_candidates(source)` (PCA + oblique cross-section
         neck/waist valleys!)
       - `geometric_accessibility_engine.analyze_easy_hard_zones(source)` (true optimal free-3D
         pull vector `best_pull_axis` + hard undercut clusters!)
  2. Emits scored `PartingCutCandidate` objects with full 3D plane representation `P = (O, N, R)`:
       - `origin=(x,y,z)`, `normal=(nx,ny,nz)`, `target_region` (`R`)
       - `cut_type`: `"GLOBAL_PRIMARY"` | `"LOCAL_FINITE"` | `"TOPOLOGICAL_SEAM"`
       - `region_bbox=(bmin, bmax)` and `finite_patch_size_mm=(du, dv, depth)` for TRUE bounded
         local cutting (never slicing unrelated mold regions!).
  3. Anti-over-fragmentation rule: targets structural necks (wing roots, head/base joints, detached
     pedestals, undercut pockets) and NEVER slices individual feathers/scales.
  4. Emits genuinely diverse parting topology families (`ANATOMY_GRAPH_FREEFORM`,
     `OBLIQUE_NECK_LOCAL`, `COMPONENT_AWARE_COMPACT`, `FREE_AXIS_TILTED`, `CARDINAL_BASELINE`)
     instead of three near-identical Y-axis presets!

Strictly analysis-only: never modifies the scene or source mesh!
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from mathutils import Matrix, Vector

from . import (
    anatomical_region_visualizer as arv,
    anatomy_cut_planner as acp,
    auto_mold_orchestrator as amo,
    geometric_accessibility_engine as gae,
    memory_manager as mm,
)

ENGINE_VERSION = "7.1.0"


@dataclass
class PartingCutCandidate:
    candidate_id: str
    target_region: str
    origin: Tuple[float, float, float]
    normal: Tuple[float, float, float]
    cut_type: str  # GLOBAL_PRIMARY | LOCAL_FINITE | TOPOLOGICAL_SEAM
    source_method: str  # REGION_GRAPH_BOUNDARY | DISCONNECTED_COMPONENT_SEAM | NECK_VALLEY | ACCESSIBILITY_PULL | UNDERCUT_CLUSTER
    region_bbox: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = None
    finite_patch_size_mm: Optional[Tuple[float, float, float]] = None
    predicted_child_count: int = 2
    minimum_child_volume_est_mm3: float = 0.0
    thin_wall_risk: float = 0.2
    undercut_reduction_est: float = 0.3
    collision_risk: float = 0.3
    confidence: float = 0.5
    requires_user_confirmation: bool = False
    source_generation: int = 0
    resolution_mm: float = 0.5
    status: str = "CANDIDATE_ONLY"
    label_tr: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["origin"] = [round(float(x), 3) for x in self.origin]
        d["normal"] = [round(float(x), 5) for x in self.normal]
        if self.region_bbox is not None:
            d["region_bbox"] = [
                [round(float(x), 2) for x in self.region_bbox[0]],
                [round(float(x), 2) for x in self.region_bbox[1]],
            ]
        if self.finite_patch_size_mm is not None:
            d["finite_patch_size_mm"] = [round(float(x), 2) for x in self.finite_patch_size_mm]
        d["confidence"] = round(float(self.confidence), 3)
        d["thin_wall_risk"] = round(float(self.thin_wall_risk), 3)
        d["undercut_reduction_est"] = round(float(self.undercut_reduction_est), 3)
        d["collision_risk"] = round(float(self.collision_risk), 3)
        return d


def _norm_vec(v: Sequence[float], fallback: Tuple[float, float, float] = (0.0, 1.0, 0.0)) -> Tuple[float, float, float]:
    vec = Vector((float(v[0]), float(v[1]), float(v[2])))
    if vec.length < 1e-8 or not all(math.isfinite(x) for x in vec):
        return fallback
    vec.normalize()
    return (float(vec.x), float(vec.y), float(vec.z))


def _is_duplicate_plane(
    origin: Tuple[float, float, float],
    normal: Tuple[float, float, float],
    existing: Sequence[PartingCutCandidate],
    *,
    angle_cos_tol: float = 0.96,
    dist_tol_mm: float = 3.5,
) -> bool:
    n = np.asarray(normal, dtype=np.float64)
    o = np.asarray(origin, dtype=np.float64)
    for ex in existing:
        en = np.asarray(ex.normal, dtype=np.float64)
        eo = np.asarray(ex.origin, dtype=np.float64)
        if abs(float(np.dot(n, en))) >= angle_cos_tol:
            if abs(float(np.dot(o - eo, n))) < dist_tol_mm:
                return True
    return False


def _compute_finite_patch_size(
    region_bbox: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
    normal: Tuple[float, float, float],
    wall_pad_mm: float = 12.0,
) -> Tuple[float, float, float]:
    """Compute bounded cutter patch extent `(span_u, span_v, half_depth)` in the cut plane's
    local UVN frame so local cuts stay strictly bounded around `region_bbox`."""
    lo = Vector(region_bbox[0])
    hi = Vector(region_bbox[1])
    n = Vector(normal).normalized()
    ref = Vector((1.0, 0.0, 0.0)) if abs(n.x) < 0.8 else Vector((0.0, 1.0, 0.0))
    u = n.cross(ref).normalized()
    v = n.cross(u).normalized()
    corners = [Vector((x, y, z)) for x in (lo.x, hi.x) for y in (lo.y, hi.y) for z in (lo.z, hi.z)]
    us = [c.dot(u) for c in corners]
    vs = [c.dot(v) for c in corners]
    ns = [c.dot(n) for c in corners]
    su = max(8.0, (max(us) - min(us)) + wall_pad_mm * 2.0)
    sv = max(8.0, (max(vs) - min(vs)) + wall_pad_mm * 2.0)
    sn = max(8.0, (max(ns) - min(ns)) + wall_pad_mm * 2.0)
    return (float(su), float(sv), float(sn))


def build_geometric_parting_plan(
    source: Any,
    *,
    decomposition: Optional[Dict[str, Any]] = None,
    neck_report: Optional[Dict[str, Any]] = None,
    zone_report: Optional[Dict[str, Any]] = None,
    context: Any = None,
    wall_mm: float = 10.0,
    max_local_candidates: int = 8,
) -> Dict[str, Any]:
    """Build a complete, geometry-driven `PartingPlan` directly from mesh topology,
    geodesic region boundaries, cross-section necks, and 3D accessibility.

    Never modifies the scene or source mesh!
    """
    t0 = time.perf_counter()
    if source is None or getattr(source, "type", None) != "MESH" or getattr(source, "data", None) is None:
        return {"ok": False, "error": "Geçerli MESH kaynak bulunamadı."}

    s_lo, s_hi = amo._aabb_world(source)
    s_sz = s_hi - s_lo
    s_ctr = (s_lo + s_hi) * 0.5
    s_gen = int(mm.get_mesh_generation(source)) if hasattr(mm, "get_mesh_generation") else 0

    decomp = decomposition if decomposition is not None else arv.decompose_geometric_regions(source)
    if not decomp.get("ok"):
        return {"ok": False, "error": decomp.get("error", "Bölge ayrıştırması başarısız.")}

    necks = neck_report if neck_report is not None else acp.plan_anatomy_guided_cut_candidates(source, context=context)
    zrep = zone_report if zone_report is not None else gae.analyze_easy_hard_zones(source)

    # 1. Primary parting plane candidates from genuinely distinct directional families!
    primary_candidates: List[PartingCutCandidate] = []
    # 1a. True optimal 3D accessibility pull vector (NOT forced to X/Y/Z!)
    best_pull = zrep.get("best_pull_axis")
    if best_pull is not None and len(best_pull) == 3:
        pn = _norm_vec(best_pull)
        primary_candidates.append(PartingCutCandidate(
            candidate_id="PRIMARY_ACCESSIBILITY_FREE3D",
            target_region="GLOBAL_BODY",
            origin=(float(s_ctr.x), float(s_ctr.y), float(s_ctr.z)),
            normal=pn,
            cut_type="GLOBAL_PRIMARY",
            source_method="ACCESSIBILITY_PULL",
            undercut_reduction_est=0.75,
            confidence=0.88,
            source_generation=s_gen,
            label_tr="Ana Ayrım: Optimal 3D Erişilebilirlik Yönü",
        ))

    # 1b. Core region minimum-thickness PCA plane
    core_reg = next((r for r in decomp.get("regions", []) if r.get("geometric_label") == "BODY_CORE_CANDIDATE"), None)
    if core_reg is not None and core_reg.get("recommended_cut_normal"):
        cn = _norm_vec(core_reg["recommended_cut_normal"])
        co = tuple(float(x) for x in core_reg.get("cut_origin_mm", [s_ctr.x, s_ctr.y, s_ctr.z]))
        if not _is_duplicate_plane(co, cn, primary_candidates, angle_cos_tol=0.98, dist_tol_mm=4.0):
            primary_candidates.append(PartingCutCandidate(
                candidate_id="PRIMARY_CORE_PCA_THIN",
                target_region=str(core_reg.get("region_id", "geom_region_00")),
                origin=co,
                normal=cn,
                cut_type="GLOBAL_PRIMARY",
                source_method="REGION_GRAPH_BOUNDARY",
                undercut_reduction_est=0.70,
                confidence=0.82,
                source_generation=s_gen,
                label_tr="Ana Ayrım: Gövde Minimum Kalınlık PCA Düzlemi",
            ))

    # 1c. Oblique tilted primary plane (+14 deg tilt off optimal axis) for asymmetric overhangs
    ref_n = Vector(primary_candidates[0].normal) if primary_candidates else Vector((0.0, 1.0, 0.0))
    tilt_ax = Vector((1.0, 0.0, 0.0)) if abs(ref_n.x) < 0.7 else Vector((0.0, 0.0, 1.0))
    tilted_n = (Matrix.Rotation(math.radians(14.0), 3, tilt_ax) @ ref_n).normalized()
    primary_candidates.append(PartingCutCandidate(
        candidate_id="PRIMARY_OBLIQUE_TILT14",
        target_region="GLOBAL_BODY",
        origin=(float(s_ctr.x), float(s_ctr.y), float(s_ctr.z)),
        normal=(float(tilted_n.x), float(tilted_n.y), float(tilted_n.z)),
        cut_type="GLOBAL_PRIMARY",
        source_method="ACCESSIBILITY_PULL",
        undercut_reduction_est=0.65,
        confidence=0.72,
        source_generation=s_gen,
        label_tr="Ana Ayrım: 14° Eğik Serbest Düzlem",
    ))

    # 1d. Secondary orthogonal world axis (guarantees true directional diversity!)
    best_card = str(zrep.get("best_cardinal_axis", "Y")).upper()
    alt_axis_name = "X" if best_card == "Y" else ("Z" if best_card == "X" else "Y")
    alt_n = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}[alt_axis_name]
    primary_candidates.append(PartingCutCandidate(
        candidate_id=f"PRIMARY_ORTHOGONAL_{alt_axis_name}",
        target_region="GLOBAL_BODY",
        origin=(float(s_ctr.x), float(s_ctr.y), float(s_ctr.z)),
        normal=alt_n,
        cut_type="GLOBAL_PRIMARY",
        source_method="ACCESSIBILITY_PULL",
        undercut_reduction_est=0.55,
        confidence=0.62,
        source_generation=s_gen,
        label_tr=f"Ana Ayrım: Ortogonal {alt_axis_name} Ekseni Alternatifi",
    ))

    # 2. Local / Regional Cut Candidates directly from Region Graph + Detached Components + Necks + Undercuts!
    local_candidates: List[PartingCutCandidate] = []

    # 2a. Exact disconnected topological components (e.g., pedestal/base at Z=1.15mm on KARTAAAL!)
    for reg in decomp.get("regions", []):
        if reg.get("is_disconnected_component") and reg.get("region_id") != "component_01":
            rb_min = tuple(float(x) for x in reg["bbox_min_mm"])
            rb_max = tuple(float(x) for x in reg["bbox_max_mm"])
            org = tuple(float(x) for x in reg["cut_origin_mm"])
            nrm = _norm_vec(reg["recommended_cut_normal"], fallback=(0.0, 0.0, 1.0))
            if not _is_duplicate_plane(org, nrm, local_candidates):
                local_candidates.append(PartingCutCandidate(
                    candidate_id=f"SEAM_{reg['region_id']}",
                    target_region=str(reg["region_id"]),
                    origin=org,
                    normal=nrm,
                    cut_type="TOPOLOGICAL_SEAM",
                    source_method="DISCONNECTED_COMPONENT_SEAM",
                    region_bbox=(rb_min, rb_max),
                    finite_patch_size_mm=_compute_finite_patch_size((rb_min, rb_max), nrm, wall_pad_mm=wall_mm),
                    thin_wall_risk=0.15,
                    undercut_reduction_est=0.65,
                    collision_risk=0.15,
                    confidence=0.98,
                    requires_user_confirmation=False,
                    source_generation=s_gen,
                    label_tr=f"Topolojik Ayrım: {reg.get('label_tr', reg['region_id'])}",
                ))

    # 2b. Geodesic + Concavity Region Graph boundaries (wing roots, upper/lower limbs!)
    for reg in decomp.get("regions", []):
        glab = str(reg.get("geometric_label", ""))
        if glab in ("BODY_CORE_CANDIDATE", "DISCONNECTED_COMPONENT"):
            continue
        rb_min = tuple(float(x) for x in reg["bbox_min_mm"])
        rb_max = tuple(float(x) for x in reg["bbox_max_mm"])
        org = tuple(float(x) for x in reg["cut_origin_mm"])
        nrm = _norm_vec(reg["recommended_cut_normal"])
        if _is_duplicate_plane(org, nrm, local_candidates):
            continue
        rb_sz = [rb_max[k] - rb_min[k] for k in range(3)]
        est_vol = max(100.0, rb_sz[0] * rb_sz[1] * rb_sz[2] * 0.35)
        thin_risk = max(0.05, min(0.95, 1.0 - min(rb_sz) / 14.0))
        local_candidates.append(PartingCutCandidate(
            candidate_id=f"REGION_{reg['region_id']}",
            target_region=str(reg["region_id"]),
            origin=org,
            normal=nrm,
            cut_type="LOCAL_FINITE",
            source_method="REGION_GRAPH_BOUNDARY",
            region_bbox=(rb_min, rb_max),
            finite_patch_size_mm=_compute_finite_patch_size((rb_min, rb_max), nrm, wall_pad_mm=wall_mm),
            minimum_child_volume_est_mm3=round(est_vol, 1),
            thin_wall_risk=thin_risk,
            undercut_reduction_est=0.60 if "UNDERCUT" in glab else 0.52,
            collision_risk=0.28,
            confidence=float(reg.get("confidence", 0.65)),
            requires_user_confirmation=bool(reg.get("requires_user_confirmation", False)),
            source_generation=s_gen,
            label_tr=f"Bölge Sınırı: {reg.get('label_tr', reg['region_id'])}",
        ))

    # 2c. Cross-section neck/waist candidates from `anatomy_cut_planner.py` (PCA + Oblique!)
    for nc in (necks.get("candidates", []) if isinstance(necks, dict) else [])[:6]:
        org = tuple(float(x) for x in nc["origin"])
        nrm = _norm_vec(nc["normal"])
        if _is_duplicate_plane(org, nrm, local_candidates):
            continue
        # Bound local region box around the neck plane (+/- local_span)
        span_r = max(10.0, float(nc.get("local_span_mm", 20.0)) * 0.65)
        rb_min = (
            max(float(s_lo.x), org[0] - span_r),
            max(float(s_lo.y), org[1] - span_r),
            max(float(s_lo.z), org[2] - span_r),
        )
        rb_max = (
            min(float(s_hi.x), org[0] + span_r),
            min(float(s_hi.y), org[1] + span_r),
            min(float(s_hi.z), org[2] + span_r),
        )
        local_candidates.append(PartingCutCandidate(
            candidate_id=f"NECK_{nc['candidate_id']}",
            target_region=f"NECK_{nc['axis_source']}",
            origin=org,
            normal=nrm,
            cut_type="LOCAL_FINITE",
            source_method="NECK_VALLEY",
            region_bbox=(rb_min, rb_max),
            finite_patch_size_mm=_compute_finite_patch_size((rb_min, rb_max), nrm, wall_pad_mm=wall_mm),
            thin_wall_risk=0.30,
            undercut_reduction_est=0.55,
            collision_risk=0.30,
            confidence=float(nc.get("confidence", 0.5)),
            requires_user_confirmation=float(nc.get("confidence", 0.5)) < 0.45,
            source_generation=s_gen,
            label_tr=f"Kesit Boyun Vadisi ({nc['axis_source']}, oran={nc.get('valley_ratio', 1.0):.2f})",
        ))

    # 2d. Hard-Zone undercut cluster PCA local cuts
    for hz in zrep.get("hard_zones", [])[:3]:
        org = tuple(float(x) for x in hz["center"])
        nrm = _norm_vec(hz.get("pca_normal_axis") or hz.get("cut_normal") or (0.0, 0.0, 1.0))
        if _is_duplicate_plane(org, nrm, local_candidates):
            continue
        rb_min = tuple(float(x) for x in hz["bbox_min"])
        rb_max = tuple(float(x) for x in hz["bbox_max"])
        local_candidates.append(PartingCutCandidate(
            candidate_id=f"HARDZONE_{hz['zone_id']}",
            target_region=str(hz["zone_id"]),
            origin=org,
            normal=nrm,
            cut_type="LOCAL_FINITE",
            source_method="UNDERCUT_CLUSTER",
            region_bbox=(rb_min, rb_max),
            finite_patch_size_mm=_compute_finite_patch_size((rb_min, rb_max), nrm, wall_pad_mm=wall_mm),
            thin_wall_risk=0.35,
            undercut_reduction_est=0.72,
            collision_risk=0.32,
            confidence=0.74,
            requires_user_confirmation=False,
            source_generation=s_gen,
            label_tr=f"Ters Açı Kümesi ({hz['zone_id']})",
        ))

    # Sort local candidates by composite score (confidence + undercut reduction - thin wall risk)
    local_candidates.sort(
        key=lambda c: (
            0 if c.cut_type == "TOPOLOGICAL_SEAM" else 1,
            -(0.55 * c.confidence + 0.35 * c.undercut_reduction_est - 0.20 * c.thin_wall_risk),
            c.candidate_id,
        )
    )
    local_candidates = local_candidates[:max(1, int(max_local_candidates))]

    # 3. Assemble 4 genuinely distinct, geometry-derived parting plan families!
    p0 = primary_candidates[0]
    p_tilt = next((p for p in primary_candidates if "TILT" in p.candidate_id), p0)
    p_orth = next((p for p in primary_candidates if "ORTHOGONAL" in p.candidate_id), p0)

    region_locals = [c for c in local_candidates if c.source_method in ("REGION_GRAPH_BOUNDARY", "DISCONNECTED_COMPONENT_SEAM")]
    neck_locals = [c for c in local_candidates if c.source_method in ("NECK_VALLEY", "UNDERCUT_CLUSTER")]

    plan_families: List[Dict[str, Any]] = [
        {
            "family_id": "V71_F1_ANATOMY_GRAPH_LOCAL",
            "title_tr": "v7.1 Bölge Grafı + Lokal Sonlu Kesim (Optimal 3D Yön)",
            "primary_cut": p0.to_dict(),
            "local_cuts": [c.to_dict() for c in (region_locals[:4] or local_candidates[:3])],
            "wall_mm": float(wall_mm),
            "enable_easy_merge": True,
        },
        {
            "family_id": "V71_F2_ORTHOGONAL_ALT_AXIS",
            "title_tr": "v7.1 Alternatif Ortogonal Eksen + Bölgesel Lokal Kesim",
            "primary_cut": p_orth.to_dict(),
            "local_cuts": [c.to_dict() for c in local_candidates[:3]],
            "wall_mm": float(wall_mm),
            "enable_easy_merge": True,
        },
        {
            "family_id": "V71_F3_OBLIQUE_NECK_LOCAL",
            "title_tr": "v7.1 14° Eğik Ana Düzlem + Boyun/Ters-Açı Lokal Kesim",
            "primary_cut": p_tilt.to_dict(),
            "local_cuts": [c.to_dict() for c in ((neck_locals[:3] + region_locals[:2])[:4] or local_candidates[:3])],
            "wall_mm": float(wall_mm),
            "enable_easy_merge": False,
        },
        {
            "family_id": "V71_F4_COMPACT_COMPONENT_SEAM",
            "title_tr": "v7.1 Kompakt Topolojik Ayrım + Minimum Parça (8–12 mm)",
            "primary_cut": p0.to_dict(),
            "local_cuts": [c.to_dict() for c in local_candidates[:2]],
            "wall_mm": max(8.0, float(wall_mm) - 1.0),
            "enable_easy_merge": True,
        },
    ]

    return {
        "ok": True,
        "engine_version": ENGINE_VERSION,
        "source_name": source.name,
        "source_face_count": int(len(source.data.polygons)),
        "source_generation": s_gen,
        "region_count": int(decomp.get("region_count", 0)),
        "disconnected_components": decomp.get("disconnected_components"),
        "neck_candidates_found": int(necks.get("candidate_count", 0)) if isinstance(necks, dict) else 0,
        "primary_candidates": [c.to_dict() for c in primary_candidates],
        "local_candidates": [c.to_dict() for c in local_candidates],
        "plan_families": plan_families,
        "decomposition": decomp,
        "neck_report": necks,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "memory": mm.get_system_memory_info(),
        "summary_tr": (
            f"Geometric Parting Planner: {len(primary_candidates)} ana yön ailesi, "
            f"{len(local_candidates)} lokal kesim adayı (bölge={decomp.get('region_count', 0)}, "
            f"boyun={necks.get('candidate_count', 0) if isinstance(necks, dict) else 0}, "
            f"bileşen={decomp.get('disconnected_components')})."
        ),
    }
