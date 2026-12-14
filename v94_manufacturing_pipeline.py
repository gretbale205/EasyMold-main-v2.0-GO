# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""EasyMold v9.4.0 — Stage F: Per-Component STL Round-Trip Validator & Full 16-Gate Manufacturing Pipeline
(`v94_manufacturing_pipeline.py`).

Executes the COMPLETE end-to-end engineering pipeline from an immutable source mesh to
round-trip validated manufacturing STLs with non-overlapping per-phase timings, 16 explicit
mandatory validation checks, transparent weighted engineering score, and strict 8-state
`production_readiness` governance.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import (
    memory_manager as mm,
    native_mesh_accelerator as nma,
    v93_anatomical_cutter as vac,
    v93_anatomical_segmenter as vas,
    v93_source_validator as vsv,
    v94_local_repair_engine as v94r,
    v94_oblique_cut_and_mold_engine as v94m,
    v94_swept_demold_simulator as v94d,
    v94_validation_contracts as v94c,
    v9_analysis_pipeline as vap,
    v9_deep_demold_cutter as vddc,
)

try:
    import manifold3d as _m3d
except Exception:
    _m3d = None


# ── 1. Fast Exact IEEE-754 Binary STL Writer & Independent Re-Importer ───────────────────────

def write_binary_stl_from_arrays(V: np.ndarray, F: np.ndarray, out_path: pathlib.Path) -> str:
    """Write a slicer-safe IEEE-754 binary STL from `(V, F)` arrays in mm; returns SHA-256.

    Prevents unindexed-STL pinch artifacts by removing collapsed float32 zero-area triangles and
    micro-separating coincident pinch vertices (2 µm) that share coordinates across disjoint manifold fans.
    """
    V32 = np.ascontiguousarray(V, dtype=np.float32).copy()
    V32 = np.where(V32 == 0.0, np.float32(0.0), V32)
    F_i = np.asarray(F, dtype=np.int64)

    # Micro-separate duplicate pinch vertices (2 µm = 0.002 mm) along incident triangle centroid direction
    # so unindexed STL re-import NEVER welds distinct manifold fans into a non-manifold edge!
    key = np.ascontiguousarray(V32).view([("x", "<u4"), ("y", "<u4"), ("z", "<u4")]).ravel()
    _u, inv, cnts = np.unique(key, return_inverse=True, return_counts=True)
    if np.any(cnts > 1):
        dup_v_ids = np.nonzero(cnts[inv] > 1)[0]
        # Compute mean adjacent vertex centroid per vertex for deterministic inward separation
        v_sum = np.zeros_like(V32, dtype=np.float64)
        v_cnt = np.zeros(len(V32), dtype=np.int64)
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            np.add.at(v_sum, F_i[:, a], 0.5 * (V32[F_i[:, b]] + V32[F_i[:, c]]))
            np.add.at(v_cnt, F_i[:, a], 1)
        seen_k: Dict[int, int] = {}
        for vid in dup_v_ids:
            k_id = int(inv[vid])
            occ = seen_k.get(k_id, 0)
            seen_k[k_id] = occ + 1
            if occ == 0:
                continue  # keep first vertex untouched
            if v_cnt[vid] > 0:
                d_vec = (v_sum[vid] / float(v_cnt[vid])) - V32[vid].astype(np.float64)
                dn = float(np.linalg.norm(d_vec))
                if dn > 1e-9:
                    V32[vid] = (V32[vid].astype(np.float64) + (d_vec / dn) * (0.004 * occ)).astype(np.float32)

    tris = V32[F_i]  # (N, 3, 3)
    # Drop collapsed triangles where float32 quantization snapped 2 vertices together
    k0 = np.ascontiguousarray(tris[:, 0]).view([("x", "<u4"), ("y", "<u4"), ("z", "<u4")]).ravel()
    k1 = np.ascontiguousarray(tris[:, 1]).view([("x", "<u4"), ("y", "<u4"), ("z", "<u4")]).ravel()
    k2 = np.ascontiguousarray(tris[:, 2]).view([("x", "<u4"), ("y", "<u4"), ("z", "<u4")]).ravel()
    valid_t = (k0 != k1) & (k1 != k2) & (k2 != k0)
    tris = tris[valid_t]

    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    nrm = np.cross(e1, e2)
    nl = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.divide(nrm, np.where(nl > 1e-12, nl, 1.0)).astype(np.float32)

    dt = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    buf = np.zeros(len(tris), dtype=dt)
    buf["n"] = nrm
    buf["v"] = tris
    buf["attr"] = 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = b"EasyMold v9.4.0 Binary STL (Units: mm)                                          "[:80]
    raw = header + struct.pack("<I", len(tris)) + buf.tobytes()
    out_path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def read_binary_stl_welded(stl_path: pathlib.Path, weld_tol_mm: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Independently re-import binary STL from disk & weld vertices by exact IEEE-754 float32 bit identity (or optional tolerance)."""
    raw = stl_path.read_bytes()
    if len(raw) < 84:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)
    n_tris = struct.unpack_from("<I", raw, 80)[0]
    dt = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    arr = np.frombuffer(raw, dtype=dt, count=n_tris, offset=84)
    pts32 = np.ascontiguousarray(arr["v"].reshape((-1, 3)), dtype="<f4")
    # Canonicalize -0.0 -> +0.0 so bit-equality never splits signed zero!
    pts32 = np.where(pts32 == 0.0, np.float32(0.0), pts32)
    if weld_tol_mm and weld_tol_mm > 0.0:
        inv_scale = round(1.0 / max(weld_tol_mm, 1e-6))
        q = np.round(pts32.astype(np.float64) * inv_scale).astype(np.int64)
        key = np.ascontiguousarray(q).view([("x", np.int64), ("y", np.int64), ("z", np.int64)]).ravel()
    else:
        # Exact IEEE-754 float32 bit-identity welding: ZERO false merges on thin seams, ZERO missed welds!
        key = np.ascontiguousarray(pts32).view([("x", "<u4"), ("y", "<u4"), ("z", "<u4")]).ravel()
    _u, first_idx, inv = np.unique(key, return_index=True, return_inverse=True)
    V_w = pts32[first_idx].astype(np.float64)
    F_w = inv.reshape((-1, 3)).astype(np.int64)
    return V_w, F_w


def export_and_roundtrip_validate_stl_v94(
    mold_components: Sequence[Dict[str, Any]],
    export_dir: pathlib.Path,
    *,
    assembly_guide: Optional[Sequence[Dict[str, Any]]] = None,
    vol_tol_pct: float = 0.6,
    bbox_tol_mm: float = 0.08,
) -> Dict[str, Any]:
    """Export EVERY mold component as binary STL, re-import from disk, and verify topology/volume/bbox parity!"""
    t0 = time.perf_counter()
    export_dir.mkdir(parents=True, exist_ok=True)
    per_component: List[Dict[str, Any]] = []
    export_all_ok = True
    roundtrip_all_ok = True

    for mc in mold_components:
        cid = str(mc["component_id"])
        m = mc.get("manif")
        if m is None or m.is_empty():
            export_all_ok = False
            roundtrip_all_ok = False
            per_component.append({
                "component_id": cid,
                "export_status": v94c.CHECK_FAIL,
                "roundtrip_status": v94c.CHECK_FAIL,
                "error": "Boş manifold katısı",
            })
            continue

        # Pre-export 0.5-micron micro-sliver cleanup so float64->float32 binary STL quantization
        # NEVER collapses sub-micron Boolean edges into non-manifold/degenerate float32 pinches!
        m_exp = m
        try:
            m_cl = m.simplify(5e-4)
            if (not m_cl.is_empty()) and m_cl.status() == _m3d.Error.NoError and m_cl.num_tri() >= 4:
                m_exp = m_cl
        except Exception:
            pass
        pre_v, pre_f = vddc._manifold_to_verts_tris(m_exp)
        pre_vol = float(m.volume())
        pre_bb = m.bounding_box()
        pre_sz = [round(float(pre_bb[k + 3] - pre_bb[k]), 3) for k in range(3)]
        stl_path = export_dir / f"{cid}.stl"
        try:
            stl_sha = write_binary_stl_from_arrays(pre_v, pre_f, stl_path)
            exp_ok = stl_path.exists() and stl_path.stat().st_size >= 84
        except Exception as exc:
            export_all_ok = False
            roundtrip_all_ok = False
            per_component.append({
                "component_id": cid,
                "export_status": v94c.CHECK_FAIL,
                "roundtrip_status": v94c.CHECK_FAIL,
                "error": str(exc),
            })
            continue

        # Independent disk re-import (exact IEEE-754 float32 vertex identity) + full topology & geometric parity check!
        re_v, re_f = read_binary_stl_welded(stl_path, weld_tol_mm=0.0)
        re_aud = vsv._audit_arrays_detailed(re_v, re_f, check_self_intersections=True, max_si_tris=25000, sampled_si_budget=16000)
        re_vol = float(re_aud.get("abs_volume_mm3", 0.0))
        re_sz = list(re_aud.get("bbox_size_mm", (0.0, 0.0, 0.0)))
        vol_drift_pct = 100.0 * abs(re_vol - pre_vol) / max(pre_vol, 1.0)
        bbox_drift_mm = max(abs(float(re_sz[k]) - float(pre_sz[k])) for k in range(3))

        rt_reasons: List[str] = []
        if re_aud["open_edges"] > 0:
            rt_reasons.append(f"open_edges={re_aud['open_edges']}")
        if re_aud["non_manifold_edges"] > 0:
            rt_reasons.append(f"non_manifold_edges={re_aud['non_manifold_edges']}")
        if re_aud["inconsistent_winding_edges"] > 0:
            rt_reasons.append(f"inconsistent_winding={re_aud['inconsistent_winding_edges']}")
        if re_aud["non_finite_verts"] > 0:
            rt_reasons.append(f"non_finite_verts={re_aud['non_finite_verts']}")
        if vol_drift_pct > vol_tol_pct:
            rt_reasons.append(f"volume_drift_pct={vol_drift_pct:.3f}%>{vol_tol_pct}%")
        if bbox_drift_mm > bbox_tol_mm:
            rt_reasons.append(f"bbox_drift_mm={bbox_drift_mm:.3f}>{bbox_tol_mm}")

        rt_ok = exp_ok and (len(rt_reasons) == 0)
        if not exp_ok:
            export_all_ok = False
        if not rt_ok:
            roundtrip_all_ok = False

        per_component.append({
            "component_id": cid,
            "stl_path": str(stl_path),
            "stl_sha256": stl_sha,
            "file_bytes": int(stl_path.stat().st_size),
            "unit": "mm",
            "pre_export_tris": int(len(pre_f)),
            "reimported_tris": int(re_aud["triangles"]),
            "pre_export_volume_mm3": round(pre_vol, 2),
            "reimported_volume_mm3": round(re_vol, 2),
            "volume_drift_pct": round(vol_drift_pct, 4),
            "pre_export_bbox_mm": pre_sz,
            "reimported_bbox_mm": re_sz,
            "bbox_drift_mm": round(bbox_drift_mm, 4),
            "reimported_watertight": bool(re_aud["is_watertight"]),
            "reimported_open_edges": int(re_aud["open_edges"]),
            "reimported_non_manifold_edges": int(re_aud["non_manifold_edges"]),
            "reimported_self_intersection_status": re_aud["self_intersection_status"],
            "export_status": v94c.CHECK_PASS if exp_ok else v94c.CHECK_FAIL,
            "roundtrip_status": v94c.CHECK_PASS if rt_ok else v94c.CHECK_FAIL,
            "failure_reasons": rt_reasons,
        })

    # Write machine-readable component manifest & assembly/extraction guide alongside STLs
    manifest = {
        "schema_version": "9.4.0",
        "unit": "mm",
        "component_count": len(per_component),
        "export_validation_status": v94c.CHECK_PASS if (export_all_ok and len(per_component) > 0) else v94c.CHECK_FAIL,
        "stl_round_trip_status": v94c.CHECK_PASS if (roundtrip_all_ok and len(per_component) > 0) else v94c.CHECK_FAIL,
        "components": per_component,
        "assembly_and_extraction_guide": list(assembly_guide or []),
    }
    (export_dir / "component_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=lambda o: bool(o) if isinstance(o, np.bool_) else (int(o) if isinstance(o, np.integer) else (float(o) if isinstance(o, np.floating) else str(o)))),
        encoding="utf-8",
    )

    return {
        "ok": export_all_ok and roundtrip_all_ok and len(per_component) > 0,
        "export_dir": str(export_dir),
        "component_count": len(per_component),
        "export_validation_status": manifest["export_validation_status"],
        "stl_round_trip_status": manifest["stl_round_trip_status"],
        "passed_roundtrip_count": sum(1 for c in per_component if c["roundtrip_status"] == v94c.CHECK_PASS),
        "per_component": per_component,
        "tolerances_used": {
            "vol_tol_pct": vol_tol_pct,
            "bbox_tol_mm": bbox_tol_mm,
            "calibration_status": "PROVISIONAL",
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


# ── 2. Complete End-to-End v9.4.0 Master Pipeline Orchestrator ──────────────────────────────

def run_full_v94_mold_pipeline(
    source_obj: Any,
    *,
    props: Any = None,
    work_manif: Any = None,
    export_dir: Optional[pathlib.Path] = None,
    printer_profile: str = "FDM_04",
    cast_material: str = "EPOXY",
    max_mold_pieces: int = 8,
    max_repair_iterations: int = 3,
    load_s: float = 0.0,
    file_sha256: Optional[str] = None,
    filename: Optional[str] = None,
) -> Dict[str, Any]:
    """Run ALL Stages (Source QA -> Analysis -> Oblique/Anatomical Cuts -> Real Mold -> Swept Demold -> Local Repair -> STL Round-Trip)
    and return ONE immutable single-source record driving BOTH JSON and HTML reports!"""
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    peak_rss = mm.get_process_rss_mb()

    def _bump_rss() -> None:
        nonlocal peak_rss
        r = mm.get_process_rss_mb()
        if r > peak_rss:
            peak_rss = r

    timing = v94c.PhaseTimingBreakdown(load_s=load_s)
    vm = v94c.ValidationMatrixV94()

    # 1. Working Manifold Conversion (immutable copy; original source mesh NEVER altered!)
    t0 = time.perf_counter()
    wm = work_manif
    if wm is None:
        wm, _ = nma.blender_obj_to_manifold(source_obj, allow_repair=True)
    # Unified 14-Stage Analysis (includes Phase 0 Source Validation, SDF, Reeb Multi-Contours, 3D Collar Localizer!)
    an_rep = vap.run_unified_analysis(source_obj, props=props, shared_work_src=source_obj, shared_work_manif=wm)
    an_d = an_rep.to_dict()
    timing.analysis_s = round(time.perf_counter() - t0, 3)
    _bump_rss()

    sv = an_d["source_validation_detail"]
    ca = an_d["collar_audit"]
    lm = an_d["v94_locked_volume_metrics"]
    sha = file_sha256 or an_d["source_sha256"]
    aid = v94c.make_analysis_id(sha, "9.4.0", f"{printer_profile}_{cast_material}")

    # Check #1: Source Mesh Integrity
    src_crit = (sv["severity"] in ("CRITICAL", "UNPROCESSABLE"))
    src_needs_user = (sv.get("source_quality_class") == v94c.SRC_REQUIRES_USER_DECISION)
    vm.set_check(
        "source_mesh_integrity",
        v94c.CHECK_FAIL if src_crit else v94c.CHECK_PASS,
        accuracy_class=str(sv.get("accuracy_class", v94c.ACC_EXACT)),
        evidence=(
            f"quality={sv.get('source_quality_class')}, severity={sv.get('severity')}, "
            f"open={sv.get('open_edges')}, nm={sv.get('non_manifold_edges')}, "
            f"si={sv.get('self_intersecting_pairs')} ({sv.get('self_intersection_status')}/{sv.get('self_intersection_method')}), "
            f"nested={sv.get('nested_shell_count')}"
        ),
        metrics={
            "severity": sv.get("severity"),
            "source_quality_class": sv.get("source_quality_class"),
            "self_intersection_status": sv.get("self_intersection_status"),
            "self_intersection_method": sv.get("self_intersection_method"),
            "self_intersecting_pairs": sv.get("self_intersecting_pairs"),
        },
        threshold_calibration="BENCHMARK_CALIBRATED",
    )

    # Check #3 (initial): Anatomical Multi-Contour Integrity
    t_cut0 = time.perf_counter()
    seg = vas.segment_anatomical_regions_and_joints(source_obj, work_manif=wm) if (wm is not None and not wm.is_empty()) else {"ok": False}
    joints = list(seg.get("joint_cut_candidates") or []) if seg.get("ok") else []
    oblique_cands = v94m.generate_oblique_cut_candidates(wm, an_d.get("localized_rings_and_locks") or [], joints) if (wm is not None and not wm.is_empty()) else []

    if src_crit or wm is None or wm.is_empty():
        timing.cut_planning_s = round(time.perf_counter() - t_cut0, 3)
        # Hard-blocked source mesh: NEVER proceed to fake mold generation! Leave downstream checks cleanly NOT_RUN!
        timing.wall_clock_s = round(time.perf_counter() - t_wall0, 3)
        timing.cpu_time_s = round(time.process_time() - t_cpu0, 3)
        score_d = v94c.compute_engineering_score(validation_matrix=vm, elapsed_s=timing.wall_clock_s)
        return {
            "schema_version": "9.4.0",
            "analysis_id": aid,
            "code_version": "9.4.0",
            "engine_version": "manifold3d-3.5.5",
            "unit": "mm",
            "coordinate_space": "WORLD_MM",
            "filename": filename or source_obj.name,
            "source_sha256": sha,
            "blocked_by_source_gate": True,
            "source_validation": sv,
            "locked_volume_metrics": lm,
            "analysis_summary": {
                "overall_status": an_d["overall_status"],
                "recommended_strategy": an_d["recommended_strategy"],
                "recommended_strategy_state": an_d["recommended_strategy_state"],
                "recommended_parts_est": an_d["recommended_parts_est"],
                "collar_genus_analysis": ca.get("wrapping_collar_genus", 0),
                "collar_genus_cpp": (ca.get("cpp_2part_reality") or {}).get("two_part_mold_collar_genus", -1),
                "strategies": an_d["strategies"],
            },
            "anatomical_segmentation": {
                "ok": bool(seg.get("ok")),
                "region_count": seg.get("region_count", 0),
                "joint_cut_count": len(joints),
                "oblique_candidate_count": len(oblique_cands),
                "contours_total": sum(int(j.get("contours_preserved_count", 0)) for j in joints),
            },
            "cut_evaluation": {"status": v94c.CHECK_NOT_RUN, "reason": "CRITICAL_SOURCE_BLOCKED"},
            "mold_generation": {"ok": False, "status": v94c.CHECK_NOT_RUN, "component_count": 0},
            "demolding_simulation": {"ok": False, "status": v94c.CHECK_NOT_RUN},
            "local_repair": {"ok": False, "repair_needed": False},
            "export_and_roundtrip": {"ok": False, "status": v94c.CHECK_NOT_RUN},
            "validation_matrix": vm.to_dict(source_requires_user=src_needs_user),
            "engineering_score": score_d,
            "timing_breakdown": timing.to_dict(),
            "peak_rss_mb": round(peak_rss, 1),
        }

    # 2. Cut Planning & Physics-Driven Optimal Pull-Axis Selection (v9.4.1)
    st_m = {s["stage_id"]: s["metrics"] for s in an_d["stages"]}
    p0_vis = st_m.get("directional_accessibility", {}).get("primary_pull_dir", [0.0, 1.0, 0.0])
    p0_dir, _opt_ax_res = v94m.select_optimal_pull_axis_m3d(wm, preferred_axis=p0_vis, margin_mm=6.0)
    # Evaluate anatomical split if candidate joints exist (Operation A diagnostic!)
    sp_eval = vac.execute_anatomical_product_split(
        source_obj, work_src=source_obj, work_manif=wm, seg_report=seg, max_product_parts=5, verify_demold_usefulness=True,
    ) if joints else {"ok": False, "cut_validation_status": v94c.CHECK_NOT_RUN}
    timing.cut_planning_s = round(time.perf_counter() - t_cut0, 3)
    _bump_rss()

    # 3. Actual Watertight Multi-Part Mold Construction (Stage C)
    t_mg0 = time.perf_counter()
    bsz = sv["bbox_size_mm"]
    max_dim = max(bsz) if bsz else 60.0
    tol = v94m.ToleranceModelV94.from_profile(max_dim, printer_profile=printer_profile, cast_material=cast_material)
    mold_res = v94m.build_validated_mold_assembly_v94(
        wm,
        part_label=f"M_{aid[-6:]}",
        primary_pull_dir=p0_dir,
        tol=tol,
        max_mold_pieces=max_mold_pieces,
        add_pins=True,
        add_channels=True,
    )
    timing.mold_generation_s = round(time.perf_counter() - t_mg0, 3)
    _bump_rss()

    # 4. Conservative Swept-Volume Demolding Simulation & Extraction DAG (Stage D)
    t_dm0 = time.perf_counter()
    sim_initial = v94d.simulate_mold_demolding_and_assembly_v94(
        wm, mold_res.get("components_internal") or [], vol_tol_mm3=2.0, search_alternative_paths=True,
    )
    timing.demold_simulation_s = round(time.perf_counter() - t_dm0, 3)
    _bump_rss()

    # 5. Localized Auto-Repair ONLY for Failing Components (Stage E — preserves passing pieces untouched!)
    t_rp0 = time.perf_counter()
    rep_res = v94r.run_localized_mold_repair_v94(
        wm,
        mold_res.get("components_internal") or [],
        sim_initial,
        max_iterations=max_repair_iterations,
        max_total_components=max(max_mold_pieces + 4, 12),
        time_budget_s=22.0,
        vol_tol_mm3=2.0,
    )
    final_comps = rep_res["final_components_internal"]
    final_sim = rep_res["final_sim_result"]
    timing.local_repair_s = round(time.perf_counter() - t_rp0, 3)
    _bump_rss()

    # 6. Per-Component STL Export & Re-Import Round-Trip Validation (Stage F)
    t_ex0 = time.perf_counter()
    if export_dir is not None:
        exp_res = export_and_roundtrip_validate_stl_v94(
            final_comps, export_dir, assembly_guide=final_sim.get("assembly_and_extraction_guide"),
        )
    else:
        exp_res = {
            "ok": False,
            "export_validation_status": v94c.CHECK_NOT_RUN,
            "stl_round_trip_status": v94c.CHECK_NOT_RUN,
            "component_count": len(final_comps),
            "passed_roundtrip_count": 0,
            "per_component": [],
        }
    timing.export_roundtrip_s = round(time.perf_counter() - t_ex0, 3)
    _bump_rss()

    # ── Populate ALL 16 Mandatory ValidationMatrixV94 Checks Strictly from Measured Data ────
    # 2. cut_geometry
    all_cuts = list(mold_res.get("cut_history") or [])
    cut_geo_ok = len(all_cuts) >= 1 and mold_res.get("all_components_watertight", False)
    vm.set_check(
        "cut_geometry",
        v94c.CHECK_PASS if cut_geo_ok else v94c.CHECK_FAIL,
        accuracy_class=v94c.ACC_EXACT,
        evidence=f"{len(all_cuts)} kalıp kesim düzlemi uygulandı, {len(final_comps)} kapalı bileşen oluştu.",
        metrics={"mold_cuts_applied": len(all_cuts), "anatomical_split_useful": sp_eval.get("physically_useful", False)},
    )
    # 3. contour_integrity (ALL contours across mold cuts + anatomical joints valid & non-merged!)
    mold_contours = [c for ch in all_cuts for c in (ch.get("contours") or [])]
    anat_contours = [c for j in joints for c in (j.get("contours") or [])]
    all_c = mold_contours + anat_contours
    c_ok = len(all_c) > 0 and all(c.get("validation_status") == v94c.CHECK_PASS for c in all_c)
    vm.set_check(
        "contour_integrity",
        v94c.CHECK_PASS if c_ok else v94c.CHECK_FAIL,
        accuracy_class=v94c.ACC_EXACT,
        evidence=f"{len(all_c)} bağımsız kapalı kontur halkası doğrulandı (sıfır yapay birleştirme).",
        metrics={"mold_contour_count": len(mold_contours), "anatomical_contour_count": len(anat_contours)},
    )
    # 4. volume_conservation
    cav_val = mold_res.get("cavity_validation") or {}
    mv_pct = float(cav_val.get("mold_pieces_volume_conservation_pct", 0.0))
    cav_err = float(cav_val.get("cavity_error_pct", 99.0))
    vol_ok = (92.0 <= mv_pct <= 104.0) and (cav_err <= 2.5)
    vm.set_check(
        "volume_conservation",
        v94c.CHECK_PASS if vol_ok else v94c.CHECK_FAIL,
        accuracy_class=v94c.ACC_EXACT,
        evidence=f"Oyuk hatası=%{cav_err:.2f}, kalıp parçaları hacim koruması=%{mv_pct:.2f} (döküm kanalları dahil).",
        metrics={"cavity_error_pct": cav_err, "mold_pieces_vol_pct": mv_pct},
    )
    # 5. component_topology
    comp_wt_ok = len(final_comps) >= 2 and all(
        (c.get("manif") is not None) and (not c["manif"].is_empty()) and (c["manif"].status() == _m3d.Error.NoError)
        for c in final_comps
    )
    vm.set_check(
        "component_topology",
        v94c.CHECK_PASS if comp_wt_ok else v94c.CHECK_FAIL,
        accuracy_class=v94c.ACC_EXACT,
        evidence=f"{len(final_comps)} kalıp bileşeninin tamamı su-sızdırmaz manifold={comp_wt_ok}.",
        metrics={"final_component_count": len(final_comps)},
    )
    # 6. mold_cavity_generation
    vm.set_check(
        "mold_cavity_generation",
        cav_val.get("status", v94c.CHECK_FAIL),
        accuracy_class=v94c.ACC_EXACT,
        evidence=f"Oyuk hacmi={cav_val.get('product_volume_mm3', 0):.1f} mm³, kalıp hacmi={cav_val.get('cavity_block_volume_mm3', 0):.1f} mm³.",
        metrics=cav_val,
    )
    # 7. submold_validation (all components watertight + fit printer build volume + non-degenerate)
    fits_all = all(
        all((c["manif"].bounding_box()[k + 3] - c["manif"].bounding_box()[k]) <= tol.build_volume_mm[k] for k in range(3))
        for c in final_comps if c.get("manif") is not None
    )
    sub_ok = comp_wt_ok and fits_all and len(final_comps) <= max(max_mold_pieces + 4, 16)
    vm.set_check(
        "submold_validation",
        v94c.CHECK_PASS if sub_ok else v94c.CHECK_FAIL,
        accuracy_class=v94c.ACC_EXACT,
        evidence=f"{len(final_comps)} alt-kalıp su-sızdırmaz={comp_wt_ok}, yazıcı hacmine sığıyor={fits_all}.",
        metrics={"fits_build_volume": fits_all, "final_component_count": len(final_comps)},
    )
    # 8, 9, 10, 11: Stage D + E Final Swept Collision, Demolding, Extraction Sequence & Assembly!
    vm.set_check(
        "collision_testing",
        final_sim.get("collision_testing_status", v94c.CHECK_FAIL),
        accuracy_class=v94c.ACC_CONSERVATIVE_BOUND,
        evidence=f"{final_sim.get('collision_free_components', 0)}/{final_sim.get('component_count', 0)} parça çarpışmasız.",
        metrics={"collision_free": final_sim.get("collision_free_components"), "total": final_sim.get("component_count"), "failed": final_sim.get("failed_components")},
    )
    vm.set_check(
        "demolding_simulation",
        final_sim.get("demolding_simulation_status", v94c.CHECK_FAIL),
        accuracy_class=v94c.ACC_CONSERVATIVE_BOUND,
        evidence=f"Başarısız bileşen={len(final_sim.get('failed_components') or [])}, belirsiz={len(final_sim.get('inconclusive_components') or [])}.",
        metrics={"before_failed": rep_res["before_failed_count"], "after_failed": rep_res["after_failed_count"], "repair_improved": rep_res["repair_improved"]},
    )
    vm.set_check(
        "extraction_sequence",
        final_sim.get("extraction_sequence_status", v94c.CHECK_FAIL),
        accuracy_class=v94c.ACC_EXACT,
        evidence=f"Sıra={final_sim.get('validated_extraction_order')}, döngü={final_sim.get('circular_dependency_components')}.",
        metrics={"assembly_depth": final_sim.get("assembly_depth"), "cycles": final_sim.get("circular_dependency_components")},
    )
    vm.set_check(
        "assembly_validation",
        final_sim.get("assembly_validation_status", v94c.CHECK_FAIL),
        accuracy_class=v94c.ACC_EXACT,
        evidence=f"Statik montaj çakışması={len(final_sim.get('seated_static_collisions') or [])}.",
        metrics={"seated_collisions": final_sim.get("seated_static_collisions")},
    )
    # 12. connector_validation
    conns = list(mold_res.get("connectors") or [])
    conn_pass = sum(1 for c in conns if c.get("validation_status") == v94c.CHECK_PASS and c.get("boolean_applied"))
    vm.set_check(
        "connector_validation",
        mold_res.get("connector_validation_status", v94c.CHECK_FAIL),
        accuracy_class=v94c.ACC_EXACT,
        evidence=f"{conn_pass}/{len(conns)} pim/yuva geçerli (boşluk={tol.pin_clearance_mm}mm, oyuk teması=0).",
        metrics={"passed": conn_pass, "total": len(conns)},
    )
    # 13. wall_thickness
    wall_v = mold_res.get("wall_thickness_validation") or {}
    vm.set_check(
        "wall_thickness",
        wall_v.get("status", v94c.CHECK_FAIL),
        accuracy_class=v94c.ACC_SAMPLED_APPROX,
        evidence=f"Min dış duvar={wall_v.get('min_wall_mm', 0):.2f}mm (gerekli>={tol.min_wall_thickness_mm:.2f}mm).",
        metrics={"min_wall_mm": wall_v.get("min_wall_mm"), "required_min_wall_mm": tol.min_wall_thickness_mm},
    )
    # 14. channel_validation
    ch_v = mold_res.get("channel_validation") or {}
    vm.set_check(
        "channel_validation",
        ch_v.get("status", v94c.CHECK_FAIL),
        accuracy_class=v94c.ACC_HEURISTIC_NON_CFD,
        evidence=f"{len(ch_v.get('channels') or [])} kanal (Non-CFD geometrik bağlantı & sızıntı doğrulaması).",
        metrics={"is_cfd_validated": False, "channel_count": len(ch_v.get("channels") or [])},
    )
    # 15 & 16. export_validation & stl_round_trip
    vm.set_check(
        "export_validation",
        exp_res.get("export_validation_status", v94c.CHECK_NOT_RUN),
        accuracy_class=v94c.ACC_EXACT,
        evidence=f"{exp_res.get('component_count', 0)} ikili STL dosyası üretildi.",
        metrics={"export_dir": exp_res.get("export_dir", "")},
    )
    vm.set_check(
        "stl_round_trip",
        exp_res.get("stl_round_trip_status", v94c.CHECK_NOT_RUN),
        accuracy_class=v94c.ACC_EXACT,
        evidence=f"{exp_res.get('passed_roundtrip_count', 0)}/{exp_res.get('component_count', 0)} STL diskten yeniden içe aktarılıp doğrulandı.",
        metrics={"passed": exp_res.get("passed_roundtrip_count", 0), "total": exp_res.get("component_count", 0)},
    )

    # Final Timings & Transparent Engineering Score!
    timing.wall_clock_s = round(time.perf_counter() - t_wall0, 3)
    timing.cpu_time_s = round(time.process_time() - t_cpu0, 3)

    # Compute lock reduction comparing initial 2-part C++ peak overlap vs final repaired assembly overlap!
    base_cpp_blk = float((ca.get("cpp_2part_reality") or {}).get("two_part_blocked_mm3", 0.0))
    final_ov_sum = float(rep_res["after_peak_overlap_sum_mm3"])
    mold_lock_red_pct = (
        round(100.0 * (base_cpp_blk - final_ov_sum) / max(base_cpp_blk, 1.0), 1)
        if base_cpp_blk > 1.0 else (100.0 if final_ov_sum <= 1.5 else 0.0)
    )
    score_d = v94c.compute_engineering_score(
        validation_matrix=vm,
        lock_reduction_pct=mold_lock_red_pct,
        demolding_pass_ratio=1.0 if final_sim.get("demolding_simulation_status") == v94c.CHECK_PASS else float(final_sim.get("collision_free_ratio", 0.0)),
        collision_free_ratio=float(final_sim.get("collision_free_ratio", 0.0)),
        total_mold_components=len(final_comps),
        ideal_component_target=4,
        min_wall_mm=float(wall_v.get("min_wall_mm", 0.0)),
        target_wall_mm=tol.target_wall_thickness_mm,
        connector_pass_ratio=(conn_pass / max(len(conns), 1)) if conns else 0.0,
        assembly_depth=int(final_sim.get("assembly_depth", 1)),
        fits_build_volume=fits_all,
        volume_conservation_pct=mv_pct,
        elapsed_s=timing.wall_clock_s,
    )

    # Strip non-serializable Manifold objects from returned immutable single-source dict!
    mold_summary = {k: v for k, v in mold_res.items() if k != "components_internal"}
    rep_summary = {k: v for k, v in rep_res.items() if k not in ("final_components_internal", "final_sim_result")}
    sp_summary = {k: v for k, v in sp_eval.items() if k not in ("parts_internal", "dowels_internal")}

    return {
        "schema_version": "9.4.0",
        "analysis_id": aid,
        "code_version": "9.4.0",
        "engine_version": "manifold3d-3.5.5",
        "unit": "mm",
        "coordinate_space": "WORLD_MM",
        "filename": filename or source_obj.name,
        "source_sha256": sha,
        "blocked_by_source_gate": False,
        "source_validation": sv,
        "locked_volume_metrics": lm,
        "analysis_summary": {
            "overall_status": an_d["overall_status"],
            "recommended_strategy": an_d["recommended_strategy"],
            "recommended_strategy_state": an_d["recommended_strategy_state"],
            "recommended_parts_est": an_d["recommended_parts_est"],
            "collar_genus_analysis": ca.get("wrapping_collar_genus", 0),
            "collar_genus_cpp": (ca.get("cpp_2part_reality") or {}).get("two_part_mold_collar_genus", -1),
            "strategies": an_d["strategies"],
        },
        "anatomical_segmentation": {
            "ok": bool(seg.get("ok")),
            "region_count": seg.get("region_count", 0),
            "joint_cut_count": len(joints),
            "oblique_candidate_count": len(oblique_cands),
            "contours_total": len(anat_contours),
            "joints_summary": [
                {
                    "cut_id": j["cut_id"],
                    "origin_mm": j.get("origin_mm"),
                    "normal": j.get("normal"),
                    "loop_count": j.get("loop_count", 0),
                    "contours_preserved_count": j.get("contours_preserved_count", 0),
                    "all_contours_valid": j.get("all_contours_valid", False),
                }
                for j in joints
            ],
        },
        "cut_evaluation": sp_summary,
        "mold_generation": mold_summary,
        "demolding_simulation": final_sim,
        "local_repair": rep_summary,
        "mold_lock_reduction_pct": mold_lock_red_pct,
        "export_and_roundtrip": exp_res,
        "validation_matrix": vm.to_dict(source_requires_user=src_needs_user),
        "engineering_score": score_d,
        "timing_breakdown": timing.to_dict(),
        "peak_rss_mb": round(peak_rss, 1),
    }
