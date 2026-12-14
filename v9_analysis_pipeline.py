# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""EasyMold v9.0.0 — Unified 14-Stage Analysis Pipeline (`v9_analysis_pipeline.py`).

Produces ONE structured, versioned, reproducible engineering analysis report (`UnifiedAnalysisReport`)
from a source 3D mesh without ever mutating the original geometry (`SHA-256` preserved).
Explicitly distinguishes `EXACT_GEOMETRIC`, `SAMPLED_APPROX`, and `HEURISTIC_NON_CFD` accuracy levels.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import datetime
import json
import time
from typing import Any, Callable, Dict, List, Optional

import bpy

from . import (
    advanced_topology_analyzer as ata,
    anatomical_region_visualizer as arv,
    auto_mold_orchestrator as amo,
    character_kit_mold_engine as ckme,
    geometric_accessibility_engine as gae,
    geometric_parting_planner as gpp,
    memory_manager as mm,
    native_geometry_bridge as ngb,
    native_mesh_accelerator as nma,
    pouring_engine,
    printer_profiles,
    regional_freeform_mold_engine as rfme,
    topology_anatomy_analyzer as taa,
    v93_data_contracts as vdc,
    v93_source_validator as vsv,
    v94_validation_contracts as v94c,
    vent_engine,
    visibility_feasibility_engine as vfe,
)

ALGORITHM_VERSION = "9.4.0"

ACC_EXACT = vdc.ACC_EXACT
ACC_SAMPLED = vdc.ACC_SAMPLED
ACC_HEURISTIC = vdc.ACC_HEURISTIC


@dataclass
class AnalysisStageResult:
    stage_num: int
    stage_id: str
    title_tr: str
    status: str  # PASS | WARNING | NEEDS_REVIEW | FAIL | SKIP
    confidence: float
    accuracy_level: str
    duration_s: float
    rss_mb: float
    metrics: Dict[str, Any] = field(default_factory=dict)
    geometry_refs: List[str] = field(default_factory=list)
    failure_reason: str = ""
    suggested_next_action: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StrategyEvaluation:
    strategy_id: str
    title_tr: str
    feasible: bool
    hard_blockers: List[str]
    estimated_parts: int
    score: float
    reason_tr: str
    lifecycle_state: str = vdc.STATE_CANDIDATE
    generated_parts: int = 0
    validated_parts: int = 0
    required_cut_candidates_count: int = 0
    validated_cut_candidates_count: int = 0
    demolding_material_class: str = vdc.MAT_RIGID_SOLID
    accuracy_class: str = ACC_SAMPLED

    def __post_init__(self) -> None:
        self.recompute_state_and_score()

    def recompute_state_and_score(self) -> None:
        if len(self.hard_blockers) > 0:
            self.lifecycle_state = vdc.STATE_INFEASIBLE
            self.feasible = False
            self.score = round(min(float(self.score), 39.9), 2)
            self.reason_tr = "; ".join(self.hard_blockers)
        else:
            if self.lifecycle_state == vdc.STATE_INFEASIBLE:
                self.lifecycle_state = vdc.STATE_CANDIDATE
            self.feasible = True

    def to_dict(self) -> Dict[str, Any]:
        self.recompute_state_and_score()
        return asdict(self)


@dataclass
class UnifiedAnalysisReport:
    algorithm_version: str
    generated_at: str
    source_name: str
    source_sha256: str
    overall_status: str  # PASS | PASS_WITH_WARNINGS | NEEDS_REVIEW | FAIL
    recommended_strategy: str  # NONPLANAR | REGIONAL | PLANAR_FAST | HYBRID_SILICONE | KIT_SPLIT | NONE
    recommended_parts_est: int
    recommended_reason_tr: str
    total_duration_s: float
    peak_rss_mb: float
    recommended_strategy_state: str = vdc.STATE_CANDIDATE
    stages: List[AnalysisStageResult] = field(default_factory=list)
    strategies: List[StrategyEvaluation] = field(default_factory=list)
    unreachable_pockets: List[Dict[str, Any]] = field(default_factory=list)
    localized_rings_and_locks: List[Dict[str, Any]] = field(default_factory=list)
    validated_cut_candidates: List[Dict[str, Any]] = field(default_factory=list)
    collar_audit: Dict[str, Any] = field(default_factory=dict)
    source_validation_detail: Dict[str, Any] = field(default_factory=dict)
    v94_locked_volume_metrics: Dict[str, Any] = field(default_factory=dict)
    v94_validation_matrix: Dict[str, Any] = field(default_factory=dict)
    analysis_id: str = ""
    summary_tr: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "analysis_id": self.analysis_id,
            "algorithm_version": self.algorithm_version,
            "generated_at": self.generated_at,
            "source_name": self.source_name,
            "source_sha256": self.source_sha256,
            "overall_status": self.overall_status,
            "recommended_strategy": self.recommended_strategy,
            "recommended_strategy_state": self.recommended_strategy_state,
            "recommended_parts_est": self.recommended_parts_est,
            "recommended_reason_tr": self.recommended_reason_tr,
            "total_duration_s": self.total_duration_s,
            "peak_rss_mb": self.peak_rss_mb,
            "stages": [s.to_dict() for s in self.stages],
            "strategies": [st.to_dict() for st in self.strategies],
            "unreachable_pockets": list(self.unreachable_pockets),
            "localized_rings_and_locks": list(self.localized_rings_and_locks),
            "validated_cut_candidates": list(self.validated_cut_candidates),
            "collar_audit": dict(self.collar_audit),
            "source_validation_detail": dict(self.source_validation_detail),
            "v94_locked_volume_metrics": dict(self.v94_locked_volume_metrics),
            "v94_validation_matrix": dict(self.v94_validation_matrix),
            "summary_tr": self.summary_tr,
        }

    def to_text_tr(self) -> str:
        lines = [
            f"=== EasyMold v{self.algorithm_version} — Birleşik 14-Aşamalı Model Analiz Raporu ===",
            f"Model     : {self.source_name} (SHA-256: {self.source_sha256[:16]}...)",
            f"Durum     : {self.overall_status} | Önerilen Yöntem: {self.recommended_strategy} (~{self.recommended_parts_est} parça)",
            f"Gerekçe   : {self.recommended_reason_tr}",
            f"Telemetri : Süre={self.total_duration_s:.2f}s | Zirve RAM={self.peak_rss_mb:.1f} MB",
            "-" * 78,
        ]
        for st in self.stages:
            lines.append(
                f"  {st.stage_num:02d}. [{st.status:<12}] {st.title_tr:<30} | Doğruluk={st.accuracy_level:<17} | "
                f"Güven=%{st.confidence * 100:3.0f} | {st.duration_s:.2f}s"
            )
            if st.failure_reason:
                lines.append(f"      -> Sorun: {st.failure_reason}")
            if st.suggested_next_action:
                lines.append(f"      -> Öneri: {st.suggested_next_action}")
        if self.strategies:
            lines.append("-" * 78)
            lines.append("Strateji Değerlendirmesi (Önce Sert Geometri Kısıtları, Sonra Puan):")
            for ev in self.strategies:
                flg = "UYGUN" if ev.feasible else "ENGELLİ"
                lines.append(f"  - [{flg:<7}] {ev.strategy_id:<16} | ~{ev.estimated_parts:2d}p | Skor={ev.score:5.1f} | {ev.reason_tr}")
        return "\n".join(lines)


def run_unified_analysis(
    source: Any,
    props: Any = None,
    *,
    context: Any = None,
    shared_work_src: Any = None,
    shared_work_manif: Any = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    job: Optional[ngb.JobControl] = None,
) -> UnifiedAnalysisReport:
    """Execute all 14 structured analysis stages cleanly on `source` with strict memory hygiene."""
    t_all = time.perf_counter()
    ctx = context if context is not None else bpy.context
    if props is None and getattr(ctx, "scene", None) is not None:
        props = getattr(ctx.scene, "easymold_props", None)

    stages: List[AnalysisStageResult] = []
    peak_rss = mm.get_process_rss_mb()

    def _tick(idx: int, label: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(idx, 14, label)
            except Exception:
                pass
        if job is not None:
            job.tick(f"analysis_stage_{idx:02d}")

    def _rec(stage_num: int, stage_id: str, title_tr: str, status: str, conf: float, acc: str,
             t0: float, metrics: Dict[str, Any], refs: Optional[List[str]] = None,
             fail_r: str = "", next_act: str = "") -> None:
        nonlocal peak_rss
        rss = mm.get_process_rss_mb()
        if rss > peak_rss:
            peak_rss = rss
        stages.append(AnalysisStageResult(
            stage_num=stage_num,
            stage_id=stage_id,
            title_tr=title_tr,
            status=status,
            confidence=round(float(conf), 3),
            accuracy_level=acc,
            duration_s=round(time.perf_counter() - t0, 3),
            rss_mb=round(rss, 1),
            metrics=metrics,
            geometry_refs=list(refs or []),
            failure_reason=fail_r,
            suggested_next_action=next_act,
        ))

    # Stage 1: Source Validation
    _tick(1, "1/14 Kaynak doğrulama...")
    t0 = time.perf_counter()
    if source is None or getattr(source, "type", None) != "MESH" or source.data is None or len(source.data.polygons) == 0:
        _rec(1, "source_validation", "Kaynak Doğrulama", "FAIL", 1.0, ACC_EXACT, t0,
             {"valid": False}, fail_r="Geçerli bir 3B mesh nesnesi seçilmedi.", next_act="Sahneden bir 3B model seçin.")
        return UnifiedAnalysisReport(
            algorithm_version=ALGORITHM_VERSION,
            generated_at=datetime.datetime.now().isoformat(timespec="seconds"),
            source_name=getattr(source, "name", "NONE"),
            source_sha256="",
            overall_status="FAIL",
            recommended_strategy="NONE",
            recommended_strategy_state=vdc.STATE_INFEASIBLE,
            recommended_parts_est=0,
            recommended_reason_tr="Geçerli mesh yok.",
            total_duration_s=round(time.perf_counter() - t_all, 3),
            peak_rss_mb=round(peak_rss, 1),
            stages=stages,
            summary_tr="Kaynak model geçersiz (FAIL).",
        )

    sha = ckme._fast_source_sha256(source)
    s_lo, s_hi = amo._aabb_world(source)
    s_sz = s_hi - s_lo
    n_verts = len(source.data.vertices)
    n_polys = len(source.data.polygons)
    is_valid_scale = min(s_sz.x, s_sz.y, s_sz.z) >= 0.5 and max(s_sz.x, s_sz.y, s_sz.z) <= 2000.0
    _rec(
        1, "source_validation", "Kaynak Doğrulama",
        "PASS" if is_valid_scale else "WARNING",
        1.0, ACC_EXACT, t0,
        {"verts": n_verts, "faces": n_polys, "bbox_mm": [round(float(s_sz[k]), 2) for k in range(3)], "sha256": sha[:16]},
        refs=[source.name],
        fail_r="" if is_valid_scale else "Model boyutları aşırı küçük (<0.5 mm) veya aşırı büyük (>2000 mm).",
        next_act="" if is_valid_scale else "Model ölçeğini mm birimine göre kontrol edin.",
    )

    # Prepare compact watertight working copy + C++ manifold ONCE (ZERO duplicate voxelization!)
    work_src = shared_work_src
    work_manif = shared_work_manif
    owns_work = False
    if work_src is None and nma.is_available() and n_polys > 20000:
        try:
            w_o, w_cr, w_m, _meta = nma.build_repaired_work_source_obj(source, max_faces=18000, voxel_div=120.0, coll=None)
            if w_o is not None:
                work_src = w_o
                work_manif = w_m
                owns_work = bool(w_cr)
        except Exception:
            work_src = source
    if work_src is None:
        work_src = source
    if work_manif is None and nma.is_available():
        try:
            work_manif, _ = nma.blender_obj_to_manifold(work_src, allow_repair=True)
        except Exception:
            work_manif = None

    normalized_pockets: List[Dict[str, Any]] = []
    localized_rings: List[Dict[str, Any]] = []
    validated_cuts: List[Dict[str, Any]] = []
    collar_audit: Dict[str, Any] = {}
    source_val_detail: Dict[str, Any] = {}

    try:
        # Stage 2: Deep Source Geometry Validation + Mandatory Post-Repair Re-Audit (Phase 2!)
        _tick(2, "2/14 Derin geometri & onarım doğrulaması...")
        t0 = time.perf_counter()
        sval = vsv.validate_source_mesh_full(source, work_obj=work_src, work_manif=work_manif)
        open_e = int(sval.open_edges)
        non_manif_e = int(sval.non_manifold_edges)
        degen_t = int(sval.degenerate_tris)
        n_comp_exact = int(sval.connected_components)
        is_wt_orig = bool(sval.is_watertight)
        repair_ok = bool(sval.repair_safe and (work_manif is not None and not work_manif.is_empty()))
        if sval.severity in ("UNPROCESSABLE", "CRITICAL"):
            geo_st = "FAIL"
        elif sval.severity == "WARNING":
            geo_st = "WARNING"
        else:
            geo_st = "PASS"
        source_val_detail = sval.to_dict()
        _rec(
            2, "geometry_validation", "Derin Geometri & Manifold Doğrulama", geo_st, 0.99, sval.accuracy_class, t0,
            {
                "open_edges": open_e,
                "non_manifold_edges": non_manif_e,
                "degenerate_tris": degen_t,
                "duplicate_verts": sval.duplicate_verts,
                "duplicate_faces": sval.duplicate_faces,
                "inconsistent_winding_edges": sval.inconsistent_winding_edges,
                "self_intersecting_pairs": sval.self_intersecting_pairs,
                "self_intersection_checked": sval.self_intersection_checked,
                "connected_components": n_comp_exact,
                "nested_shell_count": sval.nested_shell_count,
                "volume_inverted": sval.volume_inverted,
                "watertight": is_wt_orig,
                "severity": sval.severity,
                "repair_applied": sval.repair_applied,
                "repair_safe": sval.repair_safe,
                "post_repair_revalidated": sval.post_repair_revalidated,
            },
            refs=[source.name],
            fail_r="; ".join(sval.critical_blockers or sval.warnings_tr)[:260],
            next_act="" if geo_st == "PASS" else (
                "Onarılmış kopya yeniden doğrulandı; kritik topoloji uyarısı mevcut."
                if geo_st == "WARNING" else "Kritik kaynak mesh hatası çözülmeden üretime geçilemez."
            ),
        )

        # Stage 3: Topology Analysis (EXACT connected_components & exact C++ product genus!)
        _tick(3, "3/14 Topoloji analizi...")
        t0 = time.perf_counter()
        drep = taa.analyze_domain_and_topology(work_src)
        sem = ata.analyze_model_semantic(work_src)
        n_comp = n_comp_exact
        try:
            genus_est = max(0, int(work_manif.genus())) if (work_manif is not None and not work_manif.is_empty()) else 0
        except Exception:
            genus_est = 0
        topo_st = "PASS" if (n_comp == 1 and genus_est <= 2) else "WARNING"
        _rec(
            3, "topology_analysis", "Topoloji & Anatomik Alan", topo_st, float(drep.confidence), ACC_EXACT if work_src is source else ACC_SAMPLED, t0,
            {"domain": drep.domain, "domain_tr": drep.domain_tr, "components": n_comp, "connected_components": n_comp,
             "genus": genus_est, "symmetry_axis": drep.bilateral_symmetry_axis,
             "is_organic": bool(drep.domain in (taa.DOMAIN_ANATOMY, taa.DOMAIN_HYBRID))},
            refs=[source.name],
            fail_r="" if topo_st == "PASS" else f"Çoklu bileşen ({n_comp}) veya topolojik genus ({genus_est}) kilit riskini artırır.",
            next_act="" if topo_st == "PASS" else "Çok parçalı halka-kırıcı kesim veya anatomik Kit-Split değerlendirin.",
        )

        # Stage 4: Feature Detection
        _tick(4, "4/14 Özellik & uzuv tespiti...")
        t0 = time.perf_counter()
        dims_sorted = sorted((float(s_sz.x), float(s_sz.y), float(s_sz.z)))
        slenderness = dims_sorted[2] / max(dims_sorted[0], 0.1)
        thin_risk = dims_sorted[0] < 6.0 or slenderness > 5.0
        _rec(
            4, "feature_detection", "Geometrik Özellik & İnce Uzuv", "WARNING" if thin_risk else "PASS", 0.85, ACC_SAMPLED, t0,
            {"min_dim_mm": round(dims_sorted[0], 2), "max_dim_mm": round(dims_sorted[2], 2), "slenderness": round(slenderness, 2),
             "semantic_class": getattr(sem, "model_class", "UNKNOWN")},
            refs=[source.name],
            fail_r="İnce veya uzun çıkıntılı geometri (kırılma/hava cebi riski)." if thin_risk else "",
            next_act="Ek hava deliği ve dengeli duvar kalınlığı önerilir." if thin_risk else "",
        )

        # Stage 5: Region Segmentation (Phase 3 SDF + Concavity + C++ Reeb Curve-Skeleton!)
        _tick(5, "5/14 Anatomik SDF & eklem segmentasyonu...")
        t0 = time.perf_counter()
        reg_rep = arv.decompose_geometric_regions(work_src)
        anat_seg: Dict[str, Any] = {}
        try:
            from . import v93_anatomical_segmenter as _vas
            anat_seg = _vas.segment_anatomical_regions_and_joints(work_src, work_manif=work_manif)
        except Exception as _exc_s:
            anat_seg = {"ok": False, "error": str(_exc_s)}
        anat_regions = list(anat_seg.get("regions") or []) if anat_seg.get("ok") else []
        anat_joints = list(anat_seg.get("joint_cut_candidates") or []) if anat_seg.get("ok") else []
        n_regs = max(len(anat_regions), int(reg_rep.get("region_count", len(reg_rep.get("regions", [])))))
        _rec(
            5, "region_segmentation", "Anatomik SDF & Bölge Segmentasyonu", "PASS" if n_regs >= 2 else "WARNING", 0.88 if anat_seg.get("ok") else 0.75, ACC_SAMPLED, t0,
            {
                "region_count": n_regs,
                "anatomical_region_count": len(anat_regions),
                "anatomical_regions": [r["region_id"] for r in anat_regions],
                "anatomical_joint_cuts": len(anat_joints),
                "sdf_summary_mm": anat_seg.get("sdf_summary_mm", {}),
                "note_tr": str(anat_seg.get("summary_tr") or reg_rep.get("note_tr", ""))[:160],
            },
            refs=[source.name],
        )

        # Stage 6: Undercut Detection
        _tick(6, "6/14 Ters açı (undercut) tespiti...")
        t0 = time.perf_counter()
        zrep = gae.analyze_easy_hard_zones(work_src, n_fibonacci=24, max_samples=450)
        hard_pct = float(zrep.get("hard_zone_pct", 0.0))
        hard_cnt = len(zrep.get("hard_zones", []))
        uc_st = "PASS" if hard_pct < 5.0 else ("WARNING" if hard_pct < 22.0 else "NEEDS_REVIEW")
        _rec(
            6, "undercut_detection", "Ters Açı (Undercut) Tespiti", uc_st, 0.88, ACC_SAMPLED, t0,
            {"hard_zone_pct": round(hard_pct, 2), "hard_zone_count": hard_cnt},
            refs=[source.name],
            fail_r="" if hard_pct < 5.0 else f"Yüzeyin %{hard_pct:.1f}'inde {hard_cnt} ters açı (undercut) bölgesi tespit edildi.",
            next_act="" if hard_pct < 5.0 else "Çok parçalı non-planar kalıp veya anatomik ürün bölme önerilir.",
        )

        # Stage 7 & 8: Visibility Analysis & Directional Accessibility (Preliminary metric ONLY — normalized pockets!)
        _tick(7, "7-8/14 Görünürlük & yön erişilebilirliği...")
        t0 = time.perf_counter()
        vis = vfe.analyze_visibility_and_feasibility(work_src, max_analysis_tris=6500, job=job)
        two_pct = float(vis.get("easy_2part_pct", vis.get("two_part_green_pct", 0.0)))
        multi_pct = float(vis.get("multi_directional_pct", vis.get("multi_part_orange_pct", 0.0)))
        red_pct = float(vis.get("unreachable_void_pct", 0.0))
        raw_pockets = list(vis.get("unreachable_pockets", []))
        normalized_pockets = [vdc.normalize_pocket_record(pk, i + 1).to_dict() for i, pk in enumerate(raw_pockets)]
        n_pockets = len(normalized_pockets)
        valid_pocket_locs = sum(1 for pk in normalized_pockets if pk.get("centroid_valid"))
        vis_st = "PASS" if red_pct < 0.5 else ("WARNING" if red_pct < 3.0 else "NEEDS_REVIEW")
        _rec(
            7, "visibility_analysis", "58-Yönlü Görünürlük Haritası (Ön Eleme)", vis_st, 0.94, ACC_SAMPLED, t0,
            {
                "two_part_green_pct": round(two_pct, 2),
                "multi_part_orange_pct": round(multi_pct, 2),
                "unreachable_red_pct": round(red_pct, 2),
                "red_pocket_count": n_pockets,
                "valid_pocket_centroids": valid_pocket_locs,
            },
            refs=[source.name],
            fail_r="" if red_pct < 0.5 else f"%{red_pct:.2f} doğrusal erişilemez iç cep ({n_pockets} cep).",
            next_act="" if red_pct < 0.5 else "Esnek silikon kalıp veya anatomik Geçmeli Ürün Kiti (Kit-Split) gerekir.",
        )

        t0_8 = time.perf_counter()
        best_pair = vis.get("primary_axis_pair", vis.get("best_antipodal_pair", (2, 3)))
        dirs26 = vis.get("directions_26")
        if dirs26 is None:
            dirs26 = vis.get("dirs26")
        p0_vec = [round(float(x), 3) for x in dirs26[best_pair[0]]] if dirs26 is not None else [0.0, 1.0, 0.0]
        _rec(
            8, "directional_accessibility", "Yön Erişilebilirliği", "PASS" if two_pct >= 55.0 else "WARNING", 0.93, ACC_SAMPLED, t0_8,
            {"primary_pull_dir": p0_vec, "primary_pair_coverage_pct": round(two_pct, 2)},
            refs=[source.name],
        )

        # Stage 9: Candidate Pull Directions (Greedy Set Cover)
        _tick(9, "9/14 Çekme yönü kombinasyonları...")
        t0 = time.perf_counter()
        est_dirs = 2 if (two_pct >= 94.0 and hard_pct < 4.0) else (4 if two_pct >= 84.0 else (6 if two_pct >= 72.0 else 8))
        vis_mat = vis.get("visibility_matrix")
        if vis_mat is None:
            vis_mat = vis.get("vis_mat")
        tri_areas = vis.get("tri_areas")
        if tri_areas is None:
            tri_areas = vis.get("areas")
        if vis_mat is not None and tri_areas is not None and dirs26 is not None:
            try:
                from . import nonplanar_mold_engine as nme
                sel_d = nme.select_pull_directions_set_cover(
                    vis_mat, dirs26, tri_areas, best_pair, max_directions=8,
                )
                est_dirs = max(2, len(sel_d))
            except Exception:
                pass
        _rec(
            9, "candidate_pull_directions", "Aday Çekme Yönleri (Set-Cover)", "PASS", 0.90, ACC_SAMPLED, t0,
            {"set_cover_dir_count": est_dirs, "primary_dir": p0_vec},
            refs=[source.name],
        )

        # Stage 10: Candidate Parting Surfaces (FIXED exact planner keys + geometric validation!)
        _tick(10, "10/14 Ayrım yüzeyi adayları...")
        t0 = time.perf_counter()
        pplan = gpp.build_geometric_parting_plan(work_src, decomposition=reg_rep, zone_report=zrep, context=ctx)
        raw_families = list(pplan.get("plan_families") or []) if isinstance(pplan, dict) else []
        raw_primaries = list(pplan.get("primary_candidates") or []) if isinstance(pplan, dict) else []
        raw_locals = list(pplan.get("local_candidates") or []) if isinstance(pplan, dict) else []
        raw_necks = int(pplan.get("neck_candidates_found", 0)) if isinstance(pplan, dict) else 0

        bb_lo_t = (float(s_lo.x), float(s_lo.y), float(s_lo.z))
        bb_hi_t = (float(s_hi.x), float(s_hi.y), float(s_hi.z))
        valid_primaries = [
            vdc.validate_raw_parting_candidate(c, bb_lo_t, bb_hi_t, cut_kind="MOLD_PARTING_PRIMARY")
            for c in raw_primaries
        ]
        valid_locals = [
            vdc.validate_raw_parting_candidate(c, bb_lo_t, bb_hi_t, cut_kind="MOLD_PARTING_LOCAL")
            for c in raw_locals
        ]
        valid_primary_cnt = sum(1 for c in valid_primaries if c.geometrically_valid)
        valid_local_cnt = sum(1 for c in valid_locals if c.geometrically_valid) + len(anat_joints)
        valid_family_cnt = 0
        for fam in raw_families:
            pc_v = vdc.validate_raw_parting_candidate(fam.get("primary_cut") or {}, bb_lo_t, bb_hi_t, cut_kind="MOLD_PARTING_PRIMARY")
            if pc_v.geometrically_valid:
                valid_family_cnt += 1
        validated_cuts = list(anat_joints) + [c.to_dict() for c in (valid_primaries + valid_locals) if c.geometrically_valid]

        ps_st = "PASS" if (valid_family_cnt > 0 or len(anat_joints) > 0) else "NEEDS_REVIEW"
        _rec(
            10, "candidate_parting_surfaces", "Ayrım Yüzeyi & Anatomik Eklem Adayları", ps_st, 0.90 if (valid_family_cnt > 0 or anat_joints) else 0.40, ACC_SAMPLED, t0,
            {
                "parting_families": valid_family_cnt,
                "raw_plan_families": len(raw_families),
                "valid_primary_candidates": valid_primary_cnt,
                "valid_local_candidates": valid_local_cnt,
                "anatomical_joint_candidates": len(anat_joints),
                "local_neck_candidates": max(raw_necks, len(anat_joints)),
            },
            refs=[source.name],
            fail_r="" if ps_st == "PASS" else "Geometrik olarak geçerli ayrım/eklem yüzeyi adayı üretilemedi.",
            next_act="" if ps_st == "PASS" else "Manuel kesim eğrisi veya esnek silikon kalıp değerlendirin.",
        )

        # Stage 11: Mold Strategy Evaluation (3D C++ Reality Check FIRST -> Hard Gates -> 5-State Lifecycle!)
        _tick(11, "11/14 C++ 3B kilit testi & strateji seçimi...")
        t0 = time.perf_counter()
        collar_est_min = 0
        collar_est_max = 0
        collar_genus = 0
        collar_clusters = 0
        base_2p_blk_mm3 = 0.0
        base_2p_blk_pct = 0.0
        best_collar_axis = "Y"
        try:
            from . import v93_collar_localizer as _vcl
            c_an = _vcl.localize_collars_and_verify(
                work_src,
                work_manif=work_manif,
                primary_pull_dir=p0_vec,
                props=props,
                context=ctx,
                two_part_green_pct=two_pct,
                unreachable_red_pct=red_pct,
                set_cover_dirs=est_dirs,
                candidate_cuts=validated_cuts,
            )
            if c_an.get("ok"):
                collar_audit = c_an
                collar_est_min = int(c_an.get("estimated_rigid_parts_min", 0))
                collar_est_max = int(c_an.get("estimated_rigid_parts_max", 0))
                collar_genus = int(c_an.get("wrapping_collar_genus", 0))
                collar_clusters = int(c_an.get("distinct_lock_clusters", 0))
                base_2p_blk_mm3 = float(c_an.get("base_2part_blocked_mm3", 0.0))
                base_2p_blk_pct = float(c_an.get("base_2part_blocked_pct", 0.0))
                best_collar_axis = str(c_an.get("best_base_axis", "Y"))
                localized_rings = list(c_an.get("localized_rings_and_locks") or [])
        except Exception as _exc_c:
            collar_audit = {"ok": False, "error": str(_exc_c)}

        est_np_p = max(2, collar_est_min if collar_est_min > 0 else est_dirs)
        source_unrepairable = (geo_st == "FAIL")

        strategies: List[StrategyEvaluation] = []

        # 1) Rigid 2-Part Fast Planar — ALL blockers evaluated BEFORE construction & enforced via recompute!
        blk_2p: List[str] = []
        if source_unrepairable:
            blk_2p.append("Kaynak mesh kritik topoloji hatasına sahip ve onarılamadı")
        if valid_primary_cnt == 0:
            blk_2p.append("Geçerli ana ayırma düzlemi adayı bulunamadı")
        if two_pct < 92.0:
            blk_2p.append(f"2-parça yüzey görünürlüğü düşük (%{two_pct:.1f} < %92)")
        if red_pct > 0.5:
            blk_2p.append(f"Erişilemez iç cep var (%{red_pct:.2f})")
        if collar_genus > 0:
            blk_2p.append(f"3B C++ testte kapalı halka (genus={collar_genus}) — sert 2-parça imkansız")
        if base_2p_blk_mm3 > 1.8:
            blk_2p.append(f"3B C++ 2-parça süpürme çakışması={base_2p_blk_mm3:.0f} mm³ (%{base_2p_blk_pct:.1f})")
        s_planar = StrategyEvaluation(
            "PLANAR_FAST", "Hızlı Düzlemsel 2-Parça", len(blk_2p) == 0, blk_2p, 2,
            95.0 if not blk_2p else max(10.0, two_pct * 0.35),
            "Basit geometri için en hızlı ve az parçalı aday (henüz üretilmedi/doğrulanmadı)." if not blk_2p else "; ".join(blk_2p),
            lifecycle_state=vdc.STATE_CANDIDATE if not blk_2p else vdc.STATE_INFEASIBLE,
            required_cut_candidates_count=1,
            validated_cut_candidates_count=valid_primary_cnt,
            demolding_material_class=vdc.MAT_RIGID_SOLID,
        )
        strategies.append(s_planar)

        # 2) Non-Planar & Deep Collar-Breaking Multi-Piece
        blk_np: List[str] = []
        if source_unrepairable:
            blk_np.append("Kaynak mesh kritik topoloji hatasına sahip ve onarılamadı")
        if valid_family_cnt == 0:
            blk_np.append("Geçerli ayrım yüzeyi ailesi yok (parting_families=0)")
        if red_pct > 3.5:
            blk_np.append(f"Yüksek erişilemez iç cep (%{red_pct:.1f} > %3.5) — sert kalıp yetersiz")
        np_score = round(max(42.0, 92.0 - est_np_p * 1.15 - red_pct * 4.0), 1)
        s_nonplanar = StrategyEvaluation(
            "NONPLANAR", "Derin Halka-Kırıcı + Non-Planar Çok Parçalı Sert", len(blk_np) == 0, blk_np, est_np_p,
            np_score if not blk_np else 25.0,
            f"~{est_np_p}–{max(est_np_p + 2, collar_est_max)} parça aday (halka={collar_genus}, 2P-kilit={base_2p_blk_mm3:.0f} mm³, cep=%{red_pct:.2f})."
            if not blk_np else "; ".join(blk_np),
            lifecycle_state=vdc.STATE_CANDIDATE if not blk_np else vdc.STATE_INFEASIBLE,
            required_cut_candidates_count=max(1, collar_genus),
            validated_cut_candidates_count=valid_family_cnt + valid_local_cnt,
            demolding_material_class=vdc.MAT_RIGID_SOLID,
        )
        strategies.append(s_nonplanar)

        # 3) Flexible Silicone / Hybrid (explicit FLEXIBLE_SILICONE classification!)
        single_mat_mode = str(getattr(props, "v9_single_material_mode", "RIGID_ONLY") if props else "RIGID_ONLY").upper()
        blk_hyb: List[str] = []
        if source_unrepairable:
            blk_hyb.append("Kaynak mesh kritik topoloji hatasına sahip ve onarılamadı")
        if single_mat_mode == "RIGID_ONLY":
            blk_hyb.append("Tek malzeme sert kalıp seçili — esnek silikon devre dışı")
        s_silicone = StrategyEvaluation(
            "HYBRID_SILICONE", "Esnek Silikon + 2-Parça Sert Dış Kabuk", len(blk_hyb) == 0, blk_hyb,
            3 if single_mat_mode == "SOFT_ONLY" else est_np_p,
            round(94.0 if single_mat_mode == "SOFT_ONLY" else (89.0 if red_pct >= 0.4 else 76.0), 1) if not blk_hyb else 28.0,
            "Esnek silikon döküm + 2-parça dış destek kabuğu (ayrı esnek söküm sınıfı)."
            if not blk_hyb else "; ".join(blk_hyb),
            lifecycle_state=vdc.STATE_CANDIDATE if not blk_hyb else vdc.STATE_INFEASIBLE,
            required_cut_candidates_count=1,
            validated_cut_candidates_count=valid_primary_cnt,
            demolding_material_class=vdc.MAT_FLEXIBLE_SILICONE,
        )
        strategies.append(s_silicone)

        # 4) Anatomical Keyed Product Kit-Split + Per-Part Independent Rigid Sub-Molds
        # NEVER hardcoded feasible=True! Requires repairable source + valid local/region cut candidates!
        blk_kit: List[str] = []
        if source_unrepairable:
            blk_kit.append("Kaynak mesh kritik topoloji hatasına sahip ve onarılamadı")
        if valid_family_cnt == 0 and valid_local_cnt == 0:
            blk_kit.append("Geçerli anatomik/lokal kesim adayı bulunamadı (cut_candidates=0)")
        if n_regs < 2 and valid_local_cnt == 0:
            blk_kit.append("Bölünebilir anatomik bölge adayı yok (regions<2)")
        kit_est_parts = max(4, min(est_np_p, max(6, int(round(est_np_p * 0.75 / 2.0) * 2))))
        # v9.4 Dynamic Pre-Generation Candidate Score (NEVER hardcoded constant 92.0! Capped <= 74 until generated & validated!)
        cpp_blk_pct = float((collar_audit.get("cpp_2part_reality") or {}).get("two_part_blocked_pct", base_2p_blk_pct))
        sdf_med = float((anat_seg.get("sdf_summary_mm") or {}).get("median", 4.0)) if isinstance(anat_seg, dict) else 4.0
        n_valid_j = sum(1 for jc in anat_joints if jc.get("all_contours_valid", True))
        kit_score_raw = (
            62.0
            + min(12.0, n_valid_j * 2.2)
            + min(8.0, cpp_blk_pct * 0.18)
            - min(16.0, max(0, kit_est_parts - 8) * 0.72)
            - min(10.0, collar_genus * 0.28)
            - (4.0 if sdf_med < 2.2 else 0.0)
        )
        kit_score = round(max(44.0, min(74.0, kit_score_raw)), 2)
        s_kit = StrategyEvaluation(
            "KIT_SPLIT", "Anatomik Bağlantılı Ürün Bölme + Bağımsız Sert Alt-Kalıplar", len(blk_kit) == 0, blk_kit,
            kit_est_parts,
            kit_score if not blk_kit else 22.0,
            f"ADAY (henüz üretilmedi/doğrulanmadı): Ürünü anatomik eklemlerden bölüp ayrı alt-kalıp üretir "
            f"(halka={collar_genus}, C++ 2P-kilit=%{cpp_blk_pct:.1f}, eklem={n_valid_j}, tahmini=~{kit_est_parts}p)."
            if not blk_kit else "; ".join(blk_kit),
            lifecycle_state=vdc.STATE_CANDIDATE if not blk_kit else vdc.STATE_INFEASIBLE,
            required_cut_candidates_count=2,
            validated_cut_candidates_count=valid_local_cnt,
            demolding_material_class=vdc.MAT_RIGID_SOLID,
        )
        strategies.append(s_kit)

        # Guarantee every strategy state & score is freshly synchronized after ALL checks
        for s_item in strategies:
            s_item.recompute_state_and_score()

        feasible_s = [s for s in strategies if s.feasible]
        feasible_s.sort(key=lambda s: (-s.score, s.estimated_parts))
        if feasible_s:
            winner_s = feasible_s[0]
            strat_stage_st = "PASS"
        else:
            winner_s = StrategyEvaluation(
                "NONE", "Uygun Doğrulanabilir Aday Bulunamadı", False,
                ["Tüm stratejiler sert geometri/kesim kısıtlarına takıldı"], 0, 0.0,
                "Manuel kesim eğrisi, kaynak mesh onarımı veya esnek silikon modu gerekli.",
                lifecycle_state=vdc.STATE_INFEASIBLE,
            )
            strat_stage_st = "NEEDS_REVIEW"

        _rec(
            11, "mold_strategy_evaluation", "Strateji & Kısıt Değerlendirmesi", strat_stage_st, 0.90, ACC_SAMPLED, t0,
            {
                "winner": winner_s.strategy_id,
                "winner_state": winner_s.lifecycle_state,
                "estimated_parts": winner_s.estimated_parts,
                "score": winner_s.score,
                "collar_genus": collar_genus,
                "base_2part_blocked_mm3": base_2p_blk_mm3,
                "base_2part_blocked_pct": base_2p_blk_pct,
                "collar_axis": best_collar_axis,
            },
            refs=[source.name],
            fail_r="" if strat_stage_st == "PASS" else winner_s.reason_tr,
            next_act=winner_s.reason_tr,
        )

        # Stage 12: Pour & Vent Feasibility (Explicitly tagged HEURISTIC_NON_CFD — never claimed as CFD!)
        _tick(12, "12/14 Döküm & hava kanalı fizibilitesi...")
        t0 = time.perf_counter()
        p_rep = pouring_engine.analyze_pouring(work_src, props)
        v_rep = vent_engine.analyze_venting(work_src, props)
        sprue_r = round(float(getattr(p_rep, "recommended_sprue_r_mm", 3.5)), 2)
        vent_cnt = len(getattr(v_rep, "vents", []))
        _rec(
            12, "pour_vent_feasibility", "Dolum & Hava Tahliye (Heuristik / Non-CFD)", "PASS" if sprue_r >= 2.0 else "WARNING", 0.78, ACC_HEURISTIC, t0,
            {
                "recommended_sprue_r_mm": sprue_r,
                "detected_vent_peaks": vent_cnt,
                "gravity_fill_dir": [0.0, 0.0, -1.0],
                "is_cfd_validated": False,
                "accuracy_class": ACC_HEURISTIC,
            },
            refs=[source.name],
        )

        # Stage 13: Printability Estimation (Includes mold outer wall margin vs printer build volume!)
        _tick(13, "13/14 Yazıcı tabla & malzeme uyumu...")
        t0 = time.perf_counter()
        margin_mm = float(getattr(props, "margin", 10.0) if props else 10.0)
        printer_id = str(getattr(props, "wizard_printer_profile", "BAMBU_256") if props else "BAMBU_256")
        cast_id = str(getattr(props, "wizard_cast_preset", "RESIN_EPOXY") if props else "RESIN_EPOXY")
        mold_outer_mm = [round(float(s_sz[k]) + 2.0 * margin_mm, 2) for k in range(3)]
        fit = printer_profiles.check_printer_and_material(
            (float(s_sz.x), float(s_sz.y), float(s_sz.z)),
            printer_id=printer_id, cast_preset_id=cast_id, margin_mm=margin_mm,
        )
        fit_st = "PASS" if fit.status == "PASS" else "WARNING"
        _rec(
            13, "printability_estimation", "3B Yazıcı & Döküm Uyumu", fit_st, 0.95, ACC_EXACT, t0,
            {
                "printer": printer_id,
                "cast_preset": cast_id,
                "margin_mm": margin_mm,
                "mold_outer_bbox_mm": mold_outer_mm,
                "fits_build_volume": fit.status == "PASS",
                "fit_status": fit.status,
            },
            refs=[source.name],
            fail_r="" if fit_st == "PASS" else fit.summary_tr,
        )

        # Stage 14: Demolding Feasibility Summary (Honest 3D C++ collar/collision driven!)
        _tick(14, "14/14 Kalıptan çıkarma özeti...")
        t0 = time.perf_counter()
        two_part_clear = (collar_genus == 0 and base_2p_blk_mm3 <= 1.8 and red_pct < 0.5)
        dm_st = "PASS" if two_part_clear else "NEEDS_REVIEW"
        _rec(
            14, "demolding_feasibility", "Çıkarılabilirlik Fizibilitesi", dm_st, 0.92, ACC_SAMPLED, t0,
            {
                "two_part_rigid_clear": two_part_clear,
                "rigid_multipart_candidate": (not source_unrepairable) and (red_pct < 3.5 or winner_s.strategy_id == "KIT_SPLIT"),
                "flexible_review_required": red_pct >= 0.4 or collar_genus >= 2,
                "estimated_min_pieces": winner_s.estimated_parts,
                "winner_lifecycle_state": winner_s.lifecycle_state,
            },
            refs=[source.name],
            fail_r="" if two_part_clear else f"2-parça sert kalıp kilitli (halka={collar_genus}, çakışma={base_2p_blk_mm3:.0f} mm³).",
            next_act=winner_s.reason_tr,
        )
    finally:
        if owns_work and work_src is not None and work_src is not source:
            rfme._safe_remove_obj(work_src)
        mm.purge_vram_orphans()

    statuses = [s.status for s in stages]
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "NEEDS_REVIEW" in statuses or winner_s.lifecycle_state == vdc.STATE_INFEASIBLE:
        overall = "NEEDS_REVIEW"
    elif "WARNING" in statuses:
        overall = "PASS_WITH_WARNINGS"
    else:
        overall = "PASS"

    tot_dur = round(time.perf_counter() - t_all, 2)
    reason_tr = (
        f"Aday yöntem [{winner_s.lifecycle_state}]: {winner_s.title_tr} (~{winner_s.estimated_parts} parça). "
        f"Sebep: {winner_s.reason_tr}"
    )
    summary_tr = (
        f"14-Aşamalı Analiz v{ALGORITHM_VERSION} [{overall}]: {source.name} ({n_polys:,} yüz) -> "
        f"{winner_s.strategy_id} [{winner_s.lifecycle_state}] (~{winner_s.estimated_parts}p) | {tot_dur:.1f}s | {peak_rss:.0f} MB"
    )
    # Build honest initial 16-Check ValidationMatrixV94 (all unexecuted mold/demold/export checks remain NOT_RUN!)
    vm94 = v94c.ValidationMatrixV94()
    vm94.set_check(
        "source_mesh_integrity",
        v94c.CHECK_FAIL if source_unrepairable else v94c.CHECK_PASS,
        accuracy_class=str(source_val_detail.get("accuracy_class", ACC_EXACT)),
        evidence=f"severity={source_val_detail.get('severity')}, quality={source_val_detail.get('source_quality_class')}, si_status={source_val_detail.get('self_intersection_status')}",
        metrics={
            "severity": source_val_detail.get("severity"),
            "source_quality_class": source_val_detail.get("source_quality_class"),
            "self_intersection_status": source_val_detail.get("self_intersection_status"),
            "open_edges": source_val_detail.get("open_edges"),
            "non_manifold_edges": source_val_detail.get("non_manifold_edges"),
        },
        threshold_calibration="BENCHMARK_CALIBRATED",
    )
    all_contours_ok = all(jc.get("all_contours_valid", True) for jc in anat_joints) if anat_joints else False
    vm94.set_check(
        "contour_integrity",
        v94c.CHECK_PASS if (len(anat_joints) > 0 and all_contours_ok) else (v94c.CHECK_FAIL if len(anat_joints) > 0 else v94c.CHECK_NOT_RUN),
        accuracy_class=v94c.ACC_EXACT,
        evidence=f"{len(anat_joints)} anatomik eklem kesiti, tüm bağımsız konturlar korundu={all_contours_ok}",
        metrics={"joint_cuts": len(anat_joints), "total_contours": sum(int(jc.get("contours_preserved_count", 0)) for jc in anat_joints)},
        threshold_calibration="BENCHMARK_CALIBRATED",
    )
    locked_m94 = dict(collar_audit.get("locked_volume_metrics") or {})
    aid94 = v94c.make_analysis_id(sha, ALGORITHM_VERSION)

    rep = UnifiedAnalysisReport(
        analysis_id=aid94,
        algorithm_version=ALGORITHM_VERSION,
        generated_at=datetime.datetime.now().isoformat(timespec="seconds"),
        source_name=source.name,
        source_sha256=sha,
        overall_status=overall,
        recommended_strategy=winner_s.strategy_id,
        recommended_strategy_state=winner_s.lifecycle_state,
        recommended_parts_est=winner_s.estimated_parts,
        recommended_reason_tr=reason_tr,
        total_duration_s=tot_dur,
        peak_rss_mb=round(peak_rss, 1),
        stages=stages,
        strategies=strategies,
        unreachable_pockets=normalized_pockets,
        localized_rings_and_locks=localized_rings,
        validated_cut_candidates=validated_cuts,
        collar_audit=collar_audit,
        source_validation_detail=source_val_detail,
        v94_locked_volume_metrics=locked_m94,
        v94_validation_matrix=vm94.to_dict(
            source_requires_user=(source_val_detail.get("source_quality_class") == v94c.SRC_REQUIRES_USER_DECISION)
        ),
        summary_tr=summary_tr,
    )

    if getattr(ctx, "scene", None) is not None:
        try:
            ctx.scene["easymold_v9_analysis_json"] = json.dumps(rep.to_dict(), ensure_ascii=False)[:48000]
        except Exception:
            pass
    return rep
