# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""EasyMold v9.0.0 — Memory-Controlled Sequential Auto-Mold & Closed-Loop Self-Repair Engine (`v9_auto_pipeline.py`).

Powers the 1-button `SssKolay (Tam Otomatik)` workflow:
  Stage 1: Source Validation & 14-Stage Unified Analysis (`v9_analysis_pipeline`)
  Stage 2: Strategy Selection, Cutting & Partitioning (`nonplanar` / `planar` / `hybrid`)
  Stage 3: Micro-Piece Auto-Merger (`micro_piece_merger`)
  Stage 4: Independent 7-Gate QA & Unified Failure Diagnosis (`v9_failure_taxonomy`)
  Stage 5: Isolated Versioned Self-Repair Loop (max N rounds, RAM/time guarded, independent retest, auto-rollback on regression!)
  Stage 6: Final Version Diff, Telemetry & Scene State Update
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import datetime
import gc
import json
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import bpy

from . import (
    adaptive_region_selector as ars,
    auto_mold_orchestrator as amo,
    character_kit_mold_engine as ckme,
    memory_manager as mm,
    micro_piece_merger as mpm,
    mold_qa_validator as mqa,
    mold_revision_engine as mre,
    native_geometry_bridge as ngb,
    native_mesh_accelerator as nma,
    nonplanar_mold_engine as nme,
    regional_freeform_mold_engine as rfme,
    v93_data_contracts as vdc,
    v9_analysis_pipeline as vap,
    v9_failure_taxonomy as vft,
)


def dispatch_strategy_generation(
    strategy_id: str,
    source: Any,
    props: Any,
    ctx: Any,
    *,
    job: Optional[ngb.JobControl] = None,
) -> Dict[str, Any]:
    """Authoritative v9.3 Strategy Dispatcher — GUARANTEES the strategy chosen by analysis
    is the EXACT generator invoked in production (fixing v9.2's ignored KIT_SPLIT/PLANAR_FAST bug!).
    """
    st = str(strategy_id or "NONE").upper()
    if st == "NONE":
        return {
            "ok": False,
            "executed_strategy": "NONE",
            "collection_name": "",
            "summary_tr": "Hiçbir strateji sert geometri kısıtlarını geçmedi — üretim durduruldu (INFEASIBLE).",
        }

    if st == "PLANAR_FAST":
        saved_wpc = getattr(props, "wizard_part_count", "AUTO") if props is not None else "AUTO"
        try:
            if props is not None:
                props.wizard_part_count = "2"
            strat_2p = rfme.get_10_diverse_strategies()[0]
            res = rfme.build_verified_regional_mold(
                source, strat_2p, props, context=ctx, skip_full_qa=True,
            )
        finally:
            if props is not None:
                try:
                    props.wizard_part_count = saved_wpc
                except Exception:
                    pass
        res = dict(res or {})
        res["executed_strategy"] = "PLANAR_FAST"
        return res

    if st == "KIT_SPLIT":
        from . import v941_kit_production_engine as v95k
        preset = str(getattr(props, "v94_printer_preset", "FDM_04") if props is not None else "FDM_04")
        en_sil = bool(getattr(props, "v95_enable_silhouette_parting", True) if props is not None else True)
        allow_rep = bool(getattr(props, "v95_allow_user_approved_repair", False) if props is not None else False)
        res = v95k.run_v941_kit_production_pipeline(
            source,
            props=props,
            printer_profile=preset,
            max_product_parts=4,
            max_mold_pieces_per_subpart=4,
            max_repair_iterations=int(getattr(props, "v94_max_repair_iterations", 2) if props is not None else 2),
            enable_silhouette_parting=en_sil,
            allow_user_approved_repair=allow_rep,
            materialize_in_scene=True,
            context=ctx,
        )
        ks = res.get("kit_summary") or {}
        res = dict(res or {})
        res["ok"] = (not res.get("blocked_by_source_gate")) and int(ks.get("total_mold_components", 0)) >= 2
        res["executed_strategy"] = "KIT_SPLIT"
        res["summary_tr"] = (
            f"v9.5 KIT_SPLIT: {ks.get('product_part_count', 0)} ürün -> {ks.get('total_mold_components', 0)} kalıp "
            f"(Kilit ↓%{ks.get('product_lock_reduction_pct', 0):.1f}, {ks.get('kit_checks_passed', 0)}/16 kapı)."
        )
        return res

    if st == "HYBRID_SILICONE":
        res = nme.build_nonplanar_graphcut_mold(
            source, props, context=ctx, skip_full_qa=True, job=job,
        )
        res = dict(res or {})
        if res.get("ok") and res.get("collection_name"):
            c_hyb = bpy.data.collections.get(res["collection_name"])
            if c_hyb is not None:
                shore_v = int(getattr(props, "silicone_shore_hardness", 20) if props else 20)
                nme.build_local_silicone_inserts_for_red_pockets(source, c_hyb, shore_hardness=f"{shore_v}A")
        res["executed_strategy"] = "HYBRID_SILICONE"
        return res

    # Default: NONPLANAR (or REGIONAL)
    res = nme.build_nonplanar_graphcut_mold(
        source, props, context=ctx, skip_full_qa=True, job=job,
    )
    res = dict(res or {})
    res["executed_strategy"] = "NONPLANAR" if st not in ("NONPLANAR", "REGIONAL") else st
    return res


@dataclass
class StageTelemetry:
    stage: str
    title_tr: str
    status: str  # PASS | WARNING | FAIL | SKIP | ROLLED_BACK
    duration_s: float
    rss_before_mb: float
    rss_after_mb: float
    detail_tr: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RepairAttemptRecord:
    round_num: int
    action: str
    pre_version: int
    accepted: bool
    pre_rank: List[float]
    post_rank: List[float]
    duration_s: float
    rss_mb: float
    detail_tr: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _diag_rank(diag: vft.FailureDiagnosisReport) -> Tuple[int, int, int, float, int, int]:
    """Strict lexicographical ranking — HARD geometric/demolding failures ALWAYS override piece count!
    Lower tuple is strictly better.
    """
    return (
        int(diag.hard_fail_count),
        int(diag.open_edge_count),
        int(diag.locked_piece_count),
        round(float(diag.total_blocked_vol_mm3), 1),
        int(diag.micro_piece_count),
        int(diag.piece_count),
    )


def _apply_single_repair(
    action: str,
    source: Any,
    coll: Any,
    props: Any,
    ctx: Any,
    shared_work_manif: Any = None,
) -> Dict[str, Any]:
    """Execute ONE failure-specific repair action on `coll`. Never judges acceptance on its own."""
    pieces = amo.get_group_pieces(coll)
    try:
        if action == "TRIM_OVERLAPS" and nma.is_available():
            r = nma.resolve_piece_intersections_m3d(pieces, min_overlap_vol_mm3=0.5, max_trim_ratio=0.12)
            return {"ok": True, "detail_tr": f"C++ çakışma tıraşlama uygulandı ({r})."}

        if action == "MERGE_MICRO_PIECES":
            r = mpm.merge_micro_pieces_in_mold(
                coll, source=source, context=ctx, props=props,
                volume_pct_threshold=3.5, min_volume_mm3=3500.0, min_dim_mm=8.0,
                check_demold=True, repin_after=True, shared_work_manif=shared_work_manif,
            )
            return {"ok": bool(r.get("ok")), "detail_tr": r.get("summary_tr", "")}

        if action == "REPIN_SEAMS":
            r = rfme.repin_mold_collection(coll, props=props, source=source, context=ctx)
            return {"ok": bool(r.get("ok")), "detail_tr": r.get("summary_tr", "")}

        if action == "REPAIR_MANIFOLD":
            r = mre.auto_repair_mold(source, context=ctx)
            return {"ok": bool(getattr(r, "ok", True) if not isinstance(r, dict) else r.get("ok", True)),
                    "detail_tr": getattr(r, "summary_tr", r.get("summary_tr", "Manifold onarımı uygulandı.") if isinstance(r, dict) else "Manifold onarımı uygulandı.")}

        if action == "REBUILD_CHANNELS":
            pcs_now = amo.get_group_pieces(coll)
            if pcs_now:
                s_lo, s_hi = amo._aabb_world(source)
                aabbs = [amo._aabb_world(p) for p in pcs_now]
                from mathutils import Vector
                m_lo = Vector((min(a[0].x for a in aabbs), min(a[0].y for a in aabbs), min(a[0].z for a in aabbs)))
                m_hi = Vector((max(a[1].x for a in aabbs), max(a[1].y for a in aabbs), max(a[1].z for a in aabbs)))
                rfme._carve_open_channels(pcs_now, coll, s_lo, s_hi, m_lo, m_hi, source=source, source_name=source.name, props=props)
                return {"ok": True, "detail_tr": "Dolum ve hava tahliye kanalları dış yüzeye kesintisiz yeniden işlendi."}

        if action == "UNLOCK_LOCKED_PIECES":
            r = mre.autofix_locked_parts(source, context=ctx, props=props)
            # Follow up immediately with micro-piece cleanup so lock-splits never leave fragile chips!
            mpm.merge_micro_pieces_in_mold(
                coll, source=source, context=ctx, props=props,
                volume_pct_threshold=3.0, min_volume_mm3=2500.0, min_dim_mm=7.0,
                check_demold=True, repin_after=True, shared_work_manif=shared_work_manif,
            )
            return {"ok": bool(r.get("ok", False)), "detail_tr": r.get("summary_tr", "Kilitli parçalar hedefli kesimle çözüldü.")}

        if action == "ADD_SILICONE_INSERTS":
            shore_v = int(getattr(props, "silicone_shore_hardness", 20) if props else 20)
            r = nme.build_local_silicone_inserts_for_red_pockets(source, coll, shore_hardness=f"{shore_v}A")
            return {"ok": bool(r.get("ok", False)), "detail_tr": r.get("summary_tr", "Yerel silikon insert eklendi.")}

        if action == "SEPARATE_ISLANDS":
            pcs_now = amo.get_group_pieces(coll)
            from . import symmetric_cut_engine as sce
            sep_cnt = 0
            for p in list(pcs_now):
                if sce.count_mesh_islands(p.data) > 1:
                    rfme._separate_single_object_islands(p, coll, min_vol_mm3=50.0)
                    sep_cnt += 1
            return {"ok": sep_cnt > 0, "detail_tr": f"{sep_cnt} çoklu-adalı parça ayrıldı."}
    except Exception as exc:
        return {"ok": False, "detail_tr": f"{action} hata verdi: {exc}"}
    return {"ok": False, "detail_tr": f"Bilinmeyen onarım eylemi: {action}"}


def run_v9_full_auto_pipeline(
    source: Any,
    props: Any = None,
    *,
    context: Any = None,
    max_repair_rounds: int = 3,
    soft_rss_mb: float = 1350.0,
    hard_rss_mb: float = 2400.0,
    max_seconds: float = 150.0,
    auto_merge_micros: bool = True,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    job: Optional[ngb.JobControl] = None,
) -> Dict[str, Any]:
    """Execute the complete sequential, memory-controlled EasyMold v9 1-button pipeline:
    1. 14-Stage Unified Analysis
    2. Optimal Mold Strategy Generation & Partitioning
    3. Micro-Piece Adjacent-Neighbor Auto-Merger
    4. Independent 7-Gate QA & Unified Failure Diagnosis
    5. Versioned Closed-Loop Self-Repair + Independent Re-Test + Auto-Rollback
    6. Transparent Diff & Memory Telemetry Summary
    """
    t_start = time.perf_counter()
    ctx = context if context is not None else bpy.context
    scene = getattr(ctx, "scene", None)
    if props is None and scene is not None:
        props = getattr(scene, "easymold_props", None)

    if source is None or getattr(source, "type", None) != "MESH" or source.data is None:
        return {"ok": False, "verdict": "FAIL", "summary_tr": "Önce geçerli bir 3B mesh modeli seçin."}

    # Enforce CPU thermal safety (SAFE_2 default!)
    cpu_prof = str(getattr(props, "cpu_safety_profile", "SAFE_2") if props else "SAFE_2")
    ngb.apply_cpu_profile(cpu_prof)
    try:
        if scene is not None and cpu_prof != "FULL":
            scene.render.threads_mode = "FIXED"
            scene.render.threads = 2 if cpu_prof == "SAFE_2" else 4
    except Exception:
        pass

    sha_before = ckme._fast_source_sha256(source)
    telemetry: List[StageTelemetry] = []
    repair_history: List[RepairAttemptRecord] = []
    peak_rss = mm.get_process_rss_mb()

    def _prog(frac: float, msg: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(max(0.0, min(1.0, float(frac))), msg)
            except Exception:
                pass
        if job is not None:
            job.tick(msg)

    def _check_budget(tag: str) -> Optional[str]:
        nonlocal peak_rss
        rss = mm.get_process_rss_mb()
        if rss > peak_rss:
            peak_rss = rss
        if rss > soft_rss_mb:
            mm.enforce_memory_budget(soft_rss_mb=soft_rss_mb)
            mm.purge_vram_orphans()
            gc.collect()
            rss = mm.get_process_rss_mb()
        if rss > hard_rss_mb:
            return f"Bellek sınırı aşıldı ({rss:.0f} MB > {hard_rss_mb:.0f} MB @ {tag}) — güvenli durdurma."
        if (time.perf_counter() - t_start) > max_seconds:
            return f"Süre sınırı aşıldı ({time.perf_counter() - t_start:.1f}s > {max_seconds:.0f}s @ {tag}) — en iyi doğrulanan sürüm korundu."
        wm = getattr(ctx, "window_manager", None)
        if wm is not None and bool(getattr(wm, "easymold_cancel_requested", False)):
            return "Kullanıcı tarafından iptal edildi."
        return None

    # Prepare compact watertight shared working solid ONCE (eliminates duplicate voxel/manifold work!)
    shared_work_src = None
    shared_work_manif = None
    owns_shared = False
    if nma.is_available() and len(source.data.polygons) > 18000:
        try:
            w_o, w_cr, w_m, _wm = nma.build_repaired_work_source_obj(source, max_faces=20000, voxel_div=125.0, coll=None)
            if w_o is not None:
                shared_work_src = w_o
                shared_work_manif = w_m
                owns_shared = bool(w_cr)
        except Exception:
            shared_work_src = None
            shared_work_manif = None
    elif nma.is_available():
        try:
            shared_work_manif, _ = nma.blender_obj_to_manifold(source, allow_repair=True)
        except Exception:
            shared_work_manif = None

    coll = None
    analysis_rep = None
    initial_diag = None
    final_diag = None
    final_qa = None
    initial_pieces = 0
    micro_merged_initial = 0
    halted_reason = ""
    rec_st = "NONE"
    executed_strategy = "NONE"
    dispatch_match = True

    try:
        # =====================================================================
        # STAGE 1: 14-Stage Unified Analysis
        # =====================================================================
        _prog(0.08, "1/5 Model 14-aşamalı analiz ediliyor...")
        rss0 = mm.get_process_rss_mb()
        ts = time.perf_counter()
        analysis_rep = vap.run_unified_analysis(
            source, props, context=ctx, shared_work_src=shared_work_src, shared_work_manif=shared_work_manif, job=job,
        )
        rss1 = mm.get_process_rss_mb()
        peak_rss = max(peak_rss, rss1)
        telemetry.append(StageTelemetry(
            "analysis_14stage", "14-Aşamalı Birleşik Analiz", analysis_rep.overall_status,
            round(time.perf_counter() - ts, 2), round(rss0, 1), round(rss1, 1),
            analysis_rep.recommended_reason_tr[:140],
        ))
        mm.purge_vram_orphans()

        if analysis_rep.overall_status == "FAIL" or analysis_rep.recommended_strategy == "NONE" or analysis_rep.recommended_strategy_state == vdc.STATE_INFEASIBLE:
            return {
                "ok": False,
                "version": "9.3.0",
                "verdict": "FAIL" if analysis_rep.overall_status == "FAIL" else "NEEDS_REVIEW",
                "recommended_strategy": analysis_rep.recommended_strategy,
                "executed_strategy": "NONE",
                "dispatch_match": (analysis_rep.recommended_strategy == "NONE"),
                "strategy_lifecycle_state": vdc.STATE_INFEASIBLE,
                "analysis": analysis_rep.to_dict(),
                "telemetry": [t.to_dict() for t in telemetry],
                "summary_tr": analysis_rep.summary_tr,
            }

        # =====================================================================
        # STAGE 2: Smart Mold Strategy Generation (EXACT Strategy Dispatch!)
        # =====================================================================
        halted_reason = _check_budget("pre_generate") or ""
        if halted_reason:
            return {"ok": False, "verdict": "FAIL", "summary_tr": halted_reason, "telemetry": [t.to_dict() for t in telemetry]}

        rec_st = analysis_rep.recommended_strategy
        _prog(0.28, f"2/5 Kalıp üretiliyor ({rec_st})...")
        rss0 = mm.get_process_rss_mb()
        ts = time.perf_counter()

        saved_wpc = getattr(props, "wizard_part_count", "AUTO") if props is not None else "AUTO"
        saved_method = getattr(props, "mold_method_v8", "AUTO_PARETO") if props is not None else "AUTO_PARETO"
        try:
            if props is not None:
                props.wizard_part_count = "AUTO"
            gen_res = dispatch_strategy_generation(rec_st, source, props, ctx, job=job)
        finally:
            if props is not None:
                try:
                    props.wizard_part_count = saved_wpc
                    props.mold_method_v8 = saved_method
                except Exception:
                    pass

        executed_strategy = str(gen_res.get("executed_strategy", rec_st))
        dispatch_match = (executed_strategy == rec_st)
        cname = gen_res.get("collection_name", "")
        coll = bpy.data.collections.get(cname) if cname else amo.resolve_mold_group(context=ctx, source=source)
        rss1 = mm.get_process_rss_mb()
        peak_rss = max(peak_rss, rss1)
        if coll is None:
            return {
                "ok": False, "version": "9.3.0", "verdict": "FAIL",
                "recommended_strategy": rec_st, "executed_strategy": executed_strategy,
                "dispatch_match": dispatch_match, "strategy_lifecycle_state": vdc.STATE_INFEASIBLE,
                "summary_tr": f"Kalıp üretimi başarısız ({executed_strategy}): {gen_res.get('summary_tr', '')}",
            }

        initial_pieces = len(amo.get_group_pieces(coll))
        # Promote winning strategy lifecycle to GENERATED (still NOT VALIDATED until Stage 4/5 QA!)
        for _st_obj in (analysis_rep.strategies or []):
            if _st_obj.strategy_id == executed_strategy:
                _st_obj.generated_parts = initial_pieces
                if _st_obj.feasible and initial_pieces > 0:
                    _st_obj.lifecycle_state = vdc.STATE_GENERATED
        telemetry.append(StageTelemetry(
            "mold_generation", f"Kalıp Kesim & Parçalama ({executed_strategy})",
            "PASS" if gen_res.get("ok") else "FAIL",
            round(time.perf_counter() - ts, 2), round(rss0, 1), round(rss1, 1),
            f"{coll.name}: {initial_pieces} parça ({executed_strategy})",
        ))
        # Save recoverable baseline snapshot V1 before any micro-merge or repair!
        mre.save_mold_version(coll, label="v9_baseline")
        mm.purge_vram_orphans()
        gc.collect()

        # =====================================================================
        # STAGE 3: Automatic Micro-Piece Adjacent-Neighbor Merger
        # =====================================================================
        if auto_merge_micros and initial_pieces > 2:
            _prog(0.50, "3/5 Mikro parçalar büyük komşularla birleştiriliyor...")
            rss0 = mm.get_process_rss_mb()
            ts = time.perf_counter()
            m_res = mpm.merge_micro_pieces_in_mold(
                coll, source=source, context=ctx, props=props,
                volume_pct_threshold=3.5, min_volume_mm3=3500.0, min_dim_mm=8.0,
                check_demold=True, repin_after=True, shared_work_manif=shared_work_manif,
            )
            micro_merged_initial = int(m_res.get("merges_applied", 0))
            rss1 = mm.get_process_rss_mb()
            peak_rss = max(peak_rss, rss1)
            telemetry.append(StageTelemetry(
                "micro_merge", "Mikro Parça Birleştirme", "PASS",
                round(time.perf_counter() - ts, 2), round(rss0, 1), round(rss1, 1),
                m_res.get("summary_tr", ""),
            ))
            mm.purge_vram_orphans()

        # =====================================================================
        # STAGE 4: Independent 7-Gate QA & Unified Failure Diagnosis
        # =====================================================================
        _prog(0.66, "4/5 Bağımsız 7-Kapı QA testi ve hata teşhisi yapılıyor...")
        rss0 = mm.get_process_rss_mb()
        ts = time.perf_counter()
        final_qa = mqa.run_independent_mold_qa(
            source, coll, props,
            work_source=shared_work_src if owns_shared else None,
        )
        coll["easymold_production_ready"] = bool(final_qa.production_ready)
        coll["easymold_qa_pending"] = False
        initial_diag = vft.diagnose_mold_failures(source, coll, final_qa, props)
        final_diag = initial_diag
        best_rank = _diag_rank(initial_diag)
        rss1 = mm.get_process_rss_mb()
        peak_rss = max(peak_rss, rss1)
        telemetry.append(StageTelemetry(
            "qa_and_diagnosis", "7-Kapı QA & Hata Teşhisi", initial_diag.overall_verdict,
            round(time.perf_counter() - ts, 2), round(rss0, 1), round(rss1, 1),
            initial_diag.summary_tr,
        ))

        # =====================================================================
        # STAGE 5: Closed-Loop Versioned Self-Repair + Independent Re-Test
        # =====================================================================
        tried_actions = set()
        needs_repair = (
            final_diag.hard_fail_count > 0
            or final_diag.open_edge_count > 0
            or final_diag.locked_piece_count > 0
            or final_diag.micro_piece_count > 0
            or (final_diag.piece_count >= 2 and final_diag.pin_count < 2)
        )

        if needs_repair and max_repair_rounds > 0:
            for rnd in range(1, max(1, int(max_repair_rounds)) + 1):
                halted_reason = _check_budget(f"repair_round_{rnd}") or ""
                if halted_reason:
                    break
                next_act = None
                for cand_act in final_diag.prioritized_repairs:
                    if cand_act not in tried_actions and cand_act != "SWITCH_TO_KIT_SPLIT":
                        next_act = cand_act
                        break
                if next_act is None:
                    break
                tried_actions.add(next_act)

                _prog(0.70 + 0.08 * rnd, f"5/5 Otomatik onarım turu {rnd}/{max_repair_rounds}: {next_act}...")
                rss0 = mm.get_process_rss_mb()
                ts = time.perf_counter()
                pre_ver = mre.save_mold_version(coll, label=f"v9_pre_{next_act.lower()}")
                coll["easymold_version"] = int(coll.get("easymold_version", 1)) + 1

                act_res = _apply_single_repair(
                    next_act, source, coll, props, ctx, shared_work_manif=shared_work_manif,
                )
                # Independent re-test against FULL-RESOLUTION original source!
                cand_qa = mqa.run_independent_mold_qa(
                    source, coll, props,
                    work_source=shared_work_src if owns_shared else None,
                )
                cand_diag = vft.diagnose_mold_failures(source, coll, cand_qa, props)
                cand_rank = _diag_rank(cand_diag)

                accepted = bool(cand_rank < best_rank)
                if accepted:
                    final_qa = cand_qa
                    final_diag = cand_diag
                    best_rank = cand_rank
                    coll["easymold_production_ready"] = bool(final_qa.production_ready)
                    coll["easymold_qa_pending"] = False
                    st_lbl = "PASS"
                    det_msg = f"KABUL ({next_act}): {act_res.get('detail_tr', '')}"
                else:
                    # Strict rollback — NEVER keep a regression or useless modification!
                    mre.restore_mold_version(coll, pre_ver)
                    st_lbl = "ROLLED_BACK"
                    det_msg = f"GERİ ALINDI ({next_act}): iyileşme sağlamadı -> V{pre_ver} geri yüklendi."

                rss1 = mm.get_process_rss_mb()
                peak_rss = max(peak_rss, rss1)
                dur_r = round(time.perf_counter() - ts, 2)
                repair_history.append(RepairAttemptRecord(
                    round_num=rnd, action=next_act, pre_version=pre_ver,
                    accepted=accepted, pre_rank=list(best_rank), post_rank=list(cand_rank),
                    duration_s=dur_r, rss_mb=round(rss1, 1), detail_tr=det_msg,
                ))
                telemetry.append(StageTelemetry(
                    f"repair_r{rnd}_{next_act.lower()}", f"Otomatik Onarım #{rnd} ({next_act})",
                    st_lbl, dur_r, round(rss0, 1), round(rss1, 1), det_msg[:140],
                ))
                mm.purge_vram_orphans()
                gc.collect()

                # Stop early if all hard defects, locks & micro-pieces are resolved!
                if (
                    final_diag.hard_fail_count == 0
                    and final_diag.open_edge_count == 0
                    and final_diag.locked_piece_count == 0
                    and final_diag.micro_piece_count == 0
                ):
                    break

        # Final metadata & scene focus
        gid = str(coll.get(amo.GROUP_UUID_PROP, "") or "")
        if scene is not None and gid:
            scene[amo.ACTIVE_GROUP_UUID_PROP] = gid
        final_pieces = amo.get_group_pieces(coll)
        if final_pieces and getattr(ctx, "view_layer", None) is not None:
            try:
                for o in list(ctx.selected_objects):
                    o.select_set(False)
                final_pieces[0].select_set(True)
                ctx.view_layer.objects.active = final_pieces[0]
                ctx.view_layer.update()
            except Exception:
                pass
    finally:
        if owns_shared and shared_work_src is not None:
            rfme._safe_remove_obj(shared_work_src)
        shared_work_manif = None
        mm.purge_vram_orphans()
        gc.collect()

    sha_after = ckme._fast_source_sha256(source)
    source_intact = (sha_before == sha_after)
    total_s = round(time.perf_counter() - t_start, 2)
    accepted_repairs = [r for r in repair_history if r.accepted]

    verdict = final_diag.overall_verdict if final_diag is not None else "FAIL"
    final_p_cnt = final_diag.piece_count if final_diag is not None else 0
    final_pins = final_diag.pin_count if final_diag is not None else 0
    final_locked = final_diag.locked_piece_count if final_diag is not None else 0
    final_micros = final_diag.micro_piece_count if final_diag is not None else 0

    diff_bits = []
    if micro_merged_initial > 0:
        diff_bits.append(f"{micro_merged_initial} mikro parça birleştirildi")
    if accepted_repairs:
        diff_bits.append(f"{len(accepted_repairs)} otomatik onarım kabul edildi ({', '.join(r.action for r in accepted_repairs)})")
    elif repair_history:
        diff_bits.append(f"{len(repair_history)} onarım denendi ancak iyileşme sağlamadığı için güvenli sürüme geri alındı")
    if halted_reason:
        diff_bits.append(halted_reason)
    if diff_bits:
        diff_tr = "; ".join(diff_bits)
        if verdict == "FAIL" and final_locked > 0:
            diff_tr += " — derin kilitler için Kolay Mod > Karakteri Parçala & Kalıpla (Kit) önerilir."
    elif verdict in ("PASS", "PASS_WITH_WARNINGS"):
        diff_tr = "İlk üretim doğrudan doğrulandı (ek onarım gerekmedi)."
    else:
        diff_tr = f"Doğrulama sonucu {verdict}: manuel kesim, silikon insert veya Kit-Split önerilir."

    summary_tr = (
        f"SssKolay v9 [{verdict}]: {final_p_cnt} parça | {final_pins} Pim | Kilit={final_locked} | "
        f"Mikro={final_micros} | {total_s:.1f}s | Zirve RAM={peak_rss:.0f} MB — {diff_tr}"
    )

    prod_ready_flag = bool(getattr(final_qa, "production_ready", False)) if final_qa is not None else False
    final_lifecycle = vdc.STATE_GENERATED
    if prod_ready_flag and verdict == "PASS":
        final_lifecycle = vdc.STATE_PRODUCTION_READY
    elif verdict in ("PASS", "PASS_WITH_WARNINGS") and final_locked == 0:
        final_lifecycle = vdc.STATE_VALIDATED
    for _st_obj in (analysis_rep.strategies if analysis_rep else []):
        if _st_obj.strategy_id == executed_strategy:
            _st_obj.generated_parts = initial_pieces
            _st_obj.validated_parts = final_p_cnt if final_lifecycle in (vdc.STATE_VALIDATED, vdc.STATE_PRODUCTION_READY) else 0
            _st_obj.lifecycle_state = final_lifecycle

    result_payload = {
        "ok": bool(coll is not None and source_intact),
        "version": "9.3.0",
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source_name": source.name,
        "source_sha256_intact": source_intact,
        "collection_name": coll.name if coll else "",
        "recommended_strategy": rec_st,
        "executed_strategy": executed_strategy,
        "dispatch_match": dispatch_match,
        "strategy_lifecycle_state": final_lifecycle,
        "verdict": verdict,
        "production_ready": prod_ready_flag,
        "initial_piece_count": initial_pieces,
        "final_piece_count": final_p_cnt,
        "pin_count": final_pins,
        "locked_piece_count": final_locked,
        "micro_piece_count": final_micros,
        "micro_merged_count": micro_merged_initial,
        "repairs_attempted": len(repair_history),
        "repairs_accepted": len(accepted_repairs),
        "diff_tr": diff_tr,
        "total_duration_s": total_s,
        "peak_rss_mb": round(peak_rss, 1),
        "analysis": analysis_rep.to_dict() if analysis_rep else {},
        "initial_diagnosis": initial_diag.to_dict() if initial_diag else {},
        "final_diagnosis": final_diag.to_dict() if final_diag else {},
        "repair_history": [r.to_dict() for r in repair_history],
        "telemetry": [t.to_dict() for t in telemetry],
        "summary_tr": summary_tr,
    }

    if scene is not None:
        try:
            scene["easymold_v9_pipeline_json"] = json.dumps(result_payload, ensure_ascii=False)[:48000]
            if hasattr(scene, "easymold_wizard_short_status"):
                scene.easymold_wizard_short_status = summary_tr[:220]
        except Exception:
            pass

    _prog(1.0, "Tamamlandı!")
    return result_payload
