# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Fast Draft-Model Prototype Mold Tester & Contact Inspector (v5.4.0).

Builds a lightweight watertight draft proxy (~16k faces) of ANY 3D model, rapidly
generates a test mold in a few seconds, verifies pre/post proxy deviation (WP-01),
runs full piece-piece & piece-product contact inspection, peel dependency graph (A->B),
and G1-G6 quality gates BEFORE committing to a full-detail production mold!
"""
import gc
import time
from typing import Any, Dict, Optional

import bpy

from . import (
    auto_mold_orchestrator as amo,
    memory_manager as mm,
    mold_qa_validator as mqa,
    quality_gate_engine as qge,
    regional_freeform_mold_engine as rfme,
)


def run_draft_prototype_test(
    source: Any,
    props: Any = None,
    *,
    strategy: Optional[rfme.RegionalStrategy] = None,
    draft_faces: int = 16000,
    keep_draft_mold: bool = False,
    context: Any = None,
) -> Dict[str, Any]:
    """Build & test a fast draft-model prototype mold with full contact & G1-G6 gate inspection."""
    t0 = time.perf_counter()
    ctx = context if context is not None else bpy.context
    if props is None and hasattr(ctx, "scene"):
        props = getattr(ctx.scene, "easymold_props", None)

    if source is None or getattr(source, "type", None) != "MESH" or len(source.data.polygons) < 4:
        return {"ok": False, "digital_pass": False, "summary_tr": "Taslak prototip testi için geçerli 3D mesh seçin."}

    strat = strategy if strategy is not None else rfme.get_10_diverse_strategies()[0]
    draft_strat = rfme.RegionalStrategy(
        strategy_id=f"Draft_{strat.strategy_id}",
        title_tr=f"Taslak Prototip ({strat.title_tr})",
        wall_mm=strat.wall_mm,
        primary_split_axis=strat.primary_split_axis,
        primary_tilt_deg=strat.primary_tilt_deg,
        appendage_cuts_x=strat.appendage_cuts_x,
        vertical_cuts_z=strat.vertical_cuts_z,
        depth_cuts_y=strat.depth_cuts_y,
        use_pca_hard_zone_cuts=False,
        angled_cut_deg=strat.angled_cut_deg,
        enable_easy_merge=False,
        max_pieces=min(strat.max_pieces, 40),
        max_recursive_rounds=6,
    )

    # 1. Build fast watertight draft proxy (~16k faces) and measure exact surface deviation vs original!
    draft_src, created_draft = rfme.prepare_production_source(source, max_faces=draft_faces, coll=None)
    dev = (
        qge.measure_mesh_deviation(source, draft_src)
        if created_draft
        else {"ok": True, "max_mm": 0.0, "p95_mm": 0.0, "mean_mm": 0.0}
    )

    # 2. Build the draft mold & run full 18-pt QA + G1-G7 gates + contact & dependency inspection
    # (Reconstruct MoldQAReport directly from res['qa_report'] to avoid running 18-pt QA twice!)
    coll_name = f"EM_DraftTest_{source.name}"
    res = rfme.build_verified_regional_mold(
        draft_src, draft_strat, props, collection_name=coll_name, context=ctx
    )
    coll = bpy.data.collections.get(coll_name)
    qa_dict = res.get("qa_report", {})
    qa_obj = mqa.MoldQAReport(
        source_name=qa_dict.get("source_name", draft_src.name),
        collection_name=qa_dict.get("collection_name", coll_name),
        overall_status=qa_dict.get("overall_status", "FAIL"),
        production_ready=bool(qa_dict.get("production_ready", False)),
        checks=[mqa.QACheckItem(**c) for c in qa_dict.get("checks", [])],
        bambu_a1_estimate=qa_dict.get("bambu_a1_estimate", {}),
        summary_tr=qa_dict.get("summary_tr", ""),
    )
    gates = qge.evaluate_g1_g7_gates(
        draft_src, coll, props, qa_report=qa_obj, repair_deviation_mm=float(dev.get("p95_mm", 0.0))
    )

    # Cleanup temporary draft objects unless caller explicitly requested keeping them for inspection
    if not keep_draft_mold and coll is not None:
        for o in list(coll.objects):
            rfme._safe_remove_obj(o)
        try:
            bpy.data.collections.remove(coll)
        except Exception:
            pass
    if created_draft:
        rfme._safe_remove_obj(draft_src)
    mm.clear_caches(run_gc=True)
    gc.collect()

    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "ok": True,
        "source_name": source.name,
        "draft_faces": int(draft_faces) if created_draft else len(source.data.polygons),
        "deviation": dev,
        "piece_count": res.get("piece_count", 0),
        "max_islands": res.get("max_islands", 0),
        "production_ready": bool(res.get("production_ready", False)),
        "digital_pass": bool(gates.get("digital_pass", False)),
        "blocking_failed": gates.get("blocking_failed", []),
        "gates": gates.get("gates", []),
        "contacts_summary": gates.get("contacts", {}).get("summary_tr", ""),
        "dependency_summary": gates.get("dependency_graph", {}).get("summary_tr", ""),
        "elapsed_s": elapsed_s,
        "rss_mb": round(mm.get_process_rss_mb(), 1),
        "summary_tr": (
            f"Taslak Prototip Testi ({elapsed_s}s, sapma P95={dev.get('p95_mm', 0):.2f}mm): "
            f"{res.get('piece_count', 0)} parça | {gates['summary_tr']}"
        ),
    }
