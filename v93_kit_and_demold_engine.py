# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""EasyMold v9.3.0 — Phases 6 & 7: Decoupled KIT_SPLIT Engine & Real Continuous Swept-Volume
Sequential Disassembly Validator (`v93_kit_and_demold_engine.py`).

Enforces two core v9.3 architectural invariants:
  1. PHASE 6 — STRICT DECOUPLING OF PRODUCT SPLITTING vs PER-PART MOLD SPLITTING:
     - Operation A (`v93_anatomical_cutter.execute_anatomical_product_split`) produces watertight
       keyed product sub-parts + assembly dowels.
     - Operation B (`solve_independent_mold_for_part`) evaluates EACH product sub-part
       independently and chooses the MINIMUM valid mold piece count for THAT specific part
       (`2p`, `4p`, `6p`, `8p`, ... — NEVER assuming `K` product parts = `2*K` mold pieces!).
  2. PHASE 7 — REAL CONTINUOUS SWEPT-VOLUME + SEQUENTIAL DISASSEMBLY VALIDATION:
     - Tests EVERY rigid mold piece along its complete continuous removal trajectory (`t in (0, inf)`)
       against BOTH the cast product AND all remaining mold pieces to compute a real dependency
       graph & collision-free removal sequence (`removal_order = 1..N`).
     - Separates `RIGID_SOLID` verification from `FLEXIBLE_SILICONE` classification — rigid tests
       NEVER claim to prove flexible silicone release, and ray visibility NEVER proves demolding!
"""
from __future__ import annotations

import gc
import math
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

import bpy
import numpy as np
from mathutils import Vector

from . import (
    auto_mold_orchestrator as amo,
    native_mesh_accelerator as nma,
    v93_anatomical_cutter as vac,
    v93_anatomical_segmenter as vas,
    v93_data_contracts as vdc,
    v9_deep_demold_cutter as vddc,
)


def validate_mold_assembly_swept_v93(
    piece_manifs: Sequence[Any],
    piece_names: Sequence[str],
    product_manif: Any,
    *,
    piece_materials: Optional[Sequence[str]] = None,
    pixel_mm: float = 0.80,
    max_grid: int = 112,
) -> Dict[str, Any]:
    """Phase 7 authoritative continuous swept-volume & sequential disassembly validator!

    For every piece `M_i`:
      1. Finds the clearest continuous pull direction `d_i` against `product_manif` via
         zero-tunneling orthographic Z-buffer (`exact_continuous_zbuf_sweep`) + exact `M_i.genus()`.
      2. Runs iterative peel-off sequential disassembly: at each step, a remaining rigid piece `M_i`
         is removable iff it clears BOTH `product_manif` AND every OTHER remaining piece `M_j`
         along `d_i`!
      3. Flexible silicone pieces (`FLEXIBLE_SILICONE`) receive explicit separate flexible status
         (`FLEXIBLE_SEPARATE_CHECK`) and are never falsely certified by rigid-body collision!
    """
    t0 = time.perf_counter()
    n_p = len(piece_manifs)
    if n_p == 0 or product_manif is None or product_manif.is_empty():
        return {"ok": False, "all_rigid_clear": False, "error": "Boş kalıp veya ürün geometrisi"}

    mats = list(piece_materials) if piece_materials is not None else [vdc.MAT_RIGID_SOLID] * n_p
    prod_v, prod_t = vddc._manifold_to_verts_tris(product_manif)
    pbb = product_manif.bounding_box()
    m_ctr = Vector(((pbb[0] + pbb[3]) * 0.5, (pbb[1] + pbb[4]) * 0.5, (pbb[2] + pbb[5]) * 0.5))
    max_dim = max(float(pbb[3] - pbb[0]), float(pbb[4] - pbb[1]), float(pbb[5] - pbb[2]), 10.0)
    eff_px = max(float(pixel_mm), max_dim / float(max_grid - 6))
    zcache = vddc.CachedSourceZBuffer26(prod_v, prod_t, pixel_mm=eff_px, max_grid=max_grid)

    # Pre-extract piece meshes & evaluate product-only pull directions
    p_meshes: List[Tuple[np.ndarray, np.ndarray]] = []
    prod_audits: List[Dict[str, Any]] = []
    for i, pm in enumerate(piece_manifs):
        pv, pt = vddc._manifold_to_verts_tris(pm)
        p_meshes.append((pv, pt))
        if mats[i] == vdc.MAT_FLEXIBLE_SILICONE:
            prod_audits.append({
                "name": piece_names[i],
                "material_class": vdc.MAT_FLEXIBLE_SILICONE,
                "product_clear": True,
                "blocked_vol_mm3": 0.0,
                "mold_genus": 0,
                "pull_direction": [0.0, 0.0, 1.0],
                "flexible_note_tr": "Esnek silikon parça — ayrı esnek söküm sınıfı (rijit çarpışma kanıtı değildir).",
            })
            continue
        pr = vddc.find_best_pull_zero_tunnel_m3d(
            pm, product_manif, prod_v, prod_t, m_ctr,
            pixel_mm=eff_px, certify_cpp_on_clear=False, extract_clusters=False, zbuf_cache=zcache,
        )
        p_clear = bool(pr["is_clear"] and int(pr["piece_genus"]) == 0)
        prod_audits.append({
            "name": piece_names[i],
            "material_class": vdc.MAT_RIGID_SOLID,
            "product_clear": p_clear,
            "blocked_vol_mm3": 0.0 if p_clear else round(float(pr["blocked_vol_mm3"]), 1),
            "mold_genus": int(pr["piece_genus"]),
            "pull_direction": [round(float(x), 4) for x in pr["best_dir"]],
        })

    # Sequential Disassembly Peel-Off Loop (inter-piece swept collision + dependency order!)
    remaining = [i for i in range(n_p) if mats[i] == vdc.MAT_RIGID_SOLID]
    removal_order_map: Dict[int, int] = {}
    inter_blockers: Dict[int, List[str]] = {i: [] for i in range(n_p)}
    order_seq: List[str] = []
    step_num = 0

    while remaining:
        peeled_any = False
        for i in list(remaining):
            if not prod_audits[i]["product_clear"]:
                continue
            d_i = prod_audits[i]["pull_direction"]
            pv_i, pt_i = p_meshes[i]
            blocked_by: List[str] = []
            for j in remaining:
                if j == i:
                    continue
                pv_j, pt_j = p_meshes[j]
                sw_ij = vddc.exact_continuous_zbuf_sweep(
                    pv_i, pt_i, pv_j, pt_j, d_i,
                    pixel_mm=eff_px * 1.15, max_grid=min(max_grid, 84),
                    depth_tol_mm=0.65, max_allowed_vol_mm3=3.5, extract_clusters=False,
                )
                if not sw_ij["is_clear"]:
                    blocked_by.append(piece_names[j])
            if not blocked_by:
                step_num += 1
                removal_order_map[i] = step_num
                order_seq.append(piece_names[i])
                remaining.remove(i)
                peeled_any = True
            else:
                inter_blockers[i] = blocked_by
        if not peeled_any:
            break

    # Build final per-piece demold records
    piece_results: List[Dict[str, Any]] = []
    rigid_clear_cnt = 0
    rigid_locked_cnt = 0
    rigid_inter_locked_cnt = 0
    tot_blk_mm3 = 0.0
    tot_genus = 0

    for i in range(n_p):
        aud = prod_audits[i]
        if aud["material_class"] == vdc.MAT_FLEXIBLE_SILICONE:
            piece_results.append({
                **aud,
                "removal_order": 0,
                "inter_piece_blockers": [],
                "status": "FLEXIBLE_SEPARATE_CHECK",
                "accuracy_class": vdc.ACC_SAMPLED,
            })
            continue
        rem_ord = removal_order_map.get(i, 0)
        is_fully_clear = bool(aud["product_clear"] and rem_ord > 0)
        if is_fully_clear:
            rigid_clear_cnt += 1
            st = "PASS"
        else:
            rigid_locked_cnt += 1
            if aud["product_clear"] and rem_ord == 0:
                rigid_inter_locked_cnt += 1
            st = "FAIL"
        tot_blk_mm3 += float(aud["blocked_vol_mm3"])
        tot_genus += int(aud["mold_genus"])
        piece_results.append({
            **aud,
            "removal_order": rem_ord,
            "inter_piece_blockers": inter_blockers.get(i, []) if not is_fully_clear else [],
            "status": st,
            "accuracy_class": vdc.ACC_EXACT if is_fully_clear else vdc.ACC_SAMPLED,
        })

    cyclic_deadlock = bool(rigid_inter_locked_cnt > 0)
    return {
        "ok": True,
        "piece_count": n_p,
        "rigid_clear_count": rigid_clear_cnt,
        "rigid_locked_count": rigid_locked_cnt,
        "rigid_inter_piece_deadlock_count": rigid_inter_locked_cnt,
        "cyclic_dependency_detected": cyclic_deadlock,
        "total_blocked_vol_mm3": round(tot_blk_mm3, 1),
        "total_mold_genus": tot_genus,
        "all_rigid_clear": bool(rigid_locked_cnt == 0 and rigid_clear_cnt > 0),
        "disassembly_order": order_seq,
        "pieces": piece_results,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def solve_independent_mold_for_part(
    part_manif: Any,
    part_id: str,
    *,
    connector_planes: Sequence[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = (),
    wall_mm: float = 7.5,
    max_parts_for_subpart: int = 8,
    max_seconds: float = 16.0,
) -> Dict[str, Any]:
    """Phase 6 Operation B: Solve the MINIMUM valid rigid mold piece count for ONE product sub-part!

    Tests 2-part splits along Y/X/Z (plus axial socket slide-caps when connector sockets exist).
    If clean in 2 pieces -> stops at 2! Only escalates to recursive collar/lock splitting (4/6/8p)
    when the 2-part cavity actually locks, followed by Phase 7 continuous swept sequential validation!
    """
    t0 = time.perf_counter()
    if part_manif is None or part_manif.is_empty():
        return {"ok": False, "part_id": part_id, "error": "Boş alt parça"}

    pbb = part_manif.bounding_box()
    s_lo = Vector((pbb[0], pbb[1], pbb[2]))
    s_hi = Vector((pbb[3], pbb[4], pbb[5]))
    s_sz = s_hi - s_lo
    m_lo = s_lo - Vector((wall_mm, wall_mm, wall_mm))
    m_hi = s_hi + Vector((wall_mm, wall_mm, wall_mm))
    m_ctr = (m_lo + m_hi) * 0.5
    cav_m = nma.carve_cavity_box_m3d(part_manif, m_lo, m_hi)

    # Detach coaxial socket core-pull slide-caps FIRST when female connector sockets exist!
    caps: List[Any] = []
    rem_cav = cav_m
    for orig_c, out_n in connector_planes:
        on_v = Vector(out_n).normalized()
        o_v = Vector(orig_c) + on_v * (-0.06)
        sp_c = nma.split_manifold_by_plane(rem_cav, o_v, on_v, min_vol_mm3=40.0, strict_conserve=True)
        if len(sp_c) >= 2:
            # Side on +out_n is the coaxial slide-cap; side on -out_n is main body cavity!
            cap_side, body_side = [], []
            for seg in sp_c:
                sbb = seg.bounding_box()
                sctr = Vector(((sbb[0] + sbb[3]) * 0.5, (sbb[1] + sbb[4]) * 0.5, (sbb[2] + sbb[5]) * 0.5))
                if (sctr - o_v).dot(on_v) >= 0.0:
                    cap_side.append(seg)
                else:
                    body_side.append(seg)
            if cap_side and body_side:
                caps.extend(cap_side)
                rem_cav = body_side[0] if len(body_side) == 1 else nma._m3d.Manifold.batch_boolean(body_side, nma._m3d.OpType.Add)

    # Find best 2-part split on `rem_cav` among Y, X, Z via real continuous Z-buffer sweep
    src_v, src_t = vddc._manifold_to_verts_tris(part_manif)
    max_d = max(float(s_sz.x), float(s_sz.y), float(s_sz.z), 8.0)
    eff_px = max(0.65, min(1.5, max_d / 90.0))
    best_halves: Optional[List[Any]] = None
    best_sc = None
    for ax_v in ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)):
        hlv = nma.split_manifold_by_plane(rem_cav, m_ctr, ax_v, min_vol_mm3=80.0, strict_conserve=True)
        if len(hlv) < 2:
            continue
        tb, tg = 0.0, 0
        for hm in hlv:
            pv, pt = vddc._manifold_to_verts_tris(hm)
            hbb = hm.bounding_box()
            hctr = np.array([(hbb[0] + hbb[3]) * 0.5, (hbb[1] + hbb[4]) * 0.5, (hbb[2] + hbb[5]) * 0.5])
            sgn = 1.0 if float(np.dot(hctr - np.array([m_ctr.x, m_ctr.y, m_ctr.z]), ax_v)) >= 0.0 else -1.0
            sw = vddc.exact_continuous_zbuf_sweep(pv, pt, src_v, src_t, (ax_v[0] * sgn, ax_v[1] * sgn, ax_v[2] * sgn), pixel_mm=eff_px, max_grid=96, extract_clusters=False)
            hg = max(0, int(hm.genus()))
            tg += hg
            if (not sw["is_clear"]) or hg > 0:
                tb += float(sw.get("swept_vol_mm3", 0.0))
        sc = (tg, tb)
        if best_sc is None or sc < best_sc:
            best_sc = sc
            best_halves = hlv

    # Escalate ONLY the body halves (never re-splitting clean coaxial socket slide-caps!)
    body_pieces = best_halves if best_halves is not None else [rem_cav]
    if best_sc is not None and (best_sc[0] > 0 or best_sc[1] > 1.8) and max_parts_for_subpart > (len(caps) + len(body_pieces)):
        try:
            u_res = vddc.deep_unlock_mold_recursive_m3d(
                body_pieces,
                part_manif,
                (m_ctr.x, m_ctr.y, m_ctr.z),
                max_parts=max(2, int(max_parts_for_subpart) - len(caps)),
                max_seconds=max(10.0, float(max_seconds) - (time.perf_counter() - t0)),
                pixel_mm=max(0.95, eff_px),
                max_grid=76,
            )
            if u_res.get("ok") and u_res.get("states"):
                body_pieces = [st[0] for st in u_res["states"] if st[0] is not None and not st[0].is_empty()]
        except Exception:
            pass
    final_pieces = list(caps) + list(body_pieces)

    p_names = [f"{part_id}_Mold_P{i + 1:02d}" for i in range(len(final_pieces))]
    demold_rep = validate_mold_assembly_swept_v93(final_pieces, p_names, part_manif, pixel_mm=eff_px, max_grid=96)
    lifecycle = vdc.STATE_VALIDATED if demold_rep.get("all_rigid_clear") else vdc.STATE_GENERATED

    return {
        "ok": True,
        "part_id": part_id,
        "mold_piece_count": len(final_pieces),
        "socket_slide_cap_count": len(caps),
        "lifecycle_state": lifecycle,
        "all_rigid_clear": bool(demold_rep.get("all_rigid_clear")),
        "locked_piece_count": int(demold_rep.get("rigid_locked_count", 0)),
        "total_blocked_vol_mm3": float(demold_rep.get("total_blocked_vol_mm3", 0.0)),
        "total_mold_genus": int(demold_rep.get("total_mold_genus", 0)),
        "disassembly_order": demold_rep.get("disassembly_order", []),
        "demold_report": demold_rep,
        "mold_manifs_internal": final_pieces,
        "mold_names_internal": p_names,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def build_verified_kit_split_v93(
    source: Any,
    props: Any = None,
    *,
    context: Any = None,
    work_src: Any = None,
    work_manif: Any = None,
    user_cuts: Optional[Sequence[Dict[str, Any]]] = None,
    max_product_parts: int = 5,
    max_mold_parts_per_subpart: int = 8,
    materialize_in_scene: bool = True,
) -> Dict[str, Any]:
    """Complete Phase 6 + Phase 7 Decoupled KIT_SPLIT pipeline:
      Op A -> Anatomical Product Split + Assembly Connectors (`v93_anatomical_cutter`)
      Op B -> Independent Per-Part Mold Optimization (`solve_independent_mold_for_part`)
      QA   -> Continuous Swept-Volume + Sequential Disassembly Certification (`validate_mold_assembly_swept_v93`)
    """
    t0 = time.perf_counter()
    ctx = context if context is not None else bpy.context
    scene = getattr(ctx, "scene", None)
    if props is None and scene is not None:
        props = getattr(scene, "easymold_props", None)

    wall_mm = float(getattr(props, "margin", 7.5) if props else 7.5)
    clr_mm = float(getattr(props, "v9_connector_clearance_mm", 0.25) if props else 0.25)
    ctype = str(getattr(props, "v9_connector_type", "FLOATING_DOWEL") if props else "FLOATING_DOWEL")

    ws = work_src if work_src is not None else source
    owns_ws = False
    wm = work_manif
    if wm is None and nma.is_available():
        if len(ws.data.polygons) > 20000:
            ws, owns_ws, wm, _ = nma.build_repaired_work_source_obj(source, max_faces=16000, voxel_div=120.0, coll=None)
        else:
            wm, _ = nma.blender_obj_to_manifold(ws, allow_repair=True)

    # Operation A: Product Splitting
    prod_res = vac.execute_anatomical_product_split(
        source, work_src=ws, work_manif=wm, user_cuts=user_cuts,
        connector_type=ctype, clearance_mm=clr_mm,
        max_product_parts=max_product_parts, verify_demold_usefulness=True,
    )
    if not prod_res.get("ok"):
        return {"ok": False, "lifecycle_state": vdc.STATE_INFEASIBLE, "summary_tr": prod_res.get("error", "Ürün bölünemedi")}

    # Operation B: Independent Per-Part Mold Splitting + Phase 7 Swept Demold Validation
    sub_molds: List[Dict[str, Any]] = []
    tot_mold_pieces = 0
    tot_locked = 0
    tot_blk = 0.0
    per_part_counts: List[int] = []
    for p_entry in prod_res["parts_internal"]:
        sm = solve_independent_mold_for_part(
            p_entry["manif"],
            p_entry["part_id"],
            connector_planes=p_entry.get("connector_planes") or (),
            wall_mm=wall_mm,
            max_parts_for_subpart=max_mold_parts_per_subpart,
        )
        sub_molds.append(sm)
        tot_mold_pieces += int(sm.get("mold_piece_count", 0))
        tot_locked += int(sm.get("locked_piece_count", 0))
        tot_blk += float(sm.get("total_blocked_vol_mm3", 0.0))
        per_part_counts.append(int(sm.get("mold_piece_count", 0)))

    # Optional Blender scene materialization (non-overlapping layout beside original immutable source!)
    coll_name = ""
    if materialize_in_scene and scene is not None:
        s_lo, s_hi = amo._aabb_world(source)
        s_sz = s_hi - s_lo
        coll_name = f"EM_V93_KitSplit_{source.name[:20]}"
        old_c = bpy.data.collections.get(coll_name)
        if old_c is not None:
            for o in list(old_c.objects):
                bpy.data.objects.remove(o, do_unlink=True)
            bpy.data.collections.remove(old_c)
        coll = bpy.data.collections.new(coll_name)
        scene.collection.children.link(coll)
        gid = str(uuid.uuid4())[:8]
        coll[amo.GROUP_UUID_PROP] = gid
        coll["easymold_role"] = "v93_kit_split"
        coll["easymold_source_name"] = source.name

        cur_x = float(s_sz.x) + 45.0
        for p_entry, sm in zip(prod_res["parts_internal"], sub_molds):
            pbb = p_entry["manif"].bounding_box()
            p_span_x = float(pbb[3] - pbb[0])
            shift = Vector((cur_x - float(pbb[0]), 0.0, 0.0))
            p_obj = nma.manifold_to_blender_obj(p_entry["manif"], p_entry["part_id"], coll, is_piece=False)
            p_obj.location = p_obj.location + shift
            p_obj["easymold_role"] = "kit_product_part"
            for pm, pnm in zip(sm["mold_manifs_internal"], sm["mold_names_internal"]):
                m_obj = nma.manifold_to_blender_obj(pm, pnm, coll, is_piece=True)
                m_obj.location = m_obj.location + shift + Vector((0.0, float(s_sz.y) + wall_mm * 3.0 + 18.0, 0.0))
                m_obj[amo.GROUP_UUID_PROP] = gid
                m_obj["easymold_role"] = "mold_piece"
            cur_x += p_span_x + wall_mm * 2.5 + 24.0

    if owns_ws and ws is not None and ws is not source:
        try:
            bpy.data.objects.remove(ws, do_unlink=True)
        except Exception:
            pass
    gc.collect()

    all_clear = (tot_locked == 0 and tot_mold_pieces > 0)
    lifecycle = vdc.STATE_VALIDATED if all_clear else vdc.STATE_GENERATED
    elapsed_s = round(time.perf_counter() - t0, 2)

    return {
        "ok": True,
        "executed_strategy": "KIT_SPLIT",
        "lifecycle_state": lifecycle,
        "collection_name": coll_name,
        "product_part_count": prod_res["product_part_count"],
        "dowel_count": prod_res["dowel_count"],
        "total_mold_pieces": tot_mold_pieces,
        "per_part_mold_counts": per_part_counts,
        "locked_piece_count": tot_locked,
        "total_blocked_vol_mm3": round(tot_blk, 1),
        "all_rigid_clear": all_clear,
        "volume_conservation_pct": prod_res["volume_conservation_pct"],
        "applied_product_cuts": prod_res["applied_cuts"],
        "sub_molds": [
            {k: v for k, v in sm.items() if not k.endswith("_internal")}
            for sm in sub_molds
        ],
        "elapsed_s": elapsed_s,
        "summary_tr": (
            f"v9.3 KIT_SPLIT [{lifecycle}]: {prod_res['product_part_count']} ürün parçası + {prod_res['dowel_count']} pim "
            f"-> bağımsız alt-kalıplar {per_part_counts} (toplam {tot_mold_pieces} parça, kilit={tot_locked}, "
            f"çakışma={tot_blk:.1f} mm³, {elapsed_s:.1f}s)."
        ),
    }
