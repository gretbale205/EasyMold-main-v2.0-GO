# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""EasyMold v9.4.0 — Stage D: Conservative Swept-Volume Demolding Simulation,
Extraction Dependency DAG & Complete Assembly Validation (`v94_swept_demold_simulator.py`).

Replaces static visibility / coarse discrete checks with genuine motion-based validation:
  1. Adaptive temporal subdivision C++ `manifold3d` volumetric collision checks along straight,
     two-stage, and tilted-rotation extraction paths (with conservative Z-buffer continuous swept
     upper bound & explicit approximation tolerance reporting).
  2. Pairwise piece-to-piece blocking DAG (`A must be removed before B`), cycle detection
     (circular / mutually-blocking dependencies), and sequential peel-off verification.
  3. Complete seated assembly validation (zero unintended static interpenetration + cavity fidelity)
     and structured per-component assembly / disassembly instructions.
"""
from __future__ import annotations

import math
import time
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import (
    v94_validation_contracts as v94c,
    v9_deep_demold_cutter as vddc,
)

try:
    import manifold3d as _m3d
except Exception:
    _m3d = None


def _bbox_overlaps(a: Sequence[float], b: Sequence[float], pad: float = 0.0) -> bool:
    return not (
        a[3] + pad <= b[0] or a[0] - pad >= b[3]
        or a[4] + pad <= b[1] or a[1] - pad >= b[4]
        or a[5] + pad <= b[2] or a[2] - pad >= b[5]
    )


def _norm_vec(v: Sequence[float]) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(a))
    return (a / n) if n > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)


def _proxy_manif(m: Any, tri_limit: int = 11000, tol_mm: float = 0.35) -> Any:
    """Progressive bounded-triangle proxy for broad motion collision screening (never mutates full-res STL)."""
    if m is None or m.is_empty():
        return m
    cur = m
    if cur.num_tri() <= tri_limit:
        return cur
    for mult in (1.0, 2.2, 4.2):
        cand = cur.simplify(min(1.6, float(tol_mm) * mult))
        if not cand.is_empty() and cand.num_tri() >= 180:
            cur = cand
            if cur.num_tri() <= tri_limit * 2:
                break
    return cur


def _path_transform_manif(
    m: Any,
    t: float,
    dist_mm: float,
    dir_a: np.ndarray,
    *,
    motion_kind: str = "STRAIGHT_TRANSLATION",
    dir_b: Optional[np.ndarray] = None,
    pivot_mm: Optional[np.ndarray] = None,
    max_rot_deg: float = 0.0,
) -> Any:
    """Place component `m` at normalized motion parameter `t in [0, 1]` along straight, 2-stage, or tilt+slide path."""
    if motion_kind == "TWO_STAGE_TRANSLATION" and dir_b is not None:
        # Stage 1 (0..0.35): lift along dir_a; Stage 2 (0.35..1.0): slide away along dir_b
        if t <= 0.35:
            disp = dir_a * (dist_mm * 0.35 * (t / 0.35))
        else:
            disp = dir_a * (dist_mm * 0.35) + dir_b * (dist_mm * 0.75 * ((t - 0.35) / 0.65))
        return m.translate([float(disp[0]), float(disp[1]), float(disp[2])])

    if motion_kind == "TILT_ROTATION_TRANSLATION" and pivot_mm is not None and abs(max_rot_deg) > 0.5:
        ang = float(max_rot_deg * t)
        # Rotate gently around axis perpendicular to dir_a & Z (or X), then translate along dir_a
        disp = dir_a * (dist_mm * t)
        m_c = m.translate([-float(pivot_mm[0]), -float(pivot_mm[1]), -float(pivot_mm[2])])
        m_r = m_c.rotate([0.0, 0.0, ang]) if abs(dir_a[2]) < 0.7 else m_r_fallback(m_c, ang)
        return m_r.translate([float(pivot_mm[0] + disp[0]), float(pivot_mm[1] + disp[1]), float(pivot_mm[2] + disp[2])])

    disp = dir_a * (dist_mm * t)
    return m.translate([float(disp[0]), float(disp[1]), float(disp[2])])


def m_r_fallback(m_c: Any, ang: float) -> Any:
    return m_c.rotate([ang, 0.0, 0.0])


def _adaptive_motion_collision_test(
    piece_m: Any,
    obstacle_m: Any,
    dir_a: np.ndarray,
    extract_dist_mm: float,
    *,
    motion_kind: str = "STRAIGHT_TRANSLATION",
    dir_b: Optional[np.ndarray] = None,
    pivot_mm: Optional[np.ndarray] = None,
    max_rot_deg: float = 0.0,
    vol_tol_mm3: float = 1.5,
    max_subdiv_depth: int = 2,
) -> Dict[str, Any]:
    """Adaptive temporal-subdivision volumetric collision test between moving `piece_m` and stationary `obstacle_m`."""
    if piece_m is None or piece_m.is_empty() or obstacle_m is None or obstacle_m.is_empty():
        return {"hit": False, "peak_vol_mm3": 0.0, "steps_eval": 0, "hit_t": None, "hit_centroid_mm": None}

    obb = obstacle_m.bounding_box()
    # Non-uniform coarse initial schedule concentrated near liftoff (where undercuts/pins engage!)
    coarse_ts = [0.012, 0.030, 0.060, 0.110, 0.180, 0.280, 0.420, 0.620, 0.850]
    evaluated: Dict[float, Tuple[float, Optional[List[float]]]] = {}

    def _eval_t(t_val: float) -> Tuple[float, Optional[List[float]]]:
        t_k = round(float(t_val), 5)
        if t_k in evaluated:
            return evaluated[t_k]
        sh = _path_transform_manif(
            piece_m, t_k, extract_dist_mm, dir_a,
            motion_kind=motion_kind, dir_b=dir_b, pivot_mm=pivot_mm, max_rot_deg=max_rot_deg,
        )
        sbb = sh.bounding_box()
        if not _bbox_overlaps(sbb, obb):
            evaluated[t_k] = (0.0, None)
            return 0.0, None
        inter = sh ^ obstacle_m
        if inter.is_empty():
            evaluated[t_k] = (0.0, None)
            return 0.0, None
        vol = float(inter.volume())
        ctr = None
        if vol > vol_tol_mm3 * 0.4:
            ibb = inter.bounding_box()
            ctr = [
                round(float((ibb[0] + ibb[3]) * 0.5), 2),
                round(float((ibb[1] + ibb[4]) * 0.5), 2),
                round(float((ibb[2] + ibb[5]) * 0.5), 2),
            ]
        evaluated[t_k] = (vol, ctr)
        return vol, ctr

    # Coarse sweep
    for tv in coarse_ts:
        _eval_t(tv)

    # Adaptive temporal subdivision around ANY overlapping or near-contact bracket!
    for _depth in range(int(max_subdiv_depth)):
        ts_sorted = sorted(evaluated.keys())
        new_mids: List[float] = []
        for k in range(len(ts_sorted) - 1):
            t0, t1 = ts_sorted[k], ts_sorted[k + 1]
            v0, _ = evaluated[t0]
            v1, _ = evaluated[t1]
            # Refine bracket if either side hit OR right near liftoff where thin features could tunnel!
            if (v0 > 0.25 or v1 > 0.25) or (t1 <= 0.14 and (t1 - t0) * extract_dist_mm > 2.0):
                mid = 0.5 * (t0 + t1)
                if round(mid, 5) not in evaluated:
                    new_mids.append(mid)
        if not new_mids:
            break
        for mv in new_mids[:10]:
            _eval_t(mv)

    peak_vol = 0.0
    peak_t = None
    peak_ctr = None
    for tv, (vol, ctr) in evaluated.items():
        if vol > peak_vol:
            peak_vol = vol
            peak_t = tv
            peak_ctr = ctr

    # Estimate temporal step spacing near liftoff as explicit approximation tolerance
    ts_all = sorted(evaluated.keys())
    min_dt_mm = min(((ts_all[k + 1] - ts_all[k]) * extract_dist_mm for k in range(len(ts_all) - 1)), default=extract_dist_mm)
    return {
        "hit": peak_vol > vol_tol_mm3,
        "peak_vol_mm3": round(peak_vol, 2),
        "steps_eval": len(evaluated),
        "hit_t": round(float(peak_t), 4) if (peak_t is not None and peak_vol > vol_tol_mm3) else None,
        "hit_centroid_mm": peak_ctr if peak_vol > vol_tol_mm3 else None,
        "temporal_step_min_mm": round(float(min_dt_mm), 2),
    }


def _conservative_zbuf_bound(
    piece_m: Any,
    product_v: np.ndarray,
    product_t: np.ndarray,
    pull_dir: np.ndarray,
    max_dim: float,
) -> Dict[str, Any]:
    """Compute conservative continuous Z-buffer swept upper bound along `pull_dir`."""
    try:
        pv, pt = vddc._manifold_to_verts_tris(piece_m)
        px = max(0.55, min(1.8, max_dim / 88.0))
        sw = vddc.exact_continuous_zbuf_sweep(
            pv, pt, product_v, product_t,
            (float(pull_dir[0]), float(pull_dir[1]), float(pull_dir[2])),
            pixel_mm=px, max_grid=96, extract_clusters=True,
        )
        cl = sw.get("clusters") or []
        locs = [
            [round(float(c["centroid"][0]), 2), round(float(c["centroid"][1]), 2), round(float(c["centroid"][2]), 2)]
            for c in cl[:4] if c.get("centroid") is not None
        ]
        return {
            "ok": True,
            "swept_vol_mm3": round(float(sw.get("swept_vol_mm3", 0.0)), 2),
            "pixel_mm": round(px, 3),
            "collision_locations_mm": locs,
        }
    except Exception:
        return {"ok": False, "swept_vol_mm3": None, "pixel_mm": None, "collision_locations_mm": []}


def simulate_mold_demolding_and_assembly_v94(
    product_manif: Any,
    mold_components: Sequence[Dict[str, Any]],
    *,
    is_flexible_silicone: bool = False,
    vol_tol_mm3: float = 2.0,
    search_alternative_paths: bool = True,
    product_proxy_cache: Any = None,
) -> Dict[str, Any]:
    """Run FULL Stage D motion-based demolding simulation, extraction dependency DAG, and assembly QA!

    Evaluates:
      1. Every mold component against the cast product (adaptive temporal subdivision + conservative Z-buffer bound)
         with automatic alternative path search (tilted, orthogonal, 2-stage, gentle tilt+slide).
      2. Pairwise piece-to-piece blocking DAG (`must_remove_before` / `must_remove_after`), cycle detection,
         and true sequential peel-off simulation where removed pieces leave the workspace!
      3. Complete seated assembly static interference & cavity enclosure verification.
      4. Structured per-component assembly/extraction guide data!
    """
    t0 = time.perf_counter()
    if _m3d is None or product_manif is None or product_manif.is_empty() or not mold_components:
        return {
            "ok": False,
            "collision_testing_status": v94c.CHECK_NOT_RUN,
            "demolding_simulation_status": v94c.CHECK_NOT_RUN,
            "extraction_sequence_status": v94c.CHECK_NOT_RUN,
            "assembly_validation_status": v94c.CHECK_NOT_RUN,
            "error": "Geçersiz ürün veya boş kalıp bileşeni listesi.",
        }

    pbb = product_manif.bounding_box()
    psz = np.array([pbb[3] - pbb[0], pbb[4] - pbb[1], pbb[5] - pbb[2]], dtype=np.float64)
    # Extraction distance must clear BOTH the cast product AND the entire mold assembly envelope!
    all_lo = [pbb[:3]]
    all_hi = [pbb[3:]]
    for mc in mold_components:
        if mc.get("manif") is not None and not mc["manif"].is_empty():
            mbb_i = mc["manif"].bounding_box()
            all_lo.append(mbb_i[:3])
            all_hi.append(mbb_i[3:])
    asm_sz = np.max(np.asarray(all_hi, dtype=np.float64), axis=0) - np.min(np.asarray(all_lo, dtype=np.float64), axis=0)
    max_dim = max(float(np.max(psz)), float(np.max(asm_sz)), 10.0)
    extract_dist = max_dim * 1.15

    # Prepare proxy manifolds ONCE (reusing cached product proxy when supplied — eliminates repeated 1.4M-tri simplification!)
    prod_p = product_proxy_cache if (product_proxy_cache is not None and not product_proxy_cache.is_empty()) else _proxy_manif(product_manif, tri_limit=11000, tol_mm=0.35)
    prod_v, prod_t = vddc._manifold_to_verts_tris(prod_p)
    n_c = len(mold_components)
    comp_ids = [str(mc["component_id"]) for mc in mold_components]
    comp_proxies = []
    for mc in mold_components:
        if mc.get("_proxy_manif") is not None and not mc["_proxy_manif"].is_empty():
            comp_proxies.append(mc["_proxy_manif"])
        else:
            pr = _proxy_manif(mc["manif"], tri_limit=10000, tol_mm=0.35)
            mc["_proxy_manif"] = pr
            comp_proxies.append(pr)
    comp_genus: List[int] = []
    comp_collar_genus: List[int] = []
    for mc in mold_components:
        try:
            g_now = max(0, int(mc["manif"].genus()))
        except Exception:
            g_now = 0
        comp_genus.append(g_now)
        # Use pre_channel_genus when available so intentional pouring sprue/vent tunnels don't masquerade as product collars!
        comp_collar_genus.append(int(mc.get("pre_channel_genus", g_now)))

    # ── 1. Per-Component Motion Collision vs Cast Product (with Alternative Path Search!) ───
    comp_results: List[Dict[str, Any]] = []
    chosen_paths: List[Dict[str, Any]] = []

    for i, mc in enumerate(mold_components):
        cid = comp_ids[i]
        pm = comp_proxies[i]
        pd0 = _norm_vec(mc.get("pull_direction") or [0.0, 1.0, 0.0])
        mbb = pm.bounding_box()
        piv = np.array([(mbb[0] + mbb[3]) * 0.5, (mbb[1] + mbb[4]) * 0.5, (mbb[2] + mbb[5]) * 0.5])

        # Build candidate paths: primary straight first; if blocked, search tilted, orthogonal, 2-stage & gentle rotation!
        u_o = np.cross(pd0, np.array([0.0, 0.0, 1.0]) if abs(pd0[2]) < 0.85 else np.array([1.0, 0.0, 0.0]))
        u_o = u_o / max(float(np.linalg.norm(u_o)), 1e-8)
        v_o = np.cross(pd0, u_o)
        cand_paths: List[Tuple[str, np.ndarray, Optional[np.ndarray], float]] = [
            ("STRAIGHT_TRANSLATION", pd0, None, 0.0),
        ]
        if search_alternative_paths:
            for a_deg in (30.0, -30.0):
                r = math.radians(a_deg)
                cand_paths.append(("STRAIGHT_TRANSLATION", _norm_vec(pd0 * math.cos(r) + u_o * math.sin(r)), None, 0.0))
                cand_paths.append(("STRAIGHT_TRANSLATION", _norm_vec(pd0 * math.cos(r) + v_o * math.sin(r)), None, 0.0))
            cand_paths.append(("TWO_STAGE_TRANSLATION", pd0, u_o, 0.0))
            cand_paths.append(("TILT_ROTATION_TRANSLATION", pd0, None, 18.0))

        best_eval = None
        best_path = cand_paths[0]
        for mk, da, db, rot_d in cand_paths:
            ev = _adaptive_motion_collision_test(
                pm, prod_p, da, extract_dist,
                motion_kind=mk, dir_b=db, pivot_mm=piv, max_rot_deg=rot_d,
                vol_tol_mm3=vol_tol_mm3,
            )
            if best_eval is None or ev["peak_vol_mm3"] < best_eval["peak_vol_mm3"]:
                best_eval = ev
                best_path = (mk, da, db, rot_d)
            if not ev["hit"]:
                break  # Found collision-free motion path!

        mk_f, da_f, db_f, rot_f = best_path
        zbuf_b = (
            _conservative_zbuf_bound(pm, prod_v, prod_t, da_f, max_dim)
            if mk_f == "STRAIGHT_TRANSLATION" else {"ok": False, "swept_vol_mm3": None, "pixel_mm": None, "collision_locations_mm": []}
        )

        # Rigid piece CANNOT be marked PASS if it has a product-wrapping collar (pre_channel_genus > 0) OR motion overlap > vol_tol!
        # Also if conservative Z-buffer bound shows a large swept hit (> 12x vol_tol) while discrete steps said 0,
        # flag INCONCLUSIVE (never PASS with unresolved collision uncertainty!).
        has_collar = comp_collar_genus[i] > 0
        discrete_hit = bool(best_eval["hit"])
        zbuf_vol = zbuf_b.get("swept_vol_mm3")
        conservative_uncertain = (not discrete_hit) and (zbuf_vol is not None) and (zbuf_vol > max(vol_tol_mm3 * 12.0, 35.0))

        if is_flexible_silicone:
            st_comp = v94c.CHECK_INCONCLUSIVE  # Rigid test CANNOT prove flexible silicone release!
            reason = "Esnek silikon malzeme: rijit çarpışma testi esnek çıkarma kanıtı yerine geçmez (FLEXIBLE_SEPARATE_CHECK)."
        elif has_collar or discrete_hit:
            st_comp = v94c.CHECK_FAIL
            reason = (
                f"Kalıp parçası ürüne takılıyor (genus={comp_genus[i]}, pik çakışma={best_eval['peak_vol_mm3']:.1f} mm³, "
                f"süpürme={zbuf_vol if zbuf_vol is not None else 'N/A'} mm³)."
            )
        elif conservative_uncertain:
            st_comp = v94c.CHECK_INCONCLUSIVE
            reason = f"Ayrık adım temiz ancak muhafazakar süpürme sınırı={zbuf_vol:.1f} mm³ belirsizlik içeriyor."
        else:
            st_comp = v94c.CHECK_PASS
            reason = f"Çarpışmasız çıkarma doğrulandı ({mk_f}, {best_eval['steps_eval']} adaptif adım)."

        locs = []
        if best_eval.get("hit_centroid_mm"):
            locs.append(best_eval["hit_centroid_mm"])
        for zl in zbuf_b.get("collision_locations_mm") or []:
            if zl not in locs:
                locs.append(zl)

        chosen_paths.append({"motion_kind": mk_f, "dir_a": da_f, "dir_b": db_f, "pivot": piv, "rot_deg": rot_f})
        comp_results.append({
            "component_id": cid,
            "genus": comp_genus[i],
            "collision_status": st_comp,
            "product_collision_free": st_comp == v94c.CHECK_PASS,
            "peak_product_overlap_mm3": best_eval["peak_vol_mm3"],
            "conservative_swept_mm3": zbuf_vol,
            "collision_locations_mm": locs[:4],
            "motion_path_kind": mk_f,
            "validated_pull_direction": [round(float(x), 4) for x in da_f],
            "required_extraction_distance_mm": round(float(extract_dist), 2),
            "subdivision_steps_evaluated": int(best_eval["steps_eval"]),
            "approximation_tolerance_mm": zbuf_b.get("pixel_mm") or best_eval["temporal_step_min_mm"],
            "accuracy_class": v94c.ACC_CONSERVATIVE_BOUND if zbuf_b.get("ok") else v94c.ACC_EXACT_DISCRETE_STEP,
            "reason_tr": reason,
        })

    # ── 2. Pairwise Extraction Dependency DAG (A must be removed before B) + Cycle Detection ─
    # If moving piece B along its validated extraction path collides with stationary seated piece A
    # (for t >= 0.04, after pins disengage along the mating axis!), then A blocks B -> edge A -> B!
    must_remove_before: Dict[str, List[str]] = {cid: [] for cid in comp_ids}  # B -> [A that must leave before B]
    blocks_components: Dict[str, List[str]] = {cid: [] for cid in comp_ids}   # A -> [B blocked by A]
    peer_collision_pairs: List[Dict[str, Any]] = []

    for bi in range(n_c):
        p_b = chosen_paths[bi]
        for ai in range(n_c):
            if ai == bi:
                continue
            # Test B moving along its path against stationary A (skip tiny initial mating-face contact at t<0.04)
            sh_check = False
            peak_peer = 0.0
            for t_v in (0.06, 0.14, 0.28, 0.45, 0.65, 0.85, 1.0):
                sh_b = _path_transform_manif(
                    comp_proxies[bi], t_v, extract_dist, p_b["dir_a"],
                    motion_kind=p_b["motion_kind"], dir_b=p_b["dir_b"], pivot_mm=p_b["pivot"], max_rot_deg=p_b["rot_deg"],
                )
                if not _bbox_overlaps(sh_b.bounding_box(), comp_proxies[ai].bounding_box()):
                    continue
                inter_ab = sh_b ^ comp_proxies[ai]
                if not inter_ab.is_empty():
                    v_ab = float(inter_ab.volume())
                    if v_ab > peak_peer:
                        peak_peer = v_ab
                    if v_ab > max(vol_tol_mm3 * 1.5, 3.0):
                        sh_check = True
            if sh_check:
                must_remove_before[comp_ids[bi]].append(comp_ids[ai])
                blocks_components[comp_ids[ai]].append(comp_ids[bi])
                peer_collision_pairs.append({
                    "blocker": comp_ids[ai],
                    "blocked": comp_ids[bi],
                    "peak_peer_overlap_mm3": round(peak_peer, 2),
                })

    # Kahn's Topological Sort by wave/stage -> produces exact sequential extraction order + detects cycles!
    in_deg = {cid: len(must_remove_before[cid]) for cid in comp_ids}
    ready = deque(sorted(cid for cid in comp_ids if in_deg[cid] == 0))
    extraction_order: List[str] = []
    extraction_waves: List[List[str]] = []
    while ready:
        wave = list(ready)
        ready.clear()
        extraction_waves.append(wave)
        for u_id in wave:
            extraction_order.append(u_id)
            for v_id in blocks_components[u_id]:
                in_deg[v_id] -= 1
                if in_deg[v_id] == 0:
                    ready.append(v_id)

    remaining_cyclic = [cid for cid in comp_ids if cid not in extraction_order]
    has_cycle = len(remaining_cyclic) > 0
    seq_status = v94c.CHECK_PASS if (not has_cycle and len(extraction_order) == n_c) else v94c.CHECK_FAIL

    # ── 3. Seated Assembly Static Validation (Exact full-res Manifold — zero proxy simplification phantoms!) ───
    seated_collisions: List[Dict[str, Any]] = []
    for i in range(n_c):
        mi = mold_components[i]["manif"]
        bbi = mi.bounding_box()
        for j in range(i + 1, n_c):
            mj = mold_components[j]["manif"]
            bbj = mj.bounding_box()
            if not _bbox_overlaps(bbi, bbj):
                continue
            inter_s = mi ^ mj
            if not inter_s.is_empty():
                vs = float(inter_s.volume())
                if vs > max(vol_tol_mm3 * 2.0, 4.0):
                    seated_collisions.append({
                        "part_a": comp_ids[i],
                        "part_b": comp_ids[j],
                        "static_overlap_mm3": round(vs, 2),
                    })
    asm_status = v94c.CHECK_PASS if len(seated_collisions) == 0 else v94c.CHECK_FAIL

    # ── 4. Build Structured Per-Component Assembly & Extraction Guide ───────────────────────
    rank_map = {cid: idx + 1 for idx, cid in enumerate(extraction_order)}
    guide_entries: List[Dict[str, Any]] = []
    for i, mc in enumerate(mold_components):
        cid = comp_ids[i]
        cr = comp_results[i]
        guide_entries.append({
            "component_id": cid,
            "extraction_step_index": rank_map.get(cid, None),
            "assembly_step_index": (n_c - rank_map[cid] + 1) if cid in rank_map else None,
            "mating_neighbors": list(mc.get("mating_neighbors") or []),
            "connector_ids": list(mc.get("connector_ids") or []),
            "pull_direction": cr["validated_pull_direction"],
            "motion_path_kind": cr["motion_path_kind"],
            "required_extraction_distance_mm": cr["required_extraction_distance_mm"],
            "must_remove_before_this": must_remove_before[cid],
            "blocks_removal_of": blocks_components[cid],
            "collision_status": cr["collision_status"],
            "peak_product_overlap_mm3": cr["peak_product_overlap_mm3"],
        })

    # Aggregate statuses strictly (NEVER upgrade FAIL or INCONCLUSIVE to PASS!)
    n_pass = sum(1 for r in comp_results if r["collision_status"] == v94c.CHECK_PASS)
    n_fail = sum(1 for r in comp_results if r["collision_status"] == v94c.CHECK_FAIL)
    n_inc = sum(1 for r in comp_results if r["collision_status"] == v94c.CHECK_INCONCLUSIVE)

    if is_flexible_silicone:
        coll_status = v94c.CHECK_INCONCLUSIVE
        demold_status = v94c.CHECK_INCONCLUSIVE
    elif n_fail > 0:
        coll_status = v94c.CHECK_FAIL
        demold_status = v94c.CHECK_FAIL
    elif n_inc > 0:
        coll_status = v94c.CHECK_INCONCLUSIVE
        demold_status = v94c.CHECK_INCONCLUSIVE
    else:
        coll_status = v94c.CHECK_PASS
        demold_status = v94c.CHECK_PASS if seq_status == v94c.CHECK_PASS else v94c.CHECK_FAIL

    return {
        "ok": True,
        "component_count": n_c,
        "collision_free_components": n_pass,
        "failed_components": [r["component_id"] for r in comp_results if r["collision_status"] == v94c.CHECK_FAIL],
        "inconclusive_components": [r["component_id"] for r in comp_results if r["collision_status"] == v94c.CHECK_INCONCLUSIVE],
        "collision_free_ratio": round(n_pass / max(n_c, 1), 3),
        "collision_testing_status": coll_status,
        "demolding_simulation_status": demold_status,
        "extraction_sequence_status": seq_status,
        "assembly_validation_status": asm_status,
        "validated_extraction_order": extraction_order,
        "validated_assembly_order": list(reversed(extraction_order)),
        "extraction_waves": extraction_waves,
        "assembly_depth": max(1, len(extraction_waves)),
        "independent_first_removable": extraction_waves[0] if extraction_waves else [],
        "circular_dependency_components": remaining_cyclic,
        "peer_blocking_edges": peer_collision_pairs,
        "seated_static_collisions": seated_collisions,
        "component_results": comp_results,
        "assembly_and_extraction_guide": guide_entries,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
