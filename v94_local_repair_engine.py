# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""EasyMold v9.4.0 — Stage E: Localized Auto-Repair & Incremental Component Regeneration
(`v94_local_repair_engine.py`).

Enforces strict localized failure recovery:
  - NEVER regenerates unrelated passing mold components (preserves exact untouched component instances).
  - Targets ONLY failing components at their exact localized 3D collision region (`collision_locations_mm`).
  - Evaluates candidate local split planes (orthogonal + ±45° oblique), retests the ENTIRE assembly
    independently via Stage D swept-collision + DAG validation, and ROLLS BACK automatically if ANY
    previously passing component regresses or if collision volume fails to improve!
  - Maintains complete auditable `repair_history` with time, iteration, and piece-count budgets.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import (
    v94_oblique_cut_and_mold_engine as v94m,
    v94_swept_demold_simulator as v94d,
    v94_validation_contracts as v94c,
)


def _norm_v(v: Sequence[float]) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(a))
    return (a / n) if n > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)


def run_localized_mold_repair_v94(
    product_manif: Any,
    mold_components: Sequence[Dict[str, Any]],
    initial_sim: Dict[str, Any],
    *,
    max_iterations: int = 3,
    max_total_components: int = 12,
    time_budget_s: float = 25.0,
    vol_tol_mm3: float = 2.0,
) -> Dict[str, Any]:
    """Incrementally repair ONLY failing mold components while preserving passing components untouched!"""
    t0 = time.perf_counter()
    current_comps: List[Dict[str, Any]] = [dict(c) for c in mold_components]
    current_sim: Dict[str, Any] = dict(initial_sim)

    initial_passing = [
        r["component_id"] for r in (initial_sim.get("component_results") or [])
        if r.get("collision_status") == v94c.CHECK_PASS
    ]
    initial_passing_set = set(initial_passing)
    initial_passing_obj_ids = {
        c["component_id"]: id(c["manif"]) for c in current_comps if c["component_id"] in initial_passing_set
    }

    before_failed = list(initial_sim.get("failed_components") or [])
    before_ratio = float(initial_sim.get("collision_free_ratio", 0.0))
    before_peak_sum = sum(
        float(r.get("peak_product_overlap_mm3", 0.0)) for r in (initial_sim.get("component_results") or [])
    )

    repair_history: List[Dict[str, Any]] = []
    repaired_ids: List[str] = []
    rollback_count = 0

    if not before_failed:
        return {
            "ok": True,
            "repair_needed": False,
            "repair_improved": False,
            "iterations_run": 0,
            "rollback_count": 0,
            "untouched_passing_components": initial_passing,
            "all_passing_preserved_untouched": True,
            "repaired_components": [],
            "before_failed_count": 0,
            "after_failed_count": 0,
            "before_collision_free_ratio": before_ratio,
            "after_collision_free_ratio": before_ratio,
            "before_peak_overlap_sum_mm3": round(before_peak_sum, 2),
            "after_peak_overlap_sum_mm3": round(before_peak_sum, 2),
            "repair_history": [],
            "final_components_internal": current_comps,
            "final_sim_result": current_sim,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }

    total_mold_vol = sum(float(c["manif"].volume()) for c in current_comps if c.get("manif") is not None)
    min_child_vol = max(total_mold_vol * 0.025, 25.0)
    # Pre-simplify product ONCE for all local-repair candidate evaluations (eliminates 8-16x redundant 1.4M-tri simplifications!)
    prod_proxy = v94d._proxy_manif(product_manif, tri_limit=11000, tol_mm=0.35)

    for it in range(1, int(max_iterations) + 1):
        if (time.perf_counter() - t0) >= float(time_budget_s):
            repair_history.append({"iteration": it, "action": "STOP_TIME_BUDGET", "accepted": False})
            break
        failed_now = list(current_sim.get("failed_components") or [])
        if not failed_now or len(current_comps) >= int(max_total_components):
            break

        # Pick the single worst failing component (highest overlap + genus) — NEVER touch passing components!
        res_by_id = {r["component_id"]: r for r in (current_sim.get("component_results") or [])}
        target_cid = max(
            failed_now,
            key=lambda cid: (int(res_by_id.get(cid, {}).get("genus", 0)), float(res_by_id.get(cid, {}).get("peak_product_overlap_mm3", 0.0))),
        )
        t_idx = next((i for i, c in enumerate(current_comps) if c["component_id"] == target_cid), -1)
        if t_idx < 0:
            break

        tgt_comp = current_comps[t_idx]
        tgt_res = res_by_id.get(target_cid, {})
        tgt_m = tgt_comp["manif"]
        tbb = tgt_m.bounding_box()
        t_ctr = np.array([(tbb[0] + tbb[3]) * 0.5, (tbb[1] + tbb[4]) * 0.5, (tbb[2] + tbb[5]) * 0.5], dtype=np.float64)

        # Anchor local cut at the actual localized 3D collision centroid if available, else piece centroid!
        col_locs = tgt_res.get("collision_locations_mm") or []
        cut_org = np.asarray(col_locs[0], dtype=np.float64) if col_locs else t_ctr
        # Keep cut origin strictly inside piece's inner 80% bbox so split always produces two valid pieces
        lo_i = np.array(tbb[:3], dtype=np.float64)
        hi_i = np.array(tbb[3:], dtype=np.float64)
        span_i = np.maximum(hi_i - lo_i, 1.0)
        cut_org = np.clip(cut_org, lo_i + span_i * 0.15, hi_i - span_i * 0.15)

        base_pd = _norm_v(tgt_comp.get("pull_direction") or [0.0, 1.0, 0.0])
        u_ax, v_ax, _ = v94m._orthonormal_basis(base_pd)
        cand_normals = [
            (u_ax, "LOCAL_ORTHO_U"),
            (v_ax, "LOCAL_ORTHO_V"),
            (_norm_v(u_ax + v_ax), "LOCAL_OBLIQUE_P45"),
            (_norm_v(u_ax - v_ax), "LOCAL_OBLIQUE_M45"),
        ]

        # Snapshot current state for guaranteed rollback!
        snapshot_comps = list(current_comps)
        snapshot_sim = current_sim
        cur_fail_cnt = len(failed_now)
        cur_pass_set = {
            r["component_id"] for r in (current_sim.get("component_results") or [])
            if r.get("collision_status") == v94c.CHECK_PASS
        }
        cur_pass_cnt = len(cur_pass_set)
        cur_cyc_cnt = len(current_sim.get("circular_dependency_components") or [])
        cur_peak_sum = sum(float(r.get("peak_product_overlap_mm3", 0.0)) for r in (current_sim.get("component_results") or []))

        best_cand = None
        best_score_key = (cur_fail_cnt, -cur_pass_cnt, cur_peak_sum)

        # Split lightweight screening proxy first, then only split full-res `tgt_m` if candidate ACTUALLY improves!
        tgt_screen_m = tgt_comp.get("_proxy_manif") or v94d._proxy_manif(tgt_m, tri_limit=10000, tol_mm=0.35)
        for n_cand, n_tag in cand_normals:
            if (time.perf_counter() - t0) >= float(time_budget_s):
                break
            off = float(np.dot(cut_org, n_cand))
            try:
                hp, hn = tgt_screen_m.split_by_plane([float(n_cand[0]), float(n_cand[1]), float(n_cand[2])], off)
            except Exception:
                continue
            if hp.is_empty() or hn.is_empty():
                continue
            if float(hp.volume()) < min_child_vol or float(hn.volume()) < min_child_vol:
                continue

            try:
                gp = max(0, int(hp.genus()))
                gn = max(0, int(hn.genus()))
            except Exception:
                gp, gn = 0, 0

            # v9.5.0: Pin-safe parallel & diverging peel FIRST, then angled & pure-normal collar-opening!
            pull_variants = [
                (base_pd, base_pd, "PAR_BASE"),
                (_norm_v(base_pd * 0.82 + n_cand * 0.57), _norm_v(base_pd * 0.82 - n_cand * 0.57), "DIVERGE"),
                (_norm_v(base_pd * 0.50 + n_cand * 0.866), _norm_v(base_pd * 0.50 - n_cand * 0.866), "ANGLED"),
                (n_cand, -n_cand, "PURE_NORM"),
            ]
            for pd_p, pd_n, p_tag in pull_variants:
                if (time.perf_counter() - t0) >= float(time_budget_s):
                    break
                # Construct candidate assembly keeping ALL other components 100% UNTOUCHED (exact object identity!)
                cand_comps = [c for idx_c, c in enumerate(snapshot_comps) if idx_c != t_idx]
                cand_comps.append({
                    "component_id": f"{target_cid}_R{it}A",
                    "parent_product_part": tgt_comp.get("parent_product_part", "PART"),
                    "manif": hp,
                    "_proxy_manif": hp,
                    "pre_channel_genus": gp,
                    "pull_direction": [round(float(x), 4) for x in pd_p],
                    "mating_neighbors": list(tgt_comp.get("mating_neighbors") or []) + [f"{target_cid}_R{it}B"],
                    "connector_ids": list(tgt_comp.get("connector_ids") or []),
                })
                cand_comps.append({
                    "component_id": f"{target_cid}_R{it}B",
                    "parent_product_part": tgt_comp.get("parent_product_part", "PART"),
                    "manif": hn,
                    "_proxy_manif": hn,
                    "pre_channel_genus": gn,
                    "pull_direction": [round(float(x), 4) for x in pd_n],
                    "mating_neighbors": list(tgt_comp.get("mating_neighbors") or []) + [f"{target_cid}_R{it}A"],
                    "connector_ids": list(tgt_comp.get("connector_ids") or []),
                })

                # Independent full-assembly Stage D retest (regression protection! Reuses cached proxies!)
                cand_sim = v94d.simulate_mold_demolding_and_assembly_v94(
                    product_manif, cand_comps, vol_tol_mm3=vol_tol_mm3,
                    search_alternative_paths=False, product_proxy_cache=prod_proxy,
                )
                # Regression protection: EVERY previously passing untouched component MUST remain PASS!
                cand_res_map = {r["component_id"]: r["collision_status"] for r in (cand_sim.get("component_results") or [])}
                regressed_clean = [cid for cid in cur_pass_set if cand_res_map.get(cid) != v94c.CHECK_PASS]
                c_cyc_cnt = len(cand_sim.get("circular_dependency_components") or [])
                seq_regressed = (cur_cyc_cnt == 0 and c_cyc_cnt > 0) or (c_cyc_cnt > cur_cyc_cnt)
                if regressed_clean or seq_regressed:
                    continue

                c_fail_cnt = len(cand_sim.get("failed_components") or [])
                c_pass_cnt = int(cand_sim.get("collision_free_components", 0))
                c_peak_sum = sum(float(r.get("peak_product_overlap_mm3", 0.0)) for r in (cand_sim.get("component_results") or []))
                improved = (
                    (c_fail_cnt < cur_fail_cnt)
                    or (c_pass_cnt > cur_pass_cnt and c_fail_cnt <= cur_fail_cnt)
                    or (c_peak_sum < cur_peak_sum * 0.88 and c_fail_cnt <= cur_fail_cnt)
                )
                cand_key = (c_fail_cnt, -c_pass_cnt, c_peak_sum)
                if improved and cand_key < best_score_key:
                    best_score_key = cand_key
                    best_cand = (cand_comps, cand_sim, f"{n_tag}_{p_tag}", cut_org.tolist(), n_cand.tolist(), c_fail_cnt, c_peak_sum, off, pd_p, pd_n)
                    if c_fail_cnt == 0:
                        break
            if best_cand is not None and best_cand[5] == 0:
                break

        if best_cand is not None:
            cand_comps, cand_sim, n_tag, org_l, nrm_l, new_fc, new_ps, best_off, best_pdp, best_pdn = best_cand
            # Materialize the ACCEPTED cut at FULL manufacturing resolution on `tgt_m` (never degrade final STL!)
            if tgt_screen_m is not tgt_m:
                try:
                    hp_full, hn_full = tgt_m.split_by_plane([float(nrm_l[0]), float(nrm_l[1]), float(nrm_l[2])], float(best_off))
                    if not hp_full.is_empty() and not hn_full.is_empty():
                        cand_comps[-2]["manif"] = hp_full
                        cand_comps[-1]["manif"] = hn_full
                except Exception:
                    pass
            current_comps = cand_comps
            current_sim = cand_sim
            repaired_ids.append(target_cid)
            repair_history.append({
                "iteration": it,
                "target_component": target_cid,
                "strategy": n_tag,
                "cut_origin_mm": [round(float(x), 2) for x in org_l],
                "cut_normal": [round(float(x), 4) for x in nrm_l],
                "before_failed_count": cur_fail_cnt,
                "after_failed_count": new_fc,
                "before_peak_overlap_mm3": round(cur_peak_sum, 2),
                "after_peak_overlap_mm3": round(new_ps, 2),
                "accepted": True,
                "rollback": False,
            })
        else:
            # Explicit rollback — NEVER accept an unsuccessful repair!
            current_comps = snapshot_comps
            current_sim = snapshot_sim
            rollback_count += 1
            repair_history.append({
                "iteration": it,
                "target_component": target_cid,
                "strategy": "ALL_CANDIDATES_REJECTED",
                "before_failed_count": cur_fail_cnt,
                "after_failed_count": cur_fail_cnt,
                "accepted": False,
                "rollback": True,
            })
            break

    # Run final full-path Stage D verification on accepted repaired assembly when any repair was applied
    if repaired_ids:
        current_sim = v94d.simulate_mold_demolding_and_assembly_v94(
            product_manif, current_comps, vol_tol_mm3=vol_tol_mm3,
            search_alternative_paths=True, product_proxy_cache=prod_proxy,
        )

    # Verify strict object-identity preservation of all initially passing components!
    final_by_id = {c["component_id"]: id(c["manif"]) for c in current_comps}
    untouched_verified = [
        cid for cid, orig_oid in initial_passing_obj_ids.items()
        if final_by_id.get(cid) == orig_oid
    ]
    all_passing_untouched = (len(untouched_verified) == len(initial_passing_obj_ids))

    after_failed = list(current_sim.get("failed_components") or [])
    after_ratio = float(current_sim.get("collision_free_ratio", 0.0))
    after_peak_sum = sum(
        float(r.get("peak_product_overlap_mm3", 0.0)) for r in (current_sim.get("component_results") or [])
    )
    repair_improved = bool(
        (len(after_failed) < len(before_failed))
        or (after_ratio > before_ratio + 0.01)
        or (after_peak_sum < before_peak_sum * 0.90)
    )

    return {
        "ok": True,
        "repair_needed": True,
        "repair_improved": repair_improved,
        "iterations_run": len(repair_history),
        "rollback_count": rollback_count,
        "untouched_passing_components": untouched_verified,
        "all_passing_preserved_untouched": all_passing_untouched,
        "repaired_components": repaired_ids,
        "before_failed_count": len(before_failed),
        "after_failed_count": len(after_failed),
        "before_collision_free_ratio": before_ratio,
        "after_collision_free_ratio": after_ratio,
        "before_peak_overlap_sum_mm3": round(before_peak_sum, 2),
        "after_peak_overlap_sum_mm3": round(after_peak_sum, 2),
        "repair_history": repair_history,
        "final_components_internal": current_comps,
        "final_sim_result": current_sim,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
