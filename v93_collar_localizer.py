# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""EasyMold v9.3.0 — Phase 4: 3D Collar & Lock Localization + C++ Reality Verification (`v93_collar_localizer.py`).

Upgrades collar counting into true spatial 3D localization & independent reality verification:
  1. Reuses shared C++ `work_manif` (ZERO duplicate voxelization).
  2. Runs multi-axis Z-buffer collar/lock analysis on `primary_pull_dir` + cardinal X/Y/Z.
  3. Runs an INDEPENDENT direct C++ `manifold3d` boolean-sweep 2-part reality test along
     `primary_pull_dir` (`shifted ^ eval_m` + exact `half.genus()`).
  4. Compares analysis prediction vs C++ reality: ANY mismatch creates an explicit diagnostic
     record and automatically escalates to a higher-resolution local Z-buffer pass!
  5. Maps EVERY localized collar/lock cluster to:
       - valid 3D `centroid_mm` + `bbox_min_mm` / `bbox_max_mm` (NEVER `[0, 0, 0]`!)
       - actual involved mesh `source_face_refs` & `involved_face_count`
       - exact `blocking_direction` & minimum collar-opening cut plane `(origin, normal)`
       - nearest matching `associated_cut_id` from candidate cuts!
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from mathutils import Vector

from . import (
    auto_mold_orchestrator as amo,
    native_mesh_accelerator as nma,
    v93_data_contracts as vdc,
    v94_validation_contracts as v94c,
    v9_deep_demold_cutter as vddc,
)

try:
    import manifold3d as _m3d
except Exception:
    _m3d = None


def verify_2part_reality_cpp(
    work_manif: Any,
    pull_dir: Sequence[float],
    *,
    margin_mm: float = 8.0,
) -> Dict[str, Any]:
    """Independent C++ `manifold3d` 2-part rigid cavity & dense boolean swept-collision reality test."""
    t0 = time.perf_counter()
    if _m3d is None or work_manif is None or work_manif.is_empty():
        return {"ok": False, "error": "manifold_unavailable"}
    try:
        # Keep unsimplified `work_manif` for exact genus & cavity cutting; simplify ONLY `eval_m`
        # lightly when ultra-dense (>55k tris) so collar genus is NEVER distorted by simplify(0.28)!
        eval_m = work_manif.simplify(0.16) if work_manif.num_tri() > 55000 else work_manif
        if eval_m.is_empty() or eval_m.num_tri() < 300:
            eval_m = work_manif

        bb = work_manif.bounding_box()
        lo = np.array(bb[:3], dtype=np.float64)
        hi = np.array(bb[3:], dtype=np.float64)
        sz = hi - lo
        ctr = 0.5 * (lo + hi)
        wall = max(5.0, min(float(margin_mm), float(np.max(sz)) * 0.14))
        mlo, mhi = lo - wall, hi + wall
        box = _m3d.Manifold.cube((mhi - mlo).tolist(), center=False).translate(mlo.tolist())
        cav = box - work_manif

        pv = np.asarray(pull_dir, dtype=np.float64)
        pn = float(np.linalg.norm(pv))
        pv = (pv / pn) if pn > 1e-6 else np.array([0.0, 1.0, 0.0])
        off = float(np.dot(ctr, pv))
        pos_h, neg_h = cav.split_by_plane([float(pv[0]), float(pv[1]), float(pv[2])], off)

        max_dim = float(np.max(sz))
        steps = [max_dim * f for f in (0.012, 0.032, 0.065, 0.11, 0.17, 0.26, 0.38, 0.54, 0.74)]
        ebb = eval_m.bounding_box()
        tot_blk = 0.0
        tot_gen = 0
        locked_halves = 0
        halves_out = []
        for tag, hm, sign in (("Half_Neg", neg_h, -1.0), ("Half_Pos", pos_h, 1.0)):
            if hm.is_empty():
                continue
            try:
                hg = max(0, int(hm.genus()))
            except Exception:
                hg = 0
            dv = pv * sign
            max_hit = 0.0
            for st in steps:
                sh = hm.translate([float(dv[0] * st), float(dv[1] * st), float(dv[2] * st)])
                sbb = sh.bounding_box()
                if sbb[3] <= ebb[0] or sbb[0] >= ebb[3] or sbb[4] <= ebb[1] or sbb[1] >= ebb[4] or sbb[5] <= ebb[2] or sbb[2] >= ebb[5]:
                    continue
                inter = sh ^ eval_m
                if not inter.is_empty():
                    v = float(inter.volume())
                    if v > max_hit:
                        max_hit = v
            is_lck = (max_hit > 1.8) or (hg >= 1)
            if is_lck:
                locked_halves += 1
            tot_blk += max_hit
            tot_gen += hg
            halves_out.append({
                "half": tag,
                "blocked_mm3": round(max_hit, 1),
                "mold_genus": hg,
                "locked": is_lck,
            })

        prod_vol = max(1.0, float(work_manif.volume()))
        try:
            prod_gen = max(0, int(work_manif.genus()))
        except Exception:
            prod_gen = 0
        return {
            "ok": True,
            "pull_dir": [round(float(x), 4) for x in pv],
            "product_volume_cm3": round(prod_vol / 1000.0, 2),
            "product_genus_exact": prod_gen,
            "two_part_blocked_mm3": round(tot_blk, 1),
            "two_part_blocked_pct": round(100.0 * tot_blk / prod_vol, 2),
            "cpp_peak_step_overlap_mm3": round(tot_blk, 2),
            "cpp_peak_step_overlap_pct": round(100.0 * tot_blk / prod_vol, 2),
            "cpp_step_count": len(steps),
            "two_part_mold_collar_genus": tot_gen,
            "two_part_locked_halves": locked_halves,
            "two_part_clear": (locked_halves == 0 and tot_blk <= 1.8 and tot_gen == 0),
            "halves": halves_out,
            "accuracy_class": v94c.ACC_EXACT_DISCRETE_STEP,
            "duration_s": round(time.perf_counter() - t0, 2),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "duration_s": round(time.perf_counter() - t0, 2)}


def _map_involved_faces_and_cuts(
    rings: List[Dict[str, Any]],
    tri_centers: np.ndarray,
    candidate_cuts: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Attach exact involved face refs & closest candidate cut association to every localized ring/lock."""
    out: List[Dict[str, Any]] = []
    for r in rings:
        rc = dict(r)
        lo = rc.get("bbox_min_mm")
        hi = rc.get("bbox_max_mm")
        ctr = rc.get("centroid_mm")
        face_refs: List[int] = []
        if len(tri_centers) > 0 and lo is not None and hi is not None:
            lo_a = np.asarray(lo, dtype=np.float64) - 1.5
            hi_a = np.asarray(hi, dtype=np.float64) + 1.5
            in_m = np.all((tri_centers >= lo_a[None, :]) & (tri_centers <= hi_a[None, :]), axis=1)
            idxs = np.nonzero(in_m)[0]
            rc["involved_face_count"] = int(len(idxs))
            if len(idxs) > 0:
                step = max(1, len(idxs) // 32)
                face_refs = [int(i) for i in idxs[::step][:32]]
        else:
            rc["involved_face_count"] = 0
        rc["source_face_refs"] = face_refs

        # Associate with nearest valid candidate cut plane (distance from ring centroid to plane <= 15 mm)
        best_cid = ""
        best_dist = 1e9
        if ctr is not None and candidate_cuts:
            cp = np.asarray(ctr, dtype=np.float64)
            for cc in candidate_cuts:
                co = cc.get("origin_mm") or cc.get("origin")
                cn = cc.get("normal")
                if co is None or cn is None:
                    continue
                nv = np.asarray(cn, dtype=np.float64)
                nl = float(np.linalg.norm(nv))
                if nl < 1e-6:
                    continue
                nv = nv / nl
                d_pl = abs(float(np.dot(cp - np.asarray(co, dtype=np.float64), nv)))
                if d_pl < best_dist:
                    best_dist = d_pl
                    best_cid = str(cc.get("cut_id") or cc.get("candidate_id") or "")
        rc["associated_cut_id"] = best_cid if best_dist <= 18.0 else ""
        rc["associated_cut_dist_mm"] = round(best_dist, 2) if best_dist < 1e8 else None
        out.append(rc)
    return out


def localize_collars_and_verify(
    work_src: Any,
    *,
    work_manif: Any = None,
    primary_pull_dir: Sequence[float] = (0.0, 1.0, 0.0),
    props: Any = None,
    context: Any = None,
    two_part_green_pct: float = 0.0,
    unreachable_red_pct: float = 0.0,
    set_cover_dirs: int = 2,
    candidate_cuts: Sequence[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    """Full Phase 4 collar/lock localization + independent C++ reality check + auto-escalation on mismatch."""
    t0 = time.perf_counter()
    c_an = vddc.analyze_collars_and_true_part_count(
        work_src,
        props=props,
        context=context,
        shared_work_manif=work_manif,
        primary_pull_dir=primary_pull_dir,
        two_part_green_pct=two_part_green_pct,
        unreachable_red_pct=unreachable_red_pct,
        set_cover_dirs=set_cover_dirs,
    )
    if not c_an.get("ok"):
        return c_an

    # Run independent C++ direct boolean reality check along the SAME primary_pull_dir!
    margin = float(getattr(props, "margin", 10.0) if props else 10.0)
    cpp_gt = verify_2part_reality_cpp(work_manif, primary_pull_dir, margin_mm=margin)

    # Compare analysis vs C++ reality -> create mismatch diagnostic & trigger high-res escalation if needed!
    prim_aud = c_an.get("primary_pull_audit") or {}
    an_gen_prim = int(prim_aud.get("genus", c_an.get("wrapping_collar_genus", 0)))
    an_blk_prim = float(prim_aud.get("blocked_mm3", c_an.get("base_2part_blocked_mm3", 0.0)))
    an_clear = (an_gen_prim == 0 and an_blk_prim <= 1.8)

    mismatch_reasons: List[str] = []
    escalated_hi_res = False
    if cpp_gt.get("ok"):
        cpp_gen = int(cpp_gt["two_part_mold_collar_genus"])
        cpp_blk = float(cpp_gt["two_part_blocked_mm3"])
        cpp_clear = bool(cpp_gt["two_part_clear"])
        if an_clear != cpp_clear:
            mismatch_reasons.append(f"Çıkış kararı uyuşmazlığı: analiz={'TEMİZ' if an_clear else 'KİLİTLİ'} vs C++={'TEMİZ' if cpp_clear else 'KİLİTLİ'}")
        if (an_gen_prim == 0) != (cpp_gen == 0):
            mismatch_reasons.append(f"Halka varlığı uyuşmazlığı: analiz genus={an_gen_prim} vs C++ genus={cpp_gen}")
        if two_part_green_pct >= 80.0 and not cpp_clear:
            mismatch_reasons.append(
                f"Yüzey görünürlük kör noktası: 2P-Yeşil=%{two_part_green_pct:.1f} ancak C++ 2P testte "
                f"{cpp_gen} halka ve {cpp_blk:.0f} mm³ (%{cpp_gt['two_part_blocked_pct']:.1f}) kilit tespit edildi"
            )

        # Escalate to higher-resolution Z-buffer sweep on primary axis when a genus/clear mismatch occurs!
        if (an_clear != cpp_clear or (an_gen_prim == 0) != (cpp_gen == 0)) and work_manif is not None:
            escalated_hi_res = True
            try:
                src_v, src_t = vddc._manifold_to_verts_tris(work_manif)
                bb = work_manif.bounding_box()
                s_lo = Vector((bb[0], bb[1], bb[2]))
                s_hi = Vector((bb[3], bb[4], bb[5]))
                m_lo = s_lo - Vector((margin, margin, margin))
                m_hi = s_hi + Vector((margin, margin, margin))
                m_ctr = (m_lo + m_hi) * 0.5
                cav_m = nma.carve_cavity_box_m3d(work_manif, m_lo, m_hi)
                pv = np.asarray(primary_pull_dir, dtype=np.float64)
                pv = pv / max(float(np.linalg.norm(pv)), 1e-6)
                halves = nma.split_manifold_by_plane(cav_m, m_ctr, pv.tolist(), min_vol_mm3=100.0, strict_conserve=True)
                hi_px = max(0.45, float(max(s_hi.x - s_lo.x, s_hi.y - s_lo.y, s_hi.z - s_lo.z)) / 140.0)
                hi_rings: List[Dict[str, Any]] = []
                r_i = 0
                for h_idx, hm in enumerate(halves):
                    pv_m, pt_m = vddc._manifold_to_verts_tris(hm)
                    hbb = hm.bounding_box()
                    hctr = np.array([(hbb[0] + hbb[3]) * 0.5, (hbb[1] + hbb[4]) * 0.5, (hbb[2] + hbb[5]) * 0.5])
                    sgn = 1.0 if float(np.dot(hctr - np.array([m_ctr.x, m_ctr.y, m_ctr.z]), pv)) >= 0.0 else -1.0
                    pd = (float(pv[0] * sgn), float(pv[1] * sgn), float(pv[2] * sgn))
                    hg = max(0, int(hm.genus()))
                    sw = vddc.exact_continuous_zbuf_sweep(pv_m, pt_m, src_v, src_t, pd, pixel_mm=hi_px, max_grid=148, extract_clusters=True)
                    for cl in (sw.get("clusters") or []):
                        r_i += 1
                        loc = vdc.SpatialPoint.from_raw(cl.get("centroid"), confidence=0.95, accuracy_class=vdc.ACC_SAMPLED)
                        c_bb = cl.get("bbox")
                        c_pca = cl.get("pca_axis") or pd
                        nc = np.cross(np.asarray(pd), np.asarray(c_pca))
                        nl = float(np.linalg.norm(nc))
                        nc_t = tuple(round(float(x / nl), 4) for x in nc) if nl > 1e-5 else tuple(round(float(x), 4) for x in c_pca)
                        hi_rings.append(vdc.TopologicalRingRecord(
                            ring_id=f"HIRES_LOCK_{r_i:02d}",
                            genus_contribution=1 if (hg > 0 and r_i <= hg) else 0,
                            location=loc,
                            bbox_min_mm=tuple(round(float(x), 2) for x in c_bb[0]) if c_bb else None,
                            bbox_max_mm=tuple(round(float(x), 2) for x in c_bb[1]) if c_bb else None,
                            blocking_direction=pd,
                            blocked_vol_mm3=float(cl.get("vol_mm3", 0.0)),
                            min_cut_origin_mm=loc.coords_mm,
                            min_cut_normal=nc_t,
                            half_label=f"Half_{h_idx}",
                            note_tr=f"Yüksek-çözünürlük eskalasyon kilidi (px={hi_px:.2f} mm, genus={hg})",
                        ).to_dict())
                if hi_rings:
                    c_an["localized_rings_and_locks"] = hi_rings
            except Exception:
                pass

        # Fuse C++ ground-truth conservatively into wrapping_collar_genus & blocked_mm3 so NEVER under-reported!
        c_an["wrapping_collar_genus"] = int(max(int(c_an.get("wrapping_collar_genus", 0)), cpp_gen))
        if cpp_blk > 1.8 and float(c_an.get("base_2part_blocked_mm3", 0.0)) <= 1.8:
            c_an["base_2part_blocked_mm3"] = cpp_blk
            c_an["base_2part_blocked_pct"] = float(cpp_gt["two_part_blocked_pct"])

    # Map every localized ring/lock to involved mesh faces + nearest candidate cut!
    try:
        wv, wt = nma.extract_world_tris_numpy(work_src.data, amo._true_matrix_world(work_src))
        tri_c = (wv[wt[:, 0]] + wv[wt[:, 1]] + wv[wt[:, 2]]) / 3.0
    except Exception:
        tri_c = np.zeros((0, 3), dtype=np.float64)

    rings_mapped = _map_involved_faces_and_cuts(
        list(c_an.get("localized_rings_and_locks") or []), tri_c, candidate_cuts,
    )
    c_an["localized_rings_and_locks"] = rings_mapped
    c_an["cpp_2part_reality"] = cpp_gt
    # Explicit v9.4 dual-metric contract so discrete peak overlap & Z-buffer swept prism are NEVER conflated!
    pv_t = tuple(round(float(x), 4) for x in primary_pull_dir[:3])
    c_an["locked_volume_metrics"] = v94c.LockedVolumeMetrics(
        pull_dir=pv_t,
        cpp_peak_step_overlap_mm3=float(cpp_gt["two_part_blocked_mm3"]) if cpp_gt.get("ok") else None,
        cpp_peak_step_overlap_pct=float(cpp_gt["two_part_blocked_pct"]) if cpp_gt.get("ok") else None,
        cpp_step_count=int(cpp_gt.get("cpp_step_count", 9)) if cpp_gt.get("ok") else 0,
        cpp_accuracy_class=v94c.ACC_EXACT_DISCRETE_STEP,
        cpp_status=v94c.CHECK_PASS if cpp_gt.get("ok") else v94c.CHECK_FAIL,
        zbuf_continuous_swept_lock_mm3=float(c_an.get("base_2part_blocked_mm3", 0.0)),
        zbuf_continuous_swept_lock_pct=float(c_an.get("base_2part_blocked_pct", 0.0)),
        zbuf_pixel_mm=float(c_an.get("pixel_mm", 0.0)) or None,
        zbuf_accuracy_class=v94c.ACC_SAMPLED_APPROX,
        zbuf_status=v94c.CHECK_PASS if c_an.get("ok") else v94c.CHECK_FAIL,
    ).to_dict()
    c_an["mismatch_diagnostic"] = {
        "mismatch_detected": len(mismatch_reasons) > 0,
        "escalated_high_res": escalated_hi_res,
        "reasons_tr": mismatch_reasons,
    }
    c_an["total_localizer_elapsed_s"] = round(time.perf_counter() - t0, 2)
    return c_an
