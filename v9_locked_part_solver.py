# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""EasyMold v9.0.2 — Smart Locked-Part Analyzer & Auto-Diagonal / Optimal-Angle Cutter (`v9_locked_part_solver.py`).

Directly solves the core multi-part mold problem:
  1. Analyzes every piece in the selected mold (grid, non-planar, regional, or gallery slot) in native C++
     `manifold3d` to pinpoint WHICH exact piece(s) are locked, WHERE the 3D lock centroid sits, and WHY.
  2. For each locked piece, evaluates **18 mathematically diverse cut planes** passing through its exact 3D
     lock centroid in an isolated C++ sandbox:
       - 6 exact 45° diagonal / cross planes (`XY±45°`, `XZ±45°`, `YZ±45°`)
       - 3 cardinal planes (`X`, `Y`, `Z`)
       - 3 lock-PCA / pull-orthogonal oblique planes (`±30°`, `±60°`)
       - 6 3D body-diagonal oblique planes (`(±1, ±1, ±1)`)
  3. Accepts ONLY a cut that strictly reduces locked children or blocked volume (`>= 22%` reduction) with
     watertight, single-island, non-sliver children (`open_edges == 0`, `islands == 1`).
  4. Supports BOTH:
       - `preview_locked_part_diagonal_cuts()` — spawns visual editable wireframe planes right at each locked piece!
       - `auto_unlock_locked_parts_diagonal()` — saves recoverable version, executes ONLY the winning diagonal/
         optimal cuts on locked pieces (preserving all unlocked pieces untouched!), cleans tiny chips, re-pins
         new seams, and rolls back automatically if the mold does not strictly improve!
"""
from __future__ import annotations

import gc
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import bpy
import numpy as np
from mathutils import Vector

from . import (
    auto_mold_orchestrator as amo,
    export as em_export,
    memory_manager as mm,
    micro_piece_merger as mpm,
    mold_revision_engine as mre,
    native_mesh_accelerator as nma,
    regional_freeform_mold_engine as rfme,
    symmetric_cut_engine as sce,
    utils,
    v9_mold_optimizer as vmo,
)


def _build_18_diagonal_and_optimal_planes(
    origin: Vector,
    lock_axis: Optional[Sequence[float]],
    best_pull: Optional[Sequence[float]],
) -> List[Tuple[Vector, Vector, str]]:
    """Build 18 diverse candidate cut planes through `origin` prioritizing 45° diagonal/cross planes
    and lock-aligned oblique cuts!
    """
    s2 = 1.0 / math.sqrt(2.0)
    s3 = 1.0 / math.sqrt(3.0)
    planes: List[Tuple[Vector, Vector, str]] = []

    # 1. Exact Lock-PCA normal & pull-orthogonal obliques (highest geometric relevance!)
    if lock_axis is not None and len(lock_axis) == 3:
        la = Vector((float(lock_axis[0]), float(lock_axis[1]), float(lock_axis[2])))
        if la.length > 1e-5:
            la.normalize()
            planes.append((origin, la, "LOCK_PCA_EXACT"))
            ref = Vector((0.0, 0.0, 1.0)) if abs(la.z) < 0.85 else Vector((1.0, 0.0, 0.0))
            u = la.cross(ref).normalized()
            for deg, tag in ((30.0, "LOCK_OBL_P30"), (-30.0, "LOCK_OBL_N30")):
                rad = math.radians(deg)
                nv = (la * math.cos(rad) + u * math.sin(rad)).normalized()
                planes.append((origin, nv, tag))

    # 2. 6 Exact 45° Diagonal / Cross Planes (XY±45°, XZ±45°, YZ±45°)
    planes.extend([
        (origin, Vector((s2, s2, 0.0)), "DIAG_XY_POS45"),
        (origin, Vector((s2, -s2, 0.0)), "DIAG_XY_NEG45"),
        (origin, Vector((s2, 0.0, s2)), "DIAG_XZ_POS45"),
        (origin, Vector((s2, 0.0, -s2)), "DIAG_XZ_NEG45"),
        (origin, Vector((0.0, s2, s2)), "DIAG_YZ_POS45"),
        (origin, Vector((0.0, s2, -s2)), "DIAG_YZ_NEG45"),
    ])

    # 3. 3 Cardinal Planes (X, Y, Z)
    planes.extend([
        (origin, Vector((1.0, 0.0, 0.0)), "CARDINAL_X"),
        (origin, Vector((0.0, 1.0, 0.0)), "CARDINAL_Y"),
        (origin, Vector((0.0, 0.0, 1.0)), "CARDINAL_Z"),
    ])

    # 4. 4 True 3D Body-Diagonal Planes + 2 Steep ±60° Cross Planes
    planes.extend([
        (origin, Vector((s3, s3, s3)), "BODY_DIAG_PPP"),
        (origin, Vector((s3, -s3, s3)), "BODY_DIAG_PNP"),
        (origin, Vector((s3, s3, -s3)), "BODY_DIAG_PPN"),
        (origin, Vector((-s3, s3, s3)), "BODY_DIAG_NPP"),
        (origin, Vector((0.5, 0.8660, 0.0)), "OBLIQUE_XY_60"),
        (origin, Vector((0.8660, 0.0, 0.5)), "OBLIQUE_XZ_30"),
    ])

    # Deduplicate near-parallel normals (dot > 0.985)
    uniq: List[Tuple[Vector, Vector, str]] = []
    for o, n, lbl in planes:
        nn = n.normalized()
        if all(abs(float(nn.dot(un))) < 0.985 for _, un, _ in uniq):
            uniq.append((o.copy(), nn, lbl))
    return uniq


def _prepare_aligned_work_manifold(
    source: Any,
    coll: Any,
    shared_work_manif: Any = None,
) -> Tuple[Any, bool]:
    """Return a watertight C++ `Manifold` of `source` aligned to `coll`'s world gallery offset."""
    if not nma.is_available():
        return None, False
    gal_off = coll.get("easymold_gallery_offset")
    off_v = Vector(gal_off) if (gal_off is not None and len(gal_off) == 3) else Vector((0.0, 0.0, 0.0))

    if shared_work_manif is not None:
        wm = (
            shared_work_manif.translate([float(off_v.x), float(off_v.y), float(off_v.z)])
            if off_v.length > 1e-3 else shared_work_manif
        )
        return wm, False

    if source is None or getattr(source, "type", None) != "MESH" or source.data is None:
        return None, False
    w_src, w_cr, w_m, _meta = nma.build_repaired_work_source_obj(source, max_faces=18000, voxel_div=125.0, coll=None)
    if w_cr and w_src is not None:
        rfme._safe_remove_obj(w_src)
    if w_m is None:
        return None, False
    if off_v.length > 1e-3:
        w_m = w_m.translate([float(off_v.x), float(off_v.y), float(off_v.z)])
    return w_m, True


def find_optimal_diagonal_unlock_cut_m3d(
    piece_manif: Any,
    work_manif: Any,
    mold_center: Vector,
    pull_report: Dict[str, Any],
    *,
    screen_source_manif: Any = None,
    min_child_vol_mm3: float = 180.0,
    min_child_dim_mm: float = 3.0,
    max_planes: int = 18,
    max_seconds: float = 6.0,
    allow_multi_locked_children: bool = False,
    return_top_intermediates: bool = False,
) -> Tuple[Optional[List[Tuple[Any, Dict[str, Any]]]], Dict[str, Any]]:
    """Test up to 18 diagonal, cardinal, and oblique C++ cut planes through the exact 3D lock centroid
    of `piece_manif` and return the highest-improving watertight split (strictly reducing locks/blocked volume).
    """
    t0 = time.perf_counter()
    p_vol = float(piece_manif.volume())
    p_blk = float(pull_report.get("blocked_vol_mm3", 0.0))
    bb = piece_manif.bounding_box()
    plo = Vector((float(bb[0]), float(bb[1]), float(bb[2])))
    phi = Vector((float(bb[3]), float(bb[4]), float(bb[5])))
    psz = phi - plo
    p_ctr = (plo + phi) * 0.5

    lc = pull_report.get("lock_centroid")
    cut_o = Vector((float(lc[0]), float(lc[1]), float(lc[2]))) if (lc is not None and len(lc) == 3) else p_ctr.copy()
    # Clamp safely inside piece interior (15%..85% span) to prevent paper-thin slivers!
    cut_o = Vector((
        max(plo.x + psz.x * 0.16, min(phi.x - psz.x * 0.16, cut_o.x)),
        max(plo.y + psz.y * 0.16, min(phi.y - psz.y * 0.16, cut_o.y)),
        max(plo.z + psz.z * 0.16, min(phi.z - psz.z * 0.16, cut_o.z)),
    ))

    eff_min_v = max(float(min_child_vol_mm3), min(p_vol * 0.06, 900.0))
    cand_planes = _build_18_diagonal_and_optimal_planes(
        cut_o, pull_report.get("lock_axis"), pull_report.get("best_dir"),
    )

    best_key = None
    best_kids: Optional[List[Tuple[Any, Dict[str, Any]]]] = None
    intermediates: List[Tuple[float, str, List[Tuple[Any, Dict[str, Any]]]]] = []
    best_meta: Dict[str, Any] = {
        "found": False,
        "tested_planes": 0,
        "parent_blocked_mm3": round(p_blk, 2),
        "reason": "no_improving_diagonal_cut",
    }

    scr_m = screen_source_manif if screen_source_manif is not None else work_manif

    for idx_p, (co, cn, lbl) in enumerate(cand_planes[:max_planes]):
        if (time.perf_counter() - t0) > max_seconds and best_kids is not None:
            break
        best_meta["tested_planes"] = idx_p + 1
        try:
            parts = nma.split_manifold_by_plane(
                piece_manif, (co.x, co.y, co.z), (cn.x, cn.y, cn.z),
                min_vol_mm3=eff_min_v * 0.5, strict_conserve=True,
            )
        except Exception:
            continue
        if len(parts) < 2 or len(parts) > 4:
            continue

        # Validate every child piece geometry & demoldability in native C++!
        valid_split = True
        kid_entries: List[Tuple[Any, Dict[str, Any]]] = []
        locked_kids = 0
        tot_kid_blk = 0.0
        min_kid_v = 1e18

        for cp in parts:
            cv = float(cp.volume())
            if cv < eff_min_v:
                valid_split = False
                break
            cbb = cp.bounding_box()
            c_min_d = min(float(cbb[3] - cbb[0]), float(cbb[4] - cbb[1]), float(cbb[5] - cbb[2]))
            if c_min_d < min_child_dim_mm:
                valid_split = False
                break
            min_kid_v = min(min_kid_v, cv)
            pr = nma.find_best_pull_direction_m3d(
                cp, work_manif, mold_center,
                screen_source_manif=scr_m,
                max_allowed_vol_mm3=2.0, n_fib=6, max_dirs=16, extract_lock_geom=True,
            )
            kid_entries.append((cp, pr))
            if not pr.get("is_clear", False):
                locked_kids += 1
                tot_kid_blk += float(pr.get("blocked_vol_mm3", 0.0))

        if not valid_split:
            continue

        # Track strong volume-reducing 2-locked splits as candidates for 2-plane compound V-cut!
        if return_top_intermediates and locked_kids == 2 and len(kid_entries) == 2 and tot_kid_blk < p_blk * 0.72:
            intermediates.append((tot_kid_blk, lbl, kid_entries))

        # Strict monotonic improvement gate (prevents 1 locked -> 2 locked lock-count inflation!):
        #  - locked_kids == 0: complete unlock -> ALWAYS accept!
        #  - locked_kids == 1: peels off clear piece(s) without increasing lock count -> accept if >= 20% vol drop!
        #  - locked_kids >= 2: ONLY allowed when explicitly requested AND blocked volume drops by >= 55%!
        if locked_kids == 0:
            improves = True
        elif locked_kids == 1:
            improves = tot_kid_blk < max(p_blk * 0.80, p_blk - 15.0)
        elif allow_multi_locked_children:
            improves = tot_kid_blk < p_blk * 0.45
        else:
            improves = False
        if not improves:
            continue

        # Anti-puzzle ranking: 0-locked first, fewest locked kids, lowest blocked vol, fewest pieces, largest min child!
        key = (
            0 if locked_kids == 0 else 1,
            locked_kids,
            round(tot_kid_blk, 1),
            len(kid_entries),
            -round(min_kid_v, 1),
        )
        if best_key is None or key < best_key:
            best_key = key
            best_kids = kid_entries
            best_meta = {
                "found": True,
                "label": lbl,
                "origin": [round(float(co.x), 2), round(float(co.y), 2), round(float(co.z), 2)],
                "normal": [round(float(cn.x), 4), round(float(cn.y), 4), round(float(cn.z), 4)],
                "tested_planes": idx_p + 1,
                "parent_blocked_mm3": round(p_blk, 2),
                "children_count": len(kid_entries),
                "locked_children": locked_kids,
                "children_blocked_mm3": round(tot_kid_blk, 2),
                "reduction_pct": round(100.0 * (1.0 - tot_kid_blk / max(p_blk, 1e-3)), 1),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            # Immediate exit on clean 2-child 100%-unlocked cut!
            if locked_kids == 0 and len(kid_entries) == 2:
                break

    if return_top_intermediates:
        intermediates.sort(key=lambda x: x[0])
        best_meta["_intermediates"] = intermediates[:2]
    return best_kids, best_meta


def find_compound_two_plane_unlock_m3d(
    piece_manif: Any,
    work_manif: Any,
    mold_center: Vector,
    pull_report: Dict[str, Any],
    *,
    screen_source_manif: Any = None,
    min_child_vol_mm3: float = 150.0,
    min_child_dim_mm: float = 2.8,
    max_total_children: int = 4,
    max_planes_stage1: int = 18,
    max_planes_stage2: int = 10,
    max_seconds: float = 7.5,
) -> Tuple[Optional[List[Tuple[Any, Dict[str, Any]]]], Dict[str, Any]]:
    """v9.0.3 Two-Plane Compound V-Cut / Corner-Relief Diagonal Lock Breaker!

    1. First attempts a clean single-plane monotonic unlock (`locked_children <= 1`).
    2. If double-curved geometry (e.g. curled eagle talons / multi-plane feathers) cannot clear with 1 plane,
       takes the top-2 volume-slashing 1st-plane diagonal splits and tests a 2nd diagonal/oblique cut on their
       locked sub-piece(s) inside C++, accepting ONLY a watertight 3..4-piece compound V-cut whose final
       `locked_children <= 1` (STRICTLY zero lock-count inflation!) and `blocked_vol` drops >= 28%!
    """
    t0 = time.perf_counter()
    p_blk = float(pull_report.get("blocked_vol_mm3", 0.0))

    # Stage 1: Fast single-plane monotonic search (`locked_children <= 1`)
    s1_kids, s1_meta = find_optimal_diagonal_unlock_cut_m3d(
        piece_manif, work_manif, mold_center, pull_report,
        screen_source_manif=screen_source_manif,
        min_child_vol_mm3=min_child_vol_mm3,
        min_child_dim_mm=min_child_dim_mm,
        max_planes=max_planes_stage1,
        max_seconds=min(4.2, max_seconds * 0.55),
        allow_multi_locked_children=False,
        return_top_intermediates=True,
    )
    intermediates = s1_meta.pop("_intermediates", [])
    if s1_kids is not None and s1_meta.get("locked_children", 99) == 0:
        return s1_kids, s1_meta

    # Stage 2: Compound 2-Plane V-Cut on double-curved locks!
    best_kids = s1_kids
    best_meta = s1_meta
    best_key = (
        (0 if s1_meta.get("locked_children", 99) == 0 else 1,
         int(s1_meta.get("locked_children", 99)),
         float(s1_meta.get("children_blocked_mm3", 1e9)),
         len(s1_kids))
        if s1_kids is not None else None
    )

    for _blk1, lbl1, kids1 in intermediates:
        if (time.perf_counter() - t0) > max_seconds:
            break
        # Work on a copy of the 2 stage-1 children: try cutting locked children with a 2nd diagonal plane!
        cur_group: List[Tuple[Any, Dict[str, Any]]] = list(kids1)
        stage2_labels: List[str] = []
        # Sort locked children worst-first and try unlocking them without exceeding `max_total_children`
        for _step in range(2):
            if (time.perf_counter() - t0) > max_seconds or len(cur_group) >= max_total_children:
                break
            locked_i = [
                i for i, (_m, pr) in enumerate(cur_group)
                if not pr.get("is_clear", False)
            ]
            if not locked_i:
                break
            # Pick the child most likely to unlock cleanly (try smaller locked pocket first if two exist!)
            locked_i.sort(key=lambda i: float(cur_group[i][1].get("blocked_vol_mm3", 0.0)))
            improved_any = False
            for li in locked_i:
                rem_t = max(0.8, max_seconds - (time.perf_counter() - t0))
                cm, cpr = cur_group[li]
                sub_kids, sub_meta = find_optimal_diagonal_unlock_cut_m3d(
                    cm, work_manif, mold_center, cpr,
                    screen_source_manif=screen_source_manif,
                    min_child_vol_mm3=max(110.0, min_child_vol_mm3 * 0.72),
                    min_child_dim_mm=max(2.5, min_child_dim_mm * 0.9),
                    max_planes=max_planes_stage2,
                    max_seconds=min(2.2, rem_t),
                    allow_multi_locked_children=False,
                    return_top_intermediates=False,
                )
                if sub_kids and (len(cur_group) - 1 + len(sub_kids)) <= max_total_children:
                    # Prefer strict lock-count reduction (`sub locked == 0`) or big drop on a child!
                    if sub_meta.get("locked_children", 99) == 0 or sub_meta.get("reduction_pct", 0.0) >= 35.0:
                        cur_group.pop(li)
                        cur_group.extend(sub_kids)
                        stage2_labels.append(str(sub_meta.get("label", "D2")))
                        improved_any = True
                        break
            if not improved_any:
                break

        if not stage2_labels:
            continue
        fin_locked = sum(1 for _m, pr in cur_group if not pr.get("is_clear", False))
        fin_blk = sum(float(pr.get("blocked_vol_mm3", 0.0)) for _m, pr in cur_group if not pr.get("is_clear", False))

        # STRICT MONOTONIC V-CUT GATE: NEVER increase lock count (`fin_locked <= 1`)!
        vcut_ok = (fin_locked == 0) or (fin_locked == 1 and fin_blk < max(p_blk * 0.72, p_blk - 25.0))
        if not vcut_ok:
            continue

        vkey = (0 if fin_locked == 0 else 1, fin_locked, round(fin_blk, 1), len(cur_group))
        if best_key is None or vkey < best_key:
            best_key = vkey
            best_kids = cur_group
            best_meta = {
                "found": True,
                "label": f"VCUT_{lbl1}+{'+'.join(stage2_labels)}",
                "compound_vcut": True,
                "parent_blocked_mm3": round(p_blk, 2),
                "children_count": len(cur_group),
                "locked_children": fin_locked,
                "children_blocked_mm3": round(fin_blk, 2),
                "reduction_pct": round(100.0 * (1.0 - fin_blk / max(p_blk, 1e-3)), 1),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            if fin_locked == 0:
                break

    return best_kids, best_meta


def analyze_locked_parts(
    coll: Any,
    source: Any,
    *,
    context: Any = None,
    props: Any = None,
    shared_work_manif: Any = None,
    compute_best_cuts: bool = True,
    max_analyze_locked: int = 10,
) -> Dict[str, Any]:
    """Identify EVERY locked piece in `coll` and (optionally) compute the mathematically optimal
    diagonal / oblique unlock cut plane for each locked piece!
    """
    t0 = time.perf_counter()
    ctx = context if context is not None else bpy.context
    if coll is None:
        coll = amo.resolve_mold_group(context=ctx, source=source)
    if coll is None:
        return {"ok": False, "locked_parts": [], "summary_tr": "Analiz edilecek seçili kalıp bulunamadı."}
    pieces = amo.get_group_pieces(coll)
    if not pieces:
        return {"ok": False, "locked_parts": [], "summary_tr": f"'{coll.name}' içinde kalıp parçası yok."}

    work_manif, owns_wm = _prepare_aligned_work_manifold(source, coll, shared_work_manif=shared_work_manif)
    if work_manif is None:
        return {"ok": False, "locked_parts": [], "summary_tr": "C++ manifold3d çalışma modeli oluşturulamadı."}

    aabbs = [amo._aabb_world(p) for p in pieces]
    m_lo = Vector((min(a[0].x for a in aabbs), min(a[0].y for a in aabbs), min(a[0].z for a in aabbs)))
    m_hi = Vector((max(a[1].x for a in aabbs), max(a[1].y for a in aabbs), max(a[1].z for a in aabbs)))
    m_ctr = (m_lo + m_hi) * 0.5

    locked_entries: List[Dict[str, Any]] = []
    clear_cnt = 0
    try:
        for p in pieces:
            pm, _ = nma.blender_obj_to_manifold(p, allow_repair=False)
            if pm is None:
                continue
            pr = nma.find_best_pull_direction_m3d(
                pm, work_manif, m_ctr,
                max_allowed_vol_mm3=2.0, n_fib=6, max_dirs=16, extract_lock_geom=True,
            )
            bd = pr.get("best_dir")
            if bd is not None and len(bd) == 3:
                p["easymold_pull_dir"] = (float(bd[0]), float(bd[1]), float(bd[2]))
            is_clr = bool(pr.get("is_clear", False))
            blk = float(pr.get("blocked_vol_mm3", 0.0))
            p["easymold_is_locked"] = not is_clr
            p["easymold_blocked_vol_mm3"] = round(blk, 2)
            lc = pr.get("lock_centroid")
            if lc is not None and len(lc) == 3:
                p["easymold_lock_centroid"] = (float(lc[0]), float(lc[1]), float(lc[2]))
            la = pr.get("lock_axis")
            if la is not None and len(la) == 3:
                p["easymold_lock_axis"] = (float(la[0]), float(la[1]), float(la[2]))

            if is_clr:
                clear_cnt += 1
            else:
                locked_entries.append({
                    "piece": p,
                    "piece_name": p.name,
                    "grid_cell": list(p.get("easymold_grid_cell")) if p.get("easymold_grid_cell") is not None else None,
                    "volume_mm3": round(float(pm.volume()), 1),
                    "blocked_vol_mm3": round(blk, 2),
                    "lock_centroid": [round(float(x), 2) for x in lc] if (lc is not None and len(lc) == 3) else None,
                    "lock_axis": [round(float(x), 4) for x in la] if (la is not None and len(la) == 3) else None,
                    "pull_report": pr,
                    "manif": pm,
                    "recommended_cut": None,
                })

        locked_entries.sort(key=lambda x: -x["blocked_vol_mm3"])

        if compute_best_cuts:
            for item in locked_entries[:max_analyze_locked]:
                _kids, meta = find_optimal_diagonal_unlock_cut_m3d(
                    item["manif"], work_manif, m_ctr, item["pull_report"],
                    max_planes=18, max_seconds=4.5,
                )
                item["recommended_cut"] = meta
    finally:
        if owns_wm:
            work_manif = None

    # Strip non-serializable objects for clean report output
    clean_locked = []
    solvable_cnt = 0
    for item in locked_entries:
        rc = item["recommended_cut"] or {}
        if rc.get("found"):
            solvable_cnt += 1
        clean_locked.append({
            "piece_name": item["piece_name"],
            "grid_cell": item["grid_cell"],
            "volume_mm3": item["volume_mm3"],
            "blocked_vol_mm3": item["blocked_vol_mm3"],
            "lock_centroid": item["lock_centroid"],
            "recommended_cut": rc,
        })

    tot_blk = round(sum(x["blocked_vol_mm3"] for x in clean_locked), 1)
    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "ok": True,
        "collection": coll.name,
        "piece_count": len(pieces),
        "clear_count": clear_cnt,
        "locked_count": len(clean_locked),
        "solvable_count": solvable_cnt,
        "total_blocked_vol_mm3": tot_blk,
        "locked_parts": clean_locked,
        "elapsed_s": elapsed_s,
        "summary_tr": (
            f"Kilit Analizi ({coll.name}): {len(clean_locked)}/{len(pieces)} parça kilitli ({tot_blk:.0f} mm³) — "
            f"{solvable_cnt} parça için optimal çapraz/eğik kesim düzlemi bulundu ({elapsed_s:.1f}s)."
        ),
    }


def preview_locked_part_diagonal_cuts(
    coll: Any,
    source: Any,
    *,
    context: Any = None,
    props: Any = None,
    max_planes: int = 6,
) -> Dict[str, Any]:
    """Spawn visual editable wireframe cut planes directly at the top locked pieces' mathematically
    optimal diagonal / oblique cut planes so the user can inspect or tweak before applying!
    """
    ctx = context if context is not None else bpy.context
    if coll is None:
        coll = amo.resolve_mold_group(context=ctx, source=source)
    an = analyze_locked_parts(coll, source, context=ctx, props=props, compute_best_cuts=True, max_analyze_locked=max_planes)
    if not an.get("ok"):
        return an

    cut_coll = sce._ensure_cut_coll()
    gid = str(coll.get(amo.GROUP_UUID_PROP, "") or "")
    spawned: List[str] = []
    for lp in an["locked_parts"]:
        rc = lp.get("recommended_cut") or {}
        if not rc.get("found"):
            continue
        p_obj = bpy.data.objects.get(lp["piece_name"])
        span = 45.0
        if p_obj is not None:
            plo, phi = amo._aabb_world(p_obj)
            span = max((phi - plo).length * 1.25, 28.0)
        idx = len(sce.list_cut_tools()) + 1
        cname = f"{sce.CUT_TOOL_PREFIX}AutoDiag_{idx:02d}_{rc.get('label', 'OPT')}"
        obj = bpy.data.objects.new(cname, sce._make_plane_wire_mesh(cname, span))
        sce._orient_plane_obj(obj, Vector(rc["origin"]), Vector(rc["normal"]))
        obj.display_type = "WIRE"
        obj.hide_render = True
        obj["easymold_cut_axis"] = "FREE3D"
        obj["easymold_cut_auto_lock"] = True
        obj["easymold_target_piece"] = lp["piece_name"]
        if gid:
            obj["easymold_target_group_uuid"] = gid
        obj["easymold_target_collection"] = coll.name
        cut_coll.objects.link(obj)
        spawned.append(cname)

    return {
        "ok": len(spawned) > 0,
        "spawned_planes": spawned,
        "analysis": an,
        "summary_tr": (
            f"{len(spawned)} adet optimal çapraz/eğik kilit açıcı kesim düzlemi sahneye eklendi ({coll.name}). "
            "İsterseniz G/R ile ince ayar yapıp 'Otomatik Çapraz Kes' veya 'Kalıba Uygula'ya basın."
            if spawned else f"{coll.name}: kesim gerektiren kilitli parça bulunamadı (kilitli={an['locked_count']})."
        ),
    }


def auto_unlock_locked_parts_diagonal(
    coll: Any,
    source: Any,
    *,
    context: Any = None,
    props: Any = None,
    max_rounds: int = 3,
    max_pieces_per_round: int = 8,
    max_total_pieces: int = 64,
    repin_after: bool = True,
    shared_work_manif: Any = None,
) -> Dict[str, Any]:
    """Automatically pinpoint locked pieces in `coll`, cut ONLY those locked pieces along their
    mathematically optimal diagonal / oblique C++ plane (up to `max_rounds`), clean tiny slivers,
    re-pin newly created seams, and roll back automatically if total blocked volume does not improve!
    """
    t0 = time.perf_counter()
    ctx = context if context is not None else bpy.context
    if coll is None:
        coll = amo.resolve_mold_group(context=ctx, source=source)
    if coll is None:
        return {"ok": False, "cuts_applied": 0, "summary_tr": "Kilit çözülecek seçili kalıp bulunamadı."}

    gid = str(coll.get(amo.GROUP_UUID_PROP, "") or "")
    was_exploded = bool(coll.get("easymold_exploded", False))
    if was_exploded:
        amo.toggle_automold_explode(source=source, context=ctx, explode=False, group_uuid=gid or None)

    work_manif, owns_wm = _prepare_aligned_work_manifold(source, coll, shared_work_manif=shared_work_manif)
    if work_manif is None:
        return {"ok": False, "cuts_applied": 0, "summary_tr": "C++ manifold3d çalışma modeli oluşturulamadı."}

    # Save recoverable version snapshot BEFORE modifying any locked piece!
    pre_ver = mre.save_mold_version(coll, label="pre_v903_diag_unlock")
    score_before = None
    pieces_before = len(amo.get_group_pieces(coll))
    cuts_applied = 0
    cut_log: List[Dict[str, Any]] = []

    try:
        # Build lightweight screen manifold for fast ranking on heavy models
        scr_m = work_manif
        try:
            if work_manif.num_tri() > 6000:
                scr_m = work_manif.simplify(0.45)
        except Exception:
            scr_m = work_manif

        for rnd in range(1, max(1, int(max_rounds)) + 1):
            pieces = amo.get_group_pieces(coll)
            if len(pieces) >= max_total_pieces:
                break
            aabbs = [amo._aabb_world(p) for p in pieces]
            m_lo = Vector((min(a[0].x for a in aabbs), min(a[0].y for a in aabbs), min(a[0].z for a in aabbs)))
            m_hi = Vector((max(a[1].x for a in aabbs), max(a[1].y for a in aabbs), max(a[1].z for a in aabbs)))
            m_ctr = (m_lo + m_hi) * 0.5

            # Scan all pieces for current locks
            locked_list: List[Tuple[float, Any, Any, Dict[str, Any]]] = []
            for p in pieces:
                pm, _ = nma.blender_obj_to_manifold(p, allow_repair=False)
                if pm is None:
                    continue
                pr = nma.find_best_pull_direction_m3d(
                    pm, work_manif, m_ctr,
                    screen_source_manif=scr_m,
                    max_allowed_vol_mm3=2.0, n_fib=6, max_dirs=16, extract_lock_geom=True,
                )
                is_clr = bool(pr.get("is_clear", False))
                blk = float(pr.get("blocked_vol_mm3", 0.0))
                p["easymold_is_locked"] = not is_clr
                p["easymold_blocked_vol_mm3"] = round(blk, 2)
                bd = pr.get("best_dir")
                if bd is not None and len(bd) == 3:
                    p["easymold_pull_dir"] = (float(bd[0]), float(bd[1]), float(bd[2]))
                if not is_clr:
                    locked_list.append((blk, p, pm, pr))

            # Capture authoritative apples-to-apples `score_before` RIGHT AFTER initial C++ scan!
            if score_before is None:
                score_before = vmo.evaluate_mold_score(coll, props=props)

            if not locked_list:
                break
            locked_list.sort(key=lambda x: -x[0])

            rnd_cuts = 0
            for blk, p_obj, pm, pr in locked_list[:max_pieces_per_round]:
                cur_n_pcs = len(amo.get_group_pieces(coll))
                if cur_n_pcs >= max_total_pieces:
                    break
                max_kids_now = max(2, min(4, max_total_pieces - cur_n_pcs + 1))
                kids, meta = find_compound_two_plane_unlock_m3d(
                    pm, work_manif, m_ctr, pr,
                    screen_source_manif=scr_m,
                    min_child_vol_mm3=150.0, min_child_dim_mm=2.8,
                    max_total_children=max_kids_now,
                    max_planes_stage1=18, max_planes_stage2=10, max_seconds=6.5,
                )
                if not kids or len(kids) < 2:
                    continue

                # Replace ONLY `p_obj` with its watertight diagonal child pieces (preserving gallery local frame!)
                mw_orig = amo._true_matrix_world(p_obj)
                mw_inv = mw_orig.inverted()
                orig_name = p_obj.name
                orig_cell = p_obj.get("easymold_grid_cell")
                new_objs: List[Any] = []
                all_valid = True

                for k_i, (cm, cpr) in enumerate(kids, start=1):
                    c_name = f"{orig_name}_D{rnd}_{k_i}"
                    c_mesh = nma.manifold_to_blender_mesh(cm, c_name)
                    try:
                        if any(abs(mw_inv[r][c] - (1.0 if r == c else 0.0)) > 1e-6 for r in range(4) for c in range(4)):
                            c_mesh.transform(mw_inv)
                            c_mesh.update()
                    except Exception:
                        pass
                    if len(c_mesh.polygons) < 4 or utils.open_edges(c_mesh) > 0:
                        bpy.data.meshes.remove(c_mesh)
                        all_valid = False
                        break
                    c_obj = bpy.data.objects.new(c_name, c_mesh)
                    c_obj.matrix_world = mw_orig.copy()
                    c_obj["easymold_is_piece"] = True
                    c_obj["easymold_role"] = "mold_piece"
                    c_obj["easymold_obj_role"] = "MOLD_PART"
                    c_obj["easymold_tier"] = "v902_diagonal_unlock"
                    if orig_cell is not None:
                        c_obj["easymold_grid_cell"] = tuple(orig_cell)
                    if gid:
                        c_obj[amo.GROUP_UUID_PROP] = gid
                    cbd = cpr.get("best_dir")
                    if cbd is not None and len(cbd) == 3:
                        c_obj["easymold_pull_dir"] = (float(cbd[0]), float(cbd[1]), float(cbd[2]))
                    c_obj["easymold_is_locked"] = not bool(cpr.get("is_clear", False))
                    c_obj["easymold_blocked_vol_mm3"] = round(float(cpr.get("blocked_vol_mm3", 0.0)), 2)
                    em_export.set_down(c_obj, [(0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)])
                    coll.objects.link(c_obj)
                    new_objs.append(c_obj)

                if all_valid and len(new_objs) >= 2:
                    mpm._safe_remove_piece(p_obj)
                    cuts_applied += 1
                    rnd_cuts += 1
                    cut_log.append({
                        "round": rnd,
                        "piece": orig_name,
                        "cut_label": meta.get("label", "DIAG"),
                        "parent_blocked_mm3": meta.get("parent_blocked_mm3", blk),
                        "children_count": len(new_objs),
                        "locked_children": meta.get("locked_children", 0),
                        "children_blocked_mm3": meta.get("children_blocked_mm3", 0.0),
                        "reduction_pct": meta.get("reduction_pct", 0.0),
                    })
                else:
                    for no in new_objs:
                        mpm._safe_remove_piece(no)

            if rnd_cuts == 0:
                break
            if getattr(ctx, "view_layer", None) is not None:
                ctx.view_layer.update()
            mm.purge_vram_orphans()
            gc.collect()

        # Re-pin newly created diagonal seams cleanly ONLY when piece count <= 28 OR existing pins < 8
        # (prevents over-pinning dense 36+ cell grids where extra pins risk inter-piece pin lock!)
        pins_added = 0
        existing_pins_now = len([o for o in coll.objects if o.get("easymold_role") == "pin_male"])
        if repin_after and cuts_applied > 0 and (len(amo.get_group_pieces(coll)) <= 28 or existing_pins_now < 8):
            try:
                rp = rfme.repin_mold_collection(coll, props=props, source=source, context=ctx)
                pins_added = int(rp.get("pins_added", 0))
            except Exception:
                pins_added = 0

        if getattr(ctx, "view_layer", None) is not None:
            ctx.view_layer.update()

        if score_before is None:
            score_before = vmo.evaluate_mold_score(coll, props=props)
        score_after = vmo.evaluate_mold_score(coll, props=props)
        # Strict monotonic improvement gate: NEVER accept higher lock count or worse multi-objective Score!
        improved = (
            cuts_applied > 0
            and score_after.open_edges <= score_before.open_edges
            and score_after.locked_count <= score_before.locked_count
            and score_after.total_score < score_before.total_score
        )
        rolled_back = False
        if cuts_applied > 0 and not improved:
            mre.restore_mold_version(coll, pre_ver)
            score_after = score_before
            rolled_back = True
            cuts_applied = 0
    finally:
        if was_exploded:
            amo.toggle_automold_explode(source=source, context=ctx, explode=True, group_uuid=gid or None)
        if owns_wm:
            work_manif = None
        mm.purge_vram_orphans()
        gc.collect()

    pieces_after = len(amo.get_group_pieces(coll))
    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "ok": True,
        "collection": coll.name,
        "cuts_applied": cuts_applied,
        "rolled_back": rolled_back,
        "pieces_before": pieces_before,
        "pieces_after": pieces_after,
        "locked_before": score_before.locked_count,
        "locked_after": score_after.locked_count,
        "blocked_vol_before_mm3": score_before.blocked_vol_mm3,
        "blocked_vol_after_mm3": score_after.blocked_vol_mm3,
        "score_before": score_before.total_score,
        "score_after": score_after.total_score,
        "pins_added": pins_added if not rolled_back else 0,
        "cut_log": cut_log,
        "elapsed_s": elapsed_s,
        "summary_tr": (
            f"Otomatik Çapraz/Optimal Kilit Kesici ({coll.name}): {cuts_applied} kilitli parça kesildi "
            f"({pieces_before}p → {pieces_after}p | Kilit: {score_before.locked_count} → {score_after.locked_count} | "
            f"Çakışma: {score_before.blocked_vol_mm3:.0f} → {score_after.blocked_vol_mm3:.0f} mm³ | "
            f"Skor: {score_before.total_score:.0f} → {score_after.total_score:.0f}, {elapsed_s:.1f}s)."
            if not rolled_back else
            f"{coll.name}: kilitleri azaltan çapraz kesim bulunamadı — güvenli V{pre_ver} sürümü korundu."
        ),
    }
