# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""EasyMold v9.2.0 — Single-Material Rigid Anatomical-Zone Even-Multiple (`2, 4, 6, 8...`) Mold Engine
(`v9_zonal_even_mold_engine.py`).

Directly implements clean workshop single-material rigid multi-part mold construction:
  - NO mixed silicone/rigid hybrid patches — 100% single-material rigid 3D-printable mold!
  - Keeps the product 100% ONE SINGLE PIECE while partitioning the MOLD CAVITY along clean
    planar anatomical zone walls:
      1. `Sol_Kanat`  (Left Wing / Left Side Limb Zone)
      2. `Sag_Kanat`  (Right Wing / Right Side Limb Zone)
      3. `Ust_Govde`  (Upper Torso / Head Zone)
      4. `Alt_Pence`  (Lower Talons / Legs / Tail / Base Zone)
  - Inside EACH anatomical zone independently, splits the zone into **EVEN MULTIPLES (`2, 4, 6, 8...`)**
    of cleanly clampable, zero-collar clamshell pieces guided by our `v9.1.0` Zero-Tunneling
    Cached 26-Direction Z-Buffer Oracle (`v9_deep_demold_cutter.py`), so wing-root & arm collars
    are sliced cleanly along their own local silhouette axis!
  - Also provides `build_single_part_even_rigid_mold()` for Path A's 4-part keyed product sub-molds.
"""
from __future__ import annotations

import gc
import math
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

import bpy
from mathutils import Vector

from . import (
    auto_mold_orchestrator as amo,
    export as em_export,
    memory_manager as mm,
    mold_qa_validator as mqa,
    native_mesh_accelerator as nma,
    regional_freeform_mold_engine as rfme,
    utils,
    v9_deep_demold_cutter as vddc,
    v9_mold_optimizer as vmo,
    v9_smart_connector_splitter as vscs,
)


def _best_2part_clamshell_split_m3d(
    zone_m: Any,
    work_m: Any,
    src_v: Any,
    src_t: Any,
    zcache: vddc.CachedSourceZBuffer26,
    m_ctr: Vector,
    *,
    min_child_vol_mm3: float = 100.0,
    min_child_dim_mm: float = 2.6,
) -> Optional[Tuple[List[Tuple[Any, Dict[str, Any]]], str]]:
    """Split a single mold zone into the cleanest 2-piece clamshell halves across 9 cardinal + 45° planes
    passing through the zone's actual cavity center, minimizing collars (`genus`) and zero-tunneling collision!
    """
    bb = zone_m.bounding_box()
    zlo = Vector((bb[0], bb[1], bb[2]))
    zhi = Vector((bb[3], bb[4], bb[5]))
    zctr = (zlo + zhi) * 0.5

    # Intersect zone bbox with source bbox to anchor right on the trapped limb centerline!
    sbb = work_m.bounding_box()
    ilo = Vector((max(zlo.x, sbb[0]), max(zlo.y, sbb[1]), max(zlo.z, sbb[2])))
    ihi = Vector((min(zhi.x, sbb[3]), min(zhi.y, sbb[4]), min(zhi.z, sbb[5])))
    origin = (ilo + ihi) * 0.5 if (ihi.x > ilo.x and ihi.y > ilo.y and ihi.z > ilo.z) else zctr

    s2 = 1.0 / math.sqrt(2.0)
    # Build offset cardinal planes (5 fractions across the limb's actual interval `[ilo, ihi]`)
    # PLUS 6 center 45° diagonal planes so swept-back wings and offset head spheres bisect cleanly in 2 halves!
    span_i = ihi - ilo
    use_i = (span_i.x > 1.0 and span_i.y > 1.0 and span_i.z > 1.0)
    base_lo = ilo if use_i else zlo
    base_sp = span_i if use_i else (zhi - zlo)
    cand_planes: List[Tuple[Vector, Vector, str]] = []
    for fr in (0.50, 0.36, 0.64, 0.24, 0.76, 0.16, 0.84):
        for ax_i, nv, ax_lbl in (
            (1, Vector((0, 1, 0)), "Y"),
            (2, Vector((0, 0, 1)), "Z"),
            (0, Vector((1, 0, 0)), "X"),
        ):
            o_pt = origin.copy()
            o_pt[ax_i] = float(base_lo[ax_i] + base_sp[ax_i] * fr)
            cand_planes.append((o_pt, nv, f"CLAM_{ax_lbl}_{int(fr * 100)}"))
    for nv, lbl in (
        (Vector((0, s2, s2)), "CLAM_YZ45P"),
        (Vector((0, s2, -s2)), "CLAM_YZ45N"),
        (Vector((s2, s2, 0)), "CLAM_XY45P"),
        (Vector((s2, -s2, 0)), "CLAM_XY45N"),
        (Vector((s2, 0, s2)), "CLAM_XZ45P"),
        (Vector((s2, 0, -s2)), "CLAM_XZ45N"),
    ):
        cand_planes.append((origin, nv, lbl))

    z_scr = nma._simplify_for_screen(zone_m, eps=0.45, min_tris=2800)
    used_proxy = (z_scr is not zone_m)
    best_key = None
    best_plane: Optional[Tuple[Vector, Vector]] = None
    best_lbl = ""
    best_scr_kids = None

    for o_pt, nv, lbl in cand_planes:
        try:
            parts = nma.split_manifold_by_plane(
                z_scr, (o_pt.x, o_pt.y, o_pt.z), (nv.x, nv.y, nv.z),
                min_vol_mm3=min_child_vol_mm3 * 0.65, strict_conserve=True,
            )
        except Exception:
            continue
        if len(parts) != 2:
            continue
        valid = True
        k_states = []
        tot_gen = 0
        tot_blk = 0.0
        clr_cnt = 0
        for cp in parts:
            if float(cp.volume()) < min_child_vol_mm3:
                valid = False
                break
            cbb = cp.bounding_box()
            if min(float(cbb[3] - cbb[0]), float(cbb[4] - cbb[1]), float(cbb[5] - cbb[2])) < min_child_dim_mm:
                valid = False
                break
            pr = vddc.find_best_pull_zero_tunnel_m3d(
                cp, work_m, src_v, src_t, m_ctr,
                certify_cpp_on_clear=False, extract_clusters=False, zbuf_cache=zcache, max_dirs=14,
            )
            k_states.append((cp, pr))
            tot_gen += int(pr.get("piece_genus", 0))
            if pr.get("is_clear", False):
                clr_cnt += 1
            else:
                tot_blk += float(pr.get("blocked_vol_mm3", 0.0))
        if not valid:
            continue

        # On Z-buffer 2/2 clear candidate, confirm with C++ right away (fast!) so we don't stop on a grazing rim!
        if clr_cnt == 2 and tot_gen == 0 and (not used_proxy):
            cpp_ok = 0
            cpp_blk = 0.0
            ver_states = []
            for cp, pr in k_states:
                vpr = vddc.find_best_pull_zero_tunnel_m3d(
                    cp, work_m, src_v, src_t, m_ctr,
                    preferred_dir=pr.get("best_dir"),
                    certify_cpp_on_clear=True, extract_clusters=False, zbuf_cache=zcache, max_dirs=14,
                )
                ver_states.append((cp, vpr))
                if vpr.get("is_clear", False):
                    cpp_ok += 1
                else:
                    cpp_blk += float(vpr.get("blocked_vol_mm3", 0.0))
            k_states = ver_states
            clr_cnt = cpp_ok
            tot_blk = cpp_blk

        key = (
            0 if clr_cnt == 2 else 1,
            tot_gen,
            -clr_cnt,
            round(tot_blk, 1),
        )
        if best_key is None or key < best_key:
            best_key = key
            best_plane = (o_pt, nv)
            best_lbl = lbl
            best_scr_kids = k_states
            if clr_cnt == 2 and tot_gen == 0:
                break

    if best_plane is None:
        return None

    if used_proxy:
        try:
            hi_parts = nma.split_manifold_by_plane(
                zone_m, (best_plane[0].x, best_plane[0].y, best_plane[0].z),
                (best_plane[1].x, best_plane[1].y, best_plane[1].z),
                min_vol_mm3=min_child_vol_mm3 * 0.65, strict_conserve=True,
            )
        except Exception:
            return None
        if len(hi_parts) < 2:
            return None
        out_states = []
        for km in hi_parts:
            kpr = vddc.find_best_pull_zero_tunnel_m3d(
                km, work_m, src_v, src_t, m_ctr,
                certify_cpp_on_clear=False, extract_clusters=True, zbuf_cache=zcache, max_dirs=26,
            )
            out_states.append((km, kpr))
        return out_states, best_lbl

    out_states = []
    for km, kpr in best_scr_kids:
        if not kpr.get("is_clear", False):
            kpr = vddc.find_best_pull_zero_tunnel_m3d(
                km, work_m, src_v, src_t, m_ctr,
                preferred_dir=kpr.get("best_dir"),
                certify_cpp_on_clear=False, extract_clusters=True, zbuf_cache=zcache, max_dirs=26,
            )
        out_states.append((km, kpr))
    return out_states, best_lbl


def _split_piece_best_2way_m3d(
    pm: Any,
    pr: Dict[str, Any],
    work_m: Any,
    src_v: Any,
    src_t: Any,
    zcache: vddc.CachedSourceZBuffer26,
    m_ctr: Vector,
    *,
    min_child_vol_mm3: float = 100.0,
    min_child_dim_mm: float = 2.5,
    force_split: bool = False,
) -> Optional[Tuple[List[Tuple[Any, Dict[str, Any]]], str]]:
    """Split one piece cleanly into EXACTLY 2 watertight halves using collar-aware & cluster-face planes."""
    p_vol = float(pm.volume())
    if p_vol < min_child_vol_mm3 * 2.1:
        return None
    p_blk = float(pr.get("blocked_vol_mm3", 0.0))
    p_gen = int(pr.get("piece_genus", 0))

    cand_planes = vddc._build_collar_and_limb_cut_planes(pm, pr)
    pm_scr = nma._simplify_for_screen(pm, eps=0.45, min_tris=2800)
    used_proxy = (pm_scr is not pm)

    best_key = None
    best_plane = None
    best_lbl = ""
    best_scr_kids = None
    t0 = time.perf_counter()

    for co, cn, lbl in cand_planes:
        if best_plane is not None and (time.perf_counter() - t0) > 2.0:
            break
        try:
            parts = nma.split_manifold_by_plane(
                pm_scr, (co.x, co.y, co.z), (cn.x, cn.y, cn.z),
                min_vol_mm3=min_child_vol_mm3 * 0.65, strict_conserve=True,
            )
        except Exception:
            continue
        if len(parts) != 2:
            continue

        valid = True
        k_states = []
        clr_cnt = 0
        tot_blk = 0.0
        max_blk = 0.0
        sum_gen = 0
        min_kv = 1e18
        for cp in parts:
            cv = float(cp.volume())
            if cv < min_child_vol_mm3:
                valid = False
                break
            cbb = cp.bounding_box()
            if min(float(cbb[3] - cbb[0]), float(cbb[4] - cbb[1]), float(cbb[5] - cbb[2])) < min_child_dim_mm:
                valid = False
                break
            min_kv = min(min_kv, cv)
            cpr = vddc.find_best_pull_zero_tunnel_m3d(
                cp, work_m, src_v, src_t, m_ctr,
                certify_cpp_on_clear=False, extract_clusters=False, zbuf_cache=zcache, max_dirs=14,
            )
            k_states.append((cp, cpr))
            sum_gen += int(cpr.get("piece_genus", 0))
            if cpr.get("is_clear", False):
                clr_cnt += 1
            else:
                bv = float(cpr.get("blocked_vol_mm3", 0.0))
                tot_blk += bv
                max_blk = max(max_blk, bv)
        if not valid:
            continue

        # If parent had a small C++-only rim lock (`p_blk <= 35 mm³`), confirm Z-buffer 2/2 clear with C++
        # so we don't stop early on a plane that didn't actually eliminate the tiny C++ lock!
        if clr_cnt == 2 and p_blk <= 35.0 and (not used_proxy) and (not pr.get("is_clear", False)):
            cpp_ok = 0
            cpp_tot = 0.0
            cpp_max = 0.0
            ver_s = []
            for cp, cpr in k_states:
                vpr = vddc.find_best_pull_zero_tunnel_m3d(
                    cp, work_m, src_v, src_t, m_ctr,
                    preferred_dir=cpr.get("best_dir"),
                    certify_cpp_on_clear=True, extract_clusters=False, zbuf_cache=zcache, max_dirs=14,
                )
                ver_s.append((cp, vpr))
                if vpr.get("is_clear", False):
                    cpp_ok += 1
                else:
                    bv = float(vpr.get("blocked_vol_mm3", 0.0))
                    cpp_tot += bv
                    cpp_max = max(cpp_max, bv)
            k_states = ver_s
            clr_cnt = cpp_ok
            tot_blk = cpp_tot
            max_blk = cpp_max

        all_clear = (clr_cnt == 2)
        collar_opened = (p_gen >= 1 and sum_gen < p_gen)
        if (not force_split) and (not (
            all_clear or collar_opened or (clr_cnt >= 1 and max_blk <= p_blk * 0.96)
            or max_blk < p_blk * 0.85 or tot_blk < p_blk * 0.88
        )):
            continue

        key = (
            0 if all_clear else 1,
            0 if collar_opened else 1,
            -clr_cnt,
            round(tot_blk * 0.45 + max_blk * 0.55, 1),
            -round(min_kv, 0),
        )
        if best_key is None or key < best_key:
            best_key = key
            best_plane = (co, cn)
            best_lbl = lbl
            best_scr_kids = k_states
            if all_clear:
                break

    if best_plane is None:
        return None

    if used_proxy:
        try:
            hi_parts = nma.split_manifold_by_plane(
                pm, (best_plane[0].x, best_plane[0].y, best_plane[0].z),
                (best_plane[1].x, best_plane[1].y, best_plane[1].z),
                min_vol_mm3=min_child_vol_mm3 * 0.65, strict_conserve=True,
            )
        except Exception:
            return None
        if len(hi_parts) != 2:
            return None
        out_s = []
        for km in hi_parts:
            kpr = vddc.find_best_pull_zero_tunnel_m3d(
                km, work_m, src_v, src_t, m_ctr,
                certify_cpp_on_clear=False, extract_clusters=True, zbuf_cache=zcache, max_dirs=26,
            )
            out_s.append((km, kpr))
        return out_s, best_lbl

    out_s = []
    for km, kpr in best_scr_kids:
        if not kpr.get("is_clear", False):
            kpr = vddc.find_best_pull_zero_tunnel_m3d(
                km, work_m, src_v, src_t, m_ctr,
                preferred_dir=kpr.get("best_dir"),
                certify_cpp_on_clear=False, extract_clusters=True, zbuf_cache=zcache, max_dirs=26,
            )
        out_s.append((km, kpr))
    return out_s, best_lbl


def _partition_single_zone_even_2n(
    zone_m: Any,
    zone_tag: str,
    work_m: Any,
    src_v: Any,
    src_t: Any,
    zcache: vddc.CachedSourceZBuffer26,
    m_ctr: Vector,
    *,
    max_even_parts: int = 6,
    min_child_vol_mm3: float = 110.0,
    max_seconds: float = 24.0,
) -> Dict[str, Any]:
    """Partition ONE anatomical mold zone into strictly EVEN multiples (`2, 4, 6, 8...`)
    of single-material rigid pieces, stopping as soon as all pieces in the zone are 0-lock!
    """
    t0 = time.perf_counter()
    max_even = max(2, int(max_even_parts) - (int(max_even_parts) % 2))

    # Stage 1: Optimal 2-piece clamshell split right through this zone's limb axis!
    clam = _best_2part_clamshell_split_m3d(
        zone_m, work_m, src_v, src_t, zcache, m_ctr, min_child_vol_mm3=min_child_vol_mm3,
    )
    if clam is None:
        pr0 = vddc.find_best_pull_zero_tunnel_m3d(
            zone_m, work_m, src_v, src_t, m_ctr,
            certify_cpp_on_clear=True, extract_clusters=True, zbuf_cache=zcache,
        )
        return {
            "zone": zone_tag, "states": [(zone_m, pr0, f"{zone_tag}_1")],
            "piece_count": 1, "is_even": False, "clear_count": 1 if pr0["is_clear"] else 0,
            "locked_count": 0 if pr0["is_clear"] else 1, "collar_count": 1 if pr0["is_collar_wrap"] else 0,
        }

    k2, lbl2 = clam
    states: List[Tuple[Any, Dict[str, Any], str]] = [
        (k2[0][0], k2[0][1], f"{zone_tag}_1"),
        (k2[1][0], k2[1][1], f"{zone_tag}_2"),
    ]
    stalled: set = set()

    # Stage 2: Pairwise even-increment loop (`2 -> 4 -> 6 -> 8...`) + post-C++ certification refinement!
    # If final C++ certification reveals any tiny grazing rim lock and budget allows `+2`, split & re-certify!
    cert_states: List[Tuple[Any, Dict[str, Any], str]] = []
    for _cert_round in range(2):
        while (len(states) + 2) <= max_even and (time.perf_counter() - t0) < float(max_seconds):
            locked = [
                i for i, (pm, pr, _tg) in enumerate(states)
                if (not pr.get("is_clear", False)) and (id(pm) not in stalled)
            ]
            if not locked:
                break
            locked.sort(key=lambda i: (
                0 if states[i][1].get("is_collar_wrap", False) else 1,
                -int(states[i][1].get("piece_genus", 0)),
                -float(states[i][1].get("blocked_vol_mm3", 0.0)),
            ))

            # Split worst locked piece first (`+1`)
            idx_a = locked[0]
            res_a = _split_piece_best_2way_m3d(
                states[idx_a][0], states[idx_a][1], work_m, src_v, src_t, zcache, m_ctr,
                min_child_vol_mm3=min_child_vol_mm3, force_split=(_cert_round > 0),
            )
            if res_a is None:
                stalled.add(id(states[idx_a][0]))
                continue

            # Maintain STRICT EVEN parity (`+2` total) inside this zone:
            kids_a, _lbl_a = res_a
            tg_a = states[idx_a][2]

            split_b_done = False
            if len(locked) >= 2:
                for idx_b in locked[1:]:
                    res_b = _split_piece_best_2way_m3d(
                        states[idx_b][0], states[idx_b][1], work_m, src_v, src_t, zcache, m_ctr,
                        min_child_vol_mm3=min_child_vol_mm3, force_split=(_cert_round > 0),
                    )
                    if res_b is not None:
                        kids_b, _lbl_b = res_b
                        tg_b = states[idx_b][2]
                        for rm_i in sorted((idx_a, idx_b), reverse=True):
                            states.pop(rm_i)
                        states.append((kids_a[0][0], kids_a[0][1], f"{tg_a}a"))
                        states.append((kids_a[1][0], kids_a[1][1], f"{tg_a}b"))
                        states.append((kids_b[0][0], kids_b[0][1], f"{tg_b}a"))
                        states.append((kids_b[1][0], kids_b[1][1], f"{tg_b}b"))
                        split_b_done = True
                        break

            if not split_b_done:
                locked_ka = [j for j in (0, 1) if not kids_a[j][1].get("is_clear", False)]
                if locked_ka:
                    lk_j = max(locked_ka, key=lambda j: float(kids_a[j][1].get("blocked_vol_mm3", 0.0)))
                    res_sub = _split_piece_best_2way_m3d(
                        kids_a[lk_j][0], kids_a[lk_j][1], work_m, src_v, src_t, zcache, m_ctr,
                        min_child_vol_mm3=min_child_vol_mm3, force_split=True,
                    )
                    if res_sub is not None:
                        sub_k, _ = res_sub
                        other_j = 1 - lk_j
                        states.pop(idx_a)
                        states.append((kids_a[other_j][0], kids_a[other_j][1], f"{tg_a}a"))
                        states.append((sub_k[0][0], sub_k[0][1], f"{tg_a}b1"))
                        states.append((sub_k[1][0], sub_k[1][1], f"{tg_a}b2"))
                        split_b_done = True

            if not split_b_done:
                others = [i for i in range(len(states)) if i != idx_a]
                others.sort(key=lambda i: -float(states[i][0].volume()))
                for idx_o in others[:2]:
                    res_o = _split_piece_best_2way_m3d(
                        states[idx_o][0], states[idx_o][1], work_m, src_v, src_t, zcache, m_ctr,
                        min_child_vol_mm3=min_child_vol_mm3, force_split=True,
                    )
                    if res_o is not None and all(k[1].get("is_clear", False) or (not states[idx_o][1].get("is_clear", False)) for k in res_o[0]):
                        kids_o, _ = res_o
                        tg_o = states[idx_o][2]
                        for rm_i in sorted((idx_a, idx_o), reverse=True):
                            states.pop(rm_i)
                        states.append((kids_a[0][0], kids_a[0][1], f"{tg_a}a"))
                        states.append((kids_a[1][0], kids_a[1][1], f"{tg_a}b"))
                        states.append((kids_o[0][0], kids_o[0][1], f"{tg_o}a"))
                        states.append((kids_o[1][0], kids_o[1][1], f"{tg_o}b"))
                        split_b_done = True
                        break

            if not split_b_done:
                stalled.add(id(states[idx_a][0]))

        # Authoritative zero-tunneling + C++ certification on every piece in this zone!
        cert_states = []
        for pm, pr, tg in states:
            fpr = vddc.find_best_pull_zero_tunnel_m3d(
                pm, work_m, src_v, src_t, m_ctr,
                preferred_dir=pr.get("best_dir"),
                certify_cpp_on_clear=True, extract_clusters=True, zbuf_cache=zcache,
            )
            cert_states.append((pm, fpr, tg))
        if all(p.get("is_clear", False) for _, p, _ in cert_states) or (len(cert_states) + 2) > max_even:
            break
        # Feed any newly discovered C++-locked pieces back for 1 clean even refinement round!
        states = list(cert_states)
        stalled.clear()

    clr = sum(1 for _, p, _ in cert_states if p.get("is_clear", False))
    col = sum(1 for _, p, _ in cert_states if p.get("is_collar_wrap", False))
    blk = round(sum(float(p.get("blocked_vol_mm3", 0.0)) for _, p, _ in cert_states if not p.get("is_clear", False)), 1)
    return {
        "zone": zone_tag,
        "states": cert_states,
        "piece_count": len(cert_states),
        "is_even": (len(cert_states) % 2 == 0),
        "clear_count": clr,
        "locked_count": len(cert_states) - clr,
        "collar_count": col,
        "blocked_vol_mm3": blk,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def build_single_part_even_rigid_mold(
    source: Any,
    props: Any = None,
    *,
    context: Any = None,
    collection_name: Optional[str] = None,
    max_even_parts: int = 8,
    max_seconds: float = 28.0,
) -> Dict[str, Any]:
    """Build a 100% single-material rigid mold with strictly EVEN piece count (`2, 4, 6, 8...`)
    for a single part (or anatomical split product piece), using zero-tunneling clamshell decomposition!
    """
    t0 = time.perf_counter()
    ctx = context if context is not None else bpy.context
    scene = getattr(ctx, "scene", None)
    if props is None and scene is not None:
        props = getattr(scene, "easymold_props", None)
    if source is None or getattr(source, "type", None) != "MESH" or source.data is None:
        return {"ok": False, "summary_tr": "Geçerli bir 3B parça seçin."}
    if not nma.is_available():
        return {"ok": False, "summary_tr": "Yerel C++ manifold3d modülü yüklü değil."}

    cfg = rfme.extract_user_mold_settings(props)
    w = float(cfg["margin_mm"])
    w_src, w_cr, work_m, _ = nma.build_repaired_work_source_obj(source, max_faces=28000, voxel_div=160.0, coll=None)
    if work_m is None or work_m.is_empty():
        if w_cr and w_src is not None:
            rfme._safe_remove_obj(w_src)
        return {"ok": False, "summary_tr": "Çalışma modeli oluşturulamadı."}

    try:
        s_lo, s_hi = amo._aabb_world(w_src)
        m_lo = s_lo - Vector((w, w, w))
        m_hi = s_hi + Vector((w, w, w))
        m_ctr = (m_lo + m_hi) * 0.5
        cav_m = nma.carve_cavity_box_m3d(work_m, m_lo, m_hi)
        if cav_m is None or cav_m.is_empty():
            return {"ok": False, "summary_tr": "Kalıp boşluğu oyulamadı."}

        src_v, src_t = vddc._manifold_to_verts_tris(work_m)
        zcache = vddc.CachedSourceZBuffer26(src_v, src_t, pixel_mm=0.72, max_grid=152)

        # v9.2.0 Axial Connector-Socket Slide-Cap Detacher:
        # If `source` has female dowel/plug sockets on flat cut end-faces (`easymold_connector_planes_json`),
        # slice strictly 0.06 mm INSIDE the flat cut face (`plane_offset = co.dot(cn) - 0.06`, NO outward sos shift!),
        # collect the disconnected female socket-fill peg(s) from the `-cn` side, bridge them cleanly onto the `+cn`
        # end-cap (`cap_m`), and verify the resulting 1-piece SlideCap pulls coaxially along `+cn` with 0.000 mm³!
        slide_cap_states: List[Tuple[Any, Dict[str, Any], str]] = []
        rem_cav = cav_m
        raw_cplanes = source.get("easymold_connector_planes_json", "")
        if raw_cplanes:
            try:
                import json as _json_cp
                cplanes = _json_cp.loads(raw_cplanes)
                for cp_i, (orig_l, norm_l) in enumerate(cplanes, start=1):
                    co = Vector((float(orig_l[0]), float(orig_l[1]), float(orig_l[2])))
                    cn = Vector((float(norm_l[0]), float(norm_l[1]), float(norm_l[2]))).normalized()
                    plane_off = float(co.dot(cn)) - 0.06
                    pos_raw, neg_raw = rem_cav.split_by_plane([float(cn.x), float(cn.y), float(cn.z)], plane_off)
                    if pos_raw.is_empty() or neg_raw.is_empty():
                        continue
                    if float(pos_raw.volume()) < 60.0 or float(neg_raw.volume()) < 150.0:
                        continue
                    rem_v = max(float(rem_cav.volume()), 1.0)
                    neg_comps = [c for c in neg_raw.decompose() if (not c.is_empty()) and float(c.volume()) >= 1.5]
                    if len(neg_comps) < 2:
                        # No disconnected female socket peg on this cut face -> no axial SlideCap needed!
                        continue
                    neg_comps.sort(key=lambda c: float(c.volume()), reverse=True)
                    body_comps = [neg_comps[0]]
                    peg_comps = []
                    for c in neg_comps[1:]:
                        cv = float(c.volume())
                        cbb = c.bounding_box()
                        # Socket peg sits inside `-cn` touching the cut face (`plane_off`) with `< 8%` volume
                        max_dot = max(
                            x * cn.x + y * cn.y + z * cn.z
                            for x in (cbb[0], cbb[3]) for y in (cbb[1], cbb[4]) for z in (cbb[2], cbb[5])
                        )
                        if cv < rem_v * 0.08 and max_dot >= (plane_off - 0.35):
                            peg_comps.append(c)
                        else:
                            body_comps.append(c)
                    if not peg_comps:
                        continue

                    cap_m = pos_raw
                    for pg in peg_comps:
                        # Bridge the exact 0.06 mm planar seam into `pos_raw` strictly outside `work_m`!
                        pg_bridge = pg.translate([float(cn.x * 0.12), float(cn.y * 0.12), float(cn.z * 0.12)]) - work_m
                        cap_m = cap_m + pg + pg_bridge
                    body_m = body_comps[0]
                    for bc in body_comps[1:]:
                        body_m = body_m + bc

                    if len(cap_m.decompose()) != 1:
                        continue
                    cap_pr = vddc.find_best_pull_zero_tunnel_m3d(
                        cap_m, work_m, src_v, src_t, m_ctr,
                        preferred_dir=(cn.x, cn.y, cn.z),
                        certify_cpp_on_clear=True, extract_clusters=False, zbuf_cache=zcache,
                    )
                    if cap_pr.get("is_clear", False):
                        slide_cap_states.append((cap_m, cap_pr, f"SlideCap{cp_i}"))
                        rem_cav = body_m
            except Exception:
                pass

        rem_max_even = max(4, int(max_even_parts))
        zres = _partition_single_zone_even_2n(
            rem_cav, "Part", work_m, src_v, src_t, zcache, m_ctr,
            max_even_parts=rem_max_even,
            min_child_vol_mm3=max(90.0, min(180.0, float(cav_m.volume()) * 0.002)),
            max_seconds=max_seconds,
        )
        all_sub_states = list(zres["states"]) + slide_cap_states
        zt_lk_tot = sum(1 for _, p, _ in all_sub_states if not p.get("is_clear", False))
        zt_col_tot = sum(1 for _, p, _ in all_sub_states if p.get("is_collar_wrap", False))

        cname = collection_name or f"EM_V92_EvenMold_{source.name[:22]}"
        old_c = bpy.data.collections.get(cname)
        if old_c is not None:
            utils.delete_collection(old_c)
        coll = bpy.data.collections.new(cname)
        scene.collection.children.link(coll)
        gid = str(uuid.uuid4())[:8]
        coll[amo.GROUP_UUID_PROP] = gid
        coll["easymold_role"] = "auto_mold"
        coll["easymold_source_name"] = source.name
        coll["easymold_strategy_id"] = "V92_SINGLE_MATERIAL_EVEN_2N"

        pieces = []
        for idx, (pm, pr, tg) in enumerate(all_sub_states, start=1):
            p = nma.manifold_to_blender_obj(pm, f"EM_V92_{tg}_{idx:02d}", coll, is_piece=True)
            p[amo.GROUP_UUID_PROP] = gid
            p["easymold_role"] = "mold_piece"
            p["easymold_obj_role"] = "MOLD_PART"
            p["easymold_tier"] = "v92_even_rigid"
            p["easymold_piece_index"] = idx
            p["easymold_piece_genus"] = int(pr.get("piece_genus", 0))
            bd = pr.get("best_dir") or (0.0, 1.0, 0.0)
            p["easymold_pull_dir"] = (float(bd[0]), float(bd[1]), float(bd[2]))
            p["easymold_is_locked"] = not bool(pr.get("is_clear", False))
            p["easymold_blocked_vol_mm3"] = round(float(pr.get("blocked_vol_mm3", 0.0)), 2)
            em_export.set_down(p, [(0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)])
            pieces.append(p)

        rfme._carve_open_channels(pieces, coll, s_lo, s_hi, m_lo, m_hi, source=w_src, source_name=source.name, props=props)
        rfme._attach_pins_and_bolts(pieces, coll, m_lo, m_hi, split_axis="Y", props=props, source=w_src)
        if getattr(ctx, "view_layer", None) is not None:
            ctx.view_layer.update()

        qa = mqa.run_independent_mold_qa(source, coll, props, work_source=w_src)
        sc = vmo.evaluate_mold_score(coll, props=props, qa_report=qa)
        return {
            "ok": True,
            "collection_name": coll.name,
            "piece_count": len(pieces),
            "is_even": (len(pieces) % 2 == 0),
            "locked_piece_count": int(sc.locked_count),
            "zt_locked_count": int(zt_lk_tot),
            "collar_count": int(zt_col_tot),
            "total_blocked_vol_mm3": float(sc.blocked_vol_mm3),
            "open_edges": int(sc.open_edges),
            "pins": int(sc.pin_count),
            "score_total": float(sc.total_score),
            "qa_status": str(qa.overall_status),
            "production_ready": bool(qa.production_ready),
            "verdict_4state": "PASS" if qa.production_ready else ("WARN" if sc.locked_count == 0 else "FAIL"),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
    finally:
        if w_cr and w_src is not None:
            rfme._safe_remove_obj(w_src)
        mm.purge_vram_orphans()
        gc.collect()


def build_zonal_even_single_material_rigid_mold(
    source: Any,
    props: Any = None,
    *,
    context: Any = None,
    collection_name: Optional[str] = None,
    max_even_per_zone: Optional[int] = None,
    max_seconds: float = 95.0,
) -> Dict[str, Any]:
    """Path B (v9.2.0): Whole-Product Single-Material RIGID Mold partitioned along 4 clean
    anatomical zones (`Sol_Kanat`, `Sag_Kanat`, `Ust_Govde`, `Alt_Pence`), with EACH zone
    strictly split into EVEN multiples (`2, 4, 6, 8...`) of zero-collar rigid pieces!
    """
    t0 = time.perf_counter()
    ctx = context if context is not None else bpy.context
    scene = getattr(ctx, "scene", None)
    if props is None and scene is not None:
        props = getattr(scene, "easymold_props", None)
    if source is None or getattr(source, "type", None) != "MESH" or source.data is None:
        return {"ok": False, "summary_tr": "Önce geçerli bir 3B kaynak model seçin."}
    if not nma.is_available():
        return {"ok": False, "summary_tr": "Yerel C++ manifold3d modülü yüklü değil."}

    cfg = rfme.extract_user_mold_settings(props)
    w = float(cfg["margin_mm"])
    eff_per_zone = int(
        max_even_per_zone
        if max_even_per_zone is not None
        else int(getattr(props, "v9_zone_max_even_parts", 6) if props else 6)
    )
    eff_per_zone = max(2, eff_per_zone - (eff_per_zone % 2))

    w_src, w_cr, work_m, _ = nma.build_repaired_work_source_obj(source, max_faces=34000, voxel_div=175.0, coll=None)
    if work_m is None or work_m.is_empty():
        if w_cr and w_src is not None:
            rfme._safe_remove_obj(w_src)
        return {"ok": False, "summary_tr": "Su sızdırmaz çalışma modeli oluşturulamadı."}

    try:
        s_lo, s_hi = amo._aabb_world(w_src)
        s_sz = s_hi - s_lo
        s_ctr = (s_lo + s_hi) * 0.5
        m_lo = s_lo - Vector((w, w, w))
        m_hi = s_hi + Vector((w, w, w))
        m_ctr = (m_lo + m_hi) * 0.5
        cav_m = nma.carve_cavity_box_m3d(work_m, m_lo, m_hi)
        if cav_m is None or cav_m.is_empty():
            return {"ok": False, "summary_tr": "Kalıp boşluğu oyulamadı."}

        # 1. Isolate 4 Clean Anatomical Mold Zones along exact thick-root / waist planes!
        dom_i = max(range(3), key=lambda k: float(s_sz[k]))
        nv_dom = Vector((1.0 if dom_i == 0 else 0.0, 1.0 if dom_i == 1 else 0.0, 1.0 if dom_i == 2 else 0.0))
        fr_l = vscs._find_best_thick_seam_fraction(work_m, s_lo, s_sz, s_ctr, dom_i, nv_dom, 0.33)
        fr_r = vscs._find_best_thick_seam_fraction(work_m, s_lo, s_sz, s_ctr, dom_i, nv_dom, 0.67)
        c_l = s_lo[dom_i] + s_sz[dom_i] * fr_l
        c_r = s_lo[dom_i] + s_sz[dom_i] * fr_r

        p_l = m_ctr.copy(); p_l[dom_i] = c_l
        p_r = m_ctr.copy(); p_r[dom_i] = c_r

        # Split mold cavity into Left Limb Zone, Center Core Zone, Right Limb Zone
        zones: List[Tuple[str, Any]] = []
        side_a = nma.split_manifold_by_plane(cav_m, p_l, nv_dom, min_vol_mm3=100.0, strict_conserve=True)
        # Identify left (`ctr[dom_i] < c_l`) vs rest (`ctr[dom_i] >= c_l`)
        left_parts, rest_parts = [], []
        for pm in side_a:
            bb = pm.bounding_box()
            if (bb[dom_i] + bb[dom_i + 3]) * 0.5 < c_l:
                left_parts.append(pm)
            else:
                rest_parts.append(pm)

        if left_parts:
            z_left = left_parts[0]
            for lp in left_parts[1:]:
                z_left = z_left + lp
            zones.append(("SolKanat", z_left))

        center_parts, right_parts = [], []
        for rp in rest_parts:
            sub = nma.split_manifold_by_plane(rp, p_r, nv_dom, min_vol_mm3=100.0, strict_conserve=True)
            for sp in sub:
                bb = sp.bounding_box()
                if (bb[dom_i] + bb[dom_i + 3]) * 0.5 > c_r:
                    right_parts.append(sp)
                else:
                    center_parts.append(sp)

        if right_parts:
            z_right = right_parts[0]
            for rp in right_parts[1:]:
                z_right = z_right + rp
            zones.append(("SagKanat", z_right))

        # Split Center Core vertically along Z (or 2nd axis) into Upper Body & Lower Talons/Base!
        if center_parts:
            z_center = center_parts[0]
            for cp in center_parts[1:]:
                z_center = z_center + cp
            sec_i = 2 if (dom_i != 2 and float(s_sz.z) >= 16.0) else max((k for k in range(3) if k != dom_i), key=lambda k: float(s_sz[k]))
            nv_sec = Vector((1.0 if sec_i == 0 else 0.0, 1.0 if sec_i == 1 else 0.0, 1.0 if sec_i == 2 else 0.0))
            fr_v = vscs._find_best_thick_seam_fraction(work_m, s_lo, s_sz, s_ctr, sec_i, nv_sec, 0.42)
            c_v = s_lo[sec_i] + s_sz[sec_i] * fr_v
            p_v = m_ctr.copy(); p_v[sec_i] = c_v
            v_split = nma.split_manifold_by_plane(z_center, p_v, nv_sec, min_vol_mm3=100.0, strict_conserve=True)
            low_p, up_p = [], []
            for vp in v_split:
                bb = vp.bounding_box()
                if (bb[sec_i] + bb[sec_i + 3]) * 0.5 < c_v:
                    low_p.append(vp)
                else:
                    up_p.append(vp)
            if up_p:
                zu = up_p[0]
                for p_u in up_p[1:]:
                    zu = zu + p_u
                zones.append(("UstGovde", zu))
            if low_p:
                zl = low_p[0]
                for p_lo in low_p[1:]:
                    zl = zl + p_lo
                zones.append(("AltPence", zl))

        if not zones:
            zones = [("TumGovde", cav_m)]

        # 2. Partition EACH anatomical zone independently into strictly EVEN (`2, 4, 6, 8...`) rigid pieces!
        src_v, src_t = vddc._manifold_to_verts_tris(work_m)
        zcache = vddc.CachedSourceZBuffer26(src_v, src_t, pixel_mm=0.72, max_grid=160)
        all_states: List[Tuple[Any, Dict[str, Any], str]] = []
        zone_reports: List[Dict[str, Any]] = []
        per_zone_budget = max(12.0, float(max_seconds) / float(max(len(zones), 1)))

        for z_tag, z_manif in zones:
            # Give Lower Talons / Center slightly deeper even cap (+2) when `eff_per_zone >= 4`
            z_cap = eff_per_zone + (2 if (z_tag == "AltPence" and eff_per_zone >= 4) else 0)
            zr = _partition_single_zone_even_2n(
                z_manif, z_tag, work_m, src_v, src_t, zcache, m_ctr,
                max_even_parts=z_cap,
                min_child_vol_mm3=max(105.0, min(200.0, float(cav_m.volume()) * 0.0018)),
                max_seconds=per_zone_budget,
            )
            all_states.extend(zr["states"])
            zone_reports.append({
                "zone": z_tag,
                "pieces": zr["piece_count"],
                "is_even": zr["is_even"],
                "clear": zr["clear_count"],
                "locked": zr["locked_count"],
                "collars": zr["collar_count"],
                "blocked_vol_mm3": zr["blocked_vol_mm3"],
            })

        # 3. Materialize single-material rigid collection cleanly!
        cname = collection_name or f"EM_V92_ZonalEven_{source.name[:20]}"
        old_c = bpy.data.collections.get(cname)
        if old_c is not None:
            utils.delete_collection(old_c)
        coll = bpy.data.collections.new(cname)
        scene.collection.children.link(coll)
        gid = str(uuid.uuid4())[:8]
        coll[amo.GROUP_UUID_PROP] = gid
        coll["easymold_role"] = "auto_mold"
        coll["easymold_source_name"] = source.name
        coll["easymold_strategy_id"] = "V92_ZONAL_EVEN_2N_SINGLE_MATERIAL_RIGID"

        pieces: List[Any] = []
        for idx, (pm, pr, tg) in enumerate(all_states, start=1):
            p = nma.manifold_to_blender_obj(pm, f"EM_Z2n_{tg}_{idx:02d}", coll, is_piece=True)
            p[amo.GROUP_UUID_PROP] = gid
            p["easymold_role"] = "mold_piece"
            p["easymold_obj_role"] = "MOLD_PART"
            p["easymold_tier"] = "v92_zonal_even_rigid"
            p["easymold_zone_tag"] = tg.split("_")[0]
            p["easymold_piece_index"] = idx
            p["easymold_piece_genus"] = int(pr.get("piece_genus", 0))
            bd = pr.get("best_dir") or (0.0, 1.0, 0.0)
            p["easymold_pull_dir"] = (float(bd[0]), float(bd[1]), float(bd[2]))
            p["easymold_is_locked"] = not bool(pr.get("is_clear", False))
            p["easymold_blocked_vol_mm3"] = round(float(pr.get("blocked_vol_mm3", 0.0)), 2)
            em_export.set_down(p, [(0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)])
            pieces.append(p)

        rfme._carve_open_channels(pieces, coll, s_lo, s_hi, m_lo, m_hi, source=w_src, source_name=source.name, props=props)
        rfme._attach_pins_and_bolts(pieces, coll, m_lo, m_hi, split_axis="Y", props=props, source=w_src)
        if getattr(ctx, "view_layer", None) is not None:
            ctx.view_layer.update()

        qa = mqa.run_independent_mold_qa(source, coll, props, work_source=w_src)
        sc = vmo.evaluate_mold_score(coll, props=props, qa_report=qa)
        zt_clear = sum(z["clear"] for z in zone_reports)
        zt_locked = sum(z["locked"] for z in zone_reports)
        zt_collars = sum(z["collars"] for z in zone_reports)
        zt_blk = round(sum(z["blocked_vol_mm3"] for z in zone_reports), 1)
        all_zones_even = all(z["is_even"] for z in zone_reports)
        elapsed_s = round(time.perf_counter() - t0, 2)

        z_str = ", ".join(f"{z['zone']}={z['pieces']}p({z['clear']}✓)" for z in zone_reports)
        return {
            "ok": True,
            "collection_name": coll.name,
            "single_material_rigid": True,
            "piece_count": len(pieces),
            "is_even_total": (len(pieces) % 2 == 0),
            "all_zones_even": all_zones_even,
            "zones": zone_reports,
            "zt_clear_count": zt_clear,
            "zt_locked_count": zt_locked,
            "zt_blocked_vol_mm3": zt_blk,
            "collar_count": zt_collars,
            "qa_locked_count": int(sc.locked_count),
            "qa_blocked_vol_mm3": float(sc.blocked_vol_mm3),
            "open_edges": int(sc.open_edges),
            "pins": int(sc.pin_count),
            "score_total": float(sc.total_score),
            "qa_status": str(qa.overall_status),
            "production_ready": bool(qa.production_ready),
            "elapsed_s": elapsed_s,
            "summary_tr": (
                f"Tek-Malzeme Bölgesel 2n Sert Kalıp ({coll.name}): {len(pieces)} parça [{z_str}] | "
                f"ZT-Temiz={zt_clear}/{len(pieces)} | Halka={zt_collars} | AçıkKenar={sc.open_edges} | "
                f"Pim={sc.pin_count} | Skor={sc.total_score:.0f} ({elapsed_s:.1f}s)."
            ),
        }
    finally:
        if w_cr and w_src is not None:
            rfme._safe_remove_obj(w_src)
        mm.purge_vram_orphans()
        gc.collect()
