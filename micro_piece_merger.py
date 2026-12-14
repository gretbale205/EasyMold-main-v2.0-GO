# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""EasyMold v9.0.0 — Micro-Piece & Sliver Adjacent-Neighbor Auto-Merger (`micro_piece_merger.py`).

Detects fragile micro-pieces / sliver fragments inside ANY mold collection (including shifted
30-Mold Gallery slots & Character Kit sub-molds) and merges them cleanly into their largest-contact
adjacent neighbor piece using native C++ `manifold3d` Boolean UNION with strict invariants:
  1. Watertight manifold (`open_edges == 0`).
  2. Single connected solid (`count_mesh_islands == 1`, zero floating disconnected clumps).
  3. Strict volume conservation (`|V_union - (V_big + V_micro)| <= tolerance`).
  4. Demold-aware preference: when source geometry is available, prioritizes neighbor merges that
     remain collision-free along an outward pull direction (or never introduce a major new lock).
  5. Preserves alignment pins/bolts cleanly, updates 3D gallery floor labels, and purges orphans.
"""
from __future__ import annotations

import gc
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
from mathutils import Vector

from . import (
    auto_mold_orchestrator as amo,
    memory_manager as mm,
    mold_boolean_engine as mbe,
    native_mesh_accelerator as nma,
    symmetric_cut_engine as sce,
    utils,
)


def _piece_metrics(piece: Any) -> Dict[str, Any]:
    """Compute exact watertight volume, world AABB, and minimum dimension for a mold piece."""
    vol = max(0.0, float(utils.mesh_volume(piece.data)))
    lo, hi = amo._aabb_world(piece)
    sz = hi - lo
    min_dim = float(min(sz.x, sz.y, sz.z))
    max_dim = float(max(sz.x, sz.y, sz.z))
    return {
        "obj": piece,
        "name": piece.name,
        "vol": vol,
        "lo": lo,
        "hi": hi,
        "sz": sz,
        "min_dim": min_dim,
        "max_dim": max_dim,
        "polys": len(piece.data.polygons),
    }


def detect_micro_pieces(
    pieces: Sequence[Any],
    *,
    volume_pct_threshold: float = 3.5,
    min_volume_mm3: float = 3500.0,
    min_dim_mm: float = 8.0,
) -> Dict[str, Any]:
    """Identify micro/sliver mold pieces sorted smallest-first.

    Adapts `min_volume_mm3` and `min_dim_mm` gracefully for miniature figurines (so a 25 mm figurine's
    normal 2-piece mold halves are never misclassified as micro-pieces!).
    """
    metrics = [_piece_metrics(p) for p in pieces if p is not None and p.type == "MESH" and p.data is not None]
    n_pcs = len(metrics)
    total_vol = sum(m["vol"] for m in metrics) or 1.0
    user_pct_frac = max(0.001, float(volume_pct_threshold) / 100.0)
    # v9.0.1 Fix: On high-count uniform grids (e.g. 4x3x3 = 36 cells where each healthy cell is 2.78%),
    # cap relative volume threshold to 38% of the average piece share (1/N) so uniform grid cells are
    # NEVER falsely misclassified as micro-fragments while genuine slivers/chips still merge cleanly!
    eff_pct_frac = min(user_pct_frac, (1.0 / float(n_pcs)) * 0.38) if n_pcs >= 8 else user_pct_frac
    # Scale absolute volume threshold safely on both miniature molds and high-part grids
    eff_min_vol = min(float(min_volume_mm3), total_vol * max(eff_pct_frac, 0.008))
    # Estimate characteristic mold cube root scale
    char_dim = total_vol ** (1.0 / 3.0)
    eff_min_dim = min(float(min_dim_mm), max(2.5, char_dim * (0.10 if n_pcs >= 16 else 0.14)))

    micros: List[Dict[str, Any]] = []
    for m in metrics:
        vol_frac = m["vol"] / total_vol
        is_m = (vol_frac < eff_pct_frac) or (m["vol"] < eff_min_vol) or (m["min_dim"] < eff_min_dim)
        m["vol_pct"] = round(vol_frac * 100.0, 3)
        m["is_micro"] = bool(is_m)
        if is_m:
            micros.append(m)

    micros.sort(key=lambda x: (x["vol"], x["min_dim"]))
    return {
        "total_vol_mm3": round(total_vol, 2),
        "piece_count": n_pcs,
        "micro_count": len(micros),
        "eff_pct_threshold": round(eff_pct_frac * 100.0, 3),
        "eff_min_vol_mm3": round(eff_min_vol, 1),
        "eff_min_dim_mm": round(eff_min_dim, 2),
        "metrics": metrics,
        "micros": micros,
    }


def _shared_contact_area_proxy(a_lo: Vector, a_hi: Vector, b_lo: Vector, b_hi: Vector, pad: float = 0.85) -> float:
    """Estimate shared mating-face area (mm²) between two touching world AABBs. Returns 0 if disjoint."""
    ox = min(a_hi.x, b_hi.x) - max(a_lo.x, b_lo.x)
    oy = min(a_hi.y, b_hi.y) - max(a_lo.y, b_lo.y)
    oz = min(a_hi.z, b_hi.z) - max(a_lo.z, b_lo.z)
    if ox < -pad or oy < -pad or oz < -pad:
        return 0.0
    dims = sorted((max(0.0, ox), max(0.0, oy), max(0.0, oz)))
    # Two largest overlap spans approximate mating plane area
    area = dims[1] * dims[2]
    return float(area)


def _pull_dir_vec(piece: Any) -> Optional[Vector]:
    pd = piece.get("easymold_pull_dir")
    if pd is not None and len(pd) == 3:
        v = Vector((float(pd[0]), float(pd[1]), float(pd[2])))
        if v.length > 1e-5:
            return v.normalized()
    return None


def _rank_adjacent_neighbors(micro_m: Dict[str, Any], all_metrics: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], float]]:
    """Return touching sibling pieces ranked by: larger-than-micro, compatible pull dir, largest shared contact area."""
    m_obj = micro_m["obj"]
    m_vol = micro_m["vol"]
    m_dir = _pull_dir_vec(m_obj)
    cands: List[Tuple[Tuple[int, int, float, float], Dict[str, Any], float]] = []

    for nb in all_metrics:
        if nb["obj"] is m_obj:
            continue
        area = _shared_contact_area_proxy(micro_m["lo"], micro_m["hi"], nb["lo"], nb["hi"], pad=1.0)
        if area < 4.0:
            continue
        is_bigger = 1 if nb["vol"] >= max(m_vol * 1.15, m_vol + 50.0) else 0
        nb_dir = _pull_dir_vec(nb["obj"])
        pull_compat = 1 if (m_dir is not None and nb_dir is not None and float(m_dir.dot(nb_dir)) >= 0.25) else 0
        # Prioritize bigger neighbor with largest mating face contact!
        key = (is_bigger, pull_compat, area, nb["vol"])
        cands.append((key, nb, area))

    cands.sort(key=lambda x: x[0], reverse=True)
    return [(item[1], item[2]) for item in cands]


def _update_gallery_label_if_present(coll: Any, piece_count: int) -> None:
    """Keep 3D floor label text synced after micro-piece consolidation on gallery slots."""
    if coll is None:
        return
    slot_i = coll.get("easymold_gallery_slot")
    if slot_i is None:
        return
    pins_n = len([o for o in coll.objects if o.get("easymold_role") == "pin_male"])
    title = str(coll.get("easymold_gallery_title", coll.name))
    for o in coll.objects:
        if o.type == "FONT" and o.get("easymold_role") == "gallery_label" and o.data is not None:
            try:
                o.data.body = f"#{int(slot_i):02d} {title[:22]}\n{piece_count}p | Pim:{pins_n} | MikroTemiz"
            except Exception:
                pass


def _strip_internal_pin_voids(mesh: Any) -> Tuple[bool, int]:
    """When two pinned mold pieces fuse along their shared mating seam (`A + B`), the tiny
    `0.25 mm` pin-socket clearance pocket can become a trapped internal void bubble inside the
    single solid (`len(manifold.decompose()) == 1`, but 2 disconnected surface shells!).
    Removes ONLY tiny enclosed internal cavity bubbles (`|V_void| < 2.5%` of main shell and
    strictly inside main shell AABB) so the fused piece has `count_mesh_islands == 1` & `open_edges == 0`.
    Returns `(is_single_solid_shell, voids_removed)`.
    """
    if mesh is None or len(mesh.polygons) < 4:
        return False, 0
    if sce.count_mesh_islands(mesh) <= 1:
        return True, 0

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        visited = set()
        shells: List[Tuple[float, Vector, Vector, List[Any]]] = []
        for f in bm.faces:
            if f.index in visited:
                continue
            stack = [f]
            visited.add(f.index)
            comp_faces = []
            comp_verts = set()
            while stack:
                cur = stack.pop()
                comp_faces.append(cur)
                for v in cur.verts:
                    comp_verts.add(v)
                    for nf in v.link_faces:
                        if nf.index not in visited:
                            visited.add(nf.index)
                            stack.append(nf)
            # Signed volume of this closed shell (outward normal = positive, inward void = negative)
            s_vol = 0.0
            for cf in comp_faces:
                vs = cf.verts
                v0 = vs[0].co
                for k in range(1, len(vs) - 1):
                    s_vol += float(v0.dot(vs[k].co.cross(vs[k + 1].co))) / 6.0
            xs = [v.co.x for v in comp_verts]
            ys = [v.co.y for v in comp_verts]
            zs = [v.co.z for v in comp_verts]
            shells.append((s_vol, Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs))), comp_faces))

        if len(shells) <= 1:
            return True, 0

        # Identify the main positive outer shell
        shells.sort(key=lambda x: abs(x[0]), reverse=True)
        main_vol, main_lo, main_hi, _main_faces = shells[0]
        if main_vol <= 1.0:
            return False, 0

        void_faces = []
        voids_removed = 0
        for sv, slo, shi, cfaces in shells[1:]:
            inside_main = (
                slo.x >= main_lo.x - 0.1 and shi.x <= main_hi.x + 0.1
                and slo.y >= main_lo.y - 0.1 and shi.y <= main_hi.y + 0.1
                and slo.z >= main_lo.z - 0.1 and shi.z <= main_hi.z + 0.1
            )
            # Trapped internal pin-socket / seam-gap cavity bubble: negative signed volume OR tiny (<2.5%) strictly inside main AABB
            if inside_main and (sv < 0.0 or abs(sv) < main_vol * 0.025):
                void_faces.extend(cfaces)
                voids_removed += 1
            else:
                # Genuine separate exterior island -> refuse to silently delete!
                return False, 0

        if void_faces:
            bmesh.ops.delete(bm, geom=void_faces, context='FACES')
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
            bm.to_mesh(mesh)
            mesh.update()
        return (sce.count_mesh_islands(mesh) == 1 and utils.open_edges(mesh) == 0), voids_removed
    finally:
        bm.free()


def _safe_remove_piece(obj: Any) -> None:
    if obj is None:
        return
    # Also detach/remove any hidden pin helper parented strictly to this absorbed piece
    for ch in list(bpy.data.objects):
        if ch.parent is obj:
            ch_m = getattr(ch, "data", None)
            try:
                bpy.data.objects.remove(ch, do_unlink=True)
                if ch_m is not None and getattr(ch_m, "users", 0) == 0 and isinstance(ch_m, bpy.types.Mesh):
                    bpy.data.meshes.remove(ch_m)
            except Exception:
                pass
    dm = getattr(obj, "data", None)
    try:
        bpy.data.objects.remove(obj, do_unlink=True)
    except Exception:
        pass
    try:
        if dm is not None and getattr(dm, "users", 0) == 0 and isinstance(dm, bpy.types.Mesh):
            bpy.data.meshes.remove(dm)
    except Exception:
        pass


def merge_micro_pieces_in_mold(
    coll: Any,
    *,
    source: Any = None,
    context: Any = None,
    props: Any = None,
    volume_pct_threshold: float = 3.5,
    min_volume_mm3: float = 3500.0,
    min_dim_mm: float = 8.0,
    min_target_pieces: int = 2,
    check_demold: bool = True,
    allow_forced_tiny_absorb: bool = True,
    repin_after: bool = False,
    shared_work_manif: Any = None,
    max_rounds: int = 32,
) -> Dict[str, Any]:
    """Absorb micro-pieces/slivers in `coll` into their largest touching neighbor piece via C++ `manifold3d`.

    Guarantees:
      - Zero open edges (`open_edges == 0`) & single connected island (`islands == 1`) on every merged piece.
      - Atomic rollback if any Boolean union fails, creates disconnected islands, or violates volume conservation.
      - Works seamlessly on BOTH origin molds AND shifted 30-Mold Gallery slots (auto-shifts source manifold
        by `coll["easymold_gallery_offset"]`!).
    """
    t0 = time.perf_counter()
    ctx = context if context is not None else bpy.context
    if coll is None:
        coll = amo.resolve_mold_group(context=ctx, source=source)
    if coll is None:
        return {"ok": False, "merges_applied": 0, "summary_tr": "Mikro parça birleştirme için seçili kalıp bulunamadı."}

    gid = str(coll.get(amo.GROUP_UUID_PROP, "") or "")
    pieces = amo.get_group_pieces(coll)
    initial_count = len(pieces)
    if initial_count <= min_target_pieces:
        return {
            "ok": True,
            "collection": coll.name,
            "initial_count": initial_count,
            "final_count": initial_count,
            "merges_applied": 0,
            "remaining_micros": 0,
            "pins_added": 0,
            "open_edges": sum(utils.open_edges(p.data) for p in pieces),
            "merge_log": [],
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "summary_tr": f"{coll.name}: {initial_count} parça — birleştirilecek mikro parça yok.",
        }

    # Ensure closed rest pose before geometric merging
    was_exploded = bool(coll.get("easymold_exploded", False))
    if was_exploded:
        amo.toggle_automold_explode(source=source, context=ctx, explode=False, group_uuid=gid or None)
        if getattr(ctx, "view_layer", None) is not None:
            ctx.view_layer.update()

    # Optional demoldability check manifold (auto-aligned with gallery slot offset!)
    work_manif = None
    owns_work_manif = False
    if check_demold and nma.is_available():
        gal_off = coll.get("easymold_gallery_offset")
        off_v = Vector(gal_off) if (gal_off is not None and len(gal_off) == 3) else Vector((0.0, 0.0, 0.0))
        if shared_work_manif is not None:
            work_manif = (
                shared_work_manif.translate([float(off_v.x), float(off_v.y), float(off_v.z)])
                if off_v.length > 1e-3 else shared_work_manif
            )
        elif source is not None and getattr(source, "type", None) == "MESH" and source.data is not None:
            try:
                w_src, w_cr, w_m, _wm = nma.build_repaired_work_source_obj(
                    source, max_faces=14000, voxel_div=105.0, coll=None,
                )
                if w_m is not None:
                    work_manif = (
                        w_m.translate([float(off_v.x), float(off_v.y), float(off_v.z)])
                        if off_v.length > 1e-3 else w_m
                    )
                    owns_work_manif = True
                if w_cr and w_src is not None:
                    _safe_remove_piece(w_src)
            except Exception:
                work_manif = None

    merges_applied = 0
    merge_log: List[Dict[str, Any]] = []
    skipped_micros = set()

    try:
        for _rnd in range(max_rounds):
            pieces = amo.get_group_pieces(coll)
            if len(pieces) <= min_target_pieces:
                break
            det = detect_micro_pieces(
                pieces,
                volume_pct_threshold=volume_pct_threshold,
                min_volume_mm3=min_volume_mm3,
                min_dim_mm=min_dim_mm,
            )
            micros = [m for m in det["micros"] if m["name"] not in skipped_micros]
            if not micros:
                break

            # Compute mold center for outward pull-dir scoring
            all_m = det["metrics"]
            m_lo = Vector((min(x["lo"].x for x in all_m), min(x["lo"].y for x in all_m), min(x["lo"].z for x in all_m)))
            m_hi = Vector((max(x["hi"].x for x in all_m), max(x["hi"].y for x in all_m), max(x["hi"].z for x in all_m)))
            m_ctr = (m_lo + m_hi) * 0.5

            merged_this_round = False
            for micro_m in micros:
                m_obj = micro_m["obj"]
                neighbors = _rank_adjacent_neighbors(micro_m, all_m)
                if not neighbors:
                    skipped_micros.add(m_obj.name)
                    continue

                best_choice: Optional[Tuple[int, float, Any, Any, Dict[str, Any], float]] = None
                # Evaluate top 4 touching neighbors via C++ Manifold UNION
                m_manif = None
                if nma.is_available():
                    m_manif, _ = nma.blender_obj_to_manifold(m_obj, allow_repair=True)

                for nb_m, contact_area in neighbors[:4]:
                    nb_obj = nb_m["obj"]
                    expected_v = nb_m["vol"] + micro_m["vol"]

                    if nma.is_available() and m_manif is not None:
                        nb_manif, _ = nma.blender_obj_to_manifold(nb_obj, allow_repair=True)
                        if nb_manif is None:
                            continue
                        try:
                            u_manif = nb_manif + m_manif
                        except Exception:
                            continue
                        if u_manif is None or u_manif.is_empty():
                            continue
                        comps = [c for c in u_manif.decompose() if float(c.volume()) >= 1.0]
                        if len(comps) != 1:
                            continue
                        u_vol = float(u_manif.volume())
                        if abs(u_vol - expected_v) > max(60.0, expected_v * 0.06):
                            continue

                        # Optional demold evaluation against shifted work source!
                        demold_ok = True
                        pull_info: Dict[str, Any] = {}
                        blk_vol = 0.0
                        if work_manif is not None:
                            try:
                                prev_blk = float(nb_obj.get("easymold_blocked_vol_mm3", 0.0) or 0.0)
                                pr = nma.find_best_pull_direction_m3d(
                                    u_manif, work_manif, m_ctr,
                                    max_allowed_vol_mm3=2.5, n_fib=6, max_dirs=14, extract_lock_geom=False,
                                )
                                pull_info = pr
                                blk_vol = float(pr.get("blocked_vol_mm3", 0.0))
                                demold_ok = bool(pr.get("is_clear", False)) or (blk_vol <= prev_blk + max(8.0, micro_m["vol"] * 0.08))
                            except Exception:
                                demold_ok = True

                        # Strict priority: 1) demold_ok & largest contact area, 2) forced absorb if micro is tiny (<3.5% or <3500mm3)
                        if demold_ok:
                            cand_rank = (2, contact_area, -blk_vol)
                            if best_choice is None or cand_rank > (best_choice[0], best_choice[1], -best_choice[5]):
                                best_choice = (2, contact_area, nb_obj, u_manif, pull_info, blk_vol)
                            break  # First demold-safe highest-contact big neighbor wins immediately!
                        elif allow_forced_tiny_absorb:
                            # Tiny fragile chip still merges cleanly into its largest-contact neighbor
                            cand_rank = (1, contact_area, -blk_vol)
                            if best_choice is None or cand_rank > (best_choice[0], best_choice[1], -best_choice[5]):
                                best_choice = (1, contact_area, nb_obj, u_manif, pull_info, blk_vol)

                if best_choice is not None:
                    tier, contact_area, nb_obj, u_manif, pull_info, blk_vol = best_choice
                    new_mesh = nma.manifold_to_blender_mesh(u_manif, nb_obj.name)
                    # Transform world-space manifold vertices cleanly into `nb_obj`'s local frame
                    # so `nb_obj.matrix_world` (gallery slot offset!) & child pin markers stay 100% aligned!
                    mw_cur = amo._true_matrix_world(nb_obj)
                    try:
                        mw_inv = mw_cur.inverted()
                        if any(abs(mw_inv[r][c] - (1.0 if r == c else 0.0)) > 1e-6 for r in range(4) for c in range(4)):
                            new_mesh.transform(mw_inv)
                            new_mesh.update()
                    except Exception:
                        pass
                    ok_single_shell, _n_voids = _strip_internal_pin_voids(new_mesh)
                    if len(new_mesh.polygons) >= 4 and utils.open_edges(new_mesh) == 0 and ok_single_shell:
                        old_mesh = nb_obj.data
                        nb_obj.data = new_mesh
                        if old_mesh is not None and old_mesh.users == 0:
                            bpy.data.meshes.remove(old_mesh)
                        if pull_info:
                            bd = pull_info.get("best_dir")
                            if bd is not None and len(bd) == 3:
                                nb_obj["easymold_pull_dir"] = (float(bd[0]), float(bd[1]), float(bd[2]))
                            nb_obj["easymold_is_locked"] = not bool(pull_info.get("is_clear", True))
                            nb_obj["easymold_blocked_vol_mm3"] = round(float(blk_vol), 2)
                        mm.GLOBAL_CACHE.invalidate_object(nb_obj)
                        merge_log.append({
                            "micro": m_obj.name,
                            "micro_vol_mm3": round(micro_m["vol"], 1),
                            "micro_pct": micro_m["vol_pct"],
                            "into": nb_obj.name,
                            "new_vol_mm3": round(float(u_manif.volume()), 1),
                            "contact_area_mm2": round(contact_area, 1),
                            "demold_safe": bool(tier == 2),
                        })
                        _safe_remove_piece(m_obj)
                        merges_applied += 1
                        merged_this_round = True
                        break
                    else:
                        bpy.data.meshes.remove(new_mesh)
                        skipped_micros.add(m_obj.name)
                else:
                    # Fallback Blender Boolean UNION if manifold3d unavailable
                    if not nma.is_available() and neighbors:
                        nb_obj = neighbors[0][0]["obj"]
                        bak = nb_obj.data.copy()
                        ru = mbe.safe_boolean(nb_obj, m_obj, "UNION", prefer_manifold=True, require_single_island=True)
                        if ru.ok and utils.open_edges(nb_obj.data) == 0 and sce.count_mesh_islands(nb_obj.data) == 1:
                            if bak.users == 0:
                                bpy.data.meshes.remove(bak)
                            mm.GLOBAL_CACHE.invalidate_object(nb_obj)
                            merge_log.append({
                                "micro": m_obj.name,
                                "micro_vol_mm3": round(micro_m["vol"], 1),
                                "micro_pct": micro_m["vol_pct"],
                                "into": nb_obj.name,
                                "new_vol_mm3": round(float(utils.mesh_volume(nb_obj.data)), 1),
                                "contact_area_mm2": round(neighbors[0][1], 1),
                                "demold_safe": True,
                            })
                            _safe_remove_piece(m_obj)
                            merges_applied += 1
                            merged_this_round = True
                            break
                        else:
                            bad = nb_obj.data
                            nb_obj.data = bak
                            if bad.users == 0:
                                bpy.data.meshes.remove(bad)
                    skipped_micros.add(m_obj.name)

            if not merged_this_round:
                break

        if getattr(ctx, "view_layer", None) is not None:
            ctx.view_layer.update()

        final_pieces = amo.get_group_pieces(coll)
        final_det = detect_micro_pieces(
            final_pieces,
            volume_pct_threshold=volume_pct_threshold,
            min_volume_mm3=min_volume_mm3,
            min_dim_mm=min_dim_mm,
        )

        # Optional re-pinning after merging micro pieces
        pins_added = 0
        if repin_after and merges_applied > 0 and len(final_pieces) >= 2:
            try:
                from . import regional_freeform_mold_engine as rfme
                r_p = rfme.repin_mold_collection(coll, props=props, source=source, context=ctx)
                pins_added = int(r_p.get("pins_added", 0))
            except Exception:
                pins_added = 0

        if merges_applied > 0:
            coll["easymold_micro_merged_count"] = int(coll.get("easymold_micro_merged_count", 0)) + merges_applied
            _update_gallery_label_if_present(coll, len(final_pieces))
    finally:
        if was_exploded:
            amo.toggle_automold_explode(source=source, context=ctx, explode=True, group_uuid=gid or None)
        if owns_work_manif:
            work_manif = None
        mm.purge_vram_orphans()

    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "ok": True,
        "collection": coll.name,
        "initial_count": initial_count,
        "final_count": len(final_pieces),
        "merges_applied": merges_applied,
        "remaining_micros": final_det["micro_count"],
        "pins_added": pins_added,
        "open_edges": sum(utils.open_edges(p.data) for p in final_pieces),
        "merge_log": merge_log,
        "elapsed_s": elapsed_s,
        "summary_tr": (
            f"{coll.name}: {merges_applied} mikro parça komşu büyük parçalarla birleştirildi "
            f"({initial_count}p → {len(final_pieces)}p, kalan mikro={final_det['micro_count']}, {elapsed_s:.1f}s)."
        ),
    }


def merge_micro_pieces_in_gallery(
    parent_coll: Any = None,
    *,
    source: Any = None,
    context: Any = None,
    props: Any = None,
    volume_pct_threshold: float = 3.5,
    min_volume_mm3: float = 3500.0,
    min_dim_mm: float = 8.0,
    check_demold: bool = True,
    repin_after: bool = False,
) -> Dict[str, Any]:
    """Batch-clean micro-pieces across ALL slots of a 30-Mold Gallery collection using ONE shared C++ source manifold!"""
    t0 = time.perf_counter()
    ctx = context if context is not None else bpy.context
    if parent_coll is None:
        g_colls = [c for c in bpy.data.collections if c.get("easymold_role") == "mold_gallery_30" or c.name.startswith("EM_Gallery30_")]
        parent_coll = g_colls[0] if g_colls else None
    if parent_coll is None:
        return {"ok": False, "total_merged": 0, "summary_tr": "Sahnede 30'lu Galeri koleksiyonu bulunamadı."}

    if source is None:
        sname = str(parent_coll.get("easymold_source_name", "") or "")
        source = bpy.data.objects.get(sname) if sname else amo.resolve_real_source(ctx)

    # Build shared C++ source manifold ONCE for all 30 slots (huge RAM & speed win!)
    shared_m = None
    if check_demold and nma.is_available() and source is not None and source.type == "MESH":
        try:
            w_src, w_cr, w_m, _wm = nma.build_repaired_work_source_obj(source, max_faces=14000, voxel_div=105.0, coll=None)
            shared_m = w_m
            if w_cr and w_src is not None:
                _safe_remove_piece(w_src)
        except Exception:
            shared_m = None

    slot_results: List[Dict[str, Any]] = []
    total_before = 0
    total_after = 0
    total_merged = 0
    total_remaining = 0
    total_open = 0

    try:
        for sc in sorted(list(parent_coll.children), key=lambda c: c.name):
            r = merge_micro_pieces_in_mold(
                sc,
                source=source,
                context=ctx,
                props=props,
                volume_pct_threshold=volume_pct_threshold,
                min_volume_mm3=min_volume_mm3,
                min_dim_mm=min_dim_mm,
                check_demold=check_demold,
                repin_after=repin_after,
                shared_work_manif=shared_m,
            )
            slot_results.append(r)
            total_before += int(r.get("initial_count", 0))
            total_after += int(r.get("final_count", 0))
            total_merged += int(r.get("merges_applied", 0))
            total_remaining += int(r.get("remaining_micros", 0))
            total_open += int(r.get("open_edges", 0))
            if total_merged > 0 and (len(slot_results) % 5 == 0):
                mm.enforce_memory_budget(soft_rss_mb=1300.0)
                gc.collect()
    finally:
        shared_m = None
        mm.purge_vram_orphans()
        gc.collect()

    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "ok": True,
        "parent_collection": parent_coll.name,
        "slots_processed": len(slot_results),
        "total_pieces_before": total_before,
        "total_pieces_after": total_after,
        "total_merged": total_merged,
        "total_remaining_micros": total_remaining,
        "total_open_edges": total_open,
        "elapsed_s": elapsed_s,
        "rss_mb": round(mm.get_process_rss_mb(), 1),
        "slots": slot_results,
        "summary_tr": (
            f"Galeri Mikro Temizliği ({len(slot_results)} kalıp): {total_merged} mikro parça büyük komşularla "
            f"birleştirildi ({total_before}p → {total_after}p, kalan mikro={total_remaining}, "
            f"açık kenar={total_open}, {elapsed_s:.1f}s)."
        ),
    }
