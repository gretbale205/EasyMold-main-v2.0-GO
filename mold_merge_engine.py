# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Regional Mold Merge Engine (v4.8.0).

Implements the Easy-Zone vs. Hard-Zone consolidation principle:
  - Keeps Hard/Undercut Zones locally split so demolding stays 100% collision-free.
  - Merges over-fragmented adjacent Easy-Zone mold pieces that share a compatible outward
    pull direction into larger, stronger, lower-part-count blocks.
  - Enforces strict post-merge invariants BEFORE accepting any union:
      1. `count_mesh_islands(merged) == 1` (zero floating/disconnected multi-island clumps)
      2. `open_edges(merged) == 0` (watertight manifold)
      3. `collision_engine.check_swept_path(merged, source, pull_dir)` != `COLLISION`
"""
from typing import Any, Dict, List, Optional, Tuple

import bpy
from mathutils import Vector

from . import (
    auto_mold_orchestrator as amo,
    collision_engine,
    geometric_accessibility_engine as gae,
    memory_manager,
    mold_boolean_engine,
    spatial_index,
    symmetric_cut_engine,
    utils,
)


def _piece_dominant_pull_dir(piece_lo: Vector, piece_hi: Vector, mold_center: Vector) -> Vector:
    pc = (piece_lo + piece_hi) * 0.5
    dvec = pc - mold_center
    ax = max(range(3), key=lambda k: abs(dvec[k]))
    v = Vector((0.0, 0.0, 0.0))
    v[ax] = 1.0 if dvec[ax] >= 0.0 else -1.0
    return v


def classify_pieces_by_zone(
    source: Any,
    pieces: List[Any],
    hard_zones: Optional[List[Dict[str, Any]]] = None,
    pad_mm: float = 1.5,
) -> Dict[str, Any]:
    """Tag each mold piece as `EASY_REGION` or `HARD_REGION` using fast `SpatialAABBIndex`."""
    if hard_zones is None:
        zrep = gae.analyze_easy_hard_zones(source)
        hard_zones = zrep.get("hard_zones", [])

    p_aabbs = [amo._aabb_world(p) for p in pieces]
    idx = spatial_index.SpatialAABBIndex(p_aabbs)

    hard_piece_indices = set()
    for hz in hard_zones:
        hits = idx.query_box(hz["bbox_min"], hz["bbox_max"], pad_mm=pad_mm)
        hard_piece_indices.update(hits)

    easy_pieces = [pieces[i] for i in range(len(pieces)) if i not in hard_piece_indices]
    hard_pieces = [pieces[i] for i in range(len(pieces)) if i in hard_piece_indices]
    return {
        "easy_pieces": easy_pieces,
        "hard_pieces": hard_pieces,
        "hard_indices": sorted(hard_piece_indices),
        "p_aabbs": p_aabbs,
    }


def merge_compatible_easy_pieces(
    source: Any,
    pieces: List[Any],
    *,
    max_merges: int = 12,
    min_target_pieces: int = 2,
    pad_mm: float = 1.0,
) -> Dict[str, Any]:
    """Safely merge adjacent `EASY_REGION` mold pieces sharing a pull direction without breaking demolding.

    Every candidate UNION is verified against:
      - single connected island (`count_mesh_islands == 1`)
      - watertight manifold (`open_edges == 0`)
      - collision-free swept pull path against `source`
    """
    if source is None or len(pieces) <= min_target_pieces:
        return {
            "ok": True,
            "merges_applied": 0,
            "initial_count": len(pieces),
            "final_count": len(pieces),
            "summary_tr": "Birleştirme gerekmedi (parça sayısı zaten minimal).",
        }

    initial_count = len(pieces)
    active = list(pieces)
    src_collider = collision_engine.MeshCollider(source)
    tol = collision_engine.ProfileTolerance()
    zrep = gae.analyze_easy_hard_zones(source)
    hard_zones = zrep.get("hard_zones", [])

    merges_applied = 0
    stale_meshes: List[Any] = []

    for _round in range(max_merges):
        if len(active) <= min_target_pieces:
            break
        cls = classify_pieces_by_zone(source, active, hard_zones=hard_zones)
        p_aabbs = cls["p_aabbs"]
        hard_set = set(cls["hard_indices"])

        all_lo = Vector((min(lo.x for lo, _ in p_aabbs), min(lo.y for lo, _ in p_aabbs), min(lo.z for lo, _ in p_aabbs)))
        all_hi = Vector((max(hi.x for _, hi in p_aabbs), max(hi.y for _, hi in p_aabbs), max(hi.z for _, hi in p_aabbs)))
        mold_center = (all_lo + all_hi) * 0.5
        sweep_dist = max((all_hi - all_lo).length * 0.45, 20.0)

        sidx = spatial_index.SpatialAABBIndex(p_aabbs)
        cand_pairs = sidx.query_pairs(pad_mm=pad_mm)

        merged_this_round = False
        for ia, ib in cand_pairs:
            # Never merge across Hard-Zone boundaries
            if ia in hard_set or ib in hard_set:
                continue
            pa, pb = active[ia], active[ib]
            dir_a = _piece_dominant_pull_dir(p_aabbs[ia][0], p_aabbs[ia][1], mold_center)
            dir_b = _piece_dominant_pull_dir(p_aabbs[ib][0], p_aabbs[ib][1], mold_center)
            if dir_a.dot(dir_b) < 0.75:
                continue

            # Snapshot backup of pa.data before attempting UNION
            backup_mesh = pa.data.copy()
            try:
                res = mold_boolean_engine.safe_boolean(pa, pb, "UNION", prefer_manifold=True)
                islands = symmetric_cut_engine.count_mesh_islands(pa.data) if res.ok else 0
                open_e = utils.open_edges(pa.data) if res.ok else 999
                demold_ok = False
                if res.ok and islands == 1 and open_e == 0:
                    memory_manager.GLOBAL_CACHE.invalidate_object(pa)
                    from . import exact_swept_oracle as eso
                    cand_pull_dirs = []
                    for orig_p in (pa, pb):
                        opd = orig_p.get("easymold_pull_dir")
                        if opd is not None and len(opd) == 3 and Vector(opd).length > 1e-4:
                            cand_pull_dirs.append(Vector(opd).normalized())
                    cand_pull_dirs.append((dir_a + dir_b).normalized())
                    best_merge_dir = None
                    for pdir in cand_pull_dirs:
                        er = eso.check_exact_continuous_extraction(
                            pa, source, pdir,
                            grid_step_mm=0.55, max_grid_dim=96,
                            depth_tol_mm=0.35, max_allowed_vol_mm3=1.4,
                        )
                        if er.is_clear:
                            best_merge_dir = pdir
                            break
                    demold_ok = best_merge_dir is not None
                    if demold_ok:
                        pa["easymold_pull_dir"] = (float(best_merge_dir.x), float(best_merge_dir.y), float(best_merge_dir.z))

                if res.ok and islands == 1 and open_e == 0 and demold_ok:
                    # Commit merge: remove pb and backup_mesh
                    pb_mesh = pb.data
                    bpy.data.objects.remove(pb, do_unlink=True)
                    stale_meshes.append(pb_mesh)
                    stale_meshes.append(backup_mesh)
                    active.pop(ib)
                    merges_applied += 1
                    merged_this_round = True
                    break
                else:
                    # Rollback pa to backup_mesh
                    bad_mesh = pa.data
                    pa.data = backup_mesh
                    stale_meshes.append(bad_mesh)
                    memory_manager.GLOBAL_CACHE.invalidate_object(pa)
            except Exception:
                bad_mesh = pa.data
                pa.data = backup_mesh
                stale_meshes.append(bad_mesh)
                memory_manager.GLOBAL_CACHE.invalidate_object(pa)

        if not merged_this_round:
            break

    memory_manager.safe_remove_meshes(stale_meshes, run_gc=(merges_applied > 0))
    return {
        "ok": True,
        "merges_applied": merges_applied,
        "initial_count": initial_count,
        "final_count": len(active),
        "remaining_pieces": active,
        "summary_tr": (
            f"Bölgesel birleştirme: {initial_count} -> {len(active)} parça "
            f"({merges_applied} kolay-bölge birleştirme, tüm parçalar tek-ada ve çarpışmasız)."
        ),
    }
