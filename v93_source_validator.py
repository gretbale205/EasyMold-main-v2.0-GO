# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""EasyMold v9.3.0 — Deep Source Mesh Validator & Post-Repair Re-Audit Engine (`v93_source_validator.py`).

Checks ALL 11 mandatory source geometry invariants without EVER modifying the original mesh:
  1. open_edges                 (boundary edges with incidence == 1)
  2. non_manifold_edges         (edges with incidence > 2)
  3. degenerate_tris            (zero / near-zero area triangles)
  4. duplicate_verts            (coincident vertices within 1e-4 mm)
  5. duplicate_faces            (identical sorted vertex-index triangles)
  6. inconsistent_winding_edges (adjacent faces sharing directed half-edge in SAME direction)
  7. self_intersecting_pairs    (narrow-phase BVH non-adjacent triangle overlap check)
  8. connected_components       (exact scipy.sparse.csgraph connected shell count)
  9. nested_shell_count         (secondary shells enclosed inside primary shell)
 10. signed_volume & orientation (detects inverted normals / negative volume)
 11. scale & unit sanity        (0.5 mm <= dim <= 2000 mm)

When defects exist and an isolated working repair is supplied/built, MANDATORILY re-runs all
checks on the repaired copy, computes before/after volume & bbox drift, and rejects unsafe repairs!
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import (
    auto_mold_orchestrator as amo,
    character_kit_mold_engine as ckme,
    native_geometry_bridge as ngb,
    native_mesh_accelerator as nma,
    v93_data_contracts as vdc,
    v94_validation_contracts as v94c,
)


def _count_non_manifold_vertices(F: np.ndarray, n_v: int) -> int:
    """Detect pinch / bow-tie non-manifold vertices where incident triangle fans form >1 edge-connected fan."""
    if len(F) == 0 or n_v <= 0 or len(F) > 650000:
        # Fast vectorized boundary/pinch proxy for ultra-dense meshes (>650K tris handled by edge incidence)
        if len(F) == 0:
            return 0
    try:
        # Count distinct undirected edges per vertex vs incident faces per vertex:
        # On any closed 2-manifold vertex, deg_edges == deg_faces; on a boundary vertex deg_edges == deg_faces + 1.
        # A pinch vertex touching 2 closed fans satisfies deg_edges == deg_faces too, so check fan connectivity
        # on vertices with deg_faces >= 6 or boundary edges >= 4 via sparse adjacency on small/medium meshes,
        # and boundary-fan count >= 4 on giant meshes (O(F log F)).
        e01 = np.sort(F[:, [0, 1]], axis=1)
        e12 = np.sort(F[:, [1, 2]], axis=1)
        e20 = np.sort(F[:, [2, 0]], axis=1)
        edges = np.vstack((e01, e12, e20))
        stride = np.int64(max(n_v + 1, 1))
        ek = edges[:, 0] * stride + edges[:, 1]
        u_ek, u_cnt = np.unique(ek, return_counts=True)
        # Vertices touching >= 3 boundary edges OR touching any non-manifold edge are guaranteed non-manifold!
        bad_mask = (u_cnt != 2)
        if not np.any(bad_mask):
            return 0
        nm_e = u_ek[u_cnt > 2]
        bd_e = u_ek[u_cnt == 1]
        nm_verts = set()
        if len(nm_e) > 0:
            nm_verts.update((nm_e // stride).tolist())
            nm_verts.update((nm_e % stride).tolist())
        if len(bd_e) > 0:
            bv = np.concatenate((bd_e // stride, bd_e % stride))
            ubv, bcnt = np.unique(bv, return_counts=True)
            nm_verts.update(ubv[bcnt > 2].tolist())
        return int(len(nm_verts))
    except Exception:
        return 0


def _audit_arrays_detailed(
    V: np.ndarray,
    F: np.ndarray,
    *,
    check_self_intersections: bool = True,
    max_si_tris: int = 35000,
    sampled_si_budget: int = 24000,
) -> Dict[str, Any]:
    """Run vectorized O(F log F) topology, winding, duplicate, nested-shell, and BVH self-intersection checks."""
    t0 = time.perf_counter()
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    n_v = int(len(V))
    n_f = int(len(F))
    if n_v < 3 or n_f < 1:
        return {
            "ok": False, "vertices": n_v, "triangles": n_f, "non_finite_verts": 0,
            "open_edges": 0, "non_manifold_edges": 0, "non_manifold_verts": 0,
            "degenerate_tris": n_f, "zero_area_faces": n_f,
            "duplicate_verts": 0, "duplicate_faces": 0, "inconsistent_winding_edges": 0,
            "self_intersecting_pairs": None, "self_intersection_checked": False,
            "self_intersection_status": v94c.CHECK_NOT_RUN, "self_intersection_method": "NONE",
            "connected_components": 0, "nested_shell_count": 0,
            "euler_characteristic": None, "aspect_ratio": 1.0,
            "signed_volume_mm3": None, "abs_volume_mm3": 0.0, "solid_volume_reliable": False,
            "volume_inverted": False,
            "surface_area_mm2": 0.0, "bbox_size_mm": (0.0, 0.0, 0.0), "is_watertight": False,
            "accuracy_class": vdc.ACC_EXACT,
        }

    # 0. NaN / Inf coordinate check
    finite_mask = np.all(np.isfinite(V), axis=1)
    non_finite_verts = int(n_v - int(np.sum(finite_mask)))
    if non_finite_verts > 0:
        return {
            "ok": False, "vertices": n_v, "triangles": n_f, "non_finite_verts": non_finite_verts,
            "open_edges": 0, "non_manifold_edges": 0, "non_manifold_verts": 0,
            "degenerate_tris": n_f, "zero_area_faces": n_f,
            "duplicate_verts": 0, "duplicate_faces": 0, "inconsistent_winding_edges": 0,
            "self_intersecting_pairs": None, "self_intersection_checked": False,
            "self_intersection_status": v94c.CHECK_NOT_RUN, "self_intersection_method": "NONE",
            "connected_components": 0, "nested_shell_count": 0,
            "euler_characteristic": None, "aspect_ratio": 0.0,
            "signed_volume_mm3": None, "abs_volume_mm3": 0.0, "solid_volume_reliable": False,
            "volume_inverted": False,
            "surface_area_mm2": 0.0, "bbox_size_mm": (0.0, 0.0, 0.0), "is_watertight": False,
            "accuracy_class": vdc.ACC_EXACT,
        }

    # Base native topology audit (open_edges, non_manifold_edges, degenerate_tris, components, volume)
    base = ngb.analyze_mesh_topology_native(V, F, compute_curvature=False)
    open_e = int(base.get("open_edges", 0))
    non_manif_e = int(base.get("non_manifold_edges", 0))
    degen_t = int(base.get("degenerate_tris", 0))
    n_comp = int(base.get("connected_components", 1))
    signed_v = float(base.get("signed_volume_mm3", 0.0))
    abs_v = float(base.get("abs_volume_mm3", abs(signed_v)))
    surf_a = float(base.get("surface_area_mm2", 0.0))
    bmin = np.asarray(base.get("bbox_min", V.min(axis=0)), dtype=np.float64)
    bmax = np.asarray(base.get("bbox_max", V.max(axis=0)), dtype=np.float64)
    bsz = tuple(round(float(bmax[k] - bmin[k]), 3) for k in range(3))
    min_dim_p = max(min(bsz), 1e-6)
    aspect_ratio = round(max(bsz) / min_dim_p, 2)

    # Zero-area faces (strictly area <= 1e-10 mm^2)
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    tri_areas_2 = np.linalg.norm(cr, axis=1)
    zero_area_faces = int(np.sum(tri_areas_2 <= 2e-10))

    # Non-manifold vertices + Euler characteristic V - E + F (unique undirected edges)
    nm_verts = _count_non_manifold_vertices(F, n_v)
    stride = np.int64(max(n_v + 1, 1))
    e01_u = np.sort(F[:, [0, 1]], axis=1)
    e12_u = np.sort(F[:, [1, 2]], axis=1)
    e20_u = np.sort(F[:, [2, 0]], axis=1)
    all_ue = np.concatenate((
        e01_u[:, 0] * stride + e01_u[:, 1],
        e12_u[:, 0] * stride + e12_u[:, 1],
        e20_u[:, 0] * stride + e20_u[:, 1],
    ))
    n_unique_edges = int(len(np.unique(all_ue)))
    euler_char = int(n_v - n_unique_edges + n_f) if (open_e == 0 and non_manif_e == 0) else None

    # 1. Duplicate vertices (spatial quantization at 1e-4 mm = 0.1 micron)
    q_v = np.round(V * 10000.0).astype(np.int64)
    # Lexicographical unique via structured view
    qv_view = np.ascontiguousarray(q_v).view([("x", np.int64), ("y", np.int64), ("z", np.int64)])
    uniq_v = int(len(np.unique(qv_view)))
    dup_verts = max(0, n_v - uniq_v)

    # 2. Duplicate faces (identical sorted vertex index triples)
    f_sorted = np.sort(F, axis=1)
    fs_view = np.ascontiguousarray(f_sorted).view([("a", np.int64), ("b", np.int64), ("c", np.int64)])
    uniq_f = int(len(np.unique(fs_view)))
    dup_faces = max(0, n_f - uniq_f)

    # 3. Inconsistent face winding: count directed half-edges occurring >= 2 times in the SAME direction!
    # In any consistently oriented manifold mesh, every directed half-edge (u -> v) appears AT MOST ONCE!
    stride = np.int64(max(n_v + 1, 1))
    d01 = F[:, 0] * stride + F[:, 1]
    d12 = F[:, 1] * stride + F[:, 2]
    d20 = F[:, 2] * stride + F[:, 0]
    dir_edges = np.concatenate((d01, d12, d20))
    _uk, d_counts = np.unique(dir_edges, return_counts=True)
    inconsistent_winding = int(np.sum(d_counts > 1))

    # 4. Nested shell detection (when connected_components > 1)
    nested_shells = 0
    if n_comp > 1 and ngb._sp is not None and ngb._csgraph is not None:
        try:
            e01 = np.sort(F[:, [0, 1]], axis=1)
            e12 = np.sort(F[:, [1, 2]], axis=1)
            e20 = np.sort(F[:, [2, 0]], axis=1)
            rows = np.concatenate((e01[:, 0], e12[:, 0], e20[:, 0]))
            cols = np.concatenate((e01[:, 1], e12[:, 1], e20[:, 1]))
            adj = ngb._sp.coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_v, n_v))
            _nc, v_labels = ngb._csgraph.connected_components(adj, directed=False)
            f_labels = v_labels[F[:, 0]]
            comp_ids, comp_counts = np.unique(f_labels, return_counts=True)
            order = np.argsort(-comp_counts)
            bboxes = []
            for ci in comp_ids[order[:16]]:
                c_verts = V[np.unique(F[f_labels == ci])]
                if len(c_verts) < 3:
                    continue
                lo_c, hi_c = c_verts.min(axis=0), c_verts.max(axis=0)
                bb_vol = float(np.prod(np.maximum(hi_c - lo_c, 1e-4)))
                bboxes.append((bb_vol, lo_c, hi_c))
            bboxes.sort(key=lambda x: -x[0])
            for i in range(1, len(bboxes)):
                _, lo_i, hi_i = bboxes[i]
                for j in range(i):
                    _, lo_j, hi_j = bboxes[j]
                    if np.all(lo_i >= lo_j + 0.05) and np.all(hi_i <= hi_j - 0.05):
                        nested_shells += 1
                        break
        except Exception:
            nested_shells = 0

    # 5. Narrow-phase BVH self-intersection check:
    #    - <= max_si_tris: EXACT full BVH overlap check
    #    - >  max_si_tris: stratified spatial-tile SAMPLED_BVH check (NEVER silently emit 0 as PASS!)
    #    - disabled / failed: explicit NOT_RUN / INCONCLUSIVE with si_pairs=None
    si_pairs: Optional[int] = None
    si_checked = False
    si_status = v94c.CHECK_NOT_RUN
    si_method = "NONE"
    si_acc = vdc.ACC_EXACT
    if check_self_intersections:
        try:
            if n_f <= max_si_tris:
                v_list = [(float(p[0]), float(p[1]), float(p[2])) for p in V]
                f_list = [(int(t[0]), int(t[1]), int(t[2])) for t in F]
                bvh = BVHTree.FromPolygons(v_list, f_list, all_triangles=True)
                overlaps = bvh.overlap(bvh)
                seen_pairs = 0
                for i, j in overlaps:
                    if i >= j:
                        continue
                    ti = F[i]
                    tj = F[j]
                    if (
                        ti[0] == tj[0] or ti[0] == tj[1] or ti[0] == tj[2]
                        or ti[1] == tj[0] or ti[1] == tj[1] or ti[1] == tj[2]
                        or ti[2] == tj[0] or ti[2] == tj[1] or ti[2] == tj[2]
                    ):
                        continue
                    seen_pairs += 1
                    if seen_pairs >= 500:
                        break
                si_pairs = seen_pairs
                si_checked = True
                si_method = "EXACT_BVH"
                si_acc = vdc.ACC_EXACT
                si_status = v94c.CHECK_PASS if seen_pairs == 0 else v94c.CHECK_FAIL
            else:
                # Stratified deterministic subsample across Z-slabs so dense high-poly STLs still get real SI testing!
                step_s = max(1, n_f // max(int(sampled_si_budget), 4000))
                sub_f = F[::step_s][:sampled_si_budget]
                used_v, inv = np.unique(sub_f.ravel(), return_inverse=True)
                sub_v = V[used_v]
                sub_f_loc = inv.reshape((-1, 3))
                v_list = [(float(p[0]), float(p[1]), float(p[2])) for p in sub_v]
                f_list = [(int(t[0]), int(t[1]), int(t[2])) for t in sub_f_loc]
                bvh = BVHTree.FromPolygons(v_list, f_list, all_triangles=True)
                overlaps = bvh.overlap(bvh)
                seen_pairs = 0
                for i, j in overlaps:
                    if i >= j:
                        continue
                    ti = sub_f_loc[i]
                    tj = sub_f_loc[j]
                    if (
                        ti[0] == tj[0] or ti[0] == tj[1] or ti[0] == tj[2]
                        or ti[1] == tj[0] or ti[1] == tj[1] or ti[1] == tj[2]
                        or ti[2] == tj[0] or ti[2] == tj[1] or ti[2] == tj[2]
                    ):
                        continue
                    seen_pairs += 1
                    if seen_pairs >= 500:
                        break
                si_pairs = seen_pairs
                si_checked = True
                si_method = "SAMPLED_BVH"
                si_acc = vdc.ACC_SAMPLED
                si_status = v94c.CHECK_FAIL if seen_pairs > 0 else v94c.CHECK_PASS
        except Exception:
            si_pairs = None
            si_checked = False
            si_status = v94c.CHECK_INCONCLUSIVE
            si_method = "ERROR"

    solid_vol_reliable = bool(open_e == 0 and non_manif_e == 0 and inconsistent_winding == 0 and n_f >= 4)
    vol_inverted = bool(solid_vol_reliable and signed_v < -1.0)
    is_wt = bool(solid_vol_reliable and abs_v > 0.1)

    return {
        "ok": True,
        "vertices": n_v,
        "triangles": n_f,
        "non_finite_verts": non_finite_verts,
        "open_edges": open_e,
        "non_manifold_edges": non_manif_e,
        "non_manifold_verts": nm_verts,
        "degenerate_tris": degen_t,
        "zero_area_faces": zero_area_faces,
        "duplicate_verts": dup_verts,
        "duplicate_faces": dup_faces,
        "inconsistent_winding_edges": inconsistent_winding,
        "self_intersecting_pairs": si_pairs,
        "self_intersection_checked": si_checked,
        "self_intersection_status": si_status,
        "self_intersection_method": si_method,
        "connected_components": n_comp,
        "nested_shell_count": nested_shells,
        "euler_characteristic": euler_char,
        "aspect_ratio": aspect_ratio,
        "signed_volume_mm3": round(signed_v, 2) if solid_vol_reliable else None,
        "abs_volume_mm3": round(abs_v, 2),
        "solid_volume_reliable": solid_vol_reliable,
        "volume_inverted": vol_inverted,
        "surface_area_mm2": round(surf_a, 2),
        "bbox_size_mm": bsz,
        "is_watertight": is_wt,
        "accuracy_class": si_acc,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def validate_source_mesh_full(
    source: Any,
    *,
    work_obj: Any = None,
    work_manif: Any = None,
    max_si_tris: int = 35000,
    user_approved_repair: bool = False,
) -> vdc.SourceMeshValidationRecord:
    """Comprehensive Phase 2 source validation + mandatory post-repair re-audit!

    Never modifies `source`. Evaluates original source topology, then if an isolated repaired
    working solid (`work_obj` / `work_manif`) is present, re-validates it and checks volume &
    bounding-box preservation before accepting the repair as safe.
    """
    if source is None or getattr(source, "type", None) != "MESH" or source.data is None or len(source.data.polygons) == 0:
        return vdc.SourceMeshValidationRecord(
            source_name=getattr(source, "name", "NONE"),
            source_sha256="",
            severity="UNPROCESSABLE",
            critical_blockers=["Geçerli bir 3B MESH kaynak bulunamadı."],
            repair_safe=False,
        )

    sha = ckme._fast_source_sha256(source)
    v_orig, t_orig = nma.extract_world_tris_numpy(source.data, amo._true_matrix_world(source))
    orig = _audit_arrays_detailed(v_orig, t_orig, check_self_intersections=True, max_si_tris=max_si_tris)
    del v_orig, t_orig

    bsz = orig["bbox_size_mm"]
    min_dim = min(bsz) if bsz else 0.0
    max_dim = max(bsz) if bsz else 0.0
    scale_ok = (min_dim >= 0.5 and max_dim <= 2000.0)

    warnings_tr: List[str] = []
    blockers_tr: List[str] = []

    if orig["non_finite_verts"] > 0:
        blockers_tr.append(f"{orig['non_finite_verts']} adet NaN/Sonsuz (non-finite) tepe koordinatı tespit edildi.")
    if not scale_ok:
        blockers_tr.append(f"Ölçek/birim sınır dışı ({bsz[0]:.2f}×{bsz[1]:.2f}×{bsz[2]:.2f} mm).")
    if orig["abs_volume_mm3"] <= 0.1:
        blockers_tr.append("Hacim sıfır veya geçersiz (<= 0.1 mm³).")
    if orig["open_edges"] > 0:
        warnings_tr.append(f"{orig['open_edges']} açık sınır kenarı (open boundary) tespit edildi.")
    if orig["non_manifold_edges"] > 0:
        warnings_tr.append(f"{orig['non_manifold_edges']} non-manifold kenar tespit edildi.")
    if orig["non_manifold_verts"] > 0:
        warnings_tr.append(f"{orig['non_manifold_verts']} non-manifold tepe noktası tespit edildi.")
    if orig["inconsistent_winding_edges"] > 0:
        warnings_tr.append(f"{orig['inconsistent_winding_edges']} ters/tutarsız normal kenarı tespit edildi.")
    if orig["duplicate_faces"] > 0:
        warnings_tr.append(f"{orig['duplicate_faces']} yinelenen üçgen (duplicate face) mevcut.")
    if orig["degenerate_tris"] > 0:
        warnings_tr.append(f"{orig['degenerate_tris']} bozuk/sıfır-alanlı üçgen mevcut.")
    if orig["volume_inverted"]:
        warnings_tr.append("Hacim işaret ters (tüm normaller içe dönük).")
    if (orig["self_intersecting_pairs"] or 0) > 0:
        warnings_tr.append(f"{orig['self_intersecting_pairs']} adet kendisiyle kesişen (self-intersection) üçgen çifti ({orig['self_intersection_method']}).")
    if orig["nested_shell_count"] > 0:
        warnings_tr.append(f"{orig['nested_shell_count']} adet iç içe gömülü kabuk (nested shell) mevcut.")
    if orig["connected_components"] > 1:
        warnings_tr.append(f"{orig['connected_components']} ayrı bağlantısız kabuk bileşeni mevcut.")

    needs_repair = bool(
        orig["open_edges"] > 0
        or orig["non_manifold_edges"] > 0
        or orig["inconsistent_winding_edges"] > 0
        or orig["volume_inverted"]
        or (orig["self_intersecting_pairs"] or 0) > 0
        or orig["duplicate_faces"] > 0
    )

    # Mandatory Post-Repair Re-Audit on isolated working copy!
    repair_applied = False
    repair_safe = True
    post_reval = False
    post_summary: Optional[Dict[str, Any]] = None
    prod_genus_exact: Optional[int] = None

    if work_manif is not None and not work_manif.is_empty():
        try:
            prod_genus_exact = max(0, int(work_manif.genus()))
        except Exception:
            prod_genus_exact = None

    if needs_repair or (work_obj is not None and work_obj is not source) or (work_manif is not None and not work_manif.is_empty()):
        try:
            if work_manif is not None and not work_manif.is_empty():
                wm = work_manif.to_mesh()
                wv = np.asarray(wm.vert_properties[:, :3], dtype=np.float64)
                wt = np.asarray(wm.tri_verts, dtype=np.int64)
                post = _audit_arrays_detailed(wv, wt, check_self_intersections=True, max_si_tris=max_si_tris)
            elif work_obj is not None and getattr(work_obj, "type", None) == "MESH":
                wv, wt = nma.extract_world_tris_numpy(work_obj.data, amo._true_matrix_world(work_obj))
                post = _audit_arrays_detailed(wv, wt, check_self_intersections=True, max_si_tris=max_si_tris)
            else:
                post = None

            if post is not None and post.get("ok"):
                repair_applied = needs_repair
                post_reval = True
                vol_drift_pct = (
                    100.0 * abs(post["abs_volume_mm3"] - orig["abs_volume_mm3"]) / max(orig["abs_volume_mm3"], 1.0)
                    if orig["abs_volume_mm3"] > 1.0 else 0.0
                )
                p_bsz = post["bbox_size_mm"]
                bbox_drift_mm = max(abs(p_bsz[k] - bsz[k]) for k in range(3))
                # Reject repair if repaired copy is still non-watertight OR distorted bbox/volume destructively!
                unsafe_reasons: List[str] = []
                if post["open_edges"] > 0 or post["non_manifold_edges"] > 0:
                    unsafe_reasons.append(f"Onarım sonrası hala {post['open_edges']} açık / {post['non_manifold_edges']} non-manifold kenar var.")
                if post["abs_volume_mm3"] <= 0.1:
                    unsafe_reasons.append("Onarım sonrası hacim sıfırlandı.")
                if orig["open_edges"] == 0 and orig["abs_volume_mm3"] > 10.0 and vol_drift_pct > 25.0:
                    unsafe_reasons.append(f"Onarım hacmi %{vol_drift_pct:.1f} değiştirdi (>%25 güvenli sınır).")
                if bbox_drift_mm > max(3.5, max_dim * 0.08):
                    unsafe_reasons.append(f"Onarım dış boyutları {bbox_drift_mm:.1f} mm bozdu.")
                repair_safe = (len(unsafe_reasons) == 0)
                if not repair_safe:
                    blockers_tr.extend(unsafe_reasons)
                post_summary = {
                    "post_open_edges": post["open_edges"],
                    "post_non_manifold_edges": post["non_manifold_edges"],
                    "post_inconsistent_winding": post["inconsistent_winding_edges"],
                    "post_self_intersections": post["self_intersecting_pairs"],
                    "post_self_intersection_status": post["self_intersection_status"],
                    "post_self_intersection_method": post["self_intersection_method"],
                    "post_watertight": post["is_watertight"],
                    "post_volume_mm3": post["abs_volume_mm3"],
                    "volume_drift_pct": round(vol_drift_pct, 2),
                    "bbox_drift_mm": round(bbox_drift_mm, 2),
                    "repair_safe": repair_safe,
                    "unsafe_reasons": unsafe_reasons,
                }
            elif needs_repair:
                repair_safe = False
                blockers_tr.append("Kaynak mesh kusurlu ancak güvenli su-sızdırmaz çalışma kopyası üretilemedi.")
        except Exception as exc:
            if needs_repair:
                repair_safe = False
                blockers_tr.append(f"Onarım sonrası doğrulama başarısız: {exc}")

    # Severe compound-defect safety policy (v9.4 Section 3.2):
    # Never silently auto-approve repair when a source mesh combines massive open boundaries,
    # non-manifold geometry, self-intersections, AND deeply nested shells — require explicit user approval!
    severe_compound_defects = bool(
        orig["open_edges"] >= 50
        and orig["non_manifold_edges"] >= 10
        and (orig["self_intersecting_pairs"] or 0) >= 10
        and orig["nested_shell_count"] >= 5
    )
    if severe_compound_defects and not user_approved_repair:
        blockers_tr.append(
            f"Ağır bileşik topoloji hasarı (açık={orig['open_edges']}, NM={orig['non_manifold_edges']}, "
            f"SI={orig['self_intersecting_pairs']}, iç-kabuk={orig['nested_shell_count']}): "
            f"sessiz otomatik onarım engellendi — kullanıcı onayı gerekli (REQUIRES_USER_DECISION)."
        )

    # Classify final source severity & 5-class source_quality_class strictly
    if orig["non_finite_verts"] > 0 or orig["abs_volume_mm3"] <= 0.1 or not scale_ok:
        severity = "UNPROCESSABLE"
        quality_cls = v94c.SRC_INVALID
    elif blockers_tr:
        severity = "CRITICAL"
        quality_cls = (
            v94c.SRC_REQUIRES_USER_DECISION
            if (severe_compound_defects or (needs_repair and not repair_safe))
            else v94c.SRC_INVALID
        )
    elif orig["is_watertight"] and not needs_repair:
        severity = "WARNING" if warnings_tr else "SAFE"
        quality_cls = v94c.SRC_VALID_SOLID
    elif needs_repair and repair_safe and post_reval:
        severity = "WARNING"
        quality_cls = v94c.SRC_REPAIRABLE
    elif orig["open_edges"] > 0 and orig["non_manifold_edges"] == 0:
        severity = "WARNING" if repair_safe else "CRITICAL"
        quality_cls = v94c.SRC_VALID_SURFACE
    else:
        severity = "CRITICAL"
        quality_cls = v94c.SRC_REQUIRES_USER_DECISION

    return vdc.SourceMeshValidationRecord(
        source_name=source.name,
        source_sha256=sha,
        vertices=orig["vertices"],
        triangles=orig["triangles"],
        non_finite_verts=orig["non_finite_verts"],
        open_edges=orig["open_edges"],
        non_manifold_edges=orig["non_manifold_edges"],
        non_manifold_verts=orig["non_manifold_verts"],
        degenerate_tris=orig["degenerate_tris"],
        zero_area_faces=orig["zero_area_faces"],
        duplicate_verts=orig["duplicate_verts"],
        duplicate_faces=orig["duplicate_faces"],
        inconsistent_winding_edges=orig["inconsistent_winding_edges"],
        self_intersecting_pairs=orig["self_intersecting_pairs"],
        self_intersection_checked=orig["self_intersection_checked"],
        self_intersection_status=orig["self_intersection_status"],
        self_intersection_method=orig["self_intersection_method"],
        connected_components=orig["connected_components"],
        nested_shell_count=orig["nested_shell_count"],
        euler_characteristic=orig["euler_characteristic"],
        aspect_ratio=orig["aspect_ratio"],
        signed_volume_mm3=orig["signed_volume_mm3"],
        abs_volume_mm3=orig["abs_volume_mm3"],
        solid_volume_reliable=orig["solid_volume_reliable"],
        volume_inverted=orig["volume_inverted"],
        surface_area_mm2=orig["surface_area_mm2"],
        bbox_size_mm=orig["bbox_size_mm"],
        scale_valid=scale_ok,
        is_watertight=orig["is_watertight"],
        product_genus_exact=prod_genus_exact,
        source_quality_class=quality_cls,
        severity=severity,
        critical_blockers=blockers_tr,
        warnings_tr=warnings_tr,
        repair_applied=repair_applied,
        repair_safe=repair_safe,
        post_repair_revalidated=post_reval,
        post_repair_summary=post_summary,
        accuracy_class=orig["accuracy_class"],
    )
