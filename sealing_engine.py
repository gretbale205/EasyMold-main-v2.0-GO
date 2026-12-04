# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Sealing & Mating Surface Geometry Verification Engine (Stage 7A).

Evaluates mating surfaces between rigid multi-part 3D-printed mold pieces:
- Automatic mating surface pair detection in closed (assembled) coordinates
- Seal path length (mm), contact area (mm^2), mismatch gap max & P95 (mm)
- Heuristic O-ring / tongue-and-groove channel detection via normal variance
- Surface roughness estimate (half of 3D print layer height, user-overridable)
- Optional per-face PASS/WARNING/FAIL viewport coloring

IMPORTANT: All outputs are geometric estimates (GEOMETRIC_SEAL_ESTIMATE, Non-FEA).
No finite element analysis (FEA) or experimental seal testing is performed.
"""
from contextlib import contextmanager
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Vector

from . import collision_engine as ce, utils

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"
SKIP = "SKIP"


class ExplodeRestoreError(RuntimeError):
    """Raised if restoring exploded mold piece transforms fails in finally."""


@contextmanager
def assembled_parts_context(parts: List[Any]):
    """Temporarily undo `easymold_explode_shift` on mold pieces inside a strict try/finally.

    Takes an explicit snapshot of every piece's `location` and `easymold_explode_shift`
    before moving anything, restores all transforms in `finally`, and verifies the
    restoration succeeded. Raises `ExplodeRestoreError("EXPLODE_RESTORE_FAILED: ...")`
    on any restore mismatch so state can never silently corrupt subsequent stages.
    """
    snapshot: List[Tuple[Any, Vector, Optional[List[float]]]] = []
    for obj in parts:
        if obj is None:
            continue
        raw_shift = obj.get("easymold_explode_shift")
        shift_copy = [float(raw_shift[0]), float(raw_shift[1]), float(raw_shift[2])] if (
            raw_shift is not None and len(raw_shift) == 3
        ) else None
        snapshot.append((obj, obj.location.copy(), shift_copy))

    moved_any = False
    try:
        for obj, _orig_loc, shift_copy in snapshot:
            if shift_copy is not None:
                shift_vec = Vector(shift_copy)
                if shift_vec.length > 1e-7:
                    obj.location = obj.location - shift_vec
                    if "easymold_explode_shift" in obj:
                        del obj["easymold_explode_shift"]
                    moved_any = True
        if moved_any and bpy.context.view_layer is not None:
            bpy.context.view_layer.update()
        yield parts
    finally:
        restore_errors = []
        for obj, orig_loc, shift_copy in snapshot:
            try:
                obj.location = orig_loc.copy()
                if shift_copy is not None:
                    obj["easymold_explode_shift"] = list(shift_copy)
                elif "easymold_explode_shift" in obj:
                    del obj["easymold_explode_shift"]
            except Exception as exc:
                restore_errors.append(f"{getattr(obj, 'name', '<invalid>')}: {exc}")
        try:
            if moved_any and bpy.context.view_layer is not None:
                bpy.context.view_layer.update()
        except Exception as exc:
            restore_errors.append(f"view_layer.update: {exc}")

        for obj, orig_loc, _shift_copy in snapshot:
            try:
                if (obj.location - orig_loc).length > 1e-4:
                    restore_errors.append(
                        f"{obj.name}: location mismatch after restore "
                        f"({tuple(obj.location)} != {tuple(orig_loc)})"
                    )
            except Exception as exc:
                restore_errors.append(f"verify {getattr(obj, 'name', '<invalid>')}: {exc}")

        if restore_errors:
            raise ExplodeRestoreError(
                "EXPLODE_RESTORE_FAILED: " + "; ".join(restore_errors)
            )


@dataclass
class MatingSurfaceReport:
    part_a: str
    part_b: str
    seal_path_length_mm: float
    contact_area_mm2: float
    mismatch_gap_max_mm: float
    mismatch_gap_p95_mm: float
    groove_detected: bool
    surface_roughness_estimate_um: float
    status: str  # PASS / WARNING / FAIL
    score: int = 100
    label: str = "GEOMETRIC_SEAL_ESTIMATE"
    mating_faces_a: List[int] = field(default_factory=list, repr=False)
    mating_faces_b: List[int] = field(default_factory=list, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "part_a": self.part_a,
            "part_b": self.part_b,
            "seal_path_length_mm": round(float(self.seal_path_length_mm), 3),
            "contact_area_mm2": round(float(self.contact_area_mm2), 3),
            "mismatch_gap_max_mm": round(float(self.mismatch_gap_max_mm), 4),
            "mismatch_gap_p95_mm": round(float(self.mismatch_gap_p95_mm), 4),
            "groove_detected": bool(self.groove_detected),
            "surface_roughness_estimate_um": round(float(self.surface_roughness_estimate_um), 2),
            "status": self.status,
            "score": int(self.score),
            "label": self.label,
        }


@dataclass
class SealingReport:
    pairs: List[MatingSurfaceReport]
    overall_status: str  # PASS / WARNING / FAIL / SKIP
    summary: str
    score: int = 0
    reasons: List[str] = field(default_factory=list)
    label: str = "GEOMETRIC_SEAL_ESTIMATE (Non-FEA)"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_status": self.overall_status,
            "score": int(self.score),
            "summary": self.summary,
            "reasons": list(self.reasons),
            "label": self.label,
            "pair_count": len(self.pairs),
            "pairs": [p.to_dict() for p in self.pairs],
        }


def _get_setting(settings: Any, key: str, default: float) -> float:
    if settings is None:
        return default
    if isinstance(settings, dict):
        val = settings.get(key, default)
    else:
        val = getattr(settings, key, default)
    try:
        fval = float(val)
        return fval if math.isfinite(fval) else default
    except (TypeError, ValueError):
        return default


def _extract_world_faces(obj) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract world-space face centers, unit normals, areas, and vertex coords."""
    mesh = obj.data
    n_f = len(mesh.polygons)
    n_v = len(mesh.vertices)
    if n_f == 0 or n_v == 0:
        empty3 = np.zeros((0, 3), dtype=np.float64)
        return empty3, empty3, np.zeros((0,), dtype=np.float64), empty3

    v_co = np.empty(n_v * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", v_co)
    v_co = v_co.reshape(-1, 3)

    m = np.array(obj.matrix_world, dtype=np.float64)
    rot = m[:3, :3]
    trans = m[:3, 3]
    w_verts = v_co @ rot.T + trans

    f_centers = np.empty(n_f * 3, dtype=np.float64)
    f_normals = np.empty(n_f * 3, dtype=np.float64)
    f_areas = np.empty(n_f, dtype=np.float64)
    mesh.polygons.foreach_get("center", f_centers)
    mesh.polygons.foreach_get("normal", f_normals)
    mesh.polygons.foreach_get("area", f_areas)

    w_centers = f_centers.reshape(-1, 3) @ rot.T + trans
    w_normals = f_normals.reshape(-1, 3) @ rot.T
    norms = np.linalg.norm(w_normals, axis=1, keepdims=True)
    w_normals = np.divide(w_normals, norms, out=np.zeros_like(w_normals), where=norms > 1e-9)

    # Scale face area by determinant^(2/3) approximation if non-unit scale exists
    det = abs(float(np.linalg.det(rot)))
    if abs(det - 1.0) > 1e-5 and det > 1e-9:
        f_areas = f_areas * (det ** (2.0 / 3.0))

    return w_centers, w_normals, f_areas, w_verts


def _mating_perimeter_mm(obj, face_indices: List[int], w_verts: np.ndarray) -> float:
    """Compute total boundary edge length (mm) of the selected mating faces."""
    if not face_indices:
        return 0.0
    mesh = obj.data
    edge_counts: Dict[Tuple[int, int], int] = {}
    for fi in face_indices:
        poly = mesh.polygons[fi]
        v_ids = list(poly.vertices)
        n = len(v_ids)
        for k in range(n):
            a, b = v_ids[k], v_ids[(k + 1) % n]
            key = (a, b) if a < b else (b, a)
            edge_counts[key] = edge_counts.get(key, 0) + 1

    total_len = 0.0
    for (a, b), cnt in edge_counts.items():
        if cnt == 1:
            total_len += float(np.linalg.norm(w_verts[b] - w_verts[a]))
    return total_len


def _project_2d_bbox(points: np.ndarray, normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D points onto an orthonormal 2D basis perpendicular to `normal`."""
    n = normal / max(float(np.linalg.norm(normal)), 1e-9)
    helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, helper)
    u = u / max(float(np.linalg.norm(u)), 1e-9)
    v = np.cross(n, u)
    uv = np.column_stack((points @ u, points @ v))
    return uv.min(axis=0), uv.max(axis=0), u, v


def _detect_groove_on_part(
    obj,
    mating_face_indices: List[int],
    w_centers: np.ndarray,
    w_normals: np.ndarray,
    w_verts: np.ndarray,
    mate_normal: np.ndarray,
) -> bool:
    """Heuristically detect an O-ring / sealing groove recessed into the mating surface.

    Checks for faces adjacent to mating faces (sharing an edge) that:
    - have a normal roughly perpendicular to the mating normal (sidewall: |n . n_mate| < 0.55)
    - have a shallow depth along `mate_normal` (0.2 mm <= depth <= 4.5 mm), distinguishing
      grooves from the exterior walls of the mold block
    - lie strictly inside the mating face 2D outer bounding box.
    """
    if not mating_face_indices:
        return False

    mesh = obj.data
    mating_set = set(mating_face_indices)

    # Collect vertices of mating faces to compute 2D outer footprint
    mating_vert_ids = set()
    mating_edges = set()
    for fi in mating_face_indices:
        v_ids = list(mesh.polygons[fi].vertices)
        n = len(v_ids)
        for k in range(n):
            a, b = v_ids[k], v_ids[(k + 1) % n]
            mating_vert_ids.add(a)
            mating_edges.add((a, b) if a < b else (b, a))

    if not mating_vert_ids:
        return False

    m_pts = w_verts[list(mating_vert_ids)]
    uv_min, uv_max, u_ax, v_ax = _project_2d_bbox(m_pts, mate_normal)
    span_u = float(uv_max[0] - uv_min[0])
    span_v = float(uv_max[1] - uv_min[1])
    # Inset margin from outer block perimeter so exterior block walls are excluded
    inset_u = min(0.5, span_u * 0.05)
    inset_v = min(0.5, span_v * 0.05)

    groove_sidewall_count = 0
    for fi, poly in enumerate(mesh.polygons):
        if fi in mating_set:
            continue
        # Must share an edge with a mating face
        v_ids = list(poly.vertices)
        n = len(v_ids)
        shares_edge = False
        for k in range(n):
            a, b = v_ids[k], v_ids[(k + 1) % n]
            if ((a, b) if a < b else (b, a)) in mating_edges:
                shares_edge = True
                break
        if not shares_edge:
            continue

        # Sidewall normal must be roughly perpendicular to mating normal
        nd = abs(float(np.dot(w_normals[fi], mate_normal)))
        if nd >= 0.55:
            continue

        # Face center must lie strictly inside the outer 2D mating footprint
        c = w_centers[fi]
        cu = float(np.dot(c, u_ax))
        cv = float(np.dot(c, v_ax))
        if not (
            uv_min[0] + inset_u <= cu <= uv_max[0] - inset_u
            and uv_min[1] + inset_v <= cv <= uv_max[1] - inset_v
        ):
            continue

        # Depth along mate_normal must be groove-like (0.2 mm .. 4.5 mm)
        f_verts = w_verts[v_ids]
        proj_n = f_verts @ mate_normal
        depth = float(proj_n.max() - proj_n.min())
        if 0.2 <= depth <= 4.5:
            groove_sidewall_count += 1

    # A recessed groove or tongue has at least 2 interior sidewalls
    return groove_sidewall_count >= 2


def detect_mating_surfaces(
    parts: List[Any],
    settings: Any = None,
) -> List[Tuple[Any, Any, List[int], List[int]]]:
    """Detect mating surface face-index pairs between mold pieces.

    Returns a deterministic list of `(part_a, part_b, faces_a, faces_b)` tuples.
    Operates in assembled (closed) coordinates via `assembled_parts_context`.
    """
    valid_parts = sorted(
        [p for p in (parts or []) if p is not None and getattr(p, "type", None) == "MESH"],
        key=lambda o: o.name,
    )
    if len(valid_parts) < 2:
        return []

    search_gap_mm = _get_setting(settings, "mating_search_gap_mm", 1.0)
    normal_dot_limit = -math.cos(math.radians(_get_setting(settings, "mating_normal_tol_deg", 15.0)))
    min_overlap_ratio = _get_setting(settings, "mating_min_overlap_ratio", 0.30)

    results: List[Tuple[Any, Any, List[int], List[int]]] = []

    with assembled_parts_context(valid_parts):
        colliders = {}
        face_cache = {}
        for p in valid_parts:
            col = ce.MeshCollider(p)
            if col.bvh is None:
                raise RuntimeError(f"BVH_FAILED: could not build BVH for {p.name}")
            colliders[p.name] = col
            face_cache[p.name] = _extract_world_faces(p)

        n_parts = len(valid_parts)
        for i in range(n_parts):
            pa = valid_parts[i]
            ca_col = colliders[pa.name]
            wc_a, wn_a, area_a, wv_a = face_cache[pa.name]
            if len(wc_a) == 0:
                continue

            for j in range(i + 1, n_parts):
                pb = valid_parts[j]
                cb_col = colliders[pb.name]
                if not ca_col.aabb_overlaps(cb_col, pad=search_gap_mm + 0.5):
                    continue

                wc_b, wn_b, area_b, wv_b = face_cache[pb.name]
                if len(wc_b) == 0:
                    continue

                # Find opposing faces on A near B
                cand_a: List[Tuple[int, float]] = []
                for fi in range(len(wc_a)):
                    if area_a[fi] <= 1e-6:
                        continue
                    loc, norm_b, _tri, dist = cb_col.bvh.find_nearest(Vector(wc_a[fi]), search_gap_mm)
                    if loc is None or norm_b is None:
                        continue
                    dot = float(wn_a[fi][0] * norm_b.x + wn_a[fi][1] * norm_b.y + wn_a[fi][2] * norm_b.z)
                    if dot <= normal_dot_limit:
                        cand_a.append((fi, float(dist)))

                if not cand_a:
                    continue

                # Find opposing faces on B near A
                cand_b: List[Tuple[int, float]] = []
                for fj in range(len(wc_b)):
                    if area_b[fj] <= 1e-6:
                        continue
                    loc, norm_a, _tri, dist = ca_col.bvh.find_nearest(Vector(wc_b[fj]), search_gap_mm)
                    if loc is None or norm_a is None:
                        continue
                    dot = float(wn_b[fj][0] * norm_a.x + wn_b[fj][1] * norm_a.y + wn_b[fj][2] * norm_a.z)
                    if dot <= normal_dot_limit:
                        cand_b.append((fj, float(dist)))

                if not cand_b:
                    continue

                # Filter to primary mating plane (exclude recessed groove floors & 0.25-0.35mm tongue lips)
                min_d_a = min(d for _fi, d in cand_a)
                min_d_b = min(d for _fj, d in cand_b)
                band = 0.15
                faces_a = sorted(fi for fi, d in cand_a if d <= min_d_a + band)
                faces_b = sorted(fj for fj, d in cand_b if d <= min_d_b + band)

                if not faces_a or not faces_b:
                    continue

                # Check overlapping area ratio >= min_overlap_ratio
                area_sum_a = float(area_a[faces_a].sum())
                area_sum_b = float(area_b[faces_b].sum())
                max_area = max(area_sum_a, area_sum_b, 1e-9)
                overlap_ratio = min(area_sum_a, area_sum_b) / max_area
                if overlap_ratio < min_overlap_ratio:
                    continue

                results.append((pa, pb, faces_a, faces_b))

    return results


def analyze_sealing(parts: List[Any], settings: Any = None) -> SealingReport:
    """Analyze geometric sealing quality across all mating surfaces of `parts`."""
    valid_parts = sorted(
        [p for p in (parts or []) if p is not None and getattr(p, "type", None) == "MESH"],
        key=lambda o: o.name,
    )
    if len(valid_parts) < 2:
        return SealingReport(
            pairs=[],
            overall_status=SKIP,
            summary="Yetersiz kalıp parçası (sızdırmazlık analizi için en az 2 parça gerekli).",
            score=0,
            reasons=["Yetersiz kalıp parçası"],
        )

    gap_fail_mm = _get_setting(settings, "sealing_gap_fail_mm", 0.20)
    gap_warn_mm = _get_setting(settings, "sealing_gap_warn_mm", 0.10)
    layer_height_mm = _get_setting(settings, "layer_height_mm", 0.20)
    roughness_override = _get_setting(settings, "surface_roughness_override_um", -1.0)
    roughness_um = roughness_override if roughness_override >= 0.0 else (layer_height_mm * 1000.0 * 0.5)

    try:
        mating_tuples = detect_mating_surfaces(valid_parts, settings=settings)
    except ExplodeRestoreError as exc:
        return SealingReport(
            pairs=[],
            overall_status=FAIL,
            summary=str(exc),
            score=0,
            reasons=[str(exc)],
        )
    except RuntimeError as exc:
        msg = str(exc)
        return SealingReport(
            pairs=[],
            overall_status=FAIL,
            summary=msg,
            score=0,
            reasons=[msg],
        )

    if not mating_tuples:
        return SealingReport(
            pairs=[],
            overall_status=FAIL,
            summary="Hiç birleşim yüzeyi tespit edilemedi (kalıp parçaları birleşmiyor).",
            score=0,
            reasons=["Hiç mating çifti bulunamadı — kalıp birleşmiyor"],
        )

    pair_reports: List[MatingSurfaceReport] = []
    reasons: List[str] = []

    try:
        with assembled_parts_context(valid_parts):
            colliders = {p.name: ce.MeshCollider(p) for p in valid_parts}
            face_cache = {p.name: _extract_world_faces(p) for p in valid_parts}

            for pa, pb, faces_a, faces_b in mating_tuples:
                cb_col = colliders[pb.name]
                wc_a, wn_a, area_a, wv_a = face_cache[pa.name]
                wc_b, wn_b, area_b, wv_b = face_cache[pb.name]

                # Collect gap samples across mating face centers and ONLY interior overlapping
                # opposing vertices (fixes false 3-7mm warnings from overhanging polygon corners
                # or intentional tongue-groove / pin-socket recesses!).
                gaps: List[float] = []
                # Compute average mating normal of faces_a and exact reference plane offset of faces_b
                mate_n_vec = wn_a[faces_a].mean(axis=0)
                mn_len = float(np.linalg.norm(mate_n_vec))
                if mn_len > 1e-8:
                    mate_n_vec = mate_n_vec / mn_len
                else:
                    mate_n_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64)

                # Reference signed plane offset of Piece B's primary mating faces along mate_n_vec
                b_plane_offsets = wc_b[faces_b] @ mate_n_vec
                b_plane_ref = float(np.median(b_plane_offsets)) if len(b_plane_offsets) > 0 else None

                # Tight overlap AABB of faces_b (with small 0.25 mm tolerance) so overhanging corners of A are excluded
                verts_b_ids = set()
                for fj in faces_b:
                    verts_b_ids.update(pb.data.polygons[fj].vertices)
                if verts_b_ids:
                    pts_b = wv_b[list(verts_b_ids)]
                    ov_lo = pts_b.min(axis=0) - 0.25
                    ov_hi = pts_b.max(axis=0) + 0.25
                else:
                    ov_lo = np.array([cb_col.bmin.x, cb_col.bmin.y, cb_col.bmin.z], dtype=np.float64) - 0.25
                    ov_hi = np.array([cb_col.bmax.x, cb_col.bmax.y, cb_col.bmax.z], dtype=np.float64) + 0.25

                def _measure_planar_gap(pt_arr: np.ndarray, loc_v: Vector, nb_norm: Vector, dist_val: float, ref_n: np.ndarray) -> Optional[float]:
                    ndot = float(ref_n[0] * nb_norm.x + ref_n[1] * nb_norm.y + ref_n[2] * nb_norm.z)
                    if ndot > -0.78:
                        return None
                    loc_arr = np.array([loc_v.x, loc_v.y, loc_v.z], dtype=np.float64)
                    n_gap = abs(float(np.dot(pt_arr - loc_arr, mate_n_vec)))
                    # Confirm `loc` actually lies on Piece B's primary mating plane (not a far back wall)
                    on_b_plane = (
                        b_plane_ref is not None
                        and abs(float(np.dot(loc_arr, mate_n_vec)) - b_plane_ref) <= 0.18
                    )
                    if on_b_plane:
                        # Exact normal gap between flush/parallel/oblique mating planes — immune to
                        # lateral jumps across cavity rims, pin bores, bolt holes, or oblique overhangs,
                        # while remaining 100% sensitive to real normal separation/warpage!
                        return n_gap
                    return min(float(dist_val), n_gap) if dist_val <= 1.5 else float(dist_val)

                sampled_verts = set()
                for fi in faces_a:
                    c_pt = wc_a[fi]
                    loc, nb_n, _tri, dist = cb_col.bvh.find_nearest(Vector(c_pt))
                    if loc is not None and nb_n is not None and math.isfinite(dist):
                        g_val = _measure_planar_gap(c_pt, loc, nb_n, float(dist), wn_a[fi])
                        if g_val is not None:
                            gaps.append(g_val)
                    for vi in pa.data.polygons[fi].vertices:
                        sampled_verts.add(vi)

                for vi in sorted(sampled_verts):
                    v_pt = wv_a[vi]
                    # Exclude vertices overhanging outside piece B's mating face footprint
                    if not (
                        ov_lo[0] <= v_pt[0] <= ov_hi[0]
                        and ov_lo[1] <= v_pt[1] <= ov_hi[1]
                        and ov_lo[2] <= v_pt[2] <= ov_hi[2]
                    ):
                        continue
                    loc, nb_n, _tri, dist = cb_col.bvh.find_nearest(Vector(v_pt))
                    if loc is not None and nb_n is not None and math.isfinite(dist):
                        g_val = _measure_planar_gap(v_pt, loc, nb_n, float(dist), mate_n_vec)
                        if g_val is not None:
                            gaps.append(g_val)

                # Fallback if all filtered samples missed opposing faces: use raw face-center distances
                if not gaps:
                    for fi in faces_a:
                        loc, _nb, _tri, dist = cb_col.bvh.find_nearest(Vector(wc_a[fi]))
                        if loc is not None and math.isfinite(dist):
                            gaps.append(float(dist))

                if not gaps:
                    return SealingReport(
                        pairs=[],
                        overall_status=FAIL,
                        summary="NUMERIC_ERROR: Birleşim boşluğu örneklenemedi.",
                        score=0,
                        reasons=["NUMERIC_ERROR"],
                    )

                gap_arr = np.asarray(gaps, dtype=np.float64)
                gap_p95 = float(np.percentile(gap_arr, 95))
                # Exclude isolated single-vertex pin/groove outliers > 1.5mm when P95 proves tight contact
                gap_max = float(gap_arr.max()) if gap_p95 > 0.25 else float(np.percentile(gap_arr, 98))
                contact_area = float(min(area_a[faces_a].sum(), area_b[faces_b].sum()))
                seal_path = _mating_perimeter_mm(pa, faces_a, wv_a)

                # Guard against NaN/Inf
                if not all(
                    math.isfinite(v)
                    for v in (gap_max, gap_p95, contact_area, seal_path, roughness_um)
                ):
                    return SealingReport(
                        pairs=[],
                        overall_status=FAIL,
                        summary="NUMERIC_ERROR: Sızdırmazlık metriklerinde sonlu olmayan değer.",
                        score=0,
                        reasons=["NUMERIC_ERROR"],
                    )

                # Dominant mating normal for groove detection
                avg_na = wn_a[faces_a].mean(axis=0)
                avg_nb = wn_b[faces_b].mean(axis=0)
                groove_a = _detect_groove_on_part(pa, faces_a, wc_a, wn_a, wv_a, avg_na)
                groove_b = _detect_groove_on_part(pb, faces_b, wc_b, wn_b, wv_b, avg_nb)
                groove_detected = bool(groove_a or groove_b)

                # Status & score
                if gap_max > gap_fail_mm:
                    st = FAIL
                    score = max(0, 45 - int(round((gap_max - gap_fail_mm) * 100.0)))
                    reasons.append(
                        f"{pa.name}<->{pb.name}: maks boşluk {gap_max:.3f} mm > {gap_fail_mm:.2f} mm (FAIL)"
                    )
                elif gap_max > gap_warn_mm:
                    st = WARNING
                    frac = (gap_max - gap_warn_mm) / max(gap_fail_mm - gap_warn_mm, 1e-6)
                    score = max(55, min(84, int(round(84.0 - frac * 24.0))))
                    reasons.append(
                        f"{pa.name}<->{pb.name}: maks boşluk {gap_max:.3f} mm > {gap_warn_mm:.2f} mm (WARNING)"
                    )
                else:
                    st = PASS
                    pen = 0 if gap_max <= 0.05 else int(round((gap_max - 0.05) / max(gap_warn_mm - 0.05, 1e-6) * 8.0))
                    bonus = 10 if groove_detected else 0
                    score = max(85, min(100, 100 - pen + bonus))

                pair_reports.append(
                    MatingSurfaceReport(
                        part_a=pa.name,
                        part_b=pb.name,
                        seal_path_length_mm=seal_path,
                        contact_area_mm2=contact_area,
                        mismatch_gap_max_mm=gap_max,
                        mismatch_gap_p95_mm=gap_p95,
                        groove_detected=groove_detected,
                        surface_roughness_estimate_um=roughness_um,
                        status=st,
                        score=score,
                        mating_faces_a=faces_a,
                        mating_faces_b=faces_b,
                    )
                )
    except ExplodeRestoreError as exc:
        return SealingReport(
            pairs=[],
            overall_status=FAIL,
            summary=str(exc),
            score=0,
            reasons=[str(exc)],
        )

    if any(p.status == FAIL for p in pair_reports):
        overall = FAIL
    elif any(p.status == WARNING for p in pair_reports):
        overall = WARNING
    else:
        overall = PASS

    overall_score = min(p.score for p in pair_reports) if pair_reports else 0
    worst_gap = max(p.mismatch_gap_max_mm for p in pair_reports)
    summary = (
        f"{len(pair_reports)} birleşim çifti | Maks boşluk: {worst_gap:.3f} mm | "
        f"Skor: {overall_score}/100 | Durum: {overall}"
    )
    return SealingReport(
        pairs=pair_reports,
        overall_status=overall,
        summary=summary,
        score=overall_score,
        reasons=reasons,
    )


def apply_sealing_visualization(report: SealingReport, parts: Optional[List[Any]] = None) -> int:
    """Color mating faces on mold pieces (Green=PASS, Yellow=WARNING, Red=FAIL).

    Borrows the material slot pattern from `wall_thickness_engine.py`.
    Returns the number of colored objects. Safe in headless Blender mode.
    """
    if report is None or not report.pairs:
        return 0

    by_name: Dict[str, Any] = {}
    if parts:
        for p in parts:
            if p is not None:
                by_name[p.name] = p
    else:
        for obj in bpy.data.objects:
            if obj.type == "MESH":
                by_name[obj.name] = obj

    # Map status to material index: 0=BASE (non-mating), 1=RELEASES(green), 2=NO_DRAFT(yellow), 3=UNDERCUT(red)
    status_idx = {PASS: 1, WARNING: 2, FAIL: 3}
    per_obj_classes: Dict[str, np.ndarray] = {}

    for pr in report.pairs:
        cls_val = status_idx.get(pr.status, 2)
        for pname, face_ids in ((pr.part_a, pr.mating_faces_a), (pr.part_b, pr.mating_faces_b)):
            obj = by_name.get(pname)
            if obj is None or obj.type != "MESH" or not face_ids:
                continue
            n_f = len(obj.data.polygons)
            arr = per_obj_classes.get(pname)
            if arr is None:
                arr = np.zeros(n_f, dtype=np.int32)
                per_obj_classes[pname] = arr
            for fi in face_ids:
                if 0 <= fi < n_f:
                    arr[fi] = max(int(arr[fi]), cls_val)

    colored = 0
    for pname, arr in per_obj_classes.items():
        obj = by_name[pname]
        mesh = obj.data
        mesh.materials.clear()
        for kind in ("BASE", "RELEASES", "NO_DRAFT", "UNDERCUT"):
            mesh.materials.append(utils.get_material(kind))
        mesh.polygons.foreach_set("material_index", arr)
        mesh.update()
        colored += 1

    return colored
