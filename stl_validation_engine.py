# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""STL Mesh Integrity Verification Engine (Stage 8A).

Pure geometric validation of printable mold pieces using Blender's `bmesh`
in world coordinates (never mutates scene meshes):
- Manifoldness and watertightness (Blender `bmesh` edge semantics)
- Non-manifold edge count & world coordinates
- Inconsistent / flipped face normal pairs (`not edge.is_contiguous`)
- Zero-area faces (< 1e-8 mm^2)
- Degenerate / duplicate vertices (< 0.001 mm via KDTree)
- Signed volume (mm^3, must be positive)
- Optional BVH self-intersection check (default OFF for speed; capped at max_pairs)

IMPORTANT: Manifold/watertight checks follow Blender `bmesh` semantics, which may
differ from individual slicer tolerances. No overhang, support, warp, FEA, or CFD
analysis is performed here.
"""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Tuple

import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"
SKIP = "SKIP"

ZERO_AREA_EPS_MM2 = 1e-8
DEGENERATE_VERT_EPS_MM = 0.001


@dataclass
class MeshIntegrityReport:
    part_name: str
    is_manifold: bool
    watertight: bool
    non_manifold_edges: int
    flipped_normals_count: int
    zero_area_faces: int
    degenerate_vertices: int
    volume_mm3: float
    self_intersection_pairs: int
    status: str  # PASS / WARNING / FAIL
    reasons: List[str] = field(default_factory=list)
    non_manifold_edge_coords: List[Dict[str, Any]] = field(default_factory=list, repr=False)
    label: str = "MESH_INTEGRITY_CHECK (Blender bmesh semantics)"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "part_name": self.part_name,
            "is_manifold": bool(self.is_manifold),
            "watertight": bool(self.watertight),
            "non_manifold_edges": int(self.non_manifold_edges),
            "flipped_normals_count": int(self.flipped_normals_count),
            "zero_area_faces": int(self.zero_area_faces),
            "degenerate_vertices": int(self.degenerate_vertices),
            "volume_mm3": round(float(self.volume_mm3), 4) if math.isfinite(self.volume_mm3) else 0.0,
            "self_intersection_pairs": int(self.self_intersection_pairs),
            "status": self.status,
            "reasons": list(self.reasons),
            "label": self.label,
        }


@dataclass
class STLValidationReport:
    parts: List[MeshIntegrityReport]
    overall_status: str  # PASS / WARNING / FAIL / SKIP
    summary: str
    reasons: List[str] = field(default_factory=list)
    label: str = "MESH_INTEGRITY_CHECK (Blender bmesh semantics)"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_status": self.overall_status,
            "summary": self.summary,
            "reasons": list(self.reasons),
            "label": self.label,
            "part_count": len(self.parts),
            "parts": [p.to_dict() for p in self.parts],
        }


def _cfg_bool(settings: Any, key: str, default: bool) -> bool:
    if settings is None:
        return default
    val = settings.get(key, default) if isinstance(settings, dict) else getattr(settings, key, default)
    return bool(val)


def _cfg_int(settings: Any, key: str, default: int) -> int:
    if settings is None:
        return default
    val = settings.get(key, default) if isinstance(settings, dict) else getattr(settings, key, default)
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _count_degenerate_vertices(bm: bmesh.types.BMesh, eps: float = DEGENERATE_VERT_EPS_MM) -> int:
    """Count unique pairs of vertices closer than `eps` mm using deterministic KDTree."""
    n_v = len(bm.verts)
    if n_v < 2:
        return 0
    kd = KDTree(n_v)
    for idx, v in enumerate(bm.verts):
        kd.insert(v.co, idx)
    kd.balance()

    seen_pairs = set()
    for idx, v in enumerate(bm.verts):
        for _co, other_idx, dist in kd.find_range(v.co, eps):
            if other_idx != idx and dist < eps:
                pair = (idx, other_idx) if idx < other_idx else (other_idx, idx)
                seen_pairs.add(pair)
    return len(seen_pairs)


def _check_self_intersections(bm: bmesh.types.BMesh, max_pairs: int = 50) -> Tuple[int, bool]:
    """Approximate BVH self-intersection check on a triangulated copy of `bm`.

    Excludes triangle pairs that share at least one vertex.
    Returns `(pair_count, limit_exceeded)`.
    """
    bm_tri = bm.copy()
    try:
        bmesh.ops.triangulate(bm_tri, faces=bm_tri.faces[:])
        bm_tri.faces.ensure_lookup_table()
        bm_tri.verts.ensure_lookup_table()
        if len(bm_tri.faces) < 2:
            return 0, False

        bvh = BVHTree.FromBMesh(bm_tri)
        overlaps = bvh.overlap(bvh)
        face_verts = [set(v.index for v in f.verts) for f in bm_tri.faces]

        count = 0
        limit_exceeded = False
        seen = set()
        for i, j in overlaps:
            if i == j:
                continue
            pair = (i, j) if i < j else (j, i)
            if pair in seen:
                continue
            seen.add(pair)
            if face_verts[i].intersection(face_verts[j]):
                continue
            count += 1
            if count > max_pairs:
                limit_exceeded = True
                break
        return min(count, max_pairs), limit_exceeded
    finally:
        bm_tri.free()


def validate_mesh_integrity(part: Any, settings: Any = None) -> MeshIntegrityReport:
    """Validate mesh integrity of a single Blender mesh object in world space."""
    if part is None or getattr(part, "type", None) != "MESH" or getattr(part, "data", None) is None:
        return MeshIntegrityReport(
            part_name=getattr(part, "name", "NONE"),
            is_manifold=False,
            watertight=False,
            non_manifold_edges=0,
            flipped_normals_count=0,
            zero_area_faces=0,
            degenerate_vertices=0,
            volume_mm3=0.0,
            self_intersection_pairs=0,
            status=FAIL,
            reasons=["Geçersiz veya boş mesh nesnesi"],
        )

    mesh = part.data
    if len(mesh.vertices) == 0 or len(mesh.polygons) == 0:
        return MeshIntegrityReport(
            part_name=part.name,
            is_manifold=False,
            watertight=False,
            non_manifold_edges=0,
            flipped_normals_count=0,
            zero_area_faces=0,
            degenerate_vertices=0,
            volume_mm3=0.0,
            self_intersection_pairs=0,
            status=FAIL,
            reasons=[f"{part.name}: boş mesh (0 vertex veya 0 yüz)"],
        )

    check_self_ix = _cfg_bool(settings, "check_self_intersection", False)
    max_pairs = max(_cfg_int(settings, "self_intersection_max_pairs", 50), 1)

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.transform(part.matrix_world)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.normal_update()

        non_manifold_coords: List[Dict[str, Any]] = []
        boundary_count = 0
        flipped_count = 0

        for e in bm.edges:
            if e.is_boundary:
                boundary_count += 1
            if not e.is_manifold:
                mid = (e.verts[0].co + e.verts[1].co) * 0.5
                non_manifold_coords.append({
                    "verts": [e.verts[0].index, e.verts[1].index],
                    "midpoint": [round(float(mid.x), 3), round(float(mid.y), 3), round(float(mid.z), 3)],
                })
            elif len(e.link_faces) == 2 and not e.is_contiguous:
                flipped_count += 1

        nm_count = len(non_manifold_coords)
        is_manifold = (len(bm.edges) > 0 and nm_count == 0)
        watertight = bool(is_manifold and boundary_count == 0)

        zero_area = sum(1 for f in bm.faces if f.calc_area() < ZERO_AREA_EPS_MM2)
        degen_verts = _count_degenerate_vertices(bm, DEGENERATE_VERT_EPS_MM)
        vol = float(bm.calc_volume(signed=True))

        self_ix_pairs = 0
        self_ix_limit_hit = False
        self_ix_error = ""
        if check_self_ix:
            try:
                self_ix_pairs, self_ix_limit_hit = _check_self_intersections(bm, max_pairs=max_pairs)
            except Exception as exc:
                self_ix_pairs = -1
                self_ix_error = str(exc)

        if not math.isfinite(vol):
            return MeshIntegrityReport(
                part_name=part.name,
                is_manifold=is_manifold,
                watertight=watertight,
                non_manifold_edges=nm_count,
                flipped_normals_count=flipped_count,
                zero_area_faces=zero_area,
                degenerate_vertices=degen_verts,
                volume_mm3=0.0,
                self_intersection_pairs=self_ix_pairs,
                status=FAIL,
                reasons=["NUMERIC_ERROR: Hacim sonlu değil"],
                non_manifold_edge_coords=non_manifold_coords[:50],
            )

        reasons: List[str] = []
        status = PASS

        if not watertight or nm_count > 0:
            status = FAIL
            reasons.append(
                f"{part.name}: watertight değil (non_manifold_edges={nm_count}, boundary={boundary_count})"
            )
        if flipped_count > 0:
            status = FAIL
            reasons.append(f"{part.name}: {flipped_count} tutarsız/ters normal kenarı")
        if vol <= 0.0:
            status = FAIL
            reasons.append(f"{part.name}: pozitif olmayan hacim ({vol:.4f} mm^3)")

        if check_self_ix:
            if self_ix_error:
                if status == PASS:
                    status = WARNING
                reasons.append(f"{part.name}: SELF_INTERSECTION_INCONCLUSIVE ({self_ix_error})")
            elif self_ix_limit_hit:
                if status == PASS:
                    status = WARNING
                reasons.append(f"SELF_INTERSECTION_LIMIT: >{max_pairs} kesişen çift sınırı aşıldı")
            elif self_ix_pairs > 0:
                status = FAIL
                reasons.append(f"{part.name}: {self_ix_pairs} öz-kesişim (self-intersection) çifti tespit edildi")

        if zero_area > 0:
            if status == PASS:
                status = WARNING
            reasons.append(f"{part.name}: {zero_area} sıfır alanlı yüz (< 1e-8 mm^2)")

        return MeshIntegrityReport(
            part_name=part.name,
            is_manifold=is_manifold,
            watertight=watertight,
            non_manifold_edges=nm_count,
            flipped_normals_count=flipped_count,
            zero_area_faces=zero_area,
            degenerate_vertices=degen_verts,
            volume_mm3=vol,
            self_intersection_pairs=self_ix_pairs,
            status=status,
            reasons=reasons,
            non_manifold_edge_coords=non_manifold_coords[:50],
        )
    finally:
        bm.free()


def validate_all_parts(parts: List[Any], settings: Any = None) -> STLValidationReport:
    """Validate mesh integrity across all printable mold parts."""
    valid_parts = sorted(
        [p for p in (parts or []) if p is not None and getattr(p, "type", None) == "MESH"],
        key=lambda o: o.name,
    )
    if not valid_parts:
        return STLValidationReport(
            parts=[],
            overall_status=SKIP,
            summary="Kalıp parçası bulunamadı (SKIP).",
            reasons=["Kalıp bulunamadı"],
        )

    reports = [validate_mesh_integrity(p, settings=settings) for p in valid_parts]
    reasons: List[str] = []
    for r in reports:
        reasons.extend(r.reasons)

    if any(r.status == FAIL for r in reports):
        overall = FAIL
    elif any(r.status == WARNING for r in reports):
        overall = WARNING
    else:
        overall = PASS

    summary = (
        f"{len(reports)} parça doğrulandı | PASS={sum(1 for r in reports if r.status == PASS)}, "
        f"WARN={sum(1 for r in reports if r.status == WARNING)}, "
        f"FAIL={sum(1 for r in reports if r.status == FAIL)} | Durum: {overall}"
    )
    return STLValidationReport(
        parts=reports,
        overall_status=overall,
        summary=summary,
        reasons=reasons,
    )
