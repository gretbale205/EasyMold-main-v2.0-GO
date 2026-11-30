# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Arbitrary-Plane Cutting Engine & Post-Cut Mesh Validation (Stage 3).

Supports cutting a mold block or individual mold piece along any list of arbitrary 3D planes
(X/Y/Z, angled, diagonal, or user-defined free planes), followed by strict mesh validation:
- Closed / manifold (0 open edges)
- Positive volume & valid normals
- Degenerate / zero-area face count
- Disconnected island detection (flags floating or non-connected fragments)
- Minimum wall thickness estimate
"""
import math
from dataclasses import dataclass

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import export, utils


@dataclass
class PieceValidation:
    piece_name: str
    is_valid: bool
    open_edges: int
    volume: float
    islands: int
    degenerate_faces: int
    min_dim: float
    warnings: list


def validate_piece_mesh(obj) -> PieceValidation:
    """Validate a single generated or sliced mold piece mesh for 3D printability."""
    mesh = obj.data
    op_edges = utils.open_edges(mesh)
    vol = utils.mesh_volume(mesh)

    bm = bmesh.new()
    bm.from_mesh(mesh)
    islands_list = utils.face_islands(bm)
    degen = sum(1 for f in bm.faces if f.calc_area() < 1e-6)
    bm.free()

    if mesh.vertices:
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        dims = co.max(axis=0) - co.min(axis=0)
        min_dim = float(dims.min())
    else:
        min_dim = 0.0

    warns = []
    if op_edges > 0:
        warns.append(f"Non-manifold: {op_edges} open edge(s)")
    if vol <= 1e-3:
        warns.append("Zero or negative volume")
    if len(islands_list) > 1:
        warns.append(f"{len(islands_list)} disconnected island(s)")
    if min_dim < 0.8:
        warns.append(f"Very thin feature ({min_dim:.2f} mm)")

    is_valid = (op_edges == 0 and vol > 1e-3 and len(islands_list) <= 1)
    return PieceValidation(
        piece_name=obj.name,
        is_valid=is_valid,
        open_edges=op_edges,
        volume=vol,
        islands=len(islands_list),
        degenerate_faces=degen,
        min_dim=min_dim,
        warnings=warns,
    )


def _halfspace_for_plane(name, origin: Vector, normal: Vector, far: float):
    """Closed box covering the +normal halfspace of (origin, normal)."""
    n = normal.normalized()
    rot = Vector((0.0, 0.0, 1.0)).rotation_difference(n).to_matrix().to_4x4()
    mesh = utils.box_mesh(name, Vector((-far, -far, 0.0)), Vector((far, far, far)))
    mesh.transform(Matrix.Translation(origin) @ rot)
    return mesh


def _mesh_world_aabb(obj):
    if not obj.data.vertices:
        return Vector((0.0, 0.0, 0.0)), Vector((0.0, 0.0, 0.0))
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    lo = Vector((min(p.x for p in corners), min(p.y for p in corners), min(p.z for p in corners)))
    hi = Vector((max(p.x for p in corners), max(p.y for p in corners), max(p.z for p in corners)))
    return lo, hi


def _bisect_cut_fallback(obj, origin: Vector, normal: Vector, keep_positive: bool):
    """Deterministic BMesh bisect_plane + cap fill fallback when boolean inverts/explodes an open mesh."""
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
        ret = bmesh.ops.bisect_plane(
            bm,
            geom=geom,
            dist=1e-4,
            plane_co=origin,
            plane_no=normal,
            clear_inner=keep_positive,
            clear_outer=not keep_positive,
        )
        cut_edges = [e for e in ret.get("geom_cut", []) if isinstance(e, bmesh.types.BMEdge)]
        if cut_edges:
            try:
                bmesh.ops.triangle_fill(bm, edges=cut_edges, use_beauty=True)
            except Exception:
                pass
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(obj.data)
    finally:
        bm.free()
    obj.data.update()


def _bool_with_mesh(obj, cutter_mesh, operation, coll, *, orig_aabb=None, plane_spec=None):
    """Apply boolean modifier using MANIFOLD (falling back to EXACT if open),
    with strict AABB & positive-volume sanity check to prevent inverted giant halfspace absorption!
    """
    orig_data_copy = obj.data.copy()
    cutter = bpy.data.objects.new("EasyMold_CutTmp", cutter_mesh)
    coll.objects.link(cutter)
    mod = obj.modifiers.new("EasyMold_Cut", 'BOOLEAN')
    mod.operation = operation
    mod.object = cutter
    mod.solver = 'MANIFOLD' if utils.open_edges(obj.data) == 0 else 'EXACT'
    dg = bpy.context.evaluated_depsgraph_get()
    baked = bpy.data.meshes.new_from_object(obj.evaluated_get(dg))
    obj.modifiers.remove(mod)
    old = obj.data
    obj.data = baked
    if old.users == 0:
        bpy.data.meshes.remove(old)
    bpy.data.objects.remove(cutter, do_unlink=True)
    if cutter_mesh.users == 0:
        bpy.data.meshes.remove(cutter_mesh)

    # Sanity guard: reject inverted boolean that absorbed the giant halfspace box or went negative volume!
    corrupted = False
    if orig_aabb is not None and obj.data.vertices:
        n_lo, n_hi = _mesh_world_aabb(obj)
        o_lo, o_hi = orig_aabb
        pad = 2.0
        if (
            n_lo.x < o_lo.x - pad or n_lo.y < o_lo.y - pad or n_lo.z < o_lo.z - pad
            or n_hi.x > o_hi.x + pad or n_hi.y > o_hi.y + pad or n_hi.z > o_hi.z + pad
        ):
            corrupted = True
        else:
            vol = utils.mesh_volume(obj.data)
            if vol < -1e-2:
                corrupted = True

    if corrupted and plane_spec is not None:
        # Restore pre-cut mesh and apply clean BMesh bisect_plane fallback
        bad_m = obj.data
        obj.data = orig_data_copy
        if bad_m.users == 0:
            bpy.data.meshes.remove(bad_m)
        origin, normal, keep_pos = plane_spec
        _bisect_cut_fallback(obj, origin, normal, keep_positive=keep_pos)
    else:
        if orig_data_copy.users == 0:
            bpy.data.meshes.remove(orig_data_copy)


def _drop_tiny_slivers(obj, keep=0.015):
    """Drop microscopic boolean slivers while preserving real sub-pieces."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    islands = utils.face_islands(bm)
    if len(islands) < 2:
        bm.free()
        return
    biggest = max(v for v, _ in islands)
    small = [f for v, isl in islands if v < biggest * keep for f in isl]
    if small:
        bmesh.ops.delete(bm, geom=small, context='FACES')
        bm.to_mesh(obj.data)
        obj.data.update()
    bm.free()


def cut_block_by_planes(block_obj, planes, coll, prefix="Mold", far=500.0):
    """Cut `block_obj` sequentially by a list of `CutPlaneSpec` (arbitrary 3D planes).

    Returns list of (piece_obj, cut_normals) where every piece is cleaned of slivers
    and tagged with printable down directions.
    """
    orig_lo, orig_hi = _mesh_world_aabb(block_obj)
    block_span = max((orig_hi - orig_lo).length, 10.0)
    safe_far = min(float(far), max(block_span * 1.5 + 20.0, 40.0))
    pieces = [(block_obj, [])]

    for p_idx, spec in enumerate(planes):
        origin = spec.origin
        normal = spec.normal.normalized()
        # v7.0.0: Use symmetric INTERSECT with +normal and -normal halfspaces instead of MANIFOLD DIFFERENCE
        # (fixes Blender 5.3 MANIFOLD DIFFERENCE coplanar-vertex drum-skin cap bug on curved cavities like spheres!).
        half_mesh_pos = _halfspace_for_plane(f"CutHalfPos_{p_idx}", origin, normal, safe_far)
        half_mesh_neg = _halfspace_for_plane(f"CutHalfNeg_{p_idx}", origin, -normal, safe_far)
        next_pieces = []
        for obj, normals in pieces:
            p_aabb = _mesh_world_aabb(obj)
            minus = bpy.data.objects.new(obj.name, obj.data.copy())
            coll.objects.link(minus)
            _bool_with_mesh(obj, half_mesh_pos.copy(), 'INTERSECT', coll, orig_aabb=p_aabb, plane_spec=(origin, normal, True))
            _bool_with_mesh(minus, half_mesh_neg.copy(), 'INTERSECT', coll, orig_aabb=p_aabb, plane_spec=(origin, normal, False))
            for part, side_n in ((obj, -normal), (minus, normal)):
                if not part.data.vertices:
                    m = part.data
                    bpy.data.objects.remove(part, do_unlink=True)
                    if m.users == 0:
                        bpy.data.meshes.remove(m)
                    continue
                _drop_tiny_slivers(part)
                if not part.data.vertices:
                    m = part.data
                    bpy.data.objects.remove(part, do_unlink=True)
                    if m.users == 0:
                        bpy.data.meshes.remove(m)
                    continue
                next_pieces.append((part, normals + [side_n]))
        for hm in (half_mesh_pos, half_mesh_neg):
            if hm.users == 0:
                bpy.data.meshes.remove(hm)
        pieces = next_pieces

    # Name, style, and mark printable
    for idx, (obj, cut_normals) in enumerate(pieces, 1):
        obj.name = f"{prefix}_P{idx}"
        obj.data.materials.clear()
        obj.data.materials.append(utils.get_material('PART_A' if idx % 2 else 'PART_B'))
        obj.data.shade_smooth()
        obj.data.set_sharp_from_angle(angle=math.radians(35))
        backs = [-n for n in cut_normals]
        export.set_down(obj, backs + cut_normals + [Vector((0, 0, -1))])

    return pieces


def isolate_piece(target_obj, result_coll):
    """Toggle isolation of `target_obj` inside `result_coll` (hiding all other mold pieces)."""
    others = [o for o in result_coll.objects if o.type == 'MESH' and o != target_obj]
    all_hidden = all(o.hide_get() for o in others)
    for o in others:
        o.hide_set(not all_hidden)
    target_obj.hide_set(False)
    return not all_hidden
