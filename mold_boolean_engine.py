# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Hybrid Blender 5.3 MANIFOLD -> EXACT Boolean Engine & Conical Registration Keys (Stage 13A).

Leverages Blender 5.x's fast `MANIFOLD` boolean solver for clean watertight meshes
(5x-20x faster on high-poly 50k+ face STLs) with automatic fallback to `EXACT`
whenever either operand is non-manifold or `MANIFOLD` produces an empty/invalid result.
Also provides conical male/female registration pin-and-socket pairs with printer-aware
clearance tolerance.
"""
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import bmesh
import bpy
from mathutils import Matrix, Vector

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"


@dataclass
class BooleanResult:
    ok: bool
    solver_used: str  # "MANIFOLD" | "EXACT" | "NONE"
    fallback_triggered: bool = False
    faces_after: int = 0
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "solver_used": self.solver_used,
            "fallback_triggered": bool(self.fallback_triggered),
            "faces_after": int(self.faces_after),
            "reason": self.reason,
        }


def is_mesh_manifold(obj: Any) -> bool:
    """Return True iff the Blender mesh object is closed and manifold."""
    if obj is None or getattr(obj, "type", None) != "MESH" or getattr(obj, "data", None) is None:
        return False
    mesh = obj.data
    if len(mesh.vertices) < 4 or len(mesh.polygons) < 4:
        return False
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.edges.ensure_lookup_table()
        return len(bm.edges) > 0 and all(e.is_manifold for e in bm.edges)
    finally:
        bm.free()


def _available_boolean_solvers() -> Tuple[str, ...]:
    """Query Blender runtime for supported BooleanModifier.solver enum identifiers."""
    try:
        prop = bpy.types.BooleanModifier.bl_rna.properties["solver"]
        return tuple(item.identifier for item in prop.enum_items)
    except Exception:
        return ("EXACT", "FLOAT")


def _apply_boolean_with_solver(
    target_obj: Any,
    cutter_obj: Any,
    operation: str,
    solver: str,
    *,
    min_vol_ratio: float = 0.0,
    preserve_manifold: bool = False,
) -> Tuple[bool, int]:
    """Apply a boolean modifier on `target_obj` using `solver` via evaluated depsgraph (no UI context needed).
    v3.1.0: Enforces volume-conservation guard so collapsed/inverted Booleans never destroy mold pieces!
    """
    from . import utils
    pre_vol = max(0.0, float(utils.mesh_volume(target_obj.data)))
    pre_open = utils.open_edges(target_obj.data)
    eff_min_ratio = float(min_vol_ratio)
    if operation == 'UNION' and pre_vol > 1.0:
        eff_min_ratio = max(eff_min_ratio, 0.92)

    mod = target_obj.modifiers.new(name=f"EM_Bool_{solver}", type='BOOLEAN')
    mod.operation = operation
    mod.object = cutter_obj
    try:
        mod.solver = solver
    except Exception:
        target_obj.modifiers.remove(mod)
        return False, 0

    try:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        eval_obj = target_obj.evaluated_get(depsgraph)
        new_mesh = bpy.data.meshes.new_from_object(eval_obj)
        n_faces = len(new_mesh.polygons)
        target_obj.modifiers.remove(mod)
        if n_faces == 0:
            bpy.data.meshes.remove(new_mesh)
            return False, 0
        if preserve_manifold and pre_open == 0 and utils.open_edges(new_mesh) > 0:
            bpy.data.meshes.remove(new_mesh)
            return False, 0
        if eff_min_ratio > 0.0 and pre_vol > 1.0:
            new_vol = max(0.0, float(utils.mesh_volume(new_mesh)))
            if new_vol < pre_vol * eff_min_ratio:
                bpy.data.meshes.remove(new_mesh)
                return False, 0
        old_mesh = target_obj.data
        target_obj.data = new_mesh
        new_mesh.name = old_mesh.name
        if old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh)
        return True, n_faces
    except Exception:
        if mod.name in target_obj.modifiers:
            target_obj.modifiers.remove(mod)
        return False, 0


def safe_boolean(
    target_obj: Any,
    cutter_obj: Any,
    operation: str = 'DIFFERENCE',
    *,
    prefer_manifold: bool = True,
    require_single_island: bool = False,
) -> BooleanResult:
    """Run hybrid C++ `manifold3d -> Blender MANIFOLD -> EXACT` boolean on `target_obj` with `cutter_obj`.

    Never mutates `cutter_obj`. Preserves `target_obj` mesh on failure.
    When `prefer_manifold=True` and native C++ `manifold3d` is available, calls C++ directly
    (skipping slow Python BMesh `is_mesh_manifold` scans — C++ validates manifoldness & single-island
    natively in milliseconds!).
    """
    if target_obj is None or cutter_obj is None:
        return BooleanResult(ok=False, solver_used="NONE", reason="Null target or cutter object")

    if prefer_manifold:
        # v8.0.3: Direct in-process C++ manifold3d first (skips Python BMesh is_mesh_manifold!)
        try:
            from . import native_mesh_accelerator as _nma
            if _nma.is_available():
                ok_cpp, msg_cpp = _nma.boolean_blender_obj_m3d(
                    target_obj, cutter_obj, operation, require_single_island=bool(require_single_island)
                )
                if ok_cpp and target_obj.data is not None and len(target_obj.data.polygons) >= 4:
                    return BooleanResult(
                        ok=True,
                        solver_used="MANIFOLD",
                        fallback_triggered=False,
                        faces_after=len(target_obj.data.polygons),
                        reason="cpp_manifold3d",
                    )
                # If C++ proved multi-island split under require_single_island=True, reject fast!
                if require_single_island and str(msg_cpp).startswith("m3d_multi_island"):
                    return BooleanResult(
                        ok=False,
                        solver_used="MANIFOLD",
                        fallback_triggered=False,
                        reason=str(msg_cpp),
                    )
        except Exception:
            pass

    solvers = _available_boolean_solvers()
    both_manifold = prefer_manifold and ("MANIFOLD" in solvers) and is_mesh_manifold(target_obj) and is_mesh_manifold(cutter_obj)

    if both_manifold:
        ok, n_f = _apply_boolean_with_solver(target_obj, cutter_obj, operation, "MANIFOLD")
        if ok:
            return BooleanResult(ok=True, solver_used="MANIFOLD", fallback_triggered=False, faces_after=n_f)

    # Fallback to EXACT solver
    fallback_solver = "EXACT" if "EXACT" in solvers else solvers[0]
    ok, n_f = _apply_boolean_with_solver(target_obj, cutter_obj, operation, fallback_solver)
    if ok:
        return BooleanResult(
            ok=True,
            solver_used=fallback_solver,
            fallback_triggered=both_manifold,
            faces_after=n_f,
        )

    return BooleanResult(
        ok=False,
        solver_used="NONE",
        fallback_triggered=both_manifold,
        reason=f"Boolean {operation} failed for both MANIFOLD and {fallback_solver}",
    )


def create_registration_pair(
    base_name: str,
    location: Vector,
    axis_dir: Vector,
    *,
    shape: str = "CONICAL",
    base_radius_mm: float = 3.0,
    tip_radius_mm: float = 1.8,
    height_mm: float = 4.0,
    clearance_mm: float = 0.25,
    coll: Any = None,
    segments: int = 20,
) -> Tuple[Any, Any]:
    """Create a male/female registration pin-and-socket pair in 4 selectable shapes:
    `CONICAL` (Konik/Honik), `CYLINDER` (Silindir), `SPHERE` (Küre), or `SQUARE` (Kare).
    """
    d = axis_dir.normalized() if axis_dir.length > 1e-6 else Vector((0.0, 0.0, 1.0))
    rot_m = Vector((0.0, 0.0, 1.0)).rotation_difference(d).to_matrix().to_4x4()
    target_coll = coll if coll is not None else bpy.context.scene.collection
    sh = str(shape or "CONICAL").upper()

    def _make_pin_mesh(obj_name: str, r1: float, r2: float, h: float, is_cutter: bool) -> Any:
        mesh = bpy.data.meshes.new(obj_name)
        bm = bmesh.new()
        embed = 0.35  # Embed pin root / socket mouth 0.35 mm across seam to eliminate coplanar boolean skin!
        try:
            rr1 = max(float(r1), 0.3)
            rr2 = max(float(r2), 0.2)
            hh = max(float(h), 0.5)
            hh_ext = hh + embed
            if sh == "CYLINDER":
                bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments, radius1=rr1, radius2=rr1, depth=hh_ext)
            elif sh == "SPHERE":
                bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=12, radius=rr1)
            elif sh == "SQUARE":
                # 4-sided slightly tapered square key (prevents rotation!)
                bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=4, radius1=rr1 * 1.15, radius2=rr2 * 1.15, depth=hh_ext)
            else:  # CONICAL (default)
                bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments, radius1=rr1, radius2=rr2, depth=hh_ext)
            bm.normal_update()
            bm.to_mesh(mesh)
        finally:
            bm.free()
        mesh.update()
        obj = bpy.data.objects.new(obj_name, mesh)
        offset_dist = 0.0 if sh == "SPHERE" else ((hh - embed) * 0.5)
        obj.matrix_world = Matrix.Translation(location + d * offset_dist) @ rot_m
        obj["easymold_pin_shape"] = sh
        if is_cutter:
            obj.display_type = 'WIRE'
            obj.hide_render = True
            obj["easymold_hardware_cutter"] = True
        else:
            obj["easymold_registration_pin"] = True
        target_coll.objects.link(obj)
        return obj

    male = _make_pin_mesh(
        f"EM_Pin_{base_name}_Male",
        base_radius_mm,
        tip_radius_mm,
        height_mm,
        is_cutter=False,
    )
    female = _make_pin_mesh(
        f"EM_Pin_{base_name}_Socket",
        base_radius_mm + clearance_mm,
        tip_radius_mm + clearance_mm,
        height_mm + clearance_mm,
        is_cutter=True,
    )
    return male, female


def create_conical_registration_pair(
    base_name: str,
    location: Vector,
    axis_dir: Vector,
    *,
    base_radius_mm: float = 3.0,
    tip_radius_mm: float = 1.8,
    height_mm: float = 4.0,
    clearance_mm: float = 0.25,
    coll: Any = None,
    segments: int = 20,
) -> Tuple[Any, Any]:
    """Backward-compatible wrapper creating a CONICAL registration pair."""
    return create_registration_pair(
        base_name,
        location,
        axis_dir,
        shape="CONICAL",
        base_radius_mm=base_radius_mm,
        tip_radius_mm=tip_radius_mm,
        height_mm=height_mm,
        clearance_mm=clearance_mm,
        coll=coll,
        segments=segments,
    )


def create_printable_c_clip(
    name: str,
    location: Vector,
    *,
    flange_gap_mm: float = 8.0,
    wall_mm: float = 3.5,
    depth_mm: float = 16.0,
    height_mm: float = 12.0,
    coll: Any = None,
) -> Any:
    """Create a support-free, flat-bed printable C-clip (inspired by reference candle-mold/clips.stl)."""
    target_coll = coll if coll is not None else bpy.context.scene.collection
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    try:
        # C-shape profile in XY extruded along Z (0% overhang on print bed!)
        w_in = max(float(flange_gap_mm), 2.0)
        t = max(float(wall_mm), 2.0)
        d = max(float(depth_mm), 8.0)
        h = max(float(height_mm), 4.0)
        half_in = w_in * 0.5
        half_out = half_in + t
        pts_2d = [
            (-half_out, 0.0),
            (half_out, 0.0),
            (half_out, d),
            (half_in, d),
            (half_in, t),
            (-half_in, t),
            (-half_in, d),
            (-half_out, d),
        ]
        bot = [bm.verts.new((x, y, 0.0)) for x, y in pts_2d]
        top = [bm.verts.new((x, y, h)) for x, y in pts_2d]
        bm.faces.new(list(reversed(bot)))
        bm.faces.new(top)
        n = len(pts_2d)
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((bot[i], bot[j], top[j], top[i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(location)
    obj["easymold_printable_clip"] = True
    target_coll.objects.link(obj)
    return obj
