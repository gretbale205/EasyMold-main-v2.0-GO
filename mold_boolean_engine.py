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
) -> Tuple[bool, int]:
    """Apply a boolean modifier on `target_obj` using `solver` via evaluated depsgraph (no UI context needed)."""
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
) -> BooleanResult:
    """Run hybrid `MANIFOLD -> EXACT` boolean on `target_obj` with `cutter_obj`.

    Never mutates `cutter_obj`. Preserves `target_obj` mesh on failure.
    """
    if target_obj is None or cutter_obj is None:
        return BooleanResult(ok=False, solver_used="NONE", reason="Null target or cutter object")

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
    """Create a self-centering conical registration pin (male) and matching socket cutter (female).

    - Male pin: frustum with `(base_radius_mm, tip_radius_mm, height_mm)`
    - Female socket cutter: enlarged by `+clearance_mm` on radii and height so 3D-printed halves fit cleanly.
    """
    d = axis_dir.normalized() if axis_dir.length > 1e-6 else Vector((0.0, 0.0, 1.0))
    rot_m = Vector((0.0, 0.0, 1.0)).rotation_difference(d).to_matrix().to_4x4()
    target_coll = coll if coll is not None else bpy.context.scene.collection

    def _make_frustum(obj_name: str, r1: float, r2: float, h: float, is_cutter: bool) -> Any:
        mesh = bpy.data.meshes.new(obj_name)
        bm = bmesh.new()
        try:
            bmesh.ops.create_cone(
                bm,
                cap_ends=True,
                cap_tris=False,
                segments=segments,
                radius1=max(float(r1), 0.3),
                radius2=max(float(r2), 0.2),
                depth=max(float(h), 0.5),
            )
            bm.normal_update()
            bm.to_mesh(mesh)
        finally:
            bm.free()
        mesh.update()
        obj = bpy.data.objects.new(obj_name, mesh)
        obj.matrix_world = Matrix.Translation(location + d * (h * 0.5)) @ rot_m
        if is_cutter:
            obj.display_type = 'WIRE'
            obj.hide_render = True
            obj["easymold_hardware_cutter"] = True
        else:
            obj["easymold_registration_pin"] = True
        target_coll.objects.link(obj)
        return obj

    male = _make_frustum(
        f"EM_Pin_{base_name}_Male",
        base_radius_mm,
        tip_radius_mm,
        height_mm,
        is_cutter=False,
    )
    female = _make_frustum(
        f"EM_Pin_{base_name}_Socket",
        base_radius_mm + clearance_mm,
        tip_radius_mm + clearance_mm,
        height_mm + clearance_mm,
        is_cutter=True,
    )
    return male, female
