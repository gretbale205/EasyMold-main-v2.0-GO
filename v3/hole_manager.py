# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Safe Hole & Hardware Deletion Manager (Stage 11C).

Deletes ONLY EasyMold-generated hardware/channel cutter objects and their
non-destructive modifiers matching strict prefixes:
  - `EM_Bolt_`
  - `EM_Pin_`
  - `EM_Pour_`
  - `EM_Vent_`

Safety Rules:
1. Modifier vs. Object Safety (Rule 1):
   Detects if any `EM_*` BOOLEAN modifier was already APPLIED to a mold piece
   (via vertex-count baseline drift, missing modifier on overlapping mold piece,
   or explicit `easymold_applied_booleans` record) and emits
   `WARNING: DELETED_OBJECTS_BUT_APPLIED_BOOLEANS_REMAIN` instead of silently
   pretending the hole disappeared from the mesh.
2. Confirmation Guard (Rule 2):
   Refuses to delete unless `confirm=True`.
3. Mesh & User Object Isolation (Rule 3):
   Never deletes or mutates user objects, source models, or base mold piece meshes.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import bpy
from mathutils import Vector

PASS = "PASS"
WARNING = "WARNING"
CANCELLED = "CANCELLED"
SKIP = "SKIP"

HOLE_PREFIXES = ("EM_Bolt_", "EM_Pin_", "EM_Pour_", "EM_Vent_")
APPLIED_BOOLEAN_WARNING = "WARNING: DELETED_OBJECTS_BUT_APPLIED_BOOLEANS_REMAIN"


@dataclass
class HoleDeletionReport:
    status: str  # PASS / WARNING / CANCELLED / SKIP
    deleted_objects: List[str] = field(default_factory=list)
    removed_modifiers: List[str] = field(default_factory=list)
    applied_boolean_pieces: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    summary_tr: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "deleted_objects": list(self.deleted_objects),
            "removed_modifiers": list(self.removed_modifiers),
            "applied_boolean_pieces": list(self.applied_boolean_pieces),
            "warnings": list(self.warnings),
            "reasons": list(self.reasons),
            "summary_tr": self.summary_tr,
        }


def is_hole_object_name(name: str) -> bool:
    return any(name.startswith(pref) for pref in HOLE_PREFIXES)


def _aabb_world(obj: Any) -> Tuple[Vector, Vector]:
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [p.x for p in corners]
    ys = [p.y for p in corners]
    zs = [p.z for p in corners]
    return Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))


def _aabb_overlaps(lo_a: Vector, hi_a: Vector, lo_b: Vector, hi_b: Vector, pad: float = 0.5) -> bool:
    return (
        (lo_a.x - pad <= hi_b.x and hi_a.x + pad >= lo_b.x)
        and (lo_a.y - pad <= hi_b.y and hi_a.y + pad >= lo_b.y)
        and (lo_a.z - pad <= hi_b.z and hi_a.z + pad >= lo_b.z)
    )


def _detect_applied_booleans(
    hole_objs: List[Any],
    all_objects: List[Any],
) -> List[str]:
    """Detect mold pieces that have had an EM_* BOOLEAN modifier applied to their mesh."""
    affected: List[str] = []
    hole_names = {o.name for o in hole_objs}

    for obj in all_objects:
        if obj.type != 'MESH' or obj.name in hole_names:
            continue

        # Signal 1: Explicit applied-boolean log on object
        applied_log = obj.get("easymold_applied_booleans", None)
        if applied_log:
            affected.append(obj.name)
            continue

        # Signal 2: Recorded baseline vertex count changed (e.g. modifier_apply mutated mesh)
        base_vc = obj.get("easymold_base_vert_count", None)
        if base_vc is not None:
            try:
                if len(obj.data.vertices) != int(base_vc):
                    affected.append(obj.name)
                    continue
            except Exception:
                pass

        # Signal 3: Known EasyMold piece with an overlapping hole cutter that has NO unapplied modifier
        is_mold_piece = (
            obj.name.startswith("EM_AutoMold_Part_")
            or obj.name.startswith("EM_AutoMold_Core_")
            or obj.name.startswith("EM_Winner_")
            or obj.get("easymold_base_vert_count", None) is not None
        )
        if is_mold_piece and hole_objs:
            existing_mod_targets = set()
            existing_mod_names = set()
            for mod in obj.modifiers:
                existing_mod_names.add(mod.name)
                if getattr(mod, "object", None) is not None:
                    existing_mod_targets.add(mod.object.name)

            # Check if recorded attached holes list has any hole missing from modifiers
            recorded_raw = obj.get("easymold_attached_holes", "")
            if recorded_raw:
                recorded_holes = [x for x in str(recorded_raw).split(",") if x]
                for rh in recorded_holes:
                    if rh not in existing_mod_names and rh not in existing_mod_targets:
                        affected.append(obj.name)
                        break

    return sorted(set(affected))


def list_added_hole_objects(scene: Any = None) -> List[Any]:
    """Return all Blender objects matching `HOLE_PREFIXES`."""
    objs = list(scene.objects) if scene is not None else list(bpy.data.objects)
    return [o for o in objs if is_hole_object_name(o.name)]


def delete_added_holes(
    context: Any = None,
    *,
    confirm: bool = False,
) -> HoleDeletionReport:
    """Safely delete all EM_Bolt_, EM_Pin_, EM_Pour_, EM_Vent_ objects and unapplied modifiers."""
    if not confirm:
        return HoleDeletionReport(
            status=CANCELLED,
            reasons=["Onay kutusu işaretli değil (confirm_delete_holes=False) — silme iptal edildi."],
            summary_tr="Silme iptal edildi: onay kutusunu işaretleyin.",
        )

    ctx = context if context is not None else bpy.context
    scene = getattr(ctx, "scene", None)
    all_objs = list(bpy.data.objects)
    hole_objs = [o for o in all_objs if is_hole_object_name(o.name)]
    hole_name_set = {o.name for o in hole_objs}

    # Rule 1: Detect applied booleans BEFORE removing objects/modifiers
    applied_pieces = _detect_applied_booleans(hole_objs, all_objs)

    # Remove unapplied modifiers referencing hole objects or bearing hole prefixes
    removed_mods: List[str] = []
    for obj in all_objs:
        if obj.name in hole_name_set:
            continue
        for mod in list(obj.modifiers):
            mod_target = getattr(mod, "object", None)
            target_is_hole = (mod_target is not None and mod_target.name in hole_name_set)
            if is_hole_object_name(mod.name) or target_is_hole:
                removed_mods.append(f"{obj.name}:{mod.name}")
                obj.modifiers.remove(mod)

    # Delete hole cutter objects and their now-unused meshes
    deleted_names: List[str] = []
    for h_obj in hole_objs:
        h_name = h_obj.name
        h_mesh = h_obj.data if h_obj.type == 'MESH' else None
        bpy.data.objects.remove(h_obj, do_unlink=True)
        deleted_names.append(h_name)
        if h_mesh is not None:
            try:
                if h_mesh.name in bpy.data.meshes and h_mesh.users == 0:
                    bpy.data.meshes.remove(h_mesh)
            except Exception:
                pass

    if scene is not None and getattr(ctx, "view_layer", None) is not None:
        try:
            ctx.view_layer.update()
        except Exception:
            pass

    deleted_names.sort()
    removed_mods.sort()

    warnings: List[str] = []
    reasons: List[str] = []

    if applied_pieces:
        warnings.append(APPLIED_BOOLEAN_WARNING)
        reasons.append(
            f"Uygulanmış (apply) boolean tespit edilen parçalar: {', '.join(applied_pieces)}. "
            "Objeler silindi ancak ana gövde mesh'indeki işlenmiş delikler kalıcıdır."
        )
        status = WARNING
        summary_tr = (
            f"UYARI ({APPLIED_BOOLEAN_WARNING}): {len(deleted_names)} obje ve {len(removed_mods)} modifier "
            f"silindi, ancak {', '.join(applied_pieces)} üzerinde uygulanmış (apply) boolean delikleri mevcut!"
        )
    elif not deleted_names and not removed_mods:
        status = SKIP
        reasons.append("Silinecek EM_Bolt_/EM_Pin_/EM_Pour_/EM_Vent_ objesi veya modifier bulunamadı.")
        summary_tr = "Silinecek eklenmiş delik/donanım objesi bulunamadı (SKIP)."
    else:
        status = PASS
        summary_tr = (
            f"Temizlik başarılı: {len(deleted_names)} delik/donanım objesi ve "
            f"{len(removed_mods)} modifier güvenle silindi; ana kalıp mesh'i korundu."
        )

    return HoleDeletionReport(
        status=status,
        deleted_objects=deleted_names,
        removed_modifiers=removed_mods,
        applied_boolean_pieces=applied_pieces,
        warnings=warnings,
        reasons=reasons,
        summary_tr=summary_tr,
    )
