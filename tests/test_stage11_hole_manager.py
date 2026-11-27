# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 11C tests — Safe Hole & Hardware Deletion Manager (`hole_manager.py`).

Tests:
1. Eagle model deletion: deletes all 7 EM_Bolt_/EM_Pin_/EM_Pour_/EM_Vent_ objects
   and unapplied modifiers created by Stage 11B while preserving 100% of base mold
   piece mesh hashes and vertex counts.
2. Confirmation checkbox guard (Rule 2): confirm_delete_holes=False returns
   {'CANCELLED'} and deletes 0 objects; confirm=True deletes & auto-resets to False.
3. Applied Boolean detection (Rule 1): when a BOOLEAN modifier was applied to a
   mold piece, operator emits `WARNING: DELETED_OBJECTS_BUT_APPLIED_BOOLEANS_REMAIN`.
4. User object protection (Rule 3): manually added `Benim_Obje_01` is completely
   untouched (still exists, identical mesh hash).
"""
import hashlib
import importlib
import os
import sys

import bmesh
import bpy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_DIR = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

pkg = importlib.import_module(PKG_NAME)
amo = importlib.import_module(f"{PKG_NAME}.auto_mold_orchestrator")
hm = importlib.import_module(f"{PKG_NAME}.hole_manager")


def _clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        pkg.unregister()
    except Exception:
        pass
    pkg.register()


def _mesh_hash(obj) -> str:
    h = hashlib.sha256()
    for v in obj.data.vertices:
        h.update(f"{v.co.x:.5f},{v.co.y:.5f},{v.co.z:.5f};".encode())
    return h.hexdigest()[:16]


def _make_eagle_model(name="Kartal_Modeli"):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()

    r_body = bmesh.ops.create_cube(bm, size=1.0)
    for v in r_body["verts"]:
        v.co.x *= 30.0
        v.co.y *= 24.0
        v.co.z *= 50.0

    r_foot = bmesh.ops.create_cube(bm, size=1.0)
    for v in r_foot["verts"]:
        v.co.x = 6.0 + v.co.x * 10.0
        v.co.y = v.co.y * 10.0
        v.co.z = -35.5 + v.co.z * 5.0

    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return obj


def _make_user_object(name="Benim_Obje_01"):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=15.0)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return obj


def run_tests():
    print("=== Stage 11C Hole Manager Tests ===")

    # T1 + T2 + T4: Eagle model + user object + confirmation guard + clean deletion
    _clear_scene()
    eagle = _make_eagle_model("Kartal_Modeli")
    user_obj = _make_user_object("Benim_Obje_01")
    user_hash_before = _mesh_hash(user_obj)

    res_11b = amo.auto_generate_mold(eagle, context=bpy.context)
    assert res_11b.status in (amo.PASS, amo.WARNING)
    total_hw = (
        len(res_11b.bolt_objects)
        + len(res_11b.pin_objects)
        + len(res_11b.pour_objects)
        + len(res_11b.vent_objects)
    )
    assert total_hw >= 7, f"Expected >=7 hardware objects on Eagle model, got {total_hw}"

    # Record base mold piece hashes before deletion
    mold_hashes_before = {
        n: (_mesh_hash(bpy.data.objects[n]), len(bpy.data.objects[n].data.vertices))
        for n in (res_11b.mold_piece_names + res_11b.core_piece_names)
    }

    # T2a: Confirmation checkbox False -> CANCELLED, nothing deleted
    vset = bpy.context.scene.easymold_variant_settings
    vset.confirm_delete_holes = False
    ret_cancel = bpy.ops.object.easymold_delete_added_holes()
    assert ret_cancel == {'CANCELLED'}, f"Expected CANCELLED, got {ret_cancel}"
    assert len(hm.list_added_hole_objects()) == total_hw, "Objects were deleted despite confirm=False!"
    print("T2 PASS: confirm_delete_holes=False returned CANCELLED (0 objects deleted)")

    # T1 + T4: Confirm=True -> deletes all 7 EM_* hole objects, preserves mold hashes & Benim_Obje_01
    vset.confirm_delete_holes = True
    ret_ok = bpy.ops.object.easymold_delete_added_holes()
    assert ret_ok == {'FINISHED'}
    assert vset.confirm_delete_holes is False, "Confirmation checkbox should auto-reset to False!"
    assert len(hm.list_added_hole_objects()) == 0, f"Remaining holes: {hm.list_added_hole_objects()}"

    for n, (h_before, vc_before) in mold_hashes_before.items():
        assert n in bpy.data.objects, f"Mold piece {n} was wrongly deleted!"
        obj = bpy.data.objects[n]
        assert _mesh_hash(obj) == h_before, f"Mold piece {n} mesh hash changed!"
        assert len(obj.data.vertices) == vc_before, f"Mold piece {n} vertex count changed!"
        remaining_em_mods = [m.name for m in obj.modifiers if hm.is_hole_object_name(m.name)]
        assert not remaining_em_mods, f"Unremoved hole modifiers on {n}: {remaining_em_mods}"

    assert "Benim_Obje_01" in bpy.data.objects, "User object Benim_Obje_01 was deleted!"
    assert _mesh_hash(bpy.data.objects["Benim_Obje_01"]) == user_hash_before
    print(f"T1 PASS: Deleted all {total_hw} EM_* hole objects; base mold piece hashes 100% preserved")
    print("T4 PASS: User object Benim_Obje_01 100% preserved (exists & identical mesh hash)")

    # T3: Applied Boolean detection (Rule 1)
    _clear_scene()
    eagle2 = _make_eagle_model("Kartal_Applied")
    res2 = amo.auto_generate_mold(eagle2, context=bpy.context)
    assert res2.status in (amo.PASS, amo.WARNING)

    # Simulate user applying one of the EM_* BOOLEAN modifiers onto Part_01
    target_piece = None
    target_mod_name = None
    for pname in res2.mold_piece_names:
        p = bpy.data.objects[pname]
        for m in p.modifiers:
            if m.type == 'BOOLEAN' and hm.is_hole_object_name(m.name):
                target_piece = p
                target_mod_name = m.name
                break
        if target_piece is not None:
            break
    assert target_piece is not None and target_mod_name is not None

    bpy.context.view_layer.objects.active = target_piece
    target_piece.select_set(True)
    bpy.ops.object.modifier_apply(modifier=target_mod_name)

    rep_applied = hm.delete_added_holes(context=bpy.context, confirm=True)
    assert rep_applied.status == hm.WARNING, f"Expected WARNING for applied boolean, got {rep_applied.status}"
    assert hm.APPLIED_BOOLEAN_WARNING in rep_applied.warnings, rep_applied.warnings
    assert target_piece.name in rep_applied.applied_boolean_pieces, rep_applied.applied_boolean_pieces
    assert len(hm.list_added_hole_objects()) == 0
    print(f"T3 PASS: Applied boolean detected -> {hm.APPLIED_BOOLEAN_WARNING} on {rep_applied.applied_boolean_pieces}")

    print("ALL_STAGE11C_TESTS_PASS")


if __name__ == "__main__":
    run_tests()
