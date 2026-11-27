# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 16 Tests — 4 Pin Shapes, Live XYZ Draft Cuts, Smart Auto-Repair & Easy Mode Animation."""
import importlib
import os
import sys

import bmesh
import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_DIR = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

pkg = importlib.import_module(PKG_NAME)
mbe = importlib.import_module(f"{PKG_NAME}.mold_boolean_engine")
amo = importlib.import_module(f"{PKG_NAME}.auto_mold_orchestrator")
mre = importlib.import_module(f"{PKG_NAME}.mold_revision_engine")


def _reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        pkg.unregister()
    except Exception:
        pass
    pkg.register()


def _make_box(name="Box50", size=(50.0, 40.0, 50.0)):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= size[0]; v.co.y *= size[1]; v.co.z *= size[2]
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return obj


def run_tests():
    print("=== Stage 16: Pin Shapes, Live Draft XYZ, Smart Repair & Easy Mode Animation ===")

    # T1: All 4 alignment pin shapes (CONICAL, CYLINDER, SPHERE, SQUARE)
    _reset()
    for sh in ("CONICAL", "CYLINDER", "SPHERE", "SQUARE"):
        m, f = mbe.create_registration_pair(f"T_{sh}", Vector((0, 0, 0)), Vector((1, 0, 0)), shape=sh)
        assert m.get("easymold_pin_shape") == sh and f.get("easymold_pin_shape") == sh
        assert len(m.data.polygons) >= 6 and len(f.data.polygons) >= 6
    print("T1 PASS: All 4 alignment pin shapes (CONICAL, CYLINDER, SPHERE, SQUARE) created cleanly")

    # T2: Draft preview includes bolts + pins + live X/Y/Z axis cuts -> Confirm real mold
    _reset()
    box = _make_box("DraftBox")
    bpy.context.view_layer.objects.active = box
    box.select_set(True)
    bpy.context.scene.easymold_props.pin_shape = 'SQUARE'

    assert bpy.ops.object.easymold_create_draft() == {'FINISHED'}
    dcoll = bpy.data.collections.get(f"EM_Draft_{box.name}")
    assert dcoll is not None
    dnames = [o.name for o in dcoll.objects]
    assert any("Bolt_" in n for n in dnames), f"Draft missing bolt guides: {dnames}"
    assert any("Pin_" in n and "SQUARE" in n for n in dnames), f"Draft missing SQUARE pin guides: {dnames}"

    # Add live Z cut right in Draft mode
    assert bpy.ops.object.easymold_draft_add_axis_cut(axis='Z') == {'FINISHED'}
    assert "EM_Draft_LiveCut_Z" in bpy.data.objects

    # Confirm real mold -> builds pieces AND applies live Z cut!
    assert bpy.ops.object.easymold_confirm_build_mold() == {'FINISHED'}
    mcoll = amo.resolve_mold_group(context=bpy.context)
    pcs = amo.get_group_pieces(mcoll)
    assert len(pcs) >= 4, f"Expected >=4 pieces after live Z draft cut, got {len(pcs)}"
    print(f"T2 PASS: Draft bolt/pin guides + live Z cut -> {len(pcs)} real mold pieces")

    # T3: Smart Auto-Repair analyzes mating pairs and injects missing pins & bolts!
    # Remove all existing pin/bolt helper records to simulate a re-cut mold missing hardware on new seams
    for o in list(mcoll.objects):
        if o.name.startswith("EM_Pin_") or o.name.startswith("EM_Bolt_"):
            bpy.data.objects.remove(o, do_unlink=True)
    rep = mre.auto_repair_mold(context=bpy.context, source=box)
    assert rep["added_pins"] >= 1, f"Smart repair should add missing pins, got {rep}"
    assert rep["added_bolts"] >= 1, f"Smart repair should add missing bolts, got {rep}"
    print(f"T3 PASS: Smart Auto-Repair injected +{rep['added_pins']} SQUARE pins & +{rep['added_bolts']} bolts across mating seams")

    # T4: Easy Mode Assembly / Disassembly Animation button bakes real keyframes!
    assert bpy.ops.object.easymold_wizard_animation(mode='CYCLE') == {'FINISHED'}
    assert bpy.context.scene.frame_end >= 70
    for p in amo.get_group_pieces(mcoll):
        assert p.animation_data is not None and p.animation_data.action is not None
    print(f"T4 PASS: Easy Mode Assembly/Disassembly Animation baked (1-{bpy.context.scene.frame_end} frames)")

    print("ALL_STAGE16_TESTS_PASS")


if __name__ == "__main__":
    run_tests()
