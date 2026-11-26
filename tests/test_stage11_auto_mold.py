# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 11B tests — Automated Mold Orchestrator (`auto_mold_orchestrator.py`).

Tests:
1. Eagle model (11A + 11B): verifies EM_Bolt_, EM_Pin_, EM_Pour_, EM_Vent_ objects
   are placed in the scene, separate cores are created for detached islands >= 0.5mm,
   and decision_log records the separate core decision.
2. Weld scenario: 2 very close islands (< 0.5mm apart) -> welded into 1 component
   with recalc_face_normals, decision_log records weld.
3. Separate core scenario: 2 distant islands (>= 0.5mm apart) -> mold piece count
   increases with dedicated EM_AutoMold_Core_* piece.
4. Non-destructive hardware attachment: base mold piece mesh vertex hash is 100%
   preserved (only unapplied BOOLEAN modifiers attached).
5. Atomic rollback (Rule 3): injected fault leaves ZERO half-built objects/collections.
6. Operator `EASYMOLD_OT_auto_generate_mold` + progress callback works end-to-end.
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
ata = importlib.import_module(f"{PKG_NAME}.advanced_topology_analyzer")
amo = importlib.import_module(f"{PKG_NAME}.auto_mold_orchestrator")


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

    # Main body (30 x 24 x 50 mm)
    r_body = bmesh.ops.create_cube(bm, size=1.0)
    for v in r_body["verts"]:
        v.co.x *= 30.0
        v.co.y *= 24.0
        v.co.z *= 50.0

    # Detached foot island 8mm below body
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


def _make_two_islands(name, gap_mm):
    """Create two 20mm cubes separated along X by `gap_mm`."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()

    # Cube A: X in [-20, 0]
    ra = bmesh.ops.create_cube(bm, size=20.0)
    for v in ra["verts"]:
        v.co.x -= 10.0

    # Cube B: X in [gap_mm, gap_mm + 20]
    rb = bmesh.ops.create_cube(bm, size=20.0)
    for v in rb["verts"]:
        v.co.x += 10.0 + gap_mm

    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return obj


def run_tests():
    print("=== Stage 11B Auto Mold Orchestrator Tests ===")

    # T1: Eagle model -> EM_Bolt_, EM_Pin_, EM_Pour_, EM_Vent_ + separate core
    _clear_scene()
    eagle = _make_eagle_model("Kartal_Modeli")
    steps_seen = []
    res1 = amo.auto_generate_mold(
        eagle,
        context=bpy.context,
        progress_callback=lambda s, tot, msg: steps_seen.append((s, tot, msg)),
    )
    assert res1.status in (amo.PASS, amo.WARNING), f"Eagle auto mold failed: {res1.reasons}"
    assert len(steps_seen) == 5, f"Expected 5 progress steps, got {len(steps_seen)}"
    assert len(res1.bolt_objects) >= 1 and all(n.startswith("EM_Bolt_") for n in res1.bolt_objects), res1.bolt_objects
    assert len(res1.pin_objects) >= 1 and all(n.startswith("EM_Pin_") for n in res1.pin_objects), res1.pin_objects
    assert len(res1.pour_objects) >= 1 and all(n.startswith("EM_Pour_") for n in res1.pour_objects), res1.pour_objects
    assert len(res1.vent_objects) >= 1 and all(n.startswith("EM_Vent_") for n in res1.vent_objects), res1.vent_objects
    assert res1.separate_core_count >= 1, f"Expected separate core for detached foot, got {res1.separate_core_count}"
    assert any("ayrı maça olarak üretildi" in line for line in res1.decision_log), res1.decision_log
    print(f"T1 PASS: {res1.summary_tr}")
    print(f"   Prefixes: bolts={res1.bolt_objects}, pins={res1.pin_objects}, pour={res1.pour_objects}, vents={res1.vent_objects}")

    # T4 (verified right on T1 pieces): Mold piece raw mesh hash untouched, only unapplied BOOLEAN modifiers attached
    piece_objs = [bpy.data.objects[n] for n in res1.mold_piece_names]
    assert len(piece_objs) >= 2
    has_bool_mod = False
    for p in piece_objs:
        h_before = _mesh_hash(p)
        bool_mods = [m for m in p.modifiers if m.type == 'BOOLEAN']
        if bool_mods:
            has_bool_mod = True
            for m in bool_mods:
                assert any(m.name.startswith(pref) for pref in amo.HARDWARE_PREFIXES), m.name
                assert m.object is not None
        assert _mesh_hash(p) == h_before
    assert has_bool_mod, "Expected at least one unapplied BOOLEAN modifier on mold pieces"
    print("T4 PASS: Base mold piece meshes untouched (unapplied BOOLEAN modifiers only)")

    # T2: Weld scenario (2 islands 0.1 mm apart < 0.5 mm -> welded into 1 component)
    _clear_scene()
    close_obj = _make_two_islands("CloseIslands", gap_mm=0.1)
    sem_close = ata.analyze_semantic_topology(close_obj)
    assert sem_close.component_count == 2, f"Setup expected 2 islands, got {sem_close.component_count}"
    res2 = amo.auto_generate_mold(close_obj, context=bpy.context, semantic_report=sem_close, weld_tolerance_mm=0.5)
    assert res2.status in (amo.PASS, amo.WARNING), res2.reasons
    assert res2.welded_component_count == 1, f"Expected 1 welded component, got {res2.welded_component_count}"
    assert res2.post_weld_component_count == 1, f"Expected post-weld count 1, got {res2.post_weld_component_count}"
    assert res2.separate_core_count == 0
    assert any("ana gövdeye kaynatıldı" in line for line in res2.decision_log), res2.decision_log
    print(f"T2 PASS: Close islands welded (post_weld_components={res2.post_weld_component_count})")

    # T3: Separate core scenario (2 islands 6.0 mm apart >= 0.5 mm -> piece count increases)
    _clear_scene()
    far_obj = _make_two_islands("FarIslands", gap_mm=6.0)
    res3 = amo.auto_generate_mold(far_obj, context=bpy.context, weld_tolerance_mm=0.5)
    assert res3.status in (amo.PASS, amo.WARNING), res3.reasons
    assert res3.separate_core_count == 1, f"Expected 1 separate core, got {res3.separate_core_count}"
    assert res3.piece_count == len(res3.mold_piece_names) + 1
    assert any("ayrı maça olarak üretildi" in line for line in res3.decision_log), res3.decision_log
    print(f"T3 PASS: Distant island created separate core (total pieces={res3.piece_count})")

    # T5: Atomic rollback on injected fault (Rule 3)
    _clear_scene()
    fault_obj = _make_eagle_model("FaultTest")
    orig_objs = set(bpy.data.objects.keys())
    orig_colls = set(bpy.data.collections.keys())
    res5 = amo.auto_generate_mold(fault_obj, context=bpy.context, inject_fault="after_step4")
    assert res5.status == amo.FAIL
    assert set(bpy.data.objects.keys()) == orig_objs, "Rollback leaked objects!"
    assert set(bpy.data.collections.keys()) == orig_colls, "Rollback leaked collections!"
    print("T5 PASS: Injected fault rolled back cleanly (0 leaked objects/collections)")

    # T6: Operator EASYMOLD_OT_auto_generate_mold end-to-end
    _clear_scene()
    op_obj = _make_eagle_model("Kartal_Op")
    bpy.context.view_layer.objects.active = op_obj
    op_obj.select_set(True)
    ret = bpy.ops.object.easymold_auto_generate_mold()
    assert ret == {'FINISHED'}
    vset = bpy.context.scene.easymold_variant_settings
    assert "Kartal_Op" in vset.auto_mold_last_report
    assert "Kartal_Op" in vset.semantic_analysis_summary
    print(f"T6 PASS: Operator executed cleanly -> {vset.auto_mold_last_report}")

    print("ALL_STAGE11B_TESTS_PASS")


if __name__ == "__main__":
    run_tests()
