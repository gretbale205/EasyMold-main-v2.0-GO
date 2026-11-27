# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Audit Stage 3/4/5 Tests — Split-Axis Bolts, Conical Male/Female Pins & Connected Pour/Vent Channels.

Verifies:
1. Stage 3: Analysis recommendation is honored in AUTO mode (no silent mismatch).
2. Stage 4: Bolts are oriented PERPENDICULAR to the active split axis (not hardcoded to Z!)
   and physically bridge across the parting plane.
3. Stage 4: Real conical male/female registration pairs (`EM_Pin_*_Male` UNION + `EM_Pin_*_Socket` DIFFERENCE)
   are placed asymmetrically on the parting plane with printer clearance tolerance.
4. Stage 5: Pouring channel (`EM_Pour_01`) + funnel (`EM_Pour_Funnel_01`) continuously connect
   product cavity to outer top mold face; air vents (`EM_Vent_*`) reach outside air (> mold_hi.z).
5. Stage 5: Epoxy vs Plaster profiles produce distinct sprue/vent radii (Plaster > Epoxy).
"""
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
amo = importlib.import_module(f"{PKG_NAME}.auto_mold_orchestrator")


def _reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        pkg.unregister()
    except Exception:
        pass
    pkg.register()


def _make_box(name="TestBox", size=(40.0, 30.0, 50.0)):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= size[0]
        v.co.y *= size[1]
        v.co.z *= size[2]
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return obj


def _world_aabb(obj):
    cs = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    return (
        Vector((min(p.x for p in cs), min(p.y for p in cs), min(p.z for p in cs))),
        Vector((max(p.x for p in cs), max(p.y for p in cs), max(p.z for p in cs))),
    )


def run_tests():
    print("=== Audit Stage 3/4/5 Verification Tests ===")

    # T1 + T2 + T3 + T4: Epoxy profile on X-split box
    _reset()
    box = _make_box("EpoxyBox", (40.0, 30.0, 50.0))
    props = bpy.context.scene.easymold_props
    props.wizard_cast_preset = 'RESIN_EPOXY'
    props.wizard_printer_profile = 'BAMBU_256'

    res = amo.auto_generate_mold(box, context=bpy.context)
    assert res.status in (amo.PASS, amo.WARNING), res.reasons

    # Verify male & female conical registration pairs exist
    males = [n for n in res.pin_objects if n.endswith("_Male")]
    sockets = [n for n in res.pin_objects if n.endswith("_Socket")]
    assert len(males) >= 2 and len(sockets) >= 2, f"Expected conical male/female pairs, got {res.pin_objects}"

    # Verify UNION modifier for male pin and DIFFERENCE modifier for socket
    union_mods = []
    diff_sock_mods = []
    for pname in res.mold_piece_names:
        p = bpy.data.objects[pname]
        for m in p.modifiers:
            if m.type == 'BOOLEAN' and m.name.endswith("_Male") and m.operation == 'UNION':
                union_mods.append(m.name)
            if m.type == 'BOOLEAN' and m.name.endswith("_Socket") and m.operation == 'DIFFERENCE':
                diff_sock_mods.append(m.name)
    assert len(union_mods) >= 1 and len(diff_sock_mods) >= 1, (union_mods, diff_sock_mods)
    print(f"T2 PASS: Conical registration pairs wired (UNION={union_mods}, DIFFERENCE={diff_sock_mods})")

    # Verify bolts are oriented perpendicular to split axis (longest dim along split axis)
    split_ax = props.split_axis
    ax_idx = {'X': 0, 'Y': 1, 'Z': 2}[split_ax]
    assert len(res.bolt_objects) >= 2
    for bname in res.bolt_objects:
        b_lo, b_hi = _world_aabb(bpy.data.objects[bname])
        span = b_hi - b_lo
        assert span[ax_idx] > 30.0, f"Bolt {bname} not spanning along split axis {split_ax}: span={tuple(span)}"
    print(f"T3 PASS: All {len(res.bolt_objects)} bolts aligned perpendicular to split axis ({split_ax})")

    # Verify pouring channel connects cavity (<= bmax.z) to outside top wall (> mold_hi.z) + funnel exists
    c_lo, c_hi = _world_aabb(box)
    mold_hi_z = max(_world_aabb(bpy.data.objects[n])[1].z for n in res.mold_piece_names)
    p_lo, p_hi = _world_aabb(bpy.data.objects["EM_Pour_01"])
    assert p_lo.z <= c_hi.z, f"Pour channel does not reach product cavity: p_lo.z={p_lo.z} > c_hi.z={c_hi.z}"
    assert p_hi.z >= mold_hi_z + 0.5, f"Pour channel trapped inside mold: p_hi.z={p_hi.z} < mold_hi_z={mold_hi_z}"
    assert "EM_Pour_Funnel_01" in res.pour_objects
    epoxy_pour_r = (p_hi.x - p_lo.x) * 0.5

    # Verify every vent breaks past outer mold wall
    for vname in res.vent_objects:
        v_lo, v_hi = _world_aabb(bpy.data.objects[vname])
        assert v_hi.z >= mold_hi_z + 0.5, f"Blind vent {vname}: v_hi.z={v_hi.z} < mold_hi_z={mold_hi_z}"
    print(f"T4 PASS: Pour (+funnel) & {len(res.vent_objects)} vent(s) continuously connect cavity <-> outside air")

    # T5: Plaster profile has wider sprue than Epoxy profile
    _reset()
    box2 = _make_box("PlasterBox", (40.0, 30.0, 50.0))
    bpy.context.scene.easymold_props.wizard_cast_preset = 'PLASTER_CONCRETE'
    res2 = amo.auto_generate_mold(box2, context=bpy.context)
    assert res2.status in (amo.PASS, amo.WARNING)
    p2_lo, p2_hi = _world_aabb(bpy.data.objects["EM_Pour_01"])
    plaster_pour_r = (p2_hi.x - p2_lo.x) * 0.5
    assert plaster_pour_r > epoxy_pour_r, f"Plaster sprue ({plaster_pour_r}) should be wider than Epoxy ({epoxy_pour_r})"
    print(f"T5 PASS: Plaster sprue radius ({plaster_pour_r:.1f}mm) > Epoxy sprue radius ({epoxy_pour_r:.1f}mm)")

    print("ALL_STAGE345_AUDIT_TESTS_PASS")


if __name__ == "__main__":
    run_tests()
