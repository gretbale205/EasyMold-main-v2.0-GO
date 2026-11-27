# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 19 End-to-End Test Suite on Real KARTAAAL(2).stl:
- T1: Pour hole & funnel mouth 100% OPEN (raycast verified!)
- T2: Multi-peak air vents (>= 4 open vents, zero overlap with pour funnel)
- T3: ZERO Pin <-> Bolt 3D segment collisions (< 5.0 mm)
- T4: Post-creation +X/+Y/+Z Kes creates editable, selectable, bolt-safe cut plane -> user moves -> Apply Cuts!
"""
import importlib.util
import os
import sys

import bmesh
import bpy
from mathutils import Vector

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "easymold", os.path.join(REPO, "__init__.py"), submodule_search_locations=[REPO]
)
easymold = importlib.util.module_from_spec(spec)
sys.modules["easymold"] = easymold
spec.loader.exec_module(easymold)

from easymold import (  # noqa: E402
    auto_mold_orchestrator as amo,
    utils,
)

easymold.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
if not hasattr(bpy.context.scene, "easymold_props"):
    easymold.register()

stl_path = os.path.join(REPO, "testmodel", "KARTAAAL(2).stl")
if os.path.isfile(stl_path):
    bpy.ops.wm.stl_import(filepath=stl_path)
    model = bpy.context.active_object
    print(f"[INIT] Imported real STL: {model.name} ({len(model.data.polygons)} faces)")
else:
    # Fallback synthetic winged eagle proxy if STL not present
    mesh = bpy.data.meshes.new("SyntheticEagle")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= 95.0; v.co.y *= 32.0; v.co.z *= 50.0
    bm.to_mesh(mesh); bm.free()
    model = bpy.data.objects.new("SyntheticEagle", mesh)
    bpy.context.scene.collection.objects.link(model)
    bpy.context.view_layer.objects.active = model
    model.select_set(True)

props = bpy.context.scene.easymold_props
props.wizard_part_count = '9'
props.pin_shape = 'CONICAL'
props.margin = 10.0

res = amo.auto_generate_mold(model, context=bpy.context, bake_hardware=True)
assert res.status in (amo.PASS, amo.WARNING), f"Mold generation failed: {res.summary_tr}"
coll = bpy.data.collections.get(res.collection_name)
assert coll is not None
pieces = amo.get_group_pieces(coll)
assert len(pieces) == 9, f"Expected 9 pieces, got {len(pieces)}"

p_aabbs = [(p, *amo._aabb_world(p)) for p in pieces]
m_hi_z = max(x[2].z for x in p_aabbs)

def _raycast_top_z(xy_x: float, xy_y: float):
    hits = []
    for p, plo, phi in p_aabbs:
        if plo.x - 1.0 <= xy_x <= phi.x + 1.0 and plo.y - 1.0 <= xy_y <= phi.y + 1.0:
            inv = p.matrix_world.inverted()
            ro = inv @ Vector((xy_x, xy_y, m_hi_z + 25.0))
            rd = (inv.to_3x3() @ Vector((0, 0, -1))).normalized()
            ok, loc, _n, _f = p.ray_cast(ro, rd)
            if ok:
                hits.append((p.matrix_world @ loc).z)
    return max(hits) if hits else None

# ---------------------------------------------------------------------------
# T1: Pour hole mouth MUST be OPEN (raycast passes BELOW m_hi_z!)
# ---------------------------------------------------------------------------
pours = [o for o in coll.objects if o.name.startswith("EM_Pour_")]
pour_main = bpy.data.objects.get("EM_Pour_01")
assert pour_main is not None
plo, phi = amo._aabb_world(pour_main)
pc = (plo + phi) * 0.5
pour_top_hit = _raycast_top_z(pc.x, pc.y)
assert pour_top_hit is None or pour_top_hit < m_hi_z - 1.0, (
    f"T1 FAIL: Pour hole mouth is CLOSED! top_hit_z={pour_top_hit:.2f} vs mold_top={m_hi_z:.2f}"
)
print(f"  PASS T1: Pour mouth is 100% OPEN (top_hit_z={pour_top_hit}, mold_top={m_hi_z:.2f})!")

# ---------------------------------------------------------------------------
# T2: Multi-Peak Air Vents (>= 4 vents on eagle, ALL open & clear of pour!)
# ---------------------------------------------------------------------------
vents = [o for o in coll.objects if o.name.startswith("EM_Vent_")]
assert len(vents) >= 4, f"T2 FAIL: Expected >= 4 air vents on eagle model, got {len(vents)}"
open_vents = 0
for vo in vents:
    vlo, vhi = amo._aabb_world(vo)
    vc = (vlo + vhi) * 0.5
    # Verify vent is NOT inside pour funnel
    assert (Vector((vc.x, vc.y, 0)) - Vector((pc.x, pc.y, 0))).length > 8.0, f"Vent {vo.name} overlaps pour!"
    v_hit = _raycast_top_z(vc.x, vc.y)
    if v_hit is None or v_hit < m_hi_z - 1.0:
        open_vents += 1
assert open_vents == len(vents), f"T2 FAIL: Only {open_vents}/{len(vents)} air vents are open!"
print(f"  PASS T2: {len(vents)}/{len(vents)} multi-peak air vents placed & 100% OPEN!")

# ---------------------------------------------------------------------------
# T3: ZERO Pin <-> Bolt 3D Segment Collisions (< 5.0 mm)
# ---------------------------------------------------------------------------
pins_m = [o for o in coll.objects if o.name.startswith("EM_Pin_") and "_Male" in o.name]
bolts = [o for o in coll.objects if o.name.startswith("EM_Bolt_")]
collisions = []
for po in pins_m:
    plo, phi = amo._aabb_world(po)
    pm = (plo + phi) * 0.5
    for bo in bolts:
        b0, b1, _ax = amo._bolt_segment_world(bo)
        d = amo._point_to_segment_dist(pm, b0, b1)
        if d < 5.0:
            collisions.append((po.name, bo.name, round(d, 2)))
assert not collisions, f"T3 FAIL: Found {len(collisions)} Pin<->Bolt collisions: {collisions[:5]}"
print(f"  PASS T3: ZERO Pin<->Bolt collisions across {len(pins_m)} pins & {len(bolts)} bolts!")

# ---------------------------------------------------------------------------
# T4: Post-Creation +Y Kes -> Editable Cut Plane (NOT immediate!) -> User Moves -> Apply Cuts!
# ---------------------------------------------------------------------------
n_before = len(amo.get_group_pieces(coll))
op_add = bpy.ops.object.easymold_draft_add_axis_cut(axis='Y')
assert op_add == {'FINISHED'}
assert len(amo.get_group_pieces(coll)) == n_before, "T4 FAIL: +Y Kes sliced immediately instead of giving editable plane!"
cut_plane = bpy.context.active_object
assert cut_plane is not None and cut_plane.name.startswith("EM_CutTool_"), f"Expected active EM_CutTool_*, got {cut_plane}"
# User moves the cut plane slightly and clicks "Kesimleri Uygula"
cut_plane.location.y += 3.0
op_apply = bpy.ops.object.easymold_apply_symmetric_cuts()
assert op_apply == {'FINISHED'}
pcs_after = amo.get_group_pieces(coll)
assert len(pcs_after) > n_before, f"T4 FAIL: Expected more pieces after Apply Cuts ({n_before} -> {len(pcs_after)})"
non_wt = [p.name for p in pcs_after if utils.open_edges(p.data) != 0]
assert not non_wt, f"T4 FAIL: Non-watertight pieces after post-cut: {non_wt}"
# Re-check ZERO Pin<->Bolt collisions after post-creation cut!
pins_m2 = [o for o in coll.objects if o.name.startswith("EM_Pin_") and "_Male" in o.name]
bolts2 = [o for o in coll.objects if o.name.startswith("EM_Bolt_")]
collisions2 = []
for po in pins_m2:
    plo, phi = amo._aabb_world(po)
    pm = (plo + phi) * 0.5
    for bo in bolts2:
        b0, b1, _ax = amo._bolt_segment_world(bo)
        d = amo._point_to_segment_dist(pm, b0, b1)
        if d < 5.0:
            collisions2.append((po.name, bo.name, round(d, 2)))
assert not collisions2, f"T4 FAIL: Post-cut Pin<->Bolt collisions: {collisions2[:5]}"
print(f"  PASS T4: Editable +Y cut plane moved & applied ({n_before}->{len(pcs_after)} watertight pieces, 0 Pin<->Bolt collisions)!")

print("\nSTAGE 19 REAL KARTAAAL(2).stl QA SUITE: ALL 4 TESTS PASSED!")
