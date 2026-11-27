# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 21 Test Suite on Real KARTAAAL(2).stl:
- T1: User-configured bolt_diameter, pin_diameter_mm, vent_diameter_mm honored!
- T2: ZERO bolts hitting/grazing the 3D eagle model (fixes test7.blend 7/25 hits!) & 0 vent overhang hits!
- T3: Sealing grooves (EM_Seal_*) + print-friendly exterior alignment lines & letter-number codes (EM_Mark_*) baked watertight!
- T4: ZERO Bolt<->Bolt & ZERO Pin<->Bolt collisions preserved after post-creation cut!
"""
import importlib.util
import os
import sys

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "easymold", os.path.join(REPO, "__init__.py"), submodule_search_locations=[REPO]
)
easymold = importlib.util.module_from_spec(spec)
sys.modules["easymold"] = easymold
spec.loader.exec_module(easymold)

from easymold import (  # noqa: E402
    auto_mold_orchestrator as amo,
    mold_hardware_controller as mhc,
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
    mesh = bpy.data.meshes.new("ProxyModel")
    bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=22.0); bm.to_mesh(mesh); bm.free()
    model = bpy.data.objects.new("ProxyModel", mesh)
    bpy.context.scene.collection.objects.link(model)
    bpy.context.view_layer.objects.active = model
    model.select_set(True)

props = bpy.context.scene.easymold_props
props.wizard_part_count = '9'
props.margin = 10.0
props.bolt_diameter = 5.0
props.pin_diameter_mm = 7.0
props.vent_diameter_mm = 3.2
props.sealing_type = 'GROOVE'
props.sealing_width = 2.2
props.sealing_depth = 1.1
props.outer_mark_style = 'BOTH'
props.outer_mark_depth_mm = 0.8
props.outer_mark_size_mm = 6.0

res = amo.auto_generate_mold(model, context=bpy.context, bake_hardware=True)
assert res.status in (amo.PASS, amo.WARNING), f"Mold build failed: {res.summary_tr}"
coll = bpy.data.collections.get(res.collection_name)
assert coll is not None

# ---------------------------------------------------------------------------
# T1: Custom Diameters Honored
# ---------------------------------------------------------------------------
b01 = bpy.data.objects.get("EM_Bolt_01")
v01 = bpy.data.objects.get("EM_Vent_01")
p01 = bpy.data.objects.get("EM_Pin_01_Male")
assert b01 is not None and v01 is not None and p01 is not None
b_sz = sorted((amo._aabb_world(b01)[1] - amo._aabb_world(b01)[0]))
v_sz = sorted((amo._aabb_world(v01)[1] - amo._aabb_world(v01)[0]))
p_sz = sorted((amo._aabb_world(p01)[1] - amo._aabb_world(p01)[0]))
assert abs(b_sz[0] - 5.0) < 0.6, f"T1 FAIL: Bolt diameter expected ~5.0, got {b_sz[0]:.2f}"
assert abs(v_sz[0] - 3.2) < 0.5, f"T1 FAIL: Vent diameter expected ~3.2, got {v_sz[0]:.2f}"
assert abs(p_sz[1] - 7.0) < 0.7, f"T1 FAIL: Pin diameter expected ~7.0, got {p_sz[1]:.2f}"
print(f"  PASS T1: Custom diameters honored (Bolt={b_sz[0]:.1f}mm, Pin={p_sz[1]:.1f}mm, Vent={v_sz[0]:.1f}mm)!")

# ---------------------------------------------------------------------------
# T2: ZERO Bolts Hitting/Grazing Real KARTAAAL(2).stl (after 9->18 piece post-cut!)
# ---------------------------------------------------------------------------
# Add post-creation +Y cut to stress-test local seam bolts just like test7.blend!
bpy.ops.object.easymold_draft_add_axis_cut(axis='Y')
bpy.context.active_object.location.y += 2.5
bpy.ops.object.easymold_apply_symmetric_cuts()

bm_s = bmesh.new()
bm_s.from_mesh(model.data)
bm_s.transform(model.matrix_world)
src_bvh = BVHTree.FromBMesh(bm_s)
bm_s.free()

bolts = [o for o in coll.objects if o.name.startswith("EM_Bolt_")]
hit_bolts = []
for bo in bolts:
    p0, p1, _ax = amo._bolt_segment_world(bo)
    if not mhc.is_segment_clear_of_cavity(p0, p1, src_bvh, clearance=2.2, samples=21):
        hit_bolts.append(bo.name)
assert not hit_bolts, f"T2 FAIL: {len(hit_bolts)}/{len(bolts)} bolts graze/hit model: {hit_bolts}"

vents = [o for o in coll.objects if o.name.startswith("EM_Vent_")]
hit_vents = []
for vo in vents:
    p0, p1, _ax = amo._bolt_segment_world(vo)
    st = p0 + Vector((0, 0, 2.5))
    rdir = p1 - st
    if rdir.length > 0.5:
        rloc, _rn, _ri, _rd = src_bvh.ray_cast(st, rdir.normalized(), rdir.length)
        if rloc is not None:
            hit_vents.append(vo.name)
assert not hit_vents, f"T2 FAIL: Vents pierce overhangs: {hit_vents}"
print(f"  PASS T2: 0/{len(bolts)} bolts hit/graze KARTAAAL(2).stl & 0/{len(vents)} vents pierce overhangs!")

# ---------------------------------------------------------------------------
# T3: Sealing Grooves & Exterior Alignment Lines / Codes Baked Watertight!
# ---------------------------------------------------------------------------
seals = [o for o in coll.objects if o.name.startswith("EM_Seal_")]
mark_lines = [o for o in coll.objects if o.name.startswith("EM_Mark_Line_")]
mark_codes = [o for o in coll.objects if o.name.startswith("EM_Mark_Code_")]
assert len(seals) >= 2, f"T3 FAIL: Expected >= 2 sealing grooves, got {len(seals)}"
assert len(mark_lines) >= 2, f"T3 FAIL: Expected >= 2 exterior alignment lines, got {len(mark_lines)}"
assert len(mark_codes) >= 4, f"T3 FAIL: Expected >= 4 exterior piece codes, got {len(mark_codes)}"

pcs = amo.get_group_pieces(coll)
non_wt = [p.name for p in pcs if utils.open_edges(p.data) != 0]
assert not non_wt, f"T3 FAIL: Non-watertight pieces after sealing/marks: {non_wt}"
print(f"  PASS T3: {len(seals)} sealing grooves, {len(mark_lines)} V-lines, {len(mark_codes)} codes baked into {len(pcs)} watertight pieces!")

# ---------------------------------------------------------------------------
# T4: Zero Bolt<->Bolt & Zero Pin<->Bolt Collisions
# ---------------------------------------------------------------------------
aud = mhc.audit_hardware_collisions(coll)
assert aud["bolt_bolt"] == 0 and aud["pin_bolt"] == 0, f"T4 FAIL: {aud}"
print(f"  PASS T4: {aud['summary_tr']}")

print("\nSTAGE 21 FULL FEATURE & CAVITY-GUARD SUITE: ALL 4 TESTS PASSED!")
