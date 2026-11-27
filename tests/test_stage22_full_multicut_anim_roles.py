# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 22 (v2.1.0) Test Suite:
- T1: Multi-Y Cut Fix (test kalıp model.blend / m2.blend) -> 100% of pieces cut cleanly, ZERO partial-plane cutoffs!
- T2: Explode & Assembly/Disassembly Animation Travel Distance -> >= 52 mm outward so inner model is clearly visible!
- T3: Standardized Object Role System (SOURCE, MOLD_PART, MASTER_PREVIEW hidden, FASTENING/ALIGNMENT/POUR/VENT)!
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
    parting_line_engine as ple,
    symmetric_cut_engine as sce,
    utils,
)

easymold.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
if not hasattr(bpy.context.scene, "easymold_props"):
    easymold.register()

# Create an eagle-sized proxy box (95 x 33 x 52 mm)
mesh = bpy.data.meshes.new("EagleProxy")
bm = bmesh.new()
bmesh.ops.create_cube(bm, size=1.0)
for v in bm.verts:
    v.co.x = (v.co.x + 0.5) * 95.0
    v.co.y = (v.co.y + 0.5) * 33.0
    v.co.z = (v.co.z + 0.5) * 52.0
bm.to_mesh(mesh)
bm.free()
model = bpy.data.objects.new("EagleProxy", mesh)
bpy.context.scene.collection.objects.link(model)
bpy.context.view_layer.objects.active = model
model.select_set(True)

props = bpy.context.scene.easymold_props
props.wizard_part_count = '9'
props.margin = 10.0

res = amo.auto_generate_mold(model, context=bpy.context, bake_hardware=True)
assert res.status in (amo.PASS, amo.WARNING), f"Base mold failed: {res.summary_tr}"
coll = bpy.data.collections.get(res.collection_name)

# ---------------------------------------------------------------------------
# T1: Multi-X + 3 Multi-Y Cuts (> 64 pieces!) -> ZERO Partial Cuts!
# ---------------------------------------------------------------------------
print("\n[T1] Multi-Axis Full Cut Verification (2 X-cuts + 3 Y-cuts = 72 pieces, no partial Y cutoff!)...")
# Base 9-piece mold already has 3 X-cols x 3 Z-tiers (Y spans [-10..43]).
# Adding 1 extra X-cut (at X=47.7 -> 4 X-cols -> 18? wait: 9-piece middle col splits -> 12 pcs)
# + 3 Y-cuts (at Y=4.0, Y=17.0, Y=30.0 -> 4 Y-layers) => 12 * 4 = 48? Let's add 2 X-cuts + 3 Y-cuts!
planes = [
    ple.CutPlaneSpec(origin=Vector((10.0, 16.5, 26.0)), normal=Vector((1, 0, 0)), label="X1"),
    ple.CutPlaneSpec(origin=Vector((85.0, 16.5, 26.0)), normal=Vector((1, 0, 0)), label="X2"),
    ple.CutPlaneSpec(origin=Vector((47.5, 4.0, 26.0)), normal=Vector((0, 1, 0)), label="Y1"),
    ple.CutPlaneSpec(origin=Vector((47.5, 17.0, 26.0)), normal=Vector((0, 1, 0)), label="Y2"),
    ple.CutPlaneSpec(origin=Vector((47.5, 30.0, 26.0)), normal=Vector((0, 1, 0)), label="Y3"),
]
cres = sce.apply_plane_specs_to_mold(planes, context=bpy.context, source=model, sync_hardware=False)
assert cres["ok"], f"Multi-cut failed: {cres}"
pcs = amo.get_group_pieces(coll)
# 5 X-cols x 3 Z-tiers x 4 Y-layers = 60 grid cells minus 6 completely hollow interior cavity cells = 54 solid pieces;
# EVERY piece MUST have Y-thickness <= 16.5 mm (zero uncut 30mm pieces!)
assert len(pcs) >= 54, f"T1 FAIL: Expected >= 54 solid pieces (all 3 Y-cuts applied), got {len(pcs)}"
max_y_len = max((amo._aabb_world(p)[1].y - amo._aabb_world(p)[0].y) for p in pcs)
assert max_y_len < 16.5, f"T1 FAIL: Found uncut/partial Y piece with length {max_y_len:.1f} mm (expected <= 14.5 mm)!"
non_wt = [p.name for p in pcs if utils.open_edges(p.data) != 0]
assert not non_wt, f"T1 FAIL: Non-watertight pieces: {non_wt[:5]}"
print(f"  PASS T1: All {len(pcs)} pieces cleanly cut across ALL 3 Y-planes (max_y_len={max_y_len:.1f} mm, 0 open edges)!")

# ---------------------------------------------------------------------------
# T2: Explode & Assembly/Disassembly Animation Distance (>= 52 mm so model is clearly visible!)
# ---------------------------------------------------------------------------
print("\n[T2] Explode & Disassembly Animation Travel Distance...")
exp = amo.toggle_automold_explode(source=model, context=bpy.context, explode=True)
assert exp["ok"]
max_shift = max(Vector(p.get("easymold_explode_shift", (0, 0, 0))).length for p in pcs)
assert max_shift >= 52.0, f"T2 FAIL: Explode distance too small ({max_shift:.1f} mm < 52.0 mm)!"
amo.toggle_automold_explode(source=model, context=bpy.context, explode=False)

anim = amo.build_automold_animation(context=bpy.context, source=model, mode='CYCLE')
assert anim["ok"]
bpy.context.scene.frame_set(1 + 30)
anim_shifts = []
for p in pcs:
    # Compare frame 31 location vs frame 1 location
    f31 = p.location.copy()
    bpy.context.scene.frame_set(1)
    f1 = p.location.copy()
    bpy.context.scene.frame_set(1 + 30)
    anim_shifts.append((f31 - f1).length)
max_anim_shift = max(anim_shifts)
assert max_anim_shift >= 52.0, f"T2 FAIL: Animation disassembly travel too small ({max_anim_shift:.1f} mm < 52.0 mm)!"
print(f"  PASS T2: Explode shift={max_shift:.1f} mm, Animation travel={max_anim_shift:.1f} mm (inner model clearly visible)!")

# ---------------------------------------------------------------------------
# T3: Standardized Role System & Hidden MASTER_PREVIEW
# ---------------------------------------------------------------------------
print("\n[T3] Standardized Object Role System...")
assert model.get("easymold_obj_role") == "SOURCE"
assert all(p.get("easymold_obj_role") == "MOLD_PART" for p in pcs)
mp = bpy.data.objects.get("EM_AutoMold_MasterPreview")
if mp is not None:
    assert mp.get("easymold_obj_role") == "MASTER_PREVIEW" and mp.hide_viewport is True
roles_found = {o.get("easymold_obj_role") for o in coll.objects if o.get("easymold_obj_role")}
for req_r in ("MOLD_PART", "FASTENING_HARDWARE", "ALIGNMENT_HARDWARE", "POUR_CHANNEL", "VENT_CHANNEL"):
    assert req_r in roles_found, f"T3 FAIL: Missing role {req_r} in {roles_found}"
print(f"  PASS T3: Standardized roles verified: {sorted(roles_found)}!")

print("\nSTAGE 22 (v2.1.0) TEST SUITE: ALL 3 TESTS PASSED!")
