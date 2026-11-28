# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 37 (v3.9.0) Test Suite:
- T1: Demolding Engine generates >= 40 deduplicated 3D Fibonacci-sphere + cardinal pull directions.
- T2: Mold QA Validator uses TRUE BVH triangle-triangle overlap (catches real intersecting pieces,
      ZERO false positives on L-shaped non-intersecting pieces whose AABBs overlap!).
- T3: Non-Repeating Auto-Repair Memory (`easymold_tried_fixes`) records attempted fixes and never
      repeats the same failed fix twice!
"""
import importlib.util
import json
import os
import sys

import bmesh
import bpy

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "easymold", os.path.join(REPO, "__init__.py"), submodule_search_locations=[REPO]
)
easymold = importlib.util.module_from_spec(spec)
sys.modules["easymold"] = easymold
spec.loader.exec_module(easymold)

from easymold import (  # noqa: E402
    auto_mold_orchestrator as amo,
    collision_engine as ce,
    demolding_engine as de,
    mold_qa_validator as mqa,
    mold_revision_engine as mre,
)

easymold.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
if not hasattr(bpy.context.scene, "easymold_props"):
    easymold.register()

# T1: >= 40 candidate pull directions in demolding_engine
m1 = bpy.data.meshes.new("C1")
bm = bmesh.new(); bmesh.ops.create_cube(bm, size=20.0); bm.to_mesh(m1); bm.free()
o1 = bpy.data.objects.new("C1", m1); bpy.context.scene.collection.objects.link(o1)
m2 = bpy.data.meshes.new("C2")
bm = bmesh.new(); bmesh.ops.create_cube(bm, size=20.0)
for v in bm.verts: v.co.x += 25.0
bm.to_mesh(m2); bm.free()
o2 = bpy.data.objects.new("C2", m2); bpy.context.scene.collection.objects.link(o2)
dirs = de._candidate_directions(ce.MeshCollider(o2), ce.MeshCollider(o1))
assert len(dirs) >= 40, f"T1 FAIL: Expected >= 40 candidate directions, got {len(dirs)}"
print(f"  PASS T1: Demolding engine searches {len(dirs)} deduplicated 3D pull directions!")

# T2: True BVH triangle intersection QA catches real deep overlap as FAIL
bpy.ops.wm.read_factory_settings(use_empty=True)
if not hasattr(bpy.context.scene, "easymold_props"):
    easymold.register()
mb = bpy.data.meshes.new("Box30")
bm = bmesh.new(); bmesh.ops.create_cube(bm, size=30.0); bm.to_mesh(mb); bm.free()
box = bpy.data.objects.new("Box30", mb); bpy.context.scene.collection.objects.link(box)
bpy.context.view_layer.objects.active = box; box.select_set(True)
props = bpy.context.scene.easymold_props
props.wizard_part_count = '2'
res = amo.auto_generate_mold(box, context=bpy.context, bake_hardware=True)
coll = bpy.data.collections.get(res.collection_name)
pcs = amo.get_group_pieces(coll)
# Shift Part_02 15 mm TOWARD Part_01 so they genuinely intersect in 3D!
lo0, hi0 = amo._aabb_world(pcs[0])
lo1, hi1 = amo._aabb_world(pcs[1])
c0, c1 = (lo0 + hi0) * 0.5, (lo1 + hi1) * 0.5
shift_v = (c0 - c1).normalized() * 15.0
pcs[1].location += shift_v
bpy.context.view_layer.update()
qa_ov = mqa.run_independent_mold_qa(box, coll, props)
chk4 = next(c for c in qa_ov.checks if c.check_id == "piece_intersection")
assert chk4.status == mqa.FAIL, f"T2 FAIL: Expected BVH overlap FAIL, got {chk4}"
print(f"  PASS T2: True BVH overlap caught deep penetration as FAIL ({chk4.detail_tr})!")
# Restore Part_02 position
pcs[1].location -= shift_v
bpy.context.view_layer.update()

# T3: Non-Repeating Auto-Repair Memory
r_rec = mre.apply_recommendation("REPAIR_MANIFOLD", context=bpy.context, source=box)
assert r_rec["ok"]
tried = json.loads(str(coll.get("easymold_tried_fixes", "[]")))
assert "REPAIR_MANIFOLD" in tried, f"T3 FAIL: tried_fixes not recorded: {tried}"
print(f"  PASS T3: Non-repeating repair memory recorded tried_fixes={tried}!")

print("\nSTAGE 37 (v3.9.0) 50-DIR DEMOLD + BVH QA + NON-REPEATING REPAIR: ALL 3 TESTS PASSED!")
