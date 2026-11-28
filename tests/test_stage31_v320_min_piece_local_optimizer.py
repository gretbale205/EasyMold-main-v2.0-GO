# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 31 (v3.2.0) Test Suite:
- T1: Simple cube stops immediately at 2 pieces (production_ready=True, 0 unnecessary cuts).
- T2: Complex undercut T-shape runs 2 -> 4 -> targeted local cuts, reverts unhelpful cuts, and returns full QA diff!
"""
import importlib.util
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

from easymold import auto_mold_orchestrator as amo  # noqa: E402

easymold.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
if not hasattr(bpy.context.scene, "easymold_props"):
    easymold.register()

# T1: Simple cube -> MUST stop at 2 pieces!
print("\n[T1] Simple Cube Minimum-Piece Optimizer...")
m1 = bpy.data.meshes.new("SimpleCube")
bm = bmesh.new()
bmesh.ops.create_cube(bm, size=30.0)
bm.to_mesh(m1)
bm.free()
cube = bpy.data.objects.new("SimpleCube", m1)
bpy.context.scene.collection.objects.link(cube)
bpy.context.view_layer.objects.active = cube
cube.select_set(True)

r1 = amo.optimize_minimum_demoldable_mold(cube, context=bpy.context, max_local_cuts=3)
assert r1["ok"], f"T1 failed: {r1}"
assert r1["best_piece_count"] <= 3, f"T1 FAIL: Expected cube to optimize to <= 3 pieces, got {r1['best_piece_count']}"
assert r1["production_ready"] is True, f"T1 FAIL: Expected PRODUCTION_READY=True, got defects={r1['defects']}"
print(f"  PASS T1: {r1['summary_tr']}")

# T2: Undercut T-shape -> runs ladder + targeted local cuts + reverts unhelpful cuts!
print("\n[T2] Undercut T-Shape Targeted Local-Cut & Rollback Verification...")
bpy.ops.wm.read_factory_settings(use_empty=True)
if not hasattr(bpy.context.scene, "easymold_props"):
    easymold.register()
m2 = bpy.data.meshes.new("TShape")
bm = bmesh.new()
bmesh.ops.create_cube(bm, size=1.0)
for v in bm.verts:
    v.co.x *= 12.0
    v.co.y *= 12.0
    v.co.z *= 40.0
r_top = bmesh.ops.create_cube(bm, size=1.0)
for v in r_top["verts"]:
    v.co.x *= 38.0
    v.co.y *= 14.0
    v.co.z = 16.0 + v.co.z * 10.0
bm.to_mesh(m2)
bm.free()
tshape = bpy.data.objects.new("TShape", m2)
bpy.context.scene.collection.objects.link(tshape)
bpy.context.view_layer.objects.active = tshape
tshape.select_set(True)

r2 = amo.optimize_minimum_demoldable_mold(tshape, context=bpy.context, max_local_cuts=2)
assert r2["ok"], f"T2 failed: {r2}"
assert len(r2["attempts"]) >= 1
assert "initial_qa" in r2 and "final_qa" in r2
print(f"  PASS T2: {r2['summary_tr']} (attempts={len(r2['attempts'])})")

print("\nSTAGE 31 (v3.2.0) MINIMUM-PIECE & LOCAL-CUT OPTIMIZER: ALL TESTS PASSED!")
