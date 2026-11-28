# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 28 (v2.7.0) Isolated Subprocess Benchmark (Zero Scene Wipe!) & Clickable Apply Recommendation Tests."""
import importlib.util
import os
import shutil
import sys
import tempfile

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
    mold_benchmark_suite as mbs,
)

easymold.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
if not hasattr(bpy.context.scene, "easymold_props"):
    easymold.register()

# Create a user sentinel object in the main scene to prove subprocess benchmark NEVER wipes user scene!
mesh = bpy.data.meshes.new("UserSentinelModel")
bm = bmesh.new()
bmesh.ops.create_cube(bm, size=36.0)
bm.to_mesh(mesh)
bm.free()
sentinel = bpy.data.objects.new("UserSentinelModel", mesh)
bpy.context.scene.collection.objects.link(sentinel)
bpy.context.view_layer.objects.active = sentinel
sentinel.select_set(True)

# T1: Run 3 benchmark models in ISOLATED child Blender processes -> main scene MUST remain intact!
out_dir = tempfile.mkdtemp(prefix="easymold_subproc_bench_")
try:
    summary = mbs.run_benchmark_suite(
        output_dir=out_dir, count=3, save_blend=False, export_stl=False, isolated_subprocesses=True, per_model_timeout_sec=90
    )
    assert summary["total_models"] == 3, f"T1 FAIL: Expected 3 models, got {summary}"
    assert "UserSentinelModel" in bpy.data.objects, "T1 FAIL: Benchmark WIPED the user's active scene!"
    crashed = [r for r in summary["results"] if r.get("qa_status") in ("CRASHED", "TIMEOUT")]
    assert not crashed, f"T1 FAIL: Subprocess models crashed/timed out: {crashed}"
    print(f"  PASS T1: 3 isolated subprocess benchmarks finished cleanly ({summary['total_elapsed_sec']}s) with UserSentinelModel intact!")
finally:
    shutil.rmtree(out_dir, ignore_errors=True)

# T2: Usability Test -> Produces Actionable Recommendation -> Clickable "Öneriyi Uygula" Executes Cleanly!
props = bpy.context.scene.easymold_props
props.wizard_part_count = '9'
props.max_mold_parts = 4  # Force REDUCE_PART_COUNT recommendation on 9-piece mold!
res = amo.auto_generate_mold(sentinel, context=bpy.context, bake_hardware=True)
assert res.status in (amo.PASS, amo.WARNING)

assert bpy.ops.object.easymold_usability_test() == {'FINISHED'}
rec_act = bpy.context.scene.easymold_wizard_rec_action
assert rec_act == "REDUCE_PART_COUNT", f"T2 FAIL: Expected REDUCE_PART_COUNT recommendation, got {rec_act!r}"

assert bpy.ops.object.easymold_apply_recommendation() == {'FINISHED'}
assert bpy.context.scene.easymold_wizard_rec_action == "", "T2 FAIL: Recommendation action should clear after apply!"
coll = bpy.data.collections.get(res.collection_name)
pcs_after = amo.get_group_pieces(coll)
assert len(pcs_after) < 9, f"T2 FAIL: REDUCE_PART_COUNT did not reduce pieces (still {len(pcs_after)})!"
print(f"  PASS T2: Clickable Apply Recommendation executed {rec_act} (9 -> {len(pcs_after)} pieces) cleanly!")

print("\nSTAGE 28 (v2.7.0) SUBPROCESS BENCHMARK & APPLY-REC SUITE: ALL 2 TESTS PASSED!")
