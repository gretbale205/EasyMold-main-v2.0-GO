# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 24 (v2.3.0 — Roadmap Stage 3) Smart Cores & Critical-FAIL Disqualification Tests."""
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
    mold_benchmark_suite as mbs,
    utils,
)

easymold.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
if not hasattr(bpy.context.scene, "easymold_props"):
    easymold.register()

# T1: Multi-island mesh -> detached island MUST produce a real CAVITY-CARVED watertight core!
mesh = bpy.data.meshes.new("TwoIslandModel")
bm = bmesh.new()
bmesh.ops.create_cube(bm, size=24.0)
ret = bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=12, radius=7.0)
for v in ret["verts"]:
    v.co.x += 26.0  # Detached > 5mm from main cube -> separate core!
bm.to_mesh(mesh)
bm.free()
model = bpy.data.objects.new("TwoIslandModel", mesh)
bpy.context.scene.collection.objects.link(model)
bpy.context.view_layer.objects.active = model
model.select_set(True)

res = amo.auto_generate_mold(model, context=bpy.context, bake_hardware=True)
assert res.status in (amo.PASS, amo.WARNING)
assert len(res.core_piece_names) >= 1, f"T1 FAIL: Expected >= 1 core piece, got {res.core_piece_names}"
core = bpy.data.objects.get(res.core_piece_names[0])
assert core is not None
assert core.get("easymold_core_carved") is True, "T1 FAIL: Core was NOT cavity-carved!"
assert utils.open_edges(core.data) == 0, f"T1 FAIL: Carved core has open edges: {utils.open_edges(core.data)}"
clo, chi = amo._aabb_world(core)
csz = chi - clo
bbox_vol = csz.x * csz.y * csz.z
core_vol = utils.mesh_volume(core.data)
assert core_vol < bbox_vol * 0.96, f"T1 FAIL: Core volume ({core_vol:.1f}) not carved below bbox ({bbox_vol:.1f})!"
print(f"  PASS T1: Carved watertight core {core.name} (vol={core_vol:.1f} < bbox={bbox_vol:.1f}, open=0)!")

# T2: Top-3 Candidate Selection ranks production_ready / fewest-fail winner #1 cleanly!
t3 = mbs.build_top_3_candidates(model, context=bpy.context)
assert t3["ok"] and len(t3["top3"]) == 3
assert t3["winner_id"] == t3["top3"][0]["candidate_id"]
# Verify sorting invariant: rank 1 has >= production_ready and <= fail_count of rank 2
r0, r1 = t3["top3"][0], t3["top3"][1]
assert (int(r0["production_ready"]), -r0["fail_count"]) >= (int(r1["production_ready"]), -r1["fail_count"])
print(f"  PASS T2: Top-3 strict winner selection verified ({t3['summary_tr']})!")

print("\nSTAGE 24 (v2.3.0) SMART CORES & SELECTION SUITE: ALL 2 TESTS PASSED!")
