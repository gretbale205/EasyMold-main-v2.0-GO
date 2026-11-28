# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 27 (v2.6.0) Anti-Fragmentation Sliver Merging & Version Snapshot Pruning Tests."""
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
    mold_revision_engine as mre,
    parting_line_engine as ple,
    symmetric_cut_engine as sce,
    utils,
)

easymold.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
if not hasattr(bpy.context.scene, "easymold_props"):
    easymold.register()

mesh = bpy.data.meshes.new("SliverTestBox")
bm = bmesh.new()
bmesh.ops.create_cube(bm, size=40.0)
bm.to_mesh(mesh)
bm.free()
model = bpy.data.objects.new("SliverTestBox", mesh)
bpy.context.scene.collection.objects.link(model)
bpy.context.view_layer.objects.active = model
model.select_set(True)

props = bpy.context.scene.easymold_props
props.wizard_part_count = '2'
props.margin = 10.0
props.merge_sliver_pct = 3.0

res = amo.auto_generate_mold(model, context=bpy.context, bake_hardware=True)
assert res.status in (amo.PASS, amo.WARNING)
coll = bpy.data.collections.get(res.collection_name)

# T1: Deliberately slice off a thin 4mm sliver near the edge -> MUST auto-merge back into neighbor!
planes = [ple.CutPlaneSpec(origin=Vector((0.0, 0.0, 26.0)), normal=Vector((0, 0, 1)), label="ThinSliverZ")]
cres = sce.apply_plane_specs_to_mold(planes, context=bpy.context, source=model, sync_hardware=False)
assert cres["ok"]
assert cres["merged_slivers"] >= 2, f"T1 FAIL: Expected >= 2 thin 4mm slivers merged, got {cres}"
pcs = amo.get_group_pieces(coll)
assert len(pcs) == 2, f"T1 FAIL: Expected 2 clean pieces after sliver merge, got {len(pcs)}"
for p in pcs:
    assert utils.open_edges(p.data) == 0, f"T1 FAIL: Piece {p.name} open edges after merge!"
print(f"  PASS T1: Auto-merged {cres['merged_slivers']} thin 4mm slivers -> {len(pcs)} watertight pieces!")

# T2: Version Snapshot Pruning (never accumulate > 2 EM_Version_* collections!)
for i in range(5):
    coll["easymold_version"] = i + 1
    mre.save_mold_version(coll, label=f"test_{i}")
vers = mre.list_mold_versions(coll)
assert len(vers) <= 2, f"T2 FAIL: Expected <= 2 pruned version snapshots, got {vers}"
print(f"  PASS T2: Version pruning kept only latest {len(vers)} snapshots ({vers}) — zero 584MB .blend bloat!")

print("\nSTAGE 27 (v2.6.0) ANTI-FRAGMENTATION & PRUNING SUITE: ALL 2 TESTS PASSED!")
