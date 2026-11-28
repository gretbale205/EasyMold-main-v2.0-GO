# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 30 (v3.1.0) Test Suite:
- T1: 3D Mold Enclosure QA catches missing quarter block honestly as FAIL (production_ready=False).
- T2: Real 1.35M-face KARTAAAL(2).stl 4-piece mold + post-cut Z has ZERO collapsed/missing quarter blocks,
      ZERO open edges, and cavity_enclosure_3d == PASS!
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
    mold_qa_validator as mqa,
    parting_line_engine as ple,
    symmetric_cut_engine as sce,
    utils,
)

easymold.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
if not hasattr(bpy.context.scene, "easymold_props"):
    easymold.register()

# ---------------------------------------------------------------------------
# T1: Synthetic 4-piece mold -> delete 1 quarter -> cavity_enclosure_3d MUST FAIL!
# ---------------------------------------------------------------------------
print("\n[T1] Missing-Quarter 3D Enclosure QA Negative Test...")
mesh = bpy.data.meshes.new("Box30")
bm = bmesh.new()
bmesh.ops.create_cube(bm, size=30.0)
bm.to_mesh(mesh)
bm.free()
box = bpy.data.objects.new("Box30", mesh)
bpy.context.scene.collection.objects.link(box)
bpy.context.view_layer.objects.active = box
box.select_set(True)

props = bpy.context.scene.easymold_props
props.wizard_part_count = '4'
props.margin = 10.0

res = amo.auto_generate_mold(box, context=bpy.context, bake_hardware=True)
coll = bpy.data.collections.get(res.collection_name)
qa_ok = mqa.run_independent_mold_qa(box, coll, props)
enc_ok = next(c for c in qa_ok.checks if c.check_id == "cavity_enclosure_3d")
assert enc_ok.status == mqa.PASS, f"Expected intact 4-piece mold to pass 3D enclosure, got {enc_ok}"

# Now delete 1 quarter piece to simulate missing quarter bug
pcs = amo.get_group_pieces(coll)
assert len(pcs) == 4
bpy.data.objects.remove(pcs[0], do_unlink=True)
qa_bad = mqa.run_independent_mold_qa(box, coll, props)
enc_bad = next(c for c in qa_bad.checks if c.check_id == "cavity_enclosure_3d")
assert enc_bad.status == mqa.FAIL, f"Expected missing quarter to FAIL cavity_enclosure_3d, got {enc_bad}"
assert qa_bad.production_ready is False, "Missing quarter MUST set production_ready=False!"
print(f"  PASS T1: Missing quarter honestly caught as FAIL ({enc_bad.detail_tr})!")

# ---------------------------------------------------------------------------
# T2: Real KARTAAAL(2).stl (1.35M faces) -> ZERO missing/collapsed quarter blocks!
# ---------------------------------------------------------------------------
stl_path = os.path.join(REPO, "testmodel", "KARTAAAL(2).stl")
if os.path.isfile(stl_path):
    print("\n[T2] Real 1.35M-face KARTAAAL(2).stl Volume-Guard & 0-Missing-Quarter Test...")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not hasattr(bpy.context.scene, "easymold_props"):
        easymold.register()
    bpy.ops.wm.stl_import(filepath=stl_path)
    kartal = bpy.context.active_object
    props = bpy.context.scene.easymold_props
    props.wizard_part_count = '4'
    props.margin = 10.0
    props.use_sealing_groove = True
    props.use_exterior_marks = True
    props.use_nut_pockets = True

    kres = amo.auto_generate_mold(kartal, context=bpy.context, bake_hardware=True)
    kcoll = bpy.data.collections.get(kres.collection_name)
    kpcs = amo.get_group_pieces(kcoll)
    assert len(kpcs) == 4, f"Expected 4 intact pieces, got {len(kpcs)}"
    vols = [utils.mesh_volume(p.data) for p in kpcs]
    min_v = min(vols)
    assert min_v > 15000.0, f"T2 FAIL: Collapsed quarter detected! Piece volumes={vols}"
    non_wt = [p.name for p in kpcs if utils.open_edges(p.data) != 0]
    assert not non_wt, f"T2 FAIL: Non-watertight pieces: {non_wt}"

    kqa = mqa.run_independent_mold_qa(kartal, kcoll, props)
    kenc = next(c for c in kqa.checks if c.check_id == "cavity_enclosure_3d")
    assert kenc.status == mqa.PASS, f"T2 FAIL: KARTAAAL(2) failed 3D enclosure: {kenc}"
    print(f"  PASS T2: KARTAAAL(2) ALL 4 quarters intact (min_vol={min_v/1000:.1f} cm³, 0 open edges, {kenc.detail_tr})!")
else:
    print("  SKIP T2: KARTAAAL(2).stl not present.")

print("\nSTAGE 30 (v3.1.0) BOOLEAN VOLUME GUARD & 3D ENCLOSURE QA: ALL TESTS PASSED!")
