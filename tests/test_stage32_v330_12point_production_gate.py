# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 32 (v3.3.0) Test Suite:
- Verifies all 12+ mandatory engineering checks (including swept_volume_clearance,
  sealing_audit, cavity_enclosure_3d, manifold_check, wall_thickness, demold_collision,
  assembly_order, pin_matching, bolts_functional, pour_channel_open, vents_open, printer_bed_fit)
  and strict PRODUCTION_READY gate!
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

from easymold import auto_mold_orchestrator as amo, mold_qa_validator as mqa  # noqa: E402

easymold.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
if not hasattr(bpy.context.scene, "easymold_props"):
    easymold.register()

# Create a tapered cylinder (naturally demoldable)
m = bpy.data.meshes.new("TaperedCyl")
bm = bmesh.new()
bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=14.0, radius2=10.0, depth=30.0)
bm.to_mesh(m)
bm.free()
cyl = bpy.data.objects.new("TaperedCyl", m)
bpy.context.scene.collection.objects.link(cyl)
bpy.context.view_layer.objects.active = cyl
cyl.select_set(True)

props = bpy.context.scene.easymold_props
props.wizard_part_count = '2'
props.margin = 10.0
props.use_sealing_groove = True

res = amo.auto_generate_mold(cyl, context=bpy.context, bake_hardware=True)
coll = bpy.data.collections.get(res.collection_name)
qa = mqa.run_independent_mold_qa(cyl, coll, props)

check_ids = {c.check_id for c in qa.checks}
required = {
    "piece_integrity", "manifold_check", "wall_thickness", "piece_intersection",
    "demold_collision", "swept_volume_clearance", "assembly_order", "pin_matching",
    "bolts_functional", "pour_continuous", "vents_open", "sealing_audit",
    "printer_bed_fit", "cavity_enclosure_3d",
}
missing = required - check_ids
assert not missing, f"Missing required QA checks: {missing}"
print(f"  PASS T1: All {len(qa.checks)} checks present (including swept_volume_clearance, sealing_audit, cavity_enclosure_3d)!")

# Negative test: corrupt manifoldness (delete 1 face) -> MUST set production_ready=False!
pcs = amo.get_group_pieces(coll)
bm_bad = bmesh.new()
bm_bad.from_mesh(pcs[0].data)
bm_bad.faces.ensure_lookup_table()
bm_bad.faces.remove(bm_bad.faces[0])
bm_bad.to_mesh(pcs[0].data)
bm_bad.free()
qa_bad = mqa.run_independent_mold_qa(cyl, coll, props)
assert qa_bad.production_ready is False, "Corrupted non-manifold piece MUST set production_ready=False!"
mf_chk = next(c for c in qa_bad.checks if c.check_id == "manifold_check")
assert mf_chk.status == mqa.FAIL
print(f"  PASS T2: Strict PRODUCTION_READY gate blocked corrupted mold ({mf_chk.detail_tr})!")

print("\nSTAGE 32 (v3.3.0) 12-CRITERIA PRODUCTION_READY GATE: ALL TESTS PASSED!")
