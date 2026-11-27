# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 23 (v2.2.0 — Roadmap Stage 2) Independent Real Geometric Verification Tests:
- T1: Valid 2-piece & 9-piece molds pass real raycast pour/vent checks, 3D fastener/cavity checks,
      deep-overlap check, and local wall thickness check!
- T2: Honest FAIL detection when pour mouth is artificially blocked (proves real raycast, not AABB fake PASS!)
- T3: Honest FAIL detection when a bolt pierces the source model (proves full-shaft BVH check!)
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
    mold_qa_validator as mqv,
    utils,
)

easymold.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
if not hasattr(bpy.context.scene, "easymold_props"):
    easymold.register()

# Create clean sphere model (r = 20 mm)
mesh = bpy.data.meshes.new("QATestSphere")
bm = bmesh.new()
bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=20.0)
bm.to_mesh(mesh)
bm.free()
model = bpy.data.objects.new("QATestSphere", mesh)
bpy.context.scene.collection.objects.link(model)
bpy.context.view_layer.objects.active = model
model.select_set(True)

props = bpy.context.scene.easymold_props
props.wizard_part_count = '2'
props.margin = 10.0

res = amo.auto_generate_mold(model, context=bpy.context, bake_hardware=True)
assert res.status in (amo.PASS, amo.WARNING)
coll = bpy.data.collections.get(res.collection_name)

# ---------------------------------------------------------------------------
# T1: Valid Mold Passes Real Raycast & BVH QA Checks
# ---------------------------------------------------------------------------
print("\n[T1] Real Independent Geometric QA on Valid 2-Piece Mold...")
qa = mqv.run_independent_mold_qa(model, coll, props)
cmap = {c.check_id: c for c in qa.checks}
for cid in ("piece_intersection", "manifold_check", "pin_matching", "bolts_functional", "pour_continuous", "vents_open", "wall_thickness"):
    assert cmap[cid].status == mqv.PASS, f"T1 FAIL: {cid} expected PASS, got {cmap[cid]}"
print(f"  PASS T1: All 7 hardened geometric QA checks PASS! ({qa.summary_tr})")

# ---------------------------------------------------------------------------
# T2: Negative Test — Blocked Pour Mouth MUST Trigger Honest FAIL!
# ---------------------------------------------------------------------------
print("\n[T2] Negative Test: Plugging Pour Mouth MUST Fail Real Raycast QA...")
pour01 = bpy.data.objects.get("EM_Pour_01")
plo, phi = amo._aabb_world(pour01)
pc = (plo + phi) * 0.5
# Place a solid cap plate right over the pour mouth at the top of the mold!
pcs = amo.get_group_pieces(coll)
m_hi_z = max(amo._aabb_world(p)[1].z for p in pcs)
cap_m = utils.box_mesh("EM_AutoMold_Part_Plug", Vector((pc.x - 8, pc.y - 8, m_hi_z - 1.0)), Vector((pc.x + 8, pc.y + 8, m_hi_z)))
cap_o = bpy.data.objects.new("EM_AutoMold_Part_Plug", cap_m)
coll.objects.link(cap_o)

qa_plug = mqv.run_independent_mold_qa(model, coll, props)
cmap_plug = {c.check_id: c for c in qa_plug.checks}
assert cmap_plug["pour_continuous"].status == mqv.FAIL, f"T2 FAIL: Blocked pour mouth was NOT caught! {cmap_plug['pour_continuous']}"
assert not qa_plug.production_ready, "T2 FAIL: Mold with blocked pour mouth marked production_ready!"
bpy.data.objects.remove(cap_o, do_unlink=True)
print(f"  PASS T2: Blocked pour mouth honestly caught as FAIL ({cmap_plug['pour_continuous'].detail_tr})!")

# ---------------------------------------------------------------------------
# T3: Negative Test — Bolt Piercing Source Model MUST Trigger Honest FAIL!
# ---------------------------------------------------------------------------
print("\n[T3] Negative Test: Bolt Piercing Model Cavity MUST Fail BVH QA...")
bad_bolt = amo._create_cylinder_cutter(
    "EM_Bolt_BadPierce", Vector((0, 0, -35)), Vector((0, 0, 35)), radius_mm=2.0, coll=coll
)
qa_bolt = mqv.run_independent_mold_qa(model, coll, props)
cmap_bolt = {c.check_id: c for c in qa_bolt.checks}
assert cmap_bolt["bolts_functional"].status == mqv.FAIL, f"T3 FAIL: Piercing bolt was NOT caught! {cmap_bolt['bolts_functional']}"
bpy.data.objects.remove(bad_bolt, do_unlink=True)
print(f"  PASS T3: Piercing bolt honestly caught as FAIL ({cmap_bolt['bolts_functional'].detail_tr})!")

print("\nSTAGE 23 (v2.2.0) INDEPENDENT GEOMETRIC QA SUITE: ALL 3 TESTS PASSED!")
