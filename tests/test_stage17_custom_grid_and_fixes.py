# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 17 Test Suite — Başlıksız.blend Root-Cause Fixes, Custom X×Y×Z Draft Grid,
Draft-to-Mold Harmony, and Post-Creation Cut + Auto Pin/Bolt Sync."""
import importlib.util
import os
import sys
import time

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
    utils,
    wireframe_draft_engine,
)

easymold.register()


def _reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not hasattr(bpy.context.scene, "easymold_props"):
        easymold.register()


def _make_box_model(name: str, dims=(60.0, 40.0, 50.0)):
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= dims[0]
        v.co.y *= dims[1]
        v.co.z *= dims[2]
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    return obj


def _make_sphere_model(name: str, radius=24.0):
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=radius)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    return obj


# ---------------------------------------------------------------------------
# T1: Başlıksız.blend Fault #1 — Selecting EM_Draft_LiveCut_Z and clicking Build
#     MUST resolve real source model, NEVER build a mold of the flat cut plane!
# ---------------------------------------------------------------------------
print("\n[T1] Fault #1 Guard: Confirm Build while Draft LiveCut plane is active...")
_reset_scene()
eagle = _make_sphere_model("TestEagle", radius=22.0)
props = bpy.context.scene.easymold_props
props.wizard_part_count = '2'
props.margin = 10.0

dres = wireframe_draft_engine.create_mold_draft_wireframe(eagle, context=bpy.context)
assert dres["ok"], f"Draft creation failed: {dres}"

lres = wireframe_draft_engine.add_live_draft_cut(axis="Z", source=eagle, context=bpy.context)
assert lres["ok"] and lres["mode"] == "DRAFT", f"Live Z cut failed: {lres}"
cut_plane_obj = bpy.data.objects.get(lres["object"])
assert cut_plane_obj is not None
# Simulate user selecting and moving the live cut plane by +6mm in Z!
cut_plane_obj.location.z += 6.0
bpy.context.view_layer.objects.active = cut_plane_obj

# Now click "3. Kalıbı Oluştur" while cut_plane_obj is STILL active!
op_res = bpy.ops.object.easymold_confirm_build_mold()
assert op_res == {'FINISHED'}, f"Operator failed: {op_res}"

bad_colls = [c.name for c in bpy.data.collections if "LiveCut" in c.name]
assert not bad_colls, f"BUG REGRESSION: Built mold of LiveCut plane! {bad_colls}"

good_coll = bpy.data.collections.get("EM_AutoMold_TestEagle")
assert good_coll is not None, "Expected EM_AutoMold_TestEagle collection!"
pieces_t1 = amo.get_group_pieces(good_coll)
assert len(pieces_t1) >= 4, f"Expected >= 4 pieces (2 base + Z live cut), got {len(pieces_t1)}"
for p in pieces_t1:
    oe = utils.open_edges(p.data)
    assert oe == 0, f"T1 piece {p.name} has open edges: {oe}"
print(f"  PASS T1: Built real mold EM_AutoMold_TestEagle ({len(pieces_t1)} watertight pieces) even with LiveCut active!")

# ---------------------------------------------------------------------------
# T2: Başlıksız.blend Fault #2 — 9-Piece Mold Bolt Baking MUST NOT bloat piece AABB!
# ---------------------------------------------------------------------------
print("\n[T2] Fault #2 Guard: 9-piece mold with baked bolts has ZERO AABB bloat...")
_reset_scene()
box = _make_box_model("EagleBox", dims=(90.0, 40.0, 60.0))
props = bpy.context.scene.easymold_props
props.wizard_part_count = '9'
props.margin = 10.0

res9 = amo.auto_generate_mold(box, context=bpy.context, bake_hardware=True)
assert res9.status in (amo.PASS, amo.WARNING), f"9-piece failed: {res9.summary_tr}"
coll9 = bpy.data.collections.get("EM_AutoMold_EagleBox")
assert coll9 is not None
pcs9 = amo.get_group_pieces(coll9)
assert len(pcs9) == 9, f"Expected 9 pieces, got {len(pcs9)}"
# Expected max width of any 1/3 X-slice of (90 + 20 = 110 mm) is ~37 mm (with pin tolerance <= 46 mm; NEVER 110 mm!)
for p in pcs9:
    lo, hi = amo._aabb_world(p)
    w_x = hi.x - lo.x
    oe = utils.open_edges(p.data)
    assert w_x < 55.0, f"T2 BLOAT DETECTED on {p.name}: width_x={w_x:.1f} mm (should be ~37 mm)!"
    assert oe == 0, f"T2 non-watertight piece {p.name}: open_edges={oe}"
print(f"  PASS T2: All 9 pieces watertight with exact tier widths (max_w={max((amo._aabb_world(p)[1].x - amo._aabb_world(p)[0].x) for p in pcs9):.1f} mm)!")

# ---------------------------------------------------------------------------
# T3: Custom X×Y×Z Draft Grid (9×8×3 Wireframe Preview + 3×2×2 Real Build)
# ---------------------------------------------------------------------------
print("\n[T3] Custom X×Y×Z Draft Grid (9×8×3 preview + 3×2×2 real build)...")
_reset_scene()
model3 = _make_box_model("GridModel", dims=(80.0, 60.0, 45.0))
props = bpy.context.scene.easymold_props
props.wizard_part_count = 'CUSTOM_XYZ'
props.draft_parts_x = 9
props.draft_parts_y = 8
props.draft_parts_z = 3
props.margin = 10.0

t0 = time.perf_counter()
d983 = wireframe_draft_engine.create_mold_draft_wireframe(model3, context=bpy.context)
dt = time.perf_counter() - t0
assert d983["ok"], f"9x8x3 draft failed: {d983}"
assert d983["grid_planes"] == (9 - 1) + (8 - 1) + (3 - 1) == 17, f"Expected 17 grid planes, got {d983['grid_planes']}"
assert dt < 5.0, f"9x8x3 wireframe draft too slow: {dt:.2f}s"
print(f"  PASS T3a: 9×8×3 wireframe draft created {d983['grid_planes']} grid planes in {dt:.3f}s!")

# Now build a 3×2×2 = 12-piece real mold from draft!
props.draft_parts_x = 3
props.draft_parts_y = 2
props.draft_parts_z = 2
d322 = wireframe_draft_engine.create_mold_draft_wireframe(model3, context=bpy.context)
assert d322["ok"] and d322["grid_planes"] == 4, f"3x2x2 draft failed: {d322}"
res322 = wireframe_draft_engine.confirm_draft_and_build_mold(model3, context=bpy.context)
assert res322.status in (amo.PASS, amo.WARNING), f"3x2x2 build failed: {res322.summary_tr}"
coll322 = bpy.data.collections.get("EM_AutoMold_GridModel")
pcs322 = amo.get_group_pieces(coll322)
assert len(pcs322) == 12, f"Expected 12 pieces (3×2×2), got {len(pcs322)}"
for p in pcs322:
    assert utils.open_edges(p.data) == 0, f"T3b piece {p.name} open_edges={utils.open_edges(p.data)}"
print(f"  PASS T3b: 3×2×2 custom grid built {len(pcs322)} watertight mold pieces!")

# ---------------------------------------------------------------------------
# T4: Post-Creation Re-Cut + Automatic Pin (SPHERE) & Bolt Sync
# ---------------------------------------------------------------------------
print("\n[T4] Post-Creation Re-Cut + Auto Pin & Bolt Sync...")
_reset_scene()
model4 = _make_sphere_model("PostCutModel", radius=22.0)
props = bpy.context.scene.easymold_props
props.wizard_part_count = '2'
props.pin_shape = 'SPHERE'
props.margin = 10.0

res4 = amo.auto_generate_mold(model4, context=bpy.context, bake_hardware=True)
assert res4.status in (amo.PASS, amo.WARNING)
coll4 = bpy.data.collections.get("EM_AutoMold_PostCutModel")
pins_before = len([o for o in coll4.objects if o.name.startswith("EM_Pin_")])
bolts_before = len([o for o in coll4.objects if o.name.startswith("EM_Bolt_")])
pcs_before = len(amo.get_group_pieces(coll4))

# Now add an editable post-creation Z cut plane, position it, and click Apply Cuts!
op4 = bpy.ops.object.easymold_draft_add_axis_cut(axis='Z')
assert op4 == {'FINISHED'}
assert bpy.context.active_object is not None and bpy.context.active_object.name.startswith("EM_CutTool_")
op4_apply = bpy.ops.object.easymold_apply_symmetric_cuts()
assert op4_apply == {'FINISHED'}

pcs_after = amo.get_group_pieces(coll4)
pins_after = len([o for o in coll4.objects if o.name.startswith("EM_Pin_")])
bolts_after = len([o for o in coll4.objects if o.name.startswith("EM_Bolt_")])
assert len(pcs_after) > pcs_before, f"Expected piece count to increase ({pcs_before} -> {len(pcs_after)})"
assert pins_after > pins_before, f"Expected new alignment pins on new seam ({pins_before} -> {pins_after})"
assert bolts_after >= bolts_before, f"Expected bolts checked/added ({bolts_before} -> {bolts_after})"
for p in pcs_after:
    assert utils.open_edges(p.data) == 0, f"T4 piece {p.name} open_edges={utils.open_edges(p.data)}"
print(
    f"  PASS T4: Post-creation Z cut split {pcs_before}->{len(pcs_after)} watertight pieces, "
    f"pins {pins_before}->{pins_after}, bolts {bolts_before}->{bolts_after}!"
)

print("\nSTAGE 17 TEST SUITE: ALL 4 TESTS PASSED!")
