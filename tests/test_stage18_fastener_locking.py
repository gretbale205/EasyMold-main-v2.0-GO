# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 18 Test Suite — True-Transform Baking, Root-Embedded Anti-Rotation Pins,
Multi-Axis Perimeter Tie-Bolts, and Real test1.blend 36-Piece Fastener Verification."""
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
    mold_boolean_engine as mbe,
    mold_revision_engine as mre,
    utils,
)

easymold.register()


def _reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not hasattr(bpy.context.scene, "easymold_props"):
        easymold.register()


def _make_sphere(name: str, radius=20.0):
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
# T1: Hidden Object True-Transform Guard (fixes Blender 5.3 stale matrix_world=(0,0,0)!)
# ---------------------------------------------------------------------------
print("\n[T1] Hidden Object True-Transform Baking Guard...")
_reset_scene()
# Create a box far from origin: [40..80, 40..80, 40..80]
box_m = utils.box_mesh("OffsetPiece", Vector((40, 40, 40)), Vector((80, 80, 80)))
box_o = bpy.data.objects.new("EM_AutoMold_Part_01", box_m)
bpy.context.scene.collection.objects.link(box_o)

# Create a hidden pin at (80, 60, 60) pointing +X — BEFORE depsgraph update!
m_obj, f_obj = mbe.create_registration_pair(
    "OffsetTest", Vector((80, 60, 60)), Vector((1, 0, 0)),
    shape="CONICAL", base_radius_mm=3.0, tip_radius_mm=1.8, height_mm=4.0, clearance_mm=0.25,
)
m_obj.hide_viewport = True
mod = box_o.modifiers.new(name=m_obj.name, type='BOOLEAN')
mod.operation = 'UNION'
mod.object = m_obj

# _true_matrix_world MUST report (81.8, 60, 60), NEVER (0, 0, 0)!
tmw = amo._true_matrix_world(m_obj)
assert tmw.translation.x > 79.0 and tmw.translation.y > 59.0, f"Stale transform: {tmw.translation}"

n_baked = amo._bake_hardware_into_pieces([box_o])
assert n_baked == 1, f"Expected 1 baked op, got {n_baked}"
lo, hi = amo._aabb_world(box_o)
assert hi.x >= 83.5, f"Male pin was NOT baked onto X=80 face (hi.x={hi.x:.2f}, expected >= 83.5)!"
assert lo.x >= 39.9, f"Pin leaked toward origin (lo.x={lo.x:.2f})!"
assert utils.open_edges(box_o.data) == 0, f"Baked piece not watertight: open_edges={utils.open_edges(box_o.data)}"
print(f"  PASS T1: Hidden pin baked accurately onto X=80 face (hi.x={hi.x:.2f} mm, watertight)!")

# ---------------------------------------------------------------------------
# T2: 3x2x2 Multi-Piece Mold — Automatic Multi-Axis Tie-Bolts + 2-Pin Seam Locking
# ---------------------------------------------------------------------------
print("\n[T2] 3x2x2 Multi-Piece Mold: Automatic Multi-Axis Tie-Bolts & Seam Pins...")
_reset_scene()
sph = _make_sphere("LockTestSphere", radius=18.0)
props = bpy.context.scene.easymold_props
props.wizard_part_count = 'CUSTOM_XYZ'
props.draft_parts_x = 3
props.draft_parts_y = 2
props.draft_parts_z = 2
props.pin_shape = 'CONICAL'
props.margin = 10.0

res = amo.auto_generate_mold(sph, context=bpy.context, bake_hardware=True)
assert res.status in (amo.PASS, amo.WARNING), f"3x2x2 failed: {res.summary_tr}"
coll = bpy.data.collections.get("EM_AutoMold_LockTestSphere")
pcs = amo.get_group_pieces(coll)
assert len(pcs) == 12, f"Expected 12 pieces, got {len(pcs)}"

bolts = [o for o in coll.objects if o.name.startswith("EM_Bolt_")]
pins = [o for o in coll.objects if o.name.startswith("EM_Pin_")]
tie_axes = {o.name.split("_")[2] for o in bolts if o.name.startswith("EM_Bolt_Tie")}
assert len(tie_axes) >= 2, f"Expected multi-axis perimeter tie-bolts, got {tie_axes}"
assert len(pins) >= 24, f"Expected >= 24 pin meshes (12+ pairs across seams), got {len(pins)}"
for p in pcs:
    assert utils.open_edges(p.data) == 0, f"Piece {p.name} not watertight: oe={utils.open_edges(p.data)}"
print(f"  PASS T2: 12 watertight pieces locked with {len(pins)//2} pin pairs & {len(bolts)} bolts (tie axes={sorted(tie_axes)})!")

# ---------------------------------------------------------------------------
# T3: Real test1.blend (36-Piece Eagle Mold) — Full Seam Locking & Watertight Check
# ---------------------------------------------------------------------------
test1_path = os.path.join(REPO, "testmodel", "test1.blend")
if os.path.isfile(test1_path):
    print("\n[T3] Real test1.blend (36-piece KARTAAAL(2)) Full Seam Repair & Locking...")
    bpy.ops.wm.open_mainfile(filepath=test1_path)
    if not hasattr(bpy.context.scene, "easymold_props"):
        easymold.register()
    coll1 = bpy.data.collections.get("EM_AutoMold_KARTAAAL(2)")
    assert coll1 is not None
    pins_before = len([o for o in coll1.objects if o.name.startswith("EM_Pin_")])
    bolts_before = len([o for o in coll1.objects if o.name.startswith("EM_Bolt_")])

    rep = mre.auto_repair_mold(context=bpy.context)
    assert rep["ok"], f"test1.blend repair failed: {rep}"
    pcs1 = amo.get_group_pieces(coll1)
    pins_after = len([o for o in coll1.objects if o.name.startswith("EM_Pin_")])
    bolts_after = len([o for o in coll1.objects if o.name.startswith("EM_Bolt_")])
    tie_axes1 = {o.name.split("_")[2] for o in coll1.objects if o.name.startswith("EM_Bolt_Tie")}
    assert rep["added_pins"] >= 20, f"Expected >= 20 new pins across 36-piece seams (no [:12] cap!), got {rep['added_pins']}"
    assert len(tie_axes1) >= 1 and rep["added_bolts"] >= 5, f"Expected collision-free tie & seam bolts on legacy test1.blend, got tie={tie_axes1}, added={rep['added_bolts']}"
    non_wt = [p.name for p in pcs1 if utils.open_edges(p.data) != 0]
    assert not non_wt, f"Non-watertight pieces after repair: {non_wt}"
    print(
        f"  PASS T3: test1.blend (36 pieces, 0 open edges): "
        f"pins {pins_before//2}->{pins_after//2} pairs (+{rep['added_pins']}), "
        f"bolts {bolts_before}->{bolts_after} (+{rep['added_bolts']}, tie axes={sorted(tie_axes1)})!"
    )
else:
    print("\n[T3] SKIP (testmodel/test1.blend not present)")

print("\nSTAGE 18 FASTENER LOCKING TEST SUITE: ALL TESTS PASSED!")
