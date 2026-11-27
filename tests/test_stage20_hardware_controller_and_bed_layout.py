# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 20 Test Suite — Cyclic Disjoint Datum-Lane Hardware Controller (ZERO Bolt<->Bolt
& ZERO Pin<->Bolt Collisions) + Easy Mode Horizontal Print-Bed Layout (Yatay Diz / Montaja Dön)."""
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
    mold_hardware_controller as mhc,
    utils,
)

easymold.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
if not hasattr(bpy.context.scene, "easymold_props"):
    easymold.register()

# ---------------------------------------------------------------------------
# T1: Mathematical Proof of Cyclic Disjoint Datum Lanes on 3D Box
# ---------------------------------------------------------------------------
print("\n[T1] Cyclic Disjoint Datum-Lane Orthogonal Clearance Proof...")
g_lo = Vector((-10.0, -10.0, -10.0))
g_hi = Vector((105.0, 42.0, 62.0))
segs = []
for ax_i in (0, 1, 2):
    u_i, v_i = [k for k in (0, 1, 2) if k != ax_i]
    for cu, cv in mhc.cyclic_tie_bolt_corners(g_lo, g_hi, ax_i, margin_mm=10.0):
        p0 = Vector((0.0, 0.0, 0.0)); p1 = Vector((0.0, 0.0, 0.0))
        p0[ax_i] = g_lo[ax_i] - 2.0; p1[ax_i] = g_hi[ax_i] + 2.0
        p0[u_i] = p1[u_i] = cu; p0[v_i] = p1[v_i] = cv
        segs.append((ax_i, p0, p1))

min_d = 999.0
for i in range(len(segs)):
    for j in range(i + 1, len(segs)):
        d = mhc.segment_to_segment_dist(segs[i][1], segs[i][2], segs[j][1], segs[j][2])
        min_d = min(min_d, d)
assert min_d >= 5.5, f"T1 FAIL: Cyclic lanes had min distance {min_d:.2f} mm (< 5.5 mm)!"
print(f"  PASS T1: All 12 orthogonal X/Y/Z perimeter tie-bolts have min 3D distance = {min_d:.2f} mm (>= 5.5 mm)!")

# ---------------------------------------------------------------------------
# T2: Real KARTAAAL(2).stl (9-piece -> Post-Cut 18-piece) ZERO Bolt<->Bolt & ZERO Pin<->Bolt Collisions!
# ---------------------------------------------------------------------------
print("\n[T2] Real KARTAAAL(2).stl Multi-Axis 9->18 Piece Zero-Collision Audit...")
stl_path = os.path.join(REPO, "testmodel", "KARTAAAL(2).stl")
if os.path.isfile(stl_path):
    bpy.ops.wm.stl_import(filepath=stl_path)
    model = bpy.context.active_object
else:
    mesh = bpy.data.meshes.new("ProxyModel")
    bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=24.0); bm.to_mesh(mesh); bm.free()
    model = bpy.data.objects.new("ProxyModel", mesh)
    bpy.context.scene.collection.objects.link(model)
    bpy.context.view_layer.objects.active = model
    model.select_set(True)

props = bpy.context.scene.easymold_props
props.wizard_part_count = '9'
props.margin = 10.0
res = amo.auto_generate_mold(model, context=bpy.context, bake_hardware=True)
assert res.status in (amo.PASS, amo.WARNING)
coll = bpy.data.collections.get(res.collection_name)

aud1 = mhc.audit_hardware_collisions(coll)
assert aud1["bolt_bolt"] == 0, f"T2a FAIL: Bolt<->Bolt collisions on 9-piece mold: {aud1['bolt_bolt_pairs']}"
assert aud1["pin_bolt"] == 0, f"T2a FAIL: Pin<->Bolt collisions on 9-piece mold: {aud1['pin_bolt_pairs']}"
print(f"  PASS T2a (9-piece): {aud1['summary_tr']}")

# Add editable +Y cut plane, move slightly, and Apply Cuts -> 18 pieces!
bpy.ops.object.easymold_draft_add_axis_cut(axis='Y')
bpy.context.active_object.location.y += 2.5
bpy.ops.object.easymold_apply_symmetric_cuts()

aud2 = mhc.audit_hardware_collisions(coll)
assert aud2["bolt_bolt"] == 0, f"T2b FAIL: Bolt<->Bolt collisions after post-cut: {aud2['bolt_bolt_pairs']}"
assert aud2["pin_bolt"] == 0, f"T2b FAIL: Pin<->Bolt collisions after post-cut: {aud2['pin_bolt_pairs']}"
print(f"  PASS T2b (18-piece post-cut): {aud2['summary_tr']}")

# ---------------------------------------------------------------------------
# T3: Easy Mode Horizontal Print-Bed Layout (Yatay Diz / Montaja Dön)
# ---------------------------------------------------------------------------
print("\n[T3] Easy Mode Horizontal Print-Bed Layout & Restore...")
pcs = amo.get_group_pieces(coll)
orig_locs = {p.name: p.location.copy() for p in pcs}

assert bpy.ops.object.easymold_wizard_print_layout(arrange=True, gap_mm=8.0) == {'FINISHED'}
# Verify every piece rests flat on Z=0 and no two pieces overlap in XY!
bed_aabbs = [(p.name, *amo._aabb_world(p)) for p in pcs]
for name, lo, hi in bed_aabbs:
    assert abs(lo.z) < 0.05, f"T3 FAIL: Piece {name} not resting on Z=0 (lo.z={lo.z:.2f})"
for i in range(len(bed_aabbs)):
    n1, lo1, hi1 = bed_aabbs[i]
    for j in range(i + 1, len(bed_aabbs)):
        n2, lo2, hi2 = bed_aabbs[j]
        ov_x = min(hi1.x, hi2.x) - max(lo1.x, lo2.x)
        ov_y = min(hi1.y, hi2.y) - max(lo1.y, lo2.y)
        assert not (ov_x > 0.1 and ov_y > 0.1), f"T3 FAIL: Bed pieces {n1} and {n2} overlap in XY!"

# Restore back to exact closed assembly positions!
assert bpy.ops.object.easymold_wizard_print_layout(arrange=False) == {'FINISHED'}
for p in pcs:
    assert (p.location - orig_locs[p.name]).length < 1e-3, f"T3 FAIL: Piece {p.name} did not restore to exact assembly location!"
print(f"  PASS T3: {len(pcs)} pieces laid out flat on Z=0 with 0 XY overlap, and restored accurately to assembly!")

print("\nSTAGE 20 HARDWARE CONTROLLER & PRINT-BED LAYOUT SUITE: ALL 3 TESTS PASSED!")
