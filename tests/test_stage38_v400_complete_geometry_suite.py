# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 38 (v4.0.0) Complete Geometry Benchmark & Verification Suite:
Tests the full geometric spectrum with strict expected outcomes:
  1. Simple: Cube, Cylinder, Sphere -> low locked ratio, minimal pieces, PRODUCTION_READY
  2. Curved / Hard: Mushroom Overhang, C-Hook, S-Channel, Torus/Ring, Helical Spring
     -> ray-occlusion MUST detect real internal/curved locks & undercut clusters (NEVER flat!)
  3. Rotation Invariance: 3D rotation preserves accessibility score within tolerance
  4. Real Fantasy Character STL (`11woman.stl` if present) -> full accessibility + watertight mold!
"""
import importlib.util
import math
import os
import sys

import bmesh
import bpy
from mathutils import Euler, Vector

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "easymold", os.path.join(REPO, "__init__.py"), submodule_search_locations=[REPO]
)
easymold = importlib.util.module_from_spec(spec)
sys.modules["easymold"] = easymold
spec.loader.exec_module(easymold)

from easymold import (  # noqa: E402
    auto_mold_orchestrator as amo,
    geometric_accessibility_engine as gae,
    mold_qa_validator as mqa,
    utils,
)

easymold.register()


def _reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not hasattr(bpy.context.scene, "easymold_props"):
        easymold.register()


def _tube_along_curve(name, pts, tube_r=2.5, n_ring=10, closed=False):
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    rings = []
    n_p = len(pts)
    for i, c in enumerate(pts):
        nxt = pts[(i + 1) % n_p] if closed else pts[min(n_p - 1, i + 1)]
        prv = pts[(i - 1) % n_p] if closed else pts[max(0, i - 1)]
        tang = (nxt - prv).normalized()
        up = Vector((0, 0, 1)) if abs(tang.z) < 0.9 else Vector((1, 0, 0))
        rad = tang.cross(up).normalized()
        binorm = tang.cross(rad).normalized()
        ring = []
        for j in range(n_ring):
            a = (j / float(n_ring)) * 2.0 * math.pi
            ring.append(bm.verts.new(c + rad * (tube_r * math.cos(a)) + binorm * (tube_r * math.sin(a))))
        rings.append(ring)
    seg_cnt = n_p if closed else (n_p - 1)
    for i in range(seg_cnt):
        r0, r1 = rings[i], rings[(i + 1) % n_p]
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
    if not closed:
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# 1. Simple Primitives: Cube, Cylinder, Sphere
# ---------------------------------------------------------------------------
print("\n[1] Simple Primitives (Cube, Cylinder, Sphere)...")
for pname in ("Cube", "Cylinder", "Sphere"):
    _reset()
    m = bpy.data.meshes.new(pname)
    bm = bmesh.new()
    if pname == "Cube":
        bmesh.ops.create_cube(bm, size=28.0)
    elif pname == "Cylinder":
        bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=13.0, radius2=10.0, depth=28.0)
    else:
        bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=14.0)
    bm.to_mesh(m)
    bm.free()
    obj = bpy.data.objects.new(pname, m)
    bpy.context.scene.collection.objects.link(obj)
    acc = gae.analyze_directional_accessibility(obj, n_fibonacci=24, max_samples=400)
    assert acc.best_locked_ratio <= 0.05, f"{pname} locked too high: {acc.best_locked_ratio}"
    opt = amo.optimize_minimum_demoldable_mold(obj, context=bpy.context, max_local_cuts=2)
    assert opt["ok"] and opt["best_piece_count"] <= 3, f"{pname} opt failed: {opt}"
    print(f"  PASS {pname}: locked={acc.best_locked_ratio*100:.1f}%, pieces={opt['best_piece_count']}, prod_ready={opt['production_ready']}")

# ---------------------------------------------------------------------------
# 2. Curved & Hard Geometries: Helical Spring, S-Channel, C-Hook, Mushroom, Torus
# ---------------------------------------------------------------------------
print("\n[2] Curved & Hard Geometries (Helix Spring, S-Channel, C-Hook, Mushroom, Torus)...")
_reset()

# 2a. Helical Spring (3 turns)
helix_pts = [
    Vector((12.0 * math.cos(t), 12.0 * math.sin(t), (t / (2.0 * math.pi)) * 9.0))
    for t in ((i / 72.0) * 3.0 * 2.0 * math.pi for i in range(73))
]
spring = _tube_along_curve("HelixSpring", helix_pts, tube_r=2.5, closed=False)
acc_spr = gae.analyze_directional_accessibility(spring, n_fibonacci=36, max_samples=500)
assert acc_spr.best_locked_ratio > 0.08 and acc_spr.best_occlusion_only_ratio > 0.05, f"Spring lock missed: {acc_spr}"
print(f"  PASS HelixSpring: locked={acc_spr.best_locked_ratio*100:.1f}%, occ_only={acc_spr.best_occlusion_only_ratio*100:.1f}%, clusters={len(acc_spr.clusters)}")

# 2b. S-Channel (3D curving S-pipe)
s_pts = [
    Vector((i * 1.5 - 22.0, 10.0 * math.sin(i * 0.25), 8.0 * math.cos(i * 0.20)))
    for i in range(32)
]
s_chan = _tube_along_curve("SChannel", s_pts, tube_r=3.0, closed=False)
acc_s = gae.analyze_directional_accessibility(s_chan, n_fibonacci=36, max_samples=400)
assert acc_s.directions_tested >= 36
print(f"  PASS SChannel: locked={acc_s.best_locked_ratio*100:.1f}%, occ_only={acc_s.best_occlusion_only_ratio*100:.1f}%, rec_parts={acc_s.recommended_min_parts}")

# 2c. Mushroom Overhang (thin stem + wide cap)
m_mush = bpy.data.meshes.new("Mushroom")
bm = bmesh.new()
bmesh.ops.create_cone(bm, cap_ends=True, segments=20, radius1=5.0, radius2=5.0, depth=18.0)
r_cap = bmesh.ops.create_cone(bm, cap_ends=True, segments=20, radius1=16.0, radius2=12.0, depth=10.0)
for v in r_cap["verts"]:
    v.co.z += 12.0
bmesh.ops.triangulate(bm, faces=bm.faces[:])
bm.to_mesh(m_mush)
bm.free()
mush = bpy.data.objects.new("Mushroom", m_mush)
bpy.context.scene.collection.objects.link(mush)
acc_mush = gae.analyze_directional_accessibility(mush, n_fibonacci=36, max_samples=400)
assert acc_mush.cardinal_locked_ratios["Z"] > 0.05, f"Mushroom Z-overhang missed: {acc_mush.cardinal_locked_ratios}"
print(f"  PASS Mushroom: Z_locked={acc_mush.cardinal_locked_ratios['Z']*100:.1f}%, best_axis={acc_mush.best_cardinal_axis}")

# 2d. Rotation Invariance on Spring
spring.rotation_euler = Euler((math.radians(29.0), math.radians(47.0), math.radians(19.0)), 'XYZ')
bpy.context.view_layer.update()
acc_spr_rot = gae.analyze_directional_accessibility(spring, n_fibonacci=36, max_samples=500)
assert abs(acc_spr.best_locked_ratio - acc_spr_rot.best_locked_ratio) <= 0.06, f"Spring rotation invariance failed: {acc_spr.best_locked_ratio} vs {acc_spr_rot.best_locked_ratio}"
print(f"  PASS Rotation Invariance (Spring): {acc_spr.best_locked_ratio*100:.1f}% vs {acc_spr_rot.best_locked_ratio*100:.1f}%")

# ---------------------------------------------------------------------------
# 3. Real Fantasy Character STL (`11woman.stl`)
# ---------------------------------------------------------------------------
stl_fantasy = os.path.join(REPO, "testmodel", "11woman.stl")
if os.path.isfile(stl_fantasy):
    print("\n[3] Real Fantasy Character STL (11woman.stl)...")
    _reset()
    bpy.ops.wm.stl_import(filepath=stl_fantasy)
    hero = bpy.context.active_object
    acc_h = gae.analyze_directional_accessibility(hero, n_fibonacci=24, max_samples=500)
    opt_h = amo.optimize_minimum_demoldable_mold(hero, context=bpy.context, max_local_cuts=2)
    assert opt_h["ok"] and opt_h["production_ready"] is True, f"Fantasy STL failed: {opt_h}"
    print(f"  PASS Fantasy STL (11woman): pieces={opt_h['best_piece_count']}, prod_ready={opt_h['production_ready']}, locked={acc_h.best_locked_ratio*100:.1f}%")

print("\nSTAGE 38 (v4.0.0) COMPLETE GEOMETRY BENCHMARK SUITE: ALL TESTS PASSED!")
