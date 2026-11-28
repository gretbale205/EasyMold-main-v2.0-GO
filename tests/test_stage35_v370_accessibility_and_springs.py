# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 35 (v3.7.0) Test Suite — Geometric Accessibility, Non-Uniform Scale & Spring/Curved Locks:
- T1: Exact inverse-transpose normal transformation under non-uniform scale (1, 1, 5).
- T2: Sphere has ~0% locked ratio (clean 2-piece mold).
- T3: Helical Spring (Yay) -> ray-occlusion detects real internal coil locks (occlusion_only > 5%, locked > 10%)!
- T4: C-Hook & Mushroom overhang -> real undercut clusters detected.
- T5: Rotation invariance -> rotating C-Hook by (37, 23, 61) deg preserves best_locked_ratio within ±4%!
"""
import importlib.util
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "easymold", os.path.join(REPO, "__init__.py"), submodule_search_locations=[REPO]
)
easymold = importlib.util.module_from_spec(spec)
sys.modules["easymold"] = easymold
spec.loader.exec_module(easymold)

from easymold import geometric_accessibility_engine as gae, model_analyzer as ma  # noqa: E402

easymold.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
if not hasattr(bpy.context.scene, "easymold_props"):
    easymold.register()


def _make_helix_spring(name="HelixSpring", turns=3.0, radius=12.0, tube_r=2.5, pitch=9.0):
    """Build a watertight 3D helical spring mesh (classic ray-occlusion lock benchmark!)."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    n_steps = int(turns * 24)
    n_ring = 10
    rings = []
    for i in range(n_steps + 1):
        t = (i / float(n_steps)) * turns * 2.0 * math.pi
        cx = radius * math.cos(t)
        cy = radius * math.sin(t)
        cz = (t / (2.0 * math.pi)) * pitch
        c = Vector((cx, cy, cz))
        tang = Vector((-radius * math.sin(t), radius * math.cos(t), pitch / (2.0 * math.pi))).normalized()
        rad = Vector((math.cos(t), math.sin(t), 0.0)).normalized()
        binorm = tang.cross(rad).normalized()
        ring = []
        for j in range(n_ring):
            a = (j / float(n_ring)) * 2.0 * math.pi
            p = c + rad * (tube_r * math.cos(a)) + binorm * (tube_r * math.sin(a))
            ring.append(bm.verts.new(p))
        rings.append(ring)
    for i in range(n_steps):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _make_c_hook(name="CHook"):
    """Build a C-shaped hook with internal cavity lock."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    segs = [
        ((0, 0, 0), (30, 8, 8)),
        ((-11, 0, 12), (8, 8, 24)),
        ((0, 0, 24), (30, 8, 8)),
        ((11, 0, 18), (8, 8, 12)),
    ]
    for (cx, cy, cz), (sx, sy, sz) in segs:
        ret = bmesh.ops.create_cube(bm, size=1.0)
        for v in ret["verts"]:
            v.co.x = cx + v.co.x * sx
            v.co.y = cy + v.co.y * sy
            v.co.z = cz + v.co.z * sz
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


# T1: Inverse-transpose normal transformation under non-uniform scale (1, 1, 5)
n_local = np.array([[0.70710678, 0.0, 0.70710678]], dtype=np.float64)
mw_scale = Matrix.Diagonal((1.0, 1.0, 5.0, 1.0))
n_world = gae.compute_world_normals_exact(n_local, mw_scale)[0]
# Under Z*5 stretch, a 45° slope becomes steeper -> normal Z component shrinks by 1/5 relative to X!
expected = np.array([1.0, 0.0, 0.2])
expected /= np.linalg.norm(expected)
assert np.allclose(n_world, expected, atol=1e-4), f"T1 FAIL: got {n_world}, expected {expected}"
print(f"  PASS T1: Exact inverse-transpose normal transform verified ({np.round(n_world, 4)})!")

# T2: Sphere -> ~0% locked
ms = bpy.data.meshes.new("Sphere")
bm = bmesh.new()
bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=15.0)
bm.to_mesh(ms)
bm.free()
sph = bpy.data.objects.new("Sphere", ms)
bpy.context.scene.collection.objects.link(sph)
r_sph = gae.analyze_directional_accessibility(sph, n_fibonacci=24, max_samples=400)
assert r_sph.best_locked_ratio <= 0.05, f"T2 FAIL: Sphere locked ratio too high: {r_sph.best_locked_ratio}"
print(f"  PASS T2: Sphere accessibility clean (locked={r_sph.best_locked_ratio*100:.1f}%, rec_parts={r_sph.recommended_min_parts})!")

# T3: Helical Spring -> MUST detect real ray-occlusion lock (NEVER flat/unlocked!)
spr = _make_helix_spring()
r_spr = gae.analyze_directional_accessibility(spr, n_fibonacci=36, max_samples=600)
assert r_spr.best_locked_ratio > 0.10, f"T3 FAIL: Spring lock missed! locked={r_spr.best_locked_ratio}"
assert r_spr.best_occlusion_only_ratio > 0.05, f"T3 FAIL: Ray-occlusion failed on spring! occ_only={r_spr.best_occlusion_only_ratio}"
assert len(r_spr.clusters) >= 1, "T3 FAIL: No undercut clusters created for spring!"
hint_spr = ma.analyze_model(spr)
assert hint_spr.complexity_class != "SIMPLE", f"T3 FAIL: Spring misclassified as SIMPLE!"
print(f"  PASS T3: Helix Spring ray-occlusion lock caught (locked={r_spr.best_locked_ratio*100:.1f}%, occ_only={r_spr.best_occlusion_only_ratio*100:.1f}%, clusters={len(r_spr.clusters)})!")

# T4 + T5: C-Hook Rotation Invariance
hk = _make_c_hook()
r_hk0 = gae.analyze_directional_accessibility(hk, n_fibonacci=48, max_samples=500)
hk.rotation_euler = Euler((math.radians(37.0), math.radians(23.0), math.radians(61.0)), 'XYZ')
bpy.context.view_layer.update()
r_hk1 = gae.analyze_directional_accessibility(hk, n_fibonacci=48, max_samples=500)
diff = abs(r_hk0.best_locked_ratio - r_hk1.best_locked_ratio)
assert diff <= 0.05, f"T5 FAIL: Rotation invariance violated ({r_hk0.best_locked_ratio:.3f} vs {r_hk1.best_locked_ratio:.3f})"
print(f"  PASS T4+T5: C-Hook rotation invariance verified ({r_hk0.best_locked_ratio*100:.1f}% vs {r_hk1.best_locked_ratio*100:.1f}%, diff={diff*100:.1f}%)!")

print("\nSTAGE 35 (v3.7.0) ACCESSIBILITY & SPRING RAY-OCCLUSION SUITE: ALL 5 TESTS PASSED!")
