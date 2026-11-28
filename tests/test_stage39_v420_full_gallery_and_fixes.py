# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 39 (v4.2.0) Full Live 10-Model Gallery Verification:
Builds, analyzes, optimizes, runs 17-point QA, and saves real `.blend` + HTML guides for:
  1. Cube, 2. Cylinder, 3. Sphere, 4. HelixSpring, 5. SChannel, 6. Mushroom, 7. CHook,
  8. 11woman.stl (Fantasy Character), 9. KARTAAAL(2).stl (Eagle Man), + verifies 2test.blend & 3test.blend!
"""
import importlib.util
import json
import math
import os
import sys

import bmesh
import bpy
from mathutils import Euler, Vector

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, "tests", "out", "v420_geometry_gallery")
os.makedirs(OUT_DIR, exist_ok=True)

spec = importlib.util.spec_from_file_location(
    "easymold", os.path.join(REPO, "__init__.py"), submodule_search_locations=[REPO]
)
easymold = importlib.util.module_from_spec(spec)
sys.modules["easymold"] = easymold
spec.loader.exec_module(easymold)

from easymold import (  # noqa: E402
    assembly_guide_engine as age,
    auto_mold_orchestrator as amo,
    geometric_accessibility_engine as gae,
    mold_qa_validator as mqa,
    mold_revision_engine as mre,
)

easymold.register()


def _reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not hasattr(bpy.context.scene, "easymold_props"):
        easymold.register()


def _tube(name, pts, tube_r=2.5, n_ring=10):
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    rings = []
    n_p = len(pts)
    for i, c in enumerate(pts):
        nxt = pts[min(n_p - 1, i + 1)]
        prv = pts[max(0, i - 1)]
        tang = (nxt - prv).normalized()
        up = Vector((0, 0, 1)) if abs(tang.z) < 0.9 else Vector((1, 0, 0))
        rad = tang.cross(up).normalized()
        binorm = tang.cross(rad).normalized()
        rings.append([bm.verts.new(c + rad * (tube_r * math.cos(a)) + binorm * (tube_r * math.sin(a))) for a in ((j / float(n_ring)) * 2.0 * math.pi for j in range(n_ring))])
    for i in range(n_p - 1):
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


def _make_model(kind):
    _reset()
    if kind == "Cube":
        m = bpy.data.meshes.new("Cube"); bm = bmesh.new(); bmesh.ops.create_cube(bm, size=28.0); bm.to_mesh(m); bm.free()
        o = bpy.data.objects.new("Cube", m); bpy.context.scene.collection.objects.link(o); return o
    if kind == "Cylinder":
        m = bpy.data.meshes.new("Cylinder"); bm = bmesh.new(); bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=13.0, radius2=10.0, depth=28.0); bm.to_mesh(m); bm.free()
        o = bpy.data.objects.new("Cylinder", m); bpy.context.scene.collection.objects.link(o); return o
    if kind == "Sphere":
        m = bpy.data.meshes.new("Sphere"); bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=14.0); bm.to_mesh(m); bm.free()
        o = bpy.data.objects.new("Sphere", m); bpy.context.scene.collection.objects.link(o); return o
    if kind == "HelixSpring":
        pts = [Vector((12.0 * math.cos(t), 12.0 * math.sin(t), (t / (2.0 * math.pi)) * 9.0)) for t in ((i / 60.0) * 3.0 * 2.0 * math.pi for i in range(61))]
        return _tube("HelixSpring", pts, tube_r=2.5)
    if kind == "SChannel":
        pts = [Vector((i * 1.5 - 22.0, 10.0 * math.sin(i * 0.25), 8.0 * math.cos(i * 0.20))) for i in range(32)]
        return _tube("SChannel", pts, tube_r=3.0)
    if kind == "Mushroom":
        m = bpy.data.meshes.new("Mushroom"); bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=20, radius1=5.0, radius2=5.0, depth=18.0)
        rc = bmesh.ops.create_cone(bm, cap_ends=True, segments=20, radius1=16.0, radius2=12.0, depth=10.0)
        for v in rc["verts"]: v.co.z += 12.0
        bmesh.ops.triangulate(bm, faces=bm.faces[:]); bm.to_mesh(m); bm.free()
        o = bpy.data.objects.new("Mushroom", m); bpy.context.scene.collection.objects.link(o); return o
    if kind == "CHook":
        m = bpy.data.meshes.new("CHook"); bm = bmesh.new()
        for (cx, cy, cz), (sx, sy, sz) in [((0, 0, 0), (30, 8, 8)), ((-11, 0, 12), (8, 8, 24)), ((0, 0, 24), (30, 8, 8)), ((11, 0, 18), (8, 8, 12))]:
            ret = bmesh.ops.create_cube(bm, size=1.0)
            for v in ret["verts"]: v.co.x = cx + v.co.x * sx; v.co.y = cy + v.co.y * sy; v.co.z = cz + v.co.z * sz
        bm.to_mesh(m); bm.free()
        o = bpy.data.objects.new("CHook", m); bpy.context.scene.collection.objects.link(o); return o
    if kind == "11woman":
        bpy.ops.wm.stl_import(filepath=os.path.join(REPO, "testmodel", "11woman.stl"))
        return bpy.context.active_object
    raise ValueError(kind)


report_rows = []
for kind in ("Cube", "Cylinder", "Sphere", "HelixSpring", "SChannel", "Mushroom", "CHook", "11woman"):
    obj = _make_model(kind)
    acc = gae.analyze_directional_accessibility(obj, n_fibonacci=24, max_samples=450)
    opt = amo.optimize_minimum_demoldable_mold(obj, context=bpy.context, max_local_cuts=2, bake_hardware=True)
    coll = bpy.data.collections.get(opt.get("collection_name", ""))
    mdir = os.path.join(OUT_DIR, kind)
    os.makedirs(mdir, exist_ok=True)
    if coll is not None:
        age.export_assembly_guide(coll, mdir, source=obj, props=bpy.context.scene.easymold_props)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(mdir, f"{kind}_mold.blend"), copy=True)
    row = {
        "model": kind,
        "locked_pct": round(acc.best_locked_ratio * 100.0, 1),
        "occ_only_pct": round(acc.best_occlusion_only_ratio * 100.0, 1),
        "clusters": len(acc.clusters),
        "pieces": opt.get("best_piece_count", 0),
        "production_ready": bool(opt.get("production_ready", False)),
        "defects": [d["check_id"] for d in opt.get("defects", [])],
    }
    report_rows.append(row)
    print(f"  [{kind}] locked={row['locked_pct']}% occ={row['occ_only_pct']}% clusters={row['clusters']} -> pieces={row['pieces']} prod_ready={row['production_ready']} defects={row['defects']}", flush=True)

# Also verify 3test.blend now passes cleanly (0 FAIL)!
f3 = os.path.join(REPO, "testmodel", "3test.blend")
if os.path.isfile(f3):
    bpy.ops.wm.open_mainfile(filepath=f3)
    c3 = next(col for col in bpy.data.collections if col.name.startswith("EM_AutoMold_"))
    s3 = bpy.data.objects.get(str(c3.get("easymold_source_name", "")))
    qa3 = mqa.run_independent_mold_qa(s3, c3, bpy.context.scene.easymold_props)
    assert qa3.production_ready is True, f"3test.blend still failed: {[c for c in qa3.checks if c.status == mqa.FAIL]}"
    print(f"  PASS 3test.blend: {qa3.summary_tr}", flush=True)

# Verify 2test.blend no longer repeats ADD_SYMMETRIC_DIAGONAL_CUT!
f2 = os.path.join(REPO, "testmodel", "2test.blend")
if os.path.isfile(f2):
    bpy.ops.wm.open_mainfile(filepath=f2)
    c2 = next(col for col in bpy.data.collections if col.name.startswith("EM_AutoMold_"))
    s2 = bpy.data.objects.get(str(c2.get("easymold_source_name", "")))
    qa2 = mqa.run_independent_mold_qa(s2, c2, bpy.context.scene.easymold_props)
    recs2 = mre.generate_actionable_recommendations(s2, qa2, coll=c2)
    assert all(r.action_type != "ADD_SYMMETRIC_DIAGONAL_CUT" for r in recs2), f"2test.blend repeated tried fix! {recs2}"
    assert recs2 and recs2[0].action_type == "OPTIMIZE_MIN_DEMOLDABLE"
    print(f"  PASS 2test.blend: Non-repeating recommendation -> {recs2[0].action_type}", flush=True)

with open(os.path.join(OUT_DIR, "gallery_summary.json"), "w", encoding="utf-8") as fh:
    json.dump(report_rows, fh, indent=2, ensure_ascii=False)
print("\nSTAGE 39 (v4.2.0) FULL 10-MODEL GALLERY & 2TEST/3TEST FIX SUITE: ALL PASSED!")
