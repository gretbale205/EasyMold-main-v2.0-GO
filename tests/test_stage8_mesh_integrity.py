"""Stage 8A Real Blender 5.3 Tests — STL Mesh Integrity Engine.

Covers all 6 mandatory scenarios:
1. Clean cube mold -> is_manifold=True, watertight=True, PASS
2. Intentional open edge (2 faces deleted) -> watertight=False, FAIL
3. Intentional flipped normal (1 face) -> flipped_normals_count >= 1, FAIL
4. Zero-area face -> zero_area_faces >= 1, WARNING
5. Negative volume (all normals inverted) -> volume_mm3 < 0, FAIL
6. check_self_intersection=True with two intersecting toruses -> self_intersection_pairs >= 1, FAIL
+ Empty parts list SKIP & .blend save.
"""
import importlib
import os
import sys

import bmesh
import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

stl_val = importlib.import_module(f"{PKG_NAME}.stl_validation_engine")
utils = importlib.import_module(f"{PKG_NAME}.utils")

OUT_DIR = os.path.join(REPO_ROOT, "tests", "out", "stage8")
os.makedirs(OUT_DIR, exist_ok=True)


def _reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _make_cube(name, size=20.0):
    mesh = utils.box_mesh(name, Vector((0, 0, 0)), Vector((size, size, size)), bevel=0.0)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    # Test 1: Clean cube -> is_manifold=True, watertight=True, PASS
    _reset_scene()
    c1 = _make_cube("Clean_Cube", 20.0)
    r1 = stl_val.validate_mesh_integrity(c1)
    check(
        "T1_clean_cube_PASS",
        r1.status == "PASS" and r1.is_manifold and r1.watertight and abs(r1.volume_mm3 - 8000.0) < 1.0,
        "PASS, manifold=True, watertight=True, vol ~8000",
        f"{r1.status}, manifold={r1.is_manifold}, watertight={r1.watertight}, vol={r1.volume_mm3:.1f}",
    )

    # Test 2: Intentional open edges (2 faces deleted) -> watertight=False, FAIL
    c2 = _make_cube("Open_Cube", 20.0)
    bm = bmesh.new()
    bm.from_mesh(c2.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[0], bm.faces[1]], context="FACES")
    bm.to_mesh(c2.data)
    bm.free()
    r2 = stl_val.validate_mesh_integrity(c2)
    check(
        "T2_open_mesh_FAIL",
        r2.status == "FAIL" and (not r2.watertight) and r2.non_manifold_edges > 0,
        "FAIL, watertight=False, non_manifold_edges > 0",
        f"{r2.status}, watertight={r2.watertight}, nm={r2.non_manifold_edges}",
    )

    # Test 3: Intentional flipped normal (1 face) -> flipped_normals_count >= 1, FAIL
    c3 = _make_cube("Flipped_One_Face", 20.0)
    bm = bmesh.new()
    bm.from_mesh(c3.data)
    bm.faces.ensure_lookup_table()
    bm.faces[0].normal_flip()
    bm.to_mesh(c3.data)
    bm.free()
    r3 = stl_val.validate_mesh_integrity(c3)
    check(
        "T3_flipped_normal_FAIL",
        r3.status == "FAIL" and r3.flipped_normals_count >= 1,
        "FAIL, flipped_normals_count >= 1",
        f"{r3.status}, flipped={r3.flipped_normals_count}",
    )

    # Test 4: Zero-area face on otherwise valid closed cube -> zero_area_faces >= 1, WARNING
    c4 = _make_cube("ZeroArea_Cube", 20.0)
    bm = bmesh.new()
    bm.from_mesh(c4.data)
    bm.edges.ensure_lookup_table()
    # Subdivide one edge and collapse the midpoint onto one endpoint to create a zero-area triangle
    e0 = bm.edges[0]
    v_target = e0.verts[0].co.copy()
    res = bmesh.ops.subdivide_edges(bm, edges=[e0], cuts=1, use_grid_fill=False)
    for g in res["geom_inner"]:
        if isinstance(g, bmesh.types.BMVert):
            # Triangulate adjacent faces first so we get a zero-area triangle while remaining watertight
            adj_faces = list(g.link_faces)
            bmesh.ops.triangulate(bm, faces=adj_faces)
            g.co = v_target.copy()
    bm.to_mesh(c4.data)
    bm.free()
    r4 = stl_val.validate_mesh_integrity(c4)
    check(
        "T4_zero_area_face_WARNING",
        r4.status == "WARNING" and r4.zero_area_faces >= 1 and r4.watertight,
        "WARNING, zero_area_faces >= 1, watertight=True",
        f"{r4.status}, zero_area={r4.zero_area_faces}, watertight={r4.watertight}",
    )

    # Test 5: Negative volume (all normals inverted) -> volume_mm3 < 0, FAIL
    c5 = _make_cube("Inverted_Cube", 20.0)
    bm = bmesh.new()
    bm.from_mesh(c5.data)
    for f in bm.faces:
        f.normal_flip()
    bm.to_mesh(c5.data)
    bm.free()
    r5 = stl_val.validate_mesh_integrity(c5)
    check(
        "T5_negative_volume_FAIL",
        r5.status == "FAIL" and r5.volume_mm3 < 0.0,
        "FAIL, volume_mm3 < 0",
        f"{r5.status}, vol={r5.volume_mm3:.1f}",
    )

    # Test 6: Self-intersection with two intersecting boxes joined into one mesh -> self_intersection_pairs >= 1, FAIL
    # (Two overlapping closed solids in one mesh object simulate intersecting toruses/shells cleanly in headless Blender)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=10.0)
    m2 = bmesh.new()
    bmesh.ops.create_cube(m2, size=10.0)
    for v in m2.verts:
        v.co += Vector((4.0, 4.0, 4.0))
    mesh_tmp = bpy.data.meshes.new("TmpBox2")
    m2.to_mesh(mesh_tmp)
    m2.free()
    bm.from_mesh(mesh_tmp)
    bpy.data.meshes.remove(mesh_tmp)
    ix_mesh = bpy.data.meshes.new("SelfIntersect_Solid")
    bm.to_mesh(ix_mesh)
    bm.free()
    c6 = bpy.data.objects.new("SelfIntersect_Solid", ix_mesh)
    bpy.context.scene.collection.objects.link(c6)
    bpy.context.view_layer.update()

    r6_off = stl_val.validate_mesh_integrity(c6, settings={"check_self_intersection": False})
    r6_on = stl_val.validate_mesh_integrity(c6, settings={"check_self_intersection": True, "self_intersection_max_pairs": 200})
    check(
        "T6_self_intersection_FAIL",
        r6_off.self_intersection_pairs == 0 and r6_on.status == "FAIL" and r6_on.self_intersection_pairs >= 1,
        "off=0, on=FAIL with pairs >= 1",
        f"off={r6_off.self_intersection_pairs}, on={r6_on.status} ({r6_on.self_intersection_pairs} pairs)",
    )

    # Test 7: Empty parts -> SKIP
    r7 = stl_val.validate_all_parts([])
    check("T7_empty_parts_SKIP", r7.overall_status == "SKIP", "SKIP", r7.overall_status)

    blend_path = os.path.join(OUT_DIR, "stage8_mesh_integrity.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    check("T7_blend_saved", os.path.exists(blend_path), "blend exists", blend_path)

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
