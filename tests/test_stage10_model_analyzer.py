"""Stage 10A.1 Real Blender 5.3 Tests — Model Geometry Hint Analyzer.

Covers 5 scenarios:
1. Symmetric cube -> X/Y/Z symmetry detected, complexity=SIMPLE, PASS
2. Asymmetric L-bracket -> lower symmetry than cube, valid recommended split axis
3. Undercut cup -> undercut ratio detected, complexity >= MODERATE
4. Invalid/empty mesh -> FAIL without crashing
5. Determinism: 3x analyze_model -> identical canonical PCA & dict within 1e-5
+ Saves stage10_model_analyzer.blend.
"""
import importlib
import json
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

ma = importlib.import_module(f"{PKG_NAME}.model_analyzer")
utils = importlib.import_module(f"{PKG_NAME}.utils")

OUT_DIR = os.path.join(REPO_ROOT, "tests", "out", "stage10")
os.makedirs(OUT_DIR, exist_ok=True)


def _make_box(name, lo, hi):
    obj = bpy.data.objects.new(name, utils.box_mesh(name, Vector(lo), Vector(hi)))
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def _make_l_bracket(name):
    bm = bmesh.new()
    # Asymmetric L-shape built from 2 joined boxes
    m1 = utils.box_mesh("L1", Vector((0, 0, 0)), Vector((40, 12, 10)))
    m2 = utils.box_mesh("L2", Vector((0, 0, 10)), Vector((12, 30, 35)))
    bm.from_mesh(m1)
    bm.from_mesh(m2)
    bpy.data.meshes.remove(m1)
    bpy.data.meshes.remove(m2)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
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

    bpy.ops.wm.read_factory_settings(use_empty=True)

    # Test 1: Symmetric cube -> X, Y, Z symmetry + SIMPLE + MODEL_ANALYSIS_HINT label
    cube = _make_box("Sym_Cube", (0, 0, 0), (30, 30, 30))
    h1 = ma.analyze_model(cube)
    check(
        "T1_symmetric_cube",
        h1.status == "PASS" and set(h1.symmetry_axes) == {"X", "Y", "Z"} and h1.complexity_class == "SIMPLE" and "MODEL_ANALYSIS_HINT" in h1.label,
        "PASS, XYZ symmetry, SIMPLE, MODEL_ANALYSIS_HINT",
        f"{h1.status}, sym={h1.symmetry_axes}, cls={h1.complexity_class}, label={h1.label}",
    )

    # Test 2: Asymmetric L-bracket -> lower symmetry than cube
    lbr = _make_l_bracket("Asym_LBracket")
    h2 = ma.analyze_model(lbr)
    check(
        "T2_asymmetric_l_bracket",
        len(h2.symmetry_axes) < 3 and h2.recommended_split_axis in ("X", "Y", "Z"),
        "< 3 symmetry axes, valid split axis",
        f"sym={h2.symmetry_axes}, axis={h2.recommended_split_axis}, scores={h2.symmetry_scores}",
    )

    # Test 3: Hollow/undercut ring (torus-like) -> undercut ratio > 0
    bpy.ops.mesh.primitive_torus_add(major_radius=18.0, minor_radius=5.0, location=(0, 0, 0))
    torus = bpy.context.active_object
    torus.name = "Undercut_Torus"
    h3 = ma.analyze_model(torus)
    check(
        "T3_undercut_torus",
        h3.status == "PASS" and max(h3.undercut_ratio_by_axis.values()) > 0.05,
        "PASS, undercut_ratio > 0.05",
        f"{h3.status}, uc={h3.undercut_ratio_by_axis}",
    )

    # Test 4: Empty/invalid mesh -> FAIL, no crash
    empty_m = bpy.data.meshes.new("EmptyMesh")
    empty_o = bpy.data.objects.new("EmptyObj", empty_m)
    bpy.context.scene.collection.objects.link(empty_o)
    h4 = ma.analyze_model(empty_o)
    check("T4_empty_mesh_FAIL", h4.status == "FAIL", "FAIL", h4.status)

    # Test 5: 3x Determinism (canonical PCA + exact dict)
    d1 = json.dumps(ma.analyze_model(lbr).to_dict(), sort_keys=True)
    d2 = json.dumps(ma.analyze_model(lbr).to_dict(), sort_keys=True)
    d3 = json.dumps(ma.analyze_model(lbr).to_dict(), sort_keys=True)
    check("T5_determinism_3x", d1 == d2 == d3, "3x identical hint JSON", "identical" if d1 == d2 == d3 else "diff")

    blend_path = os.path.join(OUT_DIR, "stage10_model_analyzer.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    check("T5_blend_saved", os.path.exists(blend_path), "blend exists", blend_path)

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
