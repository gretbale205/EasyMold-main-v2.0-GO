"""Stage 8C Real Blender 5.3 Tests — Functional Feature Geometry Validation.

Covers all 6 mandatory scenarios:
1. Through-hole bolt open at both ends -> is_through=True, PASS
2. Blind bolt hole capped at one end -> is_through=False, FAIL
3. Blind pour channel capped at one end -> FAIL
4. Blind air vent channel -> FAIL
5. Two bolt holes with 0.5 mm wall between them -> FAIL
6. Two bolt holes with 2.0 mm wall between them -> PASS
+ .blend save.
"""
import importlib
import os
import sys

import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

fv = importlib.import_module(f"{PKG_NAME}.feature_validation")
utils = importlib.import_module(f"{PKG_NAME}.utils")

OUT_DIR = os.path.join(REPO_ROOT, "tests", "out", "stage8")
os.makedirs(OUT_DIR, exist_ok=True)


def _reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _make_box(name, lo, hi):
    mesh = utils.box_mesh(name, Vector(lo), Vector(hi), bevel=0.0)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def _cut_cylinder(target, p0, p1, radius):
    mesh = utils.tube_mesh("TmpCyl", [Vector(p0), Vector(p1)], radius, segments=20)
    cutter = bpy.data.objects.new("TmpCyl", mesh)
    bpy.context.scene.collection.objects.link(cutter)
    mod = target.modifiers.new("CutHole", "BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.solver = "EXACT"
    mod.object = cutter
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(cutter, do_unlink=True)
    bpy.data.meshes.remove(mesh)
    bpy.context.view_layer.update()


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    _reset_scene()
    block = _make_box("Mold_Block", (0, 0, 0), (40, 40, 20))

    # Cut 1: Through bolt hole at (10, 10, -2..22) radius 2.2 mm
    _cut_cylinder(block, (10, 10, -2), (10, 10, 22), 2.2)
    # Cut 2: Blind bolt hole at (30, 10, -2..14) (capped at z=14..20)
    _cut_cylinder(block, (30, 10, -2), (30, 10, 14), 2.2)
    # Cut 3: Blind pour channel at (20, 30, 6..22) (capped at z=0..6)
    _cut_cylinder(block, (20, 30, 6), (20, 30, 22), 3.0)

    # Test 1: Open through-hole bolt -> is_through=True, PASS
    b_open = [{"bolt_id": "B_OPEN", "start": (10, 10, 0), "end": (10, 10, 20), "diameter": 4.0}]
    r1 = fv.validate_bolt_holes([block], b_open)
    check(
        "T1_bolt_through_open_PASS",
        len(r1) == 1 and r1[0].is_through and r1[0].status == "PASS",
        "PASS, is_through=True",
        f"{r1[0].status}, through={r1[0].is_through}" if r1 else "empty",
    )

    # Test 2: Blind bolt hole -> is_through=False, FAIL
    b_blind = [{"bolt_id": "B_BLIND", "start": (30, 10, 0), "end": (30, 10, 20), "diameter": 4.0}]
    r2 = fv.validate_bolt_holes([block], b_blind)
    check(
        "T2_bolt_blind_FAIL",
        len(r2) == 1 and (not r2[0].is_through) and r2[0].status == "FAIL",
        "FAIL, is_through=False",
        f"{r2[0].status}, through={r2[0].is_through}" if r2 else "empty",
    )

    # Test 3: Blind pour channel -> FAIL
    p_blind = [{"id": "POUR_BLIND", "type": "POUR", "start": (20, 30, 0), "end": (20, 30, 20), "radius_mm": 3.0}]
    r3 = fv.validate_pour_channels([block], p_blind)
    check(
        "T3_pour_blind_FAIL",
        len(r3) == 1 and (not r3[0].is_through) and r3[0].status == "FAIL",
        "FAIL, is_through=False",
        f"{r3[0].status}, through={r3[0].is_through}" if r3 else "empty",
    )

    # Test 4: Blind air vent channel (blocked inside solid block at x=20, y=20) -> FAIL
    v_blind = [{"id": "VENT_BLIND", "type": "VENT", "start": (20, 20, 0), "end": (20, 20, 20), "radius_mm": 1.5}]
    r4 = fv.validate_vent_channels([block], v_blind)
    check(
        "T4_vent_blind_FAIL",
        len(r4) == 1 and (not r4[0].is_through) and r4[0].status == "FAIL",
        "FAIL, is_through=False",
        f"{r4[0].status}, through={r4[0].is_through}" if r4 else "empty",
    )

    # Test 5: Two Ø4 mm bolt holes with 0.5 mm wall between them (centers 4.5 mm apart) -> FAIL
    b_close = [
        {"bolt_id": "H1", "start": (5, 5, 0), "end": (5, 5, 20), "diameter": 4.0},
        {"bolt_id": "H2", "start": (9.5, 5, 0), "end": (9.5, 5, 20), "diameter": 4.0},
    ]
    r5 = fv.validate_hole_clearances([block], b_close, [], settings={"min_wall_thickness_mm": 0.8})
    check(
        "T5_hole_wall_05mm_FAIL",
        len(r5) == 1 and r5[0].status == "FAIL" and abs(r5[0].min_clearance_mm - 0.5) < 0.05,
        "FAIL, wall ~0.5 mm",
        f"{r5[0].status}, wall={r5[0].min_clearance_mm:.3f} mm" if r5 else "empty",
    )

    # Test 6: Two Ø4 mm bolt holes with 2.0 mm wall between them (centers 6.0 mm apart) -> PASS
    b_safe = [
        {"bolt_id": "H1", "start": (5, 5, 0), "end": (5, 5, 20), "diameter": 4.0},
        {"bolt_id": "H2", "start": (11.0, 5, 0), "end": (11.0, 5, 20), "diameter": 4.0},
    ]
    r6 = fv.validate_hole_clearances([block], b_safe, [], settings={"min_wall_thickness_mm": 0.8})
    check(
        "T6_hole_wall_20mm_PASS",
        len(r6) == 1 and r6[0].status == "PASS" and abs(r6[0].min_clearance_mm - 2.0) < 0.05,
        "PASS, wall ~2.0 mm",
        f"{r6[0].status}, wall={r6[0].min_clearance_mm:.3f} mm" if r6 else "empty",
    )

    blend_path = os.path.join(OUT_DIR, "stage8_features.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    check("T6_blend_saved", os.path.exists(blend_path), "blend exists", blend_path)

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
