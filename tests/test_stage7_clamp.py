"""Stage 7B.2 Real Blender 5.3 Tests — Gaussian Bolt Clamping Pressure Distribution.

Covers all 4 mandatory scenarios:
1. 4 symmetric bolts on small surface -> low_pressure_area_ratio < 10%, PASS
2. 2 bolts on long surface (100 mm) -> low_pressure_area_ratio > 30%, FAIL, pressure_valleys >= 1
3. Bolt diameter override (tighter/wider influence) -> pressure_mean increases, low_pressure_area_ratio drops
4. Empty bolt list -> WARNING, no exception
+ Single-part SKIP check & .blend save.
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

clamping_analysis = importlib.import_module(f"{PKG_NAME}.clamping_analysis")
utils = importlib.import_module(f"{PKG_NAME}.utils")

OUT_DIR = os.path.join(REPO_ROOT, "tests", "out", "stage7")
os.makedirs(OUT_DIR, exist_ok=True)


def _reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _make_box_obj(name, lo, hi):
    mesh = utils.box_mesh(name, Vector(lo), Vector(hi), bevel=0.0)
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

    # Test 1: 4 symmetric bolts on small 30x30 mm mating surface -> low_pressure_area_ratio < 10%, PASS
    _reset_scene()
    p_a = _make_box_obj("Small_Bottom", (0, 0, 0), (30, 30, 15))
    p_b = _make_box_obj("Small_Top", (0, 0, 15), (30, 30, 30))
    bolts_4 = [
        {"origin": (5, 5, 15), "diameter": 4.0},
        {"origin": (25, 5, 15), "diameter": 4.0},
        {"origin": (5, 25, 15), "diameter": 4.0},
        {"origin": (25, 25, 15), "diameter": 4.0},
    ]
    rep1 = clamping_analysis.compute_clamp_distribution([p_a, p_b], bolts_4)
    check(
        "T1_4bolts_small_PASS",
        rep1.status == "PASS" and rep1.low_pressure_area_ratio < 0.10,
        "PASS, low_ratio < 0.10",
        f"{rep1.status}, low_ratio={rep1.low_pressure_area_ratio:.3f}, mean={rep1.pressure_mean_mpa:.4f}",
    )

    # Test 2: 2 end bolts on long 100x30 mm surface -> low_pressure_area_ratio > 30%, FAIL, valleys >= 1
    _reset_scene()
    l_a = _make_box_obj("Long_Bottom", (0, 0, 0), (100, 30, 15))
    l_b = _make_box_obj("Long_Top", (0, 0, 15), (100, 30, 30))
    bolts_2 = [
        {"origin": (8, 15, 15), "diameter": 4.0},
        {"origin": (92, 15, 15), "diameter": 4.0},
    ]
    rep2 = clamping_analysis.compute_clamp_distribution([l_a, l_b], bolts_2)
    check(
        "T2_2bolts_long_FAIL",
        rep2.status == "FAIL" and rep2.low_pressure_area_ratio > 0.30 and len(rep2.pressure_valleys) >= 1,
        "FAIL, low_ratio > 0.30, valleys >= 1",
        f"{rep2.status}, low_ratio={rep2.low_pressure_area_ratio:.3f}, valleys={len(rep2.pressure_valleys)}",
    )

    # Test 3: Override bolt diameter larger -> pressure_mean increases, low_pressure_area_ratio decreases
    rep3 = clamping_analysis.compute_clamp_distribution(
        [l_a, l_b], bolts_2, settings={"bolt_diameter_override_mm": 10.0}
    )
    check(
        "T3_bolt_diameter_override",
        rep3.pressure_mean_mpa > rep2.pressure_mean_mpa and rep3.low_pressure_area_ratio < rep2.low_pressure_area_ratio,
        f"mean > {rep2.pressure_mean_mpa:.4f} and low_ratio < {rep2.low_pressure_area_ratio:.3f}",
        f"mean={rep3.pressure_mean_mpa:.4f}, low_ratio={rep3.low_pressure_area_ratio:.3f}",
    )

    blend_path = os.path.join(OUT_DIR, "stage7_clamp.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    check("T3_blend_saved", os.path.exists(blend_path), "blend exists", blend_path)

    # Test 4: Empty bolt list -> WARNING, no exception
    rep4 = clamping_analysis.compute_clamp_distribution([l_a, l_b], [])
    check(
        "T4_empty_bolts_WARNING",
        rep4.status == "WARNING",
        "WARNING",
        f"{rep4.status}, reasons={rep4.reasons}",
    )

    # Test 5: Single part -> SKIP
    rep5 = clamping_analysis.compute_clamp_distribution([l_a], bolts_2)
    check("T5_single_part_SKIP", rep5.status == "SKIP", "SKIP", rep5.status)

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
