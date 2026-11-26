"""Stage 7B.3 Real Blender 5.3 Tests — Analytical Bending & Mid-Span Opening Risk.

Covers all 4 mandatory scenarios:
1. Short mold (50 mm), ABS -> deflection_mm < limit, PASS
2. Long mold (200 mm), PLA -> mid_span_opening_risk > 1.0, FAIL
3. Same long mold with ABS -> risk drops (higher effective E under casting thermal load)
4. Override E = 2x -> deflection drops by exactly 0.5x (analytical consistency)
+ Single-part SKIP & .blend save.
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

mse = importlib.import_module(f"{PKG_NAME}.mechanical_safety_engine")
mp = importlib.import_module(f"{PKG_NAME}.material_profiles")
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

    epoxy = mp.CAST_MATERIALS["EPOXY"]
    abs_prof = mp.MOLD_MATERIALS["ABS"]
    pla_prof = mp.MOLD_MATERIALS["PLA"]

    # Test 1: Short mold (50 mm), ABS -> deflection < limit, PASS
    _reset_scene()
    s_a = _make_box_obj("Short_A", (0, 0, 0), (50, 30, 12))
    s_b = _make_box_obj("Short_B", (0, 0, 12), (50, 30, 24))
    reps1 = mse.analyze_bending([s_a, s_b], casting_profile=epoxy, mold_profile=abs_prof)
    check(
        "T1_short_50mm_ABS_PASS",
        len(reps1) == 2 and all(r.status == "PASS" and r.deflection_mm < r.deflection_limit_mm for r in reps1),
        "2x PASS, deflection < limit",
        [(r.status, round(r.deflection_mm, 5), round(r.deflection_limit_mm, 4)) for r in reps1],
    )

    # Test 2: Long slender mold (200 mm), PLA -> mid_span_opening_risk > 1.0, FAIL
    _reset_scene()
    l_a = _make_box_obj("Long_A", (0, 0, 0), (200, 30, 8))
    l_b = _make_box_obj("Long_B", (0, 0, 8), (200, 30, 16))
    reps2_pla = mse.analyze_bending([l_a, l_b], casting_profile=epoxy, mold_profile=pla_prof)
    check(
        "T2_long_200mm_PLA_FAIL",
        len(reps2_pla) == 2 and all(r.status == "FAIL" and r.mid_span_opening_risk > 1.0 for r in reps2_pla),
        "2x FAIL, risk > 1.0",
        [(r.status, round(r.mid_span_opening_risk, 3), round(r.effective_young_modulus_mpa, 1)) for r in reps2_pla],
    )

    # Test 3: Same long mold with ABS -> risk drops (higher effective E under epoxy exotherm)
    reps3_abs = mse.analyze_bending([l_a, l_b], casting_profile=epoxy, mold_profile=abs_prof)
    check(
        "T3_long_200mm_ABS_lower_risk",
        reps3_abs[0].mid_span_opening_risk < reps2_pla[0].mid_span_opening_risk,
        f"risk < {reps2_pla[0].mid_span_opening_risk:.3f}",
        f"risk={reps3_abs[0].mid_span_opening_risk:.3f} (E_eff={reps3_abs[0].effective_young_modulus_mpa:.1f} MPa)",
    )

    # Test 4: Override E = 2x -> deflection drops by exactly 0.5x (analytical consistency)
    reps4_e1 = mse.analyze_bending([l_a, l_b], casting_profile=epoxy, settings={"young_modulus_override_mpa": 2000.0})
    reps4_e2 = mse.analyze_bending([l_a, l_b], casting_profile=epoxy, settings={"young_modulus_override_mpa": 4000.0})
    ratio = reps4_e2[0].deflection_mm / max(reps4_e1[0].deflection_mm, 1e-12)
    check(
        "T4_override_2x_E_halves_deflection",
        abs(ratio - 0.5) < 1e-6,
        "ratio == 0.500000",
        f"ratio={ratio:.6f} (d1={reps4_e1[0].deflection_mm:.5f}, d2={reps4_e2[0].deflection_mm:.5f})",
    )

    blend_path = os.path.join(OUT_DIR, "stage7_bending.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    check("T4_blend_saved", os.path.exists(blend_path), "blend exists", blend_path)

    # Test 5: Single part -> SKIP
    reps5 = mse.analyze_bending([l_a], casting_profile=epoxy, mold_profile=abs_prof)
    check("T5_single_part_SKIP", len(reps5) == 1 and reps5[0].status == "SKIP", "SKIP", reps5[0].status)

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
