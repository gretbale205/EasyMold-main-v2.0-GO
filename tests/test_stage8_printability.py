"""Stage 8B Real Blender 5.3 Tests — Printability & Printer Profile Engine.

Covers all 5 mandatory scenarios:
1. Small mold, small build volume -> PASS
2. Large mold, small build volume -> fits_build_volume=False, FAIL
3. min_wall_thickness_mm=1.0 with 0.6 mm wall -> below_min_feature=True, FAIL
4. nozzle_diameter_mm=0 -> FAIL (NOZZLE_INVALID)
5. Thin bolt (M2) + nozzle 0.4 -> thin_bolts non-empty, WARNING
+ Empty parts SKIP & .blend save.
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

pe = importlib.import_module(f"{PKG_NAME}.printability_engine")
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


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    _reset_scene()
    small = _make_box("Small_Mold", (0, 0, 0), (50, 50, 40))
    large = _make_box("Large_Mold", (0, 0, 0), (260, 200, 100))

    # Test 1: Small mold, small build volume (100x100x100) -> PASS
    r1 = pe.check_printability(
        small,
        printer_settings={"build_volume_mm": (100.0, 100.0, 100.0), "nozzle_diameter_mm": 0.4, "layer_height_mm": 0.2, "min_wall_thickness_mm": 0.8},
        wall_report={"pieces": [{"piece_name": "Small_Mold", "min_wall_mm": 3.0}]},
    )
    check(
        "T1_small_mold_fits_PASS",
        r1.status == "PASS" and r1.fits_build_volume and r1.layer_count == 200,
        "PASS, fits=True, layers=200",
        f"{r1.status}, fits={r1.fits_build_volume}, layers={r1.layer_count}",
    )

    # Test 2: Large mold, small build volume -> fits_build_volume=False, FAIL
    r2 = pe.check_printability(
        large,
        printer_settings={"build_volume_mm": (150.0, 150.0, 150.0), "nozzle_diameter_mm": 0.4},
        wall_report={"pieces": [{"piece_name": "Large_Mold", "min_wall_mm": 4.0}]},
    )
    check(
        "T2_large_mold_overflow_FAIL",
        r2.status == "FAIL" and (not r2.fits_build_volume),
        "FAIL, fits=False",
        f"{r2.status}, fits={r2.fits_build_volume}, bbox={r2.bbox_mm}",
    )

    # Test 3: min_wall_thickness_mm=1.0 with 0.6 mm wall -> below_min_feature=True, FAIL
    r3 = pe.check_printability(
        small,
        printer_settings={"build_volume_mm": (220.0, 220.0, 250.0), "nozzle_diameter_mm": 0.4, "min_wall_thickness_mm": 1.0},
        wall_report={"pieces": [{"piece_name": "Small_Mold", "min_wall_mm": 0.6}]},
    )
    check(
        "T3_thin_wall_06mm_FAIL",
        r3.status == "FAIL" and r3.below_min_feature,
        "FAIL, below_min_feature=True",
        f"{r3.status}, below={r3.below_min_feature}, min_wall={r3.min_wall_thickness_mm}",
    )

    # Test 4: nozzle_diameter_mm=0 -> FAIL (NOZZLE_INVALID)
    r4 = pe.check_printability(
        small,
        printer_settings={"build_volume_mm": (220.0, 220.0, 250.0), "nozzle_diameter_mm": 0.0},
    )
    check(
        "T4_nozzle_zero_FAIL",
        r4.status == "FAIL" and any("NOZZLE_INVALID" in x for x in r4.reasons),
        "FAIL with NOZZLE_INVALID",
        f"{r4.status}, reasons={r4.reasons}",
    )

    # Test 5: Thin bolt (M2) + nozzle 0.4 -> thin_bolts non-empty, WARNING
    r5 = pe.check_printability(
        small,
        printer_settings={"build_volume_mm": (220.0, 220.0, 250.0), "nozzle_diameter_mm": 0.4, "min_wall_thickness_mm": 0.8},
        wall_report={"pieces": [{"piece_name": "Small_Mold", "min_wall_mm": 3.0}]},
        fastening_report={"bolts": [{"bolt_id": "B_M2", "diameter": 2.0}]},
    )
    check(
        "T5_thin_bolt_M2_WARNING",
        r5.status == "WARNING" and len(r5.thin_bolts) == 1,
        "WARNING, 1 thin bolt",
        f"{r5.status}, thin_bolts={r5.thin_bolts}",
    )

    # Test 6: Empty parts -> SKIP
    r6 = pe.validate_all_printability([])
    check("T6_empty_parts_SKIP", len(r6) == 1 and r6[0].status == "SKIP", "SKIP", r6[0].status)

    blend_path = os.path.join(OUT_DIR, "stage8_printability.blend")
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
