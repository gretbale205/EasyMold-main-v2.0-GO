"""Stage 10E.1 Real Blender 5.3 Tests — 6 Diverse Geometries x Part Count Matrix (12 Scenarios).

Runs G1-G6 across 2/4/6/8/12 parts (12 cells total) with per-cell timeout isolation,
verifies zero CRASHED and zero silent SKIP, and prints full (geometry, parts, status, elapsed_sec) table.
"""
import importlib
import os
import sys

import bpy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

easymold = importlib.import_module(PKG_NAME)
sv = importlib.import_module(f"{PKG_NAME}.system_verification")

OUT_DIR = os.path.join(REPO_ROOT, "tests", "out", "stage10")
os.makedirs(OUT_DIR, exist_ok=True)


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        easymold.register()
    except Exception:
        pass
    bpy.context.scene.easymold_props.mold_material = "ABS"
    bpy.context.scene.easymold_props.cast_material = "EPOXY"

    rep = sv.verify_diverse_geometries(context=bpy.context)
    print("\n--- 12-CELL DIVERSE GEOMETRY MATRIX ---")
    for c in rep["cells"]:
        print(f"  {c['geometry']} ({c['target_parts']:>2}p, {c['face_count']:>6} faces): status={c['status']:<7} elapsed={c['elapsed_sec']:.2f}s")
    print("---------------------------------------")

    check("T1_12_cells_executed", rep["cell_count"] == 12, "12 cells", rep["cell_count"])
    crashed = [c for c in rep["cells"] if c["status"] == "CRASHED"]
    skipped = [c for c in rep["cells"] if c["status"] == "SKIP"]
    check("T2_zero_crashed_zero_silent_SKIP", len(crashed) == 0 and len(skipped) == 0, "0 CRASHED, 0 SKIP", f"crashed={len(crashed)}, skipped={len(skipped)}")

    # Verify all 6 geometries G1..G6 represented
    geos = sorted({c["geometry"] for c in rep["cells"]})
    check("T3_all_6_geometries_covered", geos == ["G1", "G2", "G3", "G4", "G5", "G6"], "G1..G6", geos)

    blend_path = os.path.join(OUT_DIR, "stage10_diverse_geometries.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    check("T3_blend_saved", os.path.exists(blend_path), "blend exists", blend_path)

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
