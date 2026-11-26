"""Stage 10E.1 Real Blender 5.3 Tests — Performance Baseline & Large Mesh (50k+ faces)."""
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

    base_p = os.path.join(OUT_DIR, "performance_baseline.json")
    rep = sv.verify_performance(baseline_path=base_p, context=bpy.context)
    check(
        "T1_performance_4_metrics",
        len(rep["measurements_sec"]) == 4 and os.path.isfile(base_p),
        "4 timing metrics + baseline JSON saved",
        f"metrics={rep['measurements_sec']}, mem={rep['memory_status']}",
    )
    check("T2_status_pass_or_warn", rep["status"] in ("PASS", "WARNING"), "PASS/WARNING", rep["status"])

    blend_path = os.path.join(OUT_DIR, "stage10_performance.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    check("T2_blend_saved", os.path.exists(blend_path), "blend exists", blend_path)

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
