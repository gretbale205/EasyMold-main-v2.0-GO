"""Stage 10E.1 Real Blender 5.3 Tests — Large Mesh (50k+ faces) Verification."""
import importlib
import os
import sys

import bpy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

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
    rep = sv.verify_large_mesh(context=bpy.context)
    check("T1_large_mesh_50k_faces", rep["face_count"] >= 50000, ">= 50000 faces", rep["face_count"])
    check("T2_large_mesh_watertight_PASS", rep["status"] == "PASS" and rep["watertight"], "PASS, watertight=True", f"{rep['status']}, wt={rep['watertight']}, t={rep['elapsed_sec']}s")
    check("T3_large_mesh_no_leak", len(bpy.data.objects) == 0, "0 leftover objects", len(bpy.data.objects))

    blend_path = os.path.join(OUT_DIR, "stage10_large_mesh.blend")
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
