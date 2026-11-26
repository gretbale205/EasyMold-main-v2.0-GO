"""Stage 10E.2 Real Blender 5.3 Tests — Checksum-Protected Backup & Restore Manager."""
import importlib
import json
import os
import shutil
import sys
import tempfile

import bpy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

easymold = importlib.import_module(PKG_NAME)
bm = importlib.import_module(f"{PKG_NAME}.backup_manager")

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
    scene = bpy.context.scene
    scene.easymold_props.mold_material = "ABS"
    scene.easymold_props.margin = 12.5
    scene.easymold_print_settings.nozzle_diameter_mm = 0.6

    tmp = tempfile.mkdtemp(prefix="easymold_bkp_")
    try:
        # 1. Create backup & list
        meta = bm.create_backup(scene, tmp, label="state_a")
        listed = bm.list_backups(tmp)
        check("T1_create_and_list_backup", len(listed) == 1 and os.path.isfile(meta.path), "1 backup file", len(listed))

        # 2. Mutate settings & restore -> exact values & checksum match
        scene.easymold_props.mold_material = "PLA"
        scene.easymold_props.margin = 8.0
        scene.easymold_print_settings.nozzle_diameter_mm = 0.4
        rest = bm.restore_backup(scene, meta.path)
        check(
            "T2_restore_exact_values",
            rest["ok"] and scene.easymold_props.mold_material == "ABS" and abs(scene.easymold_props.margin - 12.5) < 1e-4 and abs(scene.easymold_print_settings.nozzle_diameter_mm - 0.6) < 1e-4,
            "ABS, margin=12.5, nozzle=0.6",
            f"mat={scene.easymold_props.mold_material}, m={scene.easymold_props.margin}, noz={scene.easymold_print_settings.nozzle_diameter_mm}",
        )

        # 3. Tampered backup file -> FAIL CHECKSUM_MISMATCH
        doc = json.load(open(meta.path, encoding="utf-8"))
        doc["settings"]["easymold_props"]["margin"] = 99.0
        with open(meta.path, "w", encoding="utf-8") as f:
            json.dump(doc, f)
        rest_bad = bm.restore_backup(scene, meta.path)
        check("T3_tampered_checksum_FAIL", (not rest_bad["ok"]) and "CHECKSUM_MISMATCH" in rest_bad["reason"], "FAIL CHECKSUM_MISMATCH", rest_bad["reason"])

        # 4. Missing backup file -> FAIL without crash
        rest_miss = bm.restore_backup(scene, os.path.join(tmp, "nonexistent.json"))
        check("T4_missing_backup_FAIL", not rest_miss["ok"], "ok=False", rest_miss)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    blend_path = os.path.join(OUT_DIR, "stage10_backup.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    check("T4_blend_saved", os.path.exists(blend_path), "blend exists", blend_path)

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
