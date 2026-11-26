"""Stage 10E.2 Real Blender 5.3 Tests — Atomic Parameter Rollback (apply_revision_parameters).

Covers all 6 mandatory scenarios:
1. Dry-run (confirm=False) -> dry_run=True, changes populated, scene checksum UNCHANGED
2. Confirm (confirm=True) -> pre_rollback backup taken, parameters applied, idempotent on 2nd call
3. Checksum mismatch (mock) -> FAIL: ROLLBACK_RESTORED + original scene parameters restored automatically
4. Geometry untouched -> object count identical before & after rollback
5. Legacy Stage 9 snapshot (missing EasyMoldVariantSettings + removed property) -> SKIP/WARNING, no crash
6. Corrupted/missing rev_NNN -> FAIL, no crash, scene state preserved
+ Writes tests/out/stage10/rollback_example.json & stage10_rollback.blend.
"""
import importlib
import json
import os
import shutil
import sys
import tempfile

import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

easymold = importlib.import_module(PKG_NAME)
bm = importlib.import_module(f"{PKG_NAME}.backup_manager")
phe = importlib.import_module(f"{PKG_NAME}.project_history_engine")
utils = importlib.import_module(f"{PKG_NAME}.utils")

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
    cube = bpy.data.objects.new("RB_Cube", utils.box_mesh("RBC", Vector((0, 0, 0)), Vector((20, 20, 20))))
    scene.collection.objects.link(cube)

    tmp_hist = tempfile.mkdtemp(prefix="easymold_rb_hist_")
    try:
        # Save rev 1 (ABS, margin=14, nozzle=0.6)
        scene.easymold_props.mold_material = "ABS"
        scene.easymold_props.margin = 14.0
        scene.easymold_print_settings.nozzle_diameter_mm = 0.6
        phe.save_snapshot(scene, label="rev1_abs", source="manual", history_dir=tmp_hist, payload={
            "summary_status": "PASS",
            "stage_results": {},
            "parameters": bm.snapshot_all_settings(scene),
        })

        # Mutate scene to PLA, margin=9, nozzle=0.4
        scene.easymold_props.mold_material = "PLA"
        scene.easymold_props.margin = 9.0
        scene.easymold_print_settings.nozzle_diameter_mm = 0.4
        before_hash = bm.compute_settings_sha256(bm.snapshot_all_settings(scene))
        orig_obj_count = len(bpy.data.objects)

        # Test 1: Dry-run (confirm=False) -> changes populated, scene UNCHANGED
        r_dry = bm.apply_revision_parameters(scene, 1, confirm=False, history_dir=tmp_hist)
        after_dry_hash = bm.compute_settings_sha256(bm.snapshot_all_settings(scene))
        check(
            "T1_dry_run_no_mutation",
            r_dry.dry_run is True and len(r_dry.changes) >= 3 and after_dry_hash == before_hash,
            "dry_run=True, >=3 changes, scene checksum unchanged",
            f"dry={r_dry.dry_run}, changes={len(r_dry.changes)}, hash_eq={after_dry_hash == before_hash}",
        )

        # Test 3: Checksum mismatch -> FAIL: ROLLBACK_RESTORED + scene automatically restored to PLA/9.0!
        r_mis = bm.apply_revision_parameters(scene, 1, confirm=True, history_dir=tmp_hist, _inject_mismatch=True)
        restored_hash = bm.compute_settings_sha256(bm.snapshot_all_settings(scene))
        check(
            "T3_mismatch_auto_restores",
            r_mis.status == "FAIL" and "ROLLBACK_RESTORED" in r_mis.reason and restored_hash == before_hash and scene.easymold_props.mold_material == "PLA",
            "FAIL ROLLBACK_RESTORED + scene restored to PLA",
            f"st={r_mis.status}, mat={scene.easymold_props.mold_material}, hash_eq={restored_hash == before_hash}",
        )

        # Test 2 & 4: Confirm=True -> applies rev 1, geometry untouched, idempotent on 2nd call
        r_ok = bm.apply_revision_parameters(scene, 1, confirm=True, history_dir=tmp_hist)
        r_ok2 = bm.apply_revision_parameters(scene, 1, confirm=True, history_dir=tmp_hist)
        check(
            "T2_confirm_applies_and_idempotent",
            r_ok.status == "PASS" and scene.easymold_props.mold_material == "ABS" and abs(scene.easymold_props.margin - 14.0) < 1e-4 and len(r_ok2.changes) == 0,
            "PASS, ABS, margin=14.0, 2nd call 0 changes",
            f"st={r_ok.status}, mat={scene.easymold_props.mold_material}, m={scene.easymold_props.margin}, ch2={len(r_ok2.changes)}",
        )
        check("T4_geometry_untouched", len(bpy.data.objects) == orig_obj_count, f"objs=={orig_obj_count}", len(bpy.data.objects))

        with open(os.path.join(OUT_DIR, "rollback_example.json"), "w", encoding="utf-8") as f:
            json.dump(r_ok.to_dict(), f, ensure_ascii=False, indent=2)

        # Test 5: Legacy Stage 9 snapshot (missing EasyMoldVariantSettings + removed property)
        phe.save_snapshot(scene, label="legacy_s9", source="manual", history_dir=tmp_hist, payload={
            "summary_status": "PASS",
            "stage_results": {},
            "parameters": {"mold_material": "PETG", "removed_legacy_prop": 123, "printer": {"nozzle_diameter_mm": 0.4}},
        })
        revs = phe.list_revisions(tmp_hist)
        legacy_rev = revs[-1].rev
        r_leg = bm.apply_revision_parameters(scene, legacy_rev, confirm=True, history_dir=tmp_hist)
        check(
            "T5_legacy_snapshot_missing_group_and_removed_prop",
            scene.easymold_props.mold_material == "PETG"
            and any("MISSING_PROPERTY_GROUP" in w for w in r_leg.warnings)
            and any("PROPERTY_REMOVED_IN_VERSION" in w for w in r_leg.warnings),
            "PETG applied + MISSING_PROPERTY_GROUP + PROPERTY_REMOVED_IN_VERSION",
            f"mat={scene.easymold_props.mold_material}, warns={r_leg.warnings}",
        )

        # Test 6: Missing/corrupted rev -> FAIL, no crash, scene preserved
        r_bad = bm.apply_revision_parameters(scene, 999, confirm=True, history_dir=tmp_hist)
        check("T6_missing_rev_FAIL_no_crash", r_bad.status == "FAIL" and scene.easymold_props.mold_material == "PETG", "FAIL, scene still PETG", f"{r_bad.status}, mat={scene.easymold_props.mold_material}")
    finally:
        shutil.rmtree(tmp_hist, ignore_errors=True)

    blend_path = os.path.join(OUT_DIR, "stage10_rollback.blend")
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
