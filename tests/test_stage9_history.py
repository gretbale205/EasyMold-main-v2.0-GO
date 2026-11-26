"""Stage 9A Real Blender 5.3 Tests — Project History & Revision Diff Engine.

Covers all 7 mandatory scenarios:
1. Empty project -> save_snapshot creates rev=1
2. Identical content 2x -> no new rev created, returns existing rev
3. Different content -> creates rev=2, diff_revisions shows 1 status_changes entry
4. diff_revisions(1, 2) -> parameter diffs accurate
5. 51 snapshots -> prune_history(50) deletes rev=1
6. Corrupted rev_003.json -> list_revisions marks CORRUPTED without crashing
7. Same snapshot 3x -> identical SHA-256 (timestamp normalized)
+ Saves history_index_example.json, revision_diff_example.json, stage9_history.blend.
"""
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

phe = importlib.import_module(f"{PKG_NAME}.project_history_engine")

OUT_DIR = os.path.join(REPO_ROOT, "tests", "out", "stage9")
os.makedirs(OUT_DIR, exist_ok=True)


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    tmp_dir = tempfile.mkdtemp(prefix="easymold_hist_")
    try:
        p1 = {
            "summary_status": "FAIL",
            "stage_results": {"STAGE7_MECHANICAL_SAFETY": "FAIL", "STAGE8A_MESH_INTEGRITY": "PASS"},
            "parameters": {"mold_material": "PLA", "nozzle_diameter_mm": 0.4},
            "bom": {"bolts": ["B1", "B2"], "pins": ["K1"]},
        }
        p2 = {
            "summary_status": "PASS",
            "stage_results": {"STAGE7_MECHANICAL_SAFETY": "PASS", "STAGE8A_MESH_INTEGRITY": "PASS"},
            "parameters": {"mold_material": "ABS", "nozzle_diameter_mm": 0.4},
            "bom": {"bolts": ["B1", "B2", "B3", "B4"], "pins": ["K1"]},
        }

        # Test 1: Empty project -> rev=1
        m1 = phe.save_snapshot(None, label="initial_pla", source="gate", history_dir=tmp_dir, payload=p1)
        check("T1_first_snapshot_rev1", m1.rev == 1 and os.path.exists(m1.path), "rev=1", f"rev={m1.rev}")

        # Test 2: Identical content 2x -> no new rev, returns existing rev=1
        m1_dup = phe.save_snapshot(None, label="initial_pla_again", source="gate", history_dir=tmp_dir, payload=p1)
        check(
            "T2_duplicate_no_new_rev",
            m1_dup.rev == 1 and m1_dup.duplicate_of == 1 and len(phe.list_revisions(tmp_dir)) == 1,
            "rev=1, duplicate_of=1, total=1",
            f"rev={m1_dup.rev}, dup={m1_dup.duplicate_of}, total={len(phe.list_revisions(tmp_dir))}",
        )

        # Test 3 & 4: Different content -> rev=2, diff has 1 status_change + param_changes
        m2 = phe.save_snapshot(None, label="switched_abs", source="gate", history_dir=tmp_dir, payload=p2)
        diff = phe.diff_revisions(1, 2, history_dir=tmp_dir)
        check(
            "T3_diff_status_change",
            m2.rev == 2 and len(diff.status_changes) == 1 and diff.status_changes[0]["from"] == "FAIL" and diff.status_changes[0]["to"] == "PASS",
            "rev=2, 1 status change FAIL->PASS",
            f"rev={m2.rev}, changes={diff.status_changes}",
        )
        check(
            "T4_diff_param_and_bom",
            any(c["path"] == "mold_material" and c["from"] == "PLA" and c["to"] == "ABS" for c in diff.param_changes)
            and len(diff.bom_changes) >= 1,
            "mold_material PLA->ABS + bom change",
            f"params={diff.param_changes}, bom={len(diff.bom_changes)}",
        )

        # Export example history_index & revision_diff for Stage 9 deliverables
        shutil.copy2(os.path.join(tmp_dir, "history_index.json"), os.path.join(OUT_DIR, "history_index_example.json"))
        with open(os.path.join(OUT_DIR, "revision_diff_example.json"), "w", encoding="utf-8") as f:
            json.dump(diff.to_dict(), f, ensure_ascii=False, indent=2)

        # Test 6 (before prune): Corrupted rev_003.json -> CORRUPTED without crash
        p3 = dict(p2, parameters={"mold_material": "ASA", "nozzle_diameter_mm": 0.4})
        m3 = phe.save_snapshot(None, label="asa_test", source="manual", history_dir=tmp_dir, payload=p3)
        with open(m3.path, "w", encoding="utf-8") as f:
            f.write("{corrupted_json!!")
        revs = phe.list_revisions(tmp_dir)
        r3_meta = next((r for r in revs if r.rev == 3), None)
        check(
            "T6_corrupted_rev_no_crash",
            r3_meta is not None and r3_meta.summary_status == "CORRUPTED",
            "rev 3 marked CORRUPTED",
            f"status={r3_meta.summary_status if r3_meta else None}",
        )

        # Test 5: 51 snapshots -> prune(50) deletes rev=1
        tmp_prune = tempfile.mkdtemp(prefix="easymold_prune_")
        try:
            for i in range(1, 52):
                phe.save_snapshot(None, label=f"r{i}", source="manual", history_dir=tmp_prune, payload={"summary_status": "PASS", "n": i})
            deleted = phe.prune_history(50, history_dir=tmp_prune)
            remaining = phe.list_revisions(tmp_prune)
            check(
                "T5_prune_51_to_50",
                deleted == 1 and len(remaining) == 50 and remaining[0].rev == 2,
                "deleted=1, remaining=50, first_rev=2",
                f"deleted={deleted}, remaining={len(remaining)}, first_rev={remaining[0].rev if remaining else None}",
            )
        finally:
            shutil.rmtree(tmp_prune, ignore_errors=True)

        # Test 7: 3x SHA-256 determinism (timestamp normalized)
        h1 = phe.compute_snapshot_sha256(dict(p2, timestamp="2026-01-01T00:00:00Z"))
        h2 = phe.compute_snapshot_sha256(dict(p2, timestamp="2026-06-15T12:30:00Z"))
        h3 = phe.compute_snapshot_sha256(dict(p2, timestamp="2026-12-31T23:59:59Z"))
        check(
            "T7_determinism_3x_sha256",
            h1 == h2 == h3,
            "identical SHA-256 across 3 timestamps",
            f"{h1[:12]} == {h2[:12]} == {h3[:12]}",
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    blend_path = os.path.join(OUT_DIR, "stage9_history.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    check("T7_blend_saved", os.path.exists(blend_path), "blend exists", blend_path)

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
