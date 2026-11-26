"""Stage 9B.1 Real Blender 5.3 Tests — Report Data Collector.

Covers all 5 mandatory scenarios:
1. All cached reports present -> all stage_results populated
2. Missing Stage 7 report -> STAGE7_MECHANICAL_SAFETY == NO_DATA, no crash
3. Collected dict is JSON-serializable (datetime as ISO string)
4. include_images=False -> images empty, rest unchanged
5. Determinism: 3x collect -> identical SHA-256 (timestamp & images excluded)
+ .blend save.
"""
import importlib
import json
import os
import sys

import bpy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

easymold = importlib.import_module(PKG_NAME)
rdc = importlib.import_module(f"{PKG_NAME}.report_data_collector")

OUT_DIR = os.path.join(REPO_ROOT, "tests", "out", "stage9")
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

    # Test 2 (empty scene first): missing Stage 7 -> NO_DATA, no crash
    d_empty = rdc.collect_report_data(scene)
    check(
        "T2_missing_stage7_NO_DATA",
        d_empty["stage_results"]["STAGE7_MECHANICAL_SAFETY"]["status"] == "NO_DATA",
        "NO_DATA",
        d_empty["stage_results"]["STAGE7_MECHANICAL_SAFETY"]["status"],
    )

    # Populate cached gate + Stage 7 JSON on scene
    scene.easymold_last_export_gate = json.dumps({
        "overall_status": "PASS",
        "stages": [
            {"stage": "STAGE2_DEMOLDING", "status": "PASS", "reasons": [], "commit_hash_reference": "abc1234"},
            {"stage": "STAGE4_FASTENING", "status": "PASS", "reasons": [], "commit_hash_reference": "abc1234"},
            {"stage": "STAGE6_THERMAL_WALL", "status": "PASS", "reasons": [], "commit_hash_reference": "abc1234"},
            {"stage": "STAGE7_MECHANICAL_SAFETY", "status": "PASS", "reasons": [], "commit_hash_reference": "abc1234"},
            {"stage": "STAGE8A_MESH_INTEGRITY", "status": "PASS", "reasons": [], "commit_hash_reference": "abc1234"},
            {"stage": "STAGE8B_PRINTABILITY", "status": "PASS", "reasons": [], "commit_hash_reference": "abc1234"},
            {"stage": "STAGE8C_FEATURE_GEOMETRY", "status": "PASS", "reasons": [], "commit_hash_reference": "abc1234"},
        ],
    })

    # Test 1: All reports present -> all stage_results populated (none NO_DATA)
    d_full = rdc.collect_report_data(scene, image_paths=[{"path": "a.png", "caption": "Shot 1"}])
    all_pop = all(v["status"] == "PASS" for v in d_full["stage_results"].values())
    check("T1_all_stages_populated", all_pop, "all 7 stages PASS", [v["status"] for v in d_full["stage_results"].values()])

    # Test 3: JSON-serializable
    serialized = json.dumps(d_full, ensure_ascii=False)
    check("T3_json_serializable", len(serialized) > 100 and isinstance(d_full["meta"]["timestamp"], str), "valid JSON string", f"len={len(serialized)}")

    # Test 4: include_images=False -> images empty, rest unchanged
    d_noimg = rdc.collect_report_data(scene, include_images=False, image_paths=[{"path": "a.png", "caption": "Shot 1"}])
    check(
        "T4_include_images_false",
        len(d_noimg["images"]) == 0 and rdc.compute_report_data_sha256(d_noimg) == rdc.compute_report_data_sha256(d_full),
        "images=[], same content SHA-256",
        f"imgs={len(d_noimg['images'])}",
    )

    # Test 5: 3x Determinism SHA-256
    h1 = rdc.compute_report_data_sha256(rdc.collect_report_data(scene, timestamp="2026-01-01T00:00:00Z"))
    h2 = rdc.compute_report_data_sha256(rdc.collect_report_data(scene, timestamp="2026-06-01T00:00:00Z"))
    h3 = rdc.compute_report_data_sha256(rdc.collect_report_data(scene, timestamp="2026-12-01T00:00:00Z"))
    check("T5_determinism_3x_sha256", h1 == h2 == h3, "identical SHA-256", f"{h1[:12]} == {h2[:12]} == {h3[:12]}")

    blend_path = os.path.join(OUT_DIR, "stage9_collector.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    check("T5_blend_saved", os.path.exists(blend_path), "blend exists", blend_path)

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
