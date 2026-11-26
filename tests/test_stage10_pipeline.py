"""Stage 10D.2 Real Blender 5.3 Tests — Full Multi-Variant Pipeline, Confirmation Guard & Determinism.

Covers all mandatory scenarios:
1. Full pipeline (10A->10B->10C->10D) on 30mm cube -> winner selected, comparison table valid
2. All-SKIP empty model -> pipeline status=SKIP, winner_id=None, no crash
3. Pipeline cancel flag -> returns CANCELLED cleanly with 0 leaked objects
4. EASYMOLD_OT_apply_winner confirmation guard:
   - winner_apply_confirmed=False -> returns {'CANCELLED'}, 0 objects added
   - winner_apply_confirmed=True -> creates EM_Winner_* objects AND auto-resets winner_apply_confirmed=False!
5. Determinism: 2x/3x full pipeline -> identical variant_comparison.json body SHA-256 (timestamp excluded)
+ Writes variant_comparison_example.md/.json, decision_log_example.json, pipeline_determinism_sha256.txt, stage10_pipeline.blend.
"""
import importlib
import json
import os
import sys

import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

easymold = importlib.import_module(PKG_NAME)
vrep = importlib.import_module(f"{PKG_NAME}.variant_report")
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
    scene.easymold_props.mold_material = "ABS"
    scene.easymold_props.cast_material = "EPOXY"
    cube = bpy.data.objects.new("Pipe_Cube", utils.box_mesh("PC", Vector((0, 0, 0)), Vector((30, 30, 30))))
    scene.collection.objects.link(cube)
    bpy.context.view_layer.objects.active = cube
    bpy.context.view_layer.update()

    orig_objs = set(bpy.data.objects.keys())

    # Test 1: Full pipeline via operator
    res_op = bpy.ops.object.easymold_run_full_pipeline()
    last = vrep.get_last_pipeline_result(cube.name)
    check(
        "T1_full_pipeline_runs",
        res_op == {"FINISHED"} and last is not None and last["winner_id"] is not None and len(last["results"]) == 3,
        "FINISHED, winner selected, 3 variants",
        f"op={res_op}, winner={last['winner_id'] if last else None}, n={len(last['results']) if last else 0}",
    )

    # Save example artifacts
    if last and last.get("report"):
        with open(os.path.join(OUT_DIR, "variant_comparison_example.json"), "w", encoding="utf-8") as f:
            json.dump(last["report"], f, ensure_ascii=False, indent=2)
        with open(os.path.join(OUT_DIR, "variant_comparison_example.md"), "w", encoding="utf-8") as f:
            f.write(last["report"]["body"]["markdown_table"])
        with open(os.path.join(OUT_DIR, "decision_log_example.json"), "w", encoding="utf-8") as f:
            json.dump(last["report"]["body"]["decision_log"], f, ensure_ascii=False, indent=2)

    # Test 2: All-SKIP empty model -> pipeline status=SKIP, winner_id=None, no crash
    empty_o = bpy.data.objects.new("Empty_Model", bpy.data.meshes.new("EM"))
    scene.collection.objects.link(empty_o)
    out_empty = vrep.run_full_pipeline(empty_o, context=bpy.context)
    check(
        "T2_empty_model_all_SKIP",
        out_empty["status"] == "SKIP" and out_empty["winner_id"] is None and out_empty["simulation"].status == "SKIP",
        "SKIP, winner=None, sim=SKIP",
        f"st={out_empty['status']}, winner={out_empty['winner_id']}, sim={out_empty['simulation'].status}",
    )
    bpy.data.objects.remove(empty_o, do_unlink=True)

    # Test 3: Cancel flag -> CANCELLED + 0 leaked objects
    scene["easymold_variant_cancel"] = True
    out_can = vrep.run_full_pipeline(cube, context=bpy.context)
    scene["easymold_variant_cancel"] = False
    check(
        "T3_pipeline_cancel",
        out_can["status"] == "CANCELLED" and set(bpy.data.objects.keys()) == orig_objs,
        "CANCELLED + 0 leaked objects",
        f"st={out_can['status']}, objs_eq={set(bpy.data.objects.keys()) == orig_objs}",
    )

    # Test 5 (before applying winner to scene): 3x determinism on variant_comparison.json body SHA-256
    hashes = []
    for _ in range(3):
        ox = vrep.run_full_pipeline(cube, context=bpy.context, cache_key=cube.name)
        hashes.append(vrep.compute_comparison_body_sha256(ox["report"]))
    with open(os.path.join(OUT_DIR, "pipeline_determinism_sha256.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(hashes) + "\n")
    check(
        "T5_comparison_body_3x_determinism",
        hashes[0] == hashes[1] == hashes[2],
        "identical body SHA-256 across 3 runs",
        f"{hashes[0][:12]} == {hashes[1][:12]} == {hashes[2][:12]}",
    )

    # Test 4: EASYMOLD_OT_apply_winner confirmation guard
    vset = scene.easymold_variant_settings
    vset.winner_apply_confirmed = False
    res_unconf = bpy.ops.object.easymold_apply_winner()
    check(
        "T4a_apply_winner_blocked_without_confirm",
        res_unconf == {"CANCELLED"} and set(bpy.data.objects.keys()) == orig_objs,
        "CANCELLED + 0 objects added",
        f"res={res_unconf}, objs_eq={set(bpy.data.objects.keys()) == orig_objs}",
    )

    vset.winner_apply_confirmed = True
    res_conf = bpy.ops.object.easymold_apply_winner()
    em_objs = [o.name for o in bpy.data.objects if o.name.startswith("EM_Winner_")]
    check(
        "T4b_apply_winner_confirmed_creates_EM_Winner_and_resets_flag",
        res_conf == {"FINISHED"} and len(em_objs) >= 2 and (not vset.winner_apply_confirmed),
        "FINISHED + >=2 EM_Winner_* objs + confirm auto-reset to False",
        f"res={res_conf}, em_objs={em_objs}, flag={vset.winner_apply_confirmed}",
    )

    blend_path = os.path.join(OUT_DIR, "stage10_pipeline.blend")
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
