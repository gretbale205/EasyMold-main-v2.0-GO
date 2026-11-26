"""Stage 10D.1 Real Blender 5.3 Tests — Isolated Winner Simulation.

Covers all 4 mandatory scenarios:
1. Winner simulation runs Stage 5 animation in isolated sandbox & saves winner_simulation.blend
2. STRICT ORIGINAL SCENE ISOLATION: object set, source mesh SHA-256, AND keyframe count
   are 100% identical before & after simulate_winner()!
3. winner_config=None -> status=SKIP, no crash
4. Fill preview label explicitly tagged GEOMETRIC_FILL_PREVIEW (Non-CFD)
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

easymold = importlib.import_module(PKG_NAME)
ma = importlib.import_module(f"{PKG_NAME}.model_analyzer")
vg = importlib.import_module(f"{PKG_NAME}.variant_generator")
vr = importlib.import_module(f"{PKG_NAME}.variant_runner")
bds = importlib.import_module(f"{PKG_NAME}.best_design_simulator")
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
    cube = bpy.data.objects.new("Sim_Cube", utils.box_mesh("SC", Vector((0, 0, 0)), Vector((30, 30, 30))))
    scene.collection.objects.link(cube)
    bpy.context.view_layer.update()

    orig_objs = set(bpy.data.objects.keys())
    orig_colls = set(bpy.data.collections.keys())
    orig_mesh_hash = vr.compute_mesh_geometry_sha256(cube)
    orig_kf = bds.count_scene_keyframes(scene)

    hint = ma.analyze_model(cube)
    v1 = vg.generate_variants(hint, scene.easymold_props)[0]

    # Test 1 & 2: Simulate winner + save winner_simulation.blend + strict scene isolation proof
    sim_blend = os.path.join(OUT_DIR, "winner_simulation.blend")
    rep = bds.simulate_winner(cube, v1, context=bpy.context, save_blend_path=sim_blend)

    after_objs = set(bpy.data.objects.keys())
    after_colls = set(bpy.data.collections.keys())
    after_mesh_hash = vr.compute_mesh_geometry_sha256(cube)
    after_kf = bds.count_scene_keyframes(scene)

    check(
        "T1_winner_simulation_runs_and_saves_blend",
        rep.winner_id == "V1_MINIMAL" and rep.step_count >= 1 and os.path.isfile(sim_blend),
        "V1_MINIMAL, steps >= 1, winner_simulation.blend exists",
        f"winner={rep.winner_id}, st={rep.status}, steps={rep.step_count}, blend={os.path.isfile(sim_blend)}",
    )
    check(
        "T2_strict_original_scene_isolation",
        after_objs == orig_objs and after_colls == orig_colls and after_mesh_hash == orig_mesh_hash and after_kf == orig_kf,
        "objs_eq=True, colls_eq=True, mesh_hash_eq=True, keyframe_count_eq=True",
        f"objs_eq={after_objs == orig_objs}, mesh_hash_eq={after_mesh_hash == orig_mesh_hash}, kf={orig_kf}->{after_kf}",
    )

    # Test 3: winner_config=None -> SKIP, no crash
    rep_none = bds.simulate_winner(cube, None, context=bpy.context)
    check("T3_winner_none_SKIP", rep_none.status == "SKIP" and rep_none.winner_id is None, "SKIP, winner=None", f"{rep_none.status}, {rep_none.winner_id}")

    # Test 4: Non-CFD fill preview label
    check("T4_non_cfd_fill_label", rep.fill_preview_label == "GEOMETRIC_FILL_PREVIEW (Non-CFD)", "GEOMETRIC_FILL_PREVIEW (Non-CFD)", rep.fill_preview_label)

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
