"""Stage 10B Real Blender 5.3 Tests — Isolated Variant Runner, 7-Field Cache, Timeout & Cancel.

Covers all 6 mandatory scenarios:
1. Real sandbox run on 30mm cube -> builds real pieces, runs Stage 2-8, ZERO leak to original scene
   (object count, collection count, source vertex/face count, props values identical before & after!)
2. 7-field cache key completeness & cache hit:
   - Missing field -> CACHE_KEY_INCOMPLETE (cache refused)
   - Changing ANY of the 7 fields -> different cache key
   - 2nd identical run -> cache_hit=True with identical metrics
3. SKIP config -> returns status="SKIP" immediately without calling multi_part_engine
4. Stage-boundary timeout -> status="TIMEOUT" + ZERO scene/mesh leak in finally
5. Cancel flag (`scene["easymold_variant_cancel"] = True`) -> status="CANCELLED" + ZERO leak
6. Corrupted cache file -> ignored gracefully and recomputed without crashing
+ Saves stage10_variant_runner.blend.
"""
import importlib
import os
import shutil
import sys
import tempfile
from unittest import mock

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
mpe = importlib.import_module(f"{PKG_NAME}.multi_part_engine")
mp = importlib.import_module(f"{PKG_NAME}.material_profiles")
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
    props = scene.easymold_props
    props.mold_material = "ABS"
    props.cast_material = "EPOXY"
    props.margin = 10.0

    cube = bpy.data.objects.new("Runner_Cube", utils.box_mesh("RC", Vector((0, 0, 0)), Vector((30, 30, 30))))
    scene.collection.objects.link(cube)
    bpy.context.view_layer.update()

    orig_verts = len(cube.data.vertices)
    orig_faces = len(cube.data.polygons)
    orig_objs = set(bpy.data.objects.keys())
    orig_colls = set(bpy.data.collections.keys())
    orig_margin = props.margin
    orig_mesh_hash = vr.compute_mesh_geometry_sha256(cube)

    hint = ma.analyze_model(cube)
    v1 = vg.generate_variants(hint, props)[0]

    tmp_cache = tempfile.mkdtemp(prefix="easymold_vcache_")
    try:
        # Test 1: Real sandbox run + STRICT original scene isolation proof
        r1 = vr.run_single_variant(cube, v1, context=bpy.context, fast_mode=True, cache_dir=tmp_cache)
        after_objs = set(bpy.data.objects.keys())
        after_colls = set(bpy.data.collections.keys())
        after_hash = vr.compute_mesh_geometry_sha256(cube)
        check(
            "T1_sandbox_run_and_zero_scene_leak",
            r1.status in ("PASS", "WARNING", "FAIL")
            and r1.actual_pieces == 2
            and len(cube.data.vertices) == orig_verts
            and len(cube.data.polygons) == orig_faces
            and after_hash == orig_mesh_hash
            and after_objs == orig_objs
            and after_colls == orig_colls
            and abs(props.margin - orig_margin) < 1e-6,
            "2 pieces evaluated + 0 leaked objects/collections + identical source mesh & props",
            f"st={r1.status}, pcs={r1.actual_pieces}, objs_eq={after_objs == orig_objs}, hash_eq={after_hash == orig_mesh_hash}",
        )

        # Test 2a: 7-field cache key completeness guard
        k_bad, warn_bad = vr.compute_variant_cache_key(cube, v1, None, mp.CAST_MATERIALS["EPOXY"], {"nozzle_diameter_mm": 0.4}, {"sealing_gap_warn_mm": 0.1})
        check("T2a_incomplete_cache_key_refused", k_bad is None and warn_bad == "CACHE_KEY_INCOMPLETE", "None + CACHE_KEY_INCOMPLETE", f"{k_bad}, {warn_bad}")

        # Test 2b: Changing a field changes cache key
        k_a, _ = vr.compute_variant_cache_key(cube, v1, mp.MOLD_MATERIALS["ABS"], mp.CAST_MATERIALS["EPOXY"], {"nozzle_diameter_mm": 0.4}, {"sealing_gap_warn_mm": 0.1})
        k_b, _ = vr.compute_variant_cache_key(cube, v1, mp.MOLD_MATERIALS["PLA"], mp.CAST_MATERIALS["EPOXY"], {"nozzle_diameter_mm": 0.4}, {"sealing_gap_warn_mm": 0.1})
        check("T2b_cache_key_sensitive_to_fields", k_a is not None and k_b is not None and k_a != k_b, "distinct SHA-256 keys", f"{k_a[:10]} != {k_b[:10]}")

        # Test 2c: 2nd identical run hits disk cache
        r1_cached = vr.run_single_variant(cube, v1, context=bpy.context, fast_mode=True, cache_dir=tmp_cache)
        check("T2c_cache_hit_on_second_run", r1_cached.cache_hit is True and r1_cached.metrics == r1.metrics, "cache_hit=True, same metrics", f"hit={r1_cached.cache_hit}")

        # Test 6: Corrupted cache file -> ignored gracefully & recomputed
        cfile = os.path.join(tmp_cache, f"variant_cache_{r1.cache_key[:16]}.json")
        with open(cfile, "w", encoding="utf-8") as f:
            f.write("{corrupted_cache!!")
        r1_recomp = vr.run_single_variant(cube, v1, context=bpy.context, fast_mode=True, cache_dir=tmp_cache)
        check("T6_corrupted_cache_recomputes", r1_recomp.cache_hit is False and r1_recomp.actual_pieces == 2, "cache_hit=False, recomputed", f"hit={r1_recomp.cache_hit}, pcs={r1_recomp.actual_pieces}")

        # Test 3: SKIP config never calls multi_part_engine
        skip_cfg = vg.generate_variants(ma.analyze_model(None))[0]
        with mock.patch.object(mpe, "prepare_cavity_base", wraps=mpe.prepare_cavity_base) as spy_mpe:
            r_skip = vr.run_single_variant(cube, skip_cfg, context=bpy.context)
            mpe_calls = spy_mpe.call_count
        check("T3_skip_config_short_circuits", r_skip.status == "SKIP" and mpe_calls == 0, "SKIP, 0 multi_part_engine calls", f"{r_skip.status}, calls={mpe_calls}")

        # Test 4: Stage-boundary timeout -> status=TIMEOUT + ZERO scene leak
        r_to = vr.run_single_variant(cube, v1, context=bpy.context, timeout_sec=0.05, _inject_stage_delay=0.08)
        check(
            "T4_timeout_cleans_sandbox",
            r_to.status == "TIMEOUT" and set(bpy.data.objects.keys()) == orig_objs and set(bpy.data.collections.keys()) == orig_colls,
            "TIMEOUT + 0 leaked objects",
            f"{r_to.status}, objs_eq={set(bpy.data.objects.keys()) == orig_objs}",
        )

        # Test 5: Cancel flag -> status=CANCELLED + ZERO scene leak
        scene["easymold_variant_cancel"] = True
        r_can = vr.run_single_variant(cube, v1, context=bpy.context)
        scene["easymold_variant_cancel"] = False
        check(
            "T5_cancel_flag_stops_cleanly",
            r_can.status == "CANCELLED" and set(bpy.data.objects.keys()) == orig_objs,
            "CANCELLED + 0 leaked objects",
            f"{r_can.status}, objs_eq={set(bpy.data.objects.keys()) == orig_objs}",
        )
    finally:
        shutil.rmtree(tmp_cache, ignore_errors=True)

    blend_path = os.path.join(OUT_DIR, "stage10_variant_runner.blend")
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
