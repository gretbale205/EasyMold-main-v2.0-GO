"""Stage 7C.1 Real Blender 5.3 Tests — BVH Channel / Joint / Bolt / Pin Collision.

Covers all 4 mandatory scenarios:
1. Channel 5 mm away from joint -> PASS
2. Channel 0.7 mm from joint -> FAIL
3. Channel-bolt distance 1.2 mm -> WARNING
4. Empty channel list -> SKIP
+ Single-part SKIP & .blend save.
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

cc = importlib.import_module(f"{PKG_NAME}.channel_collision")
utils = importlib.import_module(f"{PKG_NAME}.utils")

OUT_DIR = os.path.join(REPO_ROOT, "tests", "out", "stage7")
os.makedirs(OUT_DIR, exist_ok=True)


def _reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _make_box_obj(name, lo, hi):
    mesh = utils.box_mesh(name, Vector(lo), Vector(hi), bevel=0.0)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    # Two-part mold with mating joint plane at z = 20 mm (x: 0..40, y: 0..40)
    _reset_scene()
    p_a = _make_box_obj("Mold_Bottom", (0, 0, 0), (40, 40, 20))
    p_b = _make_box_obj("Mold_Top", (0, 0, 20), (40, 40, 40))

    # Test 1: Channel 5 mm away from joint (z = 25 mm) -> PASS
    ch_safe = [{"id": "POUR_SAFE", "type": "POUR", "start": (10, 20, 25), "end": (30, 20, 25), "radius_mm": 0.0}]
    rep1 = cc.detect_channel_collisions([p_a, p_b], ch_safe)
    check(
        "T1_channel_5mm_PASS",
        rep1.status == "PASS" and abs(rep1.min_joint_distance_mm - 5.0) < 0.05,
        "PASS, min_joint ~5.0 mm",
        f"{rep1.status}, min_joint={rep1.min_joint_distance_mm:.3f} mm",
    )

    # Test 2: Channel 0.7 mm from joint (z = 20.7 mm) -> FAIL
    ch_fail = [{"id": "VENT_CLOSE", "type": "VENT", "start": (10, 20, 20.7), "end": (30, 20, 20.7), "radius_mm": 0.0}]
    rep2 = cc.detect_channel_collisions([p_a, p_b], ch_fail)
    check(
        "T2_channel_07mm_FAIL",
        rep2.status == "FAIL" and abs(rep2.min_joint_distance_mm - 0.7) < 0.05,
        "FAIL, min_joint ~0.7 mm",
        f"{rep2.status}, min_joint={rep2.min_joint_distance_mm:.3f} mm",
    )

    # Test 3: Channel-bolt distance 1.2 mm (channel at y=20, z=28; bolt at y=21.2, z=28) -> WARNING
    ch_bolt_warn = [{"id": "POUR_BOLT", "type": "POUR", "start": (10, 20, 28), "end": (30, 20, 28), "radius_mm": 0.0}]
    bolts = [{"start": (20, 21.2, 0), "end": (20, 21.2, 40), "radius_mm": 0.0}]
    rep3 = cc.detect_channel_collisions([p_a, p_b], ch_bolt_warn, bolts=bolts)
    check(
        "T3_channel_bolt_12mm_WARNING",
        rep3.status == "WARNING" and abs(rep3.min_bolt_distance_mm - 1.2) < 0.05,
        "WARNING, min_bolt ~1.2 mm",
        f"{rep3.status}, min_bolt={rep3.min_bolt_distance_mm:.3f} mm",
    )

    blend_path = os.path.join(OUT_DIR, "stage7_channel_collision.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    check("T3_blend_saved", os.path.exists(blend_path), "blend exists", blend_path)

    # Test 4: Empty channel list -> SKIP
    rep4 = cc.detect_channel_collisions([p_a, p_b], [])
    check("T4_empty_channels_SKIP", rep4.status == "SKIP", "SKIP", rep4.status)

    # Test 5: Single part -> SKIP
    rep5 = cc.detect_channel_collisions([p_a], ch_safe)
    check("T5_single_part_SKIP", rep5.status == "SKIP", "SKIP", rep5.status)

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
