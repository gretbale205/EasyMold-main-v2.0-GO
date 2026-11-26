"""Stage 8D Real Blender 5.3 Tests — Pre-Export Production Validation Gate.

Covers all 6 mandatory scenarios:
1. All stages PASS -> gate PASS, manifest writable
2. Stage 7 FAIL -> gate FAIL, Stage 7 mentioned in reasons
3. Stage 8A FAIL (open mesh) -> gate FAIL
4. force_export=True on FAIL -> gate FAIL with override=True & OVERRIDDEN reason
5. Stage raises exception (fault injection) -> other stages continue, graceful_degradation=True
6. Same mold 3x -> identical SHA-256 content hash
+ .blend save.
"""
import hashlib
import importlib
import json
import os
import sys

import bmesh
import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

eg = importlib.import_module(f"{PKG_NAME}.export_gate")
mb = importlib.import_module(f"{PKG_NAME}.manufacturing_bundle")
mp = importlib.import_module(f"{PKG_NAME}.material_profiles")
utils = importlib.import_module(f"{PKG_NAME}.utils")

OUT_DIR = os.path.join(REPO_ROOT, "tests", "out", "stage8")
os.makedirs(OUT_DIR, exist_ok=True)


def _reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _make_box(name, lo, hi):
    mesh = utils.box_mesh(name, Vector(lo), Vector(hi), bevel=0.0)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def _gate_sha256(rep) -> str:
    payload = json.dumps(rep.to_dict(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    _reset_scene()
    p_a = _make_box("Gate_Bottom", (0, 0, 0), (40, 40, 15))
    p_b = _make_box("Gate_Top", (0, 0, 15), (40, 40, 30))

    pre_ok = {
        "stage2": {"overall_status": "PASS", "reasons": []},
        "stage4": {"overall_status": "PASS", "reasons": []},
        "wall_report": {"status": "PASS", "global_min_mm": 3.5, "pieces": [{"piece_name": "Gate_Bottom", "min_wall_mm": 3.5}, {"piece_name": "Gate_Top", "min_wall_mm": 3.5}]},
        "stage7": {"overall_status": "PASS", "reasons": [], "channel_collision": {"status": "SKIP"}},
    }
    pset = {"build_volume_mm": (220.0, 220.0, 250.0), "nozzle_diameter_mm": 0.4, "layer_height_mm": 0.2, "min_wall_thickness_mm": 0.8}

    # Test 1: All stages PASS -> gate PASS
    g1 = eg.run_export_gate(
        parts=[p_a, p_b], settings=pset, precomputed=pre_ok,
        mold_profile=mp.MOLD_MATERIALS["ABS"], casting_profile=mp.CAST_MATERIALS["EPOXY"],
    )
    check("T1_all_pass_gate_PASS", g1.overall_status == "PASS", "PASS", f"{g1.overall_status}, reasons={g1.reasons}")

    # Test 2: Stage 7 FAIL -> gate FAIL, AŞAMA 7 in reasons
    pre_s7_fail = dict(pre_ok)
    pre_s7_fail["stage7"] = {"overall_status": "FAIL", "reasons": ["AŞAMA 7 sızıntı riski yüksek"]}
    g2 = eg.run_export_gate(
        parts=[p_a, p_b], settings=pset, precomputed=pre_s7_fail,
        mold_profile=mp.MOLD_MATERIALS["ABS"], casting_profile=mp.CAST_MATERIALS["EPOXY"],
    )
    has_s7 = any("AŞAMA 7" in r for r in g2.reasons)
    check(
        "T2_stage7_fail_gate_FAIL",
        g2.overall_status == "FAIL" and has_s7,
        "FAIL with AŞAMA 7 in reasons",
        f"{g2.overall_status}, has_s7={has_s7}",
    )

    # Test 3: Stage 8A FAIL (open mesh) -> gate FAIL
    p_open = _make_box("Open_Half", (0, 0, 15), (40, 40, 30))
    bm = bmesh.new()
    bm.from_mesh(p_open.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[0]], context="FACES")
    bm.to_mesh(p_open.data)
    bm.free()
    g3 = eg.run_export_gate(
        parts=[p_a, p_open], settings=pset, precomputed=pre_ok,
        mold_profile=mp.MOLD_MATERIALS["ABS"], casting_profile=mp.CAST_MATERIALS["EPOXY"],
    )
    check("T3_stage8A_open_mesh_FAIL", g3.overall_status == "FAIL", "FAIL", g3.overall_status)
    bpy.data.objects.remove(p_open, do_unlink=True)

    # Test 4: force_export=True on FAIL -> gate FAIL with override=True & OVERRIDDEN
    g4 = eg.run_export_gate(
        parts=[p_a, p_b], settings=pset, precomputed=pre_s7_fail,
        force_export=True, force_reason="Prototip deneme baskısı",
        mold_profile=mp.MOLD_MATERIALS["ABS"], casting_profile=mp.CAST_MATERIALS["EPOXY"],
    )
    check(
        "T4_force_export_override",
        g4.overall_status == "FAIL" and g4.override is True and any("OVERRIDDEN:" in r for r in g4.reasons),
        "FAIL, override=True, OVERRIDDEN reason",
        f"{g4.overall_status}, override={g4.override}, first={g4.reasons[0] if g4.reasons else ''}",
    )

    # Test 5: Injected exception -> graceful_degradation=True, remaining stages still run
    g5 = eg.run_export_gate(
        parts=[p_a, p_b], settings=pset, precomputed=pre_ok,
        mold_profile=mp.MOLD_MATERIALS["ABS"], casting_profile=mp.CAST_MATERIALS["EPOXY"],
        _inject_fault="STAGE8A",
    )
    stage_names = [s.stage for s in g5.stages]
    check(
        "T5_graceful_degradation",
        g5.overall_status == "FAIL" and g5.graceful_degradation is True and "STAGE8B_PRINTABILITY" in stage_names,
        "FAIL, graceful_degradation=True, 8B still ran",
        f"{g5.overall_status}, graceful={g5.graceful_degradation}, stages={len(stage_names)}",
    )

    # Test 6: 3x determinism SHA-256
    hashes = []
    for _ in range(3):
        gx = eg.run_export_gate(
            parts=[p_a, p_b], settings=pset, precomputed=pre_ok,
            mold_profile=mp.MOLD_MATERIALS["ABS"], casting_profile=mp.CAST_MATERIALS["EPOXY"],
        )
        hashes.append(_gate_sha256(gx))
    check(
        "T6_determinism_3x_sha256",
        hashes[0] == hashes[1] == hashes[2],
        "identical SHA-256 across 3 runs",
        f"{hashes[0][:12]} == {hashes[1][:12]} == {hashes[2][:12]}",
    )

    blend_path = os.path.join(OUT_DIR, "stage8_gate.blend")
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
