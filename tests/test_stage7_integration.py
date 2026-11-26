"""Stage 7D Real Blender 5.3 Integration Tests.

Covers:
1. Full run_mechanical_safety_suite() on 2-part mold -> all sub-reports populated, PASS
2. FAIL scenario -> overall=FAIL, reasons populated, no crash
3. 3x determinism check via canonical JSON + SHA-256 content hash (normalizing volatile keys)
4. Stage 6 pouring_engine + vent_engine integration -> channel_collision includes channel IDs
5. material_profiles.py override -> changes leak/bending output
6. UI panel activation rule: 0 parts -> inactive/SKIP, 1 part -> inactive/SKIP, 2+ parts -> active
7. Explode snapshot try/finally restore under injected exception -> state untouched
+ Saves tests/out/stage7/stage7_integration.blend.
"""
import hashlib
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
mse = importlib.import_module(f"{PKG_NAME}.mechanical_safety_engine")
mp = importlib.import_module(f"{PKG_NAME}.material_profiles")
pouring_engine = importlib.import_module(f"{PKG_NAME}.pouring_engine")
vent_engine = importlib.import_module(f"{PKG_NAME}.vent_engine")
ui = importlib.import_module(f"{PKG_NAME}.ui")
utils = importlib.import_module(f"{PKG_NAME}.utils")

OUT_DIR = os.path.join(REPO_ROOT, "tests", "out", "stage7")
os.makedirs(OUT_DIR, exist_ok=True)


def _reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        easymold.register()
    except Exception:
        pass


def _make_box_obj(name, lo, hi):
    mesh = utils.box_mesh(name, Vector(lo), Vector(hi), bevel=0.0)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def _normalize_for_hash(obj):
    volatile = {"time", "timestamp", "uuid", "id_ptr"}
    if isinstance(obj, dict):
        return {k: _normalize_for_hash(v) for k, v in sorted(obj.items()) if k not in volatile}
    if isinstance(obj, list):
        return [_normalize_for_hash(x) for x in obj]
    return obj


def _report_sha256(rep) -> str:
    norm = _normalize_for_hash(rep.to_dict())
    payload = json.dumps(norm, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    _reset_scene()

    # Build clean 2-part 40x40x30 mm mold + 4 symmetric bolts + safe channel
    p_a = _make_box_obj("IntMold_Bottom", (0, 0, 0), (40, 40, 15))
    p_b = _make_box_obj("IntMold_Top", (0, 0, 15), (40, 40, 30))
    bolts_4 = [
        {"origin": (6, 6, 15), "start": (6, 6, 0), "end": (6, 6, 30), "diameter": 4.0},
        {"origin": (34, 6, 15), "start": (34, 6, 0), "end": (34, 6, 30), "diameter": 4.0},
        {"origin": (6, 34, 15), "start": (6, 34, 0), "end": (6, 34, 30), "diameter": 4.0},
        {"origin": (34, 34, 15), "start": (34, 34, 0), "end": (34, 34, 30), "diameter": 4.0},
    ]
    ch_safe = [{"id": "POUR_MAIN", "type": "POUR", "start": (20, 20, 20), "end": (20, 20, 30), "radius_mm": 0.0}]

    # Test 1: Full suite PASS
    r1 = mse.run_mechanical_safety_suite(
        parts=[p_a, p_b],
        bolts=bolts_4,
        channels=ch_safe,
        mold_profile=mp.MOLD_MATERIALS["ABS"],
        casting_profile=mp.CAST_MATERIALS["EPOXY"],
        scene=bpy.context.scene,
    )
    check(
        "T1_full_suite_PASS",
        r1.overall_status == "PASS"
        and r1.sealing is not None
        and r1.clamp is not None
        and len(r1.bending) == 2
        and r1.channel_collision is not None
        and r1.leak is not None,
        "PASS with all 5 sub-reports populated",
        f"{r1.overall_status} (leak={r1.leak.score if r1.leak else None})",
    )

    # Test 2: FAIL scenario (thermal FAIL PLA+WAX + 0.25mm gap) -> overall=FAIL, reasons populated
    p_gap = _make_box_obj("GapMold_Top", (0, 0, 15.25), (40, 40, 30.25))
    r2 = mse.run_mechanical_safety_suite(
        parts=[p_a, p_gap],
        bolts=bolts_4,
        channels=ch_safe,
        mold_profile=mp.MOLD_MATERIALS["PLA"],
        casting_profile=mp.CAST_MATERIALS["WAX"],
    )
    check(
        "T2_fail_scenario",
        r2.overall_status == "FAIL" and len(r2.reasons) >= 1,
        "FAIL with non-empty reasons",
        f"{r2.overall_status}, reasons={len(r2.reasons)}",
    )
    bpy.data.objects.remove(p_gap, do_unlink=True)

    # Test 3: 3x Determinism via canonical JSON SHA-256 content hash
    hashes = []
    for _ in range(3):
        rx = mse.run_mechanical_safety_suite(
            parts=[p_a, p_b],
            bolts=bolts_4,
            channels=ch_safe,
            mold_profile=mp.MOLD_MATERIALS["ABS"],
            casting_profile=mp.CAST_MATERIALS["EPOXY"],
        )
        hashes.append(_report_sha256(rx))
    check(
        "T3_determinism_3x_sha256",
        hashes[0] == hashes[1] == hashes[2],
        "identical SHA-256 across 3 runs",
        f"{hashes[0][:12]} == {hashes[1][:12]} == {hashes[2][:12]}",
    )

    # Test 4: Stage 6 pouring_engine + vent_engine channel integration
    master = _make_box_obj("Master_Part", (12, 12, 5), (28, 28, 25))
    props = bpy.context.scene.easymold_props
    props.mold_material = "ABS"
    props.cast_material = "EPOXY"
    prep = pouring_engine.analyze_pouring(master, props)
    vrep = vent_engine.analyze_venting(master, props)
    r4 = mse.run_mechanical_safety_suite(
        parts=[p_a, p_b],
        bolts=bolts_4,
        channels=[prep, vrep],
        mold_profile=mp.MOLD_MATERIALS["ABS"],
        casting_profile=mp.CAST_MATERIALS["EPOXY"],
    )
    ch_ids = r4.channel_collision.channel_ids if r4.channel_collision else []
    check(
        "T4_stage6_channel_integration",
        r4.channel_collision is not None and any(cid.startswith("POUR_") for cid in ch_ids),
        "channel_ids includes POUR_*",
        f"channel_ids={ch_ids}",
    )

    # Test 5: material_profiles override changes leak score / status
    # PLA + EPOXY -> thermal WARNING (+10); override PLA max_service_temp to 85C -> thermal PASS (0)
    base_pla_rep = mse.run_mechanical_safety_suite(
        parts=[p_a, p_b],
        bolts=bolts_4,
        channels=ch_safe,
        mold_profile=mp.MOLD_MATERIALS["PLA"],
        casting_profile=mp.CAST_MATERIALS["EPOXY"],
    )
    props.mold_material = "PLA"
    mech = bpy.context.scene.easymold_mech_settings
    mech.max_service_temp_override_c = 85.0
    props.mold_heat_limit_c = 85.0
    ovr_pla = mp.get_active_mold_profile(props, mech_settings=mech)
    ovr_pla_rep = mse.run_mechanical_safety_suite(
        parts=[p_a, p_b],
        bolts=bolts_4,
        channels=ch_safe,
        mold_profile=ovr_pla,
        casting_profile=mp.CAST_MATERIALS["EPOXY"],
    )
    check(
        "T5_material_override_changes_leak",
        ovr_pla_rep.leak.score < base_pla_rep.leak.score,
        f"override leak score < {base_pla_rep.leak.score}",
        f"base={base_pla_rep.leak.score}, override={ovr_pla_rep.leak.score}",
    )
    # Reset overrides
    mech.max_service_temp_override_c = 0.0
    props.mold_heat_limit_c = 0.0

    # Test 6: UI panel activation rule (0 parts -> inactive/SKIP, 1 part -> inactive/SKIP, 2+ parts -> active)
    panel_cls = ui.VIEW3D_PT_easymold_mechanical_safety
    act_0 = panel_cls.is_panel_active_for_parts([])
    act_1 = panel_cls.is_panel_active_for_parts([p_a])
    act_2 = panel_cls.is_panel_active_for_parts([p_a, p_b])
    skip_0 = mse.run_mechanical_safety_suite(parts=[])
    skip_1 = mse.run_mechanical_safety_suite(parts=[p_a])
    check(
        "T6_ui_panel_activation_0_1_2parts",
        (not act_0) and (not act_1) and act_2 and skip_0.overall_status == "SKIP" and skip_1.overall_status == "SKIP",
        "0p=False/SKIP, 1p=False/SKIP, 2p=True",
        f"0p={act_0}/{skip_0.overall_status}, 1p={act_1}/{skip_1.overall_status}, 2p={act_2}",
    )

    # Test 7: Explode snapshot try/finally restore under injected exception + graceful degradation
    p_b.location.z = 25.0
    p_b["easymold_explode_shift"] = [0.0, 0.0, 25.0]
    bpy.context.view_layer.update()

    r7_abort = mse.run_mechanical_safety_suite(
        parts=[p_a, p_b],
        bolts=bolts_4,
        channels=ch_safe,
        mold_profile=mp.MOLD_MATERIALS["ABS"],
        casting_profile=mp.CAST_MATERIALS["EPOXY"],
        _inject_fault="BEFORE_SEALING",
    )
    restored_after_abort = abs(p_b.location.z - 25.0) < 1e-4 and list(p_b["easymold_explode_shift"]) == [0.0, 0.0, 25.0]
    check(
        "T7a_explode_restore_on_exception",
        r7_abort.overall_status == "FAIL" and restored_after_abort,
        "FAIL + location.z == 25.0 restored",
        f"{r7_abort.overall_status}, loc_z={p_b.location.z:.4f}",
    )

    # Graceful degradation: fault inside SEALING still runs CLAMP, BENDING, CHANNEL_COLLISION, LEAK
    r7_deg = mse.run_mechanical_safety_suite(
        parts=[p_a, p_b],
        bolts=bolts_4,
        channels=ch_safe,
        mold_profile=mp.MOLD_MATERIALS["ABS"],
        casting_profile=mp.CAST_MATERIALS["EPOXY"],
        _inject_fault="SEALING",
    )
    restored_after_deg = abs(p_b.location.z - 25.0) < 1e-4
    check(
        "T7b_graceful_degradation_and_restore",
        r7_deg.overall_status == "FAIL"
        and r7_deg.sealing.overall_status == "FAIL"
        and r7_deg.clamp is not None
        and len(r7_deg.bending) == 2
        and restored_after_deg,
        "FAIL on sealing, other engines still ran, explode restored",
        f"overall={r7_deg.overall_status}, clamp={r7_deg.clamp.status if r7_deg.clamp else None}, restored={restored_after_deg}",
    )

    blend_path = os.path.join(OUT_DIR, "stage7_integration.blend")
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
