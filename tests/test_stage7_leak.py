"""Stage 7C.2 Real Blender 5.3 Tests — Heuristic Leak Risk Engine.

Covers all 4 mandatory scenarios:
1. All sub-reports PASS + thermal PASS -> score 0..15, PASS
2. low_pressure_area_ratio=20% + thermal PASS -> WARNING
3. Thermal FAIL (PLA + hot wax) -> leak strictly FAIL regardless of score
4. Channel-joint distance 0.7 mm + thermal PASS -> FAIL with "kanal-joint mesafesi" in reasons
+ Mandatory "deneysel doğrulanmamıştır" disclaimer check & .blend save.
"""
import importlib
import os
import sys

import bpy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

se = importlib.import_module(f"{PKG_NAME}.sealing_engine")
ca = importlib.import_module(f"{PKG_NAME}.clamping_analysis")
mse = importlib.import_module(f"{PKG_NAME}.mechanical_safety_engine")
cc = importlib.import_module(f"{PKG_NAME}.channel_collision")
le = importlib.import_module(f"{PKG_NAME}.leak_engine")
mp = importlib.import_module(f"{PKG_NAME}.material_profiles")

OUT_DIR = os.path.join(REPO_ROOT, "tests", "out", "stage7")
os.makedirs(OUT_DIR, exist_ok=True)


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    abs_prof = mp.MOLD_MATERIALS["ABS"]
    pla_prof = mp.MOLD_MATERIALS["PLA"]
    epoxy = mp.CAST_MATERIALS["EPOXY"]
    wax = mp.CAST_MATERIALS["WAX"]

    clean_seal = se.SealingReport(
        pairs=[se.MatingSurfaceReport("A", "B", 160.0, 1600.0, 0.02, 0.02, False, 100.0, "PASS")],
        overall_status="PASS",
        summary="clean",
        score=100,
    )
    clean_clamp = ca.ClampDistributionReport(0.15, 0.25, 0.40, 0.0, [], "PASS")
    clean_bend = [mse.BendingReport("A", 50.0, 0.01, 0.10, 0.10, "PASS")]
    clean_coll = cc.ChannelCollisionReport([], 5.0, 6.0, 8.0, "PASS", ["POUR_1"])

    # Test 1: All PASS + thermal PASS (ABS + EPOXY) -> score 0..15, PASS
    r1 = le.estimate_leak_risk(clean_seal, clean_clamp, clean_bend, clean_coll, abs_prof, epoxy)
    check(
        "T1_all_pass_PASS",
        r1.status == "PASS" and 0 <= r1.score <= 15,
        "PASS, score 0..15",
        f"{r1.status}, score={r1.score}",
    )
    check(
        "T1_disclaimer_present",
        "deneysel doğrulanmamıştır" in r1.disclaimer and any("deneysel doğrulanmamıştır" in x for x in r1.reasons),
        "deneysel doğrulanmamıştır present",
        r1.disclaimer,
    )

    # Test 2: low_pressure_area_ratio=20% + thermal PASS -> WARNING
    warn_clamp = ca.ClampDistributionReport(0.01, 0.10, 0.35, 0.20, [(20.0, 20.0, 20.0)], "WARNING")
    r2 = le.estimate_leak_risk(clean_seal, warn_clamp, clean_bend, clean_coll, abs_prof, epoxy)
    check(
        "T2_low_pressure_20pct_WARNING",
        r2.status == "WARNING" and r2.score >= 30,
        "WARNING, score >= 30",
        f"{r2.status}, score={r2.score}",
    )

    # Test 3: Thermal FAIL (PLA + hot wax 72C > 55C) -> strictly FAIL regardless of clean geometry
    r3 = le.estimate_leak_risk(clean_seal, clean_clamp, clean_bend, clean_coll, pla_prof, wax)
    check(
        "T3_thermal_FAIL_PLA_wax",
        r3.status == "FAIL",
        "FAIL",
        f"{r3.status}, score={r3.score}, reasons={r3.reasons[0]}",
    )

    # Test 4: Channel-joint distance 0.7 mm + thermal PASS -> FAIL with "kanal-joint mesafesi" in reasons
    fail_coll = cc.ChannelCollisionReport(
        [{"channel_id": "VENT_1", "target_type": "JOINT", "distance_mm": 0.7, "severity": "FAIL"}],
        0.7, 5.0, 5.0, "FAIL", ["VENT_1"],
    )
    r4 = le.estimate_leak_risk(clean_seal, clean_clamp, clean_bend, fail_coll, abs_prof, epoxy)
    has_phrase = any("kanal-joint mesafesi" in x for x in r4.reasons)
    check(
        "T4_channel_joint_07mm_FAIL",
        r4.status == "FAIL" and has_phrase,
        "FAIL with 'kanal-joint mesafesi' in reasons",
        f"{r4.status}, has_phrase={has_phrase}, reasons={r4.reasons}",
    )

    bpy.ops.wm.read_factory_settings(use_empty=True)
    blend_path = os.path.join(OUT_DIR, "stage7_leak.blend")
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
