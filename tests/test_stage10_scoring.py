"""Stage 10C Real Blender 5.3 Tests — 8-Criteria Weighted Scoring Engine.

Covers all mandatory scenarios:
1. All-SKIP -> winner_id=None, status=SKIP, MODEL_CANNOT_BE_AUTOMOLDED
2. All-FAIL/CRASHED -> least-bad winner selected, status=WARNING, "ÜRETİME GÖNDERME"
3. Mixed (SKIP + FAIL) -> SKIP excluded, least-bad FAIL picked, status=WARNING
4. Weight validation:
   - sum=0 -> equal weights (1/8) + WARNING: WEIGHTS_ZERO
   - negative -> FAIL: WEIGHTS_NEGATIVE
   - single weight >90% -> WARNING: WEIGHT_IMBALANCE
   - changing user weights changes winner (2 weight sets -> 2 different winners)
5. Deterministic tie-break: equal scores -> MINIMAL > SYMMETRIC > SAFETY
6. Close margin (<5) -> WARNING: CLOSE_MARGIN; single valid variant -> margin=100
7. Criterion 4 mold density check -> DENSITY_MISSING warning when profile lacks explicit density
8. Zero engine calls spy check -> score_variants calls NO Stage 2-8 engine
+ Saves stage10_scoring.blend.
"""
import importlib
import os
import sys
from unittest import mock

import bpy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

se = importlib.import_module(f"{PKG_NAME}.scoring_engine")
vr = importlib.import_module(f"{PKG_NAME}.variant_runner")
mp = importlib.import_module(f"{PKG_NAME}.material_profiles")
mpe = importlib.import_module(f"{PKG_NAME}.multi_part_engine")
mse = importlib.import_module(f"{PKG_NAME}.mechanical_safety_engine")

OUT_DIR = os.path.join(REPO_ROOT, "tests", "out", "stage10")
os.makedirs(OUT_DIR, exist_ok=True)


def _mk(vid, strat, st="PASS", pcs=2, vol=10000.0, seal=95, leak=5, demold="PASS", fasten="PASS", wall="PASS", s7="PASS", gate="PASS"):
    return vr.VariantResult(
        variant_id=vid,
        strategy=strat,
        status=st,
        actual_pieces=pcs,
        demold_status=demold,
        fastening_status=fasten,
        wall_status=wall,
        stage7_status=s7,
        gate_status=gate,
        metrics={
            "actual_pieces": pcs,
            "all_manifold": True,
            "sealing_score": seal,
            "leak_risk_score": leak,
            "clamp_low_pressure_ratio": 0.05,
            "max_bending_risk": 0.2,
            "unclamped_pieces": 0,
            "total_volume_mm3": vol,
        },
    )


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    # Test 1: All-SKIP -> winner_id=None, status=SKIP
    all_skip = [
        vr.VariantResult("V1_MINIMAL", "MINIMAL", "SKIP", error="empty"),
        vr.VariantResult("V2_SYMMETRIC", "SYMMETRIC", "SKIP", error="empty"),
        vr.VariantResult("V3_SAFETY", "SAFETY", "SKIP", error="empty"),
    ]
    r1 = se.score_variants(all_skip)
    check(
        "T1_all_SKIP_no_winner",
        r1.winner_id is None and r1.status == "SKIP" and any("MODEL_CANNOT_BE_AUTOMOLDED" in x for x in r1.reasons),
        "winner_id=None, SKIP, MODEL_CANNOT_BE_AUTOMOLDED",
        f"winner={r1.winner_id}, st={r1.status}, reasons={r1.reasons}",
    )

    # Test 2: All-FAIL/CRASHED -> least-bad selected, status=WARNING, ÜRETİME GÖNDERME
    all_fail = [
        _mk("V1_MINIMAL", "MINIMAL", st="CRASHED"),
        _mk("V2_SYMMETRIC", "SYMMETRIC", st="FAIL", demold="FAIL", gate="FAIL", seal=40, leak=60),
        _mk("V3_SAFETY", "SAFETY", st="FAIL", demold="PASS", gate="FAIL", seal=80, leak=20),
    ]
    r2 = se.score_variants(all_fail)
    check(
        "T2_all_FAIL_least_bad_WARNING",
        r2.winner_id == "V3_SAFETY" and r2.status == "WARNING" and any("ÜRETİME GÖNDERME" in x for x in r2.reasons),
        "winner=V3_SAFETY, WARNING, ÜRETİME GÖNDERME",
        f"winner={r2.winner_id}, st={r2.status}",
    )

    # Test 3: Mixed SKIP + FAIL -> SKIP excluded, FAIL picked, status=WARNING, margin=100 (single valid)
    mixed_sf = [
        vr.VariantResult("V1_MINIMAL", "MINIMAL", "SKIP"),
        _mk("V2_SYMMETRIC", "SYMMETRIC", st="FAIL", demold="WARNING", gate="FAIL"),
    ]
    r3 = se.score_variants(mixed_sf)
    check(
        "T3_mixed_SKIP_FAIL",
        r3.winner_id == "V2_SYMMETRIC" and r3.status == "WARNING" and r3.margin == 100.0,
        "winner=V2_SYMMETRIC, WARNING, margin=100",
        f"winner={r3.winner_id}, st={r3.status}, margin={r3.margin}",
    )

    # Test 4: Weight guards (zero, negative, imbalance, and user-weight flips winner)
    v_fast = _mk("V1_MINIMAL", "MINIMAL", pcs=2, vol=8000.0, seal=60, leak=40)
    v_safe = _mk("V3_SAFETY", "SAFETY", pcs=6, vol=24000.0, seal=98, leak=2)

    r4_zero = se.score_variants([v_fast, v_safe], weights=[0.0] * 8)
    check("T4a_weights_zero_equal", any("WEIGHTS_ZERO" in w for w in r4_zero.warnings) and abs(r4_zero.normalized_weights["demold_safety"] - 0.125) < 1e-6, "WEIGHTS_ZERO + 1/8", r4_zero.warnings)

    r4_neg = se.score_variants([v_fast, v_safe], weights={"demold_safety": -0.5})
    check("T4b_weights_negative_FAIL", r4_neg.status == "FAIL" and any("WEIGHTS_NEGATIVE" in x for x in r4_neg.reasons), "FAIL WEIGHTS_NEGATIVE", r4_neg.reasons)

    r4_imb = se.score_variants([v_fast, v_safe], weights=[0.95, 0.01, 0.01, 0.01, 0.005, 0.005, 0.005, 0.005])
    check("T4c_weights_imbalance_WARNING", any("WEIGHT_IMBALANCE" in w for w in r4_imb.warnings), "WEIGHT_IMBALANCE warning", r4_imb.warnings)

    w_prefer_fast = {"demold_safety": 0.05, "fastening_integrity": 0.05, "sealing_leak_safety": 0.05, "material_efficiency": 0.40, "part_count_simplicity": 0.35, "wall_printability": 0.04, "bending_clamping_stability": 0.03, "mesh_gate_readiness": 0.03}
    w_prefer_safe = {"demold_safety": 0.10, "fastening_integrity": 0.10, "sealing_leak_safety": 0.60, "material_efficiency": 0.02, "part_count_simplicity": 0.02, "wall_printability": 0.06, "bending_clamping_stability": 0.05, "mesh_gate_readiness": 0.05}
    w1 = se.score_variants([v_fast, v_safe], weights=w_prefer_fast).winner_id
    w2 = se.score_variants([v_fast, v_safe], weights=w_prefer_safe).winner_id
    check("T4d_user_weights_change_winner", w1 == "V1_MINIMAL" and w2 == "V3_SAFETY", "V1_MINIMAL vs V3_SAFETY", f"w1={w1}, w2={w2}")

    # Test 5: Deterministic tie-break MINIMAL > SYMMETRIC > SAFETY (even when passed in reverse order!)
    t_safe = _mk("V3_SAFETY", "SAFETY", pcs=2, vol=10000.0)
    t_sym = _mk("V2_SYMMETRIC", "SYMMETRIC", pcs=2, vol=10000.0)
    t_min = _mk("V1_MINIMAL", "MINIMAL", pcs=2, vol=10000.0)
    r5 = se.score_variants([t_safe, t_sym, t_min])
    check(
        "T5_tie_break_MINIMAL_gt_SYMMETRIC_gt_SAFETY",
        [s.variant_id for s in r5.scores] == ["V1_MINIMAL", "V2_SYMMETRIC", "V3_SAFETY"] and any("CLOSE_MARGIN" in w for w in r5.warnings),
        "V1 > V2 > V3 + CLOSE_MARGIN",
        ([s.variant_id for s in r5.scores], r5.warnings),
    )

    # Test 7: Mold density warning when MoldMaterialProfile lacks explicit `density` + rationale present
    r7 = se.score_variants([v_fast, v_safe], mold_profile=mp.MOLD_MATERIALS["ABS"])
    check(
        "T7_density_warning_and_rationale",
        any("DENSITY_MISSING" in w for w in r7.warnings) and abs(r7.mold_density_g_cm3 - 1.04) < 0.01 and all(bool(s.rationale) for s in r7.scores),
        "DENSITY_MISSING + 1.04 g/cm3 + rationale populated",
        f"rho={r7.mold_density_g_cm3}, rationales={[s.rationale for s in r7.scores]}",
    )

    # Test 8: Zero engine calls spy check
    with mock.patch.object(mpe, "prepare_cavity_base") as spy_mpe, mock.patch.object(mse, "run_mechanical_safety_suite") as spy_s7:
        se.score_variants([v_fast, v_safe])
        calls = spy_mpe.call_count + spy_s7.call_count
    check("T8_zero_engine_calls_spy", calls == 0, "0 engine calls", f"calls={calls}")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    blend_path = os.path.join(OUT_DIR, "stage10_scoring.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    check("T8_blend_saved", os.path.exists(blend_path), "blend exists", blend_path)

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
