"""Stage 10A.2 Real Blender 5.3 Tests — Deterministic 3-Strategy Variant Generator.

Covers 6 scenarios:
1. Always returns exactly 3 configs (V1_MINIMAL, V2_SYMMETRIC, V3_SAFETY)
2. Distinct strategies: MINIMAL < SYMMETRIC < SAFETY margin & sealing progression
3. Complex model -> V3_SAFETY increases part count (up to 8 parts)
4. Invalid/FAIL hint -> still returns 3 configs, all marked status="SKIP" (no dummy PASS)
5. Deterministic: 3x generate_variants -> identical JSON output
6. Respects base_props margin/bolt overrides
+ Saves stage10_variant_generator.blend.
"""
import importlib
import json
import os
import sys
from types import SimpleNamespace

import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

ma = importlib.import_module(f"{PKG_NAME}.model_analyzer")
vg = importlib.import_module(f"{PKG_NAME}.variant_generator")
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
    cube = bpy.data.objects.new("VG_Cube", utils.box_mesh("VGC", Vector((0, 0, 0)), Vector((30, 30, 30))))
    bpy.context.scene.collection.objects.link(cube)
    bpy.context.view_layer.update()

    hint_simple = ma.analyze_model(cube)
    variants = vg.generate_variants(hint_simple)

    # Test 1: Exactly 3 configs with expected IDs
    ids = [v.variant_id for v in variants]
    check("T1_exactly_3_variants", ids == ["V1_MINIMAL", "V2_SYMMETRIC", "V3_SAFETY"] and all(v.status == "READY" for v in variants), "3 READY variants", ids)

    # Test 2: Distinct progression (margin & sealing)
    v1, v2, v3 = variants
    check(
        "T2_strategy_progression",
        v1.margin_mm < v2.margin_mm < v3.margin_mm and v1.sealing_type == "NONE" and v2.sealing_type == "GROOVE" and v3.sealing_type == "TONGUE_GROOVE",
        "margin V1<V2<V3 and NONE/GROOVE/TONGUE_GROOVE",
        f"margins={(v1.margin_mm, v2.margin_mm, v3.margin_mm)}, seals={(v1.sealing_type, v2.sealing_type, v3.sealing_type)}",
    )

    # Test 3: Complex hint -> V3 scales up to 8 parts
    hint_complex = ma.ModelAnalysisHint(
        model_name="Complex", bbox_mm=(60, 60, 80),
        principal_axes=[(0, 0, 1), (1, 0, 0), (0, 1, 0)],
        symmetry_axes=[], symmetry_scores={"X": 0.2, "Y": 0.2, "Z": 0.1},
        undercut_ratio_by_axis={"X": 0.35, "Y": 0.30, "Z": 0.40},
        recommended_split_axis="Y", complexity_class="COMPLEX",
        recommended_part_counts=[4, 6, 8], face_count=55000, vertex_count=28000, volume_mm3=45000.0,
    )
    vc = vg.generate_variants(hint_complex)
    check("T3_complex_scales_parts", vc[0].target_parts == 4 and vc[2].target_parts == 8, "V1=4p, V3=8p", f"V1={vc[0].target_parts}, V3={vc[2].target_parts}")

    # Test 4: Invalid/FAIL hint -> still 3 configs, all SKIP
    hint_fail = ma.analyze_model(None)
    vf = vg.generate_variants(hint_fail)
    check("T4_fail_hint_returns_3_SKIP", len(vf) == 3 and all(v.status == "SKIP" for v in vf), "3 SKIP configs", [v.status for v in vf])

    # Test 5: 3x Determinism
    s1 = json.dumps([v.to_dict() for v in vg.generate_variants(hint_simple)], sort_keys=True)
    s2 = json.dumps([v.to_dict() for v in vg.generate_variants(hint_simple)], sort_keys=True)
    s3 = json.dumps([v.to_dict() for v in vg.generate_variants(hint_simple)], sort_keys=True)
    check("T5_determinism_3x", s1 == s2 == s3, "3x identical variant JSON", "identical" if s1 == s2 == s3 else "diff")

    # Test 6: Respects base_props overrides
    bp = SimpleNamespace(margin=15.0, bolt_diameter=5.0)
    vb = vg.generate_variants(hint_simple, base_props=bp)
    check("T6_respects_base_props", vb[0].margin_mm >= 15.0 and vb[2].bolt_diameter_mm >= 6.0, "margin>=15, V3 bolt>=6", f"m={vb[0].margin_mm}, b={vb[2].bolt_diameter_mm}")

    blend_path = os.path.join(OUT_DIR, "stage10_variant_generator.blend")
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
