"""Stage 7A Real Blender 5.3 Tests — Sealing & Mating Surface Engine.

Covers all 5 mandatory scenarios:
1. Clean 2-part box mold -> PASS, mismatch_gap_max_mm <= 0.05
2. Intentional 0.25 mm gap -> FAIL (gap_max threshold)
3. Intentional 0.15 mm gap -> WARNING
4. Groove simulation (0.08 mm gap + recessed O-ring channel) -> PASS + groove_detected=True
5. Single-part mold -> SKIP, no exception
+ Exploded-view assembled restore check & visualization check + .blend output.
"""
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

import importlib
easymold = importlib.import_module(PKG_NAME)
sealing_engine = importlib.import_module(f"{PKG_NAME}.sealing_engine")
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


def _make_grooved_half(name, x0, x1, y0, y1, z0, z1, groove_margin=6.0, groove_width=2.5, groove_depth=1.5):
    """Create a solid half-mold box [x0..x1, y0..y1, z0..z1] with a recessed rectangular
    sealing groove cut into the top face z=z1 (boolean difference)."""
    outer = _make_box_obj(name, (x0, y0, z0), (x1, y1, z1))

    # Build rectangular ring cutter for groove
    ox0, ox1 = x0 + groove_margin, x1 - groove_margin
    oy0, oy1 = y0 + groove_margin, y1 - groove_margin
    ix0, ix1 = ox0 + groove_width, ox1 - groove_width
    iy0, iy1 = oy0 + groove_width, oy1 - groove_width

    outer_poly = [(ox0, oy0), (ox1, oy0), (ox1, oy1), (ox0, oy1)]
    inner_poly = [(ix0, iy0), (ix1, iy0), (ix1, iy1), (ix0, iy1)]
    ring_mesh = utils.ring_frame_mesh(
        f"{name}_GrooveCutter", outer_poly, inner_poly, z1 - groove_depth, z1 + 1.0, axis="Z"
    )
    cutter = bpy.data.objects.new(f"{name}_GrooveCutter", ring_mesh)
    bpy.context.scene.collection.objects.link(cutter)

    mod = outer.modifiers.new("CutGroove", "BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.solver = "EXACT"
    mod.object = cutter
    bpy.context.view_layer.objects.active = outer
    bpy.ops.object.modifier_apply(modifier=mod.name)

    bpy.data.objects.remove(cutter, do_unlink=True)
    bpy.data.meshes.remove(ring_mesh)
    bpy.context.view_layer.update()
    return outer


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    # Test 1: Clean 2-part box mold -> PASS, gap_max <= 0.05
    _reset_scene()
    p_a = _make_box_obj("Mold_Bottom", (0, 0, 0), (40, 40, 20))
    p_b = _make_box_obj("Mold_Top", (0, 0, 20), (40, 40, 40))
    # Also test explode shift + restore!
    p_b.location.z += 15.0
    p_b["easymold_explode_shift"] = [0.0, 0.0, 15.0]
    bpy.context.view_layer.update()

    rep1 = sealing_engine.analyze_sealing([p_a, p_b])
    check(
        "T1_clean_2part_status",
        rep1.overall_status == "PASS" and len(rep1.pairs) == 1,
        "PASS, 1 pair",
        f"{rep1.overall_status}, {len(rep1.pairs)} pairs",
    )
    if rep1.pairs:
        pr = rep1.pairs[0]
        check(
            "T1_clean_2part_gap",
            pr.mismatch_gap_max_mm <= 0.05,
            "<= 0.05 mm",
            f"{pr.mismatch_gap_max_mm:.4f} mm",
        )
        check(
            "T1_clean_2part_area_and_path",
            1500.0 <= pr.contact_area_mm2 <= 1700.0 and 155.0 <= pr.seal_path_length_mm <= 165.0,
            "area ~1600 mm2, path ~160 mm",
            f"area={pr.contact_area_mm2:.1f}, path={pr.seal_path_length_mm:.1f}",
        )
        check(
            "T1_explode_restored",
            abs(p_b.location.z - 15.0) < 1e-4,
            "p_b.location.z == 15.0",
            f"{p_b.location.z:.4f}",
        )

    # Test 2: Intentional 0.25 mm gap -> FAIL
    _reset_scene()
    p_a = _make_box_obj("Mold_Bottom", (0, 0, 0), (40, 40, 20))
    p_b = _make_box_obj("Mold_Top", (0, 0, 20.25), (40, 40, 40.25))
    rep2 = sealing_engine.analyze_sealing([p_a, p_b])
    gap2 = rep2.pairs[0].mismatch_gap_max_mm if rep2.pairs else -1.0
    check(
        "T2_gap_025mm_FAIL",
        rep2.overall_status == "FAIL" and 0.20 < gap2 < 0.30,
        "FAIL, gap ~0.25 mm",
        f"{rep2.overall_status}, gap={gap2:.4f} mm",
    )

    # Test 3: Intentional 0.15 mm gap -> WARNING
    _reset_scene()
    p_a = _make_box_obj("Mold_Bottom", (0, 0, 0), (40, 40, 20))
    p_b = _make_box_obj("Mold_Top", (0, 0, 20.15), (40, 40, 40.15))
    rep3 = sealing_engine.analyze_sealing([p_a, p_b])
    gap3 = rep3.pairs[0].mismatch_gap_max_mm if rep3.pairs else -1.0
    check(
        "T3_gap_015mm_WARNING",
        rep3.overall_status == "WARNING" and 0.10 < gap3 <= 0.20,
        "WARNING, gap ~0.15 mm",
        f"{rep3.overall_status}, gap={gap3:.4f} mm",
    )

    # Test 4: Groove simulation (0.08 mm gap + recessed O-ring channel) -> PASS + groove_detected=True
    _reset_scene()
    p_a = _make_grooved_half("Mold_Bottom_Groove", 0, 40, 0, 40, 0, 20)
    p_b = _make_box_obj("Mold_Top", (0, 0, 20.08), (40, 40, 40.08))
    rep4 = sealing_engine.analyze_sealing([p_a, p_b])
    pr4 = rep4.pairs[0] if rep4.pairs else None
    check(
        "T4_groove_008mm_PASS",
        rep4.overall_status == "PASS" and pr4 is not None and pr4.groove_detected is True and pr4.mismatch_gap_max_mm <= 0.10,
        "PASS, groove_detected=True, gap <= 0.10",
        f"{rep4.overall_status}, groove={pr4.groove_detected if pr4 else None}, gap={pr4.mismatch_gap_max_mm if pr4 else -1:.4f}",
    )

    # Visualization smoke check & save scene for stage7_sealing.blend
    colored = sealing_engine.apply_sealing_visualization(rep4, [p_a, p_b])
    check("T4_visualization_applied", colored == 2, "2 objects colored", f"{colored} objects")
    blend_path = os.path.join(OUT_DIR, "stage7_sealing.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    check("T4_blend_saved", os.path.exists(blend_path), "blend exists", blend_path)

    # Test 5: Single-part mold -> SKIP, no exception
    _reset_scene()
    p_single = _make_box_obj("Mold_Single", (0, 0, 0), (40, 40, 40))
    rep5 = sealing_engine.analyze_sealing([p_single])
    check(
        "T5_single_part_SKIP",
        rep5.overall_status == "SKIP" and len(rep5.pairs) == 0,
        "SKIP, 0 pairs",
        f"{rep5.overall_status}, {len(rep5.pairs)} pairs",
    )

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
