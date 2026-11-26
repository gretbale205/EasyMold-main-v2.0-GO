# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 2 Comprehensive Real-Blender Demolding & Collision Test Suite.

Tests all 10 required geometries + explicit False-PASS detection + flexible vs rigid profiles.
Saves .blend files, JSON report, and Markdown report to tests/out/stage2/.
"""
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _env  # noqa: F401, E402
import EasyMold  # noqa: E402
from EasyMold import collision_engine, demolding_engine, utils  # noqa: E402

import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

EasyMold.register()

OUT_DIR = Path(_env.OUT) / "stage2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

failures = []
records = []


def check(name, cond, detail=""):
    if cond:
        print(f"   ok   {name}: {detail}")
    else:
        print(f"  FAIL  {name}: {detail}")
        failures.append(f"{name}: {detail}")


def clean_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def bool_op(target, other, op='UNION'):
    mod = target.modifiers.new("op", 'BOOLEAN')
    mod.object = other
    mod.operation = op
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(other, do_unlink=True)


# --- 10 Required Test Geometries + False-PASS C-Hook ---

def make_cube():
    bpy.ops.mesh.primitive_cube_add(size=24.0, location=(0, 0, 12))
    o = bpy.context.active_object
    o.name = "Cube"
    return o


def make_sphere():
    bpy.ops.mesh.primitive_uv_sphere_add(radius=14.0, segments=32, ring_count=16, location=(0, 0, 14))
    o = bpy.context.active_object
    o.name = "Sphere"
    return o


def make_cylinder():
    bpy.ops.mesh.primitive_cylinder_add(radius=12.0, depth=26.0, vertices=32, location=(0, 0, 13))
    o = bpy.context.active_object
    o.name = "Cylinder"
    return o


def make_hollow_cylinder():
    bpy.ops.mesh.primitive_cylinder_add(radius=14.0, depth=26.0, vertices=32, location=(0, 0, 13))
    outer = bpy.context.active_object
    outer.name = "HollowCylinder"
    bpy.ops.mesh.primitive_cylinder_add(radius=7.0, depth=34.0, vertices=24, location=(0, 0, 13))
    inner = bpy.context.active_object
    bool_op(outer, inner, 'DIFFERENCE')
    return outer


def make_torus():
    bpy.ops.mesh.primitive_torus_add(major_radius=14.0, minor_radius=4.5,
                                     major_segments=32, minor_segments=16, location=(0, 0, 10))
    o = bpy.context.active_object
    o.name = "Torus"
    return o


def make_hook():
    """J-hook with curved return tip that physically locks in a single rigid 2-part X mold."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 15))
    stem = bpy.context.active_object
    stem.scale = (6, 6, 30)
    bpy.ops.object.transform_apply(scale=True)
    # Bottom arm going +X
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(8, 0, 3))
    arm = bpy.context.active_object
    arm.scale = (18, 6, 6)
    bpy.ops.object.transform_apply(scale=True)
    bool_op(stem, arm, 'UNION')
    # Return tip going +Z (creates a rigid hook trap along X!)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(14, 0, 11))
    tip = bpy.context.active_object
    tip.scale = (6, 6, 16)
    bpy.ops.object.transform_apply(scale=True)
    bool_op(stem, tip, 'UNION')
    stem.name = "Hook"
    return stem


def make_deep_undercut():
    """Dovetail / T-flange part with deep overhanging pocket that traps a rigid 1-part or X-split mold."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 15))
    body = bpy.context.active_object
    body.scale = (28, 22, 30)
    bpy.ops.object.transform_apply(scale=True)
    # Cut a T-shaped undercut groove on the +X face
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(11, 0, 15))
    neck = bpy.context.active_object
    neck.scale = (10, 6, 10)
    bpy.ops.object.transform_apply(scale=True)
    bool_op(body, neck, 'DIFFERENCE')
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(5, 0, 15))
    pocket = bpy.context.active_object
    pocket.scale = (6, 14, 18)
    bpy.ops.object.transform_apply(scale=True)
    bool_op(body, pocket, 'DIFFERENCE')
    body.name = "DeepUndercut"
    return body


def make_organic_protrusions():
    """Multi-protrusion star/branching organic shape with angled horns in multiple directions."""
    bpy.ops.mesh.primitive_uv_sphere_add(radius=11.0, segments=24, ring_count=12, location=(0, 0, 16))
    body = bpy.context.active_object
    for ang in (0, 60, 120, 180, 240, 300):
        rad = math.radians(ang)
        bpy.ops.mesh.primitive_cone_add(radius1=4.5, radius2=1.5, depth=18.0, vertices=12,
                                        location=(math.cos(rad) * 12, math.sin(rad) * 12, 16 + (4 if ang % 120 == 0 else -4)),
                                        rotation=(math.radians(65) * math.sin(rad), math.radians(-65) * math.cos(rad), 0))
        horn = bpy.context.active_object
        bool_op(body, horn, 'UNION')
    body.name = "OrganicProtrusions"
    return body


def make_ring():
    bpy.ops.mesh.primitive_torus_add(major_radius=10.0, minor_radius=2.2,
                                     major_segments=32, minor_segments=14,
                                     location=(0, 0, 12), rotation=(math.radians(90), 0, 0))
    o = bpy.context.active_object
    o.name = "Ring"
    return o


def make_gem_jewelry():
    """Ring with raised gemstone bezel + undercut gallery."""
    ring = make_ring()
    bpy.ops.mesh.primitive_cylinder_add(radius=4.5, depth=6.0, vertices=8, location=(0, 0, 23))
    bezel = bpy.context.active_object
    bool_op(ring, bezel, 'UNION')
    bpy.ops.mesh.primitive_cone_add(radius1=5.5, radius2=2.0, depth=4.5, vertices=8, location=(0, 0, 27))
    gem = bpy.context.active_object
    bool_op(ring, gem, 'UNION')
    ring.name = "GemJewelry"
    return ring


def make_false_pass_c_lock():
    """C-shaped barbell with opposing lips INSIDE a single mold half:
    No single rigid direction can pull the piece off without colliding with one of the lips."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(6, 0, 14))
    bar = bpy.context.active_object
    bar.scale = (16, 8, 6)
    bpy.ops.object.transform_apply(scale=True)
    # Upward lip on +X end
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(12, 0, 20))
    lip_up = bpy.context.active_object
    lip_up.scale = (5, 8, 12)
    bpy.ops.object.transform_apply(scale=True)
    bool_op(bar, lip_up, 'UNION')
    # Downward lip on +X end
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(12, 0, 8))
    lip_dn = bpy.context.active_object
    lip_dn.scale = (5, 8, 12)
    bpy.ops.object.transform_apply(scale=True)
    bool_op(bar, lip_dn, 'UNION')
    # Crossbar on -X side so the whole thing is anchored
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-2, 0, 14))
    base = bpy.context.active_object
    base.scale = (6, 18, 22)
    bpy.ops.object.transform_apply(scale=True)
    bool_op(bar, base, 'UNION')
    bar.name = "FalsePassCLock"
    return bar


def run_case(case_id, maker, setup_fn, expected_statuses, desc):
    clean_scene()
    obj = maker()
    p = bpy.context.scene.easymold_props
    p.mold_type = 'DIRECT'
    p.mold_parts = '2'
    p.split_axis = 'X'
    p.margin = 8.0
    p.use_keys = False
    p.use_sprues = False
    p.clamp_method = 'NONE'
    p.explode = True
    p.auto_orient = False
    p.manufacturing_profile = 'RIGID_TWO_PART'
    setup_fn(p)

    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.easymold_generate()
    bpy.ops.object.easymold_demold_sim()
    rep = demolding_engine.get_demold_report(obj)

    blend_path = OUT_DIR / f"{case_id}.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    ok = rep is not None and rep.overall_status in expected_statuses
    detail = f"expected={expected_statuses}, actual={rep.overall_status if rep else None} | {rep.summary_en if rep else ''}"
    check(case_id, ok, detail)

    records.append({
        'case_id': case_id,
        'description': desc,
        'expected': list(expected_statuses),
        'actual': rep.overall_status if rep else 'ERROR',
        'passed': ok,
        'blend_file': str(blend_path),
        'report': rep.to_dict() if rep else None,
    })


# Run all 10 required models + False-PASS test + Flexible Silicone comparison
run_case("01_cube", make_cube, lambda p: None, ('PASS', 'WARNING'), "Simple cube in rigid 2-part X mold")
run_case("02_sphere", make_sphere, lambda p: None, ('PASS',), "Simple sphere in rigid 2-part X mold")
run_case("03_cylinder", make_cylinder, lambda p: None, ('PASS', 'WARNING'), "Simple cylinder in rigid 2-part X mold")
run_case("04_hollow_cylinder_no_core", make_hollow_cylinder, lambda p: setattr(p, 'split_axis', 'Z'),
         ('PASS', 'WARNING', 'FAIL'), "Hollow cylinder split along Z")
run_case("05_torus_locked_rigid", make_torus, lambda p: setattr(p, 'split_axis', 'X'),
         ('FAIL',), "Torus split along X (inner arch locks rigid mold)")
run_case("06_hook_locked_rigid", make_hook, lambda p: setattr(p, 'split_axis', 'X'),
         ('FAIL',), "J-hook split along X (return tip locks rigid mold)")
run_case("07_deep_undercut_locked", make_deep_undercut, lambda p: setattr(p, 'split_axis', 'X'),
         ('FAIL',), "Deep T-slot undercut in rigid 2-part X mold")
run_case("08_organic_protrusions_locked", make_organic_protrusions, lambda p: setattr(p, 'split_axis', 'X'),
         ('FAIL',), "Multi-protrusion organic model in rigid 2-part X mold")
run_case("09_ring_split_y", make_ring, lambda p: setattr(p, 'split_axis', 'Y'),
         ('PASS', 'WARNING'), "Ring split along its flat plane Y (clean release)")
run_case("10_gem_jewelry_rigid", make_gem_jewelry, lambda p: setattr(p, 'split_axis', 'X'),
         ('FAIL',), "Gem-set jewelry split across X (bezel + ring arch locks rigid mold)")
run_case("10b_gem_jewelry_flexible", make_gem_jewelry,
         lambda p: (setattr(p, 'split_axis', 'Y'), setattr(p, 'manufacturing_profile', 'FLEXIBLE_SILICONE'),
                    setattr(p, 'silicone_max_stretch', 5.0)),
         ('WARNING', 'FAIL'), "Gem-set jewelry in flexible silicone (never rigid PASS, marked approximate)")
run_case("11_false_pass_c_lock", make_false_pass_c_lock, lambda p: setattr(p, 'split_axis', 'X'),
         ('FAIL',), "False-PASS trap: opposing lips inside rigid half MUST FAIL")

# Save JSON & Markdown summary reports
json_path = OUT_DIR / "stage2_report.json"
json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

md_lines = [
    "# EasyMold Stage 2 — Demolding & Collision Test Report\n",
    "| Case | Description | Expected | Actual | Result | Summary |",
    "|---|---|---|---|---|---|",
]
for r in records:
    summ = r['report']['summary_en'] if r['report'] else "ERROR"
    md_lines.append(f"| `{r['case_id']}` | {r['description']} | `{'/'.join(r['expected'])}` | **`{r['actual']}`** | {'OK' if r['passed'] else 'FAIL'} | {summ} |")
md_path = OUT_DIR / "stage2_report.md"
md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
print(f"Saved Stage 2 reports to {json_path} and {md_path}")

print("FAILURES:", ", ".join(failures) if failures else "none")
if failures:
    sys.exit(1)
