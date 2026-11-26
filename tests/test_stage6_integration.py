# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 6.5 — Full Integrated Smart Mold Pipeline & Stage 6 Report Generator."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _env  # noqa: F401, E402
import EasyMold  # noqa: E402
from EasyMold import (cut_optimizer, demolding_engine, fastening_engine,
                      pouring_engine, vent_engine, wall_thickness_engine)  # noqa: E402
import bpy  # noqa: E402

EasyMold.register()

OUT_DIR = Path(_env.OUT) / "stage6"
OUT_DIR.mkdir(parents=True, exist_ok=True)
failures = []
records = []


def check(name, cond, detail=""):
    print(f"   {'ok  ' if cond else 'FAIL'} {name}: {detail}")
    if not cond:
        failures.append(f"{name}: {detail}")


def clean_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def run_smart_scenario(cid, maker, mold_mat, cast_mat, expect_safe=True):
    clean_scene()
    obj = maker()
    p = bpy.context.scene.easymold_props
    p.mold_type = 'DIRECT'
    p.margin = 10.0
    p.auto_orient = False
    p.mold_material = mold_mat
    p.cast_material = cast_mat
    p.clamp_method = 'SCREW'
    p.use_sprues = True
    p.vent_count = 3
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    bpy.ops.object.easymold_smart_mold()
    cmp_rep = cut_optimizer.get_comparison_report(obj)
    prep = pouring_engine.get_pouring_report(obj)
    vrep = vent_engine.get_venting_report(obj)
    wrep = wall_thickness_engine.get_wall_report(obj)
    drep = demolding_engine.get_demold_report(obj)

    if expect_safe:
        ok = (cmp_rep is not None and cmp_rep.has_safe_plan and drep is not None and drep.overall_status == 'PASS')
    else:
        ok = (cmp_rep is not None and not cmp_rep.has_safe_plan)

    bpath = str(OUT_DIR / f"{cid}.blend")
    bpy.ops.wm.save_as_mainfile(filepath=bpath)

    check(cid, ok, f"safe={cmp_rep.has_safe_plan if cmp_rep else None}, pour={prep.status if prep else None}, "
                   f"vent={vrep.status if vrep else None}, wall={wrep.status if wrep else None}")
    records.append({
        'case_id': cid,
        'mold_material': mold_mat,
        'cast_material': cast_mat,
        'expected_safe': expect_safe,
        'actual_safe': cmp_rep.has_safe_plan if cmp_rep else False,
        'pour_status': prep.status if prep else None,
        'vent_status': vrep.status if vrep else None,
        'wall_status': wrep.status if wrep else None,
        'demold_status': drep.overall_status if drep else None,
        'blend_file': bpath,
        'passed': ok,
    })


def make_torus():
    bpy.ops.mesh.primitive_torus_add(major_radius=14.0, minor_radius=4.5,
                                     major_segments=28, minor_segments=14, location=(0, 0, 10))
    o = bpy.context.active_object; o.name = "SmartTorus"; return o


def make_cube():
    bpy.ops.mesh.primitive_cube_add(size=24.0, location=(0, 0, 12))
    o = bpy.context.active_object; o.name = "SmartCube"; return o


def make_impossible_organic():
    bpy.ops.mesh.primitive_uv_sphere_add(radius=11.0, segments=20, ring_count=10, location=(0, 0, 16))
    body = bpy.context.active_object
    for ang in (0, 60, 120, 180, 240, 300):
        rad = math.radians(ang)
        bpy.ops.mesh.primitive_cone_add(radius1=4.5, radius2=1.5, depth=18.0, vertices=10,
                                        location=(math.cos(rad) * 12, math.sin(rad) * 12, 16 + (4 if ang % 120 == 0 else -4)),
                                        rotation=(math.radians(65) * math.sin(rad), math.radians(-65) * math.cos(rad), 0))
        h = bpy.context.active_object
        m = body.modifiers.new("u", 'BOOLEAN'); m.object = h; m.operation = 'UNION'
        bpy.context.view_layer.objects.active = body
        bpy.ops.object.modifier_apply(modifier=m.name)
        bpy.data.objects.remove(h, do_unlink=True)
    body.name = "SmartOrganicFail"
    return body


run_smart_scenario("01_epoxy_in_petg_torus", make_torus, 'PETG', 'EPOXY', expect_safe=True)
run_smart_scenario("02_plaster_in_pla_cube", make_cube, 'PLA', 'PLASTER', expect_safe=True)
run_smart_scenario("03_wax_in_abs_torus", make_torus, 'ABS', 'WAX', expect_safe=True)
run_smart_scenario("04_epoxy_in_tough_resin_cube", make_cube, 'TOUGH_RESIN', 'EPOXY', expect_safe=True)
run_smart_scenario("05_impossible_organic_honest_fail", make_impossible_organic, 'PETG', 'EPOXY', expect_safe=False)

json_path = OUT_DIR / "stage6_report.json"
json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

md = [
    "# EasyMold Stage 6 — Dual Material Profiles & Smart Casting Test Report\n",
    "| Case | Mold Mat | Cast Mat | Expected Safe | Actual Safe | Pour | Vents | Walls | Demold | Result |",
    "|---|---|---|---|---|---|---|---|---|---|",
]
for r in records:
    md.append(f"| `{r['case_id']}` | {r['mold_material']} | {r['cast_material']} | {r['expected_safe']} | {r['actual_safe']} | {r['pour_status']} | {r['vent_status']} | {r['wall_status']} | {r['demold_status']} | {'OK' if r['passed'] else 'FAIL'} |")
md_path = OUT_DIR / "stage6_report.md"
md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
print(f"Saved Stage 6 reports to {json_path} and {md_path}")

print("FAILURES:", ", ".join(failures) if failures else "none")
if failures:
    sys.exit(1)
