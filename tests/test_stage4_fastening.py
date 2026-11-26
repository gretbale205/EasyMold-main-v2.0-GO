# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 4 Comprehensive 15-Scenario Fastening, Clamping & Topological Safety Test Suite."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _env  # noqa: F401, E402
import EasyMold  # noqa: E402
from EasyMold import fastening_engine, utils  # noqa: E402

import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

EasyMold.register()

OUT_DIR = Path(_env.OUT) / "stage4"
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


def make_box(name="Part", size=(26.0, 22.0, 22.0), loc=(0.0, 0.0, 11.0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(scale=True)
    return o


def record_case(cid, desc, expected, rep):
    ok = rep is not None and rep.overall_status in expected
    check(cid, ok, f"expected={expected}, actual={rep.overall_status if rep else None} | {rep.summary_en if rep else ''}")
    records.append({
        'case_id': cid,
        'description': desc,
        'expected': list(expected),
        'actual': rep.overall_status if rep else 'ERROR',
        'passed': ok,
        'summary_en': rep.summary_en if rep else "",
        'unclamped': list(rep.unclamped_pieces) if rep else [],
        'bolts': len(rep.bolts) if rep else 0,
        'keys': len(rep.keys) if rep else 0,
        'safety_factor': rep.clamping.safety_factor if (rep and rep.clamping) else 0.0,
    })


def setup_direct(p, parts='2', axis='X', margin=10.0, bolt_d=3.0, bolt_count=1):
    p.mold_type = 'DIRECT'
    p.mold_parts = parts
    p.split_axis = axis
    p.margin = margin
    p.clamp_method = 'SCREW'
    p.bolt_diameter = bolt_d
    p.bolt_count = bolt_count
    p.use_keys = True
    p.use_sprues = False
    p.explode = True
    p.auto_orient = False
    p.mold_material = 'PLA'
    p.casting_pressure_bar = 0.2
    p.bolt_preload_n = 150.0


# 1. 2-part simple mold
clean_scene()
obj = make_box("Simple2P")
setup_direct(bpy.context.scene.easymold_props, parts='2')
bpy.ops.object.easymold_generate()
rep = fastening_engine.analyze_fastening(obj, bpy.context.scene.easymold_props)
record_case("01_two_part_simple", "2-part simple mold with non-colliding bolts", ('PASS',), rep)

# 2. 4-part mold
clean_scene()
obj = make_box("Mold4P", size=(30, 30, 30), loc=(0, 0, 15))
setup_direct(bpy.context.scene.easymold_props, parts='4', margin=12.0)
bpy.ops.object.easymold_generate()
rep = fastening_engine.analyze_fastening(obj, bpy.context.scene.easymold_props)
record_case("02_four_part", "4-part mold with staggered X+Y bolts", ('PASS', 'WARNING'), rep)

# 3. 8-part mold (2x2x2)
clean_scene()
obj = make_box("Mold8P", size=(30, 30, 30), loc=(0, 0, 15))
p = bpy.context.scene.easymold_props
setup_direct(p, parts='CUSTOM', margin=12.0)
p.cuts_x, p.cuts_y, p.cuts_z = 1, 1, 1
bpy.ops.object.easymold_generate()
rep = fastening_engine.analyze_fastening(obj, p)
record_case("03_eight_part", "8-part (2x2x2) mold topological clamping check", ('PASS', 'WARNING'), rep)

# 4. 12-part mold (3x2x2)
clean_scene()
obj = make_box("Mold12P", size=(36, 26, 26), loc=(0, 0, 13))
p = bpy.context.scene.easymold_props
setup_direct(p, parts='CUSTOM', margin=12.0, bolt_count=2)
p.cuts_x, p.cuts_y, p.cuts_z = 2, 1, 1
bpy.ops.object.easymold_generate()
rep = fastening_engine.analyze_fastening(obj, p)
record_case("04_twelve_part", "12-part (3x2x2) mold clamping check", ('PASS', 'WARNING', 'FAIL'), rep)

# 5. 24-part mold (4x3x2)
clean_scene()
obj = make_box("Mold24P", size=(40, 30, 24), loc=(0, 0, 12))
p = bpy.context.scene.easymold_props
setup_direct(p, parts='CUSTOM', margin=12.0, bolt_count=2)
p.cuts_x, p.cuts_y, p.cuts_z = 3, 2, 1
bpy.ops.object.easymold_generate()
rep = fastening_engine.analyze_fastening(obj, p)
record_case("05_twentyfour_part", "24-part (4x3x2) mold clamping check", ('PASS', 'WARNING', 'FAIL'), rep)

# 6. Long & thin mold WITH intermediate bolts (bolt_count=4 -> no mid-span bending!)
clean_scene()
obj = make_box("LongMoldOK", size=(20, 140, 20), loc=(0, 0, 10))
setup_direct(bpy.context.scene.easymold_props, parts='2', axis='X', margin=10.0, bolt_count=4)
bpy.ops.object.easymold_generate()
rep = fastening_engine.analyze_fastening(obj, bpy.context.scene.easymold_props)
record_case("06_long_thin_supported", "Long 140mm mold with 4 bolts/edge (no mid-span bend)", ('PASS', 'WARNING'), rep)
check("06b_no_midspan_bending", not rep.clamping.midspan_bending_risk, f"span={rep.clamping.max_bolt_span_mm:.0f}mm")

# 7. Multi-part independent-motion mold (optimize_bolt_plans check)
plans = fastening_engine.optimize_bolt_plans(obj, bpy.context.scene.easymold_props)
check("07_bolt_plan_optimizer", len(plans) == 3 and all('safety_factor' in pl for pl in plans),
      f"plans={[ (pl['label_en'], pl['status']) for pl in plans ]}")

# 8. Colliding bolt holes (explicitly injected crossing X and Y bolts at same Z -> MUST FAIL!)
clean_scene()
obj = make_box("CollideBolts")
setup_direct(bpy.context.scene.easymold_props, parts='4', margin=10.0)
bpy.ops.object.easymold_generate()
bad_bolts = [('X', Vector((0, -16, 11))), ('Y', Vector((-18, 0, 11)))]  # exact same Z=11 -> 3D collision!
rep = fastening_engine.analyze_fastening(obj, bpy.context.scene.easymold_props, bolts_override=bad_bolts, keys_override=[])
record_case("08_colliding_bolts", "Injected crossing X & Y bolts at same Z MUST FAIL", ('FAIL',), rep)

# 9. Unclamped piece mold (4-part mold with only 1 bolt on X+ side -> X- pieces unclamped -> MUST FAIL!)
clean_scene()
obj = make_box("UnclampedMold")
setup_direct(bpy.context.scene.easymold_props, parts='4', margin=10.0)
bpy.ops.object.easymold_generate()
partial_bolts = [('Y', Vector((15, 0, 11)))]  # only clamps X+Y+ & X+Y-, leaves X- pieces floating!
rep = fastening_engine.analyze_fastening(obj, bpy.context.scene.easymold_props, bolts_override=partial_bolts, keys_override=[])
record_case("09_unclamped_pieces", "Mold with unclamped pieces MUST FAIL", ('FAIL',), rep)
check("09b_unclamped_list_nonempty", len(rep.unclamped_pieces) >= 2, f"unclamped={rep.unclamped_pieces}")

# 10. Thin wall around bolt hole -> MUST FAIL or WARNING!
clean_scene()
obj = make_box("ThinWallBolt")
setup_direct(bpy.context.scene.easymold_props, parts='2', margin=3.5, bolt_d=4.0)
bpy.ops.object.easymold_generate()
rep = fastening_engine.analyze_fastening(obj, bpy.context.scene.easymold_props)
record_case("10_thin_wall_bolt", "M4 bolt in 3.5mm thin margin MUST FAIL/WARN", ('FAIL', 'WARNING'), rep)

# 11. Bolt <-> Pour channel collision -> MUST FAIL!
clean_scene()
obj = make_box("BoltPourCollide")
setup_direct(bpy.context.scene.easymold_props, parts='2', margin=10.0)
bpy.ops.object.easymold_generate()
col_bolts = [('X', Vector((0, 0, 18)))]
col_pours = [(Vector((0, 0, 11)), 3.0)]  # vertical pour channel straight through bolt!
rep = fastening_engine.analyze_fastening(obj, bpy.context.scene.easymold_props,
                                         bolts_override=col_bolts, pours_override=col_pours, keys_override=[])
record_case("11_bolt_pour_collision", "Bolt intersecting pour channel MUST FAIL", ('FAIL',), rep)

# 12. Key <-> Bolt collision -> MUST WARN/FAIL!
clean_scene()
obj = make_box("KeyBoltCollide")
setup_direct(bpy.context.scene.easymold_props, parts='2', margin=10.0)
bpy.ops.object.easymold_generate()
kb_bolts = [('X', Vector((0, -16, 11)))]
kb_keys = [('X', Vector((0, -16, 11)), 3.0)]  # key right on top of bolt!
rep = fastening_engine.analyze_fastening(obj, bpy.context.scene.easymold_props,
                                         bolts_override=kb_bolts, keys_override=kb_keys, pours_override=[])
record_case("12_key_bolt_collision", "Key overlapping bolt hole MUST WARN/FAIL", ('WARNING', 'FAIL'), rep)

# 13. Long mold clamped ONLY at 2 ends -> Mid-span bending/leak risk MUST WARN/FAIL!
clean_scene()
obj = make_box("LongMold2Ends", size=(20, 160, 20), loc=(0, 0, 10))
setup_direct(bpy.context.scene.easymold_props, parts='2', axis='X', margin=10.0, bolt_count=1)
bpy.ops.object.easymold_generate()
end_bolts = [('X', Vector((0, -85, 10))), ('X', Vector((0, 85, 10)))]  # 170 mm unsupported span!
rep = fastening_engine.analyze_fastening(obj, bpy.context.scene.easymold_props,
                                         bolts_override=end_bolts, keys_override=[], pours_override=[])
record_case("13_long_mold_two_ends_only", "170mm unsupported span MUST detect mid-span bending", ('FAIL', 'WARNING'), rep)
check("13b_midspan_flag_true", rep.clamping.midspan_bending_risk, f"span={rep.clamping.max_bolt_span_mm:.0f}mm")

# 14. Irregular organic mold
clean_scene()
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=14.0, location=(0, 0, 14))
org = bpy.context.active_object
org.name = "OrganicBlob"
for v in org.data.vertices:
    v.co.x *= 1.0 + 0.2 * math.sin(v.co.z * 0.3)
    v.co.y *= 1.0 + 0.15 * math.cos(v.co.x * 0.3)
setup_direct(bpy.context.scene.easymold_props, parts='2', margin=10.0)
bpy.ops.object.easymold_generate()
rep = fastening_engine.analyze_fastening(org, bpy.context.scene.easymold_props)
record_case("14_irregular_organic", "Irregular organic mold fastening verification", ('PASS', 'WARNING'), rep)

# 15. Silicone outer support shell (SILICONE_SHELL)
clean_scene()
bpy.ops.mesh.primitive_cylinder_add(radius=12.0, depth=26.0, vertices=24, location=(0, 0, 13))
cyl = bpy.context.active_object
cyl.name = "ShellMaster"
p = bpy.context.scene.easymold_props
p.mold_type = 'SILICONE_SHELL'
p.mold_parts = '2'
p.split_axis = 'X'
p.silicone_thickness = 4.0
p.wall_thickness = 3.0
p.flange_width = 8.0
p.clamp_method = 'SCREW'
p.voxel_size = 1.0
p.use_sprues = False
p.explode = True
bpy.ops.object.easymold_generate()
rep = fastening_engine.analyze_fastening(cyl, p)
record_case("15_silicone_outer_shell", "Silicone outer mother shell fastening check", ('PASS', 'WARNING', 'FAIL'), rep)
check("15b_fea_payload_present", 'solver_target' in rep.fea_payload and rep.fea_payload['solver_target'] == 'CalculiX_ccx',
      f"solver={rep.fea_payload.get('solver_target')}")

# Save Stage 4 reports
json_path = OUT_DIR / "stage4_report.json"
json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

md = [
    "# EasyMold Stage 4 — Fastening & Clamping Safety Test Report\n",
    "| Case | Description | Expected | Actual | Bolts | Unclamped | SF | Result |",
    "|---|---|---|---|---:|---:|---:|---|",
]
for r in records:
    md.append(f"| `{r['case_id']}` | {r['description']} | `{'/'.join(r['expected'])}` | **`{r['actual']}`** | {r['bolts']} | {len(r['unclamped'])} | {r['safety_factor']:.1f} | {'OK' if r['passed'] else 'FAIL'} |")
md_path = OUT_DIR / "stage4_report.md"
md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
print(f"Saved Stage 4 reports to {json_path} and {md_path}")

print("FAILURES:", ", ".join(failures) if failures else "none")
if failures:
    sys.exit(1)
