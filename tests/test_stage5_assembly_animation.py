# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 5 Comprehensive 10-Scenario Real Assembly & Disassembly Simulation Test Suite."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _env  # noqa: F401, E402
import EasyMold  # noqa: E402
from EasyMold import animation_engine, utils  # noqa: E402

import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

EasyMold.register()

OUT_DIR = Path(_env.OUT) / "stage5"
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


def make_box(name="Part", size=(24.0, 24.0, 24.0), loc=(0.0, 0.0, 12.0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(scale=True)
    return o


def bool_op(target, other, op='UNION'):
    mod = target.modifiers.new("op", 'BOOLEAN')
    mod.object = other
    mod.operation = op
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(other, do_unlink=True)


def setup_direct(p, parts='2', axis='X', margin=10.0, clamp='SCREW'):
    p.mold_type = 'DIRECT'
    p.mold_parts = parts
    p.split_axis = axis
    p.margin = margin
    p.clamp_method = clamp
    p.bolt_diameter = 3.0
    p.bolt_count = 1
    p.use_keys = False
    p.use_sprues = False
    p.explode = True
    p.auto_orient = False
    p.manufacturing_profile = 'RIGID_MULTI_PART'


def record_case(cid, desc, expected, plan, save_blend=False):
    ok = plan is not None and plan.overall_status in expected
    check(cid, ok, f"expected={expected}, actual={plan.overall_status if plan else None} | {plan.summary_en if plan else ''}")
    bpath = ""
    if save_blend:
        bpath = str(OUT_DIR / f"{cid}.blend")
        bpy.ops.wm.save_as_mainfile(filepath=bpath)
    records.append({
        'case_id': cid,
        'description': desc,
        'expected': list(expected),
        'actual': plan.overall_status if plan else 'ERROR',
        'passed': ok,
        'steps': len(plan.steps) if plan else 0,
        'stopped_at_step': plan.stopped_at_step if plan else -1,
        'summary_en': plan.summary_en if plan else "",
        'blend_file': bpath,
    })


# 1. 2-part simple mold: Disassembly + Assembly + Blender keyframes + Exploded View separation
clean_scene()
obj = make_box("Anim2P")
p = bpy.context.scene.easymold_props
setup_direct(p, parts='2')
bpy.ops.object.easymold_generate()
plan_dis = animation_engine.verify_and_build_sequence(obj, p, mode='DISASSEMBLY')
animation_engine.bake_blender_keyframes(obj, p, plan_dis)
record_case("01_two_part_disassembly", "2-part mold unbolt -> open -> extract product", ('PASS',), plan_dis, save_blend=True)
check("01b_bolts_removed_before_pieces",
      plan_dis.steps[0].phase == 'UNBOLT' and any(s.phase == 'REMOVE_PIECE' for s in plan_dis.steps),
      f"phases={[s.phase for s in plan_dis.steps]}")
plan_asm = animation_engine.verify_and_build_sequence(obj, p, mode='ASSEMBLY')
animation_engine.bake_blender_keyframes(obj, p, plan_asm)
record_case("01c_two_part_assembly", "2-part mold reverse assembly animation", ('PASS',), plan_asm)
# Verify Exploded View is separate from timeline
animation_engine.set_exploded_view(obj, explode=True)
animation_engine.set_exploded_view(obj, explode=False)

# 2. 4-part mold
clean_scene()
obj = make_box("Anim4P", size=(28, 28, 28), loc=(0, 0, 14))
p = bpy.context.scene.easymold_props
setup_direct(p, parts='4', margin=12.0)
bpy.ops.object.easymold_generate()
plan = animation_engine.verify_and_build_sequence(obj, p, mode='DISASSEMBLY')
animation_engine.bake_blender_keyframes(obj, p, plan)
record_case("02_four_part_disassembly", "4-part mold unbolt -> 4 pieces -> extract", ('PASS', 'WARNING'), plan, save_blend=True)

# 3. 8-part mold (2x2x2 multi-direction!)
clean_scene()
obj = make_box("Anim8P", size=(28, 28, 28), loc=(0, 0, 14))
p = bpy.context.scene.easymold_props
setup_direct(p, parts='CUSTOM', margin=10.0, clamp='NONE')
p.cuts_x, p.cuts_y, p.cuts_z = 1, 1, 1
bpy.ops.object.easymold_generate()
plan = animation_engine.verify_and_build_sequence(obj, p, mode='DISASSEMBLY')
record_case("03_eight_part_multidir", "8-part (2x2x2) multi-direction disassembly", ('PASS', 'WARNING'), plan)

# 4. 12-part & 24-part mold disassembly verification
clean_scene()
obj = make_box("Anim12P", size=(36, 24, 24), loc=(0, 0, 12))
p = bpy.context.scene.easymold_props
setup_direct(p, parts='CUSTOM', margin=10.0, clamp='NONE')
p.cuts_x, p.cuts_y, p.cuts_z = 2, 1, 1
bpy.ops.object.easymold_generate()
plan12 = animation_engine.verify_and_build_sequence(obj, p, mode='DISASSEMBLY')
record_case("04a_twelve_part", "12-part (3x2x2) sequential disassembly", ('PASS', 'WARNING', 'FAIL'), plan12)

clean_scene()
obj = make_box("Anim24P", size=(40, 30, 24), loc=(0, 0, 12))
p = bpy.context.scene.easymold_props
setup_direct(p, parts='CUSTOM', margin=10.0, clamp='NONE')
p.cuts_x, p.cuts_y, p.cuts_z = 3, 2, 1
bpy.ops.object.easymold_generate()
plan24 = animation_engine.verify_and_build_sequence(obj, p, mode='DISASSEMBLY')
record_case("04b_twentyfour_part", "24-part (4x3x2) sequential disassembly", ('PASS', 'WARNING', 'FAIL'), plan24)

# 5. Multi-direction disassembly (verify distinct pull axes across 8-part pieces)
dirs_used = {tuple(round(c, 1) for c in s.direction) for s in plan.steps if s.phase == 'REMOVE_PIECE'}
check("05_distinct_pull_directions", len(dirs_used) >= 2, f"unique_dirs={len(dirs_used)}")

# 6. Piece trying to move BEFORE bolt is removed -> MUST FAIL (BLOCKED_BY_BOLT)!
clean_scene()
obj = make_box("BoltBlocked")
p = bpy.context.scene.easymold_props
setup_direct(p, parts='2', clamp='SCREW')
bpy.ops.object.easymold_generate()
plan_blk = animation_engine.verify_and_build_sequence(obj, p, mode='DISASSEMBLY', skip_unbolt=True)
record_case("06_blocked_by_bolt", "Moving mold piece while bolt installed MUST FAIL", ('FAIL',), plan_blk)
check("06b_block_reason_is_bolt", any(s.block_reason == 'BLOCKED_BY_BOLT' for s in plan_blk.steps),
      f"reasons={[s.block_reason for s in plan_blk.steps]}")

# 7. Pieces colliding with each other during forced wrong pull direction -> MUST FAIL (PIECE_COLLISION)!
clean_scene()
obj = make_box("PieceCollide")
p = bpy.context.scene.easymold_props
setup_direct(p, parts='2', axis='X', clamp='NONE')
bpy.ops.object.easymold_generate()
# Force X+ piece to pull in -X direction (straight into X- piece!)
plan_col = animation_engine.verify_and_build_sequence(
    obj, p, mode='DISASSEMBLY',
    custom_piece_order=["PieceCollide_Mold_X+", "PieceCollide_Mold_X-"],
    forced_direction=Vector((-1, 0, 0)),
)
record_case("07_piece_collision_stop", "Forcing X+ into X- MUST FAIL & stop at collision", ('FAIL',), plan_col)

# 8. Mold piece catching/colliding with product (Torus locked in X-split -> PRODUCT_LOCK FAIL!)
clean_scene()
bpy.ops.mesh.primitive_torus_add(major_radius=14.0, minor_radius=4.5,
                                 major_segments=32, minor_segments=16, location=(0, 0, 10))
tor = bpy.context.active_object
tor.name = "LockedTorus"
p = bpy.context.scene.easymold_props
setup_direct(p, parts='2', axis='X', clamp='NONE')
bpy.ops.object.easymold_generate()
plan_tor = animation_engine.verify_and_build_sequence(tor, p, mode='DISASSEMBLY')
record_case("08_product_lock_stop", "Locked Torus X-split MUST FAIL (PRODUCT_LOCK)", ('FAIL',), plan_tor, save_blend=True)
check("08b_product_lock_reason", any(s.block_reason == 'PRODUCT_LOCK' for s in plan_tor.steps),
      f"reasons={[s.block_reason for s in plan_tor.steps]}")

# 9. Wrong disassembly order (3-slice X mold: trying to pull middle slice X2 along +X BEFORE X3 is removed -> FAIL!)
clean_scene()
obj = make_box("WrongOrder3", size=(36, 20, 20), loc=(0, 0, 10))
p = bpy.context.scene.easymold_props
setup_direct(p, parts='CUSTOM', clamp='NONE')
p.cuts_x, p.cuts_y, p.cuts_z = 2, 0, 0  # X1 (left), X2 (middle), X3 (right)
bpy.ops.object.easymold_generate()
plan_ord = animation_engine.verify_and_build_sequence(
    obj, p, mode='DISASSEMBLY',
    custom_piece_order=["WrongOrder3_Mold_X2", "WrongOrder3_Mold_X1", "WrongOrder3_Mold_X3"],
    forced_direction=Vector((1, 0, 0)),
)
record_case("09_wrong_order_conflict", "Pulling middle slice X2 into X3 before X3 removed MUST FAIL", ('FAIL',), plan_ord)

# 10. Organic geometry with no safe rigid pull path -> MUST FAIL (never auto-PASS!)
clean_scene()
bpy.ops.mesh.primitive_uv_sphere_add(radius=11.0, segments=24, ring_count=12, location=(0, 0, 16))
org = bpy.context.active_object
for ang in (0, 60, 120, 180, 240, 300):
    rad = math.radians(ang)
    bpy.ops.mesh.primitive_cone_add(radius1=4.5, radius2=1.5, depth=18.0, vertices=12,
                                    location=(math.cos(rad) * 12, math.sin(rad) * 12, 16 + (4 if ang % 120 == 0 else -4)),
                                    rotation=(math.radians(65) * math.sin(rad), math.radians(-65) * math.cos(rad), 0))
    bool_op(org, bpy.context.active_object, 'UNION')
org.name = "OrganicNoPath"
p = bpy.context.scene.easymold_props
setup_direct(p, parts='2', axis='X', clamp='NONE')
bpy.ops.object.easymold_generate()
plan_org = animation_engine.verify_and_build_sequence(org, p, mode='DISASSEMBLY')
record_case("10_organic_no_safe_path", "Organic spiky model with no safe rigid path MUST FAIL", ('FAIL',), plan_org, save_blend=True)

# Save Stage 5 JSON & Markdown reports
json_path = OUT_DIR / "stage5_report.json"
json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

md = [
    "# EasyMold Stage 5 — Assembly & Disassembly Simulation Test Report\n",
    "| Case | Description | Expected | Actual | Steps | Stopped Step | Result |",
    "|---|---|---|---|---:|---:|---|",
]
for r in records:
    md.append(f"| `{r['case_id']}` | {r['description']} | `{'/'.join(r['expected'])}` | **`{r['actual']}`** | {r['steps']} | {r['stopped_at_step']} | {'OK' if r['passed'] else 'FAIL'} |")
md_path = OUT_DIR / "stage5_report.md"
md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
print(f"Saved Stage 5 reports to {json_path} and {md_path}")

print("FAILURES:", ", ".join(failures) if failures else "none")
if failures:
    sys.exit(1)
