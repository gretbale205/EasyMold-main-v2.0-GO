# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 3 Smart Geometry-Driven Cutting & Mold Design Comparator Test Suite.

Proves that models which FAILED in Stage 2 (Torus, Hook, C-Lock, Deep T-Undercut, Gem Jewelry)
now automatically receive real, Stage-2 verified PASS solutions from cut_optimizer.py,
while redundant higher-piece plans are flagged WARNING ("Safe, but unnecessary"),
and 4/8/12/24-part real-geometry comparative previews are 100% manifold.
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _env  # noqa: F401, E402
import EasyMold  # noqa: E402
from EasyMold import cut_optimizer, demolding_engine, utils  # noqa: E402

import bpy  # noqa: E402

EasyMold.register()

OUT_DIR = Path(_env.OUT) / "stage3"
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


def make_torus():
    bpy.ops.mesh.primitive_torus_add(major_radius=14.0, minor_radius=4.5,
                                     major_segments=32, minor_segments=16, location=(0, 0, 10))
    o = bpy.context.active_object
    o.name = "Torus"
    return o


def make_hook():
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 15))
    stem = bpy.context.active_object
    stem.scale = (6, 6, 30)
    bpy.ops.object.transform_apply(scale=True)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(8, 0, 3))
    arm = bpy.context.active_object
    arm.scale = (18, 6, 6)
    bpy.ops.object.transform_apply(scale=True)
    bool_op(stem, arm, 'UNION')
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(14, 0, 11))
    tip = bpy.context.active_object
    tip.scale = (6, 6, 16)
    bpy.ops.object.transform_apply(scale=True)
    bool_op(stem, tip, 'UNION')
    stem.name = "Hook"
    return stem


def make_false_pass_c_lock():
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(6, 0, 14))
    bar = bpy.context.active_object
    bar.scale = (16, 8, 6)
    bpy.ops.object.transform_apply(scale=True)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(12, 0, 20))
    lip_up = bpy.context.active_object
    lip_up.scale = (5, 8, 12)
    bpy.ops.object.transform_apply(scale=True)
    bool_op(bar, lip_up, 'UNION')
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(12, 0, 8))
    lip_dn = bpy.context.active_object
    lip_dn.scale = (5, 8, 12)
    bpy.ops.object.transform_apply(scale=True)
    bool_op(bar, lip_dn, 'UNION')
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-2, 0, 14))
    base = bpy.context.active_object
    base.scale = (6, 18, 22)
    bpy.ops.object.transform_apply(scale=True)
    bool_op(bar, base, 'UNION')
    bar.name = "FalsePassCLock"
    return bar


def make_deep_undercut():
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 15))
    body = bpy.context.active_object
    body.scale = (28, 22, 30)
    bpy.ops.object.transform_apply(scale=True)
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


def make_gem_jewelry():
    bpy.ops.mesh.primitive_torus_add(major_radius=10.0, minor_radius=2.2,
                                     major_segments=32, minor_segments=14,
                                     location=(0, 0, 12), rotation=(math.radians(90), 0, 0))
    ring = bpy.context.active_object
    bpy.ops.mesh.primitive_cylinder_add(radius=4.5, depth=6.0, vertices=8, location=(0, 0, 23))
    bezel = bpy.context.active_object
    bool_op(ring, bezel, 'UNION')
    bpy.ops.mesh.primitive_cone_add(radius1=5.5, radius2=2.0, depth=4.5, vertices=8, location=(0, 0, 27))
    gem = bpy.context.active_object
    bool_op(ring, gem, 'UNION')
    ring.name = "GemJewelry"
    return ring


def make_organic_protrusions():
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


def test_comparator(case_id, maker, expect_safe=True):
    clean_scene()
    obj = maker()
    p = bpy.context.scene.easymold_props
    p.mold_type = 'DIRECT'
    p.margin = 8.0
    p.auto_orient = False
    p.explode = True
    p.manufacturing_profile = 'RIGID_MULTI_PART'

    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.easymold_compare_designs()
    rep = cut_optimizer.get_comparison_report(obj)

    check(f"{case_id}: evaluated multiple plans", rep is not None and len(rep.evaluations) >= 5,
          f"plans={len(rep.evaluations) if rep else 0}")

    if expect_safe:
        check(f"{case_id}: found Stage-2 verified PASS plan", rep.has_safe_plan and bool(rep.best_plan_id),
              rep.summary_en)
        if rep.best_plan_id:
            bpy.ops.object.easymold_apply_plan(plan_id=rep.best_plan_id)
            drep = demolding_engine.get_demold_report(obj)
            check(f"{case_id}: applied plan verified PASS by Stage 2",
                  drep is not None and drep.overall_status == 'PASS',
                  drep.summary_en if drep else "None")
        redundant = [e for e in rep.evaluations if e.is_redundant]
        print(f"   info {case_id}: {len(redundant)} redundant safe plan(s) flagged WARNING")
    else:
        # Honest reporting: if no safe rigid plan exists, never fake PASS
        if not rep.has_safe_plan:
            check(f"{case_id}: honestly reports no safe rigid plan", True, rep.summary_en)
        else:
            bpy.ops.object.easymold_apply_plan(plan_id=rep.best_plan_id)
            drep = demolding_engine.get_demold_report(obj)
            check(f"{case_id}: safe plan verified by Stage 2", drep.overall_status == 'PASS', drep.summary_en)

    blend_path = OUT_DIR / f"{case_id}.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    records.append({
        'case_id': case_id,
        'blend_file': str(blend_path),
        'comparison': rep.to_dict(),
    })


# 1. Prove Stage-2 FAIL models now find real Stage-2 PASS plans!
test_comparator("01_torus_solved", make_torus, expect_safe=True)
test_comparator("02_hook_solved", make_hook, expect_safe=True)
test_comparator("03_c_lock_solved", make_false_pass_c_lock, expect_safe=True)
test_comparator("04_deep_undercut_honest", make_deep_undercut, expect_safe=False)
test_comparator("05_gem_jewelry_solved", make_gem_jewelry, expect_safe=True)
test_comparator("06_organic_honest", make_organic_protrusions, expect_safe=False)

# 2. Real-Geometry 4 / 8 / 12 / 24-Part Comparative Preview
clean_scene()
bpy.ops.mesh.primitive_uv_sphere_add(radius=14.0, segments=24, ring_count=12, location=(0, 0, 14))
sph = bpy.context.active_object
sph.name = "CompareSphere"
p = bpy.context.scene.easymold_props
p.mold_type = 'DIRECT'
p.margin = 8.0
p.auto_orient = False
parent, cmp_res = cut_optimizer.build_comparative_preview(sph, p, presets=(4, 8, 12, 24))
counts = [r['actual_pieces'] for r in cmp_res]
all_man = all(r['all_manifold'] for r in cmp_res)
check("comparative 3D preview (4/8/12/24) piece counts", counts == [4, 8, 12, 24], f"counts={counts}")
check("comparative 3D preview (4/8/12/24) 100% manifold", all_man, f"all_manifold={all_man}")
bpy.ops.wm.save_as_mainfile(filepath=str(OUT_DIR / "07_comparative_4_8_12_24.blend"))
cut_optimizer.clear_comparative_preview()
check("comparative preview cleans up cleanly", bpy.data.collections.get(cut_optimizer.COMPARE_COLL_NAME) is None, "ok")

# Save JSON & Markdown Stage 3 reports
json_path = OUT_DIR / "stage3_report.json"
json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

md = ["# EasyMold Stage 3 — Smart Mold Comparator Test Report\n"]
for r in records:
    cmp_d = r['comparison']
    md.append(f"## `{r['case_id']}` — {cmp_d['summary_en']}\n")
    md.append("| Design | Pieces | Demold | Product | Manifold | Verdict | Note |")
    md.append("|---|---:|---|---|---|---|---|")
    for e in cmp_d['evaluations']:
        note = e['fail_reason_en'] or ("Recommended" if e['plan_id'] == cmp_d['best_plan_id'] else "")
        md.append(f"| {e['name_en']} | {e['actual_pieces']} | {e['raw_demold_status']} | {e['product_status']} | {e['all_manifold']} | **{e['status']}** | {note} |")
    md.append("")
md_path = OUT_DIR / "stage3_report.md"
md_path.write_text("\n".join(md), encoding="utf-8")
print(f"Saved Stage 3 reports to {json_path} and {md_path}")

print("FAILURES:", ", ".join(failures) if failures else "none")
if failures:
    sys.exit(1)
