# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for EasyMold enhancements:
1. Custom split positions (split_offset, split_offset_2) & editable Split Plane in layout
2. Sealing layer (Gasket Groove & Tongue & Groove) — manifoldness and volume difference
3. Pry slots (easy demolding notches) — manifoldness and material removed
4. Custom funnel top radius (funnel_width)
5. Usability / demoldability checker and Auto-Optimize Split
6. Turkish / English i18n switching
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _env  # noqa: F401, E402
import EasyMold  # noqa: E402
from EasyMold import i18n, utils  # noqa: E402

import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

EasyMold.register()

failures = []


def check(name, cond, detail=""):
    if cond:
        print(f"   ok   {name}: {detail}")
    else:
        print(f"  FAIL  {name}: {detail}")
        failures.append(f"{name}: {detail}")


def clean_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_box(name="Part", size=(30.0, 20.0, 20.0), loc=(0.0, 0.0, 10.0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(scale=True)
    return obj


def make_l_shape():
    """Asymmetric T/L-like part where one split axis has undercuts and another releases cleanly."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 10))
    a = bpy.context.active_object
    a.scale = (40, 20, 20)
    bpy.ops.object.transform_apply(scale=True)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(10, 0, 26))
    b = bpy.context.active_object
    b.scale = (20, 20, 16)
    bpy.ops.object.transform_apply(scale=True)
    m = a.modifiers.new("u", 'BOOLEAN')
    m.object = b
    m.operation = 'UNION'
    bpy.context.view_layer.objects.active = a
    bpy.ops.object.modifier_apply(modifier=m.name)
    bpy.data.objects.remove(b)
    a.name = "AsymPart"
    return a


def mold_pieces(source):
    coll = utils.find_result(source)
    return [o for o in coll.objects if o.type == 'MESH' and "_Mold_" in o.name]


# 1. Custom Split Offset (2-part and 4-part)
clean_scene()
part = make_box("OffsetBox", size=(40, 24, 24), loc=(0, 0, 12))
p = bpy.context.scene.easymold_props
p.mold_type = 'DIRECT'
p.mold_parts = '2'
p.split_axis = 'X'
p.split_offset = 40.0  # +40% of half-width (20 mm) -> x = +8 mm
p.explode = False
p.use_keys = True
p.clamp_method = 'NONE'
bpy.ops.object.easymold_generate()
pieces = mold_pieces(part)
check("custom split 2-part count", len(pieces) == 2, f"{len(pieces)} pieces")
open_cnt = sum(utils.open_edges(o.data) for o in pieces)
check("custom split 2-part manifold", open_cnt == 0, f"open_edges={open_cnt}")
plus = next(o for o in pieces if o.name.endswith("X+"))
minus = next(o for o in pieces if o.name.endswith("X-"))
cut_x = min(v.co.x for v in plus.data.vertices)
# Keys protrude into X- or X+; check median cut face X or bounding box
max_minus = max(v.co.x for v in minus.data.vertices)
check("custom split shifted to +8mm", abs(max_minus - 8.0) < 0.5, f"X- max={max_minus:.2f} (expected ~8.0)")

# 2. Editable Split Plane in Layout
clean_scene()
part = make_box("LayoutSplitBox", size=(40, 24, 24), loc=(0, 0, 12))
p = bpy.context.scene.easymold_props
p.mold_type = 'DIRECT'
p.mold_parts = '2'
p.split_axis = 'X'
p.split_offset = 0.0
p.explode = False
p.use_keys = False
p.clamp_method = 'NONE'
bpy.ops.object.easymold_edit_layout(reset=True)
lay = utils.find_layout(part)
sp = next((o for o in lay.objects if o.get(utils.ROLE) == 'SPLIT_PLANE'), None)
check("layout has editable SPLIT_PLANE", sp is not None and not sp.hide_select, f"obj={sp.name if sp else None}")
sp.location.x = -6.0
bpy.context.view_layer.update()
bpy.ops.object.easymold_generate()
pieces = mold_pieces(part)
minus = next(o for o in pieces if o.name.endswith("X-"))
max_minus = max(v.co.x for v in minus.data.vertices)
check("layout moved SPLIT_PLANE used by generate", abs(max_minus - (-6.0)) < 0.2, f"X- max={max_minus:.2f}")

# 3. Sealing Layer: GROOVE and TONGUE_GROOVE
clean_scene()
part = make_box("SealBox", size=(24, 24, 24), loc=(0, 0, 12))
p = bpy.context.scene.easymold_props
p.mold_type = 'DIRECT'
p.mold_parts = '2'
p.split_axis = 'X'
p.margin = 12.0
p.explode = False
p.use_keys = True
p.clamp_method = 'NONE'
p.sealing_type = 'NONE'
bpy.ops.object.easymold_generate()
vol_none = sum(utils.mesh_volume(o.data) for o in mold_pieces(part))

p.sealing_type = 'GROOVE'
p.sealing_width = 2.0
p.sealing_depth = 1.2
bpy.ops.object.easymold_generate()
pcs_g = mold_pieces(part)
open_g = sum(utils.open_edges(o.data) for o in pcs_g)
vol_g = sum(utils.mesh_volume(o.data) for o in pcs_g)
check("sealing GROOVE manifold", open_g == 0, f"open_edges={open_g}")
check("sealing GROOVE removes material", vol_g < vol_none - 50.0, f"vol_none={vol_none:.0f}, vol_groove={vol_g:.0f}")

p.sealing_type = 'TONGUE_GROOVE'
bpy.ops.object.easymold_generate()
pcs_tg = mold_pieces(part)
open_tg = sum(utils.open_edges(o.data) for o in pcs_tg)
vol_tg_plus = utils.mesh_volume(next(o for o in pcs_tg if o.name.endswith("X+")).data)
vol_tg_minus = utils.mesh_volume(next(o for o in pcs_tg if o.name.endswith("X-")).data)
check("sealing TONGUE_GROOVE manifold", open_tg == 0, f"open_edges={open_tg}")
check("sealing TONGUE_GROOVE adds ridge on + and groove on -", vol_tg_plus > vol_tg_minus + 50.0,
      f"X+={vol_tg_plus:.0f}, X-={vol_tg_minus:.0f}")

# 4. Pry Slots (Easy Open)
p.sealing_type = 'NONE'
p.use_pry_slots = True
p.pry_slot_width = 12.0
p.pry_slot_depth = 3.0
bpy.ops.object.easymold_generate()
pcs_pry = mold_pieces(part)
open_pry = sum(utils.open_edges(o.data) for o in pcs_pry)
vol_pry = sum(utils.mesh_volume(o.data) for o in pcs_pry)
check("pry slots manifold", open_pry == 0, f"open_edges={open_pry}")
check("pry slots remove outer seam material", vol_pry < vol_none - 50.0, f"vol_none={vol_none:.0f}, vol_pry={vol_pry:.0f}")

# 5. Custom Funnel Width
p.use_pry_slots = False
p.use_sprues = True
p.pour_style = 'FUNNEL'
p.sprue_radius = 3.0
p.sprue_height = 10.0
p.funnel_width = 12.0
bpy.ops.object.easymold_generate()
pcs_fun = mold_pieces(part)
open_fun = sum(utils.open_edges(o.data) for o in pcs_fun)
check("custom funnel_width manifold", open_fun == 0, f"open_edges={open_fun}")

# 6. Usability Checker & Auto-Optimize Split
clean_scene()
asym = make_l_shape()
p = bpy.context.scene.easymold_props
p.mold_type = 'DIRECT'
p.mold_parts = '2'
p.split_axis = 'Z'
p.split_offset = 0.0
p.use_pry_slots = False
bpy.ops.object.easymold_check_usability()
rep = utils.get_usability_report(asym)
check("usability report created", rep is not None and 0 <= rep['score'] <= 100,
      f"score={rep['score'] if rep else None}, grade={rep['grade'] if rep else None}")
bpy.ops.object.easymold_auto_optimize()
rep2 = utils.get_usability_report(asym)
check("auto-optimize improves or maintains score", rep2['score'] >= rep['score'],
      f"before={rep['score']}, after={rep2['score']}, axis={p.split_axis}, offset={p.split_offset:g}")
check("auto-optimize enables pry slots on direct split mold", p.use_pry_slots, f"use_pry_slots={p.use_pry_slots}")

# 7. Turkish & English i18n
i18n.set_language('TR')
check("i18n Turkish active", i18n.tr("Generate Mold") == "Kalıp Oluştur" and i18n.tr("Sealing Layer") == "Sızdırmazlık Katmanı",
      f"tr={i18n.tr('Generate Mold')}")
i18n.set_language('EN')
check("i18n English active", i18n.tr("Generate Mold") == "Generate Mold" and i18n.tr("Sealing Layer") == "Sealing Layer",
      f"en={i18n.tr('Generate Mold')}")
i18n.set_language('AUTO')

# 8. Zero-collision through-bolts + bolt_count & bolt_clearance
clean_scene()
part = make_box("BoltBox", size=(40, 40, 40), loc=(0, 0, 20))
p = bpy.context.scene.easymold_props
p.mold_type = 'DIRECT'
p.mold_parts = '4'
p.split_axis = 'X'
p.margin = 12.0
p.clamp_method = 'SCREW'
p.bolt_diameter = 4.0
p.bolt_clearance = 0.3
p.bolt_count = 2
b = utils.MoldBuilder(part, p, 'PLAN')
try:
    b.prepare(use_layout=False)
    axes = b.split_axes()
    b.auto_spec(axes)
    bolts = list(b.bolts)
    min_d = 1e9
    for idx1 in range(len(bolts)):
        ax1, p1 = bolts[idx1]
        i1 = utils.AXIS_INDEX[ax1]
        for idx2 in range(idx1 + 1, len(bolts)):
            ax2, p2 = bolts[idx2]
            i2 = utils.AXIS_INDEX[ax2]
            if i1 == i2:
                j, k = [n for n in range(3) if n != i1]
                d = ((p1[j] - p2[j]) ** 2 + (p1[k] - p2[k]) ** 2) ** 0.5
            else:
                k = 3 - i1 - i2
                d = abs(p1[k] - p2[k])
            min_d = min(min_d, d)
    check("through-bolts never intersect in 3D", len(bolts) >= 6 and min_d >= 2 * (2.0 + 0.3) + 1.4,
          f"bolts={len(bolts)}, min_3d_dist={min_d:.2f} mm")
finally:
    b.discard()

# 9. Multi-Grid (CUSTOM) 12-part mold (3x2x2)
clean_scene()
part = make_box("GridBox", size=(36, 24, 24), loc=(0, 0, 12))
p = bpy.context.scene.easymold_props
p.mold_type = 'DIRECT'
p.mold_parts = 'CUSTOM'
p.cuts_x = 2  # 3 slices
p.cuts_y = 1  # 2 slices
p.cuts_z = 1  # 2 slices -> 3 * 2 * 2 = 12 pieces!
p.clamp_method = 'NONE'
p.use_keys = True
p.use_sprues = False
p.explode = False
bpy.ops.object.easymold_generate()
pcs_12 = mold_pieces(part)
open_12 = sum(utils.open_edges(o.data) for o in pcs_12)
check("multi-grid 12-part piece count", len(pcs_12) == 12, f"{len(pcs_12)} pieces")
check("multi-grid 12-part manifold", open_12 == 0, f"open_edges={open_12}")

# 10. Side-by-Side Inspection & Assemble
orig_locs = {o.name: o.location.copy() for o in pcs_12}
bpy.ops.object.easymold_arrange_inspect(mode='INSPECT')
zs = [min((o.matrix_world @ Vector(c)).z for c in o.bound_box) for o in pcs_12]
check("side-by-side rests on Z=0", all(abs(z) < 0.2 for z in zs), f"min_zs={[round(z, 2) for z in zs[:4]]}")
bpy.ops.object.easymold_arrange_inspect(mode='ASSEMBLE')
restored = all((o.location - orig_locs[o.name]).length < 1e-4 for o in pcs_12)
check("assemble restores original positions", restored, f"restored={restored}")

# 11. 3D Printer-Style Layer Inspector (Layer 50 at 0.2 mm = +10.0 mm)
p.layer_height = 0.20
p.layer_index = 50
p.layer_slice_axis = 'Z'
p.layer_preview_active = True
slice_coll = bpy.data.collections.get(utils.LAYER_COLL_NAME)
check("layer inspector creates sliced preview", slice_coll is not None and len(slice_coll.objects) > 0,
      f"sliced_objs={len(slice_coll.objects) if slice_coll else 0}")
lo, hi, total, cut_coord = utils.get_layer_info(bpy.context)
max_z_sliced = max(v.co.z for o in slice_coll.objects for v in o.data.vertices)
check("layer inspector cuts at exact layer height", abs(max_z_sliced - cut_coord) < 0.05,
      f"max_z={max_z_sliced:.2f}, expected={cut_coord:.2f} (layer 50/{total})")
p.layer_preview_active = False
check("layer inspector cleans up cleanly", bpy.data.collections.get(utils.LAYER_COLL_NAME) is None, "cleaned")

# 12. Free / Diagonal Cut Plane Slicing + Auto Keys & Bolts
clean_scene()
part = make_box("DiagBox", size=(24, 24, 24), loc=(0, 0, 12))
p = bpy.context.scene.easymold_props
p.mold_type = 'DIRECT'
p.mold_parts = '2'
p.split_axis = 'X'
p.clamp_method = 'SCREW'
p.use_keys = True
p.use_sprues = False
p.explode = False
bpy.ops.object.easymold_generate()
target_piece = mold_pieces(part)[0]
bpy.context.view_layer.objects.active = target_piece
bpy.ops.object.easymold_add_cut_plane()
plane = bpy.data.objects.get(utils.CUT_PLANE_NAME)
check("free cut plane created", plane is not None, f"plane={plane.name if plane else None}")
bpy.context.view_layer.objects.active = target_piece
bpy.ops.object.easymold_slice_piece()
pcs_after = mold_pieces(part)
open_diag = sum(utils.open_edges(o.data) for o in pcs_after)
check("diagonal slice splits piece into 2+1=3 total", len(pcs_after) == 3, f"pieces={len(pcs_after)}")
check("diagonal slice manifold", open_diag == 0, f"open_edges={open_diag}")

print("FAILURES:", ", ".join(failures) if failures else "none")
if failures:
    sys.exit(1)
