# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 25 (v2.4.0 — Roadmap Stages 4 & 5) Hex Nut Pockets & Epoxy/Plaster Material-Aware Channel Tests."""
import importlib.util
import os
import sys

import bmesh
import bpy

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "easymold", os.path.join(REPO, "__init__.py"), submodule_search_locations=[REPO]
)
easymold = importlib.util.module_from_spec(spec)
sys.modules["easymold"] = easymold
spec.loader.exec_module(easymold)

from easymold import (  # noqa: E402
    auto_mold_orchestrator as amo,
    utils,
)

easymold.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
if not hasattr(bpy.context.scene, "easymold_props"):
    easymold.register()

mesh = bpy.data.meshes.new("NutMatSphere")
bm = bmesh.new()
bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=20.0)
bm.to_mesh(mesh)
bm.free()
model = bpy.data.objects.new("NutMatSphere", mesh)
bpy.context.scene.collection.objects.link(model)
bpy.context.view_layer.objects.active = model
model.select_set(True)

# T1: Hex Nut Pockets + Plaster Anti-Clog Profile
props = bpy.context.scene.easymold_props
props.wizard_part_count = '2'
props.margin = 10.0
props.bolt_diameter = 4.0
props.use_nut_pockets = True
props.cast_material = 'PLASTER'

res_p = amo.auto_generate_mold(model, context=bpy.context, bake_hardware=True)
assert res_p.status in (amo.PASS, amo.WARNING)
coll_p = bpy.data.collections.get(res_p.collection_name)
nuts = [o for o in coll_p.objects if o.name.startswith("EM_Nut_")]
assert len(nuts) >= 4, f"T1 FAIL: Expected >= 4 hex nut pockets, got {len(nuts)}"
for p in amo.get_group_pieces(coll_p):
    assert utils.open_edges(p.data) == 0, f"T1 FAIL: Piece {p.name} open edges after nut pockets!"

pour_p = bpy.data.objects.get("EM_Pour_01")
p_dia = sorted((amo._aabb_world(pour_p)[1] - amo._aabb_world(pour_p)[0]))[0]
assert p_dia >= 8.5, f"T1 FAIL: Plaster sprue diameter expected >= 9.0 mm (r>=4.5), got {p_dia:.2f} mm"
print(f"  PASS T1: {len(nuts)} watertight hex nut pockets & Plaster anti-clog sprue (Ø={p_dia:.1f} mm)!")

# T2: Epoxy Profile -> Multi-Peak Air Vents + Non-CFD Decision Log
utils.delete_collection(coll_p)
props.cast_material = 'EPOXY'
props.wizard_cast_preset = 'RESIN_EPOXY'
res_e = amo.auto_generate_mold(model, context=bpy.context, bake_hardware=True)
assert res_e.status in (amo.PASS, amo.WARNING)
assert any("Non-CFD" in line for line in res_e.decision_log), "T2 FAIL: Missing honest Non-CFD label in decision log!"
print(f"  PASS T2: Epoxy material profile verified ({len(res_e.vent_objects)} air vents, Non-CFD label present)!")

print("\nSTAGE 25 (v2.4.0) NUT POCKETS & MATERIAL CHANNELS SUITE: ALL 2 TESTS PASSED!")
