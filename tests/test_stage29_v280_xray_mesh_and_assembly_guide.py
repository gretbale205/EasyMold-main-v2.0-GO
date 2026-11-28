# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 29 (v2.8.0) X-Ray / Mesh / Wireframe View Mode Controller & HTML Assembly Guide / BOM CSV Tests."""
import importlib.util
import os
import shutil
import sys
import tempfile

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
    assembly_guide_engine as age,
    auto_mold_orchestrator as amo,
)

easymold.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
if not hasattr(bpy.context.scene, "easymold_props"):
    easymold.register()

mesh = bpy.data.meshes.new("GuideTestSphere")
bm = bmesh.new()
bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=20.0)
bm.to_mesh(mesh)
bm.free()
model = bpy.data.objects.new("GuideTestSphere", mesh)
bpy.context.scene.collection.objects.link(model)
bpy.context.view_layer.objects.active = model
model.select_set(True)

props = bpy.context.scene.easymold_props
props.wizard_part_count = '4'
props.margin = 10.0
res = amo.auto_generate_mold(model, context=bpy.context, bake_hardware=True)
assert res.status in (amo.PASS, amo.WARNING)
coll = bpy.data.collections.get(res.collection_name)
pcs = amo.get_group_pieces(coll)

# T1: X-Ray, Mesh, Wireframe, and Normal View Modes (headless-safe + object display attributes!)
assert bpy.ops.object.easymold_set_view_mode(mode='XRAY') == {'FINISHED'}
assert bpy.context.scene.get("easymold_active_view_mode") == "XRAY"
assert bpy.ops.object.easymold_set_view_mode(mode='MESH') == {'FINISHED'}
assert all(p.show_wire is True for p in pcs)
assert bpy.ops.object.easymold_set_view_mode(mode='WIREFRAME') == {'FINISHED'}
assert all(p.display_type == 'WIRE' for p in pcs)
assert bpy.ops.object.easymold_set_view_mode(mode='NORMAL') == {'FINISHED'}
assert all(p.display_type == 'TEXTURED' and p.show_wire is False for p in pcs)
print("  PASS T1: X-Ray, Mesh, Wireframe, and Normal view modes & restore verified!")

# T2: Visual HTML Assembly Guide + Excel BOM CSV + Adjacency Graph JSON!
out_dir = tempfile.mkdtemp(prefix="easymold_v280_guide_")
try:
    gres = age.export_assembly_guide(coll, out_dir, source=model, props=props)
    assert gres["ok"] and gres["piece_count"] == len(pcs) and gres["seam_count"] >= 2
    assert os.path.isfile(gres["html_path"]) and os.path.isfile(gres["csv_path"]) and os.path.isfile(gres["json_path"])
    htxt = open(gres["html_path"], encoding="utf-8").read()
    assert "EasyMold Montaj ve Üretim Kılavuzu" in htxt and "A1" in htxt and "↔" in htxt
    print(f"  PASS T2: Assembly guide exported ({gres['piece_count']} pcs, {gres['seam_count']} seams -> HTML + BOM CSV + JSON)!")
finally:
    shutil.rmtree(out_dir, ignore_errors=True)

print("\nSTAGE 29 (v2.8.0) X-RAY/MESH & ASSEMBLY GUIDE SUITE: ALL 2 TESTS PASSED!")
