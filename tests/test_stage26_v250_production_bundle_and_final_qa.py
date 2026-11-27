# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 26 (v2.5.0 — Roadmap Stages 6 & 7) Complete Production Export Bundle & Final QA Tests."""
import importlib.util
import json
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

from easymold import auto_mold_orchestrator as amo  # noqa: E402

easymold.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
if not hasattr(bpy.context.scene, "easymold_props"):
    easymold.register()

mesh = bpy.data.meshes.new("BundleSphere")
bm = bmesh.new()
bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=20.0)
bm.to_mesh(mesh)
bm.free()
model = bpy.data.objects.new("BundleSphere", mesh)
bpy.context.scene.collection.objects.link(model)
bpy.context.view_layer.objects.active = model
model.select_set(True)

props = bpy.context.scene.easymold_props
props.wizard_part_count = '2'
props.margin = 10.0
props.sealing_type = 'GROOVE'
props.outer_mark_style = 'BOTH'
props.use_nut_pockets = True
props.export_format = 'STL'

out_dir = tempfile.mkdtemp(prefix="easymold_v250_bundle_")
try:
    props.export_folder = out_dir
    res = amo.auto_generate_mold(model, context=bpy.context, bake_hardware=True)
    assert res.status in (amo.PASS, amo.WARNING)

    op = bpy.ops.object.easymold_wizard_export()
    assert op == {'FINISHED'}, f"Wizard export failed: {op}"

    stls = [f for f in os.listdir(out_dir) if f.lower().endswith(".stl")]
    qa_p = os.path.join(out_dir, "mold_qa_report.json")
    guide_p = os.path.join(out_dir, "montaj_ve_dokum_talimati.md")
    assert len(stls) >= 2, f"Expected >= 2 STL files, got {stls}"
    assert os.path.isfile(qa_p), "Missing mold_qa_report.json!"
    assert os.path.isfile(guide_p), "Missing montaj_ve_dokum_talimati.md!"

    qa_data = json.load(open(qa_p, encoding="utf-8"))
    guide_txt = open(guide_p, encoding="utf-8").read()
    assert "bambu_a1_estimate" in qa_data and qa_data["bambu_a1_estimate"].get("fits_bed") is True
    assert "Bambu Lab A1 Combo" in guide_txt and "Montaj Sırası" in guide_txt and "Döküm ve Söküm" in guide_txt
    print(f"  PASS T1: Production bundle exported ({len(stls)} STLs + mold_qa_report.json + montaj_ve_dokum_talimati.md)!")
finally:
    shutil.rmtree(out_dir, ignore_errors=True)

print("\nSTAGE 26 (v2.5.0) PRODUCTION BUNDLE & FINAL QA SUITE: ALL TESTS PASSED!")
