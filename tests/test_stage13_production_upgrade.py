# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 13 tests — MANIFOLD Boolean, Conical Keys, Draft Heatmap, Printer Profiles & Fit Test Plate.

Tests:
1. 13A: Hybrid `MANIFOLD -> EXACT` boolean subtracts cleanly on watertight mesh (uses MANIFOLD)
   and falls back to EXACT on non-manifold mesh without crashing.
2. 13A: `create_conical_registration_pair` builds male conical pin + `+0.25 mm` female socket cutter.
3. 13B: `analyze_draft_and_silhouette` computes Green/Yellow/Red draft ratios, detects silhouette
   parting edges, and paints `EM_DraftHeatmap` color attribute without mutating vertex coordinates.
4. 13B: `check_printer_and_material` detects oversized mold (recommends 9 pieces) AND triggers
   `WARNING: CURE_INHIBITION_RISK` for `SLA_RESIN + SILICONE_PLATINUM`.
5. 13C: Wizard 2.0 `EASYMOLD_OT_wizard_analyze` + `EASYMOLD_OT_wizard_explode_toggle` (Patlat/Kapat)
   works end-to-end and returns pieces to exact closed coordinates.
6. 13D: `EASYMOLD_OT_create_fit_test_plate` creates printable `EM_FitTest_Plate` + `EM_FitTest_Pin`.
"""
import hashlib
import importlib
import os
import sys

import bmesh
import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_DIR = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

pkg = importlib.import_module(PKG_NAME)
mbe = importlib.import_module(f"{PKG_NAME}.mold_boolean_engine")
dhe = importlib.import_module(f"{PKG_NAME}.draft_heatmap_engine")
pp = importlib.import_module(f"{PKG_NAME}.printer_profiles")


def _clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        pkg.unregister()
    except Exception:
        pass
    pkg.register()


def _mesh_hash(obj) -> str:
    h = hashlib.sha256()
    for v in obj.data.vertices:
        h.update(f"{v.co.x:.5f},{v.co.y:.5f},{v.co.z:.5f};".encode())
    return h.hexdigest()[:16]


def _make_cube(name, size=40.0, loc=(0.0, 0.0, 0.0)):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=size)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    obj.location = Vector(loc)
    return obj


def _make_sphere(name="SphereObj", radius=20.0):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=radius)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return obj


def run_tests():
    print("=== Stage 13 Production Upgrade Tests (13A-13D) ===")
    _clear_scene()

    # T1: 13A Hybrid MANIFOLD -> EXACT boolean
    block = _make_cube("Block", size=50.0)
    cutter = _make_cube("Cutter", size=20.0)
    res_m = mbe.safe_boolean(block, cutter, 'DIFFERENCE', prefer_manifold=True)
    assert res_m.ok is True, res_m.reason
    assert res_m.solver_used == "MANIFOLD", f"Expected MANIFOLD on watertight Blender 5.3 meshes, got {res_m.solver_used}"
    assert res_m.faces_after > 6
    print(f"T1a PASS: Hybrid boolean used {res_m.solver_used} solver cleanly (faces={res_m.faces_after})")

    # Non-manifold cutter -> automatic EXACT fallback
    open_cut = _make_cube("OpenCut", size=15.0, loc=(10.0, 0.0, 0.0))
    bm = bmesh.new()
    bm.from_mesh(open_cut.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[0]], context='FACES_ONLY')
    bm.to_mesh(open_cut.data)
    bm.free()
    res_fb = mbe.safe_boolean(block, open_cut, 'DIFFERENCE', prefer_manifold=True)
    assert res_fb.ok is True and res_fb.solver_used == "EXACT", res_fb
    print(f"T1b PASS: Non-manifold operand automatically fell back to {res_fb.solver_used} solver")

    # T2: 13A Conical registration male/female pair
    male, female = mbe.create_conical_registration_pair(
        "01", Vector((0.0, 0.0, 0.0)), Vector((0.0, 0.0, 1.0)),
        base_radius_mm=3.0, tip_radius_mm=1.8, height_mm=4.0, clearance_mm=0.25,
    )
    assert male.name == "EM_Pin_01_Male" and female.name == "EM_Pin_01_Socket"
    assert female.dimensions.x > male.dimensions.x + 0.3
    print("T2 PASS: Conical registration male pin & +0.25mm female socket cutter created")

    # T3: 13B Draft & Undercut Heatmap + Silhouette detection (vertex hash preserved)
    _clear_scene()
    sph = _make_sphere("TestSphere", radius=25.0)
    h_before = _mesh_hash(sph)
    rep_h = dhe.analyze_draft_and_silhouette(sph, pull_axis="Z", min_draft_deg=2.0, paint=True)
    assert rep_h.painted is True
    assert dhe.HEATMAP_ATTR_NAME in sph.data.color_attributes
    assert rep_h.silhouette_edge_count > 0
    assert _mesh_hash(sph) == h_before, "Heatmap mutated vertex coordinates!"
    print(f"T3 PASS: {rep_h.summary_tr}")

    # T4: 13B Printer bed fit & SLA + Platinum Silicone cure inhibition guard
    fit_big = pp.check_printer_and_material((600.0, 200.0, 600.0), printer_id="ENDER_220", cast_preset_id="SILICONE_TIN")
    assert fit_big.fits_single_piece is False and fit_big.recommended_parts == 9, fit_big
    fit_cure = pp.check_printer_and_material((50.0, 50.0, 50.0), printer_id="SLA_RESIN", cast_preset_id="SILICONE_PLATINUM")
    assert fit_cure.cure_inhibition_risk is True
    assert pp.CURE_INHIBITION_WARNING in fit_cure.warnings
    print(f"T4 PASS: Bed fit (rec={fit_big.recommended_parts}p) & SLA+Platinum Cure Inhibition warning verified")

    # T5: 13C Wizard 2.0 Analyze + Generate + Patlat/Kapat toggle
    _clear_scene()
    c = _make_cube("WizardCube", size=40.0)
    bpy.context.view_layer.objects.active = c
    c.select_set(True)
    props = bpy.context.scene.easymold_props
    props.wizard_printer_profile = 'SLA_RESIN'
    props.wizard_cast_preset = 'SILICONE_PLATINUM'
    assert bpy.ops.object.easymold_wizard_analyze() == {'FINISHED'}
    assert "inhibisyonu" in bpy.context.scene.easymold_wizard_fit_summary
    assert bpy.ops.object.easymold_wizard_generate() == {'FINISHED'}

    p1 = bpy.data.objects["EM_AutoMold_Part_01"]
    closed_loc = p1.location.copy()
    assert bpy.ops.object.easymold_wizard_explode_toggle(explode=True) == {'FINISHED'}
    assert (p1.location - closed_loc).length > 10.0, "Explode did not move mold piece!"
    assert bpy.ops.object.easymold_wizard_explode_toggle(explode=False) == {'FINISHED'}
    assert (p1.location - closed_loc).length < 1e-4, "Assemble did not return piece to closed position!"
    print("T5 PASS: Wizard 2.0 Analyze (cure warning) + Generate + Explode/Assemble round-trip verified")

    # T6: 13D Fit Test Plate operator
    assert bpy.ops.object.easymold_create_fit_test_plate() == {'FINISHED'}
    assert "EM_FitTest_Plate" in bpy.data.objects and "EM_FitTest_Pin" in bpy.data.objects
    print("T6 PASS: Printable Fit Test Plate & Pin generated cleanly")

    print("ALL_STAGE13_TESTS_PASS")


if __name__ == "__main__":
    run_tests()
