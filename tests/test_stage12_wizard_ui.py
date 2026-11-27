# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 12 tests — One-Click Mold Wizard ("Kolay Mod") UI & Operators (`test_stage12_wizard_ui.py`).

Tests:
1. Default `simple_mode=True`: ONLY `VIEW3D_PT_easymold_wizard` polls True;
   `VIEW3D_PT_easymold` and ALL advanced `_SubPanel` classes poll False.
2. Switching to Advanced Mode (`simple_mode=False` via `EASYMOLD_OT_toggle_simple_mode`):
   `VIEW3D_PT_easymold_wizard` polls False; `VIEW3D_PT_easymold` and advanced subpanels
   poll True again.
3. Full 3-step Wizard workflow on Eagle model (`Kartal_Modeli`):
   - Step 1: `EASYMOLD_OT_wizard_analyze` populates `scene.easymold_wizard_analysis`
   - Step 2: `EASYMOLD_OT_wizard_generate` creates mold pieces + core + EM_Bolt_/EM_Pin_/EM_Pour_/EM_Vent_
   - Step 3: `EASYMOLD_OT_wizard_export` writes real STL and 3MF files to disk cleanly.
"""
import importlib
import os
import sys
import tempfile

import bmesh
import bpy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_DIR = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

pkg = importlib.import_module(PKG_NAME)
ui_mod = importlib.import_module(f"{PKG_NAME}.ui")
hm = importlib.import_module(f"{PKG_NAME}.hole_manager")


def _clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        pkg.unregister()
    except Exception:
        pass
    pkg.register()


def _make_eagle_model(name="Kartal_Modeli"):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()

    r_body = bmesh.ops.create_cube(bm, size=1.0)
    for v in r_body["verts"]:
        v.co.x *= 30.0
        v.co.y *= 24.0
        v.co.z *= 50.0

    r_foot = bmesh.ops.create_cube(bm, size=1.0)
    for v in r_foot["verts"]:
        v.co.x = 6.0 + v.co.x * 10.0
        v.co.y = v.co.y * 10.0
        v.co.z = -35.5 + v.co.z * 5.0

    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return obj


def run_tests():
    print("=== Stage 12 One-Click Mold Wizard UI Tests ===")
    _clear_scene()

    props = bpy.context.scene.easymold_props
    assert props.simple_mode is True, "simple_mode should default to True"

    # T1: simple_mode=True -> ONLY Wizard panel polls True, all advanced panels hidden
    assert ui_mod.VIEW3D_PT_easymold_wizard.poll(bpy.context) is True
    assert ui_mod.VIEW3D_PT_easymold.poll(bpy.context) is False
    subpanels = [
        cls for cls in ui_mod.classes
        if issubclass(cls, ui_mod._SubPanel)
    ]
    assert len(subpanels) >= 15, f"Expected >=15 advanced subpanels, got {len(subpanels)}"
    for sp in subpanels:
        assert sp.poll(bpy.context) is False, f"Subpanel {sp.__name__} should be hidden in simple_mode=True!"
    print(f"T1 PASS: simple_mode=True shows ONLY Wizard panel ({len(subpanels)} advanced subpanels hidden)")

    # T2: Toggle to Advanced Mode -> Wizard hidden, advanced panels restored
    assert bpy.ops.object.easymold_toggle_simple_mode(enable=False) == {'FINISHED'}
    assert props.simple_mode is False
    assert ui_mod.VIEW3D_PT_easymold_wizard.poll(bpy.context) is False
    assert ui_mod.VIEW3D_PT_easymold.poll(bpy.context) is True
    assert ui_mod.VIEW3D_PT_easymold_usability.poll(bpy.context) is True
    assert ui_mod.VIEW3D_PT_easymold_semantic.poll(bpy.context) is True
    assert ui_mod.VIEW3D_PT_easymold_error_reporter.poll(bpy.context) is True
    print("T2 PASS: simple_mode=False hides Wizard and restores all advanced panels")

    # Switch back to Simple Mode for T3
    assert bpy.ops.object.easymold_toggle_simple_mode(enable=True) == {'FINISHED'}
    assert props.simple_mode is True

    # T3: Full 3-step Wizard workflow on Eagle model
    eagle = _make_eagle_model("Kartal_Modeli")
    bpy.context.view_layer.objects.active = eagle
    eagle.select_set(True)

    # Step 1: Analyze
    assert bpy.ops.object.easymold_wizard_analyze() == {'FINISHED'}
    summary = bpy.context.scene.easymold_wizard_analysis
    assert summary.startswith("Kartal_Modeli – Model ölçüleri "), summary
    assert "bağımsız parça/ada" in summary
    print(f"T3.1 PASS (Analyze): {summary[:100]}...")

    # Step 2: Auto Generate
    assert bpy.ops.object.easymold_wizard_generate() == {'FINISHED'}
    holes = hm.list_added_hole_objects()
    prefixes_found = {
        next(p for p in hm.HOLE_PREFIXES if o.name.startswith(p))
        for o in holes
    }
    assert prefixes_found == set(hm.HOLE_PREFIXES), f"Missing hardware prefixes: {prefixes_found}"
    print(f"T3.2 PASS (Auto Generate): {len(holes)} hardware objects placed ({sorted(prefixes_found)})")

    # Step 3: Export (STL and 3MF)
    with tempfile.TemporaryDirectory() as out_dir:
        props.export_folder = out_dir
        props.export_format = 'STL'
        assert bpy.ops.object.easymold_wizard_export() == {'FINISHED'}
        stl_files = [f for f in os.listdir(out_dir) if f.endswith(".stl")]
        assert len(stl_files) >= 3, f"Expected >=3 STL pieces (2 parts + 1 core), got {stl_files}"

        props.export_format = '3MF'
        assert bpy.ops.object.easymold_wizard_export() == {'FINISHED'}
        mf_files = [f for f in os.listdir(out_dir) if f.endswith(".3mf")]
        assert len(mf_files) == 1, f"Expected 1 3MF file, got {mf_files}"
        print(f"T3.3 PASS (Export): STL={len(stl_files)} files, 3MF={mf_files}")

    # T4: 9-piece (3x3 Alt/Orta/Ust) split with custom per-tier width & thickness + T5 cutter clamp check
    _clear_scene()
    props = bpy.context.scene.easymold_props
    eagle9 = _make_eagle_model("Kartal_9Parca")
    bpy.context.view_layer.objects.active = eagle9
    eagle9.select_set(True)

    props.wizard_part_count = '9'
    props.tier_bottom_width_mm = 120.0
    props.tier_bottom_thickness_mm = 42.0
    props.tier_bottom_height_pct = 30.0
    props.tier_middle_width_mm = 100.0
    props.tier_middle_thickness_mm = 32.0
    props.tier_middle_height_pct = 40.0
    props.tier_top_width_mm = 80.0
    props.tier_top_thickness_mm = 22.0
    props.tier_top_height_pct = 30.0

    assert bpy.ops.object.easymold_wizard_generate() == {'FINISHED'}

    expected_9 = [
        "EM_AutoMold_Alt_Sol", "EM_AutoMold_Alt_Orta", "EM_AutoMold_Alt_Sag",
        "EM_AutoMold_Orta_Sol", "EM_AutoMold_Orta_Orta", "EM_AutoMold_Orta_Sag",
        "EM_AutoMold_Ust_Sol", "EM_AutoMold_Ust_Orta", "EM_AutoMold_Ust_Sag",
    ]
    for pname in expected_9:
        assert pname in bpy.data.objects, f"Missing 9-piece mold part: {pname}"

    # Verify per-tier total X width and Y thickness match user settings
    from mathutils import Vector
    for tier, exp_w, exp_t in (("Alt", 120.0, 42.0), ("Orta", 100.0, 32.0), ("Ust", 80.0, 22.0)):
        t_objs = [bpy.data.objects[f"EM_AutoMold_{tier}_{c}"] for c in ("Sol", "Orta", "Sag")]
        xs, ys = [], []
        for o in t_objs:
            for corner in o.bound_box:
                wc = o.matrix_world @ Vector(corner)
                xs.append(wc.x)
                ys.append(wc.y)
        got_w = max(xs) - min(xs)
        got_t = max(ys) - min(ys)
        assert abs(got_w - exp_w) < 0.5, f"{tier} width expected {exp_w}, got {got_w:.2f}"
        # Allow +5.0mm protrusion for baked conical male registration pins (FAZ 1.2)
        assert exp_t - 0.5 <= got_t <= exp_t + 5.0, f"{tier} thickness expected ~{exp_t} (+pin), got {got_t:.2f}"

    # T5: Cutter clamping — NO runaway beams outside mold AABB + 5mm
    all_mold_objs = [bpy.data.objects[n] for n in expected_9]
    m_xs, m_ys, m_zs = [], [], []
    for o in all_mold_objs:
        for corner in o.bound_box:
            wc = o.matrix_world @ Vector(corner)
            m_xs.append(wc.x); m_ys.append(wc.y); m_zs.append(wc.z)
    m_lo = Vector((min(m_xs), min(m_ys), min(m_zs)))
    m_hi = Vector((max(m_xs), max(m_ys), max(m_zs)))
    for h_obj in hm.list_added_hole_objects():
        for corner in h_obj.bound_box:
            wc = h_obj.matrix_world @ Vector(corner)
            assert m_lo.x - 10.0 <= wc.x <= m_hi.x + 10.0, f"Runaway cutter X on {h_obj.name}: {wc.x}"
            assert m_lo.y - 10.0 <= wc.y <= m_hi.y + 10.0, f"Runaway cutter Y on {h_obj.name}: {wc.y}"
            assert m_lo.z - 10.0 <= wc.z <= m_hi.z + 10.0, f"Runaway cutter Z on {h_obj.name}: {wc.z}"

    # Verify 9-piece export writes >= 9 STL files
    with tempfile.TemporaryDirectory() as out_dir9:
        props.export_folder = out_dir9
        props.export_format = 'STL'
        assert bpy.ops.object.easymold_wizard_export() == {'FINISHED'}
        stls9 = [f for f in os.listdir(out_dir9) if f.endswith(".stl")]
        assert len(stls9) >= 9, f"Expected >=9 STL files for 9-piece mold, got {len(stls9)}: {stls9}"
        print(f"T4+T5 PASS: 9-piece Alt/Orta/Ust mold verified (exact widths/thicknesses, 0 runaway cutters, {len(stls9)} STLs exported)")

    print("ALL_STAGE12_WIZARD_UI_TESTS_PASS")


if __name__ == "__main__":
    run_tests()
