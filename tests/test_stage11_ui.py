# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 11D UI tests — Semantic Analysis, Hole Cleanup & Error Reporter Panels (`test_stage11_ui.py`).

Tests:
1. All Stage 11 panels & operators are cleanly registered in Blender 5.3.
2. Error Reporter panel active/inactive gating (`is_action_active` False when no active mesh,
   True when a mesh is active).
3. End-to-end operator calls: semantic analyze, copy error report (headless-safe),
   download error TXT, auto-fix error (with pre_auto_fix backup), and delete added holes guard.
"""
import importlib
import os
import sys
from types import SimpleNamespace

import bmesh
import bpy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_DIR = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

pkg = importlib.import_module(PKG_NAME)
ui_mod = importlib.import_module(f"{PKG_NAME}.ui")


def _clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        pkg.unregister()
    except Exception:
        pass
    pkg.register()


def _make_cube(name="UI_Cube"):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=25.0)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return obj


def run_tests():
    print("=== Stage 11D UI & Operators Tests ===")
    _clear_scene()

    # T1: Panel & operator registration
    for panel_name in ("VIEW3D_PT_easymold_semantic", "VIEW3D_PT_easymold_error_reporter"):
        assert hasattr(bpy.types, panel_name), f"Missing UI panel: {panel_name}"
    for op_name in (
        "easymold_semantic_analyze",
        "easymold_auto_generate_mold",
        "easymold_delete_added_holes",
        "easymold_copy_error_report",
        "easymold_download_error_txt",
        "easymold_auto_fix_error",
    ):
        assert hasattr(bpy.ops.object, op_name), f"Missing operator: object.{op_name}"
    print("T1 PASS: All Stage 11 panels & operators registered cleanly")

    # T2: Active / inactive gating on VIEW3D_PT_easymold_error_reporter
    cls_err = ui_mod.VIEW3D_PT_easymold_error_reporter
    assert cls_err.is_action_active(SimpleNamespace(active_object=None)) is False
    cube = _make_cube("UI_Cube")
    bpy.context.view_layer.objects.active = cube
    cube.select_set(True)
    assert cls_err.is_action_active(bpy.context) is True
    print("T2 PASS: Error reporter panel active/inactive gating verified (0 vs 1 mesh)")

    # T3: End-to-end operator execution in headless Blender
    assert bpy.ops.object.easymold_semantic_analyze() == {'FINISHED'}
    vset = bpy.context.scene.easymold_variant_settings
    assert "UI_Cube – Model ölçüleri" in vset.semantic_analysis_summary

    # Copy error report (headless-safe, no crash)
    assert bpy.ops.object.easymold_copy_error_report() == {'FINISHED'}
    assert "=== EASYMOLD HATA RAPORU ===" in vset.last_error_report_text

    # Download TXT
    assert bpy.ops.object.easymold_download_error_txt() == {'FINISHED'}
    assert "easymold_error_" in vset.last_error_report_status
    # Clean up test TXT file if created
    if ": " in vset.last_error_report_status:
        cand_path = vset.last_error_report_status.split(": ", 1)[1].strip()
        if os.path.isfile(cand_path):
            try:
                os.remove(cand_path)
            except Exception:
                pass

    # Auto-fix on valid cube
    assert bpy.ops.object.easymold_auto_fix_error() == {'FINISHED'}
    assert "pre_auto_fix.zip" in vset.last_error_report_status

    # Delete added holes with confirm=False -> CANCELLED
    vset.confirm_delete_holes = False
    assert bpy.ops.object.easymold_delete_added_holes() == {'CANCELLED'}
    print("T3 PASS: All Stage 11 UI operators executed cleanly in headless Blender 5.3")

    print("ALL_STAGE11D_UI_TESTS_PASS")


if __name__ == "__main__":
    run_tests()
