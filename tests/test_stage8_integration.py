"""Stage 8D Real Blender 5.3 End-to-End Integration Tests.

Covers all 5 mandatory scenarios:
1. End-to-end: mold -> gate -> manifest -> valid JSON parse
2. UI panel activation: 0 parts -> inactive, 1 part -> inactive, 2+ parts -> active
3. run_export_gate without operator context -> no exception
4. EASYMOLD_OT_export_with_gate on FAIL with force_export=False -> writes ZERO files!
5. EASYMOLD_OT_export_with_gate on FAIL with force_export=True -> writes STL + manifest with override=True!
+ .blend save.
"""
import importlib
import json
import os
import shutil
import sys
import tempfile

import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

easymold = importlib.import_module(PKG_NAME)
eg = importlib.import_module(f"{PKG_NAME}.export_gate")
export_mod = importlib.import_module(f"{PKG_NAME}.export")
mb = importlib.import_module(f"{PKG_NAME}.manufacturing_bundle")
ui = importlib.import_module(f"{PKG_NAME}.ui")
utils = importlib.import_module(f"{PKG_NAME}.utils")

OUT_DIR = os.path.join(REPO_ROOT, "tests", "out", "stage8")
os.makedirs(OUT_DIR, exist_ok=True)


def _setup_mold_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        easymold.register()
    except Exception:
        pass

    src = bpy.data.objects.new("TestMaster", utils.box_mesh("TM", Vector((10, 10, 5)), Vector((30, 30, 25))))
    bpy.context.scene.collection.objects.link(src)
    bpy.context.view_layer.objects.active = src

    coll = bpy.data.collections.new("EasyMold_TestMaster")
    bpy.context.scene.collection.children.link(coll)
    coll[utils.SOURCE] = src
    coll[utils.ROLE] = "RESULT"

    p_a = bpy.data.objects.new("TestMaster_Bottom", utils.box_mesh("TMB", Vector((0, 0, 0)), Vector((40, 40, 15))))
    p_b = bpy.data.objects.new("TestMaster_Top", utils.box_mesh("TMT", Vector((0, 0, 15)), Vector((40, 40, 30))))
    export_mod.set_down(p_a, [(0, 0, -1)])
    export_mod.set_down(p_b, [(0, 0, 1)])
    coll.objects.link(p_a)
    coll.objects.link(p_b)
    bpy.context.view_layer.update()
    return src, p_a, p_b


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    src, p_a, p_b = _setup_mold_scene()
    props = bpy.context.scene.easymold_props
    props.mold_material = "ABS"
    props.cast_material = "EPOXY"
    props.export_format = "STL"

    # Test 1: End-to-end mold -> gate -> manifest -> valid JSON parse
    gate1 = eg.run_export_gate(context=bpy.context, parts=[p_a, p_b], settings=bpy.context.scene.easymold_print_settings)
    m1 = mb.generate_manifest([p_a, p_b], bpy.context.scene.easymold_print_settings, gate1)
    parsed = json.loads(json.dumps(m1, ensure_ascii=False))
    check(
        "T1_e2e_gate_and_manifest_json",
        isinstance(parsed, dict) and "stage_results" in parsed and "disclaimer" in parsed,
        "valid manifest JSON with stage_results & disclaimer",
        f"gate={gate1.overall_status}, keys={len(parsed)}",
    )

    # Test 2: UI panel activation (0 / 1 / 2+ parts)
    pcls = ui.VIEW3D_PT_easymold_production_validation
    check(
        "T2_ui_panel_activation_0_1_2parts",
        (not pcls.is_panel_active_for_parts([]))
        and (not pcls.is_panel_active_for_parts([p_a]))
        and pcls.is_panel_active_for_parts([p_a, p_b]),
        "0p=False, 1p=False, 2p=True",
        f"0p={pcls.is_panel_active_for_parts([])}, 1p={pcls.is_panel_active_for_parts([p_a])}, 2p={pcls.is_panel_active_for_parts([p_a, p_b])}",
    )

    # Test 3: run_export_gate without operator context -> no exception
    g_standalone = eg.run_export_gate(context=None, parts=[p_a, p_b])
    check(
        "T3_gate_without_operator_context",
        g_standalone is not None and g_standalone.overall_status in ("PASS", "WARNING", "FAIL"),
        "runs cleanly with context=None",
        f"status={g_standalone.overall_status}",
    )

    # Force a deterministic FAIL via thermal mismatch (PLA + WAX)
    props.mold_material = "PLA"
    props.cast_material = "WAX"

    tmp_blocked = tempfile.mkdtemp(prefix="easymold_gate_blocked_")
    tmp_forced = tempfile.mkdtemp(prefix="easymold_gate_forced_")
    try:
        # Test 4: EASYMOLD_OT_export_with_gate on FAIL with force_export=False -> writes ZERO files!
        props.export_folder = tmp_blocked
        res4 = bpy.ops.object.easymold_export_with_gate(force_export=False)
        files_blocked = os.listdir(tmp_blocked)
        check(
            "T4_gate_blocks_export_on_FAIL",
            res4 == {"FINISHED"} and len(files_blocked) == 0,
            "0 files written when FAIL & force_export=False",
            f"res={res4}, files={files_blocked}",
        )

        # Test 5: EASYMOLD_OT_export_with_gate on FAIL with force_export=True -> writes STL + manifest with override=True!
        props.export_folder = tmp_forced
        res5 = bpy.ops.object.easymold_export_with_gate(force_export=True, override_reason="Test override")
        files_forced = sorted(os.listdir(tmp_forced))
        manifest_file = os.path.join(tmp_forced, "mold_manifest.json")
        m_forced = json.load(open(manifest_file, encoding="utf-8")) if os.path.exists(manifest_file) else {}
        stl_files = [f for f in files_forced if f.endswith(".stl")]
        check(
            "T5_gate_allows_force_export_with_override",
            res5 == {"FINISHED"}
            and len(stl_files) == 2
            and os.path.exists(manifest_file)
            and m_forced.get("override") is True
            and m_forced.get("override_reason") == "Test override",
            "2 STL + manifest with override=True",
            f"stls={len(stl_files)}, override={m_forced.get('override')}, reason={m_forced.get('override_reason')}",
        )
    finally:
        shutil.rmtree(tmp_blocked, ignore_errors=True)
        shutil.rmtree(tmp_forced, ignore_errors=True)

    blend_path = os.path.join(OUT_DIR, "stage8_integration.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    check("T5_blend_saved", os.path.exists(blend_path), "blend exists", blend_path)

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
