"""Stage 9E Real Blender 5.3 End-to-End Integration Tests.

Covers all 9 mandatory scenarios:
1. End-to-end: mold -> EASYMOLD_OT_generate_report -> HTML written with Stage 2-8 statuses
2. Automatic snapshot saved (history_index.json updated with source='report')
3. PDF WARNING/SKIP still returns {'FINISHED'} without crashing
4. UI panel TR & EN strings exist in i18n.TR
5. 0 / 1 / 2+ parts -> UI panel activation rule
6. Standalone call without operator context -> no exception
7. 3x report determinism -> identical SHA-256 (excluding timestamp & images)
8. 3x manifest determinism -> identical SHA-256 (excluding timestamp)
9. Zero re-analysis spy test -> mechanical_safety_engine.run_mechanical_safety_suite call_count == 0
+ Saves stage9_integration.blend.
"""
import hashlib
import importlib
import json
import os
import shutil
import sys
import tempfile
from unittest import mock

import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

easymold = importlib.import_module(PKG_NAME)
eg = importlib.import_module(f"{PKG_NAME}.export_gate")
i18n = importlib.import_module(f"{PKG_NAME}.i18n")
mb = importlib.import_module(f"{PKG_NAME}.manufacturing_bundle")
mse = importlib.import_module(f"{PKG_NAME}.mechanical_safety_engine")
rdc = importlib.import_module(f"{PKG_NAME}.report_data_collector")
rhr = importlib.import_module(f"{PKG_NAME}.report_html_renderer")
ui = importlib.import_module(f"{PKG_NAME}.ui")
utils = importlib.import_module(f"{PKG_NAME}.utils")

OUT_DIR = os.path.join(REPO_ROOT, "tests", "out", "stage9")
os.makedirs(OUT_DIR, exist_ok=True)


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        easymold.register()
    except Exception:
        pass

    scene = bpy.context.scene
    p_a = bpy.data.objects.new("Rep_Bottom", utils.box_mesh("RB", Vector((0, 0, 0)), Vector((40, 40, 15))))
    p_b = bpy.data.objects.new("Rep_Top", utils.box_mesh("RT", Vector((0, 0, 15)), Vector((40, 40, 30))))
    scene.collection.objects.link(p_a)
    scene.collection.objects.link(p_b)
    bpy.context.view_layer.update()

    # Pre-populate Stage 8 gate JSON on scene (so report reads cached data without re-running)
    gate = eg.run_export_gate(context=bpy.context, parts=[p_a, p_b], settings=scene.easymold_print_settings)

    tmp_out = tempfile.mkdtemp(prefix="easymold_rep_int_")
    try:
        rset = scene.easymold_report_settings
        rset.output_dir = tmp_out
        rset.language = "TR"
        rset.pdf_backend = "auto"

        # Test 1, 2, 3, 9: Run operator with spy on mechanical_safety_engine.run_mechanical_safety_suite
        with mock.patch.object(mse, "run_mechanical_safety_suite", wraps=mse.run_mechanical_safety_suite) as spy_s7:
            res = bpy.ops.object.easymold_generate_report()
            s7_calls = spy_s7.call_count

        html_path = rset.last_html_path
        html_txt = open(html_path, encoding="utf-8").read() if (html_path and os.path.isfile(html_path)) else ""
        check(
            "T1_e2e_report_html_generated",
            res == {"FINISHED"} and os.path.isfile(html_path) and "STAGE8A_MESH_INTEGRITY" in html_txt and "STAGE7_MECHANICAL_SAFETY" in html_txt,
            "FINISHED + HTML with Stage 2-8 statuses",
            f"res={res}, exists={os.path.isfile(html_path) if html_path else False}",
        )

        hist_idx_path = os.path.join(tmp_out, "easymold_history", "history_index.json")
        hist_idx = json.load(open(hist_idx_path, encoding="utf-8")) if os.path.isfile(hist_idx_path) else []
        check(
            "T2_auto_snapshot_saved",
            len(hist_idx) >= 1 and hist_idx[-1].get("source") == "report",
            "history_index has >=1 report snapshot",
            f"count={len(hist_idx)}, source={hist_idx[-1].get('source') if hist_idx else None}",
        )

        check(
            "T3_pdf_warning_or_skip_returns_FINISHED",
            res == {"FINISHED"} and ("WARNING" in rset.last_pdf_status or "SKIP" in rset.last_pdf_status or "PASS" in rset.last_pdf_status),
            "FINISHED with honest PDF status",
            f"pdf_status={rset.last_pdf_status}",
        )

        check(
            "T9_zero_reanalysis_spy",
            s7_calls == 0,
            "run_mechanical_safety_suite call_count == 0",
            f"call_count={s7_calls}",
        )

        # Test 4: UI TR & EN keys present in i18n
        tr_keys = ("Engineering Report & History", "Generate Engineering Report", "Save Snapshot", "Compare Revisions")
        missing_tr = [k for k in tr_keys if k not in i18n.TR]
        check("T4_i18n_tr_en_strings", len(missing_tr) == 0, "0 missing TR keys", f"missing={missing_tr}")

        # Test 5: UI panel 0/1/2+ parts activation
        pcls = ui.VIEW3D_PT_easymold_engineering_report
        check(
            "T5_ui_panel_activation_0_1_2parts",
            (not pcls.is_panel_active_for_parts([]))
            and (not pcls.is_panel_active_for_parts([p_a]))
            and pcls.is_panel_active_for_parts([p_a, p_b]),
            "0p=False, 1p=False, 2p=True",
            "ok",
        )

        # Test 6: Standalone call without operator context
        d_alone = rdc.collect_report_data(scene)
        alone_html = os.path.join(tmp_out, "standalone.html")
        rhr.render_html(d_alone, alone_html, embed_images=False, lang="en")
        check("T6_standalone_no_operator_context", os.path.isfile(alone_html), "standalone HTML written", alone_html)

        # Test 7: 3x Report determinism (different timestamps & different images -> SAME content SHA-256!)
        rep_hashes = []
        for idx, (ts, imgs) in enumerate((
            ("2026-01-01T00:00:00Z", [{"path": "a.png", "caption": "A"}]),
            ("2026-05-05T05:05:05Z", [{"path": "b.png", "caption": "B"}]),
            ("2026-09-09T09:09:09Z", []),
        )):
            dx = rdc.collect_report_data(scene, include_images=True, image_paths=imgs, timestamp=ts)
            rep_hashes.append(rdc.compute_report_data_sha256(dx))
        check(
            "T7_report_3x_determinism_excl_images",
            rep_hashes[0] == rep_hashes[1] == rep_hashes[2],
            "identical SHA-256 across 3 runs (images & timestamp excluded)",
            f"{rep_hashes[0][:12]} == {rep_hashes[1][:12]} == {rep_hashes[2][:12]}",
        )

        # Test 8: 3x Manifest determinism (Stage 8 consistency completion)
        man_hashes = []
        for ts in ("2026-01-01T00:00:00Z", "2026-06-06T06:06:06Z", "2026-12-12T12:12:12Z"):
            m = mb.generate_manifest([p_a, p_b], scene.easymold_print_settings, gate, timestamp=ts)
            m.pop("timestamp", None)
            man_hashes.append(hashlib.sha256(json.dumps(m, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest())
        check(
            "T8_manifest_3x_determinism",
            man_hashes[0] == man_hashes[1] == man_hashes[2],
            "identical manifest SHA-256 across 3 runs",
            f"{man_hashes[0][:12]} == {man_hashes[1][:12]} == {man_hashes[2][:12]}",
        )
    finally:
        shutil.rmtree(tmp_out, ignore_errors=True)

    blend_path = os.path.join(OUT_DIR, "stage9_integration.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    check("T9_blend_saved", os.path.exists(blend_path), "blend exists", blend_path)

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
