# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 11D tests — Error Reporter, Clipboard/TXT Export & Safe Auto-Fix (`error_reporter.py`).

Tests:
1. Structured error report format (Rule 3): header, date, error code, detection,
   suggestions, Blender/EasyMold version.
2. Clipboard copy & TXT download: mock clipboard works; TXT file written cleanly
   with `easymold_error_YYYYMMDD_HHMMSS.txt` naming.
3. Headless fallback (Rule 2): when `context.window` is None (headless), clipboard
   returns `WARNING: CLIPBOARD_UNAVAILABLE_HEADLESS` without crashing; missing
   `~/Downloads` transparently falls back to `tempfile.gettempdir()`.
4. Auto-Fix safety (Rule 1): creates `pre_auto_fix` backup via `backup_manager`,
   repairs a non-manifold open-top cube into a manifold solid (`is_manifold=True`),
   reports `pre_auto_fix.zip` and undo/backup restore warning.
5. Auto-Fix atomic rollback on injected fault: restores original mesh hash 100%.
"""
import hashlib
import importlib
import os
import sys
import tempfile
from types import SimpleNamespace

import bmesh
import bpy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_DIR = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

pkg = importlib.import_module(PKG_NAME)
er = importlib.import_module(f"{PKG_NAME}.error_reporter")
bmgr = importlib.import_module(f"{PKG_NAME}.backup_manager")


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
    h.update(f"|f={len(obj.data.polygons)}".encode())
    return h.hexdigest()[:16]


def _make_open_cube(name="BrokenCube"):
    """Create a cube missing its top face -> 4 non-manifold boundary edges."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=30.0)
    bm.faces.ensure_lookup_table()
    top_face = max(bm.faces, key=lambda f: f.calc_center_median().z)
    bmesh.ops.delete(bm, geom=[top_face], context='FACES_ONLY')
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return obj


def run_tests():
    print("=== Stage 11D Error Reporter & Auto-Fix Tests ===")
    _clear_scene()

    # T1: Structured report format (Rule 3)
    broken = _make_open_cube("BrokenCube")
    diag = er.diagnose_object_errors(broken)
    assert diag.error_code == "NON_MANIFOLD_EDGES", diag.error_code
    assert diag.non_manifold_edges == 4, diag.non_manifold_edges
    txt = diag.formatted_report
    assert "=== EASYMOLD HATA RAPORU ===" in txt
    assert "Hata Kodu: NON_MANIFOLD_EDGES" in txt
    assert "[Önerilen Düzeltme]:" in txt
    assert "[Sistem Detayları]:" in txt
    assert "EasyMold: 2.0.0" in txt
    print("T1 PASS: Structured Turkish error report format verified")

    # T2: Mock clipboard + TXT download to explicit folder
    mock_wm = SimpleNamespace(clipboard="")
    mock_ctx = SimpleNamespace(window=object(), window_manager=mock_wm)
    clip_ok = er.copy_error_to_clipboard(txt, context=mock_ctx)
    assert clip_ok["ok"] is True and clip_ok["status"] == er.PASS
    assert mock_wm.clipboard == txt

    with tempfile.TemporaryDirectory() as tmpd:
        dl_ok = er.download_error_txt(txt, downloads_dir=tmpd)
        assert dl_ok["ok"] is True and dl_ok["used_fallback"] is False
        assert os.path.isfile(dl_ok["file_path"])
        assert os.path.basename(dl_ok["file_path"]).startswith("easymold_error_")
        assert dl_ok["file_path"].endswith(".txt")
        with open(dl_ok["file_path"], "r", encoding="utf-8") as fh:
            assert fh.read() == txt
    print("T2 PASS: Mock clipboard copy and TXT download verified")

    # T3: Headless fallback (Rule 2): window=None + missing ~/Downloads -> temp dir
    headless_ctx = SimpleNamespace(window=None, window_manager=SimpleNamespace())
    clip_hl = er.copy_error_to_clipboard(txt, context=headless_ctx)
    assert clip_hl["ok"] is False
    assert clip_hl["status"] == er.WARNING
    assert clip_hl["warning"] == er.CLIPBOARD_HEADLESS_WARNING

    missing_dir = os.path.join(tempfile.gettempdir(), "easymold_nonexistent_downloads_xyz_999")
    dl_fb = er.download_error_txt(txt, downloads_dir=missing_dir)
    assert dl_fb["ok"] is True and dl_fb["used_fallback"] is True
    assert os.path.isfile(dl_fb["file_path"])
    assert os.path.dirname(dl_fb["file_path"]) == tempfile.gettempdir()
    try:
        os.remove(dl_fb["file_path"])
    except Exception:
        pass
    print(f"T3 PASS: Headless clipboard ({clip_hl['warning']}) & temp dir fallback verified")

    # T4: Auto-Fix safety (Rule 1) — mandatory pre_auto_fix backup + manifold repair
    with tempfile.TemporaryDirectory() as bdir:
        rep_fix = er.auto_fix_object_errors(broken, context=bpy.context, backup_dir=bdir)
        assert rep_fix.status == er.PASS, rep_fix.summary_tr
        assert rep_fix.is_manifold_after is True, f"Expected manifold after fix, got {rep_fix}"
        assert rep_fix.non_manifold_before == 4 and rep_fix.non_manifold_after == 0
        assert rep_fix.geometry_changed is True
        assert "pre_auto_fix.zip" in rep_fix.summary_tr
        assert "Ctrl+Z" in rep_fix.summary_tr
        assert os.path.isfile(rep_fix.backup_path), f"Backup file missing: {rep_fix.backup_path}"
        bkps = bmgr.list_backups(bdir)
        assert any(b.label == "pre_auto_fix" for b in bkps), f"pre_auto_fix backup not found in {bkps}"
        print(f"T4 PASS: {rep_fix.summary_tr}")

    # T5: Auto-Fix atomic rollback on injected fault
    broken2 = _make_open_cube("BrokenRollback")
    h_orig = _mesh_hash(broken2)
    with tempfile.TemporaryDirectory() as bdir2:
        rep_fail = er.auto_fix_object_errors(broken2, context=bpy.context, backup_dir=bdir2, inject_fault="during_fix")
        assert rep_fail.status == er.FAIL
        assert "AUTO_FIX_ROLLED_BACK" in rep_fail.warnings
        assert _mesh_hash(broken2) == h_orig, "Original mesh hash was NOT restored on auto-fix fault!"
        print("T5 PASS: Auto-Fix injected fault rolled back cleanly (original mesh hash restored)")

    print("ALL_STAGE11D_ERROR_REPORTER_TESTS_PASS")


if __name__ == "__main__":
    run_tests()
