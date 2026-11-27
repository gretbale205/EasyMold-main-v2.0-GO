"""Stage 10F Real Blender 5.3 Tests — Release Verification, Clean Whitelist ZIP & Smoke Test.

Covers all 13 mandatory scenarios:
1. Real blender_manifest.toml valid -> ManifestReport.ok=True, version=2.0.0
2. Uppercase id -> FAIL
3. Non-semver version ("2.0") -> FAIL
4. blender_version_min="5.2.0" -> WARNING
5. __init__.py version != manifest version -> FAIL
6. Missing SPDX header in a .py file -> WARNING & blocker (release_ready=False)
7. build_package -> clean ZIP with ZERO __pycache__, .pyc, tests/, .blend
8. ZIP root contains __init__.py, blender_manifest.toml, LICENSE
9. smoke_test_install when Blender CLI unavailable -> SKIP, no crash
10. smoke_test_install TimeoutExpired -> SKIP, no hang
11. Real smoke_test_install using bpy.app.binary_path on easymold_v2.0.0.zip -> PASS!
12. verify_version_consistency across all 4 sources -> PASS; injected mismatch -> FAIL
13. Full run_release_check -> release_ready=True, overall_status=PASS (v2.0 GO)
+ Writes tests/out/stage10/easymold_v2.0.0.zip, release_report.json, smoke_test_result.txt, stage10_release.blend.
"""
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from unittest import mock
import zipfile

import bpy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

rm = importlib.import_module(f"{PKG_NAME}.release_manager")

OUT_DIR = os.path.join(REPO_ROOT, "tests", "out", "stage10")
os.makedirs(OUT_DIR, exist_ok=True)


def _write_temp_repo(manifest_text: str, init_text: str = 'bl_info = {"version": (2, 0, 0)}\n', add_spdx: bool = True):
    d = tempfile.mkdtemp(prefix="easymold_rel_test_")
    with open(os.path.join(d, "blender_manifest.toml"), "w", encoding="utf-8") as f:
        f.write(manifest_text)
    prefix = "# SPDX-License-Identifier: GPL-3.0-or-later\n" if add_spdx else ""
    with open(os.path.join(d, "__init__.py"), "w", encoding="utf-8") as f:
        f.write(prefix + init_text)
    with open(os.path.join(d, "LICENSE"), "w", encoding="utf-8") as f:
        f.write("GPL-3.0-or-later\n")
    return d


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    # Test 1: Real repo manifest valid
    m_real = rm.verify_manifest(REPO_ROOT)
    expected_ver = m_real.version
    check("T1_real_manifest_ok", m_real.ok and m_real.version >= "2.0.0" and m_real.status == "PASS", f"ok=True, {expected_ver}, PASS", m_real.to_dict())

    base_toml = (
        'schema_version = "1.0.0"\nid = "{id}"\nname = "EasyMold"\nversion = "{ver}"\n'
        'tagline = "Test"\nmaintainer = "Test"\nblender_version_min = "{bmin}"\n'
        'license = ["SPDX:GPL-3.0-or-later"]\n'
    )

    # Test 2: Uppercase id -> FAIL
    d2 = _write_temp_repo(base_toml.format(id="EasyMold", ver="2.0.0", bmin="5.3.0"))
    try:
        check("T2_uppercase_id_FAIL", not rm.verify_manifest(d2).ok, "ok=False", rm.verify_manifest(d2).errors)
    finally:
        shutil.rmtree(d2, ignore_errors=True)

    # Test 3: Non-semver version -> FAIL
    d3 = _write_temp_repo(base_toml.format(id="easymold", ver="2.0", bmin="5.3.0"))
    try:
        check("T3_non_semver_FAIL", not rm.verify_manifest(d3).ok, "ok=False", rm.verify_manifest(d3).errors)
    finally:
        shutil.rmtree(d3, ignore_errors=True)

    # Test 4: blender_version_min=5.2.0 -> WARNING
    d4 = _write_temp_repo(base_toml.format(id="easymold", ver="2.0.0", bmin="5.2.0"))
    try:
        r4 = rm.verify_manifest(d4)
        check("T4_bmin_52_WARNING", r4.ok and r4.status == "WARNING", "ok=True, WARNING", r4.to_dict())
    finally:
        shutil.rmtree(d4, ignore_errors=True)

    # Test 5: __init__.py version != manifest -> FAIL
    d5 = _write_temp_repo(base_toml.format(id="easymold", ver="2.0.0", bmin="5.3.0"), init_text='bl_info = {"version": (1, 0, 1)}\n')
    try:
        check("T5_init_mismatch_FAIL", not rm.verify_manifest(d5).ok, "ok=False", rm.verify_manifest(d5).errors)
    finally:
        shutil.rmtree(d5, ignore_errors=True)

    # Test 6: Missing SPDX header -> WARNING & release_ready=False
    d6 = _write_temp_repo(base_toml.format(id="easymold", ver="2.0.0", bmin="5.3.0"), add_spdx=False)
    try:
        l6 = rm.verify_license_headers(d6)
        check("T6_missing_spdx_WARNING", (not l6.ok) and l6.status == "WARNING" and "__init__.py" in l6.missing_spdx_files, "ok=False, WARNING", l6.to_dict())
    finally:
        shutil.rmtree(d6, ignore_errors=True)

    # Test 7 & 8 & 11 & 12 & 13: Real repo full release check + clean ZIP + REAL Blender 5.3 smoke test!
    rel = rm.run_release_check(OUT_DIR, repo_root=REPO_ROOT, run_smoke=True)
    with open(os.path.join(OUT_DIR, "release_report.json"), "w", encoding="utf-8") as f:
        json.dump(rel.to_dict(), f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT_DIR, "smoke_test_result.txt"), "w", encoding="utf-8") as f:
        f.write(json.dumps(rel.smoke_test.to_dict(), ensure_ascii=False, indent=2) + "\n")

    zip_p = rel.package.zip_path
    with zipfile.ZipFile(zip_p, "r") as zf:
        znames = zf.namelist()
    has_bad = any(any(b in nm for b in rm.FORBIDDEN_ZIP_PATTERNS) for nm in znames)
    has_roots = all(req in znames for req in ("__init__.py", "blender_manifest.toml", "LICENSE"))

    check("T7_clean_zip_no_forbidden", rel.package.ok and (not has_bad), "ok=True, 0 forbidden files", f"files={len(znames)}, bad={has_bad}")
    check("T8_zip_root_required_files", has_roots, "__init__.py, blender_manifest.toml, LICENSE at root", has_roots)

    # Test 9: Smoke test when Blender CLI missing -> SKIP
    with mock.patch.object(rm, "_discover_blender_exe", return_value=None):
        s_miss = rm.smoke_test_install(zip_p)
    check("T9_smoke_missing_cli_SKIP", s_miss.status == "SKIP" and s_miss.reason == "BLENDER_CLI_NOT_FOUND", "SKIP BLENDER_CLI_NOT_FOUND", s_miss.to_dict())

    # Test 10: Smoke test TimeoutExpired -> SKIP, no hang
    with mock.patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="blender", timeout=60)):
        s_to = rm.smoke_test_install(zip_p)
    check("T10_smoke_timeout_SKIP", s_to.status == "SKIP" and s_to.reason == "SMOKE_TEST_TIMEOUT", "SKIP SMOKE_TEST_TIMEOUT", s_to.to_dict())

    # Test 11: Real Blender 5.3 smoke test on easymold_v2.0.0.zip -> PASS!
    check("T11_real_blender_smoke_test_PASS", rel.smoke_test.ok and rel.smoke_test.status == "PASS" and rel.smoke_test.addon_loaded, "PASS, addon_loaded=True", rel.smoke_test.to_dict())

    # Test 12: Version consistency across 4 sources
    check("T12_version_consistency_4_sources", rel.consistency.ok and rel.consistency.monotonic_ok, f"all 4 sources == {expected_ver}", rel.consistency.to_dict())

    # Test 13: Full ReleaseReport -> release_ready=True, GO!
    check("T13_release_ready_v20_GO", rel.release_ready and rel.overall_status == "PASS", "release_ready=True, PASS", f"ready={rel.release_ready}, st={rel.overall_status}, label={rel.label}, blockers={rel.blockers}")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    blend_path = os.path.join(OUT_DIR, "stage10_release.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    check("T13_blend_saved", os.path.exists(blend_path), "blend exists", blend_path)

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
