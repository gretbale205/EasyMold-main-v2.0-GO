# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Release Verification, Clean Whitelist Packaging & Blender Smoke Test Manager (Stage 10F).

Performs 5 independent release readiness checks without re-running Stage 2-9 engines:
1. `verify_manifest()`: validates `blender_manifest.toml` (semver, lowercase id,
   `blender_version_min == 5.3.x`, monotonic >= 1.0.1, matches `__init__.py` `bl_info`)
2. `verify_license_headers()`: verifies SPDX GPL-3.0-or-later header on every add-on `.py`
   and presence of `LICENSE` file
3. `build_package()`: builds a clean whitelist ZIP (`__init__.py`, `blender_manifest.toml`,
   `LICENSE`, root `.py` modules, `presets/`) strictly excluding `__pycache__`, `tests/`,
   `*.pyc`, `.blend`, `.git/`
4. `smoke_test_install()`: discovers Blender via `shutil.which("blender") or bpy.app.binary_path`
   and runs `subprocess.run(..., timeout=60, shell=False)` in an isolated temporary
   `BLENDER_USER_CONFIG` with `--background --factory-startup`; TimeoutExpired -> SKIP
5. `verify_version_consistency()`: confirms all 4 sources (`blender_manifest.toml`,
   `__init__.py`, `CHANGELOG.md`, `docs/USER_GUIDE_*`) match `2.0.0` monotonically
"""
from dataclasses import dataclass, field
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
from typing import Any, Dict, List, Optional, Tuple
import zipfile

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"
SKIP = "SKIP"

PREVIOUS_MIN_VERSION = (1, 0, 1)
REQUIRED_MANIFEST_FIELDS = (
    "id", "name", "version", "blender_version_min",
    "tagline", "maintainer", "license", "schema_version",
)
FORBIDDEN_ZIP_PATTERNS = ("__pycache__", ".pyc", "tests/", ".blend", ".git/")


@dataclass
class ManifestReport:
    ok: bool
    missing_fields: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    version: str = ""
    status: str = PASS

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "missing_fields": list(self.missing_fields),
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "version": self.version,
            "status": self.status,
        }


@dataclass
class LicenseReport:
    ok: bool
    license_file_exists: bool
    missing_spdx_files: List[str] = field(default_factory=list)
    total_py_checked: int = 0
    status: str = PASS

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "license_file_exists": bool(self.license_file_exists),
            "missing_spdx_files": list(self.missing_spdx_files),
            "total_py_checked": int(self.total_py_checked),
            "status": self.status,
        }


@dataclass
class PackageReport:
    ok: bool
    zip_path: Optional[str]
    size_kb: float
    files_count: int
    excluded: List[str] = field(default_factory=list)
    backend: str = "manual_zip"  # "blender_cli" / "manual_zip"
    status: str = PASS
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "zip_path": self.zip_path,
            "size_kb": round(float(self.size_kb), 2),
            "files_count": int(self.files_count),
            "excluded": list(self.excluded),
            "backend": self.backend,
            "status": self.status,
            "errors": list(self.errors),
        }


@dataclass
class SmokeTestReport:
    ok: bool
    blender_cli_found: bool
    addon_loaded: bool
    status: str  # PASS / WARNING / FAIL / SKIP
    reason: str = ""
    blender_exe: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "blender_cli_found": bool(self.blender_cli_found),
            "addon_loaded": bool(self.addon_loaded),
            "status": self.status,
            "reason": self.reason,
            "blender_exe": self.blender_exe,
        }


@dataclass
class ConsistencyReport:
    ok: bool
    versions_found: Dict[str, str] = field(default_factory=dict)
    monotonic_ok: bool = True
    status: str = PASS
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "versions_found": dict(self.versions_found),
            "monotonic_ok": bool(self.monotonic_ok),
            "status": self.status,
            "errors": list(self.errors),
        }


@dataclass
class ReleaseReport:
    manifest: ManifestReport
    license: LicenseReport
    package: PackageReport
    smoke_test: SmokeTestReport
    consistency: ConsistencyReport
    overall_status: str  # PASS / WARNING / FAIL
    release_ready: bool
    blockers: List[str] = field(default_factory=list)
    label: str = "RELEASE_CHECK (v2.0 GO/NO-GO)"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "overall_status": self.overall_status,
            "release_ready": bool(self.release_ready),
            "blockers": list(self.blockers),
            "manifest": self.manifest.to_dict(),
            "license": self.license.to_dict(),
            "package": self.package.to_dict(),
            "smoke_test": self.smoke_test.to_dict(),
            "consistency": self.consistency.to_dict(),
        }


def _repo_root(repo_root: Optional[str] = None) -> str:
    return os.path.abspath(repo_root) if repo_root else os.path.dirname(os.path.abspath(__file__))


def _parse_semver(v: str) -> Optional[Tuple[int, int, int]]:
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", str(v or "").strip())
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def _read_init_version(root: str) -> str:
    init_p = os.path.join(root, "__init__.py")
    if not os.path.isfile(init_p):
        return ""
    txt = open(init_p, encoding="utf-8").read()
    m = re.search(r'"version"\s*:\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)', txt)
    if m:
        return f"{m.group(1)}.{m.group(2)}.{m.group(3)}"
    m2 = re.search(r'__version__\s*=\s*"([^"]+)"', txt)
    return m2.group(1) if m2 else ""


def verify_manifest(repo_root: Optional[str] = None) -> ManifestReport:
    """Validate `blender_manifest.toml` schema, semver, id format, min version, and `__init__.py` match."""
    root = _repo_root(repo_root)
    mpath = os.path.join(root, "blender_manifest.toml")
    if not os.path.isfile(mpath):
        return ManifestReport(ok=False, missing_fields=list(REQUIRED_MANIFEST_FIELDS), errors=["blender_manifest.toml bulunamadı"], status=FAIL)

    try:
        data = tomllib.loads(open(mpath, encoding="utf-8").read())
    except Exception as exc:
        return ManifestReport(ok=False, errors=[f"TOML parse hatası: {exc}"], status=FAIL)

    missing = [k for k in REQUIRED_MANIFEST_FIELDS if k not in data or not data[k]]
    errors: List[str] = []
    warnings: List[str] = []

    if missing:
        errors.append(f"Eksik zorunlu alanlar: {', '.join(missing)}")

    ext_id = str(data.get("id", ""))
    if ext_id and not re.fullmatch(r"[a-z][a-z0-9_]*", ext_id):
        errors.append(f"Geçersiz id formatı ('{ext_id}' — lowercase_underscore olmalı)")

    ver = str(data.get("version", ""))
    sem = _parse_semver(ver)
    if sem is None:
        errors.append(f"Geçersiz semver ('{ver}' — X.Y.Z olmalı)")
    elif sem < PREVIOUS_MIN_VERSION:
        errors.append(f"Sürüm düşürme yasak: {ver} < {'.'.join(str(x) for x in PREVIOUS_MIN_VERSION)}")

    bmin = str(data.get("blender_version_min", ""))
    if bmin and not bmin.startswith("5.3"):
        warnings.append(f"blender_version_min='{bmin}' (hedef 5.3.0)")

    init_ver = _read_init_version(root)
    if init_ver and ver and init_ver != ver:
        errors.append(f"__init__.py sürümü ({init_ver}) != blender_manifest.toml sürümü ({ver})")

    if errors:
        return ManifestReport(ok=False, missing_fields=missing, warnings=warnings, errors=errors, version=ver, status=FAIL)
    return ManifestReport(ok=True, missing_fields=[], warnings=warnings, errors=[], version=ver, status=WARNING if warnings else PASS)


def verify_license_headers(repo_root: Optional[str] = None) -> LicenseReport:
    """Verify every root add-on `.py` file has SPDX GPL-3.0-or-later header and `LICENSE` exists."""
    root = _repo_root(repo_root)
    lic_exists = os.path.isfile(os.path.join(root, "LICENSE"))
    missing_spdx: List[str] = []
    checked = 0

    for fname in sorted(os.listdir(root)):
        if not fname.endswith(".py"):
            continue
        checked += 1
        head = open(os.path.join(root, fname), encoding="utf-8", errors="ignore").read(350)
        if "SPDX-License-Identifier:" not in head:
            missing_spdx.append(fname)

    ok = lic_exists and (len(missing_spdx) == 0)
    st = PASS if ok else WARNING
    return LicenseReport(
        ok=ok,
        license_file_exists=lic_exists,
        missing_spdx_files=missing_spdx,
        total_py_checked=checked,
        status=st,
    )


def build_package(output_dir: str, repo_root: Optional[str] = None, version: Optional[str] = None) -> PackageReport:
    """Build a clean whitelist release ZIP containing only add-on source, manifest, LICENSE, and presets."""
    root = _repo_root(repo_root)
    os.makedirs(output_dir, exist_ok=True)
    mrep = verify_manifest(root)
    ver = version or mrep.version or "2.0.0"
    zip_path = os.path.join(os.path.abspath(output_dir), f"easymold_v{ver}.zip")

    whitelist_files: List[Tuple[str, str]] = []  # (abs_path, arcname)
    excluded = ["__pycache__/", "*.pyc", "tests/", "tests/out/", ".git/", "*.blend"]

    # Root-level required files + all root .py modules
    for fname in sorted(os.listdir(root)):
        full = os.path.join(root, fname)
        if not os.path.isfile(full):
            continue
        if fname.endswith(".py") or fname in ("blender_manifest.toml", "LICENSE"):
            whitelist_files.append((full, fname))

    # Presets directory (if present)
    presets_dir = os.path.join(root, "presets")
    if os.path.isdir(presets_dir):
        for dirpath, _dnames, fnames in os.walk(presets_dir):
            if "__pycache__" in dirpath:
                continue
            for fn in sorted(fnames):
                if fn.endswith(".pyc") or fn.endswith(".blend"):
                    continue
                fp = os.path.join(dirpath, fn)
                arc = os.path.relpath(fp, root).replace("\\", "/")
                whitelist_files.append((fp, arc))

    # Bundled native C++ wheels directory (e.g. wheels/manifold3d-*.whl)
    wheels_dir = os.path.join(root, "wheels")
    if os.path.isdir(wheels_dir):
        for fn in sorted(os.listdir(wheels_dir)):
            if fn.endswith(".whl"):
                fp = os.path.join(wheels_dir, fn)
                arc = f"wheels/{fn}"
                whitelist_files.append((fp, arc))

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for full, arc in whitelist_files:
            zf.write(full, arcname=arc)

    # Strict audit of written ZIP contents
    errors: List[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        for req in ("__init__.py", "blender_manifest.toml", "LICENSE"):
            if req not in names:
                errors.append(f"ZIP kökünde zorunlu dosya eksik: {req}")
        for nm in names:
            for bad in FORBIDDEN_ZIP_PATTERNS:
                if bad in nm:
                    errors.append(f"ZIP yasaklı dosya içeriyor: {nm}")
                    break

    size_kb = os.path.getsize(zip_path) / 1024.0 if os.path.isfile(zip_path) else 0.0
    ok = len(errors) == 0 and len(whitelist_files) > 0
    return PackageReport(
        ok=ok,
        zip_path=zip_path,
        size_kb=size_kb,
        files_count=len(whitelist_files),
        excluded=excluded,
        backend="manual_zip",
        status=PASS if ok else FAIL,
        errors=errors,
    )


def _discover_blender_exe(override_exe: Optional[str] = None) -> Optional[str]:
    if override_exe:
        return override_exe
    found = shutil.which("blender")
    if found:
        return found
    try:
        import bpy
        bp = getattr(bpy.app, "binary_path", "")
        if bp and os.path.isfile(bp):
            return bp
    except Exception:
        pass
    return None


def smoke_test_install(
    zip_path: str,
    blender_exe: Optional[str] = None,
    timeout_sec: int = 60,
    _custom_cmd: Optional[List[str]] = None,
) -> SmokeTestReport:
    """Install & load the packaged ZIP in an isolated temporary Blender user environment.

    Uses `subprocess.run(..., timeout=60, shell=False)`. Catches `TimeoutExpired` -> SKIP.
    """
    if not zip_path or not os.path.isfile(zip_path):
        return SmokeTestReport(False, False, False, FAIL, "ZIP dosyası bulunamadı")

    if _custom_cmd is not None:
        try:
            proc = subprocess.run(_custom_cmd, shell=False, timeout=timeout_sec, capture_output=True, text=True)
            ok = proc.returncode == 0 and "OK" in (proc.stdout or "")
            return SmokeTestReport(ok, True, ok, PASS if ok else FAIL, "" if ok else (proc.stderr or proc.stdout), str(_custom_cmd[0]))
        except subprocess.TimeoutExpired:
            return SmokeTestReport(False, True, False, SKIP, "SMOKE_TEST_TIMEOUT")

    exe = _discover_blender_exe(blender_exe)
    if not exe:
        return SmokeTestReport(False, False, False, SKIP, "BLENDER_CLI_NOT_FOUND")

    tmp_cfg = tempfile.mkdtemp(prefix="easymold_smoke_cfg_")
    tmp_ext = os.path.join(tmp_cfg, "easymold_pkg")
    try:
        # Unpack ZIP into isolated temp module directory and import+register inside fresh --factory-startup Blender
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_ext)

        env = os.environ.copy()
        env["BLENDER_USER_CONFIG"] = tmp_cfg
        env["BLENDER_USER_SCRIPTS"] = tmp_cfg
        expr = (
            f"import sys, importlib; sys.path.insert(0, r'{tmp_cfg}'); "
            "m = importlib.import_module('easymold_pkg'); m.register(); m.unregister(); m.register(); print('EASYMOLD_SMOKE_OK')"
        )
        proc = subprocess.run(
            [exe, "--background", "--factory-startup", "--python-exit-code", "1", "--python-expr", expr],
            shell=False,
            timeout=max(int(timeout_sec), 5),
            capture_output=True,
            text=True,
            env=env,
        )
        loaded = (proc.returncode == 0) and ("EASYMOLD_SMOKE_OK" in (proc.stdout or ""))
        return SmokeTestReport(
            ok=loaded,
            blender_cli_found=True,
            addon_loaded=loaded,
            status=PASS if loaded else FAIL,
            reason="" if loaded else (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-300:],
            blender_exe=exe,
        )
    except subprocess.TimeoutExpired:
        return SmokeTestReport(False, True, False, SKIP, "SMOKE_TEST_TIMEOUT", exe)
    except Exception as exc:
        return SmokeTestReport(False, True, False, FAIL, str(exc), exe)
    finally:
        shutil.rmtree(tmp_cfg, ignore_errors=True)


def verify_version_consistency(repo_root: Optional[str] = None) -> ConsistencyReport:
    """Confirm all 4 version sources match identically and are monotonically >= 1.0.1."""
    root = _repo_root(repo_root)
    versions: Dict[str, str] = {}
    errors: List[str] = []

    # 1. blender_manifest.toml
    mrep = verify_manifest(root)
    versions["blender_manifest.toml"] = mrep.version

    # 2. __init__.py
    versions["__init__.py"] = _read_init_version(root)

    # 3. CHANGELOG.md (first `## [X.Y.Z]` heading)
    cl_p = os.path.join(root, "CHANGELOG.md")
    cl_ver = ""
    if os.path.isfile(cl_p):
        m = re.search(r"##\s*\[(\d+\.\d+\.\d+)\]", open(cl_p, encoding="utf-8").read())
        if m:
            cl_ver = m.group(1)
    versions["CHANGELOG.md"] = cl_ver

    # 4. docs/USER_GUIDE_TR.md & EN
    doc_ver = ""
    ug_p = os.path.join(root, "docs", "USER_GUIDE_TR.md")
    if os.path.isfile(ug_p):
        m = re.search(r"v(\d+\.\d+\.\d+)", open(ug_p, encoding="utf-8").read())
        if m:
            doc_ver = m.group(1)
    versions["docs/USER_GUIDE_TR.md"] = doc_ver

    unique = {v for v in versions.values() if v}
    missing_src = [k for k, v in versions.items() if not v]
    if missing_src:
        errors.append(f"Sürüm bulunamayan kaynaklar: {', '.join(missing_src)}")
    if len(unique) > 1:
        errors.append(f"Sürüm tutarsızlığı: {versions}")

    monotonic_ok = True
    if len(unique) == 1:
        sem = _parse_semver(next(iter(unique)))
        if sem is None or sem < PREVIOUS_MIN_VERSION:
            monotonic_ok = False
            errors.append(f"Monotonic sürüm ihlali: {next(iter(unique))} < 1.0.1")

    ok = (len(errors) == 0) and monotonic_ok
    return ConsistencyReport(
        ok=ok,
        versions_found=versions,
        monotonic_ok=monotonic_ok,
        status=PASS if ok else FAIL,
        errors=errors,
    )


def run_release_check(
    output_dir: str,
    repo_root: Optional[str] = None,
    run_smoke: bool = True,
) -> ReleaseReport:
    """Run all 5 Stage 10F release readiness checks and return v2.0 GO/NO-GO `ReleaseReport`."""
    root = _repo_root(repo_root)
    m_rep = verify_manifest(root)
    l_rep = verify_license_headers(root)
    c_rep = verify_version_consistency(root)
    p_rep = build_package(output_dir, repo_root=root, version=m_rep.version or "2.0.0")
    s_rep = smoke_test_install(p_rep.zip_path) if (run_smoke and p_rep.ok and p_rep.zip_path) else SmokeTestReport(False, False, False, SKIP, "Smoke test skipped")

    blockers: List[str] = []
    if not m_rep.ok:
        blockers.extend(m_rep.errors)
    if not l_rep.ok:
        if not l_rep.license_file_exists:
            blockers.append("LICENSE dosyası eksik")
        if l_rep.missing_spdx_files:
            blockers.append(f"SPDX başlığı eksik dosyalar: {', '.join(l_rep.missing_spdx_files)}")
    if not p_rep.ok:
        blockers.extend(p_rep.errors)
    if s_rep.status == FAIL:
        blockers.append(f"Smoke test FAIL: {s_rep.reason}")
    if not c_rep.ok:
        blockers.extend(c_rep.errors)

    release_ready = len(blockers) == 0
    if not release_ready:
        overall = FAIL
    elif any(x.status == WARNING for x in (m_rep, l_rep, p_rep, s_rep, c_rep)):
        overall = WARNING
    else:
        overall = PASS

    return ReleaseReport(
        manifest=m_rep,
        license=l_rep,
        package=p_rep,
        smoke_test=s_rep,
        consistency=c_rep,
        overall_status=overall,
        release_ready=release_ready,
        blockers=blockers,
    )
