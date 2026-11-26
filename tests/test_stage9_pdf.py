"""Stage 9D Real Blender 5.3 Tests — Honest PDF Exporter Fallback.

Covers all 5 mandatory scenarios:
1. backend="none" -> status=SKIP, manual_required=False
2. backend="auto" without wkhtmltopdf -> WARNING, manual_required=True, ok=True, returns HTML path
3. External tool invocation via temporary Python converter script (verifies subprocess shell=False path) -> PASS
4. subprocess.TimeoutExpired simulation (mock) -> WARNING: PDF_TIMEOUT
5. Forbidden check: when PDF fails/falls back, "PDF üretildi" is NEVER in reason
+ .blend save.
"""
import importlib
import os
import shutil
import subprocess
import sys
import tempfile
from unittest import mock

import bpy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

pdf_exp = importlib.import_module(f"{PKG_NAME}.report_pdf_exporter")

OUT_DIR = os.path.join(REPO_ROOT, "tests", "out", "stage9")
os.makedirs(OUT_DIR, exist_ok=True)


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    tmp = tempfile.mkdtemp(prefix="easymold_pdf_")
    try:
        html_p = os.path.join(tmp, "report.html")
        pdf_p = os.path.join(tmp, "report.pdf")
        with open(html_p, "w", encoding="utf-8") as f:
            f.write("<html><body><h1>EasyMold Test</h1></body></html>")

        # Test 1: backend="none" -> SKIP, manual_required=False
        r1 = pdf_exp.export_pdf(html_p, pdf_p, backend="none")
        check(
            "T1_backend_none_SKIP",
            r1.status == "SKIP" and (not r1.manual_required) and r1.backend_used == "none",
            "SKIP, manual_required=False, backend=none",
            f"{r1.status}, manual={r1.manual_required}, backend={r1.backend_used}",
        )

        # Test 2: backend="auto" when wkhtmltopdf missing -> WARNING, manual_required=True, ok=True, HTML path
        with mock.patch("shutil.which", return_value=None):
            r2 = pdf_exp.export_pdf(html_p, pdf_p, backend="auto", open_browser=False)
        check(
            "T2_auto_no_wkhtmltopdf_WARNING",
            r2.status == "WARNING" and r2.manual_required is True and r2.ok is True and r2.path == os.path.abspath(html_p),
            "WARNING, manual_required=True, ok=True, HTML path",
            f"{r2.status}, manual={r2.manual_required}, ok={r2.ok}, reason={r2.reason}",
        )

        # Test 5: Never claims "PDF üretildi" on fallback/failure
        check(
            "T5_no_fake_pdf_claim",
            "PDF üretildi" not in r2.reason,
            "'PDF üretildi' absent",
            r2.reason,
        )

        # Test 3: Subprocess converter path (using Python script as mock wkhtmltopdf CLI)
        conv_script = os.path.join(tmp, "mock_wkhtmltopdf.py")
        with open(conv_script, "w", encoding="utf-8") as f:
            f.write("import sys\nopen(sys.argv[2], 'wb').write(b'%PDF-1.4\\n%mock\\n')\n")
        r3 = pdf_exp.export_pdf(html_p, pdf_p, backend="auto", wkhtmltopdf_cmd=[sys.executable, conv_script])
        check(
            "T3_wkhtmltopdf_subprocess_PASS",
            r3.status == "PASS" and r3.backend_used == "wkhtmltopdf" and (not r3.manual_required) and os.path.isfile(pdf_p),
            "PASS, backend=wkhtmltopdf, manual=False",
            f"{r3.status}, backend={r3.backend_used}, manual={r3.manual_required}",
        )

        # Test 4: Timeout simulation -> WARNING: PDF_TIMEOUT
        with mock.patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="wkhtmltopdf", timeout=30)):
            r4 = pdf_exp.export_pdf(html_p, pdf_p, backend="auto", wkhtmltopdf_cmd=["wkhtmltopdf"])
        check(
            "T4_timeout_WARNING",
            r4.status == "WARNING" and "PDF_TIMEOUT" in r4.reason and r4.manual_required is True and "PDF üretildi" not in r4.reason,
            "WARNING with PDF_TIMEOUT, manual_required=True",
            f"{r4.status}, reason={r4.reason}",
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    blend_path = os.path.join(OUT_DIR, "stage9_pdf.blend")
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
