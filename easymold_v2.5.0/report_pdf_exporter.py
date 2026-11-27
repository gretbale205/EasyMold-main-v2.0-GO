# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Honest External-Tool / Browser-Fallback PDF Exporter (Stage 9D).

- Zero third-party Python dependencies (never imports reportlab/fpdf2/weasyprint).
- `backend="auto"`: uses `wkhtmltopdf` on PATH via `subprocess.run(..., shell=False, timeout=30)`.
  If unavailable, returns `status="WARNING"`, `manual_required=True`, `ok=True` (HTML exists),
  and instructs the user to print to PDF from their browser (`PDF_MANUAL_REQUIRED`).
- `backend="none"`: returns `status="SKIP"`, `manual_required=False`.
- NEVER fabricates a fake PDF or claims a PDF was generated when conversion fails.
"""
from dataclasses import dataclass
import os
import shutil
import subprocess
from typing import Optional
import webbrowser

PASS = "PASS"
WARNING = "WARNING"
SKIP = "SKIP"


@dataclass
class PDFResult:
    ok: bool
    path: Optional[str]
    status: str  # PASS / WARNING / SKIP
    backend_used: str  # "wkhtmltopdf" / "browser_manual" / "none"
    manual_required: bool
    reason: str = ""

    def to_dict(self):
        return {
            "ok": bool(self.ok),
            "path": self.path,
            "status": self.status,
            "backend_used": self.backend_used,
            "manual_required": bool(self.manual_required),
            "reason": self.reason,
        }


def export_pdf(
    html_path: str,
    output_pdf_path: str,
    backend: str = "auto",
    open_browser: bool = False,
    wkhtmltopdf_cmd: Optional[str] = None,
    timeout_sec: int = 30,
) -> PDFResult:
    """Convert `html_path` to `output_pdf_path` using `wkhtmltopdf` or honest manual fallback."""
    if not html_path or not os.path.isfile(html_path):
        return PDFResult(
            ok=False,
            path=None,
            status=WARNING,
            backend_used="none",
            manual_required=True,
            reason="HTML kaynak dosyası bulunamadı",
        )

    html_abs = os.path.abspath(html_path)
    pdf_abs = os.path.abspath(output_pdf_path)
    b_mode = str(backend or "auto").lower()

    if b_mode == "none":
        return PDFResult(
            ok=True,
            path=html_abs,
            status=SKIP,
            backend_used="none",
            manual_required=False,
            reason="PDF dışa aktarımı devre dışı (yalnızca HTML)",
        )

    exe = wkhtmltopdf_cmd if wkhtmltopdf_cmd else shutil.which("wkhtmltopdf")
    if exe:
        pdf_dir = os.path.dirname(pdf_abs)
        if pdf_dir:
            os.makedirs(pdf_dir, exist_ok=True)
        try:
            cmd = list(exe) if isinstance(exe, (list, tuple)) else [str(exe)]
            cmd = cmd + [html_abs, pdf_abs]
            proc = subprocess.run(
                cmd,
                shell=False,
                timeout=max(int(timeout_sec), 1),
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0 and os.path.isfile(pdf_abs):
                return PDFResult(
                    ok=True,
                    path=pdf_abs,
                    status=PASS,
                    backend_used="wkhtmltopdf",
                    manual_required=False,
                    reason="",
                )
            return PDFResult(
                ok=True,
                path=html_abs,
                status=WARNING,
                backend_used="browser_manual",
                manual_required=True,
                reason=f"PDF_BACKEND_ERROR: wkhtmltopdf hata kodu {proc.returncode}; HTML üzerinden manuel PDF alın",
            )
        except subprocess.TimeoutExpired:
            return PDFResult(
                ok=True,
                path=html_abs,
                status=WARNING,
                backend_used="browser_manual",
                manual_required=True,
                reason="PDF_TIMEOUT: wkhtmltopdf zaman aşımına uğradı; HTML üzerinden manuel PDF alın",
            )
        except Exception as exc:
            return PDFResult(
                ok=True,
                path=html_abs,
                status=WARNING,
                backend_used="browser_manual",
                manual_required=True,
                reason=f"PDF_BACKEND_ERROR: {exc}",
            )

    # Honest browser fallback when wkhtmltopdf is not installed
    if open_browser:
        try:
            import bpy
            if not bpy.app.background:
                webbrowser.open("file:///" + html_abs.replace("\\", "/"))
        except Exception:
            pass

    return PDFResult(
        ok=True,
        path=html_abs,
        status=WARNING,
        backend_used="browser_manual",
        manual_required=True,
        reason="PDF_MANUAL_REQUIRED: Tarayıcıdan 'Yazdır → PDF olarak kaydet' yapın",
    )
