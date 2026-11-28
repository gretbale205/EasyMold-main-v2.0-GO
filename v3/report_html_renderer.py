# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Single-File HTML Engineering Report Renderer (Stage 9B.2).

Renders the dict produced by `report_data_collector.collect_report_data` into a
self-contained HTML5 report with inline CSS, TR/EN localization, all 11 numbered
sections (`id="sec-..."`), color-coded PASS/WARNING/FAIL/NO_DATA badges, optional
base64 image embedding, and a mandatory non-dismissible disclaimer box.

Timestamp is isolated inside `<meta name="generated" content="...">` so the HTML
body is deterministic for identical inputs.
"""
import base64
import hashlib
import html
import os
import re
from typing import Any, Dict, List

from . import report_data_collector as rdc

_LABELS = {
    "tr": {
        "title": "EasyMold — Mühendislik Doğrulama Raporu",
        "s1": "1. Uyarı ve Kapsam",
        "s2": "2. Tasarım Özeti",
        "s3": "3. Aşama Doğrulama Tablosu (AŞAMA 2–8)",
        "s4": "4. Malzeme Profilleri (ESTIMATED_DEFAULT)",
        "s5": "5. Bağlantı Elemanları (BOM)",
        "s6": "6. Montaj Sırası",
        "s7": "7. Riskli Bölgeler",
        "s8": "8. Görseller (Viewport ve Kesitler)",
        "s9": "9. Revizyon Geçmişi (Son 5)",
        "s10": "10. Bilinen Sınırlamalar",
        "s11": "11. Manifest Özeti",
        "mold_mat": "Kalıp Malzemesi",
        "cast_mat": "Döküm Malzemesi",
        "stage": "Aşama",
        "status": "Durum",
        "reasons": "Gerekçeler",
        "no_items": "Kayıt bulunamadı.",
        "no_images": "Görüntü yok (headless veya atlandı).",
    },
    "en": {
        "title": "EasyMold — Engineering Verification Report",
        "s1": "1. Disclaimer & Scope",
        "s2": "2. Design Summary",
        "s3": "3. Stage Verification Table (Stages 2–8)",
        "s4": "4. Material Profiles (ESTIMATED_DEFAULT)",
        "s5": "5. Bill of Materials (BOM)",
        "s6": "6. Assembly Sequence",
        "s7": "7. Risk Areas",
        "s8": "8. Visuals (Viewport & Cross-Sections)",
        "s9": "9. Revision History (Last 5)",
        "s10": "10. Known Limitations",
        "s11": "11. Manifest Summary",
        "mold_mat": "Mold Material",
        "cast_mat": "Cast Material",
        "stage": "Stage",
        "status": "Status",
        "reasons": "Reasons",
        "no_items": "No records available.",
        "no_images": "No images available (headless or skipped).",
    },
}

_CSS = """
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #1f2937; margin: 24px auto; max-width: 1020px; line-height: 1.5; background: #ffffff; }
h1 { border-bottom: 2px solid #1e3a8a; padding-bottom: 8px; color: #1e3a8a; }
h2 { margin-top: 26px; color: #1f2937; border-left: 4px solid #2563eb; padding-left: 10px; }
.disclaimer { background: #fef2f2; border: 2px solid #dc2626; color: #7f1d1d; padding: 14px 16px; border-radius: 6px; font-weight: 500; }
table { width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 14px; }
th, td { border: 1px solid #d1d5db; padding: 8px 10px; text-align: left; vertical-align: top; }
th { background: #f3f4f6; }
.pass { background: #dcfce7; color: #166534; font-weight: 700; }
.warning { background: #fef9c3; color: #854d0e; font-weight: 700; }
.fail { background: #fee2e2; color: #991b1b; font-weight: 700; }
.skip, .no-data { background: #e5e7eb; color: #374151; font-weight: 600; }
.gallery { display: flex; flex-wrap: wrap; gap: 12px; }
.gallery figure { margin: 0; border: 1px solid #d1d5db; padding: 8px; border-radius: 4px; max-width: 460px; }
.gallery img { max-width: 100%; height: auto; display: block; }
code { background: #f3f4f6; padding: 1px 4px; border-radius: 3px; }
"""


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""), quote=True)


def _status_class(status: str) -> str:
    st = str(status or "").upper()
    if st == "PASS":
        return "pass"
    if st == "WARNING":
        return "warning"
    if st == "FAIL":
        return "fail"
    if st == "SKIP":
        return "skip"
    return "no-data"


def _kv_table(data: Dict[str, Any]) -> str:
    if not data:
        return "<p>-</p>"
    rows = []
    for k, v in sorted(data.items()):
        rows.append(f"<tr><th>{_esc(k)}</th><td>{_esc(v)}</td></tr>")
    return "<table>" + "".join(rows) + "</table>"


def _render_image_src(img_path: str, output_dir: str, embed_images: bool) -> str:
    if not img_path:
        return ""
    if img_path.startswith("data:") or img_path.startswith("file://"):
        return img_path
    abs_p = os.path.abspath(img_path)
    if embed_images and os.path.isfile(abs_p):
        with open(abs_p, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    try:
        rel = os.path.relpath(abs_p, output_dir).replace("\\", "/")
        return rel
    except Exception:
        return "file:///" + abs_p.replace("\\", "/")


def compute_html_determinism_sha256(html_text: str) -> str:
    """Compute SHA-256 of rendered HTML after stripping the volatile `<meta name="generated">` tag."""
    normalized = re.sub(r'<meta name="generated" content="[^"]*">', "", html_text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def render_html(
    report_data: Dict[str, Any],
    output_path: str,
    embed_images: bool = True,
    lang: str = "tr",
) -> str:
    """Render `report_data` to a single self-contained HTML file at `output_path`."""
    lkey = "en" if str(lang).lower().startswith("en") else "tr"
    L = _LABELS[lkey]
    meta = report_data.get("meta") or {}
    ts = str(meta.get("timestamp", ""))
    disclaimer = str(
        report_data.get("disclaimer_en" if lkey == "en" else "disclaimer_tr")
        or (rdc.REPORT_DISCLAIMER_EN if lkey == "en" else rdc.REPORT_DISCLAIMER_TR)
    )
    limitations = (
        report_data.get("limitations_en" if lkey == "en" else "limitations_tr")
        or (rdc.KNOWN_LIMITATIONS_EN if lkey == "en" else rdc.KNOWN_LIMITATIONS_TR)
    )

    out_abs = os.path.abspath(output_path)
    out_dir = os.path.dirname(out_abs)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # Section 3: Stages table
    stage_rows: List[str] = []
    for st_name, st_info in sorted((report_data.get("stage_results") or {}).items()):
        st_val = str(st_info.get("status", "NO_DATA"))
        cls = _status_class(st_val)
        rsns = "; ".join(str(r) for r in (st_info.get("reasons") or [])) or "-"
        stage_rows.append(
            f'<tr><td><code>{_esc(st_name)}</code></td>'
            f'<td class="{cls}">{_esc(st_val)}</td>'
            f'<td>{_esc(rsns)}</td></tr>'
        )
    stages_html = (
        f"<table><tr><th>{_esc(L['stage'])}</th><th>{_esc(L['status'])}</th><th>{_esc(L['reasons'])}</th></tr>"
        + "".join(stage_rows)
        + "</table>"
    )

    # Section 4: Materials
    mats = report_data.get("materials") or {}
    mats_html = (
        f"<h3>{_esc(L['mold_mat'])}</h3>{_kv_table(mats.get('mold_material') or {})}"
        f"<h3>{_esc(L['cast_mat'])}</h3>{_kv_table(mats.get('cast_material') or {})}"
    )

    # Section 5: BOM
    bom = report_data.get("bom") or {}
    bolts = bom.get("bolts") or []
    pins = bom.get("pins") or []
    bom_rows = []
    for b in bolts:
        bom_rows.append(f"<tr><td>BOLT</td><td>{_esc(b.get('bolt_id'))}</td><td>{_esc(b.get('type'))}</td><td>{_esc(b.get('length_mm'))} mm</td></tr>")
    for p in pins:
        bom_rows.append(f"<tr><td>PIN</td><td>{_esc(p.get('pin_id'))}</td><td>{_esc(p.get('shape'))}</td><td>{_esc(p.get('length_mm'))} mm</td></tr>")
    bom_html = (
        "<table><tr><th>Type</th><th>ID</th><th>Spec</th><th>Length</th></tr>" + "".join(bom_rows) + "</table>"
        if bom_rows else f"<p>{_esc(L['no_items'])}</p>"
    )

    # Section 6: Assembly sequence
    asm = report_data.get("assembly_sequence") or []
    asm_html = (
        "<ol>" + "".join(f"<li>{_esc(step)}</li>" for step in asm) + "</ol>"
        if asm else f"<p>{_esc(L['no_items'])}</p>"
    )

    # Section 7: Risk areas
    risks = report_data.get("risk_areas") or []
    risk_rows = [
        f"<tr><td>{_esc(r.get('type'))}</td><td>{_esc(r.get('location'))}</td><td>{_esc(r.get('reason'))}</td></tr>"
        for r in risks
    ]
    risks_html = (
        "<table><tr><th>Type</th><th>Location</th><th>Detail</th></tr>" + "".join(risk_rows) + "</table>"
        if risk_rows else f"<p>{_esc(L['no_items'])}</p>"
    )

    # Section 8: Images gallery
    imgs = report_data.get("images") or []
    fig_list = []
    for im in imgs:
        p = im.get("path", "") if isinstance(im, dict) else str(im)
        cap = im.get("caption", os.path.basename(p)) if isinstance(im, dict) else os.path.basename(p)
        src = _render_image_src(p, out_dir, embed_images=embed_images)
        if src:
            fig_list.append(f'<figure><img src="{_esc(src)}" alt="{_esc(cap)}"><figcaption>{_esc(cap)}</figcaption></figure>')
    imgs_html = f'<div class="gallery">{"".join(fig_list)}</div>' if fig_list else f"<p>{_esc(L['no_images'])}</p>"

    # Section 9: History
    hist = report_data.get("history_summary") or []
    hist_rows = [
        f"<tr><td>rev_{int(h.get('rev', 0)):03d}</td><td>{_esc(h.get('label'))}</td>"
        f'<td class="{_status_class(h.get("summary_status", ""))}">{_esc(h.get("summary_status"))}</td>'
        f"<td><code>{_esc(str(h.get('sha256', ''))[:12])}</code></td></tr>"
        for h in hist
    ]
    hist_html = (
        "<table><tr><th>Rev</th><th>Label</th><th>Status</th><th>SHA-256</th></tr>" + "".join(hist_rows) + "</table>"
        if hist_rows else f"<p>{_esc(L['no_items'])}</p>"
    )

    # Section 10: Limitations
    lim_html = "<ul>" + "".join(f"<li>{_esc(x)}</li>" for x in limitations) + "</ul>"

    # Section 11: Manifest summary
    msum = report_data.get("manifest_summary") or {}
    manifest_html = _kv_table(msum)

    # Section 2: Design summary
    summary_dict = {
        "project_name": meta.get("project_name", ""),
        "mold_name": meta.get("mold_name", ""),
        "overall_status": meta.get("overall_status", "NO_DATA"),
        "easymold_version": meta.get("easymold_version", ""),
        "blender_version": meta.get("blender_version", ""),
    }

    doc = f"""<!DOCTYPE html>
<html lang="{lkey}">
<head>
<meta charset="utf-8">
<meta name="generated" content="{_esc(ts)}">
<title>{_esc(L['title'])}</title>
<style>{_CSS}</style>
</head>
<body>
<section id="sec-header">
<h1>{_esc(L['title'])}</h1>
<div class="disclaimer"><strong>{_esc(L['s1'])}:</strong> {_esc(disclaimer)}</div>
</section>
<section id="sec-summary"><h2>{_esc(L['s2'])}</h2>{_kv_table(summary_dict)}</section>
<section id="sec-stages"><h2>{_esc(L['s3'])}</h2>{stages_html}</section>
<section id="sec-materials"><h2>{_esc(L['s4'])}</h2>{mats_html}</section>
<section id="sec-bom"><h2>{_esc(L['s5'])}</h2>{bom_html}</section>
<section id="sec-assembly"><h2>{_esc(L['s6'])}</h2>{asm_html}</section>
<section id="sec-risks"><h2>{_esc(L['s7'])}</h2>{risks_html}</section>
<section id="sec-images"><h2>{_esc(L['s8'])}</h2>{imgs_html}</section>
<section id="sec-history"><h2>{_esc(L['s9'])}</h2>{hist_html}</section>
<section id="sec-limitations"><h2>{_esc(L['s10'])}</h2>{lim_html}</section>
<section id="sec-manifest"><h2>{_esc(L['s11'])}</h2>{manifest_html}</section>
</body>
</html>
"""
    with open(out_abs, "w", encoding="utf-8") as f:
        f.write(doc)
    return out_abs
