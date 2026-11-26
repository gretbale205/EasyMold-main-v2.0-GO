"""Stage 9B.2 Real Blender 5.3 Tests — Single-File HTML Report Renderer.

Covers all 7 mandatory scenarios:
1. TR report -> contains TR disclaimer
2. EN report -> contains EN disclaimer
3. All 11 sections present with id="sec-..."
4. Color-coded PASS/WARNING/FAIL table classes (class="pass", class="warning", class="fail")
5. embed_images=False -> relative/file image path
6. embed_images=True -> base64 data URI present
7. Determinism: 2x render -> identical SHA-256 (excluding <meta name="generated">)
+ Writes tests/out/stage9/example_report_tr.html, example_report_en.html, stage9_html.blend.
"""
import base64
import importlib
import json
import os
import sys

import bpy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

easymold = importlib.import_module(PKG_NAME)
rdc = importlib.import_module(f"{PKG_NAME}.report_data_collector")
rhr = importlib.import_module(f"{PKG_NAME}.report_html_renderer")

OUT_DIR = os.path.join(REPO_ROOT, "tests", "out", "stage9")
os.makedirs(OUT_DIR, exist_ok=True)

# Tiny valid 1x1 PNG for base64 embed testing
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
)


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
    scene.easymold_last_export_gate = json.dumps({
        "overall_status": "WARNING",
        "stages": [
            {"stage": "STAGE2_DEMOLDING", "status": "PASS", "reasons": []},
            {"stage": "STAGE4_FASTENING", "status": "WARNING", "reasons": ["Düşük sıkıştırma uyarısı"]},
            {"stage": "STAGE6_THERMAL_WALL", "status": "PASS", "reasons": []},
            {"stage": "STAGE7_MECHANICAL_SAFETY", "status": "FAIL", "reasons": ["Kasıtlı test FAIL"]},
            {"stage": "STAGE8A_MESH_INTEGRITY", "status": "PASS", "reasons": []},
            {"stage": "STAGE8B_PRINTABILITY", "status": "PASS", "reasons": []},
            {"stage": "STAGE8C_FEATURE_GEOMETRY", "status": "PASS", "reasons": []},
        ],
    })

    img_dir = os.path.join(OUT_DIR, "screenshots")
    os.makedirs(img_dir, exist_ok=True)
    sample_png = os.path.join(img_dir, "sample_1x1.png")
    with open(sample_png, "wb") as f:
        f.write(_TINY_PNG)

    data = rdc.collect_report_data(scene, image_paths=[{"path": sample_png, "caption": "Sample View"}])

    tr_path = os.path.join(OUT_DIR, "example_report_tr.html")
    en_path = os.path.join(OUT_DIR, "example_report_en.html")
    rel_path = os.path.join(OUT_DIR, "example_report_rel.html")

    rhr.render_html(data, tr_path, embed_images=True, lang="tr")
    rhr.render_html(data, en_path, embed_images=True, lang="en")
    rhr.render_html(data, rel_path, embed_images=False, lang="tr")

    tr_html = open(tr_path, encoding="utf-8").read()
    en_html = open(en_path, encoding="utf-8").read()
    rel_html = open(rel_path, encoding="utf-8").read()

    # Test 1 & 2: TR & EN disclaimers
    check("T1_tr_disclaimer", "FEA/CFD yapılmamıştır" in tr_html, "TR disclaimer in HTML", "found" if "FEA/CFD yapılmamıştır" in tr_html else "missing")
    check("T2_en_disclaimer", "No FEA or CFD was performed" in en_html, "EN disclaimer in HTML", "found" if "No FEA or CFD was performed" in en_html else "missing")

    # Test 3: All 11 sections with id="sec-..."
    sec_ids = [
        "sec-header", "sec-summary", "sec-stages", "sec-materials", "sec-bom",
        "sec-assembly", "sec-risks", "sec-images", "sec-history", "sec-limitations", "sec-manifest",
    ]
    missing_sec = [s for s in sec_ids if f'id="{s}"' not in tr_html]
    check("T3_all_11_sections_present", len(missing_sec) == 0, "0 missing sections", f"missing={missing_sec}")

    # Test 4: Color-coded classes
    check(
        "T4_color_classes",
        'class="pass"' in tr_html and 'class="warning"' in tr_html and 'class="fail"' in tr_html,
        "pass, warning, fail classes present",
        "ok",
    )

    # Test 5: embed_images=False -> relative path
    check("T5_relative_image_path", "screenshots/sample_1x1.png" in rel_html and "data:image/png;base64," not in rel_html, "relative path without base64", "ok")

    # Test 6: embed_images=True -> base64 data URI
    check("T6_base64_embed", "data:image/png;base64," in tr_html, "base64 data URI present", "ok")

    # Test 7: 2x Determinism (excluding <meta name="generated">)
    data_b = rdc.collect_report_data(scene, image_paths=[{"path": sample_png, "caption": "Sample View"}], timestamp="2099-01-01T00:00:00Z")
    det_path = os.path.join(OUT_DIR, "example_report_det.html")
    rhr.render_html(data_b, det_path, embed_images=True, lang="tr")
    det_html = open(det_path, encoding="utf-8").read()
    h1 = rhr.compute_html_determinism_sha256(tr_html)
    h2 = rhr.compute_html_determinism_sha256(det_html)
    check("T7_html_determinism_sha256", h1 == h2, "identical HTML SHA-256", f"{h1[:12]} == {h2[:12]}")

    blend_path = os.path.join(OUT_DIR, "stage9_html.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    check("T7_blend_saved", os.path.exists(blend_path), "blend exists", blend_path)

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
