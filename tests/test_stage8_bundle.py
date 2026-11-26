"""Stage 8D Real Blender 5.3 Tests — Manufacturing Bundle & Printable Summary.

Covers all 4 mandatory scenarios:
1. Manifest includes all required fields (version, materials, bolts_bom, stage_results, disclaimer)
2. Disclaimer includes Non-FEA / Non-CFD / heuristic / no overhang text
3. Printable summary is valid Markdown with proper # / ## headings
4. 2x manifest generation -> identical SHA-256 after normalizing timestamp
+ Writes tests/out/stage8/mold_manifest_example.json, printable_summary_example.md, stage8_bundle.blend.
"""
import hashlib
import importlib
import json
import os
import sys

import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

eg = importlib.import_module(f"{PKG_NAME}.export_gate")
mb = importlib.import_module(f"{PKG_NAME}.manufacturing_bundle")
mp = importlib.import_module(f"{PKG_NAME}.material_profiles")
utils = importlib.import_module(f"{PKG_NAME}.utils")

OUT_DIR = os.path.join(REPO_ROOT, "tests", "out", "stage8")
os.makedirs(OUT_DIR, exist_ok=True)


def _manifest_sha256(m: dict) -> str:
    clone = dict(m)
    clone.pop("timestamp", None)
    payload = json.dumps(clone, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    p_a = bpy.data.objects.new("Bundle_Bottom", utils.box_mesh("BB", Vector((0, 0, 0)), Vector((40, 40, 15))))
    p_b = bpy.data.objects.new("Bundle_Top", utils.box_mesh("BT", Vector((0, 0, 15)), Vector((40, 40, 30))))
    bpy.context.scene.collection.objects.link(p_a)
    bpy.context.scene.collection.objects.link(p_b)
    bpy.context.view_layer.update()

    pset = {"build_volume_mm": (220.0, 220.0, 250.0), "nozzle_diameter_mm": 0.4, "layer_height_mm": 0.2, "min_wall_thickness_mm": 0.8}
    bolts = [{"bolt_id": "B1", "start": (5, 5, 0), "end": (5, 5, 30), "diameter": 4.0, "axis": "Z"}]
    pins = [{"key_id": "K1", "diameter": 6.0, "length": 8.0, "shape": "ROUND"}]
    profs = {"mold_profile": mp.MOLD_MATERIALS["ABS"], "casting_profile": mp.CAST_MATERIALS["EPOXY"]}
    pre = {
        "stage2": {"overall_status": "PASS", "reasons": []},
        "stage4": {"overall_status": "PASS", "reasons": []},
        "wall_report": {"status": "PASS", "global_min_mm": 3.5},
        "stage7": {"overall_status": "PASS", "reasons": []},
    }
    gate = eg.run_export_gate(parts=[p_a, p_b], settings=pset, precomputed=pre, mold_profile=profs["mold_profile"], casting_profile=profs["casting_profile"])

    m1 = mb.generate_manifest([p_a, p_b], pset, gate, profiles=profs, bolts=bolts, pins=pins, assembly_sequence=["Bundle_Bottom", "Bundle_Top"])
    req_keys = {"version", "timestamp", "easymold_version", "blender_version", "materials", "bolts_bom", "pins_bom", "stage_results", "disclaimer"}
    check(
        "T1_manifest_required_fields",
        req_keys.issubset(m1.keys()) and len(m1["bolts_bom"]) == 1 and len(m1["pins_bom"]) == 1,
        "all required manifest fields present",
        f"missing={req_keys - set(m1.keys())}",
    )

    disc = m1["disclaimer"]
    check(
        "T2_manifest_disclaimer_content",
        ("FEA" in disc) and ("CFD" in disc) and ("overhang" in disc.lower()) and ("deneysel" in disc.lower()),
        "Non-FEA/Non-CFD/overhang/deneysel disclaimer",
        disc[:100] + "...",
    )

    md = mb.generate_printable_summary(m1)
    check(
        "T3_printable_summary_markdown",
        md.startswith("# ") and "## 1." in md and "## 4." in md and "## 5." in md,
        "Markdown with # and ## sections",
        f"len={len(md)} chars",
    )

    m2 = mb.generate_manifest([p_a, p_b], pset, gate, profiles=profs, bolts=bolts, pins=pins, assembly_sequence=["Bundle_Bottom", "Bundle_Top"])
    h1, h2 = _manifest_sha256(m1), _manifest_sha256(m2)
    check(
        "T4_manifest_determinism_sha256",
        h1 == h2,
        "identical SHA-256 (timestamp normalized)",
        f"{h1[:12]} == {h2[:12]}",
    )

    # Save example artifacts required by Section 8
    ex_manifest = os.path.join(OUT_DIR, "mold_manifest_example.json")
    mb.write_manifest(ex_manifest, m1)
    ex_summary = os.path.join(OUT_DIR, "printable_summary_example.md")
    with open(ex_summary, "w", encoding="utf-8") as f:
        f.write(md)
    blend_path = os.path.join(OUT_DIR, "stage8_bundle.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    check(
        "T4_artifacts_saved",
        os.path.exists(ex_manifest) and os.path.exists(ex_summary) and os.path.exists(blend_path),
        "example manifest, summary, and blend saved",
        "ok",
    )

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
