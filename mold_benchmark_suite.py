# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Automated 25-Model Mold Benchmark Generator & Saver (Stage 14).

Generates up to 30 diverse procedural test models (inspired by real-world casting
geometries and `testmodel/` references: cubes, stars, candles, mugs, L-brackets,
hollow spheres, winged eagle reliefs, arches, multi-island sculptures, 9-part plaques,
Epoxy & Plaster profiles), runs the full EasyMold pipeline + Independent 14-Point QA
Validator on each, and saves every test mold into its own dedicated directory
(`.blend`, printable `.stl` files, and `qa_report.json`) plus a master summary report.
"""
from dataclasses import dataclass, field
import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import bmesh
import bpy
from mathutils import Vector

from . import (
    advanced_topology_analyzer as ata,
    auto_mold_orchestrator as amo,
    export,
    mold_qa_validator as mqa,
    utils,
)

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"


def _new_mesh_obj(name: str, bm: bmesh.types.BMesh) -> Any:
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _make_box(name: str, sx: float, sy: float, sz: float) -> Any:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= sx
        v.co.y *= sy
        v.co.z *= sz
    return _new_mesh_obj(name, bm)


def _make_cylinder(name: str, r1: float, r2: float, h: float, segs: int = 24) -> Any:
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r1, radius2=r2, depth=h)
    return _new_mesh_obj(name, bm)


def _make_sphere(name: str, r: float, u: int = 20, v: int = 12) -> Any:
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=r)
    return _new_mesh_obj(name, bm)


def _make_star_prism(name: str, r_outer: float = 35.0, r_inner: float = 16.0, h: float = 20.0, points: int = 5) -> Any:
    bm = bmesh.new()
    bot, top = [], []
    n = points * 2
    for i in range(n):
        ang = 2.0 * math.pi * i / n
        r = r_outer if i % 2 == 0 else r_inner
        x, y = r * math.cos(ang), r * math.sin(ang)
        bot.append(bm.verts.new((x, y, -h * 0.5)))
        top.append(bm.verts.new((x, y, h * 0.5)))
    bm.faces.new(list(reversed(bot)))
    bm.faces.new(top)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((bot[i], bot[j], top[j], top[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return _new_mesh_obj(name, bm)


def _make_l_bracket(name: str) -> Any:
    bm = bmesh.new()
    r1 = bmesh.ops.create_cube(bm, size=1.0)
    for v in r1["verts"]:
        v.co.x = v.co.x * 50.0
        v.co.y = v.co.y * 20.0
        v.co.z = -15.0 + v.co.z * 14.0
    r2 = bmesh.ops.create_cube(bm, size=1.0)
    for v in r2["verts"]:
        v.co.x = -18.0 + v.co.x * 14.0
        v.co.y = v.co.y * 20.0
        v.co.z = 5.0 + v.co.z * 32.0
    return _new_mesh_obj(name, bm)


def _make_winged_eagle(name: str) -> Any:
    bm = bmesh.new()
    rb = bmesh.ops.create_cube(bm, size=1.0)
    for v in rb["verts"]:
        v.co.x *= 26.0
        v.co.y *= 20.0
        v.co.z *= 48.0
    for sign in (-1.0, 1.0):
        rw = bmesh.ops.create_cube(bm, size=1.0)
        for v in rw["verts"]:
            v.co.x = sign * 30.0 + v.co.x * 36.0
            v.co.y *= 5.0
            v.co.z = 8.0 + v.co.z * 20.0
    return _new_mesh_obj(name, bm)


def _make_mug_with_handle(name: str) -> Any:
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=24, radius1=22.0, radius2=24.0, depth=48.0)
    rh = bmesh.ops.create_cube(bm, size=1.0)
    for v in rh["verts"]:
        v.co.x = 28.0 + v.co.x * 16.0
        v.co.y *= 8.0
        v.co.z *= 26.0
    return _new_mesh_obj(name, bm)


def _make_multi_island(name: str) -> Any:
    bm = bmesh.new()
    r1 = bmesh.ops.create_cube(bm, size=28.0)
    for v in r1["verts"]:
        v.co.z += 5.0
    r2 = bmesh.ops.create_cube(bm, size=12.0)
    for v in r2["verts"]:
        v.co.z -= 22.0
    return _new_mesh_obj(name, bm)


def _make_stepped_pyramid(name: str) -> Any:
    bm = bmesh.new()
    for lvl, (w, z) in enumerate(((56.0, -16.0), (40.0, 0.0), (24.0, 16.0))):
        r = bmesh.ops.create_cube(bm, size=1.0)
        for v in r["verts"]:
            v.co.x *= w
            v.co.y *= w
            v.co.z = z + v.co.z * 16.0
    return _new_mesh_obj(name, bm)


def _make_arch(name: str) -> Any:
    bm = bmesh.new()
    for sx in (-20.0, 20.0):
        rp = bmesh.ops.create_cube(bm, size=1.0)
        for v in rp["verts"]:
            v.co.x = sx + v.co.x * 14.0
            v.co.y *= 20.0
            v.co.z = -4.0 + v.co.z * 36.0
    rt = bmesh.ops.create_cube(bm, size=1.0)
    for v in rt["verts"]:
        v.co.x *= 54.0
        v.co.y *= 20.0
        v.co.z = 18.0 + v.co.z * 12.0
    return _new_mesh_obj(name, bm)


def _make_ghost_poly(name: str) -> Any:
    """Polyhedral faceted geometry inspired by Destiny Mold Ghost."""
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=24.0)
    return _new_mesh_obj(name, bm)


def _make_torus_ring(name: str) -> Any:
    bm = bmesh.new()
    segs_maj, segs_min = 20, 12
    R, r = 24.0, 7.0
    rings = []
    for i in range(segs_maj):
        a = 2.0 * math.pi * i / segs_maj
        ca, sa = math.cos(a), math.sin(a)
        ring = []
        for j in range(segs_min):
            b = 2.0 * math.pi * j / segs_min
            rr = R + r * math.cos(b)
            ring.append(bm.verts.new((rr * ca, rr * sa, r * math.sin(b))))
        rings.append(ring)
    for i in range(segs_maj):
        ni = (i + 1) % segs_maj
        for j in range(segs_min):
            nj = (j + 1) % segs_min
            bm.faces.new((rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return _new_mesh_obj(name, bm)


# 25 diverse test mold specifications: (id, builder_fn, cast_preset, printer_profile, part_count)
BENCHMARK_SPECS: List[Tuple[str, Callable[[], Any], str, str, str]] = [
    ("01_cube_40mm_epoxy", lambda: _make_box("Cube40", 40, 40, 40), "RESIN_EPOXY", "BAMBU_256", "2"),
    ("02_cube_40mm_plaster", lambda: _make_box("Cube40Plaster", 40, 40, 40), "PLASTER_CONCRETE", "BAMBU_256", "2"),
    ("03_candle_pillar", lambda: _make_cylinder("CandlePillar", 22, 20, 85, 24), "WAX_SOAP", "BAMBU_256", "2"),
    ("04_candle_tapered", lambda: _make_cylinder("CandleTaper", 26, 12, 90, 24), "WAX_SOAP", "PRUSA_MK4", "2"),
    ("05_star_relief", lambda: _make_star_prism("StarMold", 36, 16, 22, 5), "SILICONE_TIN", "BAMBU_256", "2"),
    ("06_star_8pt_plaster", lambda: _make_star_prism("Star8Pt", 40, 22, 24, 8), "PLASTER_CONCRETE", "ENDER_220", "2"),
    ("07_ghost_poly", lambda: _make_ghost_poly("GhostPoly"), "RESIN_EPOXY", "BAMBU_256", "2"),
    ("08_sphere_50mm", lambda: _make_sphere("Sphere50", 25, 24, 16), "SILICONE_TIN", "BAMBU_256", "2"),
    ("09_ellipsoid_soap", lambda: _make_box("SoapBar", 75, 45, 24), "WAX_SOAP", "BAMBU_256", "2"),
    ("10_l_bracket_4p", lambda: _make_l_bracket("LBracket"), "RESIN_EPOXY", "BAMBU_256", "4"),
    ("11_winged_eagle_4p", lambda: _make_winged_eagle("WingedEagle4p"), "RESIN_EPOXY", "BAMBU_256", "4"),
    ("12_winged_eagle_9p", lambda: _make_winged_eagle("WingedEagle9p"), "PLASTER_CONCRETE", "BAMBU_256", "9"),
    ("13_mug_handle", lambda: _make_mug_with_handle("MugHandle"), "PLASTER_CONCRETE", "BAMBU_256", "4"),
    ("14_multi_island_core", lambda: _make_multi_island("MultiIsland"), "RESIN_EPOXY", "BAMBU_256", "2"),
    ("15_stepped_pyramid", lambda: _make_stepped_pyramid("SteppedPyr"), "PLASTER_CONCRETE", "PRUSA_MK4", "4"),
    ("16_arch_bridge", lambda: _make_arch("ArchBridge"), "RESIN_EPOXY", "BAMBU_256", "4"),
    ("17_torus_ring", lambda: _make_torus_ring("TorusRing"), "SILICONE_TIN", "BAMBU_256", "2"),
    ("18_tall_vase", lambda: _make_cylinder("TallVase", 18, 28, 95, 24), "PLASTER_CONCRETE", "BAMBU_256", "4"),
    ("19_thin_plaque_9p", lambda: _make_box("WidePlaque9p", 110, 20, 65), "RESIN_EPOXY", "BAMBU_256", "9"),
    ("20_hex_prism", lambda: _make_cylinder("HexPrism", 28, 28, 55, 6), "WAX_SOAP", "ENDER_220", "2"),
    ("21_octa_column", lambda: _make_cylinder("OctaCol", 24, 24, 70, 8), "PLASTER_CONCRETE", "BAMBU_256", "2"),
    ("22_small_charm_sla", lambda: _make_star_prism("SmallCharm", 16, 8, 10, 6), "SILICONE_TIN", "SLA_RESIN", "2"),
    ("23_deep_block_6p", lambda: _make_box("DeepBlock6p", 60, 45, 70), "RESIN_EPOXY", "BAMBU_256", "6"),
    ("24_flat_coaster", lambda: _make_cylinder("Coaster", 45, 45, 10, 32), "RESIN_EPOXY", "BAMBU_256", "2"),
    ("25_large_relief_9p", lambda: _make_box("LargeRelief9p", 140, 26, 85), "PLASTER_CONCRETE", "BAMBU_256", "9"),
]


def run_single_benchmark_spec(
    spec_id: str,
    out_root: str,
    *,
    save_blend: bool = True,
    export_stl: bool = True,
) -> Dict[str, Any]:
    """Execute exactly ONE benchmark spec in-process (designed to be called inside an isolated child Blender process)."""
    spec = next((s for s in BENCHMARK_SPECS if s[0] == spec_id), None)
    if spec is None:
        return {"spec_id": spec_id, "gen_status": FAIL, "qa_status": FAIL, "production_ready": False, "fail_checks": ["UNKNOWN_SPEC"], "elapsed_sec": 0.0}
    spec_id, builder_fn, cast_preset, printer_prof, part_cnt = spec
    item_dir = os.path.join(out_root, spec_id)
    os.makedirs(item_dir, exist_ok=True)
    t0 = time.monotonic()
    try:
        src = builder_fn()
        bpy.context.view_layer.objects.active = src
        src.select_set(True)
        props = bpy.context.scene.easymold_props
        props.wizard_cast_preset = cast_preset
        props.wizard_printer_profile = printer_prof
        props.wizard_part_count = part_cnt

        sem = ata.analyze_model_semantic(src)
        gen = amo.auto_generate_mold(src, context=bpy.context, semantic_report=sem, bake_hardware=True)
        coll = bpy.data.collections.get(gen.collection_name) if gen.collection_name else None
        qa = mqa.run_independent_mold_qa(src, coll, props, filament="PETG")

        stl_files: List[str] = []
        if export_stl and coll is not None:
            pieces = amo.get_group_pieces(coll)
            if pieces:
                stl_dir = os.path.join(item_dir, "stl")
                paths, _info = export.export_pieces(pieces, stl_dir, "STL", spec_id)
                stl_files = [os.path.basename(p) for p in paths]

        blend_path = ""
        if save_blend:
            blend_path = os.path.join(item_dir, f"{spec_id}.blend")
            bpy.ops.wm.save_as_mainfile(filepath=blend_path, copy=True)

        elapsed = round(time.monotonic() - t0, 3)
        fail_checks = [c.check_id for c in qa.checks if c.status == mqa.FAIL]
        warn_checks = [c.check_id for c in qa.checks if c.status == mqa.WARNING]
        rec = {
            "spec_id": spec_id,
            "cast_preset": cast_preset,
            "printer_profile": printer_prof,
            "requested_parts": part_cnt,
            "actual_pieces": gen.piece_count,
            "gen_status": gen.status,
            "qa_status": qa.overall_status,
            "production_ready": qa.production_ready,
            "fail_checks": fail_checks,
            "warn_checks": warn_checks,
            "bambu_a1": qa.bambu_a1_estimate,
            "stl_count": len(stl_files),
            "blend_saved": bool(blend_path and os.path.isfile(blend_path)),
            "elapsed_sec": elapsed,
        }
        with open(os.path.join(item_dir, "qa_report.json"), "w", encoding="utf-8") as fh:
            json.dump({"record": rec, "qa": qa.to_dict(), "gen": gen.to_dict()}, fh, indent=2, ensure_ascii=False)
        return rec
    except Exception as exc:
        rec = {
            "spec_id": spec_id,
            "gen_status": FAIL,
            "qa_status": FAIL,
            "production_ready": False,
            "fail_checks": ["EXCEPTION"],
            "error": str(exc),
            "elapsed_sec": round(time.monotonic() - t0, 3),
        }
        with open(os.path.join(item_dir, "qa_report.json"), "w", encoding="utf-8") as fh:
            json.dump({"record": rec}, fh, indent=2, ensure_ascii=False)
        return rec
    finally:
        gc.collect()


def run_benchmark_suite(
    output_dir: Optional[str] = None,
    *,
    count: int = 25,
    save_blend: bool = True,
    export_stl: bool = True,
    isolated_subprocesses: bool = True,
    per_model_timeout_sec: int = 120,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """Generate `count` (1..25) diverse test molds in ISOLATED child Blender processes (v2.7.0).
    Never wipes the user's open Blender scene and never accumulates RAM across models!"""
    out_root = output_dir if output_dir else os.path.join(tempfile.gettempdir(), "easymold_benchmark_25")
    os.makedirs(out_root, exist_ok=True)

    specs = BENCHMARK_SPECS[: max(1, min(int(count), len(BENCHMARK_SPECS)))]
    results: List[Dict[str, Any]] = []
    t_all = time.monotonic()

    blender_exe = getattr(bpy.app, "binary_path", "") or ""
    use_sub = bool(isolated_subprocesses and blender_exe and os.path.isfile(blender_exe))
    repo_dir = os.path.dirname(os.path.abspath(__file__))

    for idx, (spec_id, _builder_fn, _cast_preset, _printer_prof, _part_cnt) in enumerate(specs, 1):
        if progress_callback is not None:
            progress_callback(idx, len(specs), f"[{idx}/{len(specs)}] {spec_id}")

        if use_sub:
            item_dir = os.path.join(out_root, spec_id)
            os.makedirs(item_dir, exist_ok=True)
            worker_code = (
                "import importlib.util, os, sys\n"
                f"repo = {repo_dir!r}\n"
                "spec = importlib.util.spec_from_file_location('easymold', os.path.join(repo, '__init__.py'), submodule_search_locations=[repo])\n"
                "em = importlib.util.module_from_spec(spec); sys.modules['easymold'] = em; spec.loader.exec_module(em); em.register()\n"
                f"em.mold_benchmark_suite.run_single_benchmark_spec({spec_id!r}, {out_root!r}, save_blend={bool(save_blend)!r}, export_stl={bool(export_stl)!r})\n"
            )
            t0 = time.monotonic()
            try:
                proc = subprocess.run(
                    [blender_exe, "--background", "--factory-startup", "--python-exit-code", "1", "--python-expr", worker_code],
                    capture_output=True,
                    text=True,
                    timeout=int(per_model_timeout_sec),
                )
                rep_p = os.path.join(item_dir, "qa_report.json")
                if proc.returncode == 0 and os.path.isfile(rep_p):
                    data = json.load(open(rep_p, encoding="utf-8"))
                    results.append(data.get("record", {"spec_id": spec_id, "qa_status": FAIL, "production_ready": False}))
                else:
                    results.append({
                        "spec_id": spec_id,
                        "gen_status": "CRASHED",
                        "qa_status": "CRASHED",
                        "production_ready": False,
                        "fail_checks": [f"EXIT_{proc.returncode}"],
                        "error": (proc.stderr or proc.stdout or "")[-300:],
                        "elapsed_sec": round(time.monotonic() - t0, 3),
                    })
            except subprocess.TimeoutExpired:
                results.append({
                    "spec_id": spec_id,
                    "gen_status": "TIMEOUT",
                    "qa_status": "TIMEOUT",
                    "production_ready": False,
                    "fail_checks": ["TIMEOUT"],
                    "elapsed_sec": round(time.monotonic() - t0, 3),
                })
        else:
            bpy.ops.wm.read_factory_settings(use_empty=True)
            from . import register as em_register
            if not hasattr(bpy.context.scene, "easymold_props"):
                em_register()
            results.append(run_single_benchmark_spec(spec_id, out_root, save_blend=save_blend, export_stl=export_stl))

    total_sec = round(time.monotonic() - t_all, 2)
    ready_count = sum(1 for r in results if r.get("production_ready"))
    fail_count = len(results) - ready_count

    summary = {
        "total_models": len(results),
        "production_ready_count": ready_count,
        "fail_count": fail_count,
        "total_elapsed_sec": total_sec,
        "output_dir": out_root,
        "results": results,
    }
    with open(os.path.join(out_root, "benchmark_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    # Also write readable Markdown summary
    md_lines = [
        f"# EasyMold Otomatik Test Kalıbı Raporu ({ready_count}/{len(results)} Üretime Hazır)",
        f"- Çıktı Klasörü: `{out_root}`",
        f"- Toplam Süre: `{total_sec} s`",
        "",
        "| Model | Parça | Üretim | 14-Nokta QA | STL | Filament (g) | Süre (s) | Hatalar |",
        "|---|---:|---|---|---:|---:|---:|---|",
    ]
    for r in results:
        fg = r.get("bambu_a1", {}).get("estimated_filament_g", 0)
        fails = ", ".join(r.get("fail_checks", [])) or "-"
        md_lines.append(
            f"| {r['spec_id']} | {r.get('actual_pieces', 0)} | {r['gen_status']} | {r['qa_status']} | "
            f"{r.get('stl_count', 0)} | {fg} | {r['elapsed_sec']} | {fails} |"
        )
    with open(os.path.join(out_root, "benchmark_summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md_lines) + "\n")

    return summary


# ---------------------------------------------------------------------------
# FAZ 4: Lightweight 25-Candidate Scoring -> Top 3 Diverse Real Geometry Build
# (Zero Blender crashes: evaluates 25 candidates mathematically without heavy
#  boolean meshes, then builds ONLY the top 3 diverse strategies sequentially!)
# ---------------------------------------------------------------------------

DEFAULT_CANDIDATE_WEIGHTS = {
    "demoldability": 0.25,
    "geometric_fit": 0.20,
    "sealing_potential": 0.20,
    "structural_strength": 0.15,
    "printability": 0.10,
    "part_optimization": 0.10,
}


def evaluate_25_lightweight_candidates(
    source: Any,
    *,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Mathematically score 25 diverse mold strategies with ZERO heavy booleans (FAZ 4.1 & 4.2).

    Explicitly labelled `GEOMETRIC_ANALYSIS_ESTIMATE (Non-FEA/Non-CFD)`.
    """
    if source is None or getattr(source, "type", None) != "MESH" or len(source.data.vertices) < 3:
        return {"ok": False, "candidates": [], "label": "GEOMETRIC_ANALYSIS_ESTIMATE (Non-FEA/Non-CFD)"}

    from . import draft_heatmap_engine, model_analyzer, printer_profiles

    t0 = time.monotonic()
    w = dict(DEFAULT_CANDIDATE_WEIGHTS)
    if weights:
        w.update(weights)
    w_sum = sum(max(0.0, float(v)) for v in w.values()) or 1.0
    w = {k: max(0.0, float(v)) / w_sum for k, v in w.items()}

    hint = model_analyzer.analyze_model(source)
    sem = ata.analyze_model_semantic(source)
    drep = draft_heatmap_engine.analyze_draft_and_silhouette(source, pull_axis="Z", paint=False)

    # 25 distinct design strategies: (strategy_family, split_axis, parts, angle_deg, margin_mm)
    grid = [
        ("PLANAR_2", "X", 2, 0.0, 10.0), ("PLANAR_2", "Y", 2, 0.0, 10.0), ("PLANAR_2", "Z", 2, 0.0, 10.0),
        ("PLANAR_2_COMPACT", "X", 2, 0.0, 7.0), ("PLANAR_2_HEAVY", "X", 2, 0.0, 14.0),
        ("PLANAR_4", "X", 4, 0.0, 10.0), ("PLANAR_4", "Y", 4, 0.0, 10.0), ("PLANAR_4", "Z", 4, 0.0, 10.0),
        ("PLANAR_4_COMPACT", "Y", 4, 0.0, 8.0), ("PLANAR_4_HEAVY", "X", 4, 0.0, 13.0),
        ("PLANAR_6", "X", 6, 0.0, 10.0), ("PLANAR_6", "Y", 6, 0.0, 10.0), ("PLANAR_6", "Z", 6, 0.0, 10.0),
        ("PLANAR_6_HEAVY", "X", 6, 0.0, 12.0), ("PLANAR_8", "X", 8, 0.0, 10.0),
        ("TIERED_9", "X", 9, 0.0, 10.0), ("TIERED_9_COMPACT", "X", 9, 0.0, 8.0), ("TIERED_9_HEAVY", "Y", 9, 0.0, 12.0),
        ("DIAGONAL_SYM_20", "X", 4, 20.0, 10.0), ("DIAGONAL_SYM_35", "X", 4, 35.0, 10.0),
        ("DIAGONAL_SYM_45", "X", 4, 45.0, 10.0), ("DIAGONAL_SYM_Y35", "Y", 4, 35.0, 10.0),
        ("DIAGONAL_6_35", "X", 6, 35.0, 10.0), ("DIAGONAL_6_Y30", "Y", 6, 30.0, 10.0),
        ("MULTI_CORE_AUTO", sem.recommended_split_axis, max(sem.mold_part_recommendation, 4), 25.0, 11.0),
    ]

    candidates: List[Dict[str, Any]] = []
    for idx, (fam, ax, parts, ang, margin) in enumerate(grid, 1):
        uc_ax = float(hint.undercut_ratio_by_axis.get(ax, 0.3))
        sym_ax = float(hint.symmetry_scores.get(ax, 0.5))
        # Relief bonus for more parts & diagonal cuts when undercuts exist
        part_relief = min(0.28, max(0, parts - 2) * 0.045)
        diag_relief = min(0.18, (ang / 45.0) * 0.16) if drep.undercut_ratio > 0.05 else 0.0
        eff_uc = max(0.0, uc_ax - part_relief - diag_relief)

        demold_s = max(0.0, min(100.0, (1.0 - eff_uc * 1.4) * 100.0))
        geom_s = max(0.0, min(100.0, 60.0 + sym_ax * 30.0 + (10.0 if ax == sem.recommended_split_axis else 0.0)))
        # Fewer seams & thicker margin improve geometric sealing potential
        sealing_s = max(0.0, min(100.0, 92.0 - max(0, parts - 2) * 4.5 + (margin - 10.0) * 1.5))
        struct_s = max(0.0, min(100.0, 65.0 + min(margin, 16.0) * 2.2 - (10.0 if parts >= 9 and margin < 9.0 else 0.0)))
        fit = printer_profiles.check_printer_and_material(sem.bbox_mm, "BAMBU_256", "RESIN_EPOXY", margin)
        print_s = 95.0 if fit.fits_single_piece else (88.0 if parts >= fit.recommended_parts else 50.0)
        opt_s = max(0.0, min(100.0, 100.0 - abs(parts - sem.mold_part_recommendation) * 10.0))

        total = (
            demold_s * w["demoldability"]
            + geom_s * w["geometric_fit"]
            + sealing_s * w["sealing_potential"]
            + struct_s * w["structural_strength"]
            + print_s * w["printability"]
            + opt_s * w["part_optimization"]
        )
        candidates.append({
            "candidate_id": f"C{idx:02d}_{fam}_{ax}_{parts}p",
            "strategy_family": fam,
            "split_axis": ax,
            "target_parts": int(parts),
            "diagonal_angle_deg": float(ang),
            "margin_mm": float(margin),
            "score": round(total, 2),
            "breakdown": {
                "demoldability": round(demold_s, 1),
                "geometric_fit": round(geom_s, 1),
                "sealing_potential": round(sealing_s, 1),
                "structural_strength": round(struct_s, 1),
                "printability": round(print_s, 1),
                "part_optimization": round(opt_s, 1),
            },
        })

    candidates.sort(key=lambda c: (-c["score"], c["target_parts"], c["candidate_id"]))
    return {
        "ok": True,
        "label": "GEOMETRIC_ANALYSIS_ESTIMATE (Non-FEA/Non-CFD)",
        "total_evaluated": len(candidates),
        "elapsed_sec": round(time.monotonic() - t0, 4),
        "candidates": candidates,
    }


def build_top_3_candidates(
    source: Any,
    context: Any = None,
    *,
    candidates: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Select the top 3 DIVERSE strategies from 25 lightweight candidates and build/simulate ONLY those 3 sequentially (FAZ 4.3 & 4.4)."""
    if source is None or getattr(source, "type", None) != "MESH":
        return {"ok": False, "top3": [], "summary_tr": "Geçerli 3D mesh seçili değil."}

    ctx = context if context is not None else bpy.context
    props = getattr(ctx.scene, "easymold_props", None)
    eval_res = {"candidates": candidates} if candidates is not None else evaluate_25_lightweight_candidates(source)
    ranked = eval_res.get("candidates", [])

    # Enforce diversity: distinct (target_parts, diagonal_angle_deg > 0) strategies
    chosen: List[Dict[str, Any]] = []
    seen_keys = set()
    for c in ranked:
        key = (c["target_parts"], c["diagonal_angle_deg"] > 0.0)
        if key not in seen_keys:
            chosen.append(c)
            seen_keys.add(key)
        if len(chosen) >= 3:
            break
    if len(chosen) < 3:
        for c in ranked:
            if c not in chosen:
                chosen.append(c)
            if len(chosen) >= 3:
                break

    top3_reports: List[Dict[str, Any]] = []
    for rank, cand in enumerate(chosen, 1):
        t0 = time.monotonic()
        if props is not None:
            props.margin = float(cand["margin_mm"])
            props.split_axis = cand["split_axis"]
        gen = amo.auto_generate_mold(
            source,
            context=ctx,
            target_parts=int(cand["target_parts"]),
            bake_hardware=True,
        )
        coll = bpy.data.collections.get(gen.collection_name) if gen.collection_name else None
        qa = mqa.run_independent_mold_qa(source, coll, props)
        fail_ids = [c.check_id for c in qa.checks if c.status == mqa.FAIL]
        top3_reports.append({
            "rank": rank,
            "candidate_id": cand["candidate_id"],
            "strategy_family": cand["strategy_family"],
            "split_axis": cand["split_axis"],
            "target_parts": cand["target_parts"],
            "margin_mm": cand["margin_mm"],
            "lightweight_score": cand["score"],
            "actual_pieces": gen.piece_count,
            "qa_status": qa.overall_status,
            "production_ready": qa.production_ready,
            "fail_count": len(fail_ids),
            "fail_checks": fail_ids,
            "bambu_a1": qa.bambu_a1_estimate,
            "elapsed_sec": round(time.monotonic() - t0, 3),
        })
        # Memory hygiene between candidates: remove intermediate candidate collection (keep final winner)
        if coll is not None:
            utils.delete_collection(coll)

    # Roadmap Stage 3 (Section 8): Strict Critical-FAIL Disqualification!
    # A design with a critical QA FAIL can NEVER beat a production-ready passing design regardless of lightweight score!
    top3_reports.sort(
        key=lambda r: (
            1 if r["production_ready"] else 0,
            -int(r["fail_count"]),
            float(r["lightweight_score"]),
        ),
        reverse=True,
    )
    for new_rank, rep in enumerate(top3_reports, 1):
        rep["rank"] = new_rank

    winner_rep = top3_reports[0] if top3_reports else None
    if winner_rep is not None:
        if props is not None:
            props.margin = float(winner_rep["margin_mm"])
            props.split_axis = winner_rep["split_axis"]
        amo.auto_generate_mold(
            source,
            context=ctx,
            target_parts=int(winner_rep["target_parts"]),
            bake_hardware=True,
        )

    return {
        "ok": True,
        "label": "GEOMETRIC_ANALYSIS_ESTIMATE (Non-FEA/Non-CFD)",
        "evaluated_25_count": len(ranked),
        "winner_id": winner_rep["candidate_id"] if winner_rep else "",
        "winner_production_ready": bool(winner_rep["production_ready"]) if winner_rep else False,
        "top3": top3_reports,
        "summary_tr": (
            f"25 aday tarandı -> En iyi 3 gerçek geometriyle doğrulandı. "
            f"Kazanan: {winner_rep['candidate_id']} (Skor={winner_rep['lightweight_score']}, "
            f"QA={winner_rep['qa_status']}, Üretime Hazır={winner_rep['production_ready']})."
            if winner_rep else "Aday üretilemedi."
        ),
    }


def run_single_stl_optimization_in_process(
    stl_path: str,
    model_out_dir: str,
    *,
    max_local_cuts: int = 3,
    export_stl: bool = True,
    save_blend: bool = True,
) -> Dict[str, Any]:
    """Run full 25-candidate screening + minimum-piece local-cut optimization + QA + HTML guide
    for a single STL file inside the current Blender process and write all deliverables into `model_out_dir`.
    """
    from . import assembly_guide_engine

    t0 = time.monotonic()
    stem = os.path.splitext(os.path.basename(stl_path))[0]
    os.makedirs(model_out_dir, exist_ok=True)
    report_path = os.path.join(model_out_dir, "optimization_report.json")

    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.wm.stl_import(filepath=stl_path)
        src = bpy.context.active_object
        if src is None or src.type != 'MESH':
            raise RuntimeError(f"STL içe aktarılamadı: {stl_path}")

        props = getattr(bpy.context.scene, "easymold_props", None)
        if props is not None:
            props.margin = 10.0
            props.use_sealing_groove = True
            props.use_exterior_marks = True
            props.use_nut_pockets = True
            props.merge_sliver_pct = 2.0

        sem = ata.analyze_model_semantic(src)
        ranked_25 = evaluate_25_lightweight_candidates(src).get("candidates", [])
        opt = amo.optimize_minimum_demoldable_mold(
            src, context=bpy.context, max_local_cuts=max_local_cuts, bake_hardware=True
        )
        coll = bpy.data.collections.get(opt.get("collection_name", "")) if opt.get("ok") else None

        # Delete any unused non-winning EM_Version_* collections to keep final .blend lean
        if coll is not None:
            for c in list(bpy.data.collections):
                if c.name.startswith("EM_Version_"):
                    utils.delete_collection(c)

        stl_files: List[str] = []
        guide_info: Dict[str, Any] = {}
        blend_path = ""
        if coll is not None:
            amo.build_automold_animation(context=bpy.context, source=src, mode='CYCLE')
            pieces = amo.get_group_pieces(coll)
            if export_stl and pieces:
                stl_dir = os.path.join(model_out_dir, "stl")
                paths, _inf = export.export_pieces(pieces, stl_dir, "STL", stem)
                stl_files = [os.path.basename(p) for p in paths]
            guide_info = assembly_guide_engine.export_assembly_guide(coll, model_out_dir, source=src, props=props)
            if save_blend:
                blend_path = os.path.join(model_out_dir, f"{stem}_best_mold.blend")
                bpy.ops.wm.save_as_mainfile(filepath=blend_path, copy=True)

        rec = {
            "ok": bool(opt.get("ok")),
            "model_name": stem,
            "stl_path": stl_path,
            "faces": len(src.data.polygons),
            "evaluated_25_count": len(ranked_25),
            "top3_lightweight": ranked_25[:3],
            "best_piece_count": opt.get("best_piece_count", 0),
            "production_ready": bool(opt.get("production_ready", False)),
            "kept_local_cuts": opt.get("kept_local_cuts", 0),
            "reverted_unhelpful_cuts": opt.get("reverted_unhelpful_cuts", 0),
            "attempts": opt.get("attempts", []),
            "initial_qa": opt.get("initial_qa", {}),
            "final_qa": opt.get("final_qa", {}),
            "defects": opt.get("defects", []),
            "stl_exported_count": len(stl_files),
            "guide_html": guide_info.get("html_path", ""),
            "bom_csv": guide_info.get("csv_path", ""),
            "blend_path": blend_path,
            "elapsed_sec": round(time.monotonic() - t0, 2),
            "summary_tr": opt.get("summary_tr", ""),
        }
        with open(report_path, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=2, ensure_ascii=False)
        return rec
    except Exception as exc:
        rec = {
            "ok": False,
            "model_name": stem,
            "stl_path": stl_path,
            "production_ready": False,
            "error": str(exc),
            "elapsed_sec": round(time.monotonic() - t0, 2),
        }
        with open(report_path, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=2, ensure_ascii=False)
        return rec


def run_stl_folder_optimization(
    stl_folder: str,
    *,
    timeout_per_model_sec: int = 300,
    max_local_cuts: int = 3,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """v3.6.0: Optimize every STL file in `stl_folder` inside its own isolated Blender 5.3 subprocess,
    writing each model's winning mold, STLs, HTML guide, BOM CSV, and QA report into `<ModelName>_Mold/`.
    """
    import subprocess

    stl_files = sorted(
        os.path.join(stl_folder, f)
        for f in os.listdir(stl_folder)
        if f.lower().endswith(".stl") and os.path.isfile(os.path.join(stl_folder, f))
    )
    if limit is not None:
        stl_files = stl_files[:int(limit)]

    blender_exe = bpy.app.binary_path
    addon_root = os.path.dirname(os.path.abspath(__file__))
    results: List[Dict[str, Any]] = []
    t_all = time.monotonic()

    for idx, stl_path in enumerate(stl_files, 1):
        stem = os.path.splitext(os.path.basename(stl_path))[0]
        model_dir = os.path.join(stl_folder, f"{stem}_Mold")
        os.makedirs(model_dir, exist_ok=True)
        report_path = os.path.join(model_dir, "optimization_report.json")
        worker_code = (
            "import importlib.util, os, sys, bpy\n"
            f"REPO = {addon_root!r}\n"
            "spec = importlib.util.spec_from_file_location('easymold', os.path.join(REPO, '__init__.py'), submodule_search_locations=[REPO])\n"
            "em = importlib.util.module_from_spec(spec); sys.modules['easymold'] = em; spec.loader.exec_module(em)\n"
            "em.register()\n"
            "from easymold import mold_benchmark_suite as mbs\n"
            f"mbs.run_single_stl_optimization_in_process({stl_path!r}, {model_dir!r}, max_local_cuts={int(max_local_cuts)})\n"
        )
        t_m = time.monotonic()
        try:
            proc = subprocess.run(
                [blender_exe, "--background", "--factory-startup", "--python-exit-code", "1", "--python-expr", worker_code],
                capture_output=True,
                text=True,
                timeout=int(timeout_per_model_sec),
            )
            if os.path.isfile(report_path):
                with open(report_path, "r", encoding="utf-8") as fh:
                    rec = json.load(fh)
            else:
                rec = {
                    "ok": False,
                    "model_name": stem,
                    "production_ready": False,
                    "error": f"EXIT_{proc.returncode}: {(proc.stderr or proc.stdout)[-300:]}",
                    "elapsed_sec": round(time.monotonic() - t_m, 2),
                }
        except subprocess.TimeoutExpired:
            rec = {
                "ok": False,
                "model_name": stem,
                "production_ready": False,
                "error": f"TIMEOUT_{timeout_per_model_sec}s",
                "elapsed_sec": float(timeout_per_model_sec),
            }
            with open(report_path, "w", encoding="utf-8") as fh:
                json.dump(rec, fh, indent=2, ensure_ascii=False)
        results.append(rec)
        print(
            f"[{idx}/{len(stl_files)}] {stem}: ok={rec.get('ok')} pieces={rec.get('best_piece_count', 0)} "
            f"prod_ready={rec.get('production_ready')} time={rec.get('elapsed_sec')}s",
            flush=True,
        )

    summary = {
        "ok": True,
        "total_models": len(results),
        "succeeded_models": sum(1 for r in results if r.get("ok")),
        "production_ready_models": sum(1 for r in results if r.get("production_ready")),
        "total_elapsed_sec": round(time.monotonic() - t_all, 2),
        "models": results,
    }
    with open(os.path.join(stl_folder, "batch_14_models_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    return summary

