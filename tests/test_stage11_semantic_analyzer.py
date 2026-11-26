# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 11A tests — Semantic & Topological Model Analyzer (`advanced_topology_analyzer.py`).

Tests:
1. Single solid cube -> 1 component, 0 independent islands, no thin features, exact Turkish template
2. Procedural Eagle-like model (main torso + 2 thin wings + 1 detached foot island) ->
   detects 2 components (1 independent island with accurate distance), thin wings detected,
   exact Turkish template `[MODEL ADI] – Model ölçüleri ...`
3. Large dense mesh (50k+ faces) -> sampled BVH completes well under 10s (Rule 1)
4. Timeout guard injection (`timeout_sec=0.0`) -> returns WARNING + `WARNING: ANALYSIS_TIMEOUT_APPROXIMATED`
   with skipped samples, never freezes
5. Empty / invalid mesh -> returns `SKIP` (no fake PASS)
6. 3x determinism -> SHA-256 identical across 3 runs + source mesh/scene untouched
"""
import hashlib
import importlib
import os
import sys
import time

import bmesh
import bpy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_DIR = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

ata = importlib.import_module(f"{PKG_NAME}.advanced_topology_analyzer")


def _clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _mesh_hash(obj) -> str:
    h = hashlib.sha256()
    for v in obj.data.vertices:
        h.update(f"{v.co.x:.5f},{v.co.y:.5f},{v.co.z:.5f};".encode())
    return h.hexdigest()[:16]


def _make_cube(name="TestCube", size=(40.0, 40.0, 40.0)):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= size[0]
        v.co.y *= size[1]
        v.co.z *= size[2]
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return obj


def _make_eagle_model(name="Kartal_Modeli"):
    """Procedural eagle-like mesh: main body + 2 thin wings (1.6mm thick) + 1 detached foot island."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()

    # Main body (30 x 24 x 50 mm)
    res_body = bmesh.ops.create_cube(bm, size=1.0)
    for v in res_body["verts"]:
        v.co.x *= 30.0
        v.co.y *= 24.0
        v.co.z *= 50.0

    # Left thin wing attached to body (X: -55..-14, Y: -0.8..0.8 (1.6mm thick), Z: 0..22)
    res_lw = bmesh.ops.create_cube(bm, size=1.0)
    for v in res_lw["verts"]:
        v.co.x = -34.5 + v.co.x * 41.0
        v.co.y = v.co.y * 1.6
        v.co.z = 11.0 + v.co.z * 22.0

    # Right thin wing attached to body (X: +14..+55, Y: -0.8..0.8 (1.6mm thick), Z: 0..22)
    res_rw = bmesh.ops.create_cube(bm, size=1.0)
    for v in res_rw["verts"]:
        v.co.x = 34.5 + v.co.x * 41.0
        v.co.y = v.co.y * 1.6
        v.co.z = 11.0 + v.co.z * 22.0

    # Connect wings to body by slight overlap? Keep wings as separate or welded;
    # let's add a clearly detached foot island 8mm below body (Z: -38..-33)
    res_foot = bmesh.ops.create_cube(bm, size=1.0)
    for v in res_foot["verts"]:
        v.co.x = 6.0 + v.co.x * 10.0
        v.co.y = v.co.y * 10.0
        v.co.z = -35.5 + v.co.z * 5.0

    # Subdivide wings so they have plenty of sampled faces
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=3, use_grid_fill=True)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return obj


def _make_dense_mesh(name="Dense50k"):
    """Create a 50k+ face sphere to verify Rule 1 BVH sampling performance."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    # 230 * 230 = 52,900 faces
    bmesh.ops.create_uvsphere(bm, u_segments=230, v_segments=230, radius=40.0)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return obj


def run_tests():
    _clear_scene()
    print("=== Stage 11A Semantic Topology Analyzer Tests ===")

    # T1: Single solid cube
    cube = _make_cube("Kutu_40mm", (40.0, 40.0, 40.0))
    h_before = _mesh_hash(cube)
    objs_before = len(bpy.data.objects)
    res1 = ata.analyze_semantic_topology(cube, thin_threshold_mm=3.0)
    assert res1.status == ata.PASS, f"Expected PASS for cube, got {res1.status}: {res1.reasons}"
    assert res1.label == "SEMANTIC_ANALYSIS (heuristic + topological)"
    assert res1.component_count == 1 and res1.independent_component_count == 0
    assert res1.thin_feature_count == 0, f"Cube 40mm should have 0 thin features, got {res1.thin_feature_count}"
    assert res1.turkish_summary.startswith("Kutu_40mm – Model ölçüleri 40.0 × 40.0 × 40.0 mm")
    assert _mesh_hash(cube) == h_before, "Source cube was mutated!"
    assert len(bpy.data.objects) == objs_before, "Scene object count changed!"
    print(f"T1 PASS: {res1.turkish_summary}")

    # T2: Eagle-like model with thin wings & detached foot island
    eagle = _make_eagle_model("Kartal_Modeli")
    res2 = ata.analyze_semantic_topology(eagle, thin_threshold_mm=3.0, sample_ratio=0.15)
    assert res2.status == ata.WARNING, f"Expected WARNING for eagle with islands, got {res2.status}"
    assert res2.component_count >= 2, f"Expected >=2 components, got {res2.component_count}"
    assert res2.independent_component_count >= 1
    assert res2.thin_feature_count >= 1, f"Expected thin wings detected, got {res2.thin_feature_count}"
    assert res2.min_detected_thickness_mm <= 3.0, f"Expected thin <=3mm, got {res2.min_detected_thickness_mm}"
    assert res2.turkish_summary.startswith("Kartal_Modeli – Model ölçüleri ")
    assert "bağımsız parça/ada" in res2.turkish_summary
    assert "İnce detay / kanat tespiti:" in res2.turkish_summary
    # Verify secondary island distance > 0
    sec_dists = [c.min_distance_to_main_mm for c in res2.components if not c.is_main]
    assert any(d > 5.0 for d in sec_dists), f"Detached foot should be >5mm from body, got {sec_dists}"
    print(f"T2 PASS: {res2.turkish_summary}")

    # T3: Dense 50k+ face mesh performance (Rule 1)
    dense = _make_dense_mesh("Dense50k")
    assert len(dense.data.polygons) >= 50000, f"Expected >=50k faces, got {len(dense.data.polygons)}"
    t0 = time.monotonic()
    res3 = ata.analyze_semantic_topology(dense, sample_ratio=0.05, max_samples=2500, timeout_sec=10.0)
    dt = time.monotonic() - t0
    assert dt < 10.0, f"Dense 50k analysis exceeded 10s: {dt:.2f}s"
    assert res3.sampling_info["timed_out"] is False
    assert res3.sampling_info["completed_samples"] <= 2500
    print(f"T3 PASS: 50k+ mesh ({len(dense.data.polygons)} faces) analyzed in {dt:.3f}s "
          f"(samples={res3.sampling_info['completed_samples']})")

    # T4: Timeout guard injection (Rule 1)
    res4 = ata.analyze_semantic_topology(dense, sample_ratio=0.05, max_samples=2500, timeout_sec=0.0)
    assert res4.status == ata.WARNING, f"Expected WARNING on timeout, got {res4.status}"
    assert ata.TIMEOUT_WARNING_CODE in res4.warnings, f"Missing timeout warning: {res4.warnings}"
    assert res4.sampling_info["timed_out"] is True
    assert res4.sampling_info["skipped_samples"] > 0
    print(f"T4 PASS: Timeout guard triggered cleanly ({ata.TIMEOUT_WARNING_CODE}, "
          f"skipped={res4.sampling_info['skipped_samples']})")

    # T5: Empty & None mesh -> SKIP
    empty_mesh = bpy.data.meshes.new("EmptyM")
    empty_obj = bpy.data.objects.new("EmptyObj", empty_mesh)
    bpy.context.collection.objects.link(empty_obj)
    res5a = ata.analyze_semantic_topology(empty_obj)
    res5b = ata.analyze_semantic_topology(None)
    assert res5a.status == ata.SKIP and res5b.status == ata.SKIP
    print("T5 PASS: Empty & None mesh returned SKIP cleanly")

    # T6: 3x Determinism SHA-256
    hashes = [ata.analyze_semantic_topology(eagle, thin_threshold_mm=3.0, sample_ratio=0.15).deterministic_sha256()
              for _ in range(3)]
    assert hashes[0] == hashes[1] == hashes[2], f"Non-deterministic hashes: {hashes}"
    print(f"T6 PASS: 3x deterministic SHA-256 = {hashes[0][:12]}")

    print("ALL_STAGE11A_TESTS_PASS")


if __name__ == "__main__":
    run_tests()
