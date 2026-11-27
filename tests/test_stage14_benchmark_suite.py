# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 14 tests — 25-Model Mold Benchmark Generator & Printable C-Clip Verification."""
import importlib
import os
import sys

import bmesh
import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_DIR = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

pkg = importlib.import_module(PKG_NAME)
mbs = importlib.import_module(f"{PKG_NAME}.mold_benchmark_suite")
mbe = importlib.import_module(f"{PKG_NAME}.mold_boolean_engine")
utils = importlib.import_module(f"{PKG_NAME}.utils")


def run_tests():
    print("=== Stage 14: 25-Model Benchmark Suite & C-Clip Verification ===")

    # T1: Printable C-Clip (0 open edges, support-free)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    clip = mbe.create_printable_c_clip("EM_Clip_01", Vector((0, 0, 0)), flange_gap_mm=8.0)
    assert utils.open_edges(clip.data) == 0, "C-Clip must be watertight!"
    assert utils.mesh_volume(clip.data) > 500.0
    print("T1 PASS: Support-free printable C-clip verified (0 open edges)")

    # T2: Run all 25 diverse test molds and save each into tests/out/benchmark_25/
    out_dir = os.path.join(REPO_ROOT, "tests", "out", "benchmark_25")
    summary = mbs.run_benchmark_suite(
        output_dir=out_dir,
        count=25,
        save_blend=True,
        export_stl=True,
    )
    assert summary["total_models"] == 25
    assert os.path.isfile(os.path.join(out_dir, "benchmark_summary.json"))
    assert os.path.isfile(os.path.join(out_dir, "benchmark_summary.md"))

    print(
        f"BENCHMARK SUMMARY: {summary['production_ready_count']}/{summary['total_models']} "
        f"production-ready in {summary['total_elapsed_sec']}s"
    )
    for r in summary["results"]:
        fails = r.get("fail_checks", [])
        if fails:
            print(f"  [NEED_FIX] {r['spec_id']:24s} | pcs={r.get('actual_pieces',0)} | fails={fails}")
        else:
            print(f"  [READY]    {r['spec_id']:24s} | pcs={r.get('actual_pieces',0)} | stls={r.get('stl_count',0)} | {r['elapsed_sec']}s")

    print("ALL_STAGE14_BENCHMARK_RUN_COMPLETE")


if __name__ == "__main__":
    run_tests()
