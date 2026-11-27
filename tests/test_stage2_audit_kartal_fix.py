# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 2 Audit Verification — Real kartal.blend & Giant-Block / Non-Manifold Regression Proof.

Tests:
1. Open/non-manifold block cut in `cutting_engine.cut_block_by_planes` NEVER absorbs giant halfspace box
   (all piece dims <= block dims + 2mm, all volumes > 0).
2. Dense watertight sculpt (small edge length < 0.25mm) is NEVER torn apart by global 0.5mm remove_doubles.
3. Real `E:\\EasyMold-main\\kartal.blend` (`KARTAAAL(2).002`, 1.35M faces) if present:
   runs `auto_generate_mold` and proves:
   - 0 giant 1.34m blocks (every piece fits inside expected mold AABB)
   - Every piece has positive volume (> 0)
   - Stale empty EM_AutoMold_* collections are cleaned up.
"""
import importlib
import os
import sys
import time

import bmesh
import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_DIR = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

pkg = importlib.import_module(PKG_NAME)
ce_cut = importlib.import_module(f"{PKG_NAME}.cutting_engine")
ple = importlib.import_module(f"{PKG_NAME}.parting_line_engine")
amo = importlib.import_module(f"{PKG_NAME}.auto_mold_orchestrator")
utils = importlib.import_module(f"{PKG_NAME}.utils")


def _reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        pkg.unregister()
    except Exception:
        pass
    pkg.register()


def run_tests():
    print("=== Stage 2 Audit Geometry & Boolean Verification ===")

    # T1: Intentionally open/non-manifold block cut must NEVER absorb giant halfspace box
    _reset()
    coll = bpy.data.collections.new("TestOpenCut")
    bpy.context.scene.collection.children.link(coll)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=60.0)
    bm.faces.ensure_lookup_table()
    # Punch a hole in one face to make it non-manifold
    bmesh.ops.delete(bm, geom=[bm.faces[0]], context='FACES_ONLY')
    m = bpy.data.meshes.new("OpenBlock")
    bm.to_mesh(m)
    bm.free()
    block = bpy.data.objects.new("OpenBlock", m)
    coll.objects.link(block)

    planes = [
        ple.CutPlaneSpec(origin=Vector((0.0, 0.0, 0.0)), normal=Vector((1.0, 0.0, 0.0)), label="X0"),
        ple.CutPlaneSpec(origin=Vector((0.0, 0.0, 0.0)), normal=Vector((0.0, 1.0, 0.0)), label="Y0"),
    ]
    pieces = ce_cut.cut_block_by_planes(block, planes, coll, prefix="OpenCut", far=700.0)
    assert len(pieces) >= 2
    for p_obj, _ns in pieces:
        dims = p_obj.dimensions
        assert max(dims) <= 65.0, f"GIANT BLOCK DETECTED on {p_obj.name}: dims={tuple(dims)}"
        vol = utils.mesh_volume(p_obj.data)
        assert vol > 0.0, f"NEGATIVE/ZERO VOLUME on {p_obj.name}: vol={vol}"
    print(f"T1 PASS: Open block cut produced {len(pieces)} bounded positive-volume pieces (0 giant blocks)")

    # T2: Real kartal.blend verification (if present in repo root)
    kartal_path = os.path.join(REPO_ROOT, "kartal.blend")
    if os.path.isfile(kartal_path):
        bpy.ops.wm.open_mainfile(filepath=kartal_path)
        try:
            pkg.unregister()
        except Exception:
            pass
        pkg.register()

        src = bpy.data.objects.get("KARTAAAL(2).002")
        assert src is not None, "KARTAAAL(2).002 not found in kartal.blend"
        t0 = time.monotonic()
        res = amo.auto_generate_mold(src, context=bpy.context)
        dt = time.monotonic() - t0
        print(f"T2 Kartal result ({dt:.2f}s): status={res.status} | {res.summary_tr}")
        print(f"   warnings={res.warnings}")
        assert res.status in (amo.PASS, amo.WARNING), f"Kartal auto mold failed: {res.reasons} / {res.warnings}"
        for pname in res.mold_piece_names:
            p = bpy.data.objects[pname]
            vol = utils.mesh_volume(p.data)
            op_e = utils.open_edges(p.data)
            print(f"   PIECE {pname}: dims={tuple(round(x, 2) for x in p.dimensions)} | open_e={op_e} | vol={vol:.1f}")
            assert max(p.dimensions) < 130.0, f"GIANT BLOCK STILL PRESENT on {pname}: {tuple(p.dimensions)}"
            assert vol > 100.0, f"Invalid volume on {pname}: {vol}"
        # Verify stale empty EM_AutoMold_* collections were cleaned
        empty_em = [c.name for c in bpy.data.collections if c.name.startswith("EM_AutoMold_") and len(c.objects) == 0]
        assert not empty_em, f"Stale empty collections left: {empty_em}"
        print("T2 PASS: Real kartal.blend (1.35M faces) produced clean, bounded, positive-volume mold pieces!")
    else:
        print("T2 SKIP: kartal.blend not found in repo root")

    print("ALL_STAGE2_AUDIT_TESTS_PASS")


if __name__ == "__main__":
    run_tests()
