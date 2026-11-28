# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 33 (v3.4.0) Test Suite:
- T1: True Geometric Boolean UNION of selected pieces (manifold, 0 open edges).
- T2: Tongue-Groove interlock along mating seam (manifold, 0 open edges).
- T3: Dovetail mechanical lock along mating seam (manifold, 0 open edges).
- T4: Glue Channel + clearance along mating seam (manifold, 0 open edges).
"""
import importlib.util
import os
import sys

import bmesh
import bpy

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "easymold", os.path.join(REPO, "__init__.py"), submodule_search_locations=[REPO]
)
easymold = importlib.util.module_from_spec(spec)
sys.modules["easymold"] = easymold
spec.loader.exec_module(easymold)

from easymold import symmetric_cut_engine as sce, utils  # noqa: E402

easymold.register()


def _make_touching_pair():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not hasattr(bpy.context.scene, "easymold_props"):
        easymold.register()
    objs = []
    for name, cx in (("Part_A", -10.0), ("Part_B", 10.0)):
        m = bpy.data.meshes.new(name)
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=20.0)
        for v in bm.verts:
            v.co.x += cx
        bm.to_mesh(m)
        bm.free()
        o = bpy.data.objects.new(name, m)
        bpy.context.scene.collection.objects.link(o)
        objs.append(o)
    return objs[0], objs[1]


# T1: True Boolean UNION
a, b = _make_touching_pair()
r1 = sce.join_selected_mold_pieces([a, b], mode="UNION")
assert r1["ok"] and r1["open_edges"] == 0, f"T1 UNION failed: {r1}"
assert utils.mesh_volume(a.data) > 15500.0, f"Expected merged volume ~16000, got {utils.mesh_volume(a.data)}"
print(f"  PASS T1: {r1['summary_tr']}")

# T2: Tongue-Groove
a, b = _make_touching_pair()
va0, vb0 = utils.mesh_volume(a.data), utils.mesh_volume(b.data)
r2 = sce.join_selected_mold_pieces([a, b], mode="TONGUE_GROOVE", glue_clearance_mm=0.25)
assert r2["ok"] and r2["open_edges"] == 0, f"T2 TONGUE_GROOVE failed: {r2}"
assert utils.mesh_volume(a.data) > va0 and utils.mesh_volume(b.data) < vb0
print(f"  PASS T2: {r2['summary_tr']}")

# T3: Dovetail
a, b = _make_touching_pair()
va0, vb0 = utils.mesh_volume(a.data), utils.mesh_volume(b.data)
r3 = sce.join_selected_mold_pieces([a, b], mode="DOVETAIL", glue_clearance_mm=0.25)
assert r3["ok"] and r3["open_edges"] == 0, f"T3 DOVETAIL failed: {r3}"
assert utils.mesh_volume(a.data) > va0 and utils.mesh_volume(b.data) < vb0
print(f"  PASS T3: {r3['summary_tr']}")

# T4: Glue Channel
a, b = _make_touching_pair()
va0, vb0 = utils.mesh_volume(a.data), utils.mesh_volume(b.data)
r4 = sce.join_selected_mold_pieces([a, b], mode="GLUE_CHANNEL", glue_clearance_mm=0.30)
assert r4["ok"] and r4["open_edges"] == 0, f"T4 GLUE_CHANNEL failed: {r4}"
assert utils.mesh_volume(a.data) < va0 and utils.mesh_volume(b.data) < vb0
print(f"  PASS T4: {r4['summary_tr']}")

print("\nSTAGE 33 (v3.4.0) GEOMETRIC UNION + INTERLOCKS + GLUE CHANNEL: ALL 4 TESTS PASSED!")
