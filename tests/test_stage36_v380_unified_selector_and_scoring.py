# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 36 (v3.8.0) Test Suite:
- T1: Scoring Engine guarantees a demoldable 12-piece mold ALWAYS outscores a locked 2-piece mold!
- T2: Auto-Mold Orchestrator selects higher-part strategy automatically on locked spring/curved geometry
      instead of blindly picking V1_MINIMAL!
"""
import importlib.util
import math
import os
import sys

import bmesh
import bpy
from mathutils import Vector

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "easymold", os.path.join(REPO, "__init__.py"), submodule_search_locations=[REPO]
)
easymold = importlib.util.module_from_spec(spec)
sys.modules["easymold"] = easymold
spec.loader.exec_module(easymold)

from easymold import auto_mold_orchestrator as amo, scoring_engine as se  # noqa: E402

easymold.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
if not hasattr(bpy.context.scene, "easymold_props"):
    easymold.register()

# T1: Locked 2-piece vs Demoldable 12-piece -> 12-piece MUST WIN!
locked_2 = {
    "variant_id": "V1_LOCKED_2PC",
    "strategy": "MINIMAL",
    "status": "FAIL",
    "actual_pieces": 2,
    "demold_status": "FAIL",
    "fastening_status": "PASS",
    "wall_status": "PASS",
    "stage7_status": "PASS",
    "gate_status": "PASS",
    "metrics": {"total_volume_mm3": 40000.0, "all_manifold": True, "sealing_score": 90.0, "leak_risk_score": 10.0},
}
good_12 = {
    "variant_id": "V3_DEMOLDABLE_12PC",
    "strategy": "SAFETY",
    "status": "PASS",
    "actual_pieces": 12,
    "demold_status": "PASS",
    "fastening_status": "PASS",
    "wall_status": "PASS",
    "stage7_status": "PASS",
    "gate_status": "PASS",
    "metrics": {"total_volume_mm3": 46000.0, "all_manifold": True, "sealing_score": 85.0, "leak_risk_score": 15.0},
}
srep = se.score_variants([locked_2, good_12])
assert srep.winner_id == "V3_DEMOLDABLE_12PC", f"T1 FAIL: Locked 2-piece beat demoldable 12-piece! winner={srep.winner_id}"
sc_map = {s.variant_id: s.final_score for s in srep.scores}
assert sc_map["V3_DEMOLDABLE_12PC"] > sc_map["V1_LOCKED_2PC"] + 15.0, f"T1 FAIL: Margin too small: {sc_map}"
print(f"  PASS T1: Demoldable 12-piece ({sc_map['V3_DEMOLDABLE_12PC']:.1f}) strictly beat locked 2-piece ({sc_map['V1_LOCKED_2PC']:.1f})!")

# T2: Auto-Mold Orchestrator logs accessibility-guided selection (not blind first-variant!)
m = bpy.data.meshes.new("TorusLock")
bm = bmesh.new()
# Build closed ring/torus (clear internal lock)
n_maj, n_min = 24, 12
R, r = 14.0, 4.0
rings = []
for i in range(n_maj):
    th = (i / float(n_maj)) * 2.0 * math.pi
    c = Vector((R * math.cos(th), R * math.sin(th), 0.0))
    rad = Vector((math.cos(th), math.sin(th), 0.0))
    ring = [bm.verts.new(c + rad * (r * math.cos(a)) + Vector((0, 0, r * math.sin(a)))) for a in ((j / float(n_min)) * 2.0 * math.pi for j in range(n_min))]
    rings.append(ring)
for i in range(n_maj):
    r0, r1 = rings[i], rings[(i + 1) % n_maj]
    for j in range(n_min):
        jn = (j + 1) % n_min
        bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
bm.to_mesh(m)
bm.free()
torus = bpy.data.objects.new("TorusLock", m)
bpy.context.scene.collection.objects.link(torus)
bpy.context.view_layer.objects.active = torus
torus.select_set(True)

bpy.context.scene.easymold_props.wizard_part_count = 'AUTO'
res = amo.auto_generate_mold(torus, context=bpy.context, bake_hardware=True)
assert res.status in (amo.PASS, amo.WARNING)
assert any("Erişilebilirlik destekli strateji seçildi" in ln for ln in res.decision_log), f"T2 FAIL: Missing accessibility log: {res.decision_log}"
print(f"  PASS T2: Orchestrator used accessibility-guided selection -> {res.piece_count} pieces ({res.decision_log[0]})!")

print("\nSTAGE 36 (v3.8.0) UNIFIED SELECTOR & DEMOLD-FIRST SCORING: ALL 2 TESTS PASSED!")
