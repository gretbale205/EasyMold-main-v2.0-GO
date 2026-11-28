# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Smart Mold Design Comparator & Comparative Multi-Part Preview (Stage 3).

1. Generates geometry-driven CutPlans via parting_line_engine.py
2. Evaluates every candidate with REAL geometry + Stage 2 demolding_engine.py
3. Compares designs side-by-side in a clear table:
   - Marks unsafe plans as FAIL (never recommends them)
   - Marks higher-piece-count plans that are redundant as WARNING ("Safe but unnecessary")
   - Selects the fewest-piece, highest-scoring PASS design as the recommended winner
4. Supports Real-Geometry Comparative Preview (e.g. 4, 8, 12, 24 pieces side-by-side)
"""
from dataclasses import dataclass, field

import bpy
from mathutils import Vector

from . import demolding_engine, multi_part_engine, parting_line_engine, utils

COMPARE_COLL_NAME = "EasyMold_Compare"
_COMPARISON_REPORTS = {}  # source_name -> ComparisonReport


@dataclass
class ComparisonReport:
    source_name: str
    evaluations: list = field(default_factory=list)  # list[PlanEvaluation]
    best_plan_id: str = ""
    has_safe_plan: bool = False
    summary_en: str = ""
    summary_tr: str = ""

    def get_eval(self, plan_id):
        return next((e for e in self.evaluations if e.plan.plan_id == plan_id), None)

    def to_dict(self):
        return {
            'source_name': self.source_name,
            'best_plan_id': self.best_plan_id,
            'has_safe_plan': self.has_safe_plan,
            'summary_en': self.summary_en,
            'summary_tr': self.summary_tr,
            'evaluations': [e.to_dict() for e in self.evaluations],
        }


def get_comparison_report(source):
    if source is None:
        return None
    return _COMPARISON_REPORTS.get(source.name)


def clear_comparison_reports():
    _COMPARISON_REPORTS.clear()


def compare_designs(source, props, include_presets=(2, 4, 8), max_plans=8) -> ComparisonReport:
    """Generate and verify multiple geometry-driven mold plans for `source` using Stage 2 demolding."""
    master_mesh, cavity_mesh, bmin, bmax, size = multi_part_engine.prepare_cavity_base(source, props)
    try:
        # Build BVH once from prepared master_mesh for parting_line_engine
        from mathutils.bvhtree import BVHTree
        bvh = BVHTree.FromPolygons([v.co.copy() for v in master_mesh.vertices],
                                   [tuple(p.vertices) for p in master_mesh.polygons])
        plans = parting_line_engine.generate_candidate_plans(
            master_mesh, bvh, bmin, bmax, include_presets=include_presets, max_plans=max_plans
        )
        evals = []
        for plan in plans:
            ev = multi_part_engine.evaluate_plan(source, props, plan, master_mesh, cavity_mesh, size)
            evals.append(ev)
    finally:
        if master_mesh.users == 0:
            bpy.data.meshes.remove(master_mesh)
        if cavity_mesh.users == 0:
            bpy.data.meshes.remove(cavity_mesh)

    # Identify minimum piece count among truly PASS plans -> flag excess-piece PASS plans as redundant WARNING
    pass_evals = [e for e in evals if e.status == demolding_engine.PASS]
    if pass_evals:
        min_safe_pieces = min(e.actual_pieces for e in pass_evals)
        for e in pass_evals:
            if e.actual_pieces > min_safe_pieces:
                e.is_redundant = True
                e.status = demolding_engine.WARNING
                e.fail_reason_en = f"Safe, but unnecessary ({min_safe_pieces}-part plan is already safe)"
                e.fail_reason_tr = f"Güvenli ama gereksiz ({min_safe_pieces} parçalı plan zaten güvenli)"

    # Rank: non-redundant PASS first, then WARNING (redundant PASS / flexible), then FAIL
    rank_map = {demolding_engine.PASS: 0, demolding_engine.WARNING: 1, demolding_engine.FAIL: 2}
    evals.sort(key=lambda e: (rank_map[e.status], e.actual_pieces, -e.score))

    best = next((e for e in evals if e.status == demolding_engine.PASS), None)
    if best is None:
        # Check if flexible/approximate WARNING exists
        best_warn = next((e for e in evals if e.status == demolding_engine.WARNING and not e.is_redundant), None)
        best_id = best_warn.plan.plan_id if best_warn else ""
        has_safe = False
        if best_warn is not None:
            s_en = f"No strict rigid PASS; best approximate/warning plan: {best_warn.plan.name_en}"
            s_tr = f"Kesin rijit PASS yok; en iyi uyarılı plan: {best_warn.plan.name_tr}"
        else:
            s_en = f"No safe rigid plan found across {len(evals)} candidates (consider Flexible Silicone or Diagonal Cut)"
            s_tr = f"{len(evals)} aday içinde güvenli rijit plan bulunamadı (Esnek Silikon veya Çapraz Kesim düşünün)"
    else:
        best_id = best.plan.plan_id
        has_safe = True
        s_en = f"Recommended: {best.plan.name_en} ({best.actual_pieces} pieces, PASS, {best.score}/100)"
        s_tr = f"Önerilen: {best.plan.name_tr} ({best.actual_pieces} parça, GEÇTİ, {best.score}/100)"

    report = ComparisonReport(
        source_name=source.name,
        evaluations=evals,
        best_plan_id=best_id,
        has_safe_plan=has_safe,
        summary_en=s_en,
        summary_tr=s_tr,
    )
    _COMPARISON_REPORTS[source.name] = report
    return report


def apply_plan(source, props, plan: parting_line_engine.CutPlan):
    """Build the chosen CutPlan as the real active mold in EasyMold_<source> and verify it with Stage 2."""
    # Remove previous results for `source`
    for old in utils._collections_of(source, 'RESULT'):
        utils.delete_collection(old)

    master_mesh, cavity_mesh, _bmin, _bmax, size = multi_part_engine.prepare_cavity_base(source, props)
    try:
        coll, pieces, _master, validations = multi_part_engine.build_plan_into_collection(
            source, props, plan, f"EasyMold_{source.name}", master_mesh, cavity_mesh, size,
            explode=props.explode,
        )
        rep = demolding_engine.run_demold_simulation(source, props, result_coll=coll)
        source.hide_set(True)
        return coll, pieces, validations, rep
    finally:
        if master_mesh.users == 0:
            bpy.data.meshes.remove(master_mesh)
        if cavity_mesh.users == 0:
            bpy.data.meshes.remove(cavity_mesh)


def clear_comparative_preview():
    """Remove the side-by-side comparative preview collection."""
    coll = bpy.data.collections.get(COMPARE_COLL_NAME)
    if coll is not None:
        utils.delete_collection(coll)


def build_comparative_preview(source, props, presets=(4, 8, 12, 24)):
    """Build real 3D geometry for multiple piece-count options (e.g. 4, 8, 12, 24 parts) side-by-side
    in `EasyMold_Compare` so the user can visually compare actual 3D molds at once."""
    clear_comparative_preview()
    master_mesh, cavity_mesh, bmin, bmax, size = multi_part_engine.prepare_cavity_base(source, props)
    parent = bpy.data.collections.new(COMPARE_COLL_NAME)
    bpy.context.scene.collection.children.link(parent)

    preset_grids = {
        2: (1, 0, 0),
        4: (1, 1, 0),
        6: (2, 1, 0),
        8: (1, 1, 1),
        12: (2, 1, 1),
        16: (3, 1, 1),
        24: (3, 2, 1),
    }

    spacing = (bmax.x - bmin.x + props.margin * 2.0) * 1.65 + 25.0
    results = []
    try:
        for idx, n_parts in enumerate(presets):
            cx, cy, cz = preset_grids.get(n_parts, (1, 1, 0))
            plan = parting_line_engine.build_grid_plan(bmin, bmax, cx, cy, cz, plan_id=f"cmp_{n_parts}p")
            shift = Vector((spacing * (idx + 1), 0.0, 0.0))
            sub_coll, pieces, master_obj, validations = multi_part_engine.build_plan_into_collection(
                source, props, plan, f"Compare_{n_parts}p", master_mesh, cavity_mesh, size,
                explode=True, offset=shift,
            )
            # Reparent sub_coll under parent for tidy outliner
            bpy.context.scene.collection.children.unlink(sub_coll)
            parent.children.link(sub_coll)
            all_ok = all(v.is_valid for v in validations)
            results.append({
                'preset': n_parts,
                'actual_pieces': len(pieces),
                'all_manifold': all_ok,
                'collection': sub_coll.name,
            })
        return parent, results
    finally:
        if master_mesh.users == 0:
            bpy.data.meshes.remove(master_mesh)
        if cavity_mesh.users == 0:
            bpy.data.meshes.remove(cavity_mesh)
