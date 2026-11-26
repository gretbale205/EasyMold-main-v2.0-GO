# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Multi-Part Mold Builder & Stage 2 Verification Evaluator (Stage 3).

Builds real 3D mold pieces for any arbitrary CutPlan (2, 3, 4, 6, 8, 12, 16, 24+ pieces,
including angled/diagonal planes), validates every piece's mesh, and verifies physical
demolding + product extraction using Stage 2's demolding_engine & collision_engine.
"""
from dataclasses import dataclass, field

import bpy
from mathutils import Vector

from . import cutting_engine, demolding_engine, export, parting_line_engine, utils


@dataclass
class PlanEvaluation:
    plan: parting_line_engine.CutPlan
    actual_pieces: int
    status: str                          # PASS, WARNING, FAIL
    raw_demold_status: str               # PASS, WARNING, FAIL from Stage 2
    product_status: str                  # PASS, WARNING, FAIL from Stage 2
    all_manifold: bool
    score: int                           # 0..100
    is_redundant: bool = False           # True when a simpler plan already achieves PASS
    disassembly_order: list = field(default_factory=list)
    fail_reason_en: str = ""
    fail_reason_tr: str = ""
    validations: list = field(default_factory=list)
    demold_dict: dict = None

    def to_dict(self):
        return {
            'plan_id': self.plan.plan_id,
            'name_en': self.plan.name_en,
            'name_tr': self.plan.name_tr,
            'strategy': self.plan.strategy,
            'actual_pieces': self.actual_pieces,
            'status': self.status,
            'raw_demold_status': self.raw_demold_status,
            'product_status': self.product_status,
            'all_manifold': self.all_manifold,
            'score': self.score,
            'is_redundant': self.is_redundant,
            'disassembly_order': list(self.disassembly_order),
            'fail_reason_en': self.fail_reason_en,
            'fail_reason_tr': self.fail_reason_tr,
        }


def prepare_cavity_base(source, props):
    """Prepare the world-space master mesh and uncut cavity block mesh ONCE so multiple
    candidate CutPlans can be evaluated rapidly without repeating the cavity boolean.

    Returns (master_mesh, cavity_mesh, bmin, bmax, size) — caller must remove meshes when done.
    """
    b = utils.MoldBuilder(source, props, 'PLAN')
    try:
        b.prepare(use_layout=False)
        m = props.margin
        lo = b.bmin - Vector((m, m, m))
        hi = b.bmax + Vector((m, m, m))
        block = b.add_object("EasyMold_BaseBlock", utils.box_mesh("BaseBlock", lo, hi, bevel=m * 0.25))
        b.boolean(block, b.target, 'DIFFERENCE')
        master_mesh = b.target.data.copy()
        cavity_mesh = block.data.copy()
        bmin, bmax, size = b.bmin.copy(), b.bmax.copy(), float(b.size)
        return master_mesh, cavity_mesh, bmin, bmax, size
    finally:
        b.discard()


def build_plan_into_collection(source, props, plan: parting_line_engine.CutPlan,
                               coll_name: str, master_mesh, cavity_mesh,
                               size: float, explode: bool = True,
                               offset: Vector = None):
    """Cut `cavity_mesh` by `plan.planes` into a new collection `coll_name`.

    Returns (coll, piece_objs, master_obj, validations).
    """
    coll = bpy.data.collections.new(coll_name)
    bpy.context.scene.collection.children.link(coll)
    coll[utils.SOURCE] = source
    coll[utils.ROLE] = 'RESULT'

    # Keep the in-cavity cast product preview for Stage 2 demolding simulation
    master_obj = bpy.data.objects.new(f"{source.name}_Silicone (preview)", master_mesh.copy())
    master_obj.data.materials.clear()
    master_obj.data.materials.append(utils.get_material('SILICONE'))
    master_obj.show_transparent = True
    coll.objects.link(master_obj)

    block_obj = bpy.data.objects.new(f"{source.name}_Mold", cavity_mesh.copy())
    coll.objects.link(block_obj)

    far = max(size * 6.0 + 100.0, 200.0)
    pieces = cutting_engine.cut_block_by_planes(block_obj, plan.planes, coll,
                                                prefix=f"{source.name}_Mold", far=far)
    validations = [cutting_engine.validate_piece_mesh(obj) for obj, _ns in pieces]

    # Explode pieces outward along their cut normals (recording shift for Stage 2 assembled simulation)
    if explode:
        dist = max(size * 0.16, 4.0)
        for obj, cut_normals in pieces:
            delta = Vector((0.0, 0.0, 0.0))
            for n in cut_normals:
                delta -= n  # outward away from the cut face
            if delta.length > 1e-4:
                delta = delta.normalized() * dist
                obj.location += delta
                obj["easymold_explode_shift"] = [delta.x, delta.y, delta.z]

    if offset is not None:
        master_obj.location += offset
        for obj, _ns in pieces:
            obj.location += offset

    return coll, [o for o, _ns in pieces], master_obj, validations


def evaluate_plan(source, props, plan: parting_line_engine.CutPlan,
                  master_mesh, cavity_mesh, size: float) -> PlanEvaluation:
    """Build real 3D pieces for `plan`, validate geometry, run Stage 2 demolding simulation,
    and clean up temporary geometry."""
    tmp_name = f"EasyMold_Eval_{plan.plan_id}"
    coll, piece_objs, _master_obj, validations = build_plan_into_collection(
        source, props, plan, tmp_name, master_mesh, cavity_mesh, size, explode=False
    )
    try:
        all_manifold = all(v.is_valid for v in validations)
        # Run REAL Stage 2 rigid-body demolding & product extraction simulation!
        rep = demolding_engine.run_demold_simulation(source, props, result_coll=coll)
        raw_status = rep.overall_status
        prod_status = rep.product_extraction.status if rep.product_extraction else demolding_engine.FAIL

        # Multi-criteria score (0..100)
        n_pcs = len(piece_objs)
        if not all_manifold or raw_status == demolding_engine.FAIL:
            status = demolding_engine.FAIL
            # Score capped low for FAIL plans so they can never outrank a PASS plan
            n_ok = sum(1 for pr in rep.pieces if pr.status == demolding_engine.PASS)
            score = int(round(35.0 * (n_ok / max(n_pcs, 1))))
        elif raw_status == demolding_engine.WARNING:
            status = demolding_engine.WARNING
            score = max(55, min(84, 85 - max(0, n_pcs - 2) * 2))
        else:
            status = demolding_engine.PASS
            # Prefer fewer pieces and simpler cuts when physically safe
            complexity_pen = max(0, n_pcs - 2) * 3 + (2 if plan.strategy == 'ANGLED' else 0)
            score = max(70, min(100, 100 - complexity_pen))

        fail_en, fail_tr = "", ""
        if not all_manifold:
            bad = [v.piece_name for v in validations if not v.is_valid]
            fail_en = f"Mesh validation failed on {len(bad)} piece(s)"
            fail_tr = f"{len(bad)} parçada mesh doğrulaması başarısız"
        elif raw_status == demolding_engine.FAIL:
            locked = [pr for pr in rep.pieces if pr.status == demolding_engine.FAIL]
            if locked:
                fail_en = locked[0].detail_en
                fail_tr = locked[0].detail_tr
            elif rep.product_extraction and rep.product_extraction.status == demolding_engine.FAIL:
                fail_en = rep.product_extraction.detail_en
                fail_tr = rep.product_extraction.detail_tr

        return PlanEvaluation(
            plan=plan,
            actual_pieces=n_pcs,
            status=status,
            raw_demold_status=raw_status,
            product_status=prod_status,
            all_manifold=all_manifold,
            score=score,
            disassembly_order=list(rep.disassembly_order),
            fail_reason_en=fail_en,
            fail_reason_tr=fail_tr,
            validations=validations,
            demold_dict=rep.to_dict(),
        )
    finally:
        utils.delete_collection(coll)
