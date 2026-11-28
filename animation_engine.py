# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Real Physics-Verified Assembly & Disassembly Simulation Engine (Stage 5).

Key engineering rules:
1. NOT a random exploded-view animation: every step is backed by Stage 2 (demolding_engine),
   Stage 2/4 (collision_engine), and Stage 4 (fastening_engine).
2. Strict physical precedence:
   - Disassembly: Bolts/nuts/washers MUST be removed BEFORE any piece they clamp can move.
     Attempting to move a piece while its bolt is installed immediately stops with FAIL (BLOCKED_BY_BOLT).
   - Mold pieces move sequentially along their verified rigid-body pull directions; if any step
     collides with the product or another remaining piece, motion STOPS at the collision distance
     and records exact 3D collision coordinates.
   - Product extraction runs as the final step once mold pieces open.
3. Assembly is generated as the verified physical reverse sequence.
4. Supports both Blender timeline keyframes (Play/Pause/Scrub) AND step-by-step interactive preview,
   strictly separated from static Exploded View.
"""
from dataclasses import dataclass, field

import bpy
from mathutils import Matrix, Vector

from . import collision_engine as ce, demolding_engine, export, fastening_engine, utils

PASS = 'PASS'
WARNING = 'WARNING'
FAIL = 'FAIL'

ANIM_BOLTS_COLL = "EasyMold_AnimBolts"
FRAMES_PER_STEP = 20


@dataclass
class AnimationStep:
    step_index: int
    phase: str                           # UNBOLT, REMOVE_PIECE, EXTRACT_PRODUCT, PLACE_PIECE, TIGHTEN_BOLT
    target_name: str
    direction: Vector
    travel_dist: float
    frame_start: int
    frame_end: int
    status: str                          # PASS, WARNING, FAIL
    block_reason: str = ""               # "", BLOCKED_BY_BOLT, PIECE_COLLISION, PRODUCT_LOCK, ORDER_CONFLICT
    collision_partner: str = ""
    collision_point: Vector = None
    stopped_at_dist: float = 0.0
    detail_en: str = ""
    detail_tr: str = ""

    def to_dict(self):
        return {
            'step_index': self.step_index,
            'phase': self.phase,
            'target_name': self.target_name,
            'direction': [round(c, 3) for c in self.direction],
            'travel_dist': round(self.travel_dist, 2),
            'frame_start': self.frame_start,
            'frame_end': self.frame_end,
            'status': self.status,
            'block_reason': self.block_reason,
            'collision_partner': self.collision_partner,
            'collision_point': [round(c, 3) for c in self.collision_point] if self.collision_point else None,
            'stopped_at_dist': round(self.stopped_at_dist, 2),
            'detail_en': self.detail_en,
            'detail_tr': self.detail_tr,
        }


@dataclass
class AnimationPlan:
    source_name: str
    mode: str                            # DISASSEMBLY or ASSEMBLY
    overall_status: str                  # PASS, WARNING, FAIL
    steps: list = field(default_factory=list)  # list[AnimationStep]
    total_frames: int = 1
    stopped_at_step: int = -1            # >= 0 if simulation halted due to collision/block
    summary_en: str = ""
    summary_tr: str = ""

    def to_dict(self):
        return {
            'source_name': self.source_name,
            'mode': self.mode,
            'overall_status': self.overall_status,
            'total_frames': self.total_frames,
            'stopped_at_step': self.stopped_at_step,
            'steps': [s.to_dict() for s in self.steps],
            'summary_en': self.summary_en,
            'summary_tr': self.summary_tr,
        }


_ANIM_PLANS = {}  # source_name -> AnimationPlan


def get_animation_plan(source):
    if source is None:
        return None
    return _ANIM_PLANS.get(source.name)


def clear_animation_plans():
    _ANIM_PLANS.clear()
    clear_anim_bolts()


def clear_anim_bolts():
    coll = bpy.data.collections.get(ANIM_BOLTS_COLL)
    if coll is not None:
        utils.delete_collection(coll)


def _ensure_closed_positions(result_coll):
    """Snap mold pieces back to their exact assembled closed coordinates (undoing explode_shift)."""
    for obj in result_coll.objects:
        shift = obj.get("easymold_explode_shift")
        if shift is not None and len(shift) == 3 and any(abs(c) > 1e-6 for c in shift):
            obj.location -= Vector(shift)
            obj["easymold_explode_shift"] = [0.0, 0.0, 0.0]
    bpy.context.view_layer.update()


def set_exploded_view(source, explode: bool):
    """Toggle static Exploded View separately from Assembly/Disassembly timeline animation."""
    result_coll = utils.find_result(source)
    if result_coll is None:
        raise utils.MoldError("Generate the mold first")
    pieces = export.printable(result_coll, include_master=False)
    if not pieces:
        return
    # Clear animation keyframes first so static view is clean
    for obj in result_coll.objects:
        obj.animation_data_clear()
    clear_anim_bolts()
    _ensure_closed_positions(result_coll)
    if not explode:
        return

    # Compute outward radial offset from mold center
    centers = [sum((o.matrix_world @ Vector(c) for c in o.bound_box), Vector()) / 8.0 for o in pieces]
    avg = sum(centers, Vector()) / len(centers)
    span = max(max(o.dimensions) for o in pieces)
    dist = max(span * 0.25, 8.0)
    for obj, ctr in zip(pieces, centers):
        d = ctr - avg
        if d.length > 1e-4:
            delta = d.normalized() * dist
            obj.location += delta
            obj["easymold_explode_shift"] = [delta.x, delta.y, delta.z]


def _create_anim_bolt_objects(bolts, scene):
    """Create temporary visual 3D bolt rods in EasyMold_AnimBolts so bolt removal is animated."""
    clear_anim_bolts()
    if not bolts:
        return {}
    coll = bpy.data.collections.new(ANIM_BOLTS_COLL)
    scene.collection.children.link(coll)
    mat = utils.get_material('CORE')
    out = {}
    for b in bolts:
        way = b.end - b.start
        length = way.length
        if length < 1e-3:
            continue
        r = b.diameter * 0.5
        at = utils._axis_matrix(b.axis, (b.start + b.end) * 0.5)
        mesh = utils.lathe_mesh(b.bolt_id, [(at, [(-length * 0.55, r), (length * 0.55, r)])], segments=12)
        mesh.materials.append(mat)
        obj = bpy.data.objects.new(b.bolt_id, mesh)
        coll.objects.link(obj)
        out[b.bolt_id] = obj
    return out


def verify_and_build_sequence(source, props, mode='DISASSEMBLY', result_coll=None,
                              skip_unbolt=False, custom_piece_order=None,
                              forced_direction=None) -> AnimationPlan:
    """Verify physical assembly/disassembly step-by-step using Stage 2 demolding + Stage 4 fastening.

    Parameters for testing edge cases:
    - `skip_unbolt=True`: attempts to separate mold pieces while bolts are still installed -> MUST FAIL!
    - `custom_piece_order`: tests a user/wrong piece removal order for collision/blocking!
    - `forced_direction`: tests forcing a piece along a specific (potentially colliding) pull vector!
    """
    if result_coll is None:
        result_coll = utils.find_result(source)
    if result_coll is None:
        raise utils.MoldError("Generate the mold first before simulating assembly/disassembly")

    bpy.context.view_layer.update()
    piece_tol, prod_tol, _prof = demolding_engine.profile_tolerances(props)

    # 1. Run Stage 2 demolding & Stage 4 fastening verification
    drep = demolding_engine.run_demold_simulation(source, props, result_coll=result_coll)
    frep = fastening_engine.analyze_fastening(source, props, result_coll=result_coll)

    printable_objs = export.printable(result_coll, include_master=False)
    if not printable_objs:
        from . import auto_mold_orchestrator as amo
        printable_objs = amo.get_group_pieces(result_coll)
    piece_cols = {o.name: demolding_engine._assembled_collider(o) for o in printable_objs}
    if props.mold_type == 'DIRECT':
        master_obj = next((o for o in result_coll.objects if o.type == 'MESH' and "(preview)" in o.name), source)
    else:
        master_obj = source
    master_col = demolding_engine._assembled_collider(master_obj, name=source.name)

    steps = []
    frame = 1
    stopped_at = -1
    installed_bolts = list(frep.bolts)

    # --- Phase 1: Unbolt clamping bolts/studs first ---
    if not skip_unbolt:
        for b in list(installed_bolts):
            b_dir = (b.end - b.start).normalized()
            b_travel = (b.end - b.start).length * 1.15 + 10.0
            st = PASS if b.status != FAIL else WARNING
            steps.append(AnimationStep(
                step_index=len(steps) + 1,
                phase='UNBOLT',
                target_name=b.bolt_id,
                direction=b_dir,
                travel_dist=b_travel,
                frame_start=frame,
                frame_end=frame + FRAMES_PER_STEP,
                status=st,
                stopped_at_dist=b_travel,
                detail_en=f"Unbolt {b.bolt_id} along {b.axis} ({b_travel:.0f} mm)",
                detail_tr=f"{b.bolt_id} cıvatasını {b.axis} boyunca sök ({b_travel:.0f} mm)",
            ))
            frame += FRAMES_PER_STEP
        installed_bolts = []

    # --- Phase 2: Sequential Rigid-Body Mold Piece Disassembly ---
    pr_by_name = {pr.piece_name: pr for pr in drep.pieces}
    if custom_piece_order is not None:
        order = [nm for nm in custom_piece_order if nm in piece_cols]
    else:
        order = list(drep.disassembly_order) + [pr.piece_name for pr in drep.pieces if pr.removal_order == 0]

    remaining_names = list(piece_cols.keys())

    for p_name in order:
        if p_name not in remaining_names:
            continue
        pcol = piece_cols[p_name]
        pr = pr_by_name.get(p_name)

        # Check 1: Is ANY installed bolt still clamping this piece?
        blocking_bolt = next((b for b in installed_bolts if p_name in b.pieces_traversed), None)
        if blocking_bolt is not None:
            d = forced_direction if forced_direction is not None else (pr.pull_direction if pr else Vector((1, 0, 0)))
            step = AnimationStep(
                step_index=len(steps) + 1,
                phase='REMOVE_PIECE',
                target_name=p_name,
                direction=d,
                travel_dist=pr.travel_dist if pr else 30.0,
                frame_start=frame,
                frame_end=frame + FRAMES_PER_STEP // 2,
                status=FAIL,
                block_reason='BLOCKED_BY_BOLT',
                collision_partner=blocking_bolt.bolt_id,
                collision_point=blocking_bolt.origin.copy(),
                stopped_at_dist=0.0,
                detail_en=f"STOPPED: '{p_name}' cannot move while '{blocking_bolt.bolt_id}' is installed!",
                detail_tr=f"DURDURULDU: '{blocking_bolt.bolt_id}' sökülmeden '{p_name}' hareket edemez!",
            )
            steps.append(step)
            if stopped_at < 0:
                stopped_at = step.step_index
            continue

        # Check 2: Swept-path collision against product AND remaining mold pieces in THIS exact order!
        d = forced_direction.normalized() if forced_direction is not None else (pr.pull_direction if pr else Vector((1, 0, 0)))
        travel = pr.travel_dist if pr else (max(master_col.size) + max(pcol.size) + 8.0)

        res_prod = ce.check_swept_path(pcol, master_col, d, travel, piece_tol)
        if res_prod.state == ce.COLLISION:
            step = AnimationStep(
                step_index=len(steps) + 1,
                phase='REMOVE_PIECE',
                target_name=p_name,
                direction=d,
                travel_dist=travel,
                frame_start=frame,
                frame_end=frame + FRAMES_PER_STEP,
                status=FAIL,
                block_reason='PRODUCT_LOCK',
                collision_partner=master_col.name,
                collision_point=res_prod.collision_point,
                stopped_at_dist=res_prod.collision_dist,
                detail_en=f"STOPPED at {res_prod.collision_dist:.1f} mm: '{p_name}' collides with product '{master_col.name}'",
                detail_tr=f"{res_prod.collision_dist:.1f} mm'de DURDU: '{p_name}' ürünle ('{master_col.name}') çarpışıyor",
            )
            steps.append(step)
            if stopped_at < 0:
                stopped_at = step.step_index
            frame += FRAMES_PER_STEP
            continue

        hit_other = None
        for other_nm in remaining_names:
            if other_nm == p_name:
                continue
            res_o = ce.check_swept_path(pcol, piece_cols[other_nm], d, travel, piece_tol)
            if res_o.state == ce.COLLISION:
                hit_other = res_o
                break

        if hit_other is not None:
            step = AnimationStep(
                step_index=len(steps) + 1,
                phase='REMOVE_PIECE',
                target_name=p_name,
                direction=d,
                travel_dist=travel,
                frame_start=frame,
                frame_end=frame + FRAMES_PER_STEP,
                status=FAIL,
                block_reason='PIECE_COLLISION',
                collision_partner=hit_other.partner_name,
                collision_point=hit_other.collision_point,
                stopped_at_dist=hit_other.collision_dist,
                detail_en=f"STOPPED at {hit_other.collision_dist:.1f} mm: '{p_name}' collides with '{hit_other.partner_name}'",
                detail_tr=f"{hit_other.collision_dist:.1f} mm'de DURDU: '{p_name}' parçası '{hit_other.partner_name}' ile çarpışıyor",
            )
            steps.append(step)
            if stopped_at < 0:
                stopped_at = step.step_index
            frame += FRAMES_PER_STEP
            continue

        # Clean or warning movement!
        step_st = PASS if (pr is None or pr.status == PASS) else WARNING
        steps.append(AnimationStep(
            step_index=len(steps) + 1,
            phase='REMOVE_PIECE',
            target_name=p_name,
            direction=d,
            travel_dist=travel,
            frame_start=frame,
            frame_end=frame + FRAMES_PER_STEP,
            status=step_st,
            stopped_at_dist=travel,
            detail_en=f"Remove '{p_name}' ({travel:.0f} mm)",
            detail_tr=f"'{p_name}' parçasını ayır ({travel:.0f} mm)",
        ))
        remaining_names.remove(p_name)
        frame += FRAMES_PER_STEP

    # --- Phase 3: Product Extraction ---
    pe = drep.product_extraction
    if pe is not None:
        pe_st = pe.status
        pe_stop = pe.travel_dist if pe_st != FAIL else pe.collision_dist
        step = AnimationStep(
            step_index=len(steps) + 1,
            phase='EXTRACT_PRODUCT',
            target_name=master_obj.name,
            direction=pe.extract_direction,
            travel_dist=pe.travel_dist,
            frame_start=frame,
            frame_end=frame + FRAMES_PER_STEP,
            status=pe_st,
            block_reason='PRODUCT_LOCK' if pe_st == FAIL else "",
            collision_partner=pe.collision_partner,
            collision_point=pe.collision_point,
            stopped_at_dist=pe_stop,
            detail_en=pe.detail_en,
            detail_tr=pe.detail_tr,
        )
        steps.append(step)
        if pe_st == FAIL and stopped_at < 0:
            stopped_at = step.step_index
        frame += FRAMES_PER_STEP

    # If ASSEMBLY mode, run INDEPENDENT forward assembly verification (NOT a blind reversal!)
    if mode == 'ASSEMBLY':
        asm_steps = []
        f_cur = 1
        # Assembly order: reverse of piece removal order (base/inner pieces placed first, then outer pieces, then bolts)
        piece_steps_dis = [s for s in steps if s.phase == 'REMOVE_PIECE']
        placed_names = []
        for orig in reversed(piece_steps_dis):
            p_name = orig.target_name
            pcol = piece_cols.get(p_name)
            if pcol is None:
                continue
            # Forward assembly moves from open position (`+orig.direction * travel`) back to closed (`-orig.direction`)
            asm_dir = -orig.direction.normalized()
            travel = orig.travel_dist
            # Build temporary shifted collider at the open starting position and sweep forward to closed!
            import numpy as np
            from mathutils.bvhtree import BVHTree
            open_col = ce.MeshCollider.__new__(ce.MeshCollider)
            shift_vec = orig.direction.normalized() * travel
            s_np = np.array((shift_vec.x, shift_vec.y, shift_vec.z), dtype=np.float64)
            open_col.obj = pcol.obj
            open_col.name = pcol.name
            open_col.co = pcol.co + s_np
            open_col.vnormals = pcol.vnormals
            open_col.tris = pcol.tris
            open_col.tris_list = pcol.tris_list
            open_col.bmin = pcol.bmin + shift_vec
            open_col.bmax = pcol.bmax + shift_vec
            open_col.center = pcol.center + shift_vec
            open_col.size = pcol.size
            open_col.sample_co = pcol.sample_co + s_np
            open_col.sample_vn = pcol.sample_vn
            open_col.bvh = BVHTree.FromPolygons(open_col.co.tolist(), open_col.tris_list) if len(open_col.tris_list) else None

            # Independent forward collision check against product AND already-placed mold pieces!
            res_m = ce.check_swept_path(open_col, master_col, asm_dir, travel, piece_tol)
            block_reason = ""
            col_partner = ""
            col_pt = None
            stop_d = travel
            st = PASS
            if res_m.state == ce.COLLISION:
                st = FAIL
                block_reason = 'PRODUCT_LOCK'
                col_partner = master_col.name
                col_pt = res_m.collision_point
                stop_d = res_m.collision_dist
            else:
                for placed_nm in placed_names:
                    res_p = ce.check_swept_path(open_col, piece_cols[placed_nm], asm_dir, travel, piece_tol)
                    if res_p.state == ce.COLLISION:
                        st = FAIL
                        block_reason = 'PIECE_COLLISION'
                        col_partner = placed_nm
                        col_pt = res_p.collision_point
                        stop_d = res_p.collision_dist
                        break
                    if res_p.state == ce.CONTACT and st == PASS:
                        st = WARNING
                if res_m.state == ce.CONTACT and st == PASS:
                    st = WARNING

            # Also verify alignment keys on this assembly don't have FAIL collisions
            if any(k.status == FAIL for k in frep.keys):
                st = FAIL
                block_reason = block_reason or 'KEY_CONFLICT'

            if st != FAIL:
                placed_names.append(p_name)
            elif stopped_at < 0:
                stopped_at = len(asm_steps) + 1

            asm_steps.append(AnimationStep(
                step_index=len(asm_steps) + 1,
                phase='PLACE_PIECE',
                target_name=p_name,
                direction=asm_dir,
                travel_dist=travel,
                frame_start=f_cur,
                frame_end=f_cur + FRAMES_PER_STEP,
                status=st,
                block_reason=block_reason,
                collision_partner=col_partner,
                collision_point=col_pt,
                stopped_at_dist=stop_d,
                detail_en=f"Assemble '{p_name}' ({st})" if st != FAIL else f"Assembly BLOCKED for '{p_name}' ({block_reason})",
                detail_tr=f"Montaj '{p_name}' ({st})" if st != FAIL else f"'{p_name}' montajı ENGELLİ ({block_reason})",
            ))
            f_cur += FRAMES_PER_STEP

        # Independent bolt insertion & axis/clamping verification
        for b in frep.bolts:
            b_dir = -(b.end - b.start).normalized()
            b_travel = (b.end - b.start).length * 1.15 + 10.0
            missing = [pn for pn in b.pieces_traversed if pn not in placed_names]
            if b.status == FAIL or not b.access_ok or missing:
                b_st = FAIL
                b_reason = 'BOLT_AXIS_FAIL' if b.status == FAIL else ('NO_ACCESS' if not b.access_ok else 'MISSING_PIECE')
                if stopped_at < 0:
                    stopped_at = len(asm_steps) + 1
            else:
                b_st = PASS if b.status == PASS else WARNING
                b_reason = ""
            asm_steps.append(AnimationStep(
                step_index=len(asm_steps) + 1,
                phase='TIGHTEN_BOLT',
                target_name=b.bolt_id,
                direction=b_dir,
                travel_dist=b_travel,
                frame_start=f_cur,
                frame_end=f_cur + FRAMES_PER_STEP,
                status=b_st,
                block_reason=b_reason,
                stopped_at_dist=b_travel if b_st != FAIL else 0.0,
                detail_en=f"Insert & tighten {b.bolt_id} ({b_st})",
                detail_tr=f"{b.bolt_id} cıvatasını tak ve sık ({b_st})",
            ))
            f_cur += FRAMES_PER_STEP

        steps = asm_steps
        frame = f_cur

    # DEFECT-1 FIX: Stage 4 fastening FAIL or unclamped pieces MUST make Stage 5 FAIL!
    fastening_failed = (frep.overall_status == FAIL or bool(frep.unclamped_pieces))
    fastening_warned = (frep.overall_status == WARNING)

    has_fail = (any(s.status == FAIL for s in steps)
                or drep.overall_status == FAIL
                or (fastening_failed and props.clamp_method != 'NONE'))
    has_warn = (any(s.status == WARNING for s in steps)
                or drep.overall_status == WARNING
                or (fastening_warned and props.clamp_method != 'NONE'))
    overall = FAIL if has_fail else (WARNING if has_warn else PASS)

    n_fail = sum(1 for s in steps if s.status == FAIL)
    mode_lbl_en = "Disassembly" if mode == 'DISASSEMBLY' else "Assembly"
    mode_lbl_tr = "Söküm" if mode == 'DISASSEMBLY' else "Montaj"
    extra_en = f", {len(frep.unclamped_pieces)} unclamped" if (frep.unclamped_pieces and props.clamp_method != 'NONE') else ""
    extra_tr = f", {len(frep.unclamped_pieces)} tutulmayan parça" if (frep.unclamped_pieces and props.clamp_method != 'NONE') else ""
    s_en = f"{mode_lbl_en} {overall}: {len(steps)} step(s), {n_fail} blocked/colliding{extra_en}"
    s_tr = f"{mode_lbl_tr} {overall}: {len(steps)} adım, {n_fail} engelli/çarpışan{extra_tr}"

    plan = AnimationPlan(
        source_name=source.name,
        mode=mode,
        overall_status=overall,
        steps=steps,
        total_frames=max(frame, 2),
        stopped_at_step=stopped_at,
        summary_en=s_en,
        summary_tr=s_tr,
    )
    _ANIM_PLANS[source.name] = plan
    return plan


def bake_blender_keyframes(source, props, plan: AnimationPlan, result_coll=None):
    """Write real Blender timeline keyframes for `plan` (bolts + mold pieces + product) so
    Play/Pause, Restart, and timeline scrubbing work natively in Blender's 3D Viewport."""
    if result_coll is None:
        result_coll = utils.find_result(source)
    if result_coll is None:
        return

    scene = bpy.context.scene
    _ensure_closed_positions(result_coll)
    for obj in result_coll.objects:
        obj.animation_data_clear()

    frep = fastening_engine.get_fastening_report(source)
    bolt_objs = _create_anim_bolt_objects(frep.bolts if frep else [], scene)

    # Map every target name -> object
    objs = {o.name: o for o in result_coll.objects}
    objs.update(bolt_objs)

    # Record closed base location for every animated object
    base_locs = {nm: o.location.copy() for nm, o in objs.items()}

    if plan.mode == 'DISASSEMBLY':
        # Frame 1: everything closed
        for nm, o in objs.items():
            o.location = base_locs[nm]
            o.keyframe_insert(data_path="location", frame=1)
        for step in plan.steps:
            o = objs.get(step.target_name)
            if o is None:
                continue
            start_loc = base_locs[step.target_name]
            move_dist = step.stopped_at_dist if step.status == FAIL else step.travel_dist
            end_loc = start_loc + step.direction * move_dist
            o.location = start_loc
            o.keyframe_insert(data_path="location", frame=step.frame_start)
            o.location = end_loc
            o.keyframe_insert(data_path="location", frame=step.frame_end)
            # Keep bolts hidden after unbolting completes
            if step.phase == 'UNBOLT':
                o.hide_viewport = False
                o.keyframe_insert(data_path="hide_viewport", frame=step.frame_end - 1)
                o.hide_viewport = True
                o.keyframe_insert(data_path="hide_viewport", frame=step.frame_end)
    else:
        # ASSEMBLY: start apart, arrive at closed base_locs sequentially
        for step in plan.steps:
            o = objs.get(step.target_name)
            if o is None:
                continue
            closed_loc = base_locs[step.target_name]
            # Opposite of assembly direction is the open starting point
            open_loc = closed_loc - step.direction * step.travel_dist
            o.location = open_loc
            o.keyframe_insert(data_path="location", frame=1)
            o.keyframe_insert(data_path="location", frame=step.frame_start)
            o.location = closed_loc
            o.keyframe_insert(data_path="location", frame=step.frame_end)

    scene.frame_start = 1
    scene.frame_end = plan.total_frames
    scene.frame_set(1)


def clear_animation(source, result_coll=None):
    """DEFECT-3 FIX: Cleanly stop/clear all animation keyframes and temporary bolt objects,
    restoring every mold piece to its exact closed starting position without duplicating objects."""
    if result_coll is None and source is not None:
        result_coll = utils.find_result(source)
    clear_anim_bolts()
    if source is not None:
        _ANIM_PLANS.pop(source.name, None)
    if result_coll is not None:
        scene = bpy.context.scene
        scene.frame_set(1)
        bpy.context.view_layer.update()
        for obj in result_coll.objects:
            obj.animation_data_clear()
        _ensure_closed_positions(result_coll)
        scene.frame_start = 1
        scene.frame_end = 250
        scene.frame_set(1)
