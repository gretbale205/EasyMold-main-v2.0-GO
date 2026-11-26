# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Automated Mold Orchestrator (Stage 11B).

Connects Stage 11A (`advanced_topology_analyzer`) semantic & topological results
to the existing read-only mold engines (`variant_generator`, `multi_part_engine`,
`fastening_engine`, `pouring_engine`, `vent_engine`) to generate a complete mold
assembly with one click:
- Rule 2 (Independent Components):
  - Islands closer than `weld_tolerance_mm` (default 0.5 mm) to the main body are
    welded with `bmesh.ops.remove_doubles` + `bmesh.ops.recalc_face_normals`.
  - Detached islands >= `weld_tolerance_mm` get a dedicated separate core/insert
    mold piece (`EM_AutoMold_Core_*`) logged clearly in `decision_log`.
- Rule 2 (Hardware Placement with strict prefixes):
  - `EM_Bolt_` (clamping bolts via `fastening_engine`)
  - `EM_Pin_` (alignment pins via `fastening_engine`)
  - `EM_Pour_` (pouring sprue via `pouring_engine`)
  - `EM_Vent_` (air vents via `vent_engine`)
  - Attached as non-destructive `BOOLEAN` (`DIFFERENCE`) modifiers so base mold
    piece mesh vertices/hash remain intact.
- Rule 3 (Atomic Cleanup):
  - Any exception during generation rolls back all newly created objects, meshes,
    and collections in `except`/`finally`, never leaving a half-built mold.
"""
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import bmesh
import bpy
from mathutils import Matrix, Vector

from . import (
    advanced_topology_analyzer as ata,
    fastening_engine,
    model_analyzer,
    multi_part_engine,
    pouring_engine,
    utils,
    variant_generator,
    variant_runner,
    vent_engine,
)

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"
SKIP = "SKIP"

HARDWARE_PREFIXES = ("EM_Bolt_", "EM_Pin_", "EM_Pour_", "EM_Vent_")


@dataclass
class AutoMoldResult:
    source_name: str
    status: str  # PASS / WARNING / FAIL / SKIP
    collection_name: str = ""
    mold_piece_names: List[str] = field(default_factory=list)
    core_piece_names: List[str] = field(default_factory=list)
    bolt_objects: List[str] = field(default_factory=list)
    pin_objects: List[str] = field(default_factory=list)
    pour_objects: List[str] = field(default_factory=list)
    vent_objects: List[str] = field(default_factory=list)
    welded_component_count: int = 0
    separate_core_count: int = 0
    post_weld_component_count: int = 1
    piece_count: int = 0
    decision_log: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    summary_tr: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_name": self.source_name,
            "status": self.status,
            "collection_name": self.collection_name,
            "mold_piece_names": list(self.mold_piece_names),
            "core_piece_names": list(self.core_piece_names),
            "bolt_objects": list(self.bolt_objects),
            "pin_objects": list(self.pin_objects),
            "pour_objects": list(self.pour_objects),
            "vent_objects": list(self.vent_objects),
            "welded_component_count": int(self.welded_component_count),
            "separate_core_count": int(self.separate_core_count),
            "post_weld_component_count": int(self.post_weld_component_count),
            "piece_count": int(self.piece_count),
            "decision_log": list(self.decision_log),
            "warnings": list(self.warnings),
            "reasons": list(self.reasons),
            "summary_tr": self.summary_tr,
        }


def _create_cylinder_cutter(
    name: str,
    p_start: Vector,
    p_end: Vector,
    radius_mm: float,
    coll: Any,
    segments: int = 16,
) -> Any:
    """Create a cylinder mesh object aligned from `p_start` to `p_end` in `coll`."""
    vec = p_end - p_start
    length = float(vec.length)
    if length < 1e-4:
        vec = Vector((0.0, 0.0, 1.0))
        length = 1.0
    mid = (p_start + p_end) * 0.5
    r = max(float(radius_mm), 0.25)

    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    try:
        bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            cap_tris=False,
            segments=segments,
            radius1=r,
            radius2=r,
            depth=length,
        )
        bm.normal_update()
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    rot_q = Vector((0.0, 0.0, 1.0)).rotation_difference(vec.normalized())
    obj.matrix_world = Matrix.Translation(mid) @ rot_q.to_matrix().to_4x4()
    obj.display_type = 'WIRE'
    obj["easymold_hardware_cutter"] = True
    coll.objects.link(obj)
    return obj


def _aabb_world(obj: Any) -> Tuple[Vector, Vector]:
    """Return world-space (bmin, bmax) for a mesh object."""
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [p.x for p in corners]
    ys = [p.y for p in corners]
    zs = [p.z for p in corners]
    return Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))


def _aabb_overlaps(lo_a: Vector, hi_a: Vector, lo_b: Vector, hi_b: Vector, pad: float = 0.5) -> bool:
    return (
        (lo_a.x - pad <= hi_b.x and hi_a.x + pad >= lo_b.x)
        and (lo_a.y - pad <= hi_b.y and hi_a.y + pad >= lo_b.y)
        and (lo_a.z - pad <= hi_b.z and hi_a.z + pad >= lo_b.z)
    )


def _attach_non_destructive_boolean(piece_obj: Any, cutter_obj: Any) -> None:
    """Attach an unapplied BOOLEAN DIFFERENCE modifier so base piece mesh hash stays intact."""
    if piece_obj.get("easymold_base_vert_count", None) is None and getattr(piece_obj, "data", None) is not None:
        piece_obj["easymold_base_vert_count"] = len(piece_obj.data.vertices)
    prev = str(piece_obj.get("easymold_attached_holes", ""))
    items = [x for x in prev.split(",") if x]
    if cutter_obj.name not in items:
        items.append(cutter_obj.name)
    piece_obj["easymold_attached_holes"] = ",".join(items)
    mod = piece_obj.modifiers.new(name=cutter_obj.name, type='BOOLEAN')
    mod.operation = 'DIFFERENCE'
    mod.object = cutter_obj
    mod.show_viewport = True


def _make_welded_copy(source: Any, weld_tolerance_mm: float) -> Tuple[Any, int]:
    """Create a temporary working copy of `source` with nearby vertices welded and normals recalculated."""
    mesh_copy = source.data.copy()
    mesh_copy.name = f"EM_TempWeld_{source.name}"
    obj_copy = bpy.data.objects.new(f"EM_TempWeld_{source.name}", mesh_copy)
    obj_copy.matrix_world = source.matrix_world.copy()
    bpy.context.scene.collection.objects.link(obj_copy)

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh_copy)
        bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=float(weld_tolerance_mm))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.normal_update()
        bm.to_mesh(mesh_copy)
        post_components = len(ata._extract_components(bm))
    finally:
        bm.free()
    mesh_copy.update()
    return obj_copy, post_components


def _create_separate_core_piece(
    comp: ata.ComponentInfo,
    margin_mm: float,
    coll: Any,
) -> Any:
    """Build a dedicated core/insert mold block around a detached secondary component."""
    pad = max(float(margin_mm) * 0.5, 4.0)
    lo = Vector(comp.bbox_min_mm) - Vector((pad, pad, pad))
    hi = Vector(comp.bbox_max_mm) + Vector((pad, pad, pad))
    cname = f"EM_AutoMold_Core_{comp.component_id:02d}"
    mesh = utils.box_mesh(cname, lo, hi)
    obj = bpy.data.objects.new(cname, mesh)
    obj["easymold_core_component_id"] = int(comp.component_id)
    coll.objects.link(obj)
    return obj


def auto_generate_mold(
    source: Any,
    context: Any = None,
    *,
    semantic_report: Optional[ata.SemanticAnalysisResult] = None,
    weld_tolerance_mm: float = 0.5,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    inject_fault: Optional[str] = None,
) -> AutoMoldResult:
    """Orchestrate complete automatic mold & hardware generation from Stage 11A analysis."""
    if source is None or getattr(source, "type", None) != "MESH" or getattr(source, "data", None) is None:
        return AutoMoldResult(
            source_name=getattr(source, "name", "NONE"),
            status=SKIP,
            reasons=["Geçersiz veya boş kaynak model — otomatik üretim atlandı (SKIP)"],
            summary_tr="Geçersiz model (SKIP).",
        )
    if len(source.data.vertices) < 3 or len(source.data.polygons) == 0:
        return AutoMoldResult(
            source_name=source.name,
            status=SKIP,
            reasons=[f"{source.name}: boş mesh — otomatik üretim atlandı (SKIP)"],
            summary_tr=f"{source.name}: boş mesh (SKIP).",
        )

    ctx = context if context is not None else bpy.context
    scene = getattr(ctx, "scene", None)
    props = getattr(scene, "easymold_props", None) if scene is not None else None

    # Snapshot scene & props for atomic rollback on error (Rule 3)
    props_snap = variant_runner._snapshot_props(props)
    orig_objs = set(bpy.data.objects.keys())
    orig_meshes = set(bpy.data.meshes.keys())
    orig_colls = set(bpy.data.collections.keys())

    def _step(idx: int, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(idx, 5, msg)

    decision_log: List[str] = []
    warnings: List[str] = []
    temp_weld_obj = None
    master_mesh = None
    cavity_mesh = None

    try:
        # ------------------------------------------------------------------
        # Step 1/5: Semantic Topology & Independent Component Strategy
        # ------------------------------------------------------------------
        _step(1, "Adım 1/5: Topoloji ve bağımsız bileşen analizi...")
        sem = semantic_report if semantic_report is not None else ata.analyze_semantic_topology(source)
        if sem.status == ata.SKIP:
            return AutoMoldResult(
                source_name=source.name,
                status=SKIP,
                reasons=list(sem.reasons),
                summary_tr=sem.turkish_summary,
            )

        close_islands: List[ata.ComponentInfo] = []
        far_islands: List[ata.ComponentInfo] = []
        for c in sem.components:
            if c.is_main:
                continue
            if c.min_distance_to_main_mm < float(weld_tolerance_mm):
                close_islands.append(c)
            else:
                far_islands.append(c)

        work_source = source
        welded_count = 0
        post_weld_components = sem.component_count

        if close_islands:
            temp_weld_obj, post_weld_components = _make_welded_copy(source, weld_tolerance_mm)
            work_source = temp_weld_obj
            welded_count = len(close_islands)
            for c in close_islands:
                decision_log.append(
                    f"Parça {c.component_id} ana gövdeye kaynatıldı "
                    f"(mesafe={c.min_distance_to_main_mm:.3f} mm < {weld_tolerance_mm:.2f} mm)."
                )
        else:
            post_weld_components = sem.component_count

        if inject_fault == "after_step1":
            raise RuntimeError("INJECTED_FAULT_AFTER_STEP1")

        # ------------------------------------------------------------------
        # Step 2/5: Mold Body Generation via variant_generator + multi_part_engine
        # ------------------------------------------------------------------
        _step(2, "Adım 2/5: Kalıp gövdesi oluşturuluyor...")
        hint = model_analyzer.analyze_model(work_source)
        variants = variant_generator.generate_variants(hint)
        chosen_cfg = next((v for v in variants if v.status != variant_generator.SKIP), None)
        if chosen_cfg is None:
            raise RuntimeError("Uygun kalıp varyantı üretilemedi")

        # Honor semantic recommendation if higher
        chosen_cfg.split_axis = sem.recommended_split_axis
        if props is not None:
            props.split_axis = chosen_cfg.split_axis
            props.margin = float(chosen_cfg.margin_mm)
            props.use_bolts = True
            props.use_keys = True
            props.use_sprues = True

        master_mesh, cavity_mesh, bmin, bmax, size = multi_part_engine.prepare_cavity_base(work_source, props)
        plan = variant_runner._build_cut_plan_for_config(chosen_cfg, bmin, bmax)
        coll_name = f"EM_AutoMold_{source.name}"
        existing_coll = bpy.data.collections.get(coll_name)
        if existing_coll is not None:
            utils.delete_collection(existing_coll)

        coll, piece_objs, master_obj, _vals = multi_part_engine.build_plan_into_collection(
            work_source, props, plan, coll_name, master_mesh, cavity_mesh, size, explode=False
        )
        mold_piece_names: List[str] = []
        for idx, p_obj in enumerate(piece_objs, 1):
            p_obj.name = f"EM_AutoMold_Part_{idx:02d}"
            mold_piece_names.append(p_obj.name)
        if master_obj is not None:
            master_obj.name = f"EM_AutoMold_MasterPreview"

        # Rule 2: Detached islands >= 0.5mm get dedicated separate core/insert pieces
        core_objs: List[Any] = []
        core_piece_names: List[str] = []
        margin_val = float(props.margin) if props is not None else 10.0
        for c in far_islands:
            core_obj = _create_separate_core_piece(c, margin_val, coll)
            core_objs.append(core_obj)
            core_piece_names.append(core_obj.name)
            decision_log.append(
                f"Bileşen {c.component_id}, kopuk olduğu için ayrı maça olarak üretildi "
                f"(mesafe={c.min_distance_to_main_mm:.2f} mm >= {weld_tolerance_mm:.2f} mm)."
            )

        all_mold_pieces = list(piece_objs) + list(core_objs)
        piece_aabbs = [(p, *_aabb_world(p)) for p in all_mold_pieces]

        if inject_fault == "after_step2":
            raise RuntimeError("INJECTED_FAULT_AFTER_STEP2")

        # ------------------------------------------------------------------
        # Step 3/5: Clamping Bolts (`EM_Bolt_`) & Alignment Pins (`EM_Pin_`)
        # ------------------------------------------------------------------
        _step(3, "Adım 3/5: Cıvata ve hizalama pimleri yerleştiriliyor...")
        f_rep = fastening_engine.analyze_fastening(work_source, props, result_coll=coll)

        bolt_objs: List[Any] = []
        for idx, bspec in enumerate(f_rep.bolts, 1):
            b_obj = _create_cylinder_cutter(
                f"EM_Bolt_{idx:02d}",
                Vector(bspec.start),
                Vector(bspec.end),
                radius_mm=max(float(bspec.hole_diameter) * 0.5, 1.5),
                coll=coll,
            )
            bolt_objs.append(b_obj)

        # Fallback if fastening_engine returned 0 bolts on unusual small bbox
        if not bolt_objs and len(piece_objs) >= 2:
            m_lo = Vector((bmin.x - margin_val, bmin.y - margin_val, bmin.z - margin_val))
            m_hi = Vector((bmax.x + margin_val, bmax.y + margin_val, bmax.z + margin_val))
            for idx, (fx, fy) in enumerate(((0.15, 0.15), (0.85, 0.85)), 1):
                p0 = Vector((m_lo.x + (m_hi.x - m_lo.x) * fx, m_lo.y + (m_hi.y - m_lo.y) * fy, m_lo.z - 2.0))
                p1 = Vector((p0.x, p0.y, m_hi.z + 2.0))
                bolt_objs.append(_create_cylinder_cutter(f"EM_Bolt_{idx:02d}", p0, p1, radius_mm=2.2, coll=coll))

        pin_objs: List[Any] = []
        axis_map = {'X': Vector((1, 0, 0)), 'Y': Vector((0, 1, 0)), 'Z': Vector((0, 0, 1))}
        for idx, kspec in enumerate(f_rep.keys, 1):
            k_dir = axis_map.get(kspec.axis, Vector((1, 0, 0)))
            k_loc = Vector(kspec.location)
            half_len = max(float(kspec.length) * 0.5, 3.0)
            p_obj = _create_cylinder_cutter(
                f"EM_Pin_{idx:02d}",
                k_loc - k_dir * half_len,
                k_loc + k_dir * half_len,
                radius_mm=max(float(kspec.diameter) * 0.5, 1.5),
                coll=coll,
            )
            pin_objs.append(p_obj)

        if not pin_objs:
            # Guarantee poka-yoke alignment pins on parting plane
            mid = (bmin + bmax) * 0.5
            bbox_vec = bmax - bmin
            p_dir = axis_map.get(chosen_cfg.split_axis, Vector((1, 0, 0)))
            off = Vector((0.0, bbox_vec.y * 0.4 + margin_val * 0.5, 0.0)) if chosen_cfg.split_axis != 'Y' else Vector((bbox_vec.x * 0.4 + margin_val * 0.5, 0.0, 0.0))
            for idx, sign in enumerate((1.0, -1.0), 1):
                loc = mid + off * sign
                pin_objs.append(_create_cylinder_cutter(f"EM_Pin_{idx:02d}", loc - p_dir * 4.0, loc + p_dir * 4.0, radius_mm=2.5, coll=coll))

        # ------------------------------------------------------------------
        # Step 4/5: Pouring Channels (`EM_Pour_`) & Air Vents (`EM_Vent_`)
        # ------------------------------------------------------------------
        _step(4, "Adım 4/5: Dolum ve hava kanalları yerleştiriliyor...")
        p_rep = pouring_engine.analyze_pouring(work_source, props)
        v_rep = vent_engine.analyze_venting(work_source, props)

        pour_objs: List[Any] = []
        p_entry = Vector(p_rep.entry_point) if p_rep.entry_point is not None else Vector(((bmin.x + bmax.x) * 0.5, (bmin.y + bmax.y) * 0.5, bmax.z))
        p_dir = Vector(p_rep.fill_direction).normalized() if p_rep.fill_direction.length > 1e-6 else Vector((0.0, 0.0, 1.0))
        p_len = max(margin_val + 6.0, 10.0)
        p_rad = max(float(p_rep.recommended_sprue_r_mm), float(p_rep.current_sprue_r_mm), 2.5)
        pour_objs.append(_create_cylinder_cutter("EM_Pour_01", p_entry, p_entry + p_dir * p_len, radius_mm=p_rad, coll=coll))

        vent_objs: List[Any] = []
        for idx, vspec in enumerate(v_rep.vents, 1):
            v_orig = Vector(vspec.origin)
            v_dir = Vector(vspec.direction).normalized() if vspec.direction.length > 1e-6 else Vector((0.0, 0.0, 1.0))
            v_end = Vector(vspec.exit_point) if vspec.exit_point is not None else (v_orig + v_dir * (margin_val + 4.0))
            vent_objs.append(_create_cylinder_cutter(
                f"EM_Vent_{idx:02d}",
                v_orig,
                v_end,
                radius_mm=max(float(vspec.radius_mm), 0.75),
                coll=coll,
            ))

        if not vent_objs:
            bbox_vec = bmax - bmin
            top_pt = Vector(((bmin.x + bmax.x) * 0.5 + min(bbox_vec.x * 0.2, 5.0), (bmin.y + bmax.y) * 0.5, bmax.z))
            vent_objs.append(_create_cylinder_cutter("EM_Vent_01", top_pt, top_pt + Vector((0.0, 0.0, margin_val + 4.0)), radius_mm=1.2, coll=coll))

        # Attach non-destructive BOOLEAN modifiers to intersecting mold pieces
        all_cutters = bolt_objs + pin_objs + pour_objs + vent_objs
        for cutter in all_cutters:
            c_lo, c_hi = _aabb_world(cutter)
            for p_obj, p_lo, p_hi in piece_aabbs:
                if _aabb_overlaps(c_lo, c_hi, p_lo, p_hi, pad=1.0):
                    _attach_non_destructive_boolean(p_obj, cutter)

        if inject_fault == "after_step4":
            raise RuntimeError("INJECTED_FAULT_AFTER_STEP4")

        # ------------------------------------------------------------------
        # Step 5/5: Finalize & Summary
        # ------------------------------------------------------------------
        _step(5, "Adım 5/5: Doğrulama ve rapor hazırlanıyor...")
        # Remove temporary welded working copy now that mold is built
        if temp_weld_obj is not None:
            t_mesh = temp_weld_obj.data
            bpy.data.objects.remove(temp_weld_obj, do_unlink=True)
            if t_mesh is not None and t_mesh.name in bpy.data.meshes and t_mesh.users == 0:
                bpy.data.meshes.remove(t_mesh)
            temp_weld_obj = None

        total_pieces = len(mold_piece_names) + len(core_piece_names)
        status = WARNING if (warnings or far_islands) else PASS
        summary_tr = (
            f"{source.name} otomatik kalıp üretimi [{status}]: "
            f"{len(mold_piece_names)} ana kalıp parçası + {len(core_piece_names)} ayrı maça "
            f"(toplam {total_pieces} parça), {len(bolt_objs)} cıvata, {len(pin_objs)} pim, "
            f"{len(pour_objs)} dolum kanalı, {len(vent_objs)} hava kanalı yerleştirildi."
        )
        decision_log.append(summary_tr)

        return AutoMoldResult(
            source_name=source.name,
            status=status,
            collection_name=coll.name,
            mold_piece_names=mold_piece_names,
            core_piece_names=core_piece_names,
            bolt_objects=[o.name for o in bolt_objs],
            pin_objects=[o.name for o in pin_objs],
            pour_objects=[o.name for o in pour_objs],
            vent_objects=[o.name for o in vent_objs],
            welded_component_count=welded_count,
            separate_core_count=len(core_piece_names),
            post_weld_component_count=post_weld_components,
            piece_count=total_pieces,
            decision_log=decision_log,
            warnings=warnings,
            summary_tr=summary_tr,
        )

    except Exception as exc:
        # Rule 3: Atomic rollback — leave ZERO partial mold artifacts in scene!
        for cname in list(bpy.data.collections.keys()):
            if cname not in orig_colls:
                try:
                    utils.delete_collection(bpy.data.collections[cname])
                except Exception:
                    pass
        for oname in list(bpy.data.objects.keys()):
            if oname not in orig_objs:
                try:
                    bpy.data.objects.remove(bpy.data.objects[oname], do_unlink=True)
                except Exception:
                    pass
        for mname in list(bpy.data.meshes.keys()):
            if mname not in orig_meshes:
                mdb = bpy.data.meshes.get(mname)
                if mdb is not None and mdb.users == 0:
                    try:
                        bpy.data.meshes.remove(mdb)
                    except Exception:
                        pass
        variant_runner._restore_props(props, props_snap)
        return AutoMoldResult(
            source_name=source.name,
            status=FAIL,
            decision_log=decision_log,
            warnings=["AUTO_MOLD_ROLLED_BACK"],
            reasons=[f"Otomatik kalıp üretimi hata nedeniyle geri alındı: {exc}"],
            summary_tr=f"{source.name} otomatik kalıp üretimi başarısız (geri alındı): {exc}",
        )
    finally:
        for m in (master_mesh, cavity_mesh):
            if m is not None:
                try:
                    if m.name in bpy.data.meshes and m.users == 0:
                        bpy.data.meshes.remove(m)
                except Exception:
                    pass
        if temp_weld_obj is not None:
            try:
                if temp_weld_obj.name in bpy.data.objects:
                    t_mesh = temp_weld_obj.data
                    bpy.data.objects.remove(temp_weld_obj, do_unlink=True)
                    if t_mesh is not None and t_mesh.name in bpy.data.meshes and t_mesh.users == 0:
                        bpy.data.meshes.remove(t_mesh)
            except Exception:
                pass
