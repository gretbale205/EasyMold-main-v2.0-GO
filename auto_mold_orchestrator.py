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
import uuid

import bmesh
import bpy
from mathutils import Matrix, Vector

from . import (
    advanced_topology_analyzer as ata,
    export,
    fastening_engine,
    model_analyzer,
    mold_boolean_engine,
    multi_part_engine,
    pouring_engine,
    printer_profiles,
    utils,
    variant_generator,
    variant_runner,
    vent_engine,
)

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"
SKIP = "SKIP"

HARDWARE_PREFIXES = ("EM_Bolt_", "EM_Pin_", "EM_Pour_", "EM_Vent_", "EM_Seal_", "EM_Mark_", "EM_Nut_")
HELPER_PREFIXES = (
    "EM_Draft_", "EM_CutTool_", "EM_AutoMold_", "EM_Bolt_", "EM_Pin_",
    "EM_Pour_", "EM_Vent_", "EM_Seal_", "EM_Mark_", "EM_Nut_", "EM_FitTest_", "EM_Clip_", "V1_", "V2_", "V3_",
)
GROUP_UUID_PROP = "easymold_group_uuid"
ACTIVE_GROUP_UUID_PROP = "easymold_active_group_uuid"


def resolve_real_source(context: Any = None, candidate: Any = None) -> Optional[Any]:
    """Resolve the TRUE user 3D mesh model — NEVER returns a Draft plane, CutTool, or Mold piece! (Başlıksız.blend Fix #1)"""
    ctx = context if context is not None else bpy.context
    obj = candidate if candidate is not None else getattr(ctx, "active_object", None)

    def _is_helper(o: Any) -> bool:
        if o is None or getattr(o, "type", None) != "MESH":
            return True
        n = o.name
        return any(n.startswith(p) for p in HELPER_PREFIXES) or bool(o.get("easymold_is_piece", False)) or bool(o.get("easymold_hardware_cutter", False))

    if obj is not None and not _is_helper(obj):
        resolved = utils.resolve_source(obj)
        if resolved is not None and not _is_helper(resolved):
            return resolved
        return obj

    # If a Draft object is selected, resolve its recorded source model!
    if obj is not None:
        for uc in getattr(obj, "users_collection", []):
            ds = str(uc.get("easymold_draft_source", ""))
            if ds and ds in bpy.data.objects and not _is_helper(bpy.data.objects[ds]):
                return bpy.data.objects[ds]
            ms = str(uc.get("easymold_source_name", ""))
            if ms and ms in bpy.data.objects and not _is_helper(bpy.data.objects[ms]):
                return bpy.data.objects[ms]

    # Check active draft collections
    for c in bpy.data.collections:
        ds = str(c.get("easymold_draft_source", ""))
        if ds and ds in bpy.data.objects and not _is_helper(bpy.data.objects[ds]):
            return bpy.data.objects[ds]

    # Check active mold group
    mcoll = resolve_mold_group(context=ctx)
    if mcoll is not None:
        ms = str(mcoll.get("easymold_source_name", ""))
        if ms and ms in bpy.data.objects and not _is_helper(bpy.data.objects[ms]):
            return bpy.data.objects[ms]

    # Fallback: pick any non-helper MESH in scene
    for o in bpy.data.objects:
        if not _is_helper(o) and len(o.data.polygons) > 0:
            return o
    return None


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


def _clamp_point_to_aabb(pt: Vector, lo: Vector, hi: Vector) -> Vector:
    return Vector((
        max(lo.x, min(hi.x, float(pt.x))),
        max(lo.y, min(hi.y, float(pt.y))),
        max(lo.z, min(hi.z, float(pt.z))),
    ))


def _clamp_segment_to_aabb(
    p_start: Vector,
    p_end: Vector,
    mold_lo: Vector,
    mold_hi: Vector,
    pad: float = 2.0,
) -> Tuple[Vector, Vector]:
    """Clamp cutter endpoints strictly inside [mold_lo - pad, mold_hi + pad] to prevent runaway viewport beams."""
    lo = mold_lo - Vector((pad, pad, pad))
    hi = mold_hi + Vector((pad, pad, pad))
    s = _clamp_point_to_aabb(p_start, lo, hi)
    e = _clamp_point_to_aabb(p_end, lo, hi)
    if (e - s).length < 0.5:
        d = p_end - p_start
        if d.length > 1e-6:
            d.normalize()
        else:
            d = Vector((0.0, 0.0, 1.0))
        e = _clamp_point_to_aabb(s + d * max(pad * 2.0, 4.0), lo, hi)
    return s, e


def _create_cylinder_cutter(
    name: str,
    p_start: Vector,
    p_end: Vector,
    radius_mm: float,
    coll: Any,
    segments: int = 16,
    clamp_aabb: Optional[Tuple[Vector, Vector]] = None,
) -> Any:
    """Create a cylinder mesh object aligned from `p_start` to `p_end` in `coll`."""
    if clamp_aabb is not None:
        p_start, p_end = _clamp_segment_to_aabb(p_start, p_end, clamp_aabb[0], clamp_aabb[1], pad=2.0)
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
    obj.hide_render = True
    obj["easymold_hardware_cutter"] = True
    coll.objects.link(obj)
    return obj


def _true_matrix_world(obj: Any) -> Matrix:
    """Return accurate world transform even when `obj.hide_viewport=True` (Blender 5.3 leaves matrix_world stale/identity!)."""
    if obj is None:
        return Matrix.Identity(4)
    mw = obj.matrix_world.copy()
    mb = obj.matrix_basis.copy()
    if getattr(obj, "hide_viewport", False) or (
        mw.translation.length < 1e-6 and mb.translation.length > 1e-4 and obj.parent is None
    ):
        if obj.parent is not None:
            return _true_matrix_world(obj.parent) @ obj.matrix_parent_inverse @ mb
        return mb
    return mw


def _aabb_world(obj: Any) -> Tuple[Vector, Vector]:
    """Return world-space (bmin, bmax) for a mesh object (safe even when hidden in viewport)."""
    mw = _true_matrix_world(obj)
    corners = [mw @ Vector(c) for c in obj.bound_box]
    xs = [p.x for p in corners]
    ys = [p.y for p in corners]
    zs = [p.z for p in corners]
    return Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))


def _bolt_segment_world(obj: Any) -> Tuple[Vector, Vector, int]:
    """Return exact world-space 3D endpoints (p0, p1) and primary axis index (0/1/2) of a cylinder cutter."""
    lo, hi = _aabb_world(obj)
    sz = hi - lo
    mid = (lo + hi) * 0.5
    ax = max(range(3), key=lambda i: sz[i])
    p0 = mid.copy(); p1 = mid.copy()
    p0[ax] = lo[ax]; p1[ax] = hi[ax]
    return p0, p1, ax


def _point_to_segment_dist(pt: Vector, a: Vector, b: Vector) -> float:
    """Exact 3D Euclidean distance from point `pt` to finite line segment `[a, b]`."""
    ab = b - a
    l2 = ab.length_squared
    if l2 < 1e-8:
        return float((pt - a).length)
    t = max(0.0, min(1.0, float((pt - a).dot(ab) / l2)))
    return float((pt - (a + ab * t)).length)


def _point_clear_of_cylinders(pt: Vector, cyl_objs: List[Any], min_clearance: float = 6.5) -> bool:
    """Return True iff `pt` is at least `min_clearance` mm away from the FULL 3D line segment of every cylinder."""
    for co in cyl_objs:
        p0, p1, _ax = _bolt_segment_world(co)
        if _point_to_segment_dist(pt, p0, p1) < min_clearance:
            return False
    return True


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


def _make_welded_copy(source: Any, weld_tolerance_mm: float) -> Tuple[Any, int, bool]:
    """Create a temporary working copy of `source` with nearby vertices welded and normals recalculated.

    CRITICAL SAFETY GUARD (Stage 2 Audit Fix):
    Never collapse a fine-detail watertight sculpt (e.g., 1.35M-face eagle with 0.05mm edge lengths)
    using a large global `remove_doubles(0.5mm)`! If welding would destroy manifoldness (open edges
    increase from 0 to >0) or collapse >15% of vertices on a dense mesh, abort the destructive weld
    and preserve the intact original topology.
    """
    mesh_copy = source.data.copy()
    mesh_copy.name = f"EM_TempWeld_{source.name}"
    obj_copy = bpy.data.objects.new(f"EM_TempWeld_{source.name}", mesh_copy)
    obj_copy.matrix_world = source.matrix_world.copy()
    bpy.context.scene.collection.objects.link(obj_copy)

    bm = bmesh.new()
    welded_ok = False
    try:
        bm.from_mesh(mesh_copy)
        orig_verts = len(bm.verts)
        orig_open = sum(1 for e in bm.edges if not e.is_manifold)

        # Sample edge lengths to detect high-resolution sculpts where 0.5mm would destroy surface detail
        bm.edges.ensure_lookup_table()
        n_e = len(bm.edges)
        sample_step = max(1, n_e // 500)
        edge_lens = [bm.edges[i].calc_length() for i in range(0, n_e, sample_step)]
        median_edge = sorted(edge_lens)[len(edge_lens) // 2] if edge_lens else 1.0

        if orig_verts > 5000 and median_edge < float(weld_tolerance_mm) * 1.5:
            # Dense detailed sculpt: do NOT run destructive global 0.5mm remove_doubles!
            post_components = len(ata._extract_components(bm))
            welded_ok = False
        else:
            bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=float(weld_tolerance_mm))
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
            bm.normal_update()
            post_components = len(ata._extract_components(bm))
            new_open = sum(1 for e in bm.edges if not e.is_manifold)
            if orig_open == 0 and new_open > 0 and orig_verts > 5000:
                # Welding tore a previously watertight dense mesh -> discard destructive weld!
                welded_ok = False
            else:
                bm.to_mesh(mesh_copy)
                welded_ok = True
    finally:
        bm.free()
    mesh_copy.update()
    return obj_copy, post_components, welded_ok


def _create_separate_core_piece(
    comp: ata.ComponentInfo,
    margin_mm: float,
    coll: Any,
    work_source: Any = None,
) -> Any:
    """Build a dedicated cavity-carved watertight core/insert mold block around a detached secondary component (v2.3.0)."""
    pad = max(float(margin_mm) * 0.5, 4.0)
    lo = Vector(comp.bbox_min_mm) - Vector((pad, pad, pad))
    hi = Vector(comp.bbox_max_mm) + Vector((pad, pad, pad))
    cname = f"EM_AutoMold_Core_{comp.component_id:02d}"
    mesh = utils.box_mesh(cname, lo, hi)
    obj = bpy.data.objects.new(cname, mesh)
    obj["easymold_core_component_id"] = int(comp.component_id)
    obj["easymold_obj_role"] = "CORE"
    export.set_down(obj, [Vector((0.0, 0.0, -1.0))])
    coll.objects.link(obj)

    # Roadmap Stage 3 (Section 9): Carve real product geometry out of the core block (not just a solid bounding box!)
    if work_source is not None and getattr(work_source, "type", None) == "MESH":
        orig_vol = utils.mesh_volume(obj.data)
        solvers = mold_boolean_engine._available_boolean_solvers()
        try_solvers = [s for s in ('MANIFOLD', 'EXACT', 'FLOAT') if s in solvers] or ['EXACT']
        for slv in try_solvers:
            mod = obj.modifiers.new(name="EM_CoreCarve", type='BOOLEAN')
            mod.operation = 'DIFFERENCE'
            mod.object = work_source
            mod.solver = slv
            try:
                dg = bpy.context.evaluated_depsgraph_get()
                ev = obj.evaluated_get(dg)
                carved_m = bpy.data.meshes.new_from_object(ev)
                obj.modifiers.remove(mod)
                c_vol = utils.mesh_volume(carved_m)
                if len(carved_m.polygons) >= 4 and 1.0 < c_vol < orig_vol - 0.1 and utils.open_edges(carved_m) == 0:
                    old_m = obj.data
                    obj.data = carved_m
                    carved_m.name = old_m.name
                    if old_m.users == 0:
                        bpy.data.meshes.remove(old_m)
                    obj["easymold_core_carved"] = True
                    break
                else:
                    bpy.data.meshes.remove(carved_m)
            except Exception:
                if mod.name in obj.modifiers:
                    obj.modifiers.remove(mod)
    return obj


def _build_9_piece_tiered_mold(
    source: Any,
    work_source: Any,
    props: Any,
    bmin: Vector,
    bmax: Vector,
    master_mesh: Any,
    coll_name: str,
) -> Tuple[Any, List[Any], Any]:
    """Build a 9-piece (3×3) mold divided into Alt/Orta/Ust tiers × Sol/Orta/Sag columns,
    honoring per-tier height (%), thickness (Y mm), and width (X mm).
    """
    margin = float(getattr(props, "margin", 10.0)) if props is not None else 10.0
    m_lo = bmin - Vector((margin, margin, margin))
    m_hi = bmax + Vector((margin, margin, margin))
    cx = (m_lo.x + m_hi.x) * 0.5
    cy = (m_lo.y + m_hi.y) * 0.5
    default_w = max(m_hi.x - m_lo.x, 4.0)
    default_t = max(m_hi.y - m_lo.y, 4.0)
    total_h = max(m_hi.z - m_lo.z, 6.0)

    hb = float(getattr(props, "tier_bottom_height_pct", 33.3)) if props is not None else 33.3
    hm = float(getattr(props, "tier_middle_height_pct", 33.4)) if props is not None else 33.4
    ht = float(getattr(props, "tier_top_height_pct", 33.3)) if props is not None else 33.3
    h_sum = max(hb + hm + ht, 1e-6)
    z0 = m_lo.z
    z1 = z0 + total_h * (hb / h_sum)
    z2 = z1 + total_h * (hm / h_sum)
    z3 = m_hi.z

    wb = float(getattr(props, "tier_bottom_width_mm", 0.0)) if props is not None else 0.0
    wm = float(getattr(props, "tier_middle_width_mm", 0.0)) if props is not None else 0.0
    wt = float(getattr(props, "tier_top_width_mm", 0.0)) if props is not None else 0.0

    tb = float(getattr(props, "tier_bottom_thickness_mm", 0.0)) if props is not None else 0.0
    tm = float(getattr(props, "tier_middle_thickness_mm", 0.0)) if props is not None else 0.0
    tt = float(getattr(props, "tier_top_thickness_mm", 0.0)) if props is not None else 0.0

    tiers = [
        ("Alt", z0, z1, wb if wb > 0.0 else default_w, tb if tb > 0.0 else default_t),
        ("Orta", z1, z2, wm if wm > 0.0 else default_w, tm if tm > 0.0 else default_t),
        ("Ust", z2, z3, wt if wt > 0.0 else default_w, tt if tt > 0.0 else default_t),
    ]
    cols = ("Sol", "Orta", "Sag")

    coll = bpy.data.collections.new(coll_name)
    bpy.context.scene.collection.children.link(coll)
    coll[utils.SOURCE] = source
    coll[utils.ROLE] = 'RESULT'

    master_obj = bpy.data.objects.new("EM_AutoMold_MasterPreview", master_mesh.copy())
    master_obj.data.materials.clear()
    master_obj.data.materials.append(utils.get_material('SILICONE'))
    master_obj.show_transparent = True
    coll.objects.link(master_obj)

    builder = utils.MoldBuilder(work_source, props, 'PLAN')
    piece_objs: List[Any] = []
    try:
        builder.prepare(use_layout=False)
        for tier_name, za, zb, tier_w, tier_t in tiers:
            x_min = cx - tier_w * 0.5
            col_w = tier_w / 3.0
            y_min = cy - tier_t * 0.5
            y_max = cy + tier_t * 0.5
            for c_idx, col_name in enumerate(cols):
                xa = x_min + c_idx * col_w
                xb = xa + col_w
                pname = f"EM_AutoMold_{tier_name}_{col_name}"
                cell_lo = Vector((xa, y_min, za))
                cell_hi = Vector((xb, y_max, zb))
                cell_block = builder.add_object(f"_tmp_{pname}", utils.box_mesh(f"_tmp_{pname}", cell_lo, cell_hi))
                if _aabb_overlaps(cell_lo, cell_hi, bmin, bmax, pad=0.1):
                    bres = mold_boolean_engine.safe_boolean(cell_block, builder.target, 'DIFFERENCE')
                    if not bres.ok:
                        builder.boolean(cell_block, builder.target, 'DIFFERENCE')
                piece_mesh = cell_block.data.copy()
                piece_mesh.name = pname
                p_obj = bpy.data.objects.new(pname, piece_mesh)
                p_obj["easymold_tier"] = tier_name
                p_obj["easymold_col"] = col_name
                export.set_down(p_obj, [Vector((0.0, 0.0, -1.0))])
                coll.objects.link(p_obj)
                piece_objs.append(p_obj)
    finally:
        builder.discard()

    return coll, piece_objs, master_obj


def _build_xyz_grid_mold(
    source: Any,
    work_source: Any,
    props: Any,
    bmin: Vector,
    bmax: Vector,
    master_mesh: Any,
    coll_name: str,
    nx: int,
    ny: int,
    nz: int,
) -> Tuple[Any, List[Any], Any]:
    """Build an exact `nx × ny × nz` grid mold (e.g. X=6, Y=3, Z=3) — fast native C++ manifold3d
    when available (zero open edges, 50x faster on high-poly models!), with clean Blender fallback!
    """
    margin = max(2.0, min(50.0, float(getattr(props, "margin", 10.0)))) if props is not None else 10.0
    m_lo = bmin - Vector((margin, margin, margin))
    m_hi = bmax + Vector((margin, margin, margin))
    nx = max(1, min(int(nx), 12))
    ny = max(1, min(int(ny), 12))
    nz = max(1, min(int(nz), 12))

    coll = bpy.data.collections.new(coll_name)
    bpy.context.scene.collection.children.link(coll)
    coll[utils.SOURCE] = source
    coll[utils.ROLE] = 'RESULT'

    master_obj = bpy.data.objects.new("EM_AutoMold_MasterPreview", master_mesh.copy())
    master_obj.data.materials.clear()
    master_obj.data.materials.append(utils.get_material('SILICONE'))
    master_obj.show_transparent = True
    coll.objects.link(master_obj)

    piece_objs: List[Any] = []
    # v8.2.1: Fast native C++ Manifold3D exact Cartesian grid path!
    try:
        from . import native_mesh_accelerator as _nma
        if _nma.is_available():
            w_obj, w_cr, w_manif, _wmeta = _nma.build_repaired_work_source_obj(
                work_source, max_faces=65000, voxel_div=240.0, coll=None
            )
            try:
                if w_manif is not None:
                    cav_m = _nma.carve_cavity_box_m3d(w_manif, m_lo, m_hi)
                    if cav_m is not None and not cav_m.is_empty():
                        cells = _nma.split_cavity_exact_xyz_grid_m3d(cav_m, m_lo, m_hi, nx, ny, nz)
                        for idx, (pm, cell_xyz, hint_v) in enumerate(cells, start=1):
                            pname = f"EM_AutoMold_Part_{idx:03d}"
                            p_obj = _nma.manifold_to_blender_obj(pm, pname, coll, is_piece=True)
                            p_obj["easymold_grid_cell"] = cell_xyz
                            p_obj["easymold_pull_dir"] = (float(hint_v[0]), float(hint_v[1]), float(hint_v[2]))
                            export.set_down(p_obj, [Vector((0.0, 0.0, -1.0))])
                            piece_objs.append(p_obj)
                        if piece_objs:
                            return coll, piece_objs, master_obj
            finally:
                if w_cr and w_obj is not None and w_obj is not work_source:
                    _wm = w_obj.data
                    try:
                        bpy.data.objects.remove(w_obj, do_unlink=True)
                        if _wm is not None and _wm.users == 0:
                            bpy.data.meshes.remove(_wm)
                    except Exception:
                        pass
    except Exception:
        piece_objs = []

    dx = (m_hi.x - m_lo.x) / float(nx)
    dy = (m_hi.y - m_lo.y) / float(ny)
    dz = (m_hi.z - m_lo.z) / float(nz)

    builder = utils.MoldBuilder(work_source, props, 'PLAN')
    try:
        builder.prepare(use_layout=False)
        idx = 0
        for iz in range(nz):
            za, zb = m_lo.z + iz * dz, m_lo.z + (iz + 1) * dz
            for iy in range(ny):
                ya, yb = m_lo.y + iy * dy, m_lo.y + (iy + 1) * dy
                for ix in range(nx):
                    xa, xb = m_lo.x + ix * dx, m_lo.x + (ix + 1) * dx
                    idx += 1
                    pname = f"EM_AutoMold_Part_{idx:03d}"
                    cell_lo = Vector((xa, ya, za))
                    cell_hi = Vector((xb, yb, zb))
                    cell_block = builder.add_object(f"_tmp_{pname}", utils.box_mesh(f"_tmp_{pname}", cell_lo, cell_hi))
                    if _aabb_overlaps(cell_lo, cell_hi, bmin, bmax, pad=0.1):
                        bres = mold_boolean_engine.safe_boolean(cell_block, builder.target, 'DIFFERENCE')
                        if not bres.ok:
                            builder.boolean(cell_block, builder.target, 'DIFFERENCE')
                    if len(cell_block.data.polygons) < 4:
                        continue
                    pm = cell_block.data.copy()
                    pm.name = pname
                    p_obj = bpy.data.objects.new(pname, pm)
                    p_obj["easymold_grid_cell"] = (ix + 1, iy + 1, iz + 1)
                    export.set_down(p_obj, [Vector((0.0, 0.0, -1.0))])
                    coll.objects.link(p_obj)
                    piece_objs.append(p_obj)
    finally:
        builder.discard()

    return coll, piece_objs, master_obj


def _is_concrete_mold_collection(coll: Any) -> bool:
    """Return True if `coll` is a concrete single-mold collection (NOT an empty gallery/kit parent container)."""
    if coll is None:
        return False
    role = str(coll.get("easymold_role", ""))
    if role in ("mold_gallery_30", "character_kit_mold_suite"):
        return False
    return len(get_group_pieces(coll)) > 0


def resolve_mold_group(
    context: Any = None,
    source: Any = None,
    group_uuid: Optional[str] = None,
) -> Optional[Any]:
    """Resolve the active/selected EasyMold collection (supports single molds, 30-mold gallery slots,
    character kit sub-molds, and silicone mother molds!) prioritizing the user's current 3D/Outliner selection!
    """
    ctx = context if context is not None else bpy.context
    scene = getattr(ctx, "scene", None)
    active = getattr(ctx, "active_object", None)
    selected = list(getattr(ctx, "selected_objects", []) or [])

    def _by_uuid(uid: str):
        if not uid:
            return None
        for c in bpy.data.collections:
            if c.get(GROUP_UUID_PROP) == uid and _is_concrete_mold_collection(c):
                return c
        return None

    # 1. Explicit group_uuid
    if group_uuid:
        c = _by_uuid(group_uuid)
        if c is not None:
            return c

    # 2. User's CURRENT 3D selection (active object first, then any selected mold piece / 3D label / pin / bolt!)
    sel_order: List[Any] = []
    if active is not None:
        sel_order.append(active)
    for o in selected:
        if o is not None and o is not active:
            sel_order.append(o)

    for obj in sel_order:
        uid = str(obj.get(GROUP_UUID_PROP, ""))
        if uid:
            c = _by_uuid(uid)
            if c is not None:
                return c
        for uc in getattr(obj, "users_collection", []):
            if _is_concrete_mold_collection(uc):
                return uc

    # 3. User's CURRENT Outliner active collection (e.g., clicking `EM_G30_14_...` or `EM_KitMold_P03_...` in Outliner!)
    for cand_coll in (
        getattr(ctx, "collection", None),
        getattr(getattr(getattr(ctx, "view_layer", None), "active_layer_collection", None), "collection", None),
    ):
        if _is_concrete_mold_collection(cand_coll):
            return cand_coll

    # 4. Scene-level persistent active group UUID (works even when NOTHING is selected!)
    if scene is not None:
        c = _by_uuid(str(scene.get(ACTIVE_GROUP_UUID_PROP, "")))
        if c is not None:
            return c

    # 5. Source object explicitly resolved (skipping parent gallery/kit containers!)
    if source is not None:
        c = _by_uuid(str(source.get(GROUP_UUID_PROP, "")))
        if c is not None:
            return c
        c_named = bpy.data.collections.get(f"EM_AutoMold_{source.name}")
        if _is_concrete_mold_collection(c_named):
            return c_named
        for c_it in bpy.data.collections:
            if c_it.get("easymold_source_name") == source.name and _is_concrete_mold_collection(c_it):
                return c_it

    # 6. Fallback: latest concrete mold collection in scene
    cands = [
        c for c in bpy.data.collections
        if (
            c.name.startswith(("EM_AutoMold_", "EM_G30_", "EM_KitMold_", "EM_SiliconeWorkflow_", "EM_Winner_"))
            or c.get(GROUP_UUID_PROP)
        )
        and _is_concrete_mold_collection(c)
    ]
    return cands[-1] if cands else None


def get_group_pieces(coll: Any) -> List[Any]:
    """Return all physical mold pieces belonging to `coll` (including rigid pieces, cores, mother molds & silicone inserts)."""
    if coll is None:
        return []
    _SKIP_ROLES = {"pin_male", "pin_female", "bolt", "pour", "vent", "silicone_preview", "gallery_label", "sprue"}
    return [
        o for o in coll.objects
        if o.type == 'MESH'
        and str(o.get("easymold_role", "")) not in _SKIP_ROLES
        and (
            bool(o.get("easymold_is_piece", False))
            or str(o.get("easymold_role", "")) in ("mold_piece", "mother_mold", "silicone_insert")
            or str(o.get("easymold_obj_role", "")) == "MOLD_PART"
            or o.name.startswith(("EM_AutoMold_Part_", "EM_AutoMold_Core_", "EM_MotherMold_Half_"))
            or o.get("easymold_tier") is not None
        )
    ]


def _bake_hardware_into_pieces(pieces: List[Any]) -> int:
    """Batch-apply all EM_* BOOLEAN modifiers (1 batched DIFFERENCE + 1 batched UNION per piece)
    so moving/exploding never loses pins/holes AND Blender 5.3 never hits TBB depsgraph UAF (0xc0000005, v4.5.0).
    """
    import gc
    baked_count = 0
    stale_meshes: List[Any] = []
    for p_obj in pieces:
        mods = [
            m for m in list(p_obj.modifiers)
            if m.type == 'BOOLEAN' and any(m.name.startswith(pref) for pref in HARDWARE_PREFIXES)
        ]
        diff_cutters = []
        union_cutters = []
        for mod in mods:
            c_obj = mod.object
            op = mod.operation
            p_obj.modifiers.remove(mod)
            if c_obj is None or c_obj.type != 'MESH':
                continue
            if op == 'UNION':
                union_cutters.append(c_obj)
            else:
                diff_cutters.append(c_obj)

        for op_name, cutter_list in (('DIFFERENCE', diff_cutters), ('UNION', union_cutters)):
            if not cutter_list:
                continue
            # Stage 19 Fix: Partition cutters into strictly NON-OVERLAPPING AABB batches!
            # Joining two intersecting cutters (e.g. EM_Pour_01 + EM_Pour_Funnel_01 + EM_Vent_01) into ONE mesh
            # creates a self-intersecting non-manifold cutter that causes MANIFOLD boolean to silently fail
            # (leaving the pour mouth closed!). Separating overlapping cutters into sequential clean batches
            # keeps every batch 100% manifold while still batching disjoint pins/bolts for speed!
            batches: List[List[Tuple[Any, Vector, Vector]]] = []
            for c_obj in cutter_list:
                clo, chi = _aabb_world(c_obj)
                placed_in_batch = False
                for b_grp in batches:
                    if not any(_aabb_overlaps(clo, chi, blo, bhi, pad=0.5) for _, blo, bhi in b_grp):
                        b_grp.append((c_obj, clo, chi))
                        placed_in_batch = True
                        break
                if not placed_in_batch:
                    batches.append([(c_obj, clo, chi)])

            for b_grp in batches:
                batch_cutters = [item[0] for item in b_grp]
                bm_c = bmesh.new()
                p_inv = _true_matrix_world(p_obj).inverted()
                try:
                    for c_obj in batch_cutters:
                        tmp_bm = bmesh.new()
                        tmp_bm.from_mesh(c_obj.data)
                        tmp_bm.transform(p_inv @ _true_matrix_world(c_obj))
                        tmp_m = bpy.data.meshes.new("_tmp_join_c")
                        tmp_bm.to_mesh(tmp_m)
                        tmp_bm.free()
                        bm_c.from_mesh(tmp_m)
                        bpy.data.meshes.remove(tmp_m)
                    joined_m = bpy.data.meshes.new(f"_EM_Batch_{op_name}")
                    bm_c.to_mesh(joined_m)
                finally:
                    bm_c.free()

                joined_o = bpy.data.objects.new(f"_EM_Batch_{op_name}", joined_m)
                joined_o.matrix_world = _true_matrix_world(p_obj)
                bpy.context.scene.collection.objects.link(joined_o)
                pre_lo, pre_hi = _aabb_world(p_obj)
                pre_sz = pre_hi - pre_lo
                pre_vol = max(0.0, float(utils.mesh_volume(p_obj.data)))
                pre_open = utils.open_edges(p_obj.data)
                batch_ok = False
                try:
                    solvers = mold_boolean_engine._available_boolean_solvers()
                    try_solvers = []
                    if 'MANIFOLD' in solvers and pre_open == 0:
                        try_solvers.append('MANIFOLD')
                    if 'EXACT' in solvers:
                        try_solvers.append('EXACT')
                    if 'FLOAT' in solvers:
                        try_solvers.append('FLOAT')
                    elif 'FAST' in solvers:
                        try_solvers.append('FAST')
                    if not try_solvers:
                        try_solvers.append('EXACT')

                    def _try_apply_obj(cutter_obj: Any, jitter_vec: Optional[Vector] = None) -> bool:
                        orig_mw = cutter_obj.matrix_world.copy()
                        if jitter_vec is not None:
                            cutter_obj.matrix_world = Matrix.Translation(jitter_vec) @ orig_mw
                        try:
                            # v7.2.0: Fast native C++ manifold3d hardware baking first (0 open edges, 0 TBB stalls!)
                            if pre_open == 0:
                                try:
                                    from . import native_mesh_accelerator as _nma
                                    if _nma.is_available():
                                        bak_m = p_obj.data.copy()
                                        ok_cpp, _mc = _nma.boolean_blender_obj_m3d(
                                            p_obj, cutter_obj, op_name,
                                            require_single_island=True,
                                        )
                                        if ok_cpp and len(p_obj.data.polygons) >= 4 and utils.open_edges(p_obj.data) == 0:
                                            new_vol = max(0.0, float(utils.mesh_volume(p_obj.data)))
                                            vol_bad = False
                                            if pre_vol > 10.0:
                                                if op_name == 'UNION' and (new_vol < pre_vol * 0.94 or new_vol > pre_vol * 1.45):
                                                    vol_bad = True
                                                elif op_name == 'DIFFERENCE' and (new_vol < pre_vol * 0.65 or new_vol > pre_vol * 1.05):
                                                    vol_bad = True
                                            if not vol_bad:
                                                stale_meshes.append(bak_m)
                                                return True
                                        # Rollback failed/collapsed C++ attempt cleanly
                                        bad_m = p_obj.data
                                        p_obj.data = bak_m
                                        if bad_m is not bak_m and bad_m.users == 0:
                                            stale_meshes.append(bad_m)
                                except Exception:
                                    pass

                            for slv in try_solvers:
                                mod = p_obj.modifiers.new(name=f"EM_Bake_{op_name}", type='BOOLEAN')
                                mod.operation = op_name
                                mod.object = cutter_obj
                                mod.solver = slv
                                bpy.context.view_layer.update()
                                dg = bpy.context.evaluated_depsgraph_get()
                                eval_obj = p_obj.evaluated_get(dg)
                                new_m = bpy.data.meshes.new_from_object(eval_obj)
                                p_obj.modifiers.remove(mod)
                                if len(new_m.polygons) == 0:
                                    bpy.data.meshes.remove(new_m)
                                    continue
                                if pre_open == 0 and utils.open_edges(new_m) > 0:
                                    bpy.data.meshes.remove(new_m)
                                    continue
                                # v7.2.0 Single-Island Guard: NEVER let a sealing groove, mark, or pin split a piece into 2+ islands!
                                try:
                                    from . import symmetric_cut_engine as _sce_chk
                                    if _sce_chk.count_mesh_islands(new_m) > 1:
                                        bpy.data.meshes.remove(new_m)
                                        continue
                                except Exception:
                                    pass
                                # v3.1.0 Volume-Conservation Guard: NEVER allow a hardware Boolean to collapse a mold block!
                                new_vol = max(0.0, float(utils.mesh_volume(new_m)))
                                if pre_vol > 10.0:
                                    if op_name == 'UNION' and (new_vol < pre_vol * 0.94 or new_vol > pre_vol * 1.45):
                                        bpy.data.meshes.remove(new_m)
                                        continue
                                    if op_name == 'DIFFERENCE' and (new_vol < pre_vol * 0.68 or new_vol > pre_vol * 1.05):
                                        bpy.data.meshes.remove(new_m)
                                        continue
                                tmp_o = bpy.data.objects.new("_tmp_aabb_chk", new_m)
                                tmp_o.matrix_world = p_obj.matrix_world.copy()
                                n_lo, n_hi = _aabb_world(tmp_o)
                                n_sz = n_hi - n_lo
                                bpy.data.objects.remove(tmp_o, do_unlink=True)
                                pad_lim = 6.0 if op_name == 'UNION' else 1.5
                                bloated = (
                                    n_lo.x < pre_lo.x - pad_lim or n_lo.y < pre_lo.y - pad_lim or n_lo.z < pre_lo.z - pad_lim
                                    or n_hi.x > pre_hi.x + pad_lim or n_hi.y > pre_hi.y + pad_lim or n_hi.z > pre_hi.z + pad_lim
                                )
                                collapsed = (
                                    n_sz.x < pre_sz.x - 6.0 or n_sz.y < pre_sz.y - 6.0 or n_sz.z < pre_sz.z - 6.0
                                )
                                if bloated or collapsed:
                                    bpy.data.meshes.remove(new_m)
                                    continue
                                old_m = p_obj.data
                                p_obj.data = new_m
                                new_m.name = old_m.name
                                # v4.5.0 Crash Fix: Defer mesh removal until after view_layer.update()
                                # so Blender 5.3 TBB depsgraph never dereferences a freed mesh pointer!
                                stale_meshes.append(old_m)
                                return True
                        finally:
                            if jitter_vec is not None:
                                cutter_obj.matrix_world = orig_mw
                        return False

                    batch_ok = _try_apply_obj(joined_o) or _try_apply_obj(joined_o, Vector((0.005, 0.005, 0.005)))
                    if batch_ok:
                        baked_count += len(batch_cutters)
                    elif len(batch_cutters) > 1:
                        # v3.1.0 Fallback: apply each cutter individually with micro-offset retry so 1 bad cutter never drops the batch!
                        for single_c in batch_cutters:
                            pre_lo, pre_hi = _aabb_world(p_obj)
                            pre_sz = pre_hi - pre_lo
                            pre_vol = max(0.0, float(utils.mesh_volume(p_obj.data)))
                            if _try_apply_obj(single_c) or _try_apply_obj(single_c, Vector((0.005, -0.005, 0.005))):
                                baked_count += 1
                except Exception:
                    pass
                finally:
                    bpy.data.objects.remove(joined_o, do_unlink=True)
                    if joined_m.name in bpy.data.meshes and joined_m.users == 0:
                        bpy.data.meshes.remove(joined_m)

        p_obj["easymold_baked_hardware"] = True
        p_obj["easymold_base_vert_count"] = len(p_obj.data.vertices)
        if len(p_obj.data.polygons) > 80000:
            gc.collect()

    # v4.5.0 Crash Fix: Flush depsgraph once, then safely free all deferred meshes!
    bpy.context.view_layer.update()
    for sm in stale_meshes:
        try:
            if sm is not None and sm.name in bpy.data.meshes and sm.users == 0:
                bpy.data.meshes.remove(sm)
        except Exception:
            pass
    return baked_count


def _piece_explode_direction(p: Any, c_closed: Vector, avg_center: Vector) -> Vector:
    """Compute a pin-safe outward disassembly direction for piece `p`:
    prefers its verified `easymold_pull_dir` when it points outward from the mold center so
    alignment pins slide straight out of their sockets; falls back to radial direction cleanly.
    """
    radial = c_closed - avg_center
    rad_n = radial.normalized() if radial.length > 1e-4 else Vector((0.0, 0.0, 1.0))
    pd = p.get("easymold_pull_dir")
    if pd is not None and len(pd) == 3:
        pv = Vector((float(pd[0]), float(pd[1]), float(pd[2])))
        if pv.length > 1e-4:
            pv.normalize()
            if pv.dot(rad_n) >= 0.15:
                return pv
    return rad_n


def toggle_automold_explode(
    source: Any = None,
    explode: bool = True,
    distance_mm: float = 18.0,
    *,
    context: Any = None,
    group_uuid: Optional[str] = None,
) -> Dict[str, Any]:
    """Explode or re-assemble ONLY the selected/active mold collection along each piece's true pull direction."""
    ctx = context if context is not None else bpy.context
    coll = resolve_mold_group(context=ctx, source=source, group_uuid=group_uuid)
    if coll is None:
        return {"ok": False, "moved": 0, "summary_tr": "Patlatılacak kalıp seçili değil. Sahneden bir kalıp parçasına tıklayın."}

    pieces = get_group_pieces(coll)
    if not pieces:
        return {"ok": False, "moved": 0, "summary_tr": f"'{coll.name}' koleksiyonunda patlatılacak kalıp parçası bulunamadı."}

    # Remember selected mold as scene's active mold group for follow-up actions
    gid = str(coll.get(GROUP_UUID_PROP, ""))
    if getattr(ctx, "scene", None) is not None and gid:
        ctx.scene[ACTIVE_GROUP_UUID_PROP] = gid

    # Compute center & full 3D bounds of all pieces in closed position
    centers = []
    xs, ys, zs = [], [], []
    for p in pieces:
        prev = Vector(p.get("easymold_explode_shift", (0.0, 0.0, 0.0)))
        lo, hi = _aabb_world(p)
        lo_c = lo - prev
        hi_c = hi - prev
        xs.extend([lo_c.x, hi_c.x]); ys.extend([lo_c.y, hi_c.y]); zs.extend([lo_c.z, hi_c.z])
        centers.append((lo_c + hi_c) * 0.5)
    avg_center = sum(centers, Vector((0.0, 0.0, 0.0))) / float(len(centers))
    mold_diag = (Vector((max(xs), max(ys), max(zs))) - Vector((min(xs), min(ys), min(zs)))).length if xs else 80.0
    is_slot = (coll.get("easymold_gallery_slot") is not None) or (coll.get("easymold_kit_part_id") is not None)
    if is_slot:
        # Showcase-safe travel: opens wide to inspect every alignment pin & cavity without hitting neighbor slots!
        eff_dist = max(float(distance_mm), min(mold_diag * 0.42, 46.0))
    else:
        eff_dist = max(float(distance_mm), mold_diag * 0.55, 48.0)

    moved = 0
    for p, c_closed in zip(pieces, centers):
        prev = Vector(p.get("easymold_explode_shift", (0.0, 0.0, 0.0)))
        # First return to closed position
        p.location -= prev
        if explode:
            d = _piece_explode_direction(p, c_closed, avg_center)
            shift = d * eff_dist
            p.location += shift
            p["easymold_explode_shift"] = (float(shift.x), float(shift.y), float(shift.z))
        else:
            p["easymold_explode_shift"] = (0.0, 0.0, 0.0)
        moved += 1

    action_tr = "Patlatıldı" if explode else "Birleştirildi (kapalı montaj)"
    return {
        "ok": True,
        "moved": moved,
        "collection": coll.name,
        "group_uuid": gid,
        "summary_tr": f"{coll.name}: {action_tr} ({moved} parça).",
    }


def arrange_automold_print_bed(
    context: Any = None,
    *,
    source: Any = None,
    arrange: bool = True,
    gap_mm: float = 8.0,
) -> Dict[str, Any]:
    """Arrange all printable mold pieces flat in a neat horizontal grid on the print bed (Z=0),
    or restore them back to their exact closed assembly positions."""
    ctx = context if context is not None else bpy.context
    coll = resolve_mold_group(context=ctx, source=source)
    if coll is None:
        return {"ok": False, "arranged": 0, "summary_tr": "Dizilecek kalıp grubu bulunamadı. Önce kalıp oluşturun."}

    pieces = sorted(get_group_pieces(coll), key=lambda o: o.name)
    if not pieces:
        return {"ok": False, "arranged": 0, "summary_tr": "Dizilecek kalıp parçası bulunamadı."}

    # Reset any active explode shift first
    toggle_automold_explode(source=source, context=ctx, explode=False, group_uuid=str(coll.get(GROUP_UUID_PROP, "")))

    if not arrange:
        restored = 0
        for p in pieces:
            saved = p.get("easymold_print_saved_loc", None)
            if saved is not None:
                p.location = Vector(saved)
                del p["easymold_print_saved_loc"]
                restored += 1
        coll["easymold_print_arranged"] = False
        return {
            "ok": True,
            "arranged": restored,
            "summary_tr": f"Kalıp parçaları kapalı montaj konumuna geri alındı ({len(pieces)} parça).",
        }

    # Save exact closed positions before laying out horizontally
    for p in pieces:
        if p.get("easymold_print_saved_loc", None) is None:
            p["easymold_print_saved_loc"] = (float(p.location.x), float(p.location.y), float(p.location.z))
        else:
            p.location = Vector(p["easymold_print_saved_loc"])

    # Compute neat horizontal row-by-row grid layout on Z = 0
    n = len(pieces)
    cols = max(1, int(round(math.sqrt(float(n)) * 1.35)))
    cur_x = 0.0
    cur_y = 0.0
    row_max_y = 0.0
    for idx, p in enumerate(pieces):
        lo, hi = _aabb_world(p)
        sz = hi - lo
        if idx > 0 and (idx % cols) == 0:
            cur_x = 0.0
            cur_y += row_max_y + float(gap_mm)
            row_max_y = 0.0
        # Shift so piece bottom-left rests cleanly at (cur_x, cur_y, 0.0)
        shift = Vector((cur_x - lo.x, cur_y - lo.y, -lo.z))
        p.location += shift
        cur_x += sz.x + float(gap_mm)
        row_max_y = max(row_max_y, sz.y)

    coll["easymold_print_arranged"] = True
    return {
        "ok": True,
        "arranged": len(pieces),
        "summary_tr": f"Yazdırma düzeni hazır: {len(pieces)} parça Z=0 düzleminde yatay sırayla dizildi ({gap_mm:.0f} mm boşluk).",
    }


def build_automold_animation(
    context: Any = None,
    *,
    source: Any = None,
    mode: str = "CYCLE",
    distance_mm: float = 22.0,
    frames_per_phase: int = 30,
    group_uuid: Optional[str] = None,
) -> Dict[str, Any]:
    """Bake smooth pull-direction-aware Assembly/Disassembly (Patlama/Birleşim) keyframes
    strictly onto the SELECTED mold collection without altering any other molds in the scene!
    """
    ctx = context if context is not None else bpy.context
    scene = getattr(ctx, "scene", None)
    coll = resolve_mold_group(context=ctx, source=source, group_uuid=group_uuid)
    if coll is None:
        return {"ok": False, "frames": 0, "summary_tr": "Animasyon için sahneden bir kalıp modeli seçin."}

    pieces = get_group_pieces(coll)
    if not pieces:
        return {"ok": False, "frames": 0, "summary_tr": f"'{coll.name}' içinde animasyon uygulanacak kalıp parçası yok."}

    gid = str(coll.get(GROUP_UUID_PROP, ""))
    if scene is not None and gid:
        scene[ACTIVE_GROUP_UUID_PROP] = gid

    # Reset ONLY this selected mold's pieces to closed base position first
    # Restore any saved pre-animation rest position first so re-animating mid-frame NEVER drifts!
    for p in pieces:
        if p.animation_data is not None:
            p.animation_data_clear()
        saved_base = p.get("easymold_anim_base_loc")
        if saved_base is not None and len(saved_base) == 3:
            p.location = Vector((float(saved_base[0]), float(saved_base[1]), float(saved_base[2])))
            p["easymold_explode_shift"] = (0.0, 0.0, 0.0)
    toggle_automold_explode(source=source, context=ctx, explode=False, group_uuid=gid or None)
    if getattr(ctx, "view_layer", None) is not None:
        ctx.view_layer.update()

    aabbs = [_aabb_world(p) for p in pieces]
    centers = [(lo + hi) * 0.5 for lo, hi in aabbs]
    avg_c = sum(centers, Vector((0.0, 0.0, 0.0))) / float(len(centers))
    g_lo = Vector((min(lo.x for lo, _ in aabbs), min(lo.y for lo, _ in aabbs), min(lo.z for lo, _ in aabbs)))
    g_hi = Vector((max(hi.x for _, hi in aabbs), max(hi.y for _, hi in aabbs), max(hi.z for _, hi in aabbs)))
    mold_diag = (g_hi - g_lo).length
    is_slot = (coll.get("easymold_gallery_slot") is not None) or (coll.get("easymold_kit_part_id") is not None)
    if is_slot:
        eff_dist = max(float(distance_mm), min(mold_diag * 0.45, 50.0))
    else:
        eff_dist = max(float(distance_mm), mold_diag * 0.60, 52.0)

    f_step = max(int(frames_per_phase), 10)
    m = str(mode or "CYCLE").upper()

    # Optional subtle stagger for multi-part (3+) molds so outer pieces peel slightly ahead of inner cores
    n_p = len(pieces)
    stagger_max = 6 if n_p >= 3 else 0
    end_f = 1 + f_step

    for idx, (p, c_closed) in enumerate(zip(pieces, centers)):
        base_loc = p.location.copy()
        p["easymold_anim_base_loc"] = (float(base_loc.x), float(base_loc.y), float(base_loc.z))
        d = _piece_explode_direction(p, c_closed, avg_c)
        exp_loc = base_loc + d * eff_dist
        st_off = int(round((idx / float(max(n_p - 1, 1))) * stagger_max)) if stagger_max > 0 else 0

        if m == "DISASSEMBLY":
            f0 = 1 + st_off
            f1 = f0 + f_step
            p.location = base_loc
            p.keyframe_insert(data_path="location", frame=1)
            if f0 > 1:
                p.keyframe_insert(data_path="location", frame=f0)
            p.location = exp_loc
            p.keyframe_insert(data_path="location", frame=f1)
            end_f = max(end_f, f1)
        elif m == "ASSEMBLY":
            f0 = 1 + (stagger_max - st_off)
            f1 = f0 + f_step
            p.location = exp_loc
            p.keyframe_insert(data_path="location", frame=1)
            if f0 > 1:
                p.keyframe_insert(data_path="location", frame=f0)
            p.location = base_loc
            p.keyframe_insert(data_path="location", frame=f1)
            end_f = max(end_f, f1)
        else:  # CYCLE: Closed -> Exploded -> Hold -> Closed
            f_open_0 = 1 + st_off
            f_open_1 = f_open_0 + f_step
            f_hold_end = 1 + stagger_max + f_step + 12
            f_close_0 = f_hold_end + (stagger_max - st_off)
            f_close_1 = f_close_0 + f_step
            p.location = base_loc
            p.keyframe_insert(data_path="location", frame=1)
            if f_open_0 > 1:
                p.keyframe_insert(data_path="location", frame=f_open_0)
            p.location = exp_loc
            p.keyframe_insert(data_path="location", frame=f_open_1)
            p.keyframe_insert(data_path="location", frame=f_close_0)
            p.location = base_loc
            p.keyframe_insert(data_path="location", frame=f_close_1)
            end_f = max(end_f, f_close_1)
        p.location = base_loc

    coll["easymold_has_animation"] = True
    if scene is not None:
        scene.frame_start = 1
        scene.frame_end = end_f
        scene.frame_set(1)

    return {
        "ok": True,
        "mode": m,
        "collection": coll.name,
        "group_uuid": gid,
        "pieces": len(pieces),
        "total_frames": end_f,
        "summary_tr": f"Animasyon hazır: {coll.name} ({m}, {len(pieces)} parça, 1-{end_f} kare). Space ile oynatın.",
    }


def clear_automold_animation(
    context: Any = None,
    *,
    source: Any = None,
    group_uuid: Optional[str] = None,
) -> Dict[str, Any]:
    """Clear assembly/disassembly animation keyframes ONLY on the selected mold collection and snap closed."""
    ctx = context if context is not None else bpy.context
    coll = resolve_mold_group(context=ctx, source=source, group_uuid=group_uuid)
    if coll is None:
        return {"ok": False, "cleared": 0, "summary_tr": "Animasyonu temizlenecek seçili kalıp bulunamadı."}
    pieces = get_group_pieces(coll)
    cleared = 0
    for p in pieces:
        if p.animation_data is not None:
            p.animation_data_clear()
            cleared += 1
        saved_base = p.get("easymold_anim_base_loc")
        if saved_base is not None and len(saved_base) == 3:
            p.location = Vector((float(saved_base[0]), float(saved_base[1]), float(saved_base[2])))
            p["easymold_explode_shift"] = (0.0, 0.0, 0.0)
            try:
                del p["easymold_anim_base_loc"]
            except Exception:
                pass
    toggle_automold_explode(source=source, context=ctx, explode=False, group_uuid=str(coll.get(GROUP_UUID_PROP, "")) or None)
    coll["easymold_has_animation"] = False
    return {
        "ok": True,
        "collection": coll.name,
        "cleared": cleared,
        "summary_tr": f"{coll.name}: animasyon temizlendi ({cleared} parça kapalı konuma alındı).",
    }


def auto_generate_mold(
    source: Any,
    context: Any = None,
    *,
    semantic_report: Optional[ata.SemanticAnalysisResult] = None,
    weld_tolerance_mm: float = 0.5,
    target_parts: Optional[int] = None,
    bake_hardware: bool = False,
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
            # v7.2.0: Ignore open-STL micro-triangle crumbs (volume < 15 mm3 or tiny bbox < 3 mm)
            # so broken fantasy STLs never spawn 20+ phantom 14mm solid core cubes!
            c_lo = Vector(c.bbox_min_mm)
            c_hi = Vector(c.bbox_max_mm)
            c_diag = float((c_hi - c_lo).length)
            c_box_vol = float((c_hi.x - c_lo.x) * (c_hi.y - c_lo.y) * (c_hi.z - c_lo.z))
            if c.min_distance_to_main_mm < float(weld_tolerance_mm):
                close_islands.append(c)
            elif c_diag >= 3.0 and c_box_vol >= 15.0 and len(far_islands) < 4:
                far_islands.append(c)

        work_source = source
        welded_count = 0
        post_weld_components = sem.component_count

        if close_islands:
            temp_weld_obj, post_weld_components, welded_ok = _make_welded_copy(source, weld_tolerance_mm)
            if welded_ok:
                work_source = temp_weld_obj
                welded_count = len(close_islands)
                for c in close_islands:
                    decision_log.append(
                        f"Parça {c.component_id} ana gövdeye kaynatıldı "
                        f"(mesafe={c.min_distance_to_main_mm:.3f} mm < {weld_tolerance_mm:.2f} mm)."
                    )
            else:
                # High-res sculpt protected from destructive global remove_doubles; preserve watertight source!
                t_mesh = temp_weld_obj.data
                bpy.data.objects.remove(temp_weld_obj, do_unlink=True)
                if t_mesh is not None and t_mesh.name in bpy.data.meshes and t_mesh.users == 0:
                    bpy.data.meshes.remove(t_mesh)
                temp_weld_obj = None
                work_source = source
                decision_log.append(
                    "Yüksek detaylı su geçirmez model korundu (global remove_doubles atlandı)."
                )
        else:
            post_weld_components = sem.component_count

        # v7.2.0: Pre-repair open/non-manifold source STL into a 100% watertight working solid
        # (NEVER modifies original `source`!) so cavity carving never inherits open edges!
        try:
            if utils.open_edges(work_source.data) > 0:
                from . import native_mesh_accelerator as _nma
                rep_obj, rep_created, _rep_m, rep_meta = _nma.build_repaired_work_source_obj(
                    work_source, max_faces=85000, voxel_div=230.0
                )
                if rep_created and rep_obj is not None:
                    if temp_weld_obj is not None and temp_weld_obj is not rep_obj:
                        old_tw = temp_weld_obj.data
                        bpy.data.objects.remove(temp_weld_obj, do_unlink=True)
                        if old_tw is not None and old_tw.users == 0:
                            bpy.data.meshes.remove(old_tw)
                    temp_weld_obj = rep_obj
                    work_source = rep_obj
                    # Micro-specks from broken STL are cleaned during watertight remesh; drop bogus tiny cores
                    far_islands = [
                        c for c in far_islands
                        if (Vector(c.bbox_max_mm) - Vector(c.bbox_min_mm)).length >= 6.0
                    ]
                    decision_log.append(
                        f"Açık/bozuk kaynak STL su geçirmez çalışma kopyasına onarıldı "
                        f"({rep_meta.get('repair_method', 'remesh')}, orijinal model değiştirilmedi)."
                    )
        except Exception:
            pass

        if inject_fault == "after_step1":
            raise RuntimeError("INJECTED_FAULT_AFTER_STEP1")

        # ------------------------------------------------------------------
        # Step 2/5: Accessibility-Guided Candidate Selection + Mold Body Generation (v3.8.0)
        # ------------------------------------------------------------------
        _step(2, "Adım 2/5: Gerçek erişilebilirlik analizi ve kalıp gövdesi oluşturuluyor...")
        from . import geometric_accessibility_engine as gae, topology_anatomy_analyzer as taa
        hint = model_analyzer.analyze_model(work_source)
        acc_rep = gae.analyze_directional_accessibility(work_source, pca_axes=hint.principal_axes, n_fibonacci=24, max_samples=500)
        dom_rep = taa.analyze_domain_and_topology(work_source)
        variants = [v for v in variant_generator.generate_variants(hint) if v.status != variant_generator.SKIP]
        if not variants:
            raise RuntimeError("Uygun kalıp varyantı üretilemedi")
        # v3.8.0 + v6.3.0: Rank by accessibility, preserve true 3D `best_pull_axis`, and honor physiognomy protection!
        def _var_rank_key(v):
            ax = v.split_axis if v.split_axis in ("X", "Y", "Z") else acc_rep.best_cardinal_axis
            ax_lock = float(acc_rep.cardinal_locked_ratios.get(ax, 1.0))
            meets_parts = 0 if int(v.target_parts) >= int(acc_rep.recommended_min_parts) else 1
            return (meets_parts, round(ax_lock, 4), abs(int(v.target_parts) - int(acc_rep.recommended_min_parts)))
        chosen_cfg = min(variants, key=_var_rank_key)
        bp_vec = getattr(acc_rep, "best_pull_axis", None)
        if bp_vec is not None and len(bp_vec) == 3:
            chosen_cfg.primary_pull_vector = (float(bp_vec[0]), float(bp_vec[1]), float(bp_vec[2]))

        # Choose parting axis without blindly overwriting accessibility with sem.recommended_split_axis!
        if dom_rep.protect_front_physiognomy and dom_rep.recommended_parting_axis in ("X", "Y", "Z"):
            chosen_cfg.split_axis = dom_rep.recommended_parting_axis
        elif acc_rep.best_cardinal_axis in ("X", "Y", "Z"):
            sem_ax = sem.recommended_split_axis if sem.recommended_split_axis in ("X", "Y", "Z") else acc_rep.best_cardinal_axis
            acc_lock = float(acc_rep.cardinal_locked_ratios.get(acc_rep.best_cardinal_axis, 1.0))
            sem_lock = float(acc_rep.cardinal_locked_ratios.get(sem_ax, 1.0))
            # Prefer accessibility optimum unless semantic axis is explicitly overridden or within 2% tie
            chosen_cfg.split_axis = sem_ax if (sem_lock <= acc_lock + 0.02) else acc_rep.best_cardinal_axis
        else:
            chosen_cfg.split_axis = sem.recommended_split_axis

        decision_log.append(
            f"Erişilebilirlik destekli strateji seçildi: {chosen_cfg.variant_id} "
            f"(eksen={chosen_cfg.split_axis}, 3B_vektör={chosen_cfg.primary_pull_vector}, "
            f"kilit=%{acc_rep.best_locked_ratio * 100:.1f}, küme={len(acc_rep.clusters)}, "
            f"alan={dom_rep.domain}, önerilen min parça={acc_rep.recommended_min_parts})."
        )
        if props is not None:
            props.mold_type = 'DIRECT'
            props.clamp_method = 'SCREW'
            props.bolt_count = 2
            props.mold_parts = str(chosen_cfg.target_parts) if str(chosen_cfg.target_parts) in ('2', '4') else '2'
            props.split_axis = chosen_cfg.split_axis
            # v7.2.0: NEVER overwrite the user's chosen wall thickness (`margin`)! Only set fallback if <= 0.1!
            if float(getattr(props, "margin", 0.0)) <= 0.1:
                props.margin = float(chosen_cfg.margin_mm)
            props.use_bolts = True
            props.use_keys = (str(getattr(props, "pin_shape", "CONICAL")) != "NONE")
            props.use_sprues = True

        master_mesh, cavity_mesh, bmin, bmax, size = multi_part_engine.prepare_cavity_base(work_source, props)
        coll_name = f"EM_AutoMold_{source.name}"
        existing_coll = bpy.data.collections.get(coll_name)
        if existing_coll is not None:
            utils.delete_collection(existing_coll)
        # Clean up stale empty EM_AutoMold_* collections from previous runs
        for cname in list(bpy.data.collections.keys()):
            if cname.startswith("EM_AutoMold_") and len(bpy.data.collections[cname].objects) == 0:
                try:
                    bpy.data.collections.remove(bpy.data.collections[cname])
                except Exception:
                    pass

        # Resolve requested part count (explicit arg > props.wizard_part_count > Stage 11A semantic recommendation)
        wpc = getattr(props, "wizard_part_count", "AUTO") if props is not None else "AUTO"
        req_parts = target_parts
        if req_parts is None and wpc in ("2", "4", "6", "8", "9"):
            req_parts = int(wpc)
        if req_parts is None and wpc != "CUSTOM_XYZ" and getattr(sem, "mold_part_recommendation", None) in (2, 4, 6, 8):
            chosen_cfg.target_parts = int(sem.mold_part_recommendation)
            decision_log.append(
                f"Analiz önerisi uygulandı: {chosen_cfg.target_parts} parça, ayrım ekseni={chosen_cfg.split_axis}."
            )

        mold_piece_names: List[str] = []
        piece_validations = []
        if req_parts is None and wpc == "CUSTOM_XYZ":
            nx = int(getattr(props, "draft_parts_x", 2))
            ny = int(getattr(props, "draft_parts_y", 2))
            nz = int(getattr(props, "draft_parts_z", 1))
            coll, piece_objs, master_obj = _build_xyz_grid_mold(
                source, work_source, props, bmin, bmax, master_mesh, coll_name, nx, ny, nz
            )
            mold_piece_names = [p.name for p in piece_objs]
            decision_log.append(f"Özel X×Y×Z ızgara kalıp üretildi: {nx}×{ny}×{nz} = {len(piece_objs)} parça.")
        elif req_parts == 9:
            coll, piece_objs, master_obj = _build_9_piece_tiered_mold(
                source, work_source, props, bmin, bmax, master_mesh, coll_name
            )
            mold_piece_names = [p.name for p in piece_objs]
            decision_log.append(
                "9 parçalı (3×3 Alt/Orta/Üst) katmanlı kalıp özel kalınlık/genişlik ayarlarıyla üretildi."
            )
        else:
            if req_parts in (2, 4, 6, 8):
                chosen_cfg.target_parts = int(req_parts)
                # Sync cuts_x / cuts_y / cuts_z to actually produce the requested part count!
                ax = chosen_cfg.split_axis if chosen_cfg.split_axis in ('X', 'Y', 'Z') else 'X'
                if req_parts == 2:
                    cx, cy, cz = (1, 0, 0) if ax == 'X' else ((0, 1, 0) if ax == 'Y' else (0, 0, 1))
                elif req_parts == 4:
                    cx, cy, cz = (1, 1, 0) if ax in ('X', 'Y') else (1, 0, 1)
                elif req_parts == 6:
                    cx, cy, cz = (2, 1, 0) if ax == 'X' else ((1, 2, 0) if ax == 'Y' else (2, 0, 1))
                else:  # 8
                    cx, cy, cz = (1, 1, 1)
                chosen_cfg.cuts_x, chosen_cfg.cuts_y, chosen_cfg.cuts_z = cx, cy, cz
            plan = variant_runner._build_cut_plan_for_config(chosen_cfg, bmin, bmax)
            coll, piece_objs, master_obj, piece_validations = multi_part_engine.build_plan_into_collection(
                work_source, props, plan, coll_name, master_mesh, cavity_mesh, size, explode=False
            )
            coll[utils.SOURCE] = source
            for idx, p_obj in enumerate(piece_objs, 1):
                p_obj.name = f"EM_AutoMold_Part_{idx:02d}"
                mold_piece_names.append(p_obj.name)
            if master_obj is not None:
                master_obj.name = "EM_AutoMold_MasterPreview"

        # Stage 2 Audit: Never ignore piece validations — verify positive volume, manifoldness & bounded AABB!
        expected_lo = bmin - Vector((float(props.margin) if props else 10.0,) * 3) - Vector((5.0, 5.0, 5.0))
        expected_hi = bmax + Vector((float(props.margin) if props else 10.0,) * 3) + Vector((5.0, 5.0, 5.0))
        invalid_pieces: List[str] = []
        for p_obj in piece_objs:
            p_lo, p_hi = _aabb_world(p_obj)
            p_vol = utils.mesh_volume(p_obj.data)
            p_open = utils.open_edges(p_obj.data)
            if req_parts != 9 and (
                p_lo.x < expected_lo.x or p_lo.y < expected_lo.y or p_lo.z < expected_lo.z
                or p_hi.x > expected_hi.x or p_hi.y > expected_hi.y or p_hi.z > expected_hi.z
            ):
                invalid_pieces.append(f"{p_obj.name}(OVERSIZED_AABB)")
            elif p_vol <= 1e-2:
                invalid_pieces.append(f"{p_obj.name}(INVALID_VOL={p_vol:.1f})")
            elif p_open > 0:
                warnings.append(f"OPEN_EDGES:{p_obj.name}={p_open}")
        if invalid_pieces:
            warnings.append(f"INVALID_MOLD_PIECES:{','.join(invalid_pieces)}")

        # Rule 2: Detached islands >= 0.5mm get dedicated separate core/insert pieces
        core_objs: List[Any] = []
        core_piece_names: List[str] = []
        margin_val = float(props.margin) if props is not None else 10.0
        for c in far_islands:
            core_obj = _create_separate_core_piece(c, margin_val, coll, work_source=work_source)
            core_objs.append(core_obj)
            core_piece_names.append(core_obj.name)
            decision_log.append(
                f"Bileşen {c.component_id}, kopuk olduğu için ayrı maça olarak üretildi "
                f"(mesafe={c.min_distance_to_main_mm:.2f} mm >= {weld_tolerance_mm:.2f} mm)."
            )

        all_mold_pieces = list(piece_objs) + list(core_objs)
        piece_aabbs = [(p, *_aabb_world(p)) for p in all_mold_pieces]

        # Global mold AABB for strict cutter clamping (prevents runaway viewport beams!)
        mold_lo = Vector((
            min(lo.x for _, lo, _ in piece_aabbs),
            min(lo.y for _, lo, _ in piece_aabbs),
            min(lo.z for _, lo, _ in piece_aabbs),
        ))
        mold_hi = Vector((
            max(hi.x for _, _, hi in piece_aabbs),
            max(hi.y for _, _, hi in piece_aabbs),
            max(hi.z for _, _, hi in piece_aabbs),
        ))
        clamp_box = (mold_lo, mold_hi)

        if inject_fault == "after_step2":
            raise RuntimeError("INJECTED_FAULT_AFTER_STEP2")

        # ------------------------------------------------------------------
        # Step 3/5: Split-Axis-Perpendicular Bolts (`EM_Bolt_`) & Conical Pins (`EM_Pin_`)
        # ------------------------------------------------------------------
        _step(3, "Adım 3/5: Ayrım eksenine dik cıvatalar ve konik hizalama pimleri yerleştiriliyor...")
        f_rep = fastening_engine.analyze_fastening(work_source, props, result_coll=coll)
        axis_map = {'X': Vector((1, 0, 0)), 'Y': Vector((0, 1, 0)), 'Z': Vector((0, 0, 1))}
        axis_idx_map = {'X': 0, 'Y': 1, 'Z': 2}
        split_ax = chosen_cfg.split_axis if chosen_cfg.split_axis in axis_idx_map else 'X'
        s_idx = axis_idx_map[split_ax]
        u_idx, v_idx = [k for k in (0, 1, 2) if k != s_idx]

        # Stage 20+21: Place primary split-axis clamping bolts strictly in Cyclic Disjoint Datum Lanes
        # with user-configured `bolt_diameter` AND full-shaft BVH cavity clearance!
        from . import mold_hardware_controller as mhc
        ws_bvh = None
        try:
            from mathutils.bvhtree import BVHTree
            bm_ws = bmesh.new()
            bm_ws.from_mesh(work_source.data)
            bm_ws.transform(_true_matrix_world(work_source))
            ws_bvh = BVHTree.FromBMesh(bm_ws)
            bm_ws.free()
        except Exception:
            ws_bvh = None

        bolt_objs: List[Any] = []
        if len(piece_objs) >= 2:
            bolt_d_u = float(getattr(props, "bolt_diameter", 3.0)) if props else 3.0
            bolt_c_u = float(getattr(props, "bolt_clearance", 0.2)) if props else 0.2
            bolt_r = max(bolt_d_u * 0.5 + bolt_c_u, 1.0)
            corners_uv = mhc.cyclic_tie_bolt_corners(mold_lo, mold_hi, s_idx, margin_mm=margin_val)
            for idx, (cu, cv) in enumerate(corners_uv, 1):
                p0 = Vector((0.0, 0.0, 0.0))
                p1 = Vector((0.0, 0.0, 0.0))
                p0[s_idx] = mold_lo[s_idx] - 2.0
                p1[s_idx] = mold_hi[s_idx] + 2.0
                p0[u_idx] = p1[u_idx] = cu
                p0[v_idx] = p1[v_idx] = cv
                if not mhc.is_segment_clear_of_cavity(p0, p1, ws_bvh, bmin, bmax, clearance=bolt_r + 1.5):
                    continue
                bolt_objs.append(_create_cylinder_cutter(
                    f"EM_Bolt_{idx:02d}", p0, p1, radius_mm=bolt_r, coll=coll, clamp_aabb=clamp_box
                ))
            decision_log.append(
                f"{len(bolt_objs)} adet sabitleme cıvatası (Ø{bolt_r * 2.0:.1f} mm) kademeli eksen koridoruna ({split_ax}) yerleştirildi."
            )

        # Stage 4 Audit + Stage 21: Real Registration Pairs honoring `pin_diameter_mm`
        pin_objs: List[Any] = []
        pin_pairs: List[Tuple[Any, Any, float]] = []  # (male, female_socket, split_coord)
        printer_id = getattr(props, "wizard_printer_profile", "BAMBU_256") if props else "BAMBU_256"
        tol_mm = printer_profiles.get_printer_profile(printer_id).default_tolerance_mm
        p_dir = axis_map[split_ax]
        mid_pt = (bmin + bmax) * 0.5
        split_coord = float(mid_pt[s_idx])
        edge_in = max(min(margin_val * 0.5, 5.0), 3.0)
        pin_base_r = max(float(getattr(props, "pin_diameter_mm", 5.6)) * 0.5, 1.0) if props else 2.8
        pin_tip_r = max(0.6, pin_base_r * 0.62)

        # Asymmetric poka-yoke locations on the actual parting plane (placed in mid-edge zone clear of cyclic corner bolts!)
        span_v = mold_hi[v_idx] - mold_lo[v_idx]
        pin_uv_offsets = [
            (mold_lo[u_idx] + edge_in, mid_pt[v_idx] + min(span_v * 0.10, 4.0)),
            (mold_hi[u_idx] - edge_in, mid_pt[v_idx] - min(span_v * 0.14, 5.5)),
        ]
        pin_shape = str(getattr(props, "pin_shape", "CONICAL")) if props is not None else "CONICAL"
        if pin_shape != "NONE":
            for idx, (pu, pv) in enumerate(pin_uv_offsets, 1):
                loc = Vector((0.0, 0.0, 0.0))
                loc[s_idx] = split_coord
                loc[u_idx] = pu
                loc[v_idx] = pv
                # Verify clearance from initial cyclic corner bolts; nudge along v_idx toward center if needed
                if not _point_clear_of_cylinders(loc, bolt_objs, min_clearance=pin_base_r + 3.5):
                    loc[v_idx] = mid_pt[v_idx] + (3.0 if idx == 1 else -4.0)
                male_obj, female_obj = mold_boolean_engine.create_registration_pair(
                    f"{idx:02d}",
                    loc,
                    p_dir,
                    shape=pin_shape,
                    base_radius_mm=pin_base_r,
                    tip_radius_mm=pin_tip_r,
                    height_mm=max(2.5, min(4.5, pin_base_r * 1.4)),
                    clearance_mm=tol_mm,
                    coll=coll,
                )
                pin_objs.extend([male_obj, female_obj])
                pin_pairs.append((male_obj, female_obj, split_coord))
            decision_log.append(
                f"{len(pin_pairs)} çift asimetrik {pin_shape} erkek/dişi hizalama pimi oluşturuldu (tolerans={tol_mm:.2f} mm)."
            )
        else:
            decision_log.append("Hizalama pimleri kullanıcı ayarı gereği (Pim Şekli=NONE) atlandı.")

        # ------------------------------------------------------------------
        # Step 4/5: Connected Pouring Channel (+ Funnel) & Open-to-Air Vents
        # ------------------------------------------------------------------
        _step(4, "Adım 4/5: Dış yüzeye bağlı dolum ve hava kanalları yerleştiriliyor...")
        ch_mode = str(getattr(props, "channel_placement_mode", "CUSTOM_HANDLES") if props else "CUSTOM_HANDLES").upper()
        user_pour_d_mm = max(2.0, min(30.0, float(getattr(props, "custom_pour_diameter_mm", 7.0) or 7.0))) if props is not None else 7.0
        pour_objs: List[Any] = []
        vent_objs: List[Any] = []

        if ch_mode == "MANUAL_ONLY":
            decision_log.append("Dolum ve hava kanalları kullanıcı ayarı (Yalnızca Manuel) gereği atlandı.")
        else:
            p_rep = pouring_engine.analyze_pouring(work_source, props)
            v_rep = vent_engine.analyze_venting(work_source, props)

            cast_preset_id = str(getattr(props, "wizard_cast_preset", "SILICONE_TIN")) if props else "SILICONE_TIN"
            cast_mat_id = str(getattr(props, "cast_material", "EPOXY")) if props else "EPOXY"
            cast_prof = printer_profiles.get_cast_preset(cast_preset_id)
            is_plaster = ("PLASTER" in cast_preset_id.upper() or "GYPSUM" in cast_preset_id.upper() or "PLASTER" in cast_mat_id.upper())
            is_epoxy = ("EPOXY" in cast_preset_id.upper() or "RESIN" in cast_preset_id.upper() or "EPOXY" in cast_mat_id.upper())

            custom_pour_h: List[Any] = []
            custom_vent_h: List[Any] = []
            if ch_mode == "CUSTOM_HANDLES":
                try:
                    from . import channel_handle_engine as _che
                    custom_pour_h = _che.list_channel_handles(kind="POUR", source_name=source.name, include_unassigned=True)
                    custom_vent_h = _che.list_channel_handles(kind="VENT", source_name=source.name, include_unassigned=True)
                except Exception:
                    custom_pour_h = []
                    custom_vent_h = []

            if props is not None and abs(user_pour_d_mm - 7.0) > 1e-3:
                p_rad = max(1.0, user_pour_d_mm * 0.5)
            else:
                p_rad = max(float(cast_prof.sprue_radius_mm), float(p_rep.recommended_sprue_r_mm), 3.0)
                if is_plaster:
                    p_rad = max(p_rad, 4.5)  # Wider anti-clog sprue for thick casting plaster (Non-CFD geometric rule)
                    decision_log.append(f"Alçı döküm profili (geometrik tahmin, Non-CFD): tıkanma önleyici geniş dolum yarıçapı={p_rad:.1f} mm.")
                elif is_epoxy:
                    decision_log.append("Epoksi döküm profili (geometrik tahmin, Non-CFD): kabarcık tahliye öncelikli çoklu hava kanalı aktif.")
            funnel_r = p_rad * 1.85

            ws_mw = _true_matrix_world(work_source)
            n_v = len(work_source.data.vertices)
            v_step = max(1, n_v // 8000)
            sampled_pts = [ws_mw @ work_source.data.vertices[i].co for i in range(0, n_v, v_step)]

            if custom_pour_h:
                from . import channel_handle_engine as _che
                for p_i, ho in enumerate(custom_pour_h, start=1):
                    co = _che.build_cutter_from_handle(ho, f"EM_Pour_Custom_{p_i:02d}", coll)
                    if co is not None:
                        pour_objs.append(co)
                first_mw = _true_matrix_world(custom_pour_h[0])
                pour_xy = Vector((first_mw.translation.x, first_mw.translation.y, 0.0))
                decision_log.append(f"{len(pour_objs)} kullanıcı konumlandırılmış özel dolum ağzı tutamacı uygulandı.")
            else:
                # Find highest real vertex of work_source near center XY so pour channel ALWAYS pierces the cavity!
                center_hits = [
                    pt for pt in sampled_pts
                    if (pt.x - mid_pt.x) ** 2 + (pt.y - mid_pt.y) ** 2 <= max((bmax.x - bmin.x) * 0.18, p_rad * 2.0) ** 2
                ]
                if center_hits:
                    pour_top_v = max(center_hits, key=lambda v: v.z)
                    pour_xy = Vector((pour_top_v.x, pour_top_v.y, 0.0))
                    pour_z_in = max(bmin.z + 1.0, pour_top_v.z - 2.0)
                else:
                    pour_xy = Vector((mid_pt.x, mid_pt.y, 0.0))
                    pour_z_in = max(bmin.z + 1.0, bmax.z - 2.0)

                # Guaranteed continuous & OPEN top mouth: embedded 2mm into cavity -> +3.5mm past outer top wall!
                p_cav = Vector((pour_xy.x, pour_xy.y, pour_z_in))
                p_out = Vector((pour_xy.x, pour_xy.y, mold_hi.z + 3.5))
                pour_objs.append(_create_cylinder_cutter(
                    "EM_Pour_01", p_cav, p_out, radius_mm=p_rad, coll=coll, clamp_aabb=None
                ))
                # Conical pouring funnel protruding +3.5mm past outer top face so top mouth is 100% open!
                funnel_h = min(max(margin_val * 0.65, 4.5), 8.5)
                f_mesh = bpy.data.meshes.new("EM_Pour_Funnel_01")
                fbm = bmesh.new()
                try:
                    bmesh.ops.create_cone(
                        fbm, cap_ends=True, cap_tris=False, segments=20,
                        radius1=p_rad, radius2=funnel_r, depth=funnel_h + 3.0,
                    )
                    fbm.normal_update()
                    fbm.to_mesh(f_mesh)
                finally:
                    fbm.free()
                f_mesh.update()
                funnel_obj = bpy.data.objects.new("EM_Pour_Funnel_01", f_mesh)
                funnel_obj.location = Vector((pour_xy.x, pour_xy.y, mold_hi.z + 3.0 - (funnel_h + 3.0) * 0.5))
                funnel_obj.display_type = 'WIRE'
                funnel_obj.hide_render = True
                funnel_obj["easymold_hardware_cutter"] = True
                coll.objects.link(funnel_obj)
                pour_objs.append(funnel_obj)

            # Stage 19+21+25+v8.3: Custom Vent Handles OR Multi-Peak Air Vent Detector
            if custom_vent_h:
                from . import channel_handle_engine as _che
                for v_i, ho in enumerate(custom_vent_h, start=1):
                    vo = _che.build_cutter_from_handle(ho, f"EM_Vent_Custom_{v_i:02d}", coll)
                    if vo is not None:
                        vent_objs.append(vo)
                decision_log.append(f"{len(vent_objs)} kullanıcı konumlandırılmış özel hava deliği tutamacı uygulandı.")
            else:
                user_vent_r = float(getattr(props, "vent_diameter_mm", 2.4)) * 0.5 if props is not None else 1.2
                v_rad_default = max(user_vent_r, 1.5 if is_plaster else 0.5)
                min_pour_sep = funnel_r + v_rad_default + 3.5
                vent_candidates: List[Vector] = []

                # Grid-based local top peak scan (6 x 4 XY cells) across sampled source vertices
                gx, gy = 6, 4
                dx = max((bmax.x - bmin.x) / float(gx), 1e-3)
                dy = max((bmax.y - bmin.y) / float(gy), 1e-3)
                cell_peaks: Dict[Tuple[int, int], Vector] = {}
                z_thresh = bmin.z + (bmax.z - bmin.z) * 0.45
                for pt in sampled_pts:
                    if pt.z < z_thresh:
                        continue
                    ix = min(gx - 1, max(0, int((pt.x - bmin.x) / dx)))
                    iy = min(gy - 1, max(0, int((pt.y - bmin.y) / dy)))
                    prev = cell_peaks.get((ix, iy))
                    if prev is None or pt.z > prev.z:
                        cell_peaks[(ix, iy)] = pt
                # Sort peaks highest-first; also include vent_engine peaks
                for vspec in v_rep.vents:
                    vent_candidates.append(Vector(vspec.origin))
                vent_candidates.extend(sorted(cell_peaks.values(), key=lambda v: v.z, reverse=True))

                placed_vent_xy: List[Vector] = []
                max_vents = 6 if (bmax.x - bmin.x) > 55.0 or (bmax.y - bmin.y) > 55.0 else 4
                for cand in vent_candidates:
                    if len(placed_vent_xy) >= max_vents:
                        break
                    cxy = Vector((cand.x, cand.y, 0.0))
                    # NEVER place a vent inside or touching the pour funnel!
                    if (cxy - pour_xy).length < min_pour_sep:
                        continue
                    # Keep vents well separated from each other (>= 12 mm)
                    if any((cxy - pxy).length < 12.0 for pxy in placed_vent_xy):
                        continue
                    # Keep vents clear of outer mold wall so vent stays inside solid mold block
                    if not (mold_lo.x + 3.0 <= cand.x <= mold_hi.x - 3.0 and mold_lo.y + 3.0 <= cand.y <= mold_hi.y - 3.0):
                        continue
                    # Stage 21: Ensure vent exiting straight UP (+Z) never pierces an upper overhang of the model!
                    if ws_bvh is not None:
                        v_chk_start = Vector((cand.x, cand.y, cand.z + 1.2))
                        v_chk_len = max(0.5, (mold_hi.z + 3.5) - v_chk_start.z)
                        hloc, _hn, _hi, _hd = ws_bvh.ray_cast(v_chk_start, Vector((0.0, 0.0, 1.0)), v_chk_len)
                        if hloc is not None:
                            continue
                    v_start = Vector((cand.x, cand.y, max(bmin.z + 1.0, cand.z - 1.5)))
                    v_end = Vector((cand.x, cand.y, mold_hi.z + 3.5))
                    idx_v = len(vent_objs) + 1
                    vent_objs.append(_create_cylinder_cutter(
                        f"EM_Vent_{idx_v:02d}",
                        v_start,
                        v_end,
                        radius_mm=v_rad_default,
                        coll=coll,
                        clamp_aabb=None,
                    ))
                    placed_vent_xy.append(cxy)

                # Guarantee at least 2 vents even on very small/compact models
                if len(vent_objs) < 2:
                    for sign_x in (1.0, -1.0):
                        if len(vent_objs) >= 2:
                            break
                        vx = max(mold_lo.x + 4.0, min(mold_hi.x - 4.0, pour_xy.x + sign_x * (min_pour_sep + 2.0)))
                        vy = pour_xy.y
                        cxy = Vector((vx, vy, 0.0))
                        if (cxy - pour_xy).length >= min_pour_sep * 0.85 and not any((cxy - pxy).length < 8.0 for pxy in placed_vent_xy):
                            idx_v = len(vent_objs) + 1
                            vent_objs.append(_create_cylinder_cutter(
                                f"EM_Vent_{idx_v:02d}",
                                Vector((vx, vy, max(bmin.z + 1.0, bmax.z - 2.0))),
                                Vector((vx, vy, mold_hi.z + 3.5)),
                                radius_mm=v_rad_default,
                                coll=coll,
                                clamp_aabb=None,
                            ))
                            placed_vent_xy.append(cxy)

        # Attach non-destructive BOOLEAN modifiers:
        # - Bolts, Pour, Vents -> DIFFERENCE on intersecting mold pieces
        # - Conical Pins -> UNION (Male) on -side of parting plane, DIFFERENCE (Socket) on +side!
        for cutter in (bolt_objs + pour_objs + vent_objs):
            c_lo, c_hi = _aabb_world(cutter)
            for p_obj, p_lo, p_hi in piece_aabbs:
                if _aabb_overlaps(c_lo, c_hi, p_lo, p_hi, pad=1.0):
                    _attach_non_destructive_boolean(p_obj, cutter)

        for male_obj, female_obj, sp_coord in pin_pairs:
            m_lo, m_hi = _aabb_world(male_obj)
            f_lo, f_hi = _aabb_world(female_obj)
            for p_obj, p_lo, p_hi in piece_aabbs:
                p_mid_s = 0.5 * (p_lo[s_idx] + p_hi[s_idx])
                if p_mid_s <= sp_coord and _aabb_overlaps(m_lo, m_hi, p_lo, p_hi, pad=1.0):
                    mod = p_obj.modifiers.new(name=male_obj.name, type='BOOLEAN')
                    mod.operation = 'UNION'
                    mod.object = male_obj
                    mod.show_viewport = True
                elif p_mid_s > sp_coord and _aabb_overlaps(f_lo, f_hi, p_lo, p_hi, pad=1.0):
                    _attach_non_destructive_boolean(p_obj, female_obj)

        # Assign persistent UUID & standardized object roles (Roadmap Stage 1 Section 4)
        group_uuid = str(uuid.uuid4())
        coll[GROUP_UUID_PROP] = group_uuid
        coll["easymold_source_name"] = source.name
        coll["easymold_version"] = 1
        source[GROUP_UUID_PROP] = group_uuid
        source["easymold_obj_role"] = "SOURCE"
        if scene is not None:
            scene[ACTIVE_GROUP_UUID_PROP] = group_uuid
        for p_obj in piece_objs:
            p_obj[GROUP_UUID_PROP] = group_uuid
            p_obj["easymold_is_piece"] = True
            p_obj["easymold_obj_role"] = "MOLD_PART"
            p_obj["easymold_explode_shift"] = (0.0, 0.0, 0.0)
        for c_obj in core_objs:
            c_obj[GROUP_UUID_PROP] = group_uuid
            c_obj["easymold_is_piece"] = True
            c_obj["easymold_obj_role"] = "CORE"
            c_obj["easymold_explode_shift"] = (0.0, 0.0, 0.0)
        for b_obj in bolt_objs:
            b_obj["easymold_obj_role"] = "FASTENING_HARDWARE"
        for pn_obj in pin_objs:
            pn_obj["easymold_obj_role"] = "ALIGNMENT_HARDWARE"
        for pr_obj in pour_objs:
            pr_obj["easymold_obj_role"] = "POUR_CHANNEL"
        for vn_obj in vent_objs:
            vn_obj["easymold_obj_role"] = "VENT_CHANNEL"
        for prev_o in coll.objects:
            if "MasterPreview" in prev_o.name:
                prev_o["easymold_obj_role"] = "MASTER_PREVIEW"
                prev_o.hide_viewport = True
                prev_o.hide_render = True

        # FAZ 1.2: Optionally bake hardware (bolts, conical male/female pins, pour, vents) into real mesh geometry
        # so moving/rotating/exploding pieces NEVER loses holes or registration pins!
        if bake_hardware:
            n_baked = _bake_hardware_into_pieces(all_mold_pieces)
            for h_obj in (bolt_objs + pin_objs + pour_objs + vent_objs):
                h_obj.hide_viewport = True
                h_obj.hide_render = True
            decision_log.append(
                f"Gerçek geometri: {n_baked} pim/cıvata/kanal boolean işlemi kalıp parçalarına kalıcı işlendi."
            )
            # Stage 18 / v8.2.1: For multi-piece molds (>= 4 pieces, e.g. 4, 6, 8, 9, CUSTOM_XYZ),
            # use fast C++ pinning on large grids (> 9 pieces) or mold_revision_engine on <= 9 pieces!
            if len(mold_piece_names) >= 4:
                try:
                    from . import native_mesh_accelerator as _nma_p, regional_freeform_mold_engine as _rfme_p
                    if len(mold_piece_names) > 9 and _nma_p.is_available():
                        _rp_res = _rfme_p._attach_pins_and_bolts(
                            all_mold_pieces, coll, mold_lo, mold_hi,
                            split_axis=split_ax, props=props, source=work_source,
                            only_unpinned_pieces=True, skip_bolts=True,
                        )
                        pin_objs = [o for o in coll.objects if o.name.startswith("EM_Pin_")]
                        if _rp_res.get("pins_baked", 0):
                            decision_log.append(f"C++ çoklu ızgara hizalama: +{_rp_res['pins_baked']} hizalama pimi eklendi.")
                    else:
                        from . import mold_revision_engine
                        sync_rep = mold_revision_engine.auto_repair_mold(context=ctx, source=source)
                        if sync_rep.get("added_pins", 0) or sync_rep.get("added_bolts", 0):
                            bolt_objs = [o for o in coll.objects if o.name.startswith("EM_Bolt_")]
                            pin_objs = [o for o in coll.objects if o.name.startswith("EM_Pin_")]
                            decision_log.append(
                                f"Çoklu birleşim kilidi: +{sync_rep.get('added_pins', 0)} hizalama pimi, "
                                f"+{sync_rep.get('added_bolts', 0)} çok-eksenli sabitleme cıvatası eklendi."
                            )
                except Exception:
                    pass
            # Stage 21: Apply sealing grooves & print-friendly exterior assembly marks honoring `props`!
            try:
                sm_rep = mhc.apply_sealing_and_outer_marks(coll, source=source, context=ctx, props=props)
                if sm_rep.get("seals_added", 0) or sm_rep.get("marks_added", 0):
                    decision_log.append(sm_rep["summary_tr"])
            except Exception:
                pass
            # Stage 25 (v2.4.0): Apply 6-sided hex nut pockets at outer through-bolt exits honoring `props`!
            try:
                nut_rep = mhc.apply_hex_nut_pockets(coll, context=ctx, props=props)
                if nut_rep.get("pockets_added", 0):
                    decision_log.append(nut_rep["summary_tr"])
            except Exception:
                pass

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

        # v4.4.0: Separate any disconnected floating islands created by carving complex cavities / baking hardware!
        try:
            from . import symmetric_cut_engine as sce
            sep_res = sce.separate_loose_islands(coll, min_island_vol_mm3=50.0)
            if sep_res.get("separated_objects", 0) > 0:
                mold_piece_names = [p.name for p in get_group_pieces(coll) if not p.name.startswith("EM_AutoMold_Core_")]
                decision_log.append(sep_res.get("summary_tr", ""))
        except Exception:
            pass

        total_pieces = len(mold_piece_names) + len(core_piece_names)
        if any(w.startswith("INVALID_MOLD_PIECES:") for w in warnings):
            status = FAIL
        elif warnings or far_islands:
            status = WARNING
        else:
            status = PASS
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
        # v8.2.1: NEVER leave user scene properties silently mutated after auto_generate_mold returns!
        try:
            variant_runner._restore_props(props, props_snap)
        except Exception:
            pass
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


def optimize_minimum_demoldable_mold(
    source: Any,
    context: Any = None,
    *,
    max_local_cuts: int = 6,
    bake_hardware: bool = True,
) -> Dict[str, Any]:
    """v3.2.0 Minimum-Piece-First Demoldability Optimizer:
    1. Tries 2 pieces first -> stops immediately if PRODUCTION_READY!
    2. If locked, tries 4 pieces -> keeps whichever strictly improves QA/demolding.
    3. Applies targeted LOCAL cuts ONLY on locked pieces and verifies each cut actually
       improves demoldability — automatically reverting any unhelpful cut!
    """
    from . import demolding_engine, mold_qa_validator as mqa, mold_revision_engine as mre, parting_line_engine as ple, symmetric_cut_engine as sce

    ctx = context if context is not None else bpy.context
    props = getattr(ctx.scene, "easymold_props", None)
    if source is None or getattr(source, "type", None) != "MESH":
        return {"ok": False, "summary_tr": "Optimize edilecek geçerli bir 3D mesh modeli seçili değil."}

    def _eval_state(coll_obj: Any):
        qa_rep = mqa.run_independent_mold_qa(source, coll_obj, props)
        fails = [c.check_id for c in qa_rep.checks if c.status == mqa.FAIL]
        locked_info: List[Tuple[str, Optional[Vector], Optional[Vector]]] = []
        blocked_cnt = 0
        try:
            drep = demolding_engine.run_demold_simulation(source, props, result_coll=coll_obj)
            for pr in getattr(drep, "pieces", []):
                if getattr(pr, "status", PASS) == FAIL:
                    blocked_cnt += 1
                    locked_info.append((
                        getattr(pr, "piece_name", ""),
                        getattr(pr, "collision_point", None),
                        getattr(pr, "pull_direction", None),
                    ))
        except Exception:
            pass
        return qa_rep, fails, blocked_cnt, locked_info

    attempts: List[Dict[str, Any]] = []

    # Step 1: Always try 2 pieces first!
    gen2 = auto_generate_mold(source, context=ctx, target_parts=2, bake_hardware=bake_hardware)
    coll = bpy.data.collections.get(gen2.collection_name) if gen2.collection_name else None
    if coll is None:
        return {"ok": False, "summary_tr": f"2 parçalı başlangıç kalıbı üretilemedi: {gen2.summary_tr}"}

    qa2, fails2, blk2, locked2 = _eval_state(coll)
    initial_qa = qa2.to_dict()
    attempts.append({"stage": "2_pieces", "pieces": len(get_group_pieces(coll)), "fails": fails2, "blocked": blk2, "production_ready": qa2.production_ready})

    if qa2.production_ready:
        return {
            "ok": True,
            "collection_name": coll.name,
            "best_piece_count": len(get_group_pieces(coll)),
            "production_ready": True,
            "kept_local_cuts": 0,
            "reverted_unhelpful_cuts": 0,
            "attempts": attempts,
            "initial_qa": initial_qa,
            "final_qa": qa2.to_dict(),
            "defects": [],
            "summary_tr": f"Optimizasyon tamamlandı: En az parça (2 parça) ile PRODUCTION_READY sağlandı, gereksiz kesim yapılmadı.",
        }

    cur_qa, cur_fails, cur_blk, cur_locked = qa2, fails2, blk2, locked2

    # Step 2: If 2-piece failed demold/QA, try 4-piece ladder step (cleanly deleting losing collection to prevent .001 duplicates!)
    if len(source.data.polygons) <= 500000:
        old_coll_name = coll.name
        gen4 = auto_generate_mold(source, context=ctx, target_parts=4, bake_hardware=bake_hardware)
        coll4 = bpy.data.collections.get(gen4.collection_name) if gen4.collection_name else None
        if coll4 is not None:
            qa4, fails4, blk4, locked4 = _eval_state(coll4)
            attempts.append({"stage": "4_pieces", "pieces": len(get_group_pieces(coll4)), "fails": fails4, "blocked": blk4, "production_ready": qa4.production_ready})
            if (len(fails4), blk4) < (len(cur_fails), cur_blk) or (qa4.production_ready and not cur_qa.production_ready):
                old_c = bpy.data.collections.get(old_coll_name)
                if old_c is not None and old_c != coll4:
                    utils.delete_collection(old_c)
                coll = coll4
                cur_qa, cur_fails, cur_blk, cur_locked = qa4, fails4, blk4, locked4
            else:
                # 4-piece did NOT strictly improve -> delete coll4 and revert cleanly to 2-piece!
                if coll4.name != old_coll_name:
                    utils.delete_collection(coll4)
                gen2b = auto_generate_mold(source, context=ctx, target_parts=2, bake_hardware=bake_hardware)
                coll = bpy.data.collections.get(gen2b.collection_name)
                cur_qa, cur_fails, cur_blk, cur_locked = _eval_state(coll)

    if cur_qa.production_ready:
        return {
            "ok": True,
            "collection_name": coll.name,
            "best_piece_count": len(get_group_pieces(coll)),
            "production_ready": True,
            "kept_local_cuts": 0,
            "reverted_unhelpful_cuts": 0,
            "attempts": attempts,
            "initial_qa": initial_qa,
            "final_qa": cur_qa.to_dict(),
            "defects": [],
            "summary_tr": f"Optimizasyon tamamlandı: {len(get_group_pieces(coll))} parça ile PRODUCTION_READY sağlandı.",
        }

    # Step 3: Targeted LOCAL cuts AT THE EXACT COLLISION POINT of locked pieces with benefit verification & auto-rollback!
    kept_local = 0
    reverted_local = 0
    for step_i in range(max(0, int(max_local_cuts))):
        if cur_qa.production_ready:
            break
        pcs = get_group_pieces(coll)
        if not pcs:
            break
        # Pick locked piece + exact collision point from demolding_engine!
        target_p = None
        cut_origin = None
        pull_hint = None
        if cur_locked:
            for lname, cpt, pdir in cur_locked:
                for p in pcs:
                    if p.name == lname:
                        target_p = p
                        cut_origin = cpt
                        pull_hint = pdir
                        break
                if target_p is not None:
                    break
        if target_p is None:
            target_p = max(pcs, key=lambda o: utils.mesh_volume(o.data))

        plo, phi = _aabb_world(target_p)
        psz = phi - plo
        p_center = (plo + phi) * 0.5
        # Clamp collision point safely inside piece interior (at least 4 mm from piece edges) so we never create thin slivers!
        if cut_origin is not None:
            orig_pt = Vector((
                max(plo.x + 4.0, min(phi.x - 4.0, cut_origin.x)),
                max(plo.y + 4.0, min(phi.y - 4.0, cut_origin.y)),
                max(plo.z + 4.0, min(phi.z - 4.0, cut_origin.z)),
            ))
        else:
            orig_pt = p_center

        # Pick cut axis: prefer axis perpendicular to blocked pull direction, cycling through longest axes
        axis_order = sorted(range(3), key=lambda k: psz[k], reverse=True)
        if pull_hint is not None and pull_hint.length > 1e-4:
            p_dom = max(range(3), key=lambda k: abs(pull_hint[k]))
            perp_axes = [k for k in axis_order if k != p_dom] + [p_dom]
            ax_idx = perp_axes[step_i % 3]
        else:
            ax_idx = axis_order[step_i % 3]
        nvec = Vector((1.0 if ax_idx == 0 else 0.0, 1.0 if ax_idx == 1 else 0.0, 1.0 if ax_idx == 2 else 0.0))

        target_name = target_p.name
        pre_ver = int(coll.get("easymold_version", 1))
        cres = sce.apply_plane_specs_to_mold(
            [ple.CutPlaneSpec(origin=orig_pt, normal=nvec, label=f"LocalOpt_{step_i + 1}")],
            context=ctx,
            source=source,
            sync_hardware=True,
            target_piece_names=[target_name],
        )
        if not cres.get("ok"):
            continue
        new_qa, new_fails, new_blk, new_locked = _eval_state(coll)
        improved = (len(new_fails), new_blk) < (len(cur_fails), cur_blk) or (new_qa.production_ready and not cur_qa.production_ready)
        attempts.append({
            "stage": f"local_cut_{step_i + 1}",
            "target_piece": target_name,
            "axis": ("X", "Y", "Z")[ax_idx],
            "pieces": len(get_group_pieces(coll)),
            "fails": new_fails,
            "blocked": new_blk,
            "improved": improved,
        })
        if improved:
            kept_local += 1
            cur_qa, cur_fails, cur_blk, cur_locked = new_qa, new_fails, new_blk, new_locked
        else:
            # Unhelpful cut -> automatically roll back to exact pre-cut version!
            rollback_v = max(1, int(cres.get("version", pre_ver + 1)) - 1)
            mre.restore_mold_version(coll, rollback_v)
            reverted_local += 1

    final_pcs = get_group_pieces(coll)
    defects = [{"check_id": c.check_id, "title_tr": c.title_tr, "detail_tr": c.detail_tr} for c in cur_qa.checks if c.status == mqa.FAIL]
    return {
        "ok": True,
        "collection_name": coll.name,
        "best_piece_count": len(final_pcs),
        "production_ready": cur_qa.production_ready,
        "kept_local_cuts": kept_local,
        "reverted_unhelpful_cuts": reverted_local,
        "attempts": attempts,
        "initial_qa": initial_qa,
        "final_qa": cur_qa.to_dict(),
        "defects": defects,
        "summary_tr": (
            f"Minimum Parça Optimizasyonu: {len(final_pcs)} parça "
            f"(Üretime Hazır={cur_qa.production_ready}, tutulan lokal kesim={kept_local}, "
            f"geri alınan faydasız kesim={reverted_local}, kalan FAIL={len(defects)})."
        ),
    }


def smart_auto_mold_decision(
    source: Any,
    context: Any = None,
    props: Any = None,
    *,
    prefer_regional_on_organic: bool = True,
    max_candidates: int = 3,
) -> Dict[str, Any]:
    """v6.3.0 / v7.0.0 Primary Autonomous Decision Router.

    Routes models intelligently instead of forcing every shape through a cardinal grid:
      1. Runs `topology_anatomy_analyzer` + `anatomical_region_visualizer`.
      2. If organic / anatomical or `hard_zone_pct >= 8%` (and `prefer_regional_on_organic`),
         runs `adaptive_region_selector.generate_best_regional_candidate()` FIRST to evaluate
         diverse regional/free-form strategies under strict RAM/time budgets.
      3. If no rigid regional candidate passes QA on high-undercut organic sculpts, keeps
         honest `production_ready=False` and surfaces the Silicone + Mother Mold alternative.
      4. For simple prismatic/CAD models (`hard_zone_pct < 8%`), uses fast cardinal/grid
         `auto_generate_mold()` as the primary fast path (and keeps it as fallback!).
    """
    from . import (
        adaptive_region_selector as ars,
        anatomical_region_visualizer as arv,
        mold_qa_validator,
        topology_anatomy_analyzer as taa,
    )

    ctx = context if context is not None else bpy.context
    if props is None and hasattr(ctx, "scene"):
        props = getattr(ctx.scene, "easymold_props", None)

    dom = taa.analyze_domain_and_topology(source)
    decomp = arv.decompose_geometric_regions(source)
    is_complex_organic = (
        dom.domain in (taa.DOMAIN_ANATOMY, taa.DOMAIN_HYBRID)
        or dom.hard_zone_pct >= 8.0
        or dom.hard_zone_count >= 1
    )

    if prefer_regional_on_organic and is_complex_organic:
        ars_res = ars.generate_best_regional_candidate(
            source, props, context=ctx, max_candidates=max_candidates, keep_failed_best=True,
            decomposition=decomp,
        )
        ars_res["route"] = "ADAPTIVE_REGIONAL_PRIMARY"
        ars_res["domain"] = dom.to_dict()
        ars_res["decomposition"] = decomp
        return ars_res

    # Simple CAD/prismatic part -> fast cardinal grid path (Basit / Hızlı)
    ares = auto_generate_mold(source, context=ctx, bake_hardware=True)
    coll = resolve_mold_group(context=ctx, source=source)
    qa = mold_qa_validator.run_independent_mold_qa(source, coll, props) if coll is not None else None
    ready = bool(qa and qa.production_ready)
    if coll is not None:
        coll["easymold_production_ready"] = ready
    return {
        "ok": ares.status != FAIL,
        "production_ready": ready,
        "route": "GRID_FAST_FALLBACK",
        "collection": coll,
        "result": {
            "ok": ares.status != FAIL,
            "production_ready": ready,
            "piece_count": len(get_group_pieces(coll)) if coll is not None else 0,
            "qa_report": qa.to_dict() if qa is not None else {},
            "summary_tr": ares.summary_tr,
        },
        "candidates": [
            {
                "strategy_id": "GRID_FAST_FALLBACK",
                "title_tr": "Basit / Hızlı Kardinal Kalıp",
                "ok": ares.status != FAIL,
                "production_ready": ready,
                "piece_count": len(get_group_pieces(coll)) if coll is not None else 0,
            }
        ],
        "alternatives": [],
        "domain": dom.to_dict(),
        "decomposition": decomp,
        "stopped_reason": "",
        "warning": "" if ready else "Kardinal kalıp bağımsız QA'dan geçemedi; serbest açılı bölgesel kalıp deneyin.",
    }
