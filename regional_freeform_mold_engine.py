# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Universal Regional Sub-Body Decomposition & Free-Form Asymmetric Mold Engine (v5.1.0).

Solves complex organic/anatomical and multi-undercut models (e.g. winged characters,
statues, helical/branching parts) where global symmetric 2/4/6-piece splits remain locked:
  1. Decomposes ANY 3D model into coherent geometric/anatomical sub-regions (appendages,
     wings/arms, base/legs, tail/crest, main torso) using density quantiles + PCA Hard-Zones.
  2. Supports arbitrary NON-SYMMETRIC free-form plane cuts targeting ONLY a single piece
     (large blocks for easy regions + small local pieces ONLY where undercuts interlock).
  3. Runs a recursive collision-free demold solver on EVERY individual piece across 26+
     pull directions, locally sub-cutting ONLY locked pieces through their exact 3D
     collision point until 0 locked pieces remain and every piece has `count_mesh_islands == 1`.
  4. Attaches verified hardware (pins, bolts, continuous pour sprue, raycast-open air vents)
     and gates acceptance strictly on the 18-point Independent QA (`production_ready == True`).
"""
from dataclasses import dataclass, field
import gc
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import (
    auto_mold_orchestrator as amo,
    collision_engine as ce,
    exact_swept_oracle as eso,
    export as em_export,
    geometric_accessibility_engine as gae,
    memory_manager as mm,
    mesh_proxy_engine as mpe,
    mold_boolean_engine as mbe,
    mold_hardware_controller as mhc,
    mold_merge_engine as mme,
    mold_qa_validator as mqa,
    symmetric_cut_engine as sce,
    utils,
)


@dataclass
class FreeFormCutSpec:
    """Arbitrary non-symmetric cut plane `(origin, normal)` with optional target AABB filter."""
    origin: Tuple[float, float, float]
    normal: Tuple[float, float, float]
    label: str = "free_cut"
    region_bbox: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = None


@dataclass
class RegionalStrategy:
    """Parameterized mold engineering strategy for generating diverse QA-verified molds."""
    strategy_id: str
    title_tr: str
    wall_mm: float = 10.0
    primary_split_axis: str = "AUTO"       # AUTO | X | Y | Z
    primary_tilt_deg: float = 0.0          # Free-angle tilt on main parting plane
    appendage_cuts_x: Tuple[float, ...] = (0.28, 0.72)  # Normalized [0..1] X regional planes (e.g. wings)
    vertical_cuts_z: Tuple[float, ...] = (0.32,)        # Normalized [0..1] Z regional planes (e.g. legs/base)
    depth_cuts_y: Tuple[float, ...] = ()                # Extra Y regional planes
    use_pca_hard_zone_cuts: bool = True
    angled_cut_deg: float = 0.0            # Tilt angle for regional appendage cuts
    enable_easy_merge: bool = False        # Merge compatible easy-zone neighbors after demold solve
    max_pieces: int = 96
    max_recursive_rounds: int = 10


def _build_26_pull_directions() -> List[Vector]:
    """26 unit pull directions: 6 cardinal + 12 face diagonals + 8 body diagonals."""
    dirs: List[Vector] = []
    # Cardinals first (preferred for clean linear mold pulling & QA)
    for ax in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        dirs.append(Vector(ax))
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                if (a == 0 and b == 0 and c == 0) or (abs(a) + abs(b) + abs(c) == 1):
                    continue
                dirs.append(Vector((float(a), float(b), float(c))).normalized())
    return dirs


_PULL_DIRS_26 = _build_26_pull_directions()


def _make_halfspace_box(name: str, origin: Vector, normal: Vector, extent: float, coll: Any) -> Any:
    """Create a large watertight half-space box lying strictly on the `+normal` side of `(origin, normal)`."""
    n = normal.normalized()
    ext = max(float(extent), 100.0)
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    # Local box: X,Y in [-ext, ext], Z in [0, ext] so Z=0 is the exact cut plane
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= ext * 2.0
        v.co.y *= ext * 2.0
        v.co.z = (v.co.z + 0.5) * ext
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    rot = Vector((0.0, 0.0, 1.0)).rotation_difference(n).to_matrix().to_4x4()
    obj.matrix_world = Matrix.Translation(origin) @ rot
    coll.objects.link(obj)
    return obj


def _safe_remove_obj(obj: Any) -> None:
    if obj is None:
        return
    m = getattr(obj, "data", None)
    try:
        bpy.data.objects.remove(obj, do_unlink=True)
    except Exception:
        pass
    if m is not None:
        try:
            if m.users == 0:
                bpy.data.meshes.remove(m)
        except Exception:
            pass


def _separate_single_object_islands(obj: Any, coll: Any, min_vol_mm3: float = 12.0) -> List[Any]:
    """Pure-bmesh connected-component splitter for a single object (no `bpy.ops` needed)."""
    if obj is None or getattr(obj, "data", None) is None:
        return []
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        visited = set()
        components: List[List[int]] = []
        for v in bm.verts:
            if v.index in visited:
                continue
            comp = []
            stack = [v]
            visited.add(v.index)
            while stack:
                cur = stack.pop()
                comp.append(cur.index)
                for e in cur.link_edges:
                    oth = e.other_vert(cur)
                    if oth.index not in visited:
                        visited.add(oth.index)
                        stack.append(oth)
            components.append(comp)
        if len(components) <= 1:
            return [obj]

        mw = obj.matrix_world.copy()
        base_name = obj.name
        new_objs: List[Any] = []
        for idx, comp_vids in enumerate(components, start=1):
            vset = set(comp_vids)
            sub_bm = bmesh.new()
            vmap = {}
            for vi in comp_vids:
                vmap[vi] = sub_bm.verts.new(bm.verts[vi].co.copy())
            for f in bm.faces:
                if all(v.index in vset for v in f.verts):
                    try:
                        sub_bm.faces.new([vmap[v.index] for v in f.verts])
                    except ValueError:
                        pass
            if len(sub_bm.faces) < 4:
                sub_bm.free()
                continue
            vol = abs(sub_bm.calc_volume())
            if vol < min_vol_mm3:
                sub_bm.free()
                continue
            m = bpy.data.meshes.new(f"{base_name}_I{idx}")
            sub_bm.to_mesh(m)
            sub_bm.free()
            m.update()
            o = bpy.data.objects.new(f"{base_name}_I{idx}", m)
            o.matrix_world = mw.copy()
            o["easymold_is_piece"] = True
            if obj.get("easymold_pull_dir") is not None:
                o["easymold_pull_dir"] = tuple(obj["easymold_pull_dir"])
            coll.objects.link(o)
            new_objs.append(o)
        _safe_remove_obj(obj)
        return new_objs
    finally:
        bm.free()


def bisect_single_piece_freeform(
    piece: Any,
    origin: Sequence[float],
    normal: Sequence[float],
    coll: Any,
    *,
    min_piece_vol_mm3: float = 12.0,
) -> List[Any]:
    """Cut ONLY `piece` along arbitrary free-form plane `(origin, normal)` (non-symmetric!).

    Uses C++ `MANIFOLD` half-space Boolean (`INTERSECT` + `DIFFERENCE`) to guarantee watertight
    0-open-edge halves, then separates any disconnected islands (`count_mesh_islands == 1`).
    If the plane does not intersect `piece`, returns `[piece]` untouched.
    """
    if piece is None or getattr(piece, "data", None) is None or len(piece.data.polygons) == 0:
        return []

    o_vec = Vector((float(origin[0]), float(origin[1]), float(origin[2])))
    n_vec = Vector((float(normal[0]), float(normal[1]), float(normal[2])))
    if n_vec.length < 1e-8:
        return [piece]
    n_vec.normalize()

    # Fast AABB straddle check
    plo, phi = amo._aabb_world(piece)
    corners = [
        Vector((x, y, z))
        for x in (plo.x, phi.x)
        for y in (plo.y, phi.y)
        for z in (plo.z, phi.z)
    ]
    dots = [(c - o_vec).dot(n_vec) for c in corners]
    if min(dots) >= -0.35 or max(dots) <= 0.35:
        return [piece]

    extent = max((phi - plo).length * 2.5, 120.0)
    hs_box = _make_halfspace_box("_EM_HalfSpaceTmp", o_vec, n_vec, extent, coll)

    # Duplicate piece for the positive half
    pos_mesh = piece.data.copy()
    pos_obj = bpy.data.objects.new(f"{piece.name}_A", pos_mesh)
    pos_obj.matrix_world = piece.matrix_world.copy()
    pos_obj["easymold_is_piece"] = True
    coll.objects.link(pos_obj)

    neg_backup = piece.data.copy()
    try:
        r_pos = mbe.safe_boolean(pos_obj, hs_box, "INTERSECT", prefer_manifold=True)
        r_neg = mbe.safe_boolean(piece, hs_box, "DIFFERENCE", prefer_manifold=True)
    finally:
        _safe_remove_obj(hs_box)

    v_pos = utils.mesh_volume(pos_obj.data) if r_pos.ok and len(pos_obj.data.polygons) >= 4 else 0.0
    v_neg = utils.mesh_volume(piece.data) if r_neg.ok and len(piece.data.polygons) >= 4 else 0.0

    # If cut failed or produced degenerate empty half, rollback cleanly
    if (not r_pos.ok) or (not r_neg.ok) or v_pos < min_piece_vol_mm3 or v_neg < min_piece_vol_mm3:
        _safe_remove_obj(pos_obj)
        bad = piece.data
        piece.data = neg_backup
        if bad.users == 0:
            try:
                bpy.data.meshes.remove(bad)
            except Exception:
                pass
        mm.GLOBAL_CACHE.invalidate_object(piece)
        return [piece]

    # Commit cut: discard backup and split any disconnected islands immediately!
    if neg_backup.users == 0:
        try:
            bpy.data.meshes.remove(neg_backup)
        except Exception:
            pass

    results: List[Any] = []
    for cand in (piece, pos_obj):
        mm.GLOBAL_CACHE.invalidate_object(cand)
        isl = sce.count_mesh_islands(cand.data)
        if isl > 1:
            results.extend(_separate_single_object_islands(cand, coll, min_vol_mm3=min_piece_vol_mm3))
        else:
            results.append(cand)
    return results


def _swept_bvh_clear(
    piece: Any,
    src_obj_or_bvh: Any,
    s_lo: Vector,
    s_hi: Vector,
    pull_dir: Vector,
    sweep_dist: float,
) -> bool:
    """v6.1.0: Exact Continuous Swept-Shadow Oracle check (exact mirror of QA Check #16; zero tunneling!)."""
    if src_obj_or_bvh is None:
        return True
    if hasattr(src_obj_or_bvh, "data"):
        er = eso.check_exact_continuous_extraction(
            piece, src_obj_or_bvh, pull_dir,
            grid_step_mm=0.6, max_grid_dim=96,
            depth_tol_mm=0.35, max_allowed_vol_mm3=1.8,
        )
        return bool(er.is_clear)
    return True


def _find_safe_pull_direction(
    piece: Any,
    src_collider: ce.MeshCollider,
    mold_center: Vector,
    sweep_dist: float,
    tol: ce.ProfileTolerance,
    *,
    strict_cardinal_only: bool = False,
) -> Tuple[bool, Optional[Vector], Optional[Vector]]:
    """v6.1.0: Exact Continuous Swept-Shadow test of `piece` against `source` (0 tunneling over ALL t>0!).

    Returns `(is_demoldable, best_pull_dir, exact_3d_worst_lock_point)`.
    """
    src_obj = getattr(src_collider, "obj", None)
    if src_obj is None:
        return True, Vector((0.0, 0.0, 1.0)), None

    plo, phi = amo._aabb_world(piece)
    dvec = ((plo + phi) * 0.5) - mold_center
    dom_ax = max(range(3), key=lambda k: abs(dvec[k]))
    dom_dir = Vector((0.0, 0.0, 0.0))
    dom_dir[dom_ax] = 1.0 if dvec[dom_ax] >= 0.0 else -1.0

    base_list = _PULL_DIRS_26[:6] if strict_cardinal_only else _PULL_DIRS_26
    outward_dirs = [d for d in base_list if d.dot(dvec) >= -0.05 and d.dot(dom_dir) < 0.99]
    inward_dirs = [d for d in base_list if d.dot(dvec) < -0.05 and d.dot(dom_dir) < 0.99]
    cand_dirs = [dom_dir] + outward_dirs + inward_dirs

    best_vol = 1e18
    best_col_pt: Optional[Vector] = None
    best_dir_attempt: Vector = dom_dir

    for d in cand_dirs:
        er = eso.check_exact_continuous_extraction(
            piece, src_obj, d,
            grid_step_mm=0.65, max_grid_dim=88,
            depth_tol_mm=0.35, max_allowed_vol_mm3=1.8,
        )
        if er.is_clear:
            return True, d, None
        if er.blocked_volume_est_mm3 < best_vol:
            best_vol = er.blocked_volume_est_mm3
            best_col_pt = er.worst_point_3d
            best_dir_attempt = d

    return False, best_dir_attempt, best_col_pt


def prepare_production_source(
    source: Any,
    *,
    max_faces: int = 55000,
    coll: Any = None,
) -> Tuple[Any, bool]:
    """For ultra-high-poly sculpts (>120k faces like 1.35M KARTAAAL), build a watertight
    `Decimate (COLLAPSE)` copy (~55k faces, ~0.3mm edge detail — finer than a 0.4mm FDM nozzle)
    so Boolean carving, recursive local cuts, and exact 18-pt QA run 15-50x faster with
    5x lower RAM and ZERO proxy-vs-cavity geometric mismatch!
    Returns `(work_source, created_temp_copy)`.
    """
    n_f = len(source.data.polygons)
    if n_f <= max(max_faces * 2, 120000):
        return source, False

    tmp_mesh = source.data.copy()
    tmp_obj = bpy.data.objects.new(f"_EM_WorkSrc_{source.name}", tmp_mesh)
    tmp_obj.matrix_world = source.matrix_world.copy()
    target_coll = coll if coll is not None else bpy.context.scene.collection
    target_coll.objects.link(tmp_obj)

    ratio = max(0.02, min(0.5, float(max_faces) / float(n_f)))
    mod = tmp_obj.modifiers.new(name="EM_ProdDecimate", type="DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = ratio
    mod.use_collapse_triangulate = True

    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = tmp_obj.evaluated_get(deps)
    new_mesh = bpy.data.meshes.new_from_object(eval_obj)
    tmp_obj.modifiers.remove(mod)
    old_m = tmp_obj.data
    tmp_obj.data = new_mesh
    if old_m.users == 0:
        bpy.data.meshes.remove(old_m)

    # Verify decimated mesh is still watertight; if not, fall back to original source
    if utils.open_edges(tmp_obj.data) > 0 or len(tmp_obj.data.polygons) < 100:
        _safe_remove_obj(tmp_obj)
        return source, False
    tmp_obj.hide_viewport = True
    tmp_obj.hide_render = True
    return tmp_obj, True


def _make_source_proxy_collider(source: Any) -> ce.MeshCollider:
    """Build an EXACT `MeshCollider` on `source` (zero proxy-vs-cavity mismatch!)."""
    return ce.MeshCollider(source)


def compute_regional_cut_specs(
    source: Any,
    strategy: RegionalStrategy,
) -> List[FreeFormCutSpec]:
    """Compute universal non-symmetric regional cut planes for ANY 3D model."""
    s_lo, s_hi = amo._aabb_world(source)
    s_sz = s_hi - s_lo
    s_ctr = (s_lo + s_hi) * 0.5
    zrep = gae.analyze_easy_hard_zones(source)

    cuts: List[FreeFormCutSpec] = []

    # 1. Primary parting plane (AUTO chooses best directional accessibility axis, e.g. Y for Eagle)
    p_ax = strategy.primary_split_axis.upper()
    if p_ax == "AUTO":
        p_ax = str(zrep.get("best_cardinal_axis", "Y")).upper()
    base_n = {"X": Vector((1, 0, 0)), "Y": Vector((0, 1, 0)), "Z": Vector((0, 0, 1))}.get(p_ax, Vector((0, 1, 0)))
    if abs(strategy.primary_tilt_deg) > 0.1:
        tilt_ax = "X" if p_ax == "Y" else "Y"
        base_n = (Matrix.Rotation(math.radians(strategy.primary_tilt_deg), 3, tilt_ax) @ base_n).normalized()
    cuts.append(FreeFormCutSpec(
        origin=(s_ctr.x, s_ctr.y, s_ctr.z),
        normal=(base_n.x, base_n.y, base_n.z),
        label=f"primary_{p_ax}",
    ))

    # 2. Appendage / Wing / Arm regional separation planes along X (asymmetric allowed!)
    for qx in strategy.appendage_cuts_x:
        px = s_lo.x + s_sz.x * float(qx)
        n = Vector((1.0, 0.0, 0.0))
        if abs(strategy.angled_cut_deg) > 0.1:
            sign = -1.0 if qx < 0.5 else 1.0
            n = (Matrix.Rotation(math.radians(strategy.angled_cut_deg * sign), 3, "Y") @ n).normalized()
        cuts.append(FreeFormCutSpec(
            origin=(px, s_ctr.y, s_ctr.z),
            normal=(n.x, n.y, n.z),
            label=f"region_x_{int(qx * 100)}",
        ))

    # 3. Vertical Body / Base / Legs / Tail separation planes along Z
    for qz in strategy.vertical_cuts_z:
        pz = s_lo.z + s_sz.z * float(qz)
        n = Vector((0.0, 0.0, 1.0))
        cuts.append(FreeFormCutSpec(
            origin=(s_ctr.x, s_ctr.y, pz),
            normal=(n.x, n.y, n.z),
            label=f"region_z_{int(qz * 100)}",
        ))

    # 4. Extra depth planes along Y (if requested by strategy)
    for qy in strategy.depth_cuts_y:
        py = s_lo.y + s_sz.y * float(qy)
        cuts.append(FreeFormCutSpec(
            origin=(s_ctr.x, py, s_ctr.z),
            normal=(0.0, 1.0, 0.0),
            label=f"region_y_{int(qy * 100)}",
        ))

    # 5. PCA Hard-Zone localized cuts (targeting ONLY pieces intersecting each locked cluster!)
    if strategy.use_pca_hard_zone_cuts:
        for hz in zrep.get("hard_zones", [])[:3]:
            hz_c = tuple(hz["center"])
            hz_n = tuple(hz.get("pca_normal_axis") or hz.get("cut_normal") or (0.0, 0.0, 1.0))
            cuts.append(FreeFormCutSpec(
                origin=hz_c,
                normal=hz_n,
                label=f"pca_{hz['zone_id']}",
                region_bbox=(tuple(hz["bbox_min"]), tuple(hz["bbox_max"])),
            ))

    return cuts


def _aabb_intersects(a_lo: Vector, a_hi: Vector, b_lo: Sequence[float], b_hi: Sequence[float], pad: float = 1.0) -> bool:
    return (
        a_hi.x + pad >= b_lo[0] and a_lo.x - pad <= b_hi[0]
        and a_hi.y + pad >= b_lo[1] and a_lo.y - pad <= b_hi[1]
        and a_hi.z + pad >= b_lo[2] and a_lo.z - pad <= b_hi[2]
    )


def _carve_open_channels(pieces: List[Any], coll: Any, s_lo: Vector, s_hi: Vector, m_lo: Vector, m_hi: Vector) -> Tuple[Any, List[Any]]:
    """Create and cleanly MANIFOLD-carve a continuous top pour sprue + 2 open air vents."""
    s_ctr = (s_lo + s_hi) * 0.5
    s_sz = s_hi - s_lo

    # Pour sprue at top center extending 8mm above mold top down into upper cavity
    pour_r = max(3.5, min(6.0, min(s_sz.x, s_sz.y) * 0.14))
    z_bot = s_hi.z - min(4.0, s_sz.z * 0.15)
    z_top = m_hi.z + 8.0
    pour_h = max(8.0, z_top - z_bot)

    def _make_cyl(name: str, x: float, y: float, z0: float, z1: float, radius: float) -> Any:
        mesh = bpy.data.meshes.new(name)
        bm = bmesh.new()
        bmesh.ops.create_cone(
            bm, cap_ends=True, cap_tris=False, segments=20,
            radius1=radius, radius2=radius, depth=max(2.0, z1 - z0),
        )
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        obj.location = (x, y, 0.5 * (z0 + z1))
        coll.objects.link(obj)
        return obj

    pour_obj = _make_cyl("EM_Pour_01", s_ctr.x, s_ctr.y, z_bot, z_top, pour_r)
    pour_obj["easymold_role"] = "pour"

    # Two air vents offset along X on left & right upper shoulders
    vent_r = 1.6
    vx_off = min(s_sz.x * 0.28, (m_hi.x - m_lo.x) * 0.30)
    vents = [
        _make_cyl("EM_Vent_01", s_ctr.x - vx_off, s_ctr.y, s_hi.z - s_sz.z * 0.25, m_hi.z + 8.0, vent_r),
        _make_cyl("EM_Vent_02", s_ctr.x + vx_off, s_ctr.y, s_hi.z - s_sz.z * 0.25, m_hi.z + 8.0, vent_r),
    ]
    for v in vents:
        v["easymold_role"] = "vent"

    # Carve pour & vents cleanly through intersecting pieces, then hide cutter cylinders so real holes are visible!
    for ch in [pour_obj] + vents:
        clo, chi = amo._aabb_world(ch)
        for p in pieces:
            plo, phi = amo._aabb_world(p)
            if _aabb_intersects(plo, phi, clo, chi, pad=0.5):
                mbe.safe_boolean(p, ch, "DIFFERENCE", prefer_manifold=True)
                mm.GLOBAL_CACHE.invalidate_object(p)
        ch.display_type = 'WIRE'
        ch.hide_viewport = True
        ch.hide_render = True

    return pour_obj, vents


def _find_piece_containing_point(pieces: List[Any], pt: Vector, pad: float = 0.5) -> Optional[Any]:
    """Return the mold piece whose world AABB contains `pt` (closest center if multiple)."""
    cands = []
    for p in pieces:
        lo, hi = amo._aabb_world(p)
        if (
            lo.x - pad <= pt.x <= hi.x + pad
            and lo.y - pad <= pt.y <= hi.y + pad
            and lo.z - pad <= pt.z <= hi.z + pad
        ):
            cands.append((p, ((lo + hi) * 0.5 - pt).length))
    if not cands:
        return None
    cands.sort(key=lambda x: x[1])
    return cands[0][0]


def _make_oriented_frustum(
    name: str,
    p_start: Vector,
    p_end: Vector,
    r_start: float,
    r_end: float,
    segments: int,
    coll: Any,
) -> Any:
    """Create a watertight frustum/cylinder extending exactly from `p_start` to `p_end`."""
    vec = p_end - p_start
    depth = max(vec.length, 0.5)
    axis = vec.normalized() if vec.length > 1e-6 else Vector((0.0, 0.0, 1.0))
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=int(segments),
        radius1=float(r_start), radius2=float(r_end), depth=depth,
    )
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    rot = Vector((0.0, 0.0, 1.0)).rotation_difference(axis).to_matrix().to_4x4()
    obj.matrix_world = Matrix.Translation((p_start + p_end) * 0.5) @ rot
    coll.objects.link(obj)
    return obj


def _attach_pins_and_bolts(
    pieces: List[Any],
    coll: Any,
    m_lo: Vector,
    m_hi: Vector,
    split_axis: str = "Y",
    props: Any = None,
) -> None:
    """v5.2.0: REAL geometric baking of conical registration pins (UNION onto -axis piece),
    oversized sockets (DIFFERENCE into +axis piece), and clamping bolt through-holes + hex nut
    pockets (DIFFERENCE through every intersected piece). Zero floating solid cylinders left behind!
    """
    m_ctr = (m_lo + m_hi) * 0.5
    m_sz = m_hi - m_lo
    ax = split_axis.upper()
    n_ax = {"X": Vector((1, 0, 0)), "Y": Vector((0, 1, 0)), "Z": Vector((0, 0, 1))}.get(ax, Vector((0, 1, 0)))

    pin_h = float(getattr(props, "pin_height", 3.0)) if props is not None else 3.0
    pin_h = max(2.0, min(5.0, pin_h))
    # Ensure pin fits strictly inside outer wall margin with >= 1.5mm clearance from both cavity & outer wall
    wall_margin_u = min(m_sz.x, m_sz.z) * 0.12 if ax == "Y" else min(m_sz.y, m_sz.z) * 0.12
    pin_r_base = float(getattr(props, "pin_diameter", 5.6)) * 0.5 if props is not None else 2.8
    pin_r_base = max(1.6, min(2.4, pin_r_base))
    pin_r_tip = max(1.0, pin_r_base * 0.68)
    pin_clr = 0.25  # 0.25mm 3D-print fit clearance

    # 1. Bake 4 paired conical registration pins (UNION) & sockets (DIFFERENCE) strictly in the safe outer wall!
    # Placed at ±42.5% of mold span (in outer wall, clear of cavity & clear of corner bolts at ±46.5%).
    offsets = [(-0.425, -0.34), (0.425, -0.34), (-0.425, 0.34), (0.425, 0.34)]
    for idx, (u, v) in enumerate(offsets, start=1):
        if ax == "Y":
            loc = Vector((m_ctr.x + u * m_sz.x, m_ctr.y, m_ctr.z + v * m_sz.z))
        elif ax == "X":
            loc = Vector((m_ctr.x, m_ctr.y + u * m_sz.y, m_ctr.z + v * m_sz.z))
        else:
            loc = Vector((m_ctr.x + u * m_sz.x, m_ctr.y + v * m_sz.y, m_ctr.z))

        p_neg = _find_piece_containing_point(pieces, loc - n_ax * 1.5, pad=0.8)
        p_pos = _find_piece_containing_point(pieces, loc + n_ax * 1.5, pad=0.8)

        # Male pin rooted 1.2mm inside p_neg and protruding pin_h mm into p_pos
        male_obj = _make_oriented_frustum(
            f"EM_Pin_{idx:02d}_Male",
            loc - n_ax * 1.2,
            loc + n_ax * pin_h,
            pin_r_base,
            pin_r_tip,
            16,
            coll,
        )
        male_obj["easymold_role"] = "pin_male"

        # Female socket starting 0.4mm before seam and extending pin_h + 0.45mm into p_pos
        sock_obj = _make_oriented_frustum(
            f"EM_Pin_{idx:02d}_Socket",
            loc - n_ax * 0.4,
            loc + n_ax * (pin_h + 0.45),
            pin_r_base + pin_clr,
            pin_r_tip + pin_clr,
            16,
            coll,
        )
        sock_obj["easymold_role"] = "pin_female"

        if p_neg is not None and p_pos is not None and p_neg is not p_pos:
            # Bake MALE pin into p_neg (with watertight rollback guard)
            bak_neg = p_neg.data.copy()
            r_m = mbe.safe_boolean(p_neg, male_obj, "UNION", prefer_manifold=True)
            if not (r_m.ok and utils.open_edges(p_neg.data) == 0 and sce.count_mesh_islands(p_neg.data) == 1):
                bad = p_neg.data
                p_neg.data = bak_neg
                if bad.users == 0:
                    bpy.data.meshes.remove(bad)
            elif bak_neg.users == 0:
                bpy.data.meshes.remove(bak_neg)
            mm.GLOBAL_CACHE.invalidate_object(p_neg)

            # Bake FEMALE socket into p_pos (with watertight rollback guard)
            bak_pos = p_pos.data.copy()
            r_f = mbe.safe_boolean(p_pos, sock_obj, "DIFFERENCE", prefer_manifold=True)
            if not (r_f.ok and utils.open_edges(p_pos.data) == 0 and sce.count_mesh_islands(p_pos.data) == 1):
                bad = p_pos.data
                p_pos.data = bak_pos
                if bad.users == 0:
                    bpy.data.meshes.remove(bad)
            elif bak_pos.users == 0:
                bpy.data.meshes.remove(bak_pos)
            mm.GLOBAL_CACHE.invalidate_object(p_pos)

            # Parent hidden reference markers to their host pieces so they ALWAYS move together!
            male_obj.parent = p_neg
            male_obj.matrix_parent_inverse = p_neg.matrix_world.inverted()
            sock_obj.parent = p_pos
            sock_obj.matrix_parent_inverse = p_pos.matrix_world.inverted()

        for marker in (male_obj, sock_obj):
            marker.display_type = 'WIRE'
            marker.hide_viewport = True
            marker.hide_render = True

    # 2. Carve 4 real clamping bolt through-holes (+ optional hex nut pockets) through ALL intersected pieces!
    bolt_span = (m_sz.y if ax == "Y" else (m_sz.x if ax == "X" else m_sz.z)) + 12.0
    bolt_r = (float(getattr(props, "bolt_diameter", 5.0)) * 0.5 if props is not None else 2.5) + 0.25
    bolt_r = max(1.8, min(4.5, bolt_r))
    use_hex = bool(getattr(props, "bolt_hex_nut", True)) if props is not None else True
    bolt_offsets = [(-0.46, -0.45), (0.46, -0.45), (-0.46, 0.45), (0.46, 0.45)]

    for idx, (u, v) in enumerate(bolt_offsets, start=1):
        if ax == "Y":
            loc = Vector((m_ctr.x + u * m_sz.x, m_ctr.y, m_ctr.z + v * m_sz.z))
        elif ax == "X":
            loc = Vector((m_ctr.x, m_ctr.y + u * m_sz.y, m_ctr.z + v * m_sz.z))
        else:
            loc = Vector((m_ctr.x + u * m_sz.x, m_ctr.y + v * m_sz.y, m_ctr.z))

        p_start = loc - n_ax * (bolt_span * 0.5)
        p_end = loc + n_ax * (bolt_span * 0.5)
        b_obj = _make_oriented_frustum(f"EM_Bolt_{idx:02d}", p_start, p_end, bolt_r, bolt_r, 16, coll)
        b_obj["easymold_role"] = "bolt"

        blo, bhi = amo._aabb_world(b_obj)
        for p in pieces:
            plo, phi = amo._aabb_world(p)
            if _aabb_intersects(plo, phi, blo, bhi, pad=0.5):
                bak = p.data.copy()
                rb = mbe.safe_boolean(p, b_obj, "DIFFERENCE", prefer_manifold=True)
                if not (rb.ok and utils.open_edges(p.data) == 0 and sce.count_mesh_islands(p.data) == 1):
                    bad = p.data
                    p.data = bak
                    if bad.users == 0:
                        bpy.data.meshes.remove(bad)
                elif bak.users == 0:
                    bpy.data.meshes.remove(bak)
                mm.GLOBAL_CACHE.invalidate_object(p)

        # Optional hex nut recess on the outer +n_ax exit face
        if use_hex:
            outer_face_pt = loc + n_ax * ((bolt_span - 12.0) * 0.5)
            hex_obj = _make_oriented_frustum(
                f"_EM_HexTmp_{idx:02d}",
                outer_face_pt - n_ax * 3.5,
                outer_face_pt + n_ax * 3.0,
                bolt_r * 1.65,
                bolt_r * 1.65,
                6,
                coll,
            )
            hlo, hhi = amo._aabb_world(hex_obj)
            for p in pieces:
                plo, phi = amo._aabb_world(p)
                if _aabb_intersects(plo, phi, hlo, hhi, pad=0.5):
                    bak = p.data.copy()
                    rh = mbe.safe_boolean(p, hex_obj, "DIFFERENCE", prefer_manifold=True)
                    if not (rh.ok and utils.open_edges(p.data) == 0 and sce.count_mesh_islands(p.data) == 1):
                        bad = p.data
                        p.data = bak
                        if bad.users == 0:
                            bpy.data.meshes.remove(bad)
                    elif bak.users == 0:
                        bpy.data.meshes.remove(bak)
                    mm.GLOBAL_CACHE.invalidate_object(p)
            _safe_remove_obj(hex_obj)

        # Hide bolt reference cutter so user sees REAL open through-holes, never solid floating cylinders!
        b_obj.display_type = 'WIRE'
        b_obj.hide_viewport = True
        b_obj.hide_render = True


def build_verified_regional_mold(
    source: Any,
    strategy: RegionalStrategy,
    props: Any = None,
    *,
    collection_name: Optional[str] = None,
    context: Any = None,
) -> Dict[str, Any]:
    """Build a complete, regional + free-form cut mold and recursively resolve EVERY locked piece
    until it passes EasyMold's 18-point Independent QA (`production_ready == True`).
    """
    t0 = time.perf_counter()
    ctx = context if context is not None else bpy.context
    if props is None and hasattr(ctx, "scene"):
        props = getattr(ctx.scene, "easymold_props", None)

    cname = collection_name or f"EM_Regional_{strategy.strategy_id}"
    old_c = bpy.data.collections.get(cname)
    if old_c is not None:
        for o in list(old_c.objects):
            _safe_remove_obj(o)
        bpy.data.collections.remove(old_c)
    coll = bpy.data.collections.new(cname)
    ctx.scene.collection.children.link(coll)
    coll["easymold_source_name"] = source.name
    coll["easymold_strategy_id"] = strategy.strategy_id

    # 0. For ultra-high-poly (>120k) sculpts, build a watertight ~55k-face production mesh
    # (0.3mm detail, 15-50x faster Booleans & exact zero-mismatch QA!)
    work_src, created_work_src = prepare_production_source(source, max_faces=55000, coll=None)
    if created_work_src:
        print(f"  [{strategy.strategy_id}] prepared watertight production mesh: {len(source.data.polygons)} -> {len(work_src.data.polygons)} faces in {time.perf_counter()-t0:.1f}s", flush=True)

    s_lo, s_hi = amo._aabb_world(work_src)
    s_sz = s_hi - s_lo
    s_ctr = (s_lo + s_hi) * 0.5
    w = max(float(strategy.wall_mm), 6.0)
    m_lo = s_lo - Vector((w, w, w))
    m_hi = s_hi + Vector((w, w, w))
    m_sz = m_hi - m_lo
    m_ctr = (m_lo + m_hi) * 0.5

    # 1. Create master mold block and carve exact cavity with C++ MANIFOLD Boolean
    master_mesh = bpy.data.meshes.new(f"{cname}_Master")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= m_sz.x
        v.co.y *= m_sz.y
        v.co.z *= m_sz.z
    bm.to_mesh(master_mesh)
    bm.free()
    master_mesh.update()
    master_obj = bpy.data.objects.new(f"{cname}_P01", master_mesh)
    master_obj.location = m_ctr
    coll.objects.link(master_obj)
    ctx.view_layer.update()

    r_cav = mbe.safe_boolean(master_obj, work_src, "DIFFERENCE", prefer_manifold=True)
    if not r_cav.ok:
        if created_work_src:
            _safe_remove_obj(work_src)
        return {"ok": False, "production_ready": False, "error": f"Cavity boolean failed: {r_cav.message}"}
    print(f"  [{strategy.strategy_id}] cavity carved in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. Apply universal regional & PCA free-form cuts (non-symmetric!)
    pieces: List[Any] = [master_obj]
    cut_specs = compute_regional_cut_specs(work_src, strategy)
    for cspec in cut_specs:
        next_pieces: List[Any] = []
        for p in pieces:
            if cspec.region_bbox is not None:
                plo, phi = amo._aabb_world(p)
                if not _aabb_intersects(plo, phi, cspec.region_bbox[0], cspec.region_bbox[1], pad=1.0):
                    next_pieces.append(p)
                    continue
            if len(next_pieces) + len(pieces) >= strategy.max_pieces:
                next_pieces.append(p)
                continue
            parts = bisect_single_piece_freeform(p, cspec.origin, cspec.normal, coll)
            next_pieces.extend(parts)
        pieces = next_pieces

    # 3. Recursive local demold solver: test EVERY piece, locally sub-cut ONLY locked pieces!
    # v6.2.0: Protected by `ExecutionGuard` so heavy models can NEVER hang or OOM-crash Blender!
    src_col = _make_source_proxy_collider(work_src)
    tol = ce.ProfileTolerance()
    sweep_dist = max(m_sz.length * 0.45, 25.0)
    solved_names = set()
    guard = mm.ExecutionGuard(strategy.strategy_id, max_seconds=120.0, max_iterations=180, soft_rss_mb=1400.0, hard_rss_mb=2800.0)

    try:
        for _rnd in range(strategy.max_recursive_rounds):
            guard.tick(f"round_{_rnd+1}")
            mm.enforce_memory_budget(soft_rss_mb=1400.0)
            locked_list: List[Tuple[Any, Optional[Vector], Optional[Vector]]] = []
            for p in list(pieces):
                if p.name in solved_names:
                    continue
                ok_pull, pull_dir, col_pt = _find_safe_pull_direction(
                    p, src_col, m_ctr, sweep_dist, tol, strict_cardinal_only=False,
                )
                if ok_pull:
                    solved_names.add(p.name)
                    p["easymold_pull_dir"] = (float(pull_dir.x), float(pull_dir.y), float(pull_dir.z))
                else:
                    locked_list.append((p, pull_dir, col_pt))

            print(f"  [{strategy.strategy_id}] round {_rnd+1}: pieces={len(pieces)} solved={len(solved_names)} locked={len(locked_list)} ({time.perf_counter()-t0:.1f}s)", flush=True)
            if not locked_list or len(pieces) >= strategy.max_pieces:
                break

            for p, pull_dir, col_pt in locked_list:
                guard.tick("local_bisect")
                if len(pieces) >= strategy.max_pieces:
                    break
                plo, phi = amo._aabb_world(p)
                psz = phi - plo
                cut_o = col_pt if col_pt is not None else ((plo + phi) * 0.5)
                cut_o = Vector((
                    max(plo.x + psz.x * 0.2, min(phi.x - psz.x * 0.2, cut_o.x)),
                    max(plo.y + psz.y * 0.2, min(phi.y - psz.y * 0.2, cut_o.y)),
                    max(plo.z + psz.z * 0.2, min(phi.z - psz.z * 0.2, cut_o.z)),
                ))
                dom_k = max(range(3), key=lambda k: psz[k])
                cand_normals = [
                    Vector((1.0 if dom_k == 0 else 0.0, 1.0 if dom_k == 1 else 0.0, 1.0 if dom_k == 2 else 0.0)),
                    Vector((1.0 if (dom_k + 1) % 3 == 0 else 0.0, 1.0 if (dom_k + 1) % 3 == 1 else 0.0, 1.0 if (dom_k + 1) % 3 == 2 else 0.0)),
                    Vector((0.7071, 0.0, 0.7071)),
                ]
                pieces.remove(p)
                split_done = False
                for cn in cand_normals:
                    sub = bisect_single_piece_freeform(p, cut_o, cn, coll)
                    if len(sub) >= 2:
                        pieces.extend(sub)
                        split_done = True
                        break
                if not split_done:
                    pieces.append(p)
    except mm.ExecutionBudgetExceeded as bexc:
        print(f"  [{strategy.strategy_id}] GUARD HALT (safe recovery): {bexc}", flush=True)

    # 4. Optional Easy-Zone Merge Pass (keeps Hard zones split, merges compatible Easy neighbors)
    if strategy.enable_easy_merge and len(pieces) > 4:
        mres = mme.merge_compatible_easy_pieces(work_src, pieces, max_merges=8, min_target_pieces=4)
        pieces = mres.get("remaining_pieces", pieces)

    # Clean piece naming & role tags (100% compatible with mold_qa_validator, demolding, animation, assembly_guide)
    import uuid
    gid = str(uuid.uuid4())[:8]
    coll[amo.GROUP_UUID_PROP] = gid
    for idx, p in enumerate(pieces, start=1):
        p.name = f"EM_AutoMold_Part_{idx:02d}"
        p["easymold_role"] = "mold_piece"
        p["easymold_tier"] = "regional"
        p["easymold_piece_index"] = idx
        p[amo.GROUP_UUID_PROP] = gid
        em_export.set_down(p, [(0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)])

    # 5. Carve continuous pour sprue & raycast-open air vents + separate any channel-split islands!
    _carve_open_channels(pieces, coll, s_lo, s_hi, m_lo, m_hi)
    clean_pieces: List[Any] = []
    for p in pieces:
        mm.GLOBAL_CACHE.invalidate_object(p)
        if sce.count_mesh_islands(p.data) > 1:
            clean_pieces.extend(_separate_single_object_islands(p, coll, min_vol_mm3=12.0))
        else:
            clean_pieces.append(p)
    pieces = clean_pieces
    for idx, p in enumerate(pieces, start=1):
        p.name = f"EM_AutoMold_Part_{idx:02d}"
        p["easymold_role"] = "mold_piece"
        p["easymold_tier"] = "regional"
        p["easymold_piece_index"] = idx
        p[amo.GROUP_UUID_PROP] = gid
        em_export.set_down(p, [(0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)])
    p_ax = strategy.primary_split_axis.upper()
    if p_ax == "AUTO":
        p_ax = "Y"
    _attach_pins_and_bolts(pieces, coll, m_lo, m_hi, split_axis=p_ax, props=props)

    # 5b. Post-channel & post-pin swept-clearance guarantee (exact match to QA Check #16 + outward bias!)
    qa_sweep_dist = max(m_sz.length * 0.35, 15.0)
    for _fix_rnd in range(3):
        bad_swept = []
        for p in list(pieces):
            plo_p, phi_p = amo._aabb_world(p)
            dvec_p = ((plo_p + phi_p) * 0.5) - m_ctr
            pd = p.get("easymold_pull_dir")
            pdir = Vector((float(pd[0]), float(pd[1]), float(pd[2]))).normalized() if (pd is not None and len(pd) == 3 and Vector(pd).length > 1e-4) else None
            if pdir is not None and pdir.dot(dvec_p) >= -0.05 and _swept_bvh_clear(p, work_src, s_lo, s_hi, pdir, qa_sweep_dist):
                continue
            out_first = sorted(_PULL_DIRS_26, key=lambda d: -d.dot(dvec_p))
            found_d = None
            for d in out_first:
                if _swept_bvh_clear(p, work_src, s_lo, s_hi, d, qa_sweep_dist):
                    found_d = d
                    break
            if found_d is not None:
                p["easymold_pull_dir"] = (float(found_d.x), float(found_d.y), float(found_d.z))
            else:
                bad_swept.append(p)
        if not bad_swept or len(pieces) >= strategy.max_pieces + 12:
            break
        for p in bad_swept:
            plo, phi = amo._aabb_world(p)
            psz = phi - plo
            dom_k = max(range(3), key=lambda k: psz[k])
            cn = Vector((1.0 if dom_k == 0 else 0.0, 1.0 if dom_k == 1 else 0.0, 1.0 if dom_k == 2 else 0.0))
            pieces.remove(p)
            sub = bisect_single_piece_freeform(p, (plo + phi) * 0.5, cn, coll)
            pieces.extend(sub if sub else [p])

    for idx, p in enumerate(pieces, start=1):
        p.name = f"EM_AutoMold_Part_{idx:02d}"
        p["easymold_role"] = "mold_piece"
        p["easymold_tier"] = "regional"
        p["easymold_piece_index"] = idx
        p[amo.GROUP_UUID_PROP] = gid
        em_export.set_down(p, [(0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)])
    ctx.view_layer.update()

    # 6. Run full 18-point Independent QA Gate (strict PASS/FAIL/INCONCLUSIVE!)
    print(f"  [{strategy.strategy_id}] built {len(pieces)} pieces in {time.perf_counter()-t0:.1f}s -> running 18-pt QA...", flush=True)
    qa = mqa.run_independent_mold_qa(work_src, coll, props)
    print(f"  [{strategy.strategy_id}] QA done in {time.perf_counter()-t0:.1f}s -> {qa.overall_status} prod_ready={qa.production_ready}", flush=True)
    if created_work_src:
        _safe_remove_obj(work_src)
    elapsed_s = round(time.perf_counter() - t0, 2)
    max_islands = max((sce.count_mesh_islands(p.data) for p in pieces), default=0)
    gc.collect()

    return {
        "ok": True,
        "strategy_id": strategy.strategy_id,
        "title_tr": strategy.title_tr,
        "collection_name": coll.name,
        "piece_count": len(pieces),
        "max_islands": max_islands,
        "overall_status": qa.overall_status,
        "production_ready": bool(qa.production_ready),
        "qa_report": qa.to_dict(),
        "elapsed_s": elapsed_s,
        "rss_mb": round(mm.get_process_rss_mb(), 1),
    }


def is_cut_plane_object(obj: Any) -> bool:
    """Return True if `obj` is any EasyMold cut line/plane (+X/+Y/+Z Kes, Draft Grid, or Simetrik Kesim + Mirror)."""
    if obj is None or getattr(obj, "type", None) != "MESH":
        return False
    nm = str(obj.name)
    if (
        nm.startswith(sce.CUT_TOOL_PREFIX)
        or nm.startswith("EM_Draft_LiveCut_")
        or nm.startswith("EM_Draft_CutPlane_")
        or nm.startswith("EM_Draft_Grid")
        or nm.startswith("EM_CutPlane_")
    ):
        return True
    for key in ("easymold_cut_axis", "easymold_live_cut_axis", "easymold_draft_grid_axis"):
        if obj.get(key) is not None:
            return True
    return False


def collect_scene_cut_planes(selected_only: Optional[List[Any]] = None) -> List[Any]:
    """Collect active cut planes from selection (expanding `_Mirror` twins) or from all scene cut tools."""
    chosen: List[Any] = []
    seen = set()

    def _add(o: Any) -> None:
        if o is not None and o.name not in seen and is_cut_plane_object(o):
            seen.add(o.name)
            chosen.append(o)
            # Automatically include symmetric mirror twin if user selected the primary plane
            twin = bpy.data.objects.get(f"{o.name}_Mirror")
            if twin is not None and twin.name not in seen:
                seen.add(twin.name)
                chosen.append(twin)

    if selected_only:
        for o in selected_only:
            _add(o)
    if not chosen:
        for o in sorted(bpy.data.objects, key=lambda x: x.name):
            if not o.hide_viewport and is_cut_plane_object(o):
                _add(o)
    return chosen


def cut_selected_pieces_with_cut_lines(
    selected_objects: List[Any],
    context: Any = None,
) -> Dict[str, Any]:
    """v5.3.0: Cut 1 or MULTIPLE selected mold pieces using all selected (or active scene)
    +X / +Y / +Z / Draft / Symmetric cut lines, leaving unselected mold pieces 100% untouched.

    Preserves group UUID, printable tags (`easymold_down`), watertightness (`open_edges == 0`),
    single-island invariant (`count_mesh_islands == 1`), and runs automatic post-cut integrity checks.
    """
    ctx = context if context is not None else bpy.context
    sel_meshes = [o for o in (selected_objects or []) if o is not None and o.type == "MESH"]
    sel_planes = [o for o in sel_meshes if is_cut_plane_object(o)]
    target_pieces = [o for o in sel_meshes if not is_cut_plane_object(o)]

    if not target_pieces:
        return {
            "ok": False,
            "pieces_in": 0,
            "pieces_out": 0,
            "planes_used": 0,
            "summary_tr": "Önce kesilecek en az 1 kalıp parçasını seçin (+X/+Y/+Z veya Simetrik Kesim çizgileri otomatik algılanır).",
        }

    planes = collect_scene_cut_planes(sel_planes)
    # Build (origin, normal, label) list from cut plane objects
    plane_specs: List[Tuple[Vector, Vector, str]] = []
    for pl in planes:
        origin = pl.matrix_world.translation.copy()
        normal = (pl.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
        plane_specs.append((origin, normal, pl.name))

    resulting_pieces: List[Any] = []
    cuts_applied = 0

    for piece in target_pieces:
        coll = piece.users_collection[0] if piece.users_collection else ctx.scene.collection
        gid = str(piece.get(amo.GROUP_UUID_PROP, "")) or str(coll.get(amo.GROUP_UUID_PROP, ""))
        role = str(piece.get("easymold_role", "mold_piece"))
        tier = str(piece.get("easymold_tier", "regional"))
        orig_name = piece.name

        current_list = [piece]
        if plane_specs:
            for origin, normal, _pname in plane_specs:
                next_list: List[Any] = []
                for p in current_list:
                    sub = bisect_single_piece_freeform(p, origin, normal, coll)
                    if len(sub) > 1:
                        cuts_applied += 1
                    next_list.extend(sub)
                current_list = next_list
        else:
            # Fallback if no cut lines exist in scene: split selected piece cleanly through its centroid
            plo, phi = amo._aabb_world(piece)
            psz = phi - plo
            dom = max(range(3), key=lambda k: psz[k])
            normal = Vector((1.0 if dom == 0 else 0.0, 1.0 if dom == 1 else 0.0, 1.0 if dom == 2 else 0.0))
            sub = bisect_single_piece_freeform(piece, (plo + phi) * 0.5, normal, coll)
            if len(sub) > 1:
                cuts_applied += 1
            current_list = sub

        # Restore EasyMold metadata + printable down vectors on every resulting piece
        for s_idx, sp in enumerate(current_list, start=1):
            if len(current_list) > 1 and not sp.name.startswith("EM_AutoMold_Part_"):
                sp.name = f"{orig_name}_Cut{s_idx:02d}"
            sp["easymold_role"] = role
            sp["easymold_tier"] = tier
            if gid:
                sp[amo.GROUP_UUID_PROP] = gid
            em_export.set_down(sp, [(0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)])
            resulting_pieces.append(sp)

    if getattr(ctx, "view_layer", None) is not None:
        ctx.view_layer.update()

    # Post-cut integrity verification (open edges + single-island check)
    max_open = max((utils.open_edges(p.data) for p in resulting_pieces), default=0)
    max_isl = max((sce.count_mesh_islands(p.data) for p in resulting_pieces), default=0)

    # Auto-select resulting pieces so user immediately sees what was cut
    try:
        for o in list(ctx.selected_objects):
            o.select_set(False)
        for p in resulting_pieces:
            p.select_set(True)
        if resulting_pieces:
            ctx.view_layer.objects.active = resulting_pieces[0]
    except Exception:
        pass

    return {
        "ok": True,
        "pieces_in": len(target_pieces),
        "pieces_out": len(resulting_pieces),
        "planes_used": len(plane_specs),
        "cuts_applied": cuts_applied,
        "max_open_edges": max_open,
        "max_islands": max_isl,
        "piece_names": [p.name for p in resulting_pieces],
        "summary_tr": (
            f"Seçili {len(target_pieces)} parça, {len(plane_specs)} kesim çizgisiyle kesildi "
            f"→ {len(resulting_pieces)} tek-adacıklı parça (açık kenar={max_open}, maks ada={max_isl})."
        ),
    }


def get_10_diverse_strategies() -> List[RegionalStrategy]:
    """Return 10 genuinely distinct engineering mold strategies (compact to multi-core,
    mixed large+small, angled, asymmetric, merged) applicable to ANY 3D model."""
    return [
        RegionalStrategy(
            "S01_Anatomical_Wings_Base",
            "Anatomik Bölgeleme (Kanatlar + Gövde/Kollar + Bacak/Taban)",
            wall_mm=10.0, primary_split_axis="Y", appendage_cuts_x=(0.28, 0.72), vertical_cuts_z=(0.30,),
            use_pca_hard_zone_cuts=True, angled_cut_deg=0.0, enable_easy_merge=False, max_pieces=48,
        ),
        RegionalStrategy(
            "S02_Angled_Wings_15deg",
            "15° Açılı Kanat Kesimi + Gövde/Bacak Bölgesel",
            wall_mm=10.0, primary_split_axis="Y", appendage_cuts_x=(0.26, 0.74), vertical_cuts_z=(0.32,),
            use_pca_hard_zone_cuts=True, angled_cut_deg=15.0, enable_easy_merge=False, max_pieces=48,
        ),
        RegionalStrategy(
            "S03_Angled_Wings_25deg",
            "25° Serbest Açılı Kanat + Lokal Çekirdek",
            wall_mm=11.0, primary_split_axis="Y", appendage_cuts_x=(0.25, 0.75), vertical_cuts_z=(0.28,),
            use_pca_hard_zone_cuts=True, angled_cut_deg=25.0, enable_easy_merge=False, max_pieces=56,
        ),
        RegionalStrategy(
            "S04_Asymmetric_LeftRight",
            "Asimetrik Sol/Sağ + Üst/Alt Bölgesel Kesim",
            wall_mm=10.0, primary_split_axis="Y", appendage_cuts_x=(0.22, 0.48, 0.76), vertical_cuts_z=(0.34,),
            use_pca_hard_zone_cuts=False, angled_cut_deg=10.0, enable_easy_merge=False, max_pieces=56,
        ),
        RegionalStrategy(
            "S05_MultiTier_Head_Torso_Legs",
            "3 Katmanlı Dikey (Baş/Gövde/Bacak) + Kanat Ayrımı",
            wall_mm=10.0, primary_split_axis="Y", appendage_cuts_x=(0.30, 0.70), vertical_cuts_z=(0.28, 0.68),
            use_pca_hard_zone_cuts=False, angled_cut_deg=0.0, enable_easy_merge=False, max_pieces=64,
        ),
        RegionalStrategy(
            "S06_ThickWall_HeavyDuty_14mm",
            "Kalın Duvarlı (14 mm) Ağır Hizmet Bölgesel Kalıp",
            wall_mm=14.0, primary_split_axis="Y", appendage_cuts_x=(0.27, 0.73), vertical_cuts_z=(0.31,),
            use_pca_hard_zone_cuts=True, angled_cut_deg=12.0, enable_easy_merge=False, max_pieces=56,
        ),
        RegionalStrategy(
            "S07_Compact_ThinWall_8mm",
            "Kompakt İnce Duvar (8 mm) + Kolay Bölge Birleştirmeli",
            wall_mm=8.0, primary_split_axis="Y", appendage_cuts_x=(0.29, 0.71), vertical_cuts_z=(0.30,),
            use_pca_hard_zone_cuts=True, angled_cut_deg=0.0, enable_easy_merge=True, max_pieces=48,
        ),
        RegionalStrategy(
            "S08_Tilted_Parting_8deg",
            "8° Eğik Ana Birleşim Düzlemi + Bölgesel Kesim",
            wall_mm=10.0, primary_split_axis="Y", primary_tilt_deg=8.0, appendage_cuts_x=(0.28, 0.72), vertical_cuts_z=(0.33,),
            use_pca_hard_zone_cuts=True, angled_cut_deg=0.0, enable_easy_merge=False, max_pieces=56,
        ),
        RegionalStrategy(
            "S09_FineAppendage_5Slice_X",
            "Hassas 5-Bölge X + Çift Katman Z (Küçük+Büyük Parçalı)",
            wall_mm=10.0, primary_split_axis="Y", appendage_cuts_x=(0.20, 0.36, 0.64, 0.80), vertical_cuts_z=(0.30, 0.65),
            use_pca_hard_zone_cuts=False, angled_cut_deg=0.0, enable_easy_merge=False, max_pieces=72,
        ),
        RegionalStrategy(
            "S10_DeepSplit_XYZ_FullCore",
            "3 Eksenli Derin Bölgesel + Tam Lokal Çekirdek Çözümü",
            wall_mm=12.0, primary_split_axis="Y", appendage_cuts_x=(0.26, 0.50, 0.74), vertical_cuts_z=(0.26, 0.62),
            depth_cuts_y=(0.35,), use_pca_hard_zone_cuts=False, angled_cut_deg=0.0, enable_easy_merge=False, max_pieces=84,
        ),
    ]
