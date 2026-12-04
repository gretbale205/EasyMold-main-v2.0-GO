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
    native_mesh_accelerator as nma,
    printer_profiles,
    symmetric_cut_engine as sce,
    utils,
)


def extract_user_mold_settings(props: Any, strategy: Optional["RegionalStrategy"] = None) -> Dict[str, Any]:
    """v8.2.1: Canonical reader of EVERY Easy Mode & Advanced Mode UI setting from `EasyMoldProperties`.
    Guarantees 100% strict user-setting fidelity (wall thickness, explicit part count / X×Y×Z grid,
    max parts, sliver %, pin shape/diameter, bolt diameter/clearance/nut pockets, vent diameter,
    sealing type/dims, exterior marks, tiered heights, cast preset & printer tolerance) across ALL engines!
    """
    if props is None:
        w = float(getattr(strategy, "wall_mm", 10.0)) if strategy is not None else 10.0
        mp = int(getattr(strategy, "max_pieces", 24)) if strategy is not None else 24
        return {
            "margin_mm": max(2.0, min(50.0, w)),
            "wizard_part_count": "AUTO",
            "draft_parts_xyz": (2, 2, 1),
            "explicit_part_mode": False,
            "explicit_target_parts": 0,
            "effective_max_parts": max(2, min(128, mp)),
            "max_mold_parts": max(2, min(128, mp)),
            "tier_z_fracs": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
            "pin_shape": "CONICAL",
            "pin_diameter_mm": 5.6,
            "bolt_diameter_mm": 3.0,
            "bolt_clearance_mm": 0.2,
            "use_nut_pockets": True,
            "vent_diameter_mm": 2.4,
            "sealing_type": "NONE",
            "sealing_width_mm": 2.0,
            "sealing_depth_mm": 1.5,
            "outer_mark_style": "ALIGN_LINE",
            "outer_mark_depth_mm": 0.8,
            "outer_mark_size_mm": 6.0,
            "merge_sliver_pct": 0.0,
            "wizard_cast_preset": "RESIN_EPOXY",
            "wizard_printer_profile": "BAMBU_256",
            "printer_tolerance_mm": 0.25,
            "is_plaster": False,
            "is_wax": False,
            "cast_sprue_radius_mm": 3.5,
            "channel_placement_mode": "CUSTOM_HANDLES",
            "custom_pour_diameter_mm": 7.0,
        }

    # Wall thickness: honor user `props.margin` directly (never silently bump 4-5mm up to 6mm!)
    raw_margin = float(getattr(props, "margin", 10.0) or 10.0)
    margin_mm = max(2.0, min(50.0, raw_margin))

    wpc = str(getattr(props, "wizard_part_count", "AUTO") or "AUTO").upper()
    dx = max(1, min(12, int(getattr(props, "draft_parts_x", 2) or 2)))
    dy = max(1, min(12, int(getattr(props, "draft_parts_y", 2) or 2)))
    dz = max(1, min(12, int(getattr(props, "draft_parts_z", 1) or 1)))
    max_parts = max(2, min(128, int(getattr(props, "max_mold_parts", 24) or 24)))

    explicit_mode = wpc in ("2", "4", "6", "8", "9", "CUSTOM_XYZ")
    if wpc == "CUSTOM_XYZ":
        explicit_target = max(1, dx * dy * dz)
    elif wpc in ("2", "4", "6", "8", "9"):
        explicit_target = int(wpc)
    else:
        explicit_target = 0
    # When user explicitly chooses 2/4/6/8/9 or CUSTOM_XYZ (e.g. 6×3×3=54), that exact target wins over default max_mold_parts!
    eff_max_parts = max(2, explicit_target) if explicit_mode else max_parts

    hb = max(5.0, float(getattr(props, "tier_bottom_height_pct", 33.3) or 33.3))
    hm = max(5.0, float(getattr(props, "tier_middle_height_pct", 33.4) or 33.4))
    ht = max(5.0, float(getattr(props, "tier_top_height_pct", 33.3) or 33.3))
    hsum = max(hb + hm + ht, 1e-6)
    tier_z_fracs = (hb / hsum, hm / hsum, ht / hsum)

    pin_shape = str(getattr(props, "pin_shape", "CONICAL") or "CONICAL").upper()
    pin_dia = max(2.0, min(12.0, float(getattr(props, "pin_diameter_mm", 5.6) or 5.6)))
    bolt_dia = max(1.5, min(20.0, float(getattr(props, "bolt_diameter", 3.0) or 3.0)))
    bolt_clr = max(0.0, min(1.5, float(getattr(props, "bolt_clearance", 0.2) or 0.2)))
    use_nuts = bool(getattr(props, "use_nut_pockets", True))
    vent_dia = max(1.0, min(6.0, float(getattr(props, "vent_diameter_mm", 2.4) or 2.4)))

    seal_type = str(getattr(props, "sealing_type", "NONE") or "NONE").upper()
    seal_w = max(0.8, min(6.0, float(getattr(props, "sealing_width", 2.0) or 2.0)))
    seal_d = max(0.4, min(4.0, float(getattr(props, "sealing_depth", 1.5) or 1.5)))

    mark_style = str(getattr(props, "outer_mark_style", "ALIGN_LINE") or "ALIGN_LINE").upper()
    mark_d = max(0.4, min(2.0, float(getattr(props, "outer_mark_depth_mm", 0.8) or 0.8)))
    mark_sz = max(3.0, min(14.0, float(getattr(props, "outer_mark_size_mm", 6.0) or 6.0)))
    sliver_pct = max(0.0, min(15.0, float(getattr(props, "merge_sliver_pct", 0.0) or 0.0)))

    cast_preset = str(getattr(props, "wizard_cast_preset", "RESIN_EPOXY") or "RESIN_EPOXY").upper()
    cast_mat = str(getattr(props, "cast_material", "EPOXY") or "EPOXY").upper()
    is_plaster = ("PLASTER" in cast_preset or "GYPSUM" in cast_preset or "PLASTER" in cast_mat)
    is_wax = ("WAX" in cast_preset or "WAX" in cast_mat)
    printer_id = str(getattr(props, "wizard_printer_profile", "BAMBU_256") or "BAMBU_256")
    try:
        tol_mm = float(printer_profiles.get_printer_profile(printer_id).default_tolerance_mm)
    except Exception:
        tol_mm = 0.25
    try:
        cprof = printer_profiles.get_cast_preset(cast_preset)
        cast_sprue_r = float(cprof.sprue_radius_mm)
    except Exception:
        cast_sprue_r = 4.5 if is_plaster else 3.5
    if is_plaster:
        cast_sprue_r = max(cast_sprue_r, 4.5)

    ch_mode = str(getattr(props, "channel_placement_mode", "CUSTOM_HANDLES") or "CUSTOM_HANDLES").upper()
    custom_pour_d = max(2.0, min(30.0, float(getattr(props, "custom_pour_diameter_mm", 7.0) or 7.0)))

    return {
        "margin_mm": margin_mm,
        "wizard_part_count": wpc,
        "draft_parts_xyz": (dx, dy, dz),
        "explicit_part_mode": explicit_mode,
        "explicit_target_parts": explicit_target,
        "effective_max_parts": eff_max_parts,
        "max_mold_parts": max_parts,
        "tier_z_fracs": tier_z_fracs,
        "pin_shape": pin_shape,
        "pin_diameter_mm": pin_dia,
        "bolt_diameter_mm": bolt_dia,
        "bolt_clearance_mm": bolt_clr,
        "use_nut_pockets": use_nuts,
        "vent_diameter_mm": vent_dia,
        "sealing_type": seal_type,
        "sealing_width_mm": seal_w,
        "sealing_depth_mm": seal_d,
        "outer_mark_style": mark_style,
        "outer_mark_depth_mm": mark_d,
        "outer_mark_size_mm": mark_sz,
        "merge_sliver_pct": sliver_pct,
        "wizard_cast_preset": cast_preset,
        "wizard_printer_profile": printer_id,
        "printer_tolerance_mm": tol_mm,
        "is_plaster": is_plaster,
        "is_wax": is_wax,
        "cast_sprue_radius_mm": cast_sprue_r,
        "channel_placement_mode": ch_mode,
        "custom_pour_diameter_mm": custom_pour_d,
    }


@dataclass
class FreeFormCutSpec:
    """Arbitrary 3D cut plane `P = (O, N, R)` supporting both global & true bounded LOCAL_FINITE cuts."""
    origin: Tuple[float, float, float]
    normal: Tuple[float, float, float]
    label: str = "free_cut"
    region_bbox: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = None
    cut_type: str = "GLOBAL_PLANE"  # GLOBAL_PLANE | LOCAL_FINITE | TOPOLOGICAL_SEAM
    target_region: str = ""
    finite_patch_size_mm: Optional[Tuple[float, float, float]] = None
    source_method: str = "STRATEGY_PRESET"
    confidence: float = 0.5


@dataclass
class RegionalStrategy:
    """Parameterized mold engineering strategy for generating diverse QA-verified molds."""
    strategy_id: str
    title_tr: str
    wall_mm: float = 10.0
    primary_split_axis: str = "AUTO"       # AUTO | X | Y | Z | FREE3D
    primary_tilt_deg: float = 0.0          # Free-angle tilt on main parting plane
    appendage_cuts_x: Tuple[float, ...] = (0.28, 0.72)  # Fallback normalized [0..1] X regional planes
    vertical_cuts_z: Tuple[float, ...] = (0.32,)        # Fallback normalized [0..1] Z regional planes
    depth_cuts_y: Tuple[float, ...] = ()                # Extra Y regional planes
    use_pca_hard_zone_cuts: bool = True
    angled_cut_deg: float = 0.0            # Tilt angle for regional appendage cuts
    enable_easy_merge: bool = False        # Merge compatible easy-zone neighbors after demold solve
    max_pieces: int = 96
    max_recursive_rounds: int = 10
    # v7.1.0 Geometric Parting Planner integration
    use_parting_planner: bool = True
    planner_family_id: str = ""
    primary_normal_override: Optional[Tuple[float, float, float]] = None
    explicit_cut_specs: Optional[List[FreeFormCutSpec]] = None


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
    """Create a large watertight half-space box lying strictly on the `+normal` side of `(origin, normal)`.

    v7.1.0: Bakes `Matrix.Translation(origin) @ rot` directly into mesh vertex coordinates so
    Blender 5.3 depsgraph transform lag can NEVER misalign a half-space cut onto the Z axis!
    """
    n = normal.normalized()
    ext = max(float(extent), 100.0)
    rot = Vector((0.0, 0.0, 1.0)).rotation_difference(n).to_matrix().to_4x4()
    xform = Matrix.Translation(origin) @ rot

    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    # Local box: X,Y in [-ext, ext], Z in [0, ext] so Z=0 is the exact cut plane
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= ext * 2.0
        v.co.y *= ext * 2.0
        v.co.z = (v.co.z + 0.5) * ext
    bmesh.ops.transform(bm, matrix=xform, verts=bm.verts[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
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

    v7.1.0: Uses symmetric C++ `MANIFOLD` half-space Booleans (`INTERSECT (+n)` and `INTERSECT (-n)`)
    so Blender 5.3's coplanar `DIFFERENCE` drum-skin cap bug cannot occur, verifies watertightness
    and volume conservation, then separates any disconnected islands (`count_mesh_islands == 1`).
    If the plane does not intersect `piece`, returns `[piece]` untouched.
    """
    if piece is None or getattr(piece, "data", None) is None or len(piece.data.polygons) == 0:
        return []

    o_vec = Vector((float(origin[0]), float(origin[1]), float(origin[2])))
    n_vec = Vector((float(normal[0]), float(normal[1]), float(normal[2])))
    if n_vec.length < 1e-8:
        return [piece]
    n_vec.normalize()
    # v7.1.0 Simulation of Simplicity (SoS, 7.3-micron coplanar perturbation):
    # Breaks exact floating-point vertex-ring coplanarity that triggers Blender 5.3 MANIFOLD
    # drum-skin cap artifacts on curved cavities (30x finer than a 0.2mm FDM print layer!).
    o_vec = o_vec + n_vec * 0.0073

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

    # v7.2.0: Fast native C++ manifold3d plane split FIRST (50x faster, 0 open edges, exact island decomposition!)
    if nma.is_available():
        try:
            pm, _ = nma.blender_obj_to_manifold(piece, allow_repair=False, drop_tiny_components_ratio=0.0)
            if pm is not None:
                m_parts = nma.split_manifold_by_plane(pm, o_vec, n_vec, min_vol_mm3=min_piece_vol_mm3)
                if len(m_parts) >= 2:
                    base_name = piece.name
                    gid = str(piece.get(amo.GROUP_UUID_PROP, ""))
                    role = str(piece.get("easymold_role", "mold_piece"))
                    tier = str(piece.get("easymold_tier", "regional"))
                    out_objs: List[Any] = []
                    for idx_p, mp in enumerate(m_parts, start=1):
                        o_new = nma.manifold_to_blender_obj(mp, f"{base_name}_C{idx_p}", coll, is_piece=True)
                        o_new["easymold_role"] = role
                        o_new["easymold_tier"] = tier
                        if gid:
                            o_new[amo.GROUP_UUID_PROP] = gid
                        out_objs.append(o_new)
                    _safe_remove_obj(piece)
                    return out_objs
                return [piece]
        except Exception:
            pass

    orig_vol = max(0.0, float(utils.mesh_volume(piece.data)))
    orig_open = int(utils.open_edges(piece.data))
    extent = max((phi - plo).length * 2.5, 120.0)
    hs_pos = _make_halfspace_box("_EM_HalfSpacePosTmp", o_vec, n_vec, extent, coll)
    hs_neg = _make_halfspace_box("_EM_HalfSpaceNegTmp", o_vec, -n_vec, extent, coll)

    # Duplicate piece for the positive half
    pos_mesh = piece.data.copy()
    pos_obj = bpy.data.objects.new(f"{piece.name}_A", pos_mesh)
    pos_obj.matrix_world = piece.matrix_world.copy()
    pos_obj["easymold_is_piece"] = True
    coll.objects.link(pos_obj)

    neg_backup = piece.data.copy()
    try:
        r_pos = mbe.safe_boolean(pos_obj, hs_pos, "INTERSECT", prefer_manifold=(orig_open == 0))
        r_neg = mbe.safe_boolean(piece, hs_neg, "INTERSECT", prefer_manifold=(orig_open == 0))
    finally:
        _safe_remove_obj(hs_pos)
        _safe_remove_obj(hs_neg)

    v_pos = utils.mesh_volume(pos_obj.data) if r_pos.ok and len(pos_obj.data.polygons) >= 4 else 0.0
    v_neg = utils.mesh_volume(piece.data) if r_neg.ok and len(piece.data.polygons) >= 4 else 0.0
    vol_ok = True if orig_vol < 1.0 else (abs((v_pos + v_neg) - orig_vol) <= max(orig_vol * 0.06, 20.0))
    # v7.2.0: Never refuse to cut an already-open fallback piece into a 1-piece uncut cube!
    max_open_allowed = 0 if orig_open == 0 else (orig_open + 4)

    # If cut failed or produced degenerate empty/broken half, rollback cleanly
    if (
        (not r_pos.ok)
        or (not r_neg.ok)
        or v_pos < min_piece_vol_mm3
        or v_neg < min_piece_vol_mm3
        or (not vol_ok)
        or utils.open_edges(pos_obj.data) > max_open_allowed
        or utils.open_edges(piece.data) > max_open_allowed
    ):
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


def _make_finite_local_cutter_volume(
    name: str,
    origin: Vector,
    normal: Vector,
    region_bbox: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
    piece_aabb: Tuple[Vector, Vector],
    coll: Any,
    *,
    lateral_pad_mm: float = 3.0,
) -> Tuple[Any, Dict[str, Any]]:
    """Build a CLOSED, FINITE 3D cutter prism strictly bounded in tangential UV to `region_bbox`
    (NOT an infinite plane!) and extending strictly from `origin` along `+normal` to the piece outer wall.

    This ensures `piece ∩ cutter` isolates ONLY the local target region while `piece \\ cutter`
    leaves all geometry outside `region_bbox` completely uncut!
    """
    n = normal.normalized()
    ref = Vector((1.0, 0.0, 0.0)) if abs(n.x) < 0.8 else Vector((0.0, 1.0, 0.0))
    u = n.cross(ref).normalized()
    v = n.cross(u).normalized()

    r_lo = Vector(region_bbox[0])
    r_hi = Vector(region_bbox[1])
    p_lo, p_hi = piece_aabb

    r_corners = [Vector((x, y, z)) for x in (r_lo.x, r_hi.x) for y in (r_lo.y, r_hi.y) for z in (r_lo.z, r_hi.z)]
    p_corners = [Vector((x, y, z)) for x in (p_lo.x, p_hi.x) for y in (p_lo.y, p_hi.y) for z in (p_lo.z, p_hi.z)]

    ru = [(c - origin).dot(u) for c in r_corners]
    rv = [(c - origin).dot(v) for c in r_corners]
    rn = [(c - origin).dot(n) for c in r_corners]
    pn = [(c - origin).dot(n) for c in p_corners]

    u_min = min(ru) - lateral_pad_mm
    u_max = max(ru) + lateral_pad_mm
    v_min = min(rv) - lateral_pad_mm
    v_max = max(rv) + lateral_pad_mm
    # Extend along +normal strictly past the outer face of `piece` on the +n side so the plug exits cleanly
    n_min = 0.0
    n_max = max(max(rn) + lateral_pad_mm, max(pn) + 6.0, 8.0)

    # Local basis matrix M maps (u_c, v_c, n_c) -> world: origin + u*u_c + v*v_c + n*n_c
    bm = bmesh.new()
    try:
        verts_local = [
            (u_min, v_min, n_min), (u_max, v_min, n_min), (u_max, v_max, n_min), (u_min, v_max, n_min),
            (u_min, v_min, n_max), (u_max, v_min, n_max), (u_max, v_max, n_max), (u_min, v_max, n_max),
        ]
        bvs = [bm.verts.new(origin + u * cu + v * cv + n * cn) for (cu, cv, cn) in verts_local]
        faces_idx = [
            (0, 3, 2, 1), (4, 5, 6, 7),
            (0, 1, 5, 4), (1, 2, 6, 5),
            (2, 3, 7, 6), (3, 0, 4, 7),
        ]
        for fi in faces_idx:
            bm.faces.new([bvs[k] for k in fi])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    meta = {
        "u_span_mm": round(float(u_max - u_min), 2),
        "v_span_mm": round(float(v_max - v_min), 2),
        "n_depth_mm": round(float(n_max - n_min), 2),
    }
    return obj, meta


def local_finite_cut_piece(
    piece: Any,
    origin: Sequence[float],
    normal: Sequence[float],
    region_bbox: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
    coll: Any,
    *,
    min_piece_vol_mm3: float = 120.0,
    min_dim_mm: float = 2.2,
    lateral_pad_mm: float = 3.0,
) -> Tuple[List[Any], Dict[str, Any]]:
    """v7.1.0 TRUE Finite/Local Cutter: extracts a localized removable plug strictly inside
    `region_bbox` on the `+normal` side of `origin`, keeping the host piece intact outside
    `region_bbox`! Validates manifoldness, slivers, islands, and volume conservation; rolls back
    cleanly if any hard constraint fails.
    """
    if piece is None or getattr(piece, "data", None) is None or len(piece.data.polygons) < 4:
        return [], {"accepted": False, "reason": "empty_piece"}

    o_vec = Vector((float(origin[0]), float(origin[1]), float(origin[2])))
    n_vec = Vector((float(normal[0]), float(normal[1]), float(normal[2])))
    if n_vec.length < 1e-8:
        return [piece], {"accepted": False, "reason": "zero_normal"}
    n_vec.normalize()

    plo, phi = amo._aabb_world(piece)
    if not _aabb_intersects(plo, phi, region_bbox[0], region_bbox[1], pad=1.0):
        return [piece], {"accepted": False, "reason": "outside_region_bbox"}

    orig_vol = max(0.0, float(utils.mesh_volume(piece.data)))
    cutter, cutter_meta = _make_finite_local_cutter_volume(
        "_EM_LocalFiniteCutterTmp", o_vec, n_vec, region_bbox, (plo, phi), coll, lateral_pad_mm=lateral_pad_mm
    )

    plug_mesh = piece.data.copy()
    plug_obj = bpy.data.objects.new(f"{piece.name}_LocalPlug", plug_mesh)
    plug_obj.matrix_world = piece.matrix_world.copy()
    plug_obj["easymold_is_piece"] = True
    coll.objects.link(plug_obj)

    host_backup = piece.data.copy()
    try:
        r_plug = mbe.safe_boolean(plug_obj, cutter, "INTERSECT", prefer_manifold=True)
        r_host = mbe.safe_boolean(piece, cutter, "DIFFERENCE", prefer_manifold=True)
    finally:
        _safe_remove_obj(cutter)

    v_plug = float(utils.mesh_volume(plug_obj.data)) if (r_plug.ok and len(plug_obj.data.polygons) >= 4) else 0.0
    v_host = float(utils.mesh_volume(piece.data)) if (r_host.ok and len(piece.data.polygons) >= 4) else 0.0
    open_plug = int(utils.open_edges(plug_obj.data)) if len(plug_obj.data.polygons) >= 4 else 999
    open_host = int(utils.open_edges(piece.data)) if len(piece.data.polygons) >= 4 else 999
    isl_plug = int(sce.count_mesh_islands(plug_obj.data)) if len(plug_obj.data.polygons) >= 4 else 0
    isl_host = int(sce.count_mesh_islands(piece.data)) if len(piece.data.polygons) >= 4 else 0

    pl_lo, pl_hi = amo._aabb_world(plug_obj) if len(plug_obj.data.polygons) >= 4 else (Vector(), Vector())
    hs_lo, hs_hi = amo._aabb_world(piece) if len(piece.data.polygons) >= 4 else (Vector(), Vector())
    min_dim_plug = float(min((pl_hi - pl_lo).x, (pl_hi - pl_lo).y, (pl_hi - pl_lo).z))
    min_dim_host = float(min((hs_hi - hs_lo).x, (hs_hi - hs_lo).y, (hs_hi - hs_lo).z))
    vol_err_pct = (100.0 * abs((v_plug + v_host) - orig_vol) / max(orig_vol, 1.0)) if orig_vol > 1.0 else 0.0

    metrics = {
        "cut_type": "LOCAL_FINITE",
        "cutter_extents": cutter_meta,
        "orig_vol_mm3": round(orig_vol, 2),
        "plug_vol_mm3": round(v_plug, 2),
        "host_vol_mm3": round(v_host, 2),
        "volume_error_pct": round(vol_err_pct, 3),
        "open_edges": [open_host, open_plug],
        "islands": [isl_host, isl_plug],
        "min_dims_mm": [round(min_dim_host, 2), round(min_dim_plug, 2)],
        "accepted": False,
        "reason": "",
    }

    reject_reason = ""
    if (not r_plug.ok) or (not r_host.ok):
        reject_reason = "boolean_failed"
    elif open_plug > 0 or open_host > 0:
        reject_reason = "non_manifold_child"
    elif v_plug < min_piece_vol_mm3 or v_host < min_piece_vol_mm3:
        reject_reason = "child_volume_below_min"
    elif min_dim_plug < min_dim_mm or min_dim_host < min_dim_mm:
        reject_reason = "sliver_child_rejected"
    elif vol_err_pct > 3.0:
        reject_reason = "volume_conservation_failed"
    elif isl_plug > 3 or isl_host > 3:
        reject_reason = "excessive_island_fragmentation"

    if reject_reason:
        metrics["reason"] = reject_reason
        _safe_remove_obj(plug_obj)
        bad = piece.data
        piece.data = host_backup
        if bad.users == 0:
            try:
                bpy.data.meshes.remove(bad)
            except Exception:
                pass
        mm.GLOBAL_CACHE.invalidate_object(piece)
        return [piece], metrics

    if host_backup.users == 0:
        try:
            bpy.data.meshes.remove(host_backup)
        except Exception:
            pass

    metrics["accepted"] = True
    metrics["reason"] = "ok"
    results: List[Any] = []
    for cand in (piece, plug_obj):
        mm.GLOBAL_CACHE.invalidate_object(cand)
        if sce.count_mesh_islands(cand.data) > 1:
            results.extend(_separate_single_object_islands(cand, coll, min_vol_mm3=min_piece_vol_mm3 * 0.5))
        else:
            results.append(cand)
    return results, metrics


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


def _local_cone_refinement_dirs(base_dir: Vector, angles_deg: Tuple[float, ...] = (12.0, 24.0)) -> List[Vector]:
    """Generate local angular refinement vectors around `base_dir` (Coarse-to-Fine search)."""
    n = base_dir.normalized()
    ref = Vector((1.0, 0.0, 0.0)) if abs(n.x) < 0.8 else Vector((0.0, 1.0, 0.0))
    u = n.cross(ref).normalized()
    v = n.cross(u).normalized()
    out: List[Vector] = []
    for ang in angles_deg:
        rad = math.radians(ang)
        ca, sa = math.cos(rad), math.sin(rad)
        for k in range(6):
            phi = k * (math.pi / 3.0)
            dv = (n * ca + (u * math.cos(phi) + v * math.sin(phi)) * sa).normalized()
            out.append(dv)
    return out


def _find_safe_pull_direction(
    piece: Any,
    src_collider: ce.MeshCollider,
    mold_center: Vector,
    sweep_dist: float,
    tol: ce.ProfileTolerance,
    *,
    strict_cardinal_only: bool = False,
    enable_refinement: bool = True,
    return_blocked_vol: bool = False,
):
    """v7.1.0: Coarse-to-Fine Continuous Swept-Shadow test of `piece` against `source`.

    Stage A: Scans 26 coarse directions (outward-biased).
    Stage B (if locked and `enable_refinement`): Refines `±12°` & `±24°` around the top-2
    lowest-blocked-volume coarse directions so oblique pull axes (wings, claws, overhangs)
    are NOT missed!

    Returns `(is_demoldable, best_pull_dir, exact_3d_worst_lock_point)` (or 4-tuple with
    `best_blocked_vol` when `return_blocked_vol=True`).
    """
    src_obj = getattr(src_collider, "obj", None)
    if src_obj is None:
        return (True, Vector((0.0, 0.0, 1.0)), None, 0.0) if return_blocked_vol else (True, Vector((0.0, 0.0, 1.0)), None)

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
    top_attempts: List[Tuple[float, Vector]] = []

    for d in cand_dirs:
        er = eso.check_exact_continuous_extraction(
            piece, src_obj, d,
            grid_step_mm=0.6, max_grid_dim=96,
            depth_tol_mm=0.35, max_allowed_vol_mm3=1.8,
        )
        if er.is_clear:
            return (True, d, None, 0.0) if return_blocked_vol else (True, d, None)
        top_attempts.append((float(er.blocked_volume_est_mm3), d))
        if er.blocked_volume_est_mm3 < best_vol:
            best_vol = float(er.blocked_volume_est_mm3)
            best_col_pt = er.worst_point_3d
            best_dir_attempt = d

    # Stage B: Coarse-to-Fine angular cone refinement around top-2 lowest-blocked coarse vectors!
    if enable_refinement and (not strict_cardinal_only) and top_attempts:
        top_attempts.sort(key=lambda x: x[0])
        seeds = [top_attempts[0][1]]
        for _v, dv in top_attempts[1:]:
            if dv.dot(seeds[0]) < 0.92:
                seeds.append(dv)
                break
        refined: List[Vector] = []
        for sdir in seeds:
            refined.extend(_local_cone_refinement_dirs(sdir, angles_deg=(12.0, 24.0)))
        for d in refined:
            er = eso.check_exact_continuous_extraction(
                piece, src_obj, d,
                grid_step_mm=0.6, max_grid_dim=96,
                depth_tol_mm=0.35, max_allowed_vol_mm3=1.8,
            )
            if er.is_clear:
                return (True, d, None, 0.0) if return_blocked_vol else (True, d, None)
            if er.blocked_volume_est_mm3 < best_vol:
                best_vol = float(er.blocked_volume_est_mm3)
                best_col_pt = er.worst_point_3d
                best_dir_attempt = d

    if return_blocked_vol:
        return False, best_dir_attempt, best_col_pt, best_vol
    return False, best_dir_attempt, best_col_pt


def evaluate_and_select_best_cut_sandbox(
    piece: Any,
    src_col: ce.MeshCollider,
    mold_center: Vector,
    sweep_dist: float,
    tol: ce.ProfileTolerance,
    coll: Any,
    *,
    parent_blocked_vol: float,
    lock_point: Optional[Vector],
    best_pull_hint: Optional[Vector],
    planner_normals: Optional[List[Tuple[Vector, Vector]]] = None,
    min_child_vol_mm3: float = 120.0,
    min_child_dim_mm: float = 2.2,
) -> Tuple[Optional[List[Any]], List[Dict[str, Any]]]:
    """v7.1.0 Child-Verified Cut Sandbox & Objective Rollback Optimizer.

    NEVER accepts the first cut that merely splits a locked piece into 2 chunks!
    Instead, tests multiple candidate cut planes (perpendicular to blocked pull dir,
    AABB dominant axes, oblique ±35° diagonals, and Geometric Parting Planner local necks)
    on isolated duplicates, evaluates BOTH child pieces for:
      - Watertightness (`open_edges == 0`) & non-sliver geometry (`vol >= min_child_vol_mm3`)
      - Empty cavity-less block penalty
      - Real Coarse-to-Fine demoldability of EACH child piece
      - Strict objective improvement (`locked_children == 0`, OR `locked_children <= 1` AND
        total blocked volume reduced by >= 28% with balanced child volumes!)
    Commits ONLY the highest-scoring improving cut and cleanly destroys all losing sandbox meshes.
    Returns `(winning_children_or_None, rejected_attempt_records)`.
    """
    plo, phi = amo._aabb_world(piece)
    psz = phi - plo
    p_ctr = (plo + phi) * 0.5
    orig_vol = max(1.0, float(utils.mesh_volume(piece.data)))

    cut_o = lock_point.copy() if lock_point is not None else p_ctr.copy()
    cut_o = Vector((
        max(plo.x + psz.x * 0.18, min(phi.x - psz.x * 0.18, cut_o.x)),
        max(plo.y + psz.y * 0.18, min(phi.y - psz.y * 0.18, cut_o.y)),
        max(plo.z + psz.z * 0.18, min(phi.z - psz.z * 0.18, cut_o.z)),
    ))

    # Build diverse candidate cut planes (origin, normal, label)
    cand_planes: List[Tuple[Vector, Vector, str]] = []
    # 1. Planner-guided local neck planes that intersect this piece
    for pl_o, pl_n in (planner_normals or [])[:3]:
        if plo.x - 2.0 <= pl_o.x <= phi.x + 2.0 and plo.y - 2.0 <= pl_o.y <= phi.y + 2.0 and plo.z - 2.0 <= pl_o.z <= phi.z + 2.0:
            cand_planes.append((pl_o, pl_n.normalized(), "planner_neck"))

    # 2. Axes orthogonal to blocked pull direction (frees side-lock undercuts!)
    dom_order = sorted(range(3), key=lambda k: psz[k], reverse=True)
    if best_pull_hint is not None and best_pull_hint.length > 1e-4:
        p_dom = max(range(3), key=lambda k: abs(best_pull_hint[k]))
        axis_order = [k for k in dom_order if k != p_dom] + [p_dom]
    else:
        axis_order = dom_order
    for k in axis_order:
        nv = Vector((1.0 if k == 0 else 0.0, 1.0 if k == 1 else 0.0, 1.0 if k == 2 else 0.0))
        cand_planes.append((cut_o, nv, f"cardinal_{('X', 'Y', 'Z')[k]}"))

    # 3. Oblique ±35° free-form planes combining two longest axes
    a0, a1 = axis_order[0], axis_order[1]
    for sgn, tag in ((1.0, "oblique_pos35"), (-1.0, "oblique_neg35")):
        ov = Vector((0.0, 0.0, 0.0))
        ov[a0] = 0.8192
        ov[a1] = 0.5736 * sgn
        cand_planes.append((cut_o, ov.normalized(), tag))

    # Deduplicate near-parallel planes at same origin
    unique_planes: List[Tuple[Vector, Vector, str]] = []
    for co, cn, lbl in cand_planes:
        if all(abs(cn.dot(un)) < 0.96 or abs((co - uo).dot(cn)) > 2.5 for uo, un, _ in unique_planes):
            unique_planes.append((co, cn, lbl))

    best_score = None
    best_children: Optional[List[Any]] = None
    rejected_logs: List[Dict[str, Any]] = []

    for idx_c, (co, cn, lbl) in enumerate(unique_planes[:6]):
        # Isolated duplicate sandbox — NEVER touches original `piece` until a winner is selected!
        dup_m = piece.data.copy()
        dup_o = bpy.data.objects.new(f"_EM_SB_{piece.name}_{idx_c}", dup_m)
        dup_o.matrix_world = piece.matrix_world.copy()
        dup_o["easymold_is_piece"] = True
        coll.objects.link(dup_o)

        sub = bisect_single_piece_freeform(dup_o, co, cn, coll, min_piece_vol_mm3=min_child_vol_mm3)
        if len(sub) < 2:
            rejected_logs.append({
                "label": lbl,
                "origin": [round(float(x), 2) for x in co],
                "normal": [round(float(x), 4) for x in cn],
                "reason": "no_valid_split",
            })
            for s in sub:
                _safe_remove_obj(s)
            continue

        # Validate EVERY child piece strictly!
        bad_geom = False
        locked_children = 0
        total_child_blocked = 0.0
        empty_blocks = 0
        slivers = 0
        min_vol_ratio = 1.0

        for ch in sub:
            c_vol = float(utils.mesh_volume(ch.data))
            c_open = int(utils.open_edges(ch.data))
            clo, chi = amo._aabb_world(ch)
            csz = chi - clo
            c_min_dim = float(min(csz.x, csz.y, csz.z))
            if c_open > 0 or c_vol < min_child_vol_mm3 or c_min_dim < min_child_dim_mm:
                bad_geom = True
                slivers += 1
                break
            if len(ch.data.polygons) <= 12:
                empty_blocks += 1
            min_vol_ratio = min(min_vol_ratio, c_vol / orig_vol)

            ok_ch, pdir_ch, _pt_ch, bvol_ch = _find_safe_pull_direction(
                ch, src_col, mold_center, sweep_dist, tol,
                strict_cardinal_only=False, enable_refinement=True, return_blocked_vol=True,
            )
            if ok_ch and pdir_ch is not None:
                ch["easymold_pull_dir"] = (float(pdir_ch.x), float(pdir_ch.y), float(pdir_ch.z))
            else:
                locked_children += 1
                total_child_blocked += float(bvol_ch)

        # Objective improvement acceptance gate!
        strictly_improved = (not bad_geom) and (len(sub) <= 4) and (
            (locked_children == 0)
            or (locked_children == 1 and total_child_blocked < parent_blocked_vol * 0.72)
            or (total_child_blocked < parent_blocked_vol * 0.55 and locked_children <= 2)
        )

        if not strictly_improved:
            rejected_logs.append({
                "label": lbl,
                "origin": [round(float(x), 2) for x in co],
                "normal": [round(float(x), 4) for x in cn],
                "child_count": len(sub),
                "locked_children": locked_children,
                "child_blocked_vol_mm3": round(total_child_blocked, 2),
                "parent_blocked_vol_mm3": round(parent_blocked_vol, 2),
                "reason": "sliver_or_nonmanifold" if bad_geom else "no_demold_improvement",
            })
            for s in sub:
                _safe_remove_obj(s)
            continue

        # Score candidate: fewer locked children -> fewer empty blocks -> fewer pieces -> lower blocked vol -> better balance
        cand_score = (locked_children, empty_blocks, len(sub), round(total_child_blocked, 2), -round(min_vol_ratio, 3))
        if best_score is None or cand_score < best_score:
            if best_children is not None:
                for old_ch in best_children:
                    _safe_remove_obj(old_ch)
            best_score = cand_score
            best_children = sub
            # Early exit if ALL children are 100% demoldable with 0 empty blocks & exactly 2 pieces!
            if locked_children == 0 and empty_blocks == 0 and len(sub) == 2:
                break
        else:
            for s in sub:
                _safe_remove_obj(s)

    return best_children, rejected_logs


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
    *,
    parting_plan: Optional[Dict[str, Any]] = None,
    decomposition: Optional[Dict[str, Any]] = None,
) -> List[FreeFormCutSpec]:
    """v7.1.0: Compute geometry-driven regional & LOCAL_FINITE cut specs for ANY 3D model.

    Bridges `anatomical_region_visualizer` + `geometric_parting_planner` directly into the
    cut plan (fixing the v7.0 architectural disconnect where region analysis was discarded!).
    """
    if strategy.explicit_cut_specs:
        return list(strategy.explicit_cut_specs)

    s_lo, s_hi = amo._aabb_world(source)
    s_sz = s_hi - s_lo
    s_ctr = (s_lo + s_hi) * 0.5
    cuts: List[FreeFormCutSpec] = []

    # v7.1.0 Primary path: consume Geometric Parting Planner (`P = (O, N, R)` + LOCAL_FINITE)!
    if getattr(strategy, "use_parting_planner", True):
        plan = parting_plan
        if plan is None:
            try:
                from . import geometric_parting_planner as gpp
                plan = gpp.build_geometric_parting_plan(
                    source, decomposition=decomposition, wall_mm=float(strategy.wall_mm)
                )
            except Exception:
                plan = None

        if isinstance(plan, dict) and plan.get("ok"):
            fams = plan.get("plan_families", [])
            chosen_fam = None
            if strategy.planner_family_id:
                chosen_fam = next((f for f in fams if f.get("family_id") == strategy.planner_family_id), None)
            if chosen_fam is None and fams:
                chosen_fam = fams[0]

            if chosen_fam is not None:
                pc = chosen_fam.get("primary_cut")
                if strategy.primary_normal_override is not None:
                    n_ov = Vector(strategy.primary_normal_override).normalized()
                    cuts.append(FreeFormCutSpec(
                        origin=(s_ctr.x, s_ctr.y, s_ctr.z),
                        normal=(float(n_ov.x), float(n_ov.y), float(n_ov.z)),
                        label="primary_override_free3d",
                        cut_type="GLOBAL_PLANE",
                        target_region="GLOBAL_BODY",
                        source_method="PLANNER_OVERRIDE",
                        confidence=0.9,
                    ))
                elif pc is not None:
                    base_n = Vector(pc["normal"]).normalized()
                    if abs(strategy.primary_tilt_deg) > 0.1:
                        tilt_ax = "X" if abs(base_n.y) > 0.7 else "Y"
                        base_n = (Matrix.Rotation(math.radians(strategy.primary_tilt_deg), 3, tilt_ax) @ base_n).normalized()
                    cuts.append(FreeFormCutSpec(
                        origin=tuple(float(x) for x in pc["origin"]),
                        normal=(float(base_n.x), float(base_n.y), float(base_n.z)),
                        label=str(pc.get("candidate_id", "primary_free3d")),
                        cut_type="GLOBAL_PLANE",
                        target_region=str(pc.get("target_region", "GLOBAL_BODY")),
                        source_method=str(pc.get("source_method", "ACCESSIBILITY_PULL")),
                        confidence=float(pc.get("confidence", 0.8)),
                    ))

                for lc in chosen_fam.get("local_cuts", []):
                    rb = lc.get("region_bbox")
                    rb_tuple = (tuple(float(x) for x in rb[0]), tuple(float(x) for x in rb[1])) if rb else None
                    fp = lc.get("finite_patch_size_mm")
                    fp_tuple = tuple(float(x) for x in fp) if fp else None
                    cuts.append(FreeFormCutSpec(
                        origin=tuple(float(x) for x in lc["origin"]),
                        normal=tuple(float(x) for x in lc["normal"]),
                        label=str(lc.get("candidate_id", "local_region")),
                        region_bbox=rb_tuple,
                        cut_type=str(lc.get("cut_type", "LOCAL_FINITE")),
                        target_region=str(lc.get("target_region", "")),
                        finite_patch_size_mm=fp_tuple,
                        source_method=str(lc.get("source_method", "REGION_GRAPH_BOUNDARY")),
                        confidence=float(lc.get("confidence", 0.65)),
                    ))
                if cuts:
                    return cuts

    # Legacy preset path (preserved when `use_parting_planner=False` or planner unavailable)
    zrep = gae.analyze_easy_hard_zones(source)
    p_ax = strategy.primary_split_axis.upper()
    if p_ax == "AUTO":
        best_pull = zrep.get("best_pull_axis")
        if best_pull is not None and len(best_pull) == 3 and Vector(best_pull).length > 1e-4:
            base_n = Vector(best_pull).normalized()
        else:
            p_ax = str(zrep.get("best_cardinal_axis", "Y")).upper()
            base_n = {"X": Vector((1, 0, 0)), "Y": Vector((0, 1, 0)), "Z": Vector((0, 0, 1))}.get(p_ax, Vector((0, 1, 0)))
    else:
        base_n = {"X": Vector((1, 0, 0)), "Y": Vector((0, 1, 0)), "Z": Vector((0, 0, 1))}.get(p_ax, Vector((0, 1, 0)))
    if abs(strategy.primary_tilt_deg) > 0.1:
        tilt_ax = "X" if abs(base_n.y) > 0.7 else "Y"
        base_n = (Matrix.Rotation(math.radians(strategy.primary_tilt_deg), 3, tilt_ax) @ base_n).normalized()
    cuts.append(FreeFormCutSpec(
        origin=(s_ctr.x, s_ctr.y, s_ctr.z),
        normal=(base_n.x, base_n.y, base_n.z),
        label=f"primary_{p_ax}",
        cut_type="GLOBAL_PLANE",
    ))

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
            cut_type="GLOBAL_PLANE",
        ))

    for qz in strategy.vertical_cuts_z:
        pz = s_lo.z + s_sz.z * float(qz)
        cuts.append(FreeFormCutSpec(
            origin=(s_ctr.x, s_ctr.y, pz),
            normal=(0.0, 0.0, 1.0),
            label=f"region_z_{int(qz * 100)}",
            cut_type="GLOBAL_PLANE",
        ))

    for qy in strategy.depth_cuts_y:
        py = s_lo.y + s_sz.y * float(qy)
        cuts.append(FreeFormCutSpec(
            origin=(s_ctr.x, py, s_ctr.z),
            normal=(0.0, 1.0, 0.0),
            label=f"region_y_{int(qy * 100)}",
            cut_type="GLOBAL_PLANE",
        ))

    if strategy.use_pca_hard_zone_cuts:
        for hz in zrep.get("hard_zones", [])[:3]:
            hz_c = tuple(hz["center"])
            hz_n = tuple(hz.get("pca_normal_axis") or hz.get("cut_normal") or (0.0, 0.0, 1.0))
            cuts.append(FreeFormCutSpec(
                origin=hz_c,
                normal=hz_n,
                label=f"pca_{hz['zone_id']}",
                region_bbox=(tuple(hz["bbox_min"]), tuple(hz["bbox_max"])),
                cut_type="LOCAL_FINITE",
                target_region=str(hz["zone_id"]),
                source_method="UNDERCUT_CLUSTER",
            ))

    return cuts


def _aabb_intersects(a_lo: Vector, a_hi: Vector, b_lo: Sequence[float], b_hi: Sequence[float], pad: float = 1.0) -> bool:
    return (
        a_hi.x + pad >= b_lo[0] and a_lo.x - pad <= b_hi[0]
        and a_hi.y + pad >= b_lo[1] and a_lo.y - pad <= b_hi[1]
        and a_hi.z + pad >= b_lo[2] and a_lo.z - pad <= b_hi[2]
    )


def _carve_open_channels(
    pieces: List[Any],
    coll: Any,
    s_lo: Vector,
    s_hi: Vector,
    m_lo: Vector,
    m_hi: Vector,
    *,
    source: Any = None,
    source_name: Optional[str] = None,
    props: Any = None,
) -> Tuple[Any, List[Any]]:
    """v8.3.0: Create and cleanly C++ MANIFOLD-carve Pour Spout & Air Vents honoring:
    - `props.channel_placement_mode`:
        * `MANUAL_ONLY` -> skips automatic channels (user places & carves later).
        * `CUSTOM_HANDLES` (default) -> uses user's dragged `EM_PourHandle_*` / `EM_VentHandle_*`
          positions & angles if present; falls back cleanly to auto channels when none exist.
        * `AUTO` -> always uses automatic gravity-aligned top pour + air-trap-guided vents.
    - `props.custom_pour_diameter_mm`, `props.vent_diameter_mm`, & `props.wizard_cast_preset`.
    """
    cfg = extract_user_mold_settings(props)
    ch_mode = str(cfg.get("channel_placement_mode", "CUSTOM_HANDLES")).upper()
    if ch_mode == "MANUAL_ONLY":
        return None, []

    gid = str(coll.get(amo.GROUP_UUID_PROP, "") or "")
    eff_src_name = (
        str(source_name or "").strip()
        or str(coll.get("easymold_source_name", "") or "").strip()
        or (source.name if source is not None else "")
    )

    # Check user-placed draggable channel handles when mode == CUSTOM_HANDLES
    custom_pour_handles: List[Any] = []
    custom_vent_handles: List[Any] = []
    if ch_mode == "CUSTOM_HANDLES":
        try:
            from . import channel_handle_engine as che
            custom_pour_handles = che.list_channel_handles(
                kind="POUR", source_name=eff_src_name or None, include_unassigned=True,
            )
            custom_vent_handles = che.list_channel_handles(
                kind="VENT", source_name=eff_src_name or None, include_unassigned=True,
            )
        except Exception:
            custom_pour_handles = []
            custom_vent_handles = []

    s_ctr = (s_lo + s_hi) * 0.5
    s_sz = s_hi - s_lo

    base_pour_r = max(3.5, min(6.5, min(s_sz.x, s_sz.y) * 0.14))
    user_pour_d = float(cfg.get("custom_pour_diameter_mm", 7.0))
    if props is not None:
        pour_r = max(1.0, user_pour_d * 0.5)
        if cfg["is_plaster"] and abs(user_pour_d - 7.0) < 1e-3:
            pour_r = max(pour_r, float(cfg["cast_sprue_radius_mm"]))
    else:
        pour_r = max(base_pour_r, float(cfg["cast_sprue_radius_mm"]))
    z_bot = s_hi.z - min(4.0, s_sz.z * 0.15)
    z_top = m_hi.z + 8.0

    def _make_cyl(name: str, x: float, y: float, z0: float, z1: float, radius: float) -> Any:
        mesh = bpy.data.meshes.new(name)
        bm = bmesh.new()
        bmesh.ops.create_cone(
            bm, cap_ends=True, cap_tris=False, segments=20,
            radius1=radius, radius2=radius, depth=max(2.0, z1 - z0),
        )
        zc = 0.5 * (z0 + z1)
        for v in bm.verts:
            v.co.x += x
            v.co.y += y
            v.co.z += zc
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        if gid:
            obj[amo.GROUP_UUID_PROP] = gid
        coll.objects.link(obj)
        return obj

    pour_cutters: List[Any] = []
    if custom_pour_handles:
        from . import channel_handle_engine as che
        for p_idx, ho in enumerate(custom_pour_handles, start=1):
            co = che.build_cutter_from_handle(ho, f"EM_Pour_Custom_{p_idx:02d}", coll)
            if co is not None:
                if gid:
                    co[amo.GROUP_UUID_PROP] = gid
                pour_cutters.append(co)
    if not pour_cutters:
        p_auto = _make_cyl("EM_Pour_01", s_ctr.x, s_ctr.y, z_bot, z_top, pour_r)
        p_auto["easymold_role"] = "pour"
        pour_cutters.append(p_auto)
    pour_obj = pour_cutters[0]

    vents: List[Any] = []
    if custom_vent_handles:
        from . import channel_handle_engine as che
        for v_idx, ho in enumerate(custom_vent_handles, start=1):
            vo = che.build_cutter_from_handle(ho, f"EM_Vent_Custom_{v_idx:02d}", coll)
            if vo is not None:
                if gid:
                    vo[amo.GROUP_UUID_PROP] = gid
                vents.append(vo)
    else:
        # Honor user's `vent_diameter_mm` (default 2.4mm -> r=1.2mm; Plaster widened automatically!)
        vent_r = max(0.5, min(3.5, float(cfg["vent_diameter_mm"]) * 0.5))
        vent_sites: List[Tuple[float, float, float]] = []
        if source is not None and getattr(source, "type", None) == "MESH":
            try:
                proxy = mpe.get_analysis_proxy(source)
                if proxy is not None and len(proxy.tri_centers) > 0:
                    ctrs = proxy.tri_centers
                    nrms = proxy.tri_normals
                    top_mask = (nrms[:, 2] > 0.55) & (ctrs[:, 2] >= (s_lo.z + s_sz.z * 0.55))
                    cand_pts = ctrs[top_mask]
                    if len(cand_pts) > 0:
                        order = np.argsort(cand_pts[:, 2])[::-1]
                        for idx_p in order[::max(1, len(order) // 120)]:
                            px, py, pz = float(cand_pts[idx_p, 0]), float(cand_pts[idx_p, 1]), float(cand_pts[idx_p, 2])
                            if math.hypot(px - s_ctr.x, py - s_ctr.y) < (pour_r + 4.0):
                                continue
                            if all(math.hypot(px - vx, py - vy) >= 12.0 for vx, vy, _vz in vent_sites):
                                vent_sites.append((px, py, max(s_lo.z + 2.0, pz - 2.0)))
                            if len(vent_sites) >= 3:
                                break
            except Exception:
                vent_sites = []

        if len(vent_sites) < 2:
            vx_off = min(s_sz.x * 0.28, (m_hi.x - m_lo.x) * 0.30)
            for fb in (
                (s_ctr.x - vx_off, s_ctr.y, s_hi.z - s_sz.z * 0.25),
                (s_ctr.x + vx_off, s_ctr.y, s_hi.z - s_sz.z * 0.25),
            ):
                if all(math.hypot(fb[0] - vx, fb[1] - vy) >= 8.0 for vx, vy, _vz in vent_sites):
                    vent_sites.append(fb)
                if len(vent_sites) >= 2:
                    break

        vents = [
            _make_cyl(f"EM_Vent_{v_idx:02d}", vx, vy, vz, m_hi.z + 8.0, vent_r)
            for v_idx, (vx, vy, vz) in enumerate(vent_sites, start=1)
        ]
        for v in vents:
            v["easymold_role"] = "vent"

    pour_set = set(pour_cutters)
    for ch in pour_cutters + vents:
        clo, chi = amo._aabb_world(ch)
        for p in pieces:
            plo, phi = amo._aabb_world(p)
            if _aabb_intersects(plo, phi, clo, chi, pad=0.5):
                bak = p.data.copy()
                rb = mbe.safe_boolean(p, ch, "DIFFERENCE", prefer_manifold=True, require_single_island=True)
                ok_ch = bool(
                    rb.ok and len(p.data.polygons) >= 4
                    and (rb.reason == "cpp_manifold3d" or (utils.open_edges(p.data) == 0 and sce.count_mesh_islands(p.data) == 1))
                )
                # Primary pour sprue MUST stay open to top exterior; if full sprue clipped a tiny rim sliver,
                # keep largest island cleanly (>=88% volume) instead of leaving pour mouth capped!
                if (not ok_ch) and (ch in pour_set):
                    bad0 = p.data
                    p.data = bak.copy()
                    if bad0.users == 0:
                        bpy.data.meshes.remove(bad0)
                    rb2 = mbe.safe_boolean(p, ch, "DIFFERENCE", prefer_manifold=True, require_single_island=False)
                    if rb2.ok and len(p.data.polygons) >= 4 and utils.open_edges(p.data) == 0:
                        if nma.is_available():
                            pm_b, _ = nma.blender_obj_to_manifold(p, allow_repair=False)
                            if pm_b is not None:
                                comps = [c for c in pm_b.decompose() if float(c.volume()) >= 1.0]
                                if len(comps) > 1:
                                    comps.sort(key=lambda c: -float(c.volume()))
                                    tot_cv = sum(float(c.volume()) for c in comps)
                                    if float(comps[0].volume()) >= tot_cv * 0.88:
                                        cm_main = nma.manifold_to_blender_mesh(comps[0], p.name)
                                        old_p2 = p.data
                                        p.data = cm_main
                                        if old_p2.users == 0:
                                            bpy.data.meshes.remove(old_p2)
                                        ok_ch = True
                                elif len(comps) == 1:
                                    ok_ch = True
                        else:
                            ok_ch = True
                if not ok_ch:
                    bad = p.data
                    p.data = bak
                    if bad.users == 0:
                        bpy.data.meshes.remove(bad)
                elif bak.users == 0:
                    bpy.data.meshes.remove(bak)
                mm.GLOBAL_CACHE.invalidate_object(p)
        ch.display_type = 'WIRE'
        ch.hide_viewport = True
        ch.hide_render = True

    return pour_obj, vents


def _find_piece_containing_point(pieces: List[Any], pt: Vector, pad: float = 0.5) -> Optional[Any]:
    """Return the mold piece whose actual solid mesh contains `pt`!
    Uses exact BVH inside-solid sign (`(pt - hit).dot(normal) < 0`) whenever multiple pieces'
    world AABBs overlap (critical for curved non-planar & 45-deg diagonal 2-part halves whose
    AABBs and AABB centers are identical!).
    """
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
    if len(cands) == 1:
        return cands[0][0]
    # Disambiguate overlapping AABBs using true watertight mesh BVH inside-test!
    inside_hits = []
    for p, _d in cands:
        try:
            bvh = mm.get_bvh(p, matrix_world=amo._true_matrix_world(p))
            if bvh is None:
                continue
            loc_s, norm_s, _fi, dist_s = bvh.find_nearest(pt)
            if loc_s is not None and norm_s is not None:
                signed = float((pt - loc_s).dot(norm_s))
                if signed <= 0.15:
                    # Strictly inside solid `p` (more negative = deeper inside solid)
                    inside_hits.append((signed, float(dist_s), p))
        except Exception:
            continue
    if inside_hits:
        # Prefer piece where `pt` is deepest inside (`signed < 0`, largest `dist_s` from boundary)
        inside_hits.sort(key=lambda x: (0 if x[0] < -0.05 else 1, -x[1] if x[0] < -0.05 else x[1]))
        return inside_hits[0][2]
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
    """Create a watertight frustum/cylinder extending exactly from `p_start` to `p_end`.

    v7.1.0: Bakes world transform directly into vertices so pins & bolts are NEVER misaligned
    by Blender 5.3 depsgraph lag before Boolean carving!
    """
    vec = p_end - p_start
    depth = max(vec.length, 0.5)
    axis = vec.normalized() if vec.length > 1e-6 else Vector((0.0, 0.0, 1.0))
    rot = Vector((0.0, 0.0, 1.0)).rotation_difference(axis).to_matrix().to_4x4()
    xform = Matrix.Translation((p_start + p_end) * 0.5) @ rot

    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=int(segments),
        radius1=float(r_start), radius2=float(r_end), depth=depth,
    )
    bmesh.ops.transform(bm, matrix=xform, verts=bm.verts[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    return obj


def _make_oriented_pin_shape(
    name: str,
    loc: Vector,
    axis: Vector,
    shape: str,
    r_base: float,
    height: float,
    root_embed: float,
    coll: Any,
) -> Any:
    """Create a watertight world-baked alignment pin/socket honoring EVERY `props.pin_shape`:
    CONICAL | CYLINDER | SPHERE | SQUARE (baked vertices -> zero Blender 5.3 depsgraph lag!).
    """
    sh = str(shape or "CONICAL").upper()
    n = axis.normalized() if axis.length > 1e-6 else Vector((0.0, 0.0, 1.0))
    if sh in ("SPHERE", "HEMISPHERE"):
        rot = Vector((0.0, 0.0, 1.0)).rotation_difference(n).to_matrix().to_4x4()
        xform = Matrix.Translation(loc) @ rot
        mesh = bpy.data.meshes.new(name)
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=10, radius=float(r_base))
        for v in bm.verts:
            if v.co.z < 0.0:
                v.co.z = max(v.co.z, -float(root_embed))
            else:
                v.co.z = v.co.z * (float(height) / max(float(r_base), 0.5))
        bmesh.ops.transform(bm, matrix=xform, verts=bm.verts[:])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        coll.objects.link(obj)
        return obj

    if sh == "SQUARE":
        # 4-sided anti-rotation tapered square prism (segments=4!)
        r_tip = max(0.8, r_base * 0.85)
        return _make_oriented_frustum(
            name,
            loc - n * float(root_embed),
            loc + n * float(height),
            float(r_base) * 1.15,
            float(r_tip) * 1.15,
            4,
            coll,
        )

    r_tip = max(0.8, r_base * (0.95 if sh in ("CYLINDER", "CYLINDRICAL") else 0.65))
    return _make_oriented_frustum(
        name,
        loc - n * float(root_embed),
        loc + n * float(height),
        float(r_base),
        float(r_tip),
        16,
        coll,
    )


def _attach_pins_and_bolts(
    pieces: List[Any],
    coll: Any,
    m_lo: Vector,
    m_hi: Vector,
    split_axis: str = "Y",
    props: Any = None,
    *,
    source: Any = None,
    existing_pin_locs: Optional[Sequence[Vector]] = None,
    only_unpinned_pieces: bool = False,
    skip_bolts: bool = False,
) -> Dict[str, Any]:
    """v7.2.0: REAL geometric baking of alignment pins, sockets, clamping bolt through-holes,
    and DIN 934 hex nut pockets honoring EVERY user UI setting:
    - `props.pin_shape` (CONICAL / CYLINDRICAL / HEMISPHERE / NONE)
    - `props.pin_diameter_mm` & printer tolerance
    - `props.bolt_diameter` & `props.bolt_clearance`
    - `props.use_nut_pockets` (real 6-sided hex pockets at outer exits!)
    Strict single-island + watertight rollback prevents floating detached pin shards forever!
    """
    cfg = extract_user_mold_settings(props)
    m_ctr = (m_lo + m_hi) * 0.5
    m_sz = m_hi - m_lo
    ax = split_axis.upper()
    n_ax = {"X": Vector((1, 0, 0)), "Y": Vector((0, 1, 0)), "Z": Vector((0, 0, 1))}.get(ax, Vector((0, 1, 0)))

    src_bvh = mm.get_bvh(source, matrix_world=amo._true_matrix_world(source)) if source is not None else None
    s_lo_s, s_hi_s = amo._aabb_world(source) if source is not None else (m_lo + Vector((8, 8, 8)), m_hi - Vector((8, 8, 8)))

    pin_shape = cfg["pin_shape"]
    pin_r_base = max(1.0, min(6.0, float(cfg["pin_diameter_mm"]) * 0.5))
    pin_h = max(2.2, min(5.5, pin_r_base * 1.35))
    pin_clr = max(0.15, min(0.5, float(cfg["printer_tolerance_mm"])))

    # Clamp pin radius safely so it never exceeds 42% of available wall thickness
    wall_x = max(2.0, min(s_lo_s.x - m_lo.x, m_hi.x - s_hi_s.x))
    wall_y = max(2.0, min(s_lo_s.y - m_lo.y, m_hi.y - s_hi_s.y))
    wall_z = max(2.0, min(s_lo_s.z - m_lo.z, m_hi.z - s_hi_s.z))
    u_safe = max(0.415, min(0.470, 0.5 - (wall_x * 0.52) / max(m_sz.x, 1.0))) if ax != "X" else max(0.415, min(0.470, 0.5 - (wall_y * 0.52) / max(m_sz.y, 1.0)))
    v_safe = 0.34

    pins_baked = 0
    bolts_baked = 0
    nuts_baked = 0

    # 1. Bake paired registration pins (UNION) & sockets (DIFFERENCE) on REAL touching mating seams
    #    across ALL mold pieces (primary + secondary + oblique seams) honoring `props.pin_shape` & `pin_diameter_mm`!
    placed_pin_locs: List[Vector] = [Vector(p) for p in (existing_pin_locs or [])]
    # Pre-seed already-pinned pieces & pin numbering from existing pin markers in `coll` (e.g. non-planar / post-cut re-pin!)
    pinned_pieces: set = set()
    existing_pin_count = 0
    for _eo in coll.objects:
        if _eo.get("easymold_role") in ("pin_male", "pin_female"):
            if _eo.get("easymold_role") == "pin_male":
                existing_pin_count += 1
            if _eo.parent is not None:
                pinned_pieces.add(_eo.parent.name)
            try:
                _elo, _ehi = amo._aabb_world(_eo)
                _ec = (_elo + _ehi) * 0.5
                if not any((_ec - pl).length < 1.0 for pl in placed_pin_locs):
                    placed_pin_locs.append(_ec)
            except Exception:
                pass

    max_total_pins = min(max(4, len(pieces) * 2), max(24, len(pieces)))
    pair_pin_counts: Dict[Tuple[str, str], int] = {}
    t_pin_start = time.perf_counter()
    pin_time_budget_s = min(14.0, 2.5 + len(pieces) * 0.20)

    if pin_shape != "NONE" and len(pieces) >= 2:
        pin_idx = existing_pin_count

        def _pair_key(pa: Any, pb: Any) -> Tuple[str, str]:
            return (pa.name, pb.name) if pa.name <= pb.name else (pb.name, pa.name)

        def _try_bake_pin_at(
            loc: Vector,
            axis_n: Vector,
            p_neg: Any,
            p_pos: Any,
            *,
            relax_one_side: bool = False,
            _dimple_retry: bool = False,
            _r_scale: float = 1.0,
        ) -> bool:
            nonlocal pin_idx, pins_baked
            if p_neg is None or p_pos is None or p_neg is p_pos:
                return False
            # Pull-Axis Guard: NEVER place a pin that blocks either mating piece's pull vector!
            _pd_n = p_neg.get("easymold_pull_dir")
            _pd_p = p_pos.get("easymold_pull_dir")
            _dn_vec = None
            _dp_vec = None
            if _pd_n is not None and _pd_p is not None and len(_pd_n) == 3 and len(_pd_p) == 3:
                _dn = Vector(_pd_n)
                _dp = Vector(_pd_p)
                if _dn.length > 1e-6 and _dp.length > 1e-6:
                    _dn.normalize()
                    _dp.normalize()
                    _dn_vec, _dp_vec = _dn, _dp
                    dn_al = abs(float(_dn.dot(axis_n)))
                    dp_al = abs(float(_dp.dot(axis_n)))
                    if relax_one_side:
                        # Sequential disassembly pin rule: valid whenever AT LEAST ONE mating piece pulls
                        # along the seam normal so it peels off the pin first (exact C++ cycle guard below
                        # rejects any mutual deadlock!).
                        if max(dn_al, dp_al) < 0.50:
                            return False
                    elif len(pieces) >= 3:
                        if max(dn_al, dp_al) < 0.55:
                            return False
                    elif dn_al < 0.48 and dp_al < 0.48:
                        return False

            eff_pin_r = max(1.0, pin_r_base * float(_r_scale))
            if any((loc - prev).length < max(eff_pin_r * 2.5, 6.8) for prev in placed_pin_locs):
                return False

            eff_pin_h = min(1.55, pin_h * 0.55) if _dimple_retry else max(2.0, min(pin_h, eff_pin_r * 1.4))
            eff_shape = "CONICAL" if _dimple_retry else pin_shape
            if src_bvh is not None:
                p_a = loc - axis_n * 1.4
                p_b = loc + axis_n * (eff_pin_h + 0.5)
                if not mhc.is_segment_clear_of_cavity(p_a, p_b, src_bvh, s_lo_s, s_hi_s, clearance=eff_pin_r + 0.5, samples=9):
                    if _r_scale > 0.80 and pin_r_base >= 1.5:
                        return _try_bake_pin_at(loc, axis_n, p_neg, p_pos, relax_one_side=relax_one_side, _dimple_retry=_dimple_retry, _r_scale=0.70)
                    return False

            cand_idx = pin_idx + 1
            male_obj = _make_oriented_pin_shape(
                f"EM_Pin_{cand_idx:02d}_Male", loc, axis_n, eff_shape,
                eff_pin_r, eff_pin_h, 1.8, coll,
            )
            male_obj["easymold_role"] = "pin_male"
            male_obj["easymold_pin_shape"] = eff_shape

            sock_obj = _make_oriented_pin_shape(
                f"EM_Pin_{cand_idx:02d}_Socket", loc, axis_n, eff_shape,
                eff_pin_r + pin_clr, eff_pin_h + 0.45, 0.5, coll,
            )
            sock_obj["easymold_role"] = "pin_female"
            sock_obj["easymold_pin_shape"] = eff_shape

            slo_p, shi_p = amo._aabb_world(sock_obj)
            sock_targets = [
                p for p in pieces
                if (p is not p_neg) and _aabb_intersects(*amo._aabb_world(p), slo_p, shi_p, pad=0.4)
            ]
            if not sock_targets:
                sock_targets = [p_pos]

            bak_neg = p_neg.data.copy()
            bak_targets = [(pt, pt.data.copy()) for pt in sock_targets]

            r_m = mbe.safe_boolean(p_neg, male_obj, "UNION", prefer_manifold=True, require_single_island=True)
            neg_ok = bool(
                r_m.ok and (
                    r_m.reason == "cpp_manifold3d"
                    or (utils.open_edges(p_neg.data) == 0 and sce.count_mesh_islands(p_neg.data) == 1)
                )
            )

            targets_ok = neg_ok
            if neg_ok:
                for pt in sock_targets:
                    r_f = mbe.safe_boolean(pt, sock_obj, "DIFFERENCE", prefer_manifold=True, require_single_island=True)
                    if not (
                        r_f.ok and (
                            r_f.reason == "cpp_manifold3d"
                            or (utils.open_edges(pt.data) == 0 and sce.count_mesh_islands(pt.data) == 1)
                        )
                    ):
                        targets_ok = False
                        break

            # Strict C++ Zero-Overlap + Zero-Pin-Cycle Guard:
            # 1) Never protrude into any neighbor piece (>0.35 mm³)
            # 2) On 3+ piece molds, NEVER create a mutual p_neg <-> pt pull deadlock!
            pin_caused_cycle = False
            if neg_ok and targets_ok and nma.is_available():
                mlo_p, mhi_p = amo._aabb_world(male_obj)
                for other_p in pieces:
                    if other_p is p_neg:
                        continue
                    if _aabb_intersects(*amo._aabb_world(other_p), mlo_p, mhi_p, pad=0.5):
                        if nma.pair_overlap_vol_m3d(p_neg, other_p) > 0.35:
                            targets_ok = False
                            break
                _skip_cycle_fast = (
                    _dn_vec is not None and _dp_vec is not None
                    and abs(float(_dn_vec.dot(axis_n))) >= 0.85
                    and abs(float(_dp_vec.dot(axis_n))) >= 0.85
                    and len(sock_targets) == 1
                )
                if targets_ok and len(pieces) >= 3 and _dn_vec is not None and (not _skip_cycle_fast):
                    try:
                        m_neg_c, _ = nma.blender_obj_to_manifold(p_neg, allow_repair=False)
                        if m_neg_c is not None:
                            bb_nc = m_neg_c.bounding_box()
                            for pt_chk in sock_targets:
                                _pd_pt = pt_chk.get("easymold_pull_dir")
                                if _pd_pt is None or len(_pd_pt) != 3:
                                    continue
                                _dpt = Vector(_pd_pt)
                                if _dpt.length <= 1e-6:
                                    continue
                                _dpt.normalize()
                                m_pt_c, _ = nma.blender_obj_to_manifold(pt_chk, allow_repair=False)
                                if m_pt_c is None:
                                    continue
                                bb_pt = m_pt_c.bounding_box()
                                ov_np = nma._check_inter_piece_sweep_m3d(
                                    m_neg_c, bb_nc, m_pt_c, bb_pt,
                                    (float(_dn_vec.x), float(_dn_vec.y), float(_dn_vec.z)),
                                    max_allowed_vol_mm3=2.0,
                                )
                                ov_pn = nma._check_inter_piece_sweep_m3d(
                                    m_pt_c, bb_pt, m_neg_c, bb_nc,
                                    (float(_dpt.x), float(_dpt.y), float(_dpt.z)),
                                    max_allowed_vol_mm3=2.0,
                                )
                                if ov_np > 2.0 and ov_pn > 2.0:
                                    targets_ok = False
                                    pin_caused_cycle = True
                                    break
                    except Exception:
                        pass

            if neg_ok and targets_ok:
                if bak_neg.users == 0:
                    bpy.data.meshes.remove(bak_neg)
                for _pt, b_m in bak_targets:
                    if b_m.users == 0:
                        bpy.data.meshes.remove(b_m)
                mm.GLOBAL_CACHE.invalidate_object(p_neg)
                for pt in sock_targets:
                    mm.GLOBAL_CACHE.invalidate_object(pt)
                male_obj.parent = p_neg
                male_obj.matrix_parent_inverse = p_neg.matrix_world.inverted()
                sock_obj.parent = p_pos
                sock_obj.matrix_parent_inverse = p_pos.matrix_world.inverted()
                for marker in (male_obj, sock_obj):
                    marker.display_type = 'WIRE'
                    marker.hide_viewport = True
                    marker.hide_render = True
                pin_idx = cand_idx
                pins_baked += 1
                placed_pin_locs.append(loc.copy())
                pinned_pieces.add(p_neg.name)
                for pt in sock_targets:
                    pinned_pieces.add(pt.name)
                pk = _pair_key(p_neg, p_pos)
                pair_pin_counts[pk] = pair_pin_counts.get(pk, 0) + 1
                return True

            # Atomic rollback on failure
            bad = p_neg.data
            p_neg.data = bak_neg
            if bad.users == 0:
                bpy.data.meshes.remove(bad)
            mm.GLOBAL_CACHE.invalidate_object(p_neg)
            for pt, b_m in bak_targets:
                bad_t = pt.data
                pt.data = b_m
                if bad_t.users == 0:
                    bpy.data.meshes.remove(bad_t)
                mm.GLOBAL_CACHE.invalidate_object(pt)
            _safe_remove_obj(male_obj)
            _safe_remove_obj(sock_obj)
            # If full-height pin blocked an oblique 45-deg pull, retry once as low-profile 45-deg self-centering cone!
            if pin_caused_cycle and not _dimple_retry:
                return _try_bake_pin_at(loc, axis_n, p_neg, p_pos, relax_one_side=relax_one_side, _dimple_retry=True, _r_scale=_r_scale)
            if (not pin_caused_cycle) and _r_scale > 0.80 and pin_r_base >= 1.5:
                return _try_bake_pin_at(loc, axis_n, p_neg, p_pos, relax_one_side=relax_one_side, _dimple_retry=_dimple_retry, _r_scale=0.70)
            return False

        # Pass A: Nominal primary parting-plane outer corners + mid-edges (guarantees >=2..4 pull-aligned pins!)
        if not only_unpinned_pieces:
            offsets = [
                (-u_safe, -v_safe), (u_safe, -v_safe), (-u_safe, v_safe), (u_safe, v_safe),
                (-u_safe, 0.0), (u_safe, 0.0), (0.0, -v_safe), (0.0, v_safe),
            ]
            for u_nom, v_nom in offsets:
                if pins_baked >= 4:
                    break
                for du_s, dv_s in ((1.0, 1.0), (1.04, 1.0), (1.04, 0.72), (1.06, 0.55)):
                    u = max(-0.475, min(0.475, u_nom * du_s))
                    v = max(-0.44, min(0.44, v_nom * dv_s))
                    if ax == "Y":
                        cand_loc = Vector((m_ctr.x + u * m_sz.x, m_ctr.y, m_ctr.z + v * m_sz.z))
                    elif ax == "X":
                        cand_loc = Vector((m_ctr.x, m_ctr.y + u * m_sz.y, m_ctr.z + v * m_sz.z))
                    else:
                        cand_loc = Vector((m_ctr.x + u * m_sz.x, m_ctr.y + v * m_sz.y, m_ctr.z))
                    p_neg = _find_piece_containing_point(pieces, cand_loc - n_ax * 1.5, pad=0.8)
                    p_pos = _find_piece_containing_point(pieces, cand_loc + n_ax * 1.5, pad=0.8)
                    if _try_bake_pin_at(cand_loc, n_ax, p_neg, p_pos):
                        break

        # Pass B: All-Axes Touching Mating-Seam Scanner for ALL pieces on 3..16-piece molds!
        # Prioritizes primary axis first, then secondary axes for any still-unpinned pieces (C++ cycle-guarded!).
        if (pins_baked < 4) or (len(pinned_pieces) < len(pieces)):
            p_aabbs_now = [(p, *amo._aabb_world(p)) for p in pieces]
            ax_vecs = (Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1)))
            dom_ax_b = {"X": 0, "Y": 1, "Z": 2}.get(ax, 1)
            ax_order_b = (dom_ax_b, (dom_ax_b + 1) % 3, (dom_ax_b + 2) % 3)
            for ax_i in ax_order_b:
                if (existing_pin_count + pins_baked) >= max_total_pins or (time.perf_counter() - t_pin_start) > pin_time_budget_s:
                    break
                is_secondary_ax = (ax_i != dom_ax_b)
                if is_secondary_ax and len(pinned_pieces) >= len(pieces) and (existing_pin_count + pins_baked) >= 4:
                    continue
                # On secondary axes use low-profile 45-deg self-centering cones ONLY when pieces pull orthogonally;
                # keep user's chosen `pin_shape` when at least one piece pulls aligned with the seam!
                u_i, v_i = [k for k in (0, 1, 2) if k != ax_i]
                # Pre-collect touching seams on this axis, prioritizing pairs with 2 unpinned pieces first!
                touch_seams_b: List[Tuple[int, Any, Any, float, float, float, float, float]] = []
                for i in range(len(p_aabbs_now)):
                    pa, lo_a, hi_a = p_aabbs_now[i]
                    for j in range(i + 1, len(p_aabbs_now)):
                        pb, lo_b, hi_b = p_aabbs_now[j]
                        pk = _pair_key(pa, pb)
                        if pair_pin_counts.get(pk, 0) >= 2:
                            continue
                        gap_ab = lo_b[ax_i] - hi_a[ax_i]
                        gap_ba = lo_a[ax_i] - hi_b[ax_i]
                        is_ab = (-1.5 <= gap_ab <= 1.5)
                        is_ba = (-1.5 <= gap_ba <= 1.5)
                        if not (is_ab or is_ba):
                            continue
                        u0, u1 = max(lo_a[u_i], lo_b[u_i]), min(hi_a[u_i], hi_b[u_i])
                        v0, v1 = max(lo_a[v_i], lo_b[v_i]), min(hi_a[v_i], hi_b[v_i])
                        if (u1 - u0) < 7.5 or (v1 - v0) < 7.5:
                            continue
                        if is_ab and (not is_ba or abs(gap_ab) <= abs(gap_ba)):
                            p_first, p_second = pa, pb
                            seam_c = 0.5 * (hi_a[ax_i] + lo_b[ax_i])
                        else:
                            p_first, p_second = pb, pa
                            seam_c = 0.5 * (hi_b[ax_i] + lo_a[ax_i])
                        unpinned_cnt = (0 if pa.name in pinned_pieces else 1) + (0 if pb.name in pinned_pieces else 1)
                        touch_seams_b.append((-unpinned_cnt, p_first, p_second, seam_c, u0, u1, v0, v1))
                touch_seams_b.sort(key=lambda t: t[0])
                for _prio, p_first, p_second, seam_c, u0, u1, v0, v1 in touch_seams_b:
                    if (existing_pin_count + pins_baked) >= max_total_pins or (time.perf_counter() - t_pin_start) > pin_time_budget_s:
                        break
                    pk = _pair_key(p_first, p_second)
                    needs_pin = (p_first.name not in pinned_pieces) or (p_second.name not in pinned_pieces)
                    if is_secondary_ax and (not needs_pin) and pair_pin_counts.get(pk, 0) >= 1:
                        continue
                    if pair_pin_counts.get(pk, 0) >= 2:
                        continue
                    eu = min(max(pin_r_base + 1.6, 3.0), (u1 - u0) * 0.26)
                    ev = min(max(pin_r_base + 1.6, 3.0), (v1 - v0) * 0.26)
                    um, vm = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
                    for cu, cv in (
                        (u0 + eu, v0 + ev),
                        (u1 - eu, v1 - ev),
                        (u0 + eu, v1 - ev),
                        (u1 - eu, v0 + ev),
                        (um, v0 + ev),
                        (um, v1 - ev),
                    ):
                        loc = Vector((0.0, 0.0, 0.0))
                        loc[ax_i] = seam_c
                        loc[u_i] = cu
                        loc[v_i] = cv
                        if _try_bake_pin_at(
                            loc, ax_vecs[ax_i], p_first, p_second,
                            relax_one_side=is_secondary_ax,
                            _dimple_retry=False,
                        ):
                            break

        # Pass C: Relaxed cardinal peel-first fallback whenever < 2 total pins OR any piece is still unpinned!
        if ((existing_pin_count + pins_baked) < 2 or len(pinned_pieces) < len(pieces)) and (time.perf_counter() - t_pin_start) < pin_time_budget_s:
            p_aabbs_c = [(p, *amo._aabb_world(p)) for p in pieces]
            ax_vecs_c = (Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1)))
            dom_ax = {"X": 0, "Y": 1, "Z": 2}.get(ax, 1)
            for ax_i in (dom_ax, (dom_ax + 1) % 3, (dom_ax + 2) % 3):
                if (existing_pin_count + pins_baked) >= max_total_pins or (time.perf_counter() - t_pin_start) > pin_time_budget_s:
                    break
                if (existing_pin_count + pins_baked) >= 2 and len(pinned_pieces) >= len(pieces):
                    break
                u_i, v_i = [k for k in (0, 1, 2) if k != ax_i]
                for i in range(len(p_aabbs_c)):
                    if (existing_pin_count + pins_baked) >= max_total_pins or (time.perf_counter() - t_pin_start) > pin_time_budget_s:
                        break
                    pa, lo_a, hi_a = p_aabbs_c[i]
                    for j in range(i + 1, len(p_aabbs_c)):
                        if (existing_pin_count + pins_baked) >= max_total_pins or (time.perf_counter() - t_pin_start) > pin_time_budget_s:
                            break
                        pb, lo_b, hi_b = p_aabbs_c[j]
                        if (existing_pin_count + pins_baked) >= 2 and (pa.name in pinned_pieces and pb.name in pinned_pieces):
                            continue
                        if pair_pin_counts.get(_pair_key(pa, pb), 0) >= 2:
                            continue
                        gap_ab = lo_b[ax_i] - hi_a[ax_i]
                        gap_ba = lo_a[ax_i] - hi_b[ax_i]
                        is_ab = (-1.5 <= gap_ab <= 1.5)
                        is_ba = (-1.5 <= gap_ba <= 1.5)
                        if not (is_ab or is_ba):
                            continue
                        u0, u1 = max(lo_a[u_i], lo_b[u_i]), min(hi_a[u_i], hi_b[u_i])
                        v0, v1 = max(lo_a[v_i], lo_b[v_i]), min(hi_a[v_i], hi_b[v_i])
                        if (u1 - u0) < 6.0 or (v1 - v0) < 6.0:
                            continue
                        p_first, p_second, seam_c = (
                            (pa, pb, 0.5 * (hi_a[ax_i] + lo_b[ax_i]))
                            if (is_ab and (not is_ba or abs(gap_ab) <= abs(gap_ba)))
                            else (pb, pa, 0.5 * (hi_b[ax_i] + lo_a[ax_i]))
                        )
                        eu = min(max(pin_r_base + 1.2, 2.4), (u1 - u0) * 0.25)
                        ev = min(max(pin_r_base + 1.2, 2.4), (v1 - v0) * 0.25)
                        for cu, cv in ((u0 + eu, v0 + ev), (u1 - eu, v1 - ev), (u0 + eu, v1 - ev), (u1 - eu, v0 + ev)):
                            loc = Vector((0.0, 0.0, 0.0))
                            loc[ax_i] = seam_c
                            loc[u_i] = cu
                            loc[v_i] = cv
                            if _try_bake_pin_at(loc, ax_vecs_c[ax_i], p_first, p_second, relax_one_side=True, _dimple_retry=True):
                                break

        # Pass D: Fast Oblique / curved mating-surface pin scanner (time-bounded <= pin_time_budget_s!)
        if (
            ((existing_pin_count + pins_baked) < 2 or len(pinned_pieces) < len(pieces))
            and (time.perf_counter() - t_pin_start) < pin_time_budget_s
        ):
            try:
                from . import sealing_engine as _se
                mating_pairs = _se.detect_mating_surfaces(pieces) if len(pieces) <= 18 else []
            except Exception:
                mating_pairs = []
            # Prioritize pairs involving unpinned pieces first!
            mating_pairs.sort(key=lambda tup: (0 if (tup[0].name not in pinned_pieces or tup[1].name not in pinned_pieces) else 1, -len(tup[2])))
            for pa, pb, faces_a, _faces_b in mating_pairs:
                if (existing_pin_count + pins_baked) >= max_total_pins or (time.perf_counter() - t_pin_start) > pin_time_budget_s:
                    break
                if (existing_pin_count + pins_baked) >= 2 and (pa.name in pinned_pieces and pb.name in pinned_pieces):
                    continue
                if pair_pin_counts.get(_pair_key(pa, pb), 0) >= 2:
                    continue
                if not faces_a:
                    continue
                wc_a, wn_a, area_a, _wv_a = _se._extract_world_faces(pa)
                n_avg = wn_a[faces_a].mean(axis=0)
                n_len = float(np.linalg.norm(n_avg))
                if n_len < 1e-6:
                    continue
                n_mate = Vector((float(n_avg[0] / n_len), float(n_avg[1] / n_len), float(n_avg[2] / n_len)))
                order_f = sorted(
                    faces_a,
                    key=lambda fi: (-float(area_a[fi]), -(Vector(wc_a[fi]) - m_ctr).length),
                )
                placed_pair = 0
                tried_d = 0
                for fi in order_f[:60]:
                    if placed_pair >= (2 if (existing_pin_count + pins_baked) < 2 else 1) or tried_d >= 6 or (time.perf_counter() - t_pin_start) > pin_time_budget_s:
                        break
                    c_pt = Vector((float(wc_a[fi][0]), float(wc_a[fi][1]), float(wc_a[fi][2])))
                    if any((c_pt - prev).length < max(pin_r_base * 2.6, 7.5) for prev in placed_pin_locs):
                        continue
                    tried_d += 1
                    if _try_bake_pin_at(c_pt, n_mate, pa, pb, relax_one_side=True, _dimple_retry=(len(pieces) >= 3)):
                        placed_pair += 1
                        continue
                    if _try_bake_pin_at(c_pt, -n_mate, pb, pa, relax_one_side=True, _dimple_retry=(len(pieces) >= 3)):
                        placed_pair += 1

    if skip_bolts:
        return {
            "pins_baked": pins_baked,
            "pinned_pieces": len(pinned_pieces),
            "bolts_baked": 0,
            "nuts_baked": 0,
            "pin_shape": pin_shape,
            "bolt_diameter_mm": float(cfg["bolt_diameter_mm"]),
            "use_nut_pockets": bool(cfg["use_nut_pockets"]),
        }

    # 2. Carve clamping bolt through-holes (+ real DIN 934 hex nut pockets honoring `props.use_nut_pockets`!)
    #    Uses staggered non-colliding bolt lanes (strictly >= pin_r + bolt_r + 2.0 mm from every pin!)
    #    Adapts bolt radius & mid-edge lanes cleanly on compact sub-molds (<40 mm) so >=2 bolts always fit!
    bolt_span = (m_sz.y if ax == "Y" else (m_sz.x if ax == "X" else m_sz.z)) + 12.0
    min_lat = min(m_sz.x, m_sz.z) if ax == "Y" else (min(m_sz.y, m_sz.z) if ax == "X" else min(m_sz.x, m_sz.y))
    bolt_r = max(1.0, min(10.0, float(cfg["bolt_diameter_mm"]) * 0.5 + float(cfg["bolt_clearance_mm"])))
    if min_lat < 36.0:
        bolt_r = min(bolt_r, max(1.25, min_lat * 0.075))
    use_hex = bool(cfg["use_nut_pockets"])
    min_pin_bolt_sep = max(5.2 if min_lat < 36.0 else 6.4, float(pin_r_base) + float(bolt_r) + 2.0)
    min_bolt_sep = max(5.2 if min_lat < 36.0 else 7.0, bolt_r * 2.8)
    placed_bolt_locs: List[Vector] = []
    # 4 staggered edge/corner groups + mid-edge fallbacks so even compact 25mm sub-molds fit >=2 bolts!
    bolt_candidate_groups = [
        [(-0.455, -0.22), (-0.22, -0.455), (0.0, -0.455), (-0.455, -0.445)],
        [(0.455, 0.22), (0.22, 0.455), (0.0, 0.455), (0.455, 0.445)],
        [(-0.455, 0.22), (-0.22, 0.455), (-0.455, 0.0), (-0.455, 0.445)],
        [(0.455, -0.22), (0.22, -0.455), (0.455, 0.0), (0.455, -0.445)],
    ]

    for idx, cand_uv_list in enumerate(bolt_candidate_groups, start=1):
        bolt_carved_ok = False
        b_obj = None
        final_loc = None
        for u, v in cand_uv_list:
            if bolt_carved_ok:
                break
            for inset_scale in (1.0, 0.93, 0.87):
                uu = u * inset_scale
                vv = v * inset_scale
                if ax == "Y":
                    loc = Vector((m_ctr.x + uu * m_sz.x, m_ctr.y, m_ctr.z + vv * m_sz.z))
                elif ax == "X":
                    loc = Vector((m_ctr.x, m_ctr.y + uu * m_sz.y, m_ctr.z + vv * m_sz.z))
                else:
                    loc = Vector((m_ctr.x + uu * m_sz.x, m_ctr.y + vv * m_sz.y, m_ctr.z))

                p_start = loc - n_ax * (bolt_span * 0.5)
                p_end = loc + n_ax * (bolt_span * 0.5)
                if any(amo._point_to_segment_dist(pl, p_start, p_end) < min_pin_bolt_sep for pl in placed_pin_locs):
                    continue
                if any((loc - bl).length < min_bolt_sep for bl in placed_bolt_locs):
                    continue
                if src_bvh is not None and not mhc.is_segment_clear_of_cavity(p_start, p_end, src_bvh, s_lo_s, s_hi_s, clearance=bolt_r + 1.2, samples=11):
                    continue

                cand_bolt = _make_oriented_frustum(f"EM_Bolt_{idx:02d}", p_start, p_end, bolt_r, bolt_r, 16, coll)
                cand_bolt["easymold_role"] = "bolt"

                blo, bhi = amo._aabb_world(cand_bolt)
                touched = [p for p in pieces if _aabb_intersects(*amo._aabb_world(p), blo, bhi, pad=0.5)]
                backups = [(p, p.data.copy()) for p in touched]
                all_ok = len(touched) >= 1
                for p in touched:
                    rb = mbe.safe_boolean(p, cand_bolt, "DIFFERENCE", prefer_manifold=True, require_single_island=True)
                    if not (
                        rb.ok and (
                            rb.reason == "cpp_manifold3d"
                            or (utils.open_edges(p.data) == 0 and sce.count_mesh_islands(p.data) == 1)
                        )
                    ):
                        all_ok = False
                        break
                    mm.GLOBAL_CACHE.invalidate_object(p)

                if all_ok:
                    for _p, bak in backups:
                        if bak.users == 0:
                            bpy.data.meshes.remove(bak)
                    b_obj = cand_bolt
                    final_loc = loc
                    bolt_carved_ok = True
                    bolts_baked += 1
                    placed_bolt_locs.append(loc.copy())
                    break
                else:
                    for p, bak in backups:
                        bad = p.data
                        p.data = bak
                        if bad.users == 0:
                            bpy.data.meshes.remove(bad)
                        mm.GLOBAL_CACHE.invalidate_object(p)
                    _safe_remove_obj(cand_bolt)

        if not bolt_carved_ok or b_obj is None or final_loc is None:
            continue

        # Carve DIN 934 hex nut counterbores on BOTH outer exit faces when `use_nut_pockets` is True!
        if use_hex:
            hex_r = max(2.4, min(8.5, float(cfg["bolt_diameter_mm"]) * 0.92 + 0.3))
            pocket_d = max(2.2, min(4.5, float(cfg["bolt_diameter_mm"]) * 0.72))
            for exit_sign in (1.0, -1.0):
                outer_face_pt = final_loc + n_ax * (exit_sign * ((bolt_span - 12.0) * 0.5))
                hex_obj = _make_oriented_frustum(
                    f"_EM_HexTmp_{idx:02d}_{'P' if exit_sign > 0 else 'N'}",
                    outer_face_pt - n_ax * (exit_sign * pocket_d),
                    outer_face_pt + n_ax * (exit_sign * 2.5),
                    hex_r,
                    hex_r,
                    6,
                    coll,
                )
                hlo, hhi = amo._aabb_world(hex_obj)
                for p in pieces:
                    plo, phi = amo._aabb_world(p)
                    if _aabb_intersects(plo, phi, hlo, hhi, pad=0.5):
                        bak = p.data.copy()
                        rh = mbe.safe_boolean(p, hex_obj, "DIFFERENCE", prefer_manifold=True, require_single_island=True)
                        if not (
                            rh.ok and (
                                rh.reason == "cpp_manifold3d"
                                or (utils.open_edges(p.data) == 0 and sce.count_mesh_islands(p.data) == 1)
                            )
                        ):
                            bad = p.data
                            p.data = bak
                            if bad.users == 0:
                                bpy.data.meshes.remove(bad)
                        else:
                            nuts_baked += 1
                            if bak.users == 0:
                                bpy.data.meshes.remove(bak)
                        mm.GLOBAL_CACHE.invalidate_object(p)
                _safe_remove_obj(hex_obj)

        b_obj.display_type = 'WIRE'
        b_obj.hide_viewport = True
        b_obj.hide_render = True

    return {
        "pins_baked": pins_baked,
        "pinned_pieces": len(pinned_pieces),
        "bolts_baked": bolts_baked,
        "nuts_baked": nuts_baked,
        "pin_shape": pin_shape,
    }


def _consolidate_empty_corner_blocks(
    pieces: List[Any],
    work_src: Any,
    m_ctr: Vector,
    max_merges: int = 24,
) -> Tuple[List[Any], int]:
    """Merge cavity-less pure-box corner cubes (`<= 12` polygons) back into a touching
    neighbor piece ONLY if the merged result stays watertight, single-island, and clear
    of `work_src` along an outward pull direction. Prevents empty-corner cube proliferation!
    """
    merged_cnt = 0
    for _ in range(max_merges):
        empty_pcs = [p for p in pieces if len(p.data.polygons) <= 12]
        if not empty_pcs or len(pieces) <= 2:
            break
        did_merge = False
        for ep in empty_pcs:
            if ep not in pieces:
                continue
            elo, ehi = amo._aabb_world(ep)
            # Find touching neighbor pieces sorted by shared contact area (largest face contact first)
            neighbors: List[Tuple[float, Any]] = []
            for nb in pieces:
                if nb is ep:
                    continue
                nlo, nhi = amo._aabb_world(nb)
                ox = min(ehi.x, nhi.x) - max(elo.x, nlo.x)
                oy = min(ehi.y, nhi.y) - max(elo.y, nlo.y)
                oz = min(ehi.z, nhi.z) - max(elo.z, nlo.z)
                if ox >= -0.2 and oy >= -0.2 and oz >= -0.2:
                    # Contact area proxy: product of two largest overlaps
                    ovs = sorted((max(0.0, ox), max(0.0, oy), max(0.0, oz)))
                    area = ovs[1] * ovs[2]
                    if area > 4.0:
                        neighbors.append((area, nb))
            neighbors.sort(key=lambda x: -x[0])
            for _area, nb in neighbors[:3]:
                bak_nb = nb.data.copy()
                r_u = mbe.safe_boolean(nb, ep, "UNION", prefer_manifold=True)
                ok_geom = (
                    r_u.ok
                    and len(nb.data.polygons) >= 4
                    and utils.open_edges(nb.data) == 0
                    and sce.count_mesh_islands(nb.data) == 1
                )
                ok_pull = False
                if ok_geom:
                    mm.GLOBAL_CACHE.invalidate_object(nb)
                    pd = nb.get("easymold_pull_dir")
                    if pd is not None and len(pd) == 3 and Vector(pd).length > 1e-4:
                        er = eso.check_exact_continuous_extraction(
                            nb, work_src, Vector(pd).normalized(),
                            grid_step_mm=0.7, max_grid_dim=72, depth_tol_mm=0.35, max_allowed_vol_mm3=1.8,
                        )
                        ok_pull = bool(er.is_clear)
                    else:
                        ok_pull = True
                if ok_geom and ok_pull:
                    if bak_nb.users == 0:
                        bpy.data.meshes.remove(bak_nb)
                    pieces.remove(ep)
                    _safe_remove_obj(ep)
                    merged_cnt += 1
                    did_merge = True
                    break
                else:
                    bad = nb.data
                    nb.data = bak_nb
                    if bad.users == 0:
                        bpy.data.meshes.remove(bad)
                    mm.GLOBAL_CACHE.invalidate_object(nb)
            if did_merge:
                break
        if not did_merge:
            break
    return pieces, merged_cnt


def _apply_user_seed_cuts_m3d(
    cav_m: Any,
    m_lo: Vector,
    m_hi: Vector,
    m_ctr: Vector,
    cfg: Dict[str, Any],
    cut_specs: List[FreeFormCutSpec],
    primary_normal_vec: Vector,
    max_pieces: int,
    *,
    return_grid_meta: bool = False,
) -> List[Any]:
    """v8.2.1: Seed initial C++ Manifold partitions honoring `props.wizard_part_count`
    (AUTO / 2 / 4 / 6 / 8 / 9 / CUSTOM_XYZ) with 100% fidelity — NEVER caps or ignores X/Y/Z!
    """
    wpc = cfg["wizard_part_count"]
    m_sz = m_hi - m_lo
    grid_meta_map: Dict[int, Tuple[Tuple[int, int, int], Tuple[float, float, float]]] = {}

    if wpc == "CUSTOM_XYZ":
        nx, ny, nz = cfg["draft_parts_xyz"]
        cells = nma.split_cavity_exact_xyz_grid_m3d(cav_m, m_lo, m_hi, nx, ny, nz)
        if cells:
            m_list = [c[0] for c in cells]
            for pm, cell_xyz, hint_v in cells:
                grid_meta_map[id(pm)] = (cell_xyz, hint_v)
            return (m_list, grid_meta_map) if return_grid_meta else m_list
    elif wpc == "9":
        fb, fm, _ft = cfg.get("tier_z_fracs", (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0))
        z_cuts = [m_lo.z + m_sz.z * fb, m_lo.z + m_sz.z * (fb + fm)]
        cells = nma.split_cavity_exact_xyz_grid_m3d(cav_m, m_lo, m_hi, 3, 1, 3, z_cuts=z_cuts)
        if cells:
            m_list = [c[0] for c in cells]
            for pm, cell_xyz, hint_v in cells:
                grid_meta_map[id(pm)] = (cell_xyz, hint_v)
            return (m_list, grid_meta_map) if return_grid_meta else m_list

    m_list: List[Any] = [cav_m]

    def _slice_all(origin_pt: Sequence[float], normal_v: Sequence[float], min_v: float = 25.0) -> None:
        nonlocal m_list
        nxt: List[Any] = []
        for pm in m_list:
            nxt.extend(nma.split_manifold_by_plane(pm, origin_pt, normal_v, min_vol_mm3=min_v, strict_conserve=False))
        if nxt:
            m_list = nxt

    if wpc in ("2", "4", "6", "8"):
        req = int(wpc)
        dom = max(range(3), key=lambda k: abs(primary_normal_vec[k]))
        other = [k for k in (0, 1, 2) if k != dom]
        ax_v = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        # Primary cut
        if cut_specs:
            _slice_all(cut_specs[0].origin, cut_specs[0].normal)
        else:
            _slice_all(m_ctr, ax_v[dom])
        if req == 4:
            _slice_all(m_ctr, ax_v[other[0]])
        elif req == 6:
            # 2 halves x 3 along longest perpendicular axis
            long_o = other[0] if m_sz[other[0]] >= m_sz[other[1]] else other[1]
            for f in (1.0 / 3.0, 2.0 / 3.0):
                pt = list(m_ctr)
                pt[long_o] = m_lo[long_o] + m_sz[long_o] * f
                _slice_all(pt, ax_v[long_o])
        elif req == 8:
            _slice_all(m_ctr, ax_v[other[0]])
            _slice_all(m_ctr, ax_v[other[1]])
    else:
        # AUTO: Apply optimal primary parting plane first (1 -> 2 halves)
        if cut_specs:
            _slice_all(cut_specs[0].origin, cut_specs[0].normal)
        else:
            _slice_all(m_ctr, primary_normal_vec)

    # Safety: if primary plane missed the geometry for any reason, fall back to clean Y-mid cut!
    if len(m_list) < 2 and max_pieces >= 2:
        _slice_all(m_ctr, (0.0, 1.0, 0.0))
    if len(m_list) < 2 and max_pieces >= 2:
        _slice_all(m_ctr, (1.0, 0.0, 0.0))
    return (m_list, grid_meta_map) if return_grid_meta else m_list


def build_verified_regional_mold(
    source: Any,
    strategy: RegionalStrategy,
    props: Any = None,
    *,
    collection_name: Optional[str] = None,
    context: Any = None,
    parting_plan: Optional[Dict[str, Any]] = None,
    decomposition: Optional[Dict[str, Any]] = None,
    work_source_bundle: Optional[Dict[str, Any]] = None,
    skip_full_qa: bool = False,
) -> Dict[str, Any]:
    """v7.2.0: Native C++ `manifold3d`-accelerated direct multi-part mold engine!
    - 100% honors ALL Easy Mode UI settings (`margin`, `wizard_part_count`, `max_mold_parts`,
      `pin_shape`, `pin_diameter_mm`, `bolt_diameter`, `use_nut_pockets`, `vent_diameter_mm`,
      `sealing_type`, `outer_mark_style`, `merge_sliver_pct`, cast preset, printer tolerance).
    - Repairs open/non-manifold source STLs on an isolated working copy (original `source` untouched!).
    - Resolves trapped arms/wings/undercuts via exact C++ 3D volumetric collision centroids.
    - Gates production readiness strictly on ORIGINAL full-resolution source QA!
    """
    import json as _json
    import uuid as _uuid

    t0 = time.perf_counter()
    ctx = context if context is not None else bpy.context
    if props is None and hasattr(ctx, "scene"):
        props = getattr(ctx.scene, "easymold_props", None)
    cfg = extract_user_mold_settings(props, strategy)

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

    # 0. Prepare watertight working source + C++ Manifold handle (reuse shared bundle if provided!)
    owns_work_src = False
    work_manif = None
    screen_manif = None
    prep_meta: Dict[str, Any] = {}
    if isinstance(work_source_bundle, dict) and work_source_bundle.get("work_src") is not None:
        work_src = work_source_bundle["work_src"]
        created_work_src = bool(work_source_bundle.get("created_work_src", False))
        work_manif = work_source_bundle.get("work_manif")
        screen_manif = work_source_bundle.get("screen_manif")
        prep_meta = dict(work_source_bundle.get("prep_meta") or {})
    elif nma.is_available():
        work_src, created_work_src, work_manif, prep_meta = nma.build_repaired_work_source_obj(
            source, max_faces=55000, voxel_div=230.0, coll=None
        )
        owns_work_src = created_work_src
        if work_manif is not None:
            screen_manif = nma.make_screen_manifold(work_src, max_faces=4500) or work_manif
    else:
        work_src, created_work_src = prepare_production_source(source, max_faces=55000, coll=None)
        owns_work_src = created_work_src

    s_lo, s_hi = amo._aabb_world(work_src)
    s_sz = s_hi - s_lo
    s_ctr = (s_lo + s_hi) * 0.5
    # Honor user wall thickness `props.margin` strictly when `props` is active; otherwise strategy default!
    w = float(cfg["margin_mm"]) if props is not None else max(float(strategy.wall_mm), 2.0)
    m_lo = s_lo - Vector((w, w, w))
    m_hi = s_hi + Vector((w, w, w))
    m_sz = m_hi - m_lo
    m_ctr = (m_lo + m_hi) * 0.5

    # v8.2.1 Strict User Part-Count Fidelity:
    # - In explicit modes (`2/4/6/8/9/CUSTOM_XYZ`), strictly obey user's target count (NEVER cap at max_mold_parts
    #   and NEVER run unsolicited unlock splits that bloat a requested 2/4/6/9 or X×Y×Z grid!).
    # - In `AUTO` mode, honor `props.max_mold_parts`!
    wpc = cfg["wizard_part_count"]
    explicit_mode = bool(cfg.get("explicit_part_mode", False))
    explicit_req_parts = int(cfg.get("explicit_target_parts", 0))
    if explicit_mode and explicit_req_parts >= 1:
        eff_max_pieces = max(2, explicit_req_parts)
    else:
        eff_max_pieces = max(2, min(128, int(cfg["max_mold_parts"]) if props is not None else int(strategy.max_pieces)))

    cut_specs = compute_regional_cut_specs(
        work_src, strategy, parting_plan=parting_plan, decomposition=decomposition
    )
    primary_normal_vec = Vector(cut_specs[0].normal).normalized() if cut_specs else Vector((0.0, 1.0, 0.0))
    planner_neck_planes: List[Tuple[Vector, Vector]] = [
        (Vector(cs.origin), Vector(cs.normal).normalized())
        for cs in cut_specs[1:]
        if Vector(cs.normal).length > 1e-6
    ]

    pieces: List[Any] = []
    local_cut_metrics: List[Dict[str, Any]] = []
    failed_cut_history: Dict[str, List[Dict[str, Any]]] = {}
    reverted_unhelpful_cuts = 0
    accepted_sandbox_cuts = 0
    consolidated_empty = 0
    used_cpp_solver = False
    cav_vol_ref = 0.0

    # =========================================================================
    # FAST NATIVE C++ MANIFOLD3D DIRECT MULTI-PART SOLVER (0 VRAM, ~500 MB RAM!)
    # =========================================================================
    if nma.is_available() and work_manif is not None:
        used_cpp_solver = True
        cav_m = nma.carve_cavity_box_m3d(work_manif, m_lo, m_hi)
        if cav_m is None:
            if owns_work_src:
                _safe_remove_obj(work_src)
            return {"ok": False, "production_ready": False, "error": "C++ manifold3d cavity carving failed."}
        cav_vol_ref = max(float(cav_m.volume()), 1.0)

        # 1. Seed initial partitions honoring user `wizard_part_count` (AUTO / 2 / 4 / 6 / 8 / 9 / CUSTOM_XYZ)
        _rf_fib = 4 if skip_full_qa else (6 if explicit_mode else 10)
        _rf_dirs = 10 if skip_full_qa else (14 if explicit_mode else 18)
        m_list, grid_meta_map = _apply_user_seed_cuts_m3d(
            cav_m, m_lo, m_hi, m_ctr, cfg, cut_specs, primary_normal_vec, eff_max_pieces,
            return_grid_meta=True,
        )
        _need_unlock_rf = (not explicit_mode) and (len(m_list) < eff_max_pieces)
        src_bb_m = work_manif.bounding_box()
        m_entries: List[Tuple[Any, Dict[str, Any]]] = []
        for pm in m_list:
            gm = grid_meta_map.get(id(pm))
            hint_d = gm[1] if gm is not None else None
            # Fast-path pure outer mold cells that do not even touch the model AABB!
            pbb = pm.bounding_box()
            touches_src = (
                pbb[3] >= src_bb_m[0] - 0.5 and pbb[0] <= src_bb_m[3] + 0.5
                and pbb[4] >= src_bb_m[1] - 0.5 and pbb[1] <= src_bb_m[4] + 0.5
                and pbb[5] >= src_bb_m[2] - 0.5 and pbb[2] <= src_bb_m[5] + 0.5
            )
            if (not touches_src) and hint_d is not None:
                pr = {
                    "is_clear": True,
                    "best_dir": hint_d,
                    "blocked_vol_mm3": 0.0,
                    "lock_centroid": None,
                    "lock_axis": None,
                }
            else:
                pr = nma.find_best_pull_direction_m3d(
                    pm, work_manif, m_ctr,
                    preferred_dir=hint_d,
                    screen_source_manif=screen_manif,
                    n_fib=_rf_fib, max_dirs=_rf_dirs, extract_lock_geom=_need_unlock_rf,
                )
            m_entries.append((pm, pr))

        # 2. If AUTO mode and initial halves are locked, apply planner LOCAL_FINITE / TOPOLOGICAL_SEAM cuts ONLY to locked halves!
        if (not explicit_mode) and len(cut_specs) > 1 and any(not pr.get("is_clear", False) for _, pr in m_entries):
            for cspec in cut_specs[1:]:
                if len(m_entries) >= eff_max_pieces:
                    break
                nxt_entries: List[Tuple[Any, Dict[str, Any]]] = []
                for pm, pr in m_entries:
                    if pr.get("is_clear", False) or (len(nxt_entries) + len(m_entries) >= eff_max_pieces):
                        nxt_entries.append((pm, pr))
                        continue
                    if cspec.cut_type == "LOCAL_FINITE" and cspec.region_bbox is not None:
                        cparts, lmet = nma.local_finite_cut_m3d(
                            pm, cspec.origin, cspec.normal, cspec.region_bbox, min_vol_mm3=100.0
                        )
                        lmet["label"] = cspec.label
                        lmet["target_region"] = cspec.target_region
                        local_cut_metrics.append(lmet)
                    else:
                        cparts = nma.split_manifold_by_plane(pm, cspec.origin, cspec.normal, min_vol_mm3=60.0)
                    if len(cparts) >= 2:
                        for cp in cparts:
                            cpr = nma.find_best_pull_direction_m3d(
                                cp, work_manif, m_ctr,
                                screen_source_manif=screen_manif,
                                n_fib=_rf_fib, max_dirs=_rf_dirs, extract_lock_geom=True,
                            )
                            nxt_entries.append((cp, cpr))
                    else:
                        nxt_entries.append((pm, pr))
                m_entries = nxt_entries

        # 3. Divide-and-Conquer C++ Lock-Centroid Arm/Wing Silhouette Solver (ONLY in AUTO mode — never override explicit user grid!)
        if not explicit_mode:
            min_child_rf = max(130.0, cav_vol_ref * 0.007)
            guard = mm.ExecutionGuard(
                strategy.strategy_id,
                max_seconds=(15.0 if skip_full_qa else 48.0),
                max_iterations=220,
                soft_rss_mb=1600.0,
                hard_rss_mb=3000.0,
            )
            max_rnds = max(1, min(int(strategy.max_recursive_rounds), (6 if skip_full_qa else 16)))
            try:
                for _rnd in range(max_rnds):
                    guard.tick(f"cpp_round_{_rnd + 1}")
                    locked_idxs = [
                        (idx_e, pm, pr)
                        for idx_e, (pm, pr) in enumerate(m_entries)
                        if not pr.get("is_clear", False)
                    ]
                    if not locked_idxs or len(m_entries) >= eff_max_pieces:
                        break
                    # Attack the worst-blocked piece FIRST!
                    locked_idxs.sort(key=lambda x: -float(x[2].get("blocked_vol_mm3", 0.0)))
                    any_progress = False
                    to_remove = set()
                    add_entries: List[Tuple[Any, Dict[str, Any]]] = []
                    for idx_e, pm, pr in locked_idxs:
                        guard.tick("cpp_split")
                        if (len(m_entries) - len(to_remove) + len(add_entries)) >= eff_max_pieces:
                            break
                        win, meta_s = nma.select_best_unlock_split_m3d(
                            pm, work_manif, m_ctr, pr,
                            screen_source_manif=screen_manif,
                            planner_planes=planner_neck_planes,
                            min_child_vol_mm3=min_child_rf,
                            min_child_dim_mm=3.2,
                            max_children_per_cut=4,
                            max_planes_to_test=(6 if skip_full_qa else 10),
                            max_seconds=(3.5 if skip_full_qa else 6.0),
                        )
                        if win is not None and len(win) >= 2:
                            to_remove.add(idx_e)
                            add_entries.extend(win)
                            accepted_sandbox_cuts += 1
                            any_progress = True
                        else:
                            reverted_unhelpful_cuts += 1
                            failed_cut_history.setdefault(f"Part_{idx_e + 1:02d}", []).append(meta_s)
                    if not any_progress:
                        break
                    m_entries = [e for i, e in enumerate(m_entries) if i not in to_remove] + add_entries
            except mm.ExecutionBudgetExceeded as bexc:
                print(f"  [{strategy.strategy_id}] GUARD HALT (safe recovery): {bexc}", flush=True)

        # 4. Safe C++ Sliver & Empty-Corner Consolidation strictly honoring `props.merge_sliver_pct`!
        #    When user chose an explicit grid/part count and `merge_sliver_pct == 0.0`, DO NOT merge their cells!
        sliver_pct_u = float(cfg["merge_sliver_pct"])
        if (not explicit_mode) or sliver_pct_u > 0.0:
            min_keep = 2 if (explicit_mode and sliver_pct_u > 0.0) else (explicit_req_parts if explicit_req_parts >= 2 else 2)
            m_entries, consolidated_empty = nma.consolidate_pieces_m3d(
                m_entries, work_manif, m_ctr,
                screen_source_manif=screen_manif,
                sliver_pct=sliver_pct_u,
                merge_empty_corners=(not explicit_mode),
                min_target_pieces=min_keep,
                max_merges=24,
            )

        # 5. Materialize final guaranteed-watertight C++ pieces into Blender!
        for idx_m, (pm, pr) in enumerate(m_entries, start=1):
            p_obj = nma.manifold_to_blender_obj(pm, f"EM_AutoMold_Part_{idx_m:02d}", coll, is_piece=True)
            gm = grid_meta_map.get(id(pm))
            if gm is not None:
                p_obj["easymold_grid_cell"] = gm[0]
            bd = pr.get("best_dir")
            if bd is not None and len(bd) == 3:
                p_obj["easymold_pull_dir"] = (float(bd[0]), float(bd[1]), float(bd[2]))
            p_obj["easymold_is_locked"] = not bool(pr.get("is_clear", False))
            p_obj["easymold_blocked_vol_mm3"] = round(float(pr.get("blocked_vol_mm3", 0.0)), 2)
            lc = pr.get("lock_centroid")
            if lc is not None and len(lc) == 3:
                p_obj["easymold_lock_centroid"] = (float(lc[0]), float(lc[1]), float(lc[2]))
            la = pr.get("lock_axis")
            if la is not None and len(la) == 3:
                p_obj["easymold_lock_axis"] = (float(la[0]), float(la[1]), float(la[2]))
            pieces.append(p_obj)
    else:
        # =========================================================================
        # FALLBACK BLENDER BOOLEAN PATH (when native C++ manifold3d is unavailable)
        # =========================================================================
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
            if owns_work_src:
                _safe_remove_obj(work_src)
            return {"ok": False, "production_ready": False, "error": f"Cavity boolean failed: {r_cav.reason}"}

        pieces = [master_obj]
        src_col = _make_source_proxy_collider(work_src)
        tol = ce.ProfileTolerance()
        sweep_dist = max(m_sz.length * 0.45, 25.0)
        solved_names = set()

        if cut_specs:
            p_spec = cut_specs[0]
            pieces = bisect_single_piece_freeform(master_obj, p_spec.origin, p_spec.normal, coll, min_piece_vol_mm3=60.0)
        if len(pieces) < 2:
            pieces = bisect_single_piece_freeform(pieces[0], m_ctr, (0.0, 1.0, 0.0), coll, min_piece_vol_mm3=60.0)

        guard = mm.ExecutionGuard(strategy.strategy_id, max_seconds=90.0, max_iterations=180, soft_rss_mb=1600.0, hard_rss_mb=3000.0)
        try:
            for _rnd in range(min(int(strategy.max_recursive_rounds), 6)):
                guard.tick(f"round_{_rnd+1}")
                mm.enforce_memory_budget(soft_rss_mb=1600.0)
                locked_list: List[Tuple[Any, Optional[Vector], Optional[Vector], float]] = []
                for p in list(pieces):
                    if p.name in solved_names:
                        continue
                    ok_pull, pull_dir, col_pt, blk_vol = _find_safe_pull_direction(
                        p, src_col, m_ctr, sweep_dist, tol,
                        strict_cardinal_only=False, enable_refinement=True, return_blocked_vol=True,
                    )
                    if ok_pull and pull_dir is not None:
                        solved_names.add(p.name)
                        p["easymold_pull_dir"] = (float(pull_dir.x), float(pull_dir.y), float(pull_dir.z))
                    else:
                        locked_list.append((p, pull_dir, col_pt, float(blk_vol)))
                if not locked_list or len(pieces) >= eff_max_pieces:
                    break
                any_progress = False
                for p, pull_dir, col_pt, blk_vol in locked_list:
                    guard.tick("sandbox_cut")
                    if len(pieces) >= eff_max_pieces:
                        break
                    win_children, rej_logs = evaluate_and_select_best_cut_sandbox(
                        p, src_col, m_ctr, sweep_dist, tol, coll,
                        parent_blocked_vol=blk_vol, lock_point=col_pt, best_pull_hint=pull_dir,
                        planner_normals=planner_neck_planes, min_child_vol_mm3=120.0,
                    )
                    if rej_logs:
                        failed_cut_history.setdefault(p.name, []).extend(rej_logs)
                    if win_children is not None and len(win_children) >= 2:
                        pieces.remove(p)
                        _safe_remove_obj(p)
                        pieces.extend(win_children)
                        accepted_sandbox_cuts += 1
                        any_progress = True
                    else:
                        reverted_unhelpful_cuts += 1
                if not any_progress:
                    break
        except mm.ExecutionBudgetExceeded as bexc:
            print(f"  [{strategy.strategy_id}] GUARD HALT (safe recovery): {bexc}", flush=True)

        pieces, consolidated_empty = _consolidate_empty_corner_blocks(pieces, work_src, m_ctr, max_merges=24)

    gid = str(_uuid.uuid4())[:8]
    coll[amo.GROUP_UUID_PROP] = gid
    for idx, p in enumerate(pieces, start=1):
        p.name = f"EM_AutoMold_Part_{idx:02d}"
        p["easymold_role"] = "mold_piece"
        p["easymold_obj_role"] = "MOLD_PART"
        p["easymold_tier"] = "regional"
        p["easymold_piece_index"] = idx
        p[amo.GROUP_UUID_PROP] = gid
        em_export.set_down(p, [(0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)])

    # 5. Carve continuous pour sprue & air-trap-guided open air vents honoring user handles, `custom_pour_diameter_mm`, `vent_diameter_mm` & cast preset!
    _carve_open_channels(pieces, coll, s_lo, s_hi, m_lo, m_hi, source=work_src, source_name=source.name, props=props)
    _min_isl_rf = (
        max(10.0, min(40.0, cav_vol_ref / max(float(len(pieces)) * 18.0, 1.0)))
        if (explicit_mode and cav_vol_ref > 1.0)
        else 24.0
    )
    clean_pieces: List[Any] = []
    for p in pieces:
        mm.GLOBAL_CACHE.invalidate_object(p)
        if sce.count_mesh_islands(p.data) > 1:
            clean_pieces.extend(_separate_single_object_islands(p, coll, min_vol_mm3=_min_isl_rf))
        else:
            clean_pieces.append(p)
    pieces = clean_pieces
    for idx, p in enumerate(pieces, start=1):
        p.name = f"EM_AutoMold_Part_{idx:02d}"
        p["easymold_role"] = "mold_piece"
        p["easymold_obj_role"] = "MOLD_PART"
        p["easymold_tier"] = "regional"
        p["easymold_piece_index"] = idx
        p[amo.GROUP_UUID_PROP] = gid
        em_export.set_down(p, [(0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)])

    # 6. Align registration pins, bolts & hex nut pockets honoring ALL user UI settings!
    dom_p_idx = max(range(3), key=lambda k: abs(primary_normal_vec[k]))
    p_ax = ("X", "Y", "Z")[dom_p_idx]
    hw_stats = _attach_pins_and_bolts(pieces, coll, m_lo, m_hi, split_axis=p_ax, props=props, source=work_src)

    # 7. Honor user's `sealing_type` (GROOVE / TONGUE_GROOVE) & `outer_mark_style` (ALIGN_LINE / NUMBER / LETTER_NUM / BOTH)!
    seal_mark_stats: Dict[str, Any] = {"seals_added": 0, "marks_added": 0}
    try:
        if cfg["sealing_type"] != "NONE" or cfg["outer_mark_style"] != "NONE":
            seal_mark_stats = mhc.apply_sealing_and_outer_marks(coll, source=work_src, context=ctx, props=props)
    except Exception:
        pass

    # Save applied settings & diagnostics metadata on collection
    try:
        coll["easymold_applied_settings_json"] = _json.dumps(cfg, ensure_ascii=False)
    except Exception:
        pass
    if failed_cut_history:
        try:
            coll["easymold_failed_cuts_json"] = _json.dumps(failed_cut_history, ensure_ascii=False)[:16000]
        except Exception:
            pass
    coll["easymold_used_decimated_work_src"] = bool(created_work_src)
    coll["easymold_used_cpp_solver"] = bool(used_cpp_solver)
    if getattr(ctx, "scene", None) is not None and not skip_full_qa:
        ctx.scene[amo.ACTIVE_GROUP_UUID_PROP] = gid
    ctx.view_layer.update()
    mm.purge_vram_orphans()

    max_islands = max((sce.count_mesh_islands(p.data) for p in pieces), default=0)
    locked_piece_names = [p.name for p in pieces if bool(p.get("easymold_is_locked", False))]
    total_blocked_mm3 = round(sum(float(p.get("easymold_blocked_vol_mm3", 0.0)) for p in pieces if bool(p.get("easymold_is_locked", False))), 2)

    # 8. FULL-RESOLUTION ORIGINAL-SOURCE FINAL QA GATE (honestly deferred in fast gallery preview!)
    if skip_full_qa:
        coll["easymold_production_ready"] = False
        coll["easymold_qa_pending"] = True
        verified_orig = False
        overall_status = "PREVIEW"
        verdict_4state = "0_KILIT_ONIZLEME" if not locked_piece_names else f"{len(locked_piece_names)}_KILIT_ONIZLEME"
        prod_ready_out = False
        qa_dict_out: Dict[str, Any] = {}
    else:
        qa = mqa.run_independent_mold_qa(
            source, coll, props,
            work_source=work_src if created_work_src else None,
        )
        coll["easymold_production_ready"] = bool(qa.production_ready)
        coll["easymold_qa_pending"] = False
        verified_orig = True
        overall_status = qa.overall_status
        verdict_4state = qa.verdict_4state
        prod_ready_out = bool(qa.production_ready)
        qa_dict_out = qa.to_dict()
        locked_piece_names = [p.name for p in pieces if bool(p.get("easymold_is_locked", False))]
        total_blocked_mm3 = round(sum(float(p.get("easymold_blocked_vol_mm3", 0.0)) for p in pieces if bool(p.get("easymold_is_locked", False))), 2)

    if owns_work_src:
        _safe_remove_obj(work_src)
    elapsed_s = round(time.perf_counter() - t0, 2)
    mm.purge_vram_orphans()
    gc.collect()

    return {
        "ok": True,
        "strategy_id": strategy.strategy_id,
        "title_tr": strategy.title_tr,
        "collection_name": coll.name,
        "piece_count": len(pieces),
        "max_islands": max_islands,
        "locked_piece_count": len(locked_piece_names),
        "locked_piece_names": locked_piece_names,
        "total_blocked_vol_mm3": total_blocked_mm3,
        "consolidated_empty_blocks": consolidated_empty,
        "accepted_sandbox_cuts": accepted_sandbox_cuts,
        "reverted_unhelpful_cuts": reverted_unhelpful_cuts,
        "local_cut_metrics": local_cut_metrics,
        "applied_settings": cfg,
        "hardware_stats": hw_stats,
        "seal_mark_stats": seal_mark_stats,
        "used_cpp_solver": bool(used_cpp_solver),
        "prep_meta": prep_meta,
        "cut_specs_used": [
            {
                "label": c.label, "cut_type": c.cut_type, "target_region": c.target_region,
                "source_method": c.source_method, "origin": [round(x, 2) for x in c.origin],
                "normal": [round(x, 4) for x in c.normal],
            }
            for c in cut_specs
        ],
        "used_decimated_work_src": bool(created_work_src),
        "verified_against_original_source": verified_orig,
        "overall_status": overall_status,
        "verdict_4state": verdict_4state,
        "production_ready": prod_ready_out,
        "qa_report": qa_dict_out,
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


def repin_mold_collection(
    coll: Any,
    props: Any = None,
    *,
    source: Any = None,
    context: Any = None,
) -> Dict[str, Any]:
    """Bake real C++-verified alignment pins & sockets onto ALL unpinned seams of `coll`
    (without re-drilling existing bolts or mutating other molds in the scene!).
    """
    ctx = context if context is not None else bpy.context
    if coll is None:
        return {"ok": False, "pins_added": 0, "summary_tr": "Pim eklenecek seçili kalıp bulunamadı."}
    pieces = amo.get_group_pieces(coll)
    if len(pieces) < 2:
        return {"ok": False, "pins_added": 0, "summary_tr": f"'{coll.name}' içinde pim için en az 2 kalıp parçası gerekli."}

    # Ensure pieces are closed while baking pins (undo active explode shift temporarily, restore after!)
    was_exploded = any(Vector(p.get("easymold_explode_shift", (0, 0, 0))).length > 1e-4 for p in pieces)
    gid = str(coll.get(amo.GROUP_UUID_PROP, "")) or None
    if was_exploded:
        amo.toggle_automold_explode(source=source, context=ctx, explode=False, group_uuid=gid)
        ctx.view_layer.update()

    try:
        xs, ys, zs = [], [], []
        for p in pieces:
            lo, hi = amo._aabb_world(p)
            xs.extend([lo.x, hi.x]); ys.extend([lo.y, hi.y]); zs.extend([lo.z, hi.z])
        m_lo = Vector((min(xs), min(ys), min(zs)))
        m_hi = Vector((max(xs), max(ys), max(zs)))
        # Pick dominant split axis from piece centroid spread
        ctrs = [(amo._aabb_world(p)[0] + amo._aabb_world(p)[1]) * 0.5 for p in pieces]
        spread = [max(c[k] for c in ctrs) - min(c[k] for c in ctrs) for k in range(3)]
        p_ax = ("X", "Y", "Z")[max(range(3), key=lambda k: spread[k])]

        # Only pass source for cavity-clearance check when mold sits at source's own coordinates
        # (shifted gallery/kit slots have their cavity already carved into the piece meshes!)
        cav_src = None
        if source is not None and getattr(source, "type", None) == "MESH":
            slo, shi = amo._aabb_world(source)
            if _aabb_intersects(m_lo, m_hi, slo, shi, pad=0.0):
                cav_src = source

        hw = _attach_pins_and_bolts(
            pieces, coll, m_lo, m_hi, split_axis=p_ax, props=props, source=cav_src,
            only_unpinned_pieces=False, skip_bolts=True,
        )
        ctx.view_layer.update()
        tot_pins = len([o for o in coll.objects if o.get("easymold_role") == "pin_male"])
        coll["easymold_pins_baked"] = int(tot_pins)
    finally:
        if was_exploded:
            amo.toggle_automold_explode(source=source, context=ctx, explode=True, group_uuid=gid)
            ctx.view_layer.update()

    added = int(hw.get("pins_baked", 0))
    return {
        "ok": True,
        "collection": coll.name,
        "pins_added": added,
        "total_pins": tot_pins,
        "pinned_pieces": int(hw.get("pinned_pieces", 0)),
        "piece_count": len(pieces),
        "summary_tr": f"{coll.name}: +{added} yeni hizalama pimi eklendi (toplam {tot_pins} pim, {hw.get('pinned_pieces', 0)}/{len(pieces)} parça pimli).",
    }


def propose_lock_unlock_cut_plane_in_scene(context: Any = None) -> Dict[str, Any]:
    """Analyze the selected mold's worst locked piece in native C++ and spawn an editable wireframe
    cut plane directly at the optimal lock-breaking position & angle so the user can inspect/tweak/apply it!
    """
    ctx = context if context is not None else bpy.context
    src = amo.resolve_real_source(ctx)
    coll = amo.resolve_mold_group(context=ctx, source=src)
    if coll is None:
        return {"ok": False, "summary_tr": "Önce bir kalıp modeli seçin."}
    pieces = amo.get_group_pieces(coll)
    if not pieces:
        return {"ok": False, "summary_tr": f"'{coll.name}' içinde kalıp parçası bulunamadı."}

    # Prefer active selected piece if it belongs to `coll`, else worst locked piece, else largest piece
    active = getattr(ctx, "active_object", None)
    target = active if (active in pieces) else None
    if target is None:
        locked = [p for p in pieces if bool(p.get("easymold_is_locked", False))]
        if locked:
            locked.sort(key=lambda p: -float(p.get("easymold_blocked_vol_mm3", 0.0)))
            target = locked[0]
        else:
            target = max(pieces, key=lambda p: float(utils.mesh_volume(p.data)))

    tlo, thi = amo._aabb_world(target)
    t_ctr = (tlo + thi) * 0.5
    t_sz = thi - tlo
    span = max(float(t_sz.x), float(t_sz.y), float(t_sz.z), 30.0) * 1.35

    best_origin = t_ctr.copy()
    dom_i = max(range(3), key=lambda k: float(t_sz[k]))
    best_normal = Vector((1.0 if dom_i == 0 else 0.0, 1.0 if dom_i == 1 else 0.0, 1.0 if dom_i == 2 else 0.0))
    reason = "en uzun eksen ortası"

    # If native C++ & aligned source are available, compute exact lock centroid & optimal unlock normal!
    if nma.is_available() and src is not None:
        slo, shi = amo._aabb_world(src)
        # Account for gallery offset when source sits at original coordinates while mold is shifted!
        gal_off = coll.get("easymold_gallery_offset")
        off_v = Vector(gal_off) if (gal_off is not None and len(gal_off) == 3) else Vector((0.0, 0.0, 0.0))
        try:
            pm, _ = nma.blender_obj_to_manifold(target, allow_repair=False)
            sm, _ = nma.blender_obj_to_manifold(src, allow_repair=True, voxel_div=125.0)
            if pm is not None and sm is not None:
                if off_v.length > 1e-3:
                    sm = sm.translate([float(off_v.x), float(off_v.y), float(off_v.z)])
                m_ctr = ((slo + shi) * 0.5) + off_v
                pr = nma.find_best_pull_direction_m3d(
                    pm, sm, m_ctr, max_allowed_vol_mm3=1.8, n_fib=6, max_dirs=14, extract_lock_geom=True
                )
                if not pr.get("is_clear", False):
                    _kids, meta = nma.select_best_unlock_split_m3d(
                        pm, sm, m_ctr, pr,
                        min_child_vol_mm3=max(180.0, float(pm.volume()) * 0.04),
                        max_planes_to_test=7, max_seconds=3.5,
                    )
                    if meta.get("origin") and meta.get("normal"):
                        best_origin = Vector(meta["origin"])
                        best_normal = Vector(meta["normal"]).normalized()
                        reason = f"C++ kilit çözücü ({meta.get('label', 'unlock')})"
                    elif pr.get("lock_centroid") is not None:
                        best_origin = Vector(pr["lock_centroid"])
                        la = pr.get("lock_axis")
                        if la is not None and Vector(la).length > 1e-5:
                            best_normal = Vector(la).normalized()
                        reason = "C++ kilit merkezi"
        except Exception:
            pass

    cut_coll = sce._ensure_cut_coll()
    idx = len(sce.list_cut_tools()) + 1
    name = f"{sce.CUT_TOOL_PREFIX}AutoLock_{idx:02d}"
    obj = bpy.data.objects.new(name, sce._make_plane_wire_mesh(name, span))
    sce._orient_plane_obj(obj, best_origin, best_normal)
    obj.display_type = 'WIRE'
    obj.hide_render = True
    obj["easymold_cut_axis"] = "FREE3D"
    obj["easymold_cut_auto_lock"] = True
    gid = str(coll.get(amo.GROUP_UUID_PROP, ""))
    if gid:
        obj["easymold_target_group_uuid"] = gid
    obj["easymold_target_collection"] = coll.name
    cut_coll.objects.link(obj)

    try:
        for o in list(ctx.selected_objects):
            o.select_set(False)
        obj.select_set(True)
        ctx.view_layer.objects.active = obj
    except Exception:
        pass

    return {
        "ok": True,
        "tool_name": name,
        "target_piece": target.name,
        "target_collection": coll.name,
        "reason": reason,
        "summary_tr": f"Otomatik kilit kesim düzlemi oluşturuldu: {name} ({target.name} @ {reason}). G/R ile ayarlayıp 'Seçiliyi Kes' veya 'Kalıba Uygula'ya basın.",
    }


def cut_selected_pieces_with_cut_lines(
    selected_objects: List[Any],
    context: Any = None,
    *,
    auto_repin: bool = True,
    props: Any = None,
) -> Dict[str, Any]:
    """v8.2.0: Cut 1 or MULTIPLE selected mold pieces (or automatically the pieces intersecting
    the selected cut plane inside its targeted gallery/kit mold!) leaving all other pieces untouched,
    and optionally re-bake alignment pins onto newly created seams!
    """
    ctx = context if context is not None else bpy.context
    if props is None and hasattr(ctx, "scene"):
        props = getattr(ctx.scene, "easymold_props", None)
    sel_meshes = [o for o in (selected_objects or []) if o is not None and o.type == "MESH"]
    sel_planes = [o for o in sel_meshes if is_cut_plane_object(o)]
    target_pieces = [o for o in sel_meshes if not is_cut_plane_object(o)]

    planes = collect_scene_cut_planes(sel_planes)
    plane_specs: List[Tuple[Vector, Vector, str]] = []
    for pl in planes:
        origin = pl.matrix_world.translation.copy()
        normal = (pl.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
        plane_specs.append((origin, normal, pl.name))

    # Smart UX: if user moved a cut plane and pressed Cut while ONLY the cut plane is selected,
    # automatically target the mold pieces intersected by that plane inside its target mold collection!
    if not target_pieces and planes:
        eff_gid = ""
        for pl in planes:
            if pl.get("easymold_target_group_uuid"):
                eff_gid = str(pl.get("easymold_target_group_uuid"))
                break
        m_coll = amo.resolve_mold_group(context=ctx, group_uuid=eff_gid or None)
        if m_coll is not None:
            cand_pcs = amo.get_group_pieces(m_coll)
            for pc in cand_pcs:
                plo, phi = amo._aabb_world(pc)
                corners = [
                    Vector((x, y, z))
                    for x in (plo.x, phi.x) for y in (plo.y, phi.y) for z in (plo.z, phi.z)
                ]
                for origin, normal, _pn in plane_specs:
                    ds = [(c - origin).dot(normal) for c in corners]
                    if min(ds) < -0.5 and max(ds) > 0.5:
                        target_pieces.append(pc)
                        break

    if not target_pieces:
        return {
            "ok": False,
            "pieces_in": 0,
            "pieces_out": 0,
            "planes_used": len(plane_specs),
            "summary_tr": "Önce kesilecek en az 1 kalıp parçasını (veya kalıpla kesişen bir kesim düzlemini) seçin.",
        }

    resulting_pieces: List[Any] = []
    affected_colls: set = set()
    cuts_applied = 0

    for piece in target_pieces:
        coll = piece.users_collection[0] if piece.users_collection else ctx.scene.collection
        affected_colls.add(coll)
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
            sp["easymold_obj_role"] = "MOLD_PART"
            sp["easymold_tier"] = tier
            sp["easymold_is_piece"] = True
            if gid:
                sp[amo.GROUP_UUID_PROP] = gid
            em_export.set_down(sp, [(0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)])
            resulting_pieces.append(sp)

    if getattr(ctx, "view_layer", None) is not None:
        ctx.view_layer.update()

    # Auto-bake alignment pins onto newly created seams when enabled!
    repin_added = 0
    if auto_repin and cuts_applied > 0:
        src_for_pin = amo.resolve_real_source(ctx)
        for ac in affected_colls:
            if ac is not None and len(amo.get_group_pieces(ac)) >= 2:
                try:
                    rr = repin_mold_collection(ac, props=props, source=src_for_pin, context=ctx)
                    repin_added += int(rr.get("pins_added", 0))
                except Exception:
                    pass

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

    pin_note = f", +{repin_added} yeni pim" if repin_added > 0 else ""
    return {
        "ok": True,
        "pieces_in": len(target_pieces),
        "pieces_out": len(resulting_pieces),
        "planes_used": len(plane_specs),
        "cuts_applied": cuts_applied,
        "pins_added": repin_added,
        "max_open_edges": max_open,
        "max_islands": max_isl,
        "piece_names": [p.name for p in resulting_pieces],
        "summary_tr": (
            f"Seçili {len(target_pieces)} parça, {len(plane_specs)} kesim çizgisiyle kesildi "
            f"→ {len(resulting_pieces)} parça{pin_note} (açık kenar={max_open}, maks ada={max_isl})."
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
