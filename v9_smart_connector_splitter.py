# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""EasyMold v9.0.2 — CatPin / BambuStudio / EasySlicePrint-Inspired Product & Mold Connector Splitter
(`v9_smart_connector_splitter.py`).

Clean-room native C++ `manifold3d` implementation directly informed by `kv1–kv4.mp4`:
  1. Non-destructive editable cut records (`EM_V9_SplitPlan`): `PLANE`, `ANGLED_45`, `CURVED_ARC`
     supporting Move (`G`), Rotate (`R`), Scale (`S`), Enable/Disable, Kerf gap, and Rebuild.
  2. Real seam-interface connectors derived strictly from the ACTUAL cut cross-section (`Manifold.slice()`),
     probing wall safety & depth so connectors NEVER poke through thin limbs/wings:
       - `FLOATING_DOWEL`      : Female sockets in BOTH halves + standalone printable dowel peg (`kv2`/`kv4`)
       - `TAPERED_CONTOUR_PLUG`: Inset & drafted actual cut cross-section organic tenon + socket (`kv1`/`kv3`)
       - `DUAL_ANTI_ROTATION`  : Parallel twin pins spaced along seam major axis (`kv2` waist)
       - `INTEGRATED_CONE`     : Tapered conical pin + socket (`kv1` sleeve/ankle)
       - `HEXAGON`             : 6-sided anti-rotation hexagonal peg + socket (BambuStudio)
       - `DOVETAIL`            : Sliding trapezoidal dovetail tenon + mortise (BambuStudio / OrcaSlicer)
  3. 1-Click `split_product_and_build_unified_molds()`: splits an immutable copy of the product with
     selected connectors AND generates an individual zero-lock non-planar mold for every split part
     (plus a dowel mold if `FLOATING_DOWEL`) inside ONE non-overlapping Blender scene!
"""
from __future__ import annotations

import gc
import math
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

from . import (
    auto_mold_orchestrator as amo,
    character_kit_mold_engine as ckme,
    export as em_export,
    memory_manager as mm,
    mold_qa_validator as mqa,
    native_mesh_accelerator as nma,
    nonplanar_mold_engine as nme,
    regional_freeform_mold_engine as rfme,
    utils,
)

SPLIT_PLAN_COLL = "EM_V9_SplitPlan"


def _ensure_split_plan_coll(scene: Any) -> Any:
    coll = bpy.data.collections.get(SPLIT_PLAN_COLL)
    if coll is None:
        coll = bpy.data.collections.new(SPLIT_PLAN_COLL)
        scene.collection.children.link(coll)
    elif coll.name not in scene.collection.children:
        try:
            scene.collection.children.link(coll)
        except Exception:
            pass
    coll["easymold_role"] = "v9_split_plan"
    return coll


def _orthonormal_basis_from_normal(normal: Vector) -> Tuple[Vector, Vector, Vector]:
    n = normal.normalized() if normal.length > 1e-6 else Vector((0.0, 0.0, 1.0))
    ref = Vector((1.0, 0.0, 0.0)) if abs(n.x) < 0.85 else Vector((0.0, 1.0, 0.0))
    u = n.cross(ref).normalized()
    v = n.cross(u).normalized()
    return u, v, n


def _frame_to_4x4(origin: Vector, u: Vector, v: Vector, n: Vector) -> Matrix:
    """Transform mapping local `(x, y, z)` (with `z=0` on cut plane, `+z` = `n`) into world space."""
    m = Matrix((
        (u.x, v.x, n.x, origin.x),
        (u.y, v.y, n.y, origin.y),
        (u.z, v.z, n.z, origin.z),
        (0.0, 0.0, 0.0, 1.0),
    ))
    return m


def _mat4_to_m3d_affine(m: Matrix) -> List[List[float]]:
    return [
        [float(m[0][0]), float(m[0][1]), float(m[0][2]), float(m[0][3])],
        [float(m[1][0]), float(m[1][1]), float(m[1][2]), float(m[1][3])],
        [float(m[2][0]), float(m[2][1]), float(m[2][2]), float(m[2][3])],
    ]


def _make_cut_preview_mesh(name: str, span_mm: float, mode: str = "PLANE", curve_sag_mm: float = 4.5) -> Any:
    """Create a clean visual wireframe cutting plane or curved cylindrical-arc sheet."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    try:
        half = max(12.0, float(span_mm) * 0.5)
        if str(mode).upper() == "CURVED_ARC":
            segs = 14
            row_a, row_b = [], []
            for k in range(segs + 1):
                t = -1.0 + 2.0 * (k / float(segs))
                x = t * half
                z = float(curve_sag_mm) * (1.0 - t * t)
                row_a.append(bm.verts.new((x, -half, z)))
                row_b.append(bm.verts.new((x, half, z)))
            for k in range(segs):
                bm.faces.new((row_a[k], row_a[k + 1], row_b[k + 1], row_b[k]))
        else:
            v0 = bm.verts.new((-half, -half, 0.0))
            v1 = bm.verts.new((half, -half, 0.0))
            v2 = bm.verts.new((half, half, 0.0))
            v3 = bm.verts.new((-half, half, 0.0))
            bm.faces.new((v0, v1, v2, v3))
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    return mesh


def add_editable_split_cut(
    source: Any = None,
    *,
    context: Any = None,
    mode: str = "PLANE",
    axis: str = "X",
    angle_deg: float = 0.0,
    connector_type: str = "FLOATING_DOWEL",
    clearance_mm: float = 0.25,
    kerf_mm: float = 0.0,
    at_cursor: bool = False,
) -> Dict[str, Any]:
    """Spawn a non-destructive editable v9 split cut plane/curved sheet on `source`."""
    ctx = context if context is not None else bpy.context
    scene = getattr(ctx, "scene", None)
    src = amo.resolve_real_source(ctx, source)
    if scene is None or src is None:
        return {"ok": False, "summary_tr": "Önce bir 3B kaynak model seçin."}

    s_lo, s_hi = amo._aabb_world(src)
    s_ctr = (s_lo + s_hi) * 0.5
    s_sz = s_hi - s_lo
    span = max(float(s_sz.x), float(s_sz.y), float(s_sz.z), 25.0) * 1.35

    ax = str(axis or "X").upper()
    nvec = {"X": Vector((1, 0, 0)), "Y": Vector((0, 1, 0)), "Z": Vector((0, 0, 1))}.get(ax, Vector((1, 0, 0)))
    ang = float(angle_deg)
    if str(mode).upper() == "ANGLED_45" and abs(ang) < 1e-3:
        ang = 45.0
    if abs(ang) > 1e-3:
        rot_ax = Vector((0, 1, 0)) if ax != "Y" else Vector((1, 0, 0))
        nvec = (Matrix.Rotation(math.radians(ang), 3, rot_ax) @ nvec).normalized()

    origin = scene.cursor.location.copy() if (at_cursor and hasattr(scene, "cursor")) else s_ctr.copy()
    coll = _ensure_split_plan_coll(scene)
    existing = list_editable_split_cuts(source_name=src.name)
    idx = len(existing) + 1
    cname = f"EM_V9Cut_{idx:02d}_{mode}_{ax}"
    while cname in bpy.data.objects:
        idx += 1
        cname = f"EM_V9Cut_{idx:02d}_{mode}_{ax}"

    curve_sag = min(max(float(s_sz.length) * 0.05, 3.0), 10.0)
    mesh = _make_cut_preview_mesh(cname, span, mode=mode, curve_sag_mm=curve_sag)
    obj = bpy.data.objects.new(cname, mesh)
    rot = Vector((0.0, 0.0, 1.0)).rotation_difference(nvec).to_matrix().to_4x4()
    obj.matrix_world = Matrix.Translation(origin) @ rot
    obj.display_type = "WIRE"
    obj.show_in_front = True
    obj.hide_render = True
    obj["easymold_v9_cut_record"] = True
    obj["easymold_v9_cut_enabled"] = True
    obj["easymold_v9_cut_mode"] = str(mode).upper()
    obj["easymold_v9_curve_sag_mm"] = float(curve_sag)
    obj["easymold_v9_connector_type"] = str(connector_type).upper()
    obj["easymold_v9_clearance_mm"] = float(clearance_mm)
    obj["easymold_v9_kerf_mm"] = float(kerf_mm)
    obj["easymold_source_name"] = src.name
    coll.objects.link(obj)

    if getattr(ctx, "view_layer", None) is not None:
        try:
            for o in list(ctx.selected_objects):
                o.select_set(False)
            obj.select_set(True)
            ctx.view_layer.objects.active = obj
            ctx.view_layer.update()
        except Exception:
            pass

    return {
        "ok": True,
        "cut_name": obj.name,
        "summary_tr": f"Düzenlenebilir v9 kesim eklendi: {obj.name} ({connector_type}). G/R ile yerleştirip 'Bağlantılı Parçala'ya basın.",
    }


def list_editable_split_cuts(*, source_name: Optional[str] = None, enabled_only: bool = True) -> List[Any]:
    out = []
    for o in bpy.data.objects:
        if o.type != "MESH" or not bool(o.get("easymold_v9_cut_record", False)):
            continue
        if enabled_only and not bool(o.get("easymold_v9_cut_enabled", True)):
            continue
        if source_name and str(o.get("easymold_source_name", "") or "") not in ("", source_name):
            continue
        out.append(o)
    out.sort(key=lambda x: x.name)
    return out


def clear_editable_split_cuts() -> int:
    cuts = list_editable_split_cuts(enabled_only=False)
    cnt = 0
    for o in cuts:
        dm = o.data
        try:
            bpy.data.objects.remove(o, do_unlink=True)
            if dm is not None and dm.users == 0:
                bpy.data.meshes.remove(dm)
            cnt += 1
        except Exception:
            pass
    c = bpy.data.collections.get(SPLIT_PLAN_COLL)
    if c is not None and len(c.objects) == 0:
        try:
            bpy.data.collections.remove(c)
        except Exception:
            pass
    return cnt


def _polygon_area_2d(poly: np.ndarray) -> float:
    x = poly[:, 0]
    y = poly[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _point_in_poly_2d(px: float, py: float, poly: np.ndarray) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i, 0]), float(poly[i, 1])
        xj, yj = float(poly[j, 0]), float(poly[j, 1])
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _min_dist_to_poly_edges_2d(px: float, py: float, poly: np.ndarray) -> float:
    p = np.array([px, py], dtype=np.float64)
    a = poly
    b = np.roll(poly, -1, axis=0)
    ab = b - a
    l2 = np.sum(ab * ab, axis=1)
    t = np.clip(np.sum((p - a) * ab, axis=1) / np.maximum(l2, 1e-12), 0.0, 1.0)
    proj = a + ab * t[:, None]
    dists = np.linalg.norm(p - proj, axis=1)
    return float(np.min(dists)) if len(dists) > 0 else 0.0


def _find_inscribed_anchor_2d(poly: np.ndarray) -> Tuple[float, float, float]:
    """Find best interior anchor `(cx, cy, max_inscribed_radius)` inside 2D cross-section polygon."""
    lo = poly.min(axis=0)
    hi = poly.max(axis=0)
    ctr = poly.mean(axis=0)
    best_x, best_y = float(ctr[0]), float(ctr[1])
    best_r = _min_dist_to_poly_edges_2d(best_x, best_y, poly) if _point_in_poly_2d(best_x, best_y, poly) else 0.0

    # 9x9 coarse interior scan for non-convex cross-sections (e.g. crescent wings, torso waists!)
    xs = np.linspace(float(lo[0]), float(hi[0]), 9)[1:-1]
    ys = np.linspace(float(lo[1]), float(hi[1]), 9)[1:-1]
    for x in xs:
        for y in ys:
            if _point_in_poly_2d(float(x), float(y), poly):
                r = _min_dist_to_poly_edges_2d(float(x), float(y), poly)
                if r > best_r:
                    best_r = r
                    best_x, best_y = float(x), float(y)
    return best_x, best_y, best_r


def _make_dovetail_m3d(w_bot: float, w_top: float, depth_y: float, height_z: float) -> Any:
    """Create a watertight sliding dovetail prism in local space centered on XY, z in [0, height_z]."""
    m3d = nma._m3d
    # Trapezoid in XZ plane extruded along Y -> then rotated so +Z is insertion/tenon axis!
    hb = max(0.8, w_bot * 0.5)
    ht = max(1.0, w_top * 0.5)
    hz = max(1.5, height_z)
    cs = m3d.CrossSection([[(-hb, 0.0), (hb, 0.0), (ht, hz), (-ht, hz)]])
    prism = m3d.Manifold.extrude(cs, max(2.0, depth_y), 1).translate([0.0, 0.0, -depth_y * 0.5])
    # Extrude axis is +Z; rotate +90 deg around X so Y-depth becomes Y and trapezoid height becomes +Z!
    return prism.rotate([90.0, 0.0, 0.0])


def _split_manifold_curved_arc(part_local_m: Any, half_span: float, curve_sag: float) -> Tuple[Any, Any]:
    """Split a manifold in local cut coordinates along a smooth cylindrical-arc sheet `z = sag*(1-(x/half)^2)`."""
    m3d = nma._m3d
    segs = 18
    ext = max(half_span * 2.2, 160.0)
    pts_top: List[Tuple[float, float]] = []
    for k in range(segs + 1):
        t = -1.0 + 2.0 * (k / float(segs))
        x = t * half_span
        z = curve_sag * (1.0 - t * t)
        pts_top.append((x, z))
    # Close huge positive half-space polygon in XZ plane (z >= arc(x) up to +ext)
    poly_pos = [(pts_top[0][0] - ext, pts_top[0][1])] + pts_top + [
        (pts_top[-1][0] + ext, pts_top[-1][1]),
        (pts_top[-1][0] + ext, ext),
        (pts_top[0][0] - ext, ext),
    ]
    cs = m3d.CrossSection([poly_pos])
    pos_box = m3d.Manifold.extrude(cs, ext * 2.0, 1).translate([0.0, 0.0, -ext]).rotate([90.0, 0.0, 0.0])
    half_pos = part_local_m ^ pos_box
    half_neg = part_local_m - pos_box
    return half_neg, half_pos


def _conserve_tiny_cut_fragments(
    neg_m: Any,
    pos_m: Any,
    orig_vol: float,
    *,
    min_frac: float = 0.045,
    min_abs_mm3: float = 260.0,
) -> Tuple[Any, Any, int]:
    """Re-absorb tiny detached slivers / feather tips across the cut plane back onto the
    opposing solid half so organic feathered/horned cuts stay clean (`2` parts, zero detail loss!).
    """
    thresh = max(float(min_abs_mm3), float(orig_vol) * float(min_frac))
    neg_comps = sorted(neg_m.decompose(), key=lambda c: float(c.volume()), reverse=True)
    pos_comps = sorted(pos_m.decompose(), key=lambda c: float(c.volume()), reverse=True)
    if len(neg_comps) <= 1 and len(pos_comps) <= 1:
        return neg_m, pos_m, 0

    neg_keep = [c for i, c in enumerate(neg_comps) if i == 0 or float(c.volume()) >= thresh]
    neg_tiny = [c for i, c in enumerate(neg_comps) if i > 0 and float(c.volume()) < thresh]
    pos_keep = [c for i, c in enumerate(pos_comps) if i == 0 or float(c.volume()) >= thresh]
    pos_tiny = [c for i, c in enumerate(pos_comps) if i > 0 and float(c.volume()) < thresh]
    if not neg_tiny and not pos_tiny:
        return neg_m, pos_m, 0

    try:
        new_neg = neg_keep[0]
        for c in neg_keep[1:]:
            new_neg = new_neg + c
        for t in pos_tiny:
            new_neg = new_neg + t

        new_pos = pos_keep[0]
        for c in pos_keep[1:]:
            new_pos = new_pos + c
        for t in neg_tiny:
            new_pos = new_pos + t

        if new_neg.is_empty() or new_pos.is_empty():
            return neg_m, pos_m, 0
        ov = new_neg ^ new_pos
        if (not ov.is_empty()) and float(ov.volume()) > 1.0:
            return neg_m, pos_m, 0
        # Accept strictly if total volume conserved and fragment count dropped!
        if (float(new_neg.volume()) + float(new_pos.volume())) < float(orig_vol) * 0.96:
            return neg_m, pos_m, 0
        before_n = len(neg_comps) + len(pos_comps)
        after_n = len(new_neg.decompose()) + len(new_pos.decompose())
        if after_n < before_n:
            return new_neg, new_pos, (len(neg_tiny) + len(pos_tiny))
    except Exception:
        pass
    return neg_m, pos_m, 0


def _find_best_thick_seam_fraction(
    base_m: Any,
    s_lo: Vector,
    s_sz: Vector,
    s_ctr: Vector,
    dom_i: int,
    nv: Vector,
    target_fr: float,
) -> float:
    """Scan ±7% around `target_fr` to pick the thickest, cleanest cross-section seam
    (e.g. solid wing root / shoulder joint instead of fragile feather tips — CatPin/kv1–kv3 style!).
    """
    u, v, n = _orthonormal_basis_from_normal(nv)
    best_fr = float(target_fr)
    best_score = -1e18
    for delta in (-0.07, -0.045, -0.02, 0.0, 0.02, 0.045, 0.07):
        fr = max(0.18, min(0.82, float(target_fr) + delta))
        orig = s_ctr.copy()
        orig[dom_i] = s_lo[dom_i] + s_sz[dom_i] * fr
        to_local = _frame_to_4x4(orig, u, v, n).inverted()
        try:
            lm = base_m.transform(_mat4_to_m3d_affine(to_local))
            polys = [
                np.asarray(p, dtype=np.float64)
                for p in lm.slice(0.0).to_polygons()
                if len(p) >= 3
            ]
            polys = [p for p in polys if _polygon_area_2d(p) >= 6.0]
            if not polys:
                continue
            polys.sort(key=_polygon_area_2d, reverse=True)
            _ax, _ay, r_in = _find_inscribed_anchor_2d(polys[0])
            area0 = _polygon_area_2d(polys[0])
            extra_polys = max(0, len(polys) - 1)
            # Strongly reward thick inscribed radius & single-polygon clean root, penalize multi-feather cuts!
            sc = r_in * 18.0 + min(area0, 600.0) * 0.04 - extra_polys * 14.0 - abs(delta) * 20.0
            if sc > best_score:
                best_score = sc
                best_fr = fr
        except Exception:
            continue
    return best_fr


def split_single_manifold_with_seam_connector(
    part_m: Any,
    origin: Vector,
    normal: Vector,
    *,
    cut_mode: str = "PLANE",
    curve_sag_mm: float = 4.5,
    connector_type: str = "FLOATING_DOWEL",
    clearance_mm: float = 0.25,
    kerf_mm: float = 0.0,
) -> Dict[str, Any]:
    """Split `part_m` in native C++ `manifold3d` along `(origin, normal)` and bake a verified
    seam-interface connector derived directly from the ACTUAL cut cross-section!
    Returns `{"ok", "parts": [Manifold, ...], "dowels": [Manifold, ...], "connector_applied": bool, "meta": {...}}`.
    """
    m3d = nma._m3d
    if m3d is None or part_m is None or part_m.is_empty():
        return {"ok": False, "parts": [part_m] if part_m else [], "dowels": [], "connector_applied": False}

    u, v, n = _orthonormal_basis_from_normal(normal)
    to_world = _frame_to_4x4(origin, u, v, n)
    to_local = to_world.inverted()
    local_m = part_m.transform(_mat4_to_m3d_affine(to_local))
    orig_vol = float(local_m.volume())

    bb = local_m.bounding_box()
    z_min, z_max = float(bb[2]), float(bb[5])
    if z_min >= -1.5 or z_max <= 1.5:
        return {"ok": False, "parts": [part_m], "dowels": [], "connector_applied": False, "reason": "plane_missed_part"}

    # 1. Exact C++ 3D-safe cross-section polygon across z in {-2.2, 0.0, +2.2}
    # Intersecting ±2.2 mm behind the cut face guarantees the anchor `(ax_x, ax_y)` sits right down
    # the true internal shaft axis of stepped/swept wings & limbs instead of blowing out a side wall!
    sec_polys = []
    try:
        cs0 = local_m.slice(0.0)
        cs_safe = cs0
        try:
            d_probe = min(2.2, max(0.8, min(-z_min, z_max) * 0.42))
            cs_neg = local_m.slice(-d_probe)
            cs_pos = local_m.slice(d_probe)
            cs_inter = cs0 ^ cs_neg ^ cs_pos
            if cs_inter is not None and (not cs_inter.is_empty()):
                inter_polys = [
                    np.asarray(p, dtype=np.float64)
                    for p in cs_inter.to_polygons()
                    if len(p) >= 3 and _polygon_area_2d(np.asarray(p, dtype=np.float64)) >= 6.0
                ]
                if inter_polys:
                    sec_polys = inter_polys
        except Exception:
            pass
        if not sec_polys:
            for poly in cs0.to_polygons():
                arr = np.asarray(poly, dtype=np.float64)
                if len(arr) >= 3 and _polygon_area_2d(arr) >= 6.0:
                    sec_polys.append(arr)
    except Exception:
        sec_polys = []

    # 2. Split into negative (`z < 0`) and positive (`z > 0`) halves (with optional kerf & curved arc!)
    half_k = max(0.0, float(kerf_mm) * 0.5)
    if str(cut_mode).upper() == "CURVED_ARC":
        half_span = max(float(bb[3] - bb[0]), float(bb[4] - bb[1]), 20.0) * 0.65
        neg_m, pos_m = _split_manifold_curved_arc(local_m, half_span, float(curve_sag_mm))
    else:
        neg_m = local_m.trim_by_plane([0.0, 0.0, -1.0], half_k)
        pos_m = local_m.trim_by_plane([0.0, 0.0, 1.0], half_k)

    if neg_m.is_empty() or pos_m.is_empty() or float(neg_m.volume()) < 30.0 or float(pos_m.volume()) < 30.0:
        return {"ok": False, "parts": [part_m], "dowels": [], "connector_applied": False, "reason": "split_too_small"}

    # 2B. v9.0.3: Conserve detached tiny feather/limb tips back onto their parent side so 1 cut = 2 clean parts!
    neg_m, pos_m, tips_conserved = _conserve_tiny_cut_fragments(neg_m, pos_m, orig_vol)

    # 3. Bake real seam-interface connector derived strictly from largest cross-section polygon!
    ctype = str(connector_type or "FLOATING_DOWEL").upper()
    clr = max(0.10, min(0.80, float(clearance_mm)))
    dowels_local: List[Any] = []
    conn_applied = False
    conn_meta: Dict[str, Any] = {
        "type": ctype, "clearance_mm": clr, "kerf_mm": kerf_mm, "tips_conserved": tips_conserved,
    }

    if ctype != "NONE" and sec_polys:
        sec_polys.sort(key=_polygon_area_2d, reverse=True)
        main_poly = sec_polys[0]
        ax_x, ax_y, r_inscr = _find_inscribed_anchor_2d(main_poly)
        # v9.0.3 Adaptive Wall-Margin Sizing:
        #   - Standard thick sections (r_inscr >= 3.0 mm): >= 1.6 mm wall clearance
        #   - Slender wings/wrists (1.45 <= r_inscr < 3.0 mm): proportional >= 0.65 mm wall margin
        if r_inscr >= 3.0:
            wall_margin = 1.6
            conn_tier = "STANDARD"
        elif r_inscr >= 1.45:
            wall_margin = max(0.65, r_inscr * 0.36)
            conn_tier = "ADAPTIVE_THIN"
        else:
            wall_margin = 999.0
            conn_tier = "TOO_THIN"

        r_safe = min(max(r_inscr - wall_margin, 0.0), 6.0)
        d_neg = min(max(-z_min - 1.2, 0.0), 10.0)
        d_pos = min(max(z_max - 1.2, 0.0), 10.0)
        pin_h = min(d_neg, d_pos, max(2.2, r_safe * 2.1))
        conn_meta.update({"inscribed_r_mm": round(r_inscr, 2), "connector_tier": conn_tier})

        if r_safe >= 0.80 and pin_h >= 2.0:
            neg_bak, pos_bak = neg_m, pos_m
            neg_comp_cnt0 = len(neg_m.decompose())
            pos_comp_cnt0 = len(pos_m.decompose())
            def _socket_contained_strict(guard_geom: Any, half_geom: Any, sign_z: float) -> bool:
                """Verify `guard_geom` (socket + solid wall margin) stays 100% strictly INSIDE `half_geom`
                for `|z| >= 0.35 mm`, guaranteeing ZERO side-wall blowouts and ZERO colliding sockets!
                """
                interior = guard_geom.trim_by_plane([0.0, 0.0, float(sign_z)], 0.35)
                if interior.is_empty():
                    return False
                poke = interior - half_geom
                return poke.is_empty() or float(poke.volume()) <= 0.08

            try:
                if ctype == "FLOATING_DOWEL":
                    # kv2 / kv4 style: female sockets in BOTH halves + standalone printable dowel peg!
                    # Auto-scale `(r, len)` until BOTH blind sockets maintain solid walls (`>= 0.45 mm`)
                    # with zero side-wall breakthrough and zero collision with other cuts' sockets!
                    r_base = min(r_safe, 4.2)
                    len_base = min(pin_h * 1.85, 11.0)
                    for r_sc, l_sc in ((1.0, 1.0), (0.82, 0.72), (0.65, 0.55), (0.50, 0.42), (0.40, 0.32)):
                        r_dowel = max(0.75, r_base * r_sc)
                        dowel_len = max(2.6, len_base * l_sc)
                        dowel_m = m3d.Manifold.cylinder(dowel_len, r_dowel, r_dowel, 24, center=True).translate([ax_x, ax_y, 0.0])
                        sock_m = m3d.Manifold.cylinder(dowel_len + 0.8, r_dowel + clr, r_dowel + clr, 24, center=True).translate([ax_x, ax_y, 0.0])
                        guard_m = m3d.Manifold.cylinder(dowel_len + 1.6, r_dowel + clr + 0.45, r_dowel + clr + 0.45, 24, center=True).translate([ax_x, ax_y, 0.0])
                        if not (_socket_contained_strict(guard_m, neg_m, -1.0) and _socket_contained_strict(guard_m, pos_m, 1.0)):
                            continue
                        cand_neg = neg_m - sock_m
                        cand_pos = pos_m - sock_m
                        if (
                            not cand_neg.is_empty() and not cand_pos.is_empty()
                            and len(cand_neg.decompose()) <= neg_comp_cnt0
                            and len(cand_pos.decompose()) <= pos_comp_cnt0
                        ):
                            neg_m, pos_m = cand_neg, cand_pos
                            dowels_local.append(dowel_m)
                            conn_applied = True
                            conn_meta.update({"radius_mm": round(r_dowel, 2), "length_mm": round(dowel_len, 2)})
                            break

                elif ctype == "TAPERED_CONTOUR_PLUG":
                    # kv1 / kv3 style: inset & drafted actual cross-section contour tenon + matching blind socket!
                    ctr_p = np.array([ax_x, ax_y], dtype=np.float64)
                    base_in = 0.54 if conn_tier == "STANDARD" else 0.48
                    for in_sc, h_sc in ((1.0, 1.0), (0.82, 0.72), (0.65, 0.55)):
                        inset_poly = ctr_p + (main_poly - ctr_p) * (base_in * in_sc)
                        if np.sum((inset_poly[:, 0] * np.roll(inset_poly[:, 1], -1)) - (inset_poly[:, 1] * np.roll(inset_poly[:, 0], -1))) < 0:
                            inset_poly = inset_poly[::-1]
                        eff_h = max(1.8, min(pin_h * h_sc, 6.5))
                        cs_plug = m3d.CrossSection([[(float(p[0]), float(p[1])) for p in inset_poly]])
                        plug_m = m3d.Manifold.extrude(cs_plug, eff_h + 1.4, 4, scale_top=[0.74, 0.74]).translate([0.0, 0.0, -1.4])
                        cs_sock = cs_plug.offset(clr)
                        sock_m = m3d.Manifold.extrude(cs_sock, eff_h + 0.55, 4, scale_top=[0.76, 0.76]).translate([0.0, 0.0, -0.2])
                        guard_m = m3d.Manifold.extrude(cs_plug.offset(clr + 0.40), eff_h + 1.0, 4, scale_top=[0.76, 0.76]).translate([0.0, 0.0, -0.2])
                        if not _socket_contained_strict(guard_m, pos_m, 1.0):
                            continue
                        cand_neg = neg_m + plug_m
                        cand_pos = pos_m - sock_m
                        if (
                            not cand_neg.is_empty() and not cand_pos.is_empty()
                            and len(cand_neg.decompose()) <= neg_comp_cnt0
                            and len(cand_pos.decompose()) <= pos_comp_cnt0
                        ):
                            neg_m, pos_m = cand_neg, cand_pos
                            conn_applied = True
                            conn_meta.update({"plug_height_mm": round(eff_h, 2), "draft_scale": 0.74})
                            break

                elif ctype == "DUAL_ANTI_ROTATION":
                    # kv2 0:05 style: TWO parallel side-by-side pins along major seam axis!
                    centered = main_poly - np.array([ax_x, ax_y])
                    cov = centered.T @ centered
                    evals, evecs = np.linalg.eigh(cov)
                    maj = evecs[:, int(np.argmax(evals))]
                    r_p = max(0.75, min(r_safe * 0.62, 3.0))
                    sep = max(r_p * 2.5, r_inscr * 0.65)
                    p1 = (ax_x + float(maj[0]) * sep * 0.5, ax_y + float(maj[1]) * sep * 0.5)
                    p2 = (ax_x - float(maj[0]) * sep * 0.5, ax_y - float(maj[1]) * sep * 0.5)
                    min_edge_d = r_p + (1.1 if conn_tier == "STANDARD" else 0.55)
                    anchors = [pt for pt in (p1, p2) if _point_in_poly_2d(pt[0], pt[1], main_poly) and _min_dist_to_poly_edges_2d(pt[0], pt[1], main_poly) >= min_edge_d]
                    if not anchors:
                        anchors = [(ax_x, ax_y)]
                    cand_neg, cand_pos = neg_m, pos_m
                    for px, py in anchors:
                        male = m3d.Manifold.cylinder(pin_h + 1.5, r_p, r_p * 0.78, 20).translate([px, py, -1.5])
                        sock = m3d.Manifold.cylinder(pin_h + 0.55, r_p + clr, r_p * 0.78 + clr, 20).translate([px, py, -0.15])
                        cand_neg = cand_neg + male
                        cand_pos = cand_pos - sock
                    if len(cand_neg.decompose()) <= neg_comp_cnt0 and len(cand_pos.decompose()) <= pos_comp_cnt0:
                        neg_m, pos_m = cand_neg, cand_pos
                        conn_applied = True
                        conn_meta.update({"pin_count": len(anchors), "radius_mm": round(r_p, 2)})

                elif ctype == "HEXAGON":
                    r_p = min(r_safe, 4.2)
                    male = m3d.Manifold.cylinder(pin_h + 1.5, r_p, r_p * 0.90, 6).translate([ax_x, ax_y, -1.5])
                    sock = m3d.Manifold.cylinder(pin_h + 0.55, r_p + clr, r_p * 0.90 + clr, 6).translate([ax_x, ax_y, -0.15])
                    cand_neg = neg_m + male
                    cand_pos = pos_m - sock
                    if len(cand_neg.decompose()) <= neg_comp_cnt0 and len(cand_pos.decompose()) <= pos_comp_cnt0:
                        neg_m, pos_m = cand_neg, cand_pos
                        conn_applied = True
                        conn_meta.update({"radius_mm": round(r_p, 2), "sides": 6})

                elif ctype == "DOVETAIL":
                    w_bot = max(1.2, min(r_safe * 1.1, 6.0))
                    w_top = w_bot * 1.38
                    depth_y = max(1.4, min(r_safe * 1.4, 8.0))
                    male = _make_dovetail_m3d(w_bot, w_top, depth_y, pin_h).translate([ax_x, ax_y, -0.4])
                    sock = _make_dovetail_m3d(w_bot + clr * 2.0, w_top + clr * 2.0, depth_y + clr * 2.0, pin_h + 0.5).translate([ax_x, ax_y, -0.5])
                    cand_neg = neg_m + male
                    cand_pos = pos_m - sock
                    if len(cand_neg.decompose()) <= neg_comp_cnt0 and len(cand_pos.decompose()) <= pos_comp_cnt0:
                        neg_m, pos_m = cand_neg, cand_pos
                        conn_applied = True
                        conn_meta.update({"w_bot_mm": round(w_bot, 2), "w_top_mm": round(w_top, 2)})

                else:  # INTEGRATED_CONE (kv1 style)
                    r_p = min(r_safe, 4.2)
                    male = m3d.Manifold.cylinder(pin_h + 1.5, r_p, r_p * 0.68, 22).translate([ax_x, ax_y, -1.5])
                    sock = m3d.Manifold.cylinder(pin_h + 0.55, r_p + clr, r_p * 0.68 + clr, 22).translate([ax_x, ax_y, -0.15])
                    cand_neg = neg_m + male
                    cand_pos = pos_m - sock
                    if len(cand_neg.decompose()) <= neg_comp_cnt0 and len(cand_pos.decompose()) <= pos_comp_cnt0:
                        neg_m, pos_m = cand_neg, cand_pos
                        conn_applied = True
                        conn_meta.update({"radius_mm": round(r_p, 2), "height_mm": round(pin_h, 2)})

                # Zero-interference sanity check between resulting halves!
                if conn_applied:
                    ov = neg_m ^ pos_m
                    if (not ov.is_empty()) and float(ov.volume()) > 1.0:
                        neg_m, pos_m = neg_bak, pos_bak
                        dowels_local.clear()
                        conn_applied = False

                # Thin tapered wing/limb fallback: if circular dowel/pin couldn't clear tapered walls,
                # bake a low-profile inset contour rib (`0.46×` contour, `pin_h <= 2.6 mm`) that hugs the wing!
                if (not conn_applied) and ctype != "TAPERED_CONTOUR_PLUG":
                    ctr_p = np.array([ax_x, ax_y], dtype=np.float64)
                    inset_poly = ctr_p + (main_poly - ctr_p) * 0.46
                    if np.sum((inset_poly[:, 0] * np.roll(inset_poly[:, 1], -1)) - (inset_poly[:, 1] * np.roll(inset_poly[:, 0], -1))) < 0:
                        inset_poly = inset_poly[::-1]
                    rib_h = min(pin_h, 2.6)
                    cs_rib = m3d.CrossSection([[(float(p[0]), float(p[1])) for p in inset_poly]])
                    plug_r = m3d.Manifold.extrude(cs_rib, rib_h + 1.2, 4, scale_top=[0.74, 0.74]).translate([0.0, 0.0, -1.2])
                    sock_r = m3d.Manifold.extrude(cs_rib.offset(clr), rib_h + 0.45, 4, scale_top=[0.76, 0.76]).translate([0.0, 0.0, -0.15])
                    cn_r, cp_r = neg_bak + plug_r, pos_bak - sock_r
                    ov_r = cn_r ^ cp_r
                    if (
                        not cn_r.is_empty() and not cp_r.is_empty()
                        and len(cn_r.decompose()) <= neg_comp_cnt0
                        and len(cp_r.decompose()) <= pos_comp_cnt0
                        and (ov_r.is_empty() or float(ov_r.volume()) <= 1.0)
                    ):
                        neg_m, pos_m = cn_r, cp_r
                        conn_applied = True
                        conn_meta.update({"fallback_used": "TAPERED_CONTOUR_RIB", "rib_height_mm": round(rib_h, 2)})
            except Exception:
                neg_m, pos_m = neg_bak, pos_bak
                dowels_local.clear()
                conn_applied = False

    # Transform back to world space and separate valid components (conserving any remaining tiny feather tips!)
    world_xf = _mat4_to_m3d_affine(to_world)
    w_neg = neg_m.transform(world_xf)
    w_pos = pos_m.transform(world_xf)
    w_neg, w_pos, _extra_tips = _conserve_tiny_cut_fragments(w_neg, w_pos, orig_vol)
    out_parts: List[Any] = []
    min_keep_w = max(220.0, orig_vol * 0.04)
    for wm in (w_neg, w_pos):
        comps = [c for c in wm.decompose() if float(c.volume()) >= min_keep_w]
        if not comps and not wm.is_empty():
            comps = [max(wm.decompose(), key=lambda c: float(c.volume()))]
        out_parts.extend(comps)
    out_dowels = [dm.transform(world_xf) for dm in dowels_local]

    return {
        "ok": len(out_parts) >= 2,
        "parts": out_parts,
        "dowels": out_dowels,
        "connector_applied": conn_applied,
        "meta": conn_meta,
    }


def execute_smart_connector_split(
    source: Any,
    *,
    context: Any = None,
    props: Any = None,
    connector_type: Optional[str] = None,
    clearance_mm: Optional[float] = None,
    kerf_mm: Optional[float] = None,
    build_unified_molds: bool = False,
    auto_cut_count: Optional[int] = None,
    split_strategy: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute all enabled editable v9 cuts (or auto-propose anatomical cuts if none exist)
    on an IMMUTABLE copy of `source` with CatPin/BambuStudio seam connectors, and optionally
    build an individual zero-lock single-material rigid mold for EVERY split product part in ONE scene!

    `split_strategy`:
      - `AUTO_ANATOMICAL_4P`: 2× thick-root wing/side cuts + 1× center-only vertical waist/talon cut = 4 keyed parts!
      - `AUTO_AXIS`: `auto_cut_count` cuts along the longest axis (backward-compatible 2- or 3-part split).
    """
    t0 = time.perf_counter()
    ctx = context if context is not None else bpy.context
    scene = getattr(ctx, "scene", None)
    if props is None and scene is not None:
        props = getattr(scene, "easymold_props", None)
    if source is None or getattr(source, "type", None) != "MESH" or source.data is None:
        return {"ok": False, "summary_tr": "Önce geçerli bir 3B kaynak model seçin."}
    if not nma.is_available():
        return {"ok": False, "summary_tr": "Yerel C++ manifold3d modülü yüklü değil."}

    sha_before = ckme._fast_source_sha256(source)
    s_lo, s_hi = amo._aabb_world(source)
    s_sz = s_hi - s_lo
    s_ctr = (s_lo + s_hi) * 0.5

    eff_ctype = str(connector_type or (getattr(props, "v9_connector_type", "FLOATING_DOWEL") if props else "FLOATING_DOWEL")).upper()
    eff_clr = float(clearance_mm if clearance_mm is not None else (getattr(props, "v9_connector_clearance_mm", 0.25) if props else 0.25))
    eff_kerf = float(kerf_mm if kerf_mm is not None else (getattr(props, "v9_cut_kerf_mm", 0.0) if props else 0.0))

    # Build clean watertight C++ working solid of source (NEVER mutates `source`!)
    w_src, w_cr, base_m, _meta = nma.build_repaired_work_source_obj(source, max_faces=24000, voxel_div=135.0, coll=None)
    if w_cr and w_src is not None:
        rfme._safe_remove_obj(w_src)
    if base_m is None or base_m.is_empty():
        return {"ok": False, "summary_tr": "Kaynak modelden su sızdırmaz çalışma gövdesi oluşturulamadı."}

    # Gather user's enabled editable cuts OR auto-propose clean anatomical cuts along longest axis!
    cut_objs = list_editable_split_cuts(source_name=source.name, enabled_only=True)
    cut_specs: List[Dict[str, Any]] = []
    for co in cut_objs:
        mw = amo._true_matrix_world(co)
        cut_specs.append({
            "origin": mw.translation.copy(),
            "normal": (mw.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized(),
            "mode": str(co.get("easymold_v9_cut_mode", "PLANE")),
            "sag": float(co.get("easymold_v9_curve_sag_mm", 4.5)),
            "ctype": str(co.get("easymold_v9_connector_type", eff_ctype)),
            "clr": float(co.get("easymold_v9_clearance_mm", eff_clr)),
            "kerf": float(co.get("easymold_v9_kerf_mm", eff_kerf)),
        })

    if split_strategy is not None:
        eff_strategy = str(split_strategy).upper()
    elif auto_cut_count is not None:
        eff_strategy = "AUTO_AXIS"
    else:
        eff_strategy = str(getattr(props, "v9_auto_split_strategy", "AUTO_ANATOMICAL_4P") if props else "AUTO_ANATOMICAL_4P").upper()
    eff_auto_cuts = int(auto_cut_count) if auto_cut_count is not None else 2

    if not cut_specs:
        # v9.0.3 / v9.2.0: Auto-propose balanced thick-root cuts!
        dom_i = max(range(3), key=lambda k: float(s_sz[k]))
        nv = Vector((1.0 if dom_i == 0 else 0.0, 1.0 if dom_i == 1 else 0.0, 1.0 if dom_i == 2 else 0.0))
        if eff_strategy == "AUTO_ANATOMICAL_4P":
            base_fracs = [0.33, 0.67]
        else:
            n_cuts = max(1, min(eff_auto_cuts, 3))
            base_fracs = [0.5] if n_cuts == 1 else ([0.34, 0.66] if n_cuts == 2 else [0.28, 0.50, 0.72])
        for fr in base_fracs:
            best_fr = _find_best_thick_seam_fraction(base_m, s_lo, s_sz, s_ctr, dom_i, nv, fr)
            orig = s_ctr.copy()
            orig[dom_i] = s_lo[dom_i] + s_sz[dom_i] * best_fr
            cut_specs.append({
                "origin": orig, "normal": nv, "mode": "PLANE", "sag": 4.0,
                "ctype": eff_ctype, "clr": eff_clr, "kerf": eff_kerf, "center_only": False,
            })

    # Sequentially apply cuts with seam connectors, tracking each part's exact connector end-face planes!
    # Each entry in `cur_entries` is `(manifold, [(origin_tuple, outward_normal_tuple), ...])`.
    cur_entries: List[Tuple[Any, List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]]] = [(base_m, [])]
    all_dowels: List[Any] = []
    connectors_baked = 0

    def _split_entry_and_track_planes(pm, prev_planes, origin, normal, mode, sag, ctype, clr, kerf):
        res_s = split_single_manifold_with_seam_connector(
            pm, origin, normal,
            cut_mode=mode, curve_sag_mm=sag,
            connector_type=ctype, clearance_mm=clr, kerf_mm=kerf,
        )
        if not res_s["ok"]:
            return [(pm, prev_planes)], [], False
        out_e = []
        o_tup = (float(origin.x), float(origin.y), float(origin.z))
        n_u = normal.normalized()
        for cp in res_s["parts"]:
            bb_p = cp.bounding_box()
            p_ctr = Vector(((bb_p[0] + bb_p[3]) * 0.5, (bb_p[1] + bb_p[4]) * 0.5, (bb_p[2] + bb_p[5]) * 0.5))
            # Keep only previously tracked seam planes that STILL touch THIS child's own bounding faces!
            new_planes = []
            for po_t, pn_t in prev_planes:
                po_v = Vector(po_t)
                pn_v = Vector(pn_t).normalized()
                corners_d = [
                    (Vector((x, y, z)) - po_v).dot(pn_v)
                    for x in (bb_p[0], bb_p[3]) for y in (bb_p[1], bb_p[4]) for z in (bb_p[2], bb_p[5])
                ]
                if max(corners_d) >= -1.8 and min(corners_d) <= 1.8:
                    new_planes.append((po_t, pn_t))
            # Outward normal points AWAY from the part's body across the new cut seam!
            sign = -1.0 if float((p_ctr - origin).dot(n_u)) > 0.0 else 1.0
            out_n = (float(n_u.x * sign), float(n_u.y * sign), float(n_u.z * sign))
            if res_s["connector_applied"]:
                new_planes.append((o_tup, out_n))
            out_e.append((cp, new_planes))
        return out_e, res_s["dowels"], bool(res_s["connector_applied"])

    for cs in cut_specs:
        nxt_entries = []
        for pm, p_planes in cur_entries:
            sub_e, dws, baked = _split_entry_and_track_planes(
                pm, p_planes, cs["origin"], cs["normal"],
                cs["mode"], cs["sag"], cs["ctype"], cs["clr"], cs["kerf"],
            )
            nxt_entries.extend(sub_e)
            all_dowels.extend(dws)
            if baked:
                connectors_baked += 1
        cur_entries = nxt_entries

    # v9.2.0 AUTO_ANATOMICAL_4P Step 2: Split ONLY the central body part along the vertical/2nd axis
    # (separating Upper Body/Head from Lower Talons/Legs/Base WITHOUT slicing the already-detached wings!)
    if (not cut_objs) and eff_strategy == "AUTO_ANATOMICAL_4P" and len(cur_entries) >= 2:
        def _dist_to_ctr(entry_c):
            bb_c = entry_c[0].bounding_box()
            c_v = Vector(((bb_c[0] + bb_c[3]) * 0.5, (bb_c[1] + bb_c[4]) * 0.5, (bb_c[2] + bb_c[5]) * 0.5))
            return (c_v - s_ctr).length
        center_idx = min(range(len(cur_entries)), key=lambda i: _dist_to_ctr(cur_entries[i]))
        cm, cm_planes = cur_entries[center_idx]
        cbb = cm.bounding_box()
        c_lo = Vector((cbb[0], cbb[1], cbb[2]))
        c_hi = Vector((cbb[3], cbb[4], cbb[5]))
        c_sz = c_hi - c_lo
        c_ctr = (c_lo + c_hi) * 0.5
        dom_i = max(range(3), key=lambda k: float(s_sz[k]))
        sec_i = 2 if (dom_i != 2 and float(c_sz.z) >= 14.0) else max((k for k in range(3) if k != dom_i), key=lambda k: float(c_sz[k]))
        nv2 = Vector((1.0 if sec_i == 0 else 0.0, 1.0 if sec_i == 1 else 0.0, 1.0 if sec_i == 2 else 0.0))
        best_fr2 = _find_best_thick_seam_fraction(cm, c_lo, c_sz, c_ctr, sec_i, nv2, 0.42)
        orig2 = c_ctr.copy()
        orig2[sec_i] = c_lo[sec_i] + c_sz[sec_i] * best_fr2
        sub_c, dws_c, baked_c = _split_entry_and_track_planes(
            cm, cm_planes, orig2, nv2, "PLANE", 4.0, eff_ctype, eff_clr, eff_kerf,
        )
        if len(sub_c) >= 2:
            cur_entries.pop(center_idx)
            cur_entries.extend(sub_c)
            all_dowels.extend(dws_c)
            if baked_c:
                connectors_baked += 1

    # Materialize joinable split product parts + floating dowels cleanly beside `source`!
    prod_cname = f"EM_V9_SplitProduct_{source.name[:22]}"
    old_pc = bpy.data.collections.get(prod_cname)
    if old_pc is not None:
        utils.delete_collection(old_pc)
    prod_coll = bpy.data.collections.new(prod_cname)
    scene.collection.children.link(prod_coll)
    prod_gid = str(uuid.uuid4())[:8]
    prod_coll[amo.GROUP_UUID_PROP] = prod_gid
    prod_coll["easymold_role"] = "v9_split_product"
    prod_coll["easymold_source_name"] = source.name
    prod_coll["easymold_connector_type"] = eff_ctype

    import json as _json_sp
    shift_prod = Vector((float(s_sz.x) + 45.0, 0.0, 0.0))
    part_objs: List[Any] = []
    for idx_p, (pm, p_planes) in enumerate(cur_entries, start=1):
        p_obj = nma.manifold_to_blender_obj(pm, f"EM_V9_ProdPart_{idx_p:02d}", prod_coll, is_piece=True)
        p_obj.location = p_obj.location + shift_prod
        p_obj[amo.GROUP_UUID_PROP] = prod_gid
        p_obj["easymold_role"] = "mold_piece"
        p_obj["easymold_connector_type"] = eff_ctype
        # Persist shifted connector seam planes so sub-molds detach exact axial socket core-pull caps!
        shifted_planes = [
            ([o[0] + float(shift_prod.x), o[1] + float(shift_prod.y), o[2] + float(shift_prod.z)], list(n))
            for o, n in p_planes
        ]
        p_obj["easymold_connector_planes_json"] = _json_sp.dumps(shifted_planes)
        part_objs.append(p_obj)

    dowel_objs: List[Any] = []
    for idx_d, dm in enumerate(all_dowels, start=1):
        d_obj = nma.manifold_to_blender_obj(dm, f"EM_V9_Dowel_{idx_d:02d}", prod_coll, is_piece=False)
        d_obj.location = d_obj.location + shift_prod + Vector((0.0, -(float(s_sz.y) + 22.0), 0.0))
        d_obj[amo.GROUP_UUID_PROP] = prod_gid
        d_obj["easymold_role"] = "floating_dowel"
        dowel_objs.append(d_obj)

    if getattr(ctx, "view_layer", None) is not None:
        ctx.view_layer.update()

    # Optional: Build an individual zero-lock non-planar mold for EVERY split product piece in ONE unified scene!
    sub_molds_info: List[Dict[str, Any]] = []
    unified_cname = ""
    if build_unified_molds and part_objs:
        unified_cname = f"EM_V9_UnifiedMolds_{source.name[:20]}"
        old_uc = bpy.data.collections.get(unified_cname)
        if old_uc is not None:
            utils.delete_collection(old_uc)
        u_coll = bpy.data.collections.new(unified_cname)
        scene.collection.children.link(u_coll)
        u_coll["easymold_role"] = "v9_unified_sub_molds"
        u_coll["easymold_source_name"] = source.name

        saved_wpc = getattr(props, "wizard_part_count", "AUTO") if props else "AUTO"
        try:
            if props is not None:
                props.wizard_part_count = "AUTO"
            cur_x = float(s_sz.x) * 2.0 + 120.0
            for idx_p, po in enumerate(part_objs, start=1):
                po_lo, po_hi = amo._aabb_world(po)
                po_sz = po_hi - po_lo
                # v9.2.0: For parts with baked female connector sockets, build an axial-slide-cap
                # single-material rigid mold FIRST so socket cores pull coaxially with 0-lock in ~3s!
                has_conn_planes = bool(po.get("easymold_connector_planes_json", "[]") not in ("", "[]"))
                m_res = None
                if has_conn_planes:
                    try:
                        from . import v9_zonal_even_mold_engine as _vzem
                        m_res = _vzem.build_single_part_even_rigid_mold(
                            po, props, context=ctx,
                            collection_name=f"EM_V9_SubMold_P{idx_p:02d}",
                            max_even_parts=8, max_seconds=18.0,
                        )
                    except Exception:
                        m_res = None
                if m_res is None or (not m_res.get("ok")) or int(m_res.get("locked_piece_count", 0)) > 0:
                    np_res = nme.build_nonplanar_graphcut_mold(
                        po, props, context=ctx,
                        collection_name=f"EM_V9_SubMold_P{idx_p:02d}_NP",
                        skip_full_qa=False,
                    )
                    if m_res is None or (not m_res.get("ok")):
                        m_res = np_res
                    elif np_res.get("ok") and (
                        int(np_res.get("locked_piece_count", 99)) < int(m_res.get("locked_piece_count", 99))
                        or (
                            int(np_res.get("locked_piece_count", 99)) == int(m_res.get("locked_piece_count", 99))
                            and float(np_res.get("total_blocked_vol_mm3", 1e9)) < float(m_res.get("total_blocked_vol_mm3", 1e9))
                        )
                    ):
                        old_mc = bpy.data.collections.get(m_res.get("collection_name", ""))
                        if old_mc is not None:
                            utils.delete_collection(old_mc)
                        m_res = np_res
                    else:
                        tmp_mc = bpy.data.collections.get(np_res.get("collection_name", ""))
                        if tmp_mc is not None:
                            utils.delete_collection(tmp_mc)
                mc = bpy.data.collections.get(m_res.get("collection_name", "")) if m_res.get("ok") else None
                if mc is not None:
                    if mc.name in scene.collection.children:
                        scene.collection.children.unlink(mc)
                    if mc.name not in u_coll.children:
                        u_coll.children.link(mc)
                    mpcs = amo.get_group_pieces(mc)
                    m_aabbs = [amo._aabb_world(mp) for mp in mpcs]
                    if m_aabbs:
                        mlo_x = min(a[0].x for a in m_aabbs)
                        mhi_x = max(a[1].x for a in m_aabbs)
                        sh = Vector((cur_x - mlo_x, 0.0, 0.0))
                        for mo in mc.objects:
                            if mo.parent is None:
                                mo.location = mo.location + sh
                        mc["easymold_gallery_offset"] = (float(sh.x), 0.0, 0.0)
                        mc["easymold_submold_source_offset"] = (float(sh.x), 0.0, 0.0)
                        mc["easymold_submold_source_name"] = po.name
                        mc["easymold_gallery_slot"] = idx_p
                        cur_x += (mhi_x - mlo_x) + 65.0
                    # Evaluate in-place v9.0.2 anti-puzzle score using the QA result obtained BEFORE gallery shift!
                    from . import v9_mold_optimizer as _vmo
                    _sc_sm = _vmo.evaluate_mold_score(mc, props=props)
                    sub_molds_info.append({
                        "part_name": po.name,
                        "mold_collection": mc.name,
                        "mold_pieces": len(mpcs),
                        "locked_count": int(m_res.get("locked_piece_count", 0)),
                        "blocked_vol_mm3": round(float(m_res.get("total_blocked_vol_mm3", 0.0)), 1),
                        "pins": int(_sc_sm.pin_count),
                        "open_edges": int(_sc_sm.open_edges),
                        "score_total": float(_sc_sm.total_score),
                        "production_ready": bool(m_res.get("production_ready", False)),
                        "verdict": str(m_res.get("verdict_4state", "PREVIEW")),
                    })
                mm.purge_vram_orphans()
                gc.collect()
        finally:
            if props is not None:
                try:
                    props.wizard_part_count = saved_wpc
                except Exception:
                    pass

    sha_after = ckme._fast_source_sha256(source)
    assert sha_before == sha_after, "CRITICAL: Source mutated during smart connector split!"

    elapsed_s = round(time.perf_counter() - t0, 2)
    ready_subs = sum(1 for sm in sub_molds_info if sm.get("production_ready"))
    zero_lock_subs = sum(1 for sm in sub_molds_info if sm.get("locked_count", 1) == 0)
    return {
        "ok": len(part_objs) >= 2,
        "product_collection": prod_cname,
        "unified_molds_collection": unified_cname,
        "product_parts": len(part_objs),
        "floating_dowels": len(dowel_objs),
        "connectors_baked": connectors_baked,
        "connector_type": eff_ctype,
        "open_edges": sum(utils.open_edges(o.data) for o in part_objs + dowel_objs),
        "sub_molds": sub_molds_info,
        "sub_molds_ready": ready_subs,
        "sub_molds_zero_lock": zero_lock_subs,
        "source_sha256_intact": (sha_before == sha_after),
        "elapsed_s": elapsed_s,
        "summary_tr": (
            f"Bağlantılı Bölme ({eff_ctype}): {len(part_objs)} ürün parçası, {connectors_baked} kesit bağlantısı"
            + (f", {len(dowel_objs)} ayrı pim" if dowel_objs else "")
            + (f" | Birleşik Alt-Kalıplar: {len(sub_molds_info)} kalıp (0-Kilit={zero_lock_subs}, Hazır={ready_subs})" if sub_molds_info else "")
            + f" ({elapsed_s:.1f}s)."
        ),
    }
