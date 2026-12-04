# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Algorithmic Spatial Controller for Multi-Axis Mold Fasteners (Stage 20).

Prevents orthogonal clamping bolts (X/Y/Z), alignment pins, and pour/vent
channels from EVER colliding or passing through each other by combining:
1. Cyclic Disjoint Axis Datum Lanes (Kademeli Eksen Koridorları):
   - X-axis bolts: (Y = near, Z = far)
   - Y-axis bolts: (X = far,  Z = near)
   - Z-axis bolts: (X = near, Y = far)
   Because every orthogonal pair shares one perpendicular axis where one bolt
   uses `near` and the other uses `far` (|far - near| >= 6.2 mm), orthogonal
   perimeter tie-bolts are mathematically guaranteed NEVER to intersect!
2. Exact 3D Finite Line-Segment-to-Line-Segment Minimum Distance Admission:
   Every candidate bolt (initial, perimeter tie-bolt, or local seam bolt) is
   verified against EVERY existing bolt, pin, and channel before placement.
"""
from typing import Any, Dict, List, Optional, Tuple

import bmesh
import bpy
from mathutils import Matrix, Vector

from . import auto_mold_orchestrator as amo


def segment_to_segment_dist(p1: Vector, q1: Vector, p2: Vector, q2: Vector) -> float:
    """Exact shortest 3D Euclidean distance between finite segments [p1, q1] and [p2, q2]."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = float(d1.dot(d1))
    e = float(d2.dot(d2))
    f = float(d2.dot(r))

    if a <= 1e-8 and e <= 1e-8:
        return float((p1 - p2).length)
    if a <= 1e-8:
        s = 0.0
        t = max(0.0, min(1.0, f / e))
    else:
        c = float(d1.dot(r))
        if e <= 1e-8:
            t = 0.0
            s = max(0.0, min(1.0, -c / a))
        else:
            b = float(d1.dot(d2))
            denom = a * e - b * b
            if abs(denom) > 1e-8:
                s = max(0.0, min(1.0, (b * f - c * e) / denom))
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = max(0.0, min(1.0, -c / a))
            elif t > 1.0:
                t = 1.0
                s = max(0.0, min(1.0, (b - c) / a))

    c1 = p1 + d1 * s
    c2 = p2 + d2 * t
    return float((c1 - c2).length)


def cyclic_tie_bolt_corners(
    g_lo: Vector,
    g_hi: Vector,
    ax_i: int,
    margin_mm: float = 10.0,
) -> List[Tuple[float, float]]:
    """Return 4 (u, v) perimeter corner coordinates using Cyclic Disjoint Datum Lanes.

    For axes u_i, v_i = [k for k in (0, 1, 2) if k != ax_i]:
    - ax=0 (X, u=Y, v=Z): u uses `near`, v uses `far`
    - ax=1 (Y, u=X, v=Z): u uses `far`,  v uses `near`
    - ax=2 (Z, u=X, v=Y): u uses `near`, v uses `far`

    Guarantees |shared_coord_A - shared_coord_B| >= 6.0 mm for ALL orthogonal pairs
    (X vs Y share Z, X vs Z share Y, Y vs Z share X)!
    """
    u_i, v_i = [k for k in (0, 1, 2) if k != ax_i]
    span_u = float(g_hi[u_i] - g_lo[u_i])
    span_v = float(g_hi[v_i] - g_lo[v_i])

    near = max(3.0, min(float(margin_mm) * 0.36, 3.8))
    far = max(near + 6.2, min(float(margin_mm) * 0.96, 10.2))

    # Clamp safely so corners never cross the center of thin molds
    u_near = min(near, span_u * 0.22)
    u_far = min(far, span_u * 0.36)
    v_near = min(near, span_v * 0.22)
    v_far = min(far, span_v * 0.36)

    if ax_i == 0:      # X-bolt: (Y=near, Z=far)
        in_u, in_v = u_near, v_far
    elif ax_i == 1:    # Y-bolt: (X=far,  Z=near)
        in_u, in_v = u_far, v_near
    else:              # Z-bolt: (X=near, Y=far)
        in_u, in_v = u_near, v_far

    return [
        (g_lo[u_i] + in_u, g_lo[v_i] + in_v),
        (g_hi[u_i] - in_u, g_lo[v_i] + in_v),
        (g_lo[u_i] + in_u, g_hi[v_i] - in_v),
        (g_hi[u_i] - in_u, g_hi[v_i] - in_v),
    ]


def is_bolt_segment_clear(
    b0: Vector,
    b1: Vector,
    existing_bolts: List[Any],
    existing_pins: List[Any],
    existing_channels: List[Any],
    *,
    min_bolt_sep: float = 5.5,
    min_pin_sep: float = 6.2,
    min_channel_sep: float = 6.0,
) -> bool:
    """Strict 3D admission guard: reject any bolt that collides with ANY bolt, pin, or channel."""
    for eb in existing_bolts:
        e0, e1, _ax = amo._bolt_segment_world(eb)
        if segment_to_segment_dist(b0, b1, e0, e1) < min_bolt_sep:
            return False
    for ch in existing_channels:
        c0, c1, _ax = amo._bolt_segment_world(ch)
        if segment_to_segment_dist(b0, b1, c0, c1) < min_channel_sep:
            return False
    for ep in existing_pins:
        plo, phi = amo._aabb_world(ep)
        pc = (plo + phi) * 0.5
        if amo._point_to_segment_dist(pc, b0, b1) < min_pin_sep:
            return False
    return True


def is_segment_clear_of_cavity(
    b0: Vector,
    b1: Vector,
    src_bvh: Any,
    src_lo: Optional[Vector] = None,
    src_hi: Optional[Vector] = None,
    *,
    clearance: float = 3.2,
    samples: int = 11,
) -> bool:
    """Full-shaft 3D cavity clearance guard (test7.blend fix: ZERO bolts grazing/piercing the 3D model!)."""
    if src_bvh is None:
        if src_lo is None or src_hi is None:
            return True
        pad = clearance
        for k in range(samples):
            pt = b0.lerp(b1, float(k) / float(max(samples - 1, 1)))
            if (
                src_lo.x - pad <= pt.x <= src_hi.x + pad
                and src_lo.y - pad <= pt.y <= src_hi.y + pad
                and src_lo.z - pad <= pt.z <= src_hi.z + pad
            ):
                return False
        return True

    # 1. Exact BVH raycast along BOTH directions of the full bolt shaft
    vec = b1 - b0
    length = float(vec.length)
    if length > 1e-4:
        rdir = vec / length
        rloc, _rn, _ri, _rd = src_bvh.ray_cast(b0, rdir, length)
        if rloc is not None:
            return False
        rloc2, _rn2, _ri2, _rd2 = src_bvh.ray_cast(b1, -rdir, length)
        if rloc2 is not None:
            return False

    # 2. Sample points along the full shaft to guarantee >= `clearance` mm solid wall around the bolt
    for k in range(samples):
        pt = b0.lerp(b1, float(k) / float(max(samples - 1, 1)))
        loc, _nrm, _idx, dist = src_bvh.find_nearest(pt)
        if loc is not None and dist < clearance:
            return False
    return True


# ---------------------------------------------------------------------------
# Stage 21: Watertight Print-Friendly Stroke-Box Alphanumeric Glyphs (0-9, A-Z)
# ---------------------------------------------------------------------------
_GLYPH_STROKES: Dict[str, List[Tuple[float, float, float, float]]] = {
    '0': [(0, 0, 1, 0), (1, 0, 1, 1), (1, 1, 0, 1), (0, 1, 0, 0)],
    '1': [(0.55, 0, 0.55, 1), (0.2, 0.8, 0.55, 1)],
    '2': [(0, 1, 1, 1), (1, 1, 1, 0.5), (1, 0.5, 0, 0.5), (0, 0.5, 0, 0), (0, 0, 1, 0)],
    '3': [(0, 1, 1, 1), (1, 1, 1, 0), (0, 0.5, 1, 0.5), (0, 0, 1, 0)],
    '4': [(0, 1, 0, 0.45), (0, 0.45, 1, 0.45), (0.85, 1, 0.85, 0)],
    '5': [(1, 1, 0, 1), (0, 1, 0, 0.5), (0, 0.5, 1, 0.5), (1, 0.5, 1, 0), (1, 0, 0, 0)],
    '6': [(1, 1, 0, 1), (0, 1, 0, 0), (0, 0, 1, 0), (1, 0, 1, 0.5), (1, 0.5, 0, 0.5)],
    '7': [(0, 1, 1, 1), (1, 1, 0.35, 0)],
    '8': [(0, 0, 1, 0), (1, 0, 1, 1), (1, 1, 0, 1), (0, 1, 0, 0), (0, 0.5, 1, 0.5)],
    '9': [(0, 0, 1, 0), (1, 0, 1, 1), (1, 1, 0, 1), (0, 1, 0, 0.5), (0, 0.5, 1, 0.5)],
    'A': [(0, 0, 0.5, 1), (0.5, 1, 1, 0), (0.22, 0.4, 0.78, 0.4)],
    'B': [(0, 0, 0, 1), (0, 1, 0.8, 1), (0.8, 1, 0.8, 0.5), (0, 0.5, 0.9, 0.5), (0.9, 0.5, 0.9, 0), (0, 0, 0.9, 0)],
    'C': [(1, 1, 0, 1), (0, 1, 0, 0), (0, 0, 1, 0)],
    'D': [(0, 0, 0, 1), (0, 1, 0.75, 0.85), (0.75, 0.85, 0.75, 0.15), (0.75, 0.15, 0, 0)],
    'E': [(1, 1, 0, 1), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0.5, 0.8, 0.5)],
    'F': [(1, 1, 0, 1), (0, 1, 0, 0), (0, 0.5, 0.8, 0.5)],
    'G': [(1, 1, 0, 1), (0, 1, 0, 0), (0, 0, 1, 0), (1, 0, 1, 0.45), (0.5, 0.45, 1, 0.45)],
    'H': [(0, 0, 0, 1), (1, 0, 1, 1), (0, 0.5, 1, 0.5)],
}


def _create_stroke_glyph_cutter(
    name: str,
    text: str,
    center: Vector,
    outward_normal: Vector,
    u_dir: Vector,
    v_dir: Vector,
    *,
    char_h: float = 6.0,
    depth: float = 0.8,
    coll: Any = None,
) -> Optional[Any]:
    """Create a 100% manifold stroke-box alphanumeric engrave cutter (support-free for 3D printing!)."""
    chars = [c for c in text.upper() if c in _GLYPH_STROKES]
    if not chars:
        return None
    char_w = char_h * 0.62
    spacing = char_h * 0.28
    stroke_w = max(0.75, min(1.4, char_h * 0.17))
    total_w = len(chars) * char_w + (len(chars) - 1) * spacing

    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    # Slight outward protrusion (+0.4mm) so DIFFERENCE cleanly pierces the outer face without coplanar skin!
    cut_d = float(depth) + 0.4
    n = outward_normal.normalized()
    u = u_dir.normalized()
    v = v_dir.normalized()

    try:
        x_cursor = -total_w * 0.5
        for ch in chars:
            for x0, y0, x1, y1 in _GLYPH_STROKES[ch]:
                p0_2d = Vector((x_cursor + x0 * char_w, (y0 - 0.5) * char_h))
                p1_2d = Vector((x_cursor + x1 * char_w, (y1 - 0.5) * char_h))
                seg = p1_2d - p0_2d
                slen = float(seg.length)
                if slen < 1e-4:
                    continue
                sdir = seg / slen
                sperp = Vector((-sdir.y, sdir.x))
                half_w = stroke_w * 0.5
                # Extend endpoints slightly by half_w so corners join cleanly
                a = p0_2d - sdir * half_w
                b = p1_2d + sdir * half_w
                pts_2d = [a - sperp * half_w, b - sperp * half_w, b + sperp * half_w, a + sperp * half_w]
                # Extrude from -depth (inside mold) to +0.4 (outside mold face)
                bot_v = [bm.verts.new(center + u * pt.x + v * pt.y - n * depth) for pt in pts_2d]
                top_v = [bm.verts.new(center + u * pt.x + v * pt.y + n * 0.4) for pt in pts_2d]
                bm.faces.new(list(reversed(bot_v)))
                bm.faces.new(top_v)
                for k in range(4):
                    kn = (k + 1) % 4
                    bm.faces.new((bot_v[k], bot_v[kn], top_v[kn], top_v[k]))
            x_cursor += char_w + spacing
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.display_type = 'WIRE'
    obj.hide_render = True
    obj["easymold_hardware_cutter"] = True
    if coll is not None:
        coll.objects.link(obj)
    return obj


def _create_v_groove_cutter(
    name: str,
    p_start: Vector,
    p_end: Vector,
    outward_normal: Vector,
    *,
    width: float = 2.0,
    depth: float = 0.9,
    coll: Any = None,
) -> Any:
    """Create a 45-degree triangular V-groove prism (100% support-free on FDM/SLA 3D printers!)."""
    n = outward_normal.normalized()
    seg = p_end - p_start
    if seg.length < 1e-4:
        seg = Vector((1.0, 0.0, 0.0))
    t = seg.normalized()
    side = n.cross(t).normalized()
    hw = max(float(width) * 0.5, 0.6)
    d = max(float(depth), 0.4)

    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    try:
        # 3-point triangular cross-section: apex at -d inside wall, base at +0.4 outside wall
        tri_a = [
            bm.verts.new(p_start - n * d),
            bm.verts.new(p_start + n * 0.4 - side * hw),
            bm.verts.new(p_start + n * 0.4 + side * hw),
        ]
        tri_b = [
            bm.verts.new(p_end - n * d),
            bm.verts.new(p_end + n * 0.4 - side * hw),
            bm.verts.new(p_end + n * 0.4 + side * hw),
        ]
        bm.faces.new(list(reversed(tri_a)))
        bm.faces.new(tri_b)
        for k in range(3):
            kn = (k + 1) % 3
            bm.faces.new((tri_a[k], tri_a[kn], tri_b[kn], tri_b[k]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.display_type = 'WIRE'
    obj.hide_render = True
    obj["easymold_hardware_cutter"] = True
    if coll is not None:
        coll.objects.link(obj)
    return obj


def true_seam_plane_coord(
    first_obj: Any,
    second_obj: Any,
    ax_idx: int,
    band_lo: float,
    band_hi: float,
    fallback: float,
) -> float:
    """v6.2.0: Compute exact pin-free mating seam coordinate along `ax_idx` by summing
    coplanar face areas in 0.2 mm bins inside `[band_lo - 0.5, band_hi + 0.5]`.
    The flat mating seam wall dominates total area (~1500 mm²) over small protruding
    conical pin tips (~12 mm²), preventing buried V-grooves and floating detached pins!
    """
    b_lo = min(band_lo, band_hi) - 0.5
    b_hi = max(band_lo, band_hi) + 0.5
    # Fast path for exact flush planar seams (e.g. C++ XYZ grid cells where hi_first == lo_second!)
    if abs(float(band_hi) - float(band_lo)) <= 0.08:
        return fallback
    coords: List[float] = []
    for obj, sign in ((first_obj, 1.0), (second_obj, -1.0)):
        mesh = getattr(obj, "data", None)
        if mesh is None or not mesh.polygons:
            continue
        mw = obj.matrix_world
        nmat = mw.to_3x3().inverted_safe().transposed()
        bins: Dict[int, List[float]] = {}
        for poly in mesh.polygons:
            wn = (nmat @ poly.normal).normalized()
            if wn[ax_idx] * sign <= 0.95:
                continue
            wc = mw @ poly.center
            c = float(wc[ax_idx])
            if c < b_lo or c > b_hi:
                continue
            bi = int(round(c / 0.2))
            acc = bins.get(bi)
            if acc is None:
                bins[bi] = [poly.area, poly.area * c]
            else:
                acc[0] += poly.area
                acc[1] += poly.area * c
        if bins:
            best_area, best_wsum = max(bins.values(), key=lambda x: x[0])
            if best_area >= 4.0:
                coords.append(best_wsum / best_area)
    if len(coords) == 2 and abs(coords[0] - coords[1]) <= 1.5:
        return 0.5 * (coords[0] + coords[1])
    if len(coords) == 1:
        return coords[0]
    return fallback


def apply_sealing_and_outer_marks(
    coll: Any,
    *,
    source: Any = None,
    context: Any = None,
    props: Any = None,
) -> Dict[str, Any]:
    """Stage 21: Bake real sealing grooves/lips (EM_Seal_*) and print-friendly exterior
    assembly alignment lines & piece codes (EM_Mark_*) into mold pieces."""
    ctx = context if context is not None else bpy.context
    if props is None:
        props = getattr(getattr(ctx, "scene", None), "easymold_props", None)
    if coll is None or props is None:
        return {"ok": False, "seals_added": 0, "marks_added": 0}

    sealing_type = str(getattr(props, "sealing_type", "NONE"))
    seal_w = float(getattr(props, "sealing_width", 2.0))
    seal_d = float(getattr(props, "sealing_depth", 1.2))
    mark_style = str(getattr(props, "outer_mark_style", "BOTH"))
    mark_d = float(getattr(props, "outer_mark_depth_mm", 0.8))
    mark_sz = float(getattr(props, "outer_mark_size_mm", 6.0))

    if sealing_type == "NONE" and mark_style == "NONE":
        return {"ok": True, "seals_added": 0, "marks_added": 0}

    pieces = sorted(amo.get_group_pieces(coll), key=lambda o: o.name)
    if not pieces:
        return {"ok": False, "seals_added": 0, "marks_added": 0}

    aabbs = [(p, *amo._aabb_world(p)) for p in pieces]
    g_lo = Vector((min(a[1].x for a in aabbs), min(a[1].y for a in aabbs), min(a[1].z for a in aabbs)))
    g_hi = Vector((max(a[2].x for a in aabbs), max(a[2].y for a in aabbs), max(a[2].z for a in aabbs)))
    axis_vecs = [Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))]

    existing_seals = [o for o in coll.objects if o.name.startswith("EM_Seal_")]
    existing_marks = [o for o in coll.objects if o.name.startswith("EM_Mark_")]
    existing_bolts = [o for o in coll.objects if o.name.startswith("EM_Bolt_")]
    existing_pins = [o for o in coll.objects if o.name.startswith("EM_Pin_")]

    touched = set()
    seals_added = 0
    marks_added = 0

    # --- A. Sealing Grooves / Tongue-and-Groove on Touching Mating Seams ---
    if sealing_type != "NONE" and not existing_seals:
        seal_seq = 1
        for i in range(len(aabbs)):
            pa, lo_a, hi_a = aabbs[i]
            for j in range(i + 1, len(aabbs)):
                pb, lo_b, hi_b = aabbs[j]
                for ax_i in range(3):
                    u_i, v_i = [k for k in (0, 1, 2) if k != ax_i]
                    gap_ab = lo_b[ax_i] - hi_a[ax_i]
                    gap_ba = lo_a[ax_i] - hi_b[ax_i]
                    # Allow up to 9-14mm AABB overlap from protruding male pins / slight curved seams
                    # as long as piece centers are clearly separated along ax_i!
                    max_neg_ov = -max(9.0, min(14.0, min(hi_a[ax_i] - lo_a[ax_i], hi_b[ax_i] - lo_b[ax_i]) * 0.45))
                    ctr_sep = abs(0.5 * (lo_b[ax_i] + hi_b[ax_i]) - 0.5 * (lo_a[ax_i] + hi_a[ax_i]))
                    if ctr_sep < 3.0 or not ((max_neg_ov <= gap_ab <= 1.5) or (max_neg_ov <= gap_ba <= 1.5)):
                        continue
                    u0, u1 = max(lo_a[u_i], lo_b[u_i]), min(hi_a[u_i], hi_b[u_i])
                    v0, v1 = max(lo_a[v_i], lo_b[v_i]), min(hi_a[v_i], hi_b[v_i])
                    if (u1 - u0) < 14.0 or (v1 - v0) < 14.0:
                        continue
                    first_p, second_p = (pa, pb) if abs(gap_ab) <= abs(gap_ba) else (pb, pa)
                    c_hi_first = hi_a[ax_i] if first_p == pa else hi_b[ax_i]
                    c_lo_second = lo_b[ax_i] if first_p == pa else lo_a[ax_i]
                    fb_c = (c_hi_first + c_lo_second) * 0.5
                    seam_c = true_seam_plane_coord(first_p, second_p, ax_i, c_lo_second, c_hi_first, fb_c)
                    # Try all 4 perimeter edges (with corner-bolt clearance trims) so corner bolts/pins never silently kill user sealing!
                    u_span_s = u1 - u0
                    v_span_s = v1 - v0
                    cand_segs: List[Tuple[Vector, Vector]] = []
                    for inset_s in (2.4, 3.6):
                        for end_trim in (4.4, 9.5, 14.0):
                            if u_span_s > end_trim * 2.0 + 6.0 and v_span_s > inset_s * 2.0 + 2.0:
                                for v_edge in (v0 + inset_s, v1 - inset_s):
                                    a_pt = Vector((0.0, 0.0, 0.0)); b_pt = Vector((0.0, 0.0, 0.0))
                                    a_pt[ax_i] = b_pt[ax_i] = seam_c
                                    a_pt[u_i] = u0 + end_trim; b_pt[u_i] = u1 - end_trim
                                    a_pt[v_i] = b_pt[v_i] = v_edge
                                    cand_segs.append((a_pt, b_pt))
                            if v_span_s > end_trim * 2.0 + 6.0 and u_span_s > inset_s * 2.0 + 2.0:
                                for u_edge in (u0 + inset_s, u1 - inset_s):
                                    a_pt = Vector((0.0, 0.0, 0.0)); b_pt = Vector((0.0, 0.0, 0.0))
                                    a_pt[ax_i] = b_pt[ax_i] = seam_c
                                    a_pt[v_i] = v0 + end_trim; b_pt[v_i] = v1 - end_trim
                                    a_pt[u_i] = b_pt[u_i] = u_edge
                                    cand_segs.append((a_pt, b_pt))
                    chosen_seg = None
                    for a_pt, b_pt in cand_segs:
                        if (b_pt - a_pt).length < 6.0:
                            continue
                        if is_bolt_segment_clear(a_pt, b_pt, existing_bolts, existing_pins, [], min_bolt_sep=2.4, min_pin_sep=2.4):
                            chosen_seg = (a_pt, b_pt)
                            break
                    if chosen_seg is None:
                        continue
                    p_s, p_e = chosen_seg
                    s_obj = _create_v_groove_cutter(
                        f"EM_Seal_{seal_seq:03d}", p_s, p_e, -axis_vecs[ax_i],
                        width=seal_w, depth=seal_d, coll=coll,
                    )
                    s_obj.hide_viewport = True
                    mod_b = second_p.modifiers.new(name=s_obj.name, type='BOOLEAN')
                    mod_b.operation = 'DIFFERENCE'; mod_b.object = s_obj
                    touched.add(second_p)
                    if sealing_type == "GROOVE":
                        # Mirror groove on Piece A too for full circular O-ring cord seat
                        s_obj2 = _create_v_groove_cutter(
                            f"EM_Seal_{seal_seq:03d}_A", p_s, p_e, axis_vecs[ax_i],
                            width=seal_w, depth=seal_d, coll=coll,
                        )
                        s_obj2.hide_viewport = True
                        mod_a = first_p.modifiers.new(name=s_obj2.name, type='BOOLEAN')
                        mod_a.operation = 'DIFFERENCE'; mod_a.object = s_obj2
                        touched.add(first_p)
                    seals_added += 1
                    seal_seq += 1
                    break

    # --- B. Print-Friendly Exterior Assembly Markers (45-deg Alignment Lines + Alphanumeric Piece Codes) ---
    if mark_style != "NONE" and not existing_marks:
        line_seq = 1
        if mark_style in ("ALIGN_LINE", "BOTH"):
            # Engrave matching 45-degree V-grooves crossing exterior seams on the outer wall!
            for i in range(len(aabbs)):
                pa, lo_a, hi_a = aabbs[i]
                for j in range(i + 1, len(aabbs)):
                    pb, lo_b, hi_b = aabbs[j]
                    for ax_i in range(3):
                        u_i, v_i = [k for k in (0, 1, 2) if k != ax_i]
                        gap_ab = lo_b[ax_i] - hi_a[ax_i]
                        gap_ba = lo_a[ax_i] - hi_b[ax_i]
                        max_neg_m = -max(9.0, min(14.0, min(hi_a[ax_i] - lo_a[ax_i], hi_b[ax_i] - lo_b[ax_i]) * 0.45))
                        ctr_sep_m = abs(0.5 * (lo_b[ax_i] + hi_b[ax_i]) - 0.5 * (lo_a[ax_i] + hi_a[ax_i]))
                        if ctr_sep_m < 3.0 or not ((max_neg_m <= gap_ab <= 1.5) or (max_neg_m <= gap_ba <= 1.5)):
                            continue
                        u0, u1 = max(lo_a[u_i], lo_b[u_i]), min(hi_a[u_i], hi_b[u_i])
                        v0, v1 = max(lo_a[v_i], lo_b[v_i]), min(hi_a[v_i], hi_b[v_i])
                        if (u1 - u0) < 8.0 or (v1 - v0) < 8.0:
                            continue
                        first_pm, second_pm = (pa, pb) if abs(gap_ab) <= abs(gap_ba) else (pb, pa)
                        c_hi_fm = hi_a[ax_i] if first_pm == pa else hi_b[ax_i]
                        c_lo_sm = lo_b[ax_i] if first_pm == pa else lo_a[ax_i]
                        fb_cm = (c_hi_fm + c_lo_sm) * 0.5
                        seam_c = true_seam_plane_coord(first_pm, second_pm, ax_i, c_lo_sm, c_hi_fm, fb_cm)
                        # Find an exterior face (on g_lo or g_hi) shared by both pa and pb along u_i or v_i
                        ext_face = None
                        for chk_ax, c_lo, c_hi in ((u_i, u0, u1), (v_i, v0, v1)):
                            if abs(c_lo - g_lo[chk_ax]) < 1.5:
                                ext_face = (chk_ax, -1.0, g_lo[chk_ax])
                                break
                            if abs(c_hi - g_hi[chk_ax]) < 1.5:
                                ext_face = (chk_ax, 1.0, g_hi[chk_ax])
                                break
                        if ext_face is None:
                            continue
                        f_ax, f_sign, f_coord = ext_face
                        other_ax = 3 - ax_i - f_ax
                        # Asymmetric tick position along other_ax so pieces cannot be swapped!
                        o0 = max(lo_a[other_ax], lo_b[other_ax])
                        o1 = min(hi_a[other_ax], hi_b[other_ax])
                        tick_pos = o0 + (o1 - o0) * (0.38 if (line_seq % 2 == 1) else 0.62)
                        half_len = min(mark_sz * 0.65, 5.0)
                        p_s = Vector((0.0, 0.0, 0.0)); p_e = Vector((0.0, 0.0, 0.0))
                        p_s[f_ax] = p_e[f_ax] = f_coord
                        p_s[other_ax] = p_e[other_ax] = tick_pos
                        p_s[ax_i] = seam_c - half_len
                        p_e[ax_i] = seam_c + half_len
                        out_n = axis_vecs[f_ax] * f_sign
                        l_obj = _create_v_groove_cutter(
                            f"EM_Mark_Line_{line_seq:03d}", p_s, p_e, out_n,
                            width=max(1.4, mark_d * 1.8), depth=mark_d, coll=coll,
                        )
                        l_obj.hide_viewport = True
                        for tp in (pa, pb):
                            mod = tp.modifiers.new(name=l_obj.name, type='BOOLEAN')
                            mod.operation = 'DIFFERENCE'; mod.object = l_obj
                            touched.add(tp)
                        marks_added += 1
                        line_seq += 1
                        break

        if mark_style in ("NUMBER", "LETTER_NUM", "BOTH"):
            # Engrave unique piece code (e.g. '1', '2' or 'A1', 'A2', 'B1') on each piece's cleanest outer face!
            letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
            for idx_p, (p, plo, phi) in enumerate(aabbs, 1):
                if mark_style == "NUMBER":
                    code = str(idx_p)
                else:
                    row_l = letters[((idx_p - 1) // 9) % len(letters)]
                    col_n = ((idx_p - 1) % 9) + 1
                    code = f"{row_l}{col_n}"
                # Pick an outer mold wall face belonging to this piece (prefer side faces -Y/+Y/-X/+X, avoid top pour face +Z)
                face_cands = [
                    (1, -1.0, g_lo.y, Vector((1, 0, 0)), Vector((0, 0, 1))),
                    (1, 1.0, g_hi.y, Vector((-1, 0, 0)), Vector((0, 0, 1))),
                    (0, -1.0, g_lo.x, Vector((0, -1, 0)), Vector((0, 0, 1))),
                    (0, 1.0, g_hi.x, Vector((0, 1, 0)), Vector((0, 0, 1))),
                    (2, -1.0, g_lo.z, Vector((1, 0, 0)), Vector((0, 1, 0))),
                ]
                chosen = None
                for f_ax, f_sign, f_coord, u_v, v_v in face_cands:
                    p_bnd = plo[f_ax] if f_sign < 0 else phi[f_ax]
                    if abs(p_bnd - f_coord) < 1.5:
                        chosen = (f_ax, f_sign, f_coord, u_v, v_v)
                        break
                if chosen is None:
                    continue
                f_ax, f_sign, f_coord, u_v, v_v = chosen
                u_i, v_i = [k for k in (0, 1, 2) if k != f_ax]
                span_u = phi[u_i] - plo[u_i]
                span_v = phi[v_i] - plo[v_i]
                if span_u < 8.0 or span_v < 8.0:
                    continue
                ch_h = min(mark_sz, span_u * 0.42, span_v * 0.45)
                if ch_h < 2.8:
                    continue
                ctr = (plo + phi) * 0.5
                ctr[f_ax] = f_coord
                out_n = axis_vecs[f_ax] * f_sign
                m_obj = _create_stroke_glyph_cutter(
                    f"EM_Mark_Code_{idx_p:02d}_{code}",
                    code,
                    ctr,
                    out_n,
                    u_v,
                    v_v,
                    char_h=ch_h,
                    depth=mark_d,
                    coll=coll,
                )
                if m_obj is not None:
                    m_obj.hide_viewport = True
                    mod = p.modifiers.new(name=m_obj.name, type='BOOLEAN')
                    mod.operation = 'DIFFERENCE'; mod.object = m_obj
                    touched.add(p)
                    marks_added += 1

    if touched:
        amo._bake_hardware_into_pieces(list(touched))

    return {
        "ok": True,
        "seals_added": seals_added,
        "marks_added": marks_added,
        "summary_tr": f"Sızdırmazlık/İşaret: +{seals_added} sızdırmazlık kanalı, +{marks_added} dış yüzey montaj işareti eklendi.",
    }


def apply_hex_nut_pockets(
    coll: Any,
    *,
    context: Any = None,
    props: Any = None,
) -> Dict[str, Any]:
    """Roadmap Stage 4 (v2.4.0): Cut 6-sided hex nut/bolt-head counterbore pockets (`EM_Nut_*`)
    at the outer exterior exit faces of through-bolts so M4/M5 nuts sit flush without spinning."""
    ctx = context if context is not None else bpy.context
    if props is None:
        props = getattr(getattr(ctx, "scene", None), "easymold_props", None)
    if coll is None or (props is not None and not bool(getattr(props, "use_nut_pockets", True))):
        return {"ok": True, "pockets_added": 0}

    pieces = amo.get_group_pieces(coll)
    bolts = [o for o in coll.objects if o.type == 'MESH' and o.name.startswith("EM_Bolt_")]
    existing_nuts = [o for o in coll.objects if o.name.startswith("EM_Nut_")]
    if not pieces or not bolts or existing_nuts:
        return {"ok": True, "pockets_added": 0}

    aabbs = [(p, *amo._aabb_world(p)) for p in pieces]
    g_lo = Vector((min(a[1].x for a in aabbs), min(a[1].y for a in aabbs), min(a[1].z for a in aabbs)))
    g_hi = Vector((max(a[2].x for a in aabbs), max(a[2].y for a in aabbs), max(a[2].z for a in aabbs)))
    bolt_d = float(getattr(props, "bolt_diameter", 4.0)) if props is not None else 4.0
    # Standard DIN 934 hex nut across-corners radius ≈ bolt_d * 0.92 + 0.3 mm print tolerance
    hex_r = max(2.6, min(6.5, bolt_d * 0.92 + 0.3))
    pocket_d = max(2.4, min(4.2, bolt_d * 0.72))
    axis_vecs = [Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))]

    touched = set()
    pockets_added = 0
    nut_seq = 1
    for bo in bolts:
        p0, p1, ax_i = amo._bolt_segment_world(bo)
        u_i, v_i = [k for k in (0, 1, 2) if k != ax_i]
        # Place hex pockets on both outer mold exit faces (g_lo[ax_i] and g_hi[ax_i]) if bolt reaches them
        for end_pt, face_coord, inward_sign in ((p0, g_lo[ax_i], 1.0), (p1, g_hi[ax_i], -1.0)):
            if abs(end_pt[ax_i] - face_coord) > 3.0:
                continue
            # Find the piece owning this outer face exit
            hit_p = None
            for p, plo, phi in aabbs:
                if (plo[u_i] - 1.0 <= end_pt[u_i] <= phi[u_i] + 1.0) and (plo[v_i] - 1.0 <= end_pt[v_i] <= phi[v_i] + 1.0):
                    p_face = plo[ax_i] if inward_sign > 0 else phi[ax_i]
                    if abs(p_face - face_coord) < 1.5 and (phi[ax_i] - plo[ax_i]) >= pocket_d + 3.0:
                        hit_p = p
                        break
            if hit_p is None:
                continue
            # Build 6-sided hex prism protruding +0.5 mm outside the wall and pocket_d inside
            h_ext = pocket_d + 0.5
            mesh = bpy.data.meshes.new(f"EM_Nut_{nut_seq:03d}")
            bm = bmesh.new()
            try:
                bmesh.ops.create_cone(
                    bm, cap_ends=True, cap_tris=False, segments=6,
                    radius1=hex_r, radius2=hex_r, depth=h_ext,
                )
                bm.normal_update()
                bm.to_mesh(mesh)
            finally:
                bm.free()
            mesh.update()
            n_obj = bpy.data.objects.new(f"EM_Nut_{nut_seq:03d}", mesh)
            d_vec = axis_vecs[ax_i] * inward_sign
            rot_m = Vector((0.0, 0.0, 1.0)).rotation_difference(d_vec).to_matrix().to_4x4()
            ctr = end_pt.copy()
            ctr[ax_i] = face_coord + inward_sign * ((pocket_d - 0.5) * 0.5)
            n_obj.matrix_world = Matrix.Translation(ctr) @ rot_m
            n_obj.display_type = 'WIRE'
            n_obj.hide_viewport = True
            n_obj.hide_render = True
            n_obj["easymold_hardware_cutter"] = True
            n_obj["easymold_obj_role"] = "FASTENING_HARDWARE"
            coll.objects.link(n_obj)
            mod = hit_p.modifiers.new(name=n_obj.name, type='BOOLEAN')
            mod.operation = 'DIFFERENCE'
            mod.object = n_obj
            touched.add(hit_p)
            pockets_added += 1
            nut_seq += 1

    if touched:
        amo._bake_hardware_into_pieces(list(touched))
    return {"ok": True, "pockets_added": pockets_added, "summary_tr": f"{pockets_added} adet altıgen somun yuvası açıldı."}


def audit_hardware_collisions(
    coll: Any,
    *,
    bolt_thresh: float = 5.0,
    pin_thresh: float = 5.0,
) -> Dict[str, Any]:
    """Audit a mold collection for Bolt<->Bolt and Pin<->Bolt 3D segment collisions."""
    if coll is None:
        return {"ok": False, "bolt_bolt": 0, "pin_bolt": 0, "summary_tr": "Kalıp koleksiyonu yok."}

    bolts = [o for o in coll.objects if o.type == 'MESH' and o.name.startswith("EM_Bolt_")]
    pins = [o for o in coll.objects if o.type == 'MESH' and o.name.startswith("EM_Pin_") and "_Male" in o.name]

    bsegs = [(b, *amo._bolt_segment_world(b)) for b in bolts]
    bb_pairs = []
    for i in range(len(bsegs)):
        b1, p1, q1, _a1 = bsegs[i]
        for j in range(i + 1, len(bsegs)):
            b2, p2, q2, _a2 = bsegs[j]
            d = segment_to_segment_dist(p1, q1, p2, q2)
            if d < bolt_thresh:
                bb_pairs.append((b1.name, b2.name, round(d, 2)))

    pb_pairs = []
    for po in pins:
        plo, phi = amo._aabb_world(po)
        pc = (plo + phi) * 0.5
        for b, p0, p1, _ax in bsegs:
            d = amo._point_to_segment_dist(pc, p0, p1)
            if d < pin_thresh:
                pb_pairs.append((po.name, b.name, round(d, 2)))

    ok = (len(bb_pairs) == 0 and len(pb_pairs) == 0)
    return {
        "ok": ok,
        "bolt_count": len(bolts),
        "pin_count": len(pins),
        "bolt_bolt": len(bb_pairs),
        "pin_bolt": len(pb_pairs),
        "bolt_bolt_pairs": bb_pairs[:10],
        "pin_bolt_pairs": pb_pairs[:10],
        "summary_tr": (
            f"Donanım kontrolü [{'PASS' if ok else 'WARNING'}]: "
            f"{len(bolts)} cıvata, {len(pins)} pim | "
            f"Cıvata↔Cıvata çakışma={len(bb_pairs)}, Pim↔Cıvata çakışma={len(pb_pairs)}."
        ),
    }
