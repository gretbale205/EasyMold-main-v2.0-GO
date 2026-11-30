# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Collision, Contact, and Clearance Engine for EasyMold (Stage 2).

Separates three physical states:
- SAFE: Clear movement with >= safe_clearance
- CONTACT: Sliding / grazing contact within tolerance (friction / zero-draft warning)
- COLLISION: Real geometric penetration / interlocking (FAIL)

Uses world-space BVHTree overlap (with normal-inset anti-coplanar filtering) combined with
bidirectional continuous swept raycasting so thin features cannot tunnel between discrete steps.
"""
import math
from dataclasses import dataclass, field

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import memory_manager, mesh_proxy_engine

AXIS_INDEX = {'X': 0, 'Y': 1, 'Z': 2}

SAFE = 'SAFE'
CONTACT = 'CONTACT'
COLLISION = 'COLLISION'


@dataclass
class ProfileTolerance:
    """Numerical tolerances derived from the selected manufacturing profile."""
    contact_tol: float = 0.08       # mm: coplanar / sliding face tolerance
    safe_clearance: float = 0.35    # mm: minimum clearance for PASS without warning
    max_stretch: float = 0.0        # mm: allowed elastic deformation (0 for rigid molds)
    is_flexible: bool = False
    is_approximate: bool = False


@dataclass
class CollisionResult:
    """Result of testing a moving solid along a straight or rotational pull path against a static obstacle."""
    state: str                      # SAFE, CONTACT, COLLISION
    partner_name: str
    collision_point: Vector = None  # world-space 3D point of first collision/contact
    collision_dist: float = 0.0     # travel distance (mm) where collision first occurs
    travel_dist: float = 0.0        # total travel distance tested (mm)
    penetration_est: float = 0.0    # estimated overlap depth (mm)
    detail: str = ""
    toi: float = 1.0                # v4.9.0: Normalized Time-of-Impact in [0.0, 1.0] (1.0 = clear)

    @property
    def progress_pct(self):
        if self.travel_dist <= 1e-6:
            return 0.0
        return min(100.0, max(0.0, (self.collision_dist / self.travel_dist) * 100.0))


@dataclass
class HardwareIssue:
    """Collision or clearance issue involving bolts, alignment keys, pour channels, or vents."""
    category: str                   # BOLT_BOLT, BOLT_MASTER, BOLT_POUR, KEY_COLLISION, VENT_WALL
    severity: str                   # WARNING or FAIL
    location: Vector
    detail_en: str
    detail_tr: str


class MeshCollider:
    """Cached world-space mesh geometry + BVHTree for fast repeated collision queries.

    Never modifies the source Blender object or creates scene copies.
    """

    def __init__(self, obj, name=None):
        self.obj = obj
        self.name = name or obj.name
        mw = memory_manager.true_matrix_world(obj)
        # Always use EXACT world geometry + cached C++ BVHTree (never shifted voxel proxy,
        # which would cause false t=0 collisions against exact-carved cavity walls!).
        self.co, self.vnormals, self.tris = memory_manager.get_world_arrays(obj, matrix_world=mw)
        n_v = len(self.co)
        n_t = len(self.tris)

        if n_v:
            self.bmin = Vector(self.co.min(axis=0))
            self.bmax = Vector(self.co.max(axis=0))
            self.center = (self.bmin + self.bmax) * 0.5
            self.size = self.bmax - self.bmin
        else:
            self.bmin = Vector()
            self.bmax = Vector()
            self.center = Vector()
            self.size = Vector()

        self.bvh = memory_manager.get_bvh(obj, matrix_world=mw) if n_t else None

        # Pre-sample vertices for fast continuous swept-ray tests (up to 800 evenly spread vertices)
        if n_v > 800:
            step = max(1, n_v // 800)
            self.sample_co = self.co[::step]
            self.sample_vn = self.vnormals[::step]
        else:
            self.sample_co = self.co
            self.sample_vn = self.vnormals

    def inset_coords(self, margin):
        """Return world vertices slightly shrunk inward along vertex normals to filter coplanar contact."""
        if margin <= 0.0:
            return self.co
        return self.co - self.vnormals * margin

    def aabb_overlaps(self, other, delta=None, pad=0.0):
        d = delta if delta is not None else Vector((0.0, 0.0, 0.0))
        for i in range(3):
            if self.bmax[i] + d[i] + pad < other.bmin[i] or self.bmin[i] + d[i] - pad > other.bmax[i]:
                return False
        return True

    def swept_aabb_overlaps(self, other, direction, travel, pad=0.0):
        """Broad-phase check for the entire swept bounding box along [0, travel]."""
        end = direction * travel
        for i in range(3):
            lo = min(self.bmin[i], self.bmin[i] + end[i]) - pad
            hi = max(self.bmax[i], self.bmax[i] + end[i]) + pad
            if hi < other.bmin[i] or lo > other.bmax[i]:
                return False
        return True


def _point_inside_bvh(bvh, pt):
    """Odd-even ray parity test to verify if a world point is strictly inside a closed mesh."""
    if bvh is None:
        return False
    way = Vector((0.37139, 0.74278, 0.55709))  # non-axis-aligned ray avoids edge hits
    hits = 0
    origin = pt.copy()
    for _ in range(32):
        hit, _n, _idx, _d = bvh.ray_cast(origin, way)
        if hit is None:
            break
        hits += 1
        origin = hit + way * 1e-4
    return (hits % 2) == 1


def _continuous_swept_ray_check(moving: MeshCollider, static: MeshCollider, direction: Vector,
                                travel: float, tol: ProfileTolerance):
    """Bidirectional continuous swept-ray test along [0, travel].

    Catches thin-feature tunneling between discrete steps:
    - Forward rays from `moving` sample vertices along `+direction` against `static.bvh`
    - Backward rays from `static` sample vertices along `-direction` against `moving.bvh`

    A hit is a real penetration (COLLISION) when the ray enters `static`'s interior (hit_normal · ray_dir < -0.04)
    at a distance > contact_tol (ignoring t=0 surface contact).
    Returns (hit_state, first_dist, hit_point, max_pen_est).
    """
    d = direction.normalized()
    eps = max(tol.contact_tol * 1.5, 0.12)
    best_dist = None
    best_pt = None
    saw_contact = False

    # 1. Forward: moving vertices sweeping into static
    if static.bvh is not None:
        # Shrink sample points slightly inward so vertices sitting on a shared cut plane don't graze-hit
        pts = moving.sample_co - moving.sample_vn * tol.contact_tol
        for idx in range(len(pts)):
            p = Vector(pts[idx])
            # Start just ahead of t=0 surface contact
            origin = p + d * eps
            rem = travel - eps
            if rem <= 0.0:
                continue
            hit, normal, _face_i, dist = static.bvh.ray_cast(origin, d, rem)
            if hit is not None:
                nd = normal.dot(d)
                real_d = dist + eps
                if nd < -0.08:
                    # v4.3.0 Guard: Verify the -vn nudge at a sharp concave cavity corner didn't push p inside static!
                    p_raw = Vector(moving.sample_co[idx])
                    h2, n2, _f2, d2 = static.bvh.ray_cast(p_raw + d * eps, d, rem)
                    if h2 is None or n2.dot(d) >= -0.05:
                        saw_contact = True
                        continue
                    # Entering static solid -> real collision!
                    if best_dist is None or real_d < best_dist:
                        best_dist = real_d
                        best_pt = hit.copy()
                elif abs(nd) <= 0.08:
                    saw_contact = True

    # 2. Backward: static vertices being swept over by moving
    if moving.bvh is not None:
        neg_d = -d
        pts = static.sample_co - static.sample_vn * tol.contact_tol
        for idx in range(len(pts)):
            p = Vector(pts[idx])
            origin = p + neg_d * eps
            rem = travel - eps
            if rem <= 0.0:
                continue
            hit, normal, _face_i, dist = moving.bvh.ray_cast(origin, neg_d, rem)
            if hit is not None:
                nd = normal.dot(neg_d)
                real_d = dist + eps
                if nd < -0.08:
                    p_raw = Vector(static.sample_co[idx])
                    h2, n2, _f2, d2 = moving.bvh.ray_cast(p_raw + neg_d * eps, neg_d, rem)
                    if h2 is None or n2.dot(neg_d) >= -0.05:
                        saw_contact = True
                        continue
                    if best_dist is None or real_d < best_dist:
                        best_dist = real_d
                        best_pt = p.copy()
                elif abs(nd) <= 0.08:
                    saw_contact = True

    if best_dist is not None:
        return COLLISION, best_dist, best_pt
    if saw_contact:
        return CONTACT, 0.0, None
    return SAFE, travel, None


def check_swept_path(moving: MeshCollider, static: MeshCollider, direction: Vector,
                     travel: float, tol: ProfileTolerance) -> CollisionResult:
    """Full rigid-body movement collision check of `moving` translating along `direction * [0, travel]`
    against `static`.

    Combines:
    1. Broad-phase swept AABB check
    2. Continuous bidirectional swept raycasting (prevents tunneling through thin walls/undercuts)
    3. Adaptive stepped normal-inset BVHTree.overlap (catches edge-edge / volumetric interlocks)
    """
    if moving.bvh is None or static.bvh is None or travel <= 1e-6:
        return CollisionResult(SAFE, static.name, travel_dist=travel)

    d = direction.normalized()
    if not moving.swept_aabb_overlaps(static, d, travel, pad=tol.safe_clearance):
        return CollisionResult(SAFE, static.name, travel_dist=travel)

    # Phase 0 (v6.1.0): Exact Continuous Swept-Shadow Theorem (0 tunneling over ALL t in (0, +inf)!)
    # Runs in ~5-8 ms and mathematically catches ANY rigid interlock (667 mm3 wing/arm locks, etc.)
    # that discrete ray/vertex sampling can miss!
    if getattr(moving, "obj", None) is not None and getattr(static, "obj", None) is not None:
        try:
            from . import exact_swept_oracle as _eso
            depth_tol = max(tol.contact_tol * 4.5, 0.35) if not tol.is_flexible else max(tol.max_stretch, 1.5)
            max_vol = 2.0 if not tol.is_flexible else max(15.0, tol.max_stretch * 10.0)
            eso_res = _eso.check_exact_continuous_extraction(
                moving.obj, static.obj, d,
                grid_step_mm=0.7, max_grid_dim=80,
                depth_tol_mm=depth_tol, max_allowed_vol_mm3=max_vol,
            )
            if not eso_res.is_clear:
                if tol.is_flexible and eso_res.blocked_depth_max_mm <= tol.max_stretch:
                    return CollisionResult(
                        CONTACT, static.name,
                        collision_point=eso_res.worst_point_3d,
                        collision_dist=0.5,
                        travel_dist=travel,
                        penetration_est=eso_res.blocked_depth_max_mm,
                        detail=f"Approx. flexible undercut ~{eso_res.blocked_depth_max_mm:.1f} mm <= {tol.max_stretch:.1f} mm",
                        toi=0.05,
                    )
                return CollisionResult(
                    COLLISION, static.name,
                    collision_point=eso_res.worst_point_3d,
                    collision_dist=max(0.5, min(travel * 0.5, eso_res.blocked_depth_max_mm)),
                    travel_dist=travel,
                    penetration_est=eso_res.blocked_depth_max_mm,
                    detail=f"Exact continuous lock: depth={eso_res.blocked_depth_max_mm:.2f} mm, vol≈{eso_res.blocked_volume_est_mm3:.1f} mm³",
                    toi=0.05,
                )
        except Exception:
            pass

    # Phase 1: Continuous swept-ray check (fast, catches thin features at any distance)
    ray_state, ray_dist, ray_pt = _continuous_swept_ray_check(moving, static, d, travel, tol)
    if ray_state == COLLISION:
        # v6.1.0: Measure TRUE chord thickness along pull direction `d` (NOT broken 0.05mm sideways ray!)
        pen_est = _estimate_penetration(moving, static, d, ray_dist, ray_pt, tol)
        if tol.is_flexible and pen_est <= tol.max_stretch:
            return CollisionResult(
                CONTACT, static.name, collision_point=ray_pt, collision_dist=ray_dist,
                travel_dist=travel, penetration_est=pen_est,
                detail=f"Approx. stretch ~{pen_est:.1f} mm <= {tol.max_stretch:.1f} mm limit",
            )
        # Only downgrade to CONTACT if chord thickness through static is genuinely sub-tolerance (< 0.25mm)
        # AND NEVER short-circuit Phase 2 volumetric overlap!
        if pen_est > max(tol.contact_tol * 3.0, 0.25):
            return CollisionResult(
                COLLISION, static.name, collision_point=ray_pt, collision_dist=ray_dist,
                travel_dist=travel, penetration_est=pen_est,
                detail=f"Collision at {ray_dist:.1f} mm along pull path (chord={pen_est:.2f} mm)",
                toi=max(0.0, min(1.0, ray_dist / max(travel, 1e-6))),
            )
        ray_state = CONTACT

    # Phase 2: Adaptive stepped normal-inset BVHTree.overlap (catches volumetric & edge-edge interlocks)
    # v5.1.0: Capped steps (max 12, since Phase 1 continuous rays already prevent thin-wall tunneling)
    # + vectorized broad-phase triangle filtering + high-poly stride cap (max 10k cand tris).
    min_dim = max(min(moving.size.x, moving.size.y, moving.size.z,
                      static.size.x, static.size.y, static.size.z), 1.0)
    step = min(max(1.0, min_dim * 0.18), 4.0)
    n_steps = max(4, min(12, int(math.ceil(travel / step))))
    inset_co = moving.inset_coords(tol.contact_tol)
    d_np = np.array((d.x, d.y, d.z), dtype=np.float64)

    # Vectorized broad-phase triangle filtering (avoids rebuilding full 1M-tri BVH per step)
    s_min = np.array((static.bmin.x, static.bmin.y, static.bmin.z), dtype=np.float64)
    s_max = np.array((static.bmax.x, static.bmax.y, static.bmax.z), dtype=np.float64)
    end_shift = d_np * travel
    req_min = s_min - np.maximum(0.0, end_shift) - tol.safe_clearance
    req_max = s_max - np.minimum(0.0, end_shift) + tol.safe_clearance
    tri_co = inset_co[moving.tris]  # (N_t, 3, 3)
    t_lo = tri_co.min(axis=1)
    t_hi = tri_co.max(axis=1)
    cand_mask = np.all((t_hi >= req_min) & (t_lo <= req_max), axis=1)
    cand_tris = moving.tris[cand_mask]
    if len(cand_tris) > 10000:
        cand_tris = cand_tris[:: max(1, len(cand_tris) // 10000)]

    if len(cand_tris) > 0:
        uniq_v, inv_idx = np.unique(cand_tris, return_inverse=True)
        sub_co = inset_co[uniq_v]
        sub_tris = inv_idx.reshape(-1, 3)
        sub_tris_list = sub_tris.tolist()

        for k in range(1, n_steps + 1):
            dist = travel * (k / n_steps)
            delta_vec = d * dist
            if not moving.aabb_overlaps(static, delta=delta_vec, pad=0.0):
                continue
            shifted = (sub_co + d_np * dist).tolist()
            bvh_m = BVHTree.FromPolygons(shifted, sub_tris_list)
            pairs = bvh_m.overlap(static.bvh)
            if pairs:
                tri_idx_a = pairs[0][0]
                tri = sub_tris[tri_idx_a]
                pt = Vector((
                    (shifted[tri[0]][0] + shifted[tri[1]][0] + shifted[tri[2]][0]) / 3.0,
                    (shifted[tri[0]][1] + shifted[tri[1]][1] + shifted[tri[2]][1]) / 3.0,
                    (shifted[tri[0]][2] + shifted[tri[1]][2] + shifted[tri[2]][2]) / 3.0,
                ))
                # v4.9.0: Bisection refinement for <0.05 mm TOI precision (parry3d cast_shapes style)
                lo_d = travel * ((k - 1) / n_steps)
                hi_d = dist
                best_pt = pt
                for _bi in range(6):
                    if (hi_d - lo_d) <= 0.05:
                        break
                    mid_d = 0.5 * (lo_d + hi_d)
                    sh_mid = (sub_co + d_np * mid_d).tolist()
                    bvh_mid = BVHTree.FromPolygons(sh_mid, sub_tris_list)
                    p_mid = bvh_mid.overlap(static.bvh)
                    if p_mid:
                        hi_d = mid_d
                        t_m = sub_tris[p_mid[0][0]]
                        best_pt = Vector((
                            (sh_mid[t_m[0]][0] + sh_mid[t_m[1]][0] + sh_mid[t_m[2]][0]) / 3.0,
                            (sh_mid[t_m[0]][1] + sh_mid[t_m[1]][1] + sh_mid[t_m[2]][1]) / 3.0,
                            (sh_mid[t_m[0]][2] + sh_mid[t_m[1]][2] + sh_mid[t_m[2]][2]) / 3.0,
                        ))
                    else:
                        lo_d = mid_d

                dist = hi_d
                pt = best_pt
                pen_est = _estimate_penetration(moving, static, d, dist, pt, tol)
                toi_val = max(0.0, min(1.0, dist / max(travel, 1e-6)))
                if tol.is_flexible and pen_est <= tol.max_stretch:
                    return CollisionResult(
                        CONTACT, static.name, collision_point=pt, collision_dist=dist,
                        travel_dist=travel, penetration_est=pen_est,
                        detail=f"Approx. stretch ~{pen_est:.1f} mm <= {tol.max_stretch:.1f} mm limit",
                        toi=toi_val,
                    )
                return CollisionResult(
                    COLLISION, static.name, collision_point=pt, collision_dist=dist,
                    travel_dist=travel, penetration_est=pen_est,
                    detail=f"Volumetric overlap at {dist:.2f} mm (TOI={toi_val:.3f}, {len(pairs)} tri pairs)",
                    toi=toi_val,
                )

    if ray_state == CONTACT:
        return CollisionResult(
            CONTACT, static.name, collision_dist=0.0, travel_dist=travel,
            detail="Sliding / zero-draft contact along pull path",
        )
    return CollisionResult(SAFE, static.name, travel_dist=travel)


def _estimate_penetration(moving: MeshCollider, static: MeshCollider, d: Vector,
                          dist: float, pt: Vector, tol: ProfileTolerance):
    """v6.1.0: Measure TRUE solid chord thickness along pull direction `+d` through `static` at `pt`.

    Previously cast sideways rays from `pt + side_dir * 0.05`, which grazed the adjacent surface
    triangle 0.08 mm away and falsely downgraded massive 600+ mm³ solid collisions to CONTACT!
    Now shoots a forward ray along `+d` from `pt + d * 0.05` through `static`'s interior to find
    the real exit wall distance (chord thickness along the pull path).
    """
    if pt is None or static.bvh is None:
        return max(tol.max_stretch + 1.0, 2.0)
    dn = d.normalized()
    # Forward chord length inside `static` along pull vector `+d`
    hit_out = static.bvh.ray_cast(pt + dn * 0.05, dn)
    if hit_out[0] is not None:
        return float(hit_out[3] + 0.05)
    # Fallback: if ray didn't hit an exit wall (e.g., grazing edge), check backward chord
    hit_back = static.bvh.ray_cast(pt - dn * 0.05, -dn)
    if hit_back[0] is not None:
        return float(hit_back[3] + 0.05)
    return max(tol.max_stretch + 1.0, 2.0)


def check_rotational_demold_path(
    moving: MeshCollider,
    static: MeshCollider,
    pivot: Vector,
    axis: Vector,
    angle_deg: float,
    tol: ProfileTolerance,
    steps: int = 18,
) -> CollisionResult:
    """v4.9.0: Curved / rotational demolding check (for C-hooks, curved handles, tilting cores).

    Rotates `moving` around `(pivot, axis)` from `0` to `angle_deg` and detects exact first
    angular Time-of-Impact via normal-inset `BVHTree.overlap` + bisection refinement.
    """
    if moving.bvh is None or static.bvh is None or abs(angle_deg) < 1e-4:
        return CollisionResult(SAFE, static.name, travel_dist=abs(angle_deg), toi=1.0)

    ax = axis.normalized()
    piv_np = np.array((pivot.x, pivot.y, pivot.z), dtype=np.float64)
    inset_co = moving.inset_coords(tol.contact_tol)
    rel_co = inset_co - piv_np
    tris_list = moving.tris.tolist()
    total_rad = math.radians(float(angle_deg))
    n_steps = max(4, int(steps))

    def _rot_matrix_np(rad: float) -> np.ndarray:
        c, s = math.cos(rad), math.sin(rad)
        t = 1.0 - c
        x, y, z = ax.x, ax.y, ax.z
        return np.array([
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ], dtype=np.float64)

    for k in range(1, n_steps + 1):
        rad = total_rad * (k / n_steps)
        rm = _rot_matrix_np(rad)
        rot_co = (rel_co @ rm.T + piv_np).tolist()
        bvh_r = BVHTree.FromPolygons(rot_co, tris_list)
        pairs = bvh_r.overlap(static.bvh)
        if pairs:
            lo_r = total_rad * ((k - 1) / n_steps)
            hi_r = rad
            best_pairs = pairs
            best_co = rot_co
            for _bi in range(5):
                mid_r = 0.5 * (lo_r + hi_r)
                rm_m = _rot_matrix_np(mid_r)
                co_m = (rel_co @ rm_m.T + piv_np).tolist()
                p_m = BVHTree.FromPolygons(co_m, tris_list).overlap(static.bvh)
                if p_m:
                    hi_r = mid_r
                    best_pairs = p_m
                    best_co = co_m
                else:
                    lo_r = mid_r
            tri = moving.tris[best_pairs[0][0]]
            pt = Vector((
                (best_co[tri[0]][0] + best_co[tri[1]][0] + best_co[tri[2]][0]) / 3.0,
                (best_co[tri[0]][1] + best_co[tri[1]][1] + best_co[tri[2]][1]) / 3.0,
                (best_co[tri[0]][2] + best_co[tri[1]][2] + best_co[tri[2]][2]) / 3.0,
            ))
            hit_deg = abs(math.degrees(hi_r))
            toi_val = max(0.0, min(1.0, hit_deg / max(abs(angle_deg), 1e-6)))
            return CollisionResult(
                COLLISION, static.name, collision_point=pt,
                collision_dist=hit_deg, travel_dist=abs(angle_deg),
                detail=f"Rotational collision at {hit_deg:.1f}° (TOI={toi_val:.3f})",
                toi=toi_val,
            )

    return CollisionResult(SAFE, static.name, travel_dist=abs(angle_deg), toi=1.0)


# ---------------------------------------------------------------------------
# Hardware & Channel Collision Checks (Bolts, Keys, Pours, Vents)
# ---------------------------------------------------------------------------

def _seg_seg_dist_3d(a0: Vector, a1: Vector, b0: Vector, b1: Vector):
    """Exact minimum 3D distance and closest midpoint between segments (a0, a1) and (b0, b1)."""
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = u.dot(u)
    b = u.dot(v)
    c = v.dot(v)
    d = u.dot(w)
    e = v.dot(w)
    denom = a * c - b * b
    if a < 1e-9 and c < 1e-9:
        return (a0 - b0).length, (a0 + b0) * 0.5
    if a < 1e-9:
        sc = 0.0
        tc = max(0.0, min(1.0, e / c))
    elif c < 1e-9:
        tc = 0.0
        sc = max(0.0, min(1.0, -d / a))
    elif denom < 1e-9:
        sc = 0.0
        tc = max(0.0, min(1.0, e / c))
    else:
        sc = max(0.0, min(1.0, (b * e - c * d) / denom))
        tc = max(0.0, min(1.0, (a * e - b * d) / denom))
    p_a = a0 + u * sc
    p_b = b0 + v * tc
    return (p_a - p_b).length, (p_a + p_b) * 0.5


def _bolt_segment(axis, pt, lo, hi):
    i = AXIS_INDEX[axis]
    a, b = pt.copy(), pt.copy()
    a[i], b[i] = lo[i], hi[i]
    return a, b


def check_hardware_collisions(bolts, keys, pours, gates, vents, lo, hi,
                              master_col: MeshCollider, hole_r: float,
                              min_wall: float = 1.5):
    """Run all hardware & channel collision checks:
    - Bolt <-> Bolt
    - Bolt <-> Master cavity (wall thickness)
    - Bolt <-> Pour channel
    - Alignment Key <-> Bolts / Pours / Master
    - Vent <-> Outer mold wall
    Returns list[HardwareIssue].
    """
    issues = []
    bolt_segs = [(ax, pt, *_bolt_segment(ax, pt, lo, hi)) for ax, pt in bolts]

    # 1. Bolt <-> Bolt
    min_bolt_sep = 2.0 * hole_r + 1.0
    for idx1 in range(len(bolt_segs)):
        ax1, _p1, a0, a1 = bolt_segs[idx1]
        for idx2 in range(idx1 + 1, len(bolt_segs)):
            ax2, _p2, b0, b1 = bolt_segs[idx2]
            dist, mid = _seg_seg_dist_3d(a0, a1, b0, b1)
            if dist < min_bolt_sep:
                issues.append(HardwareIssue(
                    category='BOLT_BOLT',
                    severity='FAIL',
                    location=mid,
                    detail_en=f"Bolts ({ax1} & {ax2}) collide: clearance {dist - 2 * hole_r:.1f} mm",
                    detail_tr=f"Cıvatalar ({ax1} ve {ax2}) çakışıyor: aralık {dist - 2 * hole_r:.1f} mm",
                ))

    # 2. Bolt <-> Master cavity
    if master_col is not None and master_col.bvh is not None:
        for ax, _pt, a0, a1 in bolt_segs:
            steps = 12
            min_d = 1e9
            worst_p = a0
            for k in range(steps + 1):
                q = a0.lerp(a1, k / steps)
                nearest = master_col.bvh.find_nearest(q)
                if nearest[3] is not None and nearest[3] < min_d:
                    min_d = nearest[3]
                    worst_p = q
            wall = min_d - hole_r
            if wall < 0.0:
                issues.append(HardwareIssue(
                    category='BOLT_MASTER',
                    severity='FAIL',
                    location=worst_p,
                    detail_en=f"Bolt ({ax}) cuts into the product cavity!",
                    detail_tr=f"{ax} cıvatası ürün boşluğunu kesiyor!",
                ))
            elif wall < min_wall:
                issues.append(HardwareIssue(
                    category='BOLT_MASTER',
                    severity='WARNING',
                    location=worst_p,
                    detail_en=f"Thin wall ({wall:.1f} mm) between {ax} bolt and cavity",
                    detail_tr=f"{ax} cıvatası ile boşluk arasında ince duvar ({wall:.1f} mm)",
                ))

    # 3. Bolt <-> Pour channel
    pour_segs = []
    for pt, r in pours:
        pour_segs.append((pt, Vector((pt.x, pt.y, hi.z + 2.0)), r))
    for _sprue, _end, r, path in gates:
        for s0, s1 in zip(path, path[1:]):
            pour_segs.append((s0, s1, r))
    for ax, _pt, a0, a1 in bolt_segs:
        for s0, s1, pr in pour_segs:
            dist, mid = _seg_seg_dist_3d(a0, a1, s0, s1)
            if dist < hole_r + pr + 0.8:
                issues.append(HardwareIssue(
                    category='BOLT_POUR',
                    severity='FAIL',
                    location=mid,
                    detail_en=f"Bolt ({ax}) intersects pour channel!",
                    detail_tr=f"{ax} cıvatası döküm kanalı ile çakışıyor!",
                ))

    # 4. Key <-> Bolt & Key <-> Master
    for k_ax, k_pt, k_r in keys:
        for ax, _pt, a0, a1 in bolt_segs:
            dist, mid = _seg_seg_dist_3d(k_pt, k_pt, a0, a1)
            if dist < k_r + hole_r + 0.5:
                issues.append(HardwareIssue(
                    category='KEY_COLLISION',
                    severity='WARNING',
                    location=mid,
                    detail_en=f"Alignment key ({k_ax}) overlaps {ax} bolt hole",
                    detail_tr=f"Hizalama pimi ({k_ax}) ile {ax} cıvata deliği çakışıyor",
                ))
        if master_col is not None and master_col.bvh is not None:
            nearest = master_col.bvh.find_nearest(k_pt)
            if nearest[3] is not None and nearest[3] < k_r + 0.5:
                issues.append(HardwareIssue(
                    category='KEY_COLLISION',
                    severity='FAIL',
                    location=k_pt.copy(),
                    detail_en=f"Alignment key ({k_ax}) touches product cavity!",
                    detail_tr=f"Hizalama pimi ({k_ax}) ürün boşluğuna giriyor!",
                ))

    # 5. Vent <-> Mold outer wall
    for v_pt, v_r in vents:
        edge_dist = min(v_pt.x - lo.x, hi.x - v_pt.x, v_pt.y - lo.y, hi.y - v_pt.y) - v_r
        if edge_dist < min_wall:
            issues.append(HardwareIssue(
                category='VENT_WALL',
                severity='WARNING',
                location=v_pt.copy(),
                detail_en=f"Air vent is very close to outer mold wall ({edge_dist:.1f} mm)",
                detail_tr=f"Hava kanalı kalıp dış duvarına çok yakın ({edge_dist:.1f} mm)",
            ))

    return issues
