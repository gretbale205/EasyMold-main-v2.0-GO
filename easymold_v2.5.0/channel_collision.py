# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""BVH-Based Channel / Joint / Bolt / Pin Collision & Clearance Engine (Stage 7C.1).

Reuses `collision_engine.py` BVH and 3D segment-distance helpers to check clearance
between pouring/venting channels and:
- Mating (joint) surfaces between mold pieces
- Clamping bolt centerlines
- Alignment pin centerlines

Reads `pouring_engine.PouringReport` and `vent_engine.VentingReport` through a
read-only `ChannelView` wrapper without modifying either Stage 6 module.
"""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import collision_engine as ce, sealing_engine

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"
SKIP = "SKIP"


@dataclass
class ChannelView:
    """Read-only normalized view of a pouring or venting channel in world coordinates."""
    channel_id: str
    channel_type: str  # "POUR" or "VENT"
    segments: List[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]
    radius_mm: float = 0.0


@dataclass
class ChannelCollisionReport:
    collisions: List[Dict[str, Any]]  # {channel_id, target_type, distance_mm, severity}
    min_joint_distance_mm: float
    min_bolt_distance_mm: float
    min_pin_distance_mm: float
    status: str  # PASS / WARNING / FAIL / SKIP
    channel_ids: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    label: str = "BVH_CHANNEL_CLEARANCE"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "min_joint_distance_mm": round(float(self.min_joint_distance_mm), 4) if math.isfinite(self.min_joint_distance_mm) else None,
            "min_bolt_distance_mm": round(float(self.min_bolt_distance_mm), 4) if math.isfinite(self.min_bolt_distance_mm) else None,
            "min_pin_distance_mm": round(float(self.min_pin_distance_mm), 4) if math.isfinite(self.min_pin_distance_mm) else None,
            "channel_ids": list(self.channel_ids),
            "collision_count": len(self.collisions),
            "collisions": list(self.collisions),
            "reasons": list(self.reasons),
            "label": self.label,
        }


def _cfg_float(settings: Any, key: str, default: float) -> float:
    if settings is None:
        return default
    val = settings.get(key, default) if isinstance(settings, dict) else getattr(settings, key, default)
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def _pt3(v: Any) -> Tuple[float, float, float]:
    return (float(v[0]), float(v[1]), float(v[2]))


def extract_channel_views(
    channels: Any,
    mold_bmax: Optional[Vector] = None,
    mold_bmin: Optional[Vector] = None,
) -> List[ChannelView]:
    """Convert Stage 6 reports (`PouringReport`, `VentingReport`, `VentChannelSpec`),
    `ChannelView` objects, or plain dicts into a normalized list of `ChannelView`s.
    """
    if not channels:
        return []
    items = channels if isinstance(channels, (list, tuple)) else [channels]
    views: List[ChannelView] = []
    pour_idx = 0
    vent_idx = 0

    for item in items:
        if item is None:
            continue
        if isinstance(item, ChannelView):
            if item.segments:
                views.append(item)
            continue

        # VentingReport (Stage 6) -> unwrap .vents
        if hasattr(item, "vents") and isinstance(getattr(item, "vents"), list):
            for vspec in item.vents:
                views.extend(extract_channel_views([vspec], mold_bmax=mold_bmax, mold_bmin=mold_bmin))
            continue

        # VentChannelSpec (Stage 6)
        if hasattr(item, "vent_id") and hasattr(item, "origin") and hasattr(item, "exit_point"):
            if item.origin is not None and item.exit_point is not None:
                views.append(
                    ChannelView(
                        channel_id=str(item.vent_id),
                        channel_type="VENT",
                        segments=[(_pt3(item.origin), _pt3(item.exit_point))],
                        radius_mm=float(getattr(item, "radius_mm", 0.0)),
                    )
                )
            continue

        # PouringReport (Stage 6)
        if hasattr(item, "entry_point") and hasattr(item, "fill_direction"):
            ep = getattr(item, "entry_point", None)
            fd = getattr(item, "fill_direction", None)
            if ep is not None and fd is not None:
                pour_idx += 1
                ep_v = Vector(_pt3(ep))
                fd_v = Vector(_pt3(fd))
                if fd_v.length < 1e-6:
                    fd_v = Vector((0.0, 0.0, 1.0))
                else:
                    fd_v = fd_v.normalized()
                # Extend sprue from entry_point to top/outer mold bound along +fd_v
                span = 30.0
                if mold_bmax is not None and mold_bmin is not None:
                    span = max((mold_bmax - mold_bmin).length * 0.6, 15.0)
                exit_v = ep_v + fd_v * span
                views.append(
                    ChannelView(
                        channel_id=f"POUR_{pour_idx}",
                        channel_type="POUR",
                        segments=[(_pt3(ep_v), _pt3(exit_v))],
                        radius_mm=float(getattr(item, "current_sprue_r_mm", 0.0)),
                    )
                )
            continue

        # Plain dict representation
        if isinstance(item, dict):
            ctype = str(item.get("type", item.get("channel_type", "POUR"))).upper()
            cid = item.get("channel_id") or item.get("id")
            if not cid:
                if ctype == "VENT":
                    vent_idx += 1
                    cid = f"VENT_{vent_idx}"
                else:
                    pour_idx += 1
                    cid = f"POUR_{pour_idx}"
            rad = float(item.get("radius_mm", 0.0))
            segs = []
            if "segments" in item and item["segments"]:
                for s in item["segments"]:
                    if len(s) == 2:
                        segs.append((_pt3(s[0]), _pt3(s[1])))
            elif "start" in item and "end" in item:
                segs.append((_pt3(item["start"]), _pt3(item["end"])))
            elif "points" in item and len(item["points"]) >= 2:
                pts = item["points"]
                for k in range(len(pts) - 1):
                    segs.append((_pt3(pts[k]), _pt3(pts[k + 1])))
            if segs:
                views.append(ChannelView(channel_id=str(cid), channel_type=ctype, segments=segs, radius_mm=rad))

    return views


def _seg_seg_dist(a0: Vector, a1: Vector, b0: Vector, b1: Vector) -> float:
    """Exact 3D distance between line segments [a0, a1] and [b0, b1] (reuses collision_engine helper if present)."""
    if hasattr(ce, "_seg_seg_dist_3d"):
        res = ce._seg_seg_dist_3d(a0, a1, b0, b1)
        return float(res[0]) if isinstance(res, tuple) else float(res)
    # Fallback exact segment distance
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = u.dot(u)
    b = u.dot(v)
    c = v.dot(v)
    d = u.dot(w)
    e = v.dot(w)
    D = a * c - b * b
    if a < 1e-12 and c < 1e-12:
        return (a0 - b0).length
    if a < 1e-12:
        t = max(0.0, min(1.0, e / c))
        return (a0 - (b0 + v * t)).length
    if c < 1e-12:
        s = max(0.0, min(1.0, -d / a))
        return ((a0 + u * s) - b0).length
    if D < 1e-12:
        s = 0.0
        t = max(0.0, min(1.0, e / c))
    else:
        s = max(0.0, min(1.0, (b * e - c * d) / D))
        t = max(0.0, min(1.0, (a * e - b * d) / D))
    return ((a0 + u * s) - (b0 + v * t)).length


def _build_mating_bvh(valid_parts: List[Any], mating_pairs: List[tuple]) -> Optional[BVHTree]:
    """Build a combined world-space BVHTree containing all mating-surface triangles."""
    verts: List[Tuple[float, float, float]] = []
    tris: List[Tuple[int, int, int]] = []
    v_offset = 0

    for pa, _pb, faces_a, _faces_b in mating_pairs:
        if not faces_a:
            continue
        _wc, _wn, _areas, w_verts = sealing_engine._extract_world_faces(pa)
        local_map: Dict[int, int] = {}
        mesh = pa.data
        for fi in faces_a:
            poly = mesh.polygons[fi]
            v_ids = list(poly.vertices)
            if len(v_ids) < 3:
                continue
            mapped = []
            for vi in v_ids:
                if vi not in local_map:
                    local_map[vi] = v_offset
                    v_offset += 1
                    verts.append((float(w_verts[vi][0]), float(w_verts[vi][1]), float(w_verts[vi][2])))
                mapped.append(local_map[vi])
            for k in range(1, len(mapped) - 1):
                tris.append((mapped[0], mapped[k], mapped[k + 1]))

    if not tris:
        return None
    return BVHTree.FromPolygons(verts, tris)


def _segment_to_bvh_dist(p0: Vector, p1: Vector, bvh: BVHTree) -> float:
    """Deterministic distance from 3D segment [p0, p1] to a BVHTree (raycast + dense sampling)."""
    seg = p1 - p0
    seg_len = seg.length
    if seg_len <= 1e-9:
        loc, _n, _idx, dist = bvh.find_nearest(p0)
        return float(dist) if loc is not None else float("inf")

    d = seg / seg_len
    # Direct intersection check via BVH ray_cast
    hit, _n, _idx, hit_d = bvh.ray_cast(p0, d, seg_len)
    if hit is not None and hit_d <= seg_len + 1e-6:
        return 0.0

    # Sample along segment every ~1.0 mm (at least 12 samples, capped at 120)
    n_samples = min(max(int(math.ceil(seg_len / 1.0)) + 1, 12), 120)
    best = float("inf")
    for k in range(n_samples):
        t = k / float(n_samples - 1)
        pt = p0 + seg * t
        loc, _n, _idx, dist = bvh.find_nearest(pt)
        if loc is not None and dist < best:
            best = float(dist)
    return best


def _extract_hardware_segments(items: List[Any], default_len: float = 20.0) -> List[Tuple[Vector, Vector, float]]:
    """Normalize BoltSpec / KeySpec / dicts into [(start_vec, end_vec, radius_mm), ...]."""
    out = []
    for it in (items or []):
        if it is None:
            continue
        if isinstance(it, dict):
            s = it.get("start")
            e = it.get("end")
            org = it.get("origin", it.get("location"))
            rad = float(it.get("radius_mm", float(it.get("diameter", 0.0)) * 0.5))
        else:
            s = getattr(it, "start", None)
            e = getattr(it, "end", None)
            org = getattr(it, "origin", getattr(it, "location", None))
            rad = float(getattr(it, "radius_mm", float(getattr(it, "diameter", 0.0)) * 0.5))
        if s is not None and e is not None:
            out.append((Vector(_pt3(s)), Vector(_pt3(e)), max(rad, 0.0)))
        elif org is not None:
            v = Vector(_pt3(org))
            out.append((v, v.copy(), max(rad, 0.0)))
    return out


def detect_channel_collisions(
    parts: List[Any],
    channels: Any,
    bolts: Optional[List[Any]] = None,
    pins: Optional[List[Any]] = None,
    settings: Any = None,
) -> ChannelCollisionReport:
    """Check BVH clearance between channels and mating joints, bolts, and alignment pins."""
    valid_parts = sorted(
        [p for p in (parts or []) if p is not None and getattr(p, "type", None) == "MESH"],
        key=lambda o: o.name,
    )
    if len(valid_parts) < 2:
        return ChannelCollisionReport(
            collisions=[],
            min_joint_distance_mm=float("inf"),
            min_bolt_distance_mm=float("inf"),
            min_pin_distance_mm=float("inf"),
            status=SKIP,
            reasons=["Yetersiz kalıp parçası (en az 2 parça gerekli)"],
        )

    # Compute overall mold bbox for PouringReport sprue projection if needed
    mold_bmin = None
    mold_bmax = None
    try:
        with sealing_engine.assembled_parts_context(valid_parts):
            cols = [ce.MeshCollider(p) for p in valid_parts]
            if any(c.bvh is None for c in cols):
                return ChannelCollisionReport(
                    collisions=[],
                    min_joint_distance_mm=0.0,
                    min_bolt_distance_mm=0.0,
                    min_pin_distance_mm=0.0,
                    status=FAIL,
                    reasons=["BVH_FAILED: Parça BVH ağacı oluşturulamadı"],
                )
            mold_bmin = Vector((min(c.bmin.x for c in cols), min(c.bmin.y for c in cols), min(c.bmin.z for c in cols)))
            mold_bmax = Vector((max(c.bmax.x for c in cols), max(c.bmax.y for c in cols), max(c.bmax.z for c in cols)))
    except Exception as exc:
        return ChannelCollisionReport(
            collisions=[],
            min_joint_distance_mm=0.0,
            min_bolt_distance_mm=0.0,
            min_pin_distance_mm=0.0,
            status=FAIL,
            reasons=[f"BVH_FAILED: {exc}"],
        )

    views = extract_channel_views(channels, mold_bmax=mold_bmax, mold_bmin=mold_bmin)
    if not views:
        return ChannelCollisionReport(
            collisions=[],
            min_joint_distance_mm=float("inf"),
            min_bolt_distance_mm=float("inf"),
            min_pin_distance_mm=float("inf"),
            status=SKIP,
            reasons=["Kanal listesi boş"],
        )

    joint_fail_mm = _cfg_float(settings, "channel_joint_fail_mm", 1.0)
    joint_warn_mm = _cfg_float(settings, "channel_joint_warn_mm", 2.0)
    bolt_fail_mm = _cfg_float(settings, "channel_bolt_fail_mm", 0.8)
    bolt_warn_mm = _cfg_float(settings, "channel_bolt_warn_mm", 1.5)
    pin_fail_mm = _cfg_float(settings, "channel_pin_fail_mm", 0.8)
    pin_warn_mm = _cfg_float(settings, "channel_pin_warn_mm", 1.5)

    bolt_segs = _extract_hardware_segments(bolts or [])
    pin_segs = _extract_hardware_segments(pins or [])

    collisions: List[Dict[str, Any]] = []
    reasons: List[str] = []
    min_joint = float("inf")
    min_bolt = float("inf")
    min_pin = float("inf")

    try:
        mating_pairs = sealing_engine.detect_mating_surfaces(valid_parts, settings=settings)
        with sealing_engine.assembled_parts_context(valid_parts):
            mating_bvh = _build_mating_bvh(valid_parts, mating_pairs)
            if mating_bvh is None:
                return ChannelCollisionReport(
                    collisions=[],
                    min_joint_distance_mm=0.0,
                    min_bolt_distance_mm=0.0,
                    min_pin_distance_mm=0.0,
                    status=FAIL,
                    channel_ids=[v.channel_id for v in views],
                    reasons=["BVH_FAILED: Birleşim yüzeyi BVH oluşturulamadı"],
                )

            for ch in views:
                ch_joint_min = float("inf")
                ch_bolt_min = float("inf")
                ch_pin_min = float("inf")

                for s0, s1 in ch.segments:
                    p0, p1 = Vector(s0), Vector(s1)
                    d_j = _segment_to_bvh_dist(p0, p1, mating_bvh)
                    d_j = max(0.0, d_j - ch.radius_mm)
                    if d_j < ch_joint_min:
                        ch_joint_min = d_j

                    for b0, b1, b_rad in bolt_segs:
                        d_b = max(0.0, _seg_seg_dist(p0, p1, b0, b1) - ch.radius_mm - b_rad)
                        if d_b < ch_bolt_min:
                            ch_bolt_min = d_b

                    for k0, k1, k_rad in pin_segs:
                        d_k = max(0.0, _seg_seg_dist(p0, p1, k0, k1) - ch.radius_mm - k_rad)
                        if d_k < ch_pin_min:
                            ch_pin_min = d_k

                if ch_joint_min < min_joint:
                    min_joint = ch_joint_min
                if ch_bolt_min < min_bolt:
                    min_bolt = ch_bolt_min
                if ch_pin_min < min_pin:
                    min_pin = ch_pin_min

                if ch_joint_min < joint_fail_mm:
                    collisions.append({
                        "channel_id": ch.channel_id,
                        "target_type": "JOINT",
                        "distance_mm": round(ch_joint_min, 4),
                        "severity": FAIL,
                    })
                    reasons.append(f"{ch.channel_id} kanal-joint mesafesi {ch_joint_min:.2f} mm < {joint_fail_mm:.2f} mm (FAIL)")
                elif ch_joint_min < joint_warn_mm:
                    collisions.append({
                        "channel_id": ch.channel_id,
                        "target_type": "JOINT",
                        "distance_mm": round(ch_joint_min, 4),
                        "severity": WARNING,
                    })
                    reasons.append(f"{ch.channel_id} kanal-joint mesafesi {ch_joint_min:.2f} mm < {joint_warn_mm:.2f} mm (WARNING)")

                if bolt_segs:
                    if ch_bolt_min < bolt_fail_mm:
                        collisions.append({
                            "channel_id": ch.channel_id,
                            "target_type": "BOLT",
                            "distance_mm": round(ch_bolt_min, 4),
                            "severity": FAIL,
                        })
                        reasons.append(f"{ch.channel_id} kanal-cıvata mesafesi {ch_bolt_min:.2f} mm < {bolt_fail_mm:.2f} mm (FAIL)")
                    elif ch_bolt_min < bolt_warn_mm:
                        collisions.append({
                            "channel_id": ch.channel_id,
                            "target_type": "BOLT",
                            "distance_mm": round(ch_bolt_min, 4),
                            "severity": WARNING,
                        })
                        reasons.append(f"{ch.channel_id} kanal-cıvata mesafesi {ch_bolt_min:.2f} mm < {bolt_warn_mm:.2f} mm (WARNING)")

                if pin_segs:
                    if ch_pin_min < pin_fail_mm:
                        collisions.append({
                            "channel_id": ch.channel_id,
                            "target_type": "PIN",
                            "distance_mm": round(ch_pin_min, 4),
                            "severity": FAIL,
                        })
                        reasons.append(f"{ch.channel_id} kanal-pim mesafesi {ch_pin_min:.2f} mm < {pin_fail_mm:.2f} mm (FAIL)")
                    elif ch_pin_min < pin_warn_mm:
                        collisions.append({
                            "channel_id": ch.channel_id,
                            "target_type": "PIN",
                            "distance_mm": round(ch_pin_min, 4),
                            "severity": WARNING,
                        })
                        reasons.append(f"{ch.channel_id} kanal-pim mesafesi {ch_pin_min:.2f} mm < {pin_warn_mm:.2f} mm (WARNING)")
    except Exception as exc:
        return ChannelCollisionReport(
            collisions=[],
            min_joint_distance_mm=0.0,
            min_bolt_distance_mm=0.0,
            min_pin_distance_mm=0.0,
            status=FAIL,
            channel_ids=[v.channel_id for v in views],
            reasons=[f"BVH_FAILED: {exc}"],
        )

    if any(c["severity"] == FAIL for c in collisions):
        st = FAIL
    elif any(c["severity"] == WARNING for c in collisions):
        st = WARNING
    else:
        st = PASS

    return ChannelCollisionReport(
        collisions=collisions,
        min_joint_distance_mm=min_joint,
        min_bolt_distance_mm=min_bolt,
        min_pin_distance_mm=min_pin,
        status=st,
        channel_ids=[v.channel_id for v in views],
        reasons=reasons,
    )
