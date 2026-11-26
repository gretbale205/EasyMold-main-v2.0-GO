# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Functional Feature Geometry Validation Engine (Stage 8C).

BVH-based verification of functional mold features in assembled world coordinates:
- Bolt holes: bidirectional raycast through-hole verification + min feature diameter check
- Pin slots: bidirectional raycast verification + min feature diameter check
- Pour channels: bidirectional raycast open-end verification (detects blind channels)
- Vent channels: bidirectional raycast + reaches_outside check + Stage 7C consistency
- Inter-hole wall thickness: 3D cylinder-to-cylinder clearance between all bolt/pin pairs

Reuses `collision_engine.MeshCollider`, `sealing_engine.assembled_parts_context`,
and `channel_collision.ChannelView` without modifying any read-only engine.
"""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

from mathutils import Vector

from . import channel_collision as cc, collision_engine as ce, sealing_engine

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"
SKIP = "SKIP"


@dataclass
class FeatureValidationItem:
    feature_type: str  # "bolt_hole" / "pin_slot" / "pour_channel" / "vent_channel" / "hole_clearance"
    feature_id: str
    is_through: bool
    min_clearance_mm: float
    status: str  # PASS / WARNING / FAIL / SKIP
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_type": self.feature_type,
            "feature_id": self.feature_id,
            "is_through": bool(self.is_through),
            "min_clearance_mm": round(float(self.min_clearance_mm), 4) if math.isfinite(self.min_clearance_mm) else None,
            "status": self.status,
            "reason": self.reason,
        }


@dataclass
class FeatureValidationReport:
    items: List[FeatureValidationItem]
    overall_status: str  # PASS / WARNING / FAIL / SKIP
    reasons: List[str] = field(default_factory=list)
    label: str = "FEATURE_GEOMETRY_CHECK (BVH-based)"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_status": self.overall_status,
            "item_count": len(self.items),
            "reasons": list(self.reasons),
            "label": self.label,
            "items": [it.to_dict() for it in self.items],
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


def _build_colliders(parts: List[Any]) -> Tuple[Optional[List[ce.MeshCollider]], Optional[str]]:
    valid = sorted(
        [p for p in (parts or []) if p is not None and getattr(p, "type", None) == "MESH"],
        key=lambda o: o.name,
    )
    if not valid:
        return [], None
    cols = []
    for p in valid:
        try:
            c = ce.MeshCollider(p)
            if c.bvh is None:
                return None, f"BVH_FAILED: {p.name}"
            cols.append(c)
        except Exception as exc:
            return None, f"BVH_FAILED: {p.name}: {exc}"
    return cols, None


def _ray_clear_along_segment(
    cols: List[ce.MeshCollider],
    p0: Vector,
    p1: Vector,
    pad: float = 2.0,
) -> bool:
    """Bidirectional BVH raycast along centerline [p0, p1].

    Returns True iff rays fired from outside both ends (`p0 - d*pad -> +d` and
    `p1 + d*pad -> -d`) traverse the full segment without hitting any solid wall.
    """
    seg = p1 - p0
    length = seg.length
    if length <= 1e-6:
        return False
    d = seg / length
    total_dist = length + 2.0 * pad

    origin_fwd = p0 - d * pad
    origin_bwd = p1 + d * pad

    for col in cols:
        hit_f, _nf, _if, dist_f = col.bvh.ray_cast(origin_fwd, d, total_dist)
        if hit_f is not None and dist_f <= total_dist - 1e-4:
            return False
        hit_b, _nb, _ib, dist_b = col.bvh.ray_cast(origin_bwd, -d, total_dist)
        if hit_b is not None and dist_b <= total_dist - 1e-4:
            return False
    return True


def _normalize_hole(item: Any, idx: int, prefix: str) -> Optional[Tuple[str, Vector, Vector, float]]:
    if item is None:
        return None
    if isinstance(item, dict):
        fid = str(item.get("bolt_id") or item.get("key_id") or item.get("id") or f"{prefix}_{idx + 1}")
        s = item.get("start")
        e = item.get("end")
        diam = float(item.get("hole_diameter", item.get("diameter", 4.0)))
    else:
        fid = str(getattr(item, "bolt_id", None) or getattr(item, "key_id", None) or f"{prefix}_{idx + 1}")
        s = getattr(item, "start", None)
        e = getattr(item, "end", None)
        diam = float(getattr(item, "hole_diameter", getattr(item, "diameter", 4.0)))
    if s is None or e is None:
        return None
    return fid, Vector((float(s[0]), float(s[1]), float(s[2]))), Vector((float(e[0]), float(e[1]), float(e[2]))), max(diam, 0.0)


def validate_bolt_holes(parts: List[Any], bolts: List[Any], settings: Any = None) -> List[FeatureValidationItem]:
    """Verify every bolt hole is open at both ends (through-hole) and meets min feature diameter."""
    if not bolts:
        return []
    min_feat = _cfg_float(settings, "min_feature_size_mm", 0.6)
    valid_parts = [p for p in (parts or []) if p is not None and getattr(p, "type", None) == "MESH"]
    if not valid_parts:
        return []

    items: List[FeatureValidationItem] = []
    with sealing_engine.assembled_parts_context(valid_parts):
        cols, err = _build_colliders(valid_parts)
        if err is not None:
            return [FeatureValidationItem("bolt_hole", "ALL", False, 0.0, SKIP, err)]
        for idx, b in enumerate(bolts):
            norm = _normalize_hole(b, idx, "BOLT")
            if norm is None:
                continue
            fid, p0, p1, diam = norm
            through = _ray_clear_along_segment(cols, p0, p1)
            if not through:
                items.append(FeatureValidationItem(
                    "bolt_hole", fid, False, diam, FAIL,
                    f"Cıvata deliği {fid} her iki uçtan açık değil (kör/tıkalı)",
                ))
            elif diam < min_feat:
                items.append(FeatureValidationItem(
                    "bolt_hole", fid, True, diam, WARNING,
                    f"Cıvata deliği {fid} çapı ({diam:.2f} mm) < min özellik ({min_feat:.2f} mm)",
                ))
            else:
                items.append(FeatureValidationItem(
                    "bolt_hole", fid, True, diam, PASS,
                    f"Cıvata deliği {fid} açık (through-hole, Ø{diam:.2f} mm)",
                ))
    return items


def validate_pin_slots(parts: List[Any], pins: List[Any], settings: Any = None) -> List[FeatureValidationItem]:
    """Verify pin slots via bidirectional BVH raycast and min feature size."""
    if not pins:
        return []
    min_feat = _cfg_float(settings, "min_feature_size_mm", 0.6)
    valid_parts = [p for p in (parts or []) if p is not None and getattr(p, "type", None) == "MESH"]
    if not valid_parts:
        return []

    items: List[FeatureValidationItem] = []
    with sealing_engine.assembled_parts_context(valid_parts):
        cols, err = _build_colliders(valid_parts)
        if err is not None:
            return [FeatureValidationItem("pin_slot", "ALL", False, 0.0, SKIP, err)]
        for idx, pin in enumerate(pins):
            norm = _normalize_hole(pin, idx, "PIN")
            if norm is None:
                continue
            fid, p0, p1, diam = norm
            through = _ray_clear_along_segment(cols, p0, p1)
            if not through:
                items.append(FeatureValidationItem(
                    "pin_slot", fid, False, diam, FAIL,
                    f"Pim yuvası {fid} tıkalı/kapalı",
                ))
            elif diam < min_feat:
                items.append(FeatureValidationItem(
                    "pin_slot", fid, True, diam, WARNING,
                    f"Pim yuvası {fid} çapı ({diam:.2f} mm) < min özellik ({min_feat:.2f} mm)",
                ))
            else:
                items.append(FeatureValidationItem(
                    "pin_slot", fid, True, diam, PASS,
                    f"Pim yuvası {fid} doğrulandı (Ø{diam:.2f} mm)",
                ))
    return items


def validate_pour_channels(parts: List[Any], channels: Any, settings: Any = None) -> List[FeatureValidationItem]:
    """Verify every pour channel segment is open at both ends (not a blind channel)."""
    views = cc.extract_channel_views(channels)
    if not views:
        return []
    valid_parts = [p for p in (parts or []) if p is not None and getattr(p, "type", None) == "MESH"]
    if not valid_parts:
        return []

    items: List[FeatureValidationItem] = []
    with sealing_engine.assembled_parts_context(valid_parts):
        cols, err = _build_colliders(valid_parts)
        if err is not None:
            return [FeatureValidationItem("pour_channel", "ALL", False, 0.0, SKIP, err)]
        for ch in views:
            all_open = all(_ray_clear_along_segment(cols, Vector(s0), Vector(s1)) for s0, s1 in ch.segments)
            if not all_open:
                items.append(FeatureValidationItem(
                    "pour_channel", ch.channel_id, False, 0.0, FAIL,
                    f"Kör döküm kanalı: {ch.channel_id} en az bir uçta kapalı",
                ))
            else:
                items.append(FeatureValidationItem(
                    "pour_channel", ch.channel_id, True, ch.radius_mm * 2.0, PASS,
                    f"Döküm kanalı {ch.channel_id} iki uca da açık",
                ))
    return items


def validate_vent_channels(
    parts: List[Any],
    channels: Any,
    settings: Any = None,
    channel_collision_report: Any = None,
) -> List[FeatureValidationItem]:
    """Verify air vent channels are open (not blind) and consistent with Stage 7C collision report."""
    items: List[FeatureValidationItem] = []

    # Check explicit reaches_outside=False on Stage 6 VentChannelSpec / VentingReport
    raw_list = channels if isinstance(channels, (list, tuple)) else ([channels] if channels is not None else [])
    for item in raw_list:
        vspecs = getattr(item, "vents", None)
        if isinstance(vspecs, list):
            for vs in vspecs:
                if hasattr(vs, "reaches_outside") and not getattr(vs, "reaches_outside", True):
                    items.append(FeatureValidationItem(
                        "vent_channel", str(getattr(vs, "vent_id", "VENT")), False, 0.0, FAIL,
                        f"Kör hava kanalı: {getattr(vs, 'vent_id', 'VENT')} dış havaya ulaşmıyor",
                    ))
        elif hasattr(item, "reaches_outside") and not getattr(item, "reaches_outside", True):
            items.append(FeatureValidationItem(
                "vent_channel", str(getattr(item, "vent_id", "VENT")), False, 0.0, FAIL,
                f"Kör hava kanalı: {getattr(item, 'vent_id', 'VENT')} dış havaya ulaşmıyor",
            ))

    views = cc.extract_channel_views(channels)
    valid_parts = [p for p in (parts or []) if p is not None and getattr(p, "type", None) == "MESH"]
    if views and valid_parts:
        with sealing_engine.assembled_parts_context(valid_parts):
            cols, err = _build_colliders(valid_parts)
            if err is not None:
                items.append(FeatureValidationItem("vent_channel", "ALL", False, 0.0, SKIP, err))
            else:
                for ch in views:
                    all_open = all(_ray_clear_along_segment(cols, Vector(s0), Vector(s1)) for s0, s1 in ch.segments)
                    if not all_open:
                        items.append(FeatureValidationItem(
                            "vent_channel", ch.channel_id, False, 0.0, FAIL,
                            f"Kör hava kanalı: {ch.channel_id} en az bir uçta kapalı",
                        ))
                    else:
                        items.append(FeatureValidationItem(
                            "vent_channel", ch.channel_id, True, ch.radius_mm * 2.0, PASS,
                            f"Hava kanalı {ch.channel_id} iki uca da açık",
                        ))

    # Consistency with Stage 7C channel_collision report
    if channel_collision_report is not None:
        cc_st = channel_collision_report.get("status") if isinstance(channel_collision_report, dict) else getattr(channel_collision_report, "status", None)
        if cc_st == FAIL:
            items.append(FeatureValidationItem(
                "vent_channel", "STAGE7C_COLLISION", False, 0.0, FAIL,
                "AŞAMA 7C kanal çakışma raporu FAIL — kanal mesafe güvenliği ihlali",
            ))

    return items


def validate_hole_clearances(
    parts: List[Any],
    bolts: Optional[List[Any]],
    pins: Optional[List[Any]],
    settings: Any = None,
) -> List[FeatureValidationItem]:
    """Check cylinder-to-cylinder wall thickness between all bolt/pin hole pairs."""
    min_wall = _cfg_float(settings, "min_wall_thickness_mm", 0.8)
    holes: List[Tuple[str, Vector, Vector, float]] = []
    for idx, b in enumerate(bolts or []):
        n = _normalize_hole(b, idx, "BOLT")
        if n is not None:
            holes.append(n)
    for idx, p in enumerate(pins or []):
        n = _normalize_hole(p, idx, "PIN")
        if n is not None:
            holes.append(n)

    if len(holes) < 2:
        return []

    items: List[FeatureValidationItem] = []
    for i in range(len(holes)):
        id_a, a0, a1, d_a = holes[i]
        r_a = d_a * 0.5
        for j in range(i + 1, len(holes)):
            id_b, b0, b1, d_b = holes[j]
            r_b = d_b * 0.5
            dist_c = cc._seg_seg_dist(a0, a1, b0, b1)
            wall = dist_c - (r_a + r_b)
            pair_id = f"{id_a}<->{id_b}"
            if wall < min_wall - 1e-6:
                items.append(FeatureValidationItem(
                    "hole_clearance", pair_id, True, wall, FAIL,
                    f"Delikler arası duvar yetersiz ({pair_id}: {wall:.2f} mm < {min_wall:.2f} mm)",
                ))
            else:
                items.append(FeatureValidationItem(
                    "hole_clearance", pair_id, True, wall, PASS,
                    f"Delikler arası duvar yeterli ({pair_id}: {wall:.2f} mm >= {min_wall:.2f} mm)",
                ))
    return items


def validate_all_features(
    parts: List[Any],
    bolts: Optional[List[Any]] = None,
    pins: Optional[List[Any]] = None,
    pour_channels: Any = None,
    vent_channels: Any = None,
    settings: Any = None,
    channel_collision_report: Any = None,
) -> FeatureValidationReport:
    """Run all Stage 8C functional feature geometry checks."""
    valid_parts = [p for p in (parts or []) if p is not None and getattr(p, "type", None) == "MESH"]
    if not valid_parts:
        return FeatureValidationReport(items=[], overall_status=SKIP, reasons=["Kalıp bulunamadı"])

    items: List[FeatureValidationItem] = []
    items.extend(validate_bolt_holes(valid_parts, bolts or [], settings=settings))
    items.extend(validate_pin_slots(valid_parts, pins or [], settings=settings))
    items.extend(validate_pour_channels(valid_parts, pour_channels, settings=settings))
    items.extend(validate_vent_channels(valid_parts, vent_channels, settings=settings, channel_collision_report=channel_collision_report))
    items.extend(validate_hole_clearances(valid_parts, bolts or [], pins or [], settings=settings))

    if not items:
        return FeatureValidationReport(items=[], overall_status=SKIP, reasons=["Doğrulanacak fonksiyonel özellik yok"])

    reasons = [it.reason for it in items if it.status in (FAIL, WARNING)]
    if any(it.status == FAIL for it in items):
        overall = FAIL
    elif any(it.status == WARNING for it in items):
        overall = WARNING
    elif all(it.status == SKIP for it in items):
        overall = SKIP
    else:
        overall = PASS

    return FeatureValidationReport(items=items, overall_status=overall, reasons=reasons)
