# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""EasyMold v9.3.0 — Strict Typed Data Contracts & Strategy Lifecycle Gates (`v93_data_contracts.py`).

Eliminates untyped dict-key drift, silent `[0, 0, 0]` fallback coordinates, and stale feasibility
booleans across analysis, segmentation, parting planning, strategy selection, and mold generation.

Key Guarantees:
  1. Every spatial coordinate carries explicit `valid: bool`, `coordinate_space`, `unit`,
     `confidence`, and `accuracy_class`. Missing/invalid locations NEVER default to `[0, 0, 0]`;
     they serialize as `centroid_valid=False, centroid_mm=None, failure_reason="LOCATION_NOT_COMPUTED"`.
  2. Strategy lifecycle is strictly 5-state:
       `INFEASIBLE` -> `CANDIDATE` -> `GENERATED` -> `VALIDATED` -> `PRODUCTION_READY`
     A strategy during analysis can AT MOST reach `CANDIDATE` (never `VALIDATED` or `PRODUCTION_READY`).
  3. `feasible` is strictly derived from `(lifecycle_state != INFEASIBLE and len(hard_blockers) == 0)`
     and `recompute_state_and_score()` guarantees that ANY hard blocker added at ANY stage
     immediately transitions the strategy to `INFEASIBLE` and recomputes its score.
  4. `estimated_parts`, `generated_parts`, and `validated_parts` are strictly separate fields.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Explicit accuracy classes (never upgrade SAMPLED_APPROX or HEURISTIC to EXACT!)
ACC_EXACT = "EXACT_GEOMETRIC"
ACC_SAMPLED = "SAMPLED_APPROX"
ACC_HEURISTIC = "HEURISTIC_NON_CFD"

# 5-State Strategy Lifecycle (ordered strictly by verification proof)
STATE_INFEASIBLE = "INFEASIBLE"
STATE_CANDIDATE = "CANDIDATE"
STATE_GENERATED = "GENERATED"
STATE_VALIDATED = "VALIDATED"
STATE_PRODUCTION_READY = "PRODUCTION_READY"

VALID_STRATEGY_STATES = (
    STATE_INFEASIBLE,
    STATE_CANDIDATE,
    STATE_GENERATED,
    STATE_VALIDATED,
    STATE_PRODUCTION_READY,
)

# Material demolding classification (rigid checks NEVER prove flexible silicone release!)
MAT_RIGID_SOLID = "RIGID_SOLID"
MAT_FLEXIBLE_SILICONE = "FLEXIBLE_SILICONE"


def _is_finite_vec3(v: Any) -> bool:
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        return False
    try:
        return all(math.isfinite(float(x)) for x in v)
    except Exception:
        return False


def _to_vec3(v: Sequence[float], ndigits: int = 3) -> Tuple[float, float, float]:
    return (
        round(float(v[0]), ndigits),
        round(float(v[1]), ndigits),
        round(float(v[2]), ndigits),
    )


@dataclass
class SpatialPoint:
    """Explicitly validated 3D coordinate — NEVER fabricates `[0, 0, 0]` when unavailable."""
    coords_mm: Optional[Tuple[float, float, float]] = None
    valid: bool = False
    coordinate_space: str = "WORLD"
    unit: str = "mm"
    confidence: float = 0.0
    accuracy_class: str = ACC_SAMPLED
    source_face_refs: List[int] = field(default_factory=list)
    failure_reason: str = ""

    @classmethod
    def from_raw(
        cls,
        raw_xyz: Any,
        *,
        confidence: float = 0.9,
        accuracy_class: str = ACC_SAMPLED,
        source_face_refs: Optional[List[int]] = None,
        coordinate_space: str = "WORLD",
    ) -> "SpatialPoint":
        if not _is_finite_vec3(raw_xyz):
            return cls(
                coords_mm=None,
                valid=False,
                coordinate_space=coordinate_space,
                unit="mm",
                confidence=0.0,
                accuracy_class=accuracy_class,
                source_face_refs=[],
                failure_reason="LOCATION_NOT_COMPUTED",
            )
        return cls(
            coords_mm=_to_vec3(raw_xyz, 2),
            valid=True,
            coordinate_space=coordinate_space,
            unit="mm",
            confidence=round(float(confidence), 3),
            accuracy_class=accuracy_class,
            source_face_refs=list(source_face_refs or [])[:32],
            failure_reason="",
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "centroid_valid": bool(self.valid),
            "centroid_mm": list(self.coords_mm) if (self.valid and self.coords_mm is not None) else None,
            "coordinate_space": self.coordinate_space,
            "unit": self.unit,
            "confidence": round(float(self.confidence), 3),
            "accuracy_class": self.accuracy_class,
            "source_face_refs": list(self.source_face_refs),
            "failure_reason": self.failure_reason,
        }


@dataclass
class UnreachablePocketRecord:
    pocket_id: str
    location: SpatialPoint
    bbox_min_mm: Optional[Tuple[float, float, float]] = None
    bbox_max_mm: Optional[Tuple[float, float, float]] = None
    tri_count: int = 0
    area_mm2: float = 0.0
    est_vol_mm3: float = 0.0
    recommended_action: str = "LOCAL_SILICONE_INSERT"

    def to_dict(self) -> Dict[str, Any]:
        d = self.location.to_dict()
        return {
            "pocket_id": self.pocket_id,
            "centroid_valid": d["centroid_valid"],
            "centroid_mm": d["centroid_mm"],
            "coordinate_space": d["coordinate_space"],
            "unit": d["unit"],
            "confidence": d["confidence"],
            "accuracy_class": d["accuracy_class"],
            "failure_reason": d["failure_reason"],
            "bbox_min_mm": list(self.bbox_min_mm) if self.bbox_min_mm is not None else None,
            "bbox_max_mm": list(self.bbox_max_mm) if self.bbox_max_mm is not None else None,
            "tri_count": int(self.tri_count),
            "area_mm2": round(float(self.area_mm2), 2),
            "est_vol_mm3": round(float(self.est_vol_mm3), 2),
            "recommended_action": self.recommended_action,
            "source_face_refs": d["source_face_refs"],
        }


def normalize_pocket_record(raw: Dict[str, Any], index: int = 1) -> UnreachablePocketRecord:
    """Safely convert any raw pocket dict into a typed `UnreachablePocketRecord`.

    Never falls back to `[0, 0, 0]`: accepts `centroid_mm`, or bbox midpoint ONLY if valid
    finite `bbox_min_mm` and `bbox_max_mm` exist; otherwise sets `centroid_valid=False, centroid_mm=None`.
    """
    pid = str(raw.get("pocket_id") or f"RED_POCKET_{index:02d}")
    raw_c = raw.get("centroid_mm")
    lo = raw.get("bbox_min_mm")
    hi = raw.get("bbox_max_mm")
    lo_t = _to_vec3(lo, 2) if _is_finite_vec3(lo) else None
    hi_t = _to_vec3(hi, 2) if _is_finite_vec3(hi) else None

    if raw_c is None and lo_t is not None and hi_t is not None:
        raw_c = [(lo_t[k] + hi_t[k]) * 0.5 for k in range(3)]

    # Reject explicit invalid sentinel if caller already marked centroid_valid=False
    if raw.get("centroid_valid") is False:
        raw_c = None

    loc = SpatialPoint.from_raw(
        raw_c,
        confidence=float(raw.get("confidence", 0.90)),
        accuracy_class=str(raw.get("accuracy_class", ACC_SAMPLED)),
        source_face_refs=raw.get("source_face_refs") or raw.get("tri_indices"),
    )
    return UnreachablePocketRecord(
        pocket_id=pid,
        location=loc,
        bbox_min_mm=lo_t,
        bbox_max_mm=hi_t,
        tri_count=int(raw.get("tri_count", 0)),
        area_mm2=float(raw.get("area_mm2", 0.0)),
        est_vol_mm3=float(raw.get("est_vol_mm3", 0.0)),
        recommended_action=str(raw.get("recommended_action", "LOCAL_SILICONE_INSERT")),
    )


@dataclass
class TopologicalRingRecord:
    """Localized 3D collar/ring record produced by C++ cavity + Z-buffer/mesh analysis."""
    ring_id: str
    genus_contribution: int
    location: SpatialPoint
    bbox_min_mm: Optional[Tuple[float, float, float]] = None
    bbox_max_mm: Optional[Tuple[float, float, float]] = None
    blocking_direction: Tuple[float, float, float] = (0.0, 1.0, 0.0)
    blocked_vol_mm3: float = 0.0
    min_cut_origin_mm: Optional[Tuple[float, float, float]] = None
    min_cut_normal: Optional[Tuple[float, float, float]] = None
    associated_cut_id: str = ""
    half_label: str = ""
    note_tr: str = ""

    def to_dict(self) -> Dict[str, Any]:
        loc_d = self.location.to_dict()
        return {
            "ring_id": self.ring_id,
            "genus_contribution": int(self.genus_contribution),
            "centroid_valid": loc_d["centroid_valid"],
            "centroid_mm": loc_d["centroid_mm"],
            "coordinate_space": loc_d["coordinate_space"],
            "unit": loc_d["unit"],
            "confidence": loc_d["confidence"],
            "accuracy_class": loc_d["accuracy_class"],
            "failure_reason": loc_d["failure_reason"],
            "bbox_min_mm": list(self.bbox_min_mm) if self.bbox_min_mm is not None else None,
            "bbox_max_mm": list(self.bbox_max_mm) if self.bbox_max_mm is not None else None,
            "blocking_direction": list(_to_vec3(self.blocking_direction, 4)),
            "blocked_vol_mm3": round(float(self.blocked_vol_mm3), 1),
            "min_cut_origin_mm": list(self.min_cut_origin_mm) if self.min_cut_origin_mm is not None else None,
            "min_cut_normal": list(self.min_cut_normal) if self.min_cut_normal is not None else None,
            "associated_cut_id": self.associated_cut_id,
            "half_label": self.half_label,
            "source_face_refs": loc_d["source_face_refs"],
            "note_tr": self.note_tr,
        }


@dataclass
class CandidateCutRecord:
    """Validated geometric cut candidate (product anatomical cut OR mold parting cut)."""
    cut_id: str
    cut_kind: str  # PRODUCT_ANATOMICAL | MOLD_PARTING_PRIMARY | MOLD_PARTING_LOCAL | USER_CURVE
    origin_mm: Optional[Tuple[float, float, float]] = None
    normal: Optional[Tuple[float, float, float]] = None
    region_a: str = ""
    region_b: str = ""
    curve_points_mm: List[Tuple[float, float, float]] = field(default_factory=list)
    geometrically_valid: bool = False
    validation_state: str = STATE_CANDIDATE
    confidence: float = 0.0
    accuracy_class: str = ACC_SAMPLED
    failure_reason: str = ""
    label_tr: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cut_id": self.cut_id,
            "cut_kind": self.cut_kind,
            "origin_mm": list(self.origin_mm) if self.origin_mm is not None else None,
            "normal": list(self.normal) if self.normal is not None else None,
            "region_a": self.region_a,
            "region_b": self.region_b,
            "curve_point_count": len(self.curve_points_mm),
            "curve_points_mm": [list(p) for p in self.curve_points_mm[:48]],
            "geometrically_valid": bool(self.geometrically_valid),
            "validation_state": self.validation_state,
            "confidence": round(float(self.confidence), 3),
            "accuracy_class": self.accuracy_class,
            "failure_reason": self.failure_reason,
            "label_tr": self.label_tr,
        }


def validate_raw_parting_candidate(
    raw: Dict[str, Any],
    bbox_min_mm: Sequence[float],
    bbox_max_mm: Sequence[float],
    *,
    cut_kind: str = "MOLD_PARTING_LOCAL",
) -> CandidateCutRecord:
    """Geometrically verify a raw planner candidate before letting it inform strategy feasibility."""
    cid = str(raw.get("candidate_id") or raw.get("cut_id") or "CUT_UNKNOWN")
    org = raw.get("origin") or raw.get("origin_mm")
    nrm = raw.get("normal")
    if not _is_finite_vec3(org) or not _is_finite_vec3(nrm):
        return CandidateCutRecord(
            cut_id=cid, cut_kind=cut_kind, geometrically_valid=False,
            validation_state=STATE_INFEASIBLE, failure_reason="NON_FINITE_PLANE",
            label_tr=str(raw.get("label_tr", "")),
        )
    o = _to_vec3(org, 3)
    nl = math.sqrt(float(nrm[0]) ** 2 + float(nrm[1]) ** 2 + float(nrm[2]) ** 2)
    if nl < 1e-6:
        return CandidateCutRecord(
            cut_id=cid, cut_kind=cut_kind, origin_mm=o, geometrically_valid=False,
            validation_state=STATE_INFEASIBLE, failure_reason="ZERO_NORMAL",
            label_tr=str(raw.get("label_tr", "")),
        )
    nu = (round(float(nrm[0]) / nl, 5), round(float(nrm[1]) / nl, 5), round(float(nrm[2]) / nl, 5))

    # Plane must actually intersect the source bounding box (at least one corner on each side!)
    dots = []
    for x in (float(bbox_min_mm[0]), float(bbox_max_mm[0])):
        for y in (float(bbox_min_mm[1]), float(bbox_max_mm[1])):
            for z in (float(bbox_min_mm[2]), float(bbox_max_mm[2])):
                dots.append((x - o[0]) * nu[0] + (y - o[1]) * nu[1] + (z - o[2]) * nu[2])
    if min(dots) >= -0.05 or max(dots) <= 0.05:
        return CandidateCutRecord(
            cut_id=cid, cut_kind=cut_kind, origin_mm=o, normal=nu,
            geometrically_valid=False, validation_state=STATE_INFEASIBLE,
            failure_reason="PLANE_OUTSIDE_SOURCE_BBOX",
            label_tr=str(raw.get("label_tr", "")),
        )

    return CandidateCutRecord(
        cut_id=cid,
        cut_kind=cut_kind,
        origin_mm=o,
        normal=nu,
        region_a=str(raw.get("target_region", "")),
        geometrically_valid=True,
        validation_state=STATE_CANDIDATE,
        confidence=float(raw.get("confidence", 0.65)),
        accuracy_class=ACC_SAMPLED,
        label_tr=str(raw.get("label_tr", "")),
    )


@dataclass
class StrategyEvaluationV93:
    """5-State Strategy Evaluation with guaranteed blocker-to-state-to-score consistency."""
    strategy_id: str
    title_tr: str
    hard_blockers: List[str] = field(default_factory=list)
    estimated_parts: int = 2
    generated_parts: int = 0
    validated_parts: int = 0
    base_score: float = 0.0
    score: float = 0.0
    lifecycle_state: str = STATE_CANDIDATE
    feasible: bool = True
    reason_tr: str = ""
    required_cut_candidates_count: int = 0
    validated_cut_candidates_count: int = 0
    demolding_material_class: str = MAT_RIGID_SOLID
    accuracy_class: str = ACC_SAMPLED

    def __post_init__(self) -> None:
        self.recompute_state_and_score()

    def add_blocker(self, blocker_tr: str) -> None:
        if blocker_tr and blocker_tr not in self.hard_blockers:
            self.hard_blockers.append(blocker_tr)
        self.recompute_state_and_score()

    def recompute_state_and_score(self) -> None:
        """Enforce hard gates unconditionally — called on init AND after ANY blocker mutation!"""
        if self.lifecycle_state not in VALID_STRATEGY_STATES:
            self.lifecycle_state = STATE_INFEASIBLE
        if len(self.hard_blockers) > 0:
            self.lifecycle_state = STATE_INFEASIBLE
            self.feasible = False
            self.score = round(min(float(self.base_score) * 0.35, 39.9), 2)
            self.reason_tr = "; ".join(self.hard_blockers)
        else:
            if self.lifecycle_state == STATE_INFEASIBLE:
                self.lifecycle_state = STATE_CANDIDATE
            self.feasible = True
            self.score = round(float(self.base_score), 2)

    def promote_generated(self, generated_parts: int) -> None:
        self.generated_parts = int(generated_parts)
        if self.feasible and self.generated_parts > 0:
            self.lifecycle_state = STATE_GENERATED

    def promote_validated(self, validated_parts: int, *, production_ready: bool = False) -> None:
        self.validated_parts = int(validated_parts)
        if self.feasible and self.validated_parts > 0:
            self.lifecycle_state = STATE_PRODUCTION_READY if production_ready else STATE_VALIDATED

    def to_dict(self) -> Dict[str, Any]:
        # Always guarantee state & feasible are freshly synchronized right before serialization!
        self.recompute_state_and_score()
        return {
            "strategy_id": self.strategy_id,
            "title_tr": self.title_tr,
            "lifecycle_state": self.lifecycle_state,
            "feasible": bool(self.feasible),
            "hard_blockers": list(self.hard_blockers),
            "estimated_parts": int(self.estimated_parts),
            "generated_parts": int(self.generated_parts),
            "validated_parts": int(self.validated_parts),
            "score": round(float(self.score), 2),
            "reason_tr": self.reason_tr,
            "required_cut_candidates_count": int(self.required_cut_candidates_count),
            "validated_cut_candidates_count": int(self.validated_cut_candidates_count),
            "demolding_material_class": self.demolding_material_class,
            "accuracy_class": self.accuracy_class,
        }


@dataclass
class SourceMeshValidationRecord:
    """Full source mesh integrity & before/after repair audit record (Phase 0/2 — v9.4 upgraded)."""
    source_name: str
    source_sha256: str
    vertices: int = 0
    triangles: int = 0
    non_finite_verts: int = 0
    open_edges: int = 0
    non_manifold_edges: int = 0
    non_manifold_verts: int = 0
    degenerate_tris: int = 0
    zero_area_faces: int = 0
    duplicate_verts: int = 0
    duplicate_faces: int = 0
    inconsistent_winding_edges: int = 0
    self_intersecting_pairs: Optional[int] = None
    self_intersection_checked: bool = False
    self_intersection_status: str = "NOT_RUN"  # PASS | FAIL | NOT_RUN | INCONCLUSIVE
    self_intersection_method: str = "NONE"     # EXACT_BVH | SAMPLED_BVH | NONE
    connected_components: int = 0
    nested_shell_count: int = 0
    euler_characteristic: Optional[int] = None
    aspect_ratio: float = 1.0
    signed_volume_mm3: Optional[float] = None
    abs_volume_mm3: float = 0.0
    solid_volume_reliable: bool = False
    volume_inverted: bool = False
    surface_area_mm2: float = 0.0
    bbox_size_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale_valid: bool = True
    is_watertight: bool = False
    product_genus_exact: Optional[int] = None
    source_quality_class: str = "INVALID"  # VALID_SOLID | VALID_SURFACE | REPAIRABLE | INVALID | REQUIRES_USER_DECISION
    severity: str = "SAFE"  # SAFE | WARNING | CRITICAL | UNPROCESSABLE
    critical_blockers: List[str] = field(default_factory=list)
    warnings_tr: List[str] = field(default_factory=list)
    repair_applied: bool = False
    repair_safe: bool = True
    post_repair_revalidated: bool = False
    post_repair_summary: Optional[Dict[str, Any]] = None
    accuracy_class: str = ACC_EXACT

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_calibrated_part_count(
    *,
    collar_genus: int,
    blocked_vol_mm3: float,
    product_vol_mm3: float,
    two_part_green_pct: float,
    unreachable_red_pct: float,
    set_cover_dirs: int,
    lock_clusters: int,
) -> Tuple[int, int]:
    """Calibrated, non-saturated rigid part-count estimate (replaces v9.2's hard 32p saturation!).

    Uses continuous physical indicators (blocked fraction of product volume, collar genus,
    set-cover directions, and distinct spatial clusters) so simple, medium, and extreme models
    produce distinct realistic part estimates instead of clamping 13/14 models to 32!
    """
    blk_pct = 100.0 * float(blocked_vol_mm3) / max(float(product_vol_mm3), 1.0)
    if collar_genus == 0 and blocked_vol_mm3 <= 1.8 and two_part_green_pct >= 94.0 and unreachable_red_pct < 0.3:
        return 2, 2

    # Base 2 halves + collar breakers (~1.5..2 per distinct collar, sublinear above 8) +
    # directional faces (set_cover - 2) + volume-fraction lock complexity (0..10)
    collar_term = min(collar_genus, 6) * 1.6 + max(0, collar_genus - 6) * 0.6
    dir_term = max(0, int(set_cover_dirs) - 2) * 1.15
    vol_term = min(12.0, math.sqrt(max(blk_pct, 0.0)) * 1.35)
    cluster_term = min(6.0, float(lock_clusters) * 0.45)
    red_term = min(6.0, float(unreachable_red_pct) * 1.1)

    est_raw = 2.0 + collar_term + dir_term + vol_term + cluster_term + red_term
    # Round to even practical count (min 4 when 2-part fails, NO artificial clamp at 32!)
    est_min = max(4, int(round(est_raw * 0.78 / 2.0) * 2))
    est_max = max(est_min + 2, int(round(est_raw * 1.18 / 2.0) * 2))
    return est_min, est_max
