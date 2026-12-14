# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""EasyMold v9.4.0 — Stage B: Single-Source Validation Contracts, 16-Check Matrix & Transparent Scoring.

Eliminates ALL v9.3.0 reporting and validation ambiguities:
  1. Explicit 5-state check statuses: PASS | FAIL | NOT_RUN | INCONCLUSIVE | NOT_APPLICABLE.
     An unchecked test is NEVER serialized as 0 or PASS.
  2. Explicit 8-state production readiness lifecycle:
     ANALYSIS_COMPLETE | GEOMETRICALLY_VALID | MOLD_GENERATED | PHYSICALLY_VALIDATED |
     PRODUCTION_READY | REQUIRES_REPAIR | REQUIRES_USER_DECISION | PRODUCTION_BLOCKED.
     PRODUCTION_READY is strictly gated on ALL 16 mandatory checks passing.
  3. Separate `LockedVolumeMetrics` fields so discrete C++ peak step overlap and continuous
     Z-buffer swept lock prism can NEVER be conflated between JSON and HTML reports.
  4. Structured `ContourLoopRecord` so multi-contour slices (e.g., KARTAAAL 5-loop neck cut)
     preserve every independent closed loop with unique ID, winding, closure, and area.
  5. Transparent `EngineeringScoreBreakdown` replacing hardcoded constant `92` scores.
  6. Non-overlapping `PhaseTimingBreakdown` so wall-clock, CPU time, and per-phase sums reconcile.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ── Explicit 5-State Check Statuses ──────────────────────────────────────────────────────────
CHECK_PASS = "PASS"
CHECK_FAIL = "FAIL"
CHECK_NOT_RUN = "NOT_RUN"
CHECK_INCONCLUSIVE = "INCONCLUSIVE"
CHECK_NOT_APPLICABLE = "NOT_APPLICABLE"
VALID_CHECK_STATUSES = (
    CHECK_PASS,
    CHECK_FAIL,
    CHECK_NOT_RUN,
    CHECK_INCONCLUSIVE,
    CHECK_NOT_APPLICABLE,
)

# ── Explicit 8-State Production Readiness States ─────────────────────────────────────────────
PROD_ANALYSIS_COMPLETE = "ANALYSIS_COMPLETE"
PROD_GEOMETRICALLY_VALID = "GEOMETRICALLY_VALID"
PROD_MOLD_GENERATED = "MOLD_GENERATED"
PROD_PHYSICALLY_VALIDATED = "PHYSICALLY_VALIDATED"
PROD_READY = "PRODUCTION_READY"
PROD_REQUIRES_REPAIR = "REQUIRES_REPAIR"
PROD_REQUIRES_USER_DECISION = "REQUIRES_USER_DECISION"
PROD_BLOCKED = "PRODUCTION_BLOCKED"

# ── Explicit 5-Class Source Mesh Quality States ──────────────────────────────────────────────
SRC_VALID_SOLID = "VALID_SOLID"
SRC_VALID_SURFACE = "VALID_SURFACE"
SRC_REPAIRABLE = "REPAIRABLE"
SRC_INVALID = "INVALID"
SRC_REQUIRES_USER_DECISION = "REQUIRES_USER_DECISION"

# ── Accuracy Classes ─────────────────────────────────────────────────────────────────────────
ACC_EXACT = "EXACT"
ACC_EXACT_DISCRETE_STEP = "EXACT_DISCRETE_N_STEP"
ACC_CONSERVATIVE_BOUND = "CONSERVATIVE_BOUND"
ACC_SAMPLED_APPROX = "SAMPLED_APPROX"
ACC_HEURISTIC_NON_CFD = "HEURISTIC_NON_CFD"

# ── 16 Mandatory Validation Check IDs (ordered) ──────────────────────────────────────────────
MANDATORY_16_CHECKS: Tuple[str, ...] = (
    "source_mesh_integrity",
    "cut_geometry",
    "contour_integrity",
    "volume_conservation",
    "component_topology",
    "mold_cavity_generation",
    "submold_validation",
    "collision_testing",
    "demolding_simulation",
    "extraction_sequence",
    "assembly_validation",
    "connector_validation",
    "wall_thickness",
    "channel_validation",
    "export_validation",
    "stl_round_trip",
)

# ── Configurable Default Engineering Score Weights (documented, PROVISIONAL until calibrated) ─
DEFAULT_SCORE_WEIGHTS: Dict[str, float] = {
    "locked_volume_reduction": 0.16,
    "demolding_success": 0.18,
    "collision_free_extraction": 0.15,
    "component_count_efficiency": 0.12,
    "structural_wall_integrity": 0.10,
    "connector_reliability": 0.08,
    "assembly_simplicity": 0.07,
    "manufacturing_feasibility": 0.07,
    "geometric_accuracy": 0.05,
    "computational_cost": 0.02,
}


def make_analysis_id(source_sha256: str, code_version: str = "9.4.0", config_tag: str = "default") -> str:
    h = hashlib.sha256(f"{source_sha256}|{code_version}|{config_tag}".encode("utf-8")).hexdigest()
    return f"EM94-{h[:16].upper()}"


@dataclass
class ContourLoopRecord:
    """Independent closed or open 3D cut contour loop — NEVER merged with disjoint sibling loops."""
    contour_id: str
    ordered_vertices_mm: List[Tuple[float, float, float]]
    is_closed: bool
    winding_orientation: str  # CCW | CW | DEGENERATE
    area_mm2: float
    perimeter_mm: float
    inscribed_r_mm: float
    centroid_mm: Tuple[float, float, float]
    parent_component: str = "WHOLE_BODY"
    intersection_relations: List[str] = field(default_factory=list)
    coordinate_space: str = "WORLD_MM"
    unit: str = "mm"
    geometric_tolerance_mm: float = 0.05
    validation_status: str = CHECK_PASS
    failure_reason: str = ""

    def to_dict(self, max_pts: int = 48) -> Dict[str, Any]:
        pts = self.ordered_vertices_mm
        if len(pts) > max_pts:
            step = max(1, len(pts) // max_pts)
            pts_out = [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in pts[::step][:max_pts]]
        else:
            pts_out = [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in pts]
        return {
            "contour_id": self.contour_id,
            "vertex_count_original": len(self.ordered_vertices_mm),
            "vertex_count_serialized": len(pts_out),
            "ordered_vertices_mm": pts_out,
            "is_closed": bool(self.is_closed),
            "winding_orientation": self.winding_orientation,
            "area_mm2": round(float(self.area_mm2), 3),
            "perimeter_mm": round(float(self.perimeter_mm), 3),
            "inscribed_r_mm": round(float(self.inscribed_r_mm), 3),
            "centroid_mm": [round(float(c), 3) for c in self.centroid_mm],
            "parent_component": self.parent_component,
            "intersection_relations": list(self.intersection_relations),
            "coordinate_space": self.coordinate_space,
            "unit": self.unit,
            "geometric_tolerance_mm": float(self.geometric_tolerance_mm),
            "validation_status": self.validation_status,
            "failure_reason": self.failure_reason,
        }


@dataclass
class LockedVolumeMetrics:
    """Explicit separation of discrete C++ peak overlap vs continuous Z-buffer swept lock prism."""
    pull_dir: Tuple[float, float, float] = (0.0, 1.0, 0.0)
    cpp_peak_step_overlap_mm3: Optional[float] = None
    cpp_peak_step_overlap_pct: Optional[float] = None
    cpp_step_count: int = 0
    cpp_accuracy_class: str = ACC_EXACT_DISCRETE_STEP
    cpp_status: str = CHECK_NOT_RUN

    zbuf_continuous_swept_lock_mm3: Optional[float] = None
    zbuf_continuous_swept_lock_pct: Optional[float] = None
    zbuf_pixel_mm: Optional[float] = None
    zbuf_accuracy_class: str = ACC_SAMPLED_APPROX
    zbuf_status: str = CHECK_NOT_RUN

    unit: str = "mm3"
    coordinate_space: str = "WORLD_MM"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pull_dir": [round(float(x), 4) for x in self.pull_dir],
            "cpp_peak_step_overlap_mm3": round(float(self.cpp_peak_step_overlap_mm3), 2) if self.cpp_peak_step_overlap_mm3 is not None else None,
            "cpp_peak_step_overlap_pct": round(float(self.cpp_peak_step_overlap_pct), 2) if self.cpp_peak_step_overlap_pct is not None else None,
            "cpp_step_count": int(self.cpp_step_count),
            "cpp_accuracy_class": self.cpp_accuracy_class,
            "cpp_status": self.cpp_status,
            "zbuf_continuous_swept_lock_mm3": round(float(self.zbuf_continuous_swept_lock_mm3), 2) if self.zbuf_continuous_swept_lock_mm3 is not None else None,
            "zbuf_continuous_swept_lock_pct": round(float(self.zbuf_continuous_swept_lock_pct), 2) if self.zbuf_continuous_swept_lock_pct is not None else None,
            "zbuf_pixel_mm": round(float(self.zbuf_pixel_mm), 3) if self.zbuf_pixel_mm is not None else None,
            "zbuf_accuracy_class": self.zbuf_accuracy_class,
            "zbuf_status": self.zbuf_status,
            "unit": self.unit,
            "coordinate_space": self.coordinate_space,
        }


@dataclass
class PhaseTimingBreakdown:
    """Strictly non-overlapping phase timings + wall-clock & CPU telemetry."""
    load_s: float = 0.0
    source_validation_s: float = 0.0
    analysis_s: float = 0.0
    cut_planning_s: float = 0.0
    mold_generation_s: float = 0.0
    demold_simulation_s: float = 0.0
    local_repair_s: float = 0.0
    export_roundtrip_s: float = 0.0
    reporting_s: float = 0.0
    wall_clock_s: float = 0.0
    cpu_time_s: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        phase_sum = (
            self.load_s + self.source_validation_s + self.analysis_s + self.cut_planning_s
            + self.mold_generation_s + self.demold_simulation_s + self.local_repair_s
            + self.export_roundtrip_s + self.reporting_s
        )
        wc = self.wall_clock_s if self.wall_clock_s > 0.0 else phase_sum
        return {
            "load_s": round(float(self.load_s), 3),
            "source_validation_s": round(float(self.source_validation_s), 3),
            "analysis_s": round(float(self.analysis_s), 3),
            "cut_planning_s": round(float(self.cut_planning_s), 3),
            "mold_generation_s": round(float(self.mold_generation_s), 3),
            "demold_simulation_s": round(float(self.demold_simulation_s), 3),
            "local_repair_s": round(float(self.local_repair_s), 3),
            "export_roundtrip_s": round(float(self.export_roundtrip_s), 3),
            "reporting_s": round(float(self.reporting_s), 3),
            "phase_sum_s": round(float(phase_sum), 3),
            "wall_clock_s": round(float(wc), 3),
            "unallocated_delta_s": round(float(wc - phase_sum), 3),
            "cpu_time_s": round(float(self.cpu_time_s), 3),
        }


@dataclass
class ValidationCheckItem:
    """Single atomic check inside the 16-check ValidationMatrixV94."""
    check_id: str
    status: str = CHECK_NOT_RUN
    accuracy_class: str = ACC_SAMPLED_APPROX
    evidence: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)
    threshold_calibration: str = "PROVISIONAL"  # PROVISIONAL | BENCHMARK_CALIBRATED

    def __post_init__(self) -> None:
        if self.status not in VALID_CHECK_STATUSES:
            self.status = CHECK_INCONCLUSIVE

    def to_dict(self) -> Dict[str, Any]:
        return {
            "check_id": self.check_id,
            "status": self.status,
            "accuracy_class": self.accuracy_class,
            "evidence": self.evidence,
            "metrics": dict(self.metrics),
            "threshold_calibration": self.threshold_calibration,
        }


class ValidationMatrixV94:
    """16-check independent validation matrix enforcing hard production readiness rules."""

    def __init__(self) -> None:
        self.checks: Dict[str, ValidationCheckItem] = {
            cid: ValidationCheckItem(check_id=cid, status=CHECK_NOT_RUN, evidence="Henüz çalıştırılmadı.")
            for cid in MANDATORY_16_CHECKS
        }

    def set_check(
        self,
        check_id: str,
        status: str,
        *,
        evidence: str = "",
        accuracy_class: str = ACC_SAMPLED_APPROX,
        metrics: Optional[Dict[str, Any]] = None,
        threshold_calibration: str = "PROVISIONAL",
    ) -> None:
        if check_id not in self.checks:
            raise KeyError(f"Unknown validation check_id: {check_id}")
        self.checks[check_id] = ValidationCheckItem(
            check_id=check_id,
            status=status,
            accuracy_class=accuracy_class,
            evidence=evidence,
            metrics=dict(metrics or {}),
            threshold_calibration=threshold_calibration,
        )

    def get_status(self, check_id: str) -> str:
        return self.checks[check_id].status

    def failed_checks(self) -> List[str]:
        return [cid for cid, it in self.checks.items() if it.status == CHECK_FAIL]

    def not_run_checks(self) -> List[str]:
        return [cid for cid, it in self.checks.items() if it.status == CHECK_NOT_RUN]

    def inconclusive_checks(self) -> List[str]:
        return [cid for cid, it in self.checks.items() if it.status == CHECK_INCONCLUSIVE]

    def passed_checks(self) -> List[str]:
        return [cid for cid, it in self.checks.items() if it.status == CHECK_PASS]

    def is_production_ready(self) -> bool:
        """Strictly True ONLY when ALL 16 mandatory checks are PASS (zero FAIL, NOT_RUN, INCONCLUSIVE)."""
        for cid in MANDATORY_16_CHECKS:
            st = self.checks[cid].status
            if st != CHECK_PASS:
                return False
        return True

    def compute_readiness_state(self, *, source_requires_user: bool = False) -> str:
        """Derive exact 8-state production readiness from measured check results — NEVER hardcoded."""
        if self.is_production_ready():
            return PROD_READY
        if source_requires_user:
            return PROD_REQUIRES_USER_DECISION
        if self.get_status("source_mesh_integrity") == CHECK_FAIL:
            return PROD_BLOCKED

        # Check if full physical simulation passed even if export/round-trip still pending
        phys_ids = ("mold_cavity_generation", "submold_validation", "collision_testing", "demolding_simulation", "extraction_sequence", "assembly_validation")
        if all(self.get_status(k) == CHECK_PASS for k in phys_ids):
            if any(self.get_status(k) == CHECK_FAIL for k in ("connector_validation", "wall_thickness", "channel_validation", "export_validation", "stl_round_trip")):
                return PROD_REQUIRES_REPAIR
            return PROD_PHYSICALLY_VALIDATED

        if self.get_status("mold_cavity_generation") == CHECK_PASS:
            if any(self.get_status(k) == CHECK_FAIL for k in ("collision_testing", "demolding_simulation", "extraction_sequence", "submold_validation")):
                return PROD_REQUIRES_REPAIR
            return PROD_MOLD_GENERATED

        if self.get_status("source_mesh_integrity") == CHECK_PASS and self.get_status("cut_geometry") == CHECK_PASS and self.get_status("contour_integrity") == CHECK_PASS:
            return PROD_GEOMETRICALLY_VALID

        if len(self.failed_checks()) > 0:
            return PROD_REQUIRES_REPAIR
        return PROD_ANALYSIS_COMPLETE

    def to_dict(self, *, source_requires_user: bool = False) -> Dict[str, Any]:
        readiness = self.compute_readiness_state(source_requires_user=source_requires_user)
        return {
            "production_readiness": readiness,
            "production_ready": readiness == PROD_READY,
            "counts": {
                "total": len(MANDATORY_16_CHECKS),
                "PASS": len(self.passed_checks()),
                "FAIL": len(self.failed_checks()),
                "NOT_RUN": len(self.not_run_checks()),
                "INCONCLUSIVE": len(self.inconclusive_checks()),
                "NOT_APPLICABLE": sum(1 for it in self.checks.values() if it.status == CHECK_NOT_APPLICABLE),
            },
            "failed_check_ids": self.failed_checks(),
            "not_run_check_ids": self.not_run_checks(),
            "inconclusive_check_ids": self.inconclusive_checks(),
            "checks": {cid: self.checks[cid].to_dict() for cid in MANDATORY_16_CHECKS},
        }


def compute_engineering_score(
    *,
    validation_matrix: ValidationMatrixV94,
    lock_reduction_pct: float = 0.0,
    demolding_pass_ratio: float = 0.0,
    collision_free_ratio: float = 0.0,
    total_mold_components: int = 0,
    ideal_component_target: int = 6,
    min_wall_mm: float = 0.0,
    target_wall_mm: float = 6.0,
    connector_pass_ratio: float = 0.0,
    assembly_depth: int = 1,
    fits_build_volume: bool = True,
    volume_conservation_pct: float = 0.0,
    elapsed_s: float = 10.0,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Compute a transparent, geometry-sensitive 0..100 engineering score with component breakdown.

    An aggregate score NEVER overrides failed mandatory checks: if any mandatory check is FAIL,
    `capped_by_hard_failure=True` and `effective_score` is explicitly capped <= 49.0!
    """
    w = dict(DEFAULT_SCORE_WEIGHTS)
    if weights:
        w.update(weights)
    w_sum = sum(w.values()) or 1.0
    w = {k: v / w_sum for k, v in w.items()}

    # 1. Locked-volume reduction (0..100; negative lock change gives 0!)
    s_lock = max(0.0, min(100.0, float(lock_reduction_pct)))
    # 2. Demolding success ratio (0..1 -> 0..100)
    s_demold = max(0.0, min(100.0, float(demolding_pass_ratio) * 100.0))
    # 3. Collision-free component ratio (0..1 -> 0..100)
    s_coll = max(0.0, min(100.0, float(collision_free_ratio) * 100.0))
    # 4. Component count efficiency (penalizes excessive fragmentation cleanly; 0 parts -> 0)
    if total_mold_components <= 0:
        s_parts = 0.0
    else:
        excess = max(0, int(total_mold_components) - int(ideal_component_target))
        s_parts = max(5.0, min(100.0, 100.0 - 2.6 * excess - (0.08 * excess * excess)))
    # 5. Structural wall integrity
    s_wall = max(0.0, min(100.0, 100.0 * (float(min_wall_mm) / max(float(target_wall_mm), 1.0)))) if min_wall_mm > 0 else 0.0
    # 6. Connector reliability
    s_conn = max(0.0, min(100.0, float(connector_pass_ratio) * 100.0))
    # 7. Assembly simplicity (fewer sequential dependency stages = simpler)
    s_asm = max(10.0, min(100.0, 100.0 - 8.5 * max(0, int(assembly_depth) - 1))) if total_mold_components > 0 else 0.0
    # 8. Manufacturing feasibility (print build volume + round-trip)
    rt_ok = validation_matrix.get_status("stl_round_trip") == CHECK_PASS
    s_mfg = (60.0 if fits_build_volume else 10.0) + (40.0 if rt_ok else 0.0)
    # 9. Geometric accuracy (volume conservation closeness to 100%)
    if volume_conservation_pct <= 0.0:
        s_geo = 0.0
    else:
        s_geo = max(0.0, min(100.0, 100.0 - abs(100.0 - float(volume_conservation_pct)) * 6.0))
    # 10. Computational cost (fast <=10s = 100, degrades gracefully toward 120s)
    s_cost = max(15.0, min(100.0, 100.0 - max(0.0, float(elapsed_s) - 8.0) * 0.75))

    raw_terms = {
        "locked_volume_reduction": round(s_lock, 2),
        "demolding_success": round(s_demold, 2),
        "collision_free_extraction": round(s_coll, 2),
        "component_count_efficiency": round(s_parts, 2),
        "structural_wall_integrity": round(s_wall, 2),
        "connector_reliability": round(s_conn, 2),
        "assembly_simplicity": round(s_asm, 2),
        "manufacturing_feasibility": round(s_mfg, 2),
        "geometric_accuracy": round(s_geo, 2),
        "computational_cost": round(s_cost, 2),
    }
    contributions = {k: round(raw_terms[k] * w[k], 2) for k in raw_terms}
    raw_total = round(sum(contributions.values()), 2)

    failed = validation_matrix.failed_checks()
    not_run = validation_matrix.not_run_checks()
    capped = False
    eff_score = raw_total
    if len(failed) > 0:
        eff_score = min(raw_total, 49.0)
        capped = True
    elif len(not_run) > 0:
        eff_score = min(raw_total, 74.0)
        capped = True

    return {
        "raw_weighted_score": raw_total,
        "effective_score": round(eff_score, 2),
        "capped_by_incomplete_or_failed_gates": capped,
        "failed_gates_count": len(failed),
        "not_run_gates_count": len(not_run),
        "weights": {k: round(v, 4) for k, v in w.items()},
        "sub_scores_0_100": raw_terms,
        "weighted_contributions": contributions,
        "calibration_status": "PROVISIONAL",
    }
