# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""8-Criteria Weighted Multi-Variant Scoring & Ranking Engine (Stage 10C).

Pure read-only scorer over `variant_runner.VariantResult` outputs:
- Never calls any geometry, demolding, fastening, mechanical safety, or export engine
- 8 normalized criteria with user-editable weights (sum=0 -> equal + WEIGHTS_ZERO;
  negative -> FAIL WEIGHTS_NEGATIVE; single weight >90% -> WARNING WEIGHT_IMBALANCE)
- Strict distinction: All-SKIP (winner_id=None, status=SKIP) vs All-FAIL (least-bad winner,
  status=WARNING, "ÜRETİME GÖNDERME") vs Mixed
- Deterministic tie-break: MINIMAL > SYMMETRIC > SAFETY
- Criterion 4 (material efficiency) uses mold material density (ESTIMATED_DEFAULT +
  WARNING: DENSITY_MISSING if mold_profile lacks an explicit `density` field)
"""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"
SKIP = "SKIP"
TIMEOUT = "TIMEOUT"
CANCELLED = "CANCELLED"
CRASHED = "CRASHED"

CRITERIA_NAMES = (
    "demold_safety",
    "fastening_integrity",
    "sealing_leak_safety",
    "material_efficiency",
    "part_count_simplicity",
    "wall_printability",
    "bending_clamping_stability",
    "mesh_gate_readiness",
)

DEFAULT_WEIGHTS: Dict[str, float] = {
    "demold_safety": 0.20,
    "fastening_integrity": 0.15,
    "sealing_leak_safety": 0.18,
    "material_efficiency": 0.10,
    "part_count_simplicity": 0.12,
    "wall_printability": 0.10,
    "bending_clamping_stability": 0.10,
    "mesh_gate_readiness": 0.05,
}

# Deterministic tie-break priority: MINIMAL > SYMMETRIC > SAFETY
_TIE_BREAK_RANK = {
    "MINIMAL": 0,
    "MINIMAL_SPLIT": 0,
    "SYMMETRIC": 1,
    "SYMMETRIC_SPLIT": 1,
    "SAFETY": 2,
    "SAFETY_FIRST": 2,
}

_ESTIMATED_MOLD_DENSITY_G_CM3 = {
    "PLA": 1.24,
    "PETG": 1.27,
    "ABS": 1.04,
    "ASA": 1.07,
    "UV_RESIN": 1.18,
    "TOUGH_RESIN": 1.15,
    "CUSTOM": 1.15,
}


@dataclass
class VariantScore:
    variant_id: str
    strategy: str
    variant_status: str
    eligible: bool
    final_score: float
    criteria_scores: Dict[str, float] = field(default_factory=dict)
    stage_summary: Dict[str, str] = field(default_factory=dict)
    rationale: str = ""
    mold_density_g_cm3: float = 1.15
    rank: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "variant_id": self.variant_id,
            "strategy": self.strategy,
            "variant_status": self.variant_status,
            "eligible": bool(self.eligible),
            "final_score": round(float(self.final_score), 4),
            "criteria_scores": {k: round(float(v), 3) for k, v in sorted(self.criteria_scores.items())},
            "stage_summary": dict(self.stage_summary),
            "rationale": self.rationale,
            "mold_density_g_cm3": round(float(self.mold_density_g_cm3), 3),
            "rank": int(self.rank),
        }


@dataclass
class ScoringReport:
    winner_id: Optional[str]
    runner_up_id: Optional[str]
    margin: float
    status: str  # PASS / WARNING / FAIL / SKIP
    scores: List[VariantScore] = field(default_factory=list)
    normalized_weights: Dict[str, float] = field(default_factory=dict)
    mold_density_g_cm3: float = 1.15
    warnings: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    label: str = "WEIGHTED_SCORING_ENGINE (deterministic, user-editable weights)"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "winner_id": self.winner_id,
            "runner_up_id": self.runner_up_id,
            "margin": round(float(self.margin), 4),
            "status": self.status,
            "mold_density_g_cm3": round(float(self.mold_density_g_cm3), 3),
            "normalized_weights": {k: round(float(v), 6) for k, v in sorted(self.normalized_weights.items())},
            "warnings": list(self.warnings),
            "reasons": list(self.reasons),
            "label": self.label,
            "scores": [s.to_dict() for s in self.scores],
        }


def _status_points(st: str) -> float:
    s = str(st or "").upper()
    if s == PASS:
        return 100.0
    if s == WARNING:
        return 65.0
    if s == FAIL:
        return 15.0
    if s == SKIP:
        return 50.0
    return 0.0


def _resolve_weights(weights: Any) -> Tuple[Optional[Dict[str, float]], List[str], Optional[str]]:
    """Validate and normalize 8 criterion weights.

    Returns `(norm_weights, warnings, fatal_error)`.
    """
    warns: List[str] = []
    if weights is None:
        raw = dict(DEFAULT_WEIGHTS)
    elif isinstance(weights, (list, tuple)):
        if len(weights) != len(CRITERIA_NAMES):
            return None, warns, f"WEIGHTS_INVALID: 8 ağırlık bekleniyor, {len(weights)} verildi"
        raw = {name: float(val) for name, val in zip(CRITERIA_NAMES, weights)}
    elif isinstance(weights, dict):
        raw = {name: float(weights.get(name, DEFAULT_WEIGHTS[name])) for name in CRITERIA_NAMES}
    else:
        return None, warns, "WEIGHTS_INVALID: Geçersiz ağırlık tipi"

    for k, v in raw.items():
        if not math.isfinite(v):
            return None, warns, f"WEIGHTS_INVALID: {k} sonlu değil"
        if v < 0.0:
            return None, warns, f"WEIGHTS_NEGATIVE: {k}={v} negatif olamaz"

    total = sum(raw.values())
    if total <= 1e-12:
        eq = 1.0 / float(len(CRITERIA_NAMES))
        warns.append("WEIGHTS_ZERO: Tüm ağırlıklar 0; 8 kriter eşit (1/8) ağırlıklandırıldı")
        return {k: eq for k in CRITERIA_NAMES}, warns, None

    norm = {k: v / total for k, v in raw.items()}
    max_w = max(norm.values())
    if max_w > 0.90 + 1e-9:
        top_k = max(norm.items(), key=lambda kv: kv[1])[0]
        warns.append(
            f"WEIGHT_IMBALANCE: {top_k} ağırlığı %{max_w * 100.0:.1f} > %90 — skor tek kritere bağlı, diğerleri etkisiz"
        )
    return norm, warns, None


def _resolve_mold_density(mold_profile: Any) -> Tuple[float, Optional[str]]:
    """Extract mold (3D print) material density in g/cm^3; emit DENSITY_MISSING warning if default used."""
    if mold_profile is not None:
        d = mold_profile.get("density") if isinstance(mold_profile, dict) else getattr(mold_profile, "density", None)
        if d is not None and math.isfinite(float(d)) and float(d) > 0.0:
            return float(d), None
        mid = str(mold_profile.get("id", "PLA") if isinstance(mold_profile, dict) else getattr(mold_profile, "id", "PLA")).upper()
        return _ESTIMATED_MOLD_DENSITY_G_CM3.get(mid, 1.15), (
            f"DENSITY_MISSING: Kalıp profilinde ({mid}) density alanı yok; ESTIMATED_DEFAULT "
            f"({_ESTIMATED_MOLD_DENSITY_G_CM3.get(mid, 1.15):.2f} g/cm³) kullanıldı"
        )
    return 1.15, "DENSITY_MISSING: Kalıp profili verilmedi; ESTIMATED_DEFAULT (1.15 g/cm³) kullanıldı"


def _field(res: Any, key: str, default: Any = None) -> Any:
    if isinstance(res, dict):
        return res.get(key, default)
    return getattr(res, key, default)


def score_variants(
    results: List[Any],
    weights: Any = None,
    mold_profile: Any = None,
) -> ScoringReport:
    """Deterministically score & rank `VariantResult` list across 8 weighted criteria.

    Read-only: never invokes any Stage 2-9 engine.
    """
    norm_w, warns, fatal = _resolve_weights(weights)
    if fatal is not None:
        return ScoringReport(
            winner_id=None,
            runner_up_id=None,
            margin=0.0,
            status=FAIL,
            warnings=warns,
            reasons=[fatal],
        )

    density, d_warn = _resolve_mold_density(mold_profile)
    if d_warn:
        warns.append(d_warn)

    res_list = list(results or [])
    if not res_list:
        return ScoringReport(
            winner_id=None,
            runner_up_id=None,
            margin=0.0,
            status=SKIP,
            normalized_weights=norm_w,
            mold_density_g_cm3=density,
            warnings=warns,
            reasons=["MODEL_CANNOT_BE_AUTOMOLDED (no valid variant)"],
        )

    # Determine minimum positive volume among valid candidates for criterion 4 (material efficiency)
    vols = []
    for r in res_list:
        st = str(_field(r, "status", SKIP)).upper()
        if st in (SKIP, CRASHED, TIMEOUT, CANCELLED):
            continue
        m = _field(r, "metrics", {}) or {}
        v = float(m.get("total_volume_mm3", 0.0))
        if math.isfinite(v) and v > 0.0:
            vols.append(v)
    min_vol = min(vols) if vols else 1.0

    scored: List[VariantScore] = []
    for r in res_list:
        vid = str(_field(r, "variant_id", "UNKNOWN"))
        strat = str(_field(r, "strategy", "SAFETY"))
        st = str(_field(r, "status", SKIP)).upper()
        m = _field(r, "metrics", {}) or {}
        stage_sum = {
            "demold": str(_field(r, "demold_status", SKIP)),
            "fastening": str(_field(r, "fastening_status", SKIP)),
            "wall": str(_field(r, "wall_status", SKIP)),
            "stage7": str(_field(r, "stage7_status", SKIP)),
            "gate": str(_field(r, "gate_status", SKIP)),
        }

        if st == SKIP:
            scored.append(VariantScore(
                variant_id=vid,
                strategy=strat,
                variant_status=SKIP,
                eligible=False,
                final_score=0.0,
                stage_summary=stage_sum,
                rationale=f"{vid}: SKIP ({_field(r, 'error', 'geçersiz config')})",
                mold_density_g_cm3=density,
            ))
            continue

        if st in (CRASHED, TIMEOUT, CANCELLED):
            label_txt = "VARYANT ÇÖKTÜ" if st == CRASHED else ("TIMEOUT" if st == TIMEOUT else "İPTAL EDİLDİ")
            err = str(_field(r, "error", ""))
            scored.append(VariantScore(
                variant_id=vid,
                strategy=strat,
                variant_status=st,
                eligible=True,
                final_score=0.0,
                criteria_scores={k: 0.0 for k in CRITERIA_NAMES},
                stage_summary=stage_sum,
                rationale=f"{vid}: {label_txt} ({err})" if err else f"{vid}: {label_txt}",
                mold_density_g_cm3=density,
            ))
            continue

        # 8 criteria scores (0..100)
        c1_demold = _status_points(stage_sum["demold"])

        unclamped = int(m.get("unclamped_pieces", 0))
        c2_fasten = max(0.0, _status_points(stage_sum["fastening"]) - unclamped * 25.0)

        seal_sc = float(m.get("sealing_score", 80.0))
        leak_sc = float(m.get("leak_risk_score", 20.0))
        c3_seal = max(0.0, min(100.0, 0.5 * seal_sc + 0.5 * (100.0 - leak_sc)))

        var_vol = float(m.get("total_volume_mm3", min_vol))
        if not math.isfinite(var_vol) or var_vol <= 0.0:
            c4_mat = 50.0
        else:
            # 100 * (min_vol * density) / (var_vol * density)
            c4_mat = max(0.0, min(100.0, 100.0 * (min_vol * density) / (var_vol * density)))

        p_cnt = max(int(_field(r, "actual_pieces", m.get("actual_pieces", 2))), 1)
        # v3.8.0: Physical demoldability STRICTLY dominates part-count simplicity!
        # A locked 2-piece mold MUST NEVER earn a simplicity bonus over a demoldable multi-piece mold.
        demold_failed = (str(stage_sum["demold"]).upper() == FAIL)
        c5_parts = 0.0 if demold_failed else max(20.0, min(100.0, 100.0 - max(0, p_cnt - 2) * 10.0))

        c6_wall = 0.6 * _status_points(stage_sum["wall"]) + 0.4 * _status_points(stage_sum["gate"])

        low_ratio = max(0.0, min(1.0, float(m.get("clamp_low_pressure_ratio", 0.0))))
        bend_risk = max(0.0, float(m.get("max_bending_risk", 0.0)))
        c7_stab = max(0.0, min(100.0, 100.0 - low_ratio * 60.0 - min(bend_risk, 1.5) * 30.0))

        all_man = bool(m.get("all_manifold", True))
        c8_gate = _status_points(stage_sum["gate"]) if all_man else 0.0

        c_map = {
            "demold_safety": c1_demold,
            "fastening_integrity": c2_fasten,
            "sealing_leak_safety": c3_seal,
            "material_efficiency": c4_mat,
            "part_count_simplicity": c5_parts,
            "wall_printability": c6_wall,
            "bending_clamping_stability": c7_stab,
            "mesh_gate_readiness": c8_gate,
        }
        final = sum(norm_w[k] * c_map[k] for k in CRITERIA_NAMES)
        final = round(max(0.0, min(100.0, final)), 6)

        rationale = (
            f"{vid}: {p_cnt} parça + {stage_sum['demold']} demold + {stage_sum['stage7']} mekanik "
            f"+ {stage_sum['gate']} gate → {final:.1f}"
        )
        scored.append(VariantScore(
            variant_id=vid,
            strategy=strat,
            variant_status=st,
            eligible=True,
            final_score=final,
            criteria_scores=c_map,
            stage_summary=stage_sum,
            rationale=rationale,
            mold_density_g_cm3=density,
        ))

    eligible = [s for s in scored if s.eligible]
    skipped = [s for s in scored if not s.eligible]

    # All-SKIP -> no valid variant (winner_id=None, status=SKIP)
    if not eligible:
        for idx, s in enumerate(sorted(skipped, key=lambda x: x.variant_id), 1):
            s.rank = idx
        return ScoringReport(
            winner_id=None,
            runner_up_id=None,
            margin=0.0,
            status=SKIP,
            scores=sorted(skipped, key=lambda x: x.variant_id),
            normalized_weights=norm_w,
            mold_density_g_cm3=density,
            warnings=warns,
            reasons=["MODEL_CANNOT_BE_AUTOMOLDED (no valid variant)"],
        )

    # Sort eligible deterministically: higher score first (1e-6 bucket), then tie-break MINIMAL > SYMMETRIC > SAFETY
    def _sort_key(s: VariantScore):
        return (
            -round(s.final_score, 5),
            _TIE_BREAK_RANK.get(s.strategy.upper(), 9),
            s.variant_id,
        )

    eligible_sorted = sorted(eligible, key=_sort_key)
    all_ranked = eligible_sorted + sorted(skipped, key=lambda x: x.variant_id)
    for idx, s in enumerate(all_ranked, 1):
        s.rank = idx

    winner = eligible_sorted[0]
    runner_up = eligible_sorted[1] if len(eligible_sorted) >= 2 else None
    margin = (winner.final_score - runner_up.final_score) if runner_up is not None else 100.0

    reasons: List[str] = []
    all_failed = all(s.variant_status in (FAIL, CRASHED, TIMEOUT, CANCELLED) for s in eligible_sorted)
    if all_failed:
        status = WARNING
        reasons.append("Tüm varyantlar FAIL; en az kötü seçildi, ÜRETİME GÖNDERME")
    elif winner.variant_status == WARNING:
        status = WARNING
        reasons.append(f"Kazanan varyant ({winner.variant_id}) WARNING durumundadır")
    else:
        status = PASS

    if runner_up is not None and margin < 5.0:
        if status == PASS:
            status = WARNING
        warns.append(f"CLOSE_MARGIN: Kazanan ({winner.variant_id}) ile ikinci ({runner_up.variant_id}) arası fark {margin:.2f} < 5.0")

    return ScoringReport(
        winner_id=winner.variant_id,
        runner_up_id=runner_up.variant_id if runner_up else None,
        margin=margin,
        status=status,
        scores=all_ranked,
        normalized_weights=norm_w,
        mold_density_g_cm3=density,
        warnings=warns,
        reasons=reasons,
    )
