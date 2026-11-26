# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Heuristic Mold Leak Risk Scoring Engine (Stage 7C.2).

Combines geometric sealing, bolt clamp distribution, analytical beam bending,
channel-joint clearance, and material/thermal compatibility into a deterministic
0-100 heuristic risk score.

IMPORTANT:
- Output is strictly tagged `LEAK_RISK_HEURISTIC (non-validated)`.
- Never guarantees a leak-proof mold; every report includes the mandatory
  "deneysel doğrulanmamıştır" disclaimer.
- Thermal compatibility FAIL immediately yields FAIL (without score accumulation).
"""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional

from . import material_profiles

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"
SKIP = "SKIP"

MANDATORY_DISCLAIMER = (
    "Sızıntı riski geometrik + analitik sezgisel skordur (LEAK_RISK_HEURISTIC); "
    "deneysel doğrulanmamıştır ve sızdırmazlık garantisi vermez."
)


@dataclass
class LeakReport:
    score: int
    status: str  # PASS / WARNING / FAIL / SKIP
    reasons: List[str] = field(default_factory=list)
    disclaimer: str = MANDATORY_DISCLAIMER
    label: str = "LEAK_RISK_HEURISTIC (non-validated)"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": int(self.score),
            "status": self.status,
            "reasons": list(self.reasons),
            "disclaimer": self.disclaimer,
            "label": self.label,
        }


def _resolve_mold_profile(mold_profile: Any) -> material_profiles.MoldMaterialProfile:
    if isinstance(mold_profile, material_profiles.MoldMaterialProfile):
        return mold_profile
    if isinstance(mold_profile, str):
        return material_profiles.MOLD_MATERIALS.get(mold_profile.upper(), material_profiles.MOLD_MATERIALS["PLA"])
    return material_profiles.MOLD_MATERIALS["PLA"]


def _resolve_cast_profile(casting_profile: Any) -> material_profiles.CastMaterialProfile:
    if isinstance(casting_profile, material_profiles.CastMaterialProfile):
        return casting_profile
    if isinstance(casting_profile, str):
        return material_profiles.CAST_MATERIALS.get(casting_profile.upper(), material_profiles.CAST_MATERIALS["EPOXY"])
    return material_profiles.CAST_MATERIALS["EPOXY"]


def estimate_leak_risk(
    sealing: Any,
    clamp: Any,
    bending: Any,
    collision: Any,
    mold_profile: Any,
    casting_profile: Any,
    delta_t: float = 0.0,
) -> LeakReport:
    """Compute deterministic heuristic leak risk score (0-100) and PASS/WARNING/FAIL status."""
    # Check SKIP condition (insufficient mold pieces)
    if sealing is not None and getattr(sealing, "overall_status", None) == SKIP:
        return LeakReport(
            score=0,
            status=SKIP,
            reasons=["Yetersiz kalıp parçası — sızıntı riski analizi atlandı", MANDATORY_DISCLAIMER],
        )

    mold_prof = _resolve_mold_profile(mold_profile)
    cast_prof = _resolve_cast_profile(casting_profile)

    # 1. Thermal compatibility gate (mandatory: FAIL -> immediate FAIL without score accumulation)
    compat = material_profiles.check_material_compatibility(mold_prof, cast_prof)
    t_status = compat["status"]

    # Also check delta_t thermal expansion / temperature margin if provided
    if delta_t is not None and math.isfinite(float(delta_t)) and float(delta_t) > 0.0:
        eff_temp = max(float(cast_prof.pour_temp_c), 20.0 + float(delta_t))
        if eff_temp > float(mold_prof.max_service_temp) + 5.0:
            t_status = FAIL
        elif eff_temp > float(mold_prof.max_service_temp) and t_status == PASS:
            t_status = WARNING

    if t_status == FAIL:
        t_reasons = list(compat.get("warnings_tr") or [])
        if not t_reasons:
            t_reasons.append(
                f"Isıl uyumluluk FAIL: {cast_prof.name_tr} sıcaklığı {mold_prof.name_tr} sınırını aşıyor"
            )
        t_reasons.append(MANDATORY_DISCLAIMER)
        return LeakReport(
            score=100,
            status=FAIL,
            reasons=t_reasons,
        )

    score = 0
    reasons: List[str] = []
    hard_fail = False

    # 2. Clamping pressure distribution (+30 if low_pressure_area_ratio > 15%, +20 if bolt list empty)
    if clamp is not None and getattr(clamp, "status", None) != SKIP:
        low_ratio = float(getattr(clamp, "low_pressure_area_ratio", 0.0))
        clamp_reasons = getattr(clamp, "reasons", []) or []
        empty_bolts = any("Cıvata listesi boş" in str(r) for r in clamp_reasons)
        if empty_bolts:
            score += 20
            reasons.append("Cıvata listesi boş (+20 risk puanı)")
        elif math.isfinite(low_ratio) and low_ratio > 0.15:
            score += 30
            reasons.append(f"Düşük sıkıştırma alanı oranı %{low_ratio * 100.0:.1f} > %15 (+30 puan)")
            if getattr(clamp, "status", None) == FAIL:
                hard_fail = True

    # 3. Mid-span bending opening risk (+25 if any part > 0.7)
    bending_list = bending if isinstance(bending, list) else ([bending] if bending is not None else [])
    valid_bends = [b for b in bending_list if b is not None and getattr(b, "status", None) != SKIP]
    if valid_bends:
        max_risk = max(float(getattr(b, "mid_span_opening_risk", 0.0)) for b in valid_bends)
        if math.isfinite(max_risk) and max_risk > 0.7:
            score += 25
            reasons.append(f"Orta açıklık/eğilme riski {max_risk:.2f} > 0.70 (+25 puan)")
            if any(getattr(b, "status", None) == FAIL for b in valid_bends):
                hard_fail = True

    # 4. Channel-joint distance (+20 if min_joint_distance_mm < 1.5)
    if collision is not None and getattr(collision, "status", None) != SKIP:
        min_j = float(getattr(collision, "min_joint_distance_mm", float("inf")))
        if math.isfinite(min_j) and min_j < 1.5:
            score += 20
            reasons.append(f"Kritik kanal-joint mesafesi ({min_j:.2f} mm < 1.50 mm, +20 puan)")
            if getattr(collision, "status", None) == FAIL:
                hard_fail = True

    # 5. Mating surface mismatch gap (+15 if gap_max > 0.10 mm)
    if sealing is not None and getattr(sealing, "overall_status", None) != SKIP:
        pairs = getattr(sealing, "pairs", []) or []
        if pairs:
            max_gap = max(float(getattr(p, "mismatch_gap_max_mm", 0.0)) for p in pairs)
            if math.isfinite(max_gap) and max_gap > 0.10:
                score += 15
                reasons.append(f"Birleşim boşluğu {max_gap:.3f} mm > 0.10 mm (+15 puan)")
        if getattr(sealing, "overall_status", None) == FAIL:
            hard_fail = True
            if not pairs:
                score += 15
                reasons.append("Birleşim yüzeyi bulunamadı (+15 puan)")

    # 6. Thermal compatibility WARNING (+10)
    if t_status == WARNING:
        score += 10
        reasons.append(
            f"Isıl uyumluluk WARNING: {cast_prof.name_tr} / {mold_prof.name_tr} (+10 puan)"
        )

    score = max(0, min(100, int(score)))

    if hard_fail or score >= 50:
        status = FAIL
    elif score >= 20 or t_status == WARNING:
        status = WARNING
    else:
        status = PASS

    reasons.append(MANDATORY_DISCLAIMER)
    return LeakReport(
        score=score,
        status=status,
        reasons=reasons,
    )
