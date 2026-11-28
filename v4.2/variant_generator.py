# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Deterministic 3-Strategy Mold Variant Generator (Stage 10A.2).

Produces exactly 3 deterministic `VariantConfig` candidates from a `ModelAnalysisHint`:
- V1 (`MINIMAL`): minimum part count, fast print, lowest seam length
- V2 (`SYMMETRIC`): symmetry-aligned balanced split with gasket groove
- V3 (`SAFETY`): conservative multi-part split with thicker walls, tongue-and-groove seal,
  and reinforced bolting

If a variant cannot be generated (e.g. invalid/empty model hint with status=FAIL),
its slot is returned with `status="SKIP"` so the returned list ALWAYS has length 3.
Zero randomness (100% deterministic).
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from . import model_analyzer

READY = "READY"
SKIP = "SKIP"

STRATEGY_MINIMAL = "MINIMAL"
STRATEGY_SYMMETRIC = "SYMMETRIC"
STRATEGY_SAFETY = "SAFETY"


@dataclass
class VariantConfig:
    variant_id: str          # "V1_MINIMAL" / "V2_SYMMETRIC" / "V3_SAFETY"
    strategy: str            # MINIMAL / SYMMETRIC / SAFETY
    name_en: str
    name_tr: str
    split_axis: str          # X / Y / Z
    target_parts: int        # 2 / 4 / 6 / 8
    cuts_x: int
    cuts_y: int
    cuts_z: int
    margin_mm: float
    sealing_type: str        # NONE / GROOVE / TONGUE_GROOVE
    bolt_diameter_mm: float
    bolt_preload_n: float
    use_keys: bool
    status: str = READY      # READY / SKIP
    reason: str = ""
    label: str = "VARIANT_CONFIG (deterministic)"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "variant_id": self.variant_id,
            "strategy": self.strategy,
            "name_en": self.name_en,
            "name_tr": self.name_tr,
            "split_axis": self.split_axis,
            "target_parts": int(self.target_parts),
            "cuts_x": int(self.cuts_x),
            "cuts_y": int(self.cuts_y),
            "cuts_z": int(self.cuts_z),
            "margin_mm": round(float(self.margin_mm), 2),
            "sealing_type": self.sealing_type,
            "bolt_diameter_mm": round(float(self.bolt_diameter_mm), 2),
            "bolt_preload_n": round(float(self.bolt_preload_n), 1),
            "use_keys": bool(self.use_keys),
            "status": self.status,
            "reason": self.reason,
            "label": self.label,
        }


def _cuts_for_axis_and_count(axis: str, target_parts: int) -> tuple:
    """Deterministically map `(primary_axis, target_parts)` to `(cuts_x, cuts_y, cuts_z)`."""
    if target_parts <= 2:
        return (1, 0, 0) if axis == "X" else ((0, 1, 0) if axis == "Y" else (0, 0, 1))
    if target_parts <= 4:
        return (1, 1, 0) if axis in ("X", "Y") else (1, 0, 1)
    if target_parts <= 6:
        return (2, 1, 0) if axis == "X" else ((1, 2, 0) if axis == "Y" else (1, 0, 2))
    return (1, 1, 1)  # 8 parts (2x2x2)


def generate_variants(
    hint: Optional[model_analyzer.ModelAnalysisHint],
    base_props: Any = None,
) -> List[VariantConfig]:
    """Generate exactly 3 deterministic mold variant configs (V1_MINIMAL, V2_SYMMETRIC, V3_SAFETY)."""
    if hint is None or hint.status == model_analyzer.FAIL or hint.face_count == 0:
        reason = (hint.reasons[0] if (hint and hint.reasons) else "Geçersiz model analizi")
        return [
            VariantConfig("V1_MINIMAL", STRATEGY_MINIMAL, "Minimal (2-Part Fast)", "Minimal (Hızlı Baskı)", "X", 2, 1, 0, 0, 10.0, "NONE", 4.0, 150.0, True, status=SKIP, reason=reason),
            VariantConfig("V2_SYMMETRIC", STRATEGY_SYMMETRIC, "Symmetric Balanced", "Simetrik Dengeli", "X", 2, 1, 0, 0, 12.0, "GROOVE", 4.0, 180.0, True, status=SKIP, reason=reason),
            VariantConfig("V3_SAFETY", STRATEGY_SAFETY, "Max Mechanical Safety", "Maksimum Güvenlik", "X", 4, 1, 1, 0, 14.0, "TONGUE_GROOVE", 5.0, 220.0, True, status=SKIP, reason=reason),
        ]

    base_margin = float(getattr(base_props, "margin", 10.0)) if base_props is not None else 10.0
    base_bolt = float(getattr(base_props, "bolt_diameter", 4.0)) if base_props is not None else 4.0

    # V1: MINIMAL — fewest parts along recommended split axis
    ax_v1 = hint.recommended_split_axis
    parts_v1 = 2 if hint.complexity_class != "COMPLEX" else 4
    cx1, cy1, cz1 = _cuts_for_axis_and_count(ax_v1, parts_v1)
    v1 = VariantConfig(
        variant_id="V1_MINIMAL",
        strategy=STRATEGY_MINIMAL,
        name_en=f"Minimal ({parts_v1}-Part Fast)",
        name_tr=f"Minimal ({parts_v1} Parça Hızlı)",
        split_axis=ax_v1,
        target_parts=parts_v1,
        cuts_x=cx1, cuts_y=cy1, cuts_z=cz1,
        margin_mm=max(8.0, base_margin),
        sealing_type="NONE",
        bolt_diameter_mm=max(3.0, base_bolt),
        bolt_preload_n=150.0,
        use_keys=True,
        status=READY,
    )

    # V2: SYMMETRIC — prioritize detected symmetry axis + gasket groove
    ax_v2 = hint.symmetry_axes[0] if hint.symmetry_axes else hint.recommended_split_axis
    parts_v2 = 2 if hint.complexity_class == "SIMPLE" else 4
    cx2, cy2, cz2 = _cuts_for_axis_and_count(ax_v2, parts_v2)
    v2 = VariantConfig(
        variant_id="V2_SYMMETRIC",
        strategy=STRATEGY_SYMMETRIC,
        name_en=f"Symmetric Balanced ({parts_v2}-Part)",
        name_tr=f"Simetrik Dengeli ({parts_v2} Parça)",
        split_axis=ax_v2,
        target_parts=parts_v2,
        cuts_x=cx2, cuts_y=cy2, cuts_z=cz2,
        margin_mm=max(11.0, base_margin + 2.0),
        sealing_type="GROOVE",
        bolt_diameter_mm=max(4.0, base_bolt),
        bolt_preload_n=180.0,
        use_keys=True,
        status=READY,
    )

    # V3: SAFETY — conservative multi-part + thick wall + tongue & groove + stronger bolting
    ax_v3 = hint.recommended_split_axis
    parts_v3 = 4 if hint.complexity_class == "SIMPLE" else (6 if hint.complexity_class == "MODERATE" else 8)
    cx3, cy3, cz3 = _cuts_for_axis_and_count(ax_v3, parts_v3)
    v3 = VariantConfig(
        variant_id="V3_SAFETY",
        strategy=STRATEGY_SAFETY,
        name_en=f"Max Safety ({parts_v3}-Part Sealed)",
        name_tr=f"Maksimum Güvenlik ({parts_v3} Parça Contalı)",
        split_axis=ax_v3,
        target_parts=parts_v3,
        cuts_x=cx3, cuts_y=cy3, cuts_z=cz3,
        margin_mm=max(14.0, base_margin + 4.0),
        sealing_type="TONGUE_GROOVE",
        bolt_diameter_mm=max(5.0, base_bolt + 1.0),
        bolt_preload_n=220.0,
        use_keys=True,
        status=READY,
    )

    return [v1, v2, v3]
