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
STRATEGY_FREEFORM = "FREEFORM_ARBITRARY"
STRATEGY_SILICONE = "SILICONE_MASTER"


@dataclass
class ArbitraryPlaneSpec:
    """v6.3.0 / v7.0.0: Arbitrary 3D cut plane `(origin, normal)` for non-XYZ parting & local cuts."""
    origin: tuple            # (x, y, z) world coords
    normal: tuple            # unit (nx, ny, nz)
    label: str = "free_plane"
    target_region: str = "GLOBAL"  # GLOBAL or local undercut cluster id

    def to_dict(self) -> Dict[str, Any]:
        return {
            "origin": [round(float(x), 3) for x in self.origin],
            "normal": [round(float(x), 4) for x in self.normal],
            "label": self.label,
            "target_region": self.target_region,
        }


@dataclass
class VariantConfig:
    variant_id: str          # "V1_MINIMAL" / "V2_SYMMETRIC" / "V3_SAFETY" / "V4_FREEFORM_PCA"
    strategy: str            # MINIMAL / SYMMETRIC / SAFETY / FREEFORM_ARBITRARY / SILICONE_MASTER
    name_en: str
    name_tr: str
    split_axis: str          # X / Y / Z (cardinal fallback)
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
    # v6.3.0 / v7.0.0: First-class arbitrary 3D planes & workflow mode (100% backward compatible!)
    custom_planes: List[ArbitraryPlaneSpec] = field(default_factory=list)
    workflow_mode: str = "GRID_FALLBACK"   # GRID_FALLBACK | REGIONAL_FREEFORM | SILICONE_MASTER
    primary_pull_vector: Optional[tuple] = None  # exact 3D unit vector (nx, ny, nz)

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
            "workflow_mode": self.workflow_mode,
            "primary_pull_vector": [round(float(x), 4) for x in self.primary_pull_vector] if self.primary_pull_vector else None,
            "custom_planes": [p.to_dict() for p in self.custom_planes],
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


def generate_arbitrary_plane_variants(
    hint: Optional[model_analyzer.ModelAnalysisHint],
    acc_report: Any = None,
    base_props: Any = None,
    *,
    model_center: tuple = (0.0, 0.0, 0.0),
) -> List[VariantConfig]:
    """v6.3.0 / v7.0.0: Generate first-class arbitrary 3D cut-plane & silicone candidates
    using exact 3D `best_pull_axis`, PCA axes, and undercut cluster normals (never forcing
    everything onto X/Y/Z), while preserving the legacy 3 grid variants as fallback!
    """
    base_grid = generate_variants(hint, base_props=base_props)
    if hint is None or hint.status == model_analyzer.FAIL or hint.face_count == 0:
        return base_grid

    base_margin = float(getattr(base_props, "margin", 10.0)) if base_props is not None else 10.0
    base_bolt = float(getattr(base_props, "bolt_diameter", 3.0)) if base_props is not None else 3.0
    ctr = tuple(float(c) for c in model_center)

    # Extract true 3D optimal pull vector + local cluster planes from accessibility analysis
    pull_vec = None
    cluster_planes: List[ArbitraryPlaneSpec] = []
    if acc_report is not None:
        bp = getattr(acc_report, "best_pull_axis", None)
        if bp is not None and len(bp) == 3:
            pull_vec = (float(bp[0]), float(bp[1]), float(bp[2]))
            cluster_planes.append(ArbitraryPlaneSpec(ctr, pull_vec, "primary_optimal_3d_parting", "GLOBAL"))
        for idx, cl in enumerate(getattr(acc_report, "clusters", [])[:4], start=1):
            c_ctr = getattr(cl, "center", ctr)
            c_nrm = getattr(cl, "suggested_cut_normal", None) or getattr(cl, "normal", None)
            if c_nrm is not None and len(c_nrm) == 3:
                cluster_planes.append(
                    ArbitraryPlaneSpec(
                        (float(c_ctr[0]), float(c_ctr[1]), float(c_ctr[2])),
                        (float(c_nrm[0]), float(c_nrm[1]), float(c_nrm[2])),
                        f"local_undercut_{idx:02d}",
                        f"cluster_{idx:02d}",
                    )
                )

    if not cluster_planes:
        # Fallback angled 3D parting plane (15° tilted off primary axis)
        ax = hint.recommended_split_axis
        if ax == "X":
            pull_vec = (0.9659, 0.2588, 0.0)
        elif ax == "Y":
            pull_vec = (0.2588, 0.9659, 0.0)
        else:
            pull_vec = (0.0, 0.2588, 0.9659)
        cluster_planes.append(ArbitraryPlaneSpec(ctr, pull_vec, "angled_15deg_parting", "GLOBAL"))

    n_est_parts = max(2, min(16, 2 + len(cluster_planes)))
    v_free = VariantConfig(
        variant_id="V4_FREEFORM_ARBITRARY",
        strategy=STRATEGY_FREEFORM,
        name_en=f"Arbitrary 3D Plane Regional ({len(cluster_planes)} planes)",
        name_tr=f"Serbest Açılı 3B Bölgesel ({len(cluster_planes)} düzlem)",
        split_axis=hint.recommended_split_axis,
        target_parts=n_est_parts,
        cuts_x=0, cuts_y=0, cuts_z=0,
        margin_mm=max(10.0, base_margin),
        sealing_type="TONGUE_GROOVE",
        bolt_diameter_mm=max(3.0, base_bolt),
        bolt_preload_n=180.0,
        use_keys=True,
        status=READY,
        label="ARBITRARY_3D_PLANE_CANDIDATE",
        custom_planes=cluster_planes,
        workflow_mode="REGIONAL_FREEFORM",
        primary_pull_vector=pull_vec,
    )

    v_sil = VariantConfig(
        variant_id="V5_SILICONE_MOTHER_MOLD",
        strategy=STRATEGY_SILICONE,
        name_en="Silicone Liner + Drafted Rigid Mother Mold",
        name_tr="Silikon İç Kalıp + Draftlı Sert Mother Mold",
        split_axis=hint.recommended_split_axis,
        target_parts=2,
        cuts_x=0, cuts_y=1, cuts_z=0,
        margin_mm=max(10.0, base_margin),
        sealing_type="TONGUE_GROOVE",
        bolt_diameter_mm=max(3.0, base_bolt),
        bolt_preload_n=180.0,
        use_keys=True,
        status=READY,
        label="SILICONE_MASTER_WORKFLOW",
        custom_planes=[cluster_planes[0]],
        workflow_mode="SILICONE_MASTER",
        primary_pull_vector=pull_vec,
    )

    return [v_free, v_sil] + base_grid
