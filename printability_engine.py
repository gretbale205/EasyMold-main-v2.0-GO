# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""3D Printer Compatibility & Printability Validation Engine (Stage 8B).

Checks printable mold pieces against user-configurable printer profile settings:
- Build volume fit (world bbox vs build_volume_mm; assumes no auto-rotation)
- Minimum wall thickness vs min_wall_thickness_mm (nozzle x 2 default)
- Thin bolts vs nozzle/feature threshold
- Estimated layer count (bbox.z / layer_height_mm)

IMPORTANT: Printability results depend on user-supplied printer profile values
(ESTIMATED_DEFAULT). Overhang/bridge, support material, and warp simulation are
not included in Stage 8.
"""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"
SKIP = "SKIP"


@dataclass
class PrintabilityReport:
    part_name: str
    fits_build_volume: bool
    bbox_mm: Tuple[float, float, float]
    min_wall_thickness_mm: float
    min_allowed_wall_mm: float
    below_min_feature: bool
    thin_bolts: List[str]
    layer_count: int
    status: str  # PASS / WARNING / FAIL / SKIP
    reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    label: str = "PRINTABILITY_ESTIMATE (printer profile dependent)"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "part_name": self.part_name,
            "fits_build_volume": bool(self.fits_build_volume),
            "bbox_mm": [round(float(c), 3) for c in self.bbox_mm],
            "min_wall_thickness_mm": round(float(self.min_wall_thickness_mm), 3),
            "min_allowed_wall_mm": round(float(self.min_allowed_wall_mm), 3),
            "below_min_feature": bool(self.below_min_feature),
            "thin_bolts": list(self.thin_bolts),
            "layer_count": int(self.layer_count),
            "status": self.status,
            "reasons": list(self.reasons),
            "warnings": list(self.warnings),
            "label": self.label,
        }


def _cfg_val(settings: Any, key: str, default: Any) -> Any:
    if settings is None:
        return default
    return settings.get(key, default) if isinstance(settings, dict) else getattr(settings, key, default)


def _world_bbox_size_mm(obj) -> Tuple[float, float, float]:
    mesh = obj.data
    n_v = len(mesh.vertices)
    if n_v == 0:
        return (0.0, 0.0, 0.0)
    co = np.empty(n_v * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    m = np.array(obj.matrix_world, dtype=np.float64)
    w = co @ m[:3, :3].T + m[:3, 3]
    sz = w.max(axis=0) - w.min(axis=0)
    return (float(sz[0]), float(sz[1]), float(sz[2]))


def _extract_part_min_wall(part_name: str, wall_report: Any, fallback_mm: float) -> float:
    if wall_report is None:
        return fallback_mm
    if isinstance(wall_report, dict):
        for p in wall_report.get("pieces", []) or []:
            if isinstance(p, dict) and p.get("piece_name") == part_name and "min_wall_mm" in p:
                return float(p["min_wall_mm"])
        if "global_min_mm" in wall_report:
            return float(wall_report["global_min_mm"])
    else:
        for p in getattr(wall_report, "pieces", []) or []:
            if getattr(p, "piece_name", None) == part_name:
                return float(getattr(p, "min_wall_mm", fallback_mm))
        if hasattr(wall_report, "global_min_mm"):
            return float(getattr(wall_report, "global_min_mm"))
    return fallback_mm


def _extract_thin_bolts(fastening_report: Any, min_bolt_mm: float) -> List[str]:
    if fastening_report is None:
        return []
    if isinstance(fastening_report, list):
        bolts = fastening_report
    elif isinstance(fastening_report, dict):
        bolts = fastening_report.get("bolts", []) or []
    else:
        bolts = getattr(fastening_report, "bolts", []) or []

    thin: List[str] = []
    for idx, b in enumerate(bolts):
        if isinstance(b, dict):
            bid = str(b.get("bolt_id", f"BOLT_{idx + 1}"))
            d = float(b.get("diameter", 4.0))
        else:
            bid = str(getattr(b, "bolt_id", f"BOLT_{idx + 1}"))
            d = float(getattr(b, "diameter", 4.0))
        if d < min_bolt_mm:
            thin.append(f"{bid} (M{d:g}, {d:.2f} mm < {min_bolt_mm:.2f} mm)")
    return thin


def check_printability(
    part: Any,
    printer_settings: Any = None,
    wall_report: Any = None,
    fastening_report: Any = None,
) -> PrintabilityReport:
    """Validate a single mold piece against the active 3D printer profile."""
    pname = getattr(part, "name", "NONE") if part is not None else "NONE"
    nozzle = float(_cfg_val(printer_settings, "nozzle_diameter_mm", 0.4))
    layer_h = float(_cfg_val(printer_settings, "layer_height_mm", 0.2))
    bv_raw = _cfg_val(printer_settings, "build_volume_mm", (220.0, 220.0, 250.0))
    bv = (float(bv_raw[0]), float(bv_raw[1]), float(bv_raw[2]))

    if not math.isfinite(nozzle) or nozzle <= 0.0:
        return PrintabilityReport(
            part_name=pname,
            fits_build_volume=False,
            bbox_mm=(0.0, 0.0, 0.0),
            min_wall_thickness_mm=0.0,
            min_allowed_wall_mm=0.0,
            below_min_feature=True,
            thin_bolts=[],
            layer_count=0,
            status=FAIL,
            reasons=["NOZZLE_INVALID: Nozzle çapı > 0 olmalıdır"],
        )

    if any((not math.isfinite(c) or c <= 0.0) for c in bv):
        return PrintabilityReport(
            part_name=pname,
            fits_build_volume=False,
            bbox_mm=(0.0, 0.0, 0.0),
            min_wall_thickness_mm=0.0,
            min_allowed_wall_mm=0.0,
            below_min_feature=True,
            thin_bolts=[],
            layer_count=0,
            status=FAIL,
            reasons=["BUILD_VOLUME_INVALID: Yazıcı tabla boyutu tüm eksenlerde > 0 olmalıdır"],
        )

    if part is None or getattr(part, "type", None) != "MESH" or len(part.data.vertices) == 0:
        return PrintabilityReport(
            part_name=pname,
            fits_build_volume=False,
            bbox_mm=(0.0, 0.0, 0.0),
            min_wall_thickness_mm=0.0,
            min_allowed_wall_mm=nozzle * 2.0,
            below_min_feature=True,
            thin_bolts=[],
            layer_count=0,
            status=FAIL,
            reasons=[f"{pname}: boş veya geçersiz mesh"],
        )

    min_wall_cfg = float(_cfg_val(printer_settings, "min_wall_thickness_mm", 0.0))
    min_allowed_wall = min_wall_cfg if min_wall_cfg > 0.0 else (nozzle * 2.0)

    min_feat_cfg = float(_cfg_val(printer_settings, "min_feature_size_mm", 0.0))
    min_feature_size = min_feat_cfg if min_feat_cfg > 0.0 else (nozzle * 1.5)

    bbox = _world_bbox_size_mm(part)
    fits = (bbox[0] <= bv[0] + 1e-6) and (bbox[1] <= bv[1] + 1e-6) and (bbox[2] <= bv[2] + 1e-6)

    min_wall = _extract_part_min_wall(pname, wall_report, fallback_mm=min(bbox))
    below_min = bool(min_wall < min_allowed_wall - 1e-6)

    # Practical thin-bolt warning threshold: max(min_feature_size, nozzle * 6.0)
    # e.g. for 0.4 mm nozzle -> 2.4 mm (catches M2 = 2.0 mm, passes M3 = 3.0 mm and above)
    thin_bolt_thresh = max(min_feature_size, nozzle * 6.0)
    thin_bolts = _extract_thin_bolts(fastening_report, thin_bolt_thresh)

    eff_layer_h = max(layer_h, 0.01) if math.isfinite(layer_h) and layer_h > 0.0 else 0.2
    layer_count = max(1, int(math.ceil(bbox[2] / eff_layer_h)))

    reasons: List[str] = []
    warnings: List[str] = [
        "Parça rotasyonu varsayılmamıştır; yazıcı profili (nozzle çapı) yanlışsa sonuç yanıltıcı olabilir."
    ]
    status = PASS

    if not fits:
        status = FAIL
        reasons.append(
            f"{pname}: parça boyutu ({bbox[0]:.1f}x{bbox[1]:.1f}x{bbox[2]:.1f} mm) "
            f"tabla sınırını ({bv[0]:.0f}x{bv[1]:.0f}x{bv[2]:.0f} mm) aşıyor"
        )
    if below_min:
        status = FAIL
        reasons.append(
            f"{pname}: min duvar kalınlığı ({min_wall:.2f} mm) < izin verilen ({min_allowed_wall:.2f} mm)"
        )
    if thin_bolts:
        if status == PASS:
            status = WARNING
        reasons.append(f"{pname}: ince cıvata uyarısı ({', '.join(thin_bolts)})")

    return PrintabilityReport(
        part_name=pname,
        fits_build_volume=fits,
        bbox_mm=bbox,
        min_wall_thickness_mm=min_wall,
        min_allowed_wall_mm=min_allowed_wall,
        below_min_feature=below_min,
        thin_bolts=thin_bolts,
        layer_count=layer_count,
        status=status,
        reasons=reasons,
        warnings=warnings,
    )


def validate_all_printability(
    parts: List[Any],
    printer_settings: Any = None,
    wall_report: Any = None,
    fastening_report: Any = None,
) -> List[PrintabilityReport]:
    """Validate printability across all printable mold pieces."""
    valid_parts = sorted(
        [p for p in (parts or []) if p is not None and getattr(p, "type", None) == "MESH"],
        key=lambda o: o.name,
    )
    if not valid_parts:
        return [
            PrintabilityReport(
                part_name="NONE",
                fits_build_volume=False,
                bbox_mm=(0.0, 0.0, 0.0),
                min_wall_thickness_mm=0.0,
                min_allowed_wall_mm=0.0,
                below_min_feature=False,
                thin_bolts=[],
                layer_count=0,
                status=SKIP,
                reasons=["Kalıp bulunamadı"],
            )
        ]
    return [
        check_printability(p, printer_settings=printer_settings, wall_report=wall_report, fastening_report=fastening_report)
        for p in valid_parts
    ]


def plan_assembly_verified_oversize_split(
    part: Any,
    build_volume_mm: Tuple[float, float, float] = (256.0, 256.0, 256.0),
    *,
    min_seam_flange_mm: float = 14.0,
) -> Dict[str, Any]:
    """EasyMold v8.0 Phase 6 — Assembly-Verified Oversize Build-Volume Split Planner:
    Evaluates whether a piece exceeding `build_volume_mm` (e.g. >256mm Bambu bed) can be cleanly
    split into sub-pieces that STILL fit the bed AND retain >= `min_seam_flange_mm` solid flange
    width for secondary alignment pins & clamping bolts!
    """
    pname = getattr(part, "name", "NONE") if part is not None else "NONE"
    if part is None or getattr(part, "type", None) != "MESH" or len(part.data.vertices) < 4:
        return {"ok": False, "part_name": pname, "needs_split": False, "split_feasible": False, "summary_tr": "Geçersiz parça."}

    bbox = _world_bbox_size_mm(part)
    bv = (float(build_volume_mm[0]), float(build_volume_mm[1]), float(build_volume_mm[2]))
    exceed_ratios = [bbox[k] / max(bv[k], 1.0) for k in range(3)]
    max_ratio = max(exceed_ratios)
    if max_ratio <= 1.0 + 1e-6:
        return {
            "ok": True,
            "part_name": pname,
            "needs_split": False,
            "split_feasible": True,
            "bbox_mm": [round(x, 2) for x in bbox],
            "build_volume_mm": [round(x, 2) for x in bv],
            "summary_tr": f"{pname} ({bbox[0]:.1f}x{bbox[1]:.1f}x{bbox[2]:.1f} mm) tabla sınırına sığıyor — bölme gerekmez.",
        }

    # Split along the axis with the highest excess ratio
    ax_idx = max(range(3), key=lambda k: exceed_ratios[k])
    ax_names = ("X", "Y", "Z")
    n_segments = max(2, int(math.ceil(bbox[ax_idx] / max(bv[ax_idx] - 4.0, 20.0))))
    other_dims = [bbox[k] for k in range(3) if k != ax_idx]
    seam_min_span = min(other_dims)
    seam_max_span = max(other_dims)
    # Require enough cross-section span on the split face to host >= 2 alignment pins + bolts
    split_feasible = (seam_min_span >= float(min_seam_flange_mm)) and (seam_max_span >= float(min_seam_flange_mm) * 2.0)

    sub_len = bbox[ax_idx] / float(n_segments)
    sub_bbox = list(bbox)
    sub_bbox[ax_idx] = sub_len
    sub_fits = all(sub_bbox[k] <= bv[k] + 1e-6 for k in range(3))

    return {
        "ok": True,
        "part_name": pname,
        "needs_split": True,
        "split_feasible": bool(split_feasible and sub_fits),
        "recommended_split_axis": ax_names[ax_idx],
        "recommended_segments": n_segments,
        "bbox_mm": [round(x, 2) for x in bbox],
        "sub_piece_bbox_mm": [round(x, 2) for x in sub_bbox],
        "build_volume_mm": [round(x, 2) for x in bv],
        "seam_span_mm": [round(seam_min_span, 2), round(seam_max_span, 2)],
        "min_seam_flange_mm": float(min_seam_flange_mm),
        "summary_tr": (
            f"{pname} ({bbox[0]:.1f}x{bbox[1]:.1f}x{bbox[2]:.1f} mm) {ax_names[ax_idx]} ekseninde "
            f"{n_segments} parçaya bölünebilir (alt boyut {sub_bbox[0]:.1f}x{sub_bbox[1]:.1f}x{sub_bbox[2]:.1f} mm, "
            f"pim/cıvata flanşı={'UYGUN' if split_feasible else 'YETERSİZ'})"
        ),
    }
