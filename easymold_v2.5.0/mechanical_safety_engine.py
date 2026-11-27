# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Analytical Mold Bending & Mid-Span Opening Risk Engine (Stage 7B.3).

Evaluates long/slender 3D-printed mold pieces using PCA principal-axis extraction
and a conservative simply-supported uniform-load beam model:
    delta_max = 5 * w * L^4 / (384 * E * I)

IMPORTANT: This is an analytical beam-theory estimate (ANALYTICAL_ESTIMATE, Non-FEA).
Real boundary conditions (partial bolt fixity, complex cavity geometry, anisotropic FDM
layers) are not modeled; this provides a conservative upper bound.
"""
from dataclasses import dataclass, field
import json
import logging
import math
from typing import Any, Dict, List, Optional

import numpy as np

from . import material_profiles, sealing_engine

_LOG = logging.getLogger("easymold")

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"
SKIP = "SKIP"


@dataclass
class BendingReport:
    part_name: str
    span_mm: float
    deflection_mm: float
    deflection_limit_mm: float
    mid_span_opening_risk: float
    status: str  # PASS / WARNING / FAIL / SKIP
    effective_young_modulus_mpa: float = 0.0
    warnings: List[str] = field(default_factory=list)
    label: str = "ANALYTICAL_ESTIMATE (Non-FEA, beam_theory)"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "part_name": self.part_name,
            "span_mm": round(float(self.span_mm), 3),
            "deflection_mm": round(float(self.deflection_mm), 5),
            "deflection_limit_mm": round(float(self.deflection_limit_mm), 4),
            "mid_span_opening_risk": round(float(self.mid_span_opening_risk), 4),
            "status": self.status,
            "effective_young_modulus_mpa": round(float(self.effective_young_modulus_mpa), 2),
            "warnings": list(self.warnings),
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


def _cfg_str(settings: Any, key: str, default: str) -> str:
    if settings is None:
        return default
    val = settings.get(key, default) if isinstance(settings, dict) else getattr(settings, key, default)
    return str(val) if val is not None else default


def _resolve_mold_profile(mold_profile: Any, settings: Any) -> material_profiles.MoldMaterialProfile:
    if isinstance(mold_profile, material_profiles.MoldMaterialProfile):
        return mold_profile
    if isinstance(mold_profile, str):
        return material_profiles.MOLD_MATERIALS.get(mold_profile.upper(), material_profiles.MOLD_MATERIALS["PLA"])
    mid = _cfg_str(settings, "mold_material", "PLA").upper()
    return material_profiles.MOLD_MATERIALS.get(mid, material_profiles.MOLD_MATERIALS["PLA"])


def _resolve_cast_profile(casting_profile: Any, settings: Any) -> material_profiles.CastMaterialProfile:
    if isinstance(casting_profile, material_profiles.CastMaterialProfile):
        return casting_profile
    if isinstance(casting_profile, str):
        return material_profiles.CAST_MATERIALS.get(casting_profile.upper(), material_profiles.CAST_MATERIALS["EPOXY"])
    cid = _cfg_str(settings, "cast_material", "EPOXY").upper()
    return material_profiles.CAST_MATERIALS.get(cid, material_profiles.CAST_MATERIALS["EPOXY"])


def _pca_dimensions_mm(obj) -> tuple:
    """Compute principal-axis extents (L >= b >= h) in mm via deterministic PCA on world vertices."""
    mesh = obj.data
    n_v = len(mesh.vertices)
    if n_v < 3:
        return 0.0, 0.0, 0.0

    v_co = np.empty(n_v * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", v_co)
    v_co = v_co.reshape(-1, 3)

    m = np.array(obj.matrix_world, dtype=np.float64)
    w_verts = v_co @ m[:3, :3].T + m[:3, 3]

    centered = w_verts - w_verts.mean(axis=0)
    cov = (centered.T @ centered) / max(float(n_v), 1.0)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Sort descending by variance
    order = np.argsort(eigvals)[::-1]
    axes = eigvecs[:, order]
    proj = centered @ axes
    extents = proj.max(axis=0) - proj.min(axis=0)
    dims = sorted([float(extents[0]), float(extents[1]), float(extents[2])], reverse=True)
    return dims[0], dims[1], dims[2]


def _effective_modulus_mpa(
    mold_prof: material_profiles.MoldMaterialProfile,
    cast_prof: material_profiles.CastMaterialProfile,
    settings: Any,
) -> tuple:
    """Return (E_eff_mpa, warnings_list).

    If `young_modulus_override_mpa` (or `young_modulus`) is explicitly set in `settings`,
    uses that exact value (so analytical 2x E -> 0.5x deflection holds strictly).
    Otherwise uses `mold_prof.young_modulus` with conservative thermal softening near HDT.
    """
    warns: List[str] = []
    e_override = _cfg_float(settings, "young_modulus_override_mpa", 0.0)
    if e_override <= 0.0:
        e_override = _cfg_float(settings, "young_modulus", 0.0)

    if e_override > 0.0:
        e_mpa = e_override * 1000.0 if e_override < 50.0 else e_override
        return float(e_mpa), warns

    raw_e = float(mold_prof.get("young_modulus", 2500.0))
    e_base = raw_e * 1000.0 if 0.0 < raw_e < 50.0 else raw_e
    if mold_prof.get("mechanical_data_source", "ESTIMATED_DEFAULT") == "ESTIMATED_DEFAULT":
        warns.append("Malzeme değeri override edilmemiş (ESTIMATED_DEFAULT)")

    # Conservative thermal softening near max_service_temp (HDT)
    t_peak = max(float(cast_prof.get("pour_temp_c", 25.0)), float(cast_prof.get("exotherm_peak_c", 25.0)))
    t_max = float(mold_prof.get("max_service_temp", mold_prof.get("heat_resistance_c", 70.0)))
    if t_peak > t_max:
        factor = max(0.25, 0.65 - 0.03 * (t_peak - t_max))
        warns.append(
            f"Isıl yumuşama uyarısı: döküm tepe sıcaklığı ({t_peak:.0f}°C) > "
            f"{mold_prof.id} sınır ({t_max:.0f}°C), etkin E azaltıldı"
        )
    elif t_peak > t_max - 15.0:
        frac = (t_peak - (t_max - 15.0)) / 15.0
        factor = 1.0 - 0.35 * frac
    else:
        factor = 1.0

    return float(e_base * factor), warns


def analyze_bending(
    parts: List[Any],
    casting_profile: Any = None,
    settings: Any = None,
    mold_profile: Any = None,
    wall_report: Any = None,
) -> List[BendingReport]:
    """Analyze analytical mid-span bending & opening risk for each mold piece.

    Uses PCA to find the principal span `L` and cross-section `(b, h)`, then computes:
        delta_max = 5 * w * L^4 / (384 * E * I),  I = b * h^3 / 12.
    """
    valid_parts = sorted(
        [p for p in (parts or []) if p is not None and getattr(p, "type", None) == "MESH"],
        key=lambda o: o.name,
    )
    if len(valid_parts) < 2:
        pname = valid_parts[0].name if valid_parts else "NONE"
        return [
            BendingReport(
                part_name=pname,
                span_mm=0.0,
                deflection_mm=0.0,
                deflection_limit_mm=0.0,
                mid_span_opening_risk=0.0,
                status=SKIP,
                warnings=["Yetersiz kalıp parçası (en az 2 parça gerekli)"],
            )
        ]

    mold_prof = _resolve_mold_profile(mold_profile, settings)
    cast_prof = _resolve_cast_profile(casting_profile, settings)
    e_eff_mpa, base_warns = _effective_modulus_mpa(mold_prof, cast_prof, settings)

    limit_divisor = max(_cfg_float(settings, "deflection_limit_ratio", 500.0), 1.0)
    warn_risk_thresh = _cfg_float(settings, "bending_risk_warn_threshold", 0.70)
    fail_risk_thresh = _cfg_float(settings, "bending_risk_fail_threshold", 1.00)
    pressure_override_mpa = _cfg_float(settings, "casting_pressure_mpa", 0.0)
    if pressure_override_mpa <= 0.0:
        p_bar = _cfg_float(settings, "casting_pressure_bar", 0.0)
        pressure_override_mpa = p_bar * 0.1 if p_bar > 0.0 else 0.0

    # Optional wall thickness reference (safe dict/attr access)
    wall_min_map: Dict[str, float] = {}
    if wall_report is not None:
        w_pieces = wall_report.get("pieces", []) if isinstance(wall_report, dict) else getattr(wall_report, "pieces", [])
        for wp in (w_pieces or []):
            wp_name = wp.get("piece_name") if isinstance(wp, dict) else getattr(wp, "piece_name", None)
            wp_min = wp.get("min_wall_mm") if isinstance(wp, dict) else getattr(wp, "min_wall_mm", None)
            if wp_name and wp_min is not None:
                wall_min_map[wp_name] = float(wp_min)

    reports: List[BendingReport] = []
    try:
        with sealing_engine.assembled_parts_context(valid_parts):
            for obj in valid_parts:
                warns = list(base_warns)
                L, b, h = _pca_dimensions_mm(obj)
                if L <= 1e-6 or b <= 1e-6 or h <= 1e-6 or e_eff_mpa <= 1e-6:
                    reports.append(
                        BendingReport(
                            part_name=obj.name,
                            span_mm=L,
                            deflection_mm=0.0,
                            deflection_limit_mm=0.0,
                            mid_span_opening_risk=0.0,
                            status=FAIL,
                            effective_young_modulus_mpa=e_eff_mpa,
                            warnings=warns + ["NUMERIC_ERROR: Geçersiz parça boyutu veya E=0"],
                        )
                    )
                    continue

                # If optional Stage 6 wall thickness report indicates a thinner local wall, note it
                eff_h = h
                if obj.name in wall_min_map and 0.5 <= wall_min_map[obj.name] < h:
                    warns.append(f"Referans min et kalınlığı: {wall_min_map[obj.name]:.2f} mm")

                # Second moment of area I = b * h^3 / 12 (mm^4)
                inertia = (b * (eff_h ** 3)) / 12.0

                # Distributed load w = p_mpa * b (N/mm)
                if pressure_override_mpa > 0.0:
                    p_mpa = pressure_override_mpa
                else:
                    p_hydro = material_profiles.hydrostatic_pressure_at_temp(cast_prof, head_height_mm=L)
                    # Standard gravity pour + practical head floor (0.02 MPa = 0.2 bar)
                    p_mpa = max(p_hydro, 0.02)

                w_n_per_mm = p_mpa * b
                denom = 384.0 * e_eff_mpa * inertia
                if denom <= 1e-12:
                    reports.append(
                        BendingReport(
                            part_name=obj.name,
                            span_mm=L,
                            deflection_mm=0.0,
                            deflection_limit_mm=0.0,
                            mid_span_opening_risk=0.0,
                            status=FAIL,
                            effective_young_modulus_mpa=e_eff_mpa,
                            warnings=warns + ["NUMERIC_ERROR: Atalet momenti sıfır"],
                        )
                    )
                    continue

                delta_max = (5.0 * w_n_per_mm * (L ** 4)) / denom
                limit_mm = L / limit_divisor
                risk = delta_max / max(limit_mm, 1e-9)

                if not all(math.isfinite(v) for v in (L, delta_max, limit_mm, risk, e_eff_mpa)):
                    reports.append(
                        BendingReport(
                            part_name=obj.name,
                            span_mm=0.0,
                            deflection_mm=0.0,
                            deflection_limit_mm=0.0,
                            mid_span_opening_risk=0.0,
                            status=FAIL,
                            effective_young_modulus_mpa=0.0,
                            warnings=warns + ["NUMERIC_ERROR: Eğilme hesabında sonlu olmayan değer"],
                        )
                    )
                    continue

                if risk > fail_risk_thresh:
                    st = FAIL
                    warns.append(
                        f"Orta açıklık/eğilme FAIL: sehim {delta_max:.3f} mm > limit {limit_mm:.3f} mm "
                        f"(risk={risk:.2f})"
                    )
                elif risk > warn_risk_thresh:
                    st = WARNING
                    warns.append(
                        f"Orta açıklık/eğilme WARNING: sehim {delta_max:.3f} mm / limit {limit_mm:.3f} mm "
                        f"(risk={risk:.2f})"
                    )
                else:
                    st = PASS

                reports.append(
                    BendingReport(
                        part_name=obj.name,
                        span_mm=L,
                        deflection_mm=delta_max,
                        deflection_limit_mm=limit_mm,
                        mid_span_opening_risk=risk,
                        status=st,
                        effective_young_modulus_mpa=e_eff_mpa,
                        warnings=warns,
                    )
                )
    except Exception as exc:
        return [
            BendingReport(
                part_name="ERROR",
                span_mm=0.0,
                deflection_mm=0.0,
                deflection_limit_mm=0.0,
                mid_span_opening_risk=0.0,
                status=FAIL,
                warnings=[str(exc)],
            )
        ]

    return reports


# ---------------------------------------------------------------------------
# Stage 7D — Unified Mechanical Safety Suite (graceful degradation, no operator dependency)
# ---------------------------------------------------------------------------

MANDATORY_SUITE_DISCLAIMER = (
    "Bu aşamada FEA ve CFD yapılmamıştır. Sızdırmazlık ve sızıntı sonuçları geometrik + "
    "analitik + sezgisel tahminlerdir (ANALYTICAL_ESTIMATE, LEAK_RISK_HEURISTIC). "
    "Deneysel doğrulama yapılmamıştır. Malzeme parametreleri ESTIMATED_DEFAULT olup "
    "kullanıcı tarafından değiştirilebilir."
)


@dataclass
class MechanicalSafetySuiteReport:
    overall_status: str  # PASS / WARNING / FAIL / SKIP
    sealing: Any = None
    clamp: Any = None
    bending: List[BendingReport] = field(default_factory=list)
    channel_collision: Any = None
    leak: Any = None
    reasons: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    disclaimer: str = MANDATORY_SUITE_DISCLAIMER
    label: str = "STAGE7_MECHANICAL_SAFETY_SUITE (Non-FEA, Non-CFD)"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_status": self.overall_status,
            "label": self.label,
            "disclaimer": self.disclaimer,
            "reasons": list(self.reasons),
            "errors": list(self.errors),
            "sealing": self.sealing.to_dict() if self.sealing is not None else None,
            "clamp": self.clamp.to_dict() if self.clamp is not None else None,
            "bending": [b.to_dict() for b in (self.bending or [])],
            "channel_collision": self.channel_collision.to_dict() if self.channel_collision is not None else None,
            "leak": self.leak.to_dict() if self.leak is not None else None,
        }


_LAST_SUITE_REPORTS: Dict[str, MechanicalSafetySuiteReport] = {}


def get_suite_report(key: str = "__default__") -> Optional[MechanicalSafetySuiteReport]:
    return _LAST_SUITE_REPORTS.get(key)


def clear_suite_reports():
    _LAST_SUITE_REPORTS.clear()


def run_mechanical_safety_suite(
    parts: List[Any],
    bolts: Optional[List[Any]] = None,
    pins: Optional[List[Any]] = None,
    channels: Any = None,
    mold_profile: Any = None,
    casting_profile: Any = None,
    settings: Any = None,
    wall_report: Any = None,
    delta_t: float = 0.0,
    scene: Any = None,
    cache_key: str = "__default__",
    _inject_fault: Optional[str] = None,
) -> MechanicalSafetySuiteReport:
    """Run all Stage 7 engines (7A + 7B + 7C) sequentially with graceful degradation.

    - Safe to call outside Blender operators (uses `logging.getLogger("easymold")`, never `self.report`).
    - Wraps geometry inspection in `sealing_engine.assembled_parts_context(valid_parts)` so exploded
      transforms are always restored in `finally`; any restore failure halts with `EXPLODE_RESTORE_FAILED`.
    - If an individual sub-engine raises an exception, marks that sub-engine FAIL and continues running
      the remaining engines.
    """
    from . import channel_collision as cc_mod, clamping_analysis as ca_mod, leak_engine as le_mod

    valid_parts = sorted(
        [p for p in (parts or []) if p is not None and getattr(p, "type", None) == "MESH"],
        key=lambda o: o.name,
    )
    if len(valid_parts) < 2:
        skip_seal = sealing_engine.analyze_sealing(valid_parts, settings=settings)
        skip_clamp = ca_mod.compute_clamp_distribution(valid_parts, bolts or [], settings=settings)
        skip_bend = analyze_bending(valid_parts, casting_profile=casting_profile, settings=settings, mold_profile=mold_profile)
        skip_coll = cc_mod.detect_channel_collisions(valid_parts, channels, bolts=bolts, pins=pins, settings=settings)
        skip_leak = le_mod.estimate_leak_risk(skip_seal, skip_clamp, skip_bend, skip_coll, mold_profile, casting_profile, delta_t=delta_t)
        rep = MechanicalSafetySuiteReport(
            overall_status=SKIP,
            sealing=skip_seal,
            clamp=skip_clamp,
            bending=skip_bend,
            channel_collision=skip_coll,
            leak=skip_leak,
            reasons=["Yetersiz kalıp parçası (en az 2 parça gerekli)"],
        )
        _LAST_SUITE_REPORTS[cache_key] = rep
        return rep

    mold_prof = _resolve_mold_profile(mold_profile, settings)
    cast_prof = _resolve_cast_profile(casting_profile, settings)

    seal_rep = None
    clamp_rep = None
    bend_reps: List[BendingReport] = []
    coll_rep = None
    leak_rep = None
    errors: List[str] = []
    reasons: List[str] = []

    try:
        with sealing_engine.assembled_parts_context(valid_parts):
            # Optional fault injection hook for testing explode-restore safety
            if _inject_fault == "BEFORE_SEALING":
                raise RuntimeError("INJECTED_TEST_FAULT")

            # 3A: Sealing
            try:
                if _inject_fault == "SEALING":
                    raise RuntimeError("INJECTED_SEALING_FAULT")
                seal_rep = sealing_engine.analyze_sealing(valid_parts, settings=settings)
            except Exception as exc:
                msg = f"Sealing engine error: {exc}"
                _LOG.warning(msg)
                errors.append(msg)
                seal_rep = sealing_engine.SealingReport(pairs=[], overall_status=FAIL, summary=msg, reasons=[msg])

            # 3B.1: Clamping pressure distribution
            try:
                if _inject_fault == "CLAMP":
                    raise RuntimeError("INJECTED_CLAMP_FAULT")
                clamp_rep = ca_mod.compute_clamp_distribution(valid_parts, bolts or [], settings=settings)
            except Exception as exc:
                msg = f"Clamp distribution error: {exc}"
                _LOG.warning(msg)
                errors.append(msg)
                clamp_rep = ca_mod.ClampDistributionReport(0.0, 0.0, 0.0, 1.0, [], FAIL, reasons=[msg])

            # 3B.2: Bending
            try:
                if _inject_fault == "BENDING":
                    raise RuntimeError("INJECTED_BENDING_FAULT")
                bend_reps = analyze_bending(
                    valid_parts,
                    casting_profile=cast_prof,
                    settings=settings,
                    mold_profile=mold_prof,
                    wall_report=wall_report,
                )
            except Exception as exc:
                msg = f"Bending engine error: {exc}"
                _LOG.warning(msg)
                errors.append(msg)
                bend_reps = [BendingReport("ERROR", 0.0, 0.0, 0.0, 0.0, FAIL, warnings=[msg])]

            # 3C.1: Channel collision
            try:
                if _inject_fault == "CHANNEL_COLLISION":
                    raise RuntimeError("INJECTED_CHANNEL_FAULT")
                coll_rep = cc_mod.detect_channel_collisions(
                    valid_parts, channels, bolts=bolts, pins=pins, settings=settings
                )
            except Exception as exc:
                msg = f"Channel collision error: {exc}"
                _LOG.warning(msg)
                errors.append(msg)
                coll_rep = cc_mod.ChannelCollisionReport([], 0.0, 0.0, 0.0, FAIL, reasons=[msg])

            # 3C.2: Leak risk
            try:
                leak_rep = le_mod.estimate_leak_risk(
                    seal_rep, clamp_rep, bend_reps, coll_rep, mold_prof, cast_prof, delta_t=delta_t
                )
            except Exception as exc:
                msg = f"Leak engine error: {exc}"
                _LOG.warning(msg)
                errors.append(msg)
                leak_rep = le_mod.LeakReport(score=100, status=FAIL, reasons=[msg, le_mod.MANDATORY_DISCLAIMER])
    except sealing_engine.ExplodeRestoreError as exc:
        msg = str(exc)
        _LOG.warning(msg)
        rep = MechanicalSafetySuiteReport(
            overall_status=FAIL,
            reasons=[msg],
            errors=[msg],
        )
        _LAST_SUITE_REPORTS[cache_key] = rep
        return rep
    except Exception as exc:
        # Outer exception (e.g. injected fault); explode context already restored in finally!
        msg = f"Suite aborted: {exc}"
        _LOG.warning(msg)
        rep = MechanicalSafetySuiteReport(
            overall_status=FAIL,
            reasons=[msg],
            errors=[msg],
        )
        _LAST_SUITE_REPORTS[cache_key] = rep
        return rep

    # Aggregate overall status & reasons
    sub_statuses = [
        seal_rep.overall_status if seal_rep else FAIL,
        clamp_rep.status if clamp_rep else FAIL,
        coll_rep.status if coll_rep else FAIL,
        leak_rep.status if leak_rep else FAIL,
    ] + [b.status for b in bend_reps]

    if errors or any(s == FAIL for s in sub_statuses):
        overall = FAIL
    elif any(s == WARNING for s in sub_statuses):
        overall = WARNING
    elif all(s == SKIP for s in sub_statuses):
        overall = SKIP
    else:
        overall = PASS

    for src in (
        getattr(seal_rep, "reasons", []),
        getattr(clamp_rep, "reasons", []),
        getattr(coll_rep, "reasons", []),
        getattr(leak_rep, "reasons", []),
    ):
        for r in (src or []):
            if r and r not in reasons:
                reasons.append(r)
    for b in bend_reps:
        if b.status in (FAIL, WARNING):
            for w in b.warnings:
                if w and w not in reasons:
                    reasons.append(w)

    if overall in (FAIL, WARNING):
        _LOG.warning("EasyMold Stage 7 Mechanical Safety Suite: %s (%d reasons)", overall, len(reasons))

    suite_rep = MechanicalSafetySuiteReport(
        overall_status=overall,
        sealing=seal_rep,
        clamp=clamp_rep,
        bending=bend_reps,
        channel_collision=coll_rep,
        leak=leak_rep,
        reasons=reasons,
        errors=errors,
    )
    _LAST_SUITE_REPORTS[cache_key] = suite_rep

    # Persist concise JSON summaries on scene if available
    if scene is not None:
        try:
            if hasattr(scene, "easymold_last_sealing_report") and seal_rep is not None:
                scene.easymold_last_sealing_report = json.dumps(seal_rep.to_dict(), ensure_ascii=False)
            if hasattr(scene, "easymold_last_clamp_report") and clamp_rep is not None:
                scene.easymold_last_clamp_report = json.dumps(clamp_rep.to_dict(), ensure_ascii=False)
            if hasattr(scene, "easymold_last_bending_report"):
                scene.easymold_last_bending_report = json.dumps([b.to_dict() for b in bend_reps], ensure_ascii=False)
            if hasattr(scene, "easymold_last_channel_collision_report") and coll_rep is not None:
                scene.easymold_last_channel_collision_report = json.dumps(coll_rep.to_dict(), ensure_ascii=False)
            if hasattr(scene, "easymold_last_leak_report") and leak_rep is not None:
                scene.easymold_last_leak_report = json.dumps(leak_rep.to_dict(), ensure_ascii=False)
            if hasattr(scene, "easymold_last_mech_suite_report"):
                scene.easymold_last_mech_suite_report = json.dumps(suite_rep.to_dict(), ensure_ascii=False)
        except Exception as exc:
            _LOG.warning("Could not store Stage 7 scene report strings: %s", exc)

    return suite_rep
