# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Pre-Export Production Validation Gate (Stage 8D.1).

Aggregates Stage 2-7 verification results (reading cached reports without
recomputing where available) together with Stage 8A (mesh integrity),
8B (printability), and 8C (feature geometry) into a single production gate.

- Any stage FAIL -> gate overall_status = FAIL (blocks export unless force_export=True).
- force_export=True on FAIL records `override=True` and `"OVERRIDDEN: <reason>"`.
- Graceful degradation: if any stage raises an exception, marks that stage FAIL,
  sets `graceful_degradation=True`, and continues running all remaining stages.
- Safe to call outside Blender operator context (uses `logging.getLogger("easymold")`).
"""
from dataclasses import dataclass, field
import json
import logging
import os
import subprocess
from typing import Any, Dict, List, Optional

from . import (
    demolding_engine,
    fastening_engine,
    feature_validation,
    material_profiles,
    mechanical_safety_engine,
    pouring_engine,
    printability_engine,
    stl_validation_engine,
    vent_engine,
    wall_thickness_engine,
)

_LOG = logging.getLogger("easymold")

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"
SKIP = "SKIP"

STAGE8_DISCLAIMER = (
    "Bu aşamada overhang köprü analizi, destek malzeme tahmini ve warp simülasyonu yoktur. "
    "Manifold tanımı Blender bmesh semantiğine dayanır; slicer tanımıyla birebir aynı değildir. "
    "Printability sonuçları kullanıcı tarafından girilen printer profiline bağlıdır. "
    "FEA/CFD yapılmamıştır. Deneysel doğrulama yapılmamıştır."
)

_CACHED_GIT_HASH: Optional[str] = None


def _get_commit_hash_reference() -> str:
    global _CACHED_GIT_HASH
    if _CACHED_GIT_HASH is not None:
        return _CACHED_GIT_HASH
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_dir,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        _CACHED_GIT_HASH = out.decode("utf-8", errors="ignore").strip() or "unknown"
    except Exception:
        _CACHED_GIT_HASH = "unknown"
    return _CACHED_GIT_HASH


@dataclass
class StageGateEntry:
    stage: str
    status: str  # PASS / WARNING / FAIL / SKIP
    reasons: List[str] = field(default_factory=list)
    commit_hash_reference: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "status": self.status,
            "reasons": list(self.reasons),
            "commit_hash_reference": self.commit_hash_reference,
        }


@dataclass
class ExportGateReport:
    overall_status: str  # PASS / WARNING / FAIL / SKIP
    stages: List[StageGateEntry] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    override: bool = False
    override_reason: str = ""
    graceful_degradation: bool = False
    errors: List[str] = field(default_factory=list)
    disclaimer: str = STAGE8_DISCLAIMER
    label: str = "STL_PRODUCTION_VALIDATION_GATE (Non-FEA, Non-CFD)"
    stl_report: Any = field(default=None, repr=False)
    printability_reports: List[Any] = field(default_factory=list, repr=False)
    feature_report: Any = field(default=None, repr=False)
    stage7_report: Any = field(default=None, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_status": self.overall_status,
            "override": bool(self.override),
            "override_reason": self.override_reason,
            "graceful_degradation": bool(self.graceful_degradation),
            "errors": list(self.errors),
            "reasons": list(self.reasons),
            "disclaimer": self.disclaimer,
            "label": self.label,
            "stages": [s.to_dict() for s in self.stages],
        }


_LAST_GATE_REPORTS: Dict[str, ExportGateReport] = {}


def get_last_gate_report(key: str = "__default__") -> Optional[ExportGateReport]:
    return _LAST_GATE_REPORTS.get(key)


def clear_gate_reports():
    _LAST_GATE_REPORTS.clear()


def _parse_scene_json(scene: Any, prop_name: str) -> Optional[dict]:
    if scene is None or not hasattr(scene, prop_name):
        return None
    raw = getattr(scene, prop_name, "")
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def _status_of(obj: Any, default: str = SKIP) -> str:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return str(obj.get("overall_status", obj.get("status", default)))
    return str(getattr(obj, "overall_status", getattr(obj, "status", default)))


def _reasons_of(obj: Any) -> List[str]:
    if obj is None:
        return []
    if isinstance(obj, dict):
        r = obj.get("reasons") or obj.get("warnings_tr") or obj.get("warnings_en") or []
        return [str(x) for x in r]
    r = getattr(obj, "reasons", None) or getattr(obj, "warnings_tr", None) or getattr(obj, "warnings_en", None) or []
    return [str(x) for x in r]


def run_export_gate(
    context: Any = None,
    parts: Optional[List[Any]] = None,
    settings: Any = None,
    force_export: bool = False,
    force_reason: str = "",
    precomputed: Optional[Dict[str, Any]] = None,
    bolts: Optional[List[Any]] = None,
    pins: Optional[List[Any]] = None,
    pour_channels: Any = None,
    vent_channels: Any = None,
    mold_profile: Any = None,
    casting_profile: Any = None,
    cache_key: str = "__default__",
    _inject_fault: Optional[str] = None,
) -> ExportGateReport:
    """Execute the unified Stage 2-8 pre-export validation gate.

    Reads cached Stage 2-7 results from `precomputed` or `scene.easymold_last_*_report`
    without recomputing them if already present. Never relies on operator `self.report`.
    """
    scene = getattr(context, "scene", None) if context is not None else None
    props = getattr(scene, "easymold_props", None) if scene is not None else None
    if settings is None and scene is not None:
        settings = getattr(scene, "easymold_print_settings", None)

    valid_parts = sorted(
        [p for p in (parts or []) if p is not None and getattr(p, "type", None) == "MESH"],
        key=lambda o: o.name,
    )
    if not valid_parts:
        rep = ExportGateReport(
            overall_status=SKIP,
            stages=[],
            reasons=["Kalıp bulunamadı"],
        )
        _LAST_GATE_REPORTS[cache_key] = rep
        return rep

    pre = precomputed or {}
    commit_ref = _get_commit_hash_reference()
    stages: List[StageGateEntry] = []
    errors: List[str] = []
    graceful = False

    # Resolve active material profiles
    if mold_profile is None and props is not None:
        mech = getattr(scene, "easymold_mech_settings", None)
        mold_profile = material_profiles.get_active_mold_profile(props, mech_settings=mech)
    if casting_profile is None and props is not None:
        casting_profile = material_profiles.get_active_cast_profile(props)
    if mold_profile is None:
        mold_profile = material_profiles.MOLD_MATERIALS["ABS"]
    if casting_profile is None:
        casting_profile = material_profiles.CAST_MATERIALS["EPOXY"]

    # 1. Stage 2 — Demolding (read cached or precomputed)
    try:
        if _inject_fault == "STAGE2":
            raise RuntimeError("INJECTED_STAGE2_FAULT")
        s2 = pre.get("stage2")
        if s2 is None and context is not None:
            from . import utils
            src = utils.resolve_source(getattr(context, "active_object", None))
            s2 = demolding_engine.get_last_report(src) if hasattr(demolding_engine, "get_last_report") else None
        st2 = _status_of(s2, default=PASS if s2 is None else SKIP)
        if s2 is None:
            stages.append(StageGateEntry("STAGE2_DEMOLDING", SKIP, ["Önbellekte AŞAMA 2 raporu yok"], commit_ref))
        else:
            stages.append(StageGateEntry("STAGE2_DEMOLDING", st2, _reasons_of(s2), commit_ref))
    except Exception as exc:
        graceful = True
        msg = f"STAGE2_DEMOLDING error: {exc}"
        _LOG.warning(msg)
        errors.append(msg)
        stages.append(StageGateEntry("STAGE2_DEMOLDING", FAIL, [msg], commit_ref))

    # 2. Stage 4 — Fastening (read cached or precomputed)
    frep = pre.get("stage4")
    try:
        if _inject_fault == "STAGE4":
            raise RuntimeError("INJECTED_STAGE4_FAULT")
        if frep is None and context is not None:
            from . import utils
            src = utils.resolve_source(getattr(context, "active_object", None))
            frep = fastening_engine.get_fastening_report(src)
        if frep is None:
            stages.append(StageGateEntry("STAGE4_FASTENING", SKIP, ["Önbellekte AŞAMA 4 raporu yok"], commit_ref))
        else:
            stages.append(StageGateEntry("STAGE4_FASTENING", _status_of(frep, SKIP), _reasons_of(frep), commit_ref))
            if isinstance(frep, dict):
                if bolts is None and isinstance(frep.get("bolts"), list):
                    bolts = list(frep["bolts"])
                if pins is None and isinstance(frep.get("keys"), list):
                    pins = list(frep["keys"])
            else:
                if bolts is None and hasattr(frep, "bolts"):
                    bolts = list(frep.bolts)
                if pins is None and hasattr(frep, "keys"):
                    pins = list(frep.keys)
    except Exception as exc:
        graceful = True
        msg = f"STAGE4_FASTENING error: {exc}"
        _LOG.warning(msg)
        errors.append(msg)
        stages.append(StageGateEntry("STAGE4_FASTENING", FAIL, [msg], commit_ref))

    # 3. Stage 6 — Thermal compatibility + Wall thickness
    wrep = pre.get("wall_report")
    try:
        if _inject_fault == "STAGE6":
            raise RuntimeError("INJECTED_STAGE6_FAULT")
        compat = material_profiles.check_material_compatibility(mold_profile, casting_profile)
        s6_reasons = list(compat.get("warnings_tr") or [])
        s6_status = compat["status"]
        if wrep is None and context is not None:
            from . import utils
            src = utils.resolve_source(getattr(context, "active_object", None))
            wrep = wall_thickness_engine.get_wall_report(src)
        if wrep is not None:
            wst = _status_of(wrep, PASS)
            if wst == FAIL:
                s6_status = FAIL
            elif wst == WARNING and s6_status == PASS:
                s6_status = WARNING
            s6_reasons.extend(_reasons_of(wrep))
        stages.append(StageGateEntry("STAGE6_THERMAL_WALL", s6_status, s6_reasons, commit_ref))
    except Exception as exc:
        graceful = True
        msg = f"STAGE6_THERMAL_WALL error: {exc}"
        _LOG.warning(msg)
        errors.append(msg)
        stages.append(StageGateEntry("STAGE6_THERMAL_WALL", FAIL, [msg], commit_ref))

    # 4. Stage 7 — Mechanical Safety Suite (read cached scene JSON or precomputed, else run once)
    s7 = pre.get("stage7")
    try:
        if _inject_fault == "STAGE7":
            raise RuntimeError("INJECTED_STAGE7_FAULT")
        if s7 is None:
            s7 = _parse_scene_json(scene, "easymold_last_mech_suite_report")
        if s7 is None:
            ch_all = []
            if pour_channels:
                ch_all.extend(pour_channels if isinstance(pour_channels, list) else [pour_channels])
            if vent_channels:
                ch_all.extend(vent_channels if isinstance(vent_channels, list) else [vent_channels])
            mech_s = getattr(scene, "easymold_mech_settings", None) if scene is not None else None
            s7 = mechanical_safety_engine.run_mechanical_safety_suite(
                parts=valid_parts,
                bolts=bolts or [],
                pins=pins or [],
                channels=ch_all,
                mold_profile=mold_profile,
                casting_profile=casting_profile,
                settings=mech_s,
                wall_report=wrep,
                scene=scene,
                cache_key=cache_key,
            )
        st7 = _status_of(s7, SKIP)
        r7 = _reasons_of(s7)
        if st7 == FAIL and not any("AŞAMA 7" in x for x in r7):
            r7 = [f"AŞAMA 7 mekanik güvenlik FAIL: {r7[0] if r7 else 'detay raporda'}"] + r7
        stages.append(StageGateEntry("STAGE7_MECHANICAL_SAFETY", st7, r7, commit_ref))
    except Exception as exc:
        graceful = True
        msg = f"STAGE7_MECHANICAL_SAFETY error: {exc}"
        _LOG.warning(msg)
        errors.append(msg)
        stages.append(StageGateEntry("STAGE7_MECHANICAL_SAFETY", FAIL, [msg], commit_ref))

    # 5. Stage 8A — STL Mesh Integrity
    stl_rep = None
    try:
        if _inject_fault == "STAGE8A":
            raise RuntimeError("INJECTED_STAGE8A_FAULT")
        stl_rep = stl_validation_engine.validate_all_parts(valid_parts, settings=settings)
        stages.append(StageGateEntry("STAGE8A_MESH_INTEGRITY", stl_rep.overall_status, list(stl_rep.reasons), commit_ref))
    except Exception as exc:
        graceful = True
        msg = f"STAGE8A_MESH_INTEGRITY error: {exc}"
        _LOG.warning(msg)
        errors.append(msg)
        stages.append(StageGateEntry("STAGE8A_MESH_INTEGRITY", FAIL, [msg], commit_ref))

    # 6. Stage 8B — Printability
    print_reps: List[Any] = []
    try:
        if _inject_fault == "STAGE8B":
            raise RuntimeError("INJECTED_STAGE8B_FAULT")
        print_reps = printability_engine.validate_all_printability(
            valid_parts,
            printer_settings=settings,
            wall_report=wrep,
            fastening_report=frep if frep is not None else bolts,
        )
        p_reasons = [r for pr in print_reps for r in pr.reasons]
        if any(pr.status == FAIL for pr in print_reps):
            p_st = FAIL
        elif any(pr.status == WARNING for pr in print_reps):
            p_st = WARNING
        elif all(pr.status == SKIP for pr in print_reps):
            p_st = SKIP
        else:
            p_st = PASS
        stages.append(StageGateEntry("STAGE8B_PRINTABILITY", p_st, p_reasons, commit_ref))
    except Exception as exc:
        graceful = True
        msg = f"STAGE8B_PRINTABILITY error: {exc}"
        _LOG.warning(msg)
        errors.append(msg)
        stages.append(StageGateEntry("STAGE8B_PRINTABILITY", FAIL, [msg], commit_ref))

    # 7. Stage 8C — Feature Validation
    feat_rep = None
    try:
        if _inject_fault == "STAGE8C":
            raise RuntimeError("INJECTED_STAGE8C_FAULT")
        cc_rep = s7.get("channel_collision") if isinstance(s7, dict) else getattr(s7, "channel_collision", None)
        feat_rep = feature_validation.validate_all_features(
            valid_parts,
            bolts=bolts or [],
            pins=pins or [],
            pour_channels=pour_channels,
            vent_channels=vent_channels,
            settings=settings,
            channel_collision_report=cc_rep,
        )
        stages.append(StageGateEntry("STAGE8C_FEATURE_GEOMETRY", feat_rep.overall_status, list(feat_rep.reasons), commit_ref))
    except Exception as exc:
        graceful = True
        msg = f"STAGE8C_FEATURE_GEOMETRY error: {exc}"
        _LOG.warning(msg)
        errors.append(msg)
        stages.append(StageGateEntry("STAGE8C_FEATURE_GEOMETRY", FAIL, [msg], commit_ref))

    # Aggregate gate decision
    all_reasons: List[str] = []
    for s in stages:
        if s.status in (FAIL, WARNING):
            for r in s.reasons:
                if r and r not in all_reasons:
                    all_reasons.append(r)

    if any(s.status == FAIL for s in stages):
        overall = FAIL
    elif any(s.status == WARNING for s in stages):
        overall = WARNING
    elif all(s.status == SKIP for s in stages):
        overall = SKIP
    else:
        overall = PASS

    override_flag = False
    override_text = ""
    if overall == FAIL and force_export:
        override_flag = True
        override_text = force_reason.strip() if force_reason and force_reason.strip() else "User force_export override"
        all_reasons.insert(0, f"OVERRIDDEN: {override_text}")

    if overall in (FAIL, WARNING):
        _LOG.warning("EasyMold Stage 8 Export Gate: %s (override=%s, %d reasons)", overall, override_flag, len(all_reasons))

    gate_report = ExportGateReport(
        overall_status=overall,
        stages=stages,
        reasons=all_reasons,
        override=override_flag,
        override_reason=override_text,
        graceful_degradation=graceful,
        errors=errors,
        stl_report=stl_rep,
        printability_reports=print_reps,
        feature_report=feat_rep,
        stage7_report=s7,
    )
    _LAST_GATE_REPORTS[cache_key] = gate_report

    if scene is not None and hasattr(scene, "easymold_last_export_gate"):
        try:
            scene.easymold_last_export_gate = json.dumps(gate_report.to_dict(), ensure_ascii=False)
        except Exception as exc:
            _LOG.warning("Could not save easymold_last_export_gate on scene: %s", exc)

    return gate_report
