# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Material-Aware Pouring Channel & Simplified Geometric Fill Analysis Engine (Stage 6).

IMPORTANT ENGINEERING BOUNDARY:
- Uses a GEOMETRIC_FILL_ESTIMATE (Non-CFD): voxel/ray reachability, narrow-section bottleneck
  detection, and gravity/fill-direction height progression.
- Never claims viscous CFD, heat transfer, or chemical cure simulation.
"""
from dataclasses import dataclass, field

import numpy as np
from mathutils import Vector

from . import collision_engine as ce, material_profiles, utils


@dataclass
class PouringReport:
    status: str                          # PASS, WARNING, FAIL
    method_tag: str                      # "GEOMETRIC_FILL_ESTIMATE (Non-CFD)"
    cast_material: str
    mold_material: str
    fill_direction: Vector
    recommended_sprue_r_mm: float
    current_sprue_r_mm: float
    entry_point: Vector
    bottleneck_min_mm: float
    bottleneck_risk: bool
    last_to_fill_points: list = field(default_factory=list)
    wall_around_sprue_mm: float = 0.0
    warnings_en: list = field(default_factory=list)
    warnings_tr: list = field(default_factory=list)

    def to_dict(self):
        return {
            'status': self.status,
            'method_tag': self.method_tag,
            'cast_material': self.cast_material,
            'mold_material': self.mold_material,
            'fill_direction': [round(c, 3) for c in self.fill_direction],
            'recommended_sprue_r_mm': round(self.recommended_sprue_r_mm, 2),
            'current_sprue_r_mm': round(self.current_sprue_r_mm, 2),
            'entry_point': [round(c, 2) for c in self.entry_point] if self.entry_point else None,
            'bottleneck_min_mm': round(self.bottleneck_min_mm, 2),
            'bottleneck_risk': self.bottleneck_risk,
            'last_to_fill_count': len(self.last_to_fill_points),
            'wall_around_sprue_mm': round(self.wall_around_sprue_mm, 2),
            'warnings_en': list(self.warnings_en),
            'warnings_tr': list(self.warnings_tr),
        }


_POURING_REPORTS = {}


def get_pouring_report(source):
    return _POURING_REPORTS.get(source.name) if source is not None else None


def clear_pouring_reports():
    _POURING_REPORTS.clear()


def _detect_narrow_bottleneck(master_col: ce.MeshCollider):
    """Estimate minimum internal cross-section thickness (mm) of the product via opposing face-normal raycasts."""
    mesh = master_col.obj.data
    n_f = len(mesh.polygons)
    if master_col.bvh is None or n_f == 0:
        return 10.0
    centers = np.empty(n_f * 3, dtype=np.float64)
    normals = np.empty(n_f * 3, dtype=np.float64)
    mesh.polygons.foreach_get("center", centers)
    mesh.polygons.foreach_get("normal", normals)
    m = np.array(master_col.obj.matrix_world, dtype=np.float64)
    w_c = centers.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    w_n = normals.reshape(-1, 3) @ m[:3, :3].T
    norms = np.linalg.norm(w_n, axis=1, keepdims=True)
    w_n = np.divide(w_n, norms, out=np.zeros_like(w_n), where=norms > 1e-9)

    min_thick = 1e9
    step = max(1, n_f // 200)
    for idx in range(0, n_f, step):
        p = Vector(w_c[idx])
        inward = -Vector(w_n[idx])
        if inward.length < 1e-4:
            continue
        hit = master_col.bvh.ray_cast(p + inward * 0.05, inward)
        if hit[0] is not None and hit[3] > 0.05:
            min_thick = min(min_thick, float(hit[3]) + 0.05)
    return min_thick if min_thick < 1e8 else float(min(master_col.size))


def analyze_pouring(source, props, fill_dir=None) -> PouringReport:
    """Analyze pouring channel sizing, thermal compatibility, bottleneck risk, and last-to-fill zones."""
    mold_prof = material_profiles.get_active_mold_profile(props)
    cast_prof = material_profiles.get_active_cast_profile(props)
    compat = material_profiles.check_material_compatibility(mold_prof, cast_prof)

    master_col = ce.MeshCollider(source)
    fdir = (fill_dir.normalized() if fill_dir is not None else Vector((0.0, 0.0, 1.0)))

    # Project vertices onto fill direction to find entry (lowest or highest) & last-to-fill peaks
    f_np = np.array((fdir.x, fdir.y, fdir.z), dtype=np.float64)
    proj = master_col.co @ f_np
    lo_idx = int(np.argmin(proj))
    hi_idx = int(np.argmax(proj))
    entry_pt = Vector(master_col.co[lo_idx if cast_prof.recommended_fill_dir == 'BOTTOM_UP' else hi_idx])

    # Last-to-fill regions: top 5% along fill direction
    top_thresh = float(proj.max()) - max(0.5, float(proj.max() - proj.min()) * 0.05)
    top_pts = master_col.co[proj >= top_thresh]
    last_pts = []
    min_sep = max(props.vent_radius * 3.0, 4.0)
    for p in top_pts[::max(1, len(top_pts) // 60)]:
        v = Vector(p)
        if all((v - q).length > min_sep for q in last_pts):
            last_pts.append(v)
            if len(last_pts) >= 8:
                break

    # Narrow-section bottleneck check (viscous materials like plaster/epoxy struggle in <2.5mm channels)
    min_thick = _detect_narrow_bottleneck(master_col)
    visc_thresh = 3.0 if cast_prof.viscosity_cp >= 1200 else (2.0 if cast_prof.viscosity_cp >= 400 else 1.2)
    bottleneck_risk = min_thick < visc_thresh

    # Recommended sprue radius scaled by viscosity
    rec_sprue = cast_prof.recommended_sprue_r_mm
    cur_sprue = float(props.sprue_radius)
    wall_around = max(0.0, (props.margin if props.mold_type == 'DIRECT' else props.wall_thickness) - cur_sprue)

    warns_en = list(compat['warnings_en'])
    warns_tr = list(compat['warnings_tr'])
    status = compat['status']

    if cur_sprue < rec_sprue * 0.7:
        if status == 'PASS':
            status = 'WARNING'
        warns_en.append(
            f"Pour radius ({cur_sprue:.1f} mm) is narrow for {cast_prof.name_en} "
            f"(~{cast_prof.viscosity_cp:.0f} cP); recommended >= {rec_sprue:.1f} mm."
        )
        warns_tr.append(
            f"Döküm yarıçapı ({cur_sprue:.1f} mm) {cast_prof.name_tr} (~{cast_prof.viscosity_cp:.0f} cP) için dar; "
            f"en az {rec_sprue:.1f} mm önerilir."
        )

    if bottleneck_risk:
        if status == 'PASS':
            status = 'WARNING'
        warns_en.append(
            f"Narrow product section ({min_thick:.1f} mm < {visc_thresh:.1f} mm): {cast_prof.name_en} "
            "may trap air or under-fill (geometric estimate, non-CFD)."
        )
        warns_tr.append(
            f"Dar ürün kesiti ({min_thick:.1f} mm < {visc_thresh:.1f} mm): {cast_prof.name_tr} "
            "dolumda zorlanabilir veya hava hapsedebilir (geometrik tahmin, CFD değil)."
        )

    if wall_around < mold_prof.recommended_min_wall_mm * 0.6:
        status = 'FAIL' if wall_around < 0.8 else ('WARNING' if status == 'PASS' else status)
        warns_en.append(f"Mold wall around pour channel is very thin ({wall_around:.1f} mm)")
        warns_tr.append(f"Döküm kanalı çevresindeki kalıp duvarı çok ince ({wall_around:.1f} mm)")

    rep = PouringReport(
        status=status,
        method_tag="GEOMETRIC_FILL_ESTIMATE (Non-CFD)",
        cast_material=cast_prof.id,
        mold_material=mold_prof.id,
        fill_direction=fdir,
        recommended_sprue_r_mm=rec_sprue,
        current_sprue_r_mm=cur_sprue,
        entry_point=entry_pt,
        bottleneck_min_mm=min_thick,
        bottleneck_risk=bottleneck_risk,
        last_to_fill_points=last_pts,
        wall_around_sprue_mm=wall_around,
        warnings_en=warns_en,
        warnings_tr=warns_tr,
    )
    _POURING_REPORTS[source.name] = rep
    return rep


def export_casting_diagnostics_bundle(
    source,
    props,
    out_dir: str,
    *,
    mold_coll=None,
    fill_dir=None,
) -> dict:
    """EasyMold v8.0 Phase 6 — Dedicated Casting & Venting JSON Diagnostics Bundle:
    Writes three structured, honest Non-CFD engineering diagnostic files:
      1. `POUR_ANALYSIS.json`
      2. `VENT_ANALYSIS.json`
      3. `FILLING_RISK_REPORT.json`
    """
    import json
    import os
    from . import vent_engine

    os.makedirs(out_dir, exist_ok=True)
    fdir = fill_dir.normalized() if fill_dir is not None else Vector((0.0, 0.0, 1.0))
    mold_prof = material_profiles.get_active_mold_profile(props)
    cast_prof = material_profiles.get_active_cast_profile(props)

    p_rep = analyze_pouring(source, props, fill_dir=fdir)
    v_rep = vent_engine.analyze_venting(source, props, fill_dir=fdir)

    non_cfd_disclaimer_tr = (
        "GEOMETRIC_FILL_ESTIMATE (Non-CFD): Bu analiz yerçekimi yönü, dar kesit kalınlığı ve "
        "ışın tabanlı ikincil hava cebi geometrisine dayanır; viskoz CFD akış veya kimyasal kürlenme simülasyonu değildir."
    )
    non_cfd_disclaimer_en = (
        "GEOMETRIC_FILL_ESTIMATE (Non-CFD): Geometric gravity/throat/ray air-trap estimate only; "
        "does not perform viscous CFD or chemical cure simulation."
    )

    head_mm = max(float(source.dimensions.z if hasattr(source, "dimensions") else 100.0), 10.0)
    hydro_mpa = round(cast_prof.hydrostatic_pressure_at_temp(head_mm), 6)

    pour_json = {
        "schema": "easymold.v8.pour_analysis",
        "model_name": getattr(source, "name", "UNKNOWN"),
        "methodology": "GEOMETRIC_FILL_ESTIMATE (Non-CFD)",
        "disclaimer_tr": non_cfd_disclaimer_tr,
        "disclaimer_en": non_cfd_disclaimer_en,
        "gravity_vector": [round(-float(fdir.x), 4), round(-float(fdir.y), 4), round(-float(fdir.z), 4)],
        "hydrostatic_head_mm": round(head_mm, 2),
        "hydrostatic_pressure_mpa": hydro_mpa,
        "mold_material_profile": mold_prof.to_dict(),
        "cast_material_profile": cast_prof.to_dict(),
        "report": p_rep.to_dict(),
    }

    vent_json = {
        "schema": "easymold.v8.vent_analysis",
        "model_name": getattr(source, "name", "UNKNOWN"),
        "methodology": "GEOMETRIC_RAY_VENT_VERIFICATION (Non-CFD)",
        "disclaimer_tr": non_cfd_disclaimer_tr,
        "disclaimer_en": non_cfd_disclaimer_en,
        "report": v_rep.to_dict(),
    }

    risks: list = []
    if p_rep.status == "FAIL":
        risks.append({"severity": "HIGH", "code": "THERMAL_INCOMPATIBILITY", "detail_tr": "; ".join(p_rep.warnings_tr)})
    if v_rep.blind_vents > 0:
        risks.append({
            "severity": "HIGH",
            "code": "BLIND_AIR_VENT",
            "detail_tr": f"{v_rep.blind_vents} adet dışarı ulaşmayan kör hava kanalı tespit edildi!",
        })
    if p_rep.bottleneck_risk:
        risks.append({
            "severity": "MEDIUM",
            "code": "NARROW_THROAT_BOTTLENECK",
            "detail_tr": f"En dar kesit ({p_rep.bottleneck_min_mm:.2f} mm), {cast_prof.name_tr} için dar boğaz riski taşıyor.",
        })
    if v_rep.traps_detected > 0:
        risks.append({
            "severity": "MEDIUM" if v_rep.blind_vents == 0 else "HIGH",
            "code": "SECONDARY_AIR_TRAPS",
            "detail_tr": f"{v_rep.traps_detected} ikincil hava cebi tepe noktası tespit edildi; açık hava kanalları yerleştirilmelidir.",
        })
    if cast_prof.provenance != "MEASURED_DATASHEET":
        risks.append({
            "severity": "LOW",
            "code": "ESTIMATED_MATERIAL_DEFAULTS",
            "detail_tr": f"Malzeme verisi '{cast_prof.provenance}' varsayılan aralığındadır; üretici veri sayfasıyla kontrol edin.",
        })

    if any(r["severity"] == "HIGH" for r in risks):
        verdict = "FAIL"
    elif any(r["severity"] in ("MEDIUM", "LOW") for r in risks):
        verdict = "PASS_WITH_WARNINGS"
    else:
        verdict = "PASS"

    fill_risk_json = {
        "schema": "easymold.v8.filling_risk_report",
        "model_name": getattr(source, "name", "UNKNOWN"),
        "verdict_4state": verdict,
        "methodology": "GEOMETRIC_FILL_ESTIMATE (Non-CFD)",
        "disclaimer_tr": non_cfd_disclaimer_tr,
        "disclaimer_en": non_cfd_disclaimer_en,
        "pour_status": p_rep.status,
        "vent_status": v_rep.status,
        "blind_vents": int(v_rep.blind_vents),
        "traps_detected": int(v_rep.traps_detected),
        "bottleneck_min_mm": round(float(p_rep.bottleneck_min_mm), 2),
        "risks": risks,
        "summary_tr": (
            f"Döküm & Havalandırma Risk Raporu [{verdict}] (Non-CFD Geometrik Tahmin): "
            f"Döküm={p_rep.status}, Hava Kanalı={v_rep.status} ({v_rep.traps_detected} cep, {v_rep.blind_vents} kör), "
            f"Min Kesit={p_rep.bottleneck_min_mm:.2f} mm."
        ),
    }

    p_path = os.path.join(out_dir, "POUR_ANALYSIS.json")
    v_path = os.path.join(out_dir, "VENT_ANALYSIS.json")
    r_path = os.path.join(out_dir, "FILLING_RISK_REPORT.json")
    for fp, data in ((p_path, pour_json), (v_path, vent_json), (r_path, fill_risk_json)):
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)

    return {
        "ok": True,
        "verdict_4state": verdict,
        "pour_path": p_path,
        "vent_path": v_path,
        "risk_path": r_path,
        "pour": pour_json,
        "vent": vent_json,
        "filling_risk": fill_risk_json,
        "summary_tr": fill_risk_json["summary_tr"],
    }
