# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Simplified Analytical Clamping, Deflection, and Sealing Integrity Engine (Stage 4).

IMPORTANT ENGINEERING BOUNDARY:
- Separates GEOMETRIC_VERIFICATION from SIMPLIFIED_ANALYTICAL calculations.
- Never presents simplified beam/pressure formulas as full Finite Element Analysis (FEA).
- Builds a structured FEA export payload (`build_fea_payload`) ready for external solvers
  such as CalculiX when real structural FEA is required.
"""
import math
from dataclasses import dataclass, field

# Transparent default material properties (editable / clearly shown to user; not certified FEA data).
MATERIAL_DEFAULTS = {
    'PLA':      {'E_mpa': 3200.0, 'poisson': 0.36, 'yield_mpa': 45.0,  'friction': 0.25, 'max_span_mm': 55.0},
    'PETG':     {'E_mpa': 2100.0, 'poisson': 0.38, 'yield_mpa': 38.0,  'friction': 0.28, 'max_span_mm': 50.0},
    'ABS':      {'E_mpa': 2200.0, 'poisson': 0.35, 'yield_mpa': 40.0,  'friction': 0.26, 'max_span_mm': 52.0},
    'RESIN':    {'E_mpa': 2600.0, 'poisson': 0.35, 'yield_mpa': 42.0,  'friction': 0.30, 'max_span_mm': 50.0},
    'ALUMINUM': {'E_mpa': 69000.0, 'poisson': 0.33, 'yield_mpa': 240.0, 'friction': 0.35, 'max_span_mm': 140.0},
    'SILICONE': {'E_mpa': 2.0,    'poisson': 0.48, 'yield_mpa': 4.0,   'friction': 0.65, 'max_span_mm': 35.0},
}


@dataclass
class ClampingReport:
    status: str                          # PASS, WARNING, FAIL
    method_tag: str                      # "SIMPLIFIED_ANALYTICAL (Non-FEA)"
    material: str
    pressure_bar: float
    projected_area_mm2: float
    separating_force_n: float
    total_clamping_force_n: float
    safety_factor: float
    max_bolt_span_mm: float
    recommended_max_span_mm: float
    midspan_bending_risk: bool
    bearing_stress_mpa: float
    sealing_status: str                  # PASS, WARNING, FAIL
    warnings_en: list = field(default_factory=list)
    warnings_tr: list = field(default_factory=list)

    def to_dict(self):
        return {
            'status': self.status,
            'method_tag': self.method_tag,
            'material': self.material,
            'pressure_bar': round(self.pressure_bar, 3),
            'projected_area_mm2': round(self.projected_area_mm2, 1),
            'separating_force_n': round(self.separating_force_n, 1),
            'total_clamping_force_n': round(self.total_clamping_force_n, 1),
            'safety_factor': round(self.safety_factor, 2),
            'max_bolt_span_mm': round(self.max_bolt_span_mm, 1),
            'recommended_max_span_mm': round(self.recommended_max_span_mm, 1),
            'midspan_bending_risk': self.midspan_bending_risk,
            'bearing_stress_mpa': round(self.bearing_stress_mpa, 2),
            'sealing_status': self.sealing_status,
            'warnings_en': list(self.warnings_en),
            'warnings_tr': list(self.warnings_tr),
        }


def analyze_clamping(bolts: list, lo, hi, cavity_bmin, cavity_bmax, props) -> ClampingReport:
    """Evaluate clamping force balance, mid-span bending/gap risk, bearing stress, and sealing continuity."""
    mat_id = getattr(props, "mold_material", 'PLA')
    mat = MATERIAL_DEFAULTS.get(mat_id, MATERIAL_DEFAULTS['PLA'])
    pressure_bar = float(getattr(props, "casting_pressure_bar", 0.2))
    preload_n = float(getattr(props, "bolt_preload_n", 150.0))

    # 1 bar = 0.1 MPa = 0.1 N/mm^2
    pressure_mpa = pressure_bar * 0.1
    cav_sz = cavity_bmax - cavity_bmin
    # Worst-case projected cavity area across X, Y, Z split planes
    proj_area = max(cav_sz.x * cav_sz.y, cav_sz.x * cav_sz.z, cav_sz.y * cav_sz.z, 1.0)
    f_sep = pressure_mpa * proj_area

    # Effective bolts that actually clamp >= 2 pieces
    active_bolts = [b for b in bolts if len(b.clamped_pieces) >= 2 and b.status != 'FAIL']
    f_clamp = len(active_bolts) * preload_n
    sf = (f_clamp / f_sep) if f_sep > 1e-6 else 99.0

    # Bearing stress under bolt head/washer: A_bear = pi/4 * (d_washer^2 - d_hole^2)
    d_hole = props.bolt_diameter + 2.0 * getattr(props, "bolt_clearance", 0.2)
    d_wash = max(getattr(props, "bolt_washer_diameter", props.bolt_diameter * 2.0), d_hole + 1.0)
    a_bear = max(math.pi * 0.25 * (d_wash ** 2 - d_hole ** 2), 1.0)
    bearing_mpa = preload_n / a_bear

    # Mid-span unsupported distance along the longest mold edge
    mold_sz = hi - lo
    max_edge = max(mold_sz.x, mold_sz.y, mold_sz.z)
    # Compute largest gap between neighboring bolts projected along the longest axis
    long_idx = 0 if mold_sz.x >= mold_sz.y and mold_sz.x >= mold_sz.z else (1 if mold_sz.y >= mold_sz.z else 2)
    bolt_coords = sorted(b.origin[long_idx] for b in active_bolts)
    if len(bolt_coords) >= 2:
        gaps = [bolt_coords[k + 1] - bolt_coords[k] for k in range(len(bolt_coords) - 1)]
        end_gaps = [bolt_coords[0] - lo[long_idx], hi[long_idx] - bolt_coords[-1]]
        max_span = max(gaps + [g * 2.0 for g in end_gaps])
    else:
        max_span = max_edge

    # Scale safe span gently with wall margin thickness (thicker wall bends less)
    wall_factor = min(max(props.margin / 10.0, 0.6), 1.8)
    rec_max_span = mat['max_span_mm'] * wall_factor
    midspan_risk = max_span > rec_max_span

    warns_en, warns_tr = [], []
    status = 'PASS'

    if len(active_bolts) == 0:
        status = 'FAIL'
        warns_en.append("No effective clamping bolts bridge the mold pieces!")
        warns_tr.append("Kalıp parçalarını birbirine bağlayan etkin sabitleme cıvatası yok!")
    elif sf < 1.2:
        status = 'FAIL'
        warns_en.append(f"Clamping force ({f_clamp:.0f} N) is insufficient for separating load ({f_sep:.0f} N, SF={sf:.2f})")
        warns_tr.append(f"Sıkıştırma kuvveti ({f_clamp:.0f} N) ayırma yüküne ({f_sep:.0f} N) yetersiz (GK={sf:.2f})")
    elif sf < 2.0:
        status = 'WARNING'
        warns_en.append(f"Low clamping safety factor (SF={sf:.2f} < 2.0): add bolts or increase preload")
        warns_tr.append(f"Düşük sıkıştırma güvenlik katsayısı (GK={sf:.2f} < 2.0): cıvata ekleyin")

    if midspan_risk:
        if max_span > rec_max_span * 1.45:
            status = 'FAIL' if status != 'FAIL' else status
            warns_en.append(f"Severe mid-span gap/bending risk: {max_span:.0f} mm bolt span exceeds {rec_max_span:.0f} mm limit")
            warns_tr.append(f"Ciddi orta açıklık/eğilme riski: {max_span:.0f} mm cıvata aralığı {rec_max_span:.0f} mm sınırını aşıyor")
        else:
            if status == 'PASS':
                status = 'WARNING'
            warns_en.append(f"Mid-span bending risk: {max_span:.0f} mm bolt span > {rec_max_span:.0f} mm (add center bolts)")
            warns_tr.append(f"Orta esneme/sızma riski: {max_span:.0f} mm aralık > {rec_max_span:.0f} mm (ortaya cıvata ekleyin)")

    if bearing_mpa > mat['yield_mpa'] * 0.65:
        if status == 'PASS':
            status = 'WARNING'
        warns_en.append(f"High bearing stress under washer ({bearing_mpa:.1f} MPa vs {mat['yield_mpa']:.0f} MPa yield): use larger washers")
        warns_tr.append(f"Pul altında yüksek ezilme gerilmesi ({bearing_mpa:.1f} MPa): daha geniş pul kullanın")

    # Sealing & joint continuity check
    seal_mode = getattr(props, "sealing_type", 'NONE')
    sealing_status = 'PASS'
    if midspan_risk:
        sealing_status = 'WARNING' if seal_mode != 'NONE' else 'FAIL'
        if seal_mode == 'NONE':
            warns_en.append("No sealing layer + wide bolt span: high leak risk at parting seam")
            warns_tr.append("Sızdırmazlık katmanı yok + geniş cıvata aralığı: birleşim hattında kaçak riski yüksek")
    elif seal_mode == 'NONE' and pressure_bar > 0.5:
        sealing_status = 'WARNING'
        warns_en.append("Pressurized casting without sealing layer: enable Gasket Groove or Tongue & Groove")
        warns_tr.append("Basınçlı dökümde sızdırmazlık katmanı kapalı: Conta Oluğu veya Geçmeli Dudak açın")

    return ClampingReport(
        status=status,
        method_tag="SIMPLIFIED_ANALYTICAL (Non-FEA)",
        material=mat_id,
        pressure_bar=pressure_bar,
        projected_area_mm2=proj_area,
        separating_force_n=f_sep,
        total_clamping_force_n=f_clamp,
        safety_factor=sf,
        max_bolt_span_mm=max_span,
        recommended_max_span_mm=rec_max_span,
        midspan_bending_risk=midspan_risk,
        bearing_stress_mpa=bearing_mpa,
        sealing_status=sealing_status,
        warnings_en=warns_en,
        warnings_tr=warns_tr,
    )


def build_fea_payload(source_name, piece_names, bolts, clamping: ClampingReport):
    """Export-ready structural metadata for external FEA solvers (e.g. CalculiX)."""
    mat = MATERIAL_DEFAULTS.get(clamping.material, MATERIAL_DEFAULTS['PLA'])
    return {
        'solver_target': 'CalculiX_ccx',
        'source_name': source_name,
        'units': 'mm_N_MPa',
        'material': {
            'name': clamping.material,
            'elastic_modulus_mpa': mat['E_mpa'],
            'poisson_ratio': mat['poisson'],
            'yield_strength_mpa': mat['yield_mpa'],
            'friction_coeff': mat['friction'],
        },
        'loads': {
            'internal_cavity_pressure_mpa': round(clamping.pressure_bar * 0.1, 4),
            'bolt_preloads': [
                {
                    'bolt_id': b.bolt_id,
                    'axis': b.axis,
                    'start': [round(c, 3) for c in b.start],
                    'end': [round(c, 3) for c in b.end],
                    'clamped_pieces': list(b.clamped_pieces),
                }
                for b in bolts
            ],
        },
        'bodies': list(piece_names),
    }


# ---------------------------------------------------------------------------
# Stage 7B.2 — Gaussian Bolt Clamping Pressure Distribution (Additive)
# ---------------------------------------------------------------------------

@dataclass
class ClampDistributionReport:
    pressure_min_mpa: float
    pressure_mean_mpa: float
    pressure_max_mpa: float
    low_pressure_area_ratio: float
    pressure_valleys: list = field(default_factory=list)  # List[Tuple[float, float, float]] world coords
    status: str = "PASS"                                  # PASS / WARNING / FAIL / SKIP
    threshold_mpa: float = 0.02
    sample_count: int = 0
    reasons: list = field(default_factory=list)
    label: str = "CLAMP_PRESSURE_ESTIMATE"

    def to_dict(self):
        return {
            'pressure_min_mpa': round(float(self.pressure_min_mpa), 4),
            'pressure_mean_mpa': round(float(self.pressure_mean_mpa), 4),
            'pressure_max_mpa': round(float(self.pressure_max_mpa), 4),
            'low_pressure_area_ratio': round(float(self.low_pressure_area_ratio), 4),
            'pressure_valleys': [
                [round(float(c), 2) for c in pt] for pt in self.pressure_valleys
            ],
            'status': self.status,
            'threshold_mpa': round(float(self.threshold_mpa), 4),
            'sample_count': int(self.sample_count),
            'reasons': list(self.reasons),
            'label': self.label,
        }


def _cfg_float(settings, key: str, default: float) -> float:
    if settings is None:
        return default
    val = settings.get(key, default) if isinstance(settings, dict) else getattr(settings, key, default)
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def _extract_bolt_points(bolts: list, diameter_override_mm: float = 0.0):
    """Normalize BoltSpec objects or dicts into [(origin_np, diameter_mm), ...]."""
    import numpy as np
    out = []
    for b in (bolts or []):
        if b is None:
            continue
        if isinstance(b, dict):
            org = b.get("origin")
            if org is None and b.get("start") is not None and b.get("end") is not None:
                org = [(a + c) * 0.5 for a, c in zip(b["start"], b["end"])]
            d = float(b.get("diameter", 4.0))
        else:
            org = getattr(b, "origin", None)
            if org is None:
                s = getattr(b, "start", None)
                e = getattr(b, "end", None)
                if s is not None and e is not None:
                    org = (s + e) * 0.5
            d = float(getattr(b, "diameter", 4.0))
        if org is None:
            continue
        eff_d = diameter_override_mm if diameter_override_mm > 0.0 else max(d, 1.0)
        out.append((np.array([float(org[0]), float(org[1]), float(org[2])], dtype=np.float64), eff_d))
    return out


def compute_clamp_distribution(parts: list, bolts: list, settings=None) -> ClampDistributionReport:
    """Estimate bolt clamping pressure distribution over mating surfaces via Gaussian superposition.

    NOTE: This is a simplified analytical Gaussian superposition model (CLAMP_PRESSURE_ESTIMATE),
    NOT Hertzian contact mechanics or Finite Element Analysis (FEA).
    """
    from collections import deque
    import numpy as np
    from . import sealing_engine

    valid_parts = sorted(
        [p for p in (parts or []) if p is not None and getattr(p, "type", None) == "MESH"],
        key=lambda o: o.name,
    )
    if len(valid_parts) < 2:
        return ClampDistributionReport(
            pressure_min_mpa=0.0,
            pressure_mean_mpa=0.0,
            pressure_max_mpa=0.0,
            low_pressure_area_ratio=0.0,
            pressure_valleys=[],
            status="SKIP",
            reasons=["Yetersiz kalıp parçası"],
        )

    d_override = _cfg_float(settings, "bolt_diameter_override_mm", 0.0)
    bolt_pts = _extract_bolt_points(bolts, diameter_override_mm=d_override)
    if not bolt_pts:
        return ClampDistributionReport(
            pressure_min_mpa=0.0,
            pressure_mean_mpa=0.0,
            pressure_max_mpa=0.0,
            low_pressure_area_ratio=1.0,
            pressure_valleys=[],
            status="WARNING",
            reasons=["Cıvata listesi boş — birleşim yüzeyinde sıkıştırma basıncı yok"],
        )

    grid_step = max(_cfg_float(settings, "clamp_grid_step_mm", 2.0), 0.5)
    influence_mult = max(_cfg_float(settings, "bolt_influence_mult", 2.0), 0.5)
    influence_override = _cfg_float(settings, "bolt_influence_radius_override_mm", 0.0)
    preload_ref_n = max(_cfg_float(settings, "bolt_preload_n", 150.0), 1.0)
    threshold_mpa = max(_cfg_float(settings, "clamp_pressure_threshold_mpa", 0.02), 1e-5)
    warn_ratio = _cfg_float(settings, "clamp_low_pressure_warn_ratio", 0.15)
    fail_ratio = _cfg_float(settings, "clamp_low_pressure_fail_ratio", 0.30)

    try:
        mating_pairs = sealing_engine.detect_mating_surfaces(valid_parts, settings=settings)
    except Exception as exc:
        return ClampDistributionReport(
            pressure_min_mpa=0.0,
            pressure_mean_mpa=0.0,
            pressure_max_mpa=0.0,
            low_pressure_area_ratio=1.0,
            pressure_valleys=[],
            status="FAIL",
            reasons=[str(exc)],
        )

    if not mating_pairs:
        return ClampDistributionReport(
            pressure_min_mpa=0.0,
            pressure_mean_mpa=0.0,
            pressure_max_mpa=0.0,
            low_pressure_area_ratio=1.0,
            pressure_valleys=[],
            status="FAIL",
            reasons=["Birleşim yüzeyi bulunamadı — sıkıştırma dağılımı hesaplanamadı"],
        )

    all_pressures = []
    valleys = []

    try:
        with sealing_engine.assembled_parts_context(valid_parts):
            for pa, _pb, faces_a, _faces_b in mating_pairs:
                wc_a, wn_a, _area_a, wv_a = sealing_engine._extract_world_faces(pa)
                if not faces_a:
                    continue
                avg_n = wn_a[faces_a].mean(axis=0)
                n_len = float(np.linalg.norm(avg_n))
                if n_len < 1e-9:
                    continue
                avg_n = avg_n / n_len

                vert_ids = sorted({vi for fi in faces_a for vi in pa.data.polygons[fi].vertices})
                pts = wv_a[vert_ids]
                uv_min, uv_max, u_ax, v_ax = sealing_engine._project_2d_bbox(pts, avg_n)
                plane_d = float(np.mean(pts @ avg_n))

                span_u = max(float(uv_max[0] - uv_min[0]), grid_step)
                span_v = max(float(uv_max[1] - uv_min[1]), grid_step)
                nu = min(max(int(round(span_u / grid_step)), 2), 60)
                nv = min(max(int(round(span_v / grid_step)), 2), 60)

                us = np.linspace(uv_min[0] + span_u / (2.0 * nu), uv_max[0] - span_u / (2.0 * nu), nu)
                vs = np.linspace(uv_min[1] + span_v / (2.0 * nv), uv_max[1] - span_v / (2.0 * nv), nv)

                grid_p = np.zeros((nu, nv), dtype=np.float64)
                grid_world = np.zeros((nu, nv, 3), dtype=np.float64)

                # Reference peak stress at d_ref=4.0 mm; larger bolts scale preload ~ (d/4)^2
                s_ref = 4.0 * influence_mult
                sigma_max_base = preload_ref_n / (2.0 * math.pi * s_ref * s_ref)

                for iu in range(nu):
                    for iv in range(nv):
                        wpt = u_ax * us[iu] + v_ax * vs[iv] + avg_n * plane_d
                        grid_world[iu, iv] = wpt
                        sigma_tot = 0.0
                        for b_org, b_d in bolt_pts:
                            # Project bolt position onto the mating plane
                            b_proj = b_org - avg_n * (float(np.dot(b_org, avg_n)) - plane_d)
                            diff = wpt - b_proj
                            r2 = float(np.dot(diff, diff))
                            s = influence_override if influence_override > 0.0 else (b_d * influence_mult)
                            s = max(s, 1.0)
                            sigma_tot += sigma_max_base * math.exp(-r2 / (2.0 * s * s))
                        grid_p[iu, iv] = sigma_tot

                all_pressures.append(grid_p.ravel())

                # Find connected low-pressure valley regions
                low_mask = grid_p < threshold_mpa
                visited = np.zeros((nu, nv), dtype=bool)
                for iu in range(nu):
                    for iv in range(nv):
                        if not low_mask[iu, iv] or visited[iu, iv]:
                            continue
                        q = deque([(iu, iv)])
                        visited[iu, iv] = True
                        cluster_pts = []
                        while q:
                            cu, cv = q.popleft()
                            cluster_pts.append(grid_world[cu, cv])
                            for du, dv in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                                nu_i, nv_i = cu + du, cv + dv
                                if 0 <= nu_i < nu and 0 <= nv_i < nv and low_mask[nu_i, nv_i] and not visited[nu_i, nv_i]:
                                    visited[nu_i, nv_i] = True
                                    q.append((nu_i, nv_i))
                        if cluster_pts:
                            centroid = np.mean(cluster_pts, axis=0)
                            valleys.append((float(centroid[0]), float(centroid[1]), float(centroid[2])))
    except Exception as exc:
        return ClampDistributionReport(
            pressure_min_mpa=0.0,
            pressure_mean_mpa=0.0,
            pressure_max_mpa=0.0,
            low_pressure_area_ratio=1.0,
            pressure_valleys=[],
            status="FAIL",
            reasons=[str(exc)],
        )

    if not all_pressures:
        return ClampDistributionReport(
            pressure_min_mpa=0.0,
            pressure_mean_mpa=0.0,
            pressure_max_mpa=0.0,
            low_pressure_area_ratio=1.0,
            pressure_valleys=[],
            status="FAIL",
            reasons=["NUMERIC_ERROR: Sıkıştırma ızgarası boş"],
        )

    flat = np.concatenate(all_pressures)
    p_min = float(flat.min())
    p_mean = float(flat.mean())
    p_max = float(flat.max())
    low_ratio = float((flat < threshold_mpa).mean())

    if not all(math.isfinite(v) for v in (p_min, p_mean, p_max, low_ratio)):
        return ClampDistributionReport(
            pressure_min_mpa=0.0,
            pressure_mean_mpa=0.0,
            pressure_max_mpa=0.0,
            low_pressure_area_ratio=1.0,
            pressure_valleys=[],
            status="FAIL",
            reasons=["NUMERIC_ERROR: Basınç dağılımında sonlu olmayan değer"],
        )

    reasons = []
    if low_ratio > fail_ratio:
        st = "FAIL"
        reasons.append(
            f"Düşük sıkıştırma alanı oranı %{low_ratio * 100.0:.1f} > %{fail_ratio * 100.0:.0f} "
            f"({len(valleys)} basınç vadisi)"
        )
    elif low_ratio > warn_ratio:
        st = "WARNING"
        reasons.append(
            f"Düşük sıkıştırma alanı oranı %{low_ratio * 100.0:.1f} > %{warn_ratio * 100.0:.0f} "
            f"({len(valleys)} basınç vadisi)"
        )
    else:
        st = "PASS"

    return ClampDistributionReport(
        pressure_min_mpa=p_min,
        pressure_mean_mpa=p_mean,
        pressure_max_mpa=p_max,
        low_pressure_area_ratio=low_ratio,
        pressure_valleys=sorted(valleys),
        status=st,
        threshold_mpa=threshold_mpa,
        sample_count=int(flat.size),
        reasons=reasons,
    )
