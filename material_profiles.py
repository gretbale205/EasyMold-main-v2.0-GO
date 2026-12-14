# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Dual Material Profile System for 3D-Printed Molds & Casting Materials (Stage 6).

Strictly separates:
- A: Mold Material (3D-printed): PLA, PETG, ABS, ASA, UV_RESIN, TOUGH_RESIN, CUSTOM
- B: Cast Material (poured into mold): EPOXY, PLASTER, WAX, CUSTOM

All default numbers are explicitly tagged as `ESTIMATED_DEFAULT` (approximate typical
manufacturer ranges) and are fully editable by the user. Never presented as certified lab data.
"""
from dataclasses import dataclass, field


@dataclass
class MoldMaterialProfile:
    id: str
    name_en: str
    name_tr: str
    heat_resistance_c: float          # HDT / softening temperature (°C)
    rigidity: str                     # HIGH, MEDIUM, LOW
    flexibility: str                  # LOW, MEDIUM, HIGH
    surface_durability: str           # HIGH, MEDIUM, LOW
    recommended_min_wall_mm: float    # mm
    layer_height_mm: float            # mm
    print_orientation_en: str
    print_orientation_tr: str
    post_process_en: str
    post_process_tr: str
    data_source: str = "ESTIMATED_DEFAULT"
    # Stage 7B.1 additive mechanical/thermal fields (all ESTIMATED_DEFAULT unless overridden)
    young_modulus: float = 2500.0     # MPa (ESTIMATED_DEFAULT)
    poisson_ratio: float = 0.35       # dimensionless (ESTIMATED_DEFAULT)
    cte: float = 70e-6                # 1/°C coefficient of thermal expansion (ESTIMATED_DEFAULT)
    max_service_temp: float = 0.0     # °C (defaults to heat_resistance_c when 0)
    mechanical_data_source: str = "ESTIMATED_DEFAULT"
    # v8.0 Phase 6 datasheet provenance fields (additive, 100% backward-compatible)
    datasheet_url: str = ""
    datasheet_revision: str = ""
    provenance: str = "ESTIMATED_DEFAULT"  # ESTIMATED_DEFAULT | USER_OVERRIDE | MEASURED_DATASHEET

    def __post_init__(self):
        if self.max_service_temp <= 0.0:
            self.max_service_temp = float(self.heat_resistance_c)
        if not self.provenance or self.provenance == "ESTIMATED_DEFAULT":
            self.provenance = self.data_source

    def get(self, key: str, default=None):
        """Backward-compatible dict-style field access."""
        return getattr(self, key, default)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name_en": self.name_en,
            "name_tr": self.name_tr,
            "heat_resistance_c": self.heat_resistance_c,
            "rigidity": self.rigidity,
            "flexibility": self.flexibility,
            "surface_durability": self.surface_durability,
            "recommended_min_wall_mm": self.recommended_min_wall_mm,
            "layer_height_mm": self.layer_height_mm,
            "young_modulus": self.young_modulus,
            "poisson_ratio": self.poisson_ratio,
            "cte": self.cte,
            "max_service_temp": self.max_service_temp,
            "data_source": self.data_source,
            "mechanical_data_source": self.mechanical_data_source,
            "datasheet_url": self.datasheet_url,
            "datasheet_revision": self.datasheet_revision,
            "provenance": self.provenance,
        }


@dataclass
class CastMaterialProfile:
    id: str
    name_en: str
    name_tr: str
    viscosity_cp: float               # approximate viscosity in cP (centipoise)
    pour_temp_c: float                # pouring temperature (°C)
    exotherm_peak_c: float            # estimated exothermic peak in thick sections (°C)
    pot_life_min: float               # working time (minutes)
    cure_time_min: float              # demold / cure time (minutes)
    shrinkage_pct: float              # linear shrinkage (%)
    density_g_ml: float               # g/ml
    bubble_tendency: str              # HIGH, MEDIUM, LOW
    recommended_fill_dir: str         # BOTTOM_UP, TOP_DOWN
    recommended_sprue_r_mm: float     # mm
    recommended_vent_r_mm: float      # mm
    vent_requirement: str             # HIGH, MEDIUM, LOW
    data_source: str = "ESTIMATED_DEFAULT"
    # v8.0 Phase 6 datasheet provenance fields
    datasheet_url: str = ""
    datasheet_revision: str = ""
    provenance: str = "ESTIMATED_DEFAULT"
    min_throat_mm: float = 2.0        # geometric narrow-section fill threshold (mm, Non-CFD)

    def __post_init__(self):
        if not self.provenance or self.provenance == "ESTIMATED_DEFAULT":
            self.provenance = self.data_source

    def hydrostatic_pressure_at_temp(self, head_height_mm: float = 100.0, temp_c: float = None) -> float:
        """Estimated hydrostatic casting pressure (MPa) at given head height (mm) and temperature (°C).

        Uses P = rho * g * h with mild thermal density adjustment (ESTIMATED_DEFAULT, Non-CFD).
        1 g/ml * 9.81 m/s^2 * 100 mm = 981 Pa = 0.000981 MPa.
        """
        h_mm = max(float(head_height_mm), 0.0)
        t_c = float(self.pour_temp_c if temp_c is None else temp_c)
        # Mild thermal expansion factor (~0.05% density decrease per °C above 20°C, clamped)
        rho_factor = max(0.80, min(1.05, 1.0 - 0.0005 * (t_c - 20.0)))
        rho_g_ml = max(float(self.density_g_ml), 0.1) * rho_factor
        return rho_g_ml * 9.81e-6 * h_mm

    def get(self, key: str, default=None):
        """Backward-compatible dict-style field access."""
        return getattr(self, key, default)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name_en": self.name_en,
            "name_tr": self.name_tr,
            "viscosity_cp": self.viscosity_cp,
            "pour_temp_c": self.pour_temp_c,
            "exotherm_peak_c": self.exotherm_peak_c,
            "pot_life_min": self.pot_life_min,
            "cure_time_min": self.cure_time_min,
            "shrinkage_pct": self.shrinkage_pct,
            "density_g_ml": self.density_g_ml,
            "bubble_tendency": self.bubble_tendency,
            "recommended_fill_dir": self.recommended_fill_dir,
            "recommended_sprue_r_mm": self.recommended_sprue_r_mm,
            "recommended_vent_r_mm": self.recommended_vent_r_mm,
            "vent_requirement": self.vent_requirement,
            "hydrostatic_pressure_at_100mm_mpa": round(self.hydrostatic_pressure_at_temp(100.0), 6),
            "data_source": self.data_source,
            "datasheet_url": self.datasheet_url,
            "datasheet_revision": self.datasheet_revision,
            "provenance": self.provenance,
            "min_throat_mm": self.min_throat_mm,
        }


@dataclass
class SiliconeElastomerProfile:
    """v8.0 Phase 6: Dedicated flexible silicone profile (separate from rigid mold profiles!).
    Flexible elastomer demolding ALWAYS requires `NEEDS_REVIEW` unless measured datasheet values
    confirm safe elongation & tear strength for the exact undercut depth!
    """
    id: str
    name_en: str
    name_tr: str
    cure_chemistry: str               # PLATINUM | TIN
    shore_hardness: str               # e.g. "20A", "30A"
    elongation_pct: float             # elongation at break (%)
    tear_strength_kn_m: float         # die-B tear strength (kN/m)
    cure_inhibition_warning_tr: str
    datasheet_url: str = ""
    datasheet_revision: str = ""
    provenance: str = "ESTIMATED_DEFAULT"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name_en": self.name_en,
            "name_tr": self.name_tr,
            "cure_chemistry": self.cure_chemistry,
            "shore_hardness": self.shore_hardness,
            "elongation_pct": self.elongation_pct,
            "tear_strength_kn_m": self.tear_strength_kn_m,
            "cure_inhibition_warning_tr": self.cure_inhibition_warning_tr,
            "datasheet_url": self.datasheet_url,
            "datasheet_revision": self.datasheet_revision,
            "provenance": self.provenance,
        }


SILICONE_MATERIALS = {
    "SILICONE_TIN_20A": SiliconeElastomerProfile(
        "SILICONE_TIN_20A", "Tin-Cure Silicone (Shore 20A)", "Kalay Katalizörlü Silikon (Shore 20A)",
        cure_chemistry="TIN", shore_hardness="20A", elongation_pct=350.0, tear_strength_kn_m=18.0,
        cure_inhibition_warning_tr="SLA reçine yüzeylerde kürlenme inhibisyonu riski düşüktür; ancak doğrusal büzülme (%0.3-0.5) gösterebilir.",
    ),
    "SILICONE_PLATINUM_20A": SiliconeElastomerProfile(
        "SILICONE_PLATINUM_20A", "Platinum-Cure Silicone (Shore 20A)", "Platin Katalizörlü Silikon (Shore 20A)",
        cure_chemistry="PLATINUM", shore_hardness="20A", elongation_pct=500.0, tear_strength_kn_m=22.0,
        cure_inhibition_warning_tr="UV SLA reçine ve kükürtlü killerle temas ettiğinde kürlenme inhibisyonu (yapışkan yüzey) oluşabilir! Bariyer vernik gerekir.",
    ),
    "SILICONE_PLATINUM_30A": SiliconeElastomerProfile(
        "SILICONE_PLATINUM_30A", "Platinum-Cure Silicone (Shore 30A)", "Platin Katalizörlü Silikon (Shore 30A)",
        cure_chemistry="PLATINUM", shore_hardness="30A", elongation_pct=380.0, tear_strength_kn_m=24.0,
        cure_inhibition_warning_tr="Daha serttir (30A); derin undercut ceplerinde esneme gerilimi 20A'ya göre daha yüksektir.",
    ),
}


def evaluate_silicone_demold_honesty(
    silicone_id: str = "SILICONE_PLATINUM_20A",
    undercut_depth_mm: float = 4.0,
    wall_thickness_mm: float = 8.0,
) -> dict:
    """Honest flexible elastomer demolding check: never pretends a soft silicone stretch is a
    rigid geometric proof — always returns `NEEDS_REVIEW` when datasheet provenance is estimated
    or local stretch exceeds 20% of nominal elongation-at-break!
    """
    prof = SILICONE_MATERIALS.get(silicone_id, SILICONE_MATERIALS["SILICONE_PLATINUM_20A"])
    w = max(float(wall_thickness_mm), 2.0)
    est_strain_pct = (max(float(undercut_depth_mm), 0.0) / w) * 100.0
    safe_limit_pct = prof.elongation_pct * 0.20
    excessive = est_strain_pct > safe_limit_pct
    if excessive:
        verdict = "FAIL"
        note_tr = (
            f"Tahmini silikon gerinimi (%{est_strain_pct:.0f}), {prof.name_tr} güvenli yırtılma sınırını "
            f"(%{safe_limit_pct:.0f}) aşıyor — lokal yarık kesim (cut-line) veya ek sert parça gerekir."
        )
    elif prof.provenance != "MEASURED_DATASHEET":
        verdict = "NEEDS_REVIEW"
        note_tr = (
            f"{prof.name_tr} (tahmini gerinim %{est_strain_pct:.0f} <= %{safe_limit_pct:.0f}): "
            f"veri kaynağı '{prof.provenance}' olduğundan gerçek silikon veri sayfası (datasheet) ile doğrulanmalıdır."
        )
    else:
        verdict = "PASS_WITH_WARNINGS"
        note_tr = f"{prof.name_tr} ölçümlü veri sayfasına göre güvenli aralıkta (%{est_strain_pct:.0f})."
    return {
        "silicone_id": prof.id,
        "profile": prof.to_dict(),
        "est_strain_pct": round(est_strain_pct, 1),
        "safe_strain_limit_pct": round(safe_limit_pct, 1),
        "verdict_4state": verdict,
        "summary_tr": note_tr,
    }


MOLD_MATERIALS = {
    'PLA': MoldMaterialProfile(
        'PLA', "PLA (3D Print)", "PLA (3D Baskı)",
        heat_resistance_c=55.0, rigidity='HIGH', flexibility='LOW', surface_durability='MEDIUM',
        recommended_min_wall_mm=2.4, layer_height_mm=0.20,
        print_orientation_en="Cavity face up, flat back on bed",
        print_orientation_tr="Boşluk yukarı, düz sırt tablada",
        post_process_en="Light sanding + mold release spray (do not use with hot wax >55°C)",
        post_process_tr="Hafif zımpara + kalıp ayırıcı (55°C üstü sıcak mumda kullanmayın)",
        young_modulus=3500.0, poisson_ratio=0.36, cte=68e-6, max_service_temp=55.0,
    ),
    'PETG': MoldMaterialProfile(
        'PETG', "PETG (3D Print)", "PETG (3D Baskı)",
        heat_resistance_c=72.0, rigidity='MEDIUM', flexibility='MEDIUM', surface_durability='HIGH',
        recommended_min_wall_mm=2.4, layer_height_mm=0.20,
        print_orientation_en="Cavity face up, flat back on bed",
        print_orientation_tr="Boşluk yukarı, düz sırt tablada",
        post_process_en="Release agent recommended for epoxy; good chemical resistance",
        post_process_tr="Epoksi için kalıp ayırıcı önerilir; kimyasal dayanımı yüksektir",
        young_modulus=2000.0, poisson_ratio=0.38, cte=60e-6, max_service_temp=72.0,
    ),
    'ABS': MoldMaterialProfile(
        'ABS', "ABS (3D Print)", "ABS (3D Baskı)",
        heat_resistance_c=95.0, rigidity='HIGH', flexibility='LOW', surface_durability='HIGH',
        recommended_min_wall_mm=2.2, layer_height_mm=0.16,
        print_orientation_en="Enclosed print bed, cavity up",
        print_orientation_tr="Kapalı kabin, boşluk yukarı",
        post_process_en="Optional acetone vapor smoothing for glossy casts; safe for wax & warm epoxy",
        post_process_tr="Parlak yüzey için aseton buharı uygulanabilir; sıcak mum ve epoksiye uygundur",
        young_modulus=2300.0, poisson_ratio=0.35, cte=85e-6, max_service_temp=95.0,
    ),
    'ASA': MoldMaterialProfile(
        'ASA', "ASA (3D Print)", "ASA (3D Baskı)",
        heat_resistance_c=98.0, rigidity='HIGH', flexibility='LOW', surface_durability='HIGH',
        recommended_min_wall_mm=2.2, layer_height_mm=0.16,
        print_orientation_en="Enclosed print bed, cavity up",
        print_orientation_tr="Kapalı kabin, boşluk yukarı",
        post_process_en="UV/heat resistant; ideal for repeated wax or exothermic epoxy pours",
        post_process_tr="Isı ve UV dayanımlı; tekrarlı mum ve epoksi dökümlerine uygundur",
        young_modulus=2200.0, poisson_ratio=0.35, cte=80e-6, max_service_temp=98.0,
    ),
    'UV_RESIN': MoldMaterialProfile(
        'UV_RESIN', "Standard UV Resin (SLA)", "Standart UV Reçine (SLA)",
        heat_resistance_c=60.0, rigidity='HIGH', flexibility='LOW', surface_durability='MEDIUM',
        recommended_min_wall_mm=2.5, layer_height_mm=0.05,
        print_orientation_en="30°-45° tilted with external supports only",
        print_orientation_tr="Yalnızca dış yüzeyde destekle 30°-45° eğik baskı",
        post_process_en="Full UV post-cure + clear coat (beware platinum silicone cure inhibition)",
        post_process_tr="Tam UV kürleme + vernik (platin silikon kürlenmesini engelleyebilir)",
        young_modulus=2800.0, poisson_ratio=0.35, cte=95e-6, max_service_temp=60.0,
    ),
    'TOUGH_RESIN': MoldMaterialProfile(
        'TOUGH_RESIN', "Tough / Engineering Resin (SLA)", "Tough / Mühendislik Reçine (SLA)",
        heat_resistance_c=80.0, rigidity='HIGH', flexibility='MEDIUM', surface_durability='HIGH',
        recommended_min_wall_mm=2.0, layer_height_mm=0.05,
        print_orientation_en="30°-45° tilted with external supports only",
        print_orientation_tr="Yalnızca dış yüzeyde destekle 30°-45° eğik baskı",
        post_process_en="Full wash + UV cure; high detail and good bolt-clamping toughness",
        post_process_tr="Tam yıkama + UV kür; yüksek detay ve cıvata sıkıştırmasına yüksek dayanım",
        young_modulus=2500.0, poisson_ratio=0.36, cte=85e-6, max_service_temp=80.0,
    ),
    'CUSTOM': MoldMaterialProfile(
        'CUSTOM', "Custom Mold Material", "Özel Kalıp Malzemesi",
        heat_resistance_c=70.0, rigidity='MEDIUM', flexibility='LOW', surface_durability='MEDIUM',
        recommended_min_wall_mm=2.5, layer_height_mm=0.20,
        print_orientation_en="User defined",
        print_orientation_tr="Kullanıcı tanımlı",
        post_process_en="User defined",
        post_process_tr="Kullanıcı tanımlı",
        data_source="USER_DEFINED",
        young_modulus=2500.0, poisson_ratio=0.35, cte=70e-6, max_service_temp=70.0,
        mechanical_data_source="USER_DEFINED",
    ),
}


CAST_MATERIALS = {
    'EPOXY': CastMaterialProfile(
        'EPOXY', "Epoxy Resin", "Epoksi Reçine",
        viscosity_cp=900.0, pour_temp_c=25.0, exotherm_peak_c=65.0,
        pot_life_min=35.0, cure_time_min=1440.0, shrinkage_pct=0.8, density_g_ml=1.12,
        bubble_tendency='HIGH', recommended_fill_dir='BOTTOM_UP',
        recommended_sprue_r_mm=3.5, recommended_vent_r_mm=1.8, vent_requirement='HIGH',
    ),
    'PLASTER': CastMaterialProfile(
        'PLASTER', "Plaster / Gypsum", "Alçı / Döküm Alçısı",
        viscosity_cp=1800.0, pour_temp_c=22.0, exotherm_peak_c=42.0,
        pot_life_min=12.0, cure_time_min=45.0, shrinkage_pct=0.2, density_g_ml=1.60,
        bubble_tendency='MEDIUM', recommended_fill_dir='TOP_DOWN',
        recommended_sprue_r_mm=5.5, recommended_vent_r_mm=2.2, vent_requirement='MEDIUM',
    ),
    'WAX': CastMaterialProfile(
        'WAX', "Casting Wax / Candle", "Mum / Döküm Mumu",
        viscosity_cp=35.0, pour_temp_c=72.0, exotherm_peak_c=72.0,
        pot_life_min=8.0, cure_time_min=90.0, shrinkage_pct=2.2, density_g_ml=0.90,
        bubble_tendency='LOW', recommended_fill_dir='TOP_DOWN',
        recommended_sprue_r_mm=4.5, recommended_vent_r_mm=1.5, vent_requirement='MEDIUM',
    ),
    'CUSTOM': CastMaterialProfile(
        'CUSTOM', "Custom Cast Material", "Özel Döküm Malzemesi",
        viscosity_cp=500.0, pour_temp_c=25.0, exotherm_peak_c=50.0,
        pot_life_min=20.0, cure_time_min=120.0, shrinkage_pct=1.0, density_g_ml=1.10,
        bubble_tendency='MEDIUM', recommended_fill_dir='BOTTOM_UP',
        recommended_sprue_r_mm=4.0, recommended_vent_r_mm=1.8, vent_requirement='MEDIUM',
        data_source="USER_DEFINED",
    ),
}


def get_active_mold_profile(props, mech_settings=None) -> MoldMaterialProfile:
    """Return active MoldMaterialProfile with any user overrides applied."""
    mid = getattr(props, "mold_material", 'PLA')
    base = MOLD_MATERIALS.get(mid, MOLD_MATERIALS['PLA'])
    hdt = float(getattr(props, "mold_heat_limit_c", 0.0))
    min_w = float(getattr(props, "mold_min_wall_mm", 0.0))

    # Optional Stage 7 mechanical overrides (0 means use ESTIMATED_DEFAULT)
    e_ovr = float(getattr(mech_settings, "young_modulus_override_mpa", 0.0)) if mech_settings is not None else 0.0
    p_ovr = float(getattr(mech_settings, "poisson_ratio_override", 0.0)) if mech_settings is not None else 0.0
    cte_ovr = float(getattr(mech_settings, "cte_override", 0.0)) if mech_settings is not None else 0.0
    t_ovr = float(getattr(mech_settings, "max_service_temp_override_c", 0.0)) if mech_settings is not None else 0.0
    mech_overridden = any(v > 0.0 for v in (e_ovr, p_ovr, cte_ovr, t_ovr))

    eff_hdt = hdt if hdt > 0 else base.heat_resistance_c
    eff_max_t = t_ovr if t_ovr > 0 else (hdt if hdt > 0 else base.max_service_temp)

    return MoldMaterialProfile(
        id=base.id, name_en=base.name_en, name_tr=base.name_tr,
        heat_resistance_c=eff_hdt,
        rigidity=base.rigidity, flexibility=base.flexibility, surface_durability=base.surface_durability,
        recommended_min_wall_mm=min_w if min_w > 0 else base.recommended_min_wall_mm,
        layer_height_mm=float(getattr(props, "layer_height", base.layer_height_mm)),
        print_orientation_en=base.print_orientation_en, print_orientation_tr=base.print_orientation_tr,
        post_process_en=base.post_process_en, post_process_tr=base.post_process_tr,
        data_source="USER_OVERRIDE" if (hdt > 0 or min_w > 0 or mech_overridden) else base.data_source,
        young_modulus=e_ovr if e_ovr > 0 else base.young_modulus,
        poisson_ratio=p_ovr if p_ovr > 0 else base.poisson_ratio,
        cte=cte_ovr if cte_ovr > 0 else base.cte,
        max_service_temp=eff_max_t,
        mechanical_data_source="USER_OVERRIDE" if mech_overridden else base.mechanical_data_source,
    )


def hydrostatic_pressure_at_temp(cast_prof: CastMaterialProfile, head_height_mm: float = 100.0, temp_c: float = None) -> float:
    """Module-level helper returning estimated hydrostatic casting pressure (MPa)."""
    if cast_prof is None:
        return 1.1 * 9.81e-6 * max(float(head_height_mm), 0.0)
    return cast_prof.hydrostatic_pressure_at_temp(head_height_mm=head_height_mm, temp_c=temp_c)


def get_active_cast_profile(props) -> CastMaterialProfile:
    """Return active CastMaterialProfile with any user overrides applied."""
    cid = getattr(props, "cast_material", 'EPOXY')
    base = CAST_MATERIALS.get(cid, CAST_MATERIALS['EPOXY'])
    visc = float(getattr(props, "cast_viscosity_cp", 0.0))
    temp = float(getattr(props, "cast_pour_temp_c", 0.0))
    return CastMaterialProfile(
        id=base.id, name_en=base.name_en, name_tr=base.name_tr,
        viscosity_cp=visc if visc > 0 else base.viscosity_cp,
        pour_temp_c=temp if temp > 0 else base.pour_temp_c,
        exotherm_peak_c=max(temp, base.exotherm_peak_c) if temp > 0 else base.exotherm_peak_c,
        pot_life_min=base.pot_life_min, cure_time_min=base.cure_time_min,
        shrinkage_pct=float(getattr(props, "shrinkage", 0.0)) if float(getattr(props, "shrinkage", 0.0)) > 0 else base.shrinkage_pct,
        density_g_ml=base.density_g_ml, bubble_tendency=base.bubble_tendency,
        recommended_fill_dir=base.recommended_fill_dir,
        recommended_sprue_r_mm=base.recommended_sprue_r_mm,
        recommended_vent_r_mm=base.recommended_vent_r_mm,
        vent_requirement=base.vent_requirement,
        data_source="USER_OVERRIDE" if (visc > 0 or temp > 0) else base.data_source,
    )


def check_material_compatibility(mold_prof: MoldMaterialProfile, cast_prof: CastMaterialProfile):
    """Check thermal & process compatibility between the 3D-printed mold material and cast material.

    Returns dict {'status': PASS|WARNING|FAIL, 'warnings_en': [...], 'warnings_tr': [...]}.
    """
    warns_en, warns_tr = [], []
    status = 'PASS'

    peak_t = max(cast_prof.pour_temp_c, cast_prof.exotherm_peak_c)
    if cast_prof.pour_temp_c > mold_prof.heat_resistance_c + 5.0:
        status = 'FAIL'
        warns_en.append(
            f"Thermal FAIL: {cast_prof.name_en} pour temp ({cast_prof.pour_temp_c:.0f}°C) exceeds "
            f"{mold_prof.name_en} heat limit ({mold_prof.heat_resistance_c:.0f}°C)! Switch to ABS/ASA/Tough Resin."
        )
        warns_tr.append(
            f"Isıl HATA: {cast_prof.name_tr} döküm sıcaklığı ({cast_prof.pour_temp_c:.0f}°C), "
            f"{mold_prof.name_tr} ısı dayanımını ({mold_prof.heat_resistance_c:.0f}°C) aşıyor! ABS/ASA/Tough Resin seçin."
        )
    elif peak_t > mold_prof.heat_resistance_c:
        status = 'WARNING'
        warns_en.append(
            f"Exothermic/thermal WARNING: peak temp (~{peak_t:.0f}°C) may soften {mold_prof.name_en} "
            f"({mold_prof.heat_resistance_c:.0f}°C limit). Pour in thin layers or use PETG/ABS/ASA."
        )
        warns_tr.append(
            f"Isıl UYARI: ekzotermik tepe (~{peak_t:.0f}°C) {mold_prof.name_tr} kalıbı ({mold_prof.heat_resistance_c:.0f}°C) "
            "yumuşatabilir. İnce katmanlar dökün veya PETG/ABS/ASA seçin."
        )

    return {'status': status, 'warnings_en': warns_en, 'warnings_tr': warns_tr}
