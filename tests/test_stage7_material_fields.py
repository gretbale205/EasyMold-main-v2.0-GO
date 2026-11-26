"""Stage 7B.1 Real Blender 5.3 Tests — Additive Mechanical/Thermal Fields in material_profiles.py."""
import importlib
import os
import sys
from types import SimpleNamespace

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

mp = importlib.import_module(f"{PKG_NAME}.material_profiles")


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    # 1. All standard mold profiles have new additive fields + ESTIMATED_DEFAULT tag
    for mid in ("PLA", "PETG", "ABS", "ASA", "UV_RESIN", "TOUGH_RESIN"):
        prof = mp.MOLD_MATERIALS[mid]
        check(
            f"fields_{mid}",
            prof.young_modulus > 0 and 0.1 < prof.poisson_ratio < 0.5 and prof.cte > 0 and prof.max_service_temp > 0,
            "all positive finite mechanical fields",
            f"E={prof.young_modulus}, nu={prof.poisson_ratio}, cte={prof.cte}, Tmax={prof.max_service_temp}",
        )
        check(
            f"tag_{mid}",
            prof.mechanical_data_source == "ESTIMATED_DEFAULT" and prof.data_source == "ESTIMATED_DEFAULT",
            "ESTIMATED_DEFAULT",
            f"{prof.data_source}/{prof.mechanical_data_source}",
        )
        # Backward-compatible dict-style .get()
        check(
            f"dict_get_{mid}",
            prof.get("young_modulus") == prof.young_modulus and prof.get("nonexistent", 42) == 42,
            "dict.get works",
            f"{prof.get('young_modulus')}",
        )

    # 2. Override & reset behavior via get_active_mold_profile
    dummy_props = SimpleNamespace(mold_material="PLA", mold_heat_limit_c=0.0, mold_min_wall_mm=0.0, layer_height=0.2)
    base_pla = mp.get_active_mold_profile(dummy_props)
    ovr_settings = SimpleNamespace(
        young_modulus_override_mpa=4800.0,
        poisson_ratio_override=0.33,
        cte_override=55e-6,
        max_service_temp_override_c=62.0,
    )
    ovr_pla = mp.get_active_mold_profile(dummy_props, mech_settings=ovr_settings)
    check(
        "override_applied",
        ovr_pla.young_modulus == 4800.0 and ovr_pla.mechanical_data_source == "USER_OVERRIDE",
        "E=4800.0, USER_OVERRIDE",
        f"E={ovr_pla.young_modulus}, src={ovr_pla.mechanical_data_source}",
    )
    reset_settings = SimpleNamespace(
        young_modulus_override_mpa=0.0,
        poisson_ratio_override=0.0,
        cte_override=0.0,
        max_service_temp_override_c=0.0,
    )
    rst_pla = mp.get_active_mold_profile(dummy_props, mech_settings=reset_settings)
    check(
        "override_reset",
        rst_pla.young_modulus == base_pla.young_modulus and rst_pla.mechanical_data_source == "ESTIMATED_DEFAULT",
        f"E={base_pla.young_modulus}, ESTIMATED_DEFAULT",
        f"E={rst_pla.young_modulus}, src={rst_pla.mechanical_data_source}",
    )

    # 3. Hydrostatic pressure helper on cast profiles
    epoxy = mp.CAST_MATERIALS["EPOXY"]
    plaster = mp.CAST_MATERIALS["PLASTER"]
    p_ep = mp.hydrostatic_pressure_at_temp(epoxy, head_height_mm=100.0)
    p_pl = mp.hydrostatic_pressure_at_temp(plaster, head_height_mm=100.0)
    check(
        "hydrostatic_pressure",
        p_ep > 0.0 and p_pl > p_ep,
        "plaster pressure > epoxy pressure > 0",
        f"epoxy={p_ep:.6f} MPa, plaster={p_pl:.6f} MPa",
    )

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
