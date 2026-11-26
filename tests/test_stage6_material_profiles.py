# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 6.1 — Dual Material Profiles (3D-Printed Mold vs Cast Material) Tests."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _env  # noqa: F401, E402
import EasyMold  # noqa: E402
from EasyMold import material_profiles  # noqa: E402
import bpy  # noqa: E402

EasyMold.register()
failures = []


def check(name, cond, detail=""):
    print(f"   {'ok  ' if cond else 'FAIL'} {name}: {detail}")
    if not cond:
        failures.append(f"{name}: {detail}")


bpy.ops.wm.read_factory_settings(use_empty=True)
p = bpy.context.scene.easymold_props

# 1. All required mold & cast materials exist and are tagged ESTIMATED_DEFAULT
check("mold materials complete",
      {'PLA', 'PETG', 'ABS', 'ASA', 'UV_RESIN', 'TOUGH_RESIN', 'CUSTOM'}.issubset(material_profiles.MOLD_MATERIALS),
      str(list(material_profiles.MOLD_MATERIALS.keys())))
check("cast materials complete",
      {'EPOXY', 'PLASTER', 'WAX', 'CUSTOM'}.issubset(material_profiles.CAST_MATERIALS),
      str(list(material_profiles.CAST_MATERIALS.keys())))
check("defaults tagged ESTIMATED_DEFAULT",
      material_profiles.MOLD_MATERIALS['PLA'].data_source == "ESTIMATED_DEFAULT"
      and material_profiles.CAST_MATERIALS['EPOXY'].data_source == "ESTIMATED_DEFAULT", "ok")

# 2. Hot Wax (72°C) in PLA (55°C HDT) -> MUST FAIL thermal compatibility!
p.mold_material = 'PLA'
p.cast_material = 'WAX'
c1 = material_profiles.check_material_compatibility(
    material_profiles.get_active_mold_profile(p), material_profiles.get_active_cast_profile(p))
check("wax in PLA thermal FAIL", c1['status'] == 'FAIL', f"status={c1['status']}")

# 3. Hot Wax (72°C) in ABS (95°C HDT) -> PASS!
p.mold_material = 'ABS'
p.cast_material = 'WAX'
c2 = material_profiles.check_material_compatibility(
    material_profiles.get_active_mold_profile(p), material_profiles.get_active_cast_profile(p))
check("wax in ABS thermal PASS", c2['status'] == 'PASS', f"status={c2['status']}")

# 4. Epoxy (exotherm 65°C) in PLA (55°C) -> WARNING! In PETG (72°C) -> PASS!
p.mold_material = 'PLA'
p.cast_material = 'EPOXY'
c3 = material_profiles.check_material_compatibility(
    material_profiles.get_active_mold_profile(p), material_profiles.get_active_cast_profile(p))
check("epoxy exotherm in PLA WARNING", c3['status'] == 'WARNING', f"status={c3['status']}")
p.mold_material = 'PETG'
c4 = material_profiles.check_material_compatibility(
    material_profiles.get_active_mold_profile(p), material_profiles.get_active_cast_profile(p))
check("epoxy in PETG PASS", c4['status'] == 'PASS', f"status={c4['status']}")

# 5. User override & reset
p.mold_heat_limit_c = 110.0
p.cast_pour_temp_c = 80.0
mp = material_profiles.get_active_mold_profile(p)
cp = material_profiles.get_active_cast_profile(p)
check("user override works", mp.heat_resistance_c == 110.0 and mp.data_source == "USER_OVERRIDE" and cp.pour_temp_c == 80.0, "ok")
bpy.ops.object.easymold_reset_material_defaults()
check("reset restores defaults", p.mold_heat_limit_c == 0.0 and p.cast_pour_temp_c == 0.0, "ok")

print("FAILURES:", ", ".join(failures) if failures else "none")
if failures:
    sys.exit(1)
