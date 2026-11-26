# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 6.4 — Wall Thickness Analysis & 3D Color Map Tests."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _env  # noqa: F401, E402
import EasyMold  # noqa: E402
from EasyMold import wall_thickness_engine  # noqa: E402
import bpy  # noqa: E402

EasyMold.register()
failures = []


def check(name, cond, detail=""):
    print(f"   {'ok  ' if cond else 'FAIL'} {name}: {detail}")
    if not cond:
        failures.append(f"{name}: {detail}")


# 1. Thick safe mold (margin=10mm, PLA min=2.4mm) -> PASS + 3D color map painted
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=24.0, location=(0, 0, 12))
cube = bpy.context.active_object
p = bpy.context.scene.easymold_props
p.mold_type = 'DIRECT'; p.mold_parts = '2'; p.split_axis = 'X'; p.margin = 10.0
p.use_keys = False; p.use_sprues = False; p.clamp_method = 'NONE'; p.mold_material = 'PLA'
bpy.ops.object.easymold_generate()
rep_ok = wall_thickness_engine.analyze_wall_thickness(cube, p, paint=True)
check("thick mold wall PASS", rep_ok.status == 'PASS' and rep_ok.global_min_mm >= 2.4,
      f"status={rep_ok.status}, min={rep_ok.global_min_mm:.1f}mm")

# 2. Thin-walled mold (margin=1.1mm < PLA 2.4mm) -> FAIL!
p.margin = 1.1
bpy.ops.object.easymold_generate()
rep_thin = wall_thickness_engine.analyze_wall_thickness(cube, p, paint=False)
check("thin mold wall FAIL", rep_thin.status == 'FAIL' and rep_thin.global_min_mm < 2.0,
      f"status={rep_thin.status}, min={rep_thin.global_min_mm:.1f}mm")

print("FAILURES:", ", ".join(failures) if failures else "none")
if failures:
    sys.exit(1)
