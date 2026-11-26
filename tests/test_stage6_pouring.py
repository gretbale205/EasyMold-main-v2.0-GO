# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 6.2 — Material-Aware Pouring & Simplified Geometric Fill Analysis Tests."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _env  # noqa: F401, E402
import EasyMold  # noqa: E402
from EasyMold import pouring_engine  # noqa: E402
import bpy  # noqa: E402

EasyMold.register()
failures = []


def check(name, cond, detail=""):
    print(f"   {'ok  ' if cond else 'FAIL'} {name}: {detail}")
    if not cond:
        failures.append(f"{name}: {detail}")


bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=24.0, location=(0, 0, 12))
cube = bpy.context.active_object
p = bpy.context.scene.easymold_props
p.mold_type = 'DIRECT'
p.margin = 10.0
p.mold_material = 'PETG'
p.cast_material = 'EPOXY'
p.sprue_radius = 4.0
rep = pouring_engine.analyze_pouring(cube, p)
check("epoxy pour PASS & Non-CFD tag", rep.status == 'PASS' and "Non-CFD" in rep.method_tag,
      f"status={rep.status}, tag={rep.method_tag}")

# Plaster (viscous 1800 cP) with narrow 2mm sprue -> WARNING
p.cast_material = 'PLASTER'
p.sprue_radius = 2.0
rep_p = pouring_engine.analyze_pouring(cube, p)
check("plaster narrow sprue WARNING", rep_p.status == 'WARNING', f"status={rep_p.status}")

# Narrow bottleneck product (1.2mm thin plate) with Plaster -> bottleneck_risk True
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 10))
thin = bpy.context.active_object
thin.scale = (30.0, 1.2, 20.0)
bpy.ops.object.transform_apply(scale=True)
p.sprue_radius = 5.5
rep_b = pouring_engine.analyze_pouring(thin, p)
check("narrow product bottleneck detected", rep_b.bottleneck_risk and rep_b.bottleneck_min_mm < 2.0,
      f"min_mm={rep_b.bottleneck_min_mm:.2f}, risk={rep_b.bottleneck_risk}")

print("FAILURES:", ", ".join(failures) if failures else "none")
if failures:
    sys.exit(1)
