# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stage 6.3 — Multi-Directional Air Venting & Blind-Vent Verification Tests."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _env  # noqa: F401, E402
import EasyMold  # noqa: E402
from EasyMold import vent_engine  # noqa: E402
import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

EasyMold.register()
failures = []


def check(name, cond, detail=""):
    print(f"   {'ok  ' if cond else 'FAIL'} {name}: {detail}")
    if not cond:
        failures.append(f"{name}: {detail}")


bpy.ops.wm.read_factory_settings(use_empty=True)
# Multi-peak organic shape (sphere + 4 angled horns)
bpy.ops.mesh.primitive_uv_sphere_add(radius=12.0, segments=24, ring_count=12, location=(0, 0, 14))
org = bpy.context.active_object
for ang in (0, 90, 180, 270):
    rad = math.radians(ang)
    bpy.ops.mesh.primitive_cone_add(radius1=4.0, radius2=1.0, depth=14.0, vertices=12,
                                    location=(math.cos(rad) * 12, math.sin(rad) * 12, 20))
    h = bpy.context.active_object
    m = org.modifiers.new("u", 'BOOLEAN'); m.object = h; m.operation = 'UNION'
    bpy.context.view_layer.objects.active = org
    bpy.ops.object.modifier_apply(modifier=m.name)
    bpy.data.objects.remove(h, do_unlink=True)

p = bpy.context.scene.easymold_props
p.mold_type = 'DIRECT'
p.margin = 10.0
p.use_sprues = True
p.vent_count = 6
p.vent_radius = 1.8

# 1. +Z fill direction detects multiple air traps & routes clear vents
rep_z = vent_engine.analyze_venting(org, p, fill_dir=Vector((0, 0, 1)))
check("multi-pocket organic traps detected (+Z)", rep_z.traps_detected >= 3 and rep_z.blind_vents == 0,
      f"traps={rep_z.traps_detected}, vents={len(rep_z.vents)}, blind={rep_z.blind_vents}")

# 2. Lateral +X fill direction (NOT hardcoded to +Z!)
rep_x = vent_engine.analyze_venting(org, p, fill_dir=Vector((1, 0, 0)))
check("non-Z fill direction (+X) supported", rep_x.traps_detected >= 1 and rep_x.blind_vents == 0,
      f"traps={rep_x.traps_detected}, vents={len(rep_x.vents)}")

# 3. Blocked / blind vent pointing INTO the product -> MUST FAIL!
bad_vent = [(Vector((0, 0, 26)), Vector((0, 0, -1)))]  # points straight down into solid sphere!
rep_bad = vent_engine.analyze_venting(org, p, custom_vents=bad_vent)
check("blind/blocked vent returns FAIL", rep_bad.status == 'FAIL' and rep_bad.blind_vents == 1,
      f"status={rep_bad.status}, blind={rep_bad.blind_vents}")

print("FAILURES:", ", ".join(failures) if failures else "none")
if failures:
    sys.exit(1)
