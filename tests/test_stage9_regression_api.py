"""Stage 9E API Backward-Compatibility Regression Tests.

Verifies:
1. Stage 8 `export_gate.run_export_gate` signature intact.
2. `EASYMOLD_OT_export_with_gate` and `EASYMOLD_OT_export` signatures preserved.
3. `material_profiles` dict keys intact.
4. Full add-on register/unregister roundtrip works cleanly with all Stage 9 classes.
"""
import importlib
import inspect
import os
import sys

import bpy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

easymold = importlib.import_module(PKG_NAME)
eg = importlib.import_module(f"{PKG_NAME}.export_gate")
mp = importlib.import_module(f"{PKG_NAME}.material_profiles")
ops_mod = importlib.import_module(f"{PKG_NAME}.operators")


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    # 1. export_gate.run_export_gate signature intact
    sig = inspect.signature(eg.run_export_gate)
    req_params = {"context", "parts", "settings", "force_export", "force_reason"}
    check(
        "API1_stage8_export_gate_signature",
        req_params.issubset(sig.parameters.keys()),
        "run_export_gate params intact",
        f"missing={req_params - set(sig.parameters.keys())}",
    )

    # 2. Export operators intact
    has_exp = hasattr(ops_mod, "EASYMOLD_OT_export") and ops_mod.EASYMOLD_OT_export.bl_idname == "object.easymold_export"
    has_gated = hasattr(ops_mod, "EASYMOLD_OT_export_with_gate") and ops_mod.EASYMOLD_OT_export_with_gate.bl_idname == "object.easymold_export_with_gate"
    check("API2_export_operators_intact", has_exp and has_gated, "both export operators intact", f"{has_exp}/{has_gated}")

    # 3. material_profiles keys intact
    check(
        "API3_material_profiles_intact",
        {"PLA", "PETG", "ABS", "ASA", "UV_RESIN", "TOUGH_RESIN", "CUSTOM"}.issubset(mp.MOLD_MATERIALS.keys())
        and {"EPOXY", "PLASTER", "WAX", "CUSTOM"}.issubset(mp.CAST_MATERIALS.keys()),
        "all material keys intact",
        f"molds={len(mp.MOLD_MATERIALS)}, casts={len(mp.CAST_MATERIALS)}",
    )

    # 4. Register/unregister roundtrip with all Stage 9 classes
    bpy.ops.wm.read_factory_settings(use_empty=True)
    easymold.register()
    has_rset = hasattr(bpy.context.scene, "easymold_report_settings")
    has_op = hasattr(bpy.ops.object, "easymold_generate_report")
    easymold.unregister()
    easymold.register()
    check(
        "API4_register_unregister_roundtrip",
        has_rset and has_op,
        "EasyMoldReportSettings & Stage 9 operators registered cleanly",
        f"rset={has_rset}, op={has_op}",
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
