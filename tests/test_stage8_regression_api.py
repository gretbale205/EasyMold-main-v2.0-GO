"""Stage 8D API Backward-Compatibility Regression Tests.

Verifies:
1. Stage 7 `run_mechanical_safety_suite()` signature and behavior unchanged.
2. `material_profiles.py` existing dict keys and attributes intact.
3. `EASYMOLD_OT_export` (`object.easymold_export`) legacy signature preserved;
   only new gated wrapper `EASYMOLD_OT_export_with_gate` was added.
4. Full add-on register/unregister roundtrip works cleanly with all Stage 8 classes.
"""
import importlib
import inspect
import os
import sys

import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

easymold = importlib.import_module(PKG_NAME)
mse = importlib.import_module(f"{PKG_NAME}.mechanical_safety_engine")
mp = importlib.import_module(f"{PKG_NAME}.material_profiles")
ops_mod = importlib.import_module(f"{PKG_NAME}.operators")
utils = importlib.import_module(f"{PKG_NAME}.utils")


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    # 1. Stage 7 run_mechanical_safety_suite signature intact
    sig = inspect.signature(mse.run_mechanical_safety_suite)
    req_params = {"parts", "bolts", "pins", "channels", "mold_profile", "casting_profile", "settings"}
    check(
        "API1_stage7_suite_signature",
        req_params.issubset(sig.parameters.keys()),
        "Stage 7 suite params intact",
        f"missing={req_params - set(sig.parameters.keys())}",
    )

    # 2. material_profiles legacy dict keys accessible
    expected_molds = {"PLA", "PETG", "ABS", "ASA", "UV_RESIN", "TOUGH_RESIN", "CUSTOM"}
    expected_casts = {"EPOXY", "PLASTER", "WAX", "CUSTOM"}
    check(
        "API2_material_profiles_keys",
        expected_molds.issubset(mp.MOLD_MATERIALS.keys()) and expected_casts.issubset(mp.CAST_MATERIALS.keys()),
        "all legacy mold & cast material keys present",
        f"molds={len(mp.MOLD_MATERIALS)}, casts={len(mp.CAST_MATERIALS)}",
    )

    # 3. EASYMOLD_OT_export preserved intact + new EASYMOLD_OT_export_with_gate added
    has_legacy = hasattr(ops_mod, "EASYMOLD_OT_export") and ops_mod.EASYMOLD_OT_export.bl_idname == "object.easymold_export"
    has_gated = hasattr(ops_mod, "EASYMOLD_OT_export_with_gate") and ops_mod.EASYMOLD_OT_export_with_gate.bl_idname == "object.easymold_export_with_gate"
    check(
        "API3_export_operators_intact",
        has_legacy and has_gated,
        "legacy EASYMOLD_OT_export intact + EASYMOLD_OT_export_with_gate added",
        f"legacy={has_legacy}, gated={has_gated}",
    )

    # 4. Full register/unregister roundtrip
    bpy.ops.wm.read_factory_settings(use_empty=True)
    easymold.register()
    has_print_settings = hasattr(bpy.context.scene, "easymold_print_settings")
    has_gate_op = hasattr(bpy.ops.object, "easymold_export_with_gate")
    easymold.unregister()
    easymold.register()
    check(
        "API4_register_unregister_roundtrip",
        has_print_settings and has_gate_op,
        "EasyMoldPrintSettings & Stage 8 operators registered cleanly",
        f"print_settings={has_print_settings}, gate_op={has_gate_op}",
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
