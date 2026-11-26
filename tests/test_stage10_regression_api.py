"""Stage 10E.3 Real Blender 5.3 Tests — API Backward-Compatibility & Rollback Signature."""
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
bm = importlib.import_module(f"{PKG_NAME}.backup_manager")
eg = importlib.import_module(f"{PKG_NAME}.export_gate")
phe = importlib.import_module(f"{PKG_NAME}.project_history_engine")
mse = importlib.import_module(f"{PKG_NAME}.mechanical_safety_engine")


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    # 1. Rollback API signature
    rb_sig = inspect.signature(bm.apply_revision_parameters)
    check("API1_rollback_signature", {"scene", "rev_n", "confirm"}.issubset(rb_sig.parameters.keys()), "scene, rev_n, confirm", list(rb_sig.parameters.keys()))

    # 2. Stage 7/8/9 APIs intact
    check("API2_stage7_8_9_intact", callable(mse.run_mechanical_safety_suite) and callable(eg.run_export_gate) and callable(phe.restore_revision_metadata), "all callable", "ok")

    # 3. Register/unregister roundtrip with all Stage 10E classes
    bpy.ops.wm.read_factory_settings(use_empty=True)
    easymold.register()
    has_ops = all(hasattr(bpy.ops.object, n) for n in (
        "easymold_run_full_pipeline",
        "easymold_apply_winner",
        "easymold_system_verification",
        "easymold_apply_revision_parameters",
    ))
    easymold.unregister()
    easymold.register()
    check("API3_register_roundtrip", has_ops, "all Stage 10 operators registered", has_ops)

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
