"""Stage 10E.3 Real Blender 5.3 Tests — Error Recovery (4 Scenarios)."""
import importlib
import os
import sys

import bpy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

sv = importlib.import_module(f"{PKG_NAME}.system_verification")


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    rep = sv.verify_error_recovery(context=bpy.context)
    check("T1_4_error_recovery_scenarios", rep["status"] == "PASS" and len(rep["scenarios"]) == 4, "PASS, 4 scenarios", rep)
    for s in rep["scenarios"]:
        check(f"T_{s['scenario']}", s["ok"] is True, "ok=True", s["ok"])

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
