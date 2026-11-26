"""Stage 10E.3 Real Blender 5.3 Tests — i18n TR/EN Completeness."""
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
i18n = importlib.import_module(f"{PKG_NAME}.i18n")


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    rep = sv.verify_i18n_complete()
    check("T1_i18n_all_required_present", rep["status"] == "PASS" and len(rep["missing_required"]) == 0, "PASS, 0 missing", rep)
    check("T2_i18n_no_empty_values", len(rep["empty_values"]) == 0, "0 empty", rep["empty_values"])
    check("T3_tr_en_switch", i18n.TR.get("Apply Revision Parameters") == "Revizyonu Uygula (Onay)", "TR rollback label present", i18n.TR.get("Apply Revision Parameters"))

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
