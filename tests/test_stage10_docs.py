"""Stage 10E.3 Real Blender 5.3 Tests — Documentation String-Match Completeness."""
import importlib
import os
import shutil
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

dg = importlib.import_module(f"{PKG_NAME}.docs_generator")


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    # 1. Real repo docs pass string-match checklist
    rep = dg.verify_docs_complete(REPO_ROOT)
    check("T1_all_5_docs_checked", len(rep["checked_files"]) == 5, "5 docs checked", rep["checked_files"])
    check("T2_no_missing_files_or_sections", rep["status"] == "PASS" and not rep["missing_files"] and not rep["missing_sections"], "PASS, 0 missing", rep)

    # 2. Missing file -> FAIL
    tmp = tempfile.mkdtemp(prefix="easymold_docs_miss_")
    try:
        r_miss = dg.verify_docs_complete(tmp)
        check("T3_missing_docs_FAIL", r_miss["status"] == "FAIL" and len(r_miss["missing_files"]) == 5, "FAIL, 5 missing", r_miss["status"])

        # 3. File present but heading missing -> FAIL with missing_sections
        os.makedirs(os.path.join(tmp, "docs"), exist_ok=True)
        with open(os.path.join(tmp, "docs", "USER_GUIDE_TR.md"), "w", encoding="utf-8") as f:
            f.write("# Incomplete doc\n")
        r_sec = dg.verify_docs_complete(tmp)
        check("T4_missing_heading_FAIL", r_sec["status"] == "FAIL" and len(r_sec["missing_sections"]) >= 1, "FAIL with missing_sections", r_sec["missing_sections"][:2])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
