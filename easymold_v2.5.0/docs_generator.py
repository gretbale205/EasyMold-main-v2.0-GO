# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Documentation Verification & Checklist Generator (Stage 10E.3).

Verifies presence and mandatory section headings across all v2.0.0 user guides,
limitations documents, and CHANGELOG via strict string matching.
"""
import os
from typing import Any, Dict, List

PASS = "PASS"
FAIL = "FAIL"

REQUIRED_DOCS_CHECKLIST: Dict[str, List[str]] = {
    "docs/USER_GUIDE_TR.md": [
        "# EasyMold Kullanıcı Kılavuzu",
        "## Kurulum",
        "## Temel Akış",
        "## Varyant Optimizasyonu",
        "## Sık Karşılaşılan Hatalar",
        "2.0.0",
    ],
    "docs/USER_GUIDE_EN.md": [
        "# EasyMold User Guide",
        "## Installation",
        "## Basic Workflow",
        "## Variant Optimization",
        "## Common Errors",
        "2.0.0",
    ],
    "docs/LIMITATIONS_TR.md": [
        "## FEA/CFD Yoktur",
        "## Varyant Sınırlamaları",
        "## PDF Bağımlılığı",
    ],
    "docs/LIMITATIONS_EN.md": [
        "## No FEA/CFD",
        "## Variant Limitations",
        "## PDF Dependency",
    ],
    "CHANGELOG.md": [
        "## [2.0.0]",
        "## [1.0.1]",
        "## [1.0.0]",
    ],
}


def verify_docs_complete(repo_root: str = None) -> Dict[str, Any]:
    """Check every required doc file and mandatory heading via exact string matching."""
    root = os.path.abspath(repo_root) if repo_root else os.path.dirname(os.path.abspath(__file__))
    missing_files: List[str] = []
    missing_sections: List[str] = []
    checked_files: List[str] = []

    for rel_path, headings in REQUIRED_DOCS_CHECKLIST.items():
        full_p = os.path.join(root, rel_path.replace("/", os.sep))
        if not os.path.isfile(full_p):
            missing_files.append(rel_path)
            continue
        checked_files.append(rel_path)
        content = open(full_p, encoding="utf-8").read()
        for h in headings:
            if h not in content:
                missing_sections.append(f"{rel_path}: missing '{h}'")

    ok = (len(missing_files) == 0 and len(missing_sections) == 0)
    return {
        "status": PASS if ok else FAIL,
        "checked_files": checked_files,
        "missing_files": missing_files,
        "missing_sections": missing_sections,
    }
