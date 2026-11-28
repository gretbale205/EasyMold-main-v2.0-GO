# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Deterministic 3D Model Geometry Hint Analyzer (Stage 10A.1).

Extracts read-only geometric hints from a target Blender mesh to guide automatic
multi-variant mold generation:
- Canonical PCA principal axes (eigenvalues sorted descending, deterministic sign)
- Mirror-plane symmetry detection along X/Y/Z via KDTree reflection distance
- Per-axis undercut/overhang ratio estimate
- Complexity classification (SIMPLE / MODERATE / COMPLEX) and recommended split axis

IMPORTANT: All outputs are heuristic geometric hints (`MODEL_ANALYSIS_HINT`),
not FEA or physical demolding proof. Never mutates the source mesh or scene.
"""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Tuple

import bmesh
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"


@dataclass
class ModelAnalysisHint:
    model_name: str
    bbox_mm: Tuple[float, float, float]
    principal_axes: List[Tuple[float, float, float]]
    symmetry_axes: List[str]
    symmetry_scores: Dict[str, float]
    undercut_ratio_by_axis: Dict[str, float]
    recommended_split_axis: str
    complexity_class: str  # SIMPLE / MODERATE / COMPLEX
    recommended_part_counts: List[int]
    face_count: int
    vertex_count: int
    volume_mm3: float
    status: str = PASS
    reasons: List[str] = field(default_factory=list)
    label: str = "MODEL_ANALYSIS_HINT (heuristic)"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "bbox_mm": [round(float(c), 4) for c in self.bbox_mm],
            "principal_axes": [[round(float(x), 5) for x in ax] for ax in self.principal_axes],
            "symmetry_axes": list(self.symmetry_axes),
            "symmetry_scores": {k: round(float(v), 4) for k, v in sorted(self.symmetry_scores.items())},
            "undercut_ratio_by_axis": {k: round(float(v), 4) for k, v in sorted(self.undercut_ratio_by_axis.items())},
            "recommended_split_axis": self.recommended_split_axis,
            "complexity_class": self.complexity_class,
            "recommended_part_counts": list(self.recommended_part_counts),
            "face_count": int(self.face_count),
            "vertex_count": int(self.vertex_count),
            "volume_mm3": round(float(self.volume_mm3), 3),
            "status": self.status,
            "reasons": list(self.reasons),
            "label": self.label,
        }


def _canonicalize_vec(v: np.ndarray) -> Tuple[float, float, float]:
    """Deterministic unit vector sign: largest-magnitude non-zero entry is positive."""
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return (1.0, 0.0, 0.0)
    u = v / n
    idx = int(np.argmax(np.abs(u)))
    if u[idx] < 0.0:
        u = -u
    return (float(u[0]), float(u[1]), float(u[2]))


def _compute_symmetry_scores(w_verts: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> Dict[str, float]:
    """Compute mirror-reflection symmetry score in [0, 1] for X, Y, Z planes through bbox center."""
    n_v = len(w_verts)
    if n_v < 3:
        return {"X": 0.0, "Y": 0.0, "Z": 0.0}

    # Deterministically subsample if very large mesh (keeps O(N log N) fast)
    step = max(1, n_v // 1500)
    pts = w_verts[::step]
    m = len(pts)

    kd = KDTree(m)
    for idx in range(m):
        kd.insert(Vector((float(pts[idx, 0]), float(pts[idx, 1]), float(pts[idx, 2]))), idx)
    kd.balance()

    center = (bmin + bmax) * 0.5
    diag = max(float(np.linalg.norm(bmax - bmin)), 1.0)
    tol = max(diag * 0.025, 0.25)

    scores: Dict[str, float] = {}
    for ax_idx, ax_name in ((0, "X"), (1, "Y"), (2, "Z")):
        matched = 0
        for idx in range(m):
            p = pts[idx].copy()
            p[ax_idx] = 2.0 * center[ax_idx] - p[ax_idx]
            _co, _i, dist = kd.find(Vector((float(p[0]), float(p[1]), float(p[2]))))
            if dist <= tol:
                matched += 1
        scores[ax_name] = float(matched) / float(m)
    return scores


def _compute_undercut_ratios(w_centers: np.ndarray, w_normals: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> Dict[str, float]:
    """Heuristic fraction of faces facing inward against a 2-part pull along each axis."""
    n_f = len(w_centers)
    if n_f == 0:
        return {"X": 0.0, "Y": 0.0, "Z": 0.0}

    center = (bmin + bmax) * 0.5
    ratios: Dict[str, float] = {}
    for ax_idx, ax_name in ((0, "X"), (1, "Y"), (2, "Z")):
        # For a 2-part split at center[ax_idx]:
        # Upper half (c >= center) pulls along +axis -> undercut if normal[ax_idx] < -0.15
        # Lower half (c <  center) pulls along -axis -> undercut if normal[ax_idx] > +0.15
        upper = w_centers[:, ax_idx] >= center[ax_idx]
        n_comp = w_normals[:, ax_idx]
        uc_upper = upper & (n_comp < -0.15)
        uc_lower = (~upper) & (n_comp > 0.15)
        ratios[ax_name] = float((uc_upper | uc_lower).mean())
    return ratios


def analyze_model(obj: Any) -> ModelAnalysisHint:
    """Analyze a Blender mesh object and return deterministic `ModelAnalysisHint`."""
    if obj is None or getattr(obj, "type", None) != "MESH" or getattr(obj, "data", None) is None:
        return ModelAnalysisHint(
            model_name=getattr(obj, "name", "NONE"),
            bbox_mm=(0.0, 0.0, 0.0),
            principal_axes=[(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)],
            symmetry_axes=[],
            symmetry_scores={"X": 0.0, "Y": 0.0, "Z": 0.0},
            undercut_ratio_by_axis={"X": 1.0, "Y": 1.0, "Z": 1.0},
            recommended_split_axis="X",
            complexity_class="COMPLEX",
            recommended_part_counts=[2, 4, 6],
            face_count=0,
            vertex_count=0,
            volume_mm3=0.0,
            status=FAIL,
            reasons=["Geçersiz veya boş mesh nesnesi"],
        )

    mesh = obj.data
    n_v = len(mesh.vertices)
    n_f = len(mesh.polygons)
    if n_v < 3 or n_f == 0:
        return ModelAnalysisHint(
            model_name=obj.name,
            bbox_mm=(0.0, 0.0, 0.0),
            principal_axes=[(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)],
            symmetry_axes=[],
            symmetry_scores={"X": 0.0, "Y": 0.0, "Z": 0.0},
            undercut_ratio_by_axis={"X": 1.0, "Y": 1.0, "Z": 1.0},
            recommended_split_axis="X",
            complexity_class="COMPLEX",
            recommended_part_counts=[2, 4, 6],
            face_count=n_f,
            vertex_count=n_v,
            volume_mm3=0.0,
            status=FAIL,
            reasons=[f"{obj.name}: boş mesh (0 yüz veya <3 vertex)"],
        )

    v_co = np.empty(n_v * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", v_co)
    m = np.array(obj.matrix_world, dtype=np.float64)
    rot, trans = m[:3, :3], m[:3, 3]
    w_verts = v_co.reshape(-1, 3) @ rot.T + trans

    f_c = np.empty(n_f * 3, dtype=np.float64)
    f_n = np.empty(n_f * 3, dtype=np.float64)
    mesh.polygons.foreach_get("center", f_c)
    mesh.polygons.foreach_get("normal", f_n)
    w_centers = f_c.reshape(-1, 3) @ rot.T + trans
    # v3.7.0 Fix: Exact inverse-transpose normal transformation (safe under non-uniform scale!)
    from . import geometric_accessibility_engine as gae
    w_normals = gae.compute_world_normals_exact(f_n.reshape(-1, 3), obj.matrix_world)

    bmin = w_verts.min(axis=0)
    bmax = w_verts.max(axis=0)
    size = bmax - bmin
    bbox_mm = (float(size[0]), float(size[1]), float(size[2]))

    # Canonical PCA (eigenvalues sorted descending, deterministic axis signs)
    centered = w_verts - w_verts.mean(axis=0)
    cov = (centered.T @ centered) / max(float(n_v), 1.0)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    principal_axes = [_canonicalize_vec(eigvecs[:, idx]) for idx in order]

    # Signed volume via temporary bmesh copy
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.transform(obj.matrix_world)
        vol = float(bm.calc_volume(signed=True))
    finally:
        bm.free()

    sym_scores = _compute_symmetry_scores(w_verts, bmin, bmax)
    sym_axes = [ax for ax in ("X", "Y", "Z") if sym_scores[ax] >= 0.85]
    # v3.7.0: Combine true 3D BVH ray-occlusion accessibility with normal pre-screening!
    acc_rep = gae.analyze_directional_accessibility(obj, pca_axes=principal_axes, n_fibonacci=24, max_samples=500)
    norm_uc = _compute_undercut_ratios(w_centers, w_normals, bmin, bmax)
    uc_ratios = {
        ax: max(float(norm_uc.get(ax, 0.0)), float(acc_rep.cardinal_locked_ratios.get(ax, 0.0)))
        for ax in ("X", "Y", "Z")
    }

    # Best split axis: lowest undercut ratio, tie-break by highest symmetry, then X < Y < Z
    best_axis = min(
        ("X", "Y", "Z"),
        key=lambda ax: (round(uc_ratios[ax], 4), -round(sym_scores[ax], 4), ax),
    )

    min_uc = uc_ratios[best_axis]
    if min_uc <= 0.05 and n_f < 5000 and len(sym_axes) >= 2:
        complexity = "SIMPLE"
        rec_parts = [2, 2, 4]
    elif min_uc <= 0.20 and n_f < 25000:
        complexity = "MODERATE"
        rec_parts = [2, 4, 6]
    else:
        complexity = "COMPLEX"
        rec_parts = [4, 6, 8]

    reasons: List[str] = []
    status = PASS
    if not math.isfinite(vol) or vol <= 0.0:
        status = WARNING
        reasons.append(f"Hacim pozitif değil ({vol:.3f} mm^3) — mesh açık veya ters normal olabilir")

    return ModelAnalysisHint(
        model_name=obj.name,
        bbox_mm=bbox_mm,
        principal_axes=principal_axes,
        symmetry_axes=sym_axes,
        symmetry_scores=sym_scores,
        undercut_ratio_by_axis=uc_ratios,
        recommended_split_axis=best_axis,
        complexity_class=complexity,
        recommended_part_counts=rec_parts,
        face_count=n_f,
        vertex_count=n_v,
        volume_mm3=vol if math.isfinite(vol) else 0.0,
        status=status,
        reasons=reasons,
    )
