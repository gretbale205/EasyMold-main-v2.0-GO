# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Multi-Directional Ray-Occlusion Geometric Accessibility & Undercut Clustering Engine (v3.7.0).

Inspired by MoldGen's ray-casting occlusion check and generalized to arbitrary 3D pull
directions (Fibonacci sphere + PCA + cardinal axes):
  1. Uses exact inverse-transpose normal transformation (safe under non-uniform scaling).
  2. Combines surface normal draft check WITH true 3D BVH ray-casting occlusion along +d and -d,
     catching springs, helices, S-channels, C-hooks, rings, and internal locks where normals
     alone look benign.
  3. Clusters locked triangles into connected spatial undercut clusters so complex curved
     regions are solved with targeted local cuts / sliding cores instead of 300+ random pieces.
  4. Rotation-invariant: rotating a model preserves its optimal accessibility score.
"""
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import mesh_proxy_engine


@dataclass
class UndercutCluster:
    cluster_id: str
    center: Tuple[float, float, float]
    bbox_min: Tuple[float, float, float]
    bbox_max: Tuple[float, float, float]
    sample_count: int
    fraction_of_model: float
    recommended_action: str  # LOCAL_SPLIT | ANGLED_CUT | SLIDING_CORE
    avg_normal: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    pca_primary_axis: Tuple[float, float, float] = (1.0, 0.0, 0.0)
    pca_normal_axis: Tuple[float, float, float] = (0.0, 0.0, 1.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "center": [round(x, 2) for x in self.center],
            "bbox_min": [round(x, 2) for x in self.bbox_min],
            "bbox_max": [round(x, 2) for x in self.bbox_max],
            "sample_count": int(self.sample_count),
            "fraction_of_model": round(self.fraction_of_model, 4),
            "recommended_action": self.recommended_action,
            "avg_normal": [round(x, 4) for x in self.avg_normal],
            "pca_primary_axis": [round(x, 4) for x in self.pca_primary_axis],
            "pca_normal_axis": [round(x, 4) for x in self.pca_normal_axis],
        }


@dataclass
class AccessibilityReport:
    model_name: str
    directions_tested: int
    samples_tested: int
    best_pull_axis: Tuple[float, float, float]
    best_cardinal_axis: str
    best_locked_ratio: float
    best_occlusion_only_ratio: float
    cardinal_locked_ratios: Dict[str, float]
    clusters: List[UndercutCluster] = field(default_factory=list)
    recommended_min_parts: int = 2
    has_curved_internal_lock: bool = False
    summary_tr: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "directions_tested": self.directions_tested,
            "samples_tested": self.samples_tested,
            "best_pull_axis": [round(x, 4) for x in self.best_pull_axis],
            "best_cardinal_axis": self.best_cardinal_axis,
            "best_locked_ratio": round(float(self.best_locked_ratio), 4),
            "best_occlusion_only_ratio": round(float(self.best_occlusion_only_ratio), 4),
            "cardinal_locked_ratios": {k: round(float(v), 4) for k, v in self.cardinal_locked_ratios.items()},
            "clusters": [c.to_dict() for c in self.clusters],
            "recommended_min_parts": int(self.recommended_min_parts),
            "has_curved_internal_lock": bool(self.has_curved_internal_lock),
            "summary_tr": self.summary_tr,
        }


def compute_world_normals_exact(f_normals: np.ndarray, matrix_world: Any) -> np.ndarray:
    """Transform face normals by exact inverse-transpose of the 3x3 upper-left matrix_world."""
    m = np.array(matrix_world, dtype=np.float64)
    rot = m[:3, :3]
    try:
        # For row vectors: (inv(R).T @ n_col).T == n_row @ inv(R)
        inv_rot = np.linalg.inv(rot)
        w_n = f_normals @ inv_rot
    except np.linalg.LinAlgError:
        w_n = f_normals @ rot.T
    norms = np.linalg.norm(w_n, axis=1, keepdims=True)
    return np.divide(w_n, norms, out=np.zeros_like(w_n), where=norms > 1e-9)


def generate_hemisphere_directions(
    pca_axes: Optional[List[Tuple[float, float, float]]] = None,
    n_fibonacci: int = 48,
) -> List[Vector]:
    """Generate antipodal-deduplicated candidate parting axes (cardinal + PCA + Fibonacci hemisphere)."""
    raw: List[Vector] = [
        Vector((1.0, 0.0, 0.0)),
        Vector((0.0, 1.0, 0.0)),
        Vector((0.0, 0.0, 1.0)),
    ]
    if pca_axes:
        for ax in pca_axes:
            v = Vector(ax)
            if v.length > 1e-6:
                raw.append(v.normalized())

    # Golden-angle Fibonacci hemisphere (z >= 0) — antipodal pair (±d) is tested together
    golden = math.pi * (3.0 - math.sqrt(5.0))
    n = max(6, int(n_fibonacci))
    for i in range(n):
        z = (i + 0.5) / float(n)
        r = math.sqrt(max(0.0, 1.0 - z * z))
        theta = golden * i
        raw.append(Vector((r * math.cos(theta), r * math.sin(theta), z)).normalized())

    # Deduplicate axes within ~5 degrees (|dot| > 0.996)
    unique: List[Vector] = []
    for v in raw:
        if not any(abs(v.dot(u)) > 0.996 for u in unique):
            unique.append(v)
    return unique


def _cluster_locked_points(
    pts: List[Vector],
    nrms: List[Vector],
    total_samples: int,
    radius_mm: float,
) -> List[UndercutCluster]:
    """Group spatially connected locked face samples into discrete undercut clusters."""
    m = len(pts)
    if m == 0:
        return []
    kd = KDTree(m)
    for i, p in enumerate(pts):
        kd.insert(p, i)
    kd.balance()

    visited = [False] * m
    clusters: List[UndercutCluster] = []
    c_seq = 1
    for i in range(m):
        if visited[i]:
            continue
        queue = [i]
        visited[i] = True
        members = []
        while queue:
            cur = queue.pop()
            members.append(cur)
            for _co, nbr_i, _dist in kd.find_range(pts[cur], radius_mm):
                if not visited[nbr_i]:
                    visited[nbr_i] = True
                    queue.append(nbr_i)
        if len(members) < 2 and m >= 6:
            continue
        m_pts = [pts[k] for k in members]
        m_nrms = [nrms[k] for k in members]
        lo = Vector((min(p.x for p in m_pts), min(p.y for p in m_pts), min(p.z for p in m_pts)))
        hi = Vector((max(p.x for p in m_pts), max(p.y for p in m_pts), max(p.z for p in m_pts)))
        ctr = sum(m_pts, Vector((0.0, 0.0, 0.0))) / float(len(m_pts))
        avg_n = sum(m_nrms, Vector((0.0, 0.0, 0.0)))
        avg_n = avg_n.normalized() if avg_n.length > 1e-6 else Vector((0.0, 0.0, 1.0))

        # v4.6.5: Per-cluster local PCA via SVD (primary elongation axis + minor plane normal)
        pca_primary = (1.0, 0.0, 0.0)
        pca_minor = (avg_n.x, avg_n.y, avg_n.z)
        if len(m_pts) >= 4:
            arr = np.array([(p.x, p.y, p.z) for p in m_pts], dtype=np.float64)
            centered = arr - arr.mean(axis=0, keepdims=True)
            try:
                _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
                p0 = vt[0]
                p2 = vt[-1]
                n0 = float(np.linalg.norm(p0))
                n2 = float(np.linalg.norm(p2))
                if n0 > 1e-8:
                    p0 = p0 / n0
                    pca_primary = (float(p0[0]), float(p0[1]), float(p0[2]))
                if n2 > 1e-8:
                    p2 = p2 / n2
                    if float(np.dot(p2, (avg_n.x, avg_n.y, avg_n.z))) < 0.0:
                        p2 = -p2
                    pca_minor = (float(p2[0]), float(p2[1]), float(p2[2]))
            except Exception:
                pass

        frac = float(len(members)) / float(max(total_samples, 1))
        action = "SLIDING_CORE" if frac <= 0.12 else ("ANGLED_CUT" if frac <= 0.28 else "LOCAL_SPLIT")
        clusters.append(UndercutCluster(
            cluster_id=f"undercut_cluster_{c_seq:02d}",
            center=(ctr.x, ctr.y, ctr.z),
            bbox_min=(lo.x, lo.y, lo.z),
            bbox_max=(hi.x, hi.y, hi.z),
            sample_count=len(members),
            fraction_of_model=frac,
            recommended_action=action,
            avg_normal=(avg_n.x, avg_n.y, avg_n.z),
            pca_primary_axis=pca_primary,
            pca_normal_axis=pca_minor,
        ))
        c_seq += 1

    clusters.sort(key=lambda c: c.sample_count, reverse=True)
    return clusters[:12]


def analyze_directional_accessibility(
    obj: Any,
    *,
    pca_axes: Optional[List[Tuple[float, float, float]]] = None,
    n_fibonacci: int = 48,
    max_samples: int = 800,
    draft_deg: float = 1.0,
) -> AccessibilityReport:
    """Compute true multi-directional ray-occlusion + normal accessibility and undercut clusters."""
    if obj is None or getattr(obj, "type", None) != "MESH" or getattr(obj, "data", None) is None or len(obj.data.polygons) == 0:
        return AccessibilityReport(
            model_name=getattr(obj, "name", "NONE"),
            directions_tested=0,
            samples_tested=0,
            best_pull_axis=(0.0, 0.0, 1.0),
            best_cardinal_axis="Z",
            best_locked_ratio=1.0,
            best_occlusion_only_ratio=0.0,
            cardinal_locked_ratios={"X": 1.0, "Y": 1.0, "Z": 1.0},
            recommended_min_parts=2,
            summary_tr="Geçersiz veya boş mesh.",
        )

    # v4.6.5: Dual-tier proxy for >120k-face STLs (5-10x faster, shared cached BVH below threshold)
    proxy = mesh_proxy_engine.get_analysis_proxy(obj)
    if proxy is None or proxy.bvh is None or len(proxy.tri_centers) == 0:
        return AccessibilityReport(
            model_name=obj.name,
            directions_tested=0,
            samples_tested=0,
            best_pull_axis=(0.0, 0.0, 1.0),
            best_cardinal_axis="Z",
            best_locked_ratio=1.0,
            best_occlusion_only_ratio=0.0,
            cardinal_locked_ratios={"X": 1.0, "Y": 1.0, "Z": 1.0},
            recommended_min_parts=2,
            summary_tr="Geçersiz veya boş analiz proxy'si.",
        )

    w_centers = proxy.tri_centers
    w_normals = proxy.tri_normals
    n_f = len(w_centers)
    bvh = proxy.bvh

    # Deterministic strided sampling (preserves uniform coverage across any mesh size)
    step = max(1, n_f // max(100, int(max_samples)))
    s_centers = [Vector((float(c[0]), float(c[1]), float(c[2]))) for c in w_centers[::step]]
    s_normals = [Vector((float(n[0]), float(n[1]), float(n[2]))) for n in w_normals[::step]]
    n_s = len(s_centers)

    bmin = w_centers.min(axis=0)
    bmax = w_centers.max(axis=0)
    diag = max(float(np.linalg.norm(bmax - bmin)), 1.0)
    ray_eps = max(diag * 1e-4, 0.02)
    sin_draft = math.sin(math.radians(float(draft_deg)))

    directions = generate_hemisphere_directions(pca_axes=pca_axes, n_fibonacci=n_fibonacci)

    def _eval_axis(d: Vector) -> Tuple[float, float, List[int]]:
        """Return (locked_ratio, occlusion_only_ratio, locked_indices) for 2-part pull along ±d."""
        locked_idx: List[int] = []
        occ_only = 0
        for i in range(n_s):
            c = s_centers[i]
            n = s_normals[i]
            dot_p = n.dot(d)
            # Check +d visibility (face can belong to +d mold half)
            pos_norm_ok = (dot_p >= -sin_draft)
            pos_vis = False
            if pos_norm_ok:
                hit_loc, _hn, _hi, _hd = bvh.ray_cast(c + n * ray_eps + d * ray_eps, d)
                pos_vis = (hit_loc is None)
            # Check -d visibility (face can belong to -d mold half)
            neg_norm_ok = ((-dot_p) >= -sin_draft)
            neg_vis = False
            if neg_norm_ok:
                hit_loc, _hn, _hi, _hd = bvh.ray_cast(c + n * ray_eps - d * ray_eps, -d)
                neg_vis = (hit_loc is None)

            if not (pos_vis or neg_vis):
                locked_idx.append(i)
                if pos_norm_ok or neg_norm_ok:
                    occ_only += 1
        return float(len(locked_idx)) / float(max(n_s, 1)), float(occ_only) / float(max(n_s, 1)), locked_idx

    best_d = directions[0]
    best_locked = 2.0
    best_occ_only = 0.0
    best_locked_idx: List[int] = []
    cardinal_ratios: Dict[str, float] = {}
    cardinal_map = [(0, "X"), (1, "Y"), (2, "Z")]

    for idx_d, d in enumerate(directions):
        l_ratio, occ_ratio, l_idx = _eval_axis(d)
        if idx_d < 3:
            cardinal_ratios[cardinal_map[idx_d][1]] = l_ratio
        if l_ratio < best_locked - 1e-6:
            best_locked = l_ratio
            best_occ_only = occ_ratio
            best_d = d
            best_locked_idx = l_idx

    best_card = min(("X", "Y", "Z"), key=lambda k: (round(cardinal_ratios.get(k, 1.0), 4), k))

    locked_pts = [s_centers[i] for i in best_locked_idx]
    locked_nrms = [s_normals[i] for i in best_locked_idx]
    clusters = _cluster_locked_points(locked_pts, locked_nrms, n_s, radius_mm=max(diag * 0.09, 3.0))

    has_curved_lock = (best_occ_only >= 0.04) or (best_locked >= 0.12)
    if best_locked <= 0.03:
        rec_parts = 2
    elif best_locked <= 0.12 and len(clusters) <= 2:
        rec_parts = 4
    elif len(clusters) <= 4:
        rec_parts = 6
    else:
        rec_parts = min(24, 4 + len(clusters) * 2)

    summary = (
        f"Çok yönlü ışın erişilebilirlik ({len(directions)} yön, {n_s} örnek): "
        f"En iyi kilit oranı=%{best_locked * 100:.1f} (yalnızca ışın engeli=%{best_occ_only * 100:.1f}), "
        f"{len(clusters)} kilit kümesi, önerilen min parça={rec_parts}."
    )
    return AccessibilityReport(
        model_name=obj.name,
        directions_tested=len(directions),
        samples_tested=n_s,
        best_pull_axis=(best_d.x, best_d.y, best_d.z),
        best_cardinal_axis=best_card,
        best_locked_ratio=best_locked,
        best_occlusion_only_ratio=best_occ_only,
        cardinal_locked_ratios=cardinal_ratios,
        clusters=clusters,
        recommended_min_parts=rec_parts,
        has_curved_internal_lock=has_curved_lock,
        summary_tr=summary,
    )


def analyze_easy_hard_zones(
    obj: Any,
    *,
    n_fibonacci: int = 24,
    max_samples: int = 600,
) -> Dict[str, Any]:
    """v4.5.0 Zonal Demold Segmentation:
    Separates the model into:
      - EASY DEMOLD ZONE (large intact mold blocks, minimal parting lines)
      - HARD / LOCKED ZONES (spatial UndercutCluster bounding boxes needing targeted local cuts)
    Returns exact zonal cut planes ONLY for the hard zones so easy regions stay large and strong!
    """
    acc = analyze_directional_accessibility(obj, n_fibonacci=n_fibonacci, max_samples=max_samples)
    easy_pct = round(max(0.0, (1.0 - acc.best_locked_ratio) * 100.0), 1)
    hard_pct = round(min(100.0, acc.best_locked_ratio * 100.0), 1)
    pull_v = Vector(acc.best_pull_axis).normalized()

    hard_zones: List[Dict[str, Any]] = []
    for cl in acc.clusters:
        lo = Vector(cl.bbox_min)
        hi = Vector(cl.bbox_max)
        sz = hi - lo
        # Local cut plane perpendicular to cluster's dominant undercut normal (or perpendicular to pull axis)
        n_cl = Vector(cl.avg_normal)
        if n_cl.length < 1e-4 or abs(n_cl.dot(pull_v)) > 0.92:
            dom = max(range(3), key=lambda k: sz[k])
            n_cl = Vector((1.0 if dom == 0 else 0.0, 1.0 if dom == 1 else 0.0, 1.0 if dom == 2 else 0.0))
        else:
            n_cl = n_cl.normalized()
        hard_zones.append({
            "zone_id": cl.cluster_id,
            "center": [round(x, 2) for x in cl.center],
            "bbox_min": [round(x, 2) for x in cl.bbox_min],
            "bbox_max": [round(x, 2) for x in cl.bbox_max],
            "size_mm": [round(sz.x, 1), round(sz.y, 1), round(sz.z, 1)],
            "fraction_pct": round(cl.fraction_of_model * 100.0, 1),
            "recommended_action": cl.recommended_action,
            "cut_normal": [round(n_cl.x, 4), round(n_cl.y, 4), round(n_cl.z, 4)],
            "pca_primary_axis": [round(x, 4) for x in cl.pca_primary_axis],
            "pca_normal_axis": [round(x, 4) for x in cl.pca_normal_axis],
        })

    if not hard_zones:
        summary_tr = f"Bölge Analizi: Kolay çıkan bölge=%{easy_pct} (tüm model büyük blok halinde çıkabilir, lokal kesim gerekmez)."
    else:
        summary_tr = (
            f"Bölge Analizi: Kolay çıkan bölge=%{easy_pct} (büyük blok korunur) | "
            f"Kilitli zor bölge=%{hard_pct} ({len(hard_zones)} lokal kesim bölgesi tespit edildi)."
        )
    return {
        "ok": True,
        "model_name": acc.model_name,
        "best_pull_axis": list(acc.best_pull_axis),
        "best_cardinal_axis": acc.best_cardinal_axis,
        "easy_zone_pct": easy_pct,
        "hard_zone_pct": hard_pct,
        "hard_zone_count": len(hard_zones),
        "hard_zones": hard_zones,
        "recommended_min_parts": acc.recommended_min_parts,
        "summary_tr": summary_tr,
    }
