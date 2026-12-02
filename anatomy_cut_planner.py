# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""EasyMold v7.1.0 – Memory-Bounded Anatomical Cross-Section Neck & Cut-Candidate Planner.

Adapted and empirically refined from the v7.1 prototype (`easymold_v7_1_anatomy_cut_planner.py`).
Strictly ANALYSIS-ONLY:
  - Never cuts meshes, creates Blender objects, modifies source geometry, or marks a mold ready.
  - Samples evaluated mesh polygon centers in world space with bounded memory (`to_mesh_clear()`
    guaranteed in `finally`), protected by `ExecutionGuard`.
  - Empirical v7.1 fix over initial prototype:
      1. Tests PCA axes + world axes + oblique 45-deg PCA diagonal axes (`max_directions=12`)
         so models aligned with world axes (such as `KARTAAAL(2)`) are NOT collapsed to 3 cardinal axes!
      2. Computes local cross-section spread around EACH slice's own local centroid (plus radial
         quantile), so swept/curved appendages (e.g. swept-back wings) expose genuine root valleys
         instead of getting masked by global centroid offset!
  - Every returned candidate is labeled `CANDIDATE_ONLY` and MUST be tested by real finite Boolean,
    manifold, child-demoldability, and full-resolution QA before entering any mold.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import bpy
import numpy as np

from . import memory_manager as mm

ENGINE_VERSION = "7.1.0"


@dataclass(frozen=True)
class CutCandidate:
    candidate_id: str
    origin: Tuple[float, float, float]
    normal: Tuple[float, float, float]
    axis_source: str
    normalized_position: float
    valley_ratio: float
    confidence: float
    left_support: int
    right_support: int
    local_span_mm: float = 0.0
    label: str = "CROSS_SECTION_NECK_HYPOTHESIS"
    status: str = "CANDIDATE_ONLY"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["origin"] = [round(float(v), 5) for v in self.origin]
        d["normal"] = [round(float(v), 6) for v in self.normal]
        d["normalized_position"] = round(float(self.normalized_position), 4)
        d["valley_ratio"] = round(float(self.valley_ratio), 4)
        d["confidence"] = round(float(self.confidence), 3)
        d["local_span_mm"] = round(float(self.local_span_mm), 2)
        return d


def _unit(v: np.ndarray) -> Optional[np.ndarray]:
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n < 1e-10:
        return None
    out = v / n
    for value in out:
        if abs(float(value)) > 1e-8:
            if value < 0:
                out = -out
            break
    return out


def _sample_world_face_centers(
    source: Any,
    *,
    max_samples: int,
    context: Any,
    guard: Any,
) -> Tuple[np.ndarray, int, int]:
    """Sample evaluated face centers with bounded memory; always frees evaluated mesh."""
    if source is None or getattr(source, "type", None) != "MESH":
        raise ValueError("Kaynak nesne MESH olmalı.")

    eval_obj = None
    eval_mesh = None
    use_eval = False
    try:
        if context is not None:
            depsgraph = context.evaluated_depsgraph_get()
            eval_obj = source.evaluated_get(depsgraph)
            eval_mesh = eval_obj.to_mesh(preserve_all_data_layers=False, depsgraph=depsgraph)
            if eval_mesh is not None and len(eval_mesh.polygons) > 0:
                use_eval = True
    except Exception:
        eval_obj = None
        eval_mesh = None
        use_eval = False

    try:
        mesh = eval_mesh if use_eval else source.data
        n_faces = int(len(mesh.polygons))
        if n_faces < 4:
            raise ValueError("Analiz için yeterli yüz bulunamadı.")

        n_samples = min(n_faces, max(256, int(max_samples)))
        stride = max(1, int(math.ceil(n_faces / float(n_samples))))
        count = int(math.ceil(n_faces / float(stride)))
        points = np.empty((count, 3), dtype=np.float64)

        world = mm.true_matrix_world(source)
        mat = np.asarray([[float(world[r][c]) for c in range(4)] for r in range(4)], dtype=np.float64)
        linear = mat[:3, :3]
        translation = mat[:3, 3]

        # Vectorized fast path when face count <= 250k; strided loop when huge to keep RAM tiny
        if n_faces <= 250000:
            all_c = np.empty(n_faces * 3, dtype=np.float64)
            mesh.polygons.foreach_get("center", all_c)
            all_c = all_c.reshape(-1, 3)[::stride]
            points = all_c @ linear.T + translation
            k = len(points)
        else:
            k = 0
            for face_index in range(0, n_faces, stride):
                center = mesh.polygons[face_index].center
                local = np.array((float(center.x), float(center.y), float(center.z)), dtype=np.float64)
                points[k] = linear @ local + translation
                k += 1
                if (k % 2048) == 0:
                    guard.tick("sample_face_centers")
            points = points[:k]

        if k < 24:
            raise ValueError("Yeterli sayıda örnek yüz merkezi alınamadı.")
        finite = np.isfinite(points).all(axis=1)
        points = points[finite]
        if len(points) < 24:
            raise ValueError("Geometri örneklerinde geçersiz koordinatlar var.")
        return points, n_faces, int(len(points))
    finally:
        if eval_obj is not None and eval_mesh is not None:
            try:
                eval_obj.to_mesh_clear()
            except Exception:
                pass


def _candidate_axes(points: np.ndarray, max_directions: int) -> List[Tuple[str, np.ndarray]]:
    """Build deterministic PCA + oblique PCA diagonals + world axes, de-duplicated by plane normal."""
    center = points.mean(axis=0)
    centered = points - center
    covariance = (centered.T @ centered) / max(1, len(points))
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]

    pca_axes: List[np.ndarray] = []
    raw: List[Tuple[str, np.ndarray]] = []
    for i, idx in enumerate(order):
        axis = _unit(vectors[:, idx])
        if axis is not None:
            pca_axes.append(axis)
            raw.append((f"PCA{i + 1}", axis))

    # v7.1 Oblique free-angle axes (combinations of PCA axes — discovers tilted wing/limb necks!)
    if len(pca_axes) == 3:
        p1, p2, p3 = pca_axes
        oblique_defs = (
            ("OBLIQUE_P1_P2_POS", p1 + 0.55 * p2),
            ("OBLIQUE_P1_P2_NEG", p1 - 0.55 * p2),
            ("OBLIQUE_P1_P3_POS", p1 + 0.45 * p3),
            ("OBLIQUE_P1_P3_NEG", p1 - 0.45 * p3),
            ("OBLIQUE_P2_P3_POS", p2 + 0.45 * p3),
            ("OBLIQUE_P2_P3_NEG", p2 - 0.45 * p3),
        )
        for label, vec in oblique_defs:
            ax = _unit(vec)
            if ax is not None:
                raw.append((label, ax))

    for label, axis in (
        ("WORLD_X", np.array((1.0, 0.0, 0.0))),
        ("WORLD_Y", np.array((0.0, 1.0, 0.0))),
        ("WORLD_Z", np.array((0.0, 0.0, 1.0))),
    ):
        raw.append((label, axis))

    unique: List[Tuple[str, np.ndarray]] = []
    for label, axis in raw:
        if all(abs(float(np.dot(axis, existing))) < 0.985 for _, existing in unique):
            unique.append((label, axis))
        if len(unique) >= max(3, int(max_directions)):
            break
    return unique


def _profile_for_axis(
    points: np.ndarray,
    center: np.ndarray,
    axis: np.ndarray,
    *,
    bins: int,
    min_bin_samples: int,
    guard: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return `(bin_centers, smoothed_local_spread, bin_centroids, counts, lo, hi)`.

    Measures cross-section spread around EACH slice's own local centroid (plus slice sample density),
    so swept/curved limbs (like eagle wings sweeping upward/backward) still reveal true neck valleys!
    """
    rel = points - center
    projection = rel @ axis

    lo = float(np.quantile(projection, 0.02))
    hi = float(np.quantile(projection, 0.98))
    span = hi - lo
    if not math.isfinite(span) or span <= 1e-6:
        raise ValueError("Aday eksende yeterli geometrik açıklık yok.")

    nb = max(16, int(bins))
    ids = np.floor((projection - lo) * (nb / span)).astype(np.int32)
    np.clip(ids, 0, nb - 1, out=ids)
    counts = np.bincount(ids, minlength=nb).astype(np.int32, copy=False)
    profile = np.full(nb, np.nan, dtype=np.float64)
    bin_centroids = np.zeros((nb, 3), dtype=np.float64)

    for bi in range(nb):
        if counts[bi] >= min_bin_samples:
            bpts = points[ids == bi]
            bctr = bpts.mean(axis=0)
            bin_centroids[bi] = bctr
            # Perpendicular offsets around THIS slice's local centroid!
            d = bpts - bctr
            d_perp = d - np.outer(d @ axis, axis)
            local_rad = np.linalg.norm(d_perp, axis=1)
            if len(local_rad):
                # Combine 70th-percentile local cross-section radius with sqrt(density) proxy
                profile[bi] = float(np.percentile(local_rad, 70.0))
        if (bi % 16) == 0:
            guard.tick("cross_section_profile")

    valid = np.isfinite(profile)
    if int(valid.sum()) < max(8, nb // 3):
        raise ValueError("Kesit profili yeterli örnek yoğunluğuna sahip değil.")

    x = np.arange(nb, dtype=np.float64)
    profile = np.interp(x, x[valid], profile[valid])
    for ax_i in range(3):
        bin_centroids[:, ax_i] = np.interp(x, x[valid], bin_centroids[valid, ax_i])

    kernel = np.array((1.0, 2.0, 3.0, 2.0, 1.0), dtype=np.float64)
    kernel /= kernel.sum()
    smoothed = np.convolve(profile, kernel, mode="same")
    bin_centers = lo + (np.arange(nb, dtype=np.float64) + 0.5) * (span / nb)
    return bin_centers, smoothed, bin_centroids, counts, lo, hi


def _find_valleys(
    points: np.ndarray,
    center: np.ndarray,
    axis: np.ndarray,
    axis_label: str,
    *,
    bins: int,
    min_bin_samples: int,
    min_valley_ratio: float,
    min_side_fraction: float,
    guard: Any,
) -> List[CutCandidate]:
    bin_centers, profile, bin_centroids, counts, lo, hi = _profile_for_axis(
        points, center, axis, bins=bins, min_bin_samples=min_bin_samples, guard=guard
    )
    n = len(profile)
    total = max(1, int(counts.sum()))
    results: List[CutCandidate] = []

    start = max(4, int(n * 0.12))
    stop = min(n - 4, int(n * 0.88))
    for i in range(start, stop):
        if not (profile[i] <= profile[i - 1] and profile[i] < profile[i + 1]):
            continue
        left = profile[max(0, i - 5):i - 1]
        right = profile[i + 2:min(n, i + 6)]
        if len(left) < 2 or len(right) < 2:
            continue
        baseline = 0.5 * (float(np.max(left)) + float(np.max(right)))
        if baseline <= 1e-6:
            continue
        ratio = float(profile[i] / baseline)
        if ratio > float(min_valley_ratio):
            continue

        left_count = int(counts[:i].sum())
        right_count = int(counts[i + 1:].sum())
        if min(left_count, right_count) < total * float(min_side_fraction):
            continue

        position = float(bin_centers[i])
        norm_pos = (position - lo) / max(hi - lo, 1e-8)
        # Anchor cut origin at the slice's TRUE local centroid (not the global centroid offset!)
        origin = bin_centroids[i]
        depth_score = max(0.0, min(1.0, (1.0 - ratio) / 0.35))
        support_score = min(1.0, min(left_count, right_count) / max(total * 0.18, 1.0))
        confidence = depth_score * (0.55 + 0.45 * support_score)
        results.append(CutCandidate(
            candidate_id=f"{axis_label}_NECK_{i:02d}",
            origin=tuple(float(x) for x in origin),
            normal=tuple(float(x) for x in axis),
            axis_source=axis_label,
            normalized_position=float(norm_pos),
            valley_ratio=ratio,
            confidence=confidence,
            left_support=left_count,
            right_support=right_count,
            local_span_mm=float(profile[i] * 2.0),
        ))
    return results


def plan_anatomy_guided_cut_candidates(
    source: Any,
    *,
    context: Any = None,
    max_samples: int = 24000,
    max_directions: int = 12,
    bins: int = 48,
    min_valley_ratio: float = 0.86,
    min_side_fraction: float = 0.06,
    min_bin_samples: int = 8,
    max_candidates: int = 12,
    max_seconds: float = 30.0,
    soft_rss_mb: float = 2500.0,
    hard_rss_mb: float = 4200.0,
) -> Dict[str, Any]:
    """Return bounded, geometry-derived cross-section neck candidate planes without changing the scene.

    Strictly analysis-only (`status="CANDIDATE_ONLY"`). Every candidate must still pass real
    Boolean, manifold, child-demoldability, and full-resolution QA before being accepted.
    """
    t0 = time.perf_counter()
    guard = mm.ExecutionGuard(
        label="EasyMold v7.1 anatomy cut proposal",
        max_seconds=max_seconds,
        max_iterations=max(64, int(max_directions) * 16),
        soft_rss_mb=soft_rss_mb,
        hard_rss_mb=hard_rss_mb,
    )
    try:
        points, source_face_count, sample_count = _sample_world_face_centers(
            source,
            max_samples=max_samples,
            context=context if context is not None else bpy.context,
            guard=guard,
        )
        center = points.mean(axis=0)
        axes = _candidate_axes(points, max_directions=max_directions)
        candidates: List[CutCandidate] = []
        for label, axis in axes:
            guard.tick(f"axis_{label}")
            try:
                candidates.extend(_find_valleys(
                    points,
                    center,
                    axis,
                    label,
                    bins=bins,
                    min_bin_samples=max(4, int(min_bin_samples)),
                    min_valley_ratio=float(min_valley_ratio),
                    min_side_fraction=float(min_side_fraction),
                    guard=guard,
                ))
            except ValueError:
                continue

        candidates.sort(key=lambda c: (-c.confidence, c.valley_ratio, c.candidate_id))
        selected: List[CutCandidate] = []
        for candidate in candidates:
            nvec = np.asarray(candidate.normal, dtype=np.float64)
            org = np.asarray(candidate.origin, dtype=np.float64)
            duplicate = False
            for prior in selected:
                pvec = np.asarray(prior.normal, dtype=np.float64)
                porg = np.asarray(prior.origin, dtype=np.float64)
                if abs(float(np.dot(nvec, pvec))) > 0.97:
                    dist = abs(float(np.dot(org - porg, nvec)))
                    if dist < 3.0:
                        duplicate = True
                        break
            if not duplicate:
                selected.append(candidate)
            if len(selected) >= max(1, int(max_candidates)):
                break

        return {
            "ok": True,
            "status": "CANDIDATES_FOUND" if selected else "NO_CONFIDENT_NECKS",
            "engine_version": ENGINE_VERSION,
            "source_name": getattr(source, "name", "UNKNOWN"),
            "source_face_count": source_face_count,
            "sample_count": sample_count,
            "directions_tested": len(axes),
            "candidate_count": len(selected),
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "memory": mm.get_system_memory_info(),
            "candidates": [c.to_dict() for c in selected],
            "limitations": [
                "Bunlar yalnızca kesit-boyun hipotezleridir; anatomik etiket veya doğrulanmış ayırma yüzeyi değildir.",
                "Her aday gerçek sonlu/yerel Boolean, manifold, çocuk parça sökümü ve tam çözünürlüklü QA testinden geçmelidir.",
                "Dijital sonuç fiziksel baskı/döküm doğrulaması yerine geçmez.",
            ],
            "warning": "Bu modül geometriyi değiştirmez ve tek başına üretime hazır kalıp üretmez.",
        }
    except mm.ExecutionBudgetExceeded as exc:
        return {
            "ok": False,
            "status": "INCONCLUSIVE_BUDGET_LIMIT",
            "engine_version": ENGINE_VERSION,
            "source_name": getattr(source, "name", "UNKNOWN"),
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "memory": mm.get_system_memory_info(),
            "candidates": [],
            "warning": str(exc),
        }
    except Exception as exc:
        return {
            "ok": False,
            "status": "ANALYSIS_ERROR",
            "engine_version": ENGINE_VERSION,
            "source_name": getattr(source, "name", "UNKNOWN"),
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "memory": mm.get_system_memory_info(),
            "candidates": [],
            "warning": f"{type(exc).__name__}: {exc}",
        }
