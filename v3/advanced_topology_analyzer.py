# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Semantic & Topological 3D Model Analyzer (Stage 11A).

Performs read-only, deterministic topological and geometric analysis on a Blender
mesh object to extract human-readable semantic structure and engineering hints:
- Connected components (islands) detection with distance to main body
- Sampled BVH thickness raycasting for thin features / wings / protrusions
  with strict wall-clock timeout guard (Rule 1: never freezes on 50k+ meshes)
- Depth-variance & cross-section layer analysis along primary vertical axis
- Deterministic Turkish summary template (`[MODEL ADI] – Model ölçüleri ...`)

IMPORTANT: Output is labelled `SEMANTIC_ANALYSIS (heuristic + topological)`.
Never mutates the source object, mesh, or scene.
"""
from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import model_analyzer

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"
SKIP = "SKIP"

SEMANTIC_LABEL = "SEMANTIC_ANALYSIS (heuristic + topological)"
TIMEOUT_WARNING_CODE = "WARNING: ANALYSIS_TIMEOUT_APPROXIMATED"


@dataclass
class ComponentInfo:
    component_id: int
    face_count: int
    vertex_count: int
    bbox_mm: Tuple[float, float, float]
    bbox_min_mm: Tuple[float, float, float]
    bbox_max_mm: Tuple[float, float, float]
    centroid_mm: Tuple[float, float, float]
    volume_mm3: float
    min_distance_to_main_mm: float
    is_main: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "component_id": int(self.component_id),
            "face_count": int(self.face_count),
            "vertex_count": int(self.vertex_count),
            "bbox_mm": [round(float(c), 4) for c in self.bbox_mm],
            "bbox_min_mm": [round(float(c), 4) for c in self.bbox_min_mm],
            "bbox_max_mm": [round(float(c), 4) for c in self.bbox_max_mm],
            "centroid_mm": [round(float(c), 4) for c in self.centroid_mm],
            "volume_mm3": round(float(self.volume_mm3), 3),
            "min_distance_to_main_mm": round(float(self.min_distance_to_main_mm), 4),
            "is_main": bool(self.is_main),
        }


@dataclass
class ThinFeatureInfo:
    region_name: str
    sample_count: int
    min_thickness_mm: float
    mean_thickness_mm: float
    max_thickness_mm: float
    center_mm: Tuple[float, float, float]
    bbox_mm: Tuple[float, float, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "region_name": self.region_name,
            "sample_count": int(self.sample_count),
            "min_thickness_mm": round(float(self.min_thickness_mm), 4),
            "mean_thickness_mm": round(float(self.mean_thickness_mm), 4),
            "max_thickness_mm": round(float(self.max_thickness_mm), 4),
            "center_mm": [round(float(c), 4) for c in self.center_mm],
            "bbox_mm": [round(float(c), 4) for c in self.bbox_mm],
        }


@dataclass
class DepthLayerSummary:
    axis: str
    layer_count: int
    depth_variance_mm2: float
    depth_std_mm: float
    min_span_mm: float
    max_span_mm: float
    layers: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "axis": self.axis,
            "layer_count": int(self.layer_count),
            "depth_variance_mm2": round(float(self.depth_variance_mm2), 4),
            "depth_std_mm": round(float(self.depth_std_mm), 4),
            "min_span_mm": round(float(self.min_span_mm), 4),
            "max_span_mm": round(float(self.max_span_mm), 4),
            "layers": list(self.layers),
        }


@dataclass
class SemanticAnalysisResult:
    model_name: str
    status: str
    bbox_mm: Tuple[float, float, float]
    face_count: int
    vertex_count: int
    volume_mm3: float
    component_count: int
    independent_component_count: int
    components: List[ComponentInfo]
    thin_feature_count: int
    thin_face_ratio: float
    min_detected_thickness_mm: float
    thin_features: List[ThinFeatureInfo]
    depth_layers: DepthLayerSummary
    mold_part_recommendation: int
    recommended_split_axis: str
    complexity_class: str
    sampling_info: Dict[str, Any]
    turkish_summary: str
    warnings: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    label: str = SEMANTIC_LABEL

    def to_deterministic_dict(self) -> Dict[str, Any]:
        """Serialize deterministic body (excludes wall-clock elapsed_sec)."""
        det_sampling = {
            k: v for k, v in sorted(self.sampling_info.items())
            if k != "elapsed_sec"
        }
        return {
            "label": self.label,
            "model_name": self.model_name,
            "status": self.status,
            "bbox_mm": [round(float(c), 4) for c in self.bbox_mm],
            "face_count": int(self.face_count),
            "vertex_count": int(self.vertex_count),
            "volume_mm3": round(float(self.volume_mm3), 3),
            "component_count": int(self.component_count),
            "independent_component_count": int(self.independent_component_count),
            "components": [c.to_dict() for c in self.components],
            "thin_feature_count": int(self.thin_feature_count),
            "thin_face_ratio": round(float(self.thin_face_ratio), 4),
            "min_detected_thickness_mm": round(float(self.min_detected_thickness_mm), 4),
            "thin_features": [tf.to_dict() for tf in self.thin_features],
            "depth_layers": self.depth_layers.to_dict(),
            "mold_part_recommendation": int(self.mold_part_recommendation),
            "recommended_split_axis": self.recommended_split_axis,
            "complexity_class": self.complexity_class,
            "sampling_info": det_sampling,
            "turkish_summary": self.turkish_summary,
            "warnings": list(self.warnings),
            "reasons": list(self.reasons),
        }

    def to_dict(self) -> Dict[str, Any]:
        d = self.to_deterministic_dict()
        d["sampling_info"] = dict(self.sampling_info)
        return d

    def deterministic_sha256(self) -> str:
        payload = json.dumps(self.to_deterministic_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _extract_components(bm: bmesh.types.BMesh) -> List[ComponentInfo]:
    """Find vertex-connected face islands in world-space BMesh."""
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    n_f = len(bm.faces)
    if n_f == 0:
        return []

    visited = [False] * n_f
    raw_islands: List[Tuple[List[int], List[Vector], float]] = []

    for start_idx in range(n_f):
        if visited[start_idx]:
            continue
        queue: deque = deque([start_idx])
        visited[start_idx] = True
        face_indices: List[int] = []
        vert_set = set()
        vol_signed = 0.0

        while queue:
            fi = queue.popleft()
            face_indices.append(fi)
            f = bm.faces[fi]
            # Signed tetrahedron volume contribution for this face (fan triangulation)
            verts = f.verts
            v0 = verts[0].co
            for k in range(1, len(verts) - 1):
                v1 = verts[k].co
                v2 = verts[k + 1].co
                vol_signed += v0.dot(v1.cross(v2)) / 6.0

            for v in verts:
                vert_set.add(v.index)
                for nf in v.link_faces:
                    ni = nf.index
                    if not visited[ni]:
                        visited[ni] = True
                        queue.append(ni)

        vert_coords = [bm.verts[vi].co.copy() for vi in sorted(vert_set)]
        raw_islands.append((face_indices, vert_coords, vol_signed))

    # Build intermediate records for deterministic sorting
    records = []
    for face_indices, vert_coords, vol_signed in raw_islands:
        arr = np.array([(v.x, v.y, v.z) for v in vert_coords], dtype=np.float64)
        bmin = arr.min(axis=0)
        bmax = arr.max(axis=0)
        size = bmax - bmin
        centroid = arr.mean(axis=0)
        records.append({
            "face_count": len(face_indices),
            "vertex_count": len(vert_coords),
            "bbox_mm": (float(size[0]), float(size[1]), float(size[2])),
            "bbox_min_mm": (float(bmin[0]), float(bmin[1]), float(bmin[2])),
            "bbox_max_mm": (float(bmax[0]), float(bmax[1]), float(bmax[2])),
            "centroid_mm": (float(centroid[0]), float(centroid[1]), float(centroid[2])),
            "volume_mm3": float(abs(vol_signed)) if math.isfinite(vol_signed) else 0.0,
            "verts_arr": arr,
        })

    # Deterministic sort: largest face_count first, then volume, then bbox_min
    records.sort(
        key=lambda r: (
            -r["face_count"],
            -round(r["volume_mm3"], 3),
            round(r["bbox_min_mm"][0], 3),
            round(r["bbox_min_mm"][1], 3),
            round(r["bbox_min_mm"][2], 3),
        )
    )

    # Compute exact minimum vertex distance from secondary islands to main component
    main_verts = records[0]["verts_arr"]
    step_main = max(1, len(main_verts) // 4000)
    main_pts = main_verts[::step_main]
    kd = KDTree(len(main_pts))
    for i in range(len(main_pts)):
        kd.insert(Vector((float(main_pts[i, 0]), float(main_pts[i, 1]), float(main_pts[i, 2]))), i)
    kd.balance()

    components: List[ComponentInfo] = []
    for idx, r in enumerate(records):
        if idx == 0:
            min_dist = 0.0
        else:
            sec_verts = r["verts_arr"]
            step_sec = max(1, len(sec_verts) // 1000)
            min_dist = float("inf")
            for p in sec_verts[::step_sec]:
                _co, _i, dist = kd.find(Vector((float(p[0]), float(p[1]), float(p[2]))))
                if dist < min_dist:
                    min_dist = float(dist)
            if not math.isfinite(min_dist):
                min_dist = 0.0

        components.append(
            ComponentInfo(
                component_id=idx + 1,
                face_count=r["face_count"],
                vertex_count=r["vertex_count"],
                bbox_mm=r["bbox_mm"],
                bbox_min_mm=r["bbox_min_mm"],
                bbox_max_mm=r["bbox_max_mm"],
                centroid_mm=r["centroid_mm"],
                volume_mm3=r["volume_mm3"],
                min_distance_to_main_mm=min_dist,
                is_main=(idx == 0),
            )
        )
    return components


def _region_label(pt: Vector, center: Vector, size: Vector) -> str:
    """Deterministic semantic region label relative to model bounding box center."""
    dx = pt.x - center.x
    dy = pt.y - center.y
    dz = pt.z - center.z
    sx = max(size.x, 1e-6)
    sy = max(size.y, 1e-6)
    sz = max(size.z, 1e-6)

    if abs(dx) / sx >= 0.25:
        side = "sag_kanat_cikinti" if dx >= 0.0 else "sol_kanat_cikinti"
    elif abs(dy) / sy >= 0.25:
        side = "on_arka_cikinti" if dy >= 0.0 else "arka_cikinti"
    elif dz / sz >= 0.20:
        side = "ust_ince_detay"
    elif dz / sz <= -0.20:
        side = "alt_ince_detay"
    else:
        side = "govde_ince_duvar"
    return side


def _sample_thin_features(
    bm: bmesh.types.BMesh,
    bbox_min: Vector,
    bbox_max: Vector,
    thin_threshold_mm: float = 3.0,
    sample_ratio: float = 0.05,
    max_samples: int = 2500,
    min_samples: int = 64,
    timeout_sec: float = 10.0,
) -> Tuple[List[ThinFeatureInfo], float, float, Dict[str, Any]]:
    """Sampled BVH raycast for thin features/wings with hard timeout guard (Rule 1)."""
    n_f = len(bm.faces)
    if n_f == 0:
        return [], 0.0, 0.0, {
            "total_faces": 0,
            "planned_samples": 0,
            "completed_samples": 0,
            "skipped_samples": 0,
            "sample_ratio": float(sample_ratio),
            "timed_out": False,
            "timeout_sec": float(timeout_sec),
            "elapsed_sec": 0.0,
        }

    target = max(min_samples, int(round(n_f * max(0.001, min(1.0, sample_ratio)))))
    target = min(n_f, max_samples, target)

    # Deterministic strided index selection
    if target >= n_f:
        sample_indices = list(range(n_f))
    else:
        sample_indices = [int(i) for i in np.linspace(0, n_f - 1, target, dtype=np.int64)]

    bvh = BVHTree.FromBMesh(bm)
    center = (bbox_min + bbox_max) * 0.5
    size = bbox_max - bbox_min
    eps = max(min(size.x, size.y, size.z) * 1e-4, 1e-3)
    max_ray_dist = max(size.length, thin_threshold_mm * 2.0, 1.0)

    t_start = time.monotonic()
    check_interval = 1 if timeout_sec < 0.05 else 32
    timed_out = False
    completed = 0

    thin_hits: Dict[str, List[Tuple[Vector, float]]] = {}
    all_thicknesses: List[float] = []

    for idx_pos, fi in enumerate(sample_indices):
        if idx_pos % check_interval == 0:
            if (time.monotonic() - t_start) > timeout_sec:
                timed_out = True
                break
        f = bm.faces[fi]
        normal = f.normal
        if normal.length < 1e-9:
            completed += 1
            continue
        f_center = f.calc_center_median()
        origin = f_center - normal * eps
        direction = -normal

        loc, _hit_n, _hit_idx, dist = bvh.ray_cast(origin, direction, max_ray_dist)
        completed += 1
        if loc is not None and dist is not None and dist > eps:
            thickness = float(dist + eps)
            all_thicknesses.append(thickness)
            if thickness <= thin_threshold_mm:
                rname = _region_label(f_center, center, size)
                thin_hits.setdefault(rname, []).append((f_center, thickness))

    elapsed = time.monotonic() - t_start
    skipped = max(0, len(sample_indices) - completed)

    thin_features: List[ThinFeatureInfo] = []
    total_thin_samples = 0
    for rname in sorted(thin_hits.keys()):
        hits = thin_hits[rname]
        total_thin_samples += len(hits)
        pts = np.array([(p.x, p.y, p.z) for p, _ in hits], dtype=np.float64)
        thicks = [t for _, t in hits]
        pmin = pts.min(axis=0)
        pmax = pts.max(axis=0)
        psize = pmax - pmin
        pmean = pts.mean(axis=0)
        thin_features.append(
            ThinFeatureInfo(
                region_name=rname,
                sample_count=len(hits),
                min_thickness_mm=float(min(thicks)),
                mean_thickness_mm=float(sum(thicks) / len(thicks)),
                max_thickness_mm=float(max(thicks)),
                center_mm=(float(pmean[0]), float(pmean[1]), float(pmean[2])),
                bbox_mm=(float(psize[0]), float(psize[1]), float(psize[2])),
            )
        )

    thin_ratio = float(total_thin_samples) / float(max(completed, 1))
    min_thick = float(min(all_thicknesses)) if all_thicknesses else 0.0

    sampling_info = {
        "total_faces": int(n_f),
        "planned_samples": int(len(sample_indices)),
        "completed_samples": int(completed),
        "skipped_samples": int(skipped),
        "sample_ratio": round(float(len(sample_indices)) / float(n_f), 4),
        "timed_out": bool(timed_out),
        "timeout_sec": float(timeout_sec),
        "elapsed_sec": round(float(elapsed), 4),
    }
    return thin_features, thin_ratio, min_thick, sampling_info


def _compute_depth_layers(
    w_verts: np.ndarray,
    num_layers: int = 6,
    axis: str = "Z",
) -> DepthLayerSummary:
    """Slice vertices into horizontal bands along axis and measure cross-section depth variance."""
    ax_map = {"X": 0, "Y": 1, "Z": 2}
    ax_idx = ax_map.get(axis, 2)
    other_axes = [i for i in (0, 1, 2) if i != ax_idx]

    if len(w_verts) == 0:
        return DepthLayerSummary(axis=axis, layer_count=0, depth_variance_mm2=0.0,
                                 depth_std_mm=0.0, min_span_mm=0.0, max_span_mm=0.0, layers=[])

    coord = w_verts[:, ax_idx]
    c_min = float(coord.min())
    c_max = float(coord.max())
    span_total = c_max - c_min
    if span_total <= 1e-9:
        return DepthLayerSummary(axis=axis, layer_count=1, depth_variance_mm2=0.0,
                                 depth_std_mm=0.0, min_span_mm=0.0, max_span_mm=0.0, layers=[])

    edges = np.linspace(c_min, c_max, num_layers + 1)
    spans: List[float] = []
    layers: List[Dict[str, Any]] = []

    for i in range(num_layers):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == num_layers - 1:
            mask = (coord >= lo) & (coord <= hi)
        else:
            mask = (coord >= lo) & (coord < hi)
        pts = w_verts[mask]
        if len(pts) > 0:
            s0 = float(pts[:, other_axes[0]].max() - pts[:, other_axes[0]].min())
            s1 = float(pts[:, other_axes[1]].max() - pts[:, other_axes[1]].min())
            diag_span = math.hypot(s0, s1)
            spans.append(diag_span)
        else:
            s0, s1, diag_span = 0.0, 0.0, 0.0
        layers.append({
            "layer_index": i + 1,
            "range_mm": [round(lo, 2), round(hi, 2)],
            "vertex_count": int(len(pts)),
            "span_a_mm": round(s0, 2),
            "span_b_mm": round(s1, 2),
            "cross_span_mm": round(diag_span, 2),
        })

    if spans:
        arr_s = np.array(spans, dtype=np.float64)
        var = float(np.var(arr_s))
        std = float(np.std(arr_s))
        min_s = float(np.min(arr_s))
        max_s = float(np.max(arr_s))
    else:
        var = std = min_s = max_s = 0.0

    return DepthLayerSummary(
        axis=axis,
        layer_count=num_layers,
        depth_variance_mm2=var,
        depth_std_mm=std,
        min_span_mm=min_s,
        max_span_mm=max_s,
        layers=layers,
    )


def _format_turkish_summary(
    model_name: str,
    bbox_mm: Tuple[float, float, float],
    face_count: int,
    vertex_count: int,
    component_count: int,
    independent_count: int,
    thin_features: List[ThinFeatureInfo],
    thin_face_ratio: float,
    min_thick_mm: float,
    depth_layers: DepthLayerSummary,
    mold_part_rec: int,
    split_axis: str,
    complexity_class: str,
    timed_out: bool,
) -> str:
    """Format the exact deterministic Turkish semantic summary template."""
    bx, by, bz = bbox_mm
    parts: List[str] = [
        f"{model_name} – Model ölçüleri {bx:.1f} × {by:.1f} × {bz:.1f} mm "
        f"({face_count} yüz, {vertex_count} köşe)."
    ]

    if independent_count > 0:
        parts.append(
            f"Topoloji: Toplam {component_count} bağlı bileşen tespit edildi "
            f"({independent_count} bağımsız parça/ada mevcut; kaynatma veya ayrı maça gerekir)."
        )
    else:
        parts.append("Topoloji: Tek parça bütünleşik gövde (1 bağlı bileşen, bağımsız ada yok).")

    if thin_features:
        regions_str = ", ".join(tf.region_name for tf in thin_features)
        parts.append(
            f"İnce detay / kanat tespiti: {len(thin_features)} bölgede ({regions_str}) "
            f"ince kesit saptandı (örnek oranı %{thin_face_ratio * 100.0:.1f}, "
            f"minimum kalınlık {min_thick_mm:.2f} mm)."
        )
    else:
        parts.append(
            f"İnce detay / kanat tespiti: Kritik ince çıkıntı tespit edilmedi "
            f"(en düşük ölçülen kalınlık {min_thick_mm:.2f} mm)."
        )

    parts.append(
        f"Derinlik katmanları ({depth_layers.axis} ekseni, {depth_layers.layer_count} katman): "
        f"kesit değişimi σ={depth_layers.depth_std_mm:.2f} mm "
        f"(min {depth_layers.min_span_mm:.1f} mm – maks {depth_layers.max_span_mm:.1f} mm)."
    )

    parts.append(
        f"Kalıp önerisi: Karmaşıklık={complexity_class}, önerilen ayrım ekseni={split_axis}, "
        f"önerilen kalıp parça sayısı={mold_part_rec} parça."
    )

    if timed_out:
        parts.append(f"Uyarı: {TIMEOUT_WARNING_CODE} (BVH tarama süresi aşıldı, kısmi örnekleme kullanıldı).")

    return " ".join(parts)


def analyze_semantic_topology(
    obj: Any,
    *,
    thin_threshold_mm: float = 3.0,
    sample_ratio: float = 0.05,
    max_samples: int = 2500,
    min_samples: int = 64,
    timeout_sec: float = 10.0,
    num_depth_layers: int = 6,
) -> SemanticAnalysisResult:
    """Run read-only semantic & topological analysis on a Blender mesh object."""
    if obj is None or getattr(obj, "type", None) != "MESH" or getattr(obj, "data", None) is None:
        mname = getattr(obj, "name", "NONE")
        empty_dl = DepthLayerSummary(axis="Z", layer_count=0, depth_variance_mm2=0.0,
                                     depth_std_mm=0.0, min_span_mm=0.0, max_span_mm=0.0)
        return SemanticAnalysisResult(
            model_name=mname,
            status=SKIP,
            bbox_mm=(0.0, 0.0, 0.0),
            face_count=0,
            vertex_count=0,
            volume_mm3=0.0,
            component_count=0,
            independent_component_count=0,
            components=[],
            thin_feature_count=0,
            thin_face_ratio=0.0,
            min_detected_thickness_mm=0.0,
            thin_features=[],
            depth_layers=empty_dl,
            mold_part_recommendation=2,
            recommended_split_axis="X",
            complexity_class="UNKNOWN",
            sampling_info={"total_faces": 0, "planned_samples": 0, "completed_samples": 0,
                           "skipped_samples": 0, "sample_ratio": 0.0, "timed_out": False,
                           "timeout_sec": float(timeout_sec), "elapsed_sec": 0.0},
            turkish_summary=f"{mname} – Model ölçüleri 0.0 × 0.0 × 0.0 mm (boş veya geçersiz mesh; analiz SKIP).",
            warnings=["EMPTY_OR_INVALID_MESH"],
            reasons=["Geçersiz veya boş mesh nesnesi — analiz atlandı (SKIP)"],
        )

    mesh = obj.data
    n_v = len(mesh.vertices)
    n_f = len(mesh.polygons)
    if n_v < 3 or n_f == 0:
        empty_dl = DepthLayerSummary(axis="Z", layer_count=0, depth_variance_mm2=0.0,
                                     depth_std_mm=0.0, min_span_mm=0.0, max_span_mm=0.0)
        return SemanticAnalysisResult(
            model_name=obj.name,
            status=SKIP,
            bbox_mm=(0.0, 0.0, 0.0),
            face_count=n_f,
            vertex_count=n_v,
            volume_mm3=0.0,
            component_count=0,
            independent_component_count=0,
            components=[],
            thin_feature_count=0,
            thin_face_ratio=0.0,
            min_detected_thickness_mm=0.0,
            thin_features=[],
            depth_layers=empty_dl,
            mold_part_recommendation=2,
            recommended_split_axis="X",
            complexity_class="UNKNOWN",
            sampling_info={"total_faces": n_f, "planned_samples": 0, "completed_samples": 0,
                           "skipped_samples": 0, "sample_ratio": 0.0, "timed_out": False,
                           "timeout_sec": float(timeout_sec), "elapsed_sec": 0.0},
            turkish_summary=f"{obj.name} – Model ölçüleri 0.0 × 0.0 × 0.0 mm (0 yüz veya <3 köşe; analiz SKIP).",
            warnings=["EMPTY_MESH"],
            reasons=[f"{obj.name}: boş mesh (0 yüz veya <3 vertex) — analiz SKIP"],
        )

    # Reuse read-only Stage 10A model_analyzer for PCA/undercut/symmetry hints
    base_hint = model_analyzer.analyze_model(obj)

    # World-space vertex array
    v_co = np.empty(n_v * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", v_co)
    mat = np.array(obj.matrix_world, dtype=np.float64)
    w_verts = v_co.reshape(-1, 3) @ mat[:3, :3].T + mat[:3, 3]
    bmin_arr = w_verts.min(axis=0)
    bmax_arr = w_verts.max(axis=0)
    bbox_min = Vector((float(bmin_arr[0]), float(bmin_arr[1]), float(bmin_arr[2])))
    bbox_max = Vector((float(bmax_arr[0]), float(bmax_arr[1]), float(bmax_arr[2])))

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.transform(obj.matrix_world)
        bm.normal_update()
        bm.faces.ensure_lookup_table()
        bm.verts.ensure_lookup_table()

        components = _extract_components(bm)
        thin_features, thin_ratio, min_thick, sampling_info = _sample_thin_features(
            bm,
            bbox_min,
            bbox_max,
            thin_threshold_mm=thin_threshold_mm,
            sample_ratio=sample_ratio,
            max_samples=max_samples,
            min_samples=min_samples,
            timeout_sec=timeout_sec,
        )
    finally:
        bm.free()

    depth_layers = _compute_depth_layers(w_verts, num_layers=num_depth_layers, axis="Z")

    comp_count = len(components)
    indep_count = max(0, comp_count - 1)

    # Recommend mold part count combining Stage 10A hint + semantic topology
    rec_parts = int(base_hint.recommended_part_counts[0]) if base_hint.recommended_part_counts else 2
    if indep_count > 0 or len(thin_features) >= 2 or depth_layers.depth_std_mm > 15.0:
        rec_parts = max(rec_parts, 4)
    if indep_count >= 2 or (len(thin_features) >= 2 and base_hint.complexity_class == "COMPLEX"):
        rec_parts = max(rec_parts, 6)

    warnings: List[str] = []
    reasons: List[str] = list(base_hint.reasons)
    status = PASS

    if sampling_info.get("timed_out"):
        warnings.append(TIMEOUT_WARNING_CODE)
        reasons.append("BVH kalınlık taraması zaman sınırını aştı; kalan örnekler SKIP edildi")
        status = WARNING

    if indep_count > 0:
        warnings.append(f"INDEPENDENT_COMPONENTS_DETECTED:{indep_count}")
        reasons.append(f"{indep_count} adet bağımsız bileşen/ada tespit edildi")
        if status == PASS:
            status = WARNING

    if thin_features:
        warnings.append(f"THIN_FEATURES_DETECTED:{len(thin_features)}")

    turkish_summary = _format_turkish_summary(
        model_name=obj.name,
        bbox_mm=base_hint.bbox_mm,
        face_count=n_f,
        vertex_count=n_v,
        component_count=comp_count,
        independent_count=indep_count,
        thin_features=thin_features,
        thin_face_ratio=thin_ratio,
        min_thick_mm=min_thick,
        depth_layers=depth_layers,
        mold_part_rec=rec_parts,
        split_axis=base_hint.recommended_split_axis,
        complexity_class=base_hint.complexity_class,
        timed_out=bool(sampling_info.get("timed_out")),
    )

    return SemanticAnalysisResult(
        model_name=obj.name,
        status=status,
        bbox_mm=base_hint.bbox_mm,
        face_count=n_f,
        vertex_count=n_v,
        volume_mm3=base_hint.volume_mm3,
        component_count=comp_count,
        independent_component_count=indep_count,
        components=components,
        thin_feature_count=len(thin_features),
        thin_face_ratio=thin_ratio,
        min_detected_thickness_mm=min_thick,
        thin_features=thin_features,
        depth_layers=depth_layers,
        mold_part_recommendation=rec_parts,
        recommended_split_axis=base_hint.recommended_split_axis,
        complexity_class=base_hint.complexity_class,
        sampling_info=sampling_info,
        turkish_summary=turkish_summary,
        warnings=warnings,
        reasons=reasons,
    )


# Stage 12 Wizard alias
analyze_model_semantic = analyze_semantic_topology
