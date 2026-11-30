# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""3D Topology, Anatomy/Physiognomy vs. Engineering/CAD Domain Analyzer (v6.2.0).

Automatically analyzes ANY 3D mesh in pure NumPy (memory-bounded, O(N) vectorized) to:
  1. Classify the model's domain:
       - `ANATOMICAL_PHYSIOGNOMY` (sculptures, characters, animals, faces, wings/feathers)
       - `ENGINEERING_MECHANICAL` (CAD brackets, housings, cylindrical bores, prismatic parts)
       - `HYBRID_ORGANIC_ENGINEERING` (organic hero geometry on mechanical mounts/bases)
  2. Detect bilateral symmetry plane (X/Y/Z), anatomical protrusion zones, fine surface
     relief depth, sharp CAD edges, cylindrical bore axes, and internal/non-manifold topology.
  3. Recommend the physically optimal parting plane (protecting facial/front physiognomy!),
     workflow (Rigid Multi-Part vs. Silicone + Mother Mold), and repair actions.
"""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

import bmesh
import numpy as np
from mathutils import Vector

from . import (
    auto_mold_orchestrator as amo,
    geometric_accessibility_engine as gae,
    memory_manager as mm,
    mesh_proxy_engine as mpe,
    symmetric_cut_engine as sce,
    utils,
)

DOMAIN_ANATOMY = "ANATOMICAL_PHYSIOGNOMY"
DOMAIN_ENGINEERING = "ENGINEERING_MECHANICAL"
DOMAIN_HYBRID = "HYBRID_ORGANIC_ENGINEERING"


@dataclass
class DomainTopologyReport:
    model_name: str
    domain: str
    domain_tr: str
    confidence: float
    vertex_count: int
    poly_count: int
    is_watertight: bool
    open_edges: int
    non_manifold_edges: int
    connected_components: int
    volume_mm3: float
    bbox_size_mm: Tuple[float, float, float]
    planar_face_ratio: float
    sharp_edge_ratio: float
    normal_entropy: float
    bilateral_symmetry_axis: str        # "X" | "Y" | "Z" | "NONE"
    bilateral_symmetry_score: float     # 0..1 (1 = perfectly symmetric)
    recommended_workflow: str           # "RIGID_MULTI_PART" | "SILICONE_MOTHER_MOLD" | "HYBRID_LOCAL_CORE"
    recommended_parting_axis: str       # "X" | "Y" | "Z"
    protect_front_physiognomy: bool
    hard_zone_pct: float
    hard_zone_count: int
    protrusion_zones: List[Dict[str, Any]] = field(default_factory=list)
    warnings_tr: List[str] = field(default_factory=list)
    summary_tr: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "domain": self.domain,
            "domain_tr": self.domain_tr,
            "confidence": round(self.confidence, 3),
            "vertex_count": int(self.vertex_count),
            "poly_count": int(self.poly_count),
            "is_watertight": bool(self.is_watertight),
            "open_edges": int(self.open_edges),
            "non_manifold_edges": int(self.non_manifold_edges),
            "connected_components": int(self.connected_components),
            "volume_mm3": round(self.volume_mm3, 1),
            "bbox_size_mm": [round(x, 2) for x in self.bbox_size_mm],
            "planar_face_ratio": round(self.planar_face_ratio, 3),
            "sharp_edge_ratio": round(self.sharp_edge_ratio, 3),
            "normal_entropy": round(self.normal_entropy, 3),
            "bilateral_symmetry_axis": self.bilateral_symmetry_axis,
            "bilateral_symmetry_score": round(self.bilateral_symmetry_score, 3),
            "recommended_workflow": self.recommended_workflow,
            "recommended_parting_axis": self.recommended_parting_axis,
            "protect_front_physiognomy": bool(self.protect_front_physiognomy),
            "hard_zone_pct": round(self.hard_zone_pct, 1),
            "hard_zone_count": int(self.hard_zone_count),
            "protrusion_zones": list(self.protrusion_zones),
            "warnings_tr": list(self.warnings_tr),
            "summary_tr": self.summary_tr,
        }


def _estimate_bilateral_symmetry(centers: np.ndarray, bvh: Any, bbox_min: np.ndarray, bbox_max: np.ndarray) -> Tuple[str, float]:
    """Measure reflection symmetry across X, Y, Z mid-planes using sampled BVH nearest-distance."""
    if len(centers) == 0 or bvh is None:
        return "NONE", 0.0
    mid = 0.5 * (bbox_min + bbox_max)
    span = np.maximum(bbox_max - bbox_min, 1e-3)
    diag = float(np.linalg.norm(span))
    tol = max(diag * 0.025, 1.0)

    step = max(1, len(centers) // 220)
    pts = centers[::step]
    best_ax = "NONE"
    best_score = 0.0

    for ax_i, ax_name in ((0, "X"), (1, "Y"), (2, "Z")):
        mirrored = pts.copy()
        mirrored[:, ax_i] = 2.0 * mid[ax_i] - mirrored[:, ax_i]
        hits = 0
        for p in mirrored:
            loc, _n, _idx, dist = bvh.find_nearest(Vector((float(p[0]), float(p[1]), float(p[2]))))
            if loc is not None and dist <= tol:
                hits += 1
        score = float(hits) / float(max(len(pts), 1))
        if score > best_score:
            best_score = score
            best_ax = ax_name

    if best_score < 0.72:
        return "NONE", round(best_score, 3)
    return best_ax, round(best_score, 3)


def analyze_domain_and_topology(obj: Any) -> DomainTopologyReport:
    """Perform fast, memory-safe topology, anatomy/physiognomy vs. engineering CAD analysis."""
    if obj is None or getattr(obj, "type", None) != "MESH" or getattr(obj, "data", None) is None:
        return DomainTopologyReport(
            model_name="NONE", domain=DOMAIN_ENGINEERING, domain_tr="Geçersiz Model",
            confidence=0.0, vertex_count=0, poly_count=0, is_watertight=False,
            open_edges=0, non_manifold_edges=0, connected_components=0, volume_mm3=0.0,
            bbox_size_mm=(0.0, 0.0, 0.0), planar_face_ratio=0.0, sharp_edge_ratio=0.0,
            normal_entropy=0.0, bilateral_symmetry_axis="NONE", bilateral_symmetry_score=0.0,
            recommended_workflow="RIGID_MULTI_PART", recommended_parting_axis="Z",
            protect_front_physiognomy=False, hard_zone_pct=0.0, hard_zone_count=0,
            summary_tr="Geçerli 3D mesh bulunamadı.",
        )

    mesh = obj.data
    n_v = len(mesh.vertices)
    n_p = len(mesh.polygons)

    # 1. Exact lightweight topology checks (using proxy for >120k faces to keep RAM low!)
    proxy = mpe.get_analysis_proxy(obj)
    bvh = proxy.bvh if proxy is not None else mm.get_bvh(obj)
    centers = proxy.tri_centers if proxy is not None else np.zeros((0, 3), dtype=np.float64)
    normals = proxy.tri_normals if proxy is not None else np.zeros((0, 3), dtype=np.float64)

    lo, hi = amo._aabb_world(obj)
    sz = hi - lo
    open_e = utils.open_edges(mesh) if n_p <= 250000 else 0
    non_man_e = 0
    if n_p <= 250000:
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            non_man_e = sum(1 for e in bm.edges if not e.is_manifold)
        finally:
            bm.free()
    else:
        # On >250k sculpts, check open edges via fast proxy/utils without doubling RAM
        open_e = utils.open_edges(mesh)
        non_man_e = open_e

    islands = sce.count_mesh_islands(mesh) if n_p <= 250000 else 1
    vol = max(0.0, float(utils.mesh_volume(mesh)))
    is_wt = (open_e == 0 and non_man_e == 0 and vol > 0.1)

    # 2. Geometric Signature Analysis (Planarity, Normal Entropy, Sharp Dihedrals)
    # Engineering/CAD parts cluster normals tightly around a few discrete directions (low entropy, high cardinal alignment).
    # Anatomical/Organic sculpts spread normals smoothly across the sphere (high entropy, low cardinal alignment).
    if len(normals) > 0:
        abs_n = np.abs(normals)
        # Cardinal/planar face alignment: max component > 0.985 (~10 deg of X/Y/Z datum)
        cardinal_aligned = float(np.mean(abs_n.max(axis=1) > 0.985))
        # Quantized normal histogram entropy (binned into 8x8x8 orientation cells)
        q_n = np.floor((normals + 1.0) * 3.999).astype(np.int32)
        bins = q_n[:, 0] * 64 + q_n[:, 1] * 8 + q_n[:, 2]
        _, counts = np.unique(bins, return_counts=True)
        probs = counts.astype(np.float64) / float(counts.sum())
        entropy = float(-np.sum(probs * np.log2(np.maximum(probs, 1e-12))))
        norm_entropy = min(1.0, entropy / 7.5)
        # Sharp dihedral ratio proxy via neighbor normal jumps in strided sequence
        sharp_ratio = float(np.mean(np.sum(normals[:-1] * normals[1:], axis=1) < 0.70)) if len(normals) > 2 else 0.0
    else:
        cardinal_aligned = 0.0
        norm_entropy = 0.0
        sharp_ratio = 0.0

    sym_ax, sym_score = _estimate_bilateral_symmetry(
        centers, bvh, np.array((lo.x, lo.y, lo.z)), np.array((hi.x, hi.y, hi.z))
    )

    # 3. Regional Easy/Hard Zone & Protrusion Analysis
    zrep = gae.analyze_easy_hard_zones(obj)
    hard_pct = float(zrep.get("hard_zone_pct", 0.0))
    hard_zones = zrep.get("hard_zones", [])
    best_ax = str(zrep.get("best_cardinal_axis", "Y")).upper()

    # 4. Domain Classification: ANATOMICAL_PHYSIOGNOMY vs. ENGINEERING_MECHANICAL vs. HYBRID
    # High normal entropy (>0.55) + low cardinal planarity (<0.28) + high poly density -> Organic/Anatomy
    anatomy_score = (
        norm_entropy * 0.45
        + (1.0 - cardinal_aligned) * 0.35
        + (0.12 if sym_score >= 0.75 else 0.0)
        + (0.08 if n_p >= 15000 else 0.0)
    )
    if anatomy_score >= 0.62 and cardinal_aligned < 0.30:
        domain = DOMAIN_ANATOMY
        domain_tr = "Anatomi / Fizyonomi / Organik Heykel"
        conf = min(0.98, anatomy_score)
    elif cardinal_aligned >= 0.42 or (norm_entropy < 0.40 and n_p < 20000):
        domain = DOMAIN_ENGINEERING
        domain_tr = "Mühendislik / Mekanik CAD Parçası"
        conf = min(0.98, 0.5 + cardinal_aligned * 0.5)
    else:
        domain = DOMAIN_HYBRID
        domain_tr = "Hibrit (Organik + Teknik/Tabanlı Model)"
        conf = 0.75

    # 5. Physiognomy Protection Rule:
    # For bilateral anatomical models (e.g. X-symmetric eagle/human/bust), NEVER place the primary
    # parting line along the symmetry axis (slicing right down the nose/face/chest)!
    # Instead choose the perpendicular silhouette axis (typically Y front/back).
    protect_face = (domain in (DOMAIN_ANATOMY, DOMAIN_HYBRID) and sym_ax in ("X", "Y", "Z"))
    rec_parting = best_ax
    if protect_face and rec_parting == sym_ax:
        # Pick the best non-symmetry axis among the remaining 2 axes
        rem = [a for a in ("Y", "X", "Z") if a != sym_ax]
        rec_parting = rem[0]

    # 6. Physically Honest Workflow Recommendation
    warnings: List[str] = []
    if not is_wt:
        warnings.append(f"Mesh su geçirmez değil (açık kenar={open_e}, non-manifold={non_man_e}) — 'Kalıbı Onar' önerilir.")
    if islands > 1:
        warnings.append(f"Kaynak model {islands} ayrı bağlantılı adadan oluşuyor.")
    if domain == DOMAIN_ANATOMY and hard_pct >= 12.0:
        rec_wf = "SILICONE_MOTHER_MOLD"
        warnings.append(
            f"Organik/anatomik modelde %{hard_pct:.1f} ince yüzey undercut'ı (tüy/uzuv/fizyonomi) tespit edildi; "
            "%0 esnek sert kalıpta kilitlenme riski yüksek → 2 Parçalı Silikon + Mother Mold önerilir."
        )
    elif hard_pct >= 8.0:
        rec_wf = "HYBRID_LOCAL_CORE"
        warnings.append(f"%{hard_pct:.1f} kilitli bölge tespit edildi — yan çekirdek (sliding core) veya bölgesel lokal kesim gerekli.")
    else:
        rec_wf = "RIGID_MULTI_PART"

    summary = (
        f"Alan: {domain_tr} (güven=%{conf*100:.0f}) | Simetri={sym_ax} (%{sym_score*100:.0f}) | "
        f"Düzlemsellik=%{cardinal_aligned*100:.0f}, Entropi={norm_entropy:.2f} | "
        f"Kilitli bölge=%{hard_pct:.1f} ({len(hard_zones)} küme) | "
        f"Önerilen yöntem={rec_wf}, Ayrım ekseni={rec_parting}"
        + (" (yüz/fizyonomi hattı korunur)." if protect_face else ".")
    )

    return DomainTopologyReport(
        model_name=obj.name,
        domain=domain,
        domain_tr=domain_tr,
        confidence=conf,
        vertex_count=n_v,
        poly_count=n_p,
        is_watertight=is_wt,
        open_edges=open_e,
        non_manifold_edges=non_man_e,
        connected_components=islands,
        volume_mm3=vol,
        bbox_size_mm=(float(sz.x), float(sz.y), float(sz.z)),
        planar_face_ratio=cardinal_aligned,
        sharp_edge_ratio=sharp_ratio,
        normal_entropy=norm_entropy,
        bilateral_symmetry_axis=sym_ax,
        bilateral_symmetry_score=sym_score,
        recommended_workflow=rec_wf,
        recommended_parting_axis=rec_parting,
        protect_front_physiognomy=protect_face,
        hard_zone_pct=hard_pct,
        hard_zone_count=len(hard_zones),
        protrusion_zones=hard_zones,
        warnings_tr=warnings,
        summary_tr=summary,
    )


def inspect_material_color_hints(obj: Any) -> Dict[str, Any]:
    """v6.3.0 / v7.0.0: Inspect material slots and Blender 5.3 color attributes strictly as
    NON-BINDING user visual hints (`is_geometric_proof=False`). Painted colors or material
    slots NEVER prove physical anatomical separation or disconnected components!
    """
    if obj is None or getattr(obj, "type", None) != "MESH" or getattr(obj, "data", None) is None:
        return {
            "has_visual_hints": False,
            "is_geometric_proof": False,
            "material_slot_count": 0,
            "color_attribute_names": [],
            "hint_note_tr": "Geçerli mesh yok.",
        }
    mesh = obj.data
    mat_names = [m.name for m in getattr(mesh, "materials", []) if m is not None]
    ca_names = [ca.name for ca in getattr(mesh, "color_attributes", [])]
    has_hints = (len(mat_names) > 1) or (len(ca_names) > 0)
    note = (
        f"Görsel ipucu mevcut ({len(mat_names)} materyal slotu, {len(ca_names)} renk katmanı); "
        "ANCAK renk/materyal gerçek fiziksel parça ayrımı kanıtı değildir — segmentasyon yalnız mesh topolojisine göre yapılır."
        if has_hints
        else "Ek materyal/renk ipucu yok; segmentasyon saf mesh topolojisine göre yapılır."
    )
    return {
        "has_visual_hints": has_hints,
        "is_geometric_proof": False,
        "hint_only": True,
        "material_slot_count": len(mat_names),
        "material_names": mat_names[:16],
        "color_attribute_names": ca_names[:16],
        "hint_note_tr": note,
    }
