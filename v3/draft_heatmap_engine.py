# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""3-Color Draft Angle & Undercut Heatmap + Silhouette Parting Line Analyzer (Stage 13B & 13D).

Evaluates every face normal against a mold pull direction:
- GREEN  (SAFE):       draft_angle >= min_draft_deg (default 2.0 deg) -> clean release
- YELLOW (ZERO_DRAFT): 0.0 <= draft_angle < min_draft_deg -> vertical dragging wall risk
- RED    (UNDERCUT):   draft_angle < 0.0 -> locking undercut face

Also detects silhouette parting edges (edges shared by one +pull and one -pull face)
to determine whether a planar or stepped/non-planar parting surface is needed (Stage 13D).
Optionally paints a Blender 5.3 `color_attributes` layer (`EM_DraftHeatmap`) on the mesh
without modifying any vertex coordinates or topology.
"""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Tuple

import bmesh
import numpy as np
from mathutils import Vector

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"
SKIP = "SKIP"

HEATMAP_ATTR_NAME = "EM_DraftHeatmap"

COLOR_SAFE = (0.15, 0.80, 0.25, 1.0)       # Green
COLOR_ZERO_DRAFT = (0.95, 0.78, 0.10, 1.0) # Yellow / Amber
COLOR_UNDERCUT = (0.90, 0.15, 0.15, 1.0)   # Red

_AXIS_VECS = {
    "X": Vector((1.0, 0.0, 0.0)),
    "-X": Vector((-1.0, 0.0, 0.0)),
    "Y": Vector((0.0, 1.0, 0.0)),
    "-Y": Vector((0.0, -1.0, 0.0)),
    "Z": Vector((0.0, 0.0, 1.0)),
    "-Z": Vector((0.0, 0.0, -1.0)),
}


@dataclass
class DraftHeatmapReport:
    object_name: str
    pull_axis: str
    min_draft_deg: float
    total_faces: int
    safe_faces: int
    zero_draft_faces: int
    undercut_faces: int
    safe_ratio: float
    zero_draft_ratio: float
    undercut_ratio: float
    silhouette_edge_count: int
    silhouette_span_mm: float
    needs_stepped_parting: bool
    painted: bool = False
    status: str = PASS
    warnings: List[str] = field(default_factory=list)
    summary_tr: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "object_name": self.object_name,
            "pull_axis": self.pull_axis,
            "min_draft_deg": round(float(self.min_draft_deg), 2),
            "total_faces": int(self.total_faces),
            "safe_faces": int(self.safe_faces),
            "zero_draft_faces": int(self.zero_draft_faces),
            "undercut_faces": int(self.undercut_faces),
            "safe_ratio": round(float(self.safe_ratio), 4),
            "zero_draft_ratio": round(float(self.zero_draft_ratio), 4),
            "undercut_ratio": round(float(self.undercut_ratio), 4),
            "silhouette_edge_count": int(self.silhouette_edge_count),
            "silhouette_span_mm": round(float(self.silhouette_span_mm), 3),
            "needs_stepped_parting": bool(self.needs_stepped_parting),
            "painted": bool(self.painted),
            "status": self.status,
            "warnings": list(self.warnings),
            "summary_tr": self.summary_tr,
        }


def analyze_draft_and_silhouette(
    obj: Any,
    *,
    pull_axis: str = "Z",
    min_draft_deg: float = 2.0,
    paint: bool = True,
) -> DraftHeatmapReport:
    """Analyze draft angles, undercuts, and silhouette parting edges on a mesh object."""
    if obj is None or getattr(obj, "type", None) != "MESH" or getattr(obj, "data", None) is None:
        return DraftHeatmapReport(
            object_name=getattr(obj, "name", "NONE"),
            pull_axis=pull_axis,
            min_draft_deg=min_draft_deg,
            total_faces=0,
            safe_faces=0,
            zero_draft_faces=0,
            undercut_faces=0,
            safe_ratio=0.0,
            zero_draft_ratio=0.0,
            undercut_ratio=0.0,
            silhouette_edge_count=0,
            silhouette_span_mm=0.0,
            needs_stepped_parting=False,
            painted=False,
            status=SKIP,
            summary_tr="Geçerli 3D mesh seçilmedi (SKIP).",
        )

    mesh = obj.data
    n_f = len(mesh.polygons)
    if n_f == 0:
        return DraftHeatmapReport(
            object_name=obj.name,
            pull_axis=pull_axis,
            min_draft_deg=min_draft_deg,
            total_faces=0,
            safe_faces=0,
            zero_draft_faces=0,
            undercut_faces=0,
            safe_ratio=0.0,
            zero_draft_ratio=0.0,
            undercut_ratio=0.0,
            silhouette_edge_count=0,
            silhouette_span_mm=0.0,
            needs_stepped_parting=False,
            painted=False,
            status=SKIP,
            summary_tr=f"{obj.name}: boş mesh (SKIP).",
        )

    pdir = _AXIS_VECS.get(pull_axis.upper(), Vector((0.0, 0.0, 1.0))).normalized()
    p_np = np.array((pdir.x, pdir.y, pdir.z), dtype=np.float64)

    # World-space face normals & centers
    f_n = np.empty(n_f * 3, dtype=np.float64)
    f_c = np.empty(n_f * 3, dtype=np.float64)
    mesh.polygons.foreach_get("normal", f_n)
    mesh.polygons.foreach_get("center", f_c)
    mat = np.array(obj.matrix_world, dtype=np.float64)
    w_n = f_n.reshape(-1, 3) @ mat[:3, :3].T
    norms = np.linalg.norm(w_n, axis=1, keepdims=True)
    w_n = np.divide(w_n, norms, out=np.zeros_like(w_n), where=norms > 1e-9)
    w_c = f_c.reshape(-1, 3) @ mat[:3, :3].T + mat[:3, 3]

    # Split into upper/lower halves relative to center along pull_axis for 2-part mold evaluation
    proj_c = w_c @ p_np
    mid_proj = 0.5 * (float(proj_c.min()) + float(proj_c.max()))
    dots = w_n @ p_np
    # Effective pull sign: upper half pulls +pdir, lower half pulls -pdir
    eff_dots = np.where(proj_c >= mid_proj, dots, -dots)
    eff_dots_clipped = np.clip(eff_dots, -1.0, 1.0)
    # Draft angle relative to vertical wall (0 deg = parallel to pull, >0 = tapered outward, <0 = undercut)
    draft_deg = np.degrees(np.arcsin(eff_dots_clipped))

    safe_mask = draft_deg >= float(min_draft_deg)
    zero_mask = (draft_deg >= -0.05) & (~safe_mask)
    undercut_mask = draft_deg < -0.05

    safe_cnt = int(safe_mask.sum())
    zero_cnt = int(zero_mask.sum())
    uc_cnt = int(undercut_mask.sum())

    # Silhouette parting edge detection via read-only BMesh
    sil_count = 0
    sil_projs: List[float] = []
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.transform(obj.matrix_world)
        bm.normal_update()
        for e in bm.edges:
            if len(e.link_faces) == 2:
                d0 = float(e.link_faces[0].normal.dot(pdir))
                d1 = float(e.link_faces[1].normal.dot(pdir))
                if (d0 * d1) < -1e-4:
                    sil_count += 1
                    mid_e = (e.verts[0].co + e.verts[1].co) * 0.5
                    sil_projs.append(float(mid_e.dot(pdir)))
    finally:
        bm.free()

    sil_span = (max(sil_projs) - min(sil_projs)) if len(sil_projs) >= 2 else 0.0
    needs_stepped = sil_span > 2.0

    # Paint 3-color vertex color attribute if requested (non-destructive: zero vertex/face change)
    painted = False
    if paint:
        try:
            col_attr = mesh.color_attributes.get(HEATMAP_ATTR_NAME)
            if col_attr is None:
                col_attr = mesh.color_attributes.new(
                    name=HEATMAP_ATTR_NAME,
                    type='BYTE_COLOR',
                    domain='CORNER',
                )
            mesh.color_attributes.active_color = col_attr
            data = col_attr.data
            for f_idx, poly in enumerate(mesh.polygons):
                if undercut_mask[f_idx]:
                    rgba = COLOR_UNDERCUT
                elif zero_mask[f_idx]:
                    rgba = COLOR_ZERO_DRAFT
                else:
                    rgba = COLOR_SAFE
                for li in poly.loop_indices:
                    data[li].color = rgba
            painted = True
        except Exception:
            painted = False

    uc_ratio = float(uc_cnt) / float(n_f)
    zero_ratio = float(zero_cnt) / float(n_f)
    safe_ratio = float(safe_cnt) / float(n_f)

    warnings: List[str] = []
    if uc_ratio > 0.15:
        status = FAIL
        warnings.append(f"HIGH_UNDERCUT_RATIO:{uc_ratio:.2%}")
    elif uc_cnt > 0 or zero_ratio > 0.25:
        status = WARNING
        if uc_cnt > 0:
            warnings.append(f"UNDERCUT_FACES:{uc_cnt}")
        if zero_ratio > 0.25:
            warnings.append(f"ZERO_DRAFT_WALLS:{zero_cnt}")
    else:
        status = PASS

    if needs_stepped:
        warnings.append(f"STEPPED_PARTING_RECOMMENDED:{sil_span:.1f}mm")

    summary_tr = (
        f"{obj.name} Draft/Undercut [{status}] ({pull_axis} ekseni): "
        f"Yeşil(Güvenli)={safe_ratio*100:.1f}%, Sarı(Dik Duvar)={zero_ratio*100:.1f}%, "
        f"Kırmızı(Ters Açı)={uc_ratio*100:.1f}%. "
        f"Silüet kenar={sil_count} (kademe farkı={sil_span:.1f} mm"
        + (" -> Kademeli ayrım önerilir)." if needs_stepped else ").")
    )

    return DraftHeatmapReport(
        object_name=obj.name,
        pull_axis=pull_axis,
        min_draft_deg=min_draft_deg,
        total_faces=n_f,
        safe_faces=safe_cnt,
        zero_draft_faces=zero_cnt,
        undercut_faces=uc_cnt,
        safe_ratio=safe_ratio,
        zero_draft_ratio=zero_ratio,
        undercut_ratio=uc_ratio,
        silhouette_edge_count=sil_count,
        silhouette_span_mm=sil_span,
        needs_stepped_parting=needs_stepped,
        painted=painted,
        status=status,
        warnings=warnings,
        summary_tr=summary_tr,
    )
