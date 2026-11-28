# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Mold Wall Thickness Analysis & 3D Color Map Engine (Stage 6).

Measures actual mold wall thickness across generated mold pieces using inward BVH raycasting:
- Minimum and maximum wall thickness (mm)
- Percentage of critically thin faces (< mold_material.recommended_min_wall_mm)
- Slender / long-thin section deformation risk
- Optional 3D color-map visualization (Green = safe, Yellow = borderline, Red = critically thin)
"""
from dataclasses import dataclass, field

import numpy as np
from mathutils import Vector

from . import collision_engine as ce, export, material_profiles, utils


@dataclass
class PieceThicknessStat:
    piece_name: str
    min_wall_mm: float
    max_wall_mm: float
    thin_pct: float                      # fraction of sampled faces below min_req
    slender_risk: bool
    status: str                          # PASS, WARNING, FAIL


@dataclass
class WallThicknessReport:
    status: str                          # PASS, WARNING, FAIL
    mold_material: str
    recommended_min_mm: float
    global_min_mm: float
    global_max_mm: float
    pieces: list = field(default_factory=list)
    warnings_en: list = field(default_factory=list)
    warnings_tr: list = field(default_factory=list)

    def to_dict(self):
        return {
            'status': self.status,
            'mold_material': self.mold_material,
            'recommended_min_mm': round(self.recommended_min_mm, 2),
            'global_min_mm': round(self.global_min_mm, 2),
            'global_max_mm': round(self.global_max_mm, 2),
            'pieces': [
                {
                    'piece_name': ps.piece_name,
                    'min_wall_mm': round(ps.min_wall_mm, 2),
                    'max_wall_mm': round(ps.max_wall_mm, 2),
                    'thin_pct': round(ps.thin_pct * 100.0, 1),
                    'slender_risk': ps.slender_risk,
                    'status': ps.status,
                }
                for ps in self.pieces
            ],
            'warnings_en': list(self.warnings_en),
            'warnings_tr': list(self.warnings_tr),
        }


_WALL_REPORTS = {}


def get_wall_report(source):
    return _WALL_REPORTS.get(source.name) if source is not None else None


def clear_wall_reports():
    _WALL_REPORTS.clear()


def _measure_piece_thickness(obj, min_req: float, paint: bool = False):
    """Measure local wall thickness at face centers via inward raycast against the piece's own BVH."""
    col = ce.MeshCollider(obj)
    mesh = obj.data
    n_f = len(mesh.polygons)
    if n_f == 0 or col.bvh is None:
        return PieceThicknessStat(obj.name, 0.0, 0.0, 1.0, False, 'FAIL')

    centers = np.empty(n_f * 3, dtype=np.float64)
    normals = np.empty(n_f * 3, dtype=np.float64)
    mesh.polygons.foreach_get("center", centers)
    mesh.polygons.foreach_get("normal", normals)
    centers = centers.reshape(-1, 3)
    normals = normals.reshape(-1, 3)

    m = np.array(obj.matrix_world, dtype=np.float64)
    w_centers = centers @ m[:3, :3].T + m[:3, 3]
    w_normals = normals @ m[:3, :3].T
    norms = np.linalg.norm(w_normals, axis=1, keepdims=True)
    w_normals = np.divide(w_normals, norms, out=np.zeros_like(w_normals), where=norms > 1e-9)

    # Sample up to 600 faces for speed (or all faces when painting the 3D color map)
    indices = range(n_f) if (paint or n_f <= 600) else range(0, n_f, max(1, n_f // 600))
    thicknesses = []
    face_classes = np.zeros(n_f, dtype=np.int32)  # 0=SAFE(green), 1=WARN(yellow), 2=THIN(red)

    for idx in indices:
        c = Vector(w_centers[idx])
        inward = -Vector(w_normals[idx])
        if inward.length < 1e-4:
            continue
        hit = col.bvh.ray_cast(c + inward * 0.05, inward)
        if hit[0] is not None and hit[3] > 0.05:
            t = float(hit[3]) + 0.05
            thicknesses.append(t)
            if t < min_req * 0.7:
                face_classes[idx] = 2
            elif t < min_req:
                face_classes[idx] = 1

    if paint:
        mesh.materials.clear()
        for kind in ('RELEASES', 'NO_DRAFT', 'UNDERCUT'):
            mesh.materials.append(utils.get_material(kind))
        mesh.polygons.foreach_set("material_index", face_classes)
        mesh.update()

    if not thicknesses:
        return PieceThicknessStat(obj.name, 0.0, 0.0, 0.0, False, 'WARNING')

    # Use 2nd percentile to ignore microscopic bevel corners while catching real thin walls
    arr = np.array(thicknesses, dtype=np.float64)
    min_w = float(np.percentile(arr, 2))
    max_w = float(arr.max())
    thin_pct = float((arr < min_req).mean())

    dims = sorted([col.size.x, col.size.y, col.size.z])
    slender = (dims[2] / max(dims[0], 0.5)) > 8.0 and min_w < min_req * 1.5

    if min_w < min_req * 0.65 or thin_pct > 0.15:
        st = 'FAIL'
    elif min_w < min_req or slender:
        st = 'WARNING'
    else:
        st = 'PASS'

    return PieceThicknessStat(obj.name, min_w, max_w, thin_pct, slender, st)


def analyze_wall_thickness(source, props, result_coll=None, paint=False) -> WallThicknessReport:
    """Analyze wall thickness across all printable mold pieces against the active Mold Material profile."""
    if result_coll is None:
        result_coll = utils.find_result(source)
    if result_coll is None:
        raise utils.MoldError("Generate the mold first before analyzing wall thickness")

    mold_prof = material_profiles.get_active_mold_profile(props)
    min_req = mold_prof.recommended_min_wall_mm
    pieces = export.printable(result_coll, include_master=False)
    if not pieces:
        raise utils.MoldError("No printable mold pieces found")

    stats = [_measure_piece_thickness(o, min_req, paint=paint) for o in pieces]
    g_min = min(s.min_wall_mm for s in stats)
    g_max = max(s.max_wall_mm for s in stats)

    warns_en, warns_tr = [], []
    if any(s.status == 'FAIL' for s in stats):
        status = 'FAIL'
        warns_en.append(f"Critically thin wall detected ({g_min:.1f} mm < {min_req:.1f} mm for {mold_prof.name_en})")
        warns_tr.append(f"Kritik ince duvar tespit edildi ({g_min:.1f} mm < {mold_prof.name_tr} için {min_req:.1f} mm)")
    elif any(s.status == 'WARNING' for s in stats):
        status = 'WARNING'
        warns_en.append(f"Borderline wall thickness ({g_min:.1f} mm vs {min_req:.1f} mm recommended)")
        warns_tr.append(f"Sınırda et kalınlığı ({g_min:.1f} mm; önerilen {min_req:.1f} mm)")
    else:
        status = 'PASS'

    rep = WallThicknessReport(
        status=status,
        mold_material=mold_prof.id,
        recommended_min_mm=min_req,
        global_min_mm=g_min,
        global_max_mm=g_max,
        pieces=stats,
        warnings_en=warns_en,
        warnings_tr=warns_tr,
    )
    _WALL_REPORTS[source.name] = rep
    return rep
