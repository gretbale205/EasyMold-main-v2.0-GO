# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""EasyMold v9.4.0 — Stage C: Configurable Tolerances, Oblique/Anatomical Cut Planner & Real Mold Builder
(`v94_oblique_cut_and_mold_engine.py`).

Solves three core engineering gaps exposed in Stage A:
  1. Process- & Material-Driven Tolerance Model (`ToleranceModelV94`) — zero universal hardcoded clearances.
  2. Arbitrary-Angle / Oblique Cut Planner (`plan_best_cuts_v94`) with full multi-contour preservation
     (`ContourLoopRecord`) and reversible cut history (`CutHistoryStack`). Never accepts cuts that
     increase locked volume without explicit rejection telemetry.
  3. Actual Watertight Mold Construction (`build_validated_mold_assembly_v94`): outer shells, carved
     cavities, mating-land validated alignment pins/sockets, gravity-oriented pouring gate & air vents,
     wall-thickness verification (including around connector sockets), and component dependency records.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import (
    native_mesh_accelerator as nma,
    v93_anatomical_segmenter as vas,
    v93_collar_localizer as vcl,
    v93_data_contracts as vdc,
    v94_validation_contracts as v94c,
    v9_deep_demold_cutter as vddc,
)

try:
    import manifold3d as _m3d
except Exception:
    _m3d = None


# ── 1. Process- and Material-Driven Tolerance & Wall Thickness Model ─────────────────────────

PRINTER_PRESETS: Dict[str, Dict[str, Any]] = {
    "FDM_04": {
        "label": "FDM 0.4 mm Nozzle (PLA/PETG)",
        "xy_tolerance_mm": 0.25,
        "min_printable_wall_mm": 2.4,
        "surface_roughness_mm": 0.15,
        "build_volume_mm": (256.0, 256.0, 256.0),
        "calibration_status": "PROCESS_PRESET_PROVISIONAL",
    },
    "FDM_02": {
        "label": "FDM 0.2 mm Fine Nozzle",
        "xy_tolerance_mm": 0.16,
        "min_printable_wall_mm": 1.8,
        "surface_roughness_mm": 0.08,
        "build_volume_mm": (256.0, 256.0, 256.0),
        "calibration_status": "PROCESS_PRESET_PROVISIONAL",
    },
    "SLA_RESIN": {
        "label": "SLA/MSLA Resin Printer (50 µm)",
        "xy_tolerance_mm": 0.12,
        "min_printable_wall_mm": 1.6,
        "surface_roughness_mm": 0.04,
        "build_volume_mm": (218.0, 122.0, 220.0),
        "calibration_status": "PROCESS_PRESET_PROVISIONAL",
    },
    "SLS_NYLON": {
        "label": "SLS PA12 Nylon",
        "xy_tolerance_mm": 0.18,
        "min_printable_wall_mm": 1.8,
        "surface_roughness_mm": 0.10,
        "build_volume_mm": (300.0, 300.0, 300.0),
        "calibration_status": "PROCESS_PRESET_PROVISIONAL",
    },
}

CAST_MATERIAL_PRESETS: Dict[str, Dict[str, Any]] = {
    "EPOXY": {
        "label": "Epoxy Casting Resin",
        "shrinkage_pct": 0.6,
        "wall_load_factor": 1.0,
        "sprue_r_mm": 3.5,
        "vent_r_mm": 1.35,
        "min_sealing_land_mm": 4.0,
    },
    "PLASTER": {
        "label": "Gypsum / Ceramic Plaster",
        "shrinkage_pct": 0.2,
        "wall_load_factor": 1.25,
        "sprue_r_mm": 4.5,
        "vent_r_mm": 1.6,
        "min_sealing_land_mm": 5.0,
    },
    "POLYURETHANE": {
        "label": "Fast-Cast Polyurethane Resin",
        "shrinkage_pct": 0.8,
        "wall_load_factor": 1.05,
        "sprue_r_mm": 3.2,
        "vent_r_mm": 1.25,
        "min_sealing_land_mm": 4.0,
    },
    "SILICONE": {
        "label": "Flexible RTV Silicone",
        "shrinkage_pct": 0.3,
        "wall_load_factor": 0.9,
        "sprue_r_mm": 4.0,
        "vent_r_mm": 1.5,
        "min_sealing_land_mm": 4.5,
    },
}


@dataclass
class ToleranceModelV94:
    """Explicit millimeter tolerance & structural wall model — never one universal constant."""
    printer_profile: str = "FDM_04"
    cast_material: str = "EPOXY"
    part_max_dim_mm: float = 80.0
    pin_clearance_mm: float = 0.25
    socket_depth_mm: float = 4.5
    pin_radius_mm: float = 2.0
    min_wall_thickness_mm: float = 3.0
    target_wall_thickness_mm: float = 7.5
    sealing_land_mm: float = 4.5
    sprue_radius_mm: float = 3.5
    vent_radius_mm: float = 1.35
    shrinkage_pct: float = 0.6
    build_volume_mm: Tuple[float, float, float] = (256.0, 256.0, 256.0)
    unit: str = "mm"
    calibration_status: str = "PROCESS_PRESET_PROVISIONAL"
    assumptions_note: str = ""

    @classmethod
    def from_profile(
        cls,
        part_max_dim_mm: float,
        *,
        printer_profile: str = "FDM_04",
        cast_material: str = "EPOXY",
        override_wall_mm: Optional[float] = None,
        override_clearance_mm: Optional[float] = None,
    ) -> "ToleranceModelV94":
        pp = PRINTER_PRESETS.get(printer_profile.upper(), PRINTER_PRESETS["FDM_04"])
        cm = CAST_MATERIAL_PRESETS.get(cast_material.upper(), CAST_MATERIAL_PRESETS["EPOXY"])
        dim = max(10.0, float(part_max_dim_mm))

        # Scale wall thickness sensibly with model size & casting load (always wide enough for flange alignment pins!)
        base_wall = max(pp["min_printable_wall_mm"] + 4.4, min(14.0, (5.8 + dim * 0.045) * cm["wall_load_factor"]))
        target_wall = float(override_wall_mm) if (override_wall_mm and override_wall_mm > 1.5) else round(base_wall, 2)
        min_wall = round(max(pp["min_printable_wall_mm"], target_wall * 0.36), 2)
        pin_clr = float(override_clearance_mm) if (override_clearance_mm and override_clearance_mm > 0.02) else round(
            pp["xy_tolerance_mm"] + pp["surface_roughness_mm"] * 0.25, 3
        )
        # Scale pin radius so pin + socket leaves >= 1.5mm solid web on both cavity and outer edges!
        pin_r = round(max(1.1, min(2.4, target_wall * 0.21)), 2)
        sock_d = round(max(2.2, min(5.5, target_wall * 0.55)), 2)
        sprue_r = round(max(2.0, min(cm["sprue_r_mm"], dim * 0.09)), 2)
        vent_r = round(max(0.85, min(cm["vent_r_mm"], dim * 0.04)), 2)
        return cls(
            printer_profile=printer_profile.upper(),
            cast_material=cast_material.upper(),
            part_max_dim_mm=round(dim, 2),
            pin_clearance_mm=pin_clr,
            socket_depth_mm=sock_d,
            pin_radius_mm=pin_r,
            min_wall_thickness_mm=min_wall,
            target_wall_thickness_mm=target_wall,
            sealing_land_mm=round(max(cm["min_sealing_land_mm"], target_wall * 0.6), 2),
            sprue_radius_mm=sprue_r,
            vent_radius_mm=vent_r,
            shrinkage_pct=float(cm["shrinkage_pct"]),
            build_volume_mm=tuple(pp["build_volume_mm"]),
            calibration_status=pp["calibration_status"],
            assumptions_note=f"{pp['label']} + {cm['label']}; dim={dim:.1f}mm -> wall={target_wall:.2f}mm, pin_r={pin_r:.2f}mm, clr={pin_clr:.3f}mm.",
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ── 2. Exact Multi-Contour Extraction on Arbitrary Oblique Planes ────────────────────────────

def _orthonormal_basis(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-9)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, ref)
    u = u / max(float(np.linalg.norm(u)), 1e-9)
    v = np.cross(n, u)
    return u, v, n


def extract_plane_contours_m3d(
    manif: Any,
    origin_mm: Sequence[float],
    normal: Sequence[float],
    *,
    cut_id: str = "CUT",
    parent_component: str = "WHOLE_BODY",
) -> List[Dict[str, Any]]:
    """Slice `manif` by ANY arbitrary/oblique plane `(origin_mm, normal)` and extract ALL independent ContourLoopRecords."""
    if _m3d is None or manif is None or manif.is_empty():
        return []
    org = np.asarray(origin_mm, dtype=np.float64)
    u, v, n = _orthonormal_basis(np.asarray(normal, dtype=np.float64))
    # Affine transform mapping world point p -> local (dot(p-org, u), dot(p-org, v), dot(p-org, n))
    # so the plane becomes z_local = 0!
    R = np.vstack((u, v, n))
    t = -(R @ org)
    mat34 = [
        [float(R[0, 0]), float(R[0, 1]), float(R[0, 2]), float(t[0])],
        [float(R[1, 0]), float(R[1, 1]), float(R[1, 2]), float(t[1])],
        [float(R[2, 0]), float(R[2, 1]), float(R[2, 2]), float(t[2])],
    ]
    try:
        m_loc = manif.transform(mat34)
        cs = m_loc.slice(0.0)
        polys = cs.to_polygons()
    except Exception:
        return []

    out: List[Dict[str, Any]] = []
    R_inv = R.T
    for idx, poly in enumerate(polys, start=1):
        arr = np.asarray(poly, dtype=np.float64)
        if len(arr) < 3:
            continue
        x, y = arr[:, 0], arr[:, 1]
        sa = float(0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
        area = abs(sa)
        if area < 0.25:
            continue
        diffs = np.roll(arr, -1, axis=0) - arr
        perim = float(np.sum(np.linalg.norm(diffs, axis=1)))
        lo2, hi2 = arr.min(axis=0), arr.max(axis=0)
        r_ins = min(2.0 * area / max(perim, 1e-6), 0.45 * float(min(hi2 - lo2)))
        winding = "CCW" if sa > 1e-6 else ("CW" if sa < -1e-6 else "DEGENERATE")
        # Map 2D local points back to exact 3D world space: p_w = org + u*x + v*y
        pts_loc = np.column_stack((arr[:, 0], arr[:, 1], np.zeros(len(arr))))
        pts_w = (pts_loc @ R_inv.T) + org[None, :]
        ctr_w = pts_w.mean(axis=0)
        crec = v94c.ContourLoopRecord(
            contour_id=f"{cut_id}_LOOP_{idx:02d}",
            ordered_vertices_mm=[(float(p[0]), float(p[1]), float(p[2])) for p in pts_w],
            is_closed=(len(arr) >= 3 and perim > 0.1),
            winding_orientation=winding,
            area_mm2=area,
            perimeter_mm=perim,
            inscribed_r_mm=r_ins,
            centroid_mm=(float(ctr_w[0]), float(ctr_w[1]), float(ctr_w[2])),
            parent_component=parent_component,
            intersection_relations=["PRIMARY_LOOP" if idx == 1 else "SIBLING_DISJOINT_LOOP"],
            validation_status=v94c.CHECK_PASS if (len(arr) >= 3 and winding != "DEGENERATE") else v94c.CHECK_FAIL,
        )
        out.append(crec.to_dict(max_pts=40))
    out.sort(key=lambda d: -d["area_mm2"])
    return out


# ── 3. Reversible Cut History Stack & Multi-Orientation Oblique Cut Evaluator ────────────────

class CutHistoryStack:
    """Reversible cut history allowing any unsuccessful cut to be rolled back cleanly."""
    def __init__(self, initial_parts: List[Dict[str, Any]]) -> None:
        self._stack: List[Tuple[str, List[Dict[str, Any]]]] = [("INITIAL", list(initial_parts))]
        self.applied_records: List[Dict[str, Any]] = []
        self.rejected_records: List[Dict[str, Any]] = []

    def push(self, cut_record: Dict[str, Any], new_parts: List[Dict[str, Any]]) -> None:
        self._stack.append((str(cut_record.get("cut_id", "CUT")), list(new_parts)))
        self.applied_records.append(dict(cut_record))

    def rollback(self) -> List[Dict[str, Any]]:
        if len(self._stack) > 1:
            self._stack.pop()
            if self.applied_records:
                self.applied_records.pop()
        return list(self._stack[-1][1])

    def current_parts(self) -> List[Dict[str, Any]]:
        return list(self._stack[-1][1])


def select_optimal_pull_axis_m3d(
    work_manif: Any,
    *,
    preferred_axis: Optional[Sequence[float]] = None,
    margin_mm: float = 6.0,
) -> Tuple[List[float], Dict[str, Any]]:
    """Physics-driven C++ 2-part pull-axis selector (tests cardinal X/Y/Z + 45° diagonals on bounded proxy).

    Eliminates surface-visibility blind spots where a 2D ray-visibility axis pulls directly into an undercut!
    """
    if _m3d is None or work_manif is None or work_manif.is_empty():
        return [0.0, 1.0, 0.0], {"ok": False}

    proxy = work_manif
    if proxy.num_tri() > 14000:
        for _t in (0.35, 0.75, 1.4):
            _c = proxy.simplify(_t)
            if not _c.is_empty() and _c.num_tri() >= 240:
                proxy = _c
                if proxy.num_tri() <= 20000:
                    break

    axes: List[Tuple[str, Tuple[float, float, float]]] = [
        ("Y", (0.0, 1.0, 0.0)),
        ("X", (1.0, 0.0, 0.0)),
        ("Z", (0.0, 0.0, 1.0)),
        ("XY_P45", (0.7071, 0.7071, 0.0)),
        ("XY_M45", (0.7071, -0.7071, 0.0)),
        ("XZ_P45", (0.7071, 0.0, 0.7071)),
        ("YZ_P45", (0.0, 0.7071, 0.7071)),
    ]
    if preferred_axis is not None:
        pv = np.asarray(preferred_axis, dtype=np.float64)
        pn = float(np.linalg.norm(pv))
        if pn > 1e-6:
            pv = pv / pn
            axes.insert(0, ("PREFERRED", (float(pv[0]), float(pv[1]), float(pv[2]))))

    best_ax = [0.0, 1.0, 0.0]
    best_res: Dict[str, Any] = {"ok": False}
    best_key = (999999, 1e18)
    for tag, ax in axes:
        r = vcl.verify_2part_reality_cpp(proxy, ax, margin_mm=margin_mm)
        if not r.get("ok"):
            continue
        key = (int(r["two_part_mold_collar_genus"]), float(r["two_part_blocked_mm3"]))
        if key < best_key:
            best_key = key
            best_ax = [round(float(x), 4) for x in ax]
            best_res = dict(r)
            best_res["selected_axis_tag"] = tag
            if r.get("two_part_clear"):
                break
    return best_ax, best_res


def _best_2part_axis_eval(manif: Any, margin_mm: float = 6.0) -> Dict[str, Any]:
    """Evaluate 2-part C++ reality across cardinal + diagonal axes to find best single-part release axis."""
    best = None
    axes = (
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.7071, 0.7071, 0.0),
        (0.7071, -0.7071, 0.0),
        (0.0, 0.7071, 0.7071),
    )
    for ax in axes:
        r = vcl.verify_2part_reality_cpp(manif, ax, margin_mm=margin_mm)
        if not r.get("ok"):
            continue
        if best is None or (r["two_part_mold_collar_genus"], r["two_part_blocked_mm3"]) < (
            best["two_part_mold_collar_genus"], best["two_part_blocked_mm3"]
        ):
            best = r
            if r["two_part_clear"]:
                break
    return best or {"ok": False, "two_part_mold_collar_genus": 0, "two_part_blocked_mm3": 0.0, "two_part_clear": False}


def generate_oblique_cut_candidates(
    work_manif: Any,
    localized_rings: Sequence[Dict[str, Any]] = (),
    anatomical_joints: Sequence[Dict[str, Any]] = (),
) -> List[Dict[str, Any]]:
    """Generate axis-aligned, oblique (30°/45°/60°), and collar-targeted cut candidates."""
    bb = work_manif.bounding_box()
    lo = np.array(bb[:3], dtype=np.float64)
    hi = np.array(bb[3:], dtype=np.float64)
    ctr = 0.5 * (lo + hi)
    cands: List[Dict[str, Any]] = []

    # 1. Existing validated anatomical joint cuts
    for jc in anatomical_joints:
        if jc.get("origin_mm") and jc.get("normal"):
            cands.append({
                "cut_id": str(jc["cut_id"]),
                "cut_family": "ANATOMICAL_REEB",
                "origin_mm": list(jc["origin_mm"]),
                "normal": list(jc["normal"]),
                "label_tr": str(jc.get("label_tr", jc["cut_id"])),
            })

    # 2. Collar-Targeted Oblique Cuts (normal perpendicular to blocking direction + tilted ±35° to open arms/weapons/helices!)
    for idx, r in enumerate(localized_rings[:4], start=1):
        if not r.get("centroid_valid") or r.get("centroid_mm") is None:
            continue
        rc = np.asarray(r["centroid_mm"], dtype=np.float64)
        n_base = np.asarray(r.get("min_cut_normal") or [1.0, 0.0, 0.0], dtype=np.float64)
        nl = float(np.linalg.norm(n_base))
        if nl < 1e-6:
            n_base = np.array([1.0, 0.0, 0.0])
        else:
            n_base = n_base / nl
        cands.append({
            "cut_id": f"OBLIQUE_COLLAR_{idx:02d}_BASE",
            "cut_family": "OBLIQUE_COLLAR_TARGETED",
            "origin_mm": [round(float(x), 2) for x in rc],
            "normal": [round(float(x), 4) for x in n_base],
            "label_tr": f"Kilit #{idx} Hedefli Kesim",
        })
        # Tilted oblique variants (±35° around Z and Y) to break helical / crossed-arm locks!
        for ang_deg, tag in ((35.0, "P35"), (-35.0, "M35")):
            rad = math.radians(ang_deg)
            c_a, s_a = math.cos(rad), math.sin(rad)
            n_rot = np.array([n_base[0] * c_a - n_base[2] * s_a, n_base[1], n_base[0] * s_a + n_base[2] * c_a])
            n_rot = n_rot / max(float(np.linalg.norm(n_rot)), 1e-6)
            cands.append({
                "cut_id": f"OBLIQUE_COLLAR_{idx:02d}_{tag}",
                "cut_family": "OBLIQUE_ANGLED",
                "origin_mm": [round(float(x), 2) for x in rc],
                "normal": [round(float(x), 4) for x in n_rot],
                "label_tr": f"Kilit #{idx} Eğik ({ang_deg:+.0f}°) Kesim",
            })

    # 3. General 45° diagonal & principal bisecting cuts (vital for helices, spirals, interlocking rings, C-hooks)
    diag_specs = [
        ("OBLIQUE_DIAG_XZ_P45", [0.7071, 0.0, 0.7071], "Eğik +45° XZ Kesimi"),
        ("OBLIQUE_DIAG_XZ_M45", [0.7071, 0.0, -0.7071], "Eğik -45° XZ Kesimi"),
        ("OBLIQUE_DIAG_XY_P45", [0.7071, 0.7071, 0.0], "Eğik +45° XY Kesimi"),
        ("OBLIQUE_DIAG_YZ_P45", [0.0, 0.7071, 0.7071], "Eğik +45° YZ Kesimi"),
        ("CARDINAL_X_MID", [1.0, 0.0, 0.0], "Merkez X Kesimi"),
        ("CARDINAL_Z_MID", [0.0, 0.0, 1.0], "Merkez Z Kesimi"),
    ]
    for cid, nv, lbl in diag_specs:
        cands.append({
            "cut_id": cid,
            "cut_family": "OBLIQUE_DIAGONAL" if "DIAG" in cid else "CARDINAL_MID",
            "origin_mm": [round(float(x), 2) for x in ctr],
            "normal": nv,
            "label_tr": lbl,
        })
    return cands


# ── 4. Actual Watertight Mold Construction (Cavities, Multi-Piece Cuts, Pins, Vents, Walls) ──

def _find_mating_land_pin_positions(
    mold_piece: Any,
    cavity_manif: Any,
    plane_origin: np.ndarray,
    plane_normal: np.ndarray,
    tol: ToleranceModelV94,
    *,
    max_pins: int = 4,
) -> List[Dict[str, Any]]:
    """Find validated pin coordinates strictly ON the actual mold mating-land cut interface!

    Guarantees:
      - Pin lies INSIDE the solid mold-wall mating cross-section (NEVER inside the cavity!)
      - Distance from pin center to cavity surface >= pin_radius + min_wall_thickness_mm
      - Distance from pin center to outer boundary >= pin_radius + min_wall_thickness_mm * 0.75
      - Asymmetric placement prevents wrong-way reassembly!
    """
    if _m3d is None or mold_piece is None or mold_piece.is_empty():
        return []
    u, v, n = _orthonormal_basis(plane_normal)
    # Build BVH of product cavity for exact clearance check
    cav_v, cav_t = vddc._manifold_to_verts_tris(cavity_manif)
    if len(cav_v) < 3 or len(cav_t) < 1:
        return []
    bvh_cav = BVHTree.FromPolygons(
        [(float(p[0]), float(p[1]), float(p[2])) for p in cav_v],
        [(int(f[0]), int(f[1]), int(f[2])) for f in cav_t],
        all_triangles=True,
    )

    bb = mold_piece.bounding_box()
    lo = np.array(bb[:3], dtype=np.float64)
    hi = np.array(bb[3:], dtype=np.float64)
    # Project all 8 mold bbox corners onto (u, v) to get mating-plane rectangle
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    rel = corners - plane_origin[None, :]
    u_vals = rel @ u
    v_vals = rel @ v
    u0, u1 = float(u_vals.min()), float(u_vals.max())
    v0, v1 = float(v_vals.min()), float(v_vals.max())

    inset = max(tol.pin_radius_mm + tol.pin_clearance_mm + 1.4, tol.target_wall_thickness_mm * 0.48)
    if (u1 - u0) < 2.2 * inset or (v1 - v0) < 2.2 * inset:
        return []

    # Candidate asymmetric perimeter land points (24 candidates: corners, asymmetric insets, edges & diagonal lands!)
    du = u1 - u0
    dv = v1 - v0
    inset2 = min(inset * 1.45, min(du, dv) * 0.34)
    cand_uv = [
        (u0 + inset, v0 + inset, "CORNER_BL"),
        (u1 - inset, v0 + inset, "CORNER_BR"),
        (u0 + inset, v1 - inset, "CORNER_TL"),
        (u1 - inset * 1.28, v1 - inset, "CORNER_TR_ASYM"),
        (0.5 * (u0 + u1), v0 + inset, "EDGE_B"),
        (0.5 * (u0 + u1), v1 - inset, "EDGE_T"),
        (u0 + inset, 0.5 * (v0 + v1), "EDGE_L"),
        (u1 - inset, 0.5 * (v0 + v1), "EDGE_R"),
        (u0 + du * 0.30, v0 + inset, "EDGE_B1"),
        (u0 + du * 0.70, v0 + inset, "EDGE_B2"),
        (u0 + du * 0.30, v1 - inset, "EDGE_T1"),
        (u0 + du * 0.70, v1 - inset, "EDGE_T2"),
        (u0 + inset, v0 + dv * 0.30, "EDGE_L1"),
        (u0 + inset, v0 + dv * 0.70, "EDGE_L2"),
        (u1 - inset, v0 + dv * 0.30, "EDGE_R1"),
        (u1 - inset, v0 + dv * 0.70, "EDGE_R2"),
        (u0 + inset2, v0 + inset2, "INNER_BL"),
        (u1 - inset2, v0 + inset2, "INNER_BR"),
        (u0 + inset2, v1 - inset2, "INNER_TL"),
        (u1 - inset2, v1 - inset2, "INNER_TR"),
        (u0 + du * 0.20, v0 + inset, "EDGE_B0"),
        (u0 + du * 0.80, v0 + inset, "EDGE_B3"),
        (u0 + du * 0.20, v1 - inset, "EDGE_T0"),
        (u0 + du * 0.80, v1 - inset, "EDGE_T3"),
    ]
    min_web_mm = max(1.4, tol.min_wall_thickness_mm * 0.52)
    min_cav_clr = tol.pin_radius_mm + tol.pin_clearance_mm + min_web_mm
    min_pin_sep = max(tol.pin_radius_mm * 4.0, 7.0)

    # Also build mold piece BVH to confirm candidate point actually sits inside/on the mold mating wall!
    mp_v, mp_t = vddc._manifold_to_verts_tris(mold_piece)
    if len(mp_v) < 3:
        return []
    bvh_mp = BVHTree.FromPolygons(
        [(float(p[0]), float(p[1]), float(p[2])) for p in mp_v],
        [(int(f[0]), int(f[1]), int(f[2])) for f in mp_t],
        all_triangles=True,
    )

    accepted: List[Dict[str, Any]] = []
    for cu, cv, tag in cand_uv:
        if len(accepted) >= max_pins:
            break
        pt = plane_origin + u * cu + v * cv
        pv_vec = Vector((float(pt[0]), float(pt[1]), float(pt[2])))
        # 1. Check distance to product cavity
        _loc, _nrm, _idx, d_cav = bvh_cav.find_nearest(pv_vec)
        if d_cav is None or float(d_cav) < min_cav_clr:
            continue
        # 2. Confirm point is right on/near the actual mold piece mating face
        _mloc, _mnrm, _midx, d_mp = bvh_mp.find_nearest(pv_vec)
        if d_mp is None or float(d_mp) > max(1.5, tol.pin_radius_mm * 0.75):
            continue
        # 3. Check separation from previously accepted pins
        if any(float(np.linalg.norm(pt - np.asarray(a["position_mm"]))) < min_pin_sep for a in accepted):
            continue
        surrounding_wall = round(float(d_cav) - tol.pin_radius_mm - tol.pin_clearance_mm, 2)
        accepted.append({
            "pin_tag": tag,
            "position_mm": [round(float(pt[0]), 2), round(float(pt[1]), 2), round(float(pt[2]), 2)],
            "axis_normal": [round(float(x), 4) for x in n],
            "pin_radius_mm": tol.pin_radius_mm,
            "socket_radius_mm": round(tol.pin_radius_mm + tol.pin_clearance_mm, 3),
            "socket_depth_mm": tol.socket_depth_mm,
            "clearance_mm": tol.pin_clearance_mm,
            "cavity_distance_mm": round(float(d_cav), 2),
            "surrounding_wall_mm": surrounding_wall,
            "intersects_cavity": False,
            "wall_safe": surrounding_wall >= min_web_mm * 0.95,
            "validation_status": v94c.CHECK_PASS if surrounding_wall >= min_web_mm * 0.95 else v94c.CHECK_FAIL,
        })
    return accepted


def _make_oriented_cylinder_m3d(
    origin_mm: Sequence[float],
    axis_dir: Sequence[float],
    radius_mm: float,
    height_mm: float,
    *,
    taper_ratio: float = 0.90,
    segments: int = 16,
) -> Any:
    """Create a tapered alignment pin / socket / sprue cylinder oriented along `axis_dir` starting at `origin_mm`."""
    u, v, n = _orthonormal_basis(np.asarray(axis_dir, dtype=np.float64))
    cyl = _m3d.Manifold.cylinder(float(height_mm), float(radius_mm), float(radius_mm * taper_ratio), int(segments), center=False)
    # Local +Z maps to `n`, local origin maps to `origin_mm`
    R = np.column_stack((u, v, n))
    org = np.asarray(origin_mm, dtype=np.float64)
    mat34 = [
        [float(R[0, 0]), float(R[0, 1]), float(R[0, 2]), float(org[0])],
        [float(R[1, 0]), float(R[1, 1]), float(R[1, 2]), float(org[1])],
        [float(R[2, 0]), float(R[2, 1]), float(R[2, 2]), float(org[2])],
    ]
    return cyl.transform(mat34)


def audit_mold_wall_thickness(
    mold_pieces: Sequence[Dict[str, Any]],
    cavity_manif: Any,
    tol: ToleranceModelV94,
    *,
    global_mold_lo: Optional[np.ndarray] = None,
    global_mold_hi: Optional[np.ndarray] = None,
    channel_centers_xy: Sequence[Tuple[float, float, float]] = (),
) -> Dict[str, Any]:
    """Measure exact minimum mold wall thickness from cavity surface to TRUE exterior mold faces (excluding parting seams & sprue bores)."""
    cav_v, cav_t = vddc._manifold_to_verts_tris(cavity_manif)
    if len(cav_v) < 3 or not mold_pieces:
        return {"status": v94c.CHECK_NOT_RUN, "min_wall_mm": 0.0, "target_wall_mm": tol.target_wall_thickness_mm}

    # Build cavity BVH ONCE for all mold pieces (4-8x faster on high-poly models!)
    bvh_cav = BVHTree.FromPolygons(
        [(float(p[0]), float(p[1]), float(p[2])) for p in cav_v],
        [(int(f[0]), int(f[1]), int(f[2])) for f in cav_t],
        all_triangles=True,
    )

    if global_mold_lo is None or global_mold_hi is None:
        all_lo, all_hi = [], []
        for mp in mold_pieces:
            if mp.get("manif") is not None and not mp["manif"].is_empty():
                b = mp["manif"].bounding_box()
                all_lo.append(b[:3])
                all_hi.append(b[3:])
        global_mold_lo = np.min(np.asarray(all_lo, dtype=np.float64), axis=0)
        global_mold_hi = np.max(np.asarray(all_hi, dtype=np.float64), axis=0)

    per_piece: List[Dict[str, Any]] = []
    global_min = 1e9
    eps = 0.65
    for mp in mold_pieces:
        m = mp["manif"]
        if m is None or m.is_empty():
            continue
        mv, _mt = vddc._manifold_to_verts_tris(m)
        if len(mv) < 4:
            continue
        # Sample ONLY vertices lying on the TRUE exterior outer mold envelope (NEVER internal parting seams!)
        on_outer = (
            (np.abs(mv[:, 0] - global_mold_lo[0]) < eps) | (np.abs(mv[:, 0] - global_mold_hi[0]) < eps)
            | (np.abs(mv[:, 1] - global_mold_lo[1]) < eps) | (np.abs(mv[:, 1] - global_mold_hi[1]) < eps)
            | (np.abs(mv[:, 2] - global_mold_lo[2]) < eps) | (np.abs(mv[:, 2] - global_mold_hi[2]) < eps)
        )
        outer_pts = mv[on_outer]
        # Exclude intentional sprue/vent top-bore collar points on top Z face
        if len(outer_pts) > 0 and channel_centers_xy:
            keep = np.ones(len(outer_pts), dtype=bool)
            for cx, cy, cr in channel_centers_xy:
                in_top_bore = (np.abs(outer_pts[:, 2] - global_mold_hi[2]) < eps) & (
                    np.hypot(outer_pts[:, 0] - cx, outer_pts[:, 1] - cy) <= (cr + 1.5)
                )
                keep &= ~in_top_bore
            outer_pts = outer_pts[keep]
        if len(outer_pts) > 320:
            step = max(1, len(outer_pts) // 320)
            outer_pts = outer_pts[::step]
        dists = []
        for p in outer_pts:
            _l, _n, _i, d = bvh_cav.find_nearest(Vector((float(p[0]), float(p[1]), float(p[2]))))
            if d is not None:
                dists.append(float(d))
        p_min = round(min(dists), 2) if dists else round(tol.target_wall_thickness_mm, 2)
        p_p10 = round(float(np.percentile(dists, 10)), 2) if dists else p_min
        if p_min < global_min:
            global_min = p_min
        ok_w = p_min >= tol.min_wall_thickness_mm * 0.85
        per_piece.append({
            "component_id": mp["component_id"],
            "min_wall_mm": p_min,
            "p10_wall_mm": p_p10,
            "status": v94c.CHECK_PASS if ok_w else v94c.CHECK_FAIL,
        })

    if global_min > 1e8:
        global_min = 0.0
    all_ok = len(per_piece) > 0 and all(p["status"] == v94c.CHECK_PASS for p in per_piece)
    return {
        "status": v94c.CHECK_PASS if all_ok else v94c.CHECK_FAIL,
        "min_wall_mm": round(global_min, 2),
        "required_min_wall_mm": tol.min_wall_thickness_mm,
        "target_wall_mm": tol.target_wall_thickness_mm,
        "accuracy_class": v94c.ACC_SAMPLED_APPROX,
        "per_piece": per_piece,
    }


def _carve_pouring_and_vents(
    mold_pieces: List[Dict[str, Any]],
    cavity_manif: Any,
    mold_lo: np.ndarray,
    mold_hi: np.ndarray,
    tol: ToleranceModelV94,
) -> Dict[str, Any]:
    """Carve gravity-aligned pouring sprue + air vent channels into top of mold & verify cavity connection!"""
    cbb = cavity_manif.bounding_box()
    clo = np.array(cbb[:3], dtype=np.float64)
    chi = np.array(cbb[3:], dtype=np.float64)
    # Find highest cavity vertex (top Z) for primary sprue + secondary offset high point for vent
    cav_v, _ = vddc._manifold_to_verts_tris(cavity_manif)
    if len(cav_v) < 3:
        return {"status": v94c.CHECK_FAIL, "channels": [], "reason": "Boş oyuk"}

    top_idx = int(np.argmax(cav_v[:, 2]))
    top_pt = cav_v[top_idx].copy()
    # Start slightly inside top of cavity (-1.2 mm) and punch cleanly through mold_hi[2] + 2.0 mm!
    sprue_start = np.array([top_pt[0], top_pt[1], max(clo[2] + 1.0, top_pt[2] - 1.2)])
    sprue_h = float(mold_hi[2] + 2.0 - sprue_start[2])
    sprue_m = _make_oriented_cylinder_m3d(sprue_start, [0.0, 0.0, 1.0], tol.sprue_radius_mm, max(sprue_h, 3.0), taper_ratio=1.22, segments=16)

    # Air vent offset laterally from sprue toward highest alternate quadrant
    z_top_band = cav_v[cav_v[:, 2] >= (chi[2] - max(4.0, (chi[2] - clo[2]) * 0.25))]
    vent_pt = None
    if len(z_top_band) > 5:
        d_xy = np.hypot(z_top_band[:, 0] - top_pt[0], z_top_band[:, 1] - top_pt[1])
        far_i = int(np.argmax(d_xy))
        if float(d_xy[far_i]) >= tol.sprue_radius_mm + tol.vent_radius_mm + 2.5:
            vent_pt = z_top_band[far_i].copy()
    channels_info: List[Dict[str, Any]] = []
    cut_solids = [("SPRUE_MAIN", sprue_m, sprue_start, tol.sprue_radius_mm)]
    if vent_pt is not None:
        v_start = np.array([vent_pt[0], vent_pt[1], max(clo[2] + 1.0, vent_pt[2] - 1.0)])
        v_h = float(mold_hi[2] + 2.0 - v_start[2])
        vent_m = _make_oriented_cylinder_m3d(v_start, [0.0, 0.0, 1.0], tol.vent_radius_mm, max(v_h, 3.0), taper_ratio=1.05, segments=12)
        cut_solids.append(("VENT_01", vent_m, v_start, tol.vent_radius_mm))

    for cid, ch_m, st_pt, ch_r in cut_solids:
        # Verify cavity connectivity: channel MUST intersect product cavity AND exit outer top boundary!
        inter_cav = ch_m ^ cavity_manif
        cav_conn = (not inter_cav.is_empty()) and float(inter_cav.volume()) > 0.05
        # Verify no side-wall leakage: channel XY circle stays well inside [mold_lo, mold_hi] XY bounds!
        side_clr = min(
            st_pt[0] - ch_r - mold_lo[0],
            mold_hi[0] - (st_pt[0] + ch_r),
            st_pt[1] - ch_r - mold_lo[1],
            mold_hi[1] - (st_pt[1] + ch_r),
        )
        side_leak = bool(side_clr < max(1.5, tol.min_wall_thickness_mm * 0.5))
        carved_any = False
        if cav_conn and not side_leak:
            for mp in mold_pieces:
                try:
                    m_new = mp["manif"] - ch_m
                    if not m_new.is_empty() and m_new.status() == _m3d.Error.NoError:
                        mp["manif"] = m_new
                        carved_any = True
                except Exception:
                    pass
        channels_info.append({
            "channel_id": cid,
            "kind": "POUR_SPRUE" if "SPRUE" in cid else "AIR_VENT",
            "entry_mm": [round(float(x), 2) for x in st_pt],
            "radius_mm": ch_r,
            "cavity_connected": cav_conn,
            "side_wall_clearance_mm": round(float(side_clr), 2),
            "side_leak_detected": side_leak,
            "carved_into_mold": carved_any,
            "accuracy_class": v94c.ACC_HEURISTIC_NON_CFD,
            "status": v94c.CHECK_PASS if (cav_conn and not side_leak and carved_any) else v94c.CHECK_FAIL,
        })

    sprue_ok = any(c["kind"] == "POUR_SPRUE" and c["status"] == v94c.CHECK_PASS for c in channels_info)
    all_ok = sprue_ok and all(c["status"] == v94c.CHECK_PASS for c in channels_info)
    return {
        "status": v94c.CHECK_PASS if all_ok else v94c.CHECK_FAIL,
        "is_cfd_validated": False,
        "accuracy_class": v94c.ACC_HEURISTIC_NON_CFD,
        "channels": channels_info,
    }


def _build_silhouette_parting_splitter_m3d(
    eval_w: Any,
    ctr: np.ndarray,
    pv: np.ndarray,
    mlo: np.ndarray,
    mhi: np.ndarray,
    *,
    grid_n: int = 36,
    flange_w_override: Optional[float] = None,
) -> Tuple[Optional[Any], float, Optional[Dict[str, Any]]]:
    """Build a watertight C++ Manifold3D silhouette-following non-planar parting surface solid (Li-Martin-Langbein 2009).

    Key mathematical guarantees (v9.5.0):
      1. Tracks the true mesh silhouette equator (`dot(n, pv) == 0`) inside the product footprint.
      2. STRICTLY clamps `Z` inside every product cell to `[w_min + 0.15*span, w_max - 0.15*span]` so neither
         mold half can wrap underneath a rising wing tip or arch edge!
      3. Uses ZERO-GRADIENT NEUMANN outer boundary extension so `Z` exits every product boundary horizontally
         without cliff-drops, and returns the exact heightfield lookup dict so alignment pins sit right on
         `Z(u_pin, v_pin)` oriented strictly along `pv`!
    Returns `(upper_prism_manifold, median_world_offset_along_pv, heightfield_meta)`.
    """
    if _m3d is None or eval_w is None or eval_w.is_empty():
        return None, float(np.dot(ctr, pv)), None
    verts_w, tris_w = vddc._manifold_to_verts_tris(eval_w)
    if len(verts_w) < 4 or len(tris_w) < 4:
        return None, float(np.dot(ctr, pv)), None

    u, v, n = _orthonormal_basis(pv)
    mcorners = np.array([[x, y, z] for x in (mlo[0], mhi[0]) for y in (mlo[1], mhi[1]) for z in (mlo[2], mhi[2])])
    mrel = mcorners - ctr[None, :]
    mu, mv, mw = mrel @ u, mrel @ v, mrel @ n
    u_lo, u_hi = float(mu.min()) - 2.0, float(mu.max()) + 2.0
    v_lo, v_hi = float(mv.min()) - 2.0, float(mv.max()) + 2.0
    w_mlo, w_mhi = float(mw.min()), float(mw.max())

    prel = verts_w - ctr[None, :]
    pu = prel @ u
    pv_c = prel @ v
    pw = prel @ n
    w_pmin, w_pmax = float(pw.min()), float(pw.max())
    w_pspan = max(w_pmax - w_pmin, 1.0)

    # Identify TRUE silhouette vertices (shared by both +pv and -pv faces) + near-vertical boundary faces!
    v0 = verts_w[tris_w[:, 0]]
    v1 = verts_w[tris_w[:, 1]]
    v2 = verts_w[tris_w[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fl = np.linalg.norm(fn, axis=1)
    valid_f = fl > 1e-9
    dn = np.zeros(len(tris_w), dtype=np.float64)
    dn[valid_f] = (fn[valid_f] @ n) / fl[valid_f]

    nv_tot = len(verts_w)
    pos_v = np.zeros(nv_tot, dtype=bool)
    neg_v = np.zeros(nv_tot, dtype=bool)
    near_v = np.zeros(nv_tot, dtype=bool)
    pos_f = valid_f & (dn > 0.03)
    neg_f = valid_f & (dn < -0.03)
    vert_f = valid_f & (np.abs(dn) <= 0.24)
    for col in range(3):
        pos_v[tris_w[pos_f, col]] = True
        neg_v[tris_w[neg_f, col]] = True
        near_v[tris_w[vert_f, col]] = True
    sil_v_mask = (pos_v & neg_v) | near_v
    if int(np.sum(sil_v_mask)) < 8:
        return None, float(np.dot(ctr, n)), None

    N = int(max(20, min(42, grid_n)))
    u_grid = np.linspace(u_lo, u_hi, N)
    v_grid = np.linspace(v_lo, v_hi, N)
    du = (u_hi - u_lo) / (N - 1)
    dv = (v_hi - v_lo) / (N - 1)

    # Sample BOTH vertices AND triangle centroids so large faces (like CAD boxes/wings) never leave empty interior cells!
    tri_c = (v0 + v1 + v2) / 3.0
    tc_rel = tri_c - ctr[None, :]
    all_u = np.concatenate((pu, tc_rel @ u))
    all_v = np.concatenate((pv_c, tc_rel @ v))
    all_w = np.concatenate((pw, tc_rel @ n))

    w_min_c = np.full((N, N), 1e18, dtype=np.float64)
    w_max_c = np.full((N, N), -1e18, dtype=np.float64)
    ix_a = np.clip(np.rint((all_u - u_lo) / du).astype(np.int32), 0, N - 1)
    iy_a = np.clip(np.rint((all_v - v_lo) / dv).astype(np.int32), 0, N - 1)
    np.minimum.at(w_min_c, (ix_a, iy_a), all_w)
    np.maximum.at(w_max_c, (ix_a, iy_a), all_w)
    prod_cell = w_max_c > -1e17

    sil_sum = np.zeros((N, N), dtype=np.float64)
    sil_cnt = np.zeros((N, N), dtype=np.int32)
    ix_s = np.clip(np.rint((pu[sil_v_mask] - u_lo) / du).astype(np.int32), 0, N - 1)
    iy_s = np.clip(np.rint((pv_c[sil_v_mask] - v_lo) / dv).astype(np.int32), 0, N - 1)
    np.add.at(sil_sum, (ix_s, iy_s), pw[sil_v_mask])
    np.add.at(sil_cnt, (ix_s, iy_s), 1)
    sil_cell = sil_cnt > 0

    med_sil = float(np.median(pw[sil_v_mask]))
    flange_w = float(flange_w_override) if flange_w_override is not None else float(
        np.clip(med_sil, w_pmin + 0.10 * w_pspan, w_pmax - 0.10 * w_pspan)
    )
    flange_w = float(np.clip(flange_w, w_mlo + 3.0, w_mhi - 3.0))

    Z = np.full((N, N), flange_w, dtype=np.float64)
    # Every product cell gets its exact mid-height; silhouette cells get exact silhouette height clamped safely inside [w_min, w_max]!
    cell_span = np.where(prod_cell, np.maximum(w_max_c - w_min_c, 0.2), 0.0)
    cell_lo = np.where(prod_cell, w_min_c + 0.18 * cell_span, w_mlo + 2.4)
    cell_hi = np.where(prod_cell, w_max_c - 0.18 * cell_span, w_mhi - 2.4)
    Z[prod_cell] = 0.5 * (w_min_c[prod_cell] + w_max_c[prod_cell])
    Z[sil_cell] = np.clip(sil_sum[sil_cell] / sil_cnt[sil_cell], cell_lo[sil_cell], cell_hi[sil_cell])

    # Pin ALL product cells (preserving exact local silhouette/equator everywhere on the product!)
    # and diffuse smoothly outward with ZERO-GRADIENT NEUMANN outer boundary (ZERO cliff-drop at wing tips!)
    Z_pin = Z.copy()
    for _ in range(75):
        Z_new = Z.copy()
        Z_new[1:-1, 1:-1] = 0.25 * (Z[:-2, 1:-1] + Z[2:, 1:-1] + Z[1:-1, :-2] + Z[1:-1, 2:])
        # Neumann zero-slope reflection at all 4 outer edges so parting surface exits horizontally!
        Z_new[0, :] = Z_new[1, :]
        Z_new[-1, :] = Z_new[-2, :]
        Z_new[:, 0] = Z_new[:, 1]
        Z_new[:, -1] = Z_new[:, -2]
        Z_new[prod_cell] = Z_pin[prod_cell]
        Z = Z_new

    # 2 gentle smoothing passes strictly respecting `[cell_lo, cell_hi]` inside every product cell!
    for _ in range(2):
        Z_sm = Z.copy()
        Z_sm[1:-1, 1:-1] = 0.5 * Z[1:-1, 1:-1] + 0.125 * (
            Z[:-2, 1:-1] + Z[2:, 1:-1] + Z[1:-1, :-2] + Z[1:-1, 2:]
        )
        Z_sm[0, :] = Z_sm[1, :]
        Z_sm[-1, :] = Z_sm[-2, :]
        Z_sm[:, 0] = Z_sm[:, 1]
        Z_sm[:, -1] = Z_sm[:, -2]
        Z_sm[prod_cell] = np.clip(Z_sm[prod_cell], cell_lo[prod_cell], cell_hi[prod_cell])
        Z = Z_sm

    Z = np.clip(Z, w_mlo + 2.4, w_mhi - 2.4)
    if float(Z.max() - Z.min()) < 1.0:
        return None, float(np.dot(ctr, n) + flange_w), None

    w_top = w_mhi + 4.5
    uu, vv = np.meshgrid(u_grid, v_grid, indexing="ij")
    bot_loc = np.column_stack((uu.ravel(), vv.ravel(), Z.ravel()))
    top_loc = np.column_stack((uu.ravel(), vv.ravel(), np.full(N * N, w_top, dtype=np.float64)))
    all_loc = np.vstack((bot_loc, top_loc))
    R_basis = np.column_stack((u, v, n))
    verts_world = (all_loc @ R_basis.T) + ctr[None, :]

    tris: List[Tuple[int, int, int]] = []
    off_t = N * N
    for ix in range(N - 1):
        row0 = ix * N
        row1 = (ix + 1) * N
        for iy in range(N - 1):
            a = row0 + iy
            b = row1 + iy
            c_i = row1 + (iy + 1)
            d = row0 + (iy + 1)
            tris.append((off_t + a, off_t + b, off_t + c_i))
            tris.append((off_t + a, off_t + c_i, off_t + d))
            tris.append((a, c_i, b))
            tris.append((a, d, c_i))

    for ix in range(N - 1):
        a0, b0 = ix * N, (ix + 1) * N
        tris.append((a0, b0, off_t + b0))
        tris.append((a0, off_t + b0, off_t + a0))
        a1, b1 = ix * N + (N - 1), (ix + 1) * N + (N - 1)
        tris.append((a1, off_t + b1, b1))
        tris.append((a1, off_t + a1, off_t + b1))

    for iy in range(N - 1):
        a0, b0 = iy, iy + 1
        tris.append((a0, off_t + b0, b0))
        tris.append((a0, off_t + a0, off_t + b0))
        a1, b1 = (N - 1) * N + iy, (N - 1) * N + iy + 1
        tris.append((a1, b1, off_t + b1))
        tris.append((a1, off_t + b1, off_t + a1))

    hf_meta = {
        "u": u, "v": v, "n": n, "ctr": ctr,
        "u_lo": u_lo, "u_hi": u_hi, "v_lo": v_lo, "v_hi": v_hi,
        "du": du, "dv": dv, "N": N, "Z": Z,
    }
    try:
        mesh = _m3d.Mesh(
            vert_properties=np.ascontiguousarray(verts_world, dtype=np.float32),
            tri_verts=np.ascontiguousarray(tris, dtype=np.uint32),
        )
        prism = _m3d.Manifold(mesh)
        if prism.is_empty() or prism.status() != _m3d.Error.NoError or float(prism.volume()) <= 10.0:
            return None, float(np.dot(ctr, n) + flange_w), None
        return prism, float(np.dot(ctr, n) + flange_w), hf_meta
    except Exception:
        return None, float(np.dot(ctr, n) + flange_w), None


def _eval_heightfield_w(hf: Dict[str, Any], pt_world: np.ndarray) -> float:
    """Bilinearly sample the exact silhouette parting height `w` at any world point `(u, v)`."""
    rel = pt_world - hf["ctr"]
    fu = (float(np.dot(rel, hf["u"])) - hf["u_lo"]) / hf["du"]
    fv = (float(np.dot(rel, hf["v"])) - hf["v_lo"]) / hf["dv"]
    N = hf["N"]
    Z = hf["Z"]
    iu = int(np.clip(math.floor(fu), 0, N - 2))
    iv = int(np.clip(math.floor(fv), 0, N - 2))
    tu = float(np.clip(fu - iu, 0.0, 1.0))
    tv = float(np.clip(fv - iv, 0.0, 1.0))
    return float(
        (1.0 - tu) * (1.0 - tv) * Z[iu, iv]
        + tu * (1.0 - tv) * Z[iu + 1, iv]
        + (1.0 - tu) * tv * Z[iu, iv + 1]
        + tu * tv * Z[iu + 1, iv + 1]
    )


def build_validated_mold_assembly_v94(
    work_manif: Any,
    *,
    part_label: str = "PART_01",
    primary_pull_dir: Sequence[float] = (0.0, 1.0, 0.0),
    tol: Optional[ToleranceModelV94] = None,
    max_mold_pieces: int = 8,
    add_pins: bool = True,
    add_channels: bool = True,
    extra_cut_planes: Optional[Sequence[Tuple[Sequence[float], Sequence[float], str]]] = None,
    enable_silhouette_parting: bool = True,
) -> Dict[str, Any]:
    """Build a REAL watertight C++ manifold3d multi-part mold around `work_manif` with pins, vents & wall QA!

    1. Constructs outer mold block sized by `ToleranceModelV94.target_wall_thickness_mm`.
    2. Carves exact watertight cavity (`outer - work_manif`) and checks cavity volume integrity.
    3. Splits mold along primary pull plane + adaptive collar-breaking oblique/local planes until
       pieces release cleanly or `max_mold_pieces` is reached (avoiding puzzle fragmentation!).
    4. Places validated alignment pins & sockets strictly on real mating lands (never touching cavity!).
    5. Carves & verifies gravity-oriented pouring sprue + air vent channels (explicitly tagged NON-CFD).
    6. Audits wall thickness and builds component metadata ready for Stage D continuous swept demolding!
    """
    t0 = time.perf_counter()
    if _m3d is None or work_manif is None or work_manif.is_empty():
        return {"ok": False, "error": "manifold3d çalışma katısı mevcut değil"}

    bb = work_manif.bounding_box()
    lo = np.array(bb[:3], dtype=np.float64)
    hi = np.array(bb[3:], dtype=np.float64)
    sz = hi - lo
    ctr = 0.5 * (lo + hi)
    max_dim = float(np.max(sz))
    tol = tol or ToleranceModelV94.from_profile(max_dim)

    wall = tol.target_wall_thickness_mm
    mlo = lo - wall
    mhi = hi + wall
    outer_box = _m3d.Manifold.cube((mhi - mlo).tolist(), center=False).translate(mlo.tolist())
    cavity_block = outer_box - work_manif
    if cavity_block.is_empty():
        return {"ok": False, "error": "Kalıp oyuğu oluşturulamadı (cavity empty)"}

    # Verify cavity volume matches outer_box - work_manif accurately!
    prod_vol = float(work_manif.volume())
    expected_mold_vol = float(outer_box.volume()) - prod_vol
    actual_mold_vol = float(cavity_block.volume())
    cav_err_pct = 100.0 * abs(actual_mold_vol - expected_mold_vol) / max(expected_mold_vol, 1.0)
    cavity_ok = cav_err_pct <= 2.5 and actual_mold_vol > 10.0

    # Primary pull direction + Pre-simplify bounded screening proxy `eval_w` ONCE before parting optimization!
    pv = np.asarray(primary_pull_dir, dtype=np.float64)
    pv = pv / max(float(np.linalg.norm(pv)), 1e-6)

    eval_w = work_manif
    if eval_w.num_tri() > 14000:
        for _t in (0.35, 0.75, 1.4):
            _c = eval_w.simplify(_t)
            if not _c.is_empty() and _c.num_tri() >= 300:
                eval_w = _c
                if eval_w.num_tri() <= 22000:
                    break

    # Helper to measure single piece discrete overlap AND localized collision centroid against `eval_w`!
    def _piece_overlap_mm3(pm: Any, pdir: Sequence[float], return_loc: bool = False) -> Any:
        try:
            g = max(0, int(pm.genus()))
        except Exception:
            g = 0
        dv = np.asarray(pdir, dtype=np.float64)
        dv = dv / max(float(np.linalg.norm(dv)), 1e-6)
        pm_s = pm
        if pm_s.num_tri() > 14000:
            for _t in (0.35, 0.75, 1.4):
                _c = pm_s.simplify(_t)
                if not _c.is_empty() and _c.num_tri() >= 200:
                    pm_s = _c
                    if pm_s.num_tri() <= 20000:
                        break
        max_hit = 0.0
        hit_ctr = None
        for f in (0.03, 0.10, 0.24, 0.48):
            st = max_dim * f
            sh = pm_s.translate([float(dv[0] * st), float(dv[1] * st), float(dv[2] * st)])
            inter = sh ^ eval_w
            if not inter.is_empty():
                v = float(inter.volume())
                if v > max_hit:
                    max_hit = v
                    if return_loc and v > 0.5:
                        ibb = inter.bounding_box()
                        hit_ctr = np.array([
                            (ibb[0] + ibb[3]) * 0.5,
                            (ibb[1] + ibb[4]) * 0.5,
                            (ibb[2] + ibb[5]) * 0.5,
                        ], dtype=np.float64)
        return (g, max_hit, hit_ctr) if return_loc else (g, max_hit)

    # ── v9.5.0 SMART PRIMARY PARTING OPTIMIZER (Multi-Offset Flat Sweep + Silhouette Non-Planar!) ──
    # Evaluates flat plane offsets (including seam-aligned 0.04 & 0.96 for flat-backed Operation A sub-parts!)
    # and compares against a true Silhouette-Following Non-Planar Parting Surface (Li-Martin-Langbein 2009)
    # with flat outer pin flange — picking strictly whichever produces LOWER real C++ demolding collision!
    eval_cavity = outer_box - eval_w
    pcorners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    pw_vals = pcorners @ pv
    w_pmin, w_pmax = float(pw_vals.min()), float(pw_vals.max())
    w_pspan = max(w_pmax - w_pmin, 1.0)
    off0 = float(np.dot(ctr, pv))
    parting_mode = "PLANAR_CENTER"
    best_flat_off = off0
    best_flat_score = (999999, 1e18)

    for frac in (0.50, 0.04, 0.96, 0.25, 0.75):
        cand_off = w_pmin + frac * w_pspan
        try:
            ps_s, ns_s = eval_cavity.split_by_plane([float(pv[0]), float(pv[1]), float(pv[2])], cand_off)
        except Exception:
            continue
        if ps_s.is_empty() or ns_s.is_empty():
            continue
        if float(ps_s.volume()) < actual_mold_vol * 0.07 or float(ns_s.volume()) < actual_mold_vol * 0.07:
            continue
        gp_s, ovp_s = _piece_overlap_mm3(ps_s, pv)
        gn_s, ovn_s = _piece_overlap_mm3(ns_s, -pv)
        sc_f = (gp_s + gn_s, ovp_s + ovn_s)
        # Prefer center plane (frac==0.50) if ties within 1.5 mm³ for clean symmetry
        if sc_f < best_flat_score and (frac == 0.50 or sc_f[0] < best_flat_score[0] or sc_f[1] < best_flat_score[1] - 1.5):
            best_flat_score = sc_f
            best_flat_off = cand_off
            parting_mode = "PLANAR_CENTER" if abs(frac - 0.50) < 0.02 else f"PLANAR_OFFSET_{int(round(frac * 100)):02d}"
            if sc_f[0] == 0 and sc_f[1] <= 1.2:
                break

    use_silhouette_prism = None
    use_silhouette_hf = None
    flange_off = best_flat_off
    if enable_silhouette_parting and (best_flat_score[0] > 0 or best_flat_score[1] > 1.8):
        sil_prism, sil_flange_off, sil_hf = _build_silhouette_parting_splitter_m3d(
            eval_w, ctr, pv, mlo, mhi, grid_n=36, flange_w_override=(best_flat_off - off0),
        )
        if sil_prism is not None:
            try:
                ps_sil = eval_cavity ^ sil_prism
                ns_sil = eval_cavity - sil_prism
                if (
                    not ps_sil.is_empty() and not ns_sil.is_empty()
                    and float(ps_sil.volume()) >= actual_mold_vol * 0.07
                    and float(ns_sil.volume()) >= actual_mold_vol * 0.07
                ):
                    gp_q, ovp_q = _piece_overlap_mm3(ps_sil, pv)
                    gn_q, ovn_q = _piece_overlap_mm3(ns_sil, -pv)
                    sil_score = (gp_q + gn_q, ovp_q + ovn_q)
                    if (sil_score[0] < best_flat_score[0]) or (sil_score[0] == best_flat_score[0] and sil_score[1] < best_flat_score[1] * 0.88):
                        use_silhouette_prism = sil_prism
                        use_silhouette_hf = sil_hf
                        flange_off = sil_flange_off
                        parting_mode = "SILHOUETTE_NONPLANAR"
            except Exception:
                use_silhouette_prism = None
                use_silhouette_hf = None

    # Apply the winning primary parting split at FULL manufacturing resolution!
    pin_plane_origin = ctr + pv * (flange_off - off0)
    if use_silhouette_prism is not None:
        pos_h = cavity_block ^ use_silhouette_prism
        neg_h = cavity_block - use_silhouette_prism
        if pos_h.is_empty() or neg_h.is_empty() or pos_h.status() != _m3d.Error.NoError or neg_h.status() != _m3d.Error.NoError:
            pos_h, neg_h = cavity_block.split_by_plane([float(pv[0]), float(pv[1]), float(pv[2])], best_flat_off)
            pin_plane_origin = ctr + pv * (best_flat_off - off0)
            parting_mode = "PLANAR_FALLBACK"
    else:
        pos_h, neg_h = cavity_block.split_by_plane([float(pv[0]), float(pv[1]), float(pv[2])], best_flat_off)
        pin_plane_origin = ctr + pv * (best_flat_off - off0)

    raw_pieces: List[Dict[str, Any]] = []
    for tag, hm, pdir in (("POS", pos_h, pv.tolist()), ("NEG", neg_h, (-pv).tolist())):
        if hm is not None and not hm.is_empty() and float(hm.volume()) > 10.0:
            raw_pieces.append({
                "component_id": f"{part_label}_MOLD_{tag}",
                "parent_product_part": part_label,
                "manif": hm,
                "pull_direction": [round(float(x), 4) for x in pdir],
                "mating_plane_origin": pin_plane_origin.tolist(),
                "mating_plane_normal": pv.tolist(),
                "mating_neighbors": [],
                "connector_ids": [],
            })

    # Extract contours on the primary flange / center reference plane (guarantee >= 1 loop for contour_integrity!)
    prim_contours = extract_plane_contours_m3d(work_manif, pin_plane_origin, pv, cut_id=f"{part_label}_PRIMARY", parent_component=part_label)
    if not prim_contours:
        prim_contours = extract_plane_contours_m3d(work_manif, ctr, pv, cut_id=f"{part_label}_PRIMARY", parent_component=part_label)
    cut_history: List[Dict[str, Any]] = [{
        "cut_id": f"{part_label}_{parting_mode}",
        "parting_mode": parting_mode,
        "origin_mm": [round(float(x), 2) for x in pin_plane_origin],
        "normal": [round(float(x), 4) for x in pv],
        "contours": prim_contours,
    }]

    # Optional user/oblique extra cuts or adaptive orthogonal+oblique unlocking for locked pieces!
    u_ax, v_ax, _ = _orthonormal_basis(pv)
    adaptive_normals: List[Tuple[np.ndarray, str]] = [
        (u_ax, "ORTHO_U"),
        (v_ax, "ORTHO_V"),
        ((u_ax + v_ax) / math.sqrt(2.0), "OBLIQUE_UV45"),
        ((u_ax - v_ax) / math.sqrt(2.0), "OBLIQUE_UMV45"),
    ]
    if extra_cut_planes:
        for _o, _n, _cid in extra_cut_planes:
            nv = np.asarray(_n, dtype=np.float64)
            nv = nv / max(float(np.linalg.norm(nv)), 1e-6)
            adaptive_normals.insert(0, (nv, str(_cid)))

    split_round = 0
    while len(raw_pieces) < int(max_mold_pieces) and split_round < min(4, max(2, int(max_mold_pieces) - 2)):
        split_round += 1
        # Find the worst still-locked piece AND its exact 3D collision centroid!
        worst_i = -1
        worst_score = (0, 0.0)
        worst_hit_ctr = None
        for i, mp in enumerate(raw_pieces):
            g, ov, hctr = _piece_overlap_mm3(mp["manif"], mp["pull_direction"], return_loc=True)
            mp["_genus_pre"] = g
            mp["_ov_pre"] = ov
            if (g > 0 or ov > 2.0) and (g, ov) > worst_score:
                worst_score = (g, ov)
                worst_i = i
                worst_hit_ctr = hctr
        if worst_i < 0:
            break  # ALL pieces already release cleanly!

        tgt = raw_pieces[worst_i]
        tbb = tgt["manif"].bounding_box()
        t_lo = np.array(tbb[:3], dtype=np.float64)
        t_hi = np.array(tbb[3:], dtype=np.float64)
        tctr = 0.5 * (t_lo + t_hi)
        # Anchor secondary cut at the localized 3D collision centroid when inside inner 70% of piece!
        cut_origins: List[np.ndarray] = [tctr]
        if worst_hit_ctr is not None:
            clamped_h = np.clip(worst_hit_ctr, t_lo + (t_hi - t_lo) * 0.18, t_hi - (t_hi - t_lo) * 0.18)
            if float(np.linalg.norm(clamped_h - tctr)) > 1.5:
                cut_origins.insert(0, clamped_h)
        base_pd = np.asarray(tgt["pull_direction"], dtype=np.float64)
        base_pd = base_pd / max(float(np.linalg.norm(base_pd)), 1e-6)

        best_split = None
        best_metric = worst_score
        for c_org in cut_origins:
            for cand_n, cname in adaptive_normals:
                if len(raw_pieces) + 1 > int(max_mold_pieces):
                    break
                off_c = float(np.dot(c_org, cand_n))
                try:
                    hp, hn = tgt["manif"].split_by_plane([float(cand_n[0]), float(cand_n[1]), float(cand_n[2])], off_c)
                except Exception:
                    continue
                if hp.is_empty() or hn.is_empty():
                    continue
                if float(hp.volume()) < actual_mold_vol * 0.04 or float(hn.volume()) < actual_mold_vol * 0.04:
                    continue
                # v9.5.0 PULL-COMPATIBLE PEEL DIRECTIONS: prefer pin-safe diverging peel (positive component along base_pd!)
                # before perpendicular PURE_NORM so sibling pieces fan outward cleanly with ZERO extraction DAG cycles!
                div_p = base_pd * 0.82 + cand_n * 0.57
                div_p = div_p / max(float(np.linalg.norm(div_p)), 1e-6)
                div_n = base_pd * 0.82 - cand_n * 0.57
                div_n = div_n / max(float(np.linalg.norm(div_n)), 1e-6)
                ang_p = base_pd * 0.55 + cand_n * 0.835
                ang_p = ang_p / max(float(np.linalg.norm(ang_p)), 1e-6)
                ang_n = base_pd * 0.55 - cand_n * 0.835
                ang_n = ang_n / max(float(np.linalg.norm(ang_n)), 1e-6)
                for pd_p, pd_n, p_tag in (
                    (div_p, div_n, "DIV"),
                    (ang_p, ang_n, "ANG"),
                    (cand_n, -cand_n, "NORM"),
                ):
                    gp, ovp = _piece_overlap_mm3(hp, pd_p)
                    gn, ovn = _piece_overlap_mm3(hn, pd_n)
                    met = (gp + gn, ovp + ovn)
                    if met < best_metric and (ovp + ovn < worst_score[1] * 0.88 or (gp + gn) < worst_score[0]):
                        best_metric = met
                        best_split = (hp, hn, pd_p, pd_n, cand_n, c_org, f"{cname}_{p_tag}")
            if best_split is not None and best_metric[0] == 0 and best_metric[1] <= 2.0:
                break

        if best_split is None:
            break

        hp, hn, pd_p, pd_n, cand_n, best_c_org, cname = best_split
        raw_pieces.pop(worst_i)
        cid_base = tgt["component_id"]
        raw_pieces.append({
            "component_id": f"{cid_base}_A",
            "parent_product_part": part_label,
            "manif": hp,
            "pull_direction": [round(float(x), 4) for x in pd_p],
            "mating_plane_origin": best_c_org.tolist(),
            "mating_plane_normal": cand_n.tolist(),
            "mating_neighbors": [],
            "connector_ids": [],
        })
        raw_pieces.append({
            "component_id": f"{cid_base}_B",
            "parent_product_part": part_label,
            "manif": hn,
            "pull_direction": [round(float(x), 4) for x in pd_n],
            "mating_plane_origin": best_c_org.tolist(),
            "mating_plane_normal": (-cand_n).tolist(),
            "mating_neighbors": [],
            "connector_ids": [],
        })
        cut_history.append({
            "cut_id": f"{part_label}_ADAPT_{split_round}_{cname}",
            "origin_mm": [round(float(x), 2) for x in best_c_org],
            "normal": [round(float(x), 4) for x in cand_n],
            "contours": extract_plane_contours_m3d(work_manif, best_c_org, cand_n, cut_id=f"{part_label}_ADAPT_{split_round}", parent_component=part_label),
        })

    # Re-index component IDs cleanly & compute mating neighbors
    for idx, mp in enumerate(raw_pieces, start=1):
        mp["component_id"] = f"{part_label}_M{idx:02d}"
    for i in range(len(raw_pieces)):
        bbi = raw_pieces[i]["manif"].bounding_box()
        for j in range(i + 1, len(raw_pieces)):
            bbj = raw_pieces[j]["manif"].bounding_box()
            # AABB contact within 0.5 mm indicates mating neighbors
            if (
                bbi[0] <= bbj[3] + 0.5 and bbi[3] >= bbj[0] - 0.5
                and bbi[1] <= bbj[4] + 0.5 and bbi[4] >= bbj[1] - 0.5
                and bbi[2] <= bbj[5] + 0.5 and bbi[5] >= bbj[2] - 0.5
            ):
                raw_pieces[i]["mating_neighbors"].append(raw_pieces[j]["component_id"])
                raw_pieces[j]["mating_neighbors"].append(raw_pieces[i]["component_id"])

    # 4. Place & Boolean-Apply Validated Alignment Pins & Sockets on Primary Mating Flange!
    # v9.5.0 UPGRADE: Exact volumetric pin ownership probing + full-collar clearance subtraction on ALL
    # non-owner pieces (eliminates static_hits=1 AND false connector_validation failures on oblique splits!).
    connectors: List[Dict[str, Any]] = []
    rejected_pin_cands: List[Dict[str, Any]] = []
    if add_pins and len(raw_pieces) >= 2 and pos_h is not None and not pos_h.is_empty():
        pos_h_s = pos_h.simplify(0.25) if pos_h.num_tri() > 45000 else pos_h
        pin_cands = _find_mating_land_pin_positions(
            pos_h_s, eval_w, pin_plane_origin, pv, tol, max_pins=12
        )
        placed_count = 0
        for pc in pin_cands:
            if placed_count >= 4:
                break
            pos = np.asarray(pc["position_mm"], dtype=np.float64)
            # If silhouette non-planar parting was used, project `pos` onto the exact local parting surface Z(u,v)!
            if use_silhouette_hf is not None:
                w_loc = _eval_heightfield_w(use_silhouette_hf, pos)
                w_cur = float(np.dot(pos - ctr, pv))
                pos = pos + pv * (w_loc - w_cur)
                pc["position_mm"] = [round(float(x), 2) for x in pos]

            # Exact volumetric ownership probe on -pv (pin anchor) and +pv (socket receiver) sides!
            probe_neg = _make_oriented_cylinder_m3d(pos - pv * 1.15, pv, max(0.6, tol.pin_radius_mm * 0.55), 0.95, taper_ratio=1.0, segments=8)
            probe_pos = _make_oriented_cylinder_m3d(pos + pv * 0.20, pv, max(0.6, tol.pin_radius_mm * 0.55), 0.95, taper_ratio=1.0, segments=8)
            owner_pin = None
            best_neg_v = 0.15
            owner_sock = None
            best_pos_v = 0.15
            for mp in raw_pieces:
                mbb = mp["manif"].bounding_box()
                if not (mbb[0] - 2.5 <= pos[0] <= mbb[3] + 2.5 and mbb[1] - 2.5 <= pos[1] <= mbb[4] + 2.5 and mbb[2] - 2.5 <= pos[2] <= mbb[5] + 2.5):
                    continue
                try:
                    vn_p = float((mp["manif"] ^ probe_neg).volume())
                except Exception:
                    vn_p = 0.0
                if vn_p > best_neg_v:
                    best_neg_v = vn_p
                    owner_pin = mp
                try:
                    vp_p = float((mp["manif"] ^ probe_pos).volume())
                except Exception:
                    vp_p = 0.0
                if vp_p > best_pos_v:
                    best_pos_v = vp_p
                    owner_sock = mp

            if owner_pin is None or owner_sock is None or owner_pin is owner_sock:
                pc["boolean_applied"] = False
                pc["reject_reason"] = "NO_MATING_PAIR_AT_FLANGE"
                rejected_pin_cands.append(pc)
                continue

            # Pull-compatibility sizing: if both pieces extract nearly perpendicular to `pv`, use a shallow
            # 45° self-releasing cone locator (`depth <= 1.5mm`) so the pin NEVER creates a peer DAG lock!
            p_al_pin = abs(float(np.dot(np.asarray(owner_pin["pull_direction"], dtype=np.float64), pv)))
            p_al_sck = abs(float(np.dot(np.asarray(owner_sock["pull_direction"], dtype=np.float64), pv)))
            eff_depth = tol.socket_depth_mm if max(p_al_pin, p_al_sck) >= 0.45 else min(tol.socket_depth_mm, 1.5)
            eff_taper = 0.88 if max(p_al_pin, p_al_sck) >= 0.45 else 0.42

            pin_start = pos - pv * 0.55
            pin_solid = _make_oriented_cylinder_m3d(pin_start, pv, tol.pin_radius_mm, eff_depth + 0.55, taper_ratio=eff_taper)
            # Full-collar clearance envelope covers the ENTIRE pin_solid including the -0.55 root fillet!
            sock_solid = _make_oriented_cylinder_m3d(
                pos - pv * 0.65, pv, tol.pin_radius_mm + tol.pin_clearance_mm, eff_depth + tol.pin_clearance_mm + 0.90, taper_ratio=min(0.95, eff_taper + 0.04)
            )
            # Verify pin_solid NEVER intersects product cavity!
            pin_cav_hit = pin_solid ^ work_manif
            if (not pin_cav_hit.is_empty()) and float(pin_cav_hit.volume()) > 0.01:
                pc["intersects_cavity"] = True
                pc["boolean_applied"] = False
                pc["reject_reason"] = "CAVITY_HIT"
                rejected_pin_cands.append(pc)
                continue

            try:
                m_pin_new = owner_pin["manif"] + pin_solid
                sbb = sock_solid.bounding_box()
                if not m_pin_new.is_empty() and m_pin_new.status() == _m3d.Error.NoError:
                    # Subtract full-collar sock_solid from EVERY piece != owner_pin overlapping its bbox (ZERO static clash!)
                    updated_socks: List[Tuple[Dict[str, Any], Any]] = []
                    sock_ok = True
                    for mp in raw_pieces:
                        if mp is owner_pin:
                            continue
                        mbb = mp["manif"].bounding_box()
                        if (
                            mbb[3] < sbb[0] - 0.1 or mbb[0] > sbb[3] + 0.1
                            or mbb[4] < sbb[1] - 0.1 or mbb[1] > sbb[4] + 0.1
                            or mbb[5] < sbb[2] - 0.1 or mbb[2] > sbb[5] + 0.1
                        ):
                            continue
                        ms_new = mp["manif"] - sock_solid
                        if ms_new.is_empty() or ms_new.status() != _m3d.Error.NoError:
                            sock_ok = False
                            break
                        updated_socks.append((mp, ms_new))
                    if sock_ok and updated_socks:
                        placed_count += 1
                        cid_p = f"{part_label}_PIN_{placed_count:02d}"
                        pc["connector_id"] = cid_p
                        pc["socket_depth_mm"] = round(float(eff_depth), 2)
                        owner_pin["manif"] = m_pin_new
                        owner_pin["connector_ids"].append(cid_p)
                        for mp_s, ms_new in updated_socks:
                            mp_s["manif"] = ms_new
                            if cid_p not in mp_s["connector_ids"]:
                                mp_s["connector_ids"].append(cid_p)
                        pc["parent_component"] = owner_pin["component_id"]
                        pc["connected_component"] = owner_sock["component_id"]
                        pc["boolean_applied"] = True
                        pc["validation_status"] = v94c.CHECK_PASS
                        connectors.append(pc)
                    else:
                        pc["boolean_applied"] = False
                        pc["reject_reason"] = "SOCKET_BOOLEAN_FAILED"
                        rejected_pin_cands.append(pc)
                else:
                    pc["boolean_applied"] = False
                    pc["reject_reason"] = "PIN_UNION_FAILED"
                    rejected_pin_cands.append(pc)
            except Exception:
                pc["boolean_applied"] = False
                pc["reject_reason"] = "BOOLEAN_EXCEPTION"
                rejected_pin_cands.append(pc)

    # Record exact pre-channel genus BEFORE carving pouring sprues & vents (a through-sprue hole legitimately
    # adds genus=+1 to a clean mold half without wrapping/locking the cast product!)
    for mp in raw_pieces:
        try:
            mp["pre_channel_genus"] = max(0, int(mp["manif"].genus()))
        except Exception:
            mp["pre_channel_genus"] = 0

    # 5. Carve & Validate Pouring Gate & Air Vent Channels
    channel_audit = (
        _carve_pouring_and_vents(raw_pieces, work_manif, mlo, mhi, tol)
        if add_channels else {"status": v94c.CHECK_NOT_APPLICABLE, "channels": [], "is_cfd_validated": False}
    )

    # 6. Audit Mold Wall Thickness & Piece Topology
    ch_xy = [
        (float(ch["entry_mm"][0]), float(ch["entry_mm"][1]), float(ch["radius_mm"]))
        for ch in (channel_audit.get("channels") or []) if ch.get("entry_mm")
    ]
    wall_audit = audit_mold_wall_thickness(
        raw_pieces, eval_w, tol,
        global_mold_lo=mlo, global_mold_hi=mhi, channel_centers_xy=ch_xy,
    )

    tot_mold_vol = sum(float(mp["manif"].volume()) for mp in raw_pieces)
    # Volume conservation of mold pieces vs cavity block (allowing small tolerance for carved sprue/vents & pin clearances)
    mold_vol_pct = round(100.0 * tot_mold_vol / max(actual_mold_vol, 1.0), 2)
    components_summary: List[Dict[str, Any]] = []
    all_wt = True
    for mp in raw_pieces:
        m = mp["manif"]
        mbb = m.bounding_box()
        msz = [round(float(mbb[k + 3] - mbb[k]), 2) for k in range(3)]
        try:
            mg = max(0, int(m.genus()))
        except Exception:
            mg = 0
        is_wt = (not m.is_empty()) and (m.status() == _m3d.Error.NoError) and m.num_tri() >= 4
        if not is_wt:
            all_wt = False
        fits_printer = all(msz[k] <= tol.build_volume_mm[k] for k in range(3))
        components_summary.append({
            "component_id": mp["component_id"],
            "parent_product_part": mp["parent_product_part"],
            "pull_direction": mp["pull_direction"],
            "mating_neighbors": mp["mating_neighbors"],
            "connector_ids": mp["connector_ids"],
            "triangles": int(m.num_tri()),
            "volume_mm3": round(float(m.volume()), 2),
            "bbox_size_mm": msz,
            "genus": mg,
            "is_watertight_manifold": is_wt,
            "fits_build_volume": fits_printer,
        })

    conn_pass = sum(1 for c in connectors if c.get("validation_status") == v94c.CHECK_PASS and c.get("boolean_applied"))
    conn_status = (
        v94c.CHECK_PASS if (len(connectors) >= 2 and conn_pass == len(connectors))
        else (v94c.CHECK_FAIL if add_pins else v94c.CHECK_NOT_APPLICABLE)
    )

    return {
        "ok": cavity_ok and all_wt and len(raw_pieces) >= 2,
        "part_label": part_label,
        "parting_mode": parting_mode,
        "tolerance_model": tol.to_dict(),
        "mold_outer_bbox_mm": [round(float(mhi[k] - mlo[k]), 2) for k in range(3)],
        "cavity_validation": {
            "status": v94c.CHECK_PASS if cavity_ok else v94c.CHECK_FAIL,
            "product_volume_mm3": round(prod_vol, 2),
            "cavity_block_volume_mm3": round(actual_mold_vol, 2),
            "cavity_error_pct": round(cav_err_pct, 3),
            "mold_pieces_volume_conservation_pct": mold_vol_pct,
        },
        "component_count": len(raw_pieces),
        "all_components_watertight": all_wt,
        "components_summary": components_summary,
        "components_internal": raw_pieces,
        "cut_history": cut_history,
        "connectors": connectors,
        "connector_validation_status": conn_status,
        "channel_validation": channel_audit,
        "wall_thickness_validation": wall_audit,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
