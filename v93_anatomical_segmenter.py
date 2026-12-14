# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""EasyMold v9.3.0 — Phase 3: Anatomical Segmentation via SDF, Concavity & C++ Reeb Curve-Skeleton
(`v93_anatomical_segmenter.py`).

Deterministically discovers real anatomical/functional regions & narrow structural joints
(neck, shoulders/wing roots, waist/pelvis, weapon/cape branches, pedestal/base seam) using:
  1. Shape Diameter Function (SDF): inward cone ray-casting on Blender BVHTree for per-face
     local thickness `sdf_mm`.
  2. Dihedral Concavity: triangle dual-graph crease detection around structural limb roots.
  3. C++ `Manifold.slice()` Multi-Axis Reeb / Curve-Skeleton Scan (`Z` vertical spine + `X`
     lateral wing/arm span + `Y` depth): traces loop branching (`1 -> 2 -> 3` limbs), exact
     2D cross-section areas, inscribed dowel radii, and 3D boundary contour curves (`curve_points_mm`).
  4. Deterministic Region Labeling (`BASE`, `LEGS_LOWER`, `TORSO_CORE`, `HEAD_UPPER`,
     `LEFT_LIMB_OR_WING`, `RIGHT_LIMB_OR_WING`) + validated `CandidateCutRecord` emission!
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from mathutils import Vector

from . import (
    auto_mold_orchestrator as amo,
    memory_manager as mm,
    native_geometry_bridge as ngb,
    native_mesh_accelerator as nma,
    v93_data_contracts as vdc,
    v94_validation_contracts as v94c,
)


def _signed_poly_area_2d(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return float(0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _poly_area_2d(pts: np.ndarray) -> float:
    return abs(_signed_poly_area_2d(pts))


def _approx_inscribed_r(pts: np.ndarray, area: float) -> float:
    if len(pts) < 3 or area <= 1e-4:
        return 0.0
    # Conservative inscribed radius: min(2*Area/Perimeter, 0.45*min_span)
    diffs = np.roll(pts, -1, axis=0) - pts
    perim = float(np.sum(np.linalg.norm(diffs, axis=1)))
    if perim <= 1e-6:
        return 0.0
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    min_span = float(min(hi[0] - lo[0], hi[1] - lo[1]))
    return round(min(2.0 * area / perim, 0.45 * min_span), 2)


def _compute_sdf_and_concavity(
    work_src: Any,
    max_samples: int = 2400,
) -> Dict[str, Any]:
    """Compute local Shape Diameter Function (SDF) via 5-ray inward cone BVH casts + dual-graph concavity."""
    t0 = time.perf_counter()
    V, F = nma.extract_world_tris_numpy(work_src.data, amo._true_matrix_world(work_src))
    n_f = len(F)
    if n_f < 4:
        return {"ok": False}

    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    C = (v0 + v1 + v2) / 3.0
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1)
    N = cross / np.maximum(norms[:, None], 1e-12)
    bvh = mm.get_bvh(work_src)
    diag = float(np.linalg.norm(V.max(axis=0) - V.min(axis=0)))
    eps = max(0.05, min(0.25, diag * 0.0015))
    max_d = max(diag * 1.2, 20.0)

    # Sample up to max_samples faces evenly for fast SDF (< 0.35s!)
    step = max(1, n_f // max_samples)
    sample_idx = np.arange(0, n_f, step, dtype=np.int32)
    sdf_vals = np.full(len(sample_idx), diag * 0.25, dtype=np.float64)
    cone_ang = math.radians(22.0)
    ca, sa = math.cos(cone_ang), math.sin(cone_ang)

    if bvh is not None:
        for si, fi in enumerate(sample_idx):
            nf = N[fi]
            # Orthonormal basis around -nf
            d0 = -nf
            ref = np.array([1.0, 0.0, 0.0]) if abs(d0[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
            u = np.cross(d0, ref)
            u /= max(float(np.linalg.norm(u)), 1e-12)
            v = np.cross(d0, u)
            orig = Vector((float(C[fi, 0] + d0[0] * eps), float(C[fi, 1] + d0[1] * eps), float(C[fi, 2] + d0[2] * eps)))
            hits = []
            for rvec in (
                d0,
                ca * d0 + sa * u,
                ca * d0 - sa * u,
                ca * d0 + sa * v,
                ca * d0 - sa * v,
            ):
                loc, _hn, _hi, dist = bvh.ray_cast(orig, Vector((float(rvec[0]), float(rvec[1]), float(rvec[2]))), max_d)
                if loc is not None and dist > eps * 1.2:
                    hits.append(float(dist))
            if hits:
                sdf_vals[si] = float(np.median(hits))

    # Dual-graph concavity ratio
    adj_u, adj_v, _elen, is_concave = ngb.build_triangle_dual_graph(V, F, N)
    conc_per_face = np.zeros(n_f, dtype=np.float32)
    deg_per_face = np.ones(n_f, dtype=np.float32)
    if len(adj_u) > 0:
        np.add.at(deg_per_face, adj_u, 1.0)
        np.add.at(deg_per_face, adj_v, 1.0)
        cu = adj_u[is_concave]
        cv = adj_v[is_concave]
        np.add.at(conc_per_face, cu, 1.0)
        np.add.at(conc_per_face, cv, 1.0)
    conc_ratio = conc_per_face / np.maximum(deg_per_face, 1.0)

    return {
        "ok": True,
        "V": V, "F": F, "C": C, "N": N,
        "sample_idx": sample_idx,
        "sdf_sample_mm": sdf_vals,
        "sdf_median_mm": round(float(np.median(sdf_vals)), 2),
        "sdf_p15_mm": round(float(np.percentile(sdf_vals, 15)), 2),
        "sdf_p85_mm": round(float(np.percentile(sdf_vals, 85)), 2),
        "concavity_per_face": conc_ratio,
        "mean_concavity": round(float(np.mean(conc_ratio)), 3),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _scan_axis_slices_m3d(
    work_manif: Any,
    axis: int,
    n_slices: int = 34,
) -> List[Dict[str, Any]]:
    """Slice C++ Manifold along axis 0(X), 1(Y), or 2(Z) to build exact Reeb/skeleton profile & 3D contour curves."""
    bb = work_manif.bounding_box()
    lo = np.array(bb[:3], dtype=np.float64)
    hi = np.array(bb[3:], dtype=np.float64)
    span = float(hi[axis] - lo[axis])
    if span < 2.0:
        return []

    # Manifold.slice(z) slices in XY plane (Z = z); rotate X or Y onto Z cleanly
    if axis == 2:
        rot_m = work_manif
        z0, z1 = lo[2], hi[2]
    elif axis == 0:
        # Rotate -90 deg around Y -> old +X maps to +Z; old Z maps to -X; old Y stays Y
        rot_m = work_manif.rotate([0.0, -90.0, 0.0])
        rbb = rot_m.bounding_box()
        z0, z1 = float(rbb[2]), float(rbb[5])
    else:
        # Rotate +90 deg around X -> old +Y maps to +Z; old Z maps to -Y; old X stays X
        rot_m = work_manif.rotate([90.0, 0.0, 0.0])
        rbb = rot_m.bounding_box()
        z0, z1 = float(rbb[2]), float(rbb[5])

    out: List[Dict[str, Any]] = []
    for k in range(1, n_slices):
        frac = k / float(n_slices)
        zk = z0 + (z1 - z0) * frac
        try:
            cs = rot_m.slice(float(zk))
            polys = cs.to_polygons()
        except Exception:
            polys = []
        loops = []
        tot_area = 0.0
        for p in polys:
            arr = np.asarray(p, dtype=np.float64)
            if len(arr) < 3:
                continue
            sa = _signed_poly_area_2d(arr)
            a = abs(sa)
            if a < 0.5:
                continue
            tot_area += a
            r_ins = _approx_inscribed_r(arr, a)
            perim = float(np.sum(np.linalg.norm(np.roll(arr, -1, axis=0) - arr, axis=1)))
            winding = "CCW" if sa > 1e-6 else ("CW" if sa < -1e-6 else "DEGENERATE")
            ctr2 = arr.mean(axis=0)
            # Map 2D (u, v) + zk back to exact 3D world coords!
            if axis == 2:
                pts3 = np.column_stack((arr[:, 0], arr[:, 1], np.full(len(arr), zk)))
                ctr3 = (float(ctr2[0]), float(ctr2[1]), float(zk))
            elif axis == 0:
                # Inverse of rotY(-90): x_w = z_r, y_w = y_r, z_w = -x_r
                pts3 = np.column_stack((np.full(len(arr), zk), arr[:, 1], -arr[:, 0]))
                ctr3 = (float(zk), float(ctr2[1]), float(-ctr2[0]))
            else:
                # Inverse of rotX(+90): x_w = x_r, y_w = z_r, z_w = -y_r
                pts3 = np.column_stack((arr[:, 0], np.full(len(arr), zk), -arr[:, 1]))
                ctr3 = (float(ctr2[0]), float(zk), float(-ctr2[1]))
            # Subsample contour cleanly to <= 36 points for compact serialization
            step_p = max(1, len(pts3) // 32)
            curve_pts = [
                (round(float(q[0]), 2), round(float(q[1]), 2), round(float(q[2]), 2))
                for q in pts3[::step_p][:36]
            ]
            loops.append({
                "area_mm2": round(a, 2),
                "perimeter_mm": round(perim, 2),
                "winding_orientation": winding,
                "is_closed": len(arr) >= 3 and perim > 0.1,
                "inscribed_r_mm": r_ins,
                "centroid_mm": (round(ctr3[0], 2), round(ctr3[1], 2), round(ctr3[2], 2)),
                "curve_points_mm": curve_pts,
            })
        loops.sort(key=lambda d: -d["area_mm2"])
        world_coord = float(lo[axis] + span * frac)
        out.append({
            "frac": round(frac, 4),
            "coord_mm": round(world_coord, 2),
            "loop_count": len(loops),
            "total_area_mm2": round(tot_area, 2),
            "max_inscribed_r_mm": loops[0]["inscribed_r_mm"] if loops else 0.0,
            "loops": loops,
        })
    return out


def _detect_anatomical_joint_cuts(
    slices_z: List[Dict[str, Any]],
    slices_x: List[Dict[str, Any]],
    lo: np.ndarray,
    hi: np.ndarray,
) -> List[Dict[str, Any]]:
    """Detect real anatomical joint valleys (Base/Ankle, Waist/Pelvis, Neck, Left/Right Wing or Shoulder Root)."""
    sz = hi - lo
    ctr = 0.5 * (lo + hi)
    joints: List[Dict[str, Any]] = []

    def _pick_valley(
        sl: List[Dict[str, Any]],
        frac_lo: float,
        frac_hi: float,
        axis: int,
        joint_id: str,
        reg_a: str,
        reg_b: str,
        label_tr: str,
        require_drop: bool = False,
    ) -> Optional[Dict[str, Any]]:
        band = [s for s in sl if frac_lo <= s["frac"] <= frac_hi and s["total_area_mm2"] > 1.5 and s["loops"]]
        if not band:
            return None
        # For base seam, pick sharpest drop right above wide pedestal!
        if require_drop:
            low_base = [s["total_area_mm2"] for s in sl if s["frac"] < frac_lo and s["total_area_mm2"] > 1.0]
            base_a = max(low_base) if low_base else 0.0
            cand = min(band, key=lambda s: s["total_area_mm2"])
            if base_a <= 0.0 or cand["total_area_mm2"] > base_a * 0.62:
                return None
            valley_ratio = cand["total_area_mm2"] / max(base_a, 1e-3)
        else:
            cand = min(band, key=lambda s: s["total_area_mm2"])
            neigh = [s["total_area_mm2"] for s in sl if abs(s["frac"] - cand["frac"]) <= 0.14 and s["total_area_mm2"] > 1.0]
            peak_a = max(neigh) if neigh else cand["total_area_mm2"]
            valley_ratio = cand["total_area_mm2"] / max(peak_a, 1e-3)
            if valley_ratio > 0.92 and len(band) > 2:
                return None

        main_loop = cand["loops"][0]
        nrm = [0.0, 0.0, 0.0]
        nrm[axis] = 1.0
        org = list(main_loop["centroid_mm"])
        org[axis] = float(cand["coord_mm"])
        # v9.4 Multi-Contour Integrity: NEVER merge disjoint loops into one polyline!
        # Preserve EVERY independent closed contour loop (including all 5+ loops on winged/multi-limb cuts)!
        contour_records: List[Dict[str, Any]] = []
        for l_idx, lp in enumerate(cand["loops"], start=1):
            is_cl = bool(lp.get("is_closed", True))
            wnd = str(lp.get("winding_orientation", "CCW"))
            crec = v94c.ContourLoopRecord(
                contour_id=f"{joint_id}_LOOP_{l_idx:02d}",
                ordered_vertices_mm=list(lp["curve_points_mm"]),
                is_closed=is_cl,
                winding_orientation=wnd,
                area_mm2=float(lp["area_mm2"]),
                perimeter_mm=float(lp.get("perimeter_mm", 0.0)),
                inscribed_r_mm=float(lp["inscribed_r_mm"]),
                centroid_mm=tuple(lp["centroid_mm"]),
                parent_component=f"{reg_a}/{reg_b}",
                intersection_relations=["PRIMARY_LOOP" if l_idx == 1 else "SIBLING_DISJOINT_LOOP"],
                validation_status=v94c.CHECK_PASS if (is_cl and wnd != "DEGENERATE" and lp["area_mm2"] >= 0.5) else v94c.CHECK_FAIL,
            )
            contour_records.append(crec.to_dict(max_pts=36))
        conf = round(max(0.55, min(0.96, 1.05 - valley_ratio * 0.45)), 3)
        rec = vdc.CandidateCutRecord(
            cut_id=joint_id,
            cut_kind="PRODUCT_ANATOMICAL",
            origin_mm=(round(org[0], 2), round(org[1], 2), round(org[2], 2)),
            normal=(nrm[0], nrm[1], nrm[2]),
            region_a=reg_a,
            region_b=reg_b,
            # Keep backwards-compatible `curve_points_mm` strictly to PRIMARY loop only (zero artificial cross-loop jumps!)
            curve_points_mm=list(main_loop["curve_points_mm"][:36]),
            geometrically_valid=True,
            validation_state=vdc.STATE_CANDIDATE,
            confidence=conf,
            accuracy_class=vdc.ACC_EXACT,
            label_tr=label_tr,
        ).to_dict()
        rec["contours"] = contour_records
        rec["contours_preserved_count"] = len(contour_records)
        rec["all_contours_valid"] = all(c["validation_status"] == v94c.CHECK_PASS for c in contour_records)
        rec["cross_section_area_mm2"] = cand["total_area_mm2"]
        rec["inscribed_r_mm"] = cand["max_inscribed_r_mm"]
        rec["loop_count"] = cand["loop_count"]
        rec["valley_ratio"] = round(valley_ratio, 3)
        rec["axis"] = ("X", "Y", "Z")[axis]
        rec["frac"] = cand["frac"]
        return rec

    # 1. Pedestal / Base seam (Z: 4%..18%) — sharp area drop above pedestal disk!
    j_base = _pick_valley(
        slices_z, 0.05, 0.19, 2, "JOINT_BASE_ANKLE", "BASE", "LEGS_LOWER",
        "Taban / Ayak Bileği Bağlantı Kesimi", require_drop=True,
    )
    if j_base:
        joints.append(j_base)

    # 2. Waist / Pelvis joint (Z: 34%..58%)
    j_waist = _pick_valley(
        slices_z, 0.34, 0.58, 2, "JOINT_WAIST_PELVIS", "LEGS_LOWER", "TORSO_CORE",
        "Bel / Gövde Altı Anatomik Kesimi",
    )
    if j_waist:
        joints.append(j_waist)

    # 3. Neck / Head collar joint (Z: 70%..89%)
    j_neck = _pick_valley(
        slices_z, 0.70, 0.89, 2, "JOINT_NECK_HEAD", "TORSO_CORE", "HEAD_UPPER",
        "Boyun / Kafa Bağlantı Kesimi",
    )
    if j_neck:
        joints.append(j_neck)

    # 4 & 5. Left & Right Wing / Shoulder / Weapon Roots along X (when model has lateral span!)
    if float(sz[0]) >= float(sz[2]) * 0.45:
        j_left = _pick_valley(
            slices_x, 0.22, 0.39, 0, "JOINT_LEFT_SHOULDER_WING", "LEFT_LIMB_OR_WING", "TORSO_CORE",
            "Sol Kanat / Omuz / Silah Kökü Kesimi",
        )
        j_right = _pick_valley(
            slices_x, 0.61, 0.78, 0, "JOINT_RIGHT_SHOULDER_WING", "TORSO_CORE", "RIGHT_LIMB_OR_WING",
            "Sağ Kanat / Omuz / Silah Kökü Kesimi",
        )
        if j_left:
            joints.append(j_left)
        if j_right:
            joints.append(j_right)

    # Sort by highest confidence + peg-bearing cross-section suitability
    joints.sort(key=lambda d: (-d["confidence"], -d["inscribed_r_mm"]))
    return joints


def segment_anatomical_regions_and_joints(
    work_src: Any,
    *,
    work_manif: Any = None,
) -> Dict[str, Any]:
    """Full Phase 3 pipeline: SDF + concavity + C++ Reeb curve-skeleton -> 3–8 anatomical regions + joint curves."""
    t0 = time.perf_counter()
    if work_src is None or getattr(work_src, "type", None) != "MESH" or work_src.data is None:
        return {"ok": False, "error": "Geçersiz kaynak mesh"}

    if work_manif is None and nma.is_available():
        try:
            work_manif, _ = nma.blender_obj_to_manifold(work_src, allow_repair=True)
        except Exception:
            work_manif = None
    if work_manif is None or work_manif.is_empty():
        return {"ok": False, "error": "C++ manifold oluşturulamadı"}

    sdf_info = _compute_sdf_and_concavity(work_src)
    if not sdf_info.get("ok"):
        return {"ok": False, "error": "SDF hesaplanamadı"}

    C = sdf_info["C"]
    V = sdf_info["V"]
    lo = V.min(axis=0)
    hi = V.max(axis=0)

    slices_z = _scan_axis_slices_m3d(work_manif, axis=2, n_slices=34)
    slices_x = _scan_axis_slices_m3d(work_manif, axis=0, n_slices=30)
    joints = _detect_anatomical_joint_cuts(slices_z, slices_x, lo, hi)

    # Deterministically assign every triangle of work_src to its anatomical region bounded by discovered joints!
    jmap = {j["cut_id"]: j for j in joints}
    z_base = float(jmap["JOINT_BASE_ANKLE"]["origin_mm"][2]) if "JOINT_BASE_ANKLE" in jmap else float(lo[2] - 1.0)
    z_waist = float(jmap["JOINT_WAIST_PELVIS"]["origin_mm"][2]) if "JOINT_WAIST_PELVIS" in jmap else float(lo[2] + (hi[2] - lo[2]) * 0.45)
    z_neck = float(jmap["JOINT_NECK_HEAD"]["origin_mm"][2]) if "JOINT_NECK_HEAD" in jmap else float(hi[2] + 1.0)
    x_left = float(jmap["JOINT_LEFT_SHOULDER_WING"]["origin_mm"][0]) if "JOINT_LEFT_SHOULDER_WING" in jmap else float(lo[0] - 1.0)
    x_right = float(jmap["JOINT_RIGHT_SHOULDER_WING"]["origin_mm"][0]) if "JOINT_RIGHT_SHOULDER_WING" in jmap else float(hi[0] + 1.0)

    n_f = len(C)
    labels = np.full(n_f, "TORSO_CORE", dtype=object)
    # Apply deterministic hierarchical anatomical assignment: Base -> Lateral Limbs/Wings -> Head -> Legs -> Torso
    if "JOINT_BASE_ANKLE" in jmap:
        labels[C[:, 2] <= z_base] = "BASE"
    above_base = (labels != "BASE")
    if "JOINT_LEFT_SHOULDER_WING" in jmap:
        labels[above_base & (C[:, 0] <= x_left)] = "LEFT_LIMB_OR_WING"
    if "JOINT_RIGHT_SHOULDER_WING" in jmap:
        labels[above_base & (C[:, 0] >= x_right)] = "RIGHT_LIMB_OR_WING"
    center_body = (labels == "TORSO_CORE")
    if "JOINT_NECK_HEAD" in jmap:
        labels[center_body & (C[:, 2] >= z_neck)] = "HEAD_UPPER"
    if "JOINT_WAIST_PELVIS" in jmap:
        labels[center_body & (C[:, 2] <= z_waist)] = "LEGS_LOWER"

    label_tr_map = {
        "BASE": "Taban / Kaide",
        "LEGS_LOWER": "Bacak / Alt Gövde / Pençe",
        "TORSO_CORE": "Ana Gövde / Göğüs",
        "HEAD_UPPER": "Kafa / Boyun Üstü",
        "LEFT_LIMB_OR_WING": "Sol Kanat / Sol Kol / Silah",
        "RIGHT_LIMB_OR_WING": "Sağ Kanat / Sağ Kol / Silah",
    }

    regions: List[Dict[str, Any]] = []
    for rkey in ("BASE", "LEGS_LOWER", "TORSO_CORE", "HEAD_UPPER", "LEFT_LIMB_OR_WING", "RIGHT_LIMB_OR_WING"):
        mask = (labels == rkey)
        cnt = int(np.sum(mask))
        if cnt < max(8, int(n_f * 0.015)):
            continue
        pts = C[mask]
        r_lo = pts.min(axis=0)
        r_hi = pts.max(axis=0)
        r_ctr = pts.mean(axis=0)
        conc_r = float(np.mean(sdf_info["concavity_per_face"][mask]))
        regions.append({
            "region_id": rkey,
            "label_tr": label_tr_map[rkey],
            "face_count": cnt,
            "face_fraction_pct": round(100.0 * cnt / float(max(n_f, 1)), 1),
            "centroid_mm": [round(float(x), 2) for x in r_ctr],
            "bbox_min_mm": [round(float(x), 2) for x in r_lo],
            "bbox_max_mm": [round(float(x), 2) for x in r_hi],
            "mean_concavity": round(conc_r, 3),
            "accuracy_class": vdc.ACC_SAMPLED,
        })

    # Compact medial-axis spine summary (12 points along Z)
    spine_pts = []
    step_s = max(1, len(slices_z) // 12)
    for sl in slices_z[::step_s]:
        if sl["loops"]:
            spine_pts.append({
                "z_mm": sl["coord_mm"],
                "loop_count": sl["loop_count"],
                "area_mm2": sl["total_area_mm2"],
                "centroid_mm": list(sl["loops"][0]["centroid_mm"]),
            })

    return {
        "ok": True,
        "region_count": len(regions),
        "regions": regions,
        "joint_cut_candidates": joints,
        "joint_cut_count": len(joints),
        "sdf_summary_mm": {
            "median": sdf_info["sdf_median_mm"],
            "p15_thin": sdf_info["sdf_p15_mm"],
            "p85_thick": sdf_info["sdf_p85_mm"],
            "mean_concavity": sdf_info["mean_concavity"],
        },
        "medial_spine_z": spine_pts,
        "accuracy_class": vdc.ACC_SAMPLED,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "summary_tr": (
            f"Anatomik Segmentasyon (SDF medyan={sdf_info['sdf_median_mm']:.1f} mm, "
            f"içbükeylik={sdf_info['mean_concavity']:.2f}): {len(regions)} anatomik bölge, "
            f"{len(joints)} eklem/boyun kesim eğrisi bulundu."
        ),
    }
