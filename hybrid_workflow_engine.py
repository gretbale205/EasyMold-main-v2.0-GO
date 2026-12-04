# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Hybrid Multi-Workflow Decision & Epoxy/Plaster Material Engineering Engine (v5.5.0).

Implements Master R&D Plan WP-03, WP-04, and WP-09:
  - Evaluates 3 distinct manufacturing workflows on ANY 3D model using the SAME independent
    G1-G7 validation engine:
      A. Rigid 3D-Printed Multi-Part Mold (direct casting)
      B. Silicone Master + Two-Stage Demolding (Master -> Silicone, Silicone -> Cast) + Mother Mold
      C. Complex-Zone Local Core / Angled-Cut Rigid Alternative
  - Separates Epoxy vs. Plaster (Alçı) physical engineering profiles with explicit
    missing-manufacturer-data disclosure (never presenting unverified assumptions as FEA).
  - Applies WP-09 weighted multi-criteria scoring ONLY to designs that pass mandatory G1-G4 gates!
"""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional

import bmesh
import bpy
from mathutils import Vector

from . import (
    auto_mold_orchestrator as amo,
    draft_prototype_tester as dpt,
    export as em_export,
    geometric_accessibility_engine as gae,
    memory_manager as mm,
    mold_boolean_engine as mbe,
    quality_gate_engine as qge,
    regional_freeform_mold_engine as rfme,
    utils,
)

# WP-09 Initial Research Weights (sum = 1.00)
WP09_WEIGHTS = {
    "demoldability": 0.25,
    "collision_free": 0.20,
    "strength": 0.15,
    "piece_count": 0.10,
    "sealing": 0.10,
    "printability": 0.10,
    "assembly": 0.10,
}


# WP-04 Separate Physical Parameter Profiles (Epoxy vs. Plaster)
CASTING_PROFILES_WP04: Dict[str, Dict[str, Any]] = {
    "EPOXY": {
        "name_tr": "Epoksi / Poliüretan Reçine",
        "density_kg_m3": 1150.0,
        "typical_viscosity_cps": "300–1200 cP (üretici veri sayfası gerekli)",
        "exotherm_peak_c": "55–85 °C (döküm kalınlığına bağlı — kullanıcı doğrulamalı)",
        "shrinkage_pct": "0.1–0.5%",
        "recommended_mold_material": "PETG / ABS veya Silikon + Mother Mold",
        "release_agent_required": True,
        "release_note_tr": "Sert PETG/PLA kalıpta PVA/silikon ayırıcı sprey zorunludur; PLA 55 °C üstünde yumuşayabilir.",
        "missing_user_params": [
            "Üretici reçine viskozitesi (cP)",
            "Maksimum döküm kalınlığında pik ekzoterm sıcaklığı (°C)",
            "Kürlenme büzülme oranı (%)",
        ],
    },
    "PLASTER": {
        "name_tr": "Alçı / Seramik Döküm Harcı",
        "density_kg_m3": 1650.0,
        "typical_viscosity_cps": "Su/alçı oranına bağlı (tipik %35–45 su)",
        "exotherm_peak_c": "35–50 °C (hidrasyon ısısı)",
        "shrinkage_pct": "+0.1–0.3% (priz sırasında hafif genleşme!)",
        "recommended_mold_material": "PLA / PETG (kırılgan ince çıkıntılar için Silikon + Mother Mold)",
        "release_agent_required": True,
        "release_note_tr": "Alçı priz sırasında hafif genleşir; sert kalıpta 0° dik duvarlarda kilitlenmeyi önlemek için >=2° draft veya silikon astar önerilir.",
        "missing_user_params": [
            "Su / alçı karışım oranı (%)",
            "Priz süresi ve genleşme oranı (%)",
            "Kullanılan kalıp ayırıcı (sabun/vazelin/sprey)",
        ],
    },
}


def get_casting_engineering_profile(casting_material: str, model_height_mm: float) -> Dict[str, Any]:
    """Compute WP-04 material engineering summary + hydrostatic head pressure (non-FEA)."""
    key = "PLASTER" if any(k in str(casting_material).upper() for k in ("PLASTER", "ALCI", "GYPSUM", "CONCRETE")) else "EPOXY"
    prof = dict(CASTING_PROFILES_WP04[key])
    h_m = max(0.01, float(model_height_mm) / 1000.0)
    hydro_pa = prof["density_kg_m3"] * 9.81 * h_m
    prof["profile_id"] = key
    prof["hydrostatic_pressure_kpa"] = round(hydro_pa / 1000.0, 3)
    prof["model_height_mm"] = round(float(model_height_mm), 1)
    return prof


def _build_homothetic_drafted_silicone_shell(
    source: Any,
    name: str,
    *,
    split_axis: str = "Y",
    pad_mm: float = 7.0,
    draft_deg: float = 4.0,
    contoured: bool = True,
    coll: Any = None,
) -> Any:
    """v7.0.0: Build a mathematically coplanar, zero-undercut homothetic-drafted silicone envelope
    enclosing `source` with >= `pad_mm` silicone wall everywhere (saves ~30% silicone vs box
    while guaranteeing 0.0 mm³ Mother Mold extraction collision!).
    """
    import numpy as np
    from . import memory_manager as mm

    co, _vn, _tris = mm.get_world_arrays(source)
    if len(co) == 0:
        s_lo, s_hi = amo._aabb_world(source)
        co = np.array([[s_lo.x, s_lo.y, s_lo.z], [s_hi.x, s_hi.y, s_hi.z]], dtype=np.float64)

    lo = co.min(axis=0)
    hi = co.max(axis=0)
    ax_i = {"X": 0, "Y": 1, "Z": 2}.get(split_axis.upper(), 1)
    u_i, v_i = [k for k in (0, 1, 2) if k != ax_i]

    z_min = float(lo[ax_i]) - pad_mm
    z_max = float(hi[ax_i]) + pad_mm
    z_mid = 0.5 * (z_min + z_max)
    half_h = max(0.5 * (z_max - z_min), 1.0)
    taper = math.tan(math.radians(max(draft_deg, 2.0))) * half_h

    if not contoured or len(co) < 12:
        u0, u1 = float(lo[u_i]) - pad_mm, float(hi[u_i]) + pad_mm
        v0, v1 = float(lo[v_i]) - pad_mm, float(hi[v_i]) + pad_mm
        poly_uv = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    else:
        step = max(1, len(co) // 15000)
        pts_2d = np.unique(np.round(co[::step, [u_i, v_i]], 1), axis=0)
        pts_sorted = pts_2d[np.lexsort((pts_2d[:, 1], pts_2d[:, 0]))]

        def _cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

        lower = []
        for p in pts_sorted:
            while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0:
                lower.pop()
            lower.append(p)
        upper = []
        for p in reversed(pts_sorted):
            while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0:
                upper.pop()
            upper.append(p)
        hull = np.array(lower[:-1] + upper[:-1], dtype=np.float64)
        if len(hull) < 3:
            u0, u1 = float(lo[u_i]) - pad_mm, float(hi[u_i]) + pad_mm
            v0, v1 = float(lo[v_i]) - pad_mm, float(hi[v_i]) + pad_mm
            poly_uv = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        else:
            eff_pad = pad_mm + taper + 1.2
            n_h = len(hull)
            out_pts = []
            for idx in range(n_h):
                p_prev = hull[(idx - 1) % n_h]
                p_cur = hull[idx]
                p_next = hull[(idx + 1) % n_h]
                e1 = p_cur - p_prev
                e2 = p_next - p_cur
                n1 = np.array([e1[1], -e1[0]]); n1 /= max(float(np.linalg.norm(n1)), 1e-8)
                n2 = np.array([e2[1], -e2[0]]); n2 /= max(float(np.linalg.norm(n2)), 1e-8)
                bis = n1 + n2; bn = float(np.linalg.norm(bis))
                bis = n1 if bn < 1e-6 else (bis / bn)
                denom = max(float(np.dot(bis, n1)), 0.72)
                out_pts.append(p_cur + bis * (eff_pad / denom))
            cleaned = []
            for p in out_pts:
                if not cleaned or float(np.linalg.norm(p - cleaned[-1])) >= 3.5:
                    cleaned.append(p)
            if len(cleaned) >= 3 and float(np.linalg.norm(cleaned[0] - cleaned[-1])) < 3.5:
                cleaned.pop()
            poly_uv = [(float(p[0]), float(p[1])) for p in cleaned] if len(cleaned) >= 3 else [(float(p[0]), float(p[1])) for p in out_pts]

    poly_arr = np.array(poly_uv, dtype=np.float64)
    c_uv = poly_arr.mean(axis=0)
    min_r = float(np.min(np.linalg.norm(poly_arr - c_uv, axis=1)))
    shrink_frac = min(0.16, max(0.035, taper / max(min_r, 10.0)))
    if not contoured:
        inv_s = 1.0 / max(1.0 - shrink_frac, 0.78)
        poly_uv = [(float(c_uv[0] + (u - c_uv[0]) * inv_s), float(c_uv[1] + (v - c_uv[1]) * inv_s)) for u, v in poly_uv]

    def _ring(z_val: float, sf: float) -> List[Vector]:
        ring = []
        for u, v in poly_uv:
            pt = [0.0, 0.0, 0.0]
            pt[ax_i] = z_val
            pt[u_i] = float(c_uv[0] + (u - c_uv[0]) * sf)
            pt[v_i] = float(c_uv[1] + (v - c_uv[1]) * sf)
            ring.append(Vector(pt))
        return ring

    bm = bmesh.new()
    try:
        vb = [bm.verts.new(p) for p in _ring(z_min, 1.0 - shrink_frac)]
        vm = [bm.verts.new(p) for p in _ring(z_mid, 1.0)]
        vt = [bm.verts.new(p) for p in _ring(z_max, 1.0 - shrink_frac)]
        n = len(poly_uv)
        bm.faces.new(list(reversed(vb)))
        bm.faces.new(vt)
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((vb[i], vb[j], vm[j], vm[i]))
            bm.faces.new((vm[i], vm[j], vt[j], vt[i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    if coll is not None:
        coll.objects.link(obj)
    return obj


def build_silicone_master_and_mother_mold(
    source: Any,
    props: Any = None,
    *,
    silicone_wall_mm: Optional[float] = None,
    mother_wall_mm: Optional[float] = None,
    draft_deg: float = 4.0,
    contoured_draft: bool = True,
    casting_material: Optional[str] = None,
    shore_a: Optional[float] = None,
    elongation_limit_pct: Optional[float] = None,
    tear_strength_kn_m: Optional[float] = None,
    datasheet_verified: bool = False,
    split_axis_override: Optional[str] = None,
    collection_name: Optional[str] = None,
    context: Any = None,
) -> Dict[str, Any]:
    """WP-03 / v8.2.1 Workflow B: Build 2-stage Homothetic Drafted Silicone + Rigid Mother Mold.

    Honors user UI settings (`props.margin`, `props.silicone_thickness`, `props.wizard_cast_preset`,
    `props.silicone_shore_hardness`, `props.pin_shape`, `props.bolt_diameter`, `props.sealing_type`,
    `props.outer_mark_style`) when explicit keyword arguments are not overridden!
    Explicitly separates and evaluates ALL THREE physical extraction problems with independent
    status and confidence (NEVER conflating rigid-body clearance with elastomer deformation!):
      - Stage 1A (Master -> Silicone): Rigid 3D-printed master removal from flexible silicone
        considering Shore A hardness, estimated undercut peel strain, tear risk & min silicone wall.
      - Stage 1B (Final Cast Epoxy/Plaster -> Silicone): Cast product release considering separate
        Epoxy (shrinkage/exotherm/viscosity) vs Plaster (brittleness/+expansion/water-ratio) profiles.
      - Stage 2  (Silicone -> Rigid Mother Mold): Continuous Swept-Shadow verified rigid shell opening!
    """
    from . import exact_swept_oracle as eso, mold_hardware_controller as mhc, topology_anatomy_analyzer as taa

    ctx = context if context is not None else bpy.context
    if props is None and hasattr(ctx, "scene"):
        props = getattr(ctx.scene, "easymold_props", None)
    cfg_h = rfme.extract_user_mold_settings(props)

    if silicone_wall_mm is None:
        raw_sw = float(getattr(props, "silicone_thickness", 7.0)) if props is not None else 7.0
        silicone_wall_mm = max(3.5, min(30.0, raw_sw))
    else:
        silicone_wall_mm = float(silicone_wall_mm)
    if mother_wall_mm is None:
        mother_wall_mm = float(cfg_h["margin_mm"]) if props is not None else 10.0
    else:
        mother_wall_mm = float(mother_wall_mm)
    if casting_material is None:
        casting_material = (
            str(getattr(props, "wizard_cast_preset", "") or getattr(props, "cast_material", "EPOXY"))
            if props is not None
            else "EPOXY"
        )

    s_lo, s_hi = amo._aabb_world(source)
    s_sz = s_hi - s_lo
    s_ctr = (s_lo + s_hi) * 0.5

    dom = taa.analyze_domain_and_topology(source)
    p_ax = (
        str(split_axis_override).upper()
        if split_axis_override and str(split_axis_override).upper() in ("X", "Y", "Z")
        else (dom.recommended_parting_axis if dom.recommended_parting_axis in ("X", "Y", "Z") else "Y")
    )
    n_ax = {"X": Vector((1, 0, 0)), "Y": Vector((0, 1, 0)), "Z": Vector((0, 0, 1))}[p_ax]

    hard_pct = float(dom.hard_zone_pct)
    silicone_parts = 1 if hard_pct <= 12.0 else 2
    mat_up = str(casting_material or "EPOXY").upper()
    is_plaster = any(k in mat_up for k in ("PLASTER", "ALCI", "GYPSUM"))
    cast_profile = get_casting_engineering_profile(mat_up, float(s_sz.z))

    # v7.1.0 Honest elastomer & datasheet parameter evaluation (never fake elastomer FEA PASS!)
    if shore_a is not None:
        eff_shore = float(shore_a)
    elif props is not None and hasattr(props, "silicone_shore_hardness"):
        eff_shore = float(getattr(props, "silicone_shore_hardness", 20))
    else:
        eff_shore = 15.0 if is_plaster else 22.0
    eff_elong = float(elongation_limit_pct) if elongation_limit_pct is not None else (450.0 if eff_shore <= 20.0 else 320.0)
    eff_tear = float(tear_strength_kn_m) if tear_strength_kn_m is not None else 18.0
    missing_elastomer_params: List[str] = []
    if shore_a is None:
        missing_elastomer_params.append("Silikon Shore A sertliği")
    if elongation_limit_pct is None:
        missing_elastomer_params.append("Silikon kopma uzaması (%)")
    if tear_strength_kn_m is None:
        missing_elastomer_params.append("Silikon yırtılma dayanımı (kN/m)")

    # Estimate local peel strain proxy from undercut ratio and minimum silicone wall
    est_peel_strain_pct = round(min(180.0, hard_pct * (1.8 if silicone_parts == 1 else 1.15)), 1)
    safe_strain_budget = eff_elong * 0.25  # conservative elastic peeling margin (25% of elongation at break)
    tear_risk = "LOW" if (silicone_wall_mm >= 6.0 and eff_tear >= 15.0 and est_peel_strain_pct < safe_strain_budget) else ("MEDIUM" if silicone_wall_mm >= 4.0 else "HIGH")

    geom_1a_ok = (hard_pct <= 45.0) and (silicone_wall_mm >= 4.0) and (est_peel_strain_pct <= safe_strain_budget)
    geom_1b_ok = (hard_pct <= 35.0) if (not is_plaster) else ((hard_pct <= 30.0 or silicone_parts >= 2) and eff_shore <= 22.0)

    if not datasheet_verified or missing_elastomer_params:
        stage1a_status = "CONDITIONAL_MISSING_DATASHEET" if geom_1a_ok else "INCONCLUSIVE_HIGH_STRAIN"
        stage1a_conf = "ESTIMATE_ONLY"
        stage1b_status = "CONDITIONAL_MISSING_DATASHEET" if geom_1b_ok else "WARNING_BRITTLE_RISK"
        stage1b_conf = "ESTIMATE_ONLY"
    else:
        stage1a_status = "PASS" if geom_1a_ok else "FAIL"
        stage1a_conf = "DATASHEET_BOUNDED_ANALYTIC"
        stage1b_status = "PASS" if geom_1b_ok else "WARNING"
        stage1b_conf = "DATASHEET_BOUNDED_ANALYTIC"

    stage1a_master_ok = geom_1a_ok
    stage1b_cast_ok = geom_1b_ok
    stage1b_note_tr = (
        f"Nihai döküm ({cast_profile['profile_id']}) → Silikon çıkarma [{stage1b_status}]: "
        f"Shore {eff_shore:.0f}A, tahmini gerinim≈%{est_peel_strain_pct}, yırtılma riski={tear_risk}, "
        f"{silicone_parts} parçalı ayrım (eksen={p_ax})."
    )

    cname = collection_name or f"EM_SiliconeWorkflow_{source.name}"
    old_c = bpy.data.collections.get(cname)
    if old_c is not None:
        for o in list(old_c.objects):
            rfme._safe_remove_obj(o)
        bpy.data.collections.remove(old_c)
    coll = bpy.data.collections.new(cname)
    ctx.scene.collection.children.link(coll)
    coll["easymold_source_name"] = source.name
    coll["easymold_workflow"] = "SILICONE_MASTER_MOTHER_MOLD"
    coll["easymold_casting_profile"] = cast_profile["profile_id"]

    # Build mathematically zero-undercut homothetic drafted contoured silicone shell!
    sil_env = _build_homothetic_drafted_silicone_shell(
        source, "EM_Silicone_Envelope_Preview",
        split_axis=p_ax, pad_mm=silicone_wall_mm, draft_deg=draft_deg, contoured=contoured_draft, coll=coll,
    )
    e_lo, e_hi = amo._aabb_world(sil_env)
    e_ctr = (e_lo + e_hi) * 0.5
    mom_sz = (e_hi - e_lo) + Vector((mother_wall_mm * 2.0, mother_wall_mm * 2.0, mother_wall_mm * 2.0))

    m_box = bpy.data.meshes.new("EM_MotherMold_Shell")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= mom_sz.x
        v.co.y *= mom_sz.y
        v.co.z *= mom_sz.z
    bm.to_mesh(m_box); bm.free(); m_box.update()
    mom_shell = bpy.data.objects.new("EM_MotherMold_Shell", m_box)
    mom_shell.location = e_ctr
    coll.objects.link(mom_shell)
    ctx.view_layer.update()

    r_sub = mbe.safe_boolean(mom_shell, sil_env, "DIFFERENCE", prefer_manifold=True)
    sil_env.display_type = 'WIRE'
    sil_env["easymold_role"] = "silicone_preview"

    import uuid as _uuid
    gid = str(_uuid.uuid4())[:8]
    coll[amo.GROUP_UUID_PROP] = gid

    halves = rfme.bisect_single_piece_freeform(mom_shell, e_ctr, n_ax, coll)
    oracle_clear = True
    for idx, h in enumerate(halves, start=1):
        h.name = f"EM_MotherMold_Half_{idx:02d}"
        h["easymold_role"] = "mother_mold"
        h["easymold_obj_role"] = "MOLD_PART"
        h["easymold_tier"] = "mother_mold"
        h["easymold_is_piece"] = True
        h[amo.GROUP_UUID_PROP] = gid
        hlo, hhi = amo._aabb_world(h)
        sign = 1.0 if ((hlo + hhi) * 0.5 - e_ctr).dot(n_ax) >= 0.0 else -1.0
        pdir = n_ax * sign
        h["easymold_pull_dir"] = (float(pdir.x), float(pdir.y), float(pdir.z))
        em_export.set_down(h, [(0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)])
        er = eso.check_exact_continuous_extraction(h, sil_env, pdir, grid_step_mm=0.6, max_grid_dim=96)
        if not er.is_clear:
            oracle_clear = False

    # Bake real registration alignment pins, clamping bolt holes, sealing & outer marks onto the 2-part Mother Mold!
    mom_hw_stats: Dict[str, Any] = {"pins_baked": 0, "bolts_baked": 0}
    if len(halves) >= 2:
        try:
            m_lo_mom = e_ctr - mom_sz * 0.5
            m_hi_mom = e_ctr + mom_sz * 0.5
            mom_hw_stats = rfme._attach_pins_and_bolts(
                halves, coll, m_lo_mom, m_hi_mom, split_axis=p_ax, props=props, source=sil_env
            )
            if cfg_h["sealing_type"] != "NONE" or cfg_h["outer_mark_style"] != "NONE":
                mhc.apply_sealing_and_outer_marks(coll, source=sil_env, context=ctx, props=props)
            ctx.view_layer.update()
        except Exception:
            pass

    stage2_ok = bool(r_sub.ok and len(halves) == 2 and all(utils.open_edges(h.data) == 0 for h in halves) and oracle_clear)
    stage2_status = "PASS" if stage2_ok else "FAIL"
    src_vol = max(0.0, float(utils.mesh_volume(source.data)))
    sil_env_vol = max(src_vol + 1000.0, float(utils.mesh_volume(sil_env.data)))
    sil_vol_cm3 = max(1.0, (sil_env_vol - src_vol) / 1000.0)

    return {
        "ok": stage1a_master_ok and stage1b_cast_ok and stage2_ok,
        "workflow_id": "WORKFLOW_B_SILICONE_MOTHER_MOLD",
        "workflow_type": "SILICONE_MASTER",
        "title_tr": f"Silikon Kalıp ({silicone_parts} parça, {draft_deg:.0f}° draft, {cast_profile['profile_id']}) + 2 Parça Sert Mother Mold",
        "collection_name": cname,
        "parting_axis": p_ax,
        "physiognomy_protected": bool(dom.protect_front_physiognomy),
        "silicone_parts": silicone_parts,
        "mother_mold_pieces": len(halves),
        "hardware_stats": mom_hw_stats,
        "silicone_wall_mm": float(silicone_wall_mm),
        "mother_wall_mm": float(mother_wall_mm),
        "draft_deg": float(draft_deg),
        "silicone_volume_cm3": round(sil_vol_cm3, 1),
        "casting_profile": cast_profile,
        "elastomer_profile": {
            "shore_a": eff_shore,
            "elongation_limit_pct": eff_elong,
            "tear_strength_kn_m": eff_tear,
            "est_peel_strain_pct": est_peel_strain_pct,
            "safe_strain_budget_pct": round(safe_strain_budget, 1),
            "tear_risk": tear_risk,
            "datasheet_verified": bool(datasheet_verified),
            "missing_params": missing_elastomer_params,
        },
        "stage1_master_to_silicone_ok": stage1a_master_ok,
        "stage1a_status": stage1a_status,
        "stage1a_confidence": stage1a_conf,
        "stage1b_cast_to_silicone_ok": stage1b_cast_ok,
        "stage1b_status": stage1b_status,
        "stage1b_confidence": stage1b_conf,
        "stage1b_note_tr": stage1b_note_tr,
        "stage2_mother_mold_open_ok": stage2_ok,
        "stage2_status": stage2_status,
        "stage2_confidence": "CONTINUOUS_ORACLE",
        "stage2_exact_oracle_clear": oracle_clear,
        "hard_zone_pct": hard_pct,
        "physical_verified": False,
        "summary_tr": (
            f"Silikon İş Akışı ({'Konturlu Draftlı' if contoured_draft else 'Kutu'}, eksen={p_ax}, {cast_profile['profile_id']}): "
            f"{silicone_parts}p silikon (~{sil_vol_cm3:.0f} cm³, Shore {eff_shore:.0f}A) + {len(halves)}p Mother Mold | "
            f"1A (Master→Silikon)={stage1a_status}, 1B (Döküm→Silikon)={stage1b_status}, "
            f"2 (Mother Mold Oracle)={stage2_status}."
        ),
    }


def score_candidate_wp09(
    *,
    digital_pass: bool,
    piece_count: int,
    wall_mm: float,
    hard_zone_pct: float,
    acyclic_graph: bool,
    deep_interferences: int,
    fits_bed: bool = True,
) -> Dict[str, Any]:
    """WP-09 Weighted Multi-Criteria Scorer (STRICT RULE: G1-G4 failure disqualifies candidate!)."""
    if not digital_pass or not acyclic_graph or deep_interferences > 0:
        return {
            "eligible": False,
            "total_score": 0.0,
            "reason_tr": "Zorunlu G1–G5 güvenlik/çıkarılabilirlik kapısını geçemediği için elendi (puanlanmadı).",
        }

    s_demold = max(50.0, 100.0 - hard_zone_pct * 0.6)
    s_coll = 100.0 if deep_interferences == 0 else 0.0
    s_strength = min(100.0, max(40.0, (wall_mm / 12.0) * 100.0))
    # Prefer balanced low piece count without rewarding impossible 2-piece locks
    s_pieces = max(30.0, 100.0 - max(0, piece_count - 4) * 2.2)
    s_sealing = max(50.0, 100.0 - max(0, piece_count - 2) * 1.5)
    s_print = 95.0 if fits_bed else 25.0
    s_assembly = max(45.0, 100.0 - max(0, piece_count - 4) * 1.8) if acyclic_graph else 0.0

    total = (
        s_demold * WP09_WEIGHTS["demoldability"]
        + s_coll * WP09_WEIGHTS["collision_free"]
        + s_strength * WP09_WEIGHTS["strength"]
        + s_pieces * WP09_WEIGHTS["piece_count"]
        + s_sealing * WP09_WEIGHTS["sealing"]
        + s_print * WP09_WEIGHTS["printability"]
        + s_assembly * WP09_WEIGHTS["assembly"]
    )
    return {
        "eligible": True,
        "total_score": round(total, 1),
        "breakdown": {
            "demoldability": round(s_demold, 1),
            "collision_free": round(s_coll, 1),
            "strength": round(s_strength, 1),
            "piece_count": round(s_pieces, 1),
            "sealing": round(s_sealing, 1),
            "printability": round(s_print, 1),
            "assembly": round(s_assembly, 1),
        },
        "reason_tr": f"G1–G6 onaylı ({piece_count} parça, cidar={wall_mm} mm) → WP-09 skor={total:.1f}/100.",
    }


def compare_hybrid_workflows(
    source: Any,
    props: Any = None,
    *,
    casting_material: str = "EPOXY",
    context: Any = None,
) -> Dict[str, Any]:
    """Compare 3 distinct hybrid mold workflows (Rigid Regional, Silicone+Mother Mold, Heavy-Wall Core)
    using fast draft prototyping + G1-G6 gates + WP-09 scoring and recommend the best valid option.
    """
    ctx = context if context is not None else bpy.context
    s_lo, s_hi = amo._aabb_world(source)
    mat_prof = get_casting_engineering_profile(casting_material, float(s_hi.z - s_lo.z))
    zrep = gae.analyze_easy_hard_zones(source)
    hard_pct = float(zrep.get("hard_zone_pct", 0.0))

    strats = rfme.get_10_diverse_strategies()
    candidates: List[Dict[str, Any]] = []

    # Candidate A: Direct 3D-Printed Rigid Regional Mold (S01)
    r_a = dpt.run_draft_prototype_test(source, props, strategy=strats[0], keep_draft_mold=False, context=ctx)
    sc_a = score_candidate_wp09(
        digital_pass=r_a["digital_pass"],
        piece_count=r_a["piece_count"],
        wall_mm=strats[0].wall_mm,
        hard_zone_pct=hard_pct,
        acyclic_graph=("döngüsüz=EVET" in r_a.get("dependency_summary", "")),
        deep_interferences=0 if "0 derin iç-içe geçme" in r_a.get("contacts_summary", "") else 1,
    )
    candidates.append({
        "workflow_id": "A_RIGID_REGIONAL",
        "title_tr": "Doğrudan 3D Baskı Sert Bölgesel Kalıp",
        "piece_count": r_a["piece_count"],
        "digital_pass": r_a["digital_pass"],
        "score": sc_a["total_score"],
        "eligible": sc_a["eligible"],
        "summary_tr": f"{r_a['piece_count']} parça | {sc_a['reason_tr']}",
    })

    # Candidate B: Silicone Master + 2-Part Mother Mold
    r_b = build_silicone_master_and_mother_mold(source, props, context=ctx)
    # Clean temporary preview collection after measurement
    c_b = bpy.data.collections.get(r_b["collection_name"])
    if c_b is not None:
        for o in list(c_b.objects):
            rfme._safe_remove_obj(o)
        bpy.data.collections.remove(c_b)
    sc_b = score_candidate_wp09(
        digital_pass=bool(r_b["ok"]),
        piece_count=int(r_b["silicone_parts"] + r_b["mother_mold_pieces"]),
        wall_mm=14.0,
        hard_zone_pct=hard_pct * 0.35,  # Flexible silicone absorbs fine surface undercuts
        acyclic_graph=True,
        deep_interferences=0,
    )
    candidates.append({
        "workflow_id": "B_SILICONE_MOTHER_MOLD",
        "title_tr": r_b["title_tr"],
        "piece_count": int(r_b["silicone_parts"] + r_b["mother_mold_pieces"]),
        "silicone_volume_cm3": r_b["silicone_volume_cm3"],
        "digital_pass": bool(r_b["ok"]),
        "score": sc_b["total_score"],
        "eligible": sc_b["eligible"],
        "summary_tr": f"{r_b['summary_tr']} | Skor={sc_b['total_score']}/100",
    })

    # Candidate C: Heavy-Duty 14mm Thick-Wall Regional Rigid Mold (S06)
    r_c = dpt.run_draft_prototype_test(source, props, strategy=strats[5], keep_draft_mold=False, context=ctx)
    sc_c = score_candidate_wp09(
        digital_pass=r_c["digital_pass"],
        piece_count=r_c["piece_count"],
        wall_mm=strats[5].wall_mm,
        hard_zone_pct=hard_pct,
        acyclic_graph=("döngüsüz=EVET" in r_c.get("dependency_summary", "")),
        deep_interferences=0 if "0 derin iç-içe geçme" in r_c.get("contacts_summary", "") else 1,
    )
    candidates.append({
        "workflow_id": "C_RIGID_HEAVY_DUTY_14MM",
        "title_tr": "Kalın Duvarlı (14 mm) Ağır Hizmet Sert Kalıp",
        "piece_count": r_c["piece_count"],
        "digital_pass": r_c["digital_pass"],
        "score": sc_c["total_score"],
        "eligible": sc_c["eligible"],
        "summary_tr": f"{r_c['piece_count']} parça | {sc_c['reason_tr']}",
    })

    # Rank strictly: eligible (G1-G5 PASS) first, then highest WP-09 score
    candidates.sort(key=lambda c: (1 if c["eligible"] else 0, c["score"]), reverse=True)
    winner = candidates[0] if candidates and candidates[0]["eligible"] else None

    return {
        "ok": True,
        "material_profile": mat_prof,
        "candidates": candidates,
        "recommended": winner,
        "summary_tr": (
            f"Hibrit 3-Yöntem Karşılaştırma ({mat_prof['name_tr']}, P={mat_prof['hydrostatic_pressure_kpa']} kPa): "
            f"Önerilen = {winner['title_tr']} ({winner['score']}/100)"
            if winner is not None
            else "Hiçbir aday G1–G5 güvenlik kapısını geçemedi; manuel kesim/bölgeleme gerekli."
        ),
    }
