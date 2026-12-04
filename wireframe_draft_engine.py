# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Two-Stage Mold Creation — Stage A Lightweight Wireframe Draft Preview (FAZ 3).

Creates a super-lightweight (<0.05s, ZERO heavy Boolean operations) wireframe
mold design preview (`EM_Draft_<model>`) showing:
- Outer mold boundary wireframe box
- Editable cut plane frames (user can move/rotate/add/delete before confirming!)
- Registration pin markers
- Pouring channel & air vent guide lines
- Opening direction indicator arrows

Stage B (`confirm_draft_and_build_mold`) reads the user's edited draft parameters
and executes the real baked mold generation (`auto_mold_orchestrator.auto_generate_mold`).
"""
from typing import Any, Dict, List, Optional, Tuple

import bmesh
import bpy
from mathutils import Matrix, Vector

from . import (
    advanced_topology_analyzer as ata,
    auto_mold_orchestrator as amo,
    draft_heatmap_engine,
    symmetric_cut_engine,
    utils,
)

DRAFT_PREFIX = "EM_Draft_"


def _make_wire_box(name: str, lo: Vector, hi: Vector) -> Any:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    vs = [
        bm.verts.new((lo.x, lo.y, lo.z)), bm.verts.new((hi.x, lo.y, lo.z)),
        bm.verts.new((hi.x, hi.y, lo.z)), bm.verts.new((lo.x, hi.y, lo.z)),
        bm.verts.new((lo.x, lo.y, hi.z)), bm.verts.new((hi.x, lo.y, hi.z)),
        bm.verts.new((hi.x, hi.y, hi.z)), bm.verts.new((lo.x, hi.y, hi.z)),
    ]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for a, b in edges:
        bm.edges.new((vs[a], vs[b]))
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return mesh


def _make_wire_line(name: str, p0: Vector, p1: Vector) -> Any:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    v0 = bm.verts.new(p0)
    v1 = bm.verts.new(p1)
    bm.edges.new((v0, v1))
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return mesh


def create_mold_draft_wireframe(source: Any, context: Any = None) -> Dict[str, Any]:
    """STAGE A: Build lightweight wireframe mold draft (zero heavy booleans!)."""
    ctx = context if context is not None else bpy.context
    source = amo.resolve_real_source(ctx, source)
    if source is None or getattr(source, "type", None) != "MESH" or len(source.data.vertices) < 3:
        return {"ok": False, "summary_tr": "Taslak oluşturmak için geçerli bir 3D mesh seçin."}

    props = getattr(getattr(ctx, "scene", None), "easymold_props", None)
    margin = float(getattr(props, "margin", 10.0)) if props is not None else 10.0
    wpc = str(getattr(props, "wizard_part_count", "AUTO")) if props is not None else "AUTO"
    nx = max(1, min(12, int(getattr(props, "draft_parts_x", 2)))) if props is not None else 2
    ny = max(1, min(12, int(getattr(props, "draft_parts_y", 2)))) if props is not None else 2
    nz = max(1, min(12, int(getattr(props, "draft_parts_z", 1)))) if props is not None else 1

    sem = ata.analyze_model_semantic(source)
    from . import topology_anatomy_analyzer as taa, memory_manager as mm
    dom = taa.analyze_domain_and_topology(source)
    draft_rep = draft_heatmap_engine.analyze_draft_and_silhouette(source, pull_axis=dom.recommended_parting_axis, paint=True)

    coll_name = f"{DRAFT_PREFIX}{source.name}"
    old = bpy.data.collections.get(coll_name)
    if old is not None:
        utils.delete_collection(old)
    coll = bpy.data.collections.new(coll_name)
    bpy.context.scene.collection.children.link(coll)
    coll["easymold_draft_source"] = source.name
    # v6.2.0: Protect front physiognomy on bilateral anatomical models instead of slicing down the face!
    coll["easymold_draft_split_axis"] = dom.recommended_parting_axis if dom.protect_front_physiognomy else sem.recommended_split_axis
    coll["easymold_draft_domain"] = dom.domain
    coll["easymold_draft_workflow"] = dom.recommended_workflow
    coll["easymold_draft_rec_parts"] = int(sem.mold_part_recommendation)
    mm.enforce_memory_budget()
    coll["easymold_draft_wpc"] = wpc
    coll["easymold_draft_nx"] = nx
    coll["easymold_draft_ny"] = ny
    coll["easymold_draft_nz"] = nz

    lo, hi = amo._aabb_world(source)
    m_lo = lo - Vector((margin, margin, margin))
    m_hi = hi + Vector((margin, margin, margin))
    mid = (m_lo + m_hi) * 0.5
    size = m_hi - m_lo

    # 1. Outer mold boundary wireframe
    box_obj = bpy.data.objects.new(f"{DRAFT_PREFIX}Boundary", _make_wire_box(f"{DRAFT_PREFIX}Boundary", m_lo, m_hi))
    box_obj.display_type = 'WIRE'
    box_obj.hide_render = True
    coll.objects.link(box_obj)

    # 2. Split / Grid planes wireframe (v6.2.0: honors physiognomy-protected split axis!)
    ax = str(coll.get("easymold_draft_split_axis", sem.recommended_split_axis))
    ax = ax if ax in ("X", "Y", "Z") else "Y"
    ax_vec = {'X': Vector((1, 0, 0)), 'Y': Vector((0, 1, 0)), 'Z': Vector((0, 0, 1))}[ax]
    plane_span = max(size) * 1.1
    grid_planes_created = 0

    def _add_draft_plane(name: str, origin: Vector, normal: Vector, axis_tag: str) -> Any:
        nonlocal grid_planes_created
        po = bpy.data.objects.new(name, symmetric_cut_engine._make_plane_wire_mesh(name, plane_span))
        symmetric_cut_engine._orient_plane_obj(po, origin, normal)
        po.display_type = 'WIRE'
        po.hide_render = True
        po["easymold_draft_grid_axis"] = axis_tag
        coll.objects.link(po)
        grid_planes_created += 1
        return po

    if wpc == "CUSTOM_XYZ":
        for i in range(1, nx):
            x_pos = m_lo.x + size.x * (float(i) / float(nx))
            _add_draft_plane(f"{DRAFT_PREFIX}GridX_{i:02d}", Vector((x_pos, mid.y, mid.z)), Vector((1, 0, 0)), "X")
        for j in range(1, ny):
            y_pos = m_lo.y + size.y * (float(j) / float(ny))
            _add_draft_plane(f"{DRAFT_PREFIX}GridY_{j:02d}", Vector((mid.x, y_pos, mid.z)), Vector((0, 1, 0)), "Y")
        for k in range(1, nz):
            z_pos = m_lo.z + size.z * (float(k) / float(nz))
            _add_draft_plane(f"{DRAFT_PREFIX}GridZ_{k:02d}", Vector((mid.x, mid.y, z_pos)), Vector((0, 0, 1)), "Z")
    elif wpc == "9":
        hb = max(5.0, float(getattr(props, "tier_bottom_height_pct", 33.3))) if props else 33.3
        hm = max(5.0, float(getattr(props, "tier_middle_height_pct", 33.4))) if props else 33.4
        ht = max(5.0, float(getattr(props, "tier_top_height_pct", 33.3))) if props else 33.3
        hs = max(hb + hm + ht, 1e-6)
        for i in (1, 2):
            x_pos = m_lo.x + size.x * (float(i) / 3.0)
            _add_draft_plane(f"{DRAFT_PREFIX}GridX_{i:02d}", Vector((x_pos, mid.y, mid.z)), Vector((1, 0, 0)), "X")
        for idx_z, zf in enumerate((hb / hs, (hb + hm) / hs), 1):
            z_pos = m_lo.z + size.z * zf
            _add_draft_plane(f"{DRAFT_PREFIX}GridZ_{idx_z:02d}", Vector((mid.x, mid.y, z_pos)), Vector((0, 0, 1)), "Z")
    elif wpc == "8":
        _add_draft_plane(f"{DRAFT_PREFIX}CutPlane_X", mid, Vector((1, 0, 0)), "X")
        _add_draft_plane(f"{DRAFT_PREFIX}CutPlane_Y", mid, Vector((0, 1, 0)), "Y")
        _add_draft_plane(f"{DRAFT_PREFIX}CutPlane_Z", mid, Vector((0, 0, 1)), "Z")
    elif wpc == "6":
        _add_draft_plane(f"{DRAFT_PREFIX}CutPlane_{ax}", mid, ax_vec, ax)
        other_i = [k for k in (0, 1, 2) if k != {'X': 0, 'Y': 1, 'Z': 2}[ax]]
        long_o = other_i[0] if size[other_i[0]] >= size[other_i[1]] else other_i[1]
        o_tag = ('X', 'Y', 'Z')[long_o]
        o_vec = {'X': Vector((1, 0, 0)), 'Y': Vector((0, 1, 0)), 'Z': Vector((0, 0, 1))}[o_tag]
        for idx_o, f in enumerate((1.0 / 3.0, 2.0 / 3.0), 1):
            pt = mid.copy()
            pt[long_o] = m_lo[long_o] + size[long_o] * f
            _add_draft_plane(f"{DRAFT_PREFIX}Grid{o_tag}_{idx_o:02d}", pt, o_vec, o_tag)
    elif wpc == "4":
        _add_draft_plane(f"{DRAFT_PREFIX}CutPlane_X", mid, Vector((1, 0, 0)), "X")
        _add_draft_plane(f"{DRAFT_PREFIX}CutPlane_Y", mid, Vector((0, 1, 0)), "Y")
    else:
        _add_draft_plane(f"{DRAFT_PREFIX}CutPlane_{ax}", mid, ax_vec, ax)

    # 3. Pouring channel guide line (top cavity -> outer top wall)
    pour_obj = bpy.data.objects.new(
        f"{DRAFT_PREFIX}PourGuide",
        _make_wire_line(f"{DRAFT_PREFIX}PourGuide", Vector((mid.x, mid.y, hi.z)), Vector((mid.x, mid.y, m_hi.z + 6.0))),
    )
    pour_obj.display_type = 'WIRE'
    coll.objects.link(pour_obj)

    # 4. Air vent guide line
    vent_x = mid.x + min(size.x * 0.2, 12.0)
    vent_obj = bpy.data.objects.new(
        f"{DRAFT_PREFIX}VentGuide",
        _make_wire_line(f"{DRAFT_PREFIX}VentGuide", Vector((vent_x, mid.y, hi.z)), Vector((vent_x, mid.y, m_hi.z + 4.0))),
    )
    vent_obj.display_type = 'WIRE'
    coll.objects.link(vent_obj)

    # 5. Opening direction arrow lines (+ax and -ax)
    for sign, tag in ((1.0, "Pos"), (-1.0, "Neg")):
        p0 = mid + ax_vec * (size[{'X': 0, 'Y': 1, 'Z': 2}[ax]] * 0.55 * sign)
        p1 = p0 + ax_vec * (15.0 * sign)
        arr = bpy.data.objects.new(f"{DRAFT_PREFIX}PullDir_{tag}", _make_wire_line(f"{DRAFT_PREFIX}PullDir_{tag}", p0, p1))
        arr.display_type = 'WIRE'
        coll.objects.link(arr)

    # 6. Clamping bolt guides perpendicular to split axis (EM_Draft_Bolt_01..04)
    s_idx = {'X': 0, 'Y': 1, 'Z': 2}[ax]
    u_idx, v_idx = [k for k in (0, 1, 2) if k != s_idx]
    inset = max(min(margin * 0.45, 5.0), 3.0)
    for b_idx, (cu, cv) in enumerate((
        (m_lo[u_idx] + inset, m_lo[v_idx] + inset),
        (m_hi[u_idx] - inset, m_lo[v_idx] + inset),
        (m_lo[u_idx] + inset, m_hi[v_idx] - inset),
        (m_hi[u_idx] - inset, m_hi[v_idx] - inset),
    ), 1):
        b0 = Vector((0.0, 0.0, 0.0)); b1 = Vector((0.0, 0.0, 0.0))
        b0[s_idx] = m_lo[s_idx] - 3.0; b1[s_idx] = m_hi[s_idx] + 3.0
        b0[u_idx] = b1[u_idx] = cu; b0[v_idx] = b1[v_idx] = cv
        bo = bpy.data.objects.new(f"{DRAFT_PREFIX}Bolt_{b_idx:02d}", _make_wire_line(f"{DRAFT_PREFIX}Bolt_{b_idx:02d}", b0, b1))
        bo.display_type = 'WIRE'
        coll.objects.link(bo)

    # 7. Asymmetric alignment pin guides on parting plane (EM_Draft_Pin_01..02)
    pin_shape = str(getattr(props, "pin_shape", "CONICAL")) if props is not None else "CONICAL"
    for p_idx, (pu, pv) in enumerate((
        (m_lo[u_idx] + inset, mid[v_idx] + (m_hi[v_idx] - mid[v_idx]) * 0.55),
        (m_hi[u_idx] - inset, mid[v_idx] - (mid[v_idx] - m_lo[v_idx]) * 0.35),
    ), 1):
        ploc = Vector((0.0, 0.0, 0.0))
        ploc[s_idx] = mid[s_idx]; ploc[u_idx] = pu; ploc[v_idx] = pv
        po = bpy.data.objects.new(
            f"{DRAFT_PREFIX}Pin_{p_idx:02d}_{pin_shape}",
            _make_wire_line(f"{DRAFT_PREFIX}Pin_{p_idx:02d}", ploc - ax_vec * 4.0, ploc + ax_vec * 4.0),
        )
        po.display_type = 'WIRE'
        coll.objects.link(po)

    grid_info = f" ({nx}×{ny}×{nz} = {nx*ny*nz} parça ızgara, {grid_planes_created} düzlem)" if wpc == "CUSTOM_XYZ" else f" ({grid_planes_created} kesim düzlemi)"
    return {
        "ok": True,
        "collection": coll.name,
        "split_axis": ax,
        "pin_shape": pin_shape,
        "grid_planes": grid_planes_created,
        "recommended_parts": sem.mold_part_recommendation,
        "undercut_ratio": round(draft_rep.undercut_ratio, 4),
        "summary_tr": (
            f"Tel kafes taslak hazır ({coll.name}){grid_info}: eksen={ax}, 4 cıvata + 2 {pin_shape} pim önizlemesi. "
            "X/Y/Z kesim ekleyip 'Kalıbı Oluştur'a basın."
        ),
    }


def add_live_draft_cut(
    axis: str = "X",
    source: Any = None,
    context: Any = None,
    *,
    angle_deg: float = 0.0,
    at_cursor: bool = False,
) -> Dict[str, Any]:
    """Add an instant live X/Y/Z (or angled) cut plane to the active Draft or SELECTED mold collection!"""
    ctx = context if context is not None else bpy.context
    src = amo.resolve_real_source(ctx, source)
    ax = axis.upper() if axis.upper() in ("X", "Y", "Z") else "X"

    # Find active draft collection if any
    draft_coll = None
    if src is not None:
        draft_coll = bpy.data.collections.get(f"{DRAFT_PREFIX}{src.name}")
    if draft_coll is None:
        dcs = [c for c in bpy.data.collections if c.name.startswith(DRAFT_PREFIX)]
        draft_coll = dcs[-1] if dcs else None

    if draft_coll is not None:
        ref_src = src or bpy.data.objects.get(str(draft_coll.get("easymold_draft_source", "")))
        if ref_src is not None:
            lo, hi = amo._aabb_world(ref_src)
            mid = (lo + hi) * 0.5
            span = max((hi - lo).length, 40.0) * 1.2
            step_mm = max((hi - lo)[{'X': 0, 'Y': 1, 'Z': 2}[ax]] * 0.15, 6.0)
        else:
            mid = Vector((0.0, 0.0, 0.0))
            span = 100.0
            step_mm = 10.0
        existing_ax = [o for o in draft_coll.objects if str(o.get("easymold_live_cut_axis", "")) == ax]
        idx = len(existing_ax) + 1
        cname = f"{DRAFT_PREFIX}LiveCut_{ax}" if idx == 1 else f"{DRAFT_PREFIX}LiveCut_{ax}_{idx:02d}"
        ax_vec = {'X': Vector((1, 0, 0)), 'Y': Vector((0, 1, 0)), 'Z': Vector((0, 0, 1))}[ax]
        # Offset subsequent cuts along same axis slightly so multiple cuts don't overlap identically
        shift_sign = 0 if idx == 1 else (1 if idx % 2 == 0 else -1)
        shift_mult = (idx // 2) * shift_sign
        origin = mid + ax_vec * (step_mm * shift_mult)
        cobj = bpy.data.objects.new(cname, symmetric_cut_engine._make_plane_wire_mesh(cname, span))
        symmetric_cut_engine._orient_plane_obj(cobj, origin, ax_vec)
        cobj.display_type = 'WIRE'
        cobj.hide_render = True
        cobj["easymold_live_cut_axis"] = ax
        draft_coll.objects.link(cobj)
        return {"ok": True, "mode": "DRAFT", "axis": ax, "object": cobj.name, "summary_tr": f"Taslağa canlı {ax} kesim düzlemi eklendi ({cname})."}

    # Stage 19: If no draft exists and a mold already exists, add an EDITABLE, bolt-safe cut plane
    # and select it so the user can move/position it BEFORE clicking "Kesimleri Uygula"!
    mold_coll = amo.resolve_mold_group(context=ctx, source=src)
    offset_mm = [0.0, 0.0, 0.0]
    if mold_coll is not None:
        ax_i = {'X': 0, 'Y': 1, 'Z': 2}[ax]
        # Compute mold center & check existing bolts/pins so initial cut plane doesn't spawn on top of a bolt!
        pcs = amo.get_group_pieces(mold_coll)
        if pcs:
            xs, ys, zs = [], [], []
            for p in pcs:
                plo, phi = amo._aabb_world(p)
                xs.extend([plo.x, phi.x]); ys.extend([plo.y, phi.y]); zs.extend([plo.z, phi.z])
            center = Vector(((min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5, (min(zs) + max(zs)) * 0.5))
            hw_objs = [o for o in mold_coll.objects if o.name.startswith("EM_Bolt_") or o.name.startswith("EM_Pin_")]
            for shift in (0.0, 5.0, -5.0, 10.0, -10.0, 15.0, -15.0):
                test_c = center[ax_i] + shift
                conflict = False
                for ho in hw_objs:
                    hlo, hhi = amo._aabb_world(ho)
                    hsz = hhi - hlo
                    # Conflict if a bolt runs parallel to this cut plane (thin along ax_i) right at test_c, or pin sits at test_c
                    if hsz[ax_i] < 10.0 and abs(((hlo[ax_i] + hhi[ax_i]) * 0.5) - test_c) < 4.0:
                        conflict = True
                        break
                if not conflict:
                    offset_mm[ax_i] = shift
                    break

    res = symmetric_cut_engine.add_cut_tool(
        src, axis=ax, angle_deg=float(angle_deg), symmetric=False,
        offset_mm=tuple(offset_mm), at_cursor=bool(at_cursor), context=ctx,
    )
    tool_obj = bpy.data.objects.get(res.get("tool_name", ""))
    if tool_obj is not None and getattr(ctx, "view_layer", None) is not None:
        try:
            for o in ctx.selected_objects:
                o.select_set(False)
            tool_obj.select_set(True)
            ctx.view_layer.objects.active = tool_obj
        except Exception:
            pass
    ang_tag = f" ({float(angle_deg):.0f}°)" if abs(float(angle_deg)) > 0.1 else ""
    tgt_tag = f" -> {res.get('target_collection')}" if res.get("target_collection") else ""
    return {
        "ok": True,
        "mode": "MOLD_EDITABLE_PLANE",
        "axis": ax,
        "object": res.get("tool_name", ""),
        "target_collection": res.get("target_collection", ""),
        "summary_tr": (
            f"Düzenlenebilir {ax}{ang_tag} kesim düzlemi eklendi{tgt_tag} ({res.get('tool_name', '')}). "
            "G/R ile ayarlayıp 'Kalıba Uygula' veya 'Seçiliyi Kes' butonuna basın."
        ),
    }


def confirm_draft_and_build_mold(source: Any, context: Any = None) -> amo.AutoMoldResult:
    """STAGE B: Read any live X/Y/Z draft cuts (preserving user position/rotation), remove draft preview, and generate real baked mold."""
    ctx = context if context is not None else bpy.context
    real_source = amo.resolve_real_source(ctx, source)
    if real_source is None:
        return amo.AutoMoldResult(status=amo.FAIL, summary_tr="Kalıp oluşturmak için geçerli bir 3D mesh modeli bulunamadı.")

    from . import parting_line_engine
    extra_live_planes: List[parting_line_engine.CutPlaneSpec] = []
    draft_coll = bpy.data.collections.get(f"{DRAFT_PREFIX}{real_source.name}")
    if draft_coll is None:
        dcs = [c for c in bpy.data.collections if c.name.startswith(DRAFT_PREFIX)]
        draft_coll = dcs[-1] if dcs else None
    if draft_coll is not None:
        for o in sorted(draft_coll.objects, key=lambda x: x.name):
            if o.get("easymold_live_cut_axis"):
                orig = o.matrix_world.translation.copy()
                norm = (o.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
                extra_live_planes.append(parting_line_engine.CutPlaneSpec(origin=orig, normal=norm, label=o.name))
        utils.delete_collection(draft_coll)

    res = amo.auto_generate_mold(real_source, context=ctx, bake_hardware=True)
    if res.status in (amo.PASS, amo.WARNING):
        if extra_live_planes:
            cut_res = symmetric_cut_engine.apply_plane_specs_to_mold(
                extra_live_planes, context=ctx, source=real_source, sync_hardware=True
            )
            if cut_res.get("ok"):
                res.main_pieces = [o.name for o in amo.get_group_pieces(amo.resolve_mold_group(context=ctx, source=real_source))]
                res.summary_tr += f" | Ek taslak kesimleri uygulandı ({len(extra_live_planes)} düzlem -> {cut_res.get('piece_count', len(res.main_pieces))} parça)."
        elif symmetric_cut_engine.list_cut_tools():
            cut_res = symmetric_cut_engine.apply_cut_tools_to_mold(
                context=ctx, source=real_source, remove_tools_after=False, sync_hardware=True
            )
            if cut_res.get("ok"):
                res.main_pieces = [o.name for o in amo.get_group_pieces(amo.resolve_mold_group(context=ctx, source=real_source))]
    return res
