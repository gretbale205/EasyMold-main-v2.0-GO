# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""EasyMold v8.3.0 — Interactive Draggable Pour Spout & Air Vent Channel Engine.

Lets the user place, drag (`G`), rotate (`R`), and scale (`S`) bright 3D editable handles for
the pouring spout (`EM_PourHandle_*`, orange) and air vents (`EM_VentHandle_*`, cyan):
  1. BEFORE mold generation: handles placed around the source model are automatically read
     by `v8 Akıllı`, `Non-Planar`, `Düzlemsel`, and `30'lu Galeri` (in `CUSTOM_HANDLES` mode)
     so channels are carved ONLY at the user's exact dragged positions & angles!
  2. AFTER mold generation (including ANY single mold in the 30-mold gallery!): select a mold,
     spawn or reveal handles, drag/rotate them anywhere (top, side, bottom, angled), and click
     `Kanalları Kalıba İşle` to carve watertight C++ `manifold3d` channels strictly into that mold!
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
from mathutils import Matrix, Vector

from . import (
    auto_mold_orchestrator as amo,
    memory_manager as mm,
    mold_boolean_engine as mbe,
    native_mesh_accelerator as nma,
    symmetric_cut_engine as sce,
    utils,
)

HANDLE_COLL_NAME = "EM_ChannelHandles"


def _get_or_create_handle_material(name: str, rgba: Tuple[float, float, float, float]) -> Any:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
        try:
            mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf is not None:
                bsdf.inputs["Base Color"].default_value = rgba
                if "Roughness" in bsdf.inputs:
                    bsdf.inputs["Roughness"].default_value = 0.35
        except Exception:
            pass
    try:
        mat.diffuse_color = rgba
    except Exception:
        pass
    return mat


def _ensure_handle_collection(scene: Any) -> Any:
    coll = bpy.data.collections.get(HANDLE_COLL_NAME)
    if coll is None:
        coll = bpy.data.collections.new(HANDLE_COLL_NAME)
        scene.collection.children.link(coll)
    elif coll.name not in scene.collection.children:
        try:
            scene.collection.children.link(coll)
        except Exception:
            pass
    coll["easymold_role"] = "channel_handles"
    return coll


def _make_channel_handle_mesh(
    name: str,
    kind: str,
    radius_mm: float,
    length_mm: float,
    *,
    with_funnel: bool = True,
) -> Any:
    """Create a watertight editable 3D channel solid in local space (axis = +Z, origin = cavity entry).
    - Spans `z in [-3.0, +length_mm]` where `z=0` sits at the cavity entry and `+Z` exits the mold wall.
    - For `POUR` with `with_funnel=True`, adds an upper pouring funnel flaring at the outer exit!
    """
    r = max(0.5, float(radius_mm))
    L = max(8.0, float(length_mm))
    z_in = -3.0
    z_out = L

    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    try:
        segs = 20
        if str(kind).upper() == "POUR" and with_funnel:
            funnel_h = min(max(r * 1.4, 5.0), min(10.0, L * 0.42))
            z_neck = max(z_in + 3.0, z_out - funnel_h)
            r_top = r * 1.85
            # Build clean 3-ring watertight shaft + funnel cone (single closed manifold!)
            rings = [
                (z_in, r),
                (z_neck, r),
                (z_out, r_top),
            ]
            ring_verts = []
            for zr, rad in rings:
                rv = []
                for k in range(segs):
                    ang = (2.0 * math.pi * k) / float(segs)
                    rv.append(bm.verts.new((math.cos(ang) * rad, math.sin(ang) * rad, zr)))
                ring_verts.append(rv)
            # Bottom cap (outward -Z)
            bm.faces.new(list(reversed(ring_verts[0])))
            # Top cap (outward +Z)
            bm.faces.new(ring_verts[-1])
            # Side quads
            for r_i in range(len(ring_verts) - 1):
                a_r, b_r = ring_verts[r_i], ring_verts[r_i + 1]
                for k in range(segs):
                    kn = (k + 1) % segs
                    bm.faces.new((a_r[k], a_r[kn], b_r[kn], b_r[k]))
        else:
            bmesh.ops.create_cone(
                bm, cap_ends=True, cap_tris=False, segments=segs,
                radius1=r, radius2=r, depth=(z_out - z_in),
            )
            zc = 0.5 * (z_in + z_out)
            for v in bm.verts:
                v.co.z += zc
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    return mesh


def list_channel_handles(
    *,
    kind: Optional[str] = None,
    group_uuid: Optional[str] = None,
    source_name: Optional[str] = None,
    include_unassigned: bool = True,
) -> List[Any]:
    """Return active draggable `EM_PourHandle_*` / `EM_VentHandle_*` objects matching target filter."""
    out: List[Any] = []
    k_filt = str(kind).upper() if kind else None
    for obj in bpy.data.objects:
        if obj.type != "MESH" or not bool(obj.get("easymold_channel_handle", False)):
            continue
        okind = str(obj.get("easymold_channel_kind", "")).upper()
        if k_filt and okind != k_filt:
            continue
        tgt_gid = str(obj.get("easymold_target_group_uuid", "") or "")
        tgt_src = str(obj.get("easymold_source_name", "") or "")
        if group_uuid:
            if tgt_gid == group_uuid:
                out.append(obj)
            elif include_unassigned and (not tgt_gid) and ((not source_name) or (not tgt_src) or tgt_src == source_name):
                out.append(obj)
        elif source_name:
            if (not tgt_gid) and ((not tgt_src) or tgt_src == source_name):
                out.append(obj)
        else:
            out.append(obj)
    out.sort(key=lambda o: o.name)
    return out


def add_channel_handle(
    kind: str = "POUR",
    *,
    context: Any = None,
    source: Any = None,
    target_coll: Any = None,
    at_cursor: bool = False,
    location: Optional[Sequence[float]] = None,
    direction: Optional[Sequence[float]] = None,
    radius_mm: Optional[float] = None,
    length_mm: Optional[float] = None,
) -> Dict[str, Any]:
    """Spawn a bright ORANGE (Pour) or CYAN (Vent) draggable 3D channel handle on the selected
    mold OR source model, and immediately select it so the user can drag (`G`) & rotate (`R`) it!
    """
    ctx = context if context is not None else bpy.context
    scene = getattr(ctx, "scene", None)
    if scene is None:
        return {"ok": False, "summary_tr": "Aktif Blender sahnesi bulunamadı."}
    props = getattr(scene, "easymold_props", None)

    k = "POUR" if str(kind).upper() == "POUR" else "VENT"
    src = amo.resolve_real_source(ctx, source)
    if target_coll is not None:
        bind_coll = target_coll
    else:
        # Check if user currently has a concrete mold selected (e.g. a gallery slot!)
        sel_mold = amo.resolve_mold_group(context=ctx, source=None)
        # Only bind to `sel_mold` if user explicitly selected something inside it (NOT if they selected the source model!)
        active = getattr(ctx, "active_object", None)
        user_selected_source = (src is not None and active is src)
        bind_coll = None if user_selected_source else sel_mold
    if bind_coll is None and src is None:
        return {"ok": False, "summary_tr": "Önce bir 3B kaynak model veya kalıp parçası seçin."}

    # Compute world AABB of target (selected mold or source model)
    if bind_coll is not None:
        pcs = amo.get_group_pieces(bind_coll)
        aabbs = [amo._aabb_world(p) for p in pcs] if pcs else []
        if aabbs:
            t_lo = Vector((min(a[0].x for a in aabbs), min(a[0].y for a in aabbs), min(a[0].z for a in aabbs)))
            t_hi = Vector((max(a[1].x for a in aabbs), max(a[1].y for a in aabbs), max(a[1].z for a in aabbs)))
        elif src is not None:
            t_lo, t_hi = amo._aabb_world(src)
        else:
            t_lo, t_hi = Vector((-20, -20, 0)), Vector((20, 20, 40))
        target_gid = str(bind_coll.get(amo.GROUP_UUID_PROP, "") or "")
        target_label = bind_coll.name
    else:
        t_lo, t_hi = amo._aabb_world(src)
        target_gid = ""
        target_label = src.name

    t_ctr = (t_lo + t_hi) * 0.5
    t_sz = t_hi - t_lo
    margin_mm = float(getattr(props, "margin", 10.0)) if props is not None else 10.0

    if radius_mm is not None:
        r_mm = max(0.5, float(radius_mm))
    elif k == "POUR":
        r_mm = max(1.5, float(getattr(props, "custom_pour_diameter_mm", 7.0)) * 0.5) if props is not None else 3.5
    else:
        r_mm = max(0.5, float(getattr(props, "vent_diameter_mm", 2.4)) * 0.5) if props is not None else 1.2

    default_len = max(margin_mm + 12.0, min(t_sz.z * 0.45 + margin_mm + 8.0, 38.0))
    ch_len = float(length_mm) if length_mm is not None else default_len

    # Existing handles of same kind for staggered vent placement
    existing_same = list_channel_handles(kind=k, group_uuid=target_gid or None, source_name=(src.name if src else None), include_unassigned=(not target_gid))
    idx = len(existing_same) + 1
    prefix = "EM_PourHandle" if k == "POUR" else "EM_VentHandle"
    h_name = f"{prefix}_{idx:02d}"
    while h_name in bpy.data.objects:
        idx += 1
        h_name = f"{prefix}_{idx:02d}"

    # Determine initial world placement & outward direction
    out_dir = Vector((0.0, 0.0, 1.0))
    if direction is not None and len(direction) == 3:
        dv = Vector((float(direction[0]), float(direction[1]), float(direction[2])))
        if dv.length > 1e-6:
            out_dir = dv.normalized()

    if location is not None and len(location) == 3:
        spawn_loc = Vector((float(location[0]), float(location[1]), float(location[2])))
    elif at_cursor and hasattr(scene, "cursor"):
        spawn_loc = scene.cursor.location.copy()
        # Point outward radially from target center if cursor sits on side/bottom!
        rad = spawn_loc - t_ctr
        if rad.length > 2.0:
            # Snap softly to dominant axis if nearly cardinal, else smooth outward
            out_dir = rad.normalized()
    else:
        # Place cleanly near cavity top so funnel/tip protrudes visibly above top face
        entry_z = (t_hi.z - margin_mm - 2.0) if bind_coll is not None else (t_hi.z - min(3.5, t_sz.z * 0.12))
        if k == "POUR":
            spawn_loc = Vector((t_ctr.x, t_ctr.y, entry_z))
        else:
            # Stagger multiple vents neatly across top left/right/front/back
            offsets_xy = [
                (-t_sz.x * 0.24, 0.0),
                (t_sz.x * 0.24, 0.0),
                (0.0, -t_sz.y * 0.24),
                (0.0, t_sz.y * 0.24),
                (-t_sz.x * 0.20, t_sz.y * 0.20),
                (t_sz.x * 0.20, -t_sz.y * 0.20),
            ]
            ox, oy = offsets_xy[(len(existing_same)) % len(offsets_xy)]
            spawn_loc = Vector((t_ctr.x + ox, t_ctr.y + oy, entry_z))

    h_coll = _ensure_handle_collection(scene)
    with_funnel = (k == "POUR") and (str(getattr(props, "pour_style", "FUNNEL") if props else "FUNNEL").upper() != "HOLE")
    h_mesh = _make_channel_handle_mesh(h_name, k, r_mm, ch_len, with_funnel=with_funnel)
    h_obj = bpy.data.objects.new(h_name, h_mesh)
    h_coll.objects.link(h_obj)

    rot = Vector((0.0, 0.0, 1.0)).rotation_difference(out_dir).to_matrix().to_4x4()
    h_obj.matrix_world = Matrix.Translation(spawn_loc) @ rot
    h_obj.show_in_front = True
    h_obj.hide_render = True
    h_obj["easymold_channel_handle"] = True
    h_obj["easymold_channel_kind"] = k
    h_obj["easymold_channel_radius_mm"] = round(float(r_mm), 3)
    h_obj["easymold_channel_length_mm"] = round(float(ch_len), 2)
    h_obj["easymold_channel_funnel"] = bool(with_funnel)
    h_obj["easymold_target_group_uuid"] = target_gid
    h_obj["easymold_source_name"] = src.name if src is not None else ""

    mat = (
        _get_or_create_handle_material("EM_Mat_PourHandle", (1.0, 0.42, 0.05, 0.88))
        if k == "POUR"
        else _get_or_create_handle_material("EM_Mat_VentHandle", (0.05, 0.78, 1.0, 0.88))
    )
    h_obj.data.materials.clear()
    h_obj.data.materials.append(mat)

    # Select immediately so user can press G (move) / R (rotate) right away!
    if getattr(ctx, "view_layer", None) is not None:
        try:
            for o in list(ctx.selected_objects):
                o.select_set(False)
            h_obj.select_set(True)
            ctx.view_layer.objects.active = h_obj
        except Exception:
            pass

    kind_tr = "Dolum Ağzı (Turuncu)" if k == "POUR" else "Hava Deliği (Mavi)"
    return {
        "ok": True,
        "handle_name": h_obj.name,
        "kind": k,
        "target_label": target_label,
        "target_group_uuid": target_gid,
        "summary_tr": (
            f"{kind_tr} tutamacı eklendi ({h_obj.name} -> {target_label}, Ø{r_mm * 2.0:.1f} mm). "
            "G ile taşıyın / R ile döndürün; sonra Kalıbı Oluştur veya Kanalları İşle'ye basın."
        ),
    }


def reveal_existing_channels_as_handles(
    *,
    context: Any = None,
    source: Any = None,
) -> Dict[str, Any]:
    """Convert the selected mold's existing `EM_Pour_*` and `EM_Vent_*` channels into visible,
    draggable 3D handles so the user can see and reposition them freely!
    """
    ctx = context if context is not None else bpy.context
    src = amo.resolve_real_source(ctx, source)
    coll = amo.resolve_mold_group(context=ctx, source=src)
    if coll is None:
        return {"ok": False, "created": 0, "summary_tr": "Önce sahneden bir kalıp modeli seçin."}

    gid = str(coll.get(amo.GROUP_UUID_PROP, "") or "")
    ch_objs = [
        o for o in coll.objects
        if o.type == "MESH" and (
            o.get("easymold_role") in ("pour", "vent")
            or o.name.startswith("EM_Pour_")
            or o.name.startswith("EM_Vent_")
        )
    ]
    if not ch_objs:
        # No channels yet -> spawn 1 pour + 2 vents directly on this mold!
        r_p = add_channel_handle("POUR", context=ctx, source=src, target_coll=coll)
        r_v1 = add_channel_handle("VENT", context=ctx, source=src, target_coll=coll)
        r_v2 = add_channel_handle("VENT", context=ctx, source=src, target_coll=coll)
        cnt = sum(1 for r in (r_p, r_v1, r_v2) if r.get("ok"))
        return {
            "ok": cnt > 0,
            "created": cnt,
            "summary_tr": f"{coll.name}: mevcut kanal yoktu; {cnt} düzenlenebilir kanal tutamacı oluşturuldu (G/R ile taşıyın).",
        }

    created_names: List[str] = []
    for co in ch_objs:
        if "Funnel" in co.name:
            continue
        is_pour = (co.get("easymold_role") == "pour") or co.name.startswith("EM_Pour_")
        saved_loc = co.get("easymold_channel_origin")
        saved_dir = co.get("easymold_channel_axis")
        saved_rad = co.get("easymold_channel_radius_mm")
        saved_len = co.get("easymold_channel_length_mm")
        if saved_loc is not None and len(saved_loc) == 3 and saved_dir is not None and len(saved_dir) == 3:
            loc = Vector((float(saved_loc[0]), float(saved_loc[1]), float(saved_loc[2])))
            dv = [float(saved_dir[0]), float(saved_dir[1]), float(saved_dir[2])]
            rad = float(saved_rad) if saved_rad is not None else (3.5 if is_pour else 1.2)
            length = float(saved_len) if saved_len is not None else 24.0
        else:
            lo, hi = amo._aabb_world(co)
            sz = hi - lo
            ax_i = max(range(3), key=lambda k: float(sz[k]))
            rad = max(0.8, 0.5 * min(sz[(ax_i + 1) % 3], sz[(ax_i + 2) % 3]))
            length = max(12.0, float(sz[ax_i]))
            loc = (lo + hi) * 0.5
            loc[ax_i] = lo[ax_i] + 3.0
            dv = [0.0, 0.0, 0.0]
            dv[ax_i] = 1.0
        r_h = add_channel_handle(
            "POUR" if is_pour else "VENT",
            context=ctx,
            source=src,
            target_coll=coll,
            location=loc,
            direction=dv,
            radius_mm=rad,
            length_mm=length,
        )
        if r_h.get("ok"):
            ho = bpy.data.objects.get(r_h["handle_name"])
            if ho is not None:
                ho["easymold_target_group_uuid"] = gid
            created_names.append(r_h["handle_name"])

    return {
        "ok": len(created_names) > 0,
        "created": len(created_names),
        "handles": created_names,
        "summary_tr": f"{coll.name}: {len(created_names)} kanal düzenlenebilir tutamaç olarak açıldı (G/R ile çekip 'Kanalları İşle'ye basın).",
    }


def build_cutter_from_handle(
    handle_obj: Any,
    name: str,
    coll: Any,
    *,
    shift: Optional[Vector] = None,
) -> Optional[Any]:
    """Bake a handle's exact live world transform (`G` move, `R` rotate, `S` scale) into a clean
    watertight cutter mesh inside `coll` for native C++ `manifold3d` Boolean carving!
    """
    if handle_obj is None or handle_obj.type != "MESH" or handle_obj.data is None:
        return None
    mw = amo._true_matrix_world(handle_obj)
    if shift is not None:
        mw = Matrix.Translation(shift) @ mw

    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    try:
        bm.from_mesh(handle_obj.data)
        bmesh.ops.transform(bm, matrix=mw, verts=bm.verts[:])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()

    cutter = bpy.data.objects.new(name, mesh)
    kind = str(handle_obj.get("easymold_channel_kind", "VENT")).upper()
    cutter["easymold_role"] = "pour" if kind == "POUR" else "vent"
    cutter["easymold_custom_channel"] = True
    cutter["easymold_hardware_cutter"] = True
    try:
        origin_w = mw.translation
        axis_w = (mw.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
        cutter["easymold_channel_origin"] = (float(origin_w.x), float(origin_w.y), float(origin_w.z))
        cutter["easymold_channel_axis"] = (float(axis_w.x), float(axis_w.y), float(axis_w.z))
        if handle_obj.get("easymold_channel_radius_mm") is not None:
            cutter["easymold_channel_radius_mm"] = float(handle_obj["easymold_channel_radius_mm"])
        if handle_obj.get("easymold_channel_length_mm") is not None:
            cutter["easymold_channel_length_mm"] = float(handle_obj["easymold_channel_length_mm"])
    except Exception:
        pass
    coll.objects.link(cutter)
    return cutter


def carve_cutter_into_pieces(
    cutter: Any,
    pieces: Sequence[Any],
    *,
    is_pour: bool = False,
) -> int:
    """Carve a watertight channel cutter cleanly into all intersecting mold pieces using C++ manifold3d."""
    clo, chi = amo._aabb_world(cutter)
    carved_pieces = 0
    for p in pieces:
        plo, phi = amo._aabb_world(p)
        if not (
            phi.x + 0.5 >= clo.x and plo.x - 0.5 <= chi.x
            and phi.y + 0.5 >= clo.y and plo.y - 0.5 <= chi.y
            and phi.z + 0.5 >= clo.z and plo.z - 0.5 <= chi.z
        ):
            continue
        bak = p.data.copy()
        rb = mbe.safe_boolean(p, cutter, "DIFFERENCE", prefer_manifold=True, require_single_island=True)
        ok_ch = bool(
            rb.ok and len(p.data.polygons) >= 4
            and (rb.reason == "cpp_manifold3d" or (utils.open_edges(p.data) == 0 and sce.count_mesh_islands(p.data) == 1))
        )
        if (not ok_ch) and is_pour:
            bad0 = p.data
            p.data = bak.copy()
            if bad0.users == 0:
                bpy.data.meshes.remove(bad0)
            rb2 = mbe.safe_boolean(p, cutter, "DIFFERENCE", prefer_manifold=True, require_single_island=False)
            if rb2.ok and len(p.data.polygons) >= 4 and utils.open_edges(p.data) == 0:
                if nma.is_available():
                    pm_b, _ = nma.blender_obj_to_manifold(p, allow_repair=False)
                    if pm_b is not None:
                        comps = [c for c in pm_b.decompose() if float(c.volume()) >= 1.0]
                        if len(comps) > 1:
                            comps.sort(key=lambda c: -float(c.volume()))
                            tot_cv = sum(float(c.volume()) for c in comps)
                            if float(comps[0].volume()) >= tot_cv * 0.88:
                                cm_main = nma.manifold_to_blender_mesh(comps[0], p.name)
                                old_p2 = p.data
                                p.data = cm_main
                                if old_p2.users == 0:
                                    bpy.data.meshes.remove(old_p2)
                                ok_ch = True
                        elif len(comps) == 1:
                            ok_ch = True
                else:
                    ok_ch = True
        if ok_ch:
            if bak.users == 0:
                bpy.data.meshes.remove(bak)
            carved_pieces += 1
        else:
            bad = p.data
            p.data = bak
            if bad.users == 0:
                bpy.data.meshes.remove(bad)
        mm.GLOBAL_CACHE.invalidate_object(p)

    cutter.display_type = 'WIRE'
    cutter.hide_viewport = True
    cutter.hide_render = True
    return carved_pieces


def apply_channel_handles_to_mold(
    *,
    context: Any = None,
    source: Any = None,
    group_uuid: Optional[str] = None,
    hide_handles_after: bool = True,
) -> Dict[str, Any]:
    """Carve all user-positioned Pour & Vent handles into the SELECTED mold collection!"""
    ctx = context if context is not None else bpy.context
    src = amo.resolve_real_source(ctx, source)

    # If user currently has handle(s) selected, resolve their target_group_uuid first!
    selected_handles = [
        o for o in (getattr(ctx, "selected_objects", []) or [])
        if o.type == "MESH" and bool(o.get("easymold_channel_handle", False))
    ]
    eff_gid = group_uuid
    if not eff_gid:
        for sh in selected_handles:
            tg = str(sh.get("easymold_target_group_uuid", "") or "")
            if tg:
                eff_gid = tg
                break

    coll = amo.resolve_mold_group(context=ctx, source=src, group_uuid=eff_gid)
    if coll is None:
        return {"ok": False, "carved_channels": 0, "summary_tr": "Kanalların işleneceği seçili kalıp bulunamadı."}

    gid = str(coll.get(amo.GROUP_UUID_PROP, "") or "")
    pieces = amo.get_group_pieces(coll)
    if not pieces:
        return {"ok": False, "carved_channels": 0, "summary_tr": f"'{coll.name}' içinde kalıp parçası yok."}

    handles = selected_handles if selected_handles else list_channel_handles(
        group_uuid=gid or None,
        source_name=(src.name if src is not None else None),
        include_unassigned=True,
    )
    if not handles:
        return {"ok": False, "carved_channels": 0, "summary_tr": "İşlenecek Dolum veya Hava Deliği tutamacı bulunamadı. Önce '+ Dolum' veya '+ Hava' ekleyin."}

    pour_carved = 0
    vent_carved = 0
    pieces_touched = 0
    seq_p = len([o for o in coll.objects if o.get("easymold_role") == "pour"])
    seq_v = len([o for o in coll.objects if o.get("easymold_role") == "vent"])

    # If handle was created in unshifted source space but mold is a shifted gallery slot, check AABB overlap!
    p_aabbs = [amo._aabb_world(p) for p in pieces]
    m_lo = Vector((min(a[0].x for a in p_aabbs), min(a[0].y for a in p_aabbs), min(a[0].z for a in p_aabbs)))
    m_hi = Vector((max(a[1].x for a in p_aabbs), max(a[1].y for a in p_aabbs), max(a[1].z for a in p_aabbs)))
    g_off = coll.get("easymold_gallery_offset")

    for ho in handles:
        is_pour = str(ho.get("easymold_channel_kind", "VENT")).upper() == "POUR"
        h_lo, h_hi = amo._aabb_world(ho)
        overlaps_here = (
            h_hi.x + 2.0 >= m_lo.x and h_lo.x - 2.0 <= m_hi.x
            and h_hi.y + 2.0 >= m_lo.y and h_lo.y - 2.0 <= m_hi.y
            and h_hi.z + 2.0 >= m_lo.z and h_lo.z - 2.0 <= m_hi.z
        )
        shift_vec = None
        if (not overlaps_here) and (not ho.get("easymold_target_group_uuid")) and g_off is not None and len(g_off) == 3:
            shift_vec = Vector((float(g_off[0]), float(g_off[1]), float(g_off[2])))

        if is_pour:
            seq_p += 1
            cname = f"EM_Pour_Custom_{seq_p:02d}"
        else:
            seq_v += 1
            cname = f"EM_Vent_Custom_{seq_v:02d}"

        cutter = build_cutter_from_handle(ho, cname, coll, shift=shift_vec)
        if cutter is None:
            continue
        if gid:
            cutter[amo.GROUP_UUID_PROP] = gid
        n_hit = carve_cutter_into_pieces(cutter, pieces, is_pour=is_pour)
        if n_hit > 0:
            pieces_touched += n_hit
            if is_pour:
                pour_carved += 1
            else:
                vent_carved += 1
            if hide_handles_after:
                ho.hide_viewport = True
        else:
            # Handle missed all mold pieces -> remove unused cutter cleanly
            cm = cutter.data
            bpy.data.objects.remove(cutter, do_unlink=True)
            if cm is not None and cm.users == 0:
                bpy.data.meshes.remove(cm)

    if getattr(ctx, "view_layer", None) is not None:
        ctx.view_layer.update()

    tot = pour_carved + vent_carved
    if tot == 0:
        return {
            "ok": False,
            "carved_channels": 0,
            "summary_tr": f"Tutamaçlar '{coll.name}' parçalarıyla temas etmiyor — tutamaçları kalıp duvarına değecek şekilde çekin.",
        }
    return {
        "ok": True,
        "collection": coll.name,
        "carved_channels": tot,
        "pour_carved": pour_carved,
        "vent_carved": vent_carved,
        "pieces_touched": pieces_touched,
        "summary_tr": (
            f"{coll.name}: {tot} özel kanal işlendi ({pour_carved} dolum, {vent_carved} hava deliği, "
            f"{pieces_touched} parça oyuldu)."
        ),
    }


def clear_channel_handles(*, context: Any = None, group_uuid: Optional[str] = None) -> int:
    """Remove draggable Pour/Vent channel handles cleanly from the scene."""
    handles = list_channel_handles(group_uuid=group_uuid, include_unassigned=(group_uuid is None))
    removed = 0
    for ho in handles:
        dm = ho.data
        try:
            bpy.data.objects.remove(ho, do_unlink=True)
            if dm is not None and dm.users == 0:
                bpy.data.meshes.remove(dm)
            removed += 1
        except Exception:
            pass
    h_coll = bpy.data.collections.get(HANDLE_COLL_NAME)
    if h_coll is not None and len(h_coll.objects) == 0:
        try:
            bpy.data.collections.remove(h_coll)
        except Exception:
            pass
    return removed
