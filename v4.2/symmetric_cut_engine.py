# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Symmetric Diagonal Cut Tool & Re-Cutting Engine (FAZ 1.3 & FAZ 2).

Supports:
- Adding up to 4+ independent cut plane tools (`EM_CutTool_01..04`) with custom
  axis (X/Y/Z), tilt angle (deg), center offset, and symmetric mirror flag.
- Smart automatic diagonal cut proposals based on model undercut/wing geometry.
- Re-cutting already-cut mold pieces while preserving persistent `easymold_group_uuid`,
  recording cut history, and saving a restorable V1/V2/V3 version backup BEFORE cutting!
"""
import json
import math
from typing import Any, Dict, List, Optional, Tuple

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

from . import (
    auto_mold_orchestrator as amo,
    cutting_engine,
    draft_heatmap_engine,
    parting_line_engine,
    utils,
)

CUT_TOOL_PREFIX = "EM_CutTool_"
CUT_COLL_NAME = "EM_SymmetricCutTools"


def _ensure_cut_coll() -> Any:
    coll = bpy.data.collections.get(CUT_COLL_NAME)
    if coll is None:
        coll = bpy.data.collections.new(CUT_COLL_NAME)
        bpy.context.scene.collection.children.link(coll)
    return coll


def list_cut_tools() -> List[Any]:
    return sorted(
        [o for o in bpy.data.objects if o.name.startswith(CUT_TOOL_PREFIX) and not o.name.endswith("_Mirror")],
        key=lambda o: o.name,
    )


def _plane_normal_from_axis_angle(axis: str, angle_deg: float) -> Vector:
    base = {'X': Vector((1, 0, 0)), 'Y': Vector((0, 1, 0)), 'Z': Vector((0, 0, 1))}.get(axis.upper(), Vector((1, 0, 0)))
    tilt_ax = 'Y' if axis.upper() == 'X' else ('X' if axis.upper() == 'Y' else 'Y')
    rot = Matrix.Rotation(math.radians(float(angle_deg)), 3, tilt_ax)
    return (rot @ base).normalized()


def _make_plane_wire_mesh(name: str, size: float) -> Any:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    s = max(float(size), 20.0) * 0.5
    v0 = bm.verts.new((-s, -s, 0.0))
    v1 = bm.verts.new((s, -s, 0.0))
    v2 = bm.verts.new((s, s, 0.0))
    v3 = bm.verts.new((-s, s, 0.0))
    bm.faces.new((v0, v1, v2, v3))
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return mesh


def _orient_plane_obj(obj: Any, origin: Vector, normal: Vector) -> None:
    rot = Vector((0.0, 0.0, 1.0)).rotation_difference(normal.normalized()).to_matrix().to_4x4()
    obj.matrix_world = Matrix.Translation(origin) @ rot


def add_cut_tool(
    source: Any = None,
    *,
    axis: str = "X",
    angle_deg: float = 35.0,
    symmetric: bool = True,
    offset_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    context: Any = None,
) -> Dict[str, Any]:
    """Add an independent editable cut plane tool (optionally with its mirrored symmetric twin)."""
    coll = _ensure_cut_coll()
    existing = list_cut_tools()
    idx = len(existing) + 1
    name = f"{CUT_TOOL_PREFIX}{idx:02d}"

    # Determine center and span from active mold group or real source
    ctx = context if context is not None else bpy.context
    real_src = amo.resolve_real_source(ctx, source)
    mold_coll = amo.resolve_mold_group(context=ctx, source=real_src)
    ref_objs = amo.get_group_pieces(mold_coll) if mold_coll is not None else ([real_src] if real_src is not None else [])
    if ref_objs:
        xs, ys, zs = [], [], []
        for o in ref_objs:
            lo, hi = amo._aabb_world(o)
            xs.extend([lo.x, hi.x]); ys.extend([lo.y, hi.y]); zs.extend([lo.z, hi.z])
        center = Vector(((min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5, (min(zs) + max(zs)) * 0.5))
        span = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)) * 1.25
    else:
        center = Vector((0.0, 0.0, 0.0))
        span = 100.0

    origin = center + Vector(offset_mm)
    normal = _plane_normal_from_axis_angle(axis, angle_deg)

    obj = bpy.data.objects.new(name, _make_plane_wire_mesh(name, span))
    _orient_plane_obj(obj, origin, normal)
    obj.display_type = 'WIRE'
    obj.hide_render = True
    obj["easymold_cut_axis"] = axis.upper()
    obj["easymold_cut_angle_deg"] = float(angle_deg)
    obj["easymold_cut_symmetric"] = bool(symmetric)
    obj["easymold_cut_center"] = (float(center.x), float(center.y), float(center.z))
    coll.objects.link(obj)

    created = [obj.name]
    if symmetric:
        # Mirror across center along X (or Y if axis is Y)
        m_ax = 0 if axis.upper() != 'Y' else 1
        m_origin = origin.copy()
        m_origin[m_ax] = 2.0 * center[m_ax] - origin[m_ax]
        m_normal = normal.copy()
        m_normal[m_ax] = -m_normal[m_ax]
        # Only create mirror plane if geometrically distinct (prevents duplicate identical cut planes!)
        same_origin = (m_origin - origin).length < 1e-3
        same_normal = min((m_normal - normal).length, (m_normal + normal).length) < 1e-3
        if not (same_origin and same_normal):
            m_name = f"{name}_Mirror"
            m_obj = bpy.data.objects.new(m_name, _make_plane_wire_mesh(m_name, span))
            _orient_plane_obj(m_obj, m_origin, m_normal)
            m_obj.display_type = 'WIRE'
            m_obj.hide_render = True
            m_obj["easymold_cut_parent"] = name
            coll.objects.link(m_obj)
            created.append(m_obj.name)

    return {
        "ok": True,
        "tool_name": name,
        "created": created,
        "total_tools": len(list_cut_tools()),
        "summary_tr": f"Simetrik kesim aracı eklendi: {name} (eksen={axis}, açı={angle_deg:.0f}°, simetrik={symmetric}).",
    }


def auto_propose_diagonal_cuts(source: Any, context: Any = None) -> Dict[str, Any]:
    """Analyze undercuts/wings and add smart symmetric diagonal cut planes only where needed."""
    if source is None or getattr(source, "type", None) != "MESH":
        return {"ok": False, "created": [], "summary_tr": "Geçerli 3D mesh seçili değil."}
    rep = draft_heatmap_engine.analyze_draft_and_silhouette(source, pull_axis="Z", paint=False)
    lo, hi = amo._aabb_world(source)
    size = hi - lo

    if rep.undercut_ratio < 0.05 and not rep.needs_stepped_parting:
        return {
            "ok": True,
            "created": [],
            "summary_tr": "Modelde kritik ters açı yok; ek çapraz kesime gerek görülmedi.",
        }

    # Propose symmetric 35-deg diagonal wing/overhang cuts offset 25% outward along longest horizontal axis
    off_x = size.x * 0.25 if size.x >= size.y else 0.0
    off_y = 0.0 if size.x >= size.y else size.y * 0.25
    ax = "X" if size.x >= size.y else "Y"
    res = add_cut_tool(source, axis=ax, angle_deg=35.0, symmetric=True, offset_mm=(off_x, off_y, 0.0), context=context)
    return res


def clear_cut_tools() -> int:
    coll = bpy.data.collections.get(CUT_COLL_NAME)
    if coll is None:
        return 0
    cnt = len(coll.objects)
    utils.delete_collection(coll)
    return cnt


def apply_plane_specs_to_mold(
    planes: List[parting_line_engine.CutPlaneSpec],
    context: Any = None,
    *,
    source: Any = None,
    group_uuid: Optional[str] = None,
    sync_hardware: bool = True,
    target_piece_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Apply explicit CutPlaneSpecs onto existing mold pieces without corruption, then auto-sync pins & bolts!
    v3.2.0: When `target_piece_names` is provided, ONLY those locked pieces are split (local region cut)!
    """
    ctx = context if context is not None else bpy.context
    real_src = amo.resolve_real_source(ctx, source)
    coll = amo.resolve_mold_group(context=ctx, source=real_src, group_uuid=group_uuid)
    if coll is None:
        return {"ok": False, "piece_count": 0, "summary_tr": "Kesilecek aktif kalıp grubu bulunamadı."}
    if not planes:
        return {"ok": False, "piece_count": 0, "summary_tr": "Uygulanacak kesim düzlemi yok."}

    pieces = amo.get_group_pieces(coll)
    if not pieces:
        return {"ok": False, "piece_count": 0, "summary_tr": "Kalıp grubunda kesilecek parça bulunamadı."}

    # Ensure pieces are in closed assembled position before cutting!
    amo.toggle_automold_explode(source=real_src, context=ctx, explode=False, group_uuid=str(coll.get(amo.GROUP_UUID_PROP, "")))

    # Save version backup BEFORE re-cutting (FAZ 1.3 & FAZ 11)
    from . import mold_revision_engine
    ver_num = mold_revision_engine.save_mold_version(coll, label="pre_symmetric_cut")

    def _plane_intersects_aabb(origin: Vector, normal: Vector, lo: Vector, hi: Vector) -> bool:
        corners = [
            Vector((x, y, z))
            for x in (lo.x, hi.x) for y in (lo.y, hi.y) for z in (lo.z, hi.z)
        ]
        ds = [(c - origin).dot(normal) for c in corners]
        return (min(ds) < -0.5) and (max(ds) > 0.5)

    def _fast_bisect_split(obj: Any, origin: Vector, normal: Vector, out_coll: Any) -> List[Any]:
        """Watertight planar/diagonal split for hollow mold cavities (MANIFOLD half-space first, bisect fallback)."""
        lo, hi = amo._aabb_world(obj)
        span = max((hi - lo).length * 2.5, 400.0)
        n = normal.normalized()
        rot_m = Vector((0.0, 0.0, 1.0)).rotation_difference(n).to_matrix().to_4x4()
        is_closed = (utils.open_edges(obj.data) == 0)

        res_objs = []
        for keep_pos, tag in ((True, "A"), (False, "B")):
            built_obj = None
            if is_closed:
                # Half-space box on the +normal (keep_pos=True) or -normal (keep_pos=False) side
                hs_mesh = bpy.data.meshes.new(f"__em_hs_{tag}")
                bm_h = bmesh.new()
                bmesh.ops.create_cube(bm_h, size=1.0)
                for v in bm_h.verts:
                    v.co.x *= span
                    v.co.y *= span
                    v.co.z = (v.co.z + 0.5) * (span * 0.5) if keep_pos else (v.co.z - 0.5) * (span * 0.5)
                bm_h.to_mesh(hs_mesh)
                bm_h.free()
                hs_obj = bpy.data.objects.new(f"__em_hs_{tag}", hs_mesh)
                hs_obj.matrix_world = Matrix.Translation(origin) @ rot_m

                dup_m = obj.data.copy()
                cand = bpy.data.objects.new(f"{obj.name}_{tag}", dup_m)
                cand.matrix_world = obj.matrix_world.copy()
                out_coll.objects.link(cand)
                out_coll.objects.link(hs_obj)
                try:
                    mod = cand.modifiers.new(name="EM_Slice", type='BOOLEAN')
                    mod.operation = 'INTERSECT'
                    mod.object = hs_obj
                    try:
                        mod.solver = 'MANIFOLD'
                    except Exception:
                        mod.solver = 'EXACT'
                    deps = bpy.context.evaluated_depsgraph_get()
                    ev = cand.evaluated_get(deps)
                    new_m = bpy.data.meshes.new_from_object(ev)
                    cand.modifiers.remove(mod)
                    if len(new_m.polygons) >= 4 and utils.mesh_volume(new_m) > 1.0 and utils.open_edges(new_m) == 0:
                        old_dm = cand.data
                        cand.data = new_m
                        if old_dm.users == 0:
                            bpy.data.meshes.remove(old_dm)
                        built_obj = cand
                    else:
                        bpy.data.meshes.remove(new_m)
                        bpy.data.objects.remove(cand, do_unlink=True)
                        if dup_m.users == 0:
                            bpy.data.meshes.remove(dup_m)
                except Exception:
                    if cand.name in bpy.data.objects:
                        bpy.data.objects.remove(cand, do_unlink=True)
                    if dup_m.users == 0:
                        bpy.data.meshes.remove(dup_m)
                finally:
                    if hs_obj.name in bpy.data.objects:
                        bpy.data.objects.remove(hs_obj, do_unlink=True)
                    if hs_mesh.users == 0:
                        bpy.data.meshes.remove(hs_mesh)

            if built_obj is not None:
                res_objs.append(built_obj)
                continue

            # Fallback: O(N) bmesh bisect_plane + triangle_fill + holes_fill
            dup_m = obj.data.copy()
            bm = bmesh.new()
            try:
                bm.from_mesh(dup_m)
                bm.transform(obj.matrix_world)
                geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
                ret = bmesh.ops.bisect_plane(
                    bm,
                    geom=geom,
                    dist=1e-4,
                    plane_co=origin,
                    plane_no=n,
                    clear_inner=keep_pos,
                    clear_outer=not keep_pos,
                )
                cut_edges = [e for e in ret.get("geom_cut", []) if isinstance(e, bmesh.types.BMEdge)]
                if cut_edges:
                    try:
                        bmesh.ops.triangle_fill(bm, edges=cut_edges, use_beauty=True)
                    except Exception:
                        pass
                open_e = [e for e in bm.edges if e.is_boundary]
                if open_e:
                    try:
                        bmesh.ops.holes_fill(bm, edges=open_e, sides=0)
                    except Exception:
                        pass
                bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
                if len(bm.faces) < 4 or bm.calc_volume(signed=True) <= 1.0:
                    bpy.data.meshes.remove(dup_m)
                    continue
                bm.transform(obj.matrix_world.inverted())
                bm.to_mesh(dup_m)
            finally:
                bm.free()
            dup_m.update()
            no = bpy.data.objects.new(f"{obj.name}_{tag}", dup_m)
            no.matrix_world = obj.matrix_world.copy()
            out_coll.objects.link(no)
            res_objs.append(no)
        return res_objs

    # Stage 19: Smart Bolt/Pin Protection — if an axis-aligned cut plane would slice longitudinally
    # down an existing bolt hole (within 3.0 mm), gently nudge the plane by minimum safe clearance!
    existing_bolts_chk = [o for o in coll.objects if o.name.startswith("EM_Bolt_")]
    safe_planes: List[parting_line_engine.CutPlaneSpec] = []
    nudged_count = 0
    for pl in planes:
        orig = Vector(pl.origin).copy()
        n = Vector(pl.normal).normalized()
        # Check if plane normal is nearly axis-aligned
        dom_ax = max(range(3), key=lambda k: abs(n[k]))
        if abs(n[dom_ax]) > 0.98 and existing_bolts_chk:
            def _hits_parallel_bolt(coord_val: float) -> bool:
                for bo in existing_bolts_chk:
                    b0, b1, bax = amo._bolt_segment_world(bo)
                    if bax != dom_ax and abs(b0[dom_ax] - coord_val) < 3.0:
                        return True
                return False
            if _hits_parallel_bolt(orig[dom_ax]):
                for delta in (3.8, -3.8, 6.5, -6.5):
                    if not _hits_parallel_bolt(orig[dom_ax] + delta):
                        orig[dom_ax] += delta
                        nudged_count += 1
                        break
        safe_planes.append(parting_line_engine.CutPlaneSpec(origin=orig, normal=n, label=pl.label))

    gid = str(coll.get(amo.GROUP_UUID_PROP, ""))
    max_pieces = 256
    cur_pieces: List[Any] = list(pieces)

    target_set = set(target_piece_names) if target_piece_names else None
    for pl in safe_planes:
        # Check safety cap ONLY between planes — NEVER mid-plane (fixes partial-Y-cut bug in test kalıp model.blend!)
        if len(cur_pieces) >= max_pieces:
            break
        nxt_pieces: List[Any] = []
        for p_obj in cur_pieces:
            if target_set is not None and p_obj.name not in target_set:
                nxt_pieces.append(p_obj)
                continue
            p_lo, p_hi = amo._aabb_world(p_obj)
            if _plane_intersects_aabb(pl.origin, pl.normal, p_lo, p_hi):
                subs = _fast_bisect_split(p_obj, pl.origin, pl.normal, coll)
                if subs:
                    old_m = p_obj.data
                    bpy.data.objects.remove(p_obj, do_unlink=True)
                    if old_m.users == 0:
                        bpy.data.meshes.remove(old_m)
                    nxt_pieces.extend(subs)
                else:
                    nxt_pieces.append(p_obj)
            else:
                nxt_pieces.append(p_obj)
        cur_pieces = nxt_pieces

    new_pieces = cur_pieces
    # Tag & renumber cleanly
    for idx, p in enumerate(new_pieces, 1):
        p.name = f"EM_AutoMold_Part_{idx:02d}"
        p[amo.GROUP_UUID_PROP] = gid
        p["easymold_is_piece"] = True
        p["easymold_obj_role"] = "MOLD_PART"
        p["easymold_explode_shift"] = (0.0, 0.0, 0.0)

    # v2.6.0 Anti-Fragmentation: Automatically merge tiny sliver crumbs into their largest touching neighbor!
    props = getattr(getattr(ctx, "scene", None), "easymold_props", None)
    sliver_pct = float(getattr(props, "merge_sliver_pct", 2.0)) if props is not None else 2.0
    merged_slivers = 0
    if sliver_pct > 0.0 and len(new_pieces) > 2:
        mres = consolidate_sliver_pieces(coll, min_vol_pct=sliver_pct, min_dim_mm=7.0)
        merged_slivers = int(mres.get("merged_count", 0))
        new_pieces = amo.get_group_pieces(coll)

    # Update cut history & version number on collection
    hist = json.loads(str(coll.get("easymold_cut_history", "[]")))
    hist.append({"version": ver_num + 1, "planes_applied": [pl.label for pl in planes], "pieces_after": len(new_pieces), "merged_slivers": merged_slivers})
    coll["easymold_cut_history"] = json.dumps(hist)
    coll["easymold_version"] = ver_num + 1

    # Stage 17: Automatically verify & inject missing alignment pins + clamping bolts on new mating seams!
    added_pins = 0
    added_bolts = 0
    if sync_hardware and len(new_pieces) >= 2:
        try:
            rep = mold_revision_engine.auto_repair_mold(context=ctx, source=real_src)
            added_pins = int(rep.get("added_pins", 0))
            added_bolts = int(rep.get("added_bolts", 0))
        except Exception:
            pass

    hw_msg = f", +{added_pins} pim, +{added_bolts} cıvata eklendi" if (added_pins or added_bolts) else ""
    slv_msg = f", {merged_slivers} kırıntı birleştirildi" if merged_slivers else ""
    return {
        "ok": True,
        "version": ver_num + 1,
        "planes_applied": len(planes),
        "piece_count": len(new_pieces),
        "merged_slivers": merged_slivers,
        "added_pins": added_pins,
        "added_bolts": added_bolts,
        "summary_tr": f"Kesim uygulandı (V{ver_num + 1}): {len(planes)} düzlem -> {len(new_pieces)} parça{slv_msg}{hw_msg}.",
    }


def consolidate_sliver_pieces(
    coll: Any,
    *,
    min_vol_pct: float = 2.0,
    min_dim_mm: float = 7.0,
    max_parts: Optional[int] = None,
) -> Dict[str, Any]:
    """v2.6.0 Anti-Fragmentation Engine: Merge tiny puzzle slivers (< min_vol_pct% or < min_dim_mm)
    into their largest touching neighbor via watertight MANIFOLD/EXACT UNION!"""
    if coll is None:
        return {"ok": False, "merged_count": 0, "piece_count": 0, "summary_tr": "Kalıp koleksiyonu yok."}

    from . import mold_boolean_engine
    solvers = mold_boolean_engine._available_boolean_solvers()
    try_solvers = [s for s in ('MANIFOLD', 'EXACT', 'FLOAT') if s in solvers] or ['EXACT']

    merged_count = 0
    for _pass in range(64):
        pcs = amo.get_group_pieces(coll)
        if len(pcs) <= 2:
            break
        info = []
        tot_vol = 0.0
        for p in pcs:
            lo, hi = amo._aabb_world(p)
            sz = hi - lo
            vol = max(0.0, float(utils.mesh_volume(p.data)))
            tot_vol += vol
            info.append((vol, min(sz.x, sz.y, sz.z), p, lo, hi))
        if tot_vol <= 1e-3:
            break
        avg_vol = tot_vol / float(len(pcs))
        vol_thresh = min(tot_vol * (float(min_vol_pct) / 100.0), avg_vol * 0.25)
        info.sort(key=lambda x: x[0])

        # Find smallest piece that is a true sliver (thin < min_dim_mm, tiny < 2 cm³,
        # or < 25% of average piece volume & < min_vol_pct% of total) OR exceeds max_parts budget
        candidate = None
        for vol, min_d, p, lo, hi in info:
            is_sliver = (vol < vol_thresh) or (vol < 1500.0 and min_vol_pct > 0.0) or (min_d < float(min_dim_mm))
            over_budget = (max_parts is not None and len(pcs) > int(max_parts))
            if is_sliver or over_budget:
                candidate = (vol, min_d, p, lo, hi)
                break
        if candidate is None:
            break

        c_vol, _cd, c_obj, c_lo, c_hi = candidate
        # Find largest touching neighbor (AABB overlaps within 1.5 mm)
        neighbors = []
        for n_vol, _nd, n_obj, n_lo, n_hi in info:
            if n_obj == c_obj:
                continue
            if amo._aabb_overlaps(c_lo, c_hi, n_lo, n_hi, pad=1.5):
                neighbors.append((n_vol, n_obj))
        if not neighbors:
            break
        neighbors.sort(key=lambda x: x[0], reverse=True)
        target_obj = neighbors[0][1]

        # Watertight Boolean UNION of c_obj into target_obj
        pre_open = utils.open_edges(target_obj.data)
        merged_ok = False
        for slv in try_solvers:
            mod = target_obj.modifiers.new(name="EM_MergeSliver", type='BOOLEAN')
            mod.operation = 'UNION'
            mod.object = c_obj
            mod.solver = slv
            try:
                dg = bpy.context.evaluated_depsgraph_get()
                ev = target_obj.evaluated_get(dg)
                new_m = bpy.data.meshes.new_from_object(ev)
                target_obj.modifiers.remove(mod)
                if len(new_m.polygons) >= 4 and utils.mesh_volume(new_m) > utils.mesh_volume(target_obj.data) * 0.95:
                    if pre_open == 0 and utils.open_edges(new_m) > 0:
                        bpy.data.meshes.remove(new_m)
                        continue
                    old_m = target_obj.data
                    target_obj.data = new_m
                    new_m.name = old_m.name
                    if old_m.users == 0:
                        bpy.data.meshes.remove(old_m)
                    old_cm = c_obj.data
                    bpy.data.objects.remove(c_obj, do_unlink=True)
                    if old_cm.users == 0:
                        bpy.data.meshes.remove(old_cm)
                    merged_count += 1
                    merged_ok = True
                    break
                else:
                    bpy.data.meshes.remove(new_m)
            except Exception:
                if mod.name in target_obj.modifiers:
                    target_obj.modifiers.remove(mod)
        if not merged_ok:
            break

    # Renumber remaining pieces cleanly
    final_pcs = amo.get_group_pieces(coll)
    gid = str(coll.get(amo.GROUP_UUID_PROP, ""))
    for idx, p in enumerate(final_pcs, 1):
        p.name = f"EM_AutoMold_Part_{idx:02d}"
        p[amo.GROUP_UUID_PROP] = gid
        p["easymold_is_piece"] = True
        p["easymold_obj_role"] = "MOLD_PART"

    return {
        "ok": True,
        "merged_count": merged_count,
        "piece_count": len(final_pcs),
        "summary_tr": f"Parça optimizasyonu: {merged_count} küçük kırıntı parça komşusuyla birleştirildi -> {len(final_pcs)} sağlam parça.",
    }


def apply_cut_tools_to_mold(
    context: Any = None,
    *,
    source: Any = None,
    group_uuid: Optional[str] = None,
    remove_tools_after: bool = False,
    sync_hardware: bool = True,
) -> Dict[str, Any]:
    """Apply all active cut tools (and symmetric mirrors) onto existing mold pieces (supports re-cutting!)."""
    cut_coll = bpy.data.collections.get(CUT_COLL_NAME)
    if cut_coll is None or len(cut_coll.objects) == 0:
        return {"ok": False, "piece_count": 0, "summary_tr": "Uygulanacak kesim düzlemi yok (önce Simetrik Kesim ekleyin)."}

    planes: List[parting_line_engine.CutPlaneSpec] = []
    for tool in sorted(cut_coll.objects, key=lambda o: o.name):
        origin = tool.matrix_world.translation.copy()
        normal = (tool.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
        planes.append(parting_line_engine.CutPlaneSpec(origin=origin, normal=normal, label=tool.name))

    res = apply_plane_specs_to_mold(
        planes, context=context, source=source, group_uuid=group_uuid, sync_hardware=sync_hardware
    )
    if res.get("ok") and remove_tools_after:
        clear_cut_tools()
    return res


def _analyze_mating_seam(obj_a: Any, obj_b: Any) -> Optional[Dict[str, Any]]:
    """Analyze the shared mating seam plane between two touching mold pieces."""
    lo_a, hi_a = amo._aabb_world(obj_a)
    lo_b, hi_b = amo._aabb_world(obj_b)
    ov = [min(hi_a[k], hi_b[k]) - max(lo_a[k], lo_b[k]) for k in range(3)]
    # Touching seam has small overlap/gap on 1 axis and large overlap on the other 2 axes
    if min(ov) < -2.0:
        return None
    seam_ax = min(range(3), key=lambda k: ov[k])
    u_ax, v_ax = [k for k in range(3) if k != seam_ax]
    if ov[u_ax] < 6.0 or ov[v_ax] < 6.0:
        return None
    u_lo = max(lo_a[u_ax], lo_b[u_ax])
    u_hi = min(hi_a[u_ax], hi_b[u_ax])
    v_lo = max(lo_a[v_ax], lo_b[v_ax])
    v_hi = min(hi_a[v_ax], hi_b[v_ax])
    ca = (lo_a[seam_ax] + hi_a[seam_ax]) * 0.5
    cb = (lo_b[seam_ax] + hi_b[seam_ax]) * 0.5
    seam_coord = (hi_a[seam_ax] + lo_b[seam_ax]) * 0.5 if ca < cb else (lo_a[seam_ax] + hi_b[seam_ax]) * 0.5
    normal_a_to_b = Vector((0.0, 0.0, 0.0))
    normal_a_to_b[seam_ax] = 1.0 if cb >= ca else -1.0
    center = Vector((0.0, 0.0, 0.0))
    center[seam_ax] = seam_coord
    center[u_ax] = (u_lo + u_hi) * 0.5
    center[v_ax] = (v_lo + v_hi) * 0.5
    return {
        "seam_axis": seam_ax,
        "u_axis": u_ax,
        "v_axis": v_ax,
        "seam_coord": seam_coord,
        "normal_a_to_b": normal_a_to_b,
        "center": center,
        "u_span": u_hi - u_lo,
        "v_span": v_hi - v_lo,
        "contact_area_mm2": round((u_hi - u_lo) * (v_hi - v_lo), 1),
    }


def _make_joint_prism(
    name: str,
    seam: Dict[str, Any],
    *,
    kind: str,
    clearance_mm: float = 0.0,
    depth_mm: float = 4.0,
    coll: Any = None,
) -> Any:
    """Build a watertight 3D joint prism (TONGUE_GROOVE, DOVETAIL, or GLUE_CHANNEL) aligned to `seam`."""
    n = seam["normal_a_to_b"].normalized()
    u_ax = seam["u_axis"]
    v_ax = seam["v_axis"]
    u_vec = Vector((1.0 if u_ax == 0 else 0.0, 1.0 if u_ax == 1 else 0.0, 1.0 if u_ax == 2 else 0.0))
    v_vec = Vector((1.0 if v_ax == 0 else 0.0, 1.0 if v_ax == 1 else 0.0, 1.0 if v_ax == 2 else 0.0))
    c = seam["center"]
    clr = max(0.0, float(clearance_mm))
    d = max(1.5, float(depth_mm)) + clr
    length_v = max(4.0, min(seam["v_span"] * 0.45, 24.0)) + clr * 2.0
    neck_w = max(3.0, min(seam["u_span"] * 0.22, 10.0)) + clr * 2.0
    head_w = (neck_w * 1.45) if kind == "DOVETAIL" else neck_w
    if kind == "GLUE_CHANNEL":
        neck_w = 2.2 + clr * 2.0
        head_w = neck_w
        d = 1.4 + clr

    embed = 0.6  # Embed across seam to guarantee zero coplanar Boolean skin!
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    try:
        # 8-vertex trapezoidal prism (neck at seam - embed, head at seam + d)
        hv = length_v * 0.5
        hn = neck_w * 0.5
        hh = head_w * 0.5
        pts = [
            c - n * embed - u_vec * hn - v_vec * hv,
            c - n * embed + u_vec * hn - v_vec * hv,
            c - n * embed + u_vec * hn + v_vec * hv,
            c - n * embed - u_vec * hn + v_vec * hv,
            c + n * d - u_vec * hh - v_vec * hv,
            c + n * d + u_vec * hh - v_vec * hv,
            c + n * d + u_vec * hh + v_vec * hv,
            c + n * d - u_vec * hh + v_vec * hv,
        ]
        vs = [bm.verts.new(p) for p in pts]
        bm.faces.new((vs[0], vs[3], vs[2], vs[1]))
        bm.faces.new((vs[4], vs[5], vs[6], vs[7]))
        bm.faces.new((vs[0], vs[1], vs[5], vs[4]))
        bm.faces.new((vs[1], vs[2], vs[6], vs[5]))
        bm.faces.new((vs[2], vs[3], vs[7], vs[6]))
        bm.faces.new((vs[3], vs[0], vs[4], vs[7]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    if coll is not None:
        coll.objects.link(obj)
    return obj


def join_selected_mold_pieces(
    piece_objs: List[Any],
    *,
    mode: str = "UNION",
    glue_clearance_mm: float = 0.25,
    lock_depth_mm: float = 4.0,
    context: Any = None,
) -> Dict[str, Any]:
    """v3.4.0 True Geometric Piece Joining & Mechanical Interlock Engine:
    - `UNION`: Real watertight Boolean UNION (NEVER bpy.ops.object.join!) with manifold check.
    - `TONGUE_GROOVE`: Male-female tongue & groove interlock along mating seam.
    - `DOVETAIL`: Trapezoidal dovetail mechanical lock along mating seam.
    - `GLUE_CHANNEL`: Recessed adhesive channel + calibrated glue clearance along mating seam.
    """
    from . import mold_boolean_engine, mold_revision_engine

    pieces = [o for o in (piece_objs or []) if o is not None and o.type == 'MESH']
    if len(pieces) < 2:
        return {"ok": False, "summary_tr": "Birleştirme veya kilit eklemek için en az 2 kalıp parçası seçin."}

    coll = pieces[0].users_collection[0] if pieces[0].users_collection else bpy.context.scene.collection
    if coll.name.startswith("EM_AutoMold_"):
        mold_revision_engine.save_mold_version(coll, label=f"pre_join_{mode.lower()}")

    m = str(mode or "UNION").upper()
    seam = _analyze_mating_seam(pieces[0], pieces[1])

    if m == "UNION":
        base = pieces[0]
        merged = 0
        for other in pieces[1:]:
            bres = mold_boolean_engine.safe_boolean(base, other, 'UNION', prefer_manifold=True)
            if not bres.ok:
                return {"ok": False, "summary_tr": f"Gerçek Boolean UNION başarısız ({base.name} + {other.name}): {bres.reason}"}
            old_m = other.data
            bpy.data.objects.remove(other, do_unlink=True)
            if old_m.users == 0:
                bpy.data.meshes.remove(old_m)
            merged += 1
        open_e = utils.open_edges(base.data)
        return {
            "ok": open_e == 0,
            "mode": "UNION",
            "merged_count": merged,
            "result_object": base.name,
            "open_edges": open_e,
            "seam_analysis": seam,
            "summary_tr": f"Gerçek Boolean UNION tamamlandı: {merged + 1} parça -> {base.name} (açık kenar={open_e}).",
        }

    if seam is None:
        return {"ok": False, "summary_tr": "Seçili parçalar arasında geçerli bir temas yüzeyi bulunamadı."}

    obj_a, obj_b = pieces[0], pieces[1]
    if m in ("TONGUE_GROOVE", "DOVETAIL"):
        male_prism = _make_joint_prism(f"_EM_JointMale_{m}", seam, kind=m, clearance_mm=0.0, depth_mm=lock_depth_mm, coll=coll)
        fem_prism = _make_joint_prism(f"_EM_JointFem_{m}", seam, kind=m, clearance_mm=glue_clearance_mm, depth_mm=lock_depth_mm + 0.3, coll=coll)
        try:
            r_a = mold_boolean_engine.safe_boolean(obj_a, male_prism, 'UNION', prefer_manifold=True)
            r_b = mold_boolean_engine.safe_boolean(obj_b, fem_prism, 'DIFFERENCE', prefer_manifold=True)
        finally:
            for tmp in (male_prism, fem_prism):
                tm = tmp.data
                bpy.data.objects.remove(tmp, do_unlink=True)
                if tm.users == 0:
                    bpy.data.meshes.remove(tm)
        open_a = utils.open_edges(obj_a.data)
        open_b = utils.open_edges(obj_b.data)
        ok = bool(r_a.ok and r_b.ok and open_a == 0 and open_b == 0)
        return {
            "ok": ok,
            "mode": m,
            "seam_analysis": seam,
            "open_edges": open_a + open_b,
            "summary_tr": f"{m} kilidi uygulandı ({obj_a.name} ↔ {obj_b.name}, temas={seam['contact_area_mm2']} mm², boşluk={glue_clearance_mm:.2f} mm, açık kenar={open_a + open_b}).",
        }

    if m == "GLUE_CHANNEL":
        # Symmetric glue channel carved into BOTH mating faces + glue clearance
        ch_a = _make_joint_prism("_EM_GlueCh_A", seam, kind="GLUE_CHANNEL", clearance_mm=glue_clearance_mm, depth_mm=1.4, coll=coll)
        seam_rev = dict(seam)
        seam_rev["normal_a_to_b"] = -seam["normal_a_to_b"]
        ch_b = _make_joint_prism("_EM_GlueCh_B", seam_rev, kind="GLUE_CHANNEL", clearance_mm=glue_clearance_mm, depth_mm=1.4, coll=coll)
        try:
            r_a = mold_boolean_engine.safe_boolean(obj_a, ch_b, 'DIFFERENCE', prefer_manifold=True)
            r_b = mold_boolean_engine.safe_boolean(obj_b, ch_a, 'DIFFERENCE', prefer_manifold=True)
        finally:
            for tmp in (ch_a, ch_b):
                tm = tmp.data
                bpy.data.objects.remove(tmp, do_unlink=True)
                if tm.users == 0:
                    bpy.data.meshes.remove(tm)
        open_a = utils.open_edges(obj_a.data)
        open_b = utils.open_edges(obj_b.data)
        ok = bool(r_a.ok and r_b.ok and open_a == 0 and open_b == 0)
        return {
            "ok": ok,
            "mode": "GLUE_CHANNEL",
            "seam_analysis": seam,
            "open_edges": open_a + open_b,
            "summary_tr": f"Yapıştırıcı kanalı açıldı ({obj_a.name} ↔ {obj_b.name}, boşluk={glue_clearance_mm:.2f} mm, açık kenar={open_a + open_b}).",
        }

    return {"ok": False, "summary_tr": f"Bilinmeyen birleştirme modu: {m}"}
