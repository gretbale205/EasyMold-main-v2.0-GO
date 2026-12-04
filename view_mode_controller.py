# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Viewport X-Ray, Wireframe & Mesh Inspection Controller (v2.8.0).

Provides one-click programmatic control over Blender 5.3 View3D shading and
EasyMold per-role visibility while saving and restoring the user's original
viewport settings on `NORMAL` / `reset_view_mode()`.
"""
from typing import Any, Dict, List

import bpy

from . import auto_mold_orchestrator as amo

_SAVED_SHADING_KEY = "easymold_saved_viewport_state"


def _iter_view3d_spaces(context: Any) -> List[Any]:
    spaces = []
    screen = getattr(context, "screen", None)
    if screen is None:
        return spaces
    for area in getattr(screen, "areas", []):
        if area.type == 'VIEW_3D':
            for sp in area.spaces:
                if sp.type == 'VIEW_3D':
                    spaces.append(sp)
    return spaces


def set_view_mode(
    context: Any,
    mode: str = "XRAY",
    *,
    xray_alpha: float = 0.30,
) -> Dict[str, Any]:
    """Switch 3D Viewport & active mold pieces between NORMAL, XRAY, MESH, WIREFRAME, and XRAY_MESH."""
    ctx = context if context is not None else bpy.context
    scene = getattr(ctx, "scene", None)
    m = str(mode or "NORMAL").upper()
    spaces = _iter_view3d_spaces(ctx)

    # Save user's original viewport shading once before overriding
    if scene is not None and m != "NORMAL" and _SAVED_SHADING_KEY not in scene:
        if spaces:
            sh = spaces[0].shading
            ov = spaces[0].overlay
            scene[_SAVED_SHADING_KEY] = (
                f"{sh.type}|{int(bool(sh.show_xray))}|{float(sh.xray_alpha):.3f}|"
                f"{int(bool(getattr(ov, 'show_wireframes', False)))}"
            )

    if m == "NORMAL":
        saved = str(scene.get(_SAVED_SHADING_KEY, "")) if scene is not None else ""
        parts = saved.split("|") if saved else []
        for sp in spaces:
            if len(parts) == 4:
                try:
                    sp.shading.type = parts[0]
                    sp.shading.show_xray = bool(int(parts[1]))
                    sp.shading.xray_alpha = float(parts[2])
                    sp.overlay.show_wireframes = bool(int(parts[3]))
                except Exception:
                    pass
            else:
                sp.shading.type = 'SOLID'
                sp.shading.show_xray = False
                sp.overlay.show_wireframes = False
        if scene is not None and _SAVED_SHADING_KEY in scene:
            del scene[_SAVED_SHADING_KEY]
        # Restore solid display on ALL mold pieces (active group + any 30-mold gallery pieces!)
        target_objs = list(amo.get_group_pieces(amo.resolve_mold_group(context=ctx))) if amo.resolve_mold_group(context=ctx) is not None else []
        for obj in bpy.data.objects:
            if obj.type == "MESH" and (obj.get("easymold_role") in ("mold_piece", "silicone_insert") or obj.get("easymold_obj_role") == "MOLD_PART"):
                if obj not in target_objs:
                    target_objs.append(obj)
        for p in target_objs:
            p.display_type = 'TEXTURED'
            p.show_wire = False
            if hasattr(p, "show_all_edges"):
                p.show_all_edges = False
        if scene is not None:
            scene["easymold_active_view_mode"] = "NORMAL"
        return {"ok": True, "mode": "NORMAL", "spaces_updated": len(spaces), "summary_tr": "Görünüm normale döndürüldü."}

    # Apply requested inspection mode (NORMAL, XRAY, MESH/EDGES, WIREFRAME, XRAY_MESH)
    if m == "EDGES":
        m = "MESH"
    for sp in spaces:
        if m == "XRAY":
            sp.shading.type = 'SOLID'
            sp.shading.show_xray = True
            sp.shading.xray_alpha = max(0.05, min(0.95, float(xray_alpha)))
            sp.overlay.show_wireframes = False
        elif m == "MESH":
            sp.shading.type = 'SOLID'
            sp.shading.show_xray = False
            sp.overlay.show_wireframes = True
            if hasattr(sp.overlay, "wireframe_threshold"):
                sp.overlay.wireframe_threshold = 1.0
        elif m == "WIREFRAME":
            sp.shading.type = 'WIREFRAME'
            sp.shading.show_xray_wireframe = True
        elif m == "XRAY_MESH":
            sp.shading.type = 'SOLID'
            sp.shading.show_xray = True
            sp.shading.xray_alpha = max(0.05, min(0.95, float(xray_alpha)))
            sp.overlay.show_wireframes = True
            if hasattr(sp.overlay, "wireframe_threshold"):
                sp.overlay.wireframe_threshold = 1.0

    # Also set per-piece display attributes across active group + all gallery mold pieces!
    target_objs = list(amo.get_group_pieces(amo.resolve_mold_group(context=ctx))) if amo.resolve_mold_group(context=ctx) is not None else []
    for obj in bpy.data.objects:
        if obj.type == "MESH" and (obj.get("easymold_role") in ("mold_piece", "silicone_insert") or obj.get("easymold_obj_role") == "MOLD_PART"):
            if obj not in target_objs:
                target_objs.append(obj)
    for p in target_objs:
        if m == "WIREFRAME":
            p.display_type = 'WIRE'
            p.show_wire = True
            if hasattr(p, "show_all_edges"):
                p.show_all_edges = True
        elif m in ("MESH", "XRAY_MESH"):
            p.display_type = 'SOLID'
            p.show_wire = True
            if hasattr(p, "show_all_edges"):
                p.show_all_edges = True
        else:
            p.display_type = 'SOLID'
            p.show_wire = False
            if hasattr(p, "show_all_edges"):
                p.show_all_edges = False

    if scene is not None:
        scene["easymold_active_view_mode"] = m
    labels = {
        "XRAY": "X-Ray (yarı saydam iç görünüm)",
        "MESH": "Mesh (katı + tel kafes ağ)",
        "WIREFRAME": "Tel Kafes (Wireframe)",
        "XRAY_MESH": "X-Ray + Mesh",
    }
    return {
        "ok": True,
        "mode": m,
        "spaces_updated": len(spaces),
        "summary_tr": f"Görünüm modu aktif: {labels.get(m, m)}.",
    }


def toggle_role_visibility(context: Any, role: str, visible: bool) -> Dict[str, Any]:
    """Show/hide EasyMold objects by their standardized `easymold_obj_role`."""
    ctx = context if context is not None else bpy.context
    coll = amo.resolve_mold_group(context=ctx)
    if coll is None:
        return {"ok": False, "count": 0, "summary_tr": "Aktif kalıp grubu bulunamadı."}
    r = str(role or "").upper()
    cnt = 0
    for o in coll.objects:
        if str(o.get("easymold_obj_role", "")).upper() == r:
            o.hide_viewport = not bool(visible)
            cnt += 1
    return {"ok": True, "role": r, "visible": bool(visible), "count": cnt, "summary_tr": f"{r}: {'açık' if visible else 'gizli'} ({cnt} nesne)."}
