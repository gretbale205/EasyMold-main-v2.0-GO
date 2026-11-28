# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Display-Only Cross-Section Renderer (Stage 9C.2).

Renders a sliced cross-section of a mold part without ever mutating the original mesh:
- Clones the target mesh into a temporary object
- Runs `bmesh.ops.bisect_plane(..., clear_outer=True, use_fill=True)`
- Colors newly generated cut-cap faces red (`UNDERCUT` material)
- Hides original object only during render, then restores visibility and deletes the clone in `finally`
"""
from typing import Any, Tuple

import bmesh
import bpy
from mathutils import Vector

from . import screenshot_capture as sc, utils


def render_cross_section(
    scene: Any,
    part: Any,
    plane_normal: Tuple[float, float, float],
    plane_point: Tuple[float, float, float],
    output_path: str,
    max_width: int = 1280,
    max_height: int = 720,
) -> sc.CaptureResult:
    """Render a display-only cross-section of `part` along `(plane_point, plane_normal)`."""
    if scene is None or part is None or getattr(part, "type", None) != "MESH" or len(part.data.vertices) == 0:
        return sc.CaptureResult(False, None, sc.SKIP, "Kesit alınacak geçerli mesh yok")

    n_vec = Vector((float(plane_normal[0]), float(plane_normal[1]), float(plane_normal[2])))
    if n_vec.length < 1e-8:
        return sc.CaptureResult(False, None, sc.SKIP, "Geçersiz kesit düzlemi normali")
    n_vec.normalize()
    p_vec = Vector((float(plane_point[0]), float(plane_point[1]), float(plane_point[2])))

    tmp_mesh = None
    tmp_obj = None
    orig_hide_render = part.hide_render
    orig_hide_viewport = part.hide_viewport

    try:
        bm = bmesh.new()
        try:
            bm.from_mesh(part.data)
            bm.transform(part.matrix_world)
            geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
            res = bmesh.ops.bisect_plane(
                bm,
                geom=geom,
                plane_co=p_vec,
                plane_no=n_vec,
                clear_outer=True,
                clear_inner=False,
            )
            cut_edges = [g for g in res.get("geom_cut", []) if isinstance(g, bmesh.types.BMEdge)]
            cap_faces = set()
            if cut_edges:
                fill_res = bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=cut_edges)
                cap_faces = {g for g in fill_res.get("geom", []) if isinstance(g, bmesh.types.BMFace)}
            for f in bm.faces:
                f.material_index = 1 if f in cap_faces else 0

            tmp_mesh = bpy.data.meshes.new(f"EasyMold_CrossSection_{part.name}")
            bm.to_mesh(tmp_mesh)
        finally:
            bm.free()

        tmp_mesh.materials.clear()
        tmp_mesh.materials.append(utils.get_material("BASE"))
        tmp_mesh.materials.append(utils.get_material("UNDERCUT"))  # red cut highlight

        tmp_obj = bpy.data.objects.new(f"EasyMold_CrossSection_{part.name}", tmp_mesh)
        scene.collection.objects.link(tmp_obj)

        part.hide_render = True
        part.hide_viewport = True
        bpy.context.view_layer.update()

        return sc.capture_viewport(
            scene,
            output_path,
            mode="camera",
            max_width=max_width,
            max_height=max_height,
        )
    except Exception as exc:
        return sc.CaptureResult(False, None, sc.SKIP, f"Kesit render hatası: {exc}")
    finally:
        part.hide_render = orig_hide_render
        part.hide_viewport = orig_hide_viewport
        if tmp_obj is not None:
            bpy.data.objects.remove(tmp_obj, do_unlink=True)
        if tmp_mesh is not None:
            bpy.data.meshes.remove(tmp_mesh)
        if bpy.context.view_layer is not None:
            bpy.context.view_layer.update()
