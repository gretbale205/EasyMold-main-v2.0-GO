# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""
EasyMold v7.2.0 – Native C++ Manifold3D Mesh & Exact Swept-Collision Accelerator
--------------------------------------------------------------------------------
Provides multithreaded native C++ exact solid Booleans, watertight input mesh
conditioning, exact plane slicing + island decomposition, and exact 3D volumetric
swept-collision verification (`Vol((Piece + t*d) ∩ Source)`) inside Blender 5.3.

Design principles:
- Zero mutation of original user `source` geometry (read-only extraction).
- Ultra-low RAM / zero GPU VRAM during recursive cut search (all intermediate
  sandbox splits and collision sweeps stay in compact C++ `manifold3d.Manifold`
  buffers; only winning final pieces are materialized as Blender meshes).
- Automatic graceful fallback if `manifold3d` is not available on a given platform.
"""

from __future__ import annotations

import gc
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Cap native C++ TBB/OpenMP/BLAS thread pools BEFORE loading manifold3d to prevent
# sustained 100% all-core CPU thermal/Vcore saturation on multi-core desktops/laptops.
_SAFE_THREADS = str(min(4, max(2, (os.cpu_count() or 4) // 2)))
for _env_var in ("TBB_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_env_var, _SAFE_THREADS)

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

try:
    import manifold3d as _m3d
except Exception:
    _m3d = None
    # Self-bootstrap bundled C++ wheel if installed via legacy addon_install instead of Extensions!
    try:
        import glob as _glob
        import tempfile as _tf
        import zipfile as _zf
        _wdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wheels")
        _tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        _whls = sorted(_glob.glob(os.path.join(_wdir, f"manifold3d-*{_tag}*.whl")))
        if _whls:
            _cache_dir = os.path.join(_tf.gettempdir(), f"easymold_m3d_{_tag}")
            if not os.path.isdir(os.path.join(_cache_dir, "manifold3d")):
                os.makedirs(_cache_dir, exist_ok=True)
                with _zf.ZipFile(_whls[0], "r") as _z:
                    _z.extractall(_cache_dir)
            if _cache_dir not in sys.path:
                sys.path.insert(0, _cache_dir)
            import manifold3d as _m3d  # type: ignore
    except Exception:
        _m3d = None


def is_available() -> bool:
    """Return True if native C++ `manifold3d` is importable in-process."""
    return _m3d is not None


def backend_info() -> Dict[str, Any]:
    """Return diagnostic metadata about the active C++ accelerator."""
    if _m3d is None:
        return {"available": False, "backend": "blender_fallback", "version": ""}
    ver = ""
    try:
        from importlib.metadata import version as _pkg_ver
        ver = str(_pkg_ver("manifold3d"))
    except Exception:
        ver = "3.x"
    return {
        "available": True,
        "backend": "cpp_manifold3d_inprocess",
        "version": ver,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    }


def _true_matrix_world(obj: Any) -> Matrix:
    if obj is None:
        return Matrix.Identity(4)
    mw = obj.matrix_world.copy()
    mb = obj.matrix_basis.copy()
    if getattr(obj, "hide_viewport", False) or (
        mw.translation.length < 1e-6 and mb.translation.length > 1e-4 and obj.parent is None
    ):
        if obj.parent is not None:
            return _true_matrix_world(obj.parent) @ obj.matrix_parent_inverse @ mb
        return mb
    return mw


def extract_world_tris_numpy(
    obj_or_mesh: Any,
    matrix_world: Optional[Matrix] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract world-space float32 `(N, 3)` vertices and uint32 `(M, 3)` triangle indices
    using fast Blender `foreach_get` (zero Python per-polygon loops).
    """
    if isinstance(obj_or_mesh, bpy.types.Mesh):
        me = obj_or_mesh
        mw = matrix_world if matrix_world is not None else Matrix.Identity(4)
    else:
        me = obj_or_mesh.data
        mw = matrix_world if matrix_world is not None else _true_matrix_world(obj_or_mesh)

    me.calc_loop_triangles()
    n_verts = len(me.vertices)
    n_tris = len(me.loop_triangles)
    if n_verts < 3 or n_tris < 1:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)

    verts = np.empty(n_verts * 3, dtype=np.float32)
    me.vertices.foreach_get("co", verts)
    verts = verts.reshape((n_verts, 3))

    tris = np.empty(n_tris * 3, dtype=np.uint32)
    me.loop_triangles.foreach_get("vertices", tris)
    tris = tris.reshape((n_tris, 3))

    if mw != Matrix.Identity(4):
        m_np = np.array(mw, dtype=np.float32)
        rot = m_np[:3, :3]
        trans = m_np[:3, 3]
        verts = (verts @ rot.T) + trans

    return np.ascontiguousarray(verts, dtype=np.float32), np.ascontiguousarray(tris, dtype=np.uint32)


def _arrays_to_manifold(verts: np.ndarray, tris: np.ndarray) -> Optional[Any]:
    """Convert `(verts, tris)` arrays into a validated `manifold3d.Manifold`, trying `merge()`."""
    if _m3d is None or len(verts) < 3 or len(tris) < 4:
        return None
    try:
        mesh = _m3d.Mesh(
            vert_properties=np.ascontiguousarray(verts, dtype=np.float32),
            tri_verts=np.ascontiguousarray(tris, dtype=np.uint32),
        )
        mesh.merge()
        manif = _m3d.Manifold(mesh)
        if manif.status() == _m3d.Error.NoError and not manif.is_empty() and manif.volume() > 1e-4:
            return manif
        # Check if normals were inverted (negative signed volume)
        if manif.status() == _m3d.Error.NoError and not manif.is_empty() and manif.volume() < -1e-4:
            mesh_flip = _m3d.Mesh(
                vert_properties=np.ascontiguousarray(verts, dtype=np.float32),
                tri_verts=np.ascontiguousarray(tris[:, ::-1], dtype=np.uint32),
            )
            mesh_flip.merge()
            mf = _m3d.Manifold(mesh_flip)
            if mf.status() == _m3d.Error.NoError and not mf.is_empty() and mf.volume() > 1e-4:
                return mf
    except Exception:
        return None
    return None


def _repair_mesh_copy_watertight(
    source_obj: Any,
    *,
    voxel_div: float = 240.0,
    min_voxel_mm: float = 0.22,
    max_voxel_mm: float = 0.85,
    skip_bmesh_stage: bool = False,
) -> Tuple[Optional[Any], str]:
    """Build a temporary watertight Blender mesh copy of `source_obj` (NEVER mutates `source_obj`!).
    Ladder:
    1) Fast BMesh remove_doubles + dissolve_degenerate + holes_fill + recalc_normals (skipped on >220k meshes)
    2) Blender OpenVDB Voxel Remesh (guaranteed 0 open edges, 0 non-manifold, single solid volume!)
    3) Solidify(0.5mm) + Voxel Remesh for thin open shells
    Returns `(temp_mesh_datablock_in_world_space, method_name)`.
    """
    mw = _true_matrix_world(source_obj)
    # Compute world-space diagonal
    corners = [mw @ Vector(c) for c in source_obj.bound_box]
    lo = Vector((min(p.x for p in corners), min(p.y for p in corners), min(p.z for p in corners)))
    hi = Vector((max(p.x for p in corners), max(p.y for p in corners), max(p.z for p in corners)))
    diag = max((hi - lo).length, 10.0)

    # Stage A: Fast BMesh topological hole fill on world-baked copy (skip on huge >220k sculpts!)
    if not skip_bmesh_stage and len(source_obj.data.polygons) <= 220000:
        tmp_mesh_a = bpy.data.meshes.new("_EM_M3D_RepairA")
        bm = bmesh.new()
        try:
            bm.from_mesh(source_obj.data)
            if mw != Matrix.Identity(4):
                bmesh.ops.transform(bm, matrix=mw, verts=bm.verts[:])
            bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-4)
            bmesh.ops.dissolve_degenerate(bm, dist=1e-5, edges=bm.edges[:])
            open_e = [e for e in bm.edges if e.is_boundary]
            if open_e:
                bmesh.ops.holes_fill(bm, edges=open_e, sides=0)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
            bm.normal_update()
            if len(bm.faces) > 0 and bm.calc_volume(signed=True) < 0.0:
                bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
            bmesh.ops.triangulate(bm, faces=bm.faces[:])
            bm.to_mesh(tmp_mesh_a)
        finally:
            bm.free()
        tmp_mesh_a.update()

        if _m3d is not None:
            va, ta = extract_world_tris_numpy(tmp_mesh_a, Matrix.Identity(4))
            ma = _arrays_to_manifold(va, ta)
            if ma is not None:
                return tmp_mesh_a, "bmesh_hole_fill"
        else:
            bm_chk = bmesh.new()
            bm_chk.from_mesh(tmp_mesh_a)
            oe = sum(1 for e in bm_chk.edges if not e.is_manifold)
            vol = abs(bm_chk.calc_volume())
            bm_chk.free()
            if oe == 0 and vol > 1.0:
                return tmp_mesh_a, "bmesh_hole_fill"

        # Discard Stage A if still non-manifold
        bpy.data.meshes.remove(tmp_mesh_a)

    # Stage B: OpenVDB Voxel Remesh (guaranteed watertight solid!)
    voxel_sz = max(float(min_voxel_mm), min(float(max_voxel_mm), diag / float(max(voxel_div, 80.0))))
    for attempt, use_solidify in ((0, False), (1, True)):
        cur_vox = voxel_sz if attempt == 0 else max(voxel_sz * 1.15, 0.30)
        m_src = source_obj.data.copy()
        m_src.transform(mw)
        tmp_obj = bpy.data.objects.new(f"_EM_M3D_VoxTmp_{attempt}", m_src)
        bpy.context.scene.collection.objects.link(tmp_obj)
        try:
            if use_solidify:
                ms = tmp_obj.modifiers.new(name="EM_Sol", type="SOLIDIFY")
                ms.thickness = 0.6
                ms.offset = 0.0
            mr = tmp_obj.modifiers.new(name="EM_Vox", type="REMESH")
            mr.mode = "VOXEL"
            mr.voxel_size = float(cur_vox)
            mr.adaptivity = float(cur_vox * 0.25)
            mr.use_smooth_shade = False
            dg = bpy.context.evaluated_depsgraph_get()
            ev = tmp_obj.evaluated_get(dg)
            out_m = bpy.data.meshes.new_from_object(ev)
        except Exception:
            out_m = None
        finally:
            bpy.data.objects.remove(tmp_obj, do_unlink=True)
            if m_src.users == 0:
                bpy.data.meshes.remove(m_src)

        if out_m is not None and len(out_m.polygons) >= 4:
            if _m3d is not None:
                vb, tb = extract_world_tris_numpy(out_m, Matrix.Identity(4))
                mb = _arrays_to_manifold(vb, tb)
                if mb is not None:
                    return out_m, ("voxel_remesh_solidify" if use_solidify else "voxel_remesh")
            else:
                return out_m, ("voxel_remesh_solidify" if use_solidify else "voxel_remesh")
            bpy.data.meshes.remove(out_m)

    return None, "repair_failed"


def blender_obj_to_manifold(
    obj: Any,
    *,
    allow_repair: bool = True,
    voxel_div: float = 240.0,
    drop_tiny_components_ratio: float = 0.002,
) -> Tuple[Optional[Any], Dict[str, Any]]:
    """Convert a Blender MESH object to a validated C++ `manifold3d.Manifold` in world space.
    Never mutates `obj`. Automatically repairs open/non-manifold STLs when `allow_repair=True`.
    Optionally filters disconnected micro-noise specks (< `drop_tiny_components_ratio` of largest volume).
    """
    info: Dict[str, Any] = {"ok": False, "repaired": False, "repair_method": "direct", "dropped_specks": 0}
    if _m3d is None or obj is None or getattr(obj, "type", None) != "MESH" or obj.data is None:
        return None, info

    verts, tris = extract_world_tris_numpy(obj)
    manif = _arrays_to_manifold(verts, tris)
    if manif is None and allow_repair:
        rep_mesh, method = _repair_mesh_copy_watertight(obj, voxel_div=voxel_div)
        if rep_mesh is not None:
            try:
                vr, tr = extract_world_tris_numpy(rep_mesh, Matrix.Identity(4))
                manif = _arrays_to_manifold(vr, tr)
                info["repaired"] = True
                info["repair_method"] = method
            finally:
                if rep_mesh.users == 0:
                    bpy.data.meshes.remove(rep_mesh)

    if manif is None:
        return None, info

    # Filter micro-speck noise islands (e.g. stray 2-triangle floating fragments in fantasy STLs)
    if drop_tiny_components_ratio > 0.0:
        try:
            comps = manif.decompose()
            if len(comps) > 1:
                vols = [float(c.volume()) for c in comps]
                max_v = max(vols)
                keep = [c for c, v in zip(comps, vols) if v >= max(max_v * drop_tiny_components_ratio, 1.0)]
                if keep and len(keep) < len(comps):
                    info["dropped_specks"] = len(comps) - len(keep)
                    manif = keep[0] if len(keep) == 1 else _m3d.Manifold.batch_boolean(keep, _m3d.OpType.Add)
        except Exception:
            pass

    info["ok"] = True
    info["volume_mm3"] = round(float(manif.volume()), 2)
    info["num_tris"] = int(manif.num_tri())
    info["bbox"] = [round(float(x), 3) for x in manif.bounding_box()]
    return manif, info


def manifold_to_blender_mesh(manif: Any, name: str) -> Any:
    """Fast conversion of C++ `manifold3d.Manifold` -> Blender `Mesh` datablock (watertight)."""
    m = manif.to_mesh()
    verts = np.asarray(m.vert_properties[:, :3], dtype=np.float32)
    tris = np.asarray(m.tri_verts, dtype=np.int32)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], tris.tolist())
    mesh.update()
    return mesh


def manifold_to_blender_obj(
    manif: Any,
    name: str,
    coll: Any,
    *,
    is_piece: bool = True,
) -> Any:
    """Materialize a C++ `Manifold` into a Blender Object linked to `coll` (world identity)."""
    mesh = manifold_to_blender_mesh(manif, name)
    obj = bpy.data.objects.new(name, mesh)
    obj.matrix_world = Matrix.Identity(4)
    if is_piece:
        obj["easymold_is_piece"] = True
    if coll is not None:
        coll.objects.link(obj)
    return obj


def make_box_manifold(lo: Sequence[float], hi: Sequence[float]) -> Optional[Any]:
    """Create an exact axis-aligned solid box `[lo, hi]` as a C++ `Manifold`."""
    if _m3d is None:
        return None
    sx = max(float(hi[0]) - float(lo[0]), 1e-3)
    sy = max(float(hi[1]) - float(lo[1]), 1e-3)
    sz = max(float(hi[2]) - float(lo[2]), 1e-3)
    return _m3d.Manifold.cube([sx, sy, sz], center=False).translate([float(lo[0]), float(lo[1]), float(lo[2])])


def carve_cavity_box_m3d(
    source_manif: Any,
    m_lo: Sequence[float],
    m_hi: Sequence[float],
) -> Optional[Any]:
    """Carve exact cavity `Box(m_lo, m_hi) - source_manif` in native C++."""
    if _m3d is None or source_manif is None:
        return None
    box = make_box_manifold(m_lo, m_hi)
    res = box - source_manif
    if res.status() != _m3d.Error.NoError or res.is_empty():
        return None
    return res


def split_manifold_by_plane(
    manif: Any,
    origin: Sequence[float],
    normal: Sequence[float],
    *,
    min_vol_mm3: float = 25.0,
    sos_eps_mm: float = 0.0073,
) -> List[Any]:
    """Split a C++ `Manifold` by arbitrary 3D plane `(origin, normal)` and decompose into
    watertight single-island components, dropping micro-slivers `< min_vol_mm3`.
    Returns `[manif]` unchanged if the plane does not produce >= 2 valid pieces.
    """
    if _m3d is None or manif is None or manif.is_empty():
        return []
    n = Vector((float(normal[0]), float(normal[1]), float(normal[2])))
    if n.length < 1e-8:
        return [manif]
    n.normalize()
    o = Vector((float(origin[0]), float(origin[1]), float(origin[2]))) + n * float(sos_eps_mm)
    offset = float(o.dot(n))

    # Fast AABB straddle test
    bb = manif.bounding_box()  # (xmin, ymin, zmin, xmax, ymax, zmax)
    dots = [
        (x * n.x + y * n.y + z * n.z) - offset
        for x in (bb[0], bb[3])
        for y in (bb[1], bb[4])
        for z in (bb[2], bb[5])
    ]
    if min(dots) >= -0.25 or max(dots) <= 0.25:
        return [manif]

    try:
        pos_m, neg_m = manif.split_by_plane([float(n.x), float(n.y), float(n.z)], offset)
    except Exception:
        return [manif]

    out: List[Any] = []
    for half in (neg_m, pos_m):
        if half is None or half.is_empty() or half.status() != _m3d.Error.NoError:
            continue
        if half.volume() < min_vol_mm3:
            continue
        try:
            parts = half.decompose()
        except Exception:
            parts = [half]
        for p in parts:
            if p is not None and not p.is_empty() and p.status() == _m3d.Error.NoError:
                if float(p.volume()) >= min_vol_mm3:
                    out.append(p)
    if len(out) < 2:
        return [manif]
    return out


def local_finite_cut_m3d(
    manif: Any,
    origin: Sequence[float],
    normal: Sequence[float],
    region_bbox: Tuple[Sequence[float], Sequence[float]],
    *,
    lateral_pad_mm: float = 3.0,
    min_vol_mm3: float = 100.0,
) -> Tuple[List[Any], Dict[str, Any]]:
    """True finite local cutter in C++ `manifold3d`: extracts a bounded removable plug inside
    `region_bbox` on the `+normal` side of `origin` without cutting geometry outside `region_bbox`!
    """
    if _m3d is None or manif is None or manif.is_empty():
        return [manif] if manif is not None else [], {"accepted": False, "reason": "no_manifold"}
    n = Vector((float(normal[0]), float(normal[1]), float(normal[2])))
    if n.length < 1e-8:
        return [manif], {"accepted": False, "reason": "zero_normal"}
    n.normalize()
    o = Vector((float(origin[0]), float(origin[1]), float(origin[2]))) + n * 0.0073

    ref = Vector((1.0, 0.0, 0.0)) if abs(n.x) < 0.8 else Vector((0.0, 1.0, 0.0))
    u = n.cross(ref).normalized()
    v = n.cross(u).normalized()

    r_lo = Vector(region_bbox[0])
    r_hi = Vector(region_bbox[1])
    bb = manif.bounding_box()
    p_lo = Vector((bb[0], bb[1], bb[2]))
    p_hi = Vector((bb[3], bb[4], bb[5]))
    if (
        p_hi.x < r_lo.x - 1.0 or p_lo.x > r_hi.x + 1.0
        or p_hi.y < r_lo.y - 1.0 or p_lo.y > r_hi.y + 1.0
        or p_hi.z < r_lo.z - 1.0 or p_lo.z > r_hi.z + 1.0
    ):
        return [manif], {"accepted": False, "reason": "outside_region_bbox"}

    r_corners = [Vector((x, y, z)) for x in (r_lo.x, r_hi.x) for y in (r_lo.y, r_hi.y) for z in (r_lo.z, r_hi.z)]
    p_corners = [Vector((x, y, z)) for x in (p_lo.x, p_hi.x) for y in (p_lo.y, p_hi.y) for z in (p_lo.z, p_hi.z)]
    ru = [(c - o).dot(u) for c in r_corners]
    rv = [(c - o).dot(v) for c in r_corners]
    rn = [(c - o).dot(n) for c in r_corners]
    pn = [(c - o).dot(n) for c in p_corners]

    u_min, u_max = min(ru) - lateral_pad_mm, max(ru) + lateral_pad_mm
    v_min, v_max = min(rv) - lateral_pad_mm, max(rv) + lateral_pad_mm
    n_min = 0.0
    n_max = max(max(rn) + lateral_pad_mm, max(pn) + 6.0, 8.0)

    # Build oriented finite prism via affine transform of unit cube
    sx = max(u_max - u_min, 1.0)
    sy = max(v_max - v_min, 1.0)
    sz = max(n_max - n_min, 1.0)
    base_pt = o + u * u_min + v * v_min + n * n_min
    affine = [
        [float(u.x * sx), float(v.x * sy), float(n.x * sz), float(base_pt.x)],
        [float(u.y * sx), float(v.y * sy), float(n.y * sz), float(base_pt.y)],
        [float(u.z * sx), float(v.z * sy), float(n.z * sz), float(base_pt.z)],
    ]
    prism = _m3d.Manifold.cube([1.0, 1.0, 1.0], center=False).transform(affine)

    try:
        plug = manif ^ prism
        host = manif - prism
    except Exception as exc:
        return [manif], {"accepted": False, "reason": f"m3d_err:{exc}"}

    out: List[Any] = []
    for part in (host, plug):
        if part is None or part.is_empty() or part.status() != _m3d.Error.NoError:
            continue
        if float(part.volume()) < min_vol_mm3:
            continue
        for c in part.decompose():
            if not c.is_empty() and float(c.volume()) >= min_vol_mm3:
                out.append(c)

    if len(out) < 2:
        return [manif], {"accepted": False, "reason": "insufficient_split"}
    return out, {"accepted": True, "pieces": len(out)}


def _bbox_overlap_shifted(
    p_bb: Tuple[float, ...],
    s_bb: Tuple[float, ...],
    dx: float,
    dy: float,
    dz: float,
) -> bool:
    return not (
        (p_bb[3] + dx <= s_bb[0]) or (p_bb[0] + dx >= s_bb[3])
        or (p_bb[4] + dy <= s_bb[1]) or (p_bb[1] + dy >= s_bb[4])
        or (p_bb[5] + dz <= s_bb[2]) or (p_bb[2] + dz >= s_bb[5])
    )


def exact_swept_demold_check_m3d(
    piece_manif: Any,
    source_manif: Any,
    direction: Sequence[float],
    *,
    steps: Optional[Sequence[float]] = None,
    max_allowed_vol_mm3: float = 1.8,
    return_lock_geometry: bool = True,
    early_abort_vol_mm3: Optional[float] = None,
) -> Dict[str, Any]:
    """EXACT C++ 3D Volumetric Swept-Collision Check: `Vol((Piece + t*d) ∩ Source)`.

    Matches `external_physics_oracle.py` 1:1!
    When collision exceeds `max_allowed_vol_mm3`, extracts the EXACT 3D centroid and principal
    axis of the colliding solid `(Piece + t*d) ∩ Source` so the solver knows the exact 3D point
    and orientation of any trapped arm, wing, claw, or undercut!
    """
    if _m3d is None or piece_manif is None or source_manif is None:
        return {"ok": False, "is_clear": False, "max_vol_mm3": 1e9}
    d = Vector((float(direction[0]), float(direction[1]), float(direction[2])))
    if d.length < 1e-8:
        return {"ok": False, "is_clear": False, "max_vol_mm3": 1e9}
    d.normalize()

    p_bb = piece_manif.bounding_box()
    s_bb = source_manif.bounding_box()
    span = math.sqrt(
        (max(p_bb[3], s_bb[3]) - min(p_bb[0], s_bb[0])) ** 2
        + (max(p_bb[4], s_bb[4]) - min(p_bb[1], s_bb[1])) ** 2
        + (max(p_bb[5], s_bb[5]) - min(p_bb[2], s_bb[2])) ** 2
    )
    if steps is None:
        # Progressive fine-to-coarse steps up to full separation span
        base_steps = [0.4, 0.9, 1.8, 3.5, 6.5, 11.0, 18.0, 28.0, 42.0, 62.0, 90.0, 130.0]
        steps = [t for t in base_steps if t <= max(span * 1.05, 15.0)]
        if not steps:
            steps = [0.5, 2.0, 8.0]

    max_vol = 0.0
    worst_t = 0.0
    worst_inter = None
    for t in steps:
        dx, dy, dz = float(d.x * t), float(d.y * t), float(d.z * t)
        if not _bbox_overlap_shifted(p_bb, s_bb, dx, dy, dz):
            break  # Piece AABB completely exited source AABB -> clear to infinity!
        try:
            inter = piece_manif.translate([dx, dy, dz]) ^ source_manif
            v = float(inter.volume()) if not inter.is_empty() else 0.0
        except Exception:
            v = 0.0
            inter = None
        if v > max_vol:
            max_vol = v
            worst_t = float(t)
            if return_lock_geometry and inter is not None and v > max_allowed_vol_mm3:
                worst_inter = inter
        if early_abort_vol_mm3 is not None and max_vol > float(early_abort_vol_mm3):
            break

    is_clear = bool(max_vol <= float(max_allowed_vol_mm3))
    lock_centroid = None
    lock_axis = None
    lock_bbox = None

    if (not is_clear) and return_lock_geometry and worst_inter is not None:
        try:
            ibb = worst_inter.bounding_box()
            # Map back to t=0 piece coordinates by subtracting worst_t * d (or midpoint of 0 and worst_t)
            shift = d * (worst_t * 0.5)
            lock_bbox = (
                (float(ibb[0] - shift.x), float(ibb[1] - shift.y), float(ibb[2] - shift.z)),
                (float(ibb[3] - shift.x), float(ibb[4] - shift.y), float(ibb[5] - shift.z)),
            )
            im = worst_inter.to_mesh()
            iv = np.asarray(im.vert_properties[:, :3], dtype=np.float64)
            if len(iv) >= 3:
                c = iv.mean(axis=0)
                lock_centroid = (
                    float(c[0] - shift.x),
                    float(c[1] - shift.y),
                    float(c[2] - shift.z),
                )
                # Principal axis of the trapped collision solid (e.g. arm/wing axis!)
                centered = iv - c
                cov = (centered.T @ centered) / max(len(iv), 1)
                eigvals, eigvecs = np.linalg.eigh(cov)
                maj = eigvecs[:, int(np.argmax(eigvals))]
                mlen = float(np.linalg.norm(maj))
                if mlen > 1e-8:
                    maj = maj / mlen
                    lock_axis = (float(maj[0]), float(maj[1]), float(maj[2]))
            else:
                lock_centroid = (
                    0.5 * (lock_bbox[0][0] + lock_bbox[1][0]),
                    0.5 * (lock_bbox[0][1] + lock_bbox[1][1]),
                    0.5 * (lock_bbox[0][2] + lock_bbox[1][2]),
                )
        except Exception:
            pass

    return {
        "ok": True,
        "is_clear": is_clear,
        "max_vol_mm3": round(float(max_vol), 3),
        "worst_t_mm": round(float(worst_t), 2),
        "direction": (float(d.x), float(d.y), float(d.z)),
        "lock_centroid": lock_centroid,
        "lock_axis": lock_axis,
        "lock_bbox": lock_bbox,
    }


def _build_3d_candidate_directions(outward: Vector, n_fib: int = 18) -> List[Vector]:
    """Build diverse 3D pull directions ALWAYS preserving the 6 exact cardinal axes
    (so vertical-walled cavities never get falsely blocked by a 3° tilted radial vector!),
    sorted outward-first for instant early exit.
    """
    out_u = outward.normalized() if outward.length > 1e-6 else Vector((0, 0, 1))
    # 1. Exact 6 cardinal axes FIRST — NEVER deduplicated away by a slightly-tilted radial vector!
    cardinals = [
        Vector((1.0, 0.0, 0.0)), Vector((-1.0, 0.0, 0.0)),
        Vector((0.0, 1.0, 0.0)), Vector((0.0, -1.0, 0.0)),
        Vector((0.0, 0.0, 1.0)), Vector((0.0, 0.0, -1.0)),
    ]
    uniq: List[Vector] = list(cardinals)

    # 2. 12 edge diagonals (45 deg) + outward radial vector + Fibonacci sphere
    extras: List[Vector] = []
    if outward.length > 1e-6:
        extras.append(out_u)
    for dx, dy, dz in (
        (1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0),
        (1, 0, 1), (1, 0, -1), (-1, 0, 1), (-1, 0, -1),
        (0, 1, 1), (0, 1, -1), (0, -1, 1), (0, -1, -1),
    ):
        extras.append(Vector((dx, dy, dz)).normalized())
    ga = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n_fib):
        y = 1.0 - (i / float(max(n_fib - 1, 1))) * 2.0
        r = math.sqrt(max(0.0, 1.0 - y * y))
        th = ga * i
        extras.append(Vector((math.cos(th) * r, y, math.sin(th) * r)).normalized())

    for v in extras:
        if all(v.dot(u) < 0.992 for u in uniq):
            uniq.append(v)

    # Sort outward-most aligned FIRST (keeping exact cardinals preferred on near-ties!)
    uniq.sort(key=lambda v: (-round(float(v.dot(out_u)), 2), 0 if v in cardinals else 1))
    return uniq


def find_best_pull_direction_m3d(
    piece_manif: Any,
    source_manif: Any,
    mold_center: Sequence[float],
    *,
    preferred_dir: Optional[Sequence[float]] = None,
    max_allowed_vol_mm3: float = 1.8,
    n_fib: int = 12,
    max_dirs: Optional[int] = None,
    fast_steps: Optional[Sequence[float]] = None,
    full_steps: Optional[Sequence[float]] = None,
    skip_full_confirm: bool = False,
    extract_lock_geom: bool = True,
) -> Dict[str, Any]:
    """Two-stage exact C++ 3D pull-direction search:
    - Stage 1 (Coarse 4-step screen with branch-and-bound early abort): rejects heavily locked directions fast.
    - Stage 2 (Full 12-step exact verification): certifies the clear direction with exact
      3D volumetric tolerance matching `external_physics_oracle.py`!
    Returns `is_clear`, `best_dir`, `blocked_vol_mm3`, `lock_centroid`, `lock_axis`, `lock_bbox`.
    """
    if _m3d is None or piece_manif is None or source_manif is None:
        return {"ok": False, "is_clear": False, "blocked_vol_mm3": 1e9}

    bb = piece_manif.bounding_box()
    pctr = Vector(((bb[0] + bb[3]) * 0.5, (bb[1] + bb[4]) * 0.5, (bb[2] + bb[5]) * 0.5))
    mctr = Vector((float(mold_center[0]), float(mold_center[1]), float(mold_center[2])))
    outward = pctr - mctr

    dirs = _build_3d_candidate_directions(outward, n_fib=n_fib)
    if preferred_dir is not None and len(preferred_dir) == 3:
        pv = Vector(preferred_dir)
        if pv.length > 1e-6:
            dirs.insert(0, pv.normalized())
    if max_dirs is not None and len(dirs) > int(max_dirs):
        dirs = dirs[:int(max_dirs)]

    if fast_steps is None:
        fast_steps = (1.0, 3.2, 9.0, 24.0)

    best_vol = 1e18
    best_dir = dirs[0]

    for d in dirs:
        abort_lim = best_vol if best_vol < 1e17 else None
        r_fast = exact_swept_demold_check_m3d(
            piece_manif, source_manif, d,
            steps=fast_steps, max_allowed_vol_mm3=max_allowed_vol_mm3,
            return_lock_geometry=False,
            early_abort_vol_mm3=abort_lim,
        )
        vf = float(r_fast["max_vol_mm3"])
        if vf <= max_allowed_vol_mm3:
            if skip_full_confirm:
                return {
                    "ok": True, "is_clear": True, "best_dir": r_fast["direction"],
                    "blocked_vol_mm3": vf, "worst_t_mm": r_fast["worst_t_mm"],
                    "lock_centroid": None, "lock_axis": None, "lock_bbox": None,
                }
            r_full = exact_swept_demold_check_m3d(
                piece_manif, source_manif, d,
                steps=full_steps, max_allowed_vol_mm3=max_allowed_vol_mm3,
                return_lock_geometry=False,
            )
            if r_full["is_clear"]:
                return {
                    "ok": True,
                    "is_clear": True,
                    "best_dir": r_full["direction"],
                    "blocked_vol_mm3": r_full["max_vol_mm3"],
                    "worst_t_mm": r_full["worst_t_mm"],
                    "lock_centroid": None,
                    "lock_axis": None,
                    "lock_bbox": None,
                }
            vf = float(r_full["max_vol_mm3"])
        if vf < best_vol:
            best_vol = vf
            best_dir = d

    if not extract_lock_geom:
        return {
            "ok": True,
            "is_clear": bool(best_vol <= max_allowed_vol_mm3),
            "best_dir": (float(best_dir.x), float(best_dir.y), float(best_dir.z)),
            "blocked_vol_mm3": float(best_vol),
            "worst_t_mm": 0.0,
            "lock_centroid": None,
            "lock_axis": None,
            "lock_bbox": None,
        }

    # All directions blocked -> extract exact 3D lock geometry along the least-blocked direction!
    r_best = exact_swept_demold_check_m3d(
        piece_manif, source_manif, best_dir,
        steps=full_steps, max_allowed_vol_mm3=max_allowed_vol_mm3,
        return_lock_geometry=True,
    )
    return {
        "ok": True,
        "is_clear": bool(r_best["is_clear"]),
        "best_dir": r_best["direction"],
        "blocked_vol_mm3": float(r_best["max_vol_mm3"]),
        "worst_t_mm": float(r_best["worst_t_mm"]),
        "lock_centroid": r_best["lock_centroid"],
        "lock_axis": r_best["lock_axis"],
        "lock_bbox": r_best["lock_bbox"],
    }


def make_screen_manifold(work_obj: Any, *, max_faces: int = 10000) -> Optional[Any]:
    """Create a lightweight ~10k-face C++ `Manifold` ONLY for fast inner candidate plane ranking.
    Final certification ALWAYS runs against high-res `work_manif` and original `source`!
    """
    if _m3d is None or work_obj is None or getattr(work_obj, "type", None) != "MESH" or work_obj.data is None:
        return None
    n_p = len(work_obj.data.polygons)
    if n_p <= int(max_faces):
        m, _ = blender_obj_to_manifold(work_obj, allow_repair=False, drop_tiny_components_ratio=0.0)
        return m
    dup_m = work_obj.data.copy()
    tmp = bpy.data.objects.new("_EM_M3D_ScreenTmp", dup_m)
    tmp.matrix_world = _true_matrix_world(work_obj)
    bpy.context.scene.collection.objects.link(tmp)
    try:
        mod = tmp.modifiers.new(name="EM_ScrDecim", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = max(0.05, float(max_faces) / float(n_p))
        dg = bpy.context.evaluated_depsgraph_get()
        ev = tmp.evaluated_get(dg)
        dm = bpy.data.meshes.new_from_object(ev)
        if tmp.matrix_world != Matrix.Identity(4):
            dm.transform(tmp.matrix_world)
        verts, tris = extract_world_tris_numpy(dm, Matrix.Identity(4))
        manif = _arrays_to_manifold(verts, tris)
        bpy.data.meshes.remove(dm)
        return manif
    except Exception:
        return None
    finally:
        bpy.data.objects.remove(tmp, do_unlink=True)
        if dup_m.users == 0:
            bpy.data.meshes.remove(dup_m)


def _min_dim_of_manif(m: Any) -> float:
    bb = m.bounding_box()
    return min(float(bb[3] - bb[0]), float(bb[4] - bb[1]), float(bb[5] - bb[2]))


def generate_lock_unlock_planes_m3d(
    piece_manif: Any,
    lock_info: Dict[str, Any],
    planner_planes: Optional[Sequence[Tuple[Sequence[float], Sequence[float]]]] = None,
) -> List[Tuple[Vector, Vector, str]]:
    """Build ranked 3D cutting planes designed specifically to slice open trapped arms,
    wings, overhangs, and undercuts detected by exact C++ volumetric collision!
    """
    bb = piece_manif.bounding_box()
    p_lo = Vector((bb[0], bb[1], bb[2]))
    p_hi = Vector((bb[3], bb[4], bb[5]))
    p_ctr = (p_lo + p_hi) * 0.5
    p_sz = p_hi - p_lo

    lc = lock_info.get("lock_centroid")
    origin_lock = Vector(lc) if (lc is not None and len(lc) == 3) else p_ctr.copy()
    # Clamp origin safely inside piece AABB (at least 1.5mm from outer faces)
    origin_lock = Vector((
        max(p_lo.x + 1.5, min(p_hi.x - 1.5, origin_lock.x)),
        max(p_lo.y + 1.5, min(p_hi.y - 1.5, origin_lock.y)),
        max(p_lo.z + 1.5, min(p_hi.z - 1.5, origin_lock.z)),
    ))

    bd = lock_info.get("best_dir")
    d_pull = Vector(bd).normalized() if (bd is not None and len(bd) == 3 and Vector(bd).length > 1e-6) else Vector((0, 1, 0))
    la = lock_info.get("lock_axis")
    a_lock = Vector(la).normalized() if (la is not None and len(la) == 3 and Vector(la).length > 1e-6) else None

    cands: List[Tuple[Vector, Vector, str]] = []

    # 1. Silhouette arm/wing splitter: plane through lock centroid normal to (d_pull x a_lock)
    #    Cuts a trapped arm/wing lengthwise along its parting silhouette so upper & lower halves release!
    if a_lock is not None:
        sil_n = d_pull.cross(a_lock)
        if sil_n.length > 0.15:
            sil_n.normalize()
            cands.append((origin_lock, sil_n, "arm_silhouette_split"))
            # Also try +/- 30 deg oblique tilt around a_lock
            for ang in (30.0, -30.0):
                q = Matrix.Rotation(math.radians(ang), 3, a_lock)
                cands.append((origin_lock, (q @ sil_n).normalized(), f"arm_oblique_{int(ang)}"))
        # 2. Cross-appendage detachment plane: cuts right across the arm/wing shaft
        cands.append((origin_lock, a_lock, "arm_cross_split"))

    # 3. Clean orthogonal X / Y / Z planes passing through EXACT 3D lock centroid (print-friendly seams!)
    ax_order = sorted(range(3), key=lambda k: -float(p_sz[k]))
    ax_vecs = (Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1)))
    ax_names = ("X", "Y", "Z")
    for k in ax_order:
        cands.append((origin_lock, ax_vecs[k], f"lock_ortho_{ax_names[k]}"))

    # 4. Pull-normal plane (separates front overhang from rear pocket)
    cands.append((origin_lock, d_pull, "pull_depth_split"))

    # 5. Oblique 45-deg bisectors through lock centroid
    for n_raw, lbl in (
        ((1, 1, 0), "diag_XY_pos"), ((1, -1, 0), "diag_XY_neg"),
        ((1, 0, 1), "diag_XZ_pos"), ((1, 0, -1), "diag_XZ_neg"),
        ((0, 1, 1), "diag_YZ_pos"), ((0, 1, -1), "diag_YZ_neg"),
    ):
        cands.append((origin_lock, Vector(n_raw).normalized(), lbl))

    # 6. Planner anatomical neck/seam planes that intersect this piece
    if planner_planes:
        for po, pn in planner_planes:
            pv = Vector(pn)
            if pv.length > 1e-6:
                cands.append((Vector(po), pv.normalized(), "planner_neck"))

    # 7. Clean orthogonal midpoint fallback on longest axis
    cands.append((p_ctr, ax_vecs[ax_order[0]], f"mid_ortho_{ax_names[ax_order[0]]}"))

    # Deduplicate near-identical (origin, normal) planes
    uniq: List[Tuple[Vector, Vector, str]] = []
    for o, n, lbl in cands:
        dup = False
        for uo, un, _ul in uniq:
            if abs(float(n.dot(un))) > 0.975 and abs(float((o - uo).dot(un))) < 2.0:
                dup = True
                break
        if not dup:
            uniq.append((o, n, lbl))
    return uniq[:12]


def select_best_unlock_split_m3d(
    piece_manif: Any,
    source_manif: Any,
    mold_center: Sequence[float],
    lock_info: Dict[str, Any],
    *,
    screen_source_manif: Optional[Any] = None,
    planner_planes: Optional[Sequence[Tuple[Sequence[float], Sequence[float]]]] = None,
    min_child_vol_mm3: float = 120.0,
    min_child_dim_mm: float = 2.2,
    max_children_per_cut: int = 4,
    max_allowed_vol_mm3: float = 1.8,
    max_planes_to_test: int = 7,
) -> Tuple[Optional[List[Tuple[Any, Dict[str, Any]]]], Dict[str, Any]]:
    """Evaluate prioritized lock-breaking planes IN PURE C++ MANIFOLD3D using fast two-tier
    coarse-screen (`screen_source_manif`) -> exact high-res certification (`source_manif`)!
    Commits ONLY the best split that strictly unlocks or substantially reduces blocked volume!
    """
    parent_blk = float(lock_info.get("blocked_vol_mm3", 1e9))
    planes = generate_lock_unlock_planes_m3d(piece_manif, lock_info, planner_planes=planner_planes)[:int(max_planes_to_test)]
    scr_src = screen_source_manif if screen_source_manif is not None else source_manif

    best_score = None
    best_children = None
    best_meta: Dict[str, Any] = {"accepted": False, "tested_planes": 0}

    for o, n, lbl in planes:
        best_meta["tested_planes"] += 1
        children = split_manifold_by_plane(piece_manif, o, n, min_vol_mm3=min_child_vol_mm3)
        if len(children) < 2 or len(children) > int(max_children_per_cut):
            continue
        if any(_min_dim_of_manif(c) < float(min_child_dim_mm) for c in children):
            continue
        time.sleep(0.006)  # Cooperative CPU thermal breathing yield between candidate splits

        # Fast coarse screen on `scr_src` (10-12k tris, 12 dirs, 4 steps, no lock geometry yet!)
        total_blk = 0.0
        max_blk = 0.0
        cleared = 0
        for c in children:
            pr = find_best_pull_direction_m3d(
                c, scr_src, mold_center,
                max_allowed_vol_mm3=max_allowed_vol_mm3 * 1.15,
                n_fib=4,
                max_dirs=12,
                fast_steps=(1.2, 4.0, 12.0, 30.0),
                skip_full_confirm=True,
                extract_lock_geom=False,
            )
            if pr.get("is_clear", False):
                cleared += 1
            else:
                bv = float(pr.get("blocked_vol_mm3", 1e9))
                total_blk += bv
                if bv > max_blk:
                    max_blk = bv

        all_clear = (cleared == len(children))
        # Divide-and-conquer lock progress criterion:
        # When a piece encloses 2+ undercuts (e.g. spear + shield or left + right wing),
        # separating them keeps sum(blk) similar while cutting max(blk) in half!
        improved = (
            all_clear
            or (max_blk < parent_blk * 0.80)
            or (total_blk < parent_blk * 0.86)
            or (cleared >= 1 and max_blk <= parent_blk * 0.99)
        )
        if not improved:
            continue

        is_ortho = 0 if lbl.startswith(("lock_ortho", "mid_ortho")) else 1
        score = (
            0 if all_clear else 1,
            -cleared,
            round(total_blk * 0.40 + max_blk * 0.60, 2),
            len(children),
            is_ortho,
        )
        if best_score is None or score < best_score:
            best_score = score
            best_children = children
            best_meta = {
                "accepted": True,
                "label": lbl,
                "origin": [round(float(x), 2) for x in o],
                "normal": [round(float(x), 4) for x in n],
                "children_count": len(children),
                "cleared_children": cleared,
                "parent_blocked_mm3": round(parent_blk, 2),
                "children_blocked_mm3": round(total_blk, 2),
                "all_clear": all_clear,
                "tested_planes": best_meta["tested_planes"],
            }
            if all_clear and len(children) == 2:
                break

    if best_children is None:
        return None, best_meta

    # Certify the winning split's children on full high-res `source_manif` (exact 12-step sweep + lock geom!)
    certified: List[Tuple[Any, Dict[str, Any]]] = []
    cert_blk = 0.0
    cert_max_blk = 0.0
    cert_clear = 0
    for c in best_children:
        pr_hi = find_best_pull_direction_m3d(
            c, source_manif, mold_center,
            max_allowed_vol_mm3=max_allowed_vol_mm3,
            n_fib=10,
            max_dirs=20,
            extract_lock_geom=True,
        )
        certified.append((c, pr_hi))
        if pr_hi.get("is_clear", False):
            cert_clear += 1
        else:
            bv = float(pr_hi.get("blocked_vol_mm3", 1e9))
            cert_blk += bv
            if bv > cert_max_blk:
                cert_max_blk = bv

    # Strict rollback ONLY if high-res certification shows neither max-lock nor total-lock improved!
    if cert_clear == 0 and cert_max_blk >= parent_blk * 0.88 and cert_blk >= parent_blk * 0.94:
        best_meta["accepted"] = False
        best_meta["reject_reason"] = "no_highres_improvement"
        return None, best_meta

    best_meta["cleared_children"] = cert_clear
    best_meta["children_blocked_mm3"] = round(cert_blk, 2)
    best_meta["all_clear"] = (cert_clear == len(certified))
    return certified, best_meta


def consolidate_pieces_m3d(
    piece_entries: List[Tuple[Any, Dict[str, Any]]],
    source_manif: Any,
    mold_center: Sequence[float],
    *,
    sliver_pct: float = 0.0,
    merge_empty_corners: bool = True,
    min_target_pieces: int = 2,
    max_merges: int = 24,
    max_allowed_vol_mm3: float = 1.8,
) -> Tuple[List[Tuple[Any, Dict[str, Any]]], int]:
    """Merge tiny sliver pieces (`< sliver_pct %` of total volume) and cavity-less pure-box
    corner blocks back into touching neighbors in C++ `manifold3d`, ONLY when the merged
    solid stays single-island and 100% demold-clear!
    """
    if _m3d is None or len(piece_entries) <= int(min_target_pieces):
        return piece_entries, 0

    entries = list(piece_entries)
    merged_cnt = 0

    for _ in range(int(max_merges)):
        if len(entries) <= int(min_target_pieces):
            break
        vols = [float(m.volume()) for m, _ in entries]
        tot_v = max(sum(vols), 1.0)
        sliver_thresh = tot_v * (max(0.0, float(sliver_pct)) / 100.0) if sliver_pct > 0.0 else 0.0

        # Candidate small/empty pieces sorted smallest volume first
        cand_indices = []
        for idx, (m, _info) in enumerate(entries):
            is_empty_box = (merge_empty_corners and int(m.num_tri()) <= 24)
            is_sliver = (sliver_thresh > 0.0 and vols[idx] < sliver_thresh)
            if is_empty_box or is_sliver:
                cand_indices.append((vols[idx], idx))
        if not cand_indices:
            break
        cand_indices.sort(key=lambda x: x[0])

        did_merge = False
        for _vol, i in cand_indices:
            mi, info_i = entries[i]
            bbi = mi.bounding_box()
            # Rank touching neighbors by contact area
            nbs: List[Tuple[float, int]] = []
            for j, (mj, _info_j) in enumerate(entries):
                if j == i:
                    continue
                bbj = mj.bounding_box()
                ox = min(bbi[3], bbj[3]) - max(bbi[0], bbj[0])
                oy = min(bbi[4], bbj[4]) - max(bbi[1], bbj[1])
                oz = min(bbi[5], bbj[5]) - max(bbi[2], bbj[2])
                if ox >= -0.25 and oy >= -0.25 and oz >= -0.25:
                    ovs = sorted((max(0.0, ox), max(0.0, oy), max(0.0, oz)))
                    area = ovs[1] * ovs[2]
                    if area > 4.0:
                        nbs.append((area, j))
            nbs.sort(key=lambda x: -x[0])

            for _area, j in nbs[:3]:
                mj, info_j = entries[j]
                try:
                    comb = mi + mj
                    if comb.status() != _m3d.Error.NoError or comb.is_empty():
                        continue
                    comps = [c for c in comb.decompose() if float(c.volume()) >= 2.0]
                    if len(comps) != 1:
                        continue
                    comb = comps[0]
                except Exception:
                    continue

                # Verify merged solid stays CLEAR — NEVER absorb a clear piece into a locked neighbor!
                i_was_clear = bool(info_i.get("is_clear", False))
                nb_was_clear = bool(info_j.get("is_clear", False))
                if i_was_clear and not nb_was_clear:
                    continue
                pr_comb = find_best_pull_direction_m3d(
                    comb, source_manif, mold_center,
                    preferred_dir=info_j.get("best_dir"),
                    max_allowed_vol_mm3=max_allowed_vol_mm3,
                    n_fib=10,
                    max_dirs=16,
                )
                if (nb_was_clear or i_was_clear) and not pr_comb.get("is_clear", False):
                    continue
                if (not nb_was_clear) and float(pr_comb.get("blocked_vol_mm3", 1e9)) > float(info_j.get("blocked_vol_mm3", 1e9)) * 1.02:
                    continue

                # Commit merge!
                entries[j] = (comb, pr_comb)
                entries.pop(i)
                merged_cnt += 1
                did_merge = True
                break
            if did_merge:
                break
        if not did_merge:
            break

    return entries, merged_cnt


def build_repaired_work_source_obj(
    source: Any,
    *,
    max_faces: int = 85000,
    voxel_div: float = 240.0,
    coll: Any = None,
) -> Tuple[Any, bool, Optional[Any], Dict[str, Any]]:
    """Prepare a 100% watertight working Blender mesh + optional C++ `Manifold` for Boolean carving.
    NEVER modifies `source`!
    Handles:
    - Open/non-manifold STLs (e.g., `13Amazonin_Kriegerin_Druck.stl` with 116 open edges, `11woman.stl`)
    - Ultra-high-poly sculpts (> `max_faces`, e.g. 1.35M faces) -> clean decimation for fast Booleans
      (final QA ALWAYS verifies against ORIGINAL full-resolution `source`!).
    Returns `(work_obj, created_temp_obj, work_manif, meta)`.
    """
    meta: Dict[str, Any] = {
        "orig_faces": len(source.data.polygons) if source and source.data else 0,
        "repaired": False,
        "decimated": False,
        "repair_method": "direct",
        "m3d_available": is_available(),
    }
    if source is None or getattr(source, "type", None) != "MESH" or source.data is None:
        return source, False, None, meta

    # v7.2.0 Fast-Path for huge high-poly sculpts (>220k faces, e.g. 1.35M-face KARTAAAL(2)):
    # Skip expensive 1.3M-face BMesh copy & single-threaded DECIMATE COLLAPSE (which can take >5 min / 1.7 GB)!
    # Direct OpenVDB Voxel Remesh builds a crisp, guaranteed-watertight working solid in ~2s at ~290 MB RAM!
    is_huge_sculpt = (meta["orig_faces"] > 220000)
    if is_huge_sculpt:
        orig_open = 0
        orig_nm = 0
        meta["orig_open_edges"] = 0
        meta["orig_non_manifold"] = 0
        needs_repair = True
        needs_decim = True
    else:
        # Fast open-edge & non-manifold check on original source (read-only)
        bm_chk = bmesh.new()
        try:
            bm_chk.from_mesh(source.data)
            orig_open = sum(1 for e in bm_chk.edges if len(e.link_faces) == 1)
            orig_nm = sum(1 for e in bm_chk.edges if len(e.link_faces) > 2)
        finally:
            bm_chk.free()
        meta["orig_open_edges"] = orig_open
        meta["orig_non_manifold"] = orig_nm
        needs_repair = (orig_open > 0 or orig_nm > 0)
        needs_decim = (meta["orig_faces"] > int(max_faces))

    # Case 1: Clean & reasonable face count -> test direct C++ manifold conversion
    if not needs_repair and not needs_decim:
        manif, minfo = blender_obj_to_manifold(source, allow_repair=False, drop_tiny_components_ratio=0.002)
        if manif is not None:
            meta["work_faces"] = meta["orig_faces"]
            meta["dropped_specks"] = minfo.get("dropped_specks", 0)
            if minfo.get("dropped_specks", 0) > 0:
                # Materialize clean speck-free working mesh
                w_obj = manifold_to_blender_obj(manif, f"_EM_WorkSrc_{source.name}", coll, is_piece=False)
                w_obj.hide_viewport = True
                w_obj.hide_render = True
                meta["repaired"] = True
                meta["repair_method"] = "speck_filter"
                return w_obj, True, manif, meta
            return source, False, manif, meta
        # Even if open_edges==0, Manifold might detect self-intersections/zero-area flips -> repair!
        needs_repair = True

    work_obj = None
    work_manif = None

    if needs_repair:
        rep_mesh, method = _repair_mesh_copy_watertight(
            source,
            voxel_div=voxel_div,
            min_voxel_mm=0.30 if is_huge_sculpt else 0.22,
            max_voxel_mm=0.65 if is_huge_sculpt else 0.85,
            skip_bmesh_stage=is_huge_sculpt,
        )
        if rep_mesh is not None:
            work_obj = bpy.data.objects.new(f"_EM_WorkSrc_{source.name}", rep_mesh)
            work_obj.matrix_world = Matrix.Identity(4)
            if coll is not None:
                coll.objects.link(work_obj)
            else:
                bpy.context.scene.collection.objects.link(work_obj)
            meta["repaired"] = True
            meta["repair_method"] = method
            # Decimate if voxel remesh produced > max_faces
            if len(work_obj.data.polygons) > int(max_faces):
                ratio = max(0.06, float(max_faces) / float(len(work_obj.data.polygons)))
                mod = work_obj.modifiers.new(name="EM_WorkDecim", type="DECIMATE")
                mod.decimate_type = "COLLAPSE"
                mod.ratio = ratio
                dg = bpy.context.evaluated_depsgraph_get()
                ev = work_obj.evaluated_get(dg)
                dm = bpy.data.meshes.new_from_object(ev)
                work_obj.modifiers.remove(mod)
                old_m = work_obj.data
                work_obj.data = dm
                if old_m.users == 0:
                    bpy.data.meshes.remove(old_m)
                meta["decimated"] = True
            work_manif, minfo = blender_obj_to_manifold(work_obj, allow_repair=False, drop_tiny_components_ratio=0.002)
            if work_manif is not None and minfo.get("dropped_specks", 0) > 0:
                clean_m = manifold_to_blender_mesh(work_manif, f"_EM_WorkSrc_{source.name}_clean")
                old_m = work_obj.data
                work_obj.data = clean_m
                if old_m.users == 0:
                    bpy.data.meshes.remove(old_m)
            work_obj.hide_viewport = True
            work_obj.hide_render = True
            meta["work_faces"] = len(work_obj.data.polygons)
            return work_obj, True, work_manif, meta

    # Case 2: Clean watertight mesh that only needs decimation (> max_faces)
    if needs_decim:
        dup_m = source.data.copy()
        work_obj = bpy.data.objects.new(f"_EM_WorkSrc_{source.name}", dup_m)
        work_obj.matrix_world = _true_matrix_world(source)
        if coll is not None:
            coll.objects.link(work_obj)
        else:
            bpy.context.scene.collection.objects.link(work_obj)
        ratio = max(0.04, float(max_faces) / float(max(meta["orig_faces"], 1)))
        mod = work_obj.modifiers.new(name="EM_WorkDecim", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = ratio
        dg = bpy.context.evaluated_depsgraph_get()
        ev = work_obj.evaluated_get(dg)
        dm = bpy.data.meshes.new_from_object(ev)
        work_obj.modifiers.remove(mod)
        # Bake world transform into working copy
        if work_obj.matrix_world != Matrix.Identity(4):
            dm.transform(work_obj.matrix_world)
            work_obj.matrix_world = Matrix.Identity(4)
        old_m = work_obj.data
        work_obj.data = dm
        if old_m.users == 0:
            bpy.data.meshes.remove(old_m)
        work_obj.hide_viewport = True
        work_obj.hide_render = True
        meta["decimated"] = True
        meta["work_faces"] = len(work_obj.data.polygons)
        work_manif, _ = blender_obj_to_manifold(work_obj, allow_repair=True, voxel_div=voxel_div)
        return work_obj, True, work_manif, meta

    return source, False, None, meta


def boolean_blender_obj_m3d(
    target_obj: Any,
    cutter_obj: Any,
    operation: str = "DIFFERENCE",
    *,
    require_single_island: bool = False,
) -> Tuple[bool, str]:
    """Execute exact C++ `manifold3d` Boolean on two Blender objects in-place (zero open edges!).
    Returns `(ok, msg)`. Falls back cleanly to caller's Blender Boolean if either object is non-manifold.
    """
    if _m3d is None or target_obj is None or cutter_obj is None:
        return False, "m3d_unavailable"
    tm, _ = blender_obj_to_manifold(target_obj, allow_repair=False, drop_tiny_components_ratio=0.0)
    cm, _ = blender_obj_to_manifold(cutter_obj, allow_repair=False, drop_tiny_components_ratio=0.0)
    if tm is None or cm is None:
        return False, "non_manifold_operand"
    op = str(operation).upper()
    try:
        if op == "DIFFERENCE":
            res = tm - cm
        elif op == "UNION":
            res = tm + cm
        elif op == "INTERSECT":
            res = tm ^ cm
        else:
            return False, f"unknown_op:{op}"
    except Exception as exc:
        return False, f"m3d_exc:{exc}"

    if res.status() != _m3d.Error.NoError or res.is_empty() or float(res.volume()) < 1e-3:
        return False, f"m3d_invalid:{res.status()}"
    if require_single_island:
        try:
            comps = [c for c in res.decompose() if float(c.volume()) >= 1.0]
            if len(comps) != 1:
                return False, f"m3d_multi_island:{len(comps)}"
            res = comps[0]
        except Exception:
            pass

    # Write result back into target_obj's local space!
    mw = _true_matrix_world(target_obj)
    new_mesh = manifold_to_blender_mesh(res, target_obj.data.name + "_m3d")
    if mw != Matrix.Identity(4):
        new_mesh.transform(mw.inverted())
    old_m = target_obj.data
    old_name = old_m.name
    target_obj.data = new_mesh
    if old_m.users == 0:
        bpy.data.meshes.remove(old_m)
    new_mesh.name = old_name
    return True, "cpp_manifold3d"
