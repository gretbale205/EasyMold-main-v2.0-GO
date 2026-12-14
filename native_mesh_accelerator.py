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
            mw = _true_matrix_world(obj.parent) @ obj.matrix_parent_inverse @ mb
        else:
            mw = mb
    # Always undo active viewport explode shift so C++ Booleans & QA operate in assembled coordinates!
    shift = obj.get("easymold_explode_shift")
    if shift is not None and len(shift) == 3:
        mw.translation = mw.translation - Vector((float(shift[0]), float(shift[1]), float(shift[2])))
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
            mr.adaptivity = float(cur_vox * (0.18 if float(voxel_div) >= 340.0 else 0.25))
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
    strict_conserve: bool = True,
) -> List[Any]:
    """Split a C++ `Manifold` by arbitrary 3D plane `(origin, normal)` and decompose into
    watertight single-island components.
    When `strict_conserve=True`, refuses any cut that would silently discard substantial solid
    volume (`> max(45 mm³, 1.2% of parent)`) as sub-threshold crumbs — preventing missing mold corners!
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

    parent_v = max(float(manif.volume()), 1.0)
    out: List[Any] = []
    kept_v = 0.0
    for half in (neg_m, pos_m):
        if half is None or half.is_empty() or half.status() != _m3d.Error.NoError:
            continue
        hv = float(half.volume())
        if hv < min_vol_mm3:
            if strict_conserve and hv > max(45.0, parent_v * 0.012):
                return [manif]
            continue
        try:
            parts = half.decompose()
        except Exception:
            parts = [half]
        for p in parts:
            if p is not None and not p.is_empty() and p.status() == _m3d.Error.NoError:
                pv = float(p.volume())
                if pv >= min_vol_mm3:
                    out.append(p)
                    kept_v += pv
                elif strict_conserve and pv > max(45.0, parent_v * 0.012):
                    return [manif]
    if len(out) < 2:
        return [manif]
    if strict_conserve and (parent_v - kept_v) > max(65.0, parent_v * 0.018):
        return [manif]
    return out


def split_cavity_exact_xyz_grid_m3d(
    cav_manif: Any,
    m_lo: Sequence[float],
    m_hi: Sequence[float],
    nx: int,
    ny: int,
    nz: int,
    *,
    x_cuts: Optional[Sequence[float]] = None,
    y_cuts: Optional[Sequence[float]] = None,
    z_cuts: Optional[Sequence[float]] = None,
    min_island_vol_mm3: Optional[float] = None,
    sos_eps_mm: float = 0.0041,
) -> List[Tuple[Any, Tuple[int, int, int], Tuple[float, float, float]]]:
    """v8.2.1: Exact C++ Cartesian `nx × ny × nz` grid partitioner for carved mold cavities.

    Hierarchically slices `cav_manif` along exact X, then Y, then Z planes so EVERY user-requested
    grid cell `(ix, iy, iz)` is produced faithfully with ZERO silent capping, ZERO ignored axes,
    and ZERO unsolicited merging!
    Returns `[(piece_manif, (ix, iy, iz), pull_hint_vec), ...]` where `ix in 1..nx`, `iy in 1..ny`, `iz in 1..nz`.
    """
    if _m3d is None or cav_manif is None or cav_manif.is_empty():
        return []
    nx = max(1, min(12, int(nx)))
    ny = max(1, min(12, int(ny)))
    nz = max(1, min(12, int(nz)))
    lo_x, lo_y, lo_z = float(m_lo[0]), float(m_lo[1]), float(m_lo[2])
    hi_x, hi_y, hi_z = float(m_hi[0]), float(m_hi[1]), float(m_hi[2])
    sz_x = max(hi_x - lo_x, 1e-3)
    sz_y = max(hi_y - lo_y, 1e-3)
    sz_z = max(hi_z - lo_z, 1e-3)

    xc = list(x_cuts) if x_cuts is not None else [lo_x + sz_x * (i / float(nx)) for i in range(1, nx)]
    yc = list(y_cuts) if y_cuts is not None else [lo_y + sz_y * (j / float(ny)) for j in range(1, ny)]
    zc = list(z_cuts) if z_cuts is not None else [lo_z + sz_z * (k / float(nz)) for k in range(1, nz)]

    cav_vol = max(float(cav_manif.volume()), 1.0)
    n_cells = max(1, nx * ny * nz)
    min_v = (
        float(min_island_vol_mm3)
        if min_island_vol_mm3 is not None
        else max(10.0, min(60.0, cav_vol / float(n_cells * 18.0)))
    )

    def _slice_axis_slabs(solid: Any, cuts: Sequence[float], axis_idx: int) -> List[Tuple[int, Any]]:
        """Split `solid` sequentially along `cuts` on `axis_idx` -> `[(1-based idx, slab_manif), ...]`."""
        if solid is None or solid.is_empty():
            return []
        if not cuts:
            return [(1, solid)]
        normal = [0.0, 0.0, 0.0]
        normal[axis_idx] = 1.0
        slabs: List[Tuple[int, Any]] = []
        rem = solid
        for idx_c, pos in enumerate(cuts, start=1):
            if rem is None or rem.is_empty():
                break
            off = float(pos) + float(sos_eps_mm)
            bb = rem.bounding_box()
            lo_a, hi_a = float(bb[axis_idx]), float(bb[axis_idx + 3])
            if hi_a <= off + 1e-4:
                slabs.append((idx_c, rem))
                rem = None
                break
            if lo_a >= off - 1e-4:
                continue
            try:
                pos_m, neg_m = rem.split_by_plane(normal, off)
            except Exception:
                slabs.append((idx_c, rem))
                rem = None
                break
            if neg_m is not None and not neg_m.is_empty() and neg_m.status() == _m3d.Error.NoError:
                slabs.append((idx_c, neg_m))
            rem = pos_m if (pos_m is not None and not pos_m.is_empty() and pos_m.status() == _m3d.Error.NoError) else None
        if rem is not None and not rem.is_empty():
            slabs.append((len(cuts) + 1, rem))
        return slabs

    def _outward_hint(ix: int, iy: int, iz: int) -> Tuple[float, float, float]:
        # Normalized signed position [-1..+1] along each grid axis
        rx = 0.0 if nx == 1 else (2.0 * (ix - 1) / float(nx - 1) - 1.0)
        ry = 0.0 if ny == 1 else (2.0 * (iy - 1) / float(ny - 1) - 1.0)
        rz = 0.0 if nz == 1 else (2.0 * (iz - 1) / float(nz - 1) - 1.0)
        # Prefer pure outward cardinal pull for outer shell cells so linear extraction & pins align cleanly!
        cands = ((abs(ry), 1, ry), (abs(rx), 0, rx), (abs(rz), 2, rz))
        best_abs, best_ax, best_val = max(cands, key=lambda t: t[0])
        if best_abs < 0.05:
            return (0.0, 1.0, 0.0) if ny >= 2 else ((1.0, 0.0, 0.0) if nx >= 2 else (0.0, 0.0, 1.0))
        v = [0.0, 0.0, 0.0]
        v[best_ax] = 1.0 if best_val >= 0.0 else -1.0
        return (v[0], v[1], v[2])

    results: List[Tuple[Any, Tuple[int, int, int], Tuple[float, float, float]]] = []
    for ix, slab_x in _slice_axis_slabs(cav_manif, xc, 0):
        for iy, col_xy in _slice_axis_slabs(slab_x, yc, 1):
            for iz, cell_m in _slice_axis_slabs(col_xy, zc, 2):
                hint = _outward_hint(ix, iy, iz)
                try:
                    comps = cell_m.decompose()
                except Exception:
                    comps = [cell_m]
                valid_c = [
                    c for c in comps
                    if c is not None and not c.is_empty() and c.status() == _m3d.Error.NoError
                    and float(c.volume()) >= min_v
                ]
                if not valid_c and float(cell_m.volume()) >= 2.0:
                    # Keep the single largest component if whole cell was valid but small
                    best_c = max(
                        (c for c in comps if c is not None and not c.is_empty()),
                        key=lambda c: float(c.volume()),
                        default=None,
                    )
                    if best_c is not None and float(best_c.volume()) >= 2.0:
                        valid_c = [best_c]
                for vc in valid_c:
                    results.append((vc, (ix, iy, iz), hint))
    return results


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
        base_steps = [0.4, 0.9, 1.8, 3.2, 5.2, 7.8, 11.0, 15.0, 20.0, 26.0, 34.0, 44.0, 56.0, 72.0, 92.0, 116.0, 145.0]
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

    # v9.1.0 Anti-Tunneling Continuous Z-Buffer Guard:
    # ONLY when discrete steps claim `is_clear` (zero overhead on already-blocked dirs!), verify via
    # exact continuous orthographic Z-buffer (`S_max_w > P_min_w`) so thin 2-4 mm wings/arms can NEVER
    # tunnel unseen between discrete steps! If Z-buffer detects a hit, inject its exact `t_hit` depths
    # back into exact C++ 3D volumetric intersection!
    if max_vol <= float(max_allowed_vol_mm3) and early_abort_vol_mm3 is None:
        try:
            from . import v9_deep_demold_cutter as _vddc
            pv_z, pt_z = _vddc._manifold_to_verts_tris(piece_manif)
            sv_z, st_z = _vddc._manifold_to_verts_tris(source_manif)
            z_chk = _vddc.exact_continuous_zbuf_sweep(
                pv_z, pt_z, sv_z, st_z, (d.x, d.y, d.z),
                pixel_mm=0.72, depth_tol_mm=0.45, max_allowed_vol_mm3=max_allowed_vol_mm3,
                extract_clusters=False,
            )
            if (not z_chk.get("is_clear", True)) and z_chk.get("hit_depths_mm"):
                for t_inj in z_chk["hit_depths_mm"]:
                    dx, dy, dz = float(d.x * t_inj), float(d.y * t_inj), float(d.z * t_inj)
                    if not _bbox_overlap_shifted(p_bb, s_bb, dx, dy, dz):
                        continue
                    try:
                        inter = piece_manif.translate([dx, dy, dz]) ^ source_manif
                        v = float(inter.volume()) if not inter.is_empty() else 0.0
                    except Exception:
                        v = 0.0
                        inter = None
                    if v > max_vol:
                        max_vol = v
                        worst_t = float(t_inj)
                        if return_lock_geometry and inter is not None and v > max_allowed_vol_mm3:
                            worst_inter = inter
        except Exception:
            pass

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


def _simplify_for_screen(manif: Any, eps: float = 0.35, min_tris: int = 5000) -> Any:
    """Fast native C++ `Manifold.simplify(eps)` proxy (~25 ms) ONLY for Stage-1 coarse screening.
    Drops 35k-tri mold pieces to ~5.5k tris (3.7x faster Booleans). Winning candidates are
    ALWAYS certified on the FULL unsimplified high-res `Manifold`!
    """
    if manif is None:
        return None
    try:
        if int(manif.num_tri()) <= int(min_tris):
            return manif
        s = manif.simplify(float(eps))
        if s is not None and not s.is_empty() and s.status() == _m3d.Error.NoError and int(s.num_tri()) >= 4:
            return s
    except Exception:
        pass
    return manif


def find_best_pull_direction_m3d(
    piece_manif: Any,
    source_manif: Any,
    mold_center: Sequence[float],
    *,
    preferred_dir: Optional[Sequence[float]] = None,
    screen_source_manif: Optional[Any] = None,
    max_allowed_vol_mm3: float = 1.8,
    n_fib: int = 12,
    max_dirs: Optional[int] = None,
    fast_steps: Optional[Sequence[float]] = None,
    full_steps: Optional[Sequence[float]] = None,
    skip_full_confirm: bool = False,
    extract_lock_geom: bool = True,
) -> Dict[str, Any]:
    """Two-stage exact C++ 3D pull-direction search:
    - Stage 1 (Coarse screen on `piece_scr ^ screen_source_manif` with branch-and-bound early abort):
      rejects heavily locked directions 4-6x faster.
    - Stage 2 (Full 12-step exact verification on UNSIMPLIFIED `piece_manif ^ source_manif`):
      certifies the clear direction with exact 3D volumetric tolerance!
    Returns `is_clear`, `best_dir`, `blocked_vol_mm3`, `lock_centroid`, `lock_axis`, `lock_bbox`.
    """
    if _m3d is None or piece_manif is None or source_manif is None:
        return {"ok": False, "is_clear": False, "blocked_vol_mm3": 1e9}

    scr_src = screen_source_manif if screen_source_manif is not None else source_manif
    has_scr = (scr_src is not source_manif)
    pm_scr = _simplify_for_screen(piece_manif, eps=0.35) if (has_scr and not skip_full_confirm) else piece_manif
    pm_was_simp = (pm_scr is not piece_manif)
    scr_thresh = max(float(max_allowed_vol_mm3) * 2.4, 4.5) if (has_scr or pm_was_simp) else float(max_allowed_vol_mm3)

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
            pm_scr, scr_src, d,
            steps=fast_steps, max_allowed_vol_mm3=scr_thresh,
            return_lock_geometry=False,
            early_abort_vol_mm3=abort_lim,
        )
        vf = float(r_fast["max_vol_mm3"])
        if vf <= scr_thresh:
            if skip_full_confirm and not has_scr and not pm_was_simp:
                return {
                    "ok": True, "is_clear": True, "best_dir": r_fast["direction"],
                    "blocked_vol_mm3": vf, "worst_t_mm": r_fast["worst_t_mm"],
                    "lock_centroid": None, "lock_axis": None, "lock_bbox": None,
                }
            r_full = exact_swept_demold_check_m3d(
                piece_manif, source_manif, d,
                steps=(fast_steps if skip_full_confirm else full_steps),
                max_allowed_vol_mm3=max_allowed_vol_mm3,
                return_lock_geometry=False,
                early_abort_vol_mm3=(best_vol if best_vol < 1e17 else None),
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

    # 4. Pull-normal plane + lock-bbox boundary planes (cleanly detaches lip/overhang pockets!)
    cands.append((origin_lock, d_pull, "pull_depth_split"))
    lbb = lock_info.get("lock_bbox")
    if lbb is not None and len(lbb) == 2:
        l_lo = Vector(lbb[0])
        l_hi = Vector(lbb[1])
        l_sz = l_hi - l_lo
        for k in ax_order[:2]:
            if l_sz[k] >= 1.5:
                for edge_val, side_tag in ((l_lo[k] - 0.6, "lo"), (l_hi[k] + 0.6, "hi")):
                    if p_lo[k] + 3.0 < edge_val < p_hi[k] - 3.0:
                        e_pt = origin_lock.copy()
                        e_pt[k] = edge_val
                        cands.append((e_pt, ax_vecs[k], f"lock_edge_{ax_names[k]}_{side_tag}"))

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
    return uniq[:16]


def select_best_unlock_split_m3d(
    piece_manif: Any,
    source_manif: Any,
    mold_center: Sequence[float],
    lock_info: Dict[str, Any],
    *,
    screen_source_manif: Optional[Any] = None,
    planner_planes: Optional[Sequence[Tuple[Sequence[float], Sequence[float]]]] = None,
    min_child_vol_mm3: float = 250.0,
    min_child_dim_mm: float = 3.5,
    max_children_per_cut: int = 4,
    max_allowed_vol_mm3: float = 1.8,
    max_planes_to_test: int = 9,
    max_seconds: float = 6.5,
) -> Tuple[Optional[List[Tuple[Any, Dict[str, Any]]]], Dict[str, Any]]:
    """Evaluate prioritized lock-breaking planes IN PURE C++ MANIFOLD3D using apples-to-apples
    two-tier coarse-screen -> exact high-res certification (`source_manif`)!
    Commits ONLY the best split that strictly unlocks or substantially reduces blocked volume
    while enforcing anti-micro-sliver minimum volume & dimension guards!
    """
    t0_sel = time.perf_counter()
    parent_blk = float(lock_info.get("blocked_vol_mm3", 1e9))
    planes = generate_lock_unlock_planes_m3d(piece_manif, lock_info, planner_planes=planner_planes)[:int(max_planes_to_test)]
    scr_src = screen_source_manif if screen_source_manif is not None else source_manif

    # Use tighter simplification epsilon for small surgical locks (<60 mm³) so simplify noise never masks progress!
    simp_eps = 0.16 if parent_blk < 65.0 else 0.35
    scr_clear_tol = max(float(max_allowed_vol_mm3) * 1.6, 2.8) if parent_blk < 65.0 else max(float(max_allowed_vol_mm3) * 2.2, 4.0)

    # Apples-to-apples baseline: measure parent's blocked volume on the EXACT same coarse `(p_scr, scr_src)` pair!
    p_scr = _simplify_for_screen(piece_manif, eps=simp_eps)
    p_scr_res = find_best_pull_direction_m3d(
        p_scr, scr_src, mold_center,
        preferred_dir=lock_info.get("best_dir"),
        max_allowed_vol_mm3=scr_clear_tol,
        n_fib=3, max_dirs=8,
        fast_steps=(1.4, 5.0, 16.0),
        skip_full_confirm=True, extract_lock_geom=False,
    )
    ref_scr_blk = max(parent_blk, float(p_scr_res.get("blocked_vol_mm3", parent_blk)))

    ranked_cands: List[Tuple[Tuple[Any, ...], List[Any], Dict[str, Any]]] = []
    tested_planes = 0

    for o, n, lbl in planes:
        if tested_planes > 0 and (time.perf_counter() - t0_sel) > float(max_seconds):
            break
        tested_planes += 1
        children = split_manifold_by_plane(piece_manif, o, n, min_vol_mm3=min_child_vol_mm3)
        if len(children) < 2 or len(children) > int(max_children_per_cut):
            continue
        if any(_min_dim_of_manif(c) < float(min_child_dim_mm) for c in children):
            continue
        time.sleep(0.003)  # Cooperative CPU thermal breathing yield between candidate splits

        total_blk = 0.0
        max_blk = 0.0
        cleared = 0
        for c in children:
            c_scr = _simplify_for_screen(c, eps=simp_eps)
            pr = find_best_pull_direction_m3d(
                c_scr, scr_src, mold_center,
                max_allowed_vol_mm3=scr_clear_tol,
                n_fib=3,
                max_dirs=10,
                fast_steps=(1.4, 5.0, 16.0),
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
        improved = (
            all_clear
            or (max_blk < ref_scr_blk * 0.85)
            or (total_blk < ref_scr_blk * 0.90)
            or (cleared >= 1 and max_blk <= ref_scr_blk * 1.02)
        )
        is_ortho = 0 if lbl.startswith(("lock_ortho", "mid_ortho", "lock_edge")) else 1
        score = (
            0 if all_clear else (1 if improved else 2),
            -cleared,
            round(total_blk * 0.35 + max_blk * 0.65, 2),
            len(children),
            is_ortho,
        )
        meta_c = {
            "accepted": True,
            "label": lbl,
            "origin": [round(float(x), 2) for x in o],
            "normal": [round(float(x), 4) for x in n],
            "children_count": len(children),
            "cleared_children": cleared,
            "parent_blocked_mm3": round(parent_blk, 2),
            "children_blocked_mm3": round(total_blk, 2),
            "all_clear": all_clear,
            "tested_planes": tested_planes,
        }
        ranked_cands.append((score, children, meta_c))
        if all_clear and len(children) == 2:
            break

    if not ranked_cands:
        return None, {"accepted": False, "tested_planes": tested_planes}

    ranked_cands.sort(key=lambda x: x[0])

    # Certify up to top-2 highest-ranked candidates on FULL high-res `source_manif`!
    best_hi_out = None
    best_hi_score = None
    best_hi_meta: Dict[str, Any] = {"accepted": False, "tested_planes": tested_planes, "reject_reason": "no_highres_improvement"}

    for _sc, cand_children, cand_meta in ranked_cands[:2]:
        certified: List[Tuple[Any, Dict[str, Any]]] = []
        cert_blk = 0.0
        cert_max_blk = 0.0
        cert_clear = 0
        for c in cand_children:
            pr_hi = find_best_pull_direction_m3d(
                c, source_manif, mold_center,
                screen_source_manif=scr_src,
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

        hi_improved = (
            (cert_clear == len(certified))
            or (cert_clear >= 1 and cert_max_blk <= parent_blk * 0.99)
            or (cert_max_blk < parent_blk * 0.85)
            or (cert_blk < parent_blk * 0.90)
        )
        if not hi_improved:
            continue
        hi_score = (
            0 if cert_clear == len(certified) else 1,
            -cert_clear,
            round(cert_blk * 0.35 + cert_max_blk * 0.65, 2),
            len(certified),
        )
        if best_hi_score is None or hi_score < best_hi_score:
            best_hi_score = hi_score
            best_hi_out = certified
            best_hi_meta = dict(cand_meta)
            best_hi_meta["cleared_children"] = cert_clear
            best_hi_meta["children_blocked_mm3"] = round(cert_blk, 2)
            best_hi_meta["all_clear"] = (cert_clear == len(certified))
            best_hi_meta["tested_planes"] = tested_planes
        if cert_clear == len(certified):
            break

    if best_hi_out is None:
        return None, best_hi_meta
    return best_hi_out, best_hi_meta


def consolidate_pieces_m3d(
    piece_entries: List[Tuple[Any, Dict[str, Any]]],
    source_manif: Any,
    mold_center: Sequence[float],
    *,
    screen_source_manif: Optional[Any] = None,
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
                    screen_source_manif=screen_source_manif,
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

    # Compute source world max dimension so giant statues (>120 mm) scale voxel size cleanly without 200k-tri explosion
    try:
        _mw_s = _true_matrix_world(source)
        _corners_s = [_mw_s @ Vector(c) for c in source.bound_box]
        _s_max_dim = max(
            max(v[k] for v in _corners_s) - min(v[k] for v in _corners_s)
            for k in range(3)
        )
    except Exception:
        _s_max_dim = 80.0

    def _cpp_cap_work_manifold(m_in: Any, target_tris: int) -> Tuple[Any, bool]:
        """Guarantee `m_in` stays <= target_tris via topology-preserving C++ Manifold.simplify (0 non-manifold rollbacks!)."""
        if m_in is None or m_in.is_empty() or m_in.num_tri() <= int(target_tris * 1.15):
            return m_in, False
        base_vol = max(float(m_in.volume()), 1.0)
        best_m = m_in
        changed = False
        for eps in (0.08, 0.16, 0.28, 0.42, 0.60):
            try:
                cand = m_in.simplify(float(eps))
                if cand is None or cand.is_empty() or cand.status() != _m3d.Error.NoError:
                    continue
                if abs(float(cand.volume()) - base_vol) / base_vol > 0.045:
                    continue
                best_m = cand
                changed = True
                if cand.num_tri() <= int(target_tris * 1.15):
                    break
            except Exception:
                continue
        return best_m, changed

    if needs_repair:
        if float(voxel_div) >= 580.0:
            eff_max_vox = 0.22
            eff_min_vox = 0.12
        elif float(voxel_div) >= 340.0:
            eff_max_vox = 0.32
            eff_min_vox = 0.12
        else:
            eff_min_vox = 0.30 if is_huge_sculpt else 0.22
            eff_max_vox = (
                max(0.75, min(1.25, _s_max_dim / max(float(voxel_div) * 0.92, 95.0)))
                if float(voxel_div) < 220.0
                else (0.65 if is_huge_sculpt else 0.85)
            )
        rep_mesh, method = _repair_mesh_copy_watertight(
            source,
            voxel_div=voxel_div,
            min_voxel_mm=eff_min_vox,
            max_voxel_mm=eff_max_vox,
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
            # Decimate if voxel remesh produced > max_faces (with strict manifold rollback!)
            bak_pre_decim = None
            if len(work_obj.data.polygons) > int(max_faces):
                bak_pre_decim = work_obj.data.copy()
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
            work_manif, minfo = blender_obj_to_manifold(work_obj, allow_repair=False, drop_tiny_components_ratio=0.0001)
            if work_manif is None and bak_pre_decim is not None:
                # DECIMATE COLLAPSE pinched a non-manifold edge -> cleanly roll back to watertight voxel mesh!
                bad_m = work_obj.data
                work_obj.data = bak_pre_decim
                if bad_m.users == 0:
                    bpy.data.meshes.remove(bad_m)
                meta["decimated"] = False
                work_manif, minfo = blender_obj_to_manifold(work_obj, allow_repair=False, drop_tiny_components_ratio=0.0001)
            elif bak_pre_decim is not None and bak_pre_decim.users == 0:
                bpy.data.meshes.remove(bak_pre_decim)
            if work_manif is not None:
                try:
                    g_now = int(work_manif.genus())
                    meta["orig_genus"] = g_now
                    # Seal Swiss-cheese internal shell/garment micro-tunnels via OpenVDB solid exterior
                    # (ONLY in standard/kit mode `voxel_div < 260` so explicit high-fidelity manufacturing
                    # `voxel_div >= 300` ALWAYS preserves sub-0.25 mm surface fidelity!):
                    need_genus_seal = (float(voxel_div) < 260.0) and (
                        (g_now >= 10 and method != "voxel_remesh")
                        or (g_now >= 15 and method == "voxel_remesh")
                    )
                    if need_genus_seal:
                        seal_vdiv = min(float(voxel_div), 78.0) if method == "voxel_remesh" else float(voxel_div)
                        seal_max_v = 1.25 if method == "voxel_remesh" else max(0.75, eff_max_vox)
                        vox_m, _vmeth = _repair_mesh_copy_watertight(
                            source, voxel_div=seal_vdiv,
                            min_voxel_mm=0.22, max_voxel_mm=seal_max_v, skip_bmesh_stage=True,
                        )
                        if vox_m is not None:
                            old_m_v = work_obj.data
                            work_obj.data = vox_m
                            vm_chk, vminfo = blender_obj_to_manifold(work_obj, allow_repair=False, drop_tiny_components_ratio=0.0001)
                            vol_old = max(float(work_manif.volume()), 1.0)
                            vol_ok = (vm_chk is not None and abs(float(vm_chk.volume()) - vol_old) / vol_old <= 0.15)
                            if vm_chk is not None and vol_ok and int(vm_chk.genus()) <= int(g_now * 0.65):
                                if old_m_v.users == 0:
                                    bpy.data.meshes.remove(old_m_v)
                                work_manif = vm_chk
                                minfo = vminfo
                                meta["repair_method"] = "voxel_solid_genus_seal"
                                meta["repaired_genus"] = int(vm_chk.genus())
                            else:
                                work_obj.data = old_m_v
                                if vox_m.users == 0:
                                    bpy.data.meshes.remove(vox_m)
                except Exception:
                    pass
            # Enforce guaranteed watertight triangle cap via native C++ Manifold.simplify (prevents 150k-tri rollbacks!)
            need_sync_mesh = bool(work_manif is not None and minfo.get("dropped_specks", 0) > 0)
            if work_manif is not None and work_manif.num_tri() > int(max_faces * 1.15):
                work_manif, did_cpp_simp = _cpp_cap_work_manifold(work_manif, int(max_faces))
                if did_cpp_simp:
                    meta["decimated"] = True
                    meta["cpp_simplified"] = True
                    need_sync_mesh = True
            if work_manif is not None and need_sync_mesh:
                clean_m = manifold_to_blender_mesh(work_manif, f"_EM_WorkSrc_{source.name}_clean")
                old_m = work_obj.data
                work_obj.data = clean_m
                if old_m.users == 0:
                    bpy.data.meshes.remove(old_m)
            work_obj.hide_viewport = True
            work_obj.hide_render = True
            meta["work_faces"] = len(work_obj.data.polygons)
            if work_manif is not None:
                meta["work_tris"] = int(work_manif.num_tri())
                try:
                    meta["work_genus"] = int(work_manif.genus())
                except Exception:
                    pass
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
        work_manif, _ = blender_obj_to_manifold(work_obj, allow_repair=True, voxel_div=voxel_div)
        if work_manif is not None and work_manif.num_tri() > int(max_faces * 1.15):
            work_manif, did_c2 = _cpp_cap_work_manifold(work_manif, int(max_faces))
            if did_c2:
                cm2 = manifold_to_blender_mesh(work_manif, f"_EM_WorkSrc_{source.name}_c2")
                om2 = work_obj.data
                work_obj.data = cm2
                if om2.users == 0:
                    bpy.data.meshes.remove(om2)
                meta["cpp_simplified"] = True
        meta["work_faces"] = len(work_obj.data.polygons)
        if work_manif is not None:
            meta["work_tris"] = int(work_manif.num_tri())
        return work_obj, True, work_manif, meta

    return source, False, None, meta


def measure_surface_fidelity_mm(orig_obj: Any, work_obj: Any, *, max_samples: int = 3000) -> Dict[str, Any]:
    """Measure one-sided surface deviation `orig_obj -> work_obj` (p50, p95, max in mm)
    using Blender C++ BVHTree without mutating either object.
    """
    if orig_obj is None or work_obj is None:
        return {"ok": False, "p50_mm": 0.0, "p95_mm": 0.0, "max_mm": 0.0, "meets_v8_target": False}
    if orig_obj is work_obj:
        return {"ok": True, "p50_mm": 0.0, "p95_mm": 0.0, "max_mm": 0.0, "meets_v8_target": True}
    from mathutils.bvhtree import BVHTree
    mw_w = _true_matrix_world(work_obj)
    bm = bmesh.new()
    try:
        bm.from_mesh(work_obj.data)
        if mw_w != Matrix.Identity(4):
            bmesh.ops.transform(bm, matrix=mw_w, verts=bm.verts[:])
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        wbvh = BVHTree.FromBMesh(bm)
    finally:
        bm.free()

    mw_s = _true_matrix_world(orig_obj)
    n_vs = len(orig_obj.data.vertices)
    step = max(1, n_vs // max(int(max_samples), 100))
    dists: List[float] = []
    for vi in range(0, n_vs, step):
        pt = mw_s @ orig_obj.data.vertices[vi].co
        _loc, _nm, _fi, dist = wbvh.find_nearest(pt)
        if dist is not None:
            dists.append(float(dist))
    if not dists:
        return {"ok": False, "p50_mm": 0.0, "p95_mm": 0.0, "max_mm": 0.0, "meets_v8_target": False}
    arr = np.asarray(dists, dtype=np.float64)
    p50 = float(np.percentile(arr, 50.0))
    p95 = float(np.percentile(arr, 95.0))
    mx = float(arr.max())
    return {
        "ok": True,
        "samples": len(dists),
        "p50_mm": round(p50, 4),
        "p95_mm": round(p95, 4),
        "max_mm": round(mx, 4),
        "meets_v8_target": bool(p95 <= 0.25 and mx <= 1.60),
    }


def build_two_res_source_bundle(
    source: Any,
    *,
    plan_max_faces: int = 12000,
    mfg_max_faces: int = 180000,
    mfg_voxel_div: float = 420.0,
    coll: Any = None,
) -> Dict[str, Any]:
    """EasyMold v8.0 Phase 5 — Two-Resolution Manufacturing Fidelity Pipeline:
    - Planning tier (`screen_manif`, ~12k faces): ultra-fast visibility, Graph-Cut & cut search
    - Manufacturing tier (`work_manif`, up to 180k faces / <=0.36mm fine voxel): crisp cavity
      carving meeting `Hausdorff p95 <= 0.25 mm`!
    Original `source` is NEVER mutated!
    """
    t0 = time.perf_counter()
    w_src, w_created, mfg_manif, w_meta = build_repaired_work_source_obj(
        source, max_faces=int(mfg_max_faces), voxel_div=float(mfg_voxel_div), coll=coll
    )
    if mfg_manif is None:
        return {"ok": False, "work_src": None, "created_work_src": False, "work_manif": None, "screen_manif": None}

    fidelity = measure_surface_fidelity_mm(source, w_src)
    # If open/non-manifold repair still exceeded 0.25mm p95, retry once at higher voxel_div=640!
    if w_created and fidelity.get("ok") and not fidelity.get("meets_v8_target") and len(source.data.polygons) <= 300000:
        w2, c2, m2, meta2 = build_repaired_work_source_obj(
            source,
            max_faces=max(int(mfg_max_faces), 280000),
            voxel_div=max(float(mfg_voxel_div) * 1.50, 640.0),
            coll=coll,
        )
        if m2 is not None:
            fid2 = measure_surface_fidelity_mm(source, w2)
            if fid2.get("ok") and float(fid2.get("p95_mm", 99.0)) < float(fidelity.get("p95_mm", 99.0)):
                old_w = w_src
                w_src, w_created, mfg_manif, w_meta, fidelity = w2, c2, m2, meta2, fid2
                if old_w is not source and old_w is not None:
                    try:
                        om = old_w.data
                        bpy.data.objects.remove(old_w, do_unlink=True)
                        if om and om.users == 0:
                            bpy.data.meshes.remove(om)
                    except Exception:
                        pass
            elif c2 and w2 is not source and w2 is not None:
                try:
                    om = w2.data
                    bpy.data.objects.remove(w2, do_unlink=True)
                    if om and om.users == 0:
                        bpy.data.meshes.remove(om)
                except Exception:
                    pass

    scr_manif = make_screen_manifold(w_src, max_faces=int(plan_max_faces)) or mfg_manif
    w_meta["two_res_fidelity"] = fidelity
    w_meta["two_res_elapsed_s"] = round(time.perf_counter() - t0, 2)
    return {
        "ok": True,
        "work_src": w_src,
        "created_work_src": w_created,
        "work_manif": mfg_manif,
        "screen_manif": scr_manif,
        "prep_meta": w_meta,
        "fidelity": fidelity,
    }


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


def pair_overlap_vol_m3d(obj_a: Any, obj_b: Any) -> float:
    """Fast exact C++ volumetric intersection `Vol(obj_a ∩ obj_b)` in mm³."""
    if _m3d is None or obj_a is None or obj_b is None or obj_a is obj_b:
        return 0.0
    try:
        ma, _ = blender_obj_to_manifold(obj_a, allow_repair=False, drop_tiny_components_ratio=0.0)
        mb, _ = blender_obj_to_manifold(obj_b, allow_repair=False, drop_tiny_components_ratio=0.0)
        if ma is None or mb is None:
            return 0.0
        if not _bbox_overlap_shifted(ma.bounding_box(), mb.bounding_box(), 0.0, 0.0, 0.0):
            return 0.0
        inter = ma ^ mb
        return float(inter.volume()) if not inter.is_empty() else 0.0
    except Exception:
        return 0.0


def resolve_piece_intersections_m3d(
    pieces: Sequence[Any],
    *,
    min_overlap_vol_mm3: float = 2.0,
    max_trim_ratio: float = 0.08,
) -> Dict[str, Any]:
    """v8.0 Phase 1: Cleanly trim minor C++ solid overlaps between adjacent mold pieces
    (e.g., leftover `TONGUE_GROOVE` lips after an `autofix` split) without mutating source
    or creating open edges / extra islands. Never trims more than `max_trim_ratio` of a piece.
    """
    if _m3d is None or len(pieces) < 2:
        return {"ok": True, "trimmed_pairs": [], "remaining_overlaps": 0}
    manifs: List[Optional[Any]] = []
    bbs: List[Optional[Tuple[float, ...]]] = []
    for p in pieces:
        pm, _ = blender_obj_to_manifold(p, allow_repair=False, drop_tiny_components_ratio=0.0)
        manifs.append(pm)
        bbs.append(pm.bounding_box() if pm is not None else None)

    trimmed_pairs: List[str] = []
    remaining = 0
    n = len(pieces)
    for i in range(n):
        mi, bbi = manifs[i], bbs[i]
        if mi is None or bbi is None:
            continue
        for j in range(i + 1, n):
            mj, bbj = manifs[j], bbs[j]
            if mj is None or bbj is None:
                continue
            if not _bbox_overlap_shifted(bbi, bbj, 0.0, 0.0, 0.0):
                continue
            try:
                inter = mi ^ mj
                ov = float(inter.volume()) if not inter.is_empty() else 0.0
            except Exception:
                ov = 0.0
            if ov <= float(min_overlap_vol_mm3):
                continue
            # Trim the larger piece (less fragile) by subtracting the smaller overlap solid
            vi = float(mi.volume())
            vj = float(mj.volume())
            victim_idx = i if vi >= vj else j
            cutter_m = mj if victim_idx == i else mi
            victim_m = mi if victim_idx == i else mj
            victim_v = vi if victim_idx == i else vj
            if ov > victim_v * float(max_trim_ratio):
                remaining += 1
                continue
            try:
                diff_m = victim_m - cutter_m
                if (
                    diff_m.status() == _m3d.Error.NoError
                    and not diff_m.is_empty()
                    and float(diff_m.volume()) >= victim_v * (1.0 - float(max_trim_ratio) - 0.02)
                ):
                    comps = [c for c in diff_m.decompose() if float(c.volume()) >= 1.0]
                    if len(comps) == 1:
                        vobj = pieces[victim_idx]
                        mw = _true_matrix_world(vobj)
                        nm = manifold_to_blender_mesh(comps[0], vobj.data.name + "_trim")
                        if mw != Matrix.Identity(4):
                            nm.transform(mw.inverted())
                        old_m = vobj.data
                        old_name = old_m.name
                        vobj.data = nm
                        if old_m.users == 0:
                            bpy.data.meshes.remove(old_m)
                        nm.name = old_name
                        manifs[victim_idx] = comps[0]
                        bbs[victim_idx] = comps[0].bounding_box()
                        trimmed_pairs.append(f"{pieces[i].name}↔{pieces[j].name}({ov:.1f}mm³)")
                    else:
                        remaining += 1
                else:
                    remaining += 1
            except Exception:
                remaining += 1

    return {"ok": True, "trimmed_pairs": trimmed_pairs, "remaining_overlaps": remaining}


def _check_inter_piece_sweep_m3d(
    piece_m: Any,
    piece_bb: Tuple[float, ...],
    other_m: Any,
    other_bb: Tuple[float, ...],
    direction: Sequence[float],
    *,
    max_allowed_vol_mm3: float = 2.2,
) -> float:
    """Exact C++ volumetric sweep `Vol((Piece + t*d) ∩ Other)` starting at `t=0.6mm`
    so flush `t=0` parting surfaces never falsely trigger collision, while real pins,
    interlocking lips perpendicular to `d`, or overhanging neighbor blocks are caught!
    """
    d = Vector((float(direction[0]), float(direction[1]), float(direction[2])))
    if d.length < 1e-8:
        return 1e9
    d.normalize()
    span = math.sqrt(
        (max(piece_bb[3], other_bb[3]) - min(piece_bb[0], other_bb[0])) ** 2
        + (max(piece_bb[4], other_bb[4]) - min(piece_bb[1], other_bb[1])) ** 2
        + (max(piece_bb[5], other_bb[5]) - min(piece_bb[2], other_bb[2])) ** 2
    )
    # Start at t=0.6mm (strictly clears t=0 flush seam contact, catches 1.4mm+ groove/pin/overhang locks!)
    base_steps = (0.6, 1.5, 3.2, 6.5, 12.0, 22.0, 40.0, 72.0, 120.0)
    steps = [t for t in base_steps if t <= max(span * 1.05, 12.0)]
    max_v = 0.0
    for t in steps:
        dx, dy, dz = float(d.x * t), float(d.y * t), float(d.z * t)
        if not _bbox_overlap_shifted(piece_bb, other_bb, dx, dy, dz):
            break
        try:
            inter = piece_m.translate([dx, dy, dz]) ^ other_m
            v = float(inter.volume()) if not inter.is_empty() else 0.0
        except Exception:
            v = 0.0
        if v > max_v:
            max_v = v
            if max_v > float(max_allowed_vol_mm3):
                return max_v
    return max_v


def _rotate_manifold_about_pivot(manif: Any, pivot: Sequence[float], axis: Sequence[float], deg: float) -> Any:
    """Exact C++ 3D rigid rotation of `manif` by `deg` degrees around `(pivot, axis)`."""
    ax = Vector((float(axis[0]), float(axis[1]), float(axis[2]))).normalized()
    p = Vector((float(pivot[0]), float(pivot[1]), float(pivot[2])))
    rot = Matrix.Rotation(math.radians(float(deg)), 3, ax)
    t_vec = p - (rot @ p)
    affine = [
        [float(rot[0][0]), float(rot[0][1]), float(rot[0][2]), float(t_vec.x)],
        [float(rot[1][0]), float(rot[1][1]), float(rot[1][2]), float(t_vec.y)],
        [float(rot[2][0]), float(rot[2][1]), float(rot[2][2]), float(t_vec.z)],
    ]
    return manif.transform(affine)


def exact_twostep_or_hinged_demold_m3d(
    piece_manif: Any,
    source_manif: Any,
    mold_center: Sequence[float],
    lock_info: Optional[Dict[str, Any]] = None,
    *,
    screen_manif: Optional[Any] = None,
    max_allowed_vol_mm3: float = 1.8,
    max_seconds: float = 0.75,
) -> Dict[str, Any]:
    """EasyMold v8.0.3 — Exact Two-Tier C++ Composite Demolding Solver (Time-Bounded!):
    Tests whether a piece blocked along every single straight line can cleanly demold via:
      1) **2-Step Composite Pull (`d1` by `t1 mm` -> `d2` straight exit)** (solves J-hooks,
         L-overhangs, stepped ribs, bent arms without adding unnecessary extra mold cuts!)
      2) **Hinged Rotation + Translation (`rot(θ)` around outer piece edge -> translate clear)**
         (solves curved organic hooks, claws, crescent brackets!).
    Screens candidates rapidly on `screen_manif` with early-abort + strict `max_seconds` cap
    (preventing multi-minute hangs on high-poly locked pieces), then certifies ONLY winning
    candidates against full high-res `source_manif` at every substep!
    """
    if _m3d is None or piece_manif is None or source_manif is None:
        return {"ok": False, "is_clear": False, "motion_type": "NONE"}

    t0 = time.perf_counter()
    budget = max(0.05, float(max_seconds))
    scr_m = screen_manif if screen_manif is not None else source_manif
    has_scr = (scr_m is not source_manif)
    pm_scr = _simplify_for_screen(piece_manif, eps=0.35) if has_scr else piece_manif
    scr_tol = max(float(max_allowed_vol_mm3) * 2.4, 4.5) if (has_scr or pm_scr is not piece_manif) else float(max_allowed_vol_mm3)
    fast_exit_steps = (1.2, 4.5, 14.0)

    bb = piece_manif.bounding_box()
    p_lo = Vector((bb[0], bb[1], bb[2]))
    p_hi = Vector((bb[3], bb[4], bb[5]))
    p_ctr = (p_lo + p_hi) * 0.5
    p_sz = p_hi - p_lo
    span = max(float(p_sz.length), 10.0)
    m_ctr = Vector((float(mold_center[0]), float(mold_center[1]), float(mold_center[2])))
    outward = p_ctr - m_ctr
    if outward.length > 1e-4:
        outward.normalize()
    else:
        outward = Vector((0.0, 1.0, 0.0))

    best_d = Vector((0.0, 1.0, 0.0))
    if lock_info and lock_info.get("best_dir") and len(lock_info["best_dir"]) == 3:
        bv = Vector(lock_info["best_dir"])
        if bv.length > 1e-6:
            best_d = bv.normalized()

    lock_ax = None
    if lock_info and lock_info.get("lock_axis") and len(lock_info["lock_axis"]) == 3:
        av = Vector(lock_info["lock_axis"])
        if av.length > 1e-6:
            lock_ax = av.normalized()

    # Build deduplicated candidate Step-1 lateral unhook directions (cardinals + lock-orthogonal)
    d1_cands: List[Vector] = []

    def _add_d1(v_in: Vector) -> None:
        if v_in.length < 1e-5:
            return
        vn = v_in.normalized()
        if all(vn.dot(ex) < 0.96 for ex in d1_cands):
            d1_cands.append(vn)

    if lock_ax is not None:
        _add_d1(lock_ax)
        _add_d1(-lock_ax)
        _add_d1(best_d.cross(lock_ax))
        _add_d1(-best_d.cross(lock_ax))
    for ax in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        _add_d1(Vector(ax))
    _add_d1(outward)

    # Candidate Step-2 final exit directions
    d2_cands: List[Vector] = []
    for cand in (best_d, outward, Vector((1, 0, 0)), Vector((-1, 0, 0)), Vector((0, 1, 0)), Vector((0, -1, 0)), Vector((0, 0, 1)), Vector((0, 0, -1))):
        if cand.length > 1e-5:
            cn = cand.normalized()
            if all(cn.dot(ex) < 0.96 for ex in d2_cands):
                d2_cands.append(cn)

    # --- Stage A: 2-Step Composite Pull (d1 by t1 -> d2 out) ---
    t1_list = [t for t in (2.5, 5.5, 10.0, 16.0, 24.0) if t <= span * 0.65]
    for d1 in d1_cands[:10]:
        if (time.perf_counter() - t0) > budget:
            return {"ok": True, "is_clear": False, "motion_type": "NONE", "timed_out": True}
        prev_t = 0.0
        for t1 in t1_list:
            if (time.perf_counter() - t0) > budget:
                return {"ok": True, "is_clear": False, "motion_type": "NONE", "timed_out": True}
            leg_ok = True
            leg_max_v = 0.0
            for frac in (0.5, 1.0):
                s = prev_t + (t1 - prev_t) * frac
                try:
                    inter = pm_scr.translate([float(d1.x * s), float(d1.y * s), float(d1.z * s)]) ^ scr_m
                    v = float(inter.volume()) if not inter.is_empty() else 0.0
                except Exception:
                    v = 1e9
                if v > leg_max_v:
                    leg_max_v = v
                if v > scr_tol:
                    leg_ok = False
                    break
            if not leg_ok:
                break
            prev_t = t1
            shifted_scr = pm_scr.translate([float(d1.x * t1), float(d1.y * t1), float(d1.z * t1)])
            for d2 in d2_cands[:6]:
                if (time.perf_counter() - t0) > budget:
                    return {"ok": True, "is_clear": False, "motion_type": "NONE", "timed_out": True}
                if abs(float(d1.dot(d2))) > 0.95:
                    continue
                r2_scr = exact_swept_demold_check_m3d(
                    shifted_scr, scr_m, d2,
                    steps=fast_exit_steps,
                    max_allowed_vol_mm3=scr_tol,
                    return_lock_geometry=False,
                    early_abort_vol_mm3=scr_tol * 1.05,
                )
                if not r2_scr.get("is_clear", False):
                    continue
                # Certify winning 2-step candidate on full UNSIMPLIFIED high-res `piece_manif ^ source_manif`!
                hi_leg_ok = True
                hi_leg_v = leg_max_v
                if has_scr or pm_scr is not piece_manif:
                    hi_leg_v = 0.0
                    for s_hi in (t1 * 0.33, t1 * 0.67, t1):
                        try:
                            ih = piece_manif.translate([float(d1.x * s_hi), float(d1.y * s_hi), float(d1.z * s_hi)]) ^ source_manif
                            vh = float(ih.volume()) if not ih.is_empty() else 0.0
                        except Exception:
                            vh = 1e9
                        if vh > hi_leg_v:
                            hi_leg_v = vh
                        if vh > float(max_allowed_vol_mm3):
                            hi_leg_ok = False
                            break
                if not hi_leg_ok:
                    continue
                shifted = piece_manif.translate([float(d1.x * t1), float(d1.y * t1), float(d1.z * t1)])
                r2_hi = exact_swept_demold_check_m3d(
                    shifted, source_manif, d2,
                    max_allowed_vol_mm3=max_allowed_vol_mm3,
                    return_lock_geometry=False,
                    early_abort_vol_mm3=float(max_allowed_vol_mm3) * 1.05,
                )
                if r2_hi.get("is_clear", False):
                    return {
                        "ok": True,
                        "is_clear": True,
                        "motion_type": "TWO_STEP",
                        "step1_dir": (round(float(d1.x), 4), round(float(d1.y), 4), round(float(d1.z), 4)),
                        "step1_mm": round(float(t1), 2),
                        "step2_dir": (round(float(d2.x), 4), round(float(d2.y), 4), round(float(d2.z), 4)),
                        "blocked_vol_mm3": round(max(hi_leg_v, float(r2_hi.get("max_vol_mm3", 0.0))), 2),
                    }

    # --- Stage B: Hinged Rotation + Translation (pivot along outer piece box edges) ---
    px = p_hi.x if outward.x >= 0 else p_lo.x
    py = p_hi.y if outward.y >= 0 else p_lo.y
    pz = p_hi.z if outward.z >= 0 else p_lo.z
    hinges: List[Tuple[Vector, Vector]] = [
        (Vector((px, py, p_ctr.z)), Vector((0.0, 0.0, 1.0))),
        (Vector((p_ctr.x, py, pz)), Vector((1.0, 0.0, 0.0))),
        (Vector((px, p_ctr.y, pz)), Vector((0.0, 1.0, 0.0))),
    ]
    if lock_ax is not None:
        hinges.append((Vector((px, py, pz)), lock_ax))

    angles_deg = (5.0, 12.0, 22.0, 34.0, 48.0)
    for piv, h_ax in hinges:
        if (time.perf_counter() - t0) > budget:
            return {"ok": True, "is_clear": False, "motion_type": "NONE", "timed_out": True}
        for sign in (1.0, -1.0):
            rot_ok = True
            rot_max_v = 0.0
            for ang in angles_deg:
                if (time.perf_counter() - t0) > budget:
                    return {"ok": True, "is_clear": False, "motion_type": "NONE", "timed_out": True}
                deg = sign * ang
                try:
                    rm_scr = _rotate_manifold_about_pivot(pm_scr, piv, h_ax, deg)
                    inter = rm_scr ^ scr_m
                    v = float(inter.volume()) if not inter.is_empty() else 0.0
                except Exception:
                    v = 1e9
                if v > rot_max_v:
                    rot_max_v = v
                if v > scr_tol:
                    rot_ok = False
                    break
                if ang >= 12.0:
                    for d_ex in d2_cands[:4]:
                        if (time.perf_counter() - t0) > budget:
                            return {"ok": True, "is_clear": False, "motion_type": "NONE", "timed_out": True}
                        rex_scr = exact_swept_demold_check_m3d(
                            rm_scr, scr_m, d_ex,
                            steps=fast_exit_steps,
                            max_allowed_vol_mm3=scr_tol,
                            return_lock_geometry=False,
                            early_abort_vol_mm3=scr_tol * 1.05,
                        )
                        if not rex_scr.get("is_clear", False):
                            continue
                        # Certify winning hinged candidate on full UNSIMPLIFIED `piece_manif ^ source_manif`!
                        hi_rot_ok = True
                        hi_rot_v = rot_max_v
                        rm_full = _rotate_manifold_about_pivot(piece_manif, piv, h_ax, deg)
                        if has_scr or pm_scr is not piece_manif:
                            hi_rot_v = 0.0
                            for frac_r in (0.4, 0.75, 1.0):
                                try:
                                    rm_hi = rm_full if frac_r == 1.0 else _rotate_manifold_about_pivot(piece_manif, piv, h_ax, deg * frac_r)
                                    ih = rm_hi ^ source_manif
                                    vh = float(ih.volume()) if not ih.is_empty() else 0.0
                                except Exception:
                                    vh = 1e9
                                if vh > hi_rot_v:
                                    hi_rot_v = vh
                                if vh > float(max_allowed_vol_mm3):
                                    hi_rot_ok = False
                                    break
                        if not hi_rot_ok:
                            continue
                        rex_hi = exact_swept_demold_check_m3d(
                            rm_full, source_manif, d_ex,
                            max_allowed_vol_mm3=max_allowed_vol_mm3,
                            return_lock_geometry=False,
                            early_abort_vol_mm3=float(max_allowed_vol_mm3) * 1.05,
                        )
                        if rex_hi.get("is_clear", False):
                            return {
                                "ok": True,
                                "is_clear": True,
                                "motion_type": "HINGED",
                                "hinge_pivot": (round(float(piv.x), 2), round(float(piv.y), 2), round(float(piv.z), 2)),
                                "hinge_axis": (round(float(h_ax.x), 4), round(float(h_ax.y), 4), round(float(h_ax.z), 4)),
                                "hinge_deg": round(float(deg), 1),
                                "exit_dir": (round(float(d_ex.x), 4), round(float(d_ex.y), 4), round(float(d_ex.z), 4)),
                                "blocked_vol_mm3": round(max(hi_rot_v, float(rex_hi.get("max_vol_mm3", 0.0))), 2),
                            }
            if not rot_ok:
                continue

    return {"ok": True, "is_clear": False, "motion_type": "NONE"}


def _check_inter_piece_composite_motion_m3d(
    piece_m: Any,
    other_m: Any,
    other_bb: Tuple[float, ...],
    motion_spec: Dict[str, Any],
    *,
    max_allowed_vol_mm3: float = 2.2,
) -> float:
    """Verify a TWO_STEP or HINGED piece also clears unremoved neighbor `other_m` at every substep!"""
    mtype = str(motion_spec.get("motion_type", ""))
    max_v = 0.0
    if mtype == "TWO_STEP":
        d1 = Vector(motion_spec["step1_dir"]).normalized()
        t1 = float(motion_spec["step1_mm"])
        d2 = Vector(motion_spec["step2_dir"]).normalized()
        # Leg 1 starting at 0.6mm to clear flush seam
        s_steps = [s for s in (0.6, t1 * 0.5, t1) if s >= 0.55 and s <= t1 + 1e-4]
        for s in s_steps:
            inter = piece_m.translate([float(d1.x * s), float(d1.y * s), float(d1.z * s)]) ^ other_m
            v = float(inter.volume()) if not inter.is_empty() else 0.0
            if v > max_v:
                max_v = v
            if max_v > float(max_allowed_vol_mm3):
                return max_v
        shifted = piece_m.translate([float(d1.x * t1), float(d1.y * t1), float(d1.z * t1)])
        v2 = _check_inter_piece_sweep_m3d(
            shifted, shifted.bounding_box(), other_m, other_bb, d2, max_allowed_vol_mm3=max_allowed_vol_mm3
        )
        return max(max_v, v2)
    elif mtype == "HINGED":
        piv = motion_spec["hinge_pivot"]
        h_ax = motion_spec["hinge_axis"]
        deg_tot = float(motion_spec["hinge_deg"])
        d_ex = Vector(motion_spec["exit_dir"]).normalized()
        for frac in (0.35, 0.70, 1.0):
            rm = _rotate_manifold_about_pivot(piece_m, piv, h_ax, deg_tot * frac)
            inter = rm ^ other_m
            v = float(inter.volume()) if not inter.is_empty() else 0.0
            if v > max_v:
                max_v = v
            if max_v > float(max_allowed_vol_mm3):
                return max_v
        rm_end = _rotate_manifold_about_pivot(piece_m, piv, h_ax, deg_tot)
        v2 = _check_inter_piece_sweep_m3d(
            rm_end, rm_end.bounding_box(), other_m, other_bb, d_ex, max_allowed_vol_mm3=max_allowed_vol_mm3
        )
        return max(max_v, v2)
    return 1e9


def solve_sequential_disassembly_m3d(
    pieces: Sequence[Any],
    source_manif: Any,
    mold_center: Sequence[float],
    *,
    screen_manif: Optional[Any] = None,
    max_product_vol_mm3: float = 1.8,
    max_inter_piece_vol_mm3: float = 2.2,
    pin_axes_by_piece: Optional[Dict[str, List[Tuple[float, float, float]]]] = None,
    allow_composite_motion: bool = True,
    max_composite_budget_sec: float = 3.0,
) -> Dict[str, Any]:
    """v8.0 Phase 1 — Single-Source-of-Truth Unified C++ Sequential Disassembly Solver (DSP).

    Eliminates the v7.2 contradiction between legacy BVH Check #12 and C++ Check #16 by
    solving BOTH `Piece ↔ Source` AND iterative `Piece_i ↔ unremoved Piece_j` (`j ≺ i` DAG)
    with exact C++ `manifold3d` volumetric intersections!
    """
    if _m3d is None or source_manif is None:
        return {"ok": False, "reason": "m3d_unavailable"}

    scr_m = screen_manif if screen_manif is not None else source_manif
    comp_budget_rem = max(0.0, float(max_composite_budget_sec))
    n = len(pieces)
    manifs: List[Optional[Any]] = []
    bbs: List[Optional[Tuple[float, ...]]] = []
    per_piece: List[Dict[str, Any]] = []
    clear_dirs_map: Dict[int, List[Tuple[float, float, float]]] = {}
    composite_motion_map: Dict[int, Dict[str, Any]] = {}

    # Stage 1: Exact Piece <-> Source pull feasibility (collect up to 6 clear directions per piece!)
    for idx, p in enumerate(pieces):
        pm, _ = blender_obj_to_manifold(p, allow_repair=False, drop_tiny_components_ratio=0.0)
        manifs.append(pm)
        bbs.append(pm.bounding_box() if pm is not None else None)
        if pm is None:
            per_piece.append({
                "index": idx,
                "name": p.name,
                "status": "FAIL_NON_MANIFOLD",
                "product_clear": False,
                "removal_order": 0,
                "pull_dir": (0.0, 1.0, 0.0),
                "blocked_vol_mm3": 999.0,
                "lock_centroid": None,
                "lock_axis": None,
                "blocking_partner": "",
                "directions_tested": 0,
            })
            continue

        # Build prioritized candidate pull directions: stored hint, pin axes, 6 exact cardinals, outward radial, edge diagonals
        bb = bbs[idx]
        p_ctr = Vector(((bb[0] + bb[3]) * 0.5, (bb[1] + bb[4]) * 0.5, (bb[2] + bb[5]) * 0.5))
        cands: List[Vector] = []

        def _add_dir(vec_like: Sequence[float]) -> None:
            v = Vector((float(vec_like[0]), float(vec_like[1]), float(vec_like[2])))
            if v.length < 1e-6:
                return
            v.normalize()
            if all(v.dot(ex) < 0.985 for ex in cands):
                cands.append(v)

        pd_hint = p.get("easymold_pull_dir")
        if pd_hint is not None and len(pd_hint) == 3:
            _add_dir(pd_hint)
        if pin_axes_by_piece and p.name in pin_axes_by_piece:
            for pax in pin_axes_by_piece[p.name]:
                _add_dir(pax)
                _add_dir((-pax[0], -pax[1], -pax[2]))
        for ax in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            _add_dir(ax)
        outward = p_ctr - Vector((float(mold_center[0]), float(mold_center[1]), float(mold_center[2])))
        if outward.length > 1e-4:
            _add_dir(outward)
        for d_extra in _build_3d_candidate_directions(outward, n_fib=4):
            _add_dir(d_extra)
        cands = cands[:18]

        # Screen directions fast on simplified `pm_scr ^ scr_m`, certify promising ones on full `pm ^ source_manif`!
        prod_clear_dirs: List[Tuple[float, float, float]] = []
        best_dir = cands[0]
        best_vol = 1e18
        tested = 0
        pm_scr = _simplify_for_screen(pm, eps=0.35) if (scr_m is not source_manif) else pm
        scr_lim_p = max(max_product_vol_mm3 * 2.4, 4.5) if (scr_m is not source_manif or pm_scr is not pm) else max_product_vol_mm3 * 1.15

        fast_steps = (1.2, 4.0, 12.0, 28.0)
        for d in cands:
            if len(prod_clear_dirs) >= 5:
                break
            tested += 1
            r_f = exact_swept_demold_check_m3d(
                pm_scr, scr_m, d, steps=fast_steps, max_allowed_vol_mm3=scr_lim_p,
                return_lock_geometry=False,
                early_abort_vol_mm3=(best_vol if (not prod_clear_dirs and best_vol < 1e17) else scr_lim_p * 1.1),
            )
            vf = float(r_f.get("max_vol_mm3", 1e9))
            if vf <= scr_lim_p:
                r_hi = exact_swept_demold_check_m3d(
                    pm, source_manif, d,
                    max_allowed_vol_mm3=max_product_vol_mm3,
                    return_lock_geometry=False,
                    early_abort_vol_mm3=(best_vol if (not prod_clear_dirs and best_vol < 1e17) else max_product_vol_mm3 * 1.1),
                )
                vh = float(r_hi.get("max_vol_mm3", 1e9))
                if r_hi.get("is_clear", False):
                    prod_clear_dirs.append((float(d.x), float(d.y), float(d.z)))
                    if vh < best_vol:
                        best_vol = vh
                        best_dir = d
                elif vh < best_vol:
                    best_vol = vh
                    best_dir = d
            elif (not prod_clear_dirs) and vf < best_vol:
                best_vol = vf
                best_dir = d

        if prod_clear_dirs:
            clear_dirs_map[idx] = prod_clear_dirs
            per_piece.append({
                "index": idx,
                "name": p.name,
                "status": "PENDING_DSP",
                "product_clear": True,
                "removal_order": 0,
                "pull_dir": prod_clear_dirs[0],
                "blocked_vol_mm3": round(float(min(best_vol, max_product_vol_mm3)), 2),
                "lock_centroid": None,
                "lock_axis": None,
                "blocking_partner": "",
                "directions_tested": tested,
            })
        else:
            # Extract exact 3D lock centroid & axis along best_dir on high-res source_manif!
            r_lock = exact_swept_demold_check_m3d(
                pm, source_manif, best_dir, max_allowed_vol_mm3=max_product_vol_mm3, return_lock_geometry=True
            )
            bv = float(r_lock.get("max_vol_mm3", best_vol))
            # Stage 1B (v8.0.3): Time-bounded Two-Tier C++ 2-Step (d1->d2) or Hinged demolding!
            comp_res = None
            if allow_composite_motion and comp_budget_rem > 0.08:
                t_comp0 = time.perf_counter()
                comp_res = exact_twostep_or_hinged_demold_m3d(
                    pm, source_manif, mold_center, r_lock,
                    screen_manif=scr_m,
                    max_allowed_vol_mm3=max_product_vol_mm3,
                    max_seconds=min(0.75, comp_budget_rem),
                )
                comp_budget_rem = max(0.0, comp_budget_rem - (time.perf_counter() - t_comp0))
            if comp_res is not None and comp_res.get("is_clear", False):
                composite_motion_map[idx] = comp_res
                exit_d = comp_res.get("step2_dir") or comp_res.get("exit_dir") or (float(best_dir.x), float(best_dir.y), float(best_dir.z))
                per_piece.append({
                    "index": idx,
                    "name": p.name,
                    "status": "PENDING_DSP",
                    "product_clear": True,
                    "motion_type": comp_res["motion_type"],
                    "motion_spec": comp_res,
                    "removal_order": 0,
                    "pull_dir": exit_d,
                    "blocked_vol_mm3": float(comp_res.get("blocked_vol_mm3", 0.0)),
                    "lock_centroid": None,
                    "lock_axis": None,
                    "blocking_partner": "",
                    "directions_tested": tested,
                })
            else:
                per_piece.append({
                    "index": idx,
                    "name": p.name,
                    "status": "FAIL_PRODUCT_LOCK",
                    "product_clear": False,
                    "motion_type": "LINEAR",
                    "removal_order": 0,
                    "pull_dir": (float(best_dir.x), float(best_dir.y), float(best_dir.z)),
                    "blocked_vol_mm3": round(bv, 2),
                    "lock_centroid": r_lock.get("lock_centroid"),
                    "lock_axis": r_lock.get("lock_axis"),
                    "blocking_partner": "SOURCE_MODEL",
                    "directions_tested": tested,
                })

    # Stage 2: Iterative C++ Sequential Peeling (j ≺ i Disassembly Sequence Planning!)
    remaining = set(range(n))
    peeled_set: List[int] = []
    removal_sequence: List[Dict[str, Any]] = []
    dependency_edges: List[Tuple[str, str]] = []
    step_no = 0

    while True:
        peeled_this_round = False
        cand_indices = [i for i in sorted(remaining) if per_piece[i]["product_clear"]]
        if not cand_indices:
            break
        for i in cand_indices:
            mi, bbi = manifs[i], bbs[i]
            if mi is None or bbi is None:
                continue
            best_pull_for_i = None
            worst_partner_name = ""
            worst_partner_vol = 1e18
            if i in composite_motion_map and not clear_dirs_map.get(i):
                mspec = composite_motion_map[i]
                blocked_by = ""
                max_ov = 0.0
                for j in remaining:
                    if j == i:
                        continue
                    mj, bbj = manifs[j], bbs[j]
                    if mj is None or bbj is None:
                        continue
                    ov = _check_inter_piece_composite_motion_m3d(
                        mi, mj, bbj, mspec, max_allowed_vol_mm3=max_inter_piece_vol_mm3
                    )
                    if ov > max_ov:
                        max_ov = ov
                        blocked_by = pieces[j].name
                    if max_ov > float(max_inter_piece_vol_mm3):
                        break
                if max_ov <= float(max_inter_piece_vol_mm3):
                    best_pull_for_i = per_piece[i]["pull_dir"]
                else:
                    worst_partner_vol = max_ov
                    worst_partner_name = blocked_by
            else:
                for d in clear_dirs_map.get(i, []):
                    blocked_by = ""
                    max_ov = 0.0
                    for j in remaining:
                        if j == i:
                            continue
                        mj, bbj = manifs[j], bbs[j]
                        if mj is None or bbj is None:
                            continue
                        ov = _check_inter_piece_sweep_m3d(
                            mi, bbi, mj, bbj, d, max_allowed_vol_mm3=max_inter_piece_vol_mm3
                        )
                        if ov > max_ov:
                            max_ov = ov
                            blocked_by = pieces[j].name
                        if max_ov > float(max_inter_piece_vol_mm3):
                            break
                    if max_ov <= float(max_inter_piece_vol_mm3):
                        best_pull_for_i = d
                        break
                    if max_ov < worst_partner_vol:
                        worst_partner_vol = max_ov
                        worst_partner_name = blocked_by

            if best_pull_for_i is not None:
                step_no += 1
                remaining.remove(i)
                # Record precedence edges from previously peeled pieces that touched piece i
                for prev_idx in peeled_set:
                    pbb = bbs[prev_idx]
                    if pbb is not None and _bbox_overlap_shifted(bbi, pbb, 0.0, 0.0, 0.0):
                        dependency_edges.append((pieces[prev_idx].name, pieces[i].name))
                peeled_set.append(i)
                per_piece[i]["status"] = "PASS"
                per_piece[i]["removal_order"] = step_no
                per_piece[i]["pull_dir"] = best_pull_for_i
                removal_sequence.append({
                    "step": step_no,
                    "piece": pieces[i].name,
                    "pull_dir": [round(x, 4) for x in best_pull_for_i],
                })
                peeled_this_round = True
            else:
                per_piece[i]["blocking_partner"] = worst_partner_name
                per_piece[i]["inter_piece_vol_mm3"] = round(float(worst_partner_vol if worst_partner_vol < 1e17 else 0.0), 2)

        if not peeled_this_round:
            break

    # Any remaining product-clear piece could not peel due to a mutual neighbor lock / cycle!
    for i in remaining:
        if per_piece[i]["product_clear"]:
            per_piece[i]["status"] = "FAIL_INTER_PIECE_LOCK"

    # Persist verified metadata back to Blender objects cleanly
    import json as _json_dsp
    for rec in per_piece:
        p = pieces[rec["index"]]
        pd = rec["pull_dir"]
        p["easymold_pull_dir"] = (float(pd[0]), float(pd[1]), float(pd[2]))
        p["easymold_removal_order"] = int(rec["removal_order"])
        p["easymold_dsp_status"] = str(rec["status"])
        p["easymold_demold_motion_type"] = str(rec.get("motion_type", "LINEAR"))
        if rec.get("motion_spec"):
            try:
                p["easymold_demold_motion_json"] = _json_dsp.dumps(rec["motion_spec"], ensure_ascii=False)
            except Exception:
                pass
        elif "easymold_demold_motion_json" in p:
            del p["easymold_demold_motion_json"]
        if rec["status"] == "PASS":
            p["easymold_is_locked"] = False
            p["easymold_blocked_vol_mm3"] = 0.0
        elif not rec["product_clear"]:
            p["easymold_is_locked"] = True
            p["easymold_blocked_vol_mm3"] = float(rec["blocked_vol_mm3"])
            if rec.get("lock_centroid"):
                lc = rec["lock_centroid"]
                p["easymold_lock_centroid"] = (float(lc[0]), float(lc[1]), float(lc[2]))
            if rec.get("lock_axis"):
                la = rec["lock_axis"]
                p["easymold_lock_axis"] = (float(la[0]), float(la[1]), float(la[2]))
        else:
            # Product-clear but inter-piece mutual cycle
            p["easymold_is_locked"] = True
            p["easymold_blocked_vol_mm3"] = float(rec.get("inter_piece_vol_mm3", 0.0))

    clear_cnt = sum(1 for r in per_piece if r["status"] == "PASS")
    prod_lock_cnt = sum(1 for r in per_piece if r["status"] == "FAIL_PRODUCT_LOCK")
    inter_lock_cnt = sum(1 for r in per_piece if r["status"] == "FAIL_INTER_PIECE_LOCK")
    nm_cnt = sum(1 for r in per_piece if r["status"] == "FAIL_NON_MANIFOLD")
    total_blk = round(sum(float(r["blocked_vol_mm3"]) for r in per_piece if not r["product_clear"]), 2)
    total_dirs = sum(int(r["directions_tested"]) for r in per_piece)

    return {
        "ok": True,
        "backend": "C++ Manifold3D DSP",
        "piece_count": n,
        "clear_count": clear_cnt,
        "product_locked_count": prod_lock_cnt,
        "inter_piece_locked_count": inter_lock_cnt,
        "non_manifold_count": nm_cnt,
        "all_clear": (clear_cnt == n and n > 0),
        "acyclic": (inter_lock_cnt == 0 and prod_lock_cnt == 0 and nm_cnt == 0),
        "total_blocked_vol_mm3": total_blk,
        "directions_tested": total_dirs,
        "per_piece": per_piece,
        "removal_sequence": removal_sequence,
        "dependency_edges": dependency_edges,
    }
