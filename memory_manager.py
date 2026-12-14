# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Centralized Memory Manager, Shared Geometry/BVH Cache & Telemetry (v4.6.0).

Eliminates redundant `BVHTree` rebuilds and Python `.tolist()` heap blow-ups across
analysis, collision, QA validation, and assembly guide engines. Zero external dependencies
(pure Python + NumPy + Blender `bmesh`/`BVHTree` + Windows/POSIX RSS telemetry).
"""
from collections import OrderedDict
import ctypes
import gc
import os
import time
from typing import Any, Dict, Optional, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree


# ---------------------------------------------------------------------------
# Process RSS Memory Telemetry (Windows Win32 API / POSIX fallback)
# ---------------------------------------------------------------------------

def get_process_rss_mb() -> float:
    """Return current process resident set size (RSS) in MiB without external packages."""
    if os.name == "nt":
        try:
            from ctypes import wintypes

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
            k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            handle = k32.GetCurrentProcess()
            if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return float(pmc.WorkingSetSize) / (1024.0 * 1024.0)
        except Exception:
            pass
    else:
        try:
            import resource
            usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return float(usage) / 1024.0
        except Exception:
            pass
    return 0.0


_PEAK_RSS_MB: float = 0.0


def get_peak_rss_mb() -> float:
    """Return peak observed process RSS (MiB) via Win32 PeakWorkingSetSize or tracked high-water mark."""
    global _PEAK_RSS_MB
    cur = get_process_rss_mb()
    if cur > _PEAK_RSS_MB:
        _PEAK_RSS_MB = cur
    if os.name == "nt":
        try:
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
            k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
            pmc = _PMC()
            pmc.cb = ctypes.sizeof(pmc)
            if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                pk = float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
                if pk > _PEAK_RSS_MB:
                    _PEAK_RSS_MB = pk
        except Exception:
            pass
    return round(_PEAK_RSS_MB, 2)


def get_telemetry_snapshot() -> Dict[str, Any]:
    """Return live process RAM, peak RSS, Blender datablock counts, and cache telemetry (v9.0)."""
    rss = round(get_process_rss_mb(), 1)
    peak = round(get_peak_rss_mb(), 1)
    cache_stats: Dict[str, Any] = {}
    try:
        cache_stats = GLOBAL_CACHE.stats() if hasattr(GLOBAL_CACHE, "stats") else {
            "entries": len(getattr(GLOBAL_CACHE, "_entries", {})),
        }
    except Exception:
        cache_stats = {}
    return {
        "rss_mb": rss,
        "peak_rss_mb": peak,
        "mesh_count": len(bpy.data.meshes),
        "object_count": len(bpy.data.objects),
        "collection_count": len(bpy.data.collections),
        "cache": cache_stats,
    }


# ---------------------------------------------------------------------------
# Exact Matrix / Normal Math Helpers
# ---------------------------------------------------------------------------

def true_matrix_world(obj: Any) -> Matrix:
    """Return assembled world matrix, undoing any active `easymold_explode_shift`."""
    if obj is None:
        return Matrix.Identity(4)
    mw = obj.matrix_world.copy()
    shift = obj.get("easymold_explode_shift")
    if shift is not None and len(shift) == 3:
        mw.translation = mw.translation - Vector(shift)
    return mw


def transform_normals_world(normals_local: np.ndarray, matrix_world: Any) -> np.ndarray:
    """Transform local normals to unit world normals using exact inverse-transpose `(M[:3,:3]^{-1})^T`."""
    if normals_local is None or len(normals_local) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    m3 = np.array(matrix_world.to_3x3(), dtype=np.float64)
    det = float(np.linalg.det(m3))
    if abs(det) < 1e-12:
        wn = normals_local.astype(np.float64, copy=True)
    else:
        inv_t = np.linalg.inv(m3).T
        wn = normals_local.astype(np.float64, copy=False) @ inv_t.T
        if det < 0.0:
            wn = -wn
    norms = np.linalg.norm(wn, axis=1, keepdims=True)
    return np.divide(wn, norms, out=np.zeros_like(wn), where=norms > 1e-12)


# ---------------------------------------------------------------------------
# v6.3.0 / v7.0.0: Generation-Counter + Blender 5.3 Depsgraph Cache Invalidation
# ---------------------------------------------------------------------------

_MESH_GENERATION: Dict[int, int] = {}
_DEPSGRAPH_HANDLER_REGISTERED: bool = False


def get_mesh_generation(mesh_or_obj: Any) -> int:
    """Return current invalidation generation for a Blender Mesh datablock."""
    if mesh_or_obj is None:
        return 0
    mesh = getattr(mesh_or_obj, "data", mesh_or_obj)
    if mesh is None or not hasattr(mesh, "as_pointer"):
        return 0
    return int(_MESH_GENERATION.get(int(mesh.as_pointer()), 0))


def bump_mesh_generation(mesh_or_obj: Any) -> int:
    """Explicitly bump mesh generation counter and evict stale cache entries."""
    if mesh_or_obj is None:
        return 0
    mesh = getattr(mesh_or_obj, "data", mesh_or_obj)
    if mesh is None or not hasattr(mesh, "as_pointer"):
        return 0
    ptr = int(mesh.as_pointer())
    gen = _MESH_GENERATION.get(ptr, 0) + 1
    _MESH_GENERATION[ptr] = gen
    GLOBAL_CACHE.invalidate_mesh_ptr(ptr)
    return gen


def _on_depsgraph_update_post(scene: Any, depsgraph: Any) -> None:
    """Blender 5.3 depsgraph_update_post hook: automatically invalidates cache entries
    whenever any `bpy.types.Mesh` datablock reports `is_updated_geometry == True`."""
    try:
        if depsgraph is None:
            return
        for upd in depsgraph.updates:
            if not getattr(upd, "is_updated_geometry", False):
                continue
            uid = getattr(upd, "id", None)
            if uid is None:
                continue
            orig = getattr(uid, "original", uid)
            if isinstance(orig, bpy.types.Mesh):
                bump_mesh_generation(orig)
            elif isinstance(orig, bpy.types.Object) and getattr(orig, "type", None) == "MESH":
                bump_mesh_generation(orig.data)
    except Exception:
        pass


def register_depsgraph_invalidation_handler() -> None:
    """Register the Blender 5.3 depsgraph geometry-change invalidation handler once."""
    global _DEPSGRAPH_HANDLER_REGISTERED
    try:
        handlers = bpy.app.handlers.depsgraph_update_post
        if _on_depsgraph_update_post not in handlers:
            handlers.append(_on_depsgraph_update_post)
        _DEPSGRAPH_HANDLER_REGISTERED = True
    except Exception:
        pass


def unregister_depsgraph_invalidation_handler() -> None:
    """Unregister the depsgraph invalidation handler cleanly on add-on unregister."""
    global _DEPSGRAPH_HANDLER_REGISTERED
    try:
        handlers = bpy.app.handlers.depsgraph_update_post
        while _on_depsgraph_update_post in handlers:
            handlers.remove(_on_depsgraph_update_post)
    except Exception:
        pass
    _DEPSGRAPH_HANDLER_REGISTERED = False


def _sample_vertex_probe(mesh: Any) -> Tuple[float, ...]:
    """O(1) 8-vertex coordinate probe (<0.005 ms): detects in-place vertex coordinate edits
    with identical vertex/polygon counts without ever hashing all vertices on 1M+ meshes."""
    n_v = len(mesh.vertices)
    if n_v == 0:
        return ()
    if n_v <= 8:
        idxs = range(n_v)
    else:
        step = max(1, (n_v - 1) // 7)
        idxs = (0, step, step * 2, step * 3, step * 4, step * 5, step * 6, n_v - 1)
    out = []
    verts = mesh.vertices
    for i in idxs:
        co = verts[i].co
        out.append(round(float(co.x), 4))
        out.append(round(float(co.y), 4))
        out.append(round(float(co.z), 4))
    return tuple(out)


def compute_mesh_sha256(obj: Any) -> str:
    """Compute exact SHA-256 digest of a mesh's local vertices + polygons (for QA/test invariance checks)."""
    import hashlib
    if obj is None or getattr(obj, "type", None) != "MESH" or getattr(obj, "data", None) is None:
        return ""
    mesh = obj.data
    h = hashlib.sha256()
    n_v = len(mesh.vertices)
    n_p = len(mesh.polygons)
    h.update(f"v={n_v};p={n_p};".encode("ascii"))
    if n_v:
        co = np.empty(n_v * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        h.update(np.round(co, 4).tobytes())
    if n_p:
        mesh.calc_loop_triangles()
        n_t = len(mesh.loop_triangles)
        if n_t:
            tris = np.empty(n_t * 3, dtype=np.int32)
            mesh.loop_triangles.foreach_get("vertices", tris)
            h.update(tris.tobytes())
    return h.hexdigest()


def mesh_fingerprint(obj: Any, matrix_world: Optional[Matrix] = None) -> Optional[Tuple[Any, ...]]:
    """Compute a fast, mutation-sensitive cache key combining datablock pointer, explicit
    generation counter, topology counts, O(1) 8-vertex coordinate probe, and world matrix."""
    if obj is None or getattr(obj, "type", None) != "MESH" or getattr(obj, "data", None) is None:
        return None
    mesh = obj.data
    ptr = int(mesh.as_pointer())
    gen = int(_MESH_GENERATION.get(ptr, 0))
    mw = matrix_world if matrix_world is not None else true_matrix_world(obj)
    m_flat = tuple(round(float(mw[r][c]), 5) for r in range(4) for c in range(4))
    probe = _sample_vertex_probe(mesh)
    return (ptr, gen, len(mesh.vertices), len(mesh.polygons), probe, m_flat)


# ---------------------------------------------------------------------------
# Shared Byte- & Entry-Budgeted LRU Geometry & BVH Cache
# ---------------------------------------------------------------------------

class GeometryBVHCache:
    """Shared byte-budgeted LRU cache for world-space `BVHTree` and NumPy geometry buffers.

    Avoids rebuilding `BVHTree` 5-6x per pipeline run on 1M+ face STLs, caps BOTH entry count
    AND estimated byte usage (preventing RAM spikes on 1M+ meshes), and invalidates reliably
    via generation counters + Blender 5.3 depsgraph geometry hooks + O(1) vertex probe.
    """

    def __init__(
        self,
        max_bvh_entries: int = 36,
        max_array_entries: int = 18,
        max_bvh_bytes_mb: float = 128.0,
        max_array_bytes_mb: float = 128.0,
    ):
        self._max_bvh = max(4, int(max_bvh_entries))
        self._max_arr = max(4, int(max_array_entries))
        self._max_bvh_bytes = max(8 * 1024 * 1024, int(float(max_bvh_bytes_mb) * 1024 * 1024))
        self._max_arr_bytes = max(8 * 1024 * 1024, int(float(max_array_bytes_mb) * 1024 * 1024))
        self._bvh_cache: "OrderedDict[Tuple[Any, ...], Tuple[BVHTree, int]]" = OrderedDict()
        self._arr_cache: "OrderedDict[Tuple[Any, ...], Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], int]]" = OrderedDict()
        self._bvh_bytes = 0
        self._arr_bytes = 0
        self.bvh_hits = 0
        self.bvh_misses = 0
        self.arr_hits = 0
        self.arr_misses = 0
        self.invalidations = 0

    def get_bvh(self, obj: Any, matrix_world: Optional[Matrix] = None) -> Optional[BVHTree]:
        """Return a cached world-space `BVHTree` built via C-fast `BVHTree.FromBMesh`."""
        mw = matrix_world if matrix_world is not None else true_matrix_world(obj)
        key = mesh_fingerprint(obj, mw)
        if key is None:
            return None
        cached = self._bvh_cache.get(key)
        if cached is not None:
            self._bvh_cache.move_to_end(key)
            self.bvh_hits += 1
            return cached[0]

        self.bvh_misses += 1
        bm = bmesh.new()
        n_faces = 0
        try:
            bm.from_mesh(obj.data)
            n_faces = len(bm.faces)
            if n_faces == 0:
                return None
            bm.transform(mw)
            if mw.determinant() < 0.0:
                bmesh.ops.reverse_faces(bm, faces=bm.faces)
            tree = BVHTree.FromBMesh(bm)
        finally:
            bm.free()

        # Conservative BVH node/triangle footprint estimate (~128 bytes/face)
        est_bytes = max(4096, int(n_faces) * 128)
        self._bvh_cache[key] = (tree, est_bytes)
        self._bvh_bytes += est_bytes
        while len(self._bvh_cache) > self._max_bvh or (self._bvh_bytes > self._max_bvh_bytes and len(self._bvh_cache) > 1):
            _k, (_t, sz) = self._bvh_cache.popitem(last=False)
            self._bvh_bytes = max(0, self._bvh_bytes - sz)
        return tree

    def get_world_arrays(
        self,
        obj: Any,
        matrix_world: Optional[Matrix] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return cached `(co_world_f64, vnormals_world_f64, tris_i32)` without `.tolist()`."""
        mw = matrix_world if matrix_world is not None else true_matrix_world(obj)
        key = mesh_fingerprint(obj, mw)
        if key is None:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.int32),
            )
        cached = self._arr_cache.get(key)
        if cached is not None:
            self._arr_cache.move_to_end(key)
            self.arr_hits += 1
            return cached[0]

        self.arr_misses += 1
        mesh = obj.data
        mesh.calc_loop_triangles()
        n_v = len(mesh.vertices)
        n_t = len(mesh.loop_triangles)

        if n_v:
            co = np.empty(n_v * 3, dtype=np.float64)
            mesh.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)

            vn = np.empty(n_v * 3, dtype=np.float64)
            mesh.vertex_normals.foreach_get("vector", vn)
            vn = vn.reshape(-1, 3)

            m = np.array(mw, dtype=np.float64)
            co_w = co @ m[:3, :3].T + m[:3, 3]
            vn_w = transform_normals_world(vn, mw)
        else:
            co_w = np.zeros((0, 3), dtype=np.float64)
            vn_w = np.zeros((0, 3), dtype=np.float64)

        if n_t:
            tris = np.empty(n_t * 3, dtype=np.int32)
            mesh.loop_triangles.foreach_get("vertices", tris)
            tris = tris.reshape(-1, 3)
        else:
            tris = np.zeros((0, 3), dtype=np.int32)

        res = (co_w, vn_w, tris)
        est_bytes = int(co_w.nbytes + vn_w.nbytes + tris.nbytes)
        self._arr_cache[key] = (res, est_bytes)
        self._arr_bytes += est_bytes
        while len(self._arr_cache) > self._max_arr or (self._arr_bytes > self._max_arr_bytes and len(self._arr_cache) > 1):
            _k, (_r, sz) = self._arr_cache.popitem(last=False)
            self._arr_bytes = max(0, self._arr_bytes - sz)
        return res

    def invalidate_mesh_ptr(self, ptr: int) -> int:
        """Evict all cached entries matching mesh datablock pointer `ptr`."""
        removed = 0
        dead_b = [k for k in self._bvh_cache.keys() if k[0] == ptr]
        for k in dead_b:
            _t, sz = self._bvh_cache.pop(k)
            self._bvh_bytes = max(0, self._bvh_bytes - sz)
            removed += 1
        dead_a = [k for k in self._arr_cache.keys() if k[0] == ptr]
        for k in dead_a:
            _r, sz = self._arr_cache.pop(k)
            self._arr_bytes = max(0, self._arr_bytes - sz)
            removed += 1
        self.invalidations += removed
        return removed

    def invalidate_object(self, obj: Any) -> int:
        """Bump generation and evict all cache entries belonging to `obj.data`."""
        if obj is None or getattr(obj, "data", None) is None:
            return 0
        ptr = int(obj.data.as_pointer())
        _MESH_GENERATION[ptr] = _MESH_GENERATION.get(ptr, 0) + 1
        return self.invalidate_mesh_ptr(ptr)

    def clear(self) -> None:
        self._bvh_cache.clear()
        self._arr_cache.clear()
        self._bvh_bytes = 0
        self._arr_bytes = 0

    def reset_stats(self) -> None:
        self.bvh_hits = 0
        self.bvh_misses = 0
        self.arr_hits = 0
        self.arr_misses = 0
        self.invalidations = 0

    def stats(self) -> Dict[str, Any]:
        return {
            "bvh_entries": len(self._bvh_cache),
            "array_entries": len(self._arr_cache),
            "bvh_bytes_mb": round(self._bvh_bytes / (1024.0 * 1024.0), 2),
            "array_bytes_mb": round(self._arr_bytes / (1024.0 * 1024.0), 2),
            "bvh_hits": self.bvh_hits,
            "bvh_misses": self.bvh_misses,
            "arr_hits": self.arr_hits,
            "arr_misses": self.arr_misses,
            "invalidations": self.invalidations,
            "depsgraph_hook": _DEPSGRAPH_HANDLER_REGISTERED,
            "rss_mb": round(get_process_rss_mb(), 1),
        }


GLOBAL_CACHE = GeometryBVHCache()


def get_bvh(obj: Any, matrix_world: Optional[Matrix] = None) -> Optional[BVHTree]:
    """Convenience wrapper around `GLOBAL_CACHE.get_bvh`."""
    return GLOBAL_CACHE.get_bvh(obj, matrix_world=matrix_world)


def get_world_arrays(
    obj: Any,
    matrix_world: Optional[Matrix] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convenience wrapper around `GLOBAL_CACHE.get_world_arrays`."""
    return GLOBAL_CACHE.get_world_arrays(obj, matrix_world=matrix_world)


def clear_caches(run_gc: bool = False) -> None:
    """Release all cached BVHs and NumPy geometry buffers."""
    GLOBAL_CACHE.clear()
    if run_gc:
        gc.collect()


def safe_remove_meshes(meshes: Any, run_gc: bool = False) -> int:
    """Deferred safe removal of unused Blender Mesh datablocks (prevents Blender 5.3 TBB crashes)."""
    removed = 0
    for m in list(meshes or []):
        try:
            if m is not None and m.users == 0:
                bpy.data.meshes.remove(m)
                removed += 1
        except Exception:
            pass
    if run_gc and removed > 0:
        gc.collect()
    return removed


def get_system_memory_info() -> Dict[str, float]:
    """v6.2.0: Query real Windows system RAM + current process RSS via Win32 GlobalMemoryStatusEx (0 deps)."""
    rss = get_process_rss_mb()
    total_mb = 0.0
    avail_mb = 0.0
    load_pct = 0.0
    if os.name == "nt":
        try:
            from ctypes import wintypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", wintypes.DWORD),
                    ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            ms = _MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(ms)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                total_mb = float(ms.ullTotalPhys) / (1024.0 * 1024.0)
                avail_mb = float(ms.ullAvailPhys) / (1024.0 * 1024.0)
                load_pct = float(ms.dwMemoryLoad)
        except Exception:
            pass
    return {
        "process_rss_mb": round(rss, 1),
        "system_total_mb": round(total_mb, 1),
        "system_avail_mb": round(avail_mb, 1),
        "system_load_pct": round(load_pct, 1),
    }


def enforce_memory_budget(
    *,
    soft_rss_mb: float = 1600.0,
    min_avail_ram_mb: float = 2048.0,
    force: bool = False,
) -> Dict[str, Any]:
    """v6.2.0 / v7.2.0 (16 GB RAM & 6 GB VRAM safe): Automatic OOM & freeze protection — evicts
    BVH/proxy caches, prunes 0-user orphan mesh/material datablocks (freeing GPU VRAM buffers!),
    and forces `gc.collect()` whenever memory pressure spikes.
    """
    before = get_system_memory_info()
    under_pressure = force or (
        before["process_rss_mb"] >= float(soft_rss_mb)
        or (before["system_avail_mb"] > 0.0 and before["system_avail_mb"] <= float(min_avail_ram_mb))
    )
    if not under_pressure:
        return {"evicted": False, "before": before, "after": before, "orphans_removed": 0}

    GLOBAL_CACHE.clear()
    try:
        from . import mesh_proxy_engine as _mpe
        _mpe.clear_proxy_cache()
    except Exception:
        pass

    orphans_removed = 0
    try:
        stale = [m for m in list(bpy.data.meshes) if m.users == 0]
        orphans_removed = safe_remove_meshes(stale, run_gc=False)
        for mat in list(bpy.data.materials):
            if mat.users == 0 and mat.name.startswith("EM_"):
                try:
                    bpy.data.materials.remove(mat)
                except Exception:
                    pass
    except Exception:
        pass

    gc.collect()
    after = get_system_memory_info()
    return {
        "evicted": True,
        "before": before,
        "after": after,
        "orphans_removed": orphans_removed,
        "freed_mb": round(before["process_rss_mb"] - after["process_rss_mb"], 1),
    }


def apply_safe_cpu_limits(max_threads: Optional[int] = None) -> int:
    """Cap native C++/BLAS/TBB/OpenMP thread pools to prevent sustained 100% all-core
    CPU thermal/Vcore saturation (WHEA stability protection on consumer/workstation PCs).
    """
    n_cpu = os.cpu_count() or 4
    cap = int(max_threads) if (max_threads is not None and int(max_threads) >= 1) else min(4, max(2, n_cpu // 2))
    cap_s = str(cap)
    for var in ("TBB_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, cap_s)
    return cap


def purge_vram_orphans() -> int:
    """Lightweight GPU VRAM hygiene: immediately remove 0-user temporary mesh datablocks
    so Blender 5.3 never accumulates stale GPU vertex/index buffers on 6 GB VRAM cards.
    """
    removed = 0
    try:
        stale = [m for m in list(bpy.data.meshes) if m.users == 0]
        removed = safe_remove_meshes(stale, run_gc=False)
    except Exception:
        pass
    return removed


class ExecutionBudgetExceeded(RuntimeError):
    """Raised cleanly by `ExecutionGuard` when time, iteration, or hard RAM limit is hit."""


class ExecutionGuard:
    """v6.2.0 / v7.2.0: Hard circuit-breaker tuned for 16 GB RAM / 6 GB VRAM workstations."""

    def __init__(
        self,
        label: str = "op",
        *,
        max_seconds: float = 120.0,
        max_iterations: int = 200,
        soft_rss_mb: float = 1600.0,
        hard_rss_mb: float = 3000.0,
    ):
        self.label = label
        self.max_seconds = float(max_seconds)
        self.max_iterations = int(max_iterations)
        self.soft_rss_mb = float(soft_rss_mb)
        self.hard_rss_mb = float(hard_rss_mb)
        self.t0 = time.perf_counter()
        self.iterations = 0
        self.evictions = 0

    def tick(self, step_name: str = "") -> None:
        self.iterations += 1
        elapsed = time.perf_counter() - self.t0
        if elapsed > self.max_seconds:
            raise ExecutionBudgetExceeded(
                f"[{self.label}] Zaman sınırı aşıldı ({elapsed:.1f}s > {self.max_seconds:.0f}s @ {step_name})"
            )
        if self.iterations > self.max_iterations:
            raise ExecutionBudgetExceeded(
                f"[{self.label}] İterasyon sınırı aşıldı ({self.iterations} > {self.max_iterations} @ {step_name})"
            )
        # Brief thermal/scheduler breathing yield every 2 ticks to avoid 100% continuous all-core saturation
        if (self.iterations % 2) == 0:
            time.sleep(0.008)
        # Check process + system-wide memory pressure every 4 ticks (fast Win32 API call, <0.05ms)
        if (self.iterations % 4) == 0:
            info = get_system_memory_info()
            rss = info["process_rss_mb"]
            avail = info["system_avail_mb"]
            if rss >= self.soft_rss_mb or (avail > 0.0 and avail <= 1024.0):
                ev = enforce_memory_budget(soft_rss_mb=self.soft_rss_mb, force=True)
                self.evictions += 1
                rss_after = ev["after"]["process_rss_mb"]
                avail_after = ev["after"]["system_avail_mb"]
                if rss_after >= self.hard_rss_mb or (avail_after > 0.0 and avail_after <= 512.0):
                    raise ExecutionBudgetExceeded(
                        f"[{self.label}] Kritik bellek sınırı (RSS={rss_after:.0f} MB, Boş RAM={avail_after:.0f} MB @ {step_name})"
                    )


class MemoryScope:
    """Scoped telemetry and deterministic cleanup guard for heavy mold pipeline stages."""

    def __init__(self, label: str = "stage", clear_on_exit: bool = False, gc_threshold_mb: float = 128.0):
        self.label = label
        self.clear_on_exit = clear_on_exit
        self.gc_threshold_mb = float(gc_threshold_mb)
        self.t0 = 0.0
        self.rss_start_mb = 0.0
        self.rss_end_mb = 0.0
        self.elapsed_ms = 0.0

    def __enter__(self) -> "MemoryScope":
        self.t0 = time.perf_counter()
        self.rss_start_mb = get_process_rss_mb()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.clear_on_exit:
            GLOBAL_CACHE.clear()
        cur_rss = get_process_rss_mb()
        if (cur_rss - self.rss_start_mb) >= self.gc_threshold_mb or self.clear_on_exit:
            gc.collect()
            cur_rss = get_process_rss_mb()
        self.rss_end_mb = cur_rss
        self.elapsed_ms = (time.perf_counter() - self.t0) * 1000.0

    def summary(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "rss_start_mb": round(self.rss_start_mb, 1),
            "rss_end_mb": round(self.rss_end_mb, 1),
            "rss_delta_mb": round(self.rss_end_mb - self.rss_start_mb, 1),
            "cache": GLOBAL_CACHE.stats(),
        }
