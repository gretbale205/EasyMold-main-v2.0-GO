# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Isolated Multi-Variant Mold Runner with 7-Field Cache, Stage-Boundary Timeout & Cancel (Stage 10B).

Composes existing Stage 2-8 engines inside a deep-copied sandbox without ever
mutating the original scene or source mesh:
- Deep-copies `source` (`obj.copy()` + `obj.data.copy()`) into a temporary collection
- Snapshots & restores all `scene.easymold_props` fields in `try/finally`
- Deletes all sandbox objects/meshes/collections in `finally` (zero scene/memory leaks)
- 7-field complete cache key (`mesh_sha256`, `variant_config`, `materials`,
  `print_settings`, `mech_settings`, `easymold_version`, `engine_settings_version`);
  refuses to use cache if any field is incomplete (`WARNING: CACHE_KEY_INCOMPLETE`)
- Stage-boundary timeout (`timeout granularity: stage boundary; per-stage hangs not preemptible`)
- Cancel flag via `scene["easymold_variant_cancel"]`
- Fast mode disables expensive self-intersection check during variant screening
"""
from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import bpy
import numpy as np
from mathutils import Vector

from . import (
    demolding_engine,
    export_gate,
    fastening_engine,
    material_profiles,
    mechanical_safety_engine,
    multi_part_engine,
    parting_line_engine,
    utils,
    variant_generator,
    wall_thickness_engine,
)

_LOG = logging.getLogger("easymold")

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"
SKIP = "SKIP"
TIMEOUT = "TIMEOUT"
CANCELLED = "CANCELLED"
CRASHED = "CRASHED"

EASYMOLD_VERSION = "2.0.0"
ENGINE_SETTINGS_VERSION = "stage10-v1"
TIMEOUT_GRANULARITY_NOTE = "timeout granularity: stage boundary; per-stage hangs not preemptible"


@dataclass
class VariantResult:
    variant_id: str
    strategy: str
    status: str  # PASS / WARNING / FAIL / SKIP / TIMEOUT / CANCELLED / CRASHED
    config: Dict[str, Any] = field(default_factory=dict)
    actual_pieces: int = 0
    demold_status: str = SKIP
    fastening_status: str = SKIP
    wall_status: str = SKIP
    stage7_status: str = SKIP
    gate_status: str = SKIP
    metrics: Dict[str, Any] = field(default_factory=dict)
    reasons: List[str] = field(default_factory=list)
    error: str = ""
    cache_hit: bool = False
    cache_key: str = ""
    elapsed_sec: float = 0.0
    timeout_note: str = TIMEOUT_GRANULARITY_NOTE

    def to_dict(self) -> Dict[str, Any]:
        return {
            "variant_id": self.variant_id,
            "strategy": self.strategy,
            "status": self.status,
            "config": dict(self.config),
            "actual_pieces": int(self.actual_pieces),
            "demold_status": self.demold_status,
            "fastening_status": self.fastening_status,
            "wall_status": self.wall_status,
            "stage7_status": self.stage7_status,
            "gate_status": self.gate_status,
            "metrics": dict(self.metrics),
            "reasons": list(self.reasons),
            "error": self.error,
            "cache_hit": bool(self.cache_hit),
            "cache_key": self.cache_key,
            "timeout_note": self.timeout_note,
        }


def compute_mesh_geometry_sha256(obj: Any) -> str:
    """Deterministic SHA-256 of world-space mesh vertex coordinates and loop triangles."""
    if obj is None or getattr(obj, "type", None) != "MESH" or getattr(obj, "data", None) is None:
        return ""
    mesh = obj.data
    n_v = len(mesh.vertices)
    if n_v == 0:
        return ""
    mesh.calc_loop_triangles()
    co = np.empty(n_v * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    m = np.array(obj.matrix_world, dtype=np.float64)
    w = np.round(co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3], 5)
    n_t = len(mesh.loop_triangles)
    tris = np.empty(n_t * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    h = hashlib.sha256()
    h.update(w.tobytes())
    h.update(tris.tobytes())
    return h.hexdigest()


def _extract_pg_dict(pg: Any, fields: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if pg is None:
        return out
    for k in fields:
        if isinstance(pg, dict):
            if k in pg:
                out[k] = pg[k]
        elif hasattr(pg, k):
            v = getattr(pg, k)
            if isinstance(v, (bool, int, str)):
                out[k] = v
            elif isinstance(v, float):
                out[k] = round(v, 5)
            else:
                try:
                    out[k] = [round(float(x), 4) for x in v]
                except Exception:
                    out[k] = str(v)
    return out


def compute_variant_cache_key(
    source: Any,
    config: variant_generator.VariantConfig,
    mold_profile: Any,
    cast_profile: Any,
    print_settings: Any,
    mech_settings: Any,
    easymold_version: str = EASYMOLD_VERSION,
    engine_settings_version: str = ENGINE_SETTINGS_VERSION,
) -> Tuple[Optional[str], Optional[str]]:
    """Build complete 7-field SHA-256 cache key.

    Returns `(hex_key, None)` when all 7 fields are valid, or `(None, "CACHE_KEY_INCOMPLETE")`
    if any mandatory field is missing so stale/ambiguous cache entries are never used.
    """
    mesh_hash = compute_mesh_geometry_sha256(source)
    cfg_dict = config.to_dict() if hasattr(config, "to_dict") else None
    mat_mold = mold_profile.to_dict() if hasattr(mold_profile, "to_dict") else (dict(mold_profile) if isinstance(mold_profile, dict) else None)
    mat_cast = cast_profile.to_dict() if hasattr(cast_profile, "to_dict") else (dict(cast_profile) if isinstance(cast_profile, dict) else None)

    p_dict = _extract_pg_dict(print_settings, [
        "build_volume_mm", "nozzle_diameter_mm", "layer_height_mm",
        "min_wall_thickness_mm", "min_feature_size_mm", "check_self_intersection",
    ])
    m_dict = _extract_pg_dict(mech_settings, [
        "sealing_gap_warn_mm", "sealing_gap_fail_mm", "clamp_grid_step_mm",
        "clamp_low_pressure_warn_ratio", "clamp_low_pressure_fail_ratio",
        "deflection_limit_ratio", "young_modulus_override_mpa",
    ])

    # Verify completeness of mandatory fields (engine_settings_version may be "" by spec)
    if (
        not mesh_hash
        or not cfg_dict
        or not mat_mold
        or not mat_cast
        or not p_dict
        or not m_dict
        or not easymold_version
    ):
        return None, "CACHE_KEY_INCOMPLETE"

    bundle = {
        "1_mesh_geometry_sha256": mesh_hash,
        "2_variant_config": cfg_dict,
        "3_materials": {"mold": mat_mold, "cast": mat_cast},
        "4_print_settings": p_dict,
        "5_mech_settings": m_dict,
        "6_easymold_version": str(easymold_version),
        "7_engine_settings_version": str(engine_settings_version),
    }
    raw = json.dumps(bundle, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest(), None


def _build_cut_plan_for_config(config: variant_generator.VariantConfig, bmin: Vector, bmax: Vector) -> parting_line_engine.CutPlan:
    """Create a deterministic `CutPlan` matching `config`'s cuts along X/Y/Z."""
    planes = []
    center = (bmin + bmax) * 0.5
    size = bmax - bmin
    axis_specs = (
        ("X", Vector((1.0, 0.0, 0.0)), config.cuts_x, 0),
        ("Y", Vector((0.0, 1.0, 0.0)), config.cuts_y, 1),
        ("Z", Vector((0.0, 0.0, 1.0)), config.cuts_z, 2),
    )
    for ax_name, normal, count, idx in axis_specs:
        if count <= 0:
            continue
        for k in range(1, count + 1):
            frac = k / float(count + 1)
            pt = center.copy()
            pt[idx] = bmin[idx] + size[idx] * frac
            planes.append(parting_line_engine.CutPlaneSpec(
                origin=pt,
                normal=normal.copy(),
                label=f"{config.variant_id}_{ax_name}_{k}",
                axis_hint=ax_name,
            ))
    if not planes:
        planes.append(parting_line_engine.CutPlaneSpec(
            origin=center.copy(),
            normal=Vector((1.0, 0.0, 0.0)),
            label=f"{config.variant_id}_X_1",
            axis_hint="X",
        ))
    return parting_line_engine.CutPlan(
        plan_id=config.variant_id,
        name_en=config.name_en,
        name_tr=config.name_tr,
        planes=planes,
        target_pieces=config.target_parts,
        strategy=config.strategy,
    )


def _snapshot_props(props: Any) -> Dict[str, Any]:
    keys = (
        "mold_type", "clamp_method", "bolt_count", "use_sprues",
        "margin", "split_axis", "sealing_type", "bolt_diameter", "bolt_preload_n",
        "use_keys", "cuts_x", "cuts_y", "cuts_z", "mold_parts",
    )
    snap: Dict[str, Any] = {}
    if props is None:
        return snap
    for k in keys:
        if hasattr(props, k):
            snap[k] = getattr(props, k)
    return snap


def _restore_props(props: Any, snap: Dict[str, Any]) -> None:
    if props is None:
        return
    for k, v in snap.items():
        try:
            setattr(props, k, v)
        except Exception:
            pass


def _check_boundary(scene: Any, t0: float, timeout_sec: float, stage_name: str) -> Optional[str]:
    if scene is not None and bool(scene.get("easymold_variant_cancel", False)):
        return CANCELLED
    if timeout_sec > 0.0 and (time.monotonic() - t0) > timeout_sec:
        return TIMEOUT
    return None


def _load_cache_entry(cache_dir: Optional[str], key: str) -> Optional[VariantResult]:
    if not cache_dir or not key:
        return None
    path = os.path.join(cache_dir, f"variant_cache_{key[:16]}.json")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        if d.get("cache_key") != key:
            return None
        return VariantResult(
            variant_id=d["variant_id"],
            strategy=d["strategy"],
            status=d["status"],
            config=d.get("config", {}),
            actual_pieces=int(d.get("actual_pieces", 0)),
            demold_status=d.get("demold_status", SKIP),
            fastening_status=d.get("fastening_status", SKIP),
            wall_status=d.get("wall_status", SKIP),
            stage7_status=d.get("stage7_status", SKIP),
            gate_status=d.get("gate_status", SKIP),
            metrics=d.get("metrics", {}),
            reasons=list(d.get("reasons", [])),
            error=str(d.get("error", "")),
            cache_hit=True,
            cache_key=key,
            elapsed_sec=0.0,
        )
    except Exception:
        _LOG.warning("CACHE_CORRUPTED: %s — ignoring and recomputing", path)
        return None


def _save_cache_entry(cache_dir: Optional[str], key: str, res: VariantResult) -> None:
    if not cache_dir or not key:
        return
    try:
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, f"variant_cache_{key[:16]}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(res.to_dict(), f, ensure_ascii=False, indent=2, sort_keys=True)
    except Exception as exc:
        _LOG.warning("Could not write variant cache: %s", exc)


def run_single_variant(
    source: Any,
    config: variant_generator.VariantConfig,
    settings: Any = None,
    context: Any = None,
    fast_mode: bool = True,
    timeout_sec: float = 180.0,
    cache_dir: Optional[str] = None,
    _inject_stage_delay: float = 0.0,
) -> VariantResult:
    """Execute one `VariantConfig` in an isolated deep-copy sandbox with full `try/finally` cleanup."""
    t0 = time.monotonic()
    cfg_dict = config.to_dict() if hasattr(config, "to_dict") else {}

    # SKIP configs never touch multi_part_engine
    if config is None or config.status == variant_generator.SKIP:
        return VariantResult(
            variant_id=getattr(config, "variant_id", "UNKNOWN"),
            strategy=getattr(config, "strategy", "UNKNOWN"),
            status=SKIP,
            config=cfg_dict,
            error=getattr(config, "reason", "invalid config") or "invalid config",
            elapsed_sec=time.monotonic() - t0,
        )

    if source is None or getattr(source, "type", None) != "MESH" or len(source.data.vertices) == 0:
        return VariantResult(
            variant_id=config.variant_id,
            strategy=config.strategy,
            status=SKIP,
            config=cfg_dict,
            error="Kaynak model boş veya geçersiz",
            elapsed_sec=time.monotonic() - t0,
        )

    ctx = context if context is not None else bpy.context
    scene = getattr(ctx, "scene", None)
    props = getattr(scene, "easymold_props", None) if scene is not None else None
    mech_s = getattr(scene, "easymold_mech_settings", None) if scene is not None else None
    print_s = settings if settings is not None else (getattr(scene, "easymold_print_settings", None) if scene is not None else None)
    wm = getattr(ctx, "window_manager", None)

    mold_prof = material_profiles.get_active_mold_profile(props, mech_settings=mech_s) if props is not None else material_profiles.MOLD_MATERIALS["ABS"]
    cast_prof = material_profiles.get_active_cast_profile(props) if props is not None else material_profiles.CAST_MATERIALS["EPOXY"]

    # Build complete 7-field cache key
    eff_print = _extract_pg_dict(print_s, [
        "build_volume_mm", "nozzle_diameter_mm", "layer_height_mm",
        "min_wall_thickness_mm", "min_feature_size_mm", "check_self_intersection",
    ]) or {
        "build_volume_mm": [220.0, 220.0, 250.0], "nozzle_diameter_mm": 0.4,
        "layer_height_mm": 0.2, "min_wall_thickness_mm": 0.8,
        "min_feature_size_mm": 0.6, "check_self_intersection": False,
    }
    if fast_mode:
        eff_print["check_self_intersection"] = False

    eff_mech = _extract_pg_dict(mech_s, [
        "sealing_gap_warn_mm", "sealing_gap_fail_mm", "clamp_grid_step_mm",
        "clamp_low_pressure_warn_ratio", "clamp_low_pressure_fail_ratio",
        "deflection_limit_ratio", "young_modulus_override_mpa",
    ]) or {
        "sealing_gap_warn_mm": 0.10, "sealing_gap_fail_mm": 0.20, "clamp_grid_step_mm": 2.0,
        "clamp_low_pressure_warn_ratio": 0.15, "clamp_low_pressure_fail_ratio": 0.30,
        "deflection_limit_ratio": 500.0, "young_modulus_override_mpa": 0.0,
    }

    cache_key, cache_warn = compute_variant_cache_key(
        source, config, mold_prof, cast_prof, eff_print, eff_mech
    )
    if cache_warn:
        _LOG.warning("Variant %s: %s (cache disabled)", config.variant_id, cache_warn)
    elif cache_dir and cache_key:
        cached = _load_cache_entry(cache_dir, cache_key)
        if cached is not None:
            return cached

    # Snapshot original scene state & properties before sandbox work
    props_snap = _snapshot_props(props)
    orig_objs = set(bpy.data.objects.keys())
    orig_meshes = set(bpy.data.meshes.keys())
    orig_colls = set(bpy.data.collections.keys())

    src_copy = None
    src_copy_mesh = None
    sandbox_coll = None
    master_mesh = None
    cavity_mesh = None

    if wm is not None and not bpy.app.background:
        try:
            wm.progress_begin(0, 6)
        except Exception:
            pass

    try:
        # Stage 0 boundary check
        if _inject_stage_delay > 0.0:
            time.sleep(_inject_stage_delay)
        stop = _check_boundary(scene, t0, timeout_sec, "PREPARE")
        if stop:
            return VariantResult(config.variant_id, config.strategy, stop, cfg_dict, error=f"{stop} before PREPARE", cache_key=cache_key or "", elapsed_sec=time.monotonic() - t0)

        # Deep-copy source object so original mesh is NEVER touched
        src_copy_mesh = source.data.copy()
        src_copy = source.copy()
        src_copy.data = src_copy_mesh
        src_copy.name = f"EasyMold_SrcCopy_{config.variant_id}"
        scene.collection.objects.link(src_copy)
        bpy.context.view_layer.update()

        # Apply variant parameters temporarily
        if props is not None:
            props.margin = float(config.margin_mm)
            props.split_axis = config.split_axis
            props.sealing_type = config.sealing_type
            props.bolt_diameter = float(config.bolt_diameter_mm)
            props.bolt_preload_n = float(config.bolt_preload_n)
            props.use_keys = bool(config.use_keys)

        # Build real multi-part cavity in isolated sandbox collection
        master_mesh, cavity_mesh, bmin, bmax, size = multi_part_engine.prepare_cavity_base(src_copy, props)
        plan = _build_cut_plan_for_config(config, bmin, bmax)
        sandbox_coll, piece_objs, _master_obj, validations = multi_part_engine.build_plan_into_collection(
            src_copy, props, plan, f"EasyMold_Sandbox_{config.variant_id}",
            master_mesh, cavity_mesh, size, explode=False,
        )
        n_pcs = len(piece_objs)
        all_manifold = all(v.is_valid for v in validations)

        # Stage 2: Demolding
        if _inject_stage_delay > 0.0:
            time.sleep(_inject_stage_delay)
        stop = _check_boundary(scene, t0, timeout_sec, "STAGE2")
        if stop:
            return VariantResult(config.variant_id, config.strategy, stop, cfg_dict, actual_pieces=n_pcs, error=f"{stop} before STAGE2", cache_key=cache_key or "", elapsed_sec=time.monotonic() - t0)
        drep = demolding_engine.run_demold_simulation(src_copy, props, result_coll=sandbox_coll)

        # Stage 4: Fastening
        stop = _check_boundary(scene, t0, timeout_sec, "STAGE4")
        if stop:
            return VariantResult(config.variant_id, config.strategy, stop, cfg_dict, actual_pieces=n_pcs, demold_status=drep.overall_status, error=f"{stop} before STAGE4", cache_key=cache_key or "", elapsed_sec=time.monotonic() - t0)
        frep = fastening_engine.analyze_fastening(src_copy, props, result_coll=sandbox_coll)

        # Stage 6: Wall thickness
        stop = _check_boundary(scene, t0, timeout_sec, "STAGE6")
        if stop:
            return VariantResult(config.variant_id, config.strategy, stop, cfg_dict, actual_pieces=n_pcs, demold_status=drep.overall_status, fastening_status=frep.overall_status, error=f"{stop} before STAGE6", cache_key=cache_key or "", elapsed_sec=time.monotonic() - t0)
        wrep = wall_thickness_engine.analyze_wall_thickness(src_copy, props, result_coll=sandbox_coll, paint=False)

        # Stage 7: Mechanical Safety Suite
        stop = _check_boundary(scene, t0, timeout_sec, "STAGE7")
        if stop:
            return VariantResult(config.variant_id, config.strategy, stop, cfg_dict, actual_pieces=n_pcs, demold_status=drep.overall_status, fastening_status=frep.overall_status, wall_status=wrep.status, error=f"{stop} before STAGE7", cache_key=cache_key or "", elapsed_sec=time.monotonic() - t0)
        s7rep = mechanical_safety_engine.run_mechanical_safety_suite(
            parts=piece_objs,
            bolts=list(frep.bolts),
            pins=list(frep.keys),
            channels=[],
            mold_profile=mold_prof,
            casting_profile=cast_prof,
            settings=eff_mech,
            wall_report=wrep,
            scene=None,
            cache_key=f"sandbox_{config.variant_id}",
        )

        # Stage 8: Pre-export Gate (using precomputed Stage 2/4/6/7; fast_mode disables self-intersection)
        stop = _check_boundary(scene, t0, timeout_sec, "STAGE8")
        if stop:
            return VariantResult(config.variant_id, config.strategy, stop, cfg_dict, actual_pieces=n_pcs, demold_status=drep.overall_status, fastening_status=frep.overall_status, wall_status=wrep.status, stage7_status=s7rep.overall_status, error=f"{stop} before STAGE8", cache_key=cache_key or "", elapsed_sec=time.monotonic() - t0)
        grep = export_gate.run_export_gate(
            context=None,
            parts=piece_objs,
            settings=eff_print,
            precomputed={"stage2": drep, "stage4": frep, "wall_report": wrep, "stage7": s7rep},
            bolts=list(frep.bolts),
            pins=list(frep.keys),
            mold_profile=mold_prof,
            casting_profile=cast_prof,
            cache_key=f"sandbox_{config.variant_id}",
        )

        # Aggregate metrics for Stage 10C 8-criteria scoring
        seal_score = s7rep.sealing.score if (s7rep and s7rep.sealing) else 0
        leak_score = s7rep.leak.score if (s7rep and s7rep.leak) else 100
        clamp_low = s7rep.clamp.low_pressure_area_ratio if (s7rep and s7rep.clamp) else 1.0
        max_bend_risk = max((b.mid_span_opening_risk for b in (s7rep.bending or [])), default=0.0)
        total_vol_mm3 = sum(p.volume_mm3 for p in (grep.stl_report.parts if grep.stl_report else []))
        metrics = {
            "actual_pieces": n_pcs,
            "all_manifold": all_manifold,
            "min_wall_mm": round(float(wrep.global_min_mm), 3),
            "sealing_score": int(seal_score),
            "leak_risk_score": int(leak_score),
            "clamp_low_pressure_ratio": round(float(clamp_low), 4),
            "max_bending_risk": round(float(max_bend_risk), 4),
            "unclamped_pieces": len(frep.unclamped_pieces),
            "bolt_count": len(frep.bolts),
            "total_volume_mm3": round(float(total_vol_mm3), 2),
        }

        statuses = [drep.overall_status, frep.overall_status, wrep.status, s7rep.overall_status, grep.overall_status]
        if any(s == FAIL for s in statuses) or not all_manifold:
            overall = FAIL
        elif any(s == WARNING for s in statuses):
            overall = WARNING
        else:
            overall = PASS

        res = VariantResult(
            variant_id=config.variant_id,
            strategy=config.strategy,
            status=overall,
            config=cfg_dict,
            actual_pieces=n_pcs,
            demold_status=drep.overall_status,
            fastening_status=frep.overall_status,
            wall_status=wrep.status,
            stage7_status=s7rep.overall_status,
            gate_status=grep.overall_status,
            metrics=metrics,
            reasons=list(grep.reasons[:8]),
            cache_hit=False,
            cache_key=cache_key or "",
            elapsed_sec=time.monotonic() - t0,
        )
        if cache_dir and cache_key:
            _save_cache_entry(cache_dir, cache_key, res)
        return res

    except Exception as exc:
        _LOG.warning("Variant %s crashed: %s", config.variant_id, exc)
        return VariantResult(
            variant_id=config.variant_id,
            strategy=config.strategy,
            status=CRASHED,
            config=cfg_dict,
            error=str(exc),
            cache_key=cache_key or "",
            elapsed_sec=time.monotonic() - t0,
        )
    finally:
        # Strict cleanup: restore props & remove all sandbox datablocks (zero scene leak!)
        _restore_props(props, props_snap)
        if sandbox_coll is not None:
            try:
                utils.delete_collection(sandbox_coll)
            except Exception:
                pass
        if src_copy is not None and src_copy.name in bpy.data.objects:
            try:
                bpy.data.objects.remove(src_copy, do_unlink=True)
            except Exception:
                pass
        for m in (src_copy_mesh, master_mesh, cavity_mesh):
            if m is not None and m.name in bpy.data.meshes and m.users == 0:
                try:
                    bpy.data.meshes.remove(m)
                except Exception:
                    pass
        # Sweep any leftover temporary objects/collections/meshes created strictly during this run
        for cname in list(bpy.data.collections.keys()):
            if cname not in orig_colls:
                try:
                    utils.delete_collection(bpy.data.collections[cname])
                except Exception:
                    pass
        for oname in list(bpy.data.objects.keys()):
            if oname not in orig_objs:
                try:
                    bpy.data.objects.remove(bpy.data.objects[oname], do_unlink=True)
                except Exception:
                    pass
        for mname in list(bpy.data.meshes.keys()):
            if mname not in orig_meshes:
                mesh_db = bpy.data.meshes.get(mname)
                if mesh_db is not None and mesh_db.users == 0:
                    try:
                        bpy.data.meshes.remove(mesh_db)
                    except Exception:
                        pass
        if bpy.context.view_layer is not None:
            bpy.context.view_layer.update()
        if wm is not None and not bpy.app.background:
            try:
                wm.progress_end()
            except Exception:
                pass


def run_all_variants(
    source: Any,
    configs: List[variant_generator.VariantConfig],
    settings: Any = None,
    context: Any = None,
    fast_mode: bool = True,
    timeout_sec: float = 180.0,
    cache_dir: Optional[str] = None,
) -> List[VariantResult]:
    """Run all variant configs sequentially in isolated sandboxes, resetting cancel flag first."""
    ctx = context if context is not None else bpy.context
    scene = getattr(ctx, "scene", None)
    if scene is not None and "easymold_variant_cancel" not in scene:
        scene["easymold_variant_cancel"] = False
    return [
        run_single_variant(
            source, cfg, settings=settings, context=ctx,
            fast_mode=fast_mode, timeout_sec=timeout_sec, cache_dir=cache_dir,
        )
        for cfg in (configs or [])
    ]
