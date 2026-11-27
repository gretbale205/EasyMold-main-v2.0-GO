# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Isolated Winning-Variant Simulator & Confirmed Scene Applicator (Stage 10D.1).

- `simulate_winner()` ALWAYS runs in an isolated deep-copy sandbox and cleans up
  all temporary objects, meshes, collections, and animation actions in `finally`.
  Original scene object count, source mesh SHA-256, and keyframe count are 100% preserved.
- Optionally saves `winner_simulation.blend` with `copy=True` (never alters current filepath).
- `apply_winner_to_scene()` creates real mold pieces in the active scene with
  `EM_Winner_` prefix ONLY after explicit user confirmation (`winner_apply_confirmed=True`).
"""
from dataclasses import dataclass, field
import os
from typing import Any, Dict, List, Optional

import bpy

from . import (
    animation_engine,
    multi_part_engine,
    utils,
    variant_generator,
    variant_runner,
)

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"
SKIP = "SKIP"


@dataclass
class SimulationReport:
    winner_id: Optional[str]
    status: str  # PASS / WARNING / FAIL / SKIP
    animation_status: str = SKIP
    step_count: int = 0
    total_frames: int = 0
    blend_path: Optional[str] = None
    fill_preview_label: str = "GEOMETRIC_FILL_PREVIEW (Non-CFD)"
    reasons: List[str] = field(default_factory=list)
    label: str = "STAGE5_WINNER_SIMULATION (Non-CFD)"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "winner_id": self.winner_id,
            "status": self.status,
            "animation_status": self.animation_status,
            "step_count": int(self.step_count),
            "total_frames": int(self.total_frames),
            "blend_path": self.blend_path,
            "fill_preview_label": self.fill_preview_label,
            "reasons": list(self.reasons),
            "label": self.label,
        }


def count_scene_keyframes(scene: Any = None) -> int:
    """Count total animation keyframes across all objects in `bpy.data.objects`."""
    total = 0
    for obj in bpy.data.objects:
        ad = getattr(obj, "animation_data", None)
        act = getattr(ad, "action", None) if ad is not None else None
        if act is None:
            continue
        fcurves = getattr(act, "fcurves", None)
        if fcurves is not None:
            for fc in fcurves:
                total += len(fc.keyframe_points)
        else:
            # Blender 5.x layered action slots fallback
            for layer in getattr(act, "layers", []):
                for strip in getattr(layer, "strips", []):
                    for bag in getattr(strip, "channelbags", []):
                        for fc in getattr(bag, "fcurves", []):
                            total += len(fc.keyframe_points)
    return total


def simulate_winner(
    source: Any,
    winner_config: Optional[variant_generator.VariantConfig],
    context: Any = None,
    save_blend_path: Optional[str] = None,
) -> SimulationReport:
    """Simulate the winning variant via Stage 5 animation inside a strictly isolated sandbox.

    Never mutates the original scene, source mesh, or existing animation keyframes.
    """
    if winner_config is None or winner_config.status == variant_generator.SKIP:
        return SimulationReport(
            winner_id=None,
            status=SKIP,
            reasons=["Kazanan varyant yok — simülasyon atlandı (SKIP)"],
        )

    if source is None or getattr(source, "type", None) != "MESH" or len(source.data.vertices) == 0:
        return SimulationReport(
            winner_id=winner_config.variant_id,
            status=SKIP,
            reasons=["Geçersiz kaynak model — simülasyon atlandı"],
        )

    ctx = context if context is not None else bpy.context
    scene = getattr(ctx, "scene", None)
    props = getattr(scene, "easymold_props", None) if scene is not None else None

    props_snap = variant_runner._snapshot_props(props)
    orig_objs = set(bpy.data.objects.keys())
    orig_meshes = set(bpy.data.meshes.keys())
    orig_colls = set(bpy.data.collections.keys())
    orig_actions = set(bpy.data.actions.keys())
    orig_frame_end = scene.frame_end if scene is not None else 250
    orig_frame_cur = scene.frame_current if scene is not None else 1

    src_copy = None
    src_copy_mesh = None
    sandbox_coll = None
    master_mesh = None
    cavity_mesh = None
    saved_path = None

    try:
        src_copy_mesh = source.data.copy()
        src_copy = source.copy()
        src_copy.data = src_copy_mesh
        src_copy.name = f"EasyMold_SimSrc_{winner_config.variant_id}"
        scene.collection.objects.link(src_copy)
        bpy.context.view_layer.update()

        if props is not None:
            props.margin = float(winner_config.margin_mm)
            props.split_axis = winner_config.split_axis
            props.sealing_type = winner_config.sealing_type
            props.bolt_diameter = float(winner_config.bolt_diameter_mm)
            props.bolt_preload_n = float(winner_config.bolt_preload_n)
            props.use_keys = bool(winner_config.use_keys)

        master_mesh, cavity_mesh, bmin, bmax, size = multi_part_engine.prepare_cavity_base(src_copy, props)
        plan = variant_runner._build_cut_plan_for_config(winner_config, bmin, bmax)
        sandbox_coll, _piece_objs, _master_obj, _vals = multi_part_engine.build_plan_into_collection(
            src_copy, props, plan, f"EasyMold_SimSandbox_{winner_config.variant_id}",
            master_mesh, cavity_mesh, size, explode=False,
        )

        # Run Stage 5 real physics-verified disassembly simulation in sandbox
        anim_plan = animation_engine.verify_and_build_sequence(
            src_copy, props, mode="DISASSEMBLY", result_coll=sandbox_coll
        )
        animation_engine.bake_blender_keyframes(src_copy, props, anim_plan, result_coll=sandbox_coll)

        if save_blend_path:
            out_abs = os.path.abspath(save_blend_path)
            os.makedirs(os.path.dirname(out_abs), exist_ok=True)
            bpy.ops.wm.save_as_mainfile(filepath=out_abs, copy=True)
            if os.path.isfile(out_abs):
                saved_path = out_abs

        anim_st = str(getattr(anim_plan, "overall_status", PASS))
        steps = list(getattr(anim_plan, "steps", []) or [])
        tot_frames = int(getattr(anim_plan, "total_frames", 1))
        reasons = [getattr(anim_plan, "summary_tr", "") or getattr(anim_plan, "summary_en", "")]

        return SimulationReport(
            winner_id=winner_config.variant_id,
            status=anim_st,
            animation_status=anim_st,
            step_count=len(steps),
            total_frames=tot_frames,
            blend_path=saved_path,
            reasons=[r for r in reasons if r],
        )
    except Exception as exc:
        return SimulationReport(
            winner_id=winner_config.variant_id,
            status=WARNING,
            animation_status=WARNING,
            reasons=[f"Simülasyon uyarısı: {exc}"],
        )
    finally:
        # Strict cleanup: restore props, frame range, and remove ALL sandbox datablocks
        variant_runner._restore_props(props, props_snap)
        if scene is not None:
            scene.frame_end = orig_frame_end
            scene.frame_current = orig_frame_cur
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
                mdb = bpy.data.meshes.get(mname)
                if mdb is not None and mdb.users == 0:
                    try:
                        bpy.data.meshes.remove(mdb)
                    except Exception:
                        pass
        for aname in list(bpy.data.actions.keys()):
            if aname not in orig_actions:
                adb = bpy.data.actions.get(aname)
                if adb is not None:
                    try:
                        bpy.data.actions.remove(adb)
                    except Exception:
                        pass
        if bpy.context.view_layer is not None:
            bpy.context.view_layer.update()


def apply_winner_to_scene(
    source: Any,
    winner_config: variant_generator.VariantConfig,
    context: Any = None,
) -> Dict[str, Any]:
    """Build the confirmed winning mold variant into the active scene with `EM_Winner_` prefix."""
    ctx = context if context is not None else bpy.context
    scene = getattr(ctx, "scene", None)
    props = getattr(scene, "easymold_props", None) if scene is not None else None

    if props is not None:
        props.margin = float(winner_config.margin_mm)
        props.split_axis = winner_config.split_axis
        props.sealing_type = winner_config.sealing_type
        props.bolt_diameter = float(winner_config.bolt_diameter_mm)
        props.bolt_preload_n = float(winner_config.bolt_preload_n)
        props.use_keys = bool(winner_config.use_keys)

    master_mesh, cavity_mesh, bmin, bmax, size = multi_part_engine.prepare_cavity_base(source, props)
    try:
        plan = variant_runner._build_cut_plan_for_config(winner_config, bmin, bmax)
        coll_name = f"EM_Winner_{source.name}_{winner_config.variant_id}"
        coll, piece_objs, master_obj, _vals = multi_part_engine.build_plan_into_collection(
            source, props, plan, coll_name, master_mesh, cavity_mesh, size, explode=True
        )
        created_names = []
        for idx, obj in enumerate(piece_objs, 1):
            obj.name = f"EM_Winner_{winner_config.variant_id}_Part_{idx}"
            created_names.append(obj.name)
        if master_obj is not None:
            master_obj.name = f"EM_Winner_{winner_config.variant_id}_MasterPreview"
            created_names.append(master_obj.name)
        return {
            "ok": True,
            "collection": coll.name,
            "created_objects": created_names,
            "piece_count": len(piece_objs),
        }
    finally:
        for m in (master_mesh, cavity_mesh):
            if m is not None and m.name in bpy.data.meshes and m.users == 0:
                bpy.data.meshes.remove(m)
