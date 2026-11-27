# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Headless-Safe Viewport & Camera Screenshot Capture Engine (Stage 9C.1).

- `mode="camera"`: renders via `bpy.ops.render.render(write_still=True)` (headless-safe).
- `mode="viewport"`: uses `bpy.ops.screen.screenshot` only when UI context exists;
  in headless/background mode automatically falls back to `camera` mode with
  `WARNING: VIEWPORT_UNAVAILABLE`.
- If the scene has no active camera, builds a temporary bounding-box-fitted camera,
  renders, and deletes it in `finally` (`WARNING: TEMP_CAMERA_USED`).
- Empty scene (no meshes) returns `status="SKIP"` without crashing.
- Resolution clamped to max 1920x1080 (default 1280x720).
- NOTE: Captured images depend on machine/render settings and are excluded from
  determinism hashes.
"""
from dataclasses import dataclass
import math
import os
from typing import Any, Optional, Tuple

import bpy
from mathutils import Vector

PASS = "PASS"
WARNING = "WARNING"
SKIP = "SKIP"

MAX_WIDTH_CAP = 1920
MAX_HEIGHT_CAP = 1080


@dataclass
class CaptureResult:
    ok: bool
    path: Optional[str]
    status: str  # PASS / WARNING / SKIP
    reason: str = ""
    mode_used: str = ""  # "camera" / "viewport" / "temp_camera"
    width: int = 0
    height: int = 0

    def to_dict(self):
        return {
            "ok": bool(self.ok),
            "path": self.path,
            "status": self.status,
            "reason": self.reason,
            "mode_used": self.mode_used,
            "width": int(self.width),
            "height": int(self.height),
        }


def _scene_mesh_bbox(scene) -> Optional[Tuple[Vector, Vector]]:
    pts = []
    for obj in scene.objects:
        if obj.type == "MESH" and not obj.hide_render and len(obj.data.vertices) > 0:
            for corner in obj.bound_box:
                pts.append(obj.matrix_world @ Vector(corner))
    if not pts:
        return None
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


def _create_temp_camera(scene, lo: Vector, hi: Vector):
    center = (lo + hi) * 0.5
    diag = max((hi - lo).length, 10.0)
    cam_data = bpy.data.cameras.new("EasyMold_TempCam")
    cam_data.clip_start = 0.1
    cam_data.clip_end = max(diag * 20.0, 2000.0)
    cam_obj = bpy.data.objects.new("EasyMold_TempCam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = center + Vector((diag * 1.15, -diag * 1.15, diag * 0.85))
    direction = center - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return cam_obj, cam_data


def _has_ui_viewport() -> bool:
    if bpy.app.background:
        return False
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return False
    for win in wm.windows:
        if win.screen is not None:
            for area in win.screen.areas:
                if area.type == "VIEW_3D":
                    return True
    return False


def capture_viewport(
    scene: Any,
    output_path: str,
    mode: str = "camera",
    max_width: int = 1280,
    max_height: int = 720,
) -> CaptureResult:
    """Capture a PNG image of `scene` to `output_path` without ever crashing."""
    if scene is None:
        return CaptureResult(False, None, SKIP, "Sahne yok")

    bbox = _scene_mesh_bbox(scene)
    if bbox is None:
        return CaptureResult(False, None, SKIP, "Boş sahne — görüntülenecek mesh yok")

    out_abs = os.path.abspath(output_path)
    out_dir = os.path.dirname(out_abs)
    if out_dir:
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError as exc:
            return CaptureResult(False, None, SKIP, f"Çıktı klasörü oluşturulamadı: {exc}")

    w = max(64, min(int(max_width), MAX_WIDTH_CAP))
    h = max(64, min(int(max_height), MAX_HEIGHT_CAP))

    status = PASS
    reasons = []
    eff_mode = str(mode or "camera").lower()

    if eff_mode == "viewport":
        if _has_ui_viewport():
            try:
                bpy.ops.screen.screenshot(filepath=out_abs)
                if os.path.exists(out_abs):
                    return CaptureResult(True, out_abs, PASS, "", "viewport", w, h)
            except Exception as exc:
                status = WARNING
                reasons.append(f"VIEWPORT_UNAVAILABLE: {exc}")
                eff_mode = "camera"
        else:
            status = WARNING
            reasons.append("VIEWPORT_UNAVAILABLE: headless/UI yok, camera moduna düşüldü")
            eff_mode = "camera"

    # Camera render path (headless-safe)
    orig_cam = scene.camera
    orig_engine = scene.render.engine
    orig_res_x = scene.render.resolution_x
    orig_res_y = scene.render.resolution_y
    orig_res_pct = scene.render.resolution_percentage
    orig_fp = scene.render.filepath
    orig_fmt = scene.render.image_settings.file_format
    orig_samples = getattr(scene.cycles, "samples", 16) if hasattr(scene, "cycles") else 16

    temp_cam_obj = None
    temp_cam_data = None
    mode_used = "camera"

    try:
        if scene.camera is None:
            temp_cam_obj, temp_cam_data = _create_temp_camera(scene, bbox[0], bbox[1])
            scene.camera = temp_cam_obj
            mode_used = "temp_camera"
            status = WARNING
            reasons.append("TEMP_CAMERA_USED: aktif kamera yok, geçici kamera kuruldu")

        # Use Cycles CPU with low samples in background mode for guaranteed headless compatibility
        if bpy.app.background and hasattr(scene, "cycles"):
            scene.render.engine = "CYCLES"
            scene.cycles.device = "CPU"
            scene.cycles.samples = 4
            if hasattr(scene.cycles, "use_denoising"):
                scene.cycles.use_denoising = False

        scene.render.resolution_x = w
        scene.render.resolution_y = h
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = out_abs

        bpy.ops.render.render(write_still=True)

        if not os.path.exists(out_abs):
            return CaptureResult(False, None, SKIP, "Render dosyası oluşturulamadı", mode_used, 0, 0)

        return CaptureResult(
            ok=True,
            path=out_abs,
            status=status,
            reason="; ".join(reasons),
            mode_used=mode_used,
            width=w,
            height=h,
        )
    except Exception as exc:
        return CaptureResult(False, None, SKIP, f"Render hatası: {exc}", mode_used, 0, 0)
    finally:
        scene.camera = orig_cam
        try:
            scene.render.engine = orig_engine
        except Exception:
            pass
        scene.render.resolution_x = orig_res_x
        scene.render.resolution_y = orig_res_y
        scene.render.resolution_percentage = orig_res_pct
        scene.render.filepath = orig_fp
        scene.render.image_settings.file_format = orig_fmt
        if hasattr(scene, "cycles"):
            try:
                scene.cycles.samples = orig_samples
            except Exception:
                pass
        if temp_cam_obj is not None:
            bpy.data.objects.remove(temp_cam_obj, do_unlink=True)
        if temp_cam_data is not None:
            bpy.data.cameras.remove(temp_cam_data)
