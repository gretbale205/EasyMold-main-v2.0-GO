"""Stage 9C Real Blender 5.3 Tests — Headless Screenshot & Cross-Section Renderers.

Covers all 6 mandatory scenarios:
1. Camera present, headless -> camera mode PASS, PNG written
2. No camera, headless -> temp_camera WARNING, PNG written
3. Viewport requested without UI context -> fallback to camera + WARNING: VIEWPORT_UNAVAILABLE
4. Cross-section render -> original mesh UNCHANGED (same vertex/face count), PNG written
5. Empty scene -> SKIP, no crash
6. Output image dimensions <= max_shot_width/height
+ Saves >=2 screenshots, >=1 cross-section PNG, and stage9_screenshot.blend.
"""
import importlib
import os
import struct
import sys

import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

sc = importlib.import_module(f"{PKG_NAME}.screenshot_capture")
csr = importlib.import_module(f"{PKG_NAME}.cross_section_renderer")
utils = importlib.import_module(f"{PKG_NAME}.utils")

OUT_DIR = os.path.join(REPO_ROOT, "tests", "out", "stage9")
SHOT_DIR = os.path.join(OUT_DIR, "screenshots")
XSEC_DIR = os.path.join(OUT_DIR, "cross_sections")
os.makedirs(SHOT_DIR, exist_ok=True)
os.makedirs(XSEC_DIR, exist_ok=True)


def _png_dimensions(path: str):
    with open(path, "rb") as f:
        header = f.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        return 0, 0
    return struct.unpack(">II", header[16:24])


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    # Test 5: Empty scene -> SKIP, no crash
    bpy.ops.wm.read_factory_settings(use_empty=True)
    r_empty = sc.capture_viewport(bpy.context.scene, os.path.join(SHOT_DIR, "empty.png"))
    check("T5_empty_scene_SKIP", r_empty.status == "SKIP" and (not r_empty.ok), "SKIP, ok=False", f"{r_empty.status}, ok={r_empty.ok}")

    # Create a 40x40x30 mold block
    box = bpy.data.objects.new("Shot_Mold", utils.box_mesh("SM", Vector((0, 0, 0)), Vector((40, 40, 30))))
    bpy.context.scene.collection.objects.link(box)
    bpy.context.view_layer.update()

    # Test 2: No camera -> temp_camera WARNING, PNG written
    shot_nocam = os.path.join(SHOT_DIR, "shot_001.png")
    r_nocam = sc.capture_viewport(bpy.context.scene, shot_nocam, mode="camera", max_width=320, max_height=180)
    check(
        "T2_no_camera_temp_camera_WARNING",
        r_nocam.ok and r_nocam.status == "WARNING" and r_nocam.mode_used == "temp_camera" and os.path.exists(shot_nocam),
        "ok=True, WARNING, temp_camera, PNG exists",
        f"ok={r_nocam.ok}, st={r_nocam.status}, mode={r_nocam.mode_used}",
    )

    # Add a real camera to the scene
    cam_data = bpy.data.cameras.new("SceneCam")
    cam_obj = bpy.data.objects.new("SceneCam", cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    cam_obj.location = Vector((70, -70, 55))
    cam_obj.rotation_euler = (Vector((20, 20, 15)) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam_obj

    # Test 1: Camera present, headless -> camera mode PASS, PNG written
    shot_cam = os.path.join(SHOT_DIR, "shot_002.png")
    r_cam = sc.capture_viewport(bpy.context.scene, shot_cam, mode="camera", max_width=320, max_height=180)
    check(
        "T1_camera_present_PASS",
        r_cam.ok and r_cam.status == "PASS" and r_cam.mode_used == "camera" and os.path.exists(shot_cam),
        "ok=True, PASS, camera, PNG exists",
        f"ok={r_cam.ok}, st={r_cam.status}, mode={r_cam.mode_used}",
    )

    # Test 3: Viewport mode in headless -> fallback to camera + WARNING: VIEWPORT_UNAVAILABLE
    shot_vp = os.path.join(SHOT_DIR, "shot_003_vp_fallback.png")
    r_vp = sc.capture_viewport(bpy.context.scene, shot_vp, mode="viewport", max_width=320, max_height=180)
    check(
        "T3_viewport_headless_fallback_WARNING",
        r_vp.ok and r_vp.status == "WARNING" and "VIEWPORT_UNAVAILABLE" in r_vp.reason and os.path.exists(shot_vp),
        "ok=True, WARNING, VIEWPORT_UNAVAILABLE",
        f"ok={r_vp.ok}, st={r_vp.status}, reason={r_vp.reason}",
    )

    # Test 4: Cross-section render -> original mesh UNCHANGED (vertex count identical)
    orig_verts = len(box.data.vertices)
    orig_faces = len(box.data.polygons)
    xsec_path = os.path.join(XSEC_DIR, "cross_section_001.png")
    r_xsec = csr.render_cross_section(
        bpy.context.scene, box, plane_normal=(0, 0, 1), plane_point=(20, 20, 15),
        output_path=xsec_path, max_width=320, max_height=180,
    )
    check(
        "T4_cross_section_display_only",
        r_xsec.ok and os.path.exists(xsec_path) and len(box.data.vertices) == orig_verts and len(box.data.polygons) == orig_faces,
        f"ok=True, PNG exists, verts=={orig_verts}, faces=={orig_faces}",
        f"ok={r_xsec.ok}, verts={len(box.data.vertices)}, faces={len(box.data.polygons)}",
    )

    # Test 6: Image dimensions <= max_shot_width/height
    w_px, h_px = _png_dimensions(shot_cam)
    check(
        "T6_image_dimensions_bounded",
        0 < w_px <= 320 and 0 < h_px <= 180,
        "<= 320x180",
        f"{w_px}x{h_px}",
    )

    blend_path = os.path.join(OUT_DIR, "stage9_screenshot.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    check("T6_blend_saved", os.path.exists(blend_path), "blend exists", blend_path)

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
