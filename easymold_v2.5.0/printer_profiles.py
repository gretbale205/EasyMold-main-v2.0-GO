# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""3D Printer Bed Profiles, Cast Material Presets, Cure Inhibition Guard & Fit Test Plate (Stage 13B/13C/13D).

- Built-in 3D printer profiles (Bambu P1S/X1C, Prusa MK4, Ender 3, SLA Resin)
  with bed volume, technology (FDM/SLA), and default registration tolerance.
- Automatic bed-fit check recommending 2/4/6/9 pieces when a mold exceeds build volume.
- SLA UV Resin + Platinum-Cure Silicone cure inhibition warning (Smooth-On / Formlabs standard).
- One-click 3D-printable Fit Test Plate (0.15, 0.20, 0.25, 0.30, 0.35 mm tolerances).
"""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Tuple

import bmesh
import bpy
from mathutils import Matrix, Vector

from . import export

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"

CURE_INHIBITION_WARNING = "WARNING: CURE_INHIBITION_RISK"


@dataclass(frozen=True)
class PrinterProfile:
    printer_id: str
    name_tr: str
    technology: str  # "FDM" | "SLA"
    bed_mm: Tuple[float, float, float]
    default_tolerance_mm: float
    min_wall_mm: float


PRINTER_PROFILES: Dict[str, PrinterProfile] = {
    "BAMBU_256": PrinterProfile("BAMBU_256", "Bambu Lab A1/P1S/X1C (256 mm)", "FDM", (256.0, 256.0, 256.0), 0.25, 2.0),
    "PRUSA_MK4": PrinterProfile("PRUSA_MK4", "Prusa MK4 / Core One (250×210 mm)", "FDM", (250.0, 210.0, 220.0), 0.25, 2.0),
    "ENDER_220": PrinterProfile("ENDER_220", "Creality Ender 3 / K1 (220 mm)", "FDM", (220.0, 220.0, 250.0), 0.30, 2.4),
    "SLA_RESIN": PrinterProfile("SLA_RESIN", "SLA / MSLA Reçine (192×120 mm)", "SLA", (192.0, 120.0, 200.0), 0.15, 1.5),
    "CUSTOM": PrinterProfile("CUSTOM", "Özel Yazıcı", "FDM", (220.0, 220.0, 250.0), 0.25, 2.0),
}


@dataclass(frozen=True)
class CastPreset:
    preset_id: str
    name_tr: str
    margin_mm: float
    sprue_radius_mm: float
    vent_radius_mm: float
    shrinkage_pct: float
    is_platinum_silicone: bool = False


CAST_PRESETS: Dict[str, CastPreset] = {
    "SILICONE_PLATINUM": CastPreset("SILICONE_PLATINUM", "Platin Silikon (Dragon Skin / Ecoflex)", 10.0, 5.0, 1.5, 0.1, is_platinum_silicone=True),
    "SILICONE_TIN": CastPreset("SILICONE_TIN", "Kalay Silikon (OOMOO / RTV-2)", 10.0, 5.0, 1.5, 0.3, is_platinum_silicone=False),
    "RESIN_EPOXY": CastPreset("RESIN_EPOXY", "Epoksi / Poliüretan Reçine", 12.0, 4.0, 0.8, 1.0, is_platinum_silicone=False),
    "PLASTER_CONCRETE": CastPreset("PLASTER_CONCRETE", "Alçı / Beton / Taş Tozu", 14.0, 7.0, 2.0, 0.5, is_platinum_silicone=False),
    "WAX_SOAP": CastPreset("WAX_SOAP", "Mum / Sabun", 8.0, 4.5, 1.2, 2.0, is_platinum_silicone=False),
}


@dataclass
class PrinterFitReport:
    printer_id: str
    mold_bbox_mm: Tuple[float, float, float]
    bed_mm: Tuple[float, float, float]
    fits_single_piece: bool
    recommended_parts: int
    recommended_tolerance_mm: float
    cure_inhibition_risk: bool
    warnings: List[str] = field(default_factory=list)
    summary_tr: str = ""
    status: str = PASS

    def to_dict(self) -> Dict[str, Any]:
        return {
            "printer_id": self.printer_id,
            "mold_bbox_mm": [round(float(c), 2) for c in self.mold_bbox_mm],
            "bed_mm": [round(float(c), 2) for c in self.bed_mm],
            "fits_single_piece": bool(self.fits_single_piece),
            "recommended_parts": int(self.recommended_parts),
            "recommended_tolerance_mm": round(float(self.recommended_tolerance_mm), 3),
            "cure_inhibition_risk": bool(self.cure_inhibition_risk),
            "warnings": list(self.warnings),
            "summary_tr": self.summary_tr,
            "status": self.status,
        }


def get_printer_profile(printer_id: str) -> PrinterProfile:
    return PRINTER_PROFILES.get(printer_id, PRINTER_PROFILES["BAMBU_256"])


def get_cast_preset(preset_id: str) -> CastPreset:
    return CAST_PRESETS.get(preset_id, CAST_PRESETS["SILICONE_TIN"])


def check_printer_and_material(
    model_bbox_mm: Tuple[float, float, float],
    printer_id: str = "BAMBU_256",
    cast_preset_id: str = "SILICONE_TIN",
    margin_mm: float = 10.0,
) -> PrinterFitReport:
    """Evaluate printer bed fit, recommended part count, and SLA/platinum-silicone cure inhibition."""
    prof = get_printer_profile(printer_id)
    cast = get_cast_preset(cast_preset_id)

    mx = float(model_bbox_mm[0]) + 2.0 * float(margin_mm)
    my = float(model_bbox_mm[1]) + 2.0 * float(margin_mm)
    mz = float(model_bbox_mm[2]) + 2.0 * float(margin_mm)

    bx, by, bz = prof.bed_mm
    fits = (mx <= bx and my <= by and mz <= bz)

    nx = max(1, int(math.ceil(mx / max(bx * 0.92, 1.0))))
    nz = max(1, int(math.ceil(mz / max(bz * 0.92, 1.0))))
    if fits:
        rec_parts = 2
    elif nx >= 3 or nz >= 3 or (nx * nz >= 7):
        rec_parts = 9
    elif nx * nz >= 5:
        rec_parts = 6
    else:
        rec_parts = 4

    warnings: List[str] = []
    status = PASS

    if not fits:
        status = WARNING
        warnings.append(
            f"EXCEEDS_PRINTER_BED:{mx:.0f}x{my:.0f}x{mz:.0f}mm>{bx:.0f}x{by:.0f}x{bz:.0f}mm"
        )

    # Smooth-On / Formlabs rule: SLA UV resin inhibits Platinum-cure silicones!
    cure_risk = (prof.technology == "SLA" and cast.is_platinum_silicone)
    if cure_risk:
        status = WARNING
        warnings.append(CURE_INHIBITION_WARNING)

    parts_msg = (
        f"Tablaya sığıyor ({mx:.0f}×{my:.0f}×{mz:.0f} mm <= {bx:.0f}×{by:.0f}×{bz:.0f} mm)."
        if fits
        else f"Kalıp ({mx:.0f}×{my:.0f}×{mz:.0f} mm) {prof.name_tr} tablasını aşıyor -> {rec_parts} parça önerilir."
    )
    cure_msg = (
        " UYARI: SLA reçine + Platin silikon kürlenme inhibisyonu riski! "
        "Kalay (Tin) silikon veya Inhibit-X / epoksi astar kullanın."
        if cure_risk
        else ""
    )

    return PrinterFitReport(
        printer_id=prof.printer_id,
        mold_bbox_mm=(mx, my, mz),
        bed_mm=prof.bed_mm,
        fits_single_piece=fits,
        recommended_parts=rec_parts,
        recommended_tolerance_mm=prof.default_tolerance_mm,
        cure_inhibition_risk=cure_risk,
        warnings=warnings,
        summary_tr=parts_msg + cure_msg,
        status=status,
    )


def apply_wizard_presets_to_props(props: Any, printer_id: str, cast_preset_id: str) -> Dict[str, Any]:
    """Apply safe cast material + printer profile defaults onto `EasyMoldProperties`."""
    prof = get_printer_profile(printer_id)
    cast = get_cast_preset(cast_preset_id)
    if props is not None:
        props.margin = float(cast.margin_mm)
        props.pour_radius = float(cast.sprue_radius_mm)
        props.vent_radius = float(cast.vent_radius_mm)
        props.shrinkage = float(cast.shrinkage_pct)
        props.key_tolerance = float(prof.default_tolerance_mm)
    return {
        "printer_id": prof.printer_id,
        "cast_preset_id": cast.preset_id,
        "margin_mm": cast.margin_mm,
        "tolerance_mm": prof.default_tolerance_mm,
    }


def create_fit_test_plate(
    context: Any = None,
    *,
    tolerances_mm: Tuple[float, ...] = (0.15, 0.20, 0.25, 0.30, 0.35),
    pin_radius_mm: float = 3.0,
) -> Dict[str, Any]:
    """Create a 3D-printable Fit Test Plate + matching test pin to calibrate printer registration clearance (Stage 13D)."""
    coll_name = "EM_FitTestPlate"
    existing = bpy.data.collections.get(coll_name)
    if existing is not None:
        for o in list(existing.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.collections.remove(existing)

    coll = bpy.data.collections.new(coll_name)
    bpy.context.scene.collection.children.link(coll)

    n = len(tolerances_mm)
    spacing = max(pin_radius_mm * 4.0, 14.0)
    plate_w = spacing * n + 10.0
    plate_d = 24.0
    plate_h = 6.0

    # Base plate
    plate_mesh = bpy.data.meshes.new("EM_FitTest_Plate")
    bm = bmesh.new()
    try:
        bmesh.ops.create_cube(bm, size=1.0)
        for v in bm.verts:
            v.co.x *= plate_w
            v.co.y *= plate_d
            v.co.z = (v.co.z + 0.5) * plate_h
        bm.normal_update()
        bm.to_mesh(plate_mesh)
    finally:
        bm.free()
    plate_mesh.update()
    plate_obj = bpy.data.objects.new("EM_FitTest_Plate", plate_mesh)
    export.set_down(plate_obj, [Vector((0.0, 0.0, -1.0))])
    coll.objects.link(plate_obj)

    # Subtract tolerance test sockets along X
    from . import mold_boolean_engine as mbe
    for idx, tol in enumerate(tolerances_mm):
        x_pos = -plate_w * 0.5 + 5.0 + spacing * (idx + 0.5)
        hole_r = pin_radius_mm + float(tol)
        hm = bpy.data.meshes.new(f"_tmp_fit_hole_{idx}")
        hbm = bmesh.new()
        try:
            bmesh.ops.create_cone(
                hbm, cap_ends=True, cap_tris=False, segments=24,
                radius1=hole_r, radius2=hole_r, depth=plate_h + 4.0,
            )
            hbm.normal_update()
            hbm.to_mesh(hm)
        finally:
            hbm.free()
        ho = bpy.data.objects.new(f"_tmp_fit_hole_{idx}", hm)
        ho.location = Vector((x_pos, 0.0, plate_h * 0.5))
        coll.objects.link(ho)
        mbe.safe_boolean(plate_obj, ho, 'DIFFERENCE')
        bpy.data.objects.remove(ho, do_unlink=True)
        if hm.name in bpy.data.meshes and hm.users == 0:
            bpy.data.meshes.remove(hm)

    # Matching test pin with handle next to plate
    pin_mesh = bpy.data.meshes.new("EM_FitTest_Pin")
    pbm = bmesh.new()
    try:
        bmesh.ops.create_cone(
            pbm, cap_ends=True, cap_tris=False, segments=24,
            radius1=pin_radius_mm, radius2=pin_radius_mm * 0.92, depth=plate_h + 8.0,
        )
        for v in pbm.verts:
            v.co.z += (plate_h + 8.0) * 0.5
        pbm.normal_update()
        pbm.to_mesh(pin_mesh)
    finally:
        pbm.free()
    pin_mesh.update()
    pin_obj = bpy.data.objects.new("EM_FitTest_Pin", pin_mesh)
    pin_obj.location = Vector((0.0, plate_d * 0.5 + 12.0, 0.0))
    export.set_down(pin_obj, [Vector((0.0, 0.0, -1.0))])
    coll.objects.link(pin_obj)

    return {
        "ok": True,
        "collection": coll.name,
        "objects": [plate_obj.name, pin_obj.name],
        "tolerances_mm": list(tolerances_mm),
        "summary_tr": f"Tolerans Test Plakası oluşturuldu ({', '.join(f'{t:.2f}' for t in tolerances_mm)} mm) -> {coll.name}",
    }
