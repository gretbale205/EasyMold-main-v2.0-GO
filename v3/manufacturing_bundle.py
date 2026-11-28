# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Manufacturing Bundle & Printable Mold Manifest Generator (Stage 8D.2).

Produces:
- `mold_manifest.json` (`generate_manifest`, `write_manifest`)
- 1-page printable Markdown summary (`generate_printable_summary`)

NOTE: The manifest is a static point-in-time snapshot; regenerate after any design change.
"""
from datetime import datetime, timezone
import json
import os
from typing import Any, Dict, List, Optional

import bpy

from . import export_gate, mechanical_safety_engine

MANIFEST_VERSION = "1.0"
EASYMOLD_VERSION = "0.8.0-stage8"

COMBINED_DISCLAIMER = (
    f"{export_gate.STAGE8_DISCLAIMER} "
    f"{mechanical_safety_engine.MANDATORY_SUITE_DISCLAIMER}"
)


def _profile_to_dict(prof: Any) -> Dict[str, Any]:
    if prof is None:
        return {}
    if isinstance(prof, dict):
        return dict(prof)
    if hasattr(prof, "to_dict"):
        return prof.to_dict()
    return {"id": str(getattr(prof, "id", prof))}


def _normalize_bolts_bom(bolts: Optional[List[Any]]) -> List[Dict[str, Any]]:
    bom: List[Dict[str, Any]] = []
    for idx, b in enumerate(bolts or []):
        if b is None:
            continue
        if isinstance(b, dict):
            bid = str(b.get("bolt_id", f"B{idx + 1}"))
            diam = float(b.get("diameter", 4.0))
            s = b.get("start")
            e = b.get("end")
            axis = str(b.get("axis", "Z"))
        else:
            bid = str(getattr(b, "bolt_id", f"B{idx + 1}"))
            diam = float(getattr(b, "diameter", 4.0))
            s = getattr(b, "start", None)
            e = getattr(b, "end", None)
            axis = str(getattr(b, "axis", "Z"))
        length_mm = 0.0
        if s is not None and e is not None:
            dx = float(e[0]) - float(s[0])
            dy = float(e[1]) - float(s[1])
            dz = float(e[2]) - float(s[2])
            length_mm = (dx * dx + dy * dy + dz * dz) ** 0.5
        bom.append({
            "bolt_id": bid,
            "type": f"M{diam:g}",
            "diameter_mm": round(diam, 2),
            "length_mm": round(length_mm, 2),
            "axis": axis,
            "qty": 1,
        })
    return bom


def _normalize_pins_bom(pins: Optional[List[Any]]) -> List[Dict[str, Any]]:
    bom: List[Dict[str, Any]] = []
    for idx, p in enumerate(pins or []):
        if p is None:
            continue
        if isinstance(p, dict):
            pid = str(p.get("key_id", p.get("id", f"K{idx + 1}")))
            diam = float(p.get("diameter", 6.0))
            length_mm = float(p.get("length", 8.0))
            shape = str(p.get("shape", "ROUND"))
        else:
            pid = str(getattr(p, "key_id", f"K{idx + 1}"))
            diam = float(getattr(p, "diameter", 6.0))
            length_mm = float(getattr(p, "length", 8.0))
            shape = str(getattr(p, "shape", "ROUND"))
        bom.append({
            "pin_id": pid,
            "shape": shape,
            "diameter_mm": round(diam, 2),
            "length_mm": round(length_mm, 2),
            "qty": 1,
        })
    return bom


def generate_manifest(
    parts: List[Any],
    settings: Any,
    gate_report: Any,
    profiles: Optional[Dict[str, Any]] = None,
    bolts: Optional[List[Any]] = None,
    pins: Optional[List[Any]] = None,
    assembly_sequence: Optional[List[str]] = None,
    timestamp: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the `mold_manifest.json` dictionary."""
    part_names = sorted(
        [p.name for p in (parts or []) if p is not None and hasattr(p, "name")]
    )
    ts = timestamp if timestamp is not None else datetime.now(timezone.utc).isoformat()
    bl_ver = ".".join(str(x) for x in getattr(bpy.app, "version", (5, 3, 0)))

    profs = profiles or {}
    materials = {
        "mold_material": _profile_to_dict(profs.get("mold_profile") or profs.get("mold_material")),
        "cast_material": _profile_to_dict(profs.get("casting_profile") or profs.get("cast_material")),
    }

    # Extract printer profile summary
    def _sget(key, default):
        if settings is None:
            return default
        return settings.get(key, default) if isinstance(settings, dict) else getattr(settings, key, default)

    bv = _sget("build_volume_mm", (220.0, 220.0, 250.0))
    printer_profile = {
        "build_volume_mm": [round(float(bv[0]), 2), round(float(bv[1]), 2), round(float(bv[2]), 2)],
        "nozzle_diameter_mm": round(float(_sget("nozzle_diameter_mm", 0.4)), 3),
        "layer_height_mm": round(float(_sget("layer_height_mm", 0.2)), 3),
        "min_wall_thickness_mm": round(float(_sget("min_wall_thickness_mm", 0.8)), 3),
        "min_feature_size_mm": round(float(_sget("min_feature_size_mm", 0.6)), 3),
        "data_source": "ESTIMATED_DEFAULT",
    }

    gate_dict = gate_report.to_dict() if hasattr(gate_report, "to_dict") else (gate_report or {})
    stage_results: Dict[str, str] = {}
    for s in gate_dict.get("stages", []) or []:
        stage_results[str(s.get("stage", "UNKNOWN"))] = str(s.get("status", "SKIP"))

    manifest: Dict[str, Any] = {
        "version": MANIFEST_VERSION,
        "timestamp": ts,
        "easymold_version": EASYMOLD_VERSION,
        "blender_version": bl_ver,
        "parts": part_names,
        "printer_profile": printer_profile,
        "materials": materials,
        "bolts_bom": _normalize_bolts_bom(bolts),
        "pins_bom": _normalize_pins_bom(pins),
        "assembly_sequence": list(assembly_sequence or []),
        "gate_overall_status": str(gate_dict.get("overall_status", "SKIP")),
        "stage_results": stage_results,
        "override": bool(gate_dict.get("override", False)),
        "override_reason": str(gate_dict.get("override_reason", "")),
        "disclaimer": COMBINED_DISCLAIMER,
    }
    return manifest


def write_manifest(path: str, manifest: Dict[str, Any]) -> str:
    """Write `manifest` dict to `path` as formatted UTF-8 JSON."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, sort_keys=True)
    return path


def generate_printable_summary(manifest: Dict[str, Any]) -> str:
    """Render a concise 1-page printable Markdown summary from `manifest`."""
    lines: List[str] = [
        "# EasyMold — Üretim Doğrulama ve Baskı Özeti",
        "",
        f"- **Manifest Sürümü:** `{manifest.get('version', '1.0')}` | **EasyMold:** `{manifest.get('easymold_version', '')}` | **Blender:** `{manifest.get('blender_version', '')}`",
        f"- **Genel Kapı Durumu:** **{manifest.get('gate_overall_status', 'SKIP')}**",
    ]
    if manifest.get("override"):
        lines.append(f"- **OVERRIDDEN:** `{manifest.get('override_reason', '')}`")
    lines.append("")

    # Parts & Printer Profile
    lines.append("## 1. Parçalar ve Yazıcı Profili")
    parts = manifest.get("parts") or []
    lines.append(f"- **Parçalar ({len(parts)}):** {', '.join(parts) if parts else 'Yok'}")
    pp = manifest.get("printer_profile") or {}
    bv = pp.get("build_volume_mm", [220, 220, 250])
    lines.append(
        f"- **Yazıcı Profili (`ESTIMATED_DEFAULT`):** Tabla `{bv[0]}×{bv[1]}×{bv[2]} mm`, "
        f"Nozzle `{pp.get('nozzle_diameter_mm', 0.4)} mm`, Katman `{pp.get('layer_height_mm', 0.2)} mm`, "
        f"Min Duvar `{pp.get('min_wall_thickness_mm', 0.8)} mm`"
    )
    lines.append("")

    # Materials
    lines.append("## 2. Malzemeler")
    mats = manifest.get("materials") or {}
    mm = mats.get("mold_material") or {}
    cm = mats.get("cast_material") or {}
    lines.append(f"- **Kalıp Malzemesi:** {mm.get('name_tr') or mm.get('id', 'N/A')} (HDT: {mm.get('heat_resistance_c', 'N/A')}°C)")
    lines.append(f"- **Döküm Malzemesi:** {cm.get('name_tr') or cm.get('id', 'N/A')} (Döküm: {cm.get('pour_temp_c', 'N/A')}°C)")
    lines.append("")

    # BOM
    lines.append("## 3. Bağlantı Elemanları (BOM)")
    bolts = manifest.get("bolts_bom") or []
    pins = manifest.get("pins_bom") or []
    lines.append(f"- **Cıvatalar ({len(bolts)}):** " + (
        ", ".join(f"{b['bolt_id']} ({b['type']}×{b['length_mm']}mm)" for b in bolts) if bolts else "Yok"
    ))
    lines.append(f"- **Hizalama Pimleri ({len(pins)}):** " + (
        ", ".join(f"{p['pin_id']} (Ø{p['diameter_mm']}×{p['length_mm']}mm)" for p in pins) if pins else "Yok"
    ))
    seq = manifest.get("assembly_sequence") or []
    if seq:
        lines.append(f"- **Montaj Sırası:** {' → '.join(seq)}")
    lines.append("")

    # Stage Results
    lines.append("## 4. Aşama Doğrulama Sonuçları (AŞAMA 2–8)")
    lines.append("| Aşama | Durum |")
    lines.append("| :--- | :--- |")
    for st_name, st_val in (manifest.get("stage_results") or {}).items():
        lines.append(f"| `{st_name}` | **{st_val}** |")
    lines.append("")

    # Disclaimer
    lines.append("## 5. Sınırlamalar ve Uyarı")
    lines.append(f"> {manifest.get('disclaimer', COMBINED_DISCLAIMER)}")
    lines.append("")
    return "\n".join(lines)
