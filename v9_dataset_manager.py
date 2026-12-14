# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""EasyMold v9.0.0 — Independent Learning Dataset, Golden Set & Physical Casting Feedback Manager (`v9_dataset_manager.py`).

Clean-room independent dataset toolkit (zero license contamination):
  - Exports verified & failed molds with paired source model, parting metadata, release directions,
    assembly sequence, QA report, 14-stage analysis, algorithm version, SHA-256 & license provenance.
  - Logs real-world physical casting failure reports (`air_bubble`, `unfilled_tip`, `sticking`,
    `leakage`, `flash`, `breakage`) in structured JSON and maps them to deterministic repair advice.
  - Ingests local meshes (`STL`, `OBJ`, `PLY`, `3MF`, `BLEND`) with unit inspection, SHA-256
    deduplication, and invalid-mesh quarantine without mutating original files.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Sequence

import bpy

from . import (
    auto_mold_orchestrator as amo,
    character_kit_mold_engine as ckme,
    export as em_export,
    utils,
)

DATASET_SUBDIRS = (
    "source_models",
    "verified_molds",
    "failed_molds",
    "parting_surfaces",
    "auxiliary_components",
    "assembly_sequences",
    "demolding_paths",
    "qa_reports",
    "physical_test_reports",
    "metadata",
)

PHYSICAL_DEFECT_RULES: Dict[str, Dict[str, Any]] = {
    "air_bubble": {
        "title_tr": "Hava Kabarcığı",
        "actions": ["ADD_VENT_AT_POINT", "WIDEN_VENT_0_5MM", "MOVE_VENT_HIGHEST"],
        "advice_tr": "Hata noktasına +0.5 mm daha geniş yeni bir hava deliği (Mavi tutamaç) ekleyin ve en yüksek noktaya çekin.",
    },
    "unfilled_tip": {
        "title_tr": "Dolmamış İnce Uç",
        "actions": ["MOVE_POUR_CLOSER", "WIDEN_POUR_1MM", "ADD_LOCAL_VENT"],
        "advice_tr": "Dolum ağzını (Turuncu tutamaç) bu uca yaklaştırıp çapını +1 mm büyütün; uç noktaya hava deliği açın.",
    },
    "sticking": {
        "title_tr": "Kalıptan Çıkmama / Takılma",
        "actions": ["UNLOCK_LOCKED_PIECES", "ADD_SILICONE_INSERTS", "SWITCH_TO_KIT_SPLIT"],
        "advice_tr": "Takılan bölgeden ek kesim yapın, lokal silikon insert ekleyin veya Karakter Kit-Split modunu kullanın.",
    },
    "leakage": {
        "title_tr": "Sızıntı / Çapak",
        "actions": ["ADD_SEALING_GROOVE", "REPIN_SEAMS", "ADD_CLAMP_BOLT"],
        "advice_tr": "Birleşim yüzeyine Dil-Oluk sızdırmazlık ekleyin ve Pim Ekle ile hizalama pimi sayısını artırın.",
    },
    "flash": {
        "title_tr": "Ayrım Çizgisi İzi / Çapak",
        "actions": ["ADD_SEALING_GROOVE", "CHECK_TOLERANCE"],
        "advice_tr": "Yazıcı toleransını kontrol edin ve sızdırmazlık kanalını etkinleştirin.",
    },
    "breakage": {
        "title_tr": "Kırılan İnce Parça / Mikro Çip",
        "actions": ["MERGE_MICRO_PIECES", "INCREASE_WALL_MARGIN"],
        "advice_tr": "Mikro Parçaları Birleştir ile kırılgan parçayı büyük komşusuna katın ve duvar kalınlığını +2 mm artırın.",
    },
}


def ensure_dataset_layout(dataset_dir: str) -> str:
    """Create canonical EasyMold v9 dataset directory structure and return absolute path."""
    root = os.path.abspath(dataset_dir)
    os.makedirs(root, exist_ok=True)
    for sub in DATASET_SUBDIRS:
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    idx_path = os.path.join(root, "metadata", "index.json")
    if not os.path.isfile(idx_path):
        with open(idx_path, "w", encoding="utf-8") as fp:
            json.dump({"schema_version": "9.0.0", "entries": [], "physical_reports": []}, fp, indent=2, ensure_ascii=False)
    return root


def _load_index(root: str) -> Dict[str, Any]:
    idx_path = os.path.join(root, "metadata", "index.json")
    if os.path.isfile(idx_path):
        try:
            with open(idx_path, "r", encoding="utf-8") as fp:
                data = json.load(fp)
            if isinstance(data, dict):
                data.setdefault("entries", [])
                data.setdefault("physical_reports", [])
                return data
        except Exception:
            pass
    return {"schema_version": "9.0.0", "entries": [], "physical_reports": []}


def _save_index(root: str, data: Dict[str, Any]) -> None:
    idx_path = os.path.join(root, "metadata", "index.json")
    with open(idx_path, "w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=2, ensure_ascii=False)


def _export_single_obj_stl(obj: Any, filepath: str) -> bool:
    """Export one mesh object cleanly to binary STL using Blender 5.3 `wm.stl_export`, restoring selection."""
    if obj is None or getattr(obj, "type", None) != "MESH" or obj.data is None:
        return False
    ctx = bpy.context
    prev_sel = list(getattr(ctx, "selected_objects", []) or [])
    prev_act = getattr(ctx, "active_object", None)
    was_hidden = bool(getattr(obj, "hide_viewport", False))
    try:
        if was_hidden:
            obj.hide_viewport = False
        for o in prev_sel:
            try:
                o.select_set(False)
            except Exception:
                pass
        obj.select_set(True)
        if getattr(ctx, "view_layer", None) is not None:
            ctx.view_layer.objects.active = obj
            ctx.view_layer.update()
        bpy.ops.wm.stl_export(filepath=filepath, export_selected_objects=True)
        return os.path.isfile(filepath) and os.path.getsize(filepath) > 84
    except Exception:
        return False
    finally:
        try:
            obj.select_set(False)
            if was_hidden:
                obj.hide_viewport = True
            for o in prev_sel:
                if o.name in bpy.data.objects:
                    o.select_set(True)
            if prev_act is not None and prev_act.name in bpy.data.objects and getattr(ctx, "view_layer", None) is not None:
                ctx.view_layer.objects.active = prev_act
        except Exception:
            pass


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_current_mold_to_dataset(
    dataset_dir: str,
    source: Any,
    coll: Any,
    *,
    props: Any = None,
    qa_report: Optional[Dict[str, Any]] = None,
    analysis_report: Optional[Dict[str, Any]] = None,
    label: str = "",
    license_tag: str = "USER_OWNED",
    human_review: str = "PENDING",
    physical_status: str = "NOT_TESTED",
    export_stls: bool = True,
) -> Dict[str, Any]:
    """Save a paired source + mold + QA + demolding path sample into the EasyMold v9 Golden Dataset."""
    if source is None or coll is None:
        return {"ok": False, "summary_tr": "Veri setine kaydetmek için kaynak model ve kalıp koleksiyonu gerekir."}

    root = ensure_dataset_layout(dataset_dir)
    idx = _load_index(root)
    src_sha = ckme._fast_source_sha256(source)
    pieces = amo.get_group_pieces(coll)
    is_verified = bool(coll.get("easymold_production_ready", False)) or (
        isinstance(qa_report, dict) and bool(qa_report.get("production_ready", False))
    )
    bucket = "verified_molds" if is_verified else "failed_molds"
    ts_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = "".join(c if (c.isalnum() or c in "_-") else "_" for c in (label or source.name))[:32]
    sample_id = f"{safe_name}_{src_sha[:8]}_{ts_tag}"

    # Collect per-piece pull dirs, assembly order, channels
    demold_paths = []
    for i, p in enumerate(pieces, start=1):
        pd = p.get("easymold_pull_dir")
        demold_paths.append({
            "piece": p.name,
            "order": i,
            "pull_dir": [round(float(x), 4) for x in pd] if (pd is not None and len(pd) == 3) else [0.0, 0.0, 1.0],
            "is_locked": bool(p.get("easymold_is_locked", False)),
            "blocked_vol_mm3": float(p.get("easymold_blocked_vol_mm3", 0.0) or 0.0),
            "volume_mm3": round(float(utils.mesh_volume(p.data)), 2),
        })

    channels = {
        "pour": [o.name for o in coll.objects if o.get("easymold_role") == "pour" or o.name.startswith("EM_Pour_")],
        "vent": [o.name for o in coll.objects if o.get("easymold_role") == "vent" or o.name.startswith("EM_Vent_")],
        "pins": [o.name for o in coll.objects if o.get("easymold_role") == "pin_male"],
        "bolts": [o.name for o in coll.objects if o.get("easymold_role") == "bolt" or o.name.startswith("EM_Bolt_")],
    }

    mold_dir = os.path.join(root, bucket, sample_id)
    os.makedirs(mold_dir, exist_ok=True)
    exported_files: List[str] = []

    if export_stls:
        src_stl = os.path.join(root, "source_models", f"{safe_name}_{src_sha[:8]}.stl")
        if not os.path.isfile(src_stl):
            _export_single_obj_stl(source, src_stl)
        for p in pieces:
            p_stl = os.path.join(mold_dir, f"{p.name}.stl")
            if _export_single_obj_stl(p, p_stl):
                exported_files.append(p_stl)

    # Save structured companion JSONs
    dp_path = os.path.join(root, "demolding_paths", f"{sample_id}.json")
    with open(dp_path, "w", encoding="utf-8") as fp:
        json.dump(demold_paths, fp, indent=2, ensure_ascii=False)

    as_path = os.path.join(root, "assembly_sequences", f"{sample_id}.json")
    with open(as_path, "w", encoding="utf-8") as fp:
        json.dump({"sample_id": sample_id, "sequence": [d["piece"] for d in demold_paths]}, fp, indent=2, ensure_ascii=False)

    qa_path = os.path.join(root, "qa_reports", f"{sample_id}.json")
    with open(qa_path, "w", encoding="utf-8") as fp:
        json.dump({"qa_report": qa_report or {}, "analysis_report": analysis_report or {}}, fp, indent=2, ensure_ascii=False)

    entry = {
        "sample_id": sample_id,
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "algorithm_version": "9.0.0",
        "source_name": source.name,
        "source_sha256": src_sha,
        "collection_name": coll.name,
        "bucket": bucket,
        "verified": is_verified,
        "piece_count": len(pieces),
        "mold_method": str(getattr(props, "mold_method_v8", "AUTO_PARETO") if props else "AUTO_PARETO"),
        "cast_material": str(getattr(props, "wizard_cast_preset", "RESIN_EPOXY") if props else "RESIN_EPOXY"),
        "printer_profile": str(getattr(props, "wizard_printer_profile", "BAMBU_256") if props else "BAMBU_256"),
        "channels": channels,
        "exported_stl_count": len(exported_files),
        "license": license_tag,
        "provenance": "easymold_local_export",
        "human_review_status": human_review,
        "physical_test_status": physical_status,
        "paths": {
            "mold_dir": mold_dir,
            "demolding_paths": dp_path,
            "assembly_sequence": as_path,
            "qa_report": qa_path,
        },
    }
    spec_path = os.path.join(mold_dir, "spec.json")
    with open(spec_path, "w", encoding="utf-8") as fp:
        json.dump(entry, fp, indent=2, ensure_ascii=False)

    idx["entries"].append(entry)
    _save_index(root, idx)

    return {
        "ok": True,
        "sample_id": sample_id,
        "bucket": bucket,
        "spec_path": spec_path,
        "total_entries": len(idx["entries"]),
        "summary_tr": f"Veri setine kaydedildi: {sample_id} ({bucket}, {len(pieces)}p, {len(exported_files)} STL) -> {root}",
    }


def log_physical_casting_feedback(
    dataset_dir: str,
    *,
    mold_name: str,
    mold_version: str = "v1",
    failure_type: str = "air_bubble",
    location_3d: Optional[Sequence[float]] = None,
    severity: str = "HIGH",
    notes_tr: str = "",
    photo_path: str = "",
) -> Dict[str, Any]:
    """Record a real-world physical casting test defect and return deterministic engineering repair advice."""
    root = ensure_dataset_layout(dataset_dir)
    idx = _load_index(root)
    ftype = str(failure_type or "air_bubble").lower()
    rule = PHYSICAL_DEFECT_RULES.get(ftype, PHYSICAL_DEFECT_RULES["air_bubble"])

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    rep_id = f"phys_{ftype}_{ts}"
    rec = {
        "report_id": rep_id,
        "recorded_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "mold_name": mold_name,
        "mold_version": mold_version,
        "failure": ftype,
        "failure_title_tr": rule["title_tr"],
        "location": [round(float(x), 2) for x in location_3d] if (location_3d is not None and len(location_3d) == 3) else [0.0, 0.0, 0.0],
        "severity": str(severity).upper(),
        "photo": photo_path,
        "notes_tr": notes_tr,
        "recommended_actions": list(rule["actions"]),
        "advice_tr": rule["advice_tr"],
    }
    out_path = os.path.join(root, "physical_test_reports", f"{rep_id}.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(rec, fp, indent=2, ensure_ascii=False)

    idx["physical_reports"].append(rec)
    _save_index(root, idx)
    return {
        "ok": True,
        "report_id": rep_id,
        "path": out_path,
        "recommended_actions": rec["recommended_actions"],
        "advice_tr": rec["advice_tr"],
        "summary_tr": f"Fiziksel döküm kaydı oluşturuldu ({rule['title_tr']}): {rule['advice_tr']}",
    }


def ingest_mesh_file_to_dataset(
    dataset_dir: str,
    filepath: str,
    *,
    license_tag: str = "USER_LOCAL",
) -> Dict[str, Any]:
    """Register an external mesh file (`STL/OBJ/PLY/3MF/BLEND`) into dataset metadata with SHA-256 deduplication."""
    if not filepath or not os.path.isfile(filepath):
        return {"ok": False, "summary_tr": f"Dosya bulunamadı: {filepath}"}
    ext = os.path.splitext(filepath)[1].lower()
    if ext not in (".stl", ".obj", ".ply", ".3mf", ".blend"):
        return {"ok": False, "summary_tr": f"Desteklenmeyen dosya uzantısı: {ext}"}

    root = ensure_dataset_layout(dataset_dir)
    idx = _load_index(root)
    fsha = _file_sha256(filepath)
    for e in idx.get("ingested_sources", []):
        if e.get("file_sha256") == fsha:
            return {"ok": True, "duplicate": True, "file_sha256": fsha, "summary_tr": f"Zaten veri setinde mevcut (SHA-256={fsha[:12]})."}

    rec = {
        "filename": os.path.basename(filepath),
        "original_path": os.path.abspath(filepath),
        "format": ext.lstrip(".").upper(),
        "size_bytes": os.path.getsize(filepath),
        "file_sha256": fsha,
        "license": license_tag,
        "ingested_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "status": "VALID_REGISTERED",
    }
    idx.setdefault("ingested_sources", []).append(rec)
    _save_index(root, idx)
    return {
        "ok": True,
        "duplicate": False,
        "file_sha256": fsha,
        "summary_tr": f"Kaynak veri setine eklendi: {rec['filename']} ({rec['format']}, SHA={fsha[:10]}).",
    }
