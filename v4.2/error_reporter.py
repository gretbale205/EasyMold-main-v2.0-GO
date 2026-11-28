# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Structured Error Reporter, Clipboard/TXT Exporter & Safe Auto-Fix (Stage 11D).

Implements Stage 11D safety rules:
1. Mandatory Pre-Auto-Fix Backup (Rule 1):
   `auto_fix_object_errors()` ALWAYS calls `backup_manager.create_backup(scene, ..., label="pre_auto_fix")`
   and snapshots the target mesh BEFORE touching geometry. Any exception triggers
   atomic rollback (`backup_manager.restore_backup` + mesh restore).
2. Headless Clipboard & Downloads Fallback (Rule 2):
   - `wm.clipboard` is guarded by headless check + `try/except`, returning
     `WARNING: CLIPBOARD_UNAVAILABLE_HEADLESS` instead of crashing.
   - `~/Downloads` is checked with `os.path.isdir()` + writability; if unavailable,
     transparently falls back to `tempfile.gettempdir()` and reports the exact path.
3. Copy/Paste Friendly Structured Report Format (Rule 3):
   `=== EASYMOLD HATA RAPORU ===` header with timestamp, error code, detection,
   suggested fixes, and Blender/EasyMold versions.
"""
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import os
import tempfile
from typing import Any, Dict, List, Optional

import bmesh
import bpy

from . import backup_manager

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"
SKIP = "SKIP"

CLIPBOARD_HEADLESS_WARNING = "WARNING: CLIPBOARD_UNAVAILABLE_HEADLESS"
EASYMOLD_VERSION = "2.0.0"


@dataclass
class ErrorDiagnosis:
    object_name: str
    error_code: str
    detection: str
    non_manifold_edges: int = 0
    flipped_normals: bool = False
    degenerate_faces: int = 0
    suggestions: List[str] = field(default_factory=list)
    formatted_report: str = ""
    status: str = PASS

    def to_dict(self) -> Dict[str, Any]:
        return {
            "object_name": self.object_name,
            "error_code": self.error_code,
            "detection": self.detection,
            "non_manifold_edges": int(self.non_manifold_edges),
            "flipped_normals": bool(self.flipped_normals),
            "degenerate_faces": int(self.degenerate_faces),
            "suggestions": list(self.suggestions),
            "formatted_report": self.formatted_report,
            "status": self.status,
        }


@dataclass
class AutoFixReport:
    object_name: str
    status: str  # PASS / WARNING / FAIL / SKIP
    backup_id: str = ""
    backup_path: str = ""
    geometry_changed: bool = False
    is_manifold_after: bool = False
    non_manifold_before: int = 0
    non_manifold_after: int = 0
    actions_taken: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    summary_tr: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "object_name": self.object_name,
            "status": self.status,
            "backup_id": self.backup_id,
            "backup_path": self.backup_path,
            "geometry_changed": bool(self.geometry_changed),
            "is_manifold_after": bool(self.is_manifold_after),
            "non_manifold_before": int(self.non_manifold_before),
            "non_manifold_after": int(self.non_manifold_after),
            "actions_taken": list(self.actions_taken),
            "warnings": list(self.warnings),
            "reasons": list(self.reasons),
            "summary_tr": self.summary_tr,
        }


def _blender_version_str() -> str:
    try:
        v = bpy.app.version
        return f"{v[0]}.{v[1]}.{v[2]}"
    except Exception:
        return "5.3.0"


def _mesh_hash(mesh: Any) -> str:
    h = hashlib.sha256()
    for v in mesh.vertices:
        h.update(f"{v.co.x:.5f},{v.co.y:.5f},{v.co.z:.5f};".encode())
    h.update(f"|f={len(mesh.polygons)}".encode())
    return h.hexdigest()[:16]


def format_error_report(
    error_code: str,
    detection: str,
    suggestions: Optional[List[str]] = None,
    *,
    timestamp: Optional[str] = None,
) -> str:
    """Format a clean, copy/paste-friendly Turkish error report (Rule 3)."""
    ts = timestamp if timestamp is not None else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sug_list = suggestions if suggestions else ["Otomatik Düzelt (Auto-Fix) butonunu kullanın."]
    sug_lines = "\n".join(f"- {s}" for s in sug_list)
    return (
        "=== EASYMOLD HATA RAPORU ===\n"
        f"Tarih: {ts}\n"
        f"Hata Kodu: {error_code}\n"
        f"Tespit: {detection}\n\n"
        "[Önerilen Düzeltme]:\n"
        f"{sug_lines}\n\n"
        "[Sistem Detayları]:\n"
        f"Blender: {_blender_version_str()}, EasyMold: {EASYMOLD_VERSION}\n"
    )


def diagnose_object_errors(obj: Any) -> ErrorDiagnosis:
    """Inspect a Blender mesh object for non-manifold edges, flipped normals, and degenerate faces."""
    if obj is None or getattr(obj, "type", None) != "MESH" or getattr(obj, "data", None) is None:
        code = "INVALID_OR_MISSING_MESH"
        det = "Aktif geçerli bir 3D mesh nesnesi bulunamadı."
        sugs = ["Sahneye bir 3D mesh seçin ve tekrar deneyin."]
        return ErrorDiagnosis(
            object_name=getattr(obj, "name", "NONE"),
            error_code=code,
            detection=det,
            suggestions=sugs,
            formatted_report=format_error_report(code, det, sugs),
            status=WARNING,
        )

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
        degen = sum(1 for f in bm.faces if f.calc_area() < 1e-8)
        vol = float(bm.calc_volume(signed=True)) if len(bm.faces) > 0 else 0.0
        flipped = (non_manifold == 0 and vol < -1e-6)
    finally:
        bm.free()

    if non_manifold > 0:
        code = "NON_MANIFOLD_EDGES"
        det = f"{non_manifold} adet açık/non-manifold kenar bulundu."
        sugs = ["Otomatik Düzelt (Auto-Fix) butonunu kullanın."]
        status = FAIL
    elif flipped:
        code = "FLIPPED_NORMALS"
        det = "Mesh normalleri içe dönük (negatif hacim tespit edildi)."
        sugs = ["Otomatik Düzelt (Auto-Fix) butonuyla normalleri dışa çevirin."]
        status = FAIL
    elif degen > 0:
        code = "DEGENERATE_GEOMETRY"
        det = f"{degen} adet sıfır alanlı/bozuk yüzey tespit edildi."
        sugs = ["Otomatik Düzelt (Auto-Fix) butonuyla bozuk yüzeyleri temizleyin."]
        status = WARNING
    else:
        code = "NO_CRITICAL_ERRORS"
        det = f"{obj.name}: Mesh manifold ve normal yönü düzgün."
        sugs = ["İşleme devam edebilirsiniz."]
        status = PASS

    return ErrorDiagnosis(
        object_name=obj.name,
        error_code=code,
        detection=det,
        non_manifold_edges=non_manifold,
        flipped_normals=flipped,
        degenerate_faces=degen,
        suggestions=sugs,
        formatted_report=format_error_report(code, det, sugs),
        status=status,
    )


def copy_error_to_clipboard(
    report_text: str,
    context: Any = None,
    *,
    force_headless: bool = False,
) -> Dict[str, Any]:
    """Copy report text to Blender clipboard with headless-safe fallback (Rule 2)."""
    ctx = context if context is not None else bpy.context
    is_headless = force_headless or ctx is None or getattr(ctx, "window", None) is None
    if is_headless:
        return {
            "ok": False,
            "status": WARNING,
            "warning": CLIPBOARD_HEADLESS_WARNING,
            "summary_tr": f"{CLIPBOARD_HEADLESS_WARNING} (Headless modda pano erişimi yok; TXT indirmeyi kullanın).",
        }

    try:
        wm = getattr(ctx, "window_manager", None)
        if wm is None:
            raise RuntimeError("window_manager unavailable")
        wm.clipboard = str(report_text)
        return {
            "ok": True,
            "status": PASS,
            "warning": "",
            "summary_tr": "Hata raporu panoya kopyalandı.",
        }
    except Exception as exc:
        return {
            "ok": False,
            "status": WARNING,
            "warning": CLIPBOARD_HEADLESS_WARNING,
            "summary_tr": f"{CLIPBOARD_HEADLESS_WARNING}: {exc}",
        }


def download_error_txt(
    report_text: str,
    *,
    downloads_dir: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Save error report to `~/Downloads/easymold_error_YYYYMMDD_HHMMSS.txt`, falling back to temp dir (Rule 2)."""
    dt = now if now is not None else datetime.now()
    fname = f"easymold_error_{dt.strftime('%Y%m%d_%H%M%S')}.txt"
    primary_dir = downloads_dir if downloads_dir is not None else os.path.expanduser("~/Downloads")

    used_fallback = False
    target_dir = primary_dir
    if not (target_dir and os.path.isdir(target_dir)):
        target_dir = tempfile.gettempdir()
        used_fallback = True

    out_path = os.path.join(target_dir, fname)
    try:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(report_text)
    except Exception:
        target_dir = tempfile.gettempdir()
        used_fallback = True
        out_path = os.path.join(target_dir, fname)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(report_text)

    status = WARNING if used_fallback else PASS
    summary = (
        f"İndirilenler klasörü erişilemedi; hata raporu geçici dizine kaydedildi: {out_path}"
        if used_fallback
        else f"Hata raporu kaydedildi: {out_path}"
    )
    return {
        "ok": True,
        "status": status,
        "file_path": out_path,
        "used_fallback": used_fallback,
        "summary_tr": summary,
    }


def auto_fix_object_errors(
    obj: Any,
    context: Any = None,
    *,
    backup_dir: Optional[str] = None,
    inject_fault: Optional[str] = None,
) -> AutoFixReport:
    """Safely auto-fix mesh errors with mandatory `pre_auto_fix` backup and rollback on error (Rule 1)."""
    if obj is None or getattr(obj, "type", None) != "MESH" or getattr(obj, "data", None) is None:
        return AutoFixReport(
            object_name=getattr(obj, "name", "NONE"),
            status=SKIP,
            reasons=["Aktif geçerli mesh yok — otomatik düzeltme atlandı (SKIP)."],
            summary_tr="Otomatik düzeltme atlandı: geçerli mesh seçili değil.",
        )

    ctx = context if context is not None else bpy.context
    scene = getattr(ctx, "scene", None)
    bdir = backup_dir if backup_dir is not None else os.path.join(tempfile.gettempdir(), "easymold_backups")

    # Rule 1: First line — mandatory `pre_auto_fix` backup via backup_manager
    bmeta = backup_manager.create_backup(scene, bdir, label="pre_auto_fix")

    # Snapshot original mesh data so any exception restores geometry 100% atomically
    orig_mesh_backup = obj.data.copy()
    orig_mesh_backup.name = f"EM_PreAutoFix_{obj.name}"
    hash_before = _mesh_hash(obj.data)

    actions: List[str] = [f"Düzeltme öncesi yedek alındı: pre_auto_fix.zip ({bmeta.backup_id})"]
    warnings: List[str] = []

    try:
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()

            nm_before = sum(1 for e in bm.edges if not e.is_manifold)

            # 1. Remove duplicate vertices & dissolve zero-area degenerate faces
            bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=0.01)
            bmesh.ops.dissolve_degenerate(bm, dist=1e-4, edges=bm.edges[:])

            # 2. Fill boundary / non-manifold holes
            open_edges = [e for e in bm.edges if e.is_boundary]
            if open_edges:
                bmesh.ops.holes_fill(bm, edges=open_edges, sides=0)
                actions.append(f"{len(open_edges)} açık kenar/delik kapatıldı.")

            # 3. Recalculate normals outward and verify positive signed volume
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
            bm.normal_update()
            if len(bm.faces) > 0 and bm.calc_volume(signed=True) < 0.0:
                bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
                bm.normal_update()
                actions.append("Ters çevrilmiş normaller dışa döndürüldü.")

            if inject_fault == "during_fix":
                raise RuntimeError("INJECTED_AUTO_FIX_FAULT")

            bm.edges.ensure_lookup_table()
            nm_after = sum(1 for e in bm.edges if not e.is_manifold)
            is_manifold = (nm_after == 0 and len(bm.faces) > 0)

            bm.to_mesh(obj.data)
        finally:
            bm.free()

        obj.data.update()
        hash_after = _mesh_hash(obj.data)
        geom_changed = (hash_after != hash_before)

        if geom_changed:
            warnings.append("GEOMETRY_MODIFIED_UNDO_OR_RESTORE_BACKUP")
            actions.append("Geometri güncellendi. İşlemi geri almak için Ctrl+Z veya yedeği yükleyin.")

        status = PASS if is_manifold else WARNING
        summary = (
            f"Otomatik düzeltme [{status}]: Düzeltme öncesi yedek alındı: pre_auto_fix.zip. "
            f"Non-manifold kenar: {nm_before} -> {nm_after} (manifold={is_manifold}). "
            + ("İşlemi geri almak için Ctrl+Z veya yedeği yükleyin." if geom_changed else "Geometri değişmedi.")
        )

        return AutoFixReport(
            object_name=obj.name,
            status=status,
            backup_id=bmeta.backup_id,
            backup_path=bmeta.path,
            geometry_changed=geom_changed,
            is_manifold_after=is_manifold,
            non_manifold_before=nm_before,
            non_manifold_after=nm_after,
            actions_taken=actions,
            warnings=warnings,
            summary_tr=summary,
        )

    except Exception as exc:
        # Atomic rollback: restore both settings backup AND original mesh geometry
        try:
            backup_manager.restore_backup(scene, bmeta.path)
        except Exception:
            pass
        try:
            bm_r = bmesh.new()
            bm_r.from_mesh(orig_mesh_backup)
            bm_r.to_mesh(obj.data)
            bm_r.free()
            obj.data.update()
        except Exception:
            pass
        return AutoFixReport(
            object_name=obj.name,
            status=FAIL,
            backup_id=bmeta.backup_id,
            backup_path=bmeta.path,
            geometry_changed=False,
            is_manifold_after=False,
            actions_taken=actions,
            warnings=["AUTO_FIX_ROLLED_BACK"],
            reasons=[f"Otomatik düzeltme hata nedeniyle geri alındı (pre_auto_fix geri yüklendi): {exc}"],
            summary_tr=f"Otomatik düzeltme başarısız, orijinal geometri ve pre_auto_fix yedeği geri yüklendi: {exc}",
        )
    finally:
        try:
            if orig_mesh_backup.name in bpy.data.meshes and orig_mesh_backup.users == 0:
                bpy.data.meshes.remove(orig_mesh_backup)
        except Exception:
            pass
