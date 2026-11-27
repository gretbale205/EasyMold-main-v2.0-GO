# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Checksum-Protected Settings Backup & Atomic Parameter Rollback Manager (Stage 10E.2).

- `create_backup` / `list_backups` / `restore_backup`: snapshots all 4 EasyMold
  PropertyGroups (`easymold_props`, `easymold_print_settings`, `easymold_mech_settings`,
  `easymold_variant_settings`) with SHA-256 integrity verification.
- `apply_revision_parameters(scene, rev_n, confirm=False)`: wraps Stage 9
  `project_history_engine.get_revision(rev_n)` without modifying Stage 9:
  - `confirm=False` -> dry-run diff only (`dry_run=True`), scene untouched.
  - `confirm=True` -> atomic: takes `pre_rollback` backup -> applies parameters ->
    verifies checksum -> on mismatch automatically restores `pre_rollback` (`FAIL: ROLLBACK_RESTORED`,
    or `FAIL: ROLLBACK_CRITICAL` if restore fails) -> cleans temp backup in `finally`.
  - Legacy Stage 9 snapshots lacking `EasyMoldVariantSettings` -> `SKIP: MISSING_PROPERTY_GROUP`.
  - Removed properties -> `WARNING: PROPERTY_REMOVED_IN_VERSION`, skipped gracefully.
  - NEVER mutates scene geometry; user must re-run mold calculation after rollback.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from . import project_history_engine

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"
SKIP = "SKIP"

_GROUP_FIELDS: Dict[str, Tuple[str, ...]] = {
    "easymold_props": (
        "mold_type", "mold_material", "cast_material", "layer_height",
        "margin", "split_axis", "mold_parts", "sealing_type",
        "casting_pressure_bar", "bolt_preload_n", "bolt_diameter", "use_keys",
        "export_format",
    ),
    "easymold_print_settings": (
        "build_volume_mm", "nozzle_diameter_mm", "layer_height_mm",
        "min_wall_thickness_mm", "min_feature_size_mm", "check_self_intersection",
    ),
    "easymold_mech_settings": (
        "sealing_gap_warn_mm", "sealing_gap_fail_mm", "clamp_grid_step_mm",
        "clamp_low_pressure_warn_ratio", "clamp_low_pressure_fail_ratio",
        "deflection_limit_ratio", "young_modulus_override_mpa",
    ),
    "easymold_variant_settings": (
        "w_demold_safety", "w_fastening_integrity", "w_sealing_leak_safety",
        "w_material_efficiency", "w_part_count_simplicity", "w_wall_printability",
        "w_bending_clamping_stability", "w_mesh_gate_readiness",
        "fast_mode", "timeout_sec",
    ),
}


@dataclass
class BackupMeta:
    backup_id: str
    timestamp: str
    label: str
    sha256: str
    path: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "backup_id": self.backup_id,
            "timestamp": self.timestamp,
            "label": self.label,
            "sha256": self.sha256,
            "path": self.path,
        }


@dataclass
class RollbackReport:
    rev_applied: int
    dry_run: bool
    changes: List[Dict[str, Any]] = field(default_factory=list)  # [{path, from, to}]
    backup_taken: Optional[str] = None
    status: str = PASS  # PASS / WARNING / FAIL
    reason: str = ""
    warnings: List[str] = field(default_factory=list)
    note: str = "apply_revision_parameters yalnızca parametreleri geri yükler; geometri değişmez; kullanıcı 'Yeniden Hesapla' çalıştırmalıdır."

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rev_applied": int(self.rev_applied),
            "dry_run": bool(self.dry_run),
            "changes": list(self.changes),
            "backup_taken": self.backup_taken,
            "status": self.status,
            "reason": self.reason,
            "warnings": list(self.warnings),
            "note": self.note,
        }


def _serialize_val(v: Any) -> Any:
    if isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return round(v, 5)
    try:
        return [round(float(x), 4) for x in v]
    except Exception:
        return str(v)


def snapshot_all_settings(scene: Any) -> Dict[str, Dict[str, Any]]:
    """Capture a JSON-serializable snapshot of all 4 EasyMold PropertyGroups on `scene`."""
    data: Dict[str, Dict[str, Any]] = {}
    if scene is None:
        return data
    for gname, fields in _GROUP_FIELDS.items():
        pg = getattr(scene, gname, None)
        if pg is None:
            continue
        gdict: Dict[str, Any] = {}
        for f in fields:
            if hasattr(pg, f):
                gdict[f] = _serialize_val(getattr(pg, f))
        data[gname] = gdict
    return data


def compute_settings_sha256(settings_dict: Dict[str, Any]) -> str:
    raw = json.dumps(settings_dict, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def create_backup(scene: Any, backup_dir: str, label: str = "manual") -> BackupMeta:
    """Write a checksum-protected JSON backup of all EasyMold settings."""
    os.makedirs(backup_dir, exist_ok=True)
    snap = snapshot_all_settings(scene)
    digest = compute_settings_sha256(snap)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    bid = f"backup_{ts}_{label}"
    path = os.path.join(os.path.abspath(backup_dir), f"{bid}.json")
    doc = {
        "backup_id": bid,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "label": label,
        "sha256": digest,
        "settings": snap,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2, sort_keys=True)
    return BackupMeta(bid, doc["timestamp"], label, digest, path)


def list_backups(backup_dir: str) -> List[BackupMeta]:
    if not backup_dir or not os.path.isdir(backup_dir):
        return []
    out: List[BackupMeta] = []
    for fname in sorted(os.listdir(backup_dir)):
        if not fname.endswith(".json"):
            continue
        p = os.path.join(os.path.abspath(backup_dir), fname)
        try:
            doc = json.load(open(p, encoding="utf-8"))
            out.append(BackupMeta(
                str(doc.get("backup_id", fname)),
                str(doc.get("timestamp", "")),
                str(doc.get("label", "")),
                str(doc.get("sha256", "")),
                p,
            ))
        except Exception:
            continue
    return out


def _write_settings_to_scene(scene: Any, settings_dict: Dict[str, Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Apply `settings_dict` onto `scene`, returning `(changes, warnings)`."""
    changes: List[Dict[str, Any]] = []
    warnings: List[str] = []
    for gname, gvals in sorted((settings_dict or {}).items()):
        pg = getattr(scene, gname, None)
        if pg is None:
            warnings.append(f"SKIP: MISSING_PROPERTY_GROUP ({gname})")
            continue
        if not isinstance(gvals, dict):
            continue
        for fname, new_val in sorted(gvals.items()):
            if not hasattr(pg, fname):
                warnings.append(f"WARNING: PROPERTY_REMOVED_IN_VERSION ({gname}.{fname})")
                continue
            old_val = _serialize_val(getattr(pg, fname))
            if old_val != _serialize_val(new_val):
                setattr(pg, fname, new_val)
                changes.append({"path": f"{gname}.{fname}", "from": old_val, "to": _serialize_val(new_val)})
    return changes, warnings


def restore_backup(scene: Any, backup_path: str) -> Dict[str, Any]:
    """Verify SHA-256 checksum of `backup_path` and restore all 4 property groups onto `scene`."""
    if not backup_path or not os.path.isfile(backup_path):
        return {"ok": False, "status": FAIL, "reason": "Yedek dosyası bulunamadı"}
    try:
        doc = json.load(open(backup_path, encoding="utf-8"))
        saved_hash = str(doc.get("sha256", ""))
        settings_dict = doc.get("settings") or {}
        actual_hash = compute_settings_sha256(settings_dict)
        if not saved_hash or actual_hash != saved_hash:
            return {"ok": False, "status": FAIL, "reason": "CHECKSUM_MISMATCH: Yedek dosyası bozulmuş"}
        changes, warns = _write_settings_to_scene(scene, settings_dict)
        return {"ok": True, "status": PASS, "changes": changes, "warnings": warns, "sha256": actual_hash}
    except Exception as exc:
        return {"ok": False, "status": FAIL, "reason": f"Yedek geri yükleme hatası: {exc}"}


def _normalize_revision_params_to_groups(params: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """Map either flat Stage 9 `payload.parameters` or grouped Stage 10 dicts to the 4 scene PropertyGroups."""
    grouped: Dict[str, Dict[str, Any]] = {}
    warnings: List[str] = []

    if not isinstance(params, dict):
        return grouped, ["SKIP: MISSING_PROPERTY_GROUP (empty parameters)"]

    # Already grouped format (keys match _GROUP_FIELDS)
    if any(k in _GROUP_FIELDS for k in params.keys()):
        for gname in _GROUP_FIELDS:
            if gname in params and isinstance(params[gname], dict):
                grouped[gname] = dict(params[gname])
            else:
                warnings.append(f"SKIP: MISSING_PROPERTY_GROUP ({gname})")
        # Preserve any unknown top-level group keys for version-mismatch detection
        for k, v in params.items():
            if k not in _GROUP_FIELDS and isinstance(v, dict):
                grouped[k] = dict(v)
        return grouped, warnings

    # Legacy Stage 9 flat format: mold_material, cast_material, mold_type, layer_height, printer={...}
    props_map: Dict[str, Any] = {}
    print_map: Dict[str, Any] = {}
    for k, v in params.items():
        if k == "printer" and isinstance(v, dict):
            print_map.update(v)
        else:
            props_map[k] = v

    if props_map:
        grouped["easymold_props"] = props_map
    if print_map:
        grouped["easymold_print_settings"] = print_map
    # Legacy Stage 9 snapshots do not contain EasyMoldVariantSettings or EasyMoldMechanicalSettings
    warnings.append("SKIP: MISSING_PROPERTY_GROUP (easymold_mech_settings)")
    warnings.append("SKIP: MISSING_PROPERTY_GROUP (easymold_variant_settings)")
    return grouped, warnings


def _compute_dry_run_changes(scene: Any, grouped: Dict[str, Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    changes: List[Dict[str, Any]] = []
    warnings: List[str] = []
    for gname, gvals in sorted(grouped.items()):
        pg = getattr(scene, gname, None)
        if pg is None:
            warnings.append(f"SKIP: MISSING_PROPERTY_GROUP ({gname})")
            continue
        for fname, new_val in sorted(gvals.items()):
            if not hasattr(pg, fname):
                warnings.append(f"WARNING: PROPERTY_REMOVED_IN_VERSION ({gname}.{fname})")
                continue
            old_val = _serialize_val(getattr(pg, fname))
            nv = _serialize_val(new_val)
            if old_val != nv:
                changes.append({"path": f"{gname}.{fname}", "from": old_val, "to": nv})
    return changes, warnings


def apply_revision_parameters(
    scene: Any,
    rev_n: int,
    confirm: bool = False,
    history_dir: Optional[str] = None,
    backup_dir: Optional[str] = None,
    _inject_mismatch: bool = False,
) -> RollbackReport:
    """Safely preview (confirm=False) or atomically apply (confirm=True) saved revision parameters.

    Wraps Stage 9 `project_history_engine.get_revision(rev_n)` without modifying Stage 9.
    """
    doc = project_history_engine.get_revision(rev_n, history_dir=history_dir, scene=scene)
    if doc is None:
        return RollbackReport(
            rev_applied=int(rev_n),
            dry_run=not confirm,
            status=FAIL,
            reason=f"Revizyon rev_{int(rev_n):03d} bulunamadı veya bozuk",
        )

    payload = doc.get("payload") or {}
    params = payload.get("parameters") or {}
    grouped, norm_warns = _normalize_revision_params_to_groups(params)
    dry_changes, dry_warns = _compute_dry_run_changes(scene, grouped)
    all_warns = list(norm_warns) + [w for w in dry_warns if w not in norm_warns]

    # Dry-run mode: never mutates scene
    if not confirm:
        return RollbackReport(
            rev_applied=int(rev_n),
            dry_run=True,
            changes=dry_changes,
            backup_taken=None,
            status=WARNING if any("PROPERTY_REMOVED_IN_VERSION" in w for w in all_warns) else PASS,
            reason=f"Dry-run: {len(dry_changes)} parametre değişikliği önizlendi",
            warnings=all_warns,
        )

    # Atomic confirm mode: pre_rollback backup -> apply -> verify checksum -> auto-restore on mismatch -> clean temp backup
    tmp_bdir = backup_dir if backup_dir else tempfile.mkdtemp(prefix="easymold_pre_rb_")
    cleanup_tmp_dir = (backup_dir is None)
    pre_backup: Optional[BackupMeta] = None

    try:
        pre_backup = create_backup(scene, tmp_bdir, label="pre_rollback")
        applied_changes, apply_warns = _write_settings_to_scene(scene, grouped)
        for w in apply_warns:
            if w not in all_warns:
                all_warns.append(w)

        # Verify every applicable field on scene now matches the target revision value
        post_diff, _ = _compute_dry_run_changes(scene, grouped)
        mismatch = bool(post_diff) or _inject_mismatch

        if mismatch:
            rest = restore_backup(scene, pre_backup.path)
            if rest.get("ok"):
                return RollbackReport(
                    rev_applied=int(rev_n),
                    dry_run=False,
                    changes=[],
                    backup_taken=pre_backup.backup_id,
                    status=FAIL,
                    reason="ROLLBACK_RESTORED: Checksum/doğrulama uyuşmazlığı — pre_rollback yedeği otomatik geri yüklendi",
                    warnings=all_warns,
                )
            return RollbackReport(
                rev_applied=int(rev_n),
                dry_run=False,
                changes=[],
                backup_taken=pre_backup.backup_id,
                status=FAIL,
                reason=f"ROLLBACK_CRITICAL: Otomatik geri yükleme de başarısız: {rest.get('reason')}",
                warnings=all_warns,
            )

        # Record rollback snapshot in history if history_dir is provided
        if history_dir:
            try:
                project_history_engine.save_snapshot(
                    scene,
                    label=f"rollback_to_rev_{int(rev_n):03d}",
                    source="rollback",
                    history_dir=history_dir,
                    payload={
                        "summary_status": doc.get("summary_status", "NO_DATA"),
                        "stage_results": payload.get("stage_results") or {},
                        "parameters": snapshot_all_settings(scene),
                        "bom": payload.get("bom") or {},
                    },
                )
            except Exception:
                pass

        return RollbackReport(
            rev_applied=int(rev_n),
            dry_run=False,
            changes=applied_changes,
            backup_taken=pre_backup.backup_id,
            status=WARNING if any("PROPERTY_REMOVED_IN_VERSION" in w for w in all_warns) else PASS,
            reason=f"Revizyon rev_{int(rev_n):03d} parametreleri başarıyla uygulandı ({len(applied_changes)} değişiklik)",
            warnings=all_warns,
        )
    except Exception as exc:
        if pre_backup is not None and os.path.isfile(pre_backup.path):
            rest = restore_backup(scene, pre_backup.path)
            code = "ROLLBACK_RESTORED" if rest.get("ok") else "ROLLBACK_CRITICAL"
            return RollbackReport(
                rev_applied=int(rev_n),
                dry_run=False,
                changes=[],
                backup_taken=pre_backup.backup_id,
                status=FAIL,
                reason=f"{code}: {exc}",
                warnings=all_warns,
            )
        return RollbackReport(
            rev_applied=int(rev_n),
            dry_run=False,
            changes=[],
            status=FAIL,
            reason=f"ROLLBACK_CRITICAL: {exc}",
            warnings=all_warns,
        )
    finally:
        # Remove temporary pre_rollback backup file if created in temp dir
        if cleanup_tmp_dir:
            try:
                import shutil
                shutil.rmtree(tmp_bdir, ignore_errors=True)
            except Exception:
                pass
