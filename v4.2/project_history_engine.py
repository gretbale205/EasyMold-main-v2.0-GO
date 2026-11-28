# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Project Revision Snapshot & Diff History Engine (Stage 9A).

Persists read-only design snapshots under `<history_dir>/rev_NNN.json` +
`history_index.json` with deterministic content SHA-256 (excluding timestamp/uuid):
- Duplicate identical snapshots return the existing revision (no redundant rev)
- `diff_revisions(rev_a, rev_b)` reports PASS/WARNING/FAIL status transitions,
  parameter diffs, and BOM diffs
- `restore_revision_metadata(rev_n)` returns read-only metadata (never mutates scene)
- Corrupted `rev_NNN.json` or `history_index.json` handled gracefully without crash
- Never re-runs any Stage 2-8 engine or mutates PASS/WARNING/FAIL verdicts
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
import shutil
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class SnapshotMeta:
    rev: int
    timestamp: str  # ISO 8601
    label: str
    source: str  # "gate" / "manifest" / "manual" / "report"
    sha256: str
    summary_status: str  # PASS / WARNING / FAIL / SKIP / CORRUPTED
    path: str
    duplicate_of: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rev": int(self.rev),
            "timestamp": self.timestamp,
            "label": self.label,
            "source": self.source,
            "sha256": self.sha256,
            "summary_status": self.summary_status,
            "path": self.path,
        }


@dataclass
class RevisionDiff:
    rev_a: int
    rev_b: int
    status_changes: List[Dict[str, Any]] = field(default_factory=list)  # [{stage, from, to}]
    param_changes: List[Dict[str, Any]] = field(default_factory=list)   # [{path, from, to}]
    bom_changes: List[Dict[str, Any]] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rev_a": int(self.rev_a),
            "rev_b": int(self.rev_b),
            "status_changes": list(self.status_changes),
            "param_changes": list(self.param_changes),
            "bom_changes": list(self.bom_changes),
            "summary": self.summary,
        }


def _default_history_dir(scene: Any = None, history_dir: Optional[str] = None) -> str:
    if history_dir:
        return os.path.abspath(history_dir)
    try:
        import bpy
        if bpy.data.filepath:
            return os.path.join(os.path.dirname(os.path.abspath(bpy.data.filepath)), "easymold_history")
    except Exception:
        pass
    return os.path.abspath("easymold_history")


def _normalize_for_hash(obj: Any) -> Any:
    volatile = {"timestamp", "time", "uuid", "rev", "path"}
    if isinstance(obj, dict):
        return {k: _normalize_for_hash(v) for k, v in sorted(obj.items()) if k not in volatile}
    if isinstance(obj, list):
        return [_normalize_for_hash(x) for x in obj]
    return obj


def compute_snapshot_sha256(payload: Dict[str, Any]) -> str:
    """Compute deterministic SHA-256 of snapshot payload excluding volatile keys."""
    norm = _normalize_for_hash(payload)
    raw = json.dumps(norm, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _parse_scene_json(scene: Any, prop_name: str) -> Optional[dict]:
    if scene is None or not hasattr(scene, prop_name):
        return None
    raw = getattr(scene, prop_name, "")
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def _extract_snapshot_payload(
    scene: Any,
    override_payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Read existing Stage 2-8 reports & settings from `scene` (never re-runs engines)."""
    if override_payload is not None:
        return dict(override_payload)

    gate = _parse_scene_json(scene, "easymold_last_export_gate") or {}
    stage7 = _parse_scene_json(scene, "easymold_last_mech_suite_report") or {}

    stage_results: Dict[str, str] = {}
    for st in gate.get("stages", []) or []:
        stage_results[str(st.get("stage", "UNKNOWN"))] = str(st.get("status", "NO_DATA"))
    if not stage_results and stage7:
        stage_results["STAGE7_MECHANICAL_SAFETY"] = str(stage7.get("overall_status", "NO_DATA"))

    params: Dict[str, Any] = {}
    if scene is not None:
        props = getattr(scene, "easymold_props", None)
        if props is not None:
            params["mold_material"] = str(getattr(props, "mold_material", "PLA"))
            params["cast_material"] = str(getattr(props, "cast_material", "EPOXY"))
            params["mold_type"] = str(getattr(props, "mold_type", "DIRECT"))
            params["layer_height"] = round(float(getattr(props, "layer_height", 0.2)), 4)
        pset = getattr(scene, "easymold_print_settings", None)
        if pset is not None:
            bv = getattr(pset, "build_volume_mm", (220.0, 220.0, 250.0))
            params["printer"] = {
                "build_volume_mm": [round(float(bv[0]), 2), round(float(bv[1]), 2), round(float(bv[2]), 2)],
                "nozzle_diameter_mm": round(float(getattr(pset, "nozzle_diameter_mm", 0.4)), 3),
                "layer_height_mm": round(float(getattr(pset, "layer_height_mm", 0.2)), 3),
                "min_wall_thickness_mm": round(float(getattr(pset, "min_wall_thickness_mm", 0.8)), 3),
            }

    summary_status = str(
        gate.get("overall_status")
        or stage7.get("overall_status")
        or "NO_DATA"
    )
    return {
        "summary_status": summary_status,
        "stage_results": stage_results,
        "parameters": params,
        "bom": {"bolts": [], "pins": []},
        "gate": gate,
        "stage7": stage7,
    }


def _index_path(hdir: str) -> str:
    return os.path.join(hdir, "history_index.json")


def _load_index(hdir: str) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Load `history_index.json`. If corrupted, backs it up to `.bak` and returns fresh list + warning."""
    idx_p = _index_path(hdir)
    if not os.path.exists(idx_p):
        return [], None
    try:
        with open(idx_p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("history_index is not a list")
        return data, None
    except Exception:
        bak = idx_p + ".bak"
        try:
            shutil.copy2(idx_p, bak)
        except Exception:
            pass
        return [], "HISTORY_INDEX_CORRUPTED"


def _save_index(hdir: str, entries: List[Dict[str, Any]]) -> None:
    os.makedirs(hdir, exist_ok=True)
    with open(_index_path(hdir), "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)


def save_snapshot(
    scene: Any,
    label: str = "manual",
    source: str = "manual",
    history_dir: Optional[str] = None,
    payload: Optional[Dict[str, Any]] = None,
    timestamp: Optional[str] = None,
) -> SnapshotMeta:
    """Save a read-only revision snapshot. Returns existing revision if content SHA-256 matches."""
    hdir = _default_history_dir(scene, history_dir)
    os.makedirs(hdir, exist_ok=True)
    entries, _warn = _load_index(hdir)

    snap_payload = _extract_snapshot_payload(scene, override_payload=payload)
    digest = compute_snapshot_sha256(snap_payload)

    # Deduplicate: if identical content already exists, return existing revision without creating new rev
    for ent in entries:
        if ent.get("sha256") == digest and ent.get("summary_status") != "CORRUPTED":
            return SnapshotMeta(
                rev=int(ent["rev"]),
                timestamp=str(ent.get("timestamp", "")),
                label=str(ent.get("label", label)),
                source=str(ent.get("source", source)),
                sha256=digest,
                summary_status=str(ent.get("summary_status", "NO_DATA")),
                path=str(ent.get("path", "")),
                duplicate_of=int(ent["rev"]),
            )

    next_rev = (max((int(e.get("rev", 0)) for e in entries), default=0) + 1)
    ts = timestamp if timestamp is not None else datetime.now(timezone.utc).isoformat()
    summary_st = str(snap_payload.get("summary_status", "NO_DATA"))
    rev_path = os.path.join(hdir, f"rev_{next_rev:03d}.json")

    full_doc = {
        "rev": next_rev,
        "timestamp": ts,
        "label": label,
        "source": source,
        "sha256": digest,
        "summary_status": summary_st,
        "payload": snap_payload,
    }
    with open(rev_path, "w", encoding="utf-8") as f:
        json.dump(full_doc, f, ensure_ascii=False, indent=2, sort_keys=True)

    meta = SnapshotMeta(
        rev=next_rev,
        timestamp=ts,
        label=label,
        source=source,
        sha256=digest,
        summary_status=summary_st,
        path=rev_path,
    )
    entries.append(meta.to_dict())
    _save_index(hdir, entries)
    return meta


def list_revisions(history_dir: Optional[str] = None, scene: Any = None) -> List[SnapshotMeta]:
    """List all indexed revisions; marks any unparseable `rev_NNN.json` as CORRUPTED without crashing."""
    hdir = _default_history_dir(scene, history_dir)
    entries, _warn = _load_index(hdir)
    metas: List[SnapshotMeta] = []
    dirty = False

    for ent in entries:
        rev_n = int(ent.get("rev", 0))
        rpath = str(ent.get("path") or os.path.join(hdir, f"rev_{rev_n:03d}.json"))
        status = str(ent.get("summary_status", "NO_DATA"))
        if os.path.exists(rpath):
            try:
                with open(rpath, "r", encoding="utf-8") as f:
                    json.load(f)
            except Exception:
                status = "CORRUPTED"
                if ent.get("summary_status") != "CORRUPTED":
                    ent["summary_status"] = "CORRUPTED"
                    dirty = True
        metas.append(
            SnapshotMeta(
                rev=rev_n,
                timestamp=str(ent.get("timestamp", "")),
                label=str(ent.get("label", "")),
                source=str(ent.get("source", "")),
                sha256=str(ent.get("sha256", "")),
                summary_status=status,
                path=rpath,
            )
        )

    if dirty:
        try:
            _save_index(hdir, entries)
        except Exception:
            pass
    return metas


def get_revision(rev_n: int, history_dir: Optional[str] = None, scene: Any = None) -> Optional[Dict[str, Any]]:
    """Read raw snapshot document for revision `rev_n` (returns None if missing or corrupted)."""
    hdir = _default_history_dir(scene, history_dir)
    rpath = os.path.join(hdir, f"rev_{int(rev_n):03d}.json")
    if not os.path.exists(rpath):
        return None
    try:
        with open(rpath, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def restore_revision_metadata(rev_n: int, history_dir: Optional[str] = None, scene: Any = None) -> Dict[str, Any]:
    """Read-only rollback preview: returns saved parameters & status metadata without mutating the scene."""
    doc = get_revision(rev_n, history_dir=history_dir, scene=scene)
    if doc is None:
        return {"ok": False, "rev": int(rev_n), "reason": "Revizyon bulunamadı veya bozuk"}
    payload = doc.get("payload") or {}
    return {
        "ok": True,
        "rev": int(doc.get("rev", rev_n)),
        "label": str(doc.get("label", "")),
        "timestamp": str(doc.get("timestamp", "")),
        "summary_status": str(doc.get("summary_status", "NO_DATA")),
        "parameters": payload.get("parameters") or {},
        "stage_results": payload.get("stage_results") or {},
        "note": "Yalnızca salt-okunur metadata; sahne otomatik değiştirilmez (tam rollback AŞAMA 10).",
    }


def _flatten_dict(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in sorted((d or {}).items()):
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_dict(v, key))
        else:
            out[key] = v
    return out


def diff_revisions(
    rev_a: int,
    rev_b: int,
    history_dir: Optional[str] = None,
    scene: Any = None,
) -> RevisionDiff:
    """Compute structured diff between `rev_a` and `rev_b` (status transitions, params, BOM)."""
    if int(rev_a) == int(rev_b):
        return RevisionDiff(rev_a=int(rev_a), rev_b=int(rev_b), summary="Aynı revizyon — fark yok.")

    doc_a = get_revision(rev_a, history_dir=history_dir, scene=scene)
    doc_b = get_revision(rev_b, history_dir=history_dir, scene=scene)
    if doc_a is None or doc_b is None:
        return RevisionDiff(
            rev_a=int(rev_a),
            rev_b=int(rev_b),
            summary=f"Revizyon okunamadı (rev_{rev_a:03d} veya rev_{rev_b:03d} eksik/bozuk).",
        )

    pa = doc_a.get("payload") or {}
    pb = doc_b.get("payload") or {}

    # 1. Stage status transitions
    sa = pa.get("stage_results") or {}
    sb = pb.get("stage_results") or {}
    status_changes: List[Dict[str, Any]] = []
    for st in sorted(set(sa.keys()) | set(sb.keys())):
        va, vb = sa.get(st, "NO_DATA"), sb.get(st, "NO_DATA")
        if va != vb:
            status_changes.append({"stage": st, "from": va, "to": vb})

    # 2. Parameter diffs
    fa = _flatten_dict(pa.get("parameters") or {})
    fb = _flatten_dict(pb.get("parameters") or {})
    param_changes: List[Dict[str, Any]] = []
    for k in sorted(set(fa.keys()) | set(fb.keys())):
        va, vb = fa.get(k), fb.get(k)
        if va != vb:
            param_changes.append({"path": k, "from": va, "to": vb})

    # 3. BOM diffs
    ba = pa.get("bom") or {}
    bb = pb.get("bom") or {}
    bom_changes: List[Dict[str, Any]] = []
    for k in sorted(set(ba.keys()) | set(bb.keys())):
        if ba.get(k) != bb.get(k):
            bom_changes.append({"item": k, "from": ba.get(k), "to": bb.get(k)})

    summary = (
        f"Rev {rev_a} → Rev {rev_b}: {len(status_changes)} durum değişimi, "
        f"{len(param_changes)} parametre farkı, {len(bom_changes)} BOM farkı"
    )
    return RevisionDiff(
        rev_a=int(rev_a),
        rev_b=int(rev_b),
        status_changes=status_changes,
        param_changes=param_changes,
        bom_changes=bom_changes,
        summary=summary,
    )


def prune_history(max_count: int = 50, history_dir: Optional[str] = None, scene: Any = None) -> int:
    """Delete oldest revisions exceeding `max_count`. Returns number of deleted revisions."""
    hdir = _default_history_dir(scene, history_dir)
    entries, _warn = _load_index(hdir)
    limit = max(int(max_count), 1)
    if len(entries) <= limit:
        return 0

    entries_sorted = sorted(entries, key=lambda e: int(e.get("rev", 0)))
    to_remove = entries_sorted[: len(entries_sorted) - limit]
    kept = entries_sorted[len(entries_sorted) - limit :]

    removed = 0
    for ent in to_remove:
        rpath = str(ent.get("path") or os.path.join(hdir, f"rev_{int(ent.get('rev', 0)):03d}.json"))
        if os.path.exists(rpath):
            try:
                os.remove(rpath)
            except OSError:
                pass
        removed += 1

    _save_index(hdir, kept)
    return removed
