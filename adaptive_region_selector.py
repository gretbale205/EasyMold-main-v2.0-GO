# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""
EasyMold v6.3.0 / v7.0.0 – Adaptive Regional Candidate Selector
---------------------------------------------------------------
First-class regional & free-form mold candidate orchestrator for Blender 5.3.

Purpose:
- Use the existing regional/free-form mold engine as a first-class workflow.
- Evaluate several geometrically diverse regional strategies instead of stopping
  at the first candidate that happens to report production_ready.
- Enforce explicit time/iteration/RAM budgets between candidate runs.
- Keep only the best candidate collection; clean losing candidate objects/meshes
  and wire active group UUID metadata cleanly into the scene without touching source data.
- Never convert WARNING/FAIL/INCONCLUSIVE into a production-ready result.
- When all rigid regional candidates fail on high-undercut organic sculptures, also
  surface a concrete Silicone + Mother Mold alternative summary so the user sees >= 2
  engineering alternatives or exact reasons why no rigid candidate qualified.
"""

from __future__ import annotations

import copy
import gc
import logging
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import bpy

from . import auto_mold_orchestrator as amo
from . import memory_manager as mm
from . import regional_freeform_mold_engine as rfme

_LOG = logging.getLogger("easymold.adaptive_region_selector")

ENGINE_VERSION = "7.0.0"
DEFAULT_MAX_CANDIDATES = 3
DEFAULT_SOFT_RSS_MB = 2400.0
DEFAULT_HARD_RSS_MB = 4200.0
DEFAULT_MIN_AVAILABLE_MB = 1800.0


def _collection_for_result(result: Dict[str, Any]):
    """Resolve a candidate collection conservatively from the engine result."""
    name = result.get("collection_name") or result.get("collection")
    if isinstance(name, str):
        return bpy.data.collections.get(name)
    if hasattr(name, "objects"):
        return name
    return None


def _remove_collection_safely(collection) -> None:
    """Remove candidate-only objects and orphan meshes without touching source data."""
    if collection is None:
        return
    try:
        for obj in list(collection.objects):
            try:
                data = getattr(obj, "data", None)
                bpy.data.objects.remove(obj, do_unlink=True)
                if data is not None and getattr(data, "users", 1) == 0:
                    if data.__class__.__name__ == "Mesh":
                        bpy.data.meshes.remove(data)
            except Exception:
                _LOG.exception("Candidate object cleanup failed")
        try:
            bpy.data.collections.remove(collection)
        except Exception:
            pass
    finally:
        try:
            mm.clear_caches(run_gc=False)
            gc.collect()
        except Exception:
            pass


def _qa_fail_count(result: Dict[str, Any]) -> int:
    """Count FAIL, ERROR, and INCONCLUSIVE checks (INCONCLUSIVE never outranks PASS)."""
    qa = result.get("qa_report") or {}
    if hasattr(qa, "to_dict"):
        qa = qa.to_dict()
    checks = qa.get("checks", []) if isinstance(qa, dict) else []
    count = 0
    for check in checks:
        status = str(check.get("status", "")).upper()
        if status in {"FAIL", "ERROR", "INCONCLUSIVE"}:
            count += 1
    return count


def _candidate_rank(result: Dict[str, Any]) -> Tuple[int, int, int, float, float]:
    """
    Lexicographic hard-constraints-first ranking:
    1) production_ready candidates first (hard constraints gate)
    2) fewer QA FAIL / INCONCLUSIVE counts
    3) fewer pieces (only after validity)
    4) lower reported elapsed time
    5) deterministic strategy id tie-break
    """
    ready = bool(result.get("production_ready", False))
    fails = _qa_fail_count(result)
    pieces = int(result.get("piece_count", 10**9) or 10**9)
    elapsed = float(result.get("elapsed_s", 10**9) or 10**9)
    sid = str(result.get("strategy_id", result.get("title_tr", "")))
    stable_id = sum((i + 1) * ord(ch) for i, ch in enumerate(sid))
    return (0 if ready else 1, fails, pieces if ready else 10**9, elapsed, float(stable_id))


def _diverse_strategy_set(max_candidates: int) -> List[Any]:
    """Select bounded, structurally different presets; never launch all 10 blindly."""
    all_strategies = list(rfme.get_10_diverse_strategies() or [])
    if not all_strategies:
        return []

    preferred_indices = [0, 1, 4, 7, 9]
    selected = []
    for idx in preferred_indices:
        if idx < len(all_strategies) and all_strategies[idx] not in selected:
            selected.append(all_strategies[idx])
        if len(selected) >= max_candidates:
            break

    if len(selected) < max_candidates:
        for strategy in all_strategies:
            if strategy not in selected:
                selected.append(strategy)
            if len(selected) >= max_candidates:
                break
    return selected[:max_candidates]


def _bounded_strategy(strategy: Any, max_pieces: int, max_rounds: int) -> Any:
    """Clone a strategy and apply safe, explicit search caps without mutating presets."""
    candidate = copy.copy(strategy)
    if hasattr(candidate, "max_pieces"):
        candidate.max_pieces = max(4, min(int(candidate.max_pieces), int(max_pieces)))
    if hasattr(candidate, "max_recursive_rounds"):
        candidate.max_recursive_rounds = max(1, min(int(candidate.max_recursive_rounds), int(max_rounds)))
    return candidate


def generate_best_regional_candidate(
    source: Any,
    props: Any = None,
    *,
    context: Any = None,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    max_pieces: int = 64,
    max_recursive_rounds: int = 8,
    max_seconds: float = 900.0,
    max_iterations: int = 12,
    soft_rss_mb: float = DEFAULT_SOFT_RSS_MB,
    hard_rss_mb: float = DEFAULT_HARD_RSS_MB,
    min_available_mb: float = DEFAULT_MIN_AVAILABLE_MB,
    keep_failed_best: bool = True,
) -> Dict[str, Any]:
    """
    Run a bounded set of diverse regional/free-form strategies and retain the best candidate.

    Returns:
      {
        "ok": bool,
        "production_ready": bool,
        "result": engine result or None,
        "collection": Blender Collection or None,
        "candidates": compact candidate summaries,
        "alternatives": top-2 distinct engineering alternatives (or failure reasons),
        "stopped_reason": str,
        "memory": telemetry,
        "warning": str,
        "engine_version": str,
      }

    A candidate is production-ready ONLY if the regional engine itself reports
    production_ready=True (independent QA PASS with zero FAIL/INCONCLUSIVE).
    """
    if source is None or getattr(source, "type", None) != "MESH":
        return {
            "ok": False, "production_ready": False, "result": None,
            "collection": None, "candidates": [], "alternatives": [],
            "stopped_reason": "Geçerli bir MESH kaynak nesne seçilmedi.",
            "warning": "Geçerli kaynak mesh bulunamadı.",
            "engine_version": ENGINE_VERSION,
        }

    ctx = context if context is not None else bpy.context
    count = max(1, min(int(max_candidates), 5))
    strategies = _diverse_strategy_set(count)
    if not strategies:
        return {
            "ok": False, "production_ready": False, "result": None,
            "collection": None, "candidates": [], "alternatives": [],
            "stopped_reason": "Regional engine strateji listesi boş.",
            "warning": "Strateji listesi boş.",
            "engine_version": ENGINE_VERSION,
        }

    guard = mm.ExecutionGuard(
        label="EasyMold adaptive regional search",
        max_seconds=max_seconds,
        max_iterations=max_iterations,
        soft_rss_mb=soft_rss_mb,
        hard_rss_mb=hard_rss_mb,
    )

    best_result: Optional[Dict[str, Any]] = None
    best_collection = None
    best_rank = None
    summaries: List[Dict[str, Any]] = []
    stopped_reason = ""
    t0 = time.perf_counter()

    for index, raw_strategy in enumerate(strategies, 1):
        coll = None
        try:
            guard.tick(f"before candidate {index}")
            memory = mm.get_system_memory_info()
            if memory.get("process_rss_mb", 0.0) >= hard_rss_mb:
                stopped_reason = (
                    f"Sert RAM sınırı nedeniyle durduruldu "
                    f"(RSS={memory.get('process_rss_mb', 0):.0f} MB)."
                )
                break
            if memory.get("system_avail_mb", 0.0) > 0 and memory["system_avail_mb"] < min_available_mb:
                mm.enforce_memory_budget(
                    soft_rss_mb=soft_rss_mb,
                    min_avail_ram_mb=min_available_mb,
                    force=True,
                )
                memory = mm.get_system_memory_info()
                if memory.get("system_avail_mb", 0.0) > 0 and memory["system_avail_mb"] < min_available_mb:
                    stopped_reason = "Sistem boş RAM sınırı nedeniyle yeni aday başlatılmadı."
                    break

            strategy = _bounded_strategy(raw_strategy, max_pieces, max_recursive_rounds)
            sid = str(getattr(strategy, "strategy_id", f"candidate_{index}"))
            collection_name = f"EM_v7_{sid}_{uuid.uuid4().hex[:8]}"

            with mm.MemoryScope(f"v7_candidate_{index}", clear_on_exit=False):
                result = rfme.build_verified_regional_mold(
                    source,
                    strategy,
                    props,
                    collection_name=collection_name,
                    context=ctx,
                )

            if not isinstance(result, dict):
                result = {"ok": False, "production_ready": False, "error": "Regional engine invalid result"}
            result.setdefault("strategy_id", sid)
            result.setdefault("title_tr", str(getattr(strategy, "title_tr", sid)))
            result.setdefault("piece_count", 0)
            result.setdefault("elapsed_s", round(time.perf_counter() - t0, 2))

            coll = bpy.data.collections.get(collection_name) or _collection_for_result(result)
            rank = _candidate_rank(result)
            summaries.append({
                "strategy_id": sid,
                "title_tr": result.get("title_tr", sid),
                "ok": bool(result.get("ok", False)),
                "production_ready": bool(result.get("production_ready", False)),
                "piece_count": int(result.get("piece_count", 0) or 0),
                "qa_fail_count": _qa_fail_count(result),
                "elapsed_s": float(result.get("elapsed_s", 0.0) or 0.0),
                "collection_name": coll.name if coll else "",
                "error": str(result.get("error", ""))[:500],
            })

            if not bool(result.get("ok", False)) or coll is None:
                _remove_collection_safely(coll)
                continue

            if best_rank is None or rank < best_rank:
                old_collection = best_collection
                best_result = result
                best_collection = coll
                best_rank = rank
                if old_collection is not None and old_collection != best_collection:
                    _remove_collection_safely(old_collection)
            else:
                _remove_collection_safely(coll)

            mm.clear_caches(run_gc=False)
            gc.collect()
            guard.tick(f"after candidate {index}")

        except mm.ExecutionBudgetExceeded as exc:
            stopped_reason = str(exc)
            if coll is not None and coll != best_collection:
                _remove_collection_safely(coll)
            break
        except Exception as exc:
            _LOG.exception("Adaptive regional candidate %s failed", index)
            if coll is not None and coll != best_collection:
                _remove_collection_safely(coll)
            summaries.append({
                "strategy_id": str(getattr(raw_strategy, "strategy_id", index)),
                "ok": False,
                "production_ready": False,
                "piece_count": 0,
                "qa_fail_count": 99,
                "error": f"{type(exc).__name__}: {exc}"[:500],
            })
            mm.clear_caches(run_gc=False)
            gc.collect()
            continue

    # Verify best_collection is still alive in bpy.data.collections
    if best_collection is not None:
        try:
            _ = best_collection.name
            if best_collection.name not in bpy.data.collections:
                best_collection = None
        except ReferenceError:
            best_collection = None

    ready = bool(best_result and best_result.get("production_ready", False) and best_collection is not None)
    if (not ready) and (not keep_failed_best) and best_collection is not None:
        _remove_collection_safely(best_collection)
        best_collection = None
        best_result = None

    # Wire active mold group metadata cleanly on retained collection (so Export Gate strictly honors ready flag!)
    if best_collection is not None:
        gid = str(best_collection.get(amo.GROUP_UUID_PROP, "")) or str(uuid.uuid4())[:8]
        best_collection[amo.GROUP_UUID_PROP] = gid
        best_collection["easymold_source_name"] = source.name
        best_collection["easymold_production_ready"] = bool(ready)
        best_collection["easymold_physical_verified"] = False
        if getattr(ctx, "scene", None) is not None:
            ctx.scene[amo.ACTIVE_GROUP_UUID_PROP] = gid

    # Build top-2 alternatives list (including Silicone+Mother Mold recommendation when rigid fails!)
    ranked_summaries = sorted(
        summaries,
        key=lambda s: (0 if s.get("production_ready") else 1, int(s.get("qa_fail_count", 99)), int(s.get("piece_count", 999) or 999)),
    )
    alternatives: List[Dict[str, Any]] = list(ranked_summaries[:2])
    if not ready:
        alternatives.append({
            "strategy_id": "SILICONE_MASTER_MOTHER_MOLD",
            "title_tr": "Alternatif: 2 Aşamalı Esnek Silikon + Draftlı Sert Mother Mold Kabuğu",
            "ok": True,
            "production_ready": False,
            "recommended_operator": "object.easymold_build_silicone_mother_mold",
            "reason_tr": (
                "Doğrudan %0 esnek sert kalıp adayları ince ters açılar nedeniyle bağımsız QA'dan geçemedi; "
                "organik/anatomik model için Silikon + Mother Mold iş akışı önerilir."
            ),
        })

    memory_after = mm.get_system_memory_info()
    ok = bool(best_result and best_result.get("ok", False))

    return {
        "ok": ok,
        "production_ready": ready,
        "result": best_result,
        "collection": best_collection,
        "candidates": summaries,
        "alternatives": alternatives,
        "stopped_reason": stopped_reason,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "memory": {
            "after": memory_after,
            "guard_iterations": guard.iterations,
            "cache": mm.GLOBAL_CACHE.stats(),
        },
        "warning": (
            "" if ready else
            "Hiçbir doğrudan sert aday bağımsız QA tarafından üretime hazır olarak doğrulanmadı. "
            "Sonuç yalnızca inceleme/deneme amaçlıdır; export gate atlanarak dışa aktarılmamalıdır."
        ),
        "engine_version": ENGINE_VERSION,
    }
