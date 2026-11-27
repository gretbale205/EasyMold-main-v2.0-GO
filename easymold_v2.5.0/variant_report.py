# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Deterministic Variant Comparison Report & Full Pipeline Orchestrator (Stage 10D.2).

- `build_comparison_table(results, scoring)` is a pure Blender-free function.
- `build_comparison_report(...)` separates volatile `meta.timestamp` from deterministic `body`
  so `compute_comparison_body_sha256(report)` is 100% invariant across repeated runs.
- `run_full_pipeline(...)` orchestrates 10A -> 10B -> 10C -> 10D with progress bar updates,
  cancel checks, and optional Stage 9 snapshot recording.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from typing import Any, Dict, List, Optional

from . import (
    best_design_simulator,
    material_profiles,
    model_analyzer,
    project_history_engine,
    scoring_engine,
    variant_generator,
    variant_runner,
)

STAGE10_DISCLAIMER = (
    "Bu aşama yeni fizik motoru eklemez; AŞAMA 2–9 sonuçlarını compose eder. "
    "'En iyi' tasarım ağırlıklı skorlama sonucudur; kullanıcı ağırlıkları değiştirebilir. "
    "Simülasyon AŞAMA 5 animasyonudur, CFD değildir. Dolum görselleştirmesi "
    "GEOMETRIC_FILL_PREVIEW (Non-CFD) etiketlidir. Tüm varyantlar FAIL ise pipeline "
    "'en az kötü'yü seçer; bu tasarım üretime gönderilmemelidir. apply_revision_parameters "
    "yalnızca parametreleri geri yükler; geometri değişmez; kullanıcı 'Yeniden Hesapla' "
    "çalıştırmalıdır. FEA/CFD yapılmamıştır; deneysel doğrulama yapılmamıştır."
)


def compute_comparison_body_sha256(report: Dict[str, Any]) -> str:
    """Compute deterministic SHA-256 strictly over `report['body']` (excludes `meta.timestamp`)."""
    body = report.get("body", report)
    # Strip volatile runtime timings/paths if any
    def _clean(obj: Any) -> Any:
        volatile = {"timestamp", "elapsed_sec", "blend_path", "cache_hit"}
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in sorted(obj.items()) if k not in volatile}
        if isinstance(obj, list):
            return [_clean(x) for x in obj]
        return obj

    raw = json.dumps(_clean(body), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build_comparison_table(results: List[Any], scoring: Any) -> str:
    """Pure function (no Blender context required): renders Markdown comparison table."""
    sc_dict = scoring.to_dict() if hasattr(scoring, "to_dict") else (scoring or {})
    scores = sc_dict.get("scores", []) or []
    winner_id = sc_dict.get("winner_id")

    lines = [
        "# EasyMold — Çoklu Varyant Karşılaştırma Raporu",
        "",
        f"> **Uyarı:** {STAGE10_DISCLAIMER}",
        "",
        f"- **Kazanan Varyant:** `{winner_id or 'YOK (SKIP)'}` | **Durum:** **{sc_dict.get('status', 'SKIP')}** | **Fark (Margin):** `{sc_dict.get('margin', 0.0):.2f}`",
        "",
        "| Sıra | Varyant | Strateji | Durum | Skor | Gerekçe |",
        "| :--- | :--- | :--- | :--- | :---: | :--- |",
    ]
    for s in scores:
        star = "★ " if s.get("variant_id") == winner_id else ""
        lines.append(
            f"| {s.get('rank', '-')} | {star}`{s.get('variant_id')}` | `{s.get('strategy')}` | "
            f"**{s.get('variant_status')}** | `{s.get('final_score', 0.0):.1f}` | {s.get('rationale', '')} |"
        )
    lines.append("")
    if sc_dict.get("warnings"):
        lines.append("## Uyarılar")
        for w in sc_dict["warnings"]:
            lines.append(f"- {w}")
        lines.append("")
    return "\n".join(lines)


def build_comparison_report(
    hint: Any,
    results: List[Any],
    scoring: Any,
    simulation: Any = None,
    timestamp: Optional[str] = None,
) -> Dict[str, Any]:
    """Build structured comparison report separating volatile `meta` from deterministic `body`."""
    ts = timestamp if timestamp is not None else datetime.now(timezone.utc).isoformat()
    hint_d = hint.to_dict() if hasattr(hint, "to_dict") else (hint or {})
    res_d = [r.to_dict() if hasattr(r, "to_dict") else dict(r) for r in (results or [])]
    sc_d = scoring.to_dict() if hasattr(scoring, "to_dict") else (scoring or {})
    sim_d = simulation.to_dict() if hasattr(simulation, "to_dict") else (simulation or None)

    decision_log = {
        "winner_id": sc_d.get("winner_id"),
        "runner_up_id": sc_d.get("runner_up_id"),
        "margin": sc_d.get("margin", 0.0),
        "scoring_status": sc_d.get("status", "SKIP"),
        "reasons": list(sc_d.get("reasons") or []),
        "warnings": list(sc_d.get("warnings") or []),
        "normalized_weights": dict(sc_d.get("normalized_weights") or {}),
    }

    body = {
        "disclaimer": STAGE10_DISCLAIMER,
        "model_hint": hint_d,
        "variants": res_d,
        "scoring": sc_d,
        "simulation": sim_d,
        "decision_log": decision_log,
        "markdown_table": build_comparison_table(res_d, sc_d),
    }
    return {
        "meta": {
            "timestamp": ts,
            "easymold_version": variant_runner.EASYMOLD_VERSION,
        },
        "body": body,
    }


def _update_progress(wm: Any, frac: float) -> None:
    if wm is None:
        return
    try:
        wm.progress_update(max(0.0, min(1.0, float(frac))))
    except Exception:
        pass


_LAST_PIPELINE_CACHE: Dict[str, Dict[str, Any]] = {}


def get_last_pipeline_result(key: str = "__default__") -> Optional[Dict[str, Any]]:
    return _LAST_PIPELINE_CACHE.get(key)


def run_full_pipeline(
    source: Any,
    context: Any = None,
    weights: Any = None,
    fast_mode: bool = True,
    timeout_sec: float = 180.0,
    cache_dir: Optional[str] = None,
    save_sim_blend: Optional[str] = None,
    history_dir: Optional[str] = None,
    cache_key: str = "__default__",
) -> Dict[str, Any]:
    """Run complete 10A -> 10B -> 10C -> 10D multi-variant optimization pipeline."""
    import bpy

    ctx = context if context is not None else bpy.context
    scene = getattr(ctx, "scene", None)
    props = getattr(scene, "easymold_props", None) if scene is not None else None
    mech_s = getattr(scene, "easymold_mech_settings", None) if scene is not None else None
    wm = getattr(ctx, "window_manager", None) if not bpy.app.background else None

    if wm is not None:
        try:
            wm.progress_begin(0.0, 1.0)
        except Exception:
            pass

    try:
        # Check cancel before starting
        if scene is not None and bool(scene.get("easymold_variant_cancel", False)):
            return {"status": "CANCELLED", "winner_id": None, "winner_config": None, "report": None}

        # 10A: Model hint + 3 deterministic variant configs
        _update_progress(wm, 0.10)
        hint = model_analyzer.analyze_model(source)
        configs = variant_generator.generate_variants(hint, base_props=props)
        cfg_map = {c.variant_id: c for c in configs}

        if scene is not None and bool(scene.get("easymold_variant_cancel", False)):
            return {"status": "CANCELLED", "winner_id": None, "winner_config": None, "report": None}

        # 10B: Run all 3 variants in isolated sandboxes
        _update_progress(wm, 0.25)
        results: List[variant_runner.VariantResult] = []
        for idx, cfg in enumerate(configs):
            if scene is not None and bool(scene.get("easymold_variant_cancel", False)):
                return {"status": "CANCELLED", "winner_id": None, "winner_config": None, "report": None}
            try:
                r = variant_runner.run_single_variant(
                    source, cfg, context=ctx, fast_mode=fast_mode,
                    timeout_sec=timeout_sec, cache_dir=cache_dir,
                )
            except Exception as exc:
                r = variant_runner.VariantResult(cfg.variant_id, cfg.strategy, variant_runner.CRASHED, cfg.to_dict(), error=str(exc))
            results.append(r)
            _update_progress(wm, 0.25 + 0.45 * ((idx + 1) / max(len(configs), 1)))

        # 10C: 8-criteria weighted scoring
        _update_progress(wm, 0.75)
        mold_prof = material_profiles.get_active_mold_profile(props, mech_settings=mech_s) if props is not None else material_profiles.MOLD_MATERIALS["ABS"]
        scoring = scoring_engine.score_variants(results, weights=weights, mold_profile=mold_prof)
        winner_cfg = cfg_map.get(scoring.winner_id) if scoring.winner_id else None

        # 10D: Simulate winner in isolated sandbox (if winner exists)
        _update_progress(wm, 0.85)
        sim_rep = best_design_simulator.simulate_winner(
            source, winner_cfg, context=ctx, save_blend_path=save_sim_blend
        )

        # Build deterministic comparison report
        _update_progress(wm, 0.95)
        report = build_comparison_report(hint, results, scoring, simulation=sim_rep)

        if history_dir:
            try:
                project_history_engine.save_snapshot(
                    scene,
                    label=f"variant_pipeline_{scoring.winner_id or 'SKIP'}",
                    source="variant_pipeline",
                    history_dir=history_dir,
                    payload={
                        "summary_status": scoring.status,
                        "stage_results": {"STAGE10_VARIANT_PIPELINE": scoring.status},
                        "parameters": {"winner_id": scoring.winner_id},
                        "bom": {},
                    },
                )
            except Exception:
                pass

        out = {
            "status": scoring.status,
            "winner_id": scoring.winner_id,
            "winner_config": winner_cfg,
            "hint": hint,
            "configs": configs,
            "results": results,
            "scoring": scoring,
            "simulation": sim_rep,
            "report": report,
        }
        _LAST_PIPELINE_CACHE[cache_key] = out
        _update_progress(wm, 1.0)
        return out
    finally:
        if wm is not None:
            try:
                wm.progress_end()
            except Exception:
                pass
