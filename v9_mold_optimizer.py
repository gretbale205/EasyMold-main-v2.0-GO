# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""EasyMold v9.0.2 — Multi-Objective Anti-Puzzle Mold Scoring Engine (`v9_mold_optimizer.py`).

Implements the explicit material-adaptive multi-objective cost function (lower is strictly better):
    Score = w1 * C + w2 * N + w3 * R + w4 * T + w5 * D

Where:
  - C : Demolding collisions & hard geometric defects (MASSIVE penalty weight w1 so a demoldable
        minimum-piece mold ALWAYS strictly beats a non-demoldable fewer-piece mold!)
  - N : Mold piece count regularization (prevents 1000-piece puzzle over-fragmentation)
  - R : Manufacturing & breakage risk (micro-fragments, thin fragile dimensions, extreme slenderness)
  - T : Total manufacturing complexity (piece count overhead, missing alignment pins, assembly depth)
  - D : Casting & air venting issues (missing pour/vents, detected air traps)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import (
    auto_mold_orchestrator as amo,
    micro_piece_merger as mpm,
    symmetric_cut_engine as sce,
    utils,
)

# Material & casting-method adaptive weight profiles: (w1_C, w2_N, w3_R, w4_T, w5_D)
MATERIAL_WEIGHT_PROFILES: Dict[str, Dict[str, float]] = {
    "RESIN_EPOXY": {
        "w1": 50.0,  # Hard demold/collision dominance
        "w2": 3.5,   # Piece count regularization
        "w3": 4.0,   # Breakage / thin-wall risk
        "w4": 1.5,   # Assembly / manufacturing complexity
        "w5": 5.5,   # High bubble / venting sensitivity for epoxy resin
    },
    "PLASTER_CONCRETE": {
        "w1": 60.0,  # Brittle plaster breaks on ANY undercut lock!
        "w2": 4.5,
        "w3": 6.0,   # High fragility / breakage sensitivity
        "w4": 2.0,
        "w5": 4.0,
    },
    "SILICONE_TIN": {
        "w1": 35.0,  # Flexible liner still penalizes rigid-shell locks heavily
        "w2": 5.0,   # Strongly prefers fewer outer shell pieces
        "w3": 2.5,
        "w4": 1.5,
        "w5": 4.5,
    },
    "SILICONE_PLATINUM": {
        "w1": 35.0,
        "w2": 5.0,
        "w3": 2.5,
        "w4": 1.5,
        "w5": 4.5,
    },
    "WAX_SOAP": {
        "w1": 45.0,
        "w2": 4.0,
        "w3": 3.0,
        "w4": 1.2,
        "w5": 3.5,
    },
}


def get_material_weights(cast_preset: str = "RESIN_EPOXY", method: str = "AUTO_PARETO") -> Dict[str, float]:
    """Return `(w1, w2, w3, w4, w5)` adapted to casting material and mold production method."""
    key = str(cast_preset or "RESIN_EPOXY").upper()
    w = dict(MATERIAL_WEIGHT_PROFILES.get(key, MATERIAL_WEIGHT_PROFILES["RESIN_EPOXY"]))
    m = str(method or "").upper()
    if "SILICONE" in m or "HYBRID" in m:
        w["w2"] = round(w["w2"] * 1.15, 2)
    elif "KIT" in m:
        # Kit-Split trades slightly more sub-parts for guaranteed 0-lock demolding
        w["w1"] = round(w["w1"] * 1.25, 2)
        w["w2"] = round(w["w2"] * 0.75, 2)
    return w


@dataclass
class MoldScoreBreakdown:
    collection_name: str
    cast_preset: str
    weights: Dict[str, float]
    C_demold_collision: float
    N_piece_count: float
    R_breakage_risk: float
    T_complexity: float
    D_casting_vent: float
    total_score: float
    is_demoldable: bool
    piece_count: int
    locked_count: int
    blocked_vol_mm3: float
    micro_count: int
    open_edges: int
    pin_count: int
    summary_tr: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_mold_score(
    coll: Any,
    *,
    props: Any = None,
    qa_report: Optional[Any] = None,
    cast_preset: Optional[str] = None,
    method: str = "AUTO_PARETO",
    custom_weights: Optional[Dict[str, float]] = None,
) -> MoldScoreBreakdown:
    """Compute `Score = w1*C + w2*N + w3*R + w4*T + w5*D` (lower = better) on `coll`."""
    cp = str(cast_preset or (getattr(props, "wizard_cast_preset", "RESIN_EPOXY") if props else "RESIN_EPOXY")).upper()
    w = dict(custom_weights) if custom_weights else get_material_weights(cp, method)

    if coll is None:
        return MoldScoreBreakdown(
            collection_name="NONE", cast_preset=cp, weights=w,
            C_demold_collision=1000.0, N_piece_count=0.0, R_breakage_risk=0.0,
            T_complexity=0.0, D_casting_vent=100.0,
            total_score=w["w1"] * 1000.0 + w["w5"] * 100.0,
            is_demoldable=False, piece_count=0, locked_count=0,
            blocked_vol_mm3=0.0, micro_count=0, open_edges=0, pin_count=0,
            summary_tr="Geçerli kalıp koleksiyonu yok.",
        )

    pieces = amo.get_group_pieces(coll)
    n_pcs = len(pieces)
    open_e = 0
    multi_isl = 0
    locked_cnt = 0
    blocked_vol = 0.0
    thin_cnt = 0
    slender_cnt = 0

    for p in pieces:
        open_e += int(utils.open_edges(p.data))
        if sce.count_mesh_islands(p.data) > 1:
            multi_isl += 1
        if bool(p.get("easymold_is_locked", False)):
            locked_cnt += 1
            blocked_vol += float(p.get("easymold_blocked_vol_mm3", 0.0) or 0.0)
        lo, hi = amo._aabb_world(p)
        sz = sorted((float(hi.x - lo.x), float(hi.y - lo.y), float(hi.z - lo.z)))
        if sz[0] < 5.0:
            thin_cnt += 1
        if sz[2] / max(sz[0], 0.1) > 7.5:
            slender_cnt += 1

    # Detect micro-fragments with v9.0.1 relative threshold
    mdet = mpm.detect_micro_pieces(pieces, volume_pct_threshold=3.5)
    micro_cnt = int(mdet["micro_count"])

    # Hardware & channels
    pins = len([o for o in coll.objects if o.get("easymold_role") == "pin_male"])
    bolts = len([o for o in coll.objects if o.get("easymold_role") == "bolt" or o.name.startswith("EM_Bolt_")])
    pours = len([o for o in coll.objects if o.get("easymold_role") == "pour" or o.name.startswith("EM_Pour_")])
    vents = len([o for o in coll.objects if o.get("easymold_role") == "vent" or o.name.startswith("EM_Vent_")])

    # Optional QA report enhancements (neighbor cycles, air traps, sealing)
    neighbor_cycles = 0
    air_traps = 0
    sealing_pen = 0.0
    if qa_report is not None:
        for ck in (getattr(qa_report, "checks", []) or []):
            cid = str(getattr(ck, "check_id", ""))
            st = str(getattr(ck, "status", "PASS"))
            det = str(getattr(ck, "detail_tr", ""))
            if cid == "assembly_order" and st == "FAIL":
                neighbor_cycles += 1
            elif cid == "virtual_air_trap_audit" and st != "PASS":
                # Extract air trap count softly if present
                import re
                m_at = re.search(r"(\d+)\s+ikincil hava cebi", det)
                air_traps = int(m_at.group(1)) if m_at else 5
            elif cid == "sealing_audit" and st != "PASS":
                sealing_pen += 15.0 if st == "FAIL" else 5.0

    # 1. C: Demolding collisions & hard geometry errors (0.0 iff fully demoldable & watertight!)
    C = (
        float(locked_cnt) * 100.0
        + float(blocked_vol) * 1.2
        + float(open_e) * 250.0
        + float(multi_isl) * 200.0
        + float(neighbor_cycles) * 120.0
    )
    # 2. N: Piece count penalty (anti-1000-piece puzzle regularization)
    N = float(max(0, n_pcs - 2)) + (float(max(0, n_pcs - 16)) ** 1.35) * 0.5
    # 3. R: Manufacturing & breakage risk
    R = float(micro_cnt) * 12.0 + float(thin_cnt) * 15.0 + float(slender_cnt) * 5.0 + sealing_pen
    # 4. T: Manufacturing & assembly complexity
    pin_deficit = max(0, (2 if n_pcs >= 2 else 0) - pins)
    T = float(n_pcs) * 0.6 + float(pin_deficit) * 12.0 + float(bolts) * 0.3
    # 5. D: Casting & air venting risk
    D = (80.0 if pours == 0 else 0.0) + (20.0 if vents < 2 else 0.0) + float(min(air_traps, 60)) * 0.5

    total = w["w1"] * C + w["w2"] * N + w["w3"] * R + w["w4"] * T + w["w5"] * D
    is_demoldable = (locked_cnt == 0 and open_e == 0 and multi_isl == 0 and neighbor_cycles == 0)

    summary_tr = (
        f"Skor={total:.1f} ({'SÖKÜLEBİLİR' if is_demoldable else 'KİLİTLİ'}) | "
        f"C={C:.1f}(×{w['w1']}) + N={N:.1f}(×{w['w2']}) + R={R:.1f}(×{w['w3']}) + "
        f"T={T:.1f}(×{w['w4']}) + D={D:.1f}(×{w['w5']}) [{cp}]"
    )
    return MoldScoreBreakdown(
        collection_name=coll.name,
        cast_preset=cp,
        weights=w,
        C_demold_collision=round(C, 2),
        N_piece_count=round(N, 2),
        R_breakage_risk=round(R, 2),
        T_complexity=round(T, 2),
        D_casting_vent=round(D, 2),
        total_score=round(total, 2),
        is_demoldable=is_demoldable,
        piece_count=n_pcs,
        locked_count=locked_cnt,
        blocked_vol_mm3=round(blocked_vol, 2),
        micro_count=micro_cnt,
        open_edges=open_e,
        pin_count=pins,
        summary_tr=summary_tr,
    )


def rank_candidates_by_score(breakdowns: Sequence[MoldScoreBreakdown]) -> List[MoldScoreBreakdown]:
    """Sort mold candidates best-first: demoldable molds ALWAYS strictly precede locked molds, then lowest Score."""
    return sorted(
        breakdowns,
        key=lambda b: (0 if b.is_demoldable else 1, b.total_score, b.locked_count, b.piece_count),
    )


@dataclass
class MultiObjectiveCandidate:
    """Phase 8 multi-objective candidate record (ZERO fixed 32p cap; hard constraints override weights!)."""
    candidate_id: str
    strategy_id: str
    piece_count: int
    seam_length_mm: float
    assembly_complexity: float
    printing_cost: float
    locked_count: int
    mold_genus: int
    open_edges: int
    blocked_vol_mm3: float
    assembly_valid: bool = True
    channels_valid: bool = True
    printer_fit: bool = True
    hard_valid: bool = False
    rejection_reasons: List[str] = field(default_factory=list)
    objective_J: float = 0.0
    pareto_optimal: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def optimize_part_count_candidates(
    candidates: Sequence[MultiObjectiveCandidate],
    *,
    w_parts: float = 1.8,
    w_seams: float = 0.015,
    w_assembly: float = 1.2,
    w_printing: float = 0.8,
) -> Dict[str, Any]:
    """Phase 8 multi-objective part-count optimizer:
        min J = w1 * N_parts + w2 * L_seams + w3 * C_assembly + w4 * C_printing
    STRICT HARD CONSTRAINTS OVERRIDE WEIGHTS:
      - locked_count == 0
      - mold_genus == 0
      - open_edges == 0
      - assembly_valid & channels_valid & printer_fit
    Preserves ALL rejected candidates and exact rejection reasons (never silently drops failures!).
    """
    evaluated: List[MultiObjectiveCandidate] = []
    for c in candidates:
        reasons: List[str] = []
        if int(c.locked_count) > 0:
            reasons.append(f"Kilitli sert parça var (locked={c.locked_count}, {c.blocked_vol_mm3:.1f} mm³)")
        if int(c.mold_genus) > 0:
            reasons.append(f"Kapalı halka (genus={c.mold_genus}) açılmamış")
        if int(c.open_edges) > 0:
            reasons.append(f"Su-sızdırmaz değil (open_edges={c.open_edges})")
        if not bool(c.assembly_valid):
            reasons.append("Montaj / pim geçmesi doğrulanmadı")
        if not bool(c.channels_valid):
            reasons.append("Dolum veya hava tahliye kanalı eksik/kopuk")
        if not bool(c.printer_fit):
            reasons.append("3B yazıcı baskı tablası sınırı aşıldı")

        c.rejection_reasons = reasons
        c.hard_valid = (len(reasons) == 0)
        c.objective_J = round(
            w_parts * float(c.piece_count)
            + w_seams * float(c.seam_length_mm)
            + w_assembly * float(c.assembly_complexity)
            + w_printing * float(c.printing_cost),
            3,
        )
        c.pareto_optimal = False
        evaluated.append(c)

    valid_c = [c for c in evaluated if c.hard_valid]
    rejected_c = [c for c in evaluated if not c.hard_valid]

    # Mark Pareto-optimal subset among hard-valid candidates on (piece_count, seam_length_mm, assembly_complexity)
    for a in valid_c:
        dominated = False
        for b in valid_c:
            if b is a:
                continue
            if (
                b.piece_count <= a.piece_count
                and b.seam_length_mm <= a.seam_length_mm
                and b.assembly_complexity <= a.assembly_complexity
                and (
                    b.piece_count < a.piece_count
                    or b.seam_length_mm < a.seam_length_mm
                    or b.assembly_complexity < a.assembly_complexity
                )
            ):
                dominated = True
                break
        a.pareto_optimal = not dominated

    valid_c.sort(key=lambda c: (c.objective_J, c.piece_count))
    rejected_c.sort(key=lambda c: (c.locked_count, c.mold_genus, c.blocked_vol_mm3, c.piece_count))
    winner = valid_c[0] if valid_c else None

    return {
        "ok": winner is not None,
        "has_valid_candidate": winner is not None,
        "winner": winner.to_dict() if winner is not None else None,
        "valid_candidates": [c.to_dict() for c in valid_c],
        "rejected_candidates": [c.to_dict() for c in rejected_c],
        "pareto_count": sum(1 for c in valid_c if c.pareto_optimal),
        "weights": {"w_parts": w_parts, "w_seams": w_seams, "w_assembly": w_assembly, "w_printing": w_printing},
    }
