# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""EasyMold v9.0.0 — Unified Failure Taxonomy & Root-Cause Diagnosis (`v9_failure_taxonomy.py`).

Normalizes 7-Gate QA (`mold_qa_validator.py`), per-piece geometric diagnostics (`failure_diagnostics.py`),
and micro-piece detection (`micro_piece_merger.py`) into ONE canonical failure taxonomy:
  - GEOMETRY   : Non-manifold edges, multi-island shards, piece overlaps, source integrity
  - PARTITION  : Micro-pieces / slivers, empty corner blocks, excessive fragmentation
  - DEMOLDING  : Locked pieces, cyclic release dependencies, unreachable internal pockets
  - ASSEMBLY   : Missing alignment pins, bolt collisions, impossible assembly order
  - MOLD       : Blocked pour mouth, missing/blocked vents, sealing leaks, thin walls
  - PRINT      : Printer build volume exceeded, fragile sub-minimum dimensions, export failure

Every failure maps deterministically to prioritized executable repair strategies.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any, Dict, List, Optional

import bpy

from . import (
    auto_mold_orchestrator as amo,
    micro_piece_merger as mpm,
    mold_qa_validator as mqa,
    symmetric_cut_engine as sce,
    utils,
)

CAT_GEOMETRY = "GEOMETRY"
CAT_PARTITION = "PARTITION"
CAT_DEMOLDING = "DEMOLDING"
CAT_ASSEMBLY = "ASSEMBLY"
CAT_MOLD = "MOLD"
CAT_PRINT = "PRINT"

SEV_CRITICAL = "CRITICAL"
SEV_HIGH = "HIGH"
SEV_MEDIUM = "MEDIUM"
SEV_INFO = "INFO"


@dataclass
class FailureRecord:
    failure_id: str
    category: str
    severity: str
    affected_part: str
    location_3d: Optional[List[float]]
    failed_gate: str
    root_cause_tr: str
    confidence: float
    available_repairs: List[str] = field(default_factory=list)
    expected_impact_tr: str = ""
    revalidation_gates: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FailureDiagnosisReport:
    collection_name: str
    overall_verdict: str
    piece_count: int
    hard_fail_count: int
    locked_piece_count: int
    total_blocked_vol_mm3: float
    micro_piece_count: int
    open_edge_count: int
    pin_count: int
    failures: List[FailureRecord] = field(default_factory=list)
    prioritized_repairs: List[str] = field(default_factory=list)
    summary_tr: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "collection_name": self.collection_name,
            "overall_verdict": self.overall_verdict,
            "piece_count": self.piece_count,
            "hard_fail_count": self.hard_fail_count,
            "locked_piece_count": self.locked_piece_count,
            "total_blocked_vol_mm3": self.total_blocked_vol_mm3,
            "micro_piece_count": self.micro_piece_count,
            "open_edge_count": self.open_edge_count,
            "pin_count": self.pin_count,
            "failures": [f.to_dict() for f in self.failures],
            "prioritized_repairs": list(self.prioritized_repairs),
            "summary_tr": self.summary_tr,
        }


def diagnose_mold_failures(
    source: Any,
    coll: Any,
    qa_report: Optional[Any] = None,
    props: Any = None,
    *,
    micro_vol_pct: float = 3.5,
) -> FailureDiagnosisReport:
    """Inspect `coll` + its `qa_report` and return a structured `FailureDiagnosisReport` with prioritized repairs."""
    if coll is None:
        return FailureDiagnosisReport(
            collection_name="NONE", overall_verdict="FAIL", piece_count=0,
            hard_fail_count=1, locked_piece_count=0, total_blocked_vol_mm3=0.0,
            micro_piece_count=0, open_edge_count=0, pin_count=0,
            failures=[FailureRecord(
                "GEO_NO_MOLD", CAT_GEOMETRY, SEV_CRITICAL, "SCENE", None, "INPUT_GATE",
                "İncelenecek kalıp koleksiyonu bulunamadı.", 1.0, [], "", ["INPUT_GATE"],
            )],
            summary_tr="Kalıp koleksiyonu bulunamadı.",
        )

    pieces = amo.get_group_pieces(coll)
    failures: List[FailureRecord] = []
    open_tot = 0
    locked_cnt = 0
    blocked_vol = 0.0

    # 1. Direct per-piece GEOMETRY & DEMOLDING scan
    for p in pieces:
        oe = int(utils.open_edges(p.data))
        open_tot += oe
        if oe > 0:
            lo, hi = amo._aabb_world(p)
            ctr = [round(float(x), 2) for x in ((lo + hi) * 0.5)]
            failures.append(FailureRecord(
                "GEO_NON_MANIFOLD", CAT_GEOMETRY, SEV_CRITICAL, p.name, ctr, "GEOMETRY_GATE",
                f"'{p.name}' parçasında {oe} adet açık (non-manifold) kenar var.", 1.0,
                ["REPAIR_MANIFOLD"], "Su sızdırmazlık onarılır.", ["GEOMETRY_GATE", "FINAL_GATE"],
            ))
        isl = int(sce.count_mesh_islands(p.data))
        if isl > 1:
            lo, hi = amo._aabb_world(p)
            ctr = [round(float(x), 2) for x in ((lo + hi) * 0.5)]
            failures.append(FailureRecord(
                "GEO_MULTI_ISLAND", CAT_GEOMETRY, SEV_CRITICAL, p.name, ctr, "GEOMETRY_GATE",
                f"'{p.name}' tek gövde değil ({isl} kopuk ada içeriyor).", 1.0,
                ["SEPARATE_ISLANDS", "MERGE_MICRO_PIECES"], "Kopuk adalar ayrılır ve mikro kırpıntılar birleştirilir.",
                ["GEOMETRY_GATE", "PARTITION_GATE", "DEMOLDING_GATE"],
            ))
        if bool(p.get("easymold_is_locked", False)):
            locked_cnt += 1
            bv = float(p.get("easymold_blocked_vol_mm3", 0.0) or 0.0)
            blocked_vol += bv
            lc = p.get("easymold_lock_centroid")
            loc = [round(float(x), 2) for x in lc] if (lc is not None and len(lc) == 3) else None
            failures.append(FailureRecord(
                "DEMOLD_LOCKED_PIECE", CAT_DEMOLDING, SEV_CRITICAL, p.name, loc, "DEMOLDING_GATE",
                f"'{p.name}' kalıptan çıkışta kilitli ({bv:.1f} mm³ çakışma hacmi).", 0.95,
                ["UNLOCK_LOCKED_PIECES", "ADD_SILICONE_INSERTS", "SWITCH_TO_KIT_SPLIT"],
                "Kilit merkezinden hedefli kesim veya esnek silikon insert ile serbest çıkış sağlanır.",
                ["PARTITION_GATE", "DEMOLDING_GATE", "FINAL_GATE"],
            ))

    # 2. PARTITION: Micro-pieces / sliver fragments
    mdet = mpm.detect_micro_pieces(pieces, volume_pct_threshold=micro_vol_pct)
    micro_cnt = int(mdet["micro_count"])
    for mm_i in mdet["micros"]:
        ctr = [round(float(x), 2) for x in ((mm_i["lo"] + mm_i["hi"]) * 0.5)]
        failures.append(FailureRecord(
            "PART_MICRO_FRAGMENT", CAT_PARTITION, SEV_HIGH if mm_i["vol_pct"] < 1.5 else SEV_MEDIUM,
            mm_i["name"], ctr, "PARTITION_GATE",
            f"'{mm_i['name']}' çok küçük mikro parça ({mm_i['vol']:.0f} mm³ = %{mm_i['vol_pct']:.2f}, min={mm_i['min_dim']:.1f} mm).",
            0.96, ["MERGE_MICRO_PIECES"],
            "En geniş temas yüzeyine sahip büyük komşu parçayla C++ UNION ile birleştirilir.",
            ["GEOMETRY_GATE", "PARTITION_GATE", "DEMOLDING_GATE"],
        ))

    # 3. ASSEMBLY: Alignment pins coverage
    pin_objs = [o for o in coll.objects if o.get("easymold_role") == "pin_male"]
    pin_cnt = len(pin_objs)
    pin_shape = str(getattr(props, "pin_shape", "CONICAL") if props else "CONICAL").upper()
    if len(pieces) >= 2 and pin_shape != "NONE" and pin_cnt < 2:
        failures.append(FailureRecord(
            "ASM_MISSING_PINS", CAT_ASSEMBLY, SEV_HIGH, coll.name, None, "MOLD_GATE",
            f"Yetersiz hizalama pimi ({pin_cnt} < 2).", 0.95,
            ["REPIN_SEAMS"], "Birleşim yüzeylerine C++ doğrulamalı hizalama pimleri işlenir.",
            ["MOLD_GATE", "DEMOLDING_GATE"],
        ))

    # 4. Map QA Report Checks (7-Gate Validator) cleanly into Taxonomy!
    hard_fail_cnt = 0
    overall_verdict = "PASS"
    if qa_report is not None:
        overall_verdict = str(getattr(qa_report, "verdict_4state", getattr(qa_report, "overall_status", "PASS")))
        checks = getattr(qa_report, "checks", []) or []
        for ck in checks:
            st = str(getattr(ck, "status", "PASS"))
            if st != mqa.FAIL:
                continue
            hard_fail_cnt += 1
            cid = str(getattr(ck, "check_id", "unknown"))
            det = str(getattr(ck, "detail_tr", ""))
            if cid in ("pour_open", "pour_channel"):
                failures.append(FailureRecord(
                    "MOLD_POUR_BLOCKED", CAT_MOLD, SEV_CRITICAL, coll.name, None, "MOLD_GATE",
                    det or "Dolum ağzı kapalı veya kalıp boşluğuna bağlanmıyor.", 0.92,
                    ["REBUILD_CHANNELS"], "Dolum kanalı dış yüzeye kesintisiz açılır.", ["MOLD_GATE", "FINAL_GATE"],
                ))
            elif cid in ("vent_open", "air_vents"):
                failures.append(FailureRecord(
                    "MOLD_VENT_BLOCKED", CAT_MOLD, SEV_HIGH, coll.name, None, "MOLD_GATE",
                    det or "Hava tahliye kanalı eksik veya kapalı.", 0.88,
                    ["REBUILD_CHANNELS"], "Yerel tepe noktalarından dış yüzeye hava kanalları açılır.", ["MOLD_GATE"],
                ))
            elif cid in ("sealing_contact", "sealing_gap"):
                failures.append(FailureRecord(
                    "MOLD_SEALING_LEAK", CAT_MOLD, SEV_HIGH, coll.name, None, "MOLD_GATE",
                    det or "Birleşim yüzeyinde sızıntı boşluğu tespit edildi.", 0.85,
                    ["REPAIR_MANIFOLD", "REPIN_SEAMS"], "Sızdırmazlık ve pim hizalaması yenilenir.", ["MOLD_GATE"],
                ))
            elif cid in ("min_wall", "wall_thickness"):
                failures.append(FailureRecord(
                    "MOLD_THIN_WALL", CAT_MOLD, SEV_HIGH, coll.name, None, "MOLD_GATE",
                    det or "Kalıp et kalınlığı yetersiz.", 0.90,
                    ["INCREASE_WALL_MARGIN"], "Duvar kalınlığı (+2 mm) artırılır.", ["MOLD_GATE", "PRINT_GATE"],
                ))
            elif cid in ("print_bed", "printability"):
                failures.append(FailureRecord(
                    "PRINT_BED_EXCEEDED", CAT_PRINT, SEV_HIGH, coll.name, None, "PRINT_GATE",
                    det or "Parça 3B yazıcı tablasına sığmıyor.", 0.98,
                    ["UNLOCK_LOCKED_PIECES"], "Büyük parça tabla sınırına göre bölünür.", ["PRINT_GATE"],
                ))
            elif cid in ("piece_overlap", "duplicate_piece"):
                failures.append(FailureRecord(
                    "GEO_PIECE_OVERLAP", CAT_GEOMETRY, SEV_CRITICAL, coll.name, None, "GEOMETRY_GATE",
                    det or "Kalıp parçaları arasında geometrik çakışma var.", 0.98,
                    ["TRIM_OVERLAPS", "REPAIR_MANIFOLD"], "C++ çakışma tıraşlama ile 0 mm³ çakışma sağlanır.",
                    ["GEOMETRY_GATE", "DEMOLDING_GATE"],
                ))
            elif cid in ("demold_collision", "assembly_order", "swept_volume_clearance") and locked_cnt == 0:
                failures.append(FailureRecord(
                    "DEMOLD_CYCLIC_DEPENDENCY", CAT_DEMOLDING, SEV_CRITICAL, coll.name, None, "DEMOLDING_GATE",
                    det or "Sıralı çıkarma grafiğinde kilit veya döngüsel bağımlılık tespit edildi.", 0.94,
                    ["UNLOCK_LOCKED_PIECES", "ADD_SILICONE_INSERTS"], "Kilit kırıcı kesim veya silikon insert uygulanır.",
                    ["DEMOLDING_GATE", "FINAL_GATE"],
                ))
    else:
        if open_tot > 0 or locked_cnt > 0:
            hard_fail_cnt = (1 if open_tot > 0 else 0) + locked_cnt
            overall_verdict = "FAIL"
        elif micro_cnt > 0 or pin_cnt < 2:
            overall_verdict = "PASS_WITH_WARNINGS"

    # Build deterministic prioritized repair queue (deduplicated, severity-ordered!)
    sev_order = {SEV_CRITICAL: 0, SEV_HIGH: 1, SEV_MEDIUM: 2, SEV_INFO: 3}
    failures.sort(key=lambda f: (sev_order.get(f.severity, 9), f.category, f.failure_id))
    repairs: List[str] = []
    for f in failures:
        for r in f.available_repairs:
            if r not in repairs:
                repairs.append(r)

    summary_tr = (
        f"Hata Teşhisi [{overall_verdict}]: {len(failures)} bulgu "
        f"(Kritik={sum(1 for f in failures if f.severity == SEV_CRITICAL)}, "
        f"Kilitli={locked_cnt}, Mikro={micro_cnt}, AçıkKenar={open_tot}, Pim={pin_cnt})"
    )
    return FailureDiagnosisReport(
        collection_name=coll.name,
        overall_verdict=overall_verdict,
        piece_count=len(pieces),
        hard_fail_count=hard_fail_cnt,
        locked_piece_count=locked_cnt,
        total_blocked_vol_mm3=round(blocked_vol, 2),
        micro_piece_count=micro_cnt,
        open_edge_count=open_tot,
        pin_count=pin_cnt,
        failures=failures,
        prioritized_repairs=repairs,
        summary_tr=summary_tr,
    )
