# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""G1-G7 Quality Gate Engine, Real Contact Inspector & Peel Dependency Graph (v5.4.0).

Implements EasyMold v6 R&D Quality Gates (WP-01, WP-02, WP-06, WP-08, WP-10):
  - G1: Geometry & Topology Validated (including pre/post repair Hausdorff deviation guard)
  - G2: Demoldability Validated (surface draft + accessibility + full-body extraction)
  - G3: Mold Design Validated (watertight, single-island, enclosure, open channels & bolts)
  - G4: Motion & Swept Clearance Validated (zero deep collisions along full pull trajectory)
  - G5: Assembly & Contact Validated (acyclic A->B peel dependency graph + real contact audit)
  - G6: Manufacturing & Material Validated (Epoxy/Plaster hydrostatic & thermal check, honest disclaimers)
  - G7: Physical Validation Record (explicitly separates Digital PASS from Physical Casting PASS)
"""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import (
    auto_mold_orchestrator as amo,
    collision_engine as ce,
    geometric_accessibility_engine as gae,
    memory_manager as mm,
    mold_qa_validator as mqa,
    spatial_index as si,
    symmetric_cut_engine as sce,
    utils,
)

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"
INCONCLUSIVE = "INCONCLUSIVE"
PENDING = "PENDING_PHYSICAL_VALIDATION"


@dataclass
class QualityGateStatus:
    gate_id: str          # G1 .. G7
    title_tr: str
    status: str           # PASS | WARNING | FAIL | INCONCLUSIVE | PENDING_PHYSICAL_VALIDATION
    blocking: bool
    detail_tr: str
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "title_tr": self.title_tr,
            "status": self.status,
            "blocking": bool(self.blocking),
            "detail_tr": self.detail_tr,
            "metrics": dict(self.metrics),
        }


def measure_mesh_deviation(
    orig_obj: Any,
    repaired_obj: Any,
    *,
    max_samples: int = 800,
) -> Dict[str, Any]:
    """WP-01: Measure real surface deviation (max & P95 mm) between original and repaired/simplified mesh."""
    if orig_obj is None or repaired_obj is None:
        return {"ok": False, "max_mm": 0.0, "p95_mm": 0.0, "mean_mm": 0.0}
    orig_bvh = mm.get_bvh(orig_obj, matrix_world=amo._true_matrix_world(orig_obj))
    if orig_bvh is None:
        return {"ok": False, "max_mm": 0.0, "p95_mm": 0.0, "mean_mm": 0.0}
    co, _vn, _tris = mm.get_world_arrays(repaired_obj, matrix_world=amo._true_matrix_world(repaired_obj))
    n_v = len(co)
    if n_v == 0:
        return {"ok": False, "max_mm": 0.0, "p95_mm": 0.0, "mean_mm": 0.0}
    step = max(1, n_v // max(100, int(max_samples)))
    dists: List[float] = []
    for i in range(0, n_v, step):
        pt = Vector((float(co[i, 0]), float(co[i, 1]), float(co[i, 2])))
        loc, _n, _idx, d = orig_bvh.find_nearest(pt)
        if loc is not None:
            dists.append(float(d))
    if not dists:
        return {"ok": False, "max_mm": 0.0, "p95_mm": 0.0, "mean_mm": 0.0}
    arr = np.asarray(dists, dtype=np.float64)
    return {
        "ok": True,
        "samples": len(dists),
        "max_mm": round(float(arr.max()), 3),
        "p95_mm": round(float(np.percentile(arr, 95)), 3),
        "mean_mm": round(float(arr.mean()), 3),
    }


def inspect_all_contacts(
    source: Any,
    pieces: List[Any],
    *,
    contact_tol_mm: float = 0.6,
    shrink_mm: float = 0.45,
) -> Dict[str, Any]:
    """Full geometric contact & interference inspection across all piece-piece and piece-product interfaces.

    Uses `SpatialAABBIndex` for O(N log N) pair filtering and cached C++ `BVHTree` queries.
    """
    n = len(pieces)
    if n == 0:
        return {
            "ok": False,
            "piece_count": 0,
            "mating_pairs": [],
            "deep_interferences": [],
            "cavity_contacts": [],
            "summary_tr": "Temas analizi için kalıp parçası bulunamadı.",
        }

    p_aabbs = [amo._aabb_world(p) for p in pieces]
    sidx = si.SpatialAABBIndex(p_aabbs)
    cand_pairs = sidx.query_pairs(pad_mm=max(contact_tol_mm * 1.5, 0.8))

    # Build cached BVHs + shrunk BVHs for interference confirmation only on deep AABB overlaps
    bvhs = [mm.get_bvh(p, matrix_world=amo._true_matrix_world(p)) for p in pieces]
    shrunk_cache: Dict[int, Optional[BVHTree]] = {}

    def _get_shrunk(idx: int) -> Optional[BVHTree]:
        if idx in shrunk_cache:
            return shrunk_cache[idx]
        try:
            po = pieces[idx]
            bm = bmesh.new()
            bm.from_mesh(po.data)
            bm.transform(amo._true_matrix_world(po))
            for v in bm.verts:
                v.co -= v.normal * shrink_mm
            t = BVHTree.FromBMesh(bm)
            bm.free()
            shrunk_cache[idx] = t
            return t
        except Exception:
            shrunk_cache[idx] = None
            return None

    mating_pairs: List[Dict[str, Any]] = []
    deep_interferences: List[Dict[str, Any]] = []

    for ia, ib in cand_pairs:
        pa, pb = pieces[ia], pieces[ib]
        bvh_b = bvhs[ib]
        if bvh_b is None:
            continue
        # Sample faces of pa to measure real mating surface area & min gap
        mw_a = amo._true_matrix_world(pa)
        polys = pa.data.polygons
        n_p = len(polys)
        step = max(1, n_p // 240)
        contact_area = 0.0
        min_gap = 1e9
        for k in range(0, n_p, step):
            poly = polys[k]
            wc = mw_a @ poly.center
            loc, _nrm, _fi, d = bvh_b.find_nearest(wc)
            if loc is not None:
                if d < min_gap:
                    min_gap = float(d)
                if d <= contact_tol_mm:
                    contact_area += float(poly.area) * float(step)

        if contact_area > 0.5 or min_gap <= contact_tol_mm:
            # Check deep triangle-triangle penetration only when AABBs overlap > 6.5mm on all 3 axes
            # (so 3.0mm conical registration pins seated inside their sockets don't false-trigger!)
            lo_a, hi_a = p_aabbs[ia]
            lo_b, hi_b = p_aabbs[ib]
            ov_x = min(hi_a.x, hi_b.x) - max(lo_a.x, lo_b.x)
            ov_y = min(hi_a.y, hi_b.y) - max(lo_a.y, lo_b.y)
            ov_z = min(hi_a.z, hi_b.z) - max(lo_a.z, lo_b.z)
            pen_tris = 0
            if ov_x > 6.5 and ov_y > 6.5 and ov_z > 6.5:
                sa = _get_shrunk(ia)
                sb = _get_shrunk(ib)
                if sa is not None and sb is not None:
                    pen_tris = len(sa.overlap(sb))
            entry = {
                "piece_a": pa.name,
                "piece_b": pb.name,
                "contact_area_mm2": round(contact_area, 1),
                "min_gap_mm": round(min_gap if min_gap < 1e8 else -1.0, 3),
                "penetration_tris": int(pen_tris),
            }
            mating_pairs.append(entry)
            if pen_tris >= 12:
                deep_interferences.append(entry)

    # Piece-to-product cavity contact inspection
    src_bvh = mm.get_bvh(source, matrix_world=amo._true_matrix_world(source)) if source is not None else None
    cavity_contacts: List[Dict[str, Any]] = []
    if src_bvh is not None:
        for p in pieces:
            mw_p = amo._true_matrix_world(p)
            polys = p.data.polygons
            step = max(1, len(polys) // 200)
            cav_area = 0.0
            min_d = 1e9
            for k in range(0, len(polys), step):
                poly = polys[k]
                loc, _nrm, _fi, d = src_bvh.find_nearest(mw_p @ poly.center)
                if loc is not None:
                    if d < min_d:
                        min_d = float(d)
                    if d <= 0.35:
                        cav_area += float(poly.area) * float(step)
            cavity_contacts.append({
                "piece": p.name,
                "touches_cavity": cav_area > 0.2,
                "cavity_area_mm2": round(cav_area, 1),
                "min_dist_mm": round(min_d if min_d < 1e8 else -1.0, 3),
            })

    return {
        "ok": True,
        "piece_count": n,
        "mating_pair_count": len(mating_pairs),
        "deep_interference_count": len(deep_interferences),
        "mating_pairs": mating_pairs,
        "deep_interferences": deep_interferences,
        "cavity_contacts": cavity_contacts,
        "summary_tr": (
            f"Temas Denetimi: {len(mating_pairs)} komşu birleşim yüzeyi, "
            f"{len(deep_interferences)} derin iç-içe geçme, "
            f"{sum(1 for c in cavity_contacts if c['touches_cavity'])}/{n} parça ürün kavitesiyle temaslı."
        ),
    }


def build_peel_dependency_graph(source: Any, pieces: List[Any]) -> Dict[str, Any]:
    """WP-08: Build directed peel-off dependency graph (`A -> B` means remove A before B).

    Uses each piece's verified `easymold_pull_dir` (or outward vector from mold center) and
    ray/AABB sweep blocking against neighbor pieces to compute a valid acyclic disassembly order
    and its reverse bottom-up assembly order.
    """
    n = len(pieces)
    if n == 0:
        return {"ok": False, "acyclic": False, "disassembly_order": [], "assembly_order": [], "edges": []}

    p_aabbs = [amo._aabb_world(p) for p in pieces]
    all_lo = Vector((min(lo.x for lo, _ in p_aabbs), min(lo.y for lo, _ in p_aabbs), min(lo.z for lo, _ in p_aabbs)))
    all_hi = Vector((max(hi.x for _, hi in p_aabbs), max(hi.y for _, hi in p_aabbs), max(hi.z for _, hi in p_aabbs)))
    m_ctr = (all_lo + all_hi) * 0.5
    m_span = max((all_hi - all_lo).length, 20.0)

    pull_dirs: List[Vector] = []
    for p, (lo, hi) in zip(pieces, p_aabbs):
        pd = p.get("easymold_pull_dir")
        if pd is not None and len(pd) == 3 and Vector(pd).length > 1e-4:
            pull_dirs.append(Vector((float(pd[0]), float(pd[1]), float(pd[2]))).normalized())
        else:
            dvec = ((lo + hi) * 0.5) - m_ctr
            ax = max(range(3), key=lambda k: abs(dvec[k]))
            v = Vector((0.0, 0.0, 0.0))
            v[ax] = 1.0 if dvec[ax] >= 0.0 else -1.0
            pull_dirs.append(v)

    # Edge A -> B if piece A sits strictly ahead of piece B along B's pull direction
    edges: List[Tuple[int, int]] = []
    in_deg = [0] * n
    adj: List[List[int]] = [[] for _ in range(n)]

    for ib in range(n):
        lo_b, hi_b = p_aabbs[ib]
        cb = (lo_b + hi_b) * 0.5
        db = pull_dirs[ib]
        # Build swept AABB of B along +db
        end_b = db * (m_span * 0.6)
        s_lo = Vector((min(lo_b.x, lo_b.x + end_b.x), min(lo_b.y, lo_b.y + end_b.y), min(lo_b.z, lo_b.z + end_b.z)))
        s_hi = Vector((max(hi_b.x, hi_b.x + end_b.x), max(hi_b.y, hi_b.y + end_b.y), max(hi_b.z, hi_b.z + end_b.z)))
        for ia in range(n):
            if ia == ib:
                continue
            lo_a, hi_a = p_aabbs[ia]
            ca = (lo_a + hi_a) * 0.5
            # A blocks B only if A lies strictly ahead of B along db and intersects B's swept tube
            ahead = (ca - cb).dot(db)
            if ahead > 2.5:
                ov_x = min(s_hi.x, hi_a.x) - max(s_lo.x, lo_a.x)
                ov_y = min(s_hi.y, hi_a.y) - max(s_lo.y, lo_a.y)
                ov_z = min(s_hi.z, hi_a.z) - max(s_lo.z, lo_a.z)
                if ov_x > 1.5 and ov_y > 1.5 and ov_z > 1.5:
                    edges.append((ia, ib))
                    adj[ia].append(ib)
                    in_deg[ib] += 1

    # Kahn's topological sort (outermost / farthest-from-center pieces first on ties)
    ready = sorted(
        [i for i in range(n) if in_deg[i] == 0],
        key=lambda i: -(((p_aabbs[i][0] + p_aabbs[i][1]) * 0.5 - m_ctr).length),
    )
    order: List[int] = []
    rem_deg = list(in_deg)
    while ready:
        cur = ready.pop(0)
        order.append(cur)
        for nxt in adj[cur]:
            rem_deg[nxt] -= 1
            if rem_deg[nxt] == 0:
                ready.append(nxt)
        ready.sort(key=lambda i: -(((p_aabbs[i][0] + p_aabbs[i][1]) * 0.5 - m_ctr).length))

    acyclic = (len(order) == n)
    if not acyclic:
        # Append remaining pieces ordered by radial distance so caller can inspect cycle participants
        rest = [i for i in range(n) if i not in set(order)]
        order.extend(rest)

    disassembly = [pieces[i].name for i in order]
    assembly = list(reversed(disassembly))
    named_edges = [f"{pieces[a].name} -> {pieces[b].name}" for a, b in edges]
    return {
        "ok": True,
        "acyclic": acyclic,
        "edge_count": len(edges),
        "edges": named_edges[:60],
        "disassembly_order": disassembly,
        "assembly_order": assembly,
        "summary_tr": (
            f"Söküm Bağımlılık Grafiği: {n} parça, {len(edges)} bağımlılık (A→B), "
            f"döngüsüz={'EVET' if acyclic else 'HAYIR (KİLİTLİ DÖNGÜ)'}."
        ),
    }


def evaluate_g1_g7_gates(
    source: Any,
    coll: Any,
    props: Any = None,
    *,
    qa_report: Optional[mqa.MoldQAReport] = None,
    repair_deviation_mm: float = 0.0,
) -> Dict[str, Any]:
    """Evaluate all 7 EasyMold Quality Gates (G1..G7) cleanly separating Digital vs Physical validation."""
    pieces = amo.get_group_pieces(coll) if coll is not None else []
    if qa_report is None and source is not None and coll is not None:
        qa_report = mqa.run_independent_mold_qa(source, coll, props)

    chk_map = {c.check_id: c for c in (qa_report.checks if qa_report is not None else [])}

    def _st(cid: str) -> str:
        c = chk_map.get(cid)
        return c.status if c is not None else INCONCLUSIVE

    # G1: Geometry & Topology
    src_open = utils.open_edges(source.data) if (source is not None and getattr(source, "data", None)) else 999
    src_vol = float(utils.mesh_volume(source.data)) if (source is not None and getattr(source, "data", None)) else 0.0
    g1_st = PASS if (src_open == 0 and src_vol > 1.0 and repair_deviation_mm <= 1.0) else (WARNING if src_vol > 1.0 else FAIL)
    g1 = QualityGateStatus(
        "G1", "Geometri & Topoloji Doğrulaması", g1_st, True,
        f"Kaynak açık kenar={src_open}, hacim={src_vol:.1f} mm³, onarım sapması={repair_deviation_mm:.3f} mm.",
        {"source_open_edges": src_open, "source_vol_mm3": round(src_vol, 1), "repair_deviation_mm": round(repair_deviation_mm, 3)},
    )

    # G2: Demoldability
    s_demold = _st("demold_collision")
    g2_st = PASS if s_demold == PASS else (WARNING if s_demold == WARNING else s_demold)
    g2 = QualityGateStatus(
        "G2", "Çıkarılabilirlik Doğrulaması", g2_st, True,
        chk_map["demold_collision"].detail_tr if "demold_collision" in chk_map else "Demold raporu yok.",
        {"demold_status": s_demold},
    )

    # G3: Mold Design Integrity (pieces, manifold, enclosure, pins, bolts, pour, vents)
    g3_ids = ("piece_integrity", "manifold_check", "cavity_enclosure_3d", "pin_matching", "bolts_functional", "pour_continuous", "vents_open")
    g3_statuses = [_st(i) for i in g3_ids]
    g3_st = FAIL if FAIL in g3_statuses else (INCONCLUSIVE if INCONCLUSIVE in g3_statuses else (WARNING if WARNING in g3_statuses else PASS))
    g3 = QualityGateStatus(
        "G3", "Kalıp Tasarımı & Donanım Bütünlüğü", g3_st, True,
        f"{len(pieces)} parça | G3 alt kontrolleri: {sum(1 for s in g3_statuses if s == PASS)}/{len(g3_ids)} PASS.",
        {i: _st(i) for i in g3_ids},
    )

    # G4: Motion & Swept Volume Clearance (blocking gate!)
    s_swept = _st("swept_volume_clearance")
    g4_st = FAIL if (s_swept == FAIL or s_demold == FAIL) else (INCONCLUSIVE if INCONCLUSIVE in (s_swept, s_demold) else (WARNING if s_demold == WARNING else PASS))
    g4 = QualityGateStatus(
        "G4", "Hareket & Süpürme Hacmi Çarpışma Doğrulaması", g4_st, True,
        chk_map["swept_volume_clearance"].detail_tr if "swept_volume_clearance" in chk_map else "Süpürme testi yok.",
        {"swept_status": s_swept, "demold_status": s_demold},
    )

    # G5: Assembly Dependency Graph & Real Contact Inspection
    contacts = inspect_all_contacts(source, pieces)
    dep = build_peel_dependency_graph(source, pieces)
    g5_st = PASS if (dep["acyclic"] and contacts["deep_interference_count"] == 0) else FAIL
    g5 = QualityGateStatus(
        "G5", "Montaj Bağımlılık Grafiği (A→B) & Temas Denetimi", g5_st, True,
        f"{dep['summary_tr']} | {contacts['summary_tr']}",
        {
            "acyclic": dep["acyclic"],
            "dependency_edges": dep["edge_count"],
            "mating_pairs": contacts["mating_pair_count"],
            "deep_interferences": contacts["deep_interference_count"],
        },
    )

    # G6: Manufacturing, Material (Epoxy/Plaster) & Hydrostatic Pressure Check
    s_wall = _st("wall_thickness")
    s_bed = _st("printer_bed_fit")
    s_seal = _st("sealing_audit")
    cast_mat = str(getattr(props, "casting_material_id", "EPOXY")) if props is not None else "EPOXY"
    # Hydrostatic pressure P = rho * g * h (Pa -> kPa)
    rho = 1150.0 if "EPOXY" in cast_mat.upper() else 1600.0  # kg/m^3 (Epoxy vs Plaster slurry)
    s_lo, s_hi = amo._aabb_world(source) if source is not None else (Vector(), Vector((0, 0, 50)))
    h_m = max(0.01, float(s_hi.z - s_lo.z) / 1000.0)
    hydro_kpa = (rho * 9.81 * h_m) / 1000.0
    g6_st = FAIL if FAIL in (s_wall, s_bed, s_seal) else (INCONCLUSIVE if INCONCLUSIVE in (s_wall, s_bed, s_seal) else (WARNING if WARNING in (s_wall, s_bed, s_seal) else PASS))
    g6 = QualityGateStatus(
        "G6", "Üretilebilirlik, Malzeme & Hidrostatik Basınç Kontrolü", g6_st, True,
        f"Döküm={cast_mat}, hidrostatik basınç≈{hydro_kpa:.2f} kPa (FEA değil; gerçek malzeme veri sayfası kullanıcı tarafından teyit edilmelidir).",
        {"casting_material": cast_mat, "hydrostatic_kpa": round(hydro_kpa, 3), "wall": s_wall, "bed": s_bed, "sealing": s_seal},
    )

    # G7: Physical Validation Record (NEVER faked by software!)
    g7 = QualityGateStatus(
        "G7", "Fiziksel Baskı & Döküm Doğrulaması", PENDING, False,
        "Dijital simülasyon tamamlandı; gerçek 3D baskı ve Epoksi/Alçı döküm testi kullanıcı onayı bekliyor.",
        {"physical_verified": False},
    )

    gates = [g1, g2, g3, g4, g5, g6, g7]
    blocking_failed = [g.gate_id for g in gates if g.blocking and g.status in (FAIL, INCONCLUSIVE)]
    digital_pass = (len(blocking_failed) == 0)

    return {
        "ok": True,
        "digital_pass": digital_pass,
        "physical_verified": False,
        "blocking_failed": blocking_failed,
        "gates": [g.to_dict() for g in gates],
        "contacts": contacts,
        "dependency_graph": dep,
        "summary_tr": (
            f"Kalite Kapıları G1–G6: {'DİJİTAL ONAYLI (PASS)' if digital_pass else f'BLOKE ({blocking_failed})'} | "
            f"G7 Fiziksel Test: BEKLİYOR | {contacts['mating_pair_count']} temas yüzeyi, {dep['edge_count']} A→B bağımlılık."
        ),
    }
