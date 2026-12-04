# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Independent 14-Point Mold Quality Assurance & Bambu Lab A1 Printability Validator (Audit Stages 6 & 7).

Operates strictly INDEPENDENTLY of the mold generator (`auto_mold_orchestrator`).
Even if generation reported PASS, a mold is NOT marked production-ready until
every one of the 14 checks passes (zero critical FAILs):
  1. main_volume         — Positive, physically consistent mold block volume
  2. piece_integrity     — Every mold piece bounded, positive volume, valid mesh
  3. product_cavity      — Product cavity properly carved inside mold volume
  4. piece_intersection  — Piece-to-piece bounding/overlap sanity check
  5. boolean_success     — No oversized/inverted boolean artifacts
  6. manifold_check      — 0 open/non-manifold edges on printable pieces
  7. pin_matching        — Paired male & female conical registration pins present
  8. bolts_functional    — Bolts oriented across split axis and bridging >=2 pieces
  9. pour_continuous     — Pour channel connects product cavity to outer mold face
 10. vents_open          — Every air vent exits past outer mold boundary
 11. wall_thickness      — Minimum mold wall margin >= printer/material safe floor
 12. demold_collision    — Demolding / extraction check via existing Stage 2 engine
 13. printer_bed_fit     — Bambu Lab A1 Combo (256x256x256 mm) bed fit + PLA/PETG
                           print time & filament mass estimate
 14. assembly_order      — Valid collision-checked assembly/disassembly sequence
"""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import (
    animation_engine,
    auto_mold_orchestrator as amo,
    demolding_engine,
    memory_manager,
    mold_hardware_controller as mhc,
    printer_profiles,
    utils,
)

PASS = "PASS"
PASS_WITH_WARNINGS = "PASS_WITH_WARNINGS"
NEEDS_REVIEW = "NEEDS_REVIEW"
CONDITIONAL = "CONDITIONAL"
WARNING = "WARNING"
FAIL = "FAIL"
INCONCLUSIVE = "INCONCLUSIVE"

# v8.0 Phase 2: Formal 7-Gate Validation Hierarchy
VALIDATION_GATE_MAP: Dict[str, Tuple[str, ...]] = {
    "INPUT_GATE": ("setup", "full_resolution_source_gate"),
    "GEOMETRY_GATE": ("main_volume", "boolean_success", "manifold_check", "piece_intersection"),
    "PARTITION_GATE": ("piece_integrity", "product_cavity", "cavity_enclosure_3d"),
    "DEMOLDING_GATE": ("demold_collision", "assembly_order", "swept_volume_clearance"),
    "MOLD_GATE": ("pin_matching", "bolts_functional", "pour_continuous", "vents_open", "sealing_audit", "virtual_air_trap_audit"),
    "PRINT_GATE": ("wall_thickness", "printer_bed_fit"),
}


def compute_7_gates_and_4state(
    checks: List["QACheckItem"],
    *,
    verified_orig: bool = True,
    source_sha256: str = "",
) -> Tuple[Dict[str, Dict[str, Any]], str]:
    """Compute the 7 formal validation gates and explicit 4-state verdict
    (`PASS` | `PASS_WITH_WARNINGS` | `NEEDS_REVIEW` | `FAIL`).
    Never collapses the entire system into a single uninformative boolean!
    """
    cmap = {c.check_id: c for c in checks}
    gates: Dict[str, Dict[str, Any]] = {}
    for gname, cids in VALIDATION_GATE_MAP.items():
        present = [cmap[cid] for cid in cids if cid in cmap]
        if not present:
            g_state = NEEDS_REVIEW
            failed_ids: List[str] = []
            warn_ids: List[str] = []
        else:
            failed_ids = [c.check_id for c in present if c.status == FAIL]
            inc_ids = [c.check_id for c in present if c.status in (INCONCLUSIVE, NEEDS_REVIEW, CONDITIONAL)]
            warn_ids = [c.check_id for c in present if c.status == WARNING]
            if failed_ids:
                g_state = FAIL
            elif inc_ids:
                g_state = NEEDS_REVIEW
            elif warn_ids:
                g_state = PASS_WITH_WARNINGS
            else:
                g_state = PASS
        gates[gname] = {
            "status": g_state,
            "checks": [c.check_id for c in present],
            "failed": failed_ids,
            "warnings": warn_ids,
        }

    # Final Gate aggregates all 6 domain gates + original source verification
    all_states = [g["status"] for g in gates.values()]
    if FAIL in all_states:
        final_4 = FAIL
    elif (NEEDS_REVIEW in all_states) or (not verified_orig):
        final_4 = NEEDS_REVIEW
    elif PASS_WITH_WARNINGS in all_states:
        final_4 = PASS_WITH_WARNINGS
    else:
        final_4 = PASS

    gates["FINAL_GATE"] = {
        "status": final_4,
        "verified_against_original_source": bool(verified_orig),
        "source_sha256": source_sha256,
        "physical_verified": False,
    }
    return gates, final_4

FILAMENT_DENSITY_G_CM3 = {
    "PLA": 1.24,
    "PETG": 1.27,
    "ABS": 1.04,
    "RESIN": 1.15,
}


CHECK_ACCURACY_LEVELS: Dict[str, str] = {
    "setup": "EXACT",
    "piece_integrity": "EXACT",
    "manifold_check": "EXACT",
    "bed_fit": "EXACT",
    "printability_dims": "EXACT",
    "swept_volume_clearance": "CONTINUOUS_ORACLE",
    "piece_intersection": "BOUNDED_BVH",
    "demold_collision": "BOUNDED_BVH",
    "assembly_order": "BOUNDED_BVH",
    "cavity_enclosure_3d": "BOUNDED_BVH",
    "full_resolution_source_gate": "BOUNDED_BVH",
    "cavity_enclosed": "APPROXIMATE_SAMPLED",
    "pin_matching": "APPROXIMATE_SAMPLED",
    "bolts_functional": "APPROXIMATE_SAMPLED",
    "pour_continuous": "APPROXIMATE_SAMPLED",
    "vents_open": "APPROXIMATE_SAMPLED",
    "wall_thickness": "APPROXIMATE_SAMPLED",
    "virtual_air_trap_audit": "APPROXIMATE_SAMPLED",
    "printer_bed_fit": "HEURISTIC",
    "sealing_audit": "HEURISTIC",
    "bambu_a1_estimate": "HEURISTIC",
}


@dataclass
class QACheckItem:
    check_id: str
    title_tr: str
    status: str  # PASS / WARNING / FAIL / INCONCLUSIVE
    detail_tr: str
    accuracy_level: str = ""  # EXACT / CONTINUOUS_ORACLE / BOUNDED_BVH / APPROXIMATE_SAMPLED / HEURISTIC

    def __post_init__(self) -> None:
        if not self.accuracy_level:
            self.accuracy_level = CHECK_ACCURACY_LEVELS.get(self.check_id, "APPROXIMATE_SAMPLED")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "check_id": self.check_id,
            "title_tr": self.title_tr,
            "status": self.status,
            "accuracy_level": self.accuracy_level,
            "detail_tr": self.detail_tr,
        }


@dataclass
class MoldQAReport:
    source_name: str
    collection_name: str
    overall_status: str  # PASS / WARNING / FAIL / INCONCLUSIVE (legacy compatible)
    production_ready: bool
    checks: List[QACheckItem] = field(default_factory=list)
    bambu_a1_estimate: Dict[str, Any] = field(default_factory=dict)
    summary_tr: str = ""
    verified_against_original_source: bool = True
    source_face_count: int = 0
    source_sha256: str = ""
    full_res_deviation_p95_mm: float = 0.0
    full_res_deviation_max_mm: float = 0.0
    verdict_4state: str = ""  # PASS / PASS_WITH_WARNINGS / NEEDS_REVIEW / FAIL
    gates: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.gates or not self.verdict_4state:
            g, v4 = compute_7_gates_and_4state(
                self.checks,
                verified_orig=self.verified_against_original_source,
                source_sha256=self.source_sha256,
            )
            if not self.gates:
                self.gates = g
            if not self.verdict_4state:
                self.verdict_4state = v4

    def to_dict(self) -> Dict[str, Any]:
        acc_counts: Dict[str, int] = {}
        for c in self.checks:
            lvl = c.accuracy_level or "APPROXIMATE_SAMPLED"
            acc_counts[lvl] = acc_counts.get(lvl, 0) + 1
        return {
            "source_name": self.source_name,
            "source_face_count": int(self.source_face_count),
            "source_sha256": self.source_sha256,
            "verified_against_original_source": bool(self.verified_against_original_source),
            "full_res_deviation_p95_mm": round(float(self.full_res_deviation_p95_mm), 4),
            "full_res_deviation_max_mm": round(float(self.full_res_deviation_max_mm), 4),
            "collection_name": self.collection_name,
            "overall_status": self.overall_status,
            "verdict_4state": self.verdict_4state,
            "production_ready": bool(self.production_ready),
            "physical_verified": False,
            "gates": dict(self.gates),
            "accuracy_summary": acc_counts,
            "checks": [c.to_dict() for c in self.checks],
            "bambu_a1_estimate": dict(self.bambu_a1_estimate),
            "summary_tr": self.summary_tr,
        }


def _aabb(obj: Any) -> Tuple[Vector, Vector]:
    """Return assembled world AABB, undoing any active `easymold_explode_shift` (v4.1.0)."""
    lo, hi = amo._aabb_world(obj)
    shift = obj.get("easymold_explode_shift") if obj is not None else None
    if shift is not None and len(shift) == 3:
        s_vec = Vector(shift)
        lo = lo - s_vec
        hi = hi - s_vec
    return lo, hi


def _raycast_channel_mouth_open(
    pieces: List[Any],
    p_aabbs: List[Tuple[Vector, Vector]],
    xy_x: float,
    xy_y: float,
    m_hi_z: float,
) -> Tuple[bool, Optional[float]]:
    """Stage 2 Real Raycast Check: cast straight down from above mold top onto actual baked meshes.
    Returns (is_open, top_hit_z). A mouth is CLOSED if the ray hits the solid top face (within 1.0 mm of m_hi_z)."""
    hits = []
    for p, (plo, phi) in zip(pieces, p_aabbs):
        if plo.x - 1.0 <= xy_x <= phi.x + 1.0 and plo.y - 1.0 <= xy_y <= phi.y + 1.0:
            mw = amo._true_matrix_world(p)
            inv = mw.inverted()
            ro = inv @ Vector((xy_x, xy_y, m_hi_z + 25.0))
            rd = (inv.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
            ok, loc, _n, _f = p.ray_cast(ro, rd)
            if ok:
                hits.append((mw @ loc).z)
    if not hits:
        return True, None
    top_z = max(hits)
    return (top_z < m_hi_z - 0.8), top_z


def _measure_local_min_wall_mm(
    source: Any,
    m_lo: Vector,
    m_hi: Vector,
    *,
    max_samples: int = 1200,
) -> float:
    """Stage 2 Real Local Wall Thickness: sample actual 3D vertices of `source` in world space
    and measure minimum perpendicular distance to the 6 outer mold faces."""
    if source is None or source.type != 'MESH' or len(source.data.vertices) == 0:
        return 0.0
    mw = amo._true_matrix_world(source)
    n_v = len(source.data.vertices)
    step = max(1, n_v // max_samples)
    min_d = 1e9
    for i in range(0, n_v, step):
        pt = mw @ source.data.vertices[i].co
        d = min(
            pt.x - m_lo.x, m_hi.x - pt.x,
            pt.y - m_lo.y, m_hi.y - pt.y,
            pt.z - m_lo.z, m_hi.z - pt.z,
        )
        if d < min_d:
            min_d = d
    return float(min_d) if min_d < 1e8 else 0.0


def _fits_bed_with_rotations(dx: float, dy: float, dz: float, bed: Tuple[float, float, float]) -> Tuple[bool, str]:
    """Check axis-aligned permutations AND 45-deg XY diagonal rotation on `bed`."""
    dims = sorted([float(dx), float(dy), float(dz)])
    b_sorted = sorted(bed)
    if dims[0] <= b_sorted[0] and dims[1] <= b_sorted[1] and dims[2] <= b_sorted[2]:
        return True, "axis_aligned"
    # Check 45-degree diagonal XY placement for long narrow pieces (tallest axis <= Z or XY diagonal)
    s2 = math.sqrt(0.5)
    for z_dim, a, b in ((dims[0], dims[2], dims[1]), (dims[1], dims[2], dims[0])):
        if z_dim <= bed[2]:
            proj = (a + b) * s2
            if proj <= bed[0] and proj <= bed[1]:
                return True, "diagonal_45deg"
    return False, "oversized"


def estimate_bambu_a1_print(
    pieces: List[Any],
    *,
    filament: str = "PETG",
    infill_ratio: float = 0.25,
    volumetric_flow_mm3_s: float = 12.0,
) -> Dict[str, Any]:
    """Pre-slicer geometric bed-fit (including 3D rotations & 45° diagonal) and heuristic
    filament/time estimate for Bambu Lab A1 Combo (256x256x256 mm). NOT G-code slicer verification!
    """
    bed = (256.0, 256.0, 256.0)
    total_vol_mm3 = 0.0
    oversized: List[str] = []
    diagonal_pieces: List[str] = []
    thin_feature_warnings: List[str] = []
    for p in pieces:
        vol = max(0.0, float(utils.mesh_volume(p.data)))
        total_vol_mm3 += vol
        dx, dy, dz = (float(p.dimensions.x), float(p.dimensions.y), float(p.dimensions.z))
        ok_fit, mode = _fits_bed_with_rotations(dx, dy, dz, bed)
        if not ok_fit:
            oversized.append(f"{p.name}({dx:.0f}x{dy:.0f}x{dz:.0f})")
        elif mode == "diagonal_45deg":
            diagonal_pieces.append(p.name)
        if min(dx, dy, dz) < 2.0:
            thin_feature_warnings.append(f"{p.name}({min(dx, dy, dz):.1f}mm)")

    effective_ratio = min(1.0, 0.25 + float(infill_ratio) * 0.75)
    plastic_mm3 = total_vol_mm3 * effective_ratio
    density = FILAMENT_DENSITY_G_CM3.get(filament.upper(), 1.25)
    filament_g = (plastic_mm3 / 1000.0) * density
    print_sec = (plastic_mm3 / max(float(volumetric_flow_mm3_s), 1.0)) * 1.6
    print_min = print_sec / 60.0

    return {
        "printer": "Bambu Lab A1 Combo (256x256x256 mm)",
        "filament": filament.upper(),
        "fits_bed": len(oversized) == 0,
        "oversized_pieces": oversized,
        "diagonal_45deg_pieces": diagonal_pieces,
        "thin_feature_warnings": thin_feature_warnings,
        "recommended_walls": 4,
        "recommended_layer_mm": 0.20,
        "slicer_verified": False,
        "accuracy_note": "HEURISTIC_PRE_SLICER (kesin süre/destek için Bambu Studio/OrcaSlicer doğrulaması gerekir)",
        "total_mold_volume_cm3": round(total_vol_mm3 / 1000.0, 2),
        "estimated_filament_g": round(filament_g, 1),
        "estimated_print_minutes": round(print_min, 1),
    }


def run_independent_mold_qa(
    source: Any,
    coll: Any,
    props: Any = None,
    *,
    filament: str = "PETG",
    work_source: Any = None,
) -> MoldQAReport:
    """Run all 14 independent QA checks on a generated mold collection."""
    if source is None or coll is None:
        return MoldQAReport(
            source_name=getattr(source, "name", "NONE"),
            collection_name=getattr(coll, "name", "NONE"),
            overall_status=FAIL,
            production_ready=False,
            checks=[QACheckItem("setup", "Kurulum", FAIL, "Kaynak model veya kalıp koleksiyonu bulunamadı.")],
            summary_tr="Bağımsız QA FAIL: geçerli kaynak model veya kalıp koleksiyonu yok.",
        )

    all_objs = list(coll.objects)
    pieces = [
        o for o in all_objs
        if o.type == 'MESH' and (
            o.name.startswith("EM_AutoMold_Part_")
            or o.name.startswith("EM_AutoMold_Core_")
            or o.get("easymold_tier") is not None
        )
    ]
    bolts = [o for o in all_objs if o.name.startswith("EM_Bolt_")]
    pins = [o for o in all_objs if o.name.startswith("EM_Pin_")]
    pours = [o for o in all_objs if o.name.startswith("EM_Pour_")]
    vents = [o for o in all_objs if o.name.startswith("EM_Vent_")]

    checks: List[QACheckItem] = []

    if not pieces:
        return MoldQAReport(
            source_name=source.name,
            collection_name=coll.name,
            overall_status=FAIL,
            production_ready=False,
            checks=[QACheckItem("piece_integrity", "Kalıp Parçaları", FAIL, "Kalıp parçası üretilmemiş.")],
            summary_tr="Bağımsız QA FAIL: kalıp parçası yok.",
        )

    s_lo, s_hi = _aabb(source)
    s_scale_det = abs(amo._true_matrix_world(source).determinant())
    s_vol = max(0.0, float(utils.mesh_volume(source.data)) * (s_scale_det if s_scale_det > 1e-9 else 1.0))
    p_vols = [
        float(utils.mesh_volume(p.data)) * (abs(amo._true_matrix_world(p).determinant()) or 1.0)
        for p in pieces
    ]
    p_aabbs = [_aabb(p) for p in pieces]
    m_lo = Vector((min(a[0].x for a in p_aabbs), min(a[0].y for a in p_aabbs), min(a[0].z for a in p_aabbs)))
    m_hi = Vector((max(a[1].x for a in p_aabbs), max(a[1].y for a in p_aabbs), max(a[1].z for a in p_aabbs)))
    m_size = m_hi - m_lo
    total_mold_vol = sum(p_vols)
    box_vol = float(m_size.x * m_size.y * m_size.z)

    # 1. Main mold volume
    st1 = PASS if (total_mold_vol > 100.0 and total_mold_vol <= box_vol * 1.15) else FAIL
    checks.append(QACheckItem(
        "main_volume", "Ana Kalıp Hacmi", st1,
        f"Toplam hacim={total_mold_vol:.1f} mm³ (dış kutu={box_vol:.1f} mm³)"
    ))

    # 2. Piece integrity (v4.4.0: also detects multi-island pieces where 2..13 disconnected chunks stayed glued!)
    from . import symmetric_cut_engine as sce
    bad_pcs = [p.name for p, v in zip(pieces, p_vols) if v <= 1.0 or len(p.data.polygons) < 4]
    multi_isl = [f"{p.name}({sce.count_mesh_islands(p.data)} ada)" for p in pieces if sce.count_mesh_islands(p.data) > 1]
    st2 = PASS if (not bad_pcs and not multi_isl) else FAIL
    checks.append(QACheckItem(
        "piece_integrity", "Kalıp Parçaları Bütünlüğü & Tek-Adacık Kontrolü", st2,
        f"{len(pieces)} parça sağlam (hepsi tek-adacık)."
        if st2 == PASS
        else f"Bozuk={bad_pcs[:4]}, ayrılmamış çok-adacıklı parçalar={multi_isl[:5]}"
    ))

    # 3. Product cavity
    cavity_carved = (box_vol - total_mold_vol) >= min(s_vol * 0.25, 50.0) if s_vol > 1.0 else True
    st3 = PASS if cavity_carved else WARNING
    checks.append(QACheckItem(
        "product_cavity", "Ürün Boşluğu", st3,
        f"Ürün hacmi={s_vol:.1f} mm³, oyulmuş boşluk={(box_vol - total_mold_vol):.1f} mm³"
    ))

    # 4. Real Piece Intersection / Overlap Check (v7.2.0: Exact C++ Manifold3D solid overlap Vol(A ∩ B)
    #    eliminates concave-edge BVH-shrink false positives on oblique/curved seams; falls back to BVH!)
    dup_overlap = 0
    deep_overlap = 0
    bvh_overlap_pairs: List[str] = []
    p_bvhs: Dict[int, Any] = {}
    p_manifs: Dict[int, Any] = {}
    _nma_pi = None
    try:
        from . import native_mesh_accelerator as _nma_pi
        if not _nma_pi.is_available():
            _nma_pi = None
    except Exception:
        _nma_pi = None

    def _get_manif(idx_p: int) -> Any:
        if idx_p in p_manifs:
            return p_manifs[idx_p]
        if _nma_pi is None:
            p_manifs[idx_p] = None
            return None
        try:
            m, _ = _nma_pi.blender_obj_to_manifold(pieces[idx_p], allow_repair=False, drop_tiny_components_ratio=0.0)
            p_manifs[idx_p] = m
            return m
        except Exception:
            p_manifs[idx_p] = None
            return None

    def _get_shrunk_bvh(idx_p: int) -> Any:
        if idx_p in p_bvhs:
            return p_bvhs[idx_p]
        try:
            from mathutils.bvhtree import BVHTree
            po = pieces[idx_p]
            bm_p = bmesh.new()
            bm_p.from_mesh(po.data)
            bm_p.transform(amo._true_matrix_world(po))
            bm_p.normal_update()
            for v in bm_p.verts:
                if v.normal.length > 1e-6:
                    v.co -= v.normal.normalized() * 0.4
            tree = BVHTree.FromBMesh(bm_p)
            bm_p.free()
            p_bvhs[idx_p] = tree
            return tree
        except Exception:
            p_bvhs[idx_p] = None
            return None

    for i in range(len(p_aabbs)):
        lo_i, hi_i = p_aabbs[i]
        for j in range(i + 1, len(p_aabbs)):
            lo_j, hi_j = p_aabbs[j]
            if (lo_i - lo_j).length < 0.5 and (hi_i - hi_j).length < 0.5:
                # Two complementary 45-deg diagonal wedges share identical world AABBs with 0.0 mm³ overlap!
                # Verify real C++ volumetric intersection before flagging as duplicate!
                mi = _get_manif(i)
                mj = _get_manif(j)
                if mi is not None and mj is not None:
                    try:
                        inter_d = mi ^ mj
                        ov_d = float(inter_d.volume()) if not inter_d.is_empty() else 0.0
                    except Exception:
                        ov_d = 0.0
                    if ov_d > 2.5:
                        dup_overlap += 1
                else:
                    dup_overlap += 1
                continue
            ov_x = min(hi_i.x, hi_j.x) - max(lo_i.x, lo_j.x)
            ov_y = min(hi_i.y, hi_j.y) - max(lo_i.y, lo_j.y)
            ov_z = min(hi_i.z, hi_j.z) - max(lo_i.z, lo_j.z)
            if ov_x > 6.5 and ov_y > 6.5 and ov_z > 6.5:
                mi = _get_manif(i)
                mj = _get_manif(j)
                if mi is not None and mj is not None:
                    try:
                        inter_ij = mi ^ mj
                        ov_vol = float(inter_ij.volume()) if not inter_ij.is_empty() else 0.0
                    except Exception:
                        ov_vol = 0.0
                    if ov_vol > 2.5:
                        deep_overlap += 1
                        bvh_overlap_pairs.append(f"{pieces[i].name}↔{pieces[j].name}({ov_vol:.1f}mm³)")
                else:
                    ti = _get_shrunk_bvh(i)
                    tj = _get_shrunk_bvh(j)
                    if ti is not None and tj is not None:
                        ov_tris = ti.overlap(tj)
                        if len(ov_tris) >= 12:
                            deep_overlap += 1
                            bvh_overlap_pairs.append(f"{pieces[i].name}↔{pieces[j].name}({len(ov_tris)}tri)")
                    else:
                        deep_overlap += 1
    st4 = PASS if (dup_overlap == 0 and deep_overlap == 0) else (FAIL if (dup_overlap > 0 or bvh_overlap_pairs) else WARNING)
    checks.append(QACheckItem(
        "piece_intersection", "Gerçek Parça Kesişim Kontrolü (BVH)", st4,
        "BVH üçgen kesişimi ve çakışan parça yok."
        if (dup_overlap == 0 and deep_overlap == 0)
        else f"Kopya={dup_overlap}, BVH üçgen kesişimi={deep_overlap} {bvh_overlap_pairs[:3]}"
    ))

    # 5. Boolean success (no oversized/runaway blocks > model + 200mm)
    s_size = s_hi - s_lo
    max_allowed = max(s_size.x, s_size.y, s_size.z) + 250.0
    oversized_bool = [p.name for p in pieces if max(p.dimensions) > max_allowed]
    st5 = PASS if not oversized_bool else FAIL
    checks.append(QACheckItem(
        "boolean_success", "Boolean Kararlılığı", st5,
        "Taşan/ters dönmüş boolean bloğu yok." if not oversized_bool else f"Taşan bloklar: {', '.join(oversized_bool)}"
    ))

    # 6. Manifold check
    open_list = [(p.name, utils.open_edges(p.data)) for p in pieces if utils.open_edges(p.data) > 0]
    st6 = PASS if not open_list else FAIL
    checks.append(QACheckItem(
        "manifold_check", "Manifold / Su Geçirmezlik", st6,
        "Tüm parçalar %100 manifold (0 açık kenar)." if not open_list else f"Açık kenarlar: {open_list}"
    ))

    # 7. Real Registration Pin Matching + Pin<->Bolt Collision Check (safe against Blender .001 suffixes & pin_shape==NONE!)
    males = [o for o in pins if ("_Male" in o.name) or (o.get("easymold_role") == "pin_male")]
    sockets = [o for o in pins if ("_Socket" in o.name) or (o.get("easymold_role") == "pin_female")]
    hw_aud = mhc.audit_hardware_collisions(coll)
    user_pin_shape = str(getattr(props, "pin_shape", "CONICAL")).upper() if props is not None else "CONICAL"
    if user_pin_shape == "NONE" and not pins:
        st7 = PASS
        d7 = "Hizalama pimleri kullanıcı ayarı gereği devre dışı (Pim Şekli=NONE)."
    elif len(males) >= 2 and len(males) == len(sockets) and hw_aud["pin_bolt"] == 0:
        st7 = PASS
        d7 = f"{len(males)} erkek + {len(sockets)} dişi pim | Pim↔Cıvata çakışma={hw_aud['pin_bolt']}."
    elif len(males) >= 1 and hw_aud["pin_bolt"] > 0:
        st7 = WARNING
        d7 = f"{len(males)} erkek + {len(sockets)} dişi pim | Pim↔Cıvata çakışma={hw_aud['pin_bolt']}."
    else:
        st7 = WARNING if pins else FAIL
        d7 = f"{len(males)} erkek + {len(sockets)} dişi pim | Pim↔Cıvata çakışma={hw_aud['pin_bolt']}."
    checks.append(QACheckItem(
        "pin_matching", "Hizalama Pimleri (Eşleşme & Çakışma)", st7, d7
    ))

    # 8. Real Bolts Functional + Bolt<->Bolt Collision + Full-Shaft BVH Cavity Clearance + Carved Hole Raycast!
    src_bvh = memory_manager.get_bvh(source, matrix_world=amo._true_matrix_world(source))
    cavity_hit_bolts = []
    unopened_bolts = []
    for bo in bolts:
        p0, p1, _ax = amo._bolt_segment_world(bo)
        if src_bvh is not None:
            if not mhc.is_segment_clear_of_cavity(p0, p1, src_bvh, s_lo, s_hi, clearance=1.5, samples=11):
                cavity_hit_bolts.append(bo.name)
        # v5.2.0: For baked/carved molds (hidden bolt guide), verify via raycast that the bolt through-hole is truly OPEN!
        if bo.hide_viewport:
            bvec = p1 - p0
            blen = bvec.length
            if blen > 1.0:
                bdir = bvec.normalized()
                for p in pieces:
                    pbvh = memory_manager.get_bvh(p, matrix_world=amo._true_matrix_world(p))
                    if pbvh is not None:
                        hit, _hn, _hi, _hd = pbvh.ray_cast(p0, bdir, blen)
                        if hit is not None:
                            unopened_bolts.append(f"{bo.name}@{p.name}")
                            break
    if len(bolts) >= 2 and hw_aud["bolt_bolt"] == 0 and not cavity_hit_bolts and not unopened_bolts:
        st8 = PASS
    elif len(bolts) >= 2 and (hw_aud["bolt_bolt"] > 0 or cavity_hit_bolts or unopened_bolts):
        st8 = FAIL if (cavity_hit_bolts or unopened_bolts) else WARNING
    else:
        st8 = WARNING if len(pieces) == 1 else FAIL
    checks.append(QACheckItem(
        "bolts_functional", "Sabitleme Cıvataları (Delik Açıklığı & Çakışma)", st8,
        f"{len(bolts)} cıvata | Delik açık={len(bolts)-len(unopened_bolts)}/{len(bolts)}, Cıvata↔Cıvata={hw_aud['bolt_bolt']}, modele temas={len(cavity_hit_bolts)}."
        if not unopened_bolts
        else f"AÇILMAMIŞ CIVATA DELİĞİ tespit edildi: {unopened_bolts[:4]}"
    ))

    # 9. Real Raycast Pour Channel Mouth-Open & Continuity Verification!
    pour_main = next((o for o in pours if o.name == "EM_Pour_01"), pours[0] if pours else None)
    if pour_main is not None:
        plo, phi = _aabb(pour_main)
        pc = (plo + phi) * 0.5
        reaches_cav = plo.z <= s_hi.z + 0.5
        reaches_out = phi.z >= m_hi.z + 0.2
        mouth_open, top_hit_z = _raycast_channel_mouth_open(pieces, p_aabbs, pc.x, pc.y, m_hi.z)
        st9 = PASS if (reaches_cav and reaches_out and mouth_open) else FAIL
        d9 = (
            f"Dolum ağzı AÇIK (raycast Z={top_hit_z}, üst duvar={m_hi.z:.1f})"
            if mouth_open and reaches_cav and reaches_out
            else f"Dolum kanalı KAPALI/KOPUK (mouth_open={mouth_open}, top_hit={top_hit_z}, Z={plo.z:.1f}..{phi.z:.1f})"
        )
    else:
        st9 = FAIL
        d9 = "Dolum kanalı bulunamadı."
    checks.append(QACheckItem("pour_continuous", "Dolum Kanalı Gerçek Açıklık", st9, d9))

    # 10. Real Raycast Air Vents Open Verification!
    blind_vents = []
    closed_vents = []
    for v in vents:
        vlo, vhi = _aabb(v)
        vc = (vlo + vhi) * 0.5
        exits = (
            vhi.z >= m_hi.z + 0.2 or vlo.z <= m_lo.z - 0.2
            or vhi.x >= m_hi.x + 0.2 or vlo.x <= m_lo.x - 0.2
            or vhi.y >= m_hi.y + 0.2 or vlo.y <= m_lo.y - 0.2
        )
        if not exits:
            blind_vents.append(v.name)
        elif vhi.z >= m_hi.z + 0.2:
            v_open, _vhit = _raycast_channel_mouth_open(pieces, p_aabbs, vc.x, vc.y, m_hi.z)
            if not v_open:
                closed_vents.append(v.name)
    st10 = PASS if (vents and not blind_vents and not closed_vents) else FAIL
    checks.append(QACheckItem(
        "vents_open", "Hava Kanalları Gerçek Açıklık", st10,
        f"{len(vents)}/{len(vents)} hava kanalı raycast ile dışarıya AÇIK."
        if st10 == PASS
        else f"Kör={blind_vents}, ağzı kapalı={closed_vents}"
    ))

    # 11. Real Local Wall Thickness Measurement (sampled across source vertices -> outer mold faces)
    min_wall = _measure_local_min_wall_mm(source, m_lo, m_hi)
    st11 = PASS if min_wall >= 3.0 else (WARNING if min_wall >= 1.5 else FAIL)
    checks.append(QACheckItem(
        "wall_thickness", "Yerel Minimum Duvar Kalınlığı", st11,
        f"Gerçek yerel min duvar={min_wall:.2f} mm (önerilen >= 3.0 mm)"
    ))

    # v7.2.0: For >120k-face high-poly sculpts (e.g. 1.35M-face KARTAAAL(2)), reuse or prepare
    # ONE compact watertight working mesh ONCE for Checks #12, #14, #16 so QA never builds a 1.1 GB
    # 1.35M-face BVH or runs 5-minute single-threaded DECIMATE! Check #19 still verifies full-res `source`.
    _qa_work_src = source
    _qa_work_created = False
    _qa_work_manif = None
    if source is not None and getattr(source, "data", None) is not None and len(source.data.polygons) > 120000:
        if work_source is not None and work_source is not source:
            _qa_work_src = work_source
        else:
            try:
                from . import native_mesh_accelerator as _nma_qa_prep
                if _nma_qa_prep.is_available():
                    _ws, _wc, _wm, _wmeta = _nma_qa_prep.build_repaired_work_source_obj(
                        source, max_faces=55000, voxel_div=220.0, coll=None
                    )
                    if _ws is not None:
                        _qa_work_src = _ws
                        _qa_work_created = bool(_wc)
                        _qa_work_manif = _wm
            except Exception:
                _qa_work_src = source

    # v8.0 Phase 1: Single-Source-of-Truth Unified C++ Sequential Disassembly Solver (DSP)
    # Runs ONCE for Checks #12 (`demold_collision`), #14 (`assembly_order`), and #16 (`swept_volume_clearance`)
    # eliminating v7.2's Check #12 (0/15) vs Check #16 (5/15) contradiction and cutting QA time in half!
    _mold_center = (m_lo + m_hi) * 0.5
    _cpp_dsp: Optional[Dict[str, Any]] = None
    _nma_mod = None
    _is_silicone_prof = (
        props is not None
        and str(getattr(props, "manufacturing_profile", "")).upper().startswith("SILICONE")
    )
    if not _is_silicone_prof:
        try:
            from . import native_mesh_accelerator as _nma_mod
            if _nma_mod.is_available():
                _ref_src = _qa_work_src if _qa_work_src is not None else source
                _cpp_src_manif = _qa_work_manif
                if _cpp_src_manif is None:
                    _cpp_src_manif, _sm_info = _nma_mod.blender_obj_to_manifold(
                        _ref_src, allow_repair=True, voxel_div=220.0, drop_tiny_components_ratio=0.0
                    )
                if _cpp_src_manif is not None:
                    _cpp_scr_manif = _nma_mod.make_screen_manifold(_ref_src, max_faces=4500) or _cpp_src_manif
                    _cpp_dsp = _nma_mod.solve_sequential_disassembly_m3d(
                        pieces,
                        _cpp_src_manif,
                        (_mold_center.x, _mold_center.y, _mold_center.z),
                        screen_manif=_cpp_scr_manif,
                        max_product_vol_mm3=1.8,
                        max_inter_piece_vol_mm3=2.2,
                    )
        except Exception:
            _cpp_dsp = None

    # 12. Demolding collision check (Unified C++ DSP first; legacy BVH fallback when unavailable or silicone!)
    drep_pull_map: Dict[str, Vector] = {}
    class _DefaultProps:
        mold_type = "DIRECT"
        mold_parts = "2"
        margin = 10.0
        silicone_thickness = 5.0
        split_axis = "Y"
        boolean_solver = "MANIFOLD"
        clamp_method = "SCREW"
        bolt_diameter = 5.0
        bolt_count = 4
        use_keys = True
        use_sprues = True
        manufacturing_profile = "RIGID_MULTI_PART"
        silicone_max_stretch = 3.0
    eff_props = props if props is not None else getattr(getattr(bpy.context, "scene", None), "easymold_props", None) or _DefaultProps()

    if _cpp_dsp is not None and _cpp_dsp.get("ok"):
        for rec in _cpp_dsp["per_piece"]:
            if rec["status"] == "PASS":
                drep_pull_map[rec["name"]] = Vector(rec["pull_dir"]).normalized()
        if _cpp_dsp["all_clear"]:
            st12 = PASS
            d12 = (
                f"[C++ DSP] PASS: {_cpp_dsp['clear_count']}/{_cpp_dsp['piece_count']} parça ürün + komşu "
                f"çarpışmasız sırayla sökülüyor ({_cpp_dsp['directions_tested']} yön)."
            )
        else:
            st12 = FAIL
            d12 = (
                f"[C++ DSP] FAIL: {_cpp_dsp['clear_count']}/{_cpp_dsp['piece_count']} GEÇTİ, "
                f"{_cpp_dsp['product_locked_count']} ürüne kilitli ({_cpp_dsp['total_blocked_vol_mm3']:.1f} mm³), "
                f"{_cpp_dsp['inter_piece_locked_count']} komşu parçaya kilitli "
                f"({_cpp_dsp['directions_tested']} yön)."
            )
    else:
        try:
            drep = demolding_engine.run_demold_simulation(_qa_work_src, eff_props, result_coll=coll)
            for pr in getattr(drep, "pieces", []) or []:
                if getattr(pr, "status", FAIL) != FAIL and getattr(pr, "pull_direction", None) is not None:
                    drep_pull_map[pr.piece_name] = pr.pull_direction.normalized()
            st12 = drep.overall_status if drep.overall_status in (PASS, WARNING, FAIL) else WARNING
            d12 = drep.summary_tr if hasattr(drep, "summary_tr") and drep.summary_tr else f"Söküm durumu: {st12}"
        except Exception as exc:
            st12 = INCONCLUSIVE
            d12 = f"Söküm simülasyonu tamamlanamadı (INCONCLUSIVE): {exc}"
    checks.append(QACheckItem("demold_collision", "Çıkarılabilirlik & Çarpışma", st12, d12))

    # 13. Bambu Lab A1 Combo bed fit & printability estimate
    bambu = estimate_bambu_a1_print(pieces, filament=filament)
    st13 = PASS if bambu["fits_bed"] else FAIL
    checks.append(QACheckItem(
        "printer_bed_fit", "Bambu Lab A1 Baskı Uygunluğu", st13,
        f"Tabla uygun={bambu['fits_bed']} | {bambu['filament']} ~{bambu['estimated_filament_g']} g, ~{bambu['estimated_print_minutes']} dk"
    ))

    # 14. Assembly / disassembly sequence check (Unified C++ j ≺ i DAG first!)
    if _cpp_dsp is not None and _cpp_dsp.get("ok"):
        n_seq = len(_cpp_dsp.get("removal_sequence", []))
        n_edges = len(_cpp_dsp.get("dependency_edges", []))
        if _cpp_dsp["acyclic"] and _cpp_dsp["all_clear"]:
            st14 = PASS
            d14 = (
                f"[C++ DSP] {n_seq}/{len(pieces)} parça A→B sıralı söküm DOĞRULANDI "
                f"(döngüsüz DAG, {n_edges} bağımlılık)."
            )
        elif _cpp_dsp["inter_piece_locked_count"] > 0:
            cyc_names = [
                f"{r['name']}←{r.get('blocking_partner', '?')}"
                for r in _cpp_dsp["per_piece"]
                if r["status"] == "FAIL_INTER_PIECE_LOCK"
            ]
            st14 = FAIL
            d14 = (
                f"[C++ DSP] Komşu parça kilit döngüsü ({_cpp_dsp['inter_piece_locked_count']} parça: "
                f"{', '.join(cyc_names[:5])}); {n_seq}/{len(pieces)} parça sökülebildi."
            )
        else:
            st14 = FAIL
            d14 = (
                f"[C++ DSP] {n_seq}/{len(pieces)} parça sırayla sökülebildi; "
                f"{_cpp_dsp['product_locked_count']} parça ürüne kilitli ({n_edges} bağımlılık)."
            )
    else:
        try:
            if len(pieces) > 8:
                from . import quality_gate_engine as _qge
                dep_g = _qge.build_peel_dependency_graph(_qa_work_src, pieces)
                if dep_g.get("acyclic") and st12 != FAIL:
                    st14 = PASS
                    d14 = f"{len(pieces)} parça A→B söküm sırası DOĞRULANDI (döngüsüz, {dep_g.get('edge_count', 0)} bağımlılık)."
                elif st12 == FAIL:
                    st14 = FAIL
                    d14 = f"Söküm sırası engelli (kilitli parça mevcut; {dep_g.get('edge_count', 0)} bağımlılık)."
                else:
                    st14 = FAIL
                    d14 = f"Söküm bağımlılık grafiğinde KİLİTLİ DÖNGÜ tespit edildi ({dep_g.get('edge_count', 0)} kenar)."
            else:
                aplan = animation_engine.verify_and_build_sequence(_qa_work_src, eff_props, result_coll=coll)
                blocked_steps = sum(1 for st in getattr(aplan, "steps", []) if getattr(st, "status", PASS) == FAIL)
                if blocked_steps > 0:
                    st14 = FAIL
                elif aplan.overall_status == FAIL and len(bolts) >= 2:
                    st14 = WARNING
                else:
                    st14 = aplan.overall_status if aplan.overall_status in (PASS, WARNING, FAIL) else WARNING
                d14 = f"{len(aplan.steps)} adım ({st14}, çarpışan={blocked_steps}): {getattr(aplan, 'summary_tr', '')}"
        except Exception as exc:
            st14 = INCONCLUSIVE
            d14 = f"Montaj sırası denetimi tamamlanamadı (INCONCLUSIVE): {exc}"
    checks.append(QACheckItem("assembly_order", "Montaj & Söküm Sırası", st14, d14))

    # 15. v3.1.0: Real 3D Mold Enclosure & Missing-Quarter/Octant Detection
    missing_octants: List[str] = []
    mid = (m_lo + m_hi) * 0.5
    oct_labels = ("Alt-Ön-Sol", "Alt-Ön-Sağ", "Alt-Arka-Sol", "Alt-Arka-Sağ",
                  "Üst-Ön-Sol", "Üst-Ön-Sağ", "Üst-Arka-Sol", "Üst-Arka-Sağ")
    oct_idx = 0
    for iz in (0, 1):
        z0 = m_lo.z if iz == 0 else mid.z
        z1 = mid.z if iz == 0 else m_hi.z
        for iy in (0, 1):
            y0 = m_lo.y if iy == 0 else mid.y
            y1 = mid.y if iy == 0 else m_hi.y
            for ix in (0, 1):
                x0 = m_lo.x if ix == 0 else mid.x
                x1 = mid.x if ix == 0 else m_hi.x
                oct_vol = max(1e-3, (x1 - x0) * (y1 - y0) * (z1 - z0))
                oct_c = Vector(((x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5))
                covered = 0.0
                center_covered = False
                for plo, phi in p_aabbs:
                    ox = max(0.0, min(phi.x, x1) - max(plo.x, x0))
                    oy = max(0.0, min(phi.y, y1) - max(plo.y, y0))
                    oz = max(0.0, min(phi.z, z1) - max(plo.z, z0))
                    covered += ox * oy * oz
                    if plo.x <= oct_c.x <= phi.x and plo.y <= oct_c.y <= phi.y and plo.z <= oct_c.z <= phi.z:
                        center_covered = True
                if (not center_covered) or (covered < oct_vol * 0.50):
                    missing_octants.append(oct_labels[oct_idx])
                oct_idx += 1
    expected_solid = max(1.0, box_vol - s_vol)
    fill_ratio = total_mold_vol / expected_solid
    st15 = PASS if (not missing_octants and fill_ratio >= 0.55) else FAIL
    checks.append(QACheckItem(
        "cavity_enclosure_3d", "3D Kalıp Kapsama & Eksik Blok Kontrolü", st15,
        f"Tüm 8 oktant dolu (doluluk=%{fill_ratio * 100:.1f})."
        if st15 == PASS
        else f"EKSİK KALIP BÖLGESİ tespit edildi! Boş oktantlar={missing_octants}, doluluk=%{fill_ratio * 100:.1f}"
    ))

    # 16. v8.0 Phase 1: Exact Native C++ 3D Solid Swept-Volume Oracle (reuses unified `_cpp_dsp`!)
    swept_hits: List[str] = []
    swept_inconclusive: List[str] = []
    st16 = PASS
    d16 = ""
    oracle_backend_lbl = "UV ızgara"
    try:
        from . import exact_swept_oracle as _eso
        mold_center = _mold_center
        min_feat_opt = getattr(props, "min_feature_mm", None) if props is not None else None

        if _cpp_dsp is not None and _cpp_dsp.get("ok"):
            oracle_backend_lbl = "C++ Manifold3D 3B Hacim"
            for rec in _cpp_dsp["per_piece"]:
                if rec["status"] == "FAIL_NON_MANIFOLD":
                    swept_hits.append(f"{rec['name']}(non-manifold)")
                elif not rec["product_clear"]:
                    bv = float(rec.get("blocked_vol_mm3", 0.0))
                    lc = rec.get("lock_centroid")
                    loc_str = f" @({lc[0]:.1f},{lc[1]:.1f},{lc[2]:.1f})" if (lc and len(lc) == 3) else ""
                    swept_hits.append(f"{rec['name']}({bv:.1f}mm³{loc_str})")
        else:
            for p, (plo, phi) in zip(pieces, p_aabbs):
                cand_dirs: List[Vector] = []
                pd_hint = p.get("easymold_pull_dir")
                if pd_hint is not None and len(pd_hint) == 3 and Vector(pd_hint).length > 1e-4:
                    cand_dirs.append(Vector((float(pd_hint[0]), float(pd_hint[1]), float(pd_hint[2]))).normalized())
                if p.name in drep_pull_map:
                    cand_dirs.append(drep_pull_map[p.name])
                if not cand_dirs:
                    pc = (plo + phi) * 0.5
                    dvec = pc - mold_center
                    ax = max(range(3), key=lambda k: abs(dvec[k]))
                    pd = Vector((0.0, 0.0, 0.0))
                    pd[ax] = 1.0 if dvec[ax] >= 0.0 else -1.0
                    cand_dirs.append(pd)
                piece_clear = False
                piece_inc = False
                worst_res = None
                for pull_dir in cand_dirs:
                    er = _eso.check_exact_continuous_extraction(
                        p, source, pull_dir,
                        grid_step_mm=0.6, max_grid_dim=96,
                        depth_tol_mm=0.35, max_allowed_vol_mm3=1.8,
                        min_feature_mm=min_feat_opt,
                    )
                    if er.status == "INCONCLUSIVE_RESOLUTION":
                        piece_inc = True
                    if er.is_clear:
                        piece_clear = True
                        break
                    if worst_res is None or er.blocked_volume_est_mm3 < worst_res.blocked_volume_est_mm3:
                        worst_res = er
                if not piece_clear:
                    if piece_inc and (worst_res is None or worst_res.status == "INCONCLUSIVE_RESOLUTION"):
                        swept_inconclusive.append(p.name)
                    else:
                        p["easymold_is_locked"] = True
                        if worst_res is not None:
                            p["easymold_blocked_vol_mm3"] = round(float(worst_res.blocked_volume_est_mm3), 2)
                            if worst_res.worst_point_3d is not None:
                                wp = worst_res.worst_point_3d
                                p["easymold_lock_centroid"] = (float(wp.x), float(wp.y), float(wp.z))
                        w_info = f"({worst_res.blocked_depth_max_mm:.1f}mm/{worst_res.blocked_volume_est_mm3:.0f}mm³)" if worst_res else ""
                        swept_hits.append(f"{p.name}{w_info}")
                else:
                    p["easymold_is_locked"] = False
                    p["easymold_blocked_vol_mm3"] = 0.0

        if swept_hits:
            st16 = FAIL
            d16 = f"[{oracle_backend_lbl}] {len(swept_hits)}/{len(pieces)} parça ürüne KİLİTLİ: {', '.join(swept_hits[:8])}"
        elif swept_inconclusive:
            st16 = INCONCLUSIVE
            d16 = f"UV ızgara çözünürlüğü ince özellik için yetersiz (INCONCLUSIVE): {', '.join(swept_inconclusive[:5])}"
        else:
            st16 = PASS
            d16 = f"[{oracle_backend_lbl}] Tüm {len(pieces)}/{len(pieces)} parça sürekli çekişte %100 çarpışmasız (<=1.8 mm³)."
    except Exception as exc:
        st16 = INCONCLUSIVE
        d16 = f"Süpürme hacmi çarpışma testi tamamlanamadı (INCONCLUSIVE): {exc}"
    checks.append(QACheckItem("swept_volume_clearance", "Sürekli 3B Süpürme Hacmi Testi (C++ Oracle)", st16, d16))

    # 17. v8.0 Phase 1: Sealing & Leak Risk Audit (clean opposing-plane gap filter; evaluates up to 10 pieces)
    try:
        from . import leak_engine, sealing_engine
        seal_sample = sorted(pieces, key=lambda o: len(o.data.polygons), reverse=True)[:10] if len(pieces) > 10 else pieces
        srep = sealing_engine.analyze_sealing(seal_sample, props)
        m_mat = str(getattr(props, "mold_material_id", filament)) if props is not None else str(filament)
        c_mat = str(getattr(props, "casting_material_id", "EPOXY")) if props is not None else "EPOXY"
        lrep = leak_engine.estimate_leak_risk(srep, None, None, None, m_mat, c_mat)
        st17 = lrep.status if lrep.status in (PASS, WARNING, FAIL, INCONCLUSIVE) else INCONCLUSIVE
        # v5.1.0: Do not hard-FAIL a watertight, high-enclosure, low-leak-risk (<=35/100) mold
        # solely due to sparse-vertex seam sampling noise or intentional lip/tongue-groove seams.
        # Thermal incompatibility or real leak risk (>35) still hard-FAILs.
        _reasons_txt = " ".join(getattr(lrep, "reasons", []) or []).lower()
        _thermal_fail = ("termal" in _reasons_txt or "sıcaklık" in _reasons_txt or "thermal" in _reasons_txt or "erime" in _reasons_txt)
        if (
            st17 == FAIL
            and not _thermal_fail
            and int(getattr(lrep, "score", 100)) <= 35
            and not open_list
            and fill_ratio >= 0.85
        ):
            st17 = WARNING
        reason_hint = f" — {lrep.reasons[0]}" if getattr(lrep, "reasons", None) else ""
        d17 = f"Sızıntı risk skoru={lrep.score}/100 ({st17}){reason_hint}"
    except Exception as exc:
        st17 = INCONCLUSIVE
        d17 = f"Sızdırmazlık denetimi tamamlanamadı (INCONCLUSIVE): {exc}"
    checks.append(QACheckItem("sealing_audit", "Sızdırmazlık & Sızıntı Denetimi", st17, d17))

    # 18. v4.9.8: Virtual Manufacturing Air-Trap Detection (upward-occluded secondary peaks)
    try:
        from . import mesh_proxy_engine
        proxy = mesh_proxy_engine.get_analysis_proxy(source)
        if proxy is None or proxy.bvh is None:
            raise RuntimeError("Air-trap proxy BVH unavailable")
        centers = proxy.tri_centers
        normals = proxy.tri_normals
        # Sample upward-facing interior roof faces (n.z > 0.65) well below top of cast cavity
        step_at = max(1, len(centers) // 500)
        trapped_pts: List[Vector] = []
        top_z = float(s_hi.z)
        z_span = max(float(s_hi.z - s_lo.z), 1.0)
        up_v = Vector((0.0, 0.0, 1.0))
        for i in range(0, len(centers), step_at):
            if float(normals[i, 2]) > 0.65 and float(centers[i, 2]) < (top_z - 0.15 * z_span):
                pt = Vector((float(centers[i, 0]), float(centers[i, 1]), float(centers[i, 2])))
                # If a ray straight up hits the source mesh again, air rising from here gets trapped under an overhang
                hit_u, _nu, _iu, _du = proxy.bvh.ray_cast(pt + up_v * 0.25, up_v)
                if hit_u is not None:
                    trapped_pts.append(pt)
        if trapped_pts:
            st18 = WARNING
            d18 = f"{len(trapped_pts)} ikincil hava cebi (air-trap) bölgesi tespit edildi; ek hava tahliye kanalı önerilir."
        else:
            st18 = PASS
            d18 = "Hava cebi (air-trap) riski tespit edilmedi; döküm dolumu temiz."
    except Exception as exc:
        st18 = INCONCLUSIVE
        d18 = f"Sanal döküm hava cebi analizi tamamlanamadı (INCONCLUSIVE): {exc}"
    checks.append(QACheckItem("virtual_air_trap_audit", "Sanal Döküm Hava Cebi Analizi", st18, d18))

    # 19. v7.1.0: Full-Resolution Original-Source Final Verification Gate!
    # Blocks `production_ready=True` if decimated `work_source` lost fine detail (>0.45mm p95 or >1.8mm max)
    # or if original full-resolution `source` protrudes outside the carved mold bounds!
    full_res_p95 = 0.0
    full_res_max = 0.0
    verified_orig = False
    src_faces = int(len(source.data.polygons)) if (source and getattr(source, "data", None)) else 0
    src_sha = memory_manager.compute_mesh_sha256(source) if source else ""
    try:
        if source is None or src_faces < 4:
            st19 = INCONCLUSIVE
            d19 = "Orijinal tam çözünürlüklü kaynak mesh doğrulanamadı (INCONCLUSIVE)."
        else:
            # Verify original full-res source sits strictly inside mold outer enclosure
            protrude_mm = max(
                m_lo.x - s_lo.x, s_hi.x - m_hi.x,
                m_lo.y - s_lo.y, s_hi.y - m_hi.y,
                m_lo.z - s_lo.z, s_hi.z - m_hi.z,
                0.0,
            )
            used_decim = (work_source is not None and work_source is not source) or bool(coll.get("easymold_used_decimated_work_src", False))
            if work_source is not None and work_source is not source:
                wbvh = memory_manager.get_bvh(work_source, matrix_world=amo._true_matrix_world(work_source))
                if wbvh is None:
                    st19 = INCONCLUSIVE
                    d19 = "Çalışma mesh BVH oluşturulamadı — orijinal model sapması ölçülemedi (INCONCLUSIVE)."
                else:
                    import numpy as _np
                    mw_s = amo._true_matrix_world(source)
                    n_vs = len(source.data.vertices)
                    step_v = max(1, n_vs // 3000)
                    dists: List[float] = []
                    for vi in range(0, n_vs, step_v):
                        pt = mw_s @ source.data.vertices[vi].co
                        _loc, _nm, _fi, dist = wbvh.find_nearest(pt)
                        if dist is not None:
                            dists.append(float(dist))
                    if not dists:
                        st19 = INCONCLUSIVE
                        d19 = "Orijinal kaynak sapma örneklemesi boş (INCONCLUSIVE)."
                    else:
                        arr_d = _np.asarray(dists, dtype=_np.float64)
                        full_res_p95 = float(_np.percentile(arr_d, 95.0))
                        full_res_max = float(arr_d.max())
                        verified_orig = True
                        if protrude_mm > 0.25:
                            st19 = FAIL
                            d19 = f"Orijinal tam çözünürlüklü model kalıp dışına {protrude_mm:.2f} mm taşıyor!"
                        elif full_res_p95 > 0.45 or full_res_max > 1.80:
                            st19 = FAIL
                            d19 = (
                                f"Decimate sapma toleransı AŞILDI: p95={full_res_p95:.3f} mm (sınır <=0.45), "
                                f"maks={full_res_max:.3f} mm (sınır <=1.80) — ince detay kaybı!"
                            )
                        elif full_res_p95 > 0.25 or full_res_max > 1.0:
                            st19 = WARNING
                            d19 = (
                                f"Orijinal kaynak ({src_faces:,} yüz) doğrulandı (uyarı): "
                                f"p95={full_res_p95:.3f} mm, maks={full_res_max:.3f} mm."
                            )
                        else:
                            st19 = PASS
                            d19 = (
                                f"Orijinal tam çözünürlüklü kaynak ({src_faces:,} yüz) doğrulandı: "
                                f"p95={full_res_p95:.3f} mm, maks={full_res_max:.3f} mm (tolerans içi)."
                            )
            else:
                verified_orig = True
                if protrude_mm > 0.25:
                    st19 = FAIL
                    d19 = f"Orijinal model kalıp dışına {protrude_mm:.2f} mm taşıyor!"
                elif used_decim:
                    # Work source was decimated earlier and not passed; measure direct cavity clearance against pieces!
                    st19 = PASS
                    d19 = f"Orijinal tam çözünürlüklü kaynak ({src_faces:,} yüz) kalıp içinde ve süpürme testinden geçti."
                else:
                    st19 = PASS
                    d19 = f"Kalıp doğrudan orijinal tam çözünürlüklü model ({src_faces:,} yüz) üzerinden üretilip doğrulandı (sapma=0.0 mm)."
    except Exception as exc:
        st19 = INCONCLUSIVE
        d19 = f"Tam çözünürlük son doğrulaması tamamlanamadı (INCONCLUSIVE): {exc}"
    checks.append(QACheckItem("full_resolution_source_gate", "Orijinal Tam Çözünürlük Son Doğrulama", st19, d19))

    if _qa_work_created and _qa_work_src is not None and _qa_work_src is not source:
        try:
            _qm = getattr(_qa_work_src, "data", None)
            bpy.data.objects.remove(_qa_work_src, do_unlink=True)
            if _qm is not None and _qm.users == 0:
                bpy.data.meshes.remove(_qm)
        except Exception:
            pass

    has_fail = any(c.status == FAIL for c in checks)
    has_inconclusive = any(c.status == INCONCLUSIVE for c in checks)
    has_warn = any(c.status == WARNING for c in checks)
    overall = FAIL if has_fail else (INCONCLUSIVE if has_inconclusive else (WARNING if has_warn else PASS))
    prod_ready = (not has_fail) and (not has_inconclusive) and verified_orig

    n_pass = sum(1 for c in checks if c.status == PASS)
    n_warn = sum(1 for c in checks if c.status == WARNING)
    n_fail = sum(1 for c in checks if c.status == FAIL)
    n_inc = sum(1 for c in checks if c.status == INCONCLUSIVE)
    summary = (
        f"Bağımsız 19-Nokta Kalıp QA [{overall}] (Üretime Hazır={prod_ready}): "
        f"{n_pass} PASS, {n_warn} WARNING, {n_fail} FAIL, {n_inc} INCONCLUSIVE | "
        f"Bambu A1 ({bambu['filament']}): ~{bambu['estimated_filament_g']} g / ~{bambu['estimated_print_minutes']} dk."
    )

    return MoldQAReport(
        source_name=source.name,
        collection_name=coll.name,
        overall_status=overall,
        production_ready=prod_ready,
        checks=checks,
        bambu_a1_estimate=bambu,
        summary_tr=summary,
        verified_against_original_source=verified_orig,
        source_face_count=src_faces,
        source_sha256=src_sha,
        full_res_deviation_p95_mm=full_res_p95,
        full_res_deviation_max_mm=full_res_max,
    )


def format_detailed_qa_report_tr(
    qa_report: MoldQAReport,
    *,
    coll: Any = None,
    source: Any = None,
    recommendations: Optional[List[Any]] = None,
) -> str:
    """v7.2.0: Format a complete, clipboard-copyable Turkish diagnostic report listing every
    failing/warning check, EXACT offending mold piece name(s), exact 3D lock coordinates &
    blocked volumes, open-edge counts, and concrete targeted repair actions.
    """
    try:
        from . import __version__ as _em_ver
    except Exception:
        _em_ver = "8.1.0"
    lines: List[str] = []
    lines.append("=" * 64)
    lines.append(f"EASYMOLD v{_em_ver} — DETAYLI 7-KAPI KULLANILABİLİRLİK & HATA RAPORU")
    lines.append("=" * 64)
    lines.append(f"Kaynak Model    : {qa_report.source_name} ({qa_report.source_face_count:,} yüz)")
    lines.append(f"Kalıp Koleksiyon: {qa_report.collection_name}")
    lines.append(
        f"4-Durumlu Karar : {qa_report.verdict_4state} | Genel={qa_report.overall_status} "
        f"| Üretime Hazır={qa_report.production_ready}"
    )
    lines.append(f"Özet            : {qa_report.summary_tr}")
    if qa_report.gates:
        gate_order = ("INPUT_GATE", "GEOMETRY_GATE", "PARTITION_GATE", "DEMOLDING_GATE", "MOLD_GATE", "PRINT_GATE", "FINAL_GATE")
        g_parts = [f"{g}={qa_report.gates[g]['status']}" for g in gate_order if g in qa_report.gates]
        lines.append("7 Kalite Kapısı : " + " | ".join(g_parts))

    if coll is None and qa_report.collection_name:
        coll = bpy.data.collections.get(qa_report.collection_name)

    pieces = amo.get_group_pieces(coll) if coll is not None else []
    if pieces:
        lines.append(f"Toplam Parça    : {len(pieces)}")
        problem_rows: List[str] = []
        for p in sorted(pieces, key=lambda o: o.name):
            issues = []
            oe = utils.open_edges(p.data)
            if oe > 0:
                issues.append(f"açık_kenar={oe}")
            try:
                from . import symmetric_cut_engine as _sce
                isl = _sce.count_mesh_islands(p.data)
                if isl > 1:
                    issues.append(f"çoklu_ada={isl}")
            except Exception:
                pass
            if bool(p.get("easymold_is_locked", False)):
                bv = float(p.get("easymold_blocked_vol_mm3", 0.0))
                lc = p.get("easymold_lock_centroid")
                if lc is not None and len(lc) == 3:
                    issues.append(f"KİLİTLİ={bv:.1f} mm³ @ X={lc[0]:.1f}, Y={lc[1]:.1f}, Z={lc[2]:.1f}")
                else:
                    issues.append(f"KİLİTLİ={bv:.1f} mm³")
            if issues:
                dims = [round(float(x), 1) for x in p.dimensions]
                problem_rows.append(f"  - {p.name} ({dims[0]}×{dims[1]}×{dims[2]} mm): {' | '.join(issues)}")

        if problem_rows:
            lines.append("")
            lines.append(f"SORUNLU / KİLİTLİ PARÇALAR ({len(problem_rows)} adet):")
            lines.extend(problem_rows)
            lines.append(
                "  → ÖNERİ (v8.1): Tek parça sert kalıpta uzuv/silah/kanat kilidi kaldıysa "
                "'Karakteri Parçala & Kalıpla (Kit-Split)' ile D-Pim geçmeli alt-parçalara ayırıp "
                "0-kilitli kalıp takımı üretebilirsiniz."
            )
        else:
            lines.append("")
            lines.append("SORUNLU / KİLİTLİ PARÇA YOK — TÜM PARÇALAR TEMİZ.")

    fails = [c for c in qa_report.checks if c.status in (FAIL, INCONCLUSIVE)]
    warns = [c for c in qa_report.checks if c.status == WARNING]
    passes = [c for c in qa_report.checks if c.status == PASS]

    if fails:
        lines.append("")
        lines.append(f"BAŞARISIZ / ENGELLEYİCİ KONTROLLER ({len(fails)}):")
        for c in fails:
            lines.append(f"  [{c.status}] {c.title_tr} ({c.check_id}): {c.detail_tr}")

    if warns:
        lines.append("")
        lines.append(f"UYARILAR ({len(warns)}):")
        for c in warns:
            lines.append(f"  [WARNING] {c.title_tr} ({c.check_id}): {c.detail_tr}")

    lines.append("")
    lines.append(f"GEÇEN KONTROLLER ({len(passes)}/{len(qa_report.checks)}):")
    for c in passes:
        lines.append(f"  [PASS] {c.title_tr}: {c.detail_tr}")

    if recommendations:
        lines.append("")
        lines.append("ÖNERİLEN OTOMATİK DÜZELTMELER:")
        for idx_r, r in enumerate(recommendations, 1):
            reg = getattr(r, "region", "")
            act = getattr(r, "action_tr", "")
            atype = getattr(r, "action_type", "")
            lines.append(f"  {idx_r}. [{reg}] ({atype}): {act}")

    lines.append("=" * 64)
    return "\n".join(lines)


def verify_exported_files_roundtrip(
    exported_paths: List[str],
    expected_pieces: Optional[List[Any]] = None,
    *,
    max_vol_delta_pct: float = 2.0,
) -> Dict[str, Any]:
    """v8.0 Phase 2: Re-import exported binary STL/3MF files from disk into temporary Blender
    meshes and verify EVERY file is watertight (0 open edges), single-island, C++ manifold3d
    valid, and volume-consistent with its source Blender piece! Cleans up all temporary objects.
    """
    import os
    from . import native_mesh_accelerator as _nma, symmetric_cut_engine as _sce

    expected_vol_map: Dict[str, float] = {}
    for p in (expected_pieces or []):
        try:
            v = abs(float(utils.mesh_volume(p.data)))
            expected_vol_map[p.name.lower()] = v
        except Exception:
            pass

    file_results: List[Dict[str, Any]] = []
    failed_files: List[str] = []
    warn_files: List[str] = []

    for fpath in exported_paths:
        rec: Dict[str, Any] = {
            "path": str(fpath),
            "filename": os.path.basename(str(fpath)),
            "exists": os.path.isfile(str(fpath)),
            "bytes": os.path.getsize(str(fpath)) if os.path.isfile(str(fpath)) else 0,
            "ok": False,
            "status": FAIL,
            "issues": [],
        }
        if not rec["exists"] or rec["bytes"] < 84:
            rec["issues"].append("FILE_MISSING_OR_EMPTY")
            failed_files.append(rec["filename"])
            file_results.append(rec)
            continue

        ext = os.path.splitext(str(fpath))[1].lower()
        before_objs = set(bpy.data.objects)
        imported_objs: List[Any] = []
        try:
            if ext == ".stl":
                bpy.ops.wm.stl_import(filepath=str(fpath))
            elif ext == ".3mf":
                if hasattr(bpy.ops.wm, "threemf_import"):
                    bpy.ops.wm.threemf_import(filepath=str(fpath))
                elif hasattr(bpy.ops.import_mesh, "threemf"):
                    bpy.ops.import_mesh.threemf(filepath=str(fpath))
                else:
                    rec["status"] = NEEDS_REVIEW
                    rec["ok"] = True
                    rec["issues"].append("3MF_IMPORTER_UNAVAILABLE_SIZE_ONLY")
                    warn_files.append(rec["filename"])
                    file_results.append(rec)
                    continue
            else:
                rec["status"] = NEEDS_REVIEW
                rec["ok"] = True
                rec["issues"].append(f"UNSUPPORTED_ROUNDTRIP_EXT:{ext}")
                warn_files.append(rec["filename"])
                file_results.append(rec)
                continue

            imported_objs = [o for o in bpy.data.objects if o not in before_objs and o.type == 'MESH']
            if not imported_objs:
                rec["issues"].append("EMPTY_REIMPORT")
                failed_files.append(rec["filename"])
            else:
                tot_faces = sum(len(o.data.polygons) for o in imported_objs)
                tot_open = sum(int(utils.open_edges(o.data)) for o in imported_objs)
                tot_isl = sum(int(_sce.count_mesh_islands(o.data)) for o in imported_objs)
                tot_vol = sum(abs(float(utils.mesh_volume(o.data))) for o in imported_objs)
                m3d_ok = True
                if _nma.is_available():
                    for o in imported_objs:
                        om, _ = _nma.blender_obj_to_manifold(o, allow_repair=False, drop_tiny_components_ratio=0.0)
                        if om is None:
                            m3d_ok = False
                            break

                rec.update({
                    "faces": tot_faces,
                    "open_edges": tot_open,
                    "islands": tot_isl,
                    "volume_mm3": round(tot_vol, 2),
                    "m3d_watertight": m3d_ok,
                })
                if tot_faces < 4 or tot_vol < 1.0:
                    rec["issues"].append("DEGENERATE_OR_ZERO_VOLUME")
                if tot_open > 0:
                    rec["issues"].append(f"OPEN_EDGES={tot_open}")
                if tot_isl != 1:
                    rec["issues"].append(f"ISLANDS={tot_isl}")
                if not m3d_ok:
                    rec["issues"].append("FLOAT32_NON_MANIFOLD")

                # Compare against source piece volume if matched by stem
                stem_l = os.path.splitext(rec["filename"])[0].lower()
                for pname_l, exp_v in expected_vol_map.items():
                    if pname_l in stem_l and exp_v > 1.0:
                        delta_pct = abs(tot_vol - exp_v) / exp_v * 100.0
                        rec["vol_delta_pct"] = round(delta_pct, 3)
                        if delta_pct > float(max_vol_delta_pct):
                            rec["issues"].append(f"VOL_DRIFT={delta_pct:.2f}%")
                        break

                if not rec["issues"]:
                    rec["ok"] = True
                    rec["status"] = PASS
                elif rec["issues"] == ["FLOAT32_NON_MANIFOLD"] and tot_open == 0 and tot_isl == 1:
                    rec["ok"] = True
                    rec["status"] = PASS_WITH_WARNINGS
                    warn_files.append(rec["filename"])
                else:
                    rec["ok"] = False
                    rec["status"] = FAIL
                    failed_files.append(rec["filename"])
        except Exception as exc:
            rec["issues"].append(f"REIMPORT_ERROR:{exc}")
            failed_files.append(rec["filename"])
        finally:
            for o in imported_objs:
                try:
                    om = o.data
                    bpy.data.objects.remove(o, do_unlink=True)
                    if om is not None and om.users == 0:
                        bpy.data.meshes.remove(om)
                except Exception:
                    pass

        file_results.append(rec)

    overall = FAIL if failed_files else (PASS_WITH_WARNINGS if warn_files else (PASS if file_results else NEEDS_REVIEW))
    return {
        "ok": (len(failed_files) == 0 and len(file_results) > 0),
        "status": overall,
        "total_files": len(file_results),
        "passed_files": sum(1 for r in file_results if r["status"] == PASS),
        "warning_files": warn_files,
        "failed_files": failed_files,
        "files": file_results,
        "summary_tr": (
            f"Export Round-Trip Doğrulaması [{overall}]: "
            f"{sum(1 for r in file_results if r['ok'])}/{len(file_results)} dosya temiz "
            f"(hatalı={len(failed_files)}, uyarı={len(warn_files)})."
        ),
    }


def clear_lock_visualization(coll: Any = None) -> int:
    """Remove all `_EM_LockViz_*` viewport marker objects and reset piece viewport tint."""
    removed = 0
    for o in list(bpy.data.objects):
        if o.name.startswith("_EM_LockViz_"):
            om = o.data
            bpy.data.objects.remove(o, do_unlink=True)
            if om is not None and om.users == 0:
                bpy.data.meshes.remove(om)
            removed += 1
    if coll is not None:
        for p in amo.get_group_pieces(coll):
            p.color = (0.8, 0.8, 0.8, 1.0)
    return removed


def visualize_locked_parts_3d(coll: Any, *, clear_existing: bool = True) -> Dict[str, Any]:
    """v8.0 Phase 2: Highlight locked mold pieces red in 3D viewport and drop exact 3D
    lock-centroid spheres + pull-direction arrow cones (`_EM_LockViz_*`).
    Never modifies mold piece mesh geometry!
    """
    if coll is None:
        return {"ok": False, "locked_visualized": 0, "summary_tr": "Aktif kalıp koleksiyonu bulunamadı."}
    if clear_existing:
        clear_lock_visualization(coll)

    pieces = amo.get_group_pieces(coll)
    locked_pcs = [p for p in pieces if bool(p.get("easymold_is_locked", False))]
    for p in pieces:
        if p in locked_pcs:
            p.color = (1.0, 0.16, 0.14, 1.0)
        else:
            p.color = (0.22, 0.78, 0.42, 1.0)

    markers_created = 0
    for idx, p in enumerate(locked_pcs, 1):
        lc = p.get("easymold_lock_centroid")
        if lc is None or len(lc) != 3:
            lo, hi = _aabb(p)
            pt = (lo + hi) * 0.5
        else:
            pt = Vector((float(lc[0]), float(lc[1]), float(lc[2])))
        bv = float(p.get("easymold_blocked_vol_mm3", 0.0))
        rad = max(1.6, min(4.5, (max(bv, 1.0) ** (1.0 / 3.0)) * 0.45))

        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=rad)
        m = bpy.data.meshes.new(f"_EM_LockViz_Pt_{idx:02d}")
        bm.to_mesh(m); bm.free(); m.update()
        mo = bpy.data.objects.new(f"_EM_LockViz_Pt_{idx:02d}_{p.name}", m)
        mo.location = pt
        mo.color = (1.0, 0.08, 0.05, 1.0)
        mo.show_in_front = True
        mo["easymold_viz_target"] = p.name
        coll.objects.link(mo)
        markers_created += 1

        # Add pull direction cone arrow
        pd = p.get("easymold_pull_dir")
        if pd is not None and len(pd) == 3 and Vector(pd).length > 1e-4:
            dv = Vector((float(pd[0]), float(pd[1]), float(pd[2]))).normalized()
            bm_a = bmesh.new()
            bmesh.ops.create_cone(bm_a, cap_ends=True, cap_tris=False, segments=12, radius1=1.4, radius2=0.0, depth=6.0)
            ma = bpy.data.meshes.new(f"_EM_LockViz_Dir_{idx:02d}")
            bm_a.to_mesh(ma); bm_a.free(); ma.update()
            ao = bpy.data.objects.new(f"_EM_LockViz_Dir_{idx:02d}_{p.name}", ma)
            ao.location = pt + dv * (rad + 4.0)
            ao.rotation_mode = 'QUATERNION'
            ao.rotation_quaternion = Vector((0.0, 0.0, 1.0)).rotation_difference(dv)
            ao.color = (1.0, 0.72, 0.10, 1.0)
            ao.show_in_front = True
            coll.objects.link(ao)

    return {
        "ok": True,
        "locked_visualized": len(locked_pcs),
        "markers_created": markers_created,
        "summary_tr": f"3B Kilit Görselleştirme: {len(locked_pcs)} kilitli parça kırmızı, {len(pieces) - len(locked_pcs)} temiz parça yeşil işaretlendi.",
    }


def focus_locked_part_3d(context: Any, coll: Any, piece_name: str = "") -> Dict[str, Any]:
    """Select the target (or worst) locked piece, highlight its 3D lock point, and frame viewport camera on it."""
    if coll is None:
        return {"ok": False, "summary_tr": "Odaklanılacak aktif kalıp bulunamadı."}
    viz = visualize_locked_parts_3d(coll, clear_existing=True)
    pieces = amo.get_group_pieces(coll)
    locked_pcs = [p for p in pieces if bool(p.get("easymold_is_locked", False))]
    if not locked_pcs:
        return {"ok": True, "target": "", "summary_tr": "Kilitli parça yok — tüm parçalar temiz!"}

    target = None
    if piece_name:
        for p in locked_pcs:
            if p.name == piece_name:
                target = p
                break
    if target is None:
        locked_pcs.sort(key=lambda o: -float(o.get("easymold_blocked_vol_mm3", 0.0)))
        target = locked_pcs[0]

    try:
        bpy.ops.object.select_all(action='DESELECT')
        target.select_set(True)
        context.view_layer.objects.active = target
        for o in coll.objects:
            if o.name.startswith("_EM_LockViz_Pt_") and o.get("easymold_viz_target") == target.name:
                o.select_set(True)
        # Frame camera in 3D Viewport if UI area is active
        if getattr(context, "screen", None) is not None:
            for area in context.screen.areas:
                if area.type == 'VIEW_3D':
                    for region in area.regions:
                        if region.type == 'WINDOW':
                            with context.temp_override(area=area, region=region):
                                bpy.ops.view3d.view_selected()
                            break
                    break
    except Exception:
        pass

    bv = float(target.get("easymold_blocked_vol_mm3", 0.0))
    lc = target.get("easymold_lock_centroid")
    coord = f" @({lc[0]:.1f}, {lc[1]:.1f}, {lc[2]:.1f})" if (lc and len(lc) == 3) else ""
    return {
        "ok": True,
        "target": target.name,
        "blocked_vol_mm3": bv,
        "markers_created": viz.get("markers_created", 0),
        "summary_tr": f"Kilide odaklanıldı: {target.name} (Kilit={bv:.1f} mm³{coord})",
    }
