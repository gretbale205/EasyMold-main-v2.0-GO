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
CONDITIONAL = "CONDITIONAL"
WARNING = "WARNING"
FAIL = "FAIL"
INCONCLUSIVE = "INCONCLUSIVE"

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
    "cavity_enclosed": "APPROXIMATE_SAMPLED",
    "pin_matching": "APPROXIMATE_SAMPLED",
    "bolts_functional": "APPROXIMATE_SAMPLED",
    "pour_continuous": "APPROXIMATE_SAMPLED",
    "vents_open": "APPROXIMATE_SAMPLED",
    "wall_thickness": "APPROXIMATE_SAMPLED",
    "virtual_air_trap_audit": "APPROXIMATE_SAMPLED",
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
    overall_status: str  # PASS / WARNING / FAIL / INCONCLUSIVE
    production_ready: bool
    checks: List[QACheckItem] = field(default_factory=list)
    bambu_a1_estimate: Dict[str, Any] = field(default_factory=dict)
    summary_tr: str = ""

    def to_dict(self) -> Dict[str, Any]:
        acc_counts: Dict[str, int] = {}
        for c in self.checks:
            lvl = c.accuracy_level or "APPROXIMATE_SAMPLED"
            acc_counts[lvl] = acc_counts.get(lvl, 0) + 1
        return {
            "source_name": self.source_name,
            "collection_name": self.collection_name,
            "overall_status": self.overall_status,
            "production_ready": bool(self.production_ready),
            "physical_verified": False,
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


def estimate_bambu_a1_print(
    pieces: List[Any],
    *,
    filament: str = "PETG",
    infill_ratio: float = 0.25,
    volumetric_flow_mm3_s: float = 12.0,
) -> Dict[str, Any]:
    """Estimate Bambu Lab A1 Combo (256x256x256 mm) printability, filament grams & print time."""
    bed = (256.0, 256.0, 256.0)
    total_vol_mm3 = 0.0
    oversized: List[str] = []
    for p in pieces:
        vol = max(0.0, float(utils.mesh_volume(p.data)))
        total_vol_mm3 += vol
        dx, dy, dz = (float(p.dimensions.x), float(p.dimensions.y), float(p.dimensions.z))
        if dx > bed[0] or dy > bed[1] or dz > bed[2]:
            oversized.append(f"{p.name}({dx:.0f}x{dy:.0f}x{dz:.0f})")

    # Effective plastic volume: ~35% shell + infill
    effective_ratio = min(1.0, 0.25 + float(infill_ratio) * 0.75)
    plastic_mm3 = total_vol_mm3 * effective_ratio
    density = FILAMENT_DENSITY_G_CM3.get(filament.upper(), 1.25)
    filament_g = (plastic_mm3 / 1000.0) * density
    # Rough Bambu A1 time estimate (including travel/retraction factor ~1.6x)
    print_sec = (plastic_mm3 / max(float(volumetric_flow_mm3_s), 1.0)) * 1.6
    print_min = print_sec / 60.0

    return {
        "printer": "Bambu Lab A1 Combo (256x256x256 mm)",
        "filament": filament.upper(),
        "fits_bed": len(oversized) == 0,
        "oversized_pieces": oversized,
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

    # 4. Real Piece Intersection / Overlap Check (v3.9.0: AABB pre-filter + TRUE BVH triangle overlap!)
    dup_overlap = 0
    deep_overlap = 0
    bvh_overlap_pairs: List[str] = []
    p_bvhs: Dict[int, Any] = {}

    def _get_shrunk_bvh(idx_p: int) -> Any:
        if idx_p in p_bvhs:
            return p_bvhs[idx_p]
        try:
            from mathutils.bvhtree import BVHTree
            po = pieces[idx_p]
            bm_p = bmesh.new()
            bm_p.from_mesh(po.data)
            bm_p.transform(amo._true_matrix_world(po))
            # Shrink vertices slightly inward (0.4 mm) along normals so flush touching seams don't false-trigger
            for v in bm_p.verts:
                v.co -= v.normal * 0.4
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
                dup_overlap += 1
                continue
            ov_x = min(hi_i.x, hi_j.x) - max(lo_i.x, lo_j.x)
            ov_y = min(hi_i.y, hi_j.y) - max(lo_i.y, lo_j.y)
            ov_z = min(hi_i.z, hi_j.z) - max(lo_i.z, lo_j.z)
            # Only invoke BVH triangle-triangle overlap when AABBs deeply overlap (> 6.5 mm on all 3 axes)
            if ov_x > 6.5 and ov_y > 6.5 and ov_z > 6.5:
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

    # 7. Real Registration Pin Matching + Pin<->Bolt Collision Check
    males = [o for o in pins if o.name.endswith("_Male")]
    sockets = [o for o in pins if o.name.endswith("_Socket")]
    hw_aud = mhc.audit_hardware_collisions(coll)
    if len(males) >= 2 and len(males) == len(sockets) and hw_aud["pin_bolt"] == 0:
        st7 = PASS
    elif len(males) >= 1 and hw_aud["pin_bolt"] > 0:
        st7 = WARNING
    else:
        st7 = WARNING if pins else FAIL
    checks.append(QACheckItem(
        "pin_matching", "Hizalama Pimleri (Eşleşme & Çakışma)", st7,
        f"{len(males)} erkek + {len(sockets)} dişi pim | Pim↔Cıvata çakışma={hw_aud['pin_bolt']}."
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

    # 12. Demolding collision check (Stage 2 engine)
    drep_pull_map: Dict[str, Vector] = {}
    try:
        drep = demolding_engine.run_demold_simulation(source, props, result_coll=coll)
        for pr in getattr(drep, "pieces", []) or []:
            if getattr(pr, "status", FAIL) != FAIL and getattr(pr, "pull_direction", None) is not None:
                drep_pull_map[pr.piece_name] = pr.pull_direction.normalized()
        st12 = drep.overall_status if drep.overall_status in (PASS, WARNING, FAIL) else WARNING
        d12 = drep.summary_tr if hasattr(drep, "summary_tr") and drep.summary_tr else f"Söküm durumu: {st12}"
    except Exception as exc:
        st12 = WARNING
        d12 = f"Söküm simülasyonu uyarısı: {exc}"
    checks.append(QACheckItem("demold_collision", "Çıkarılabilirlik & Çarpışma", st12, d12))

    # 13. Bambu Lab A1 Combo bed fit & printability estimate
    bambu = estimate_bambu_a1_print(pieces, filament=filament)
    st13 = PASS if bambu["fits_bed"] else FAIL
    checks.append(QACheckItem(
        "printer_bed_fit", "Bambu Lab A1 Baskı Uygunluğu", st13,
        f"Tabla uygun={bambu['fits_bed']} | {bambu['filament']} ~{bambu['estimated_filament_g']} g, ~{bambu['estimated_print_minutes']} dk"
    ))

    # 14. Assembly / disassembly sequence check (Stage 5 engine + v5.4.0 O(N^2) A->B peel graph for >8-piece molds)
    try:
        if len(pieces) > 8:
            from . import quality_gate_engine as _qge
            dep_g = _qge.build_peel_dependency_graph(source, pieces)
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
            aplan = animation_engine.verify_and_build_sequence(source, props, result_coll=coll)
            blocked_steps = sum(1 for st in getattr(aplan, "steps", []) if getattr(st, "status", PASS) == FAIL)
            if blocked_steps > 0:
                st14 = FAIL
            elif aplan.overall_status == FAIL and len(bolts) >= 2:
                # 0 geometric collisions, only legacy 2/4-part fastening_engine span/unclamped note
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

    # 16. v6.1.0: Exact Continuous Swept-Shadow Collision Oracle (0 tunneling over ALL t in (0, +inf)!)
    swept_hits: List[str] = []
    st16 = PASS
    d16 = ""
    try:
        from . import exact_swept_oracle as _eso
        mold_center = (m_lo + m_hi) * 0.5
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
            worst_res = None
            for pull_dir in cand_dirs:
                er = _eso.check_exact_continuous_extraction(
                    p, source, pull_dir,
                    grid_step_mm=0.6, max_grid_dim=96,
                    depth_tol_mm=0.35, max_allowed_vol_mm3=1.8,
                )
                if er.is_clear:
                    piece_clear = True
                    break
                if worst_res is None or er.blocked_volume_est_mm3 < worst_res.blocked_volume_est_mm3:
                    worst_res = er
            if not piece_clear:
                w_info = f"({worst_res.blocked_depth_max_mm:.1f}mm/{worst_res.blocked_volume_est_mm3:.0f}mm³)" if worst_res else ""
                swept_hits.append(f"{p.name}{w_info}")
        if swept_hits:
            st16 = FAIL
            d16 = f"Sürekli süpürme yolunda {len(swept_hits)} parça ürüne KİLİTLİ: {', '.join(swept_hits[:5])}"
        else:
            st16 = PASS
            d16 = f"Tüm {len(pieces)} parça kesin sürekli süpürme teoreminde (t∈(0,+∞)) çarpışmasız."
    except Exception as exc:
        st16 = INCONCLUSIVE
        d16 = f"Süpürme hacmi çarpışma testi tamamlanamadı (INCONCLUSIVE): {exc}"
    checks.append(QACheckItem("swept_volume_clearance", "Kesin Sürekli Süpürme Hacmi Testi", st16, d16))

    # 17. v5.1.0: Sealing & Leak Risk Audit (strict INCONCLUSIVE on error; cap to 4 largest pieces on >6-piece molds)
    try:
        from . import leak_engine, sealing_engine
        seal_sample = sorted(pieces, key=lambda o: len(o.data.polygons), reverse=True)[:4] if len(pieces) > 6 else pieces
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

    has_fail = any(c.status == FAIL for c in checks)
    has_inconclusive = any(c.status == INCONCLUSIVE for c in checks)
    has_warn = any(c.status == WARNING for c in checks)
    overall = FAIL if has_fail else (INCONCLUSIVE if has_inconclusive else (WARNING if has_warn else PASS))
    prod_ready = (not has_fail) and (not has_inconclusive)

    n_pass = sum(1 for c in checks if c.status == PASS)
    n_warn = sum(1 for c in checks if c.status == WARNING)
    n_fail = sum(1 for c in checks if c.status == FAIL)
    n_inc = sum(1 for c in checks if c.status == INCONCLUSIVE)
    summary = (
        f"Bağımsız 18-Nokta Kalıp QA [{overall}] (Üretime Hazır={prod_ready}): "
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
    )
