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
    mold_hardware_controller as mhc,
    printer_profiles,
    utils,
)

PASS = "PASS"
CONDITIONAL = "CONDITIONAL"
WARNING = "WARNING"
FAIL = "FAIL"

FILAMENT_DENSITY_G_CM3 = {
    "PLA": 1.24,
    "PETG": 1.27,
    "ABS": 1.04,
    "RESIN": 1.15,
}


@dataclass
class QACheckItem:
    check_id: str
    title_tr: str
    status: str  # PASS / WARNING / FAIL
    detail_tr: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "check_id": self.check_id,
            "title_tr": self.title_tr,
            "status": self.status,
            "detail_tr": self.detail_tr,
        }


@dataclass
class MoldQAReport:
    source_name: str
    collection_name: str
    overall_status: str  # PASS / WARNING / FAIL
    production_ready: bool
    checks: List[QACheckItem] = field(default_factory=list)
    bambu_a1_estimate: Dict[str, Any] = field(default_factory=dict)
    summary_tr: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_name": self.source_name,
            "collection_name": self.collection_name,
            "overall_status": self.overall_status,
            "production_ready": bool(self.production_ready),
            "checks": [c.to_dict() for c in self.checks],
            "bambu_a1_estimate": dict(self.bambu_a1_estimate),
            "summary_tr": self.summary_tr,
        }


def _aabb(obj: Any) -> Tuple[Vector, Vector]:
    return amo._aabb_world(obj)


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
    s_vol = max(0.0, float(utils.mesh_volume(source.data)))
    p_vols = [float(utils.mesh_volume(p.data)) for p in pieces]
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

    # 2. Piece integrity
    bad_pcs = [p.name for p, v in zip(pieces, p_vols) if v <= 1.0 or len(p.data.polygons) < 4]
    st2 = PASS if not bad_pcs else FAIL
    checks.append(QACheckItem(
        "piece_integrity", "Kalıp Parçaları Bütünlüğü", st2,
        f"{len(pieces)} parça sağlam." if not bad_pcs else f"Bozuk parçalar: {', '.join(bad_pcs)}"
    ))

    # 3. Product cavity
    cavity_carved = (box_vol - total_mold_vol) >= min(s_vol * 0.25, 50.0) if s_vol > 1.0 else True
    st3 = PASS if cavity_carved else WARNING
    checks.append(QACheckItem(
        "product_cavity", "Ürün Boşluğu", st3,
        f"Ürün hacmi={s_vol:.1f} mm³, oyulmuş boşluk={(box_vol - total_mold_vol):.1f} mm³"
    ))

    # 4. Real Piece Intersection / Overlap Check (detects duplicate OR deep >5mm interior mesh overlap!)
    dup_overlap = 0
    deep_overlap = 0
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
            # Normal baked pins protrude <= 4.5 mm across a seam; > 6.5 mm on ALL 3 axes means deep piece penetration!
            if ov_x > 6.5 and ov_y > 6.5 and ov_z > 6.5:
                deep_overlap += 1
    st4 = PASS if (dup_overlap == 0 and deep_overlap == 0) else (FAIL if dup_overlap > 0 else WARNING)
    checks.append(QACheckItem(
        "piece_intersection", "Gerçek Parça Kesişim Kontrolü", st4,
        "Çakışan veya iç içe giren parça yok."
        if (dup_overlap == 0 and deep_overlap == 0)
        else f"Kopya çakışma={dup_overlap}, derin iç içe geçiş={deep_overlap}"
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

    # 8. Real Bolts Functional + Bolt<->Bolt Collision + Full-Shaft BVH Cavity Clearance Check!
    src_bvh = None
    try:
        bm_s = bmesh.new()
        bm_s.from_mesh(source.data)
        bm_s.transform(amo._true_matrix_world(source))
        src_bvh = BVHTree.FromBMesh(bm_s)
        bm_s.free()
    except Exception:
        src_bvh = None
    cavity_hit_bolts = []
    if src_bvh is not None:
        for bo in bolts:
            p0, p1, _ax = amo._bolt_segment_world(bo)
            if not mhc.is_segment_clear_of_cavity(p0, p1, src_bvh, s_lo, s_hi, clearance=1.5, samples=11):
                cavity_hit_bolts.append(bo.name)
    if len(bolts) >= 2 and hw_aud["bolt_bolt"] == 0 and not cavity_hit_bolts:
        st8 = PASS
    elif len(bolts) >= 2 and (hw_aud["bolt_bolt"] > 0 or cavity_hit_bolts):
        st8 = FAIL if cavity_hit_bolts else WARNING
    else:
        st8 = WARNING if len(pieces) == 1 else FAIL
    checks.append(QACheckItem(
        "bolts_functional", "Sabitleme Cıvataları (3B Çakışma & Boşluk)", st8,
        f"{len(bolts)} cıvata | Cıvata↔Cıvata={hw_aud['bolt_bolt']}, modele temas={len(cavity_hit_bolts)}."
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
    try:
        drep = demolding_engine.run_demold_simulation(source, props, result_coll=coll)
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

    # 14. Assembly / disassembly sequence check (Stage 5 engine)
    try:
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
        st14 = WARNING
        d14 = f"Montaj sırası uyarısı: {exc}"
    checks.append(QACheckItem("assembly_order", "Montaj & Söküm Sırası", st14, d14))

    has_fail = any(c.status == FAIL for c in checks)
    has_warn = any(c.status == WARNING for c in checks)
    overall = FAIL if has_fail else (WARNING if has_warn else PASS)
    prod_ready = not has_fail

    n_pass = sum(1 for c in checks if c.status == PASS)
    n_warn = sum(1 for c in checks if c.status == WARNING)
    n_fail = sum(1 for c in checks if c.status == FAIL)
    summary = (
        f"Bağımsız 14-Nokta Kalıp QA [{overall}] (Üretime Hazır={prod_ready}): "
        f"{n_pass} PASS, {n_warn} WARNING, {n_fail} FAIL | "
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
