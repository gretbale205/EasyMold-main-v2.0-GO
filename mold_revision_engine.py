# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Actionable Recommendations, Versioned Auto-Revision & Safe Auto-Repair Engine (FAZ 5, 6 & 11).

- Actionable Recommendations: concrete, region-specific fixes (no generic "add more cuts" fluff!),
  each paired with an executable action (`ADD_SYMMETRIC_DIAGONAL_CUT`, `INCREASE_PARTS`,
  `REPAIR_MANIFOLD`, `SWITCH_CAST_PROFILE`).
- Version Management (V1, V2, V3...): snapshots mold pieces into hidden version collections
  so every revision or repair is 100% restorable!
- Auto Revision (`auto_revise_mold`): analyzes current mold + QA -> applies targeted revision ->
  re-verifies with 14-point QA while keeping previous version restorable.
- Auto Repair (`auto_repair_mold`): backs up current mold -> fixes open edges, inverted normals,
  degenerate faces, missing hardware -> honestly reports PASS/WARNING/FAIL.
"""
from dataclasses import dataclass, field
import os
import tempfile
from typing import Any, Dict, List, Optional

import bmesh
import bpy
from mathutils import Vector

from . import (
    auto_mold_orchestrator as amo,
    backup_manager,
    draft_heatmap_engine,
    mold_boolean_engine,
    mold_qa_validator as mqa,
    printer_profiles,
    symmetric_cut_engine,
    utils,
)

PASS = "PASS"
WARNING = "WARNING"
FAIL = "FAIL"
VERSION_COLL_PREFIX = "EM_Version_"


@dataclass
class ActionableRecommendation:
    rec_id: str
    region: str
    problem_tr: str
    action_tr: str
    expected_result_tr: str
    risk_tr: str
    action_type: str  # ADD_SYMMETRIC_DIAGONAL_CUT | REPAIR_MANIFOLD | INCREASE_PARTS | REBUILD_CHANNELS

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rec_id": self.rec_id,
            "region": self.region,
            "problem_tr": self.problem_tr,
            "action_tr": self.action_tr,
            "expected_result_tr": self.expected_result_tr,
            "risk_tr": self.risk_tr,
            "action_type": self.action_type,
        }


def save_mold_version(coll: Any, label: str = "auto") -> int:
    """Snapshot all pieces of `coll` into a hidden version collection `EM_Version_<gid>_V<n>`."""
    if coll is None:
        return 0
    gid = str(coll.get(amo.GROUP_UUID_PROP, coll.name))[:8]
    ver = int(coll.get("easymold_version", 1))
    v_name = f"{VERSION_COLL_PREFIX}{gid}_V{ver}"
    old = bpy.data.collections.get(v_name)
    if old is not None:
        utils.delete_collection(old)
    v_coll = bpy.data.collections.new(v_name)
    bpy.context.scene.collection.children.link(v_coll)
    v_coll.hide_viewport = True
    v_coll.hide_render = True
    v_coll["easymold_version_parent_uuid"] = str(coll.get(amo.GROUP_UUID_PROP, ""))
    v_coll["easymold_version_number"] = ver
    v_coll["easymold_version_label"] = label

    for p in amo.get_group_pieces(coll):
        dup_m = p.data.copy()
        dup_o = bpy.data.objects.new(f"V{ver}_{p.name}", dup_m)
        dup_o.matrix_world = p.matrix_world.copy()
        dup_o["easymold_orig_name"] = p.name
        dup_o.hide_viewport = True
        v_coll.objects.link(dup_o)

    # v2.6.0 Memory Hygiene (t3.blend 584MB fix): Keep at most the latest 2 version snapshots per mold UUID!
    vers = list_mold_versions(coll)
    if len(vers) > 2:
        for old_v in vers[:-2]:
            old_c = bpy.data.collections.get(f"{VERSION_COLL_PREFIX}{gid}_V{old_v}")
            if old_c is not None:
                utils.delete_collection(old_c)
    return ver


def list_mold_versions(coll: Any) -> List[int]:
    if coll is None:
        return []
    gid = str(coll.get(amo.GROUP_UUID_PROP, coll.name))[:8]
    prefix = f"{VERSION_COLL_PREFIX}{gid}_V"
    vers = []
    for c in bpy.data.collections:
        if c.name.startswith(prefix):
            try:
                vers.append(int(c.name[len(prefix):]))
            except ValueError:
                pass
    return sorted(vers)


def restore_mold_version(coll: Any, version_num: int) -> Dict[str, Any]:
    """Restore a previously saved mold version V<n> back into `coll`."""
    if coll is None:
        return {"ok": False, "summary_tr": "Aktif kalıp grubu bulunamadı."}
    gid_full = str(coll.get(amo.GROUP_UUID_PROP, ""))
    gid = (gid_full or coll.name)[:8]
    v_coll = bpy.data.collections.get(f"{VERSION_COLL_PREFIX}{gid}_V{int(version_num)}")
    if v_coll is None:
        return {"ok": False, "summary_tr": f"V{version_num} sürümü bulunamadı."}

    # Remove current pieces from coll
    for p in list(amo.get_group_pieces(coll)):
        pm = p.data
        bpy.data.objects.remove(p, do_unlink=True)
        if pm.users == 0:
            bpy.data.meshes.remove(pm)

    restored = 0
    for vo in v_coll.objects:
        nm = vo.data.copy()
        orig_name = str(vo.get("easymold_orig_name", vo.name))
        no = bpy.data.objects.new(orig_name, nm)
        no.matrix_world = vo.matrix_world.copy()
        no[amo.GROUP_UUID_PROP] = gid_full
        no["easymold_is_piece"] = True
        no["easymold_explode_shift"] = (0.0, 0.0, 0.0)
        coll.objects.link(no)
        restored += 1

    coll["easymold_version"] = int(version_num)
    return {"ok": True, "restored": restored, "summary_tr": f"V{version_num} sürümü geri yüklendi ({restored} parça)."}


def generate_actionable_recommendations(
    source: Any,
    qa_report: Optional[mqa.MoldQAReport] = None,
    *,
    coll: Any = None,
) -> List[ActionableRecommendation]:
    """Generate concrete, region-specific, NON-REPEATING executable engineering recommendations (v4.1.0).
    Filters out actions already in `coll['easymold_tried_fixes']` and prioritizes real QA FAILs first!
    """
    import json as _json
    recs: List[ActionableRecommendation] = []
    if coll is None and qa_report is not None and getattr(qa_report, "collection_name", ""):
        coll = bpy.data.collections.get(qa_report.collection_name)
    tried_set = set()
    if coll is not None:
        try:
            tried_set = set(_json.loads(str(coll.get("easymold_tried_fixes", "[]"))))
        except Exception:
            tried_set = set()

    def _add(rec: ActionableRecommendation) -> None:
        if rec.action_type not in tried_set and not any(r.action_type == rec.action_type for r in recs):
            recs.append(rec)

    if qa_report is not None:
        fail_ids = {c.check_id for c in qa_report.checks if c.status in (mqa.FAIL, getattr(mqa, "INCONCLUSIVE", "INCONCLUSIVE"))}
        # v7.2.0: Identify EXACT offending piece names for piece-attributed recommendations!
        pieces_now = amo.get_group_pieces(coll) if coll is not None else []
        locked_pcs = [p.name for p in pieces_now if bool(p.get("easymold_is_locked", False))]
        open_pcs = [p.name for p in pieces_now if utils.open_edges(p.data) > 0]
        locked_lbl = ", ".join(locked_pcs[:4]) + (f" (+{len(locked_pcs)-4})" if len(locked_pcs) > 4 else "") if locked_pcs else "Kilitlenen Kalıp Bölgesi"
        open_lbl = ", ".join(open_pcs[:4]) + (f" (+{len(open_pcs)-4})" if len(open_pcs) > 4 else "") if open_pcs else "Kalıp Parçası Yüzeyleri"

        if "swept_volume_clearance" in fail_ids or "demold_collision" in fail_ids or "assembly_order" in fail_ids or locked_pcs:
            _add(ActionableRecommendation(
                rec_id="REC_AUTOFIX_LOCKED_PARTS",
                region=f"Kilitli Parçalar: {locked_lbl}",
                problem_tr=f"Sökümde kilitlenen/kolu saran parçalar tespit edildi: {locked_lbl}.",
                action_tr=f"Sorunlu parçaları ({locked_lbl}) yalnızca kilit düzlemlerinden C++ 3B analizle otomatik böl ve düzelt.",
                expected_result_tr="Yalnızca kilitli parçalar hedefli bölünerek hasarsız söküm yolu açılır.",
                risk_tr="Faydasız kesimler otomatik geri alınır; mevcut kalıp V-yedeğinde saklanır.",
                action_type="AUTOFIX_LOCKED_PARTS",
            ))
        if "manifold_check" in fail_ids or "piece_integrity" in fail_ids or open_pcs:
            _add(ActionableRecommendation(
                rec_id="REC_REPAIR_MESH",
                region=f"Açık/Bozuk Parçalar: {open_lbl}",
                problem_tr=f"Kalıp parçalarında açık kenar (non-manifold) veya çoklu ada tespit edildi: {open_lbl}.",
                action_tr=f"Sorunlu parçaları ({open_lbl}) su geçirmez (0 açık kenar, tek ada) hale onar.",
                expected_result_tr="3D baskı dilimleyicisinde hatasız su geçirmez (manifold) STL.",
                risk_tr="Önce otomatik V-yedeği alınır.",
                action_type="REPAIR_MANIFOLD",
            ))
        if "piece_intersection" in fail_ids or "cavity_enclosure_3d" in fail_ids:
            _add(ActionableRecommendation(
                rec_id="REC_FIX_OVERLAP_OPTIMIZE",
                region="Çakışan veya Eksik Kalıp Parçaları",
                problem_tr="Kalıp parçalarında BVH çakışması veya eksik blok bölgesi tespit edildi.",
                action_tr="Çakışan/bozuk parçaları temizleyip En Az Parçayla Akıllı Optimizasyon (2→4→Lokal Kesim) uygula.",
                expected_result_tr="Çakışmasız, eksiksiz, su geçirmez (manifold) kalıp parçaları.",
                risk_tr="Mevcut kalıp V-yedeği alınarak yeniden optimize edilir.",
                action_type="OPTIMIZE_MIN_DEMOLDABLE",
            ))
        if "demold_collision" in fail_ids or "assembly_order" in fail_ids:
            _add(ActionableRecommendation(
                rec_id="REC_SPLIT_MORE",
                region=f"Kilitlenen Kalıp Yarıları ({locked_lbl})",
                problem_tr="Mevcut parça sayısıyla söküm sırasında geometrik çarpışma oluşuyor.",
                action_tr="Simetrik çapraz kesim ekleyerek parçaları ayır.",
                expected_result_tr="Çarpışmasız söküm yolu sağlanır.",
                risk_tr="Montaj süresi hafif artar.",
                action_type="ADD_SYMMETRIC_DIAGONAL_CUT",
            ))
        if "pour_continuous" in fail_ids or "vents_open" in fail_ids or "pin_matching" in fail_ids or "bolts_functional" in fail_ids:
            _add(ActionableRecommendation(
                rec_id="REC_REBUILD_HW",
                region="Dolum / Hava Kanalı & Pim Bağlantıları",
                problem_tr="Dolum/hava kanalı veya pim/cıvata bağlantısında kopukluk/eksiklik var.",
                action_tr="Kalıbı güncel profille yeniden oluşturarak dışa açık kanal ve konik pim yerleştir.",
                expected_result_tr="Kesintisiz döküm akışı ve hava tahliyesi.",
                risk_tr="Düşük; mevcut sürüm yedeğinde saklanır.",
                action_type="REBUILD_CHANNELS",
            ))
        if "wall_thickness" in fail_ids:
            _add(ActionableRecommendation(
                rec_id="REC_INC_MARGIN",
                region="İnce Kalıp Duvarı",
                problem_tr="Minimum kalıp duvar kalınlığı yetersiz.",
                action_tr="Kalıp et kalınlığını (margin) +3 mm artırarak yeniden oluştur.",
                expected_result_tr="Kırılmayan sağlam kalıp duvarları.",
                risk_tr="Filament kullanımı hafif artar.",
                action_type="INCREASE_MARGIN",
            ))

    # Only fall back to static source-model undercut hint when no QA-driven recommendation was added AND not yet tried
    if not recs and (qa_report is None or not qa_report.production_ready):
        if source is not None and getattr(source, "type", None) == "MESH":
            drep = draft_heatmap_engine.analyze_draft_and_silhouette(source, pull_axis="Z", paint=False)
            if drep.undercut_ratio > 0.08 or drep.needs_stepped_parting:
                _add(ActionableRecommendation(
                    rec_id="REC_DIAG_CUT",
                    region="Kanat / Çıkıntı & Ters Açı Bölgesi",
                    problem_tr=f"Modelde %{drep.undercut_ratio*100:.1f} ters açı (kademe={drep.silhouette_span_mm:.1f} mm) çıkarılmayı engelliyor.",
                    action_tr="Çıkıntı kökünden 35° açılı simetrik çapraz kesim uygula ve konik pim ekle.",
                    expected_result_tr="Ters açılı bölgenin ana gövdeden bağımsız ve hasarsız çıkarılması.",
                    risk_tr="Parça sayısı +2 artar; ek birleşim hattı oluşur.",
                    action_type="ADD_SYMMETRIC_DIAGONAL_CUT",
                ))
    return recs


def _prune_stale_hardware_helpers(coll: Any, pieces: List[Any]) -> int:
    """v8.0 Phase 1: Remove duplicate or orphaned hidden pin/seal/mark helper objects
    so repeated repairs/autofix runs NEVER bloat to 78+ helper objects!
    """
    if coll is None or not pieces:
        return 0
    p_aabbs = [amo._aabb_world(p) for p in pieces]
    g_lo = Vector((min(a[0].x for a in p_aabbs), min(a[0].y for a in p_aabbs), min(a[0].z for a in p_aabbs)))
    g_hi = Vector((max(a[1].x for a in p_aabbs), max(a[1].y for a in p_aabbs), max(a[1].z for a in p_aabbs)))
    removed = 0
    seen_pin_centers: Dict[str, List[Vector]] = {"Male": [], "Female": []}
    for o in list(coll.objects):
        if o.type != 'MESH' or o in pieces:
            continue
        if not (o.name.startswith("EM_Pin_") or o.name.startswith("EM_Seal_") or o.name.startswith("EM_Mark_")):
            continue
        olo, ohi = amo._aabb_world(o)
        oc = (olo + ohi) * 0.5
        outside = (
            oc.x < g_lo.x - 10.0 or oc.x > g_hi.x + 10.0
            or oc.y < g_lo.y - 10.0 or oc.y > g_hi.y + 10.0
            or oc.z < g_lo.z - 10.0 or oc.z > g_hi.z + 10.0
        )
        is_dup = False
        if o.name.startswith("EM_Pin_"):
            bucket = "Female" if ("Female" in o.name or "Socket" in o.name) else "Male"
            if any((oc - prev).length < 1.5 for prev in seen_pin_centers[bucket]):
                is_dup = True
            else:
                seen_pin_centers[bucket].append(oc)
        if outside or is_dup:
            om = o.data
            bpy.data.objects.remove(o, do_unlink=True)
            if om is not None and om.users == 0:
                bpy.data.meshes.remove(om)
            removed += 1
    return removed


def auto_repair_mold(context: Any = None, *, source: Any = None) -> Dict[str, Any]:
    """Safely back up current mold and repair open edges, inverted normals, and degenerate faces (FAZ 8)."""
    ctx = context if context is not None else bpy.context
    coll = amo.resolve_mold_group(context=ctx, source=source)
    if coll is None:
        return {"ok": False, "status": FAIL, "summary_tr": "Onarılacak aktif kalıp grubu bulunamadı."}

    pieces = amo.get_group_pieces(coll)
    if not pieces:
        return {"ok": False, "status": FAIL, "summary_tr": "Kalıp grubunda onarılacak parça yok."}

    # Mandatory backups before modifying geometry
    ver = save_mold_version(coll, label="pre_auto_repair")
    bdir = os.path.join(tempfile.gettempdir(), "easymold_backups")
    bmeta = backup_manager.create_backup(ctx.scene, bdir, label="pre_mold_repair")

    # v4.4.0: Prune orphan EM_Version_* collections belonging to deleted molds (stops 262MB .blend bloat!)
    active_uuids = {str(c.get(amo.GROUP_UUID_PROP, "")) for c in bpy.data.collections if c.name.startswith("EM_AutoMold_")}
    for vc in list(bpy.data.collections):
        if vc.name.startswith(VERSION_COLL_PREFIX):
            p_uid = str(vc.get("easymold_version_parent_uuid", ""))
            if p_uid and p_uid not in active_uuids:
                utils.delete_collection(vc)

    # v4.4.0: Separate any disconnected multi-island mold pieces (fixes v4.blend 4-13 island clumps!)
    sep_info = symmetric_cut_engine.separate_loose_islands(coll, min_island_vol_mm3=50.0)
    pieces = amo.get_group_pieces(coll)

    repaired_pieces = []
    still_broken = []
    for p in pieces:
        open_before = utils.open_edges(p.data)
        vol_before = utils.mesh_volume(p.data)
        if open_before == 0 and vol_before > 0.0:
            # Already watertight with positive volume — skip destructive remove_doubles/dissolve_degenerate!
            continue
        bm = bmesh.new()
        try:
            bm.from_mesh(p.data)
            bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-4)
            bmesh.ops.dissolve_degenerate(bm, dist=1e-5, edges=bm.edges[:])
            open_edges = [e for e in bm.edges if e.is_boundary]
            if open_edges:
                bmesh.ops.holes_fill(bm, edges=open_edges, sides=0)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
            bm.normal_update()
            if len(bm.faces) > 0 and bm.calc_volume(signed=True) < 0.0:
                bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
                bm.normal_update()
            bm.to_mesh(p.data)
        finally:
            bm.free()
        p.data.update()
        open_after = utils.open_edges(p.data)
        if open_after == 0 and utils.mesh_volume(p.data) > 0.0:
            if open_before > 0:
                repaired_pieces.append(p.name)
        else:
            still_broken.append(f"{p.name}(open={open_after})")

    # 2. Smart Full-Coverage Mating-Pair Analysis: detect & inject missing alignment pins + multi-axis clamping bolts!
    amo.toggle_automold_explode(source=source, context=ctx, explode=False, group_uuid=str(coll.get(amo.GROUP_UUID_PROP, "")))
    props = getattr(ctx.scene, "easymold_props", None)
    pin_shape = str(getattr(props, "pin_shape", "CONICAL")) if props is not None else "CONICAL"
    printer_id = str(getattr(props, "wizard_printer_profile", "BAMBU_256")) if props is not None else "BAMBU_256"
    tol_mm = printer_profiles.get_printer_profile(printer_id).default_tolerance_mm
    margin_mm = float(getattr(props, "margin", 10.0)) if props is not None else 10.0
    user_bolt_r = max(float(getattr(props, "bolt_diameter", 4.0)) * 0.5, 1.0) if props is not None else 2.0
    user_pin_r = max(float(getattr(props, "pin_diameter_mm", 5.6)) * 0.5, 1.0) if props is not None else 2.8

    # Resolve real source model for cavity-avoidance checks (never place pins/bolts inside the model cavity!)
    real_src = amo.resolve_real_source(ctx, source)
    if real_src is None:
        sname = str(coll.get("easymold_source_name", ""))
        real_src = bpy.data.objects.get(sname) if sname else None
    src_bvh = None
    src_lo = src_hi = None
    if real_src is not None and real_src.type == 'MESH' and len(real_src.data.polygons) > 0:
        src_lo, src_hi = amo._aabb_world(real_src)
        try:
            if len(real_src.data.polygons) > 120000:
                from . import mesh_proxy_engine as _mpe
                _prx = _mpe.get_analysis_proxy(real_src)
                src_bvh = _prx.bvh if _prx is not None else None
            else:
                from mathutils.bvhtree import BVHTree
                bm_s = bmesh.new()
                bm_s.from_mesh(real_src.data)
                bm_s.transform(amo._true_matrix_world(real_src))
                src_bvh = BVHTree.FromBMesh(bm_s)
                bm_s.free()
        except Exception:
            src_bvh = None

    def _is_clear_of_cavity(pt: Vector, clearance: float = 3.0) -> bool:
        if src_bvh is not None:
            loc, _nrm, _idx, dist = src_bvh.find_nearest(pt)
            if loc is not None and dist < clearance:
                return False
            # Also check if point is strictly inside the closed source mesh via ray parity
            if src_lo is not None and (
                src_lo.x <= pt.x <= src_hi.x and src_lo.y <= pt.y <= src_hi.y and src_lo.z <= pt.z <= src_hi.z
            ):
                hits = 0
                cur = pt.copy()
                rdir = Vector((0.37139, 0.55708, 0.74278))
                for _ in range(16):
                    hloc, _hn, _hi, _hd = src_bvh.ray_cast(cur, rdir)
                    if hloc is None:
                        break
                    hits += 1
                    cur = hloc + rdir * 1e-3
                if hits % 2 == 1:
                    return False
        elif src_lo is not None:
            pad = clearance
            if (
                src_lo.x - pad <= pt.x <= src_hi.x + pad
                and src_lo.y - pad <= pt.y <= src_hi.y + pad
                and src_lo.z - pad <= pt.z <= src_hi.z + pad
            ):
                return False
        return True

    # v8.0 Phase 1: Prune stale/duplicate hidden pin/seal/mark helpers before repairing so repeated
    # repairs NEVER accumulate 78+ bloated helper objects!
    pruned_helpers = _prune_stale_hardware_helpers(coll, pieces)
    existing_pins = [o for o in coll.objects if o.name.startswith("EM_Pin_")]
    existing_bolts = [o for o in coll.objects if o.name.startswith("EM_Bolt_")]
    existing_channels = [o for o in coll.objects if o.name.startswith("EM_Pour_") or o.name.startswith("EM_Vent_")]
    added_pins = 0
    added_bolts = 0
    max_new_pins = 12
    max_total_pin_objs = max(16, min(32, len(pieces) * 2))

    aabbs = [(p, *amo._aabb_world(p)) for p in pieces]
    axis_vecs = [Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))]

    # Global mold bounds
    g_lo = Vector((min(a[1].x for a in aabbs), min(a[1].y for a in aabbs), min(a[1].z for a in aabbs)))
    g_hi = Vector((max(a[2].x for a in aabbs), max(a[2].y for a in aabbs), max(a[2].z for a in aabbs)))

    # Detect ALL true touching mating piece pairs (no [:12] cap! Handles 36/54+ piece molds!)
    mating_pairs = []
    from . import mold_hardware_controller as mhc
    split_axes_present = set()
    for i in range(len(aabbs)):
        pa, lo_a, hi_a = aabbs[i]
        for j in range(i + 1, len(aabbs)):
            pb, lo_b, hi_b = aabbs[j]
            for ax_i in range(3):
                u_i, v_i = [k for k in (0, 1, 2) if k != ax_i]
                # True seam: pieces meet with gap in [-4.5, +1.5] mm (allows baked pin overlap up to 4.5 mm!)
                gap_ab = lo_b[ax_i] - hi_a[ax_i]
                gap_ba = lo_a[ax_i] - hi_b[ax_i]
                is_ab = (-4.5 <= gap_ab <= 1.5)
                is_ba = (-4.5 <= gap_ba <= 1.5)
                if not (is_ab or is_ba):
                    continue
                ov_u_lo, ov_u_hi = max(lo_a[u_i], lo_b[u_i]), min(hi_a[u_i], hi_b[u_i])
                ov_v_lo, ov_v_hi = max(lo_a[v_i], lo_b[v_i]), min(hi_a[v_i], hi_b[v_i])
                if (ov_u_hi - ov_u_lo) >= 10.0 and (ov_v_hi - ov_v_lo) >= 10.0:
                    if is_ab and (not is_ba or abs(gap_ab) <= abs(gap_ba)):
                        fb_c = (hi_a[ax_i] + lo_b[ax_i]) * 0.5
                        first_p, second_p = pa, pb
                        seam_coord = mhc.true_seam_plane_coord(first_p, second_p, ax_i, lo_b[ax_i], hi_a[ax_i], fb_c)
                        pa_t, pb_t = (hi_a[ax_i] - lo_a[ax_i]), (hi_b[ax_i] - lo_b[ax_i])
                    else:
                        fb_c = (hi_b[ax_i] + lo_a[ax_i]) * 0.5
                        first_p, second_p = pb, pa
                        seam_coord = mhc.true_seam_plane_coord(first_p, second_p, ax_i, lo_a[ax_i], hi_b[ax_i], fb_c)
                        pa_t, pb_t = (hi_b[ax_i] - lo_b[ax_i]), (hi_a[ax_i] - lo_a[ax_i])
                    mating_pairs.append(
                        (first_p, second_p, ax_i, u_i, v_i, seam_coord, ov_u_lo, ov_u_hi, ov_v_lo, ov_v_hi, pa_t, pb_t)
                    )
                    split_axes_present.add(ax_i)
                    break

    def _has_near_obj(objs, pt: Vector, thresh: float = 8.0) -> bool:
        """Check exact 3D segment distance for bolts/channels and center distance for pins (zero Pin<->Bolt collisions!)."""
        for o in objs:
            if o.name.startswith("EM_Bolt_") or o.name.startswith("EM_Pour_") or o.name.startswith("EM_Vent_"):
                p0, p1, _ax = amo._bolt_segment_world(o)
                if amo._point_to_segment_dist(pt, p0, p1) <= thresh:
                    return True
            else:
                olo, ohi = amo._aabb_world(o)
                if ((olo + ohi) * 0.5 - pt).length <= thresh:
                    return True
        return False

    def _bolt_on_internal_seam(ax_i: int, cu: float, cv: float, u_i: int, v_i: int) -> bool:
        """Return True if a bolt line at (cu, cv) along ax_i would lie right on an internal cut seam (within 2.8 mm)."""
        for _p, plo, phi in aabbs:
            for coord_val, axis_k in ((cu, u_i), (cv, v_i)):
                for bnd in (plo[axis_k], phi[axis_k]):
                    if (g_lo[axis_k] + 2.5 < bnd < g_hi[axis_k] - 2.5) and abs(bnd - coord_val) < 2.8:
                        return True
        return False

    def _has_bolt_crossing_seam(bolts, ax_i: int, u_i: int, v_i: int, seam_c: float, u0: float, u1: float, v0: float, v1: float) -> bool:
        for b in bolts:
            blo, bhi = amo._aabb_world(b)
            # Bolt must span across seam_c along ax_i and pass through the [u0..u1] x [v0..v1] overlap
            if (bhi[ax_i] - blo[ax_i]) < 8.0:
                continue
            if blo[ax_i] <= seam_c - 1.5 and bhi[ax_i] >= seam_c + 1.5:
                bc = (blo + bhi) * 0.5
                if (u0 - 1.0 <= bc[u_i] <= u1 + 1.0) and (v0 - 1.0 <= bc[v_i] <= v1 + 1.0):
                    return True
        return False

    touched_for_bake = set()
    from . import mold_hardware_controller as mhc

    # 2A. Multi-Axis Perimeter Through-Bolts using Cyclic Disjoint Datum Lanes (Stage 20: ZERO Bolt<->Bolt collisions!)
    tie_idx = 1
    for ax_i in sorted(split_axes_present):
        u_i, v_i = [k for k in (0, 1, 2) if k != ax_i]
        corners_uv = mhc.cyclic_tie_bolt_corners(g_lo, g_hi, ax_i, margin_mm=margin_mm)
        for cu, cv in corners_uv:
            mid_pt = Vector((0.0, 0.0, 0.0))
            mid_pt[ax_i] = (g_lo[ax_i] + g_hi[ax_i]) * 0.5
            mid_pt[u_i] = cu
            mid_pt[v_i] = cv
            if not _is_clear_of_cavity(mid_pt, clearance=2.5):
                continue
            if _bolt_on_internal_seam(ax_i, cu, cv, u_i, v_i):
                continue
            b0 = Vector((0.0, 0.0, 0.0)); b1 = Vector((0.0, 0.0, 0.0))
            b0[ax_i] = g_lo[ax_i] - 2.0; b1[ax_i] = g_hi[ax_i] + 2.0
            b0[u_i] = b1[u_i] = cu; b0[v_i] = b1[v_i] = cv
            # Stage 21 Full-Shaft Cavity Guard: NEVER allow ANY part of the tie-bolt to touch/graze the model!
            if not mhc.is_segment_clear_of_cavity(b0, b1, src_bvh, src_lo, src_hi, clearance=user_bolt_r + 1.8):
                continue
            # Strict 3D segment-to-segment admission: NEVER collide with ANY existing bolt, pin, or channel!
            if not mhc.is_bolt_segment_clear(
                b0, b1, existing_bolts, existing_pins, existing_channels,
                min_bolt_sep=user_bolt_r * 2.0 + 1.5, min_pin_sep=user_bolt_r + user_pin_r + 1.4, min_channel_sep=6.0,
            ):
                continue
            # Attach this through-bolt to EVERY piece whose AABB intersects it
            hit_pcs = [
                p for p, plo, phi in aabbs
                if (plo[u_i] - 2.0 <= cu <= phi[u_i] + 2.0) and (plo[v_i] - 2.0 <= cv <= phi[v_i] + 2.0)
            ]
            if len(hit_pcs) >= 2:
                bname = f"EM_Bolt_Tie{'XYZ'[ax_i]}_{tie_idx:02d}"
                b_obj = amo._create_cylinder_cutter(bname, b0, b1, radius_mm=user_bolt_r, coll=coll)
                b_obj.hide_viewport = True
                b_backups = [(hp, hp.data.copy()) for hp in hit_pcs]
                ok_all_hp = True
                for hp in hit_pcs:
                    rb = mold_boolean_engine.safe_boolean(hp, b_obj, "DIFFERENCE", prefer_manifold=True)
                    if not (rb.ok and utils.open_edges(hp.data) == 0 and symmetric_cut_engine.count_mesh_islands(hp.data) == 1):
                        ok_all_hp = False
                        break
                if ok_all_hp:
                    for _hp, bak in b_backups:
                        if bak.users == 0:
                            bpy.data.meshes.remove(bak)
                    existing_bolts.append(b_obj)
                    added_bolts += 1
                    tie_idx += 1
                else:
                    for hp, bak in b_backups:
                        bad = hp.data
                        hp.data = bak
                        if bad.users == 0:
                            bpy.data.meshes.remove(bad)
                    _bm = b_obj.data
                    bpy.data.objects.remove(b_obj, do_unlink=True)
                    if _bm and _bm.users == 0:
                        bpy.data.meshes.remove(_bm)

    # 2B. Per-Seam Anti-Rotation Registration Pins (2 asymmetric cavity-free pins per seam!) + Local Seam Bolts
    pin_seq = 1
    bolt_seq = 1
    for idx_m, (pa, pb, ax_i, u_i, v_i, seam_c, u0, u1, v0, v1, pa_t, pb_t) in enumerate(mating_pairs[:256], 1):
        ou = u1 - u0
        ov = v1 - v0
        pin_r = min(user_pin_r, max(1.0, min(ou, ov) * 0.16))
        pin_tip = max(0.6, pin_r * 0.62)
        pin_h = min(4.0, max(2.2, min(pa_t, pb_t) * 0.25))
        edge_u = min(max(pin_r + 1.8, 3.0), ou * 0.28)
        edge_v = min(max(pin_r + 1.8, 3.0), ov * 0.28)

        # Asymmetric candidate points on seam perimeter (2 opposite corners + 2 fallback midpoints)
        cand_uvs = [
            (u0 + edge_u, v0 + edge_v),
            (u1 - edge_u, v1 - edge_v * 1.15),  # slightly asymmetric so pieces cannot be assembled backwards!
            (u0 + edge_u, v1 - edge_v),
            (u1 - edge_u, v0 + edge_v),
            ((u0 + u1) * 0.5, v0 + edge_v),
            ((u0 + u1) * 0.5, v1 - edge_v),
        ]
        # Count existing pins already on this seam
        pins_on_seam = []
        for ep in existing_pins:
            elo, ehi = amo._aabb_world(ep)
            ec = (elo + ehi) * 0.5
            if abs(ec[ax_i] - seam_c) <= 5.0 and (u0 - 1.5 <= ec[u_i] <= u1 + 1.5) and (v0 - 1.5 <= ec[v_i] <= v1 + 1.5):
                pins_on_seam.append(ec)

        want_pins = 2 if max(ou, ov) >= 22.0 else 1
        # Male+Socket share same location so unique pins = len(pins_on_seam) // 2
        cur_unique = (len(pins_on_seam) + 1) // 2
        placed_pts = list(pins_on_seam)

        for cu, cv in cand_uvs:
            if cur_unique >= want_pins or added_pins >= max_new_pins or len(existing_pins) >= max_total_pin_objs:
                break
            pin_pt = Vector((0.0, 0.0, 0.0))
            pin_pt[ax_i] = seam_c
            pin_pt[u_i] = cu
            pin_pt[v_i] = cv
            if not _is_clear_of_cavity(pin_pt, clearance=pin_r + 1.2):
                continue
            if any((pin_pt - pp).length < max(pin_r * 3.0, 7.0) for pp in placed_pts):
                continue
            if _has_near_obj(existing_bolts, pin_pt, thresh=pin_r + 4.5):
                continue
            if _has_near_obj(existing_channels, pin_pt, thresh=pin_r + 4.5):
                continue
            m_obj, f_obj = mold_boolean_engine.create_registration_pair(
                f"S{pin_seq:03d}",
                pin_pt,
                axis_vecs[ax_i],
                shape=pin_shape,
                base_radius_mm=pin_r,
                tip_radius_mm=pin_tip,
                height_mm=pin_h,
                clearance_mm=tol_mm,
                coll=coll,
            )
            # v8.0 Phase 1: Native C++ manifold3d Boolean with atomic 0-open-edge / single-island rollback!
            bak_a = pa.data.copy()
            bak_b = pb.data.copy()
            ra = mold_boolean_engine.safe_boolean(pa, m_obj, "UNION", prefer_manifold=True)
            ok_a = ra.ok and utils.open_edges(pa.data) == 0 and symmetric_cut_engine.count_mesh_islands(pa.data) == 1
            rb = mold_boolean_engine.safe_boolean(pb, f_obj, "DIFFERENCE", prefer_manifold=True) if ok_a else None
            ok_b = bool(rb and rb.ok and utils.open_edges(pb.data) == 0 and symmetric_cut_engine.count_mesh_islands(pb.data) == 1)
            if ok_a and ok_b:
                if bak_a.users == 0:
                    bpy.data.meshes.remove(bak_a)
                if bak_b.users == 0:
                    bpy.data.meshes.remove(bak_b)
                m_obj.hide_viewport = True; f_obj.hide_viewport = True
                m_obj.hide_render = True; f_obj.hide_render = True
                existing_pins.extend([m_obj, f_obj])
                placed_pts.append(pin_pt)
                added_pins += 1
                pin_seq += 1
                cur_unique += 1
            else:
                bad_a, bad_b = pa.data, pb.data
                pa.data = bak_a; pb.data = bak_b
                if bad_a.users == 0:
                    bpy.data.meshes.remove(bad_a)
                if bad_b.users == 0:
                    bpy.data.meshes.remove(bad_b)
                for _tmp_o in (m_obj, f_obj):
                    _tm = _tmp_o.data
                    bpy.data.objects.remove(_tmp_o, do_unlink=True)
                    if _tm and _tm.users == 0:
                        bpy.data.meshes.remove(_tm)

        # If NO bolt (neither perimeter tie-bolt nor local bolt) clamps this seam yet, add a collision-free local seam bolt!
        if not _has_bolt_crossing_seam(existing_bolts, ax_i, u_i, v_i, seam_c, u0, u1, v0, v1):
            mid_u = (u0 + u1) * 0.5
            mid_v = (v0 + v1) * 0.5
            # 9 staggered seam positions so the controller always finds a collision-free lane!
            seam_bolt_cands = (
                (u1 - edge_u, v0 + edge_v),
                (u0 + edge_u, v1 - edge_v),
                (mid_u, mid_v),
                (mid_u, v0 + edge_v),
                (mid_u, v1 - edge_v),
                (u0 + edge_u, mid_v),
                (u1 - edge_u, mid_v),
                (u0 + ou * 0.35, v0 + ov * 0.65),
                (u0 + ou * 0.65, v0 + ov * 0.35),
            )
            alo, ahi = amo._aabb_world(pa)
            blo, bhi = amo._aabb_world(pb)
            for cu, cv in seam_bolt_cands:
                bolt_pt = Vector((0.0, 0.0, 0.0))
                bolt_pt[ax_i] = seam_c
                bolt_pt[u_i] = cu
                bolt_pt[v_i] = cv
                if not _is_clear_of_cavity(bolt_pt, clearance=3.2):
                    continue
                if _bolt_on_internal_seam(ax_i, cu, cv, u_i, v_i):
                    continue
                if any((bolt_pt - pp).length < 7.0 for pp in placed_pts):
                    continue
                b0 = bolt_pt.copy(); b1 = bolt_pt.copy()
                b0[ax_i] = min(alo[ax_i], blo[ax_i]) - 2.0
                b1[ax_i] = max(ahi[ax_i], bhi[ax_i]) + 2.0
                # Stage 21 Full-Shaft Cavity Guard (fixes test7.blend 7/25 bolt-model hits!)
                local_bolt_r = max(1.0, min(user_bolt_r, 2.2))
                if not mhc.is_segment_clear_of_cavity(b0, b1, src_bvh, src_lo, src_hi, clearance=local_bolt_r + 1.8):
                    continue
                # Stage 20 Strict 3D Segment-to-Segment Admission: ZERO Bolt<->Bolt, Pin<->Bolt, Channel collisions!
                if not mhc.is_bolt_segment_clear(
                    b0, b1, existing_bolts, existing_pins, existing_channels,
                    min_bolt_sep=local_bolt_r * 2.0 + 1.5, min_pin_sep=local_bolt_r + pin_r + 1.4, min_channel_sep=6.0,
                ):
                    continue
                b_obj = amo._create_cylinder_cutter(f"EM_Bolt_S{bolt_seq:03d}", b0, b1, radius_mm=local_bolt_r, coll=coll)
                b_obj.hide_viewport = True
                b_obj.hide_render = True
                bak_pa = pa.data.copy()
                bak_pb = pb.data.copy()
                ra = mold_boolean_engine.safe_boolean(pa, b_obj, "DIFFERENCE", prefer_manifold=True)
                ok_a = ra.ok and utils.open_edges(pa.data) == 0 and symmetric_cut_engine.count_mesh_islands(pa.data) == 1
                rb = mold_boolean_engine.safe_boolean(pb, b_obj, "DIFFERENCE", prefer_manifold=True) if ok_a else None
                ok_b = bool(rb and rb.ok and utils.open_edges(pb.data) == 0 and symmetric_cut_engine.count_mesh_islands(pb.data) == 1)
                if ok_a and ok_b:
                    if bak_pa.users == 0:
                        bpy.data.meshes.remove(bak_pa)
                    if bak_pb.users == 0:
                        bpy.data.meshes.remove(bak_pb)
                    existing_bolts.append(b_obj)
                    added_bolts += 1
                    bolt_seq += 1
                    break
                else:
                    bad_a, bad_b = pa.data, pb.data
                    pa.data = bak_pa; pb.data = bak_pb
                    if bad_a.users == 0:
                        bpy.data.meshes.remove(bad_a)
                    if bad_b.users == 0:
                        bpy.data.meshes.remove(bad_b)
                    _bm = b_obj.data
                    bpy.data.objects.remove(b_obj, do_unlink=True)
                    if _bm and _bm.users == 0:
                        bpy.data.meshes.remove(_bm)

    if touched_for_bake:
        amo._bake_hardware_into_pieces(list(touched_for_bake))

    # v6.2.0: Separate any multi-island clumps left after repair & enforce memory budget
    from . import memory_manager as mm
    isl_res = symmetric_cut_engine.separate_loose_islands(coll, min_island_vol_mm3=15.0)
    mm.enforce_memory_budget()

    coll["easymold_version"] = ver + 1
    isl_msg = f", {isl_res.get('new_pieces_created', 0)} ayrık ada ayrıldı" if isl_res.get("separated_objects", 0) > 0 else ""
    hw_msg = f"+{added_pins} eksik {pin_shape} pim, +{added_bolts} eksik cıvata eklendi{isl_msg}."
    if still_broken:
        return {
            "ok": False,
            "status": FAIL,
            "backup_version": ver,
            "backup_id": bmeta.backup_id,
            "repaired": repaired_pieces,
            "added_pins": added_pins,
            "added_bolts": added_bolts,
            "still_broken": still_broken,
            "summary_tr": f"Onarım kısmi (V{ver} yedeği): {hw_msg} Düzeltilemeyenler={', '.join(still_broken)}.",
        }
    return {
        "ok": True,
        "status": PASS,
        "backup_version": ver,
        "backup_id": bmeta.backup_id,
        "repaired": repaired_pieces,
        "added_pins": added_pins,
        "added_bolts": added_bolts,
        "still_broken": [],
        "summary_tr": f"Kalıp onarımı PASS (V{ver} yedeği): {len(pieces)} parça doğrulandı, {hw_msg}",
    }


def apply_recommendation(
    action_type: str,
    context: Any = None,
    *,
    source: Any = None,
) -> Dict[str, Any]:
    """v2.7.0 Direct Recommendation Execution Layer: converts any recommendation action_type
    into real geometry execution with V-backup + post-QA verification!"""
    ctx = context if context is not None else bpy.context
    real_src = amo.resolve_real_source(ctx, source)
    coll = amo.resolve_mold_group(context=ctx, source=real_src)
    if coll is None:
        return {"ok": False, "summary_tr": "Öneriyi uygulamak için aktif bir kalıp bulunamadı."}
    if real_src is None:
        sname = str(coll.get("easymold_source_name", ""))
        real_src = bpy.data.objects.get(sname) if sname else None

    act = str(action_type or "").upper()
    ver_before = save_mold_version(coll, label=f"pre_rec_{act.lower()}")
    props = getattr(getattr(ctx, "scene", None), "easymold_props", None)
    detail = ""

    if act == "AUTOFIX_LOCKED_PARTS":
        af = autofix_locked_and_broken_parts(context=ctx, source=real_src)
        detail = af["summary_tr"]
    elif act == "OPTIMIZE_MIN_DEMOLDABLE":
        ores = amo.optimize_minimum_demoldable_mold(real_src, context=ctx, max_local_cuts=3, bake_hardware=True)
        detail = ores["summary_tr"]
    elif act == "REDUCE_PART_COUNT":
        max_p = int(getattr(props, "max_mold_parts", 16)) if props is not None else 16
        slv = max(float(getattr(props, "merge_sliver_pct", 2.0)) if props is not None else 2.0, 3.0)
        mres = symmetric_cut_engine.consolidate_sliver_pieces(coll, min_vol_pct=slv, min_dim_mm=8.0, max_parts=max_p)
        detail = mres["summary_tr"]
    elif act == "ADD_SYMMETRIC_DIAGONAL_CUT":
        symmetric_cut_engine.auto_propose_diagonal_cuts(real_src, context=ctx)
        cres = symmetric_cut_engine.apply_cut_tools_to_mold(context=ctx, source=real_src, remove_tools_after=True)
        detail = cres["summary_tr"]
    elif act in ("REPAIR_MANIFOLD", "OPTIMIZE_FASTENING"):
        rres = auto_repair_mold(context=ctx, source=real_src)
        detail = rres["summary_tr"]
    elif act == "INCREASE_MARGIN":
        if props is not None:
            props.margin = min(float(props.margin) + 3.0, 25.0)
        gen = amo.auto_generate_mold(real_src, context=ctx, bake_hardware=True)
        detail = gen.summary_tr
    elif act == "REBUILD_CHANNELS":
        gen = amo.auto_generate_mold(real_src, context=ctx, bake_hardware=True)
        detail = gen.summary_tr
    else:
        rres = auto_revise_mold(context=ctx, source=real_src, confirm=True)
        detail = rres["summary_tr"]

    coll_after = amo.resolve_mold_group(context=ctx, source=real_src)
    qa_after = mqa.run_independent_mold_qa(real_src, coll_after, props)
    # v3.9.0: Persist tried action in collection memory so we never suggest/repeat the same failed fix!
    if coll_after is not None:
        import json as _json
        tried = _json.loads(str(coll_after.get("easymold_tried_fixes", "[]")))
        if act not in tried:
            tried.append(act)
            coll_after["easymold_tried_fixes"] = _json.dumps(tried)
    return {
        "ok": True,
        "action_type": act,
        "backup_version": ver_before,
        "qa_status": qa_after.overall_status,
        "production_ready": qa_after.production_ready,
        "summary_tr": f"Öneri uygulandı ({act}, V{ver_before} yedeği): {detail} | Yeni QA={qa_after.overall_status}",
    }


def auto_revise_mold(context: Any = None, *, source: Any = None, confirm: bool = True) -> Dict[str, Any]:
    """Analyze current mold, generate concrete recommendations, save V<n> backup, apply targeted revision & re-verify (FAZ 7)."""
    ctx = context if context is not None else bpy.context
    coll = amo.resolve_mold_group(context=ctx, source=source)
    if coll is None:
        return {"ok": False, "status": FAIL, "summary_tr": "Revize edilecek aktif kalıp grubu bulunamadı."}

    src = source
    if src is None:
        sname = str(coll.get("easymold_source_name", ""))
        src = bpy.data.objects.get(sname) if sname else utils.resolve_source(ctx.active_object)

    props = getattr(ctx.scene, "easymold_props", None)
    qa_before = mqa.run_independent_mold_qa(src, coll, props)
    recs = generate_actionable_recommendations(src, qa_before)

    if not recs:
        return {
            "ok": True,
            "status": PASS,
            "version": int(coll.get("easymold_version", 1)),
            "recommendations": [],
            "summary_tr": "Mevcut kalıp tüm kontrollerden geçti; ek revizyona gerek yok.",
        }

    if not confirm:
        return {
            "ok": True,
            "status": WARNING,
            "dry_run": True,
            "recommendations": [r.to_dict() for r in recs],
            "summary_tr": f"Revizyon önizlemesi: {len(recs)} öneri hazır ({recs[0].action_tr}). Onaylayınca uygulanır.",
        }

    # Save restorable version snapshot BEFORE applying revision
    prev_ver = save_mold_version(coll, label="pre_auto_revision")
    applied_actions: List[str] = []

    # v6.2.0: Oracle-Guided Targeted Local Lock Cutting (bounded by ExecutionGuard — zero hangs/OOM!)
    from . import exact_swept_oracle as eso, memory_manager as mm, regional_freeform_mold_engine as rfme

    def _solve_best_pull(piece_obj: Any, source_obj: Any):
        best_d = Vector((0.0, 1.0, 0.0))
        best_er = None
        # Check stored pull dir first for speed
        pd = piece_obj.get("easymold_pull_dir")
        cands: List[Vector] = []
        if pd and len(pd) == 3 and Vector(pd).length > 1e-4:
            cands.append(Vector((float(pd[0]), float(pd[1]), float(pd[2]))).normalized())
        cands.extend(rfme._PULL_DIRS_26)
        for cand_d in cands:
            cr = eso.check_exact_continuous_extraction(piece_obj, source_obj, cand_d, grid_step_mm=0.75, max_grid_dim=72)
            if cr.is_clear:
                return cand_d, cr
            if best_er is None or cr.blocked_volume_est_mm3 < best_er.blocked_volume_est_mm3:
                best_er = cr
                best_d = cand_d
        return best_d, best_er

    guard = mm.ExecutionGuard("auto_revise", max_seconds=45.0, max_iterations=24, soft_rss_mb=1400.0)
    all_oracle_clear = False
    if src is not None:
        try:
            for _step in range(6):
                guard.tick(f"oracle_unlock_{_step}")
                cur_pieces = amo.get_group_pieces(coll)
                worst_p = None
                worst_er = None
                for p in cur_pieces:
                    best_d, er = _solve_best_pull(p, src)
                    p["easymold_pull_dir"] = (float(best_d.x), float(best_d.y), float(best_d.z))
                    if er is not None and not er.is_clear and (worst_er is None or er.blocked_volume_est_mm3 > worst_er.blocked_volume_est_mm3):
                        worst_p = p
                        worst_er = er
                if worst_p is None or worst_er is None:
                    all_oracle_clear = True
                    break

                # Evaluate the 3 cardinal cut planes (ordered perpendicular to blocked pull dir first)
                # and commit the plane that achieves full unlock (0 mm³) or largest blocked-volume reduction!
                plo, phi = amo._aabb_world(worst_p)
                pmid = (plo + phi) * 0.5
                wd = worst_er.pull_dir
                axes_ord = sorted(range(3), key=lambda k: abs(wd[k]))
                best_cut_choice = None  # (total_rem_vol, origin, cut_n)

                for ax_k in axes_ord:
                    guard.tick(f"eval_cut_{_step}_{ax_k}")
                    cut_n = Vector((1.0 if ax_k == 0 else 0.0, 1.0 if ax_k == 1 else 0.0, 1.0 if ax_k == 2 else 0.0))
                    # Use exact 3D lock point if comfortably inside piece bbox, else piece midpoint
                    orig = worst_er.worst_point_3d if worst_er.worst_point_3d is not None else pmid
                    span_k = max(phi[ax_k] - plo[ax_k], 1e-3)
                    if orig[ax_k] < plo[ax_k] + 0.15 * span_k or orig[ax_k] > phi[ax_k] - 0.15 * span_k:
                        orig = pmid

                    # Trial cut on a temporary clone so bad planes never fragment the real piece
                    tmp_m = worst_p.data.copy()
                    tmp_o = bpy.data.objects.new("_EM_RevTrial", tmp_m)
                    tmp_o.matrix_world = worst_p.matrix_world.copy()
                    coll.objects.link(tmp_o)
                    trial_subs = rfme.bisect_single_piece_freeform(tmp_o, orig, cut_n, coll)
                    rem_vol = 1e18
                    if len(trial_subs) >= 2:
                        rem_vol = 0.0
                        for ts in trial_subs:
                            _td, ter = _solve_best_pull(ts, src)
                            if ter is not None and not ter.is_clear:
                                rem_vol += ter.blocked_volume_est_mm3
                    for ts in trial_subs:
                        rfme._safe_remove_obj(ts)
                    if rem_vol < worst_er.blocked_volume_est_mm3 * 0.92:
                        if best_cut_choice is None or rem_vol < best_cut_choice[0]:
                            best_cut_choice = (rem_vol, orig, cut_n)
                        if rem_vol <= 0.1:
                            break  # Optimal 100%-unlocked cut found immediately!

                if best_cut_choice is None:
                    break

                _rem_v, chosen_orig, chosen_n = best_cut_choice
                sub = rfme.bisect_single_piece_freeform(worst_p, chosen_orig, chosen_n, coll)
                if len(sub) >= 2:
                    for sp in sub:
                        sp["easymold_is_piece"] = True
                        sd, _ser = _solve_best_pull(sp, src)
                        sp["easymold_pull_dir"] = (float(sd.x), float(sd.y), float(sd.z))
                    applied_actions.append(
                        f"Kilitli parça ({worst_er.blocked_depth_max_mm:.1f}mm/{worst_er.blocked_volume_est_mm3:.0f}mm³) "
                        f"optimal düzlemden bölündü → {len(sub)} parça (kalan engel≈{_rem_v:.1f}mm³)."
                    )
                else:
                    break

            # Final verification pass over all pieces
            if not all_oracle_clear:
                final_pieces = amo.get_group_pieces(coll)
                all_oracle_clear = True
                for p in final_pieces:
                    bd, er = _solve_best_pull(p, src)
                    p["easymold_pull_dir"] = (float(bd.x), float(bd.y), float(bd.z))
                    if er is not None and not er.is_clear:
                        all_oracle_clear = False
        except mm.ExecutionBudgetExceeded as bexc:
            applied_actions.append(f"Güvenli süre/bellek sınırı: {bexc}")

    for r in recs:
        if r.action_type == "REPAIR_MANIFOLD":
            # Only run heavy repair if any piece actually has open edges or >1 island
            need_rep = any(
                utils.open_edges(p.data) > 0 or symmetric_cut_engine.count_mesh_islands(p.data) > 1
                for p in amo.get_group_pieces(coll)
            )
            if need_rep:
                rep = auto_repair_mold(context=ctx, source=src)
                applied_actions.append(rep["summary_tr"])
        elif r.action_type == "ADD_SYMMETRIC_DIAGONAL_CUT" and not all_oracle_clear:
            symmetric_cut_engine.clear_cut_tools()
            symmetric_cut_engine.auto_propose_diagonal_cuts(src, context=ctx)
            if symmetric_cut_engine.list_cut_tools():
                cres = symmetric_cut_engine.apply_cut_tools_to_mold(context=ctx, source=src, remove_tools_after=True)
                applied_actions.append(cres["summary_tr"])
        elif r.action_type == "REBUILD_CHANNELS" and src is not None and not applied_actions:
            amo.auto_generate_mold(src, context=ctx, bake_hardware=True)
            coll = amo.resolve_mold_group(context=ctx, source=src)
            applied_actions.append("Kanallar ve konik pimler yeniden oluşturuldu.")

    # Ensure every piece retains its optimal verified pull vector after any repair/cut
    if src is not None:
        for p in amo.get_group_pieces(coll):
            bd, _er = _solve_best_pull(p, src)
            p["easymold_pull_dir"] = (float(bd.x), float(bd.y), float(bd.z))

    mm.enforce_memory_budget()
    qa_after = mqa.run_independent_mold_qa(src, coll, props)
    new_ver = int(coll.get("easymold_version", prev_ver + 1))
    return {
        "ok": True,
        "status": qa_after.overall_status,
        "previous_version": prev_ver,
        "version": new_ver,
        "applied_actions": applied_actions,
        "recommendations": [r.to_dict() for r in recs],
        "qa_after": qa_after.to_dict(),
        "summary_tr": f"Otomatik Revizyon V{prev_ver}->V{new_ver} [{qa_after.overall_status}]: {'; '.join(applied_actions) or 'tamamlandı'}",
    }


def autofix_locked_and_broken_parts(
    context: Any = None,
    *,
    source: Any = None,
    max_extra_parts: int = 12,
    max_rounds: int = 3,
) -> Dict[str, Any]:
    """v7.2.0: Surgical 1-click Auto-Fix targeting ONLY the failing/locked/open-edge pieces
    identified by `Test Et`! Leaves already-clear pieces 100% untouched.
    - Takes a restorable V-version snapshot first.
    - Repairs any open-edge or multi-island broken pieces.
    - Uses native C++ `manifold3d` lock-centroid arm/wing silhouette splitting ONLY on locked pieces,
      rolling back any cut that doesn't strictly reduce lock volume.
    - Re-runs full 19-point QA and returns exact piece-level before->after report!
    """
    from . import export as em_export, memory_manager as mm, native_mesh_accelerator as nma, regional_freeform_mold_engine as rfme

    ctx = context if context is not None else bpy.context
    coll = amo.resolve_mold_group(context=ctx, source=source)
    if coll is None:
        return {"ok": False, "summary_tr": "Düzeltilecek aktif kalıp grubu bulunamadı."}

    real_src = amo.resolve_real_source(ctx, source)
    if real_src is None:
        sname = str(coll.get("easymold_source_name", ""))
        real_src = bpy.data.objects.get(sname) if sname else None
    if real_src is None:
        return {"ok": False, "summary_tr": "Kaynak 3D model bulunamadı."}

    props = getattr(ctx.scene, "easymold_props", None)
    # Ensure closed assembly position before geometric repair/cutting
    amo.toggle_automold_explode(source=real_src, context=ctx, explode=False, group_uuid=str(coll.get(amo.GROUP_UUID_PROP, "")))
    ver_before = save_mold_version(coll, label="pre_autofix_locked")

    fixed_log: List[str] = []
    repaired_open: List[str] = []
    split_parts: List[str] = []

    # 1. Separate multi-island chunks & close any open edges first
    sep_info = symmetric_cut_engine.separate_loose_islands(coll, min_island_vol_mm3=35.0)
    if sep_info.get("separated_objects", 0) > 0:
        fixed_log.append(f"Çoklu-ada ayrıldı ({sep_info['separated_objects']} parça).")

    pieces = amo.get_group_pieces(coll)
    for p in pieces:
        oe = utils.open_edges(p.data)
        if oe > 0:
            bm = bmesh.new()
            try:
                bm.from_mesh(p.data)
                bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-4)
                bmesh.ops.dissolve_degenerate(bm, dist=1e-5, edges=bm.edges[:])
                b_e = [e for e in bm.edges if e.is_boundary]
                if b_e:
                    bmesh.ops.holes_fill(bm, edges=b_e, sides=0)
                bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
                bm.normal_update()
                if len(bm.faces) > 0 and bm.calc_volume(signed=True) < 0.0:
                    bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
                bm.to_mesh(p.data)
            finally:
                bm.free()
            p.data.update()
            mm.GLOBAL_CACHE.invalidate_object(p)
            if utils.open_edges(p.data) < oe:
                repaired_open.append(f"{p.name}({oe}->{utils.open_edges(p.data)})")
    if repaired_open:
        fixed_log.append(f"Açık kenar onarıldı: {', '.join(repaired_open[:5])}")

    # 2. Target ONLY locked pieces using exact C++ manifold3d lock-centroid silhouette cutting!
    locked_before = 0
    locked_after = 0
    blk_before = 0.0
    blk_after = 0.0
    if nma.is_available():
        w_obj, w_created, w_manif, _meta = nma.build_repaired_work_source_obj(real_src, max_faces=55000, voxel_div=220.0)
        s_manif = nma.make_screen_manifold(w_obj, max_faces=9000) if w_manif is not None else None
        try:
            if w_manif is not None:
                gid = str(coll.get(amo.GROUP_UUID_PROP, ""))
                aabbs_all = [amo._aabb_world(p) for p in amo.get_group_pieces(coll)]
                if aabbs_all:
                    m_lo = Vector((min(a[0].x for a in aabbs_all), min(a[0].y for a in aabbs_all), min(a[0].z for a in aabbs_all)))
                    m_hi = Vector((max(a[1].x for a in aabbs_all), max(a[1].y for a in aabbs_all), max(a[1].z for a in aabbs_all)))
                    m_ctr = (m_lo + m_hi) * 0.5
                else:
                    m_ctr = Vector((0.0, 0.0, 0.0))

                extra_added = 0
                guard = mm.ExecutionGuard("autofix_locked", max_seconds=28.0, max_iterations=80, soft_rss_mb=1600.0, hard_rss_mb=3000.0)
                for rnd in range(max(1, int(max_rounds))):
                    guard.tick(f"autofix_round_{rnd + 1}")
                    cur_pieces = amo.get_group_pieces(coll)
                    locked_targets = []
                    for p in cur_pieces:
                        pm, _ = nma.blender_obj_to_manifold(p, allow_repair=False, drop_tiny_components_ratio=0.0)
                        if pm is None:
                            continue
                        pref = p.get("easymold_pull_dir")
                        pref_t = tuple(float(x) for x in pref) if (pref is not None and len(pref) == 3) else None
                        # Fast coarse screen -> exact high-res lock certification (5x faster!)
                        pr_scr = nma.find_best_pull_direction_m3d(
                            pm, s_manif or w_manif, m_ctr, preferred_dir=pref_t,
                            max_allowed_vol_mm3=1.8, n_fib=4, max_dirs=12,
                            skip_full_confirm=True, extract_lock_geom=False,
                        )
                        cand_d = pr_scr.get("best_dir") or pref_t or (0.0, 1.0, 0.0)
                        r_hi = nma.exact_swept_demold_check_m3d(
                            pm, w_manif, cand_d, max_allowed_vol_mm3=1.8, return_lock_geometry=True
                        )
                        pr = {
                            "ok": True,
                            "is_clear": bool(r_hi.get("is_clear", False)),
                            "best_dir": cand_d,
                            "blocked_vol_mm3": float(r_hi.get("max_vol_mm3", 0.0)),
                            "lock_centroid": r_hi.get("lock_centroid"),
                            "lock_axis": r_hi.get("lock_axis"),
                        }
                        bd = pr.get("best_dir")
                        if bd is not None and len(bd) == 3:
                            p["easymold_pull_dir"] = (float(bd[0]), float(bd[1]), float(bd[2]))
                        if pr.get("is_clear", False):
                            p["easymold_is_locked"] = False
                            p["easymold_blocked_vol_mm3"] = 0.0
                        else:
                            bv = float(pr.get("blocked_vol_mm3", 0.0))
                            p["easymold_is_locked"] = True
                            p["easymold_blocked_vol_mm3"] = round(bv, 2)
                            if pr.get("lock_centroid"):
                                p["easymold_lock_centroid"] = tuple(float(x) for x in pr["lock_centroid"])
                            locked_targets.append((bv, p, pm, pr))

                    if rnd == 0:
                        locked_before = len(locked_targets)
                        blk_before = sum(x[0] for x in locked_targets)

                    if not locked_targets or extra_added >= int(max_extra_parts):
                        break
                    # Worst-blocked piece first!
                    locked_targets.sort(key=lambda x: -x[0])
                    any_split = False
                    for bv, p_obj, pm, pr in locked_targets:
                        guard.tick("autofix_split")
                        if extra_added >= int(max_extra_parts):
                            break
                        win, meta_s = nma.select_best_unlock_split_m3d(
                            pm, w_manif, m_ctr, pr,
                            screen_source_manif=s_manif or w_manif,
                            min_child_vol_mm3=100.0,
                            max_children_per_cut=4,
                            max_planes_to_test=7,
                        )
                        if win is not None and len(win) >= 2:
                            orig_name = p_obj.name
                            rfme._safe_remove_obj(p_obj)
                            for c_idx, (cm, cpr) in enumerate(win, start=1):
                                new_o = nma.manifold_to_blender_obj(cm, f"{orig_name}_Fix{c_idx}", coll, is_piece=True)
                                new_o["easymold_role"] = "mold_piece"
                                new_o["easymold_obj_role"] = "MOLD_PART"
                                new_o["easymold_tier"] = "regional"
                                if gid:
                                    new_o[amo.GROUP_UUID_PROP] = gid
                                em_export.set_down(new_o, [(0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)])
                                cbd = cpr.get("best_dir")
                                if cbd is not None and len(cbd) == 3:
                                    new_o["easymold_pull_dir"] = (float(cbd[0]), float(cbd[1]), float(cbd[2]))
                                new_o["easymold_is_locked"] = not bool(cpr.get("is_clear", False))
                                new_o["easymold_blocked_vol_mm3"] = round(float(cpr.get("blocked_vol_mm3", 0.0)), 2)
                                if cpr.get("lock_centroid"):
                                    new_o["easymold_lock_centroid"] = tuple(float(x) for x in cpr["lock_centroid"])
                            extra_added += (len(win) - 1)
                            split_parts.append(
                                f"{orig_name}({meta_s.get('label', 'cut')}: {bv:.0f}->{meta_s.get('children_blocked_mm3', 0):.0f}mm³)"
                            )
                            any_split = True
                    if not any_split:
                        break
        except mm.ExecutionBudgetExceeded as bexc:
            fixed_log.append(f"Güvenli süre/bellek sınırı: {bexc}")
        finally:
            if w_created and w_obj is not None:
                rfme._safe_remove_obj(w_obj)

    if split_parts:
        fixed_log.append(f"Kilitli parçalar bölündü: {', '.join(split_parts[:6])}")

    # Re-index pieces cleanly via two-pass rename so Blender NEVER appends `.001` suffixes!
    final_pcs = sorted(amo.get_group_pieces(coll), key=lambda o: o.name)
    # v8.0 Phase 1: Prune stale hardware helpers & trim any leftover tongue-groove lip overlaps!
    _prune_stale_hardware_helpers(coll, final_pcs)
    if nma.is_available() and len(final_pcs) >= 2:
        _trim_res = nma.resolve_piece_intersections_m3d(final_pcs, min_overlap_vol_mm3=2.0)
        if _trim_res.get("trimmed_pairs"):
            fixed_log.append(f"Dudak/kenar çakışması temizlendi: {len(_trim_res['trimmed_pairs'])} çift")
    gid = str(coll.get(amo.GROUP_UUID_PROP, ""))
    for idx_tmp, p in enumerate(final_pcs, start=1):
        p.name = f"_EM_RenTmp_{idx_tmp:03d}"
    for idx_f, p in enumerate(final_pcs, start=1):
        p.name = f"EM_AutoMold_Part_{idx_f:02d}"
        p["easymold_piece_index"] = idx_f
        if gid:
            p[amo.GROUP_UUID_PROP] = gid
        if bool(p.get("easymold_is_locked", False)):
            locked_after += 1
            blk_after += float(p.get("easymold_blocked_vol_mm3", 0.0))

    mm.purge_vram_orphans()
    qa_after = mqa.run_independent_mold_qa(real_src, coll, props)
    recs_after = generate_actionable_recommendations(real_src, qa_after, coll=coll)
    detailed_txt = mqa.format_detailed_qa_report_tr(qa_after, coll=coll, source=real_src, recommendations=recs_after)
    coll["easymold_version"] = int(coll.get("easymold_version", 1)) + 1

    summary = (
        f"Hedefli Otomatik Düzeltme (V{ver_before} yedekli): "
        f"kilitli {locked_before}->{locked_after} parça ({blk_before:.0f}->{blk_after:.0f} mm³), "
        f"toplam {len(final_pcs)} parça | Yeni QA={qa_after.overall_status} (Üretime Hazır={qa_after.production_ready})."
    )
    if fixed_log:
        summary = f"{summary} {' | '.join(fixed_log)}"

    return {
        "ok": True,
        "backup_version": ver_before,
        "locked_before": locked_before,
        "locked_after": locked_after,
        "blocked_vol_before_mm3": round(blk_before, 2),
        "blocked_vol_after_mm3": round(blk_after, 2),
        "piece_count": len(final_pcs),
        "fixed_parts": split_parts,
        "repaired_open_parts": repaired_open,
        "qa_status": qa_after.overall_status,
        "production_ready": qa_after.production_ready,
        "qa_report": qa_after.to_dict(),
        "detailed_report_text": detailed_txt,
        "summary_tr": summary,
    }
