# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Real Rigid-Body Demolding & Product Extraction Simulation Engine (Stage 2).

Key engineering rules enforced:
1. Every mold piece is simulated as a single rigid body with ONE consistent pull direction.
   Different faces of the same piece can NEVER pull in different directions.
2. Full swept-path collision checks are performed against BOTH the product (master) AND all
   other remaining mold pieces, solving a real disassembly sequence.
3. Product extraction is simulated as a SEPARATE analysis from mold-piece opening.
   If either fails, overall_status is FAIL.
4. Flexible silicone profiles allow bounded approximate stretch (explicitly flagged as
   approximate geometric analysis, never presented as FEA).
5. Non-destructive fix suggestions (cut plane position/angle, sub-division, cut-line) are
   produced for every FAIL/WARNING without modifying geometry.
"""
import math
from dataclasses import dataclass, field

import bpy
from mathutils import Matrix, Vector

from . import collision_engine as ce

PASS = 'PASS'
WARNING = 'WARNING'
FAIL = 'FAIL'

# Candidate rigid-body pull directions: 6 cardinal axes first, then 12 edge diagonals, then 8 corner diagonals.
_CARDINAL_DIRS = [
    Vector((1, 0, 0)), Vector((-1, 0, 0)),
    Vector((0, 1, 0)), Vector((0, -1, 0)),
    Vector((0, 0, 1)), Vector((0, 0, -1)),
]
_EDGE_DIAG_DIRS = [
    Vector((sx, sy, 0)).normalized() for sx in (-1, 1) for sy in (-1, 1)
] + [
    Vector((sx, 0, sz)).normalized() for sx in (-1, 1) for sz in (-1, 1)
] + [
    Vector((0, sy, sz)).normalized() for sy in (-1, 1) for sz in (-1, 1)
]
_CORNER_DIAG_DIRS = [
    Vector((sx, sy, sz)).normalized() for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
]


@dataclass
class PieceDemoldResult:
    piece_name: str
    status: str                          # PASS, WARNING, FAIL
    pull_direction: Vector               # chosen or best-attempted unit pull vector
    travel_dist: float
    removal_order: int                   # 1..N if removable, 0 if locked
    collision_partner: str = ""
    collision_point: Vector = None
    collision_dist: float = 0.0
    collision_pct: float = 0.0
    penetration_est: float = 0.0
    detail_en: str = ""
    detail_tr: str = ""


@dataclass
class ProductExtractionResult:
    status: str                          # PASS, WARNING, FAIL
    extract_direction: Vector
    travel_dist: float
    tested_against: list = field(default_factory=list)
    collision_partner: str = ""
    collision_point: Vector = None
    collision_dist: float = 0.0
    collision_pct: float = 0.0
    detail_en: str = ""
    detail_tr: str = ""


@dataclass
class FixSuggestion:
    kind: str                            # CUT_PLANE, PULL_DIR, SUBDIVIDE, SILICONE_CUT_LINE
    target_piece: str
    point: Vector = None
    normal: Vector = None
    detail_en: str = ""
    detail_tr: str = ""


@dataclass
class DemoldReport:
    source_name: str
    profile: str
    is_approximate: bool
    overall_status: str                  # PASS, WARNING, FAIL
    pieces: list = field(default_factory=list)            # list[PieceDemoldResult]
    disassembly_order: list = field(default_factory=list) # list[str]
    product_extraction: ProductExtractionResult = None
    hardware_issues: list = field(default_factory=list)   # list[ce.HardwareIssue]
    suggestions: list = field(default_factory=list)       # list[FixSuggestion]
    summary_en: str = ""
    summary_tr: str = ""

    def to_dict(self):
        """Serializable dict for JSON / test reports."""
        def vec(v):
            return [round(float(v.x), 3), round(float(v.y), 3), round(float(v.z), 3)] if v is not None else None

        return {
            'source_name': self.source_name,
            'profile': self.profile,
            'is_approximate': self.is_approximate,
            'overall_status': self.overall_status,
            'disassembly_order': list(self.disassembly_order),
            'pieces': [
                {
                    'piece_name': pr.piece_name,
                    'status': pr.status,
                    'pull_direction': vec(pr.pull_direction),
                    'travel_dist': round(pr.travel_dist, 2),
                    'removal_order': pr.removal_order,
                    'collision_partner': pr.collision_partner,
                    'collision_point': vec(pr.collision_point),
                    'collision_dist': round(pr.collision_dist, 2),
                    'collision_pct': round(pr.collision_pct, 1),
                    'detail_en': pr.detail_en,
                    'detail_tr': pr.detail_tr,
                }
                for pr in self.pieces
            ],
            'product_extraction': {
                'status': self.product_extraction.status,
                'extract_direction': vec(self.product_extraction.extract_direction),
                'travel_dist': round(self.product_extraction.travel_dist, 2),
                'tested_against': list(self.product_extraction.tested_against),
                'collision_partner': self.product_extraction.collision_partner,
                'collision_point': vec(self.product_extraction.collision_point),
                'collision_dist': round(self.product_extraction.collision_dist, 2),
                'detail_en': self.product_extraction.detail_en,
                'detail_tr': self.product_extraction.detail_tr,
            } if self.product_extraction is not None else None,
            'hardware_issues': [
                {
                    'category': hi.category,
                    'severity': hi.severity,
                    'location': vec(hi.location),
                    'detail_en': hi.detail_en,
                    'detail_tr': hi.detail_tr,
                }
                for hi in self.hardware_issues
            ],
            'suggestions': [
                {
                    'kind': s.kind,
                    'target_piece': s.target_piece,
                    'point': vec(s.point),
                    'normal': vec(s.normal),
                    'detail_en': s.detail_en,
                    'detail_tr': s.detail_tr,
                }
                for s in self.suggestions
            ],
            'summary_en': self.summary_en,
            'summary_tr': self.summary_tr,
        }


def profile_tolerances(props):
    """Return (piece_tol, product_tol, profile_id) based on props.manufacturing_profile."""
    prof = getattr(props, "manufacturing_profile", 'RIGID_MULTI_PART')
    max_stretch = float(getattr(props, "silicone_max_stretch", 3.0))

    if prof == 'FLEXIBLE_SILICONE':
        t = ce.ProfileTolerance(contact_tol=0.10, safe_clearance=0.25, max_stretch=max_stretch,
                                is_flexible=True, is_approximate=True)
        return t, t, prof
    if prof == 'CUT_SILICONE':
        t = ce.ProfileTolerance(contact_tol=0.10, safe_clearance=0.25, max_stretch=max_stretch * 1.4,
                                is_flexible=True, is_approximate=True)
        return t, t, prof
    if prof == 'REINFORCED_MOLD':
        rigid = ce.ProfileTolerance(contact_tol=0.08, safe_clearance=0.35, max_stretch=0.0,
                                    is_flexible=False, is_approximate=False)
        flex = ce.ProfileTolerance(contact_tol=0.10, safe_clearance=0.25, max_stretch=max_stretch,
                                   is_flexible=True, is_approximate=True)
        return rigid, flex, prof
    # RIGID_TWO_PART or RIGID_MULTI_PART
    rigid = ce.ProfileTolerance(contact_tol=0.08, safe_clearance=0.35, max_stretch=0.0,
                                is_flexible=False, is_approximate=False)
    return rigid, rigid, prof


def _assembled_collider(obj, name=None):
    """Build a MeshCollider at the piece's closed/assembled world position (undoing explode shift in memory)."""
    col = ce.MeshCollider(obj, name=name)
    shift = obj.get("easymold_explode_shift")
    if shift is not None and len(shift) == 3 and any(abs(c) > 1e-6 for c in shift):
        s = Vector(shift)
        import numpy as np
        from mathutils.bvhtree import BVHTree
        s_np = np.array((s.x, s.y, s.z), dtype=np.float64)
        col.co = col.co - s_np
        col.sample_co = col.sample_co - s_np
        col.bmin = col.bmin - s
        col.bmax = col.bmax - s
        col.center = col.center - s
        if len(col.tris_list):
            col.bvh = BVHTree.FromPolygons(col.co.tolist(), col.tris_list)
    return col


def _fibonacci_sphere_dirs(n: int = 36) -> list:
    """Deterministic uniform unit vectors on the full 3D sphere (golden-angle spiral)."""
    golden = math.pi * (3.0 - math.sqrt(5.0))
    out = []
    for i in range(n):
        z = 1.0 - (2.0 * (i + 0.5) / float(n))
        r = math.sqrt(max(0.0, 1.0 - z * z))
        th = golden * i
        out.append(Vector((r * math.cos(th), r * math.sin(th), z)).normalized())
    return out


_FIB_SPHERE_DIRS = _fibonacci_sphere_dirs(36)


def _candidate_directions(piece_col: ce.MeshCollider, master_col: ce.MeshCollider):
    """Ordered 52+ candidate rigid-body pull directions (cardinal + diagonals + Fibonacci sphere, v3.9.0)."""
    out = (piece_col.center - master_col.center)
    if out.length > 1e-4:
        out_n = out.normalized()
        card = sorted(_CARDINAL_DIRS, key=lambda d: -d.dot(out_n))
        diag1 = sorted(_EDGE_DIAG_DIRS, key=lambda d: -d.dot(out_n))
        diag2 = sorted(_CORNER_DIAG_DIRS, key=lambda d: -d.dot(out_n))
        fib = sorted(_FIB_SPHERE_DIRS, key=lambda d: -d.dot(out_n))
        raw = [out_n] + card + diag1[:8] + diag2[:4] + fib
    else:
        raw = list(_CARDINAL_DIRS) + list(_EDGE_DIAG_DIRS) + list(_FIB_SPHERE_DIRS)
    # Deduplicate within ~6 degrees while preserving priority order (fast early exit on clean molds)
    dirs = []
    for d in raw:
        if not any(d.dot(u) > 0.994 for u in dirs):
            dirs.append(d)
    return dirs


def _dir_label(d: Vector):
    parts = []
    for c, ax in zip((d.x, d.y, d.z), ('X', 'Y', 'Z')):
        if abs(c) > 0.25:
            parts.append(f"{'+' if c > 0 else '-'}{ax}")
    return "".join(parts) or "+Z"


def _evaluate_piece_pull(piece_col: ce.MeshCollider, master_col: ce.MeshCollider,
                         other_cols: list, directions: list, travel: float,
                         tol: ce.ProfileTolerance):
    """Test candidate single rigid-body pull directions for `piece_col`.

    Returns (best_status, best_dir, worst_collision_result).
    """
    best = None  # (rank, status, d, res)  rank: 0=PASS, 1=WARNING, 2=FAIL

    for d_idx, d in enumerate(directions):
        # 1. Must clear the product (master)
        res_m = ce.check_swept_path(piece_col, master_col, d, travel, tol)
        if res_m.state == ce.COLLISION:
            cand = (2, FAIL, d, res_m)
            if best is None or (cand[0] == best[0] and res_m.collision_dist > best[3].collision_dist):
                best = cand
            continue

        # 2. Must clear all other remaining mold pieces
        worst_other = res_m
        blocked = False
        for other in other_cols:
            res_o = ce.check_swept_path(piece_col, other, d, travel, tol)
            if res_o.state == ce.COLLISION:
                blocked = True
                cand = (2, FAIL, d, res_o)
                if best is None or (cand[0] == best[0] and res_o.collision_dist > best[3].collision_dist):
                    best = cand
                break
            if res_o.state == ce.CONTACT and worst_other.state == ce.SAFE:
                worst_other = res_o

        if blocked:
            continue

        if worst_other.state == ce.SAFE and not tol.is_approximate:
            # Immediate clean rigid PASS on highest-priority direction!
            return PASS, d, worst_other

        # CONTACT or approximate silicone stretch -> WARNING
        cand = (1, WARNING, d, worst_other)
        if best is None or cand[0] < best[0]:
            best = cand
            if d_idx < 6 and worst_other.state == ce.SAFE:
                # Approximate silicone SAFE on cardinal axis is as good as it gets
                return WARNING, d, worst_other

    if best is None:
        return FAIL, directions[0], ce.CollisionResult(ce.COLLISION, master_col.name, travel_dist=travel)
    return best[1], best[2], best[3]


def _simulate_product_extraction(master_col: ce.MeshCollider, remaining_cols: list,
                                 all_piece_cols: list, travel: float,
                                 prod_tol: ce.ProfileTolerance) -> ProductExtractionResult:
    """Separate simulation: can the cast product itself be extracted cleanly?

    - If any mold pieces remained locked, test product extraction against all locked pieces.
    - If all mold pieces were removed, test whether the product can exit the final holding piece
      (the last piece in disassembly order, where the product rests before being lifted out).
    """
    obstacles = remaining_cols if remaining_cols else (all_piece_cols[-1:] if all_piece_cols else [])
    names = [c.name for c in obstacles]
    if not obstacles:
        return ProductExtractionResult(
            status=PASS if not prod_tol.is_approximate else WARNING,
            extract_direction=Vector((0, 0, 1)),
            travel_dist=travel,
            tested_against=[],
            detail_en="Product is completely free once all mold pieces open",
            detail_tr="Tüm kalıp parçaları açıldığında ürün tamamen serbesttir",
        )

    # Prefer +Z (lift up), then other cardinals, then diagonals
    dirs = [Vector((0, 0, 1)), Vector((0, 0, -1)),
            Vector((1, 0, 0)), Vector((-1, 0, 0)),
            Vector((0, 1, 0)), Vector((0, -1, 0))] + _EDGE_DIAG_DIRS[:6]

    status, best_d, res = _evaluate_piece_pull(master_col, obstacles[0], obstacles[1:], dirs, travel, prod_tol)
    dl = _dir_label(best_d)
    if status == PASS:
        en = f"Product extracts cleanly along {dl} ({travel:.0f} mm)"
        tr = f"Ürün {dl} yönünde ({travel:.0f} mm) güvenle çıkar"
    elif status == WARNING:
        if prod_tol.is_approximate:
            en = f"Approx. flexible extraction along {dl} ({res.detail}; not FEA)"
            tr = f"Yaklaşık esnek çıkarma ({dl}): {res.detail} (kesin FEA değil)"
        else:
            en = f"Product extracts along {dl} with tight sliding contact ({res.partner_name})"
            tr = f"Ürün {dl} yönünde sıkı sürtünmeyle çıkar ({res.partner_name})"
    else:
        en = f"Product TRAPPED against {res.partner_name} at {res.collision_dist:.1f} mm ({res.progress_pct:.0f}%)"
        tr = f"Ürün {res.partner_name} parçasına {res.collision_dist:.1f} mm'de (%{res.progress_pct:.0f}) takılıyor!"

    return ProductExtractionResult(
        status=status,
        extract_direction=best_d,
        travel_dist=travel,
        tested_against=names,
        collision_partner=res.partner_name if status != PASS else "",
        collision_point=res.collision_point,
        collision_dist=res.collision_dist,
        collision_pct=res.progress_pct,
        detail_en=en,
        detail_tr=tr,
    )


def _generate_suggestions(piece_results: list, prod_res: ProductExtractionResult,
                          profile: str, master_col: ce.MeshCollider):
    """Produce non-destructive auto-fix suggestions (for Stage 3) without modifying geometry."""
    suggestions = []
    for pr in piece_results:
        if pr.status != FAIL:
            continue
        pt = pr.collision_point if pr.collision_point is not None else master_col.center.copy()
        d = pr.pull_direction
        # Suggest a cut plane perpendicular to the pull direction (or angled 45°) through the lock point
        ref = Vector((0, 0, 1)) if abs(d.z) < 0.8 else Vector((1, 0, 0))
        cut_n = (d + ref * 0.5).normalized()
        suggestions.append(FixSuggestion(
            kind='CUT_PLANE',
            target_piece=pr.piece_name,
            point=pt.copy(),
            normal=cut_n,
            detail_en=f"Slice '{pr.piece_name}' near ({pt.x:.1f}, {pt.y:.1f}, {pt.z:.1f}) along {_dir_label(cut_n)} to free lock",
            detail_tr=f"Kilidi açmak için '{pr.piece_name}' parçasını ({pt.x:.1f}, {pt.y:.1f}, {pt.z:.1f}) noktasından {_dir_label(cut_n)} yönünde kesin",
        ))
        if profile in ('FLEXIBLE_SILICONE', 'CUT_SILICONE'):
            suggestions.append(FixSuggestion(
                kind='SILICONE_CUT_LINE',
                target_piece=pr.piece_name,
                point=pt.copy(),
                normal=cut_n,
                detail_en=f"Add a silicone release slit from ({pt.x:.1f}, {pt.y:.1f}, {pt.z:.1f}) to outer wall",
                detail_tr=f"Silikon kalıpta ({pt.x:.1f}, {pt.y:.1f}, {pt.z:.1f}) bölgesinden dış yüzeye kesme hattı ekleyin",
            ))
        else:
            suggestions.append(FixSuggestion(
                kind='SUBDIVIDE',
                target_piece=pr.piece_name,
                point=pt.copy(),
                detail_en=f"Subdivide '{pr.piece_name}' into smaller sub-pieces or switch to Flexible Silicone profile",
                detail_tr=f"'{pr.piece_name}' parçasını daha küçük alt parçalara bölün veya Esnek Silikon profilini seçin",
            ))

    if prod_res is not None and prod_res.status == FAIL:
        pt = prod_res.collision_point if prod_res.collision_point is not None else master_col.center.copy()
        suggestions.append(FixSuggestion(
            kind='CUT_PLANE',
            target_piece=prod_res.collision_partner or "Mold",
            point=pt.copy(),
            normal=Vector((1, 0, 0)),
            detail_en=f"Product trapped in '{prod_res.collision_partner}': add a split plane through ({pt.x:.1f}, {pt.y:.1f}, {pt.z:.1f})",
            detail_tr=f"Ürün '{prod_res.collision_partner}' içinde sıkışıyor: ({pt.x:.1f}, {pt.y:.1f}, {pt.z:.1f}) noktasından kesim ekleyin",
        ))
    return suggestions


# Module-level store of latest simulation reports (source_name -> DemoldReport)
_DEMOLD_REPORTS = {}


def get_demold_report(source):
    if source is None:
        return None
    return _DEMOLD_REPORTS.get(source.name)


def clear_demold_reports():
    _DEMOLD_REPORTS.clear()


def run_demold_simulation(source, props, result_coll=None, hardware_issues=None) -> DemoldReport:
    """Run full Stage 2 rigid-body demolding, piece-piece collision, and separate product extraction simulation.

    Works on the generated mold collection (`result_coll`) without modifying any Blender object.
    """
    from . import export, utils

    if result_coll is None:
        result_coll = utils.find_result(source)
    if result_coll is None:
        raise utils.MoldError("Generate the mold first before running demolding simulation")

    piece_tol, prod_tol, prof_id = profile_tolerances(props)

    bpy.context.view_layer.update()

    # Identify the cast product sitting INSIDE the closed mold cavity:
    # - In DIRECT molds, "_Silicone (preview)" is the exact oriented/repaired cast part inside the cavity
    #   (whereas "_Master" is moved off to the side by _finish_result for visual reference!).
    # - In SILICONE_* molds, `source` sits inside the mold (unless auto-oriented; fallback to preview/source).
    if props.mold_type == 'DIRECT':
        master_obj = next(
            (o for o in result_coll.objects if o.type == 'MESH' and "(preview)" in o.name),
            source,
        )
    else:
        master_obj = source

    printable_objs = export.printable(result_coll, include_master=False)
    if not printable_objs:
        from . import auto_mold_orchestrator as amo
        printable_objs = amo.get_group_pieces(result_coll)
    if not printable_objs:
        raise utils.MoldError("No printable mold pieces found in the result collection")

    master_col = _assembled_collider(master_obj, name=source.name)
    piece_cols = [_assembled_collider(o) for o in printable_objs]
    travel = max(max(master_col.size), max((max(c.size) for c in piece_cols), default=10.0)) + 8.0

    # Iterative disassembly sequence solver (rigid body per piece)
    remaining = list(piece_cols)
    removed_order = []
    piece_results = []

    while remaining:
        picked = None  # (status_rank, idx, status, pull_dir, res)
        for idx, pcol in enumerate(remaining):
            others = [o for j, o in enumerate(remaining) if j != idx]
            dirs = _candidate_directions(pcol, master_col)
            st, d, res = _evaluate_piece_pull(pcol, master_col, others, dirs, travel, piece_tol)
            if st != FAIL:
                rank = 0 if st == PASS else 1
                if picked is None or rank < picked[0]:
                    picked = (rank, idx, st, d, res)
                    if rank == 0:
                        break
        if picked is None:
            break
        _rank, idx, st, d, res = picked
        pcol = remaining.pop(idx)
        order_num = len(removed_order) + 1
        removed_order.append(pcol.name)
        dl = _dir_label(d)
        if st == PASS:
            en = f"Step {order_num}: pulls cleanly along {dl} ({travel:.0f} mm)"
            tr = f"Adım {order_num}: {dl} yönünde ({travel:.0f} mm) güvenle ayrılır"
        else:
            en = f"Step {order_num}: pulls along {dl} with warning ({res.detail})"
            tr = f"Adım {order_num}: {dl} yönünde uyarıyla ayrılır ({res.detail})"
        piece_results.append(PieceDemoldResult(
            piece_name=pcol.name,
            status=st,
            pull_direction=d,
            travel_dist=travel,
            removal_order=order_num,
            collision_partner=res.partner_name if st != PASS else "",
            collision_point=res.collision_point,
            collision_dist=res.collision_dist,
            collision_pct=res.progress_pct,
            penetration_est=res.penetration_est,
            detail_en=en,
            detail_tr=tr,
        ))

    # Any piece still in `remaining` is LOCKED (FAIL)
    for pcol in remaining:
        others = [o for o in remaining if o is not pcol]
        dirs = _candidate_directions(pcol, master_col)
        st, d, res = _evaluate_piece_pull(pcol, master_col, others, dirs, travel, piece_tol)
        dl = _dir_label(d)
        piece_results.append(PieceDemoldResult(
            piece_name=pcol.name,
            status=FAIL,
            pull_direction=d,
            travel_dist=travel,
            removal_order=0,
            collision_partner=res.partner_name,
            collision_point=res.collision_point,
            collision_dist=res.collision_dist,
            collision_pct=res.progress_pct,
            penetration_est=res.penetration_est,
            detail_en=f"LOCKED along {dl}: collides with '{res.partner_name}' at {res.collision_dist:.1f} mm ({res.progress_pct:.0f}%)",
            detail_tr=f"KİLİTLİ ({dl}): '{res.partner_name}' ile {res.collision_dist:.1f} mm'de (%{res.progress_pct:.0f}) çarpışıyor",
        ))

    # Separate product extraction simulation!
    ordered_cols = [next(c for c in piece_cols if c.name == nm) for nm in removed_order]
    prod_res = _simulate_product_extraction(master_col, remaining, ordered_cols, travel, prod_tol)

    hw_issues = list(hardware_issues or [])
    suggestions = _generate_suggestions(piece_results, prod_res, prof_id, master_col)

    # Strict overall status: NEVER return PASS if anything failed or is approximate!
    has_fail = (any(pr.status == FAIL for pr in piece_results)
                or prod_res.status == FAIL
                or any(h.severity == FAIL for h in hw_issues))
    has_warn = (any(pr.status == WARNING for pr in piece_results)
                or prod_res.status == WARNING
                or any(h.severity == WARNING for h in hw_issues)
                or piece_tol.is_approximate or prod_tol.is_approximate)

    if has_fail:
        overall = FAIL
    elif has_warn:
        overall = WARNING
    else:
        overall = PASS

    n_ok = sum(1 for pr in piece_results if pr.status == PASS)
    n_warn = sum(1 for pr in piece_results if pr.status == WARNING)
    n_fail = sum(1 for pr in piece_results if pr.status == FAIL)

    summary_en = (f"{overall}: {n_ok} PASS, {n_warn} WARN, {n_fail} FAIL | "
                  f"Product extraction: {prod_res.status}")
    summary_tr = (f"{overall}: {n_ok} GEÇTİ, {n_warn} UYARI, {n_fail} BAŞARISIZ | "
                  f"Ürün çıkarma: {prod_res.status}")

    report = DemoldReport(
        source_name=source.name,
        profile=prof_id,
        is_approximate=piece_tol.is_approximate or prod_tol.is_approximate,
        overall_status=overall,
        pieces=piece_results,
        disassembly_order=removed_order,
        product_extraction=prod_res,
        hardware_issues=hw_issues,
        suggestions=suggestions,
        summary_en=summary_en,
        summary_tr=summary_tr,
    )
    _DEMOLD_REPORTS[source.name] = report
    return report
