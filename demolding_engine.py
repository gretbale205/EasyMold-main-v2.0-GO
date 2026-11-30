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
import time
from dataclasses import dataclass, field

import bpy
from mathutils import Matrix, Vector

from . import collision_engine as ce

PASS = 'PASS'
WARNING = 'WARNING'
FAIL = 'FAIL'
INCONCLUSIVE = 'INCONCLUSIVE'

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
    status: str                          # PASS, WARNING, FAIL, INCONCLUSIVE
    pull_direction: Vector               # chosen or best-attempted unit pull vector
    travel_dist: float
    removal_order: int                   # 1..N if removable, 0 if locked
    collision_partner: str = ""
    collision_point: Vector = None
    collision_dist: float = 0.0
    collision_pct: float = 0.0
    penetration_est: float = 0.0
    directions_tested: int = 0
    search_confidence: str = "EXACT_CONFIRMED"  # EXACT_CONFIRMED / COARSE_TO_FINE_VERIFIED / BUDGET_BOUNDED_APPROX / INCONCLUSIVE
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
    overall_status: str                  # PASS, WARNING, FAIL, INCONCLUSIVE
    pieces: list = field(default_factory=list)            # list[PieceDemoldResult]
    disassembly_order: list = field(default_factory=list) # list[str]
    product_extraction: ProductExtractionResult = None
    hardware_issues: list = field(default_factory=list)   # list[ce.HardwareIssue]
    suggestions: list = field(default_factory=list)       # list[FixSuggestion]
    total_directions_tested: int = 0
    search_confidence: str = "EXACT_CONFIRMED"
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
            'total_directions_tested': int(self.total_directions_tested),
            'search_confidence': self.search_confidence,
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
                    'directions_tested': int(pr.directions_tested),
                    'search_confidence': pr.search_confidence,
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
    """Build a MeshCollider at the piece's closed/assembled world position (true_matrix_world undoes explode shift)."""
    return ce.MeshCollider(obj, name=name)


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
    """Ordered candidate rigid-body pull directions (stored hint + cardinal + diagonals + Fibonacci sphere)."""
    hint = []
    if getattr(piece_col, "obj", None) is not None:
        pd = piece_col.obj.get("easymold_pull_dir")
        if pd is not None and len(pd) == 3:
            hv = Vector((float(pd[0]), float(pd[1]), float(pd[2])))
            if hv.length > 1e-4:
                hint.append(hv.normalized())
    out = (piece_col.center - master_col.center)
    if out.length > 1e-4:
        out_n = out.normalized()
        card = sorted(_CARDINAL_DIRS, key=lambda d: -d.dot(out_n))
        diag1 = sorted(_EDGE_DIAG_DIRS, key=lambda d: -d.dot(out_n))
        diag2 = sorted(_CORNER_DIAG_DIRS, key=lambda d: -d.dot(out_n))
        fib = sorted(_FIB_SPHERE_DIRS, key=lambda d: -d.dot(out_n))
        raw = hint + [out_n] + card + diag1[:6] + diag2[:4] + fib[:16]
    else:
        raw = hint + list(_CARDINAL_DIRS) + list(_EDGE_DIAG_DIRS[:6]) + list(_FIB_SPHERE_DIRS[:16])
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


def _local_refinement_directions(seed_dir: Vector, existing: list) -> list:
    """v6.3.0: Generate fine cone perturbations (±12° and ±24°) around a promising coarse direction."""
    n = seed_dir.normalized()
    ref = Vector((1.0, 0.0, 0.0)) if abs(n.x) < 0.8 else Vector((0.0, 1.0, 0.0))
    u = n.cross(ref).normalized()
    v = n.cross(u).normalized()
    refined = []
    for deg, n_ring in ((12.0, 6), (24.0, 6)):
        ang = math.radians(deg)
        ca, sa = math.cos(ang), math.sin(ang)
        for k in range(n_ring):
            phi = (2.0 * math.pi * k) / float(n_ring)
            cand = (n * ca + (u * math.cos(phi) + v * math.sin(phi)) * sa).normalized()
            if not any(cand.dot(e) > 0.996 for e in existing) and not any(cand.dot(e) > 0.996 for e in refined):
                refined.append(cand)
    return refined


def _evaluate_piece_pull(piece_col: ce.MeshCollider, master_col: ce.MeshCollider,
                         other_cols: list, directions: list, travel: float,
                         tol: ce.ProfileTolerance,
                         *, max_piece_seconds: float = 2.0,
                         return_meta: bool = False):
    """v6.3.0 / v7.0.0: Coarse-to-Fine Budgeted Direction Search for single rigid-body pull.

    Stage 1 (Coarse): Evaluates prioritized cardinal/diagonal/Fibonacci directions under time budget.
    Stage 2 (Fine): If coarse search did not achieve a clean PASS, refines locally (±12°/±24°)
    around the most promising coarse directions within remaining time budget!
    Returns (status, dir, res) or (status, dir, res, dirs_tested, confidence) when `return_meta=True`.
    """
    best = None  # (rank, status, d, res)  rank: 0=PASS, 1=WARNING, 2=FAIL
    t0 = time.perf_counter()
    tested_dirs: list = []
    budget_hit = False

    def _test_one(d: Vector):
        nonlocal best
        tested_dirs.append(d)
        res_m = ce.check_swept_path(piece_col, master_col, d, travel, tol)
        if res_m.state == ce.COLLISION:
            cand = (2, FAIL, d, res_m)
            if best is None or (cand[0] == best[0] and res_m.collision_dist > best[3].collision_dist):
                best = cand
            return None

        worst_other = res_m
        for other in other_cols:
            if not piece_col.swept_aabb_overlaps(other, d, travel, pad=tol.safe_clearance):
                continue
            res_o = ce.check_swept_path(piece_col, other, d, travel, tol)
            if res_o.state == ce.COLLISION:
                cand = (2, FAIL, d, res_o)
                if best is None or (cand[0] == best[0] and res_o.collision_dist > best[3].collision_dist):
                    best = cand
                return None
            if res_o.state == ce.CONTACT and worst_other.state == ce.SAFE:
                worst_other = res_o

        if worst_other.state == ce.SAFE and not tol.is_approximate:
            return (PASS, d, worst_other)

        cand = (1, WARNING, d, worst_other)
        if best is None or cand[0] < best[0]:
            best = cand
            if len(tested_dirs) <= 6 and worst_other.state == ce.SAFE:
                return (WARNING, d, worst_other)
        return None

    # Stage 1: Coarse sphere scan (time-budgeted — replaces arbitrary max_dirs=14 cutoff!)
    coarse_budget_s = max(0.35, float(max_piece_seconds) * 0.65)
    for d_idx, d in enumerate(directions):
        if d_idx >= 12 and (time.perf_counter() - t0) > coarse_budget_s:
            budget_hit = True
            break
        hit = _test_one(d)
        if hit is not None:
            conf = "EXACT_CONFIRMED" if not tol.is_approximate else "APPROXIMATE_FLEX"
            return (*hit, len(tested_dirs), conf) if return_meta else hit
        if best is not None and best[0] == 1 and d_idx >= 11:
            conf = "COARSE_TO_FINE_VERIFIED" if not tol.is_approximate else "APPROXIMATE_FLEX"
            return (best[1], best[2], best[3], len(tested_dirs), conf) if return_meta else (best[1], best[2], best[3])

    # Stage 2: Fine local cone refinement around best coarse candidate (if budget allows)
    if best is not None and best[0] >= 1 and (time.perf_counter() - t0) < float(max_piece_seconds):
        fine_dirs = _local_refinement_directions(best[2], tested_dirs)
        for fd in fine_dirs:
            if (time.perf_counter() - t0) > float(max_piece_seconds):
                budget_hit = True
                break
            hit = _test_one(fd)
            if hit is not None:
                conf = "COARSE_TO_FINE_VERIFIED" if not tol.is_approximate else "APPROXIMATE_FLEX"
                return (*hit, len(tested_dirs), conf) if return_meta else hit

    if best is None:
        out_res = ce.CollisionResult(ce.COLLISION, master_col.name, travel_dist=travel)
        out = (INCONCLUSIVE if budget_hit else FAIL, directions[0], out_res)
        return (*out, len(tested_dirs), "INCONCLUSIVE" if budget_hit else "COARSE_TO_FINE_VERIFIED") if return_meta else out

    if best[0] == 2 and budget_hit and len(tested_dirs) < 16:
        # Honest reporting: budget stopped before exploring enough directions -> mark confidence BUDGET_BOUNDED_APPROX
        conf = "BUDGET_BOUNDED_APPROX"
    else:
        conf = "COARSE_TO_FINE_VERIFIED" if not tol.is_approximate else "APPROXIMATE_FLEX"
    return (best[1], best[2], best[3], len(tested_dirs), conf) if return_meta else (best[1], best[2], best[3])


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

    # Iterative disassembly sequence solver (rigid body per piece, coarse-to-fine budgeted)
    remaining = list(piece_cols)
    removed_order = []
    piece_results = []
    total_dirs_tested = 0
    per_piece_sec = 0.8 if len(piece_cols) > 35 else 2.2

    while remaining:
        picked = None  # (status_rank, idx, status, pull_dir, res, d_cnt, conf)
        for idx, pcol in enumerate(remaining):
            others = [o for j, o in enumerate(remaining) if j != idx]
            dirs = _candidate_directions(pcol, master_col)
            st, d, res, d_cnt, conf = _evaluate_piece_pull(
                pcol, master_col, others, dirs, travel, piece_tol,
                max_piece_seconds=per_piece_sec, return_meta=True,
            )
            total_dirs_tested += d_cnt
            if st not in (FAIL, INCONCLUSIVE):
                rank = 0 if st == PASS else 1
                if picked is None or rank < picked[0]:
                    picked = (rank, idx, st, d, res, d_cnt, conf)
                    if rank == 0:
                        break
        if picked is None:
            break
        _rank, idx, st, d, res, d_cnt, conf = picked
        pcol = remaining.pop(idx)
        order_num = len(removed_order) + 1
        removed_order.append(pcol.name)
        dl = _dir_label(d)
        if st == PASS:
            en = f"Step {order_num}: pulls cleanly along {dl} ({travel:.0f} mm, {d_cnt} dirs, {conf})"
            tr = f"Adım {order_num}: {dl} yönünde ({travel:.0f} mm, {d_cnt} yön) güvenle ayrılır"
        else:
            en = f"Step {order_num}: pulls along {dl} with warning ({res.detail}, {d_cnt} dirs)"
            tr = f"Adım {order_num}: {dl} yönünde uyarıyla ayrılır ({res.detail}, {d_cnt} yön)"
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
            directions_tested=d_cnt,
            search_confidence=conf,
            detail_en=en,
            detail_tr=tr,
        ))

    # Any piece still in `remaining` is LOCKED (FAIL or INCONCLUSIVE)
    for pcol in remaining:
        others = [o for o in remaining if o is not pcol]
        dirs = _candidate_directions(pcol, master_col)
        st, d, res, d_cnt, conf = _evaluate_piece_pull(
            pcol, master_col, others, dirs, travel, piece_tol,
            max_piece_seconds=per_piece_sec, return_meta=True,
        )
        total_dirs_tested += d_cnt
        dl = _dir_label(d)
        final_st = INCONCLUSIVE if st == INCONCLUSIVE else FAIL
        piece_results.append(PieceDemoldResult(
            piece_name=pcol.name,
            status=final_st,
            pull_direction=d,
            travel_dist=travel,
            removal_order=0,
            collision_partner=res.partner_name,
            collision_point=res.collision_point,
            collision_dist=res.collision_dist,
            collision_pct=res.progress_pct,
            penetration_est=res.penetration_est,
            directions_tested=d_cnt,
            search_confidence=conf,
            detail_en=f"LOCKED along {dl} ({d_cnt} dirs, {conf}): collides with '{res.partner_name}' at {res.collision_dist:.1f} mm ({res.progress_pct:.0f}%)",
            detail_tr=f"KİLİTLİ ({dl}, {d_cnt} yön): '{res.partner_name}' ile {res.collision_dist:.1f} mm'de (%{res.progress_pct:.0f}) çarpışıyor",
        ))

    # Separate product extraction simulation!
    ordered_cols = [next(c for c in piece_cols if c.name == nm) for nm in removed_order]
    prod_res = _simulate_product_extraction(master_col, remaining, ordered_cols, travel, prod_tol)

    hw_issues = list(hardware_issues or [])
    suggestions = _generate_suggestions(piece_results, prod_res, prof_id, master_col)

    # Strict overall status: NEVER return PASS if anything failed, is inconclusive, or is approximate!
    has_fail = (any(pr.status == FAIL for pr in piece_results)
                or prod_res.status == FAIL
                or any(h.severity == FAIL for h in hw_issues))
    has_inc = (any(pr.status == INCONCLUSIVE for pr in piece_results)
               or prod_res.status == INCONCLUSIVE)
    has_warn = (any(pr.status == WARNING for pr in piece_results)
                or prod_res.status == WARNING
                or any(h.severity == WARNING for h in hw_issues)
                or piece_tol.is_approximate or prod_tol.is_approximate)

    if has_fail:
        overall = FAIL
    elif has_inc:
        overall = INCONCLUSIVE
    elif has_warn:
        overall = WARNING
    else:
        overall = PASS

    confs = [pr.search_confidence for pr in piece_results]
    if "INCONCLUSIVE" in confs:
        overall_conf = "INCONCLUSIVE"
    elif "BUDGET_BOUNDED_APPROX" in confs:
        overall_conf = "BUDGET_BOUNDED_APPROX"
    elif "APPROXIMATE_FLEX" in confs:
        overall_conf = "APPROXIMATE_FLEX"
    elif "COARSE_TO_FINE_VERIFIED" in confs:
        overall_conf = "COARSE_TO_FINE_VERIFIED"
    else:
        overall_conf = "EXACT_CONFIRMED"

    n_ok = sum(1 for pr in piece_results if pr.status == PASS)
    n_warn = sum(1 for pr in piece_results if pr.status == WARNING)
    n_fail = sum(1 for pr in piece_results if pr.status in (FAIL, INCONCLUSIVE))

    summary_en = (f"{overall}: {n_ok} PASS, {n_warn} WARN, {n_fail} FAIL ({total_dirs_tested} dirs, {overall_conf}) | "
                  f"Product extraction: {prod_res.status}")
    summary_tr = (f"{overall}: {n_ok} GEÇTİ, {n_warn} UYARI, {n_fail} BAŞARISIZ ({total_dirs_tested} yön, {overall_conf}) | "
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
        total_directions_tested=total_dirs_tested,
        search_confidence=overall_conf,
        summary_en=summary_en,
        summary_tr=summary_tr,
    )
    _DEMOLD_REPORTS[source.name] = report
    return report
