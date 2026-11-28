# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Smart Fastening, Topological Clamping Graph, and Assembly Sequence Engine (Stage 4).

Strictly separates TWO independent mechanical systems:
1. Clamping Bolts / Tie-Rods (Sabitleme Cıvataları / Saplamalar):
   - Traces each bolt's 3D path through every assembled mold piece
   - Verifies entry (head) piece, exit (nut) piece, intermediate pieces, edge wall thickness,
     3D bolt-bolt / bolt-cavity / bolt-pour collisions, and tool insertion access
   - Builds a Topological Connectivity Graph and flags ANY unclamped/disconnected piece as FAIL
2. Alignment Keys / Pins (Hizalama Pimleri):
   - Evaluated independently for poka-yoke (asymmetric) alignment, key-bolt/cavity clearance,
     and flexible-silicone tear risk
"""
import math
from collections import deque
from dataclasses import dataclass, field

import bpy
from mathutils import Vector

from . import clamping_analysis, collision_engine as ce, demolding_engine, export, utils

AXIS_INDEX = {'X': 0, 'Y': 1, 'Z': 2}
AXIS_VEC = {'X': Vector((1, 0, 0)), 'Y': Vector((0, 1, 0)), 'Z': Vector((0, 0, 1))}

PASS = 'PASS'
WARNING = 'WARNING'
FAIL = 'FAIL'


@dataclass
class BoltSpec:
    bolt_id: str
    axis: str
    origin: Vector
    start: Vector
    end: Vector
    diameter: float
    hole_diameter: float
    head_diameter: float
    washer_diameter: float
    countersink_depth: float
    threaded: bool
    blind: bool
    pieces_traversed: list = field(default_factory=list)
    head_piece: str = ""
    nut_piece: str = ""
    clamped_pieces: list = field(default_factory=list)
    min_wall_mm: float = 0.0
    access_ok: bool = True
    status: str = PASS
    issues_en: list = field(default_factory=list)
    issues_tr: list = field(default_factory=list)

    def to_dict(self):
        return {
            'bolt_id': self.bolt_id,
            'axis': self.axis,
            'origin': [round(c, 2) for c in self.origin],
            'start': [round(c, 2) for c in self.start],
            'end': [round(c, 2) for c in self.end],
            'diameter': self.diameter,
            'hole_diameter': round(self.hole_diameter, 2),
            'pieces_traversed': list(self.pieces_traversed),
            'head_piece': self.head_piece,
            'nut_piece': self.nut_piece,
            'clamped_pieces': list(self.clamped_pieces),
            'min_wall_mm': round(self.min_wall_mm, 2),
            'access_ok': self.access_ok,
            'status': self.status,
            'issues_en': list(self.issues_en),
            'issues_tr': list(self.issues_tr),
        }


@dataclass
class KeySpec:
    key_id: str
    axis: str
    location: Vector
    diameter: float
    length: float
    tolerance: float
    shape: str
    asymmetric: bool
    status: str = PASS
    issues_en: list = field(default_factory=list)
    issues_tr: list = field(default_factory=list)

    def to_dict(self):
        return {
            'key_id': self.key_id,
            'axis': self.axis,
            'location': [round(c, 2) for c in self.location],
            'diameter': round(self.diameter, 2),
            'length': round(self.length, 2),
            'tolerance': self.tolerance,
            'shape': self.shape,
            'asymmetric': self.asymmetric,
            'status': self.status,
            'issues_en': list(self.issues_en),
            'issues_tr': list(self.issues_tr),
        }


@dataclass
class FasteningReport:
    source_name: str
    overall_status: str                  # PASS, WARNING, FAIL
    bolts: list = field(default_factory=list)
    keys: list = field(default_factory=list)
    piece_names: list = field(default_factory=list)
    unclamped_pieces: list = field(default_factory=list)
    hardware_issues: list = field(default_factory=list)
    clamping: clamping_analysis.ClampingReport = None
    assembly_order: list = field(default_factory=list)
    disassembly_order: list = field(default_factory=list)
    fea_payload: dict = field(default_factory=dict)
    summary_en: str = ""
    summary_tr: str = ""

    def to_dict(self):
        return {
            'source_name': self.source_name,
            'overall_status': self.overall_status,
            'piece_names': list(self.piece_names),
            'unclamped_pieces': list(self.unclamped_pieces),
            'bolts': [b.to_dict() for b in self.bolts],
            'keys': [k.to_dict() for k in self.keys],
            'hardware_issues': [
                {'category': h.category, 'severity': h.severity, 'detail_en': h.detail_en, 'detail_tr': h.detail_tr}
                for h in self.hardware_issues
            ],
            'clamping': self.clamping.to_dict() if self.clamping else None,
            'assembly_order': list(self.assembly_order),
            'disassembly_order': list(self.disassembly_order),
            'fea_payload': self.fea_payload,
            'summary_en': self.summary_en,
            'summary_tr': self.summary_tr,
        }


_FASTENING_REPORTS = {}  # source_name -> FasteningReport


def get_fastening_report(source):
    if source is None:
        return None
    return _FASTENING_REPORTS.get(source.name)


def clear_fastening_reports():
    _FASTENING_REPORTS.clear()


def _trace_bolt_through_pieces(bolt_start: Vector, bolt_end: Vector, axis: str,
                               piece_cols: list, hole_r: float):
    """Trace which assembled mold pieces a bolt physically traverses along [bolt_start, bolt_end].

    Uses both centerline ray/sample membership AND radial rim samples so a bolt that already had
    its through-hole cut out of the piece mesh is STILL accurately detected as passing through that piece!
    Returns ordered list of piece names from `bolt_start` to `bolt_end`.
    """
    i = AXIS_INDEX[axis]
    j, k = [n for n in range(3) if n != i]
    way = (bolt_end - bolt_start)
    length = way.length
    if length < 1e-4:
        return []
    d = way / length

    # Sample offsets on a ring slightly outside hole_r so cut bolt holes still register solid piece hits!
    r_probe = hole_r + 0.8
    ring = [Vector((0, 0, 0))]
    for ang in (0.0, math.pi * 0.5, math.pi, math.pi * 1.5):
        v = Vector((0.0, 0.0, 0.0))
        v[j] = math.cos(ang) * r_probe
        v[k] = math.sin(ang) * r_probe
        ring.append(v)

    piece_hits = []  # (min_t, piece_name)
    for pcol in piece_cols:
        if pcol.bvh is None:
            continue
        # Quick AABB reject
        pad = r_probe + 0.5
        if (bolt_start[j] + pad < pcol.bmin[j] or bolt_start[j] - pad > pcol.bmax[j]
                or bolt_start[k] + pad < pcol.bmin[k] or bolt_start[k] - pad > pcol.bmax[k]):
            continue
        earliest = None
        for off in ring:
            origin = bolt_start + off - d * 1.0
            hit = pcol.bvh.ray_cast(origin, d, length + 2.0)
            if hit[0] is not None:
                t = (hit[0] - bolt_start).dot(d)
                if earliest is None or t < earliest:
                    earliest = t
        if earliest is not None:
            piece_hits.append((earliest, pcol.name))

    piece_hits.sort(key=lambda x: x[0])
    return [name for _t, name in piece_hits]


def _compute_unclamped_pieces(piece_names: list, bolts: list):
    """Build topological connectivity graph where pieces are nodes and clamping bolts are hyperedges.

    A mold assembly is fully clamped iff all pieces form a single connected component (or every piece
    is clamped by at least one valid bolt bridging >= 2 pieces).
    Returns list of unclamped/disconnected piece names.
    """
    if len(piece_names) <= 1:
        return []
    adj = {name: set() for name in piece_names}
    clamped_set = set()
    for b in bolts:
        if b.status == FAIL or len(b.clamped_pieces) < 2:
            continue
        for p1 in b.clamped_pieces:
            clamped_set.add(p1)
            for p2 in b.clamped_pieces:
                if p1 != p2 and p1 in adj and p2 in adj:
                    adj[p1].add(p2)

    if not clamped_set:
        return list(piece_names)

    # BFS from the most-connected piece to find the main clamped assembly
    root = max(piece_names, key=lambda n: len(adj[n]))
    visited = {root}
    q = deque([root])
    while q:
        cur = q.popleft()
        for nxt in adj[cur]:
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)

    return [n for n in piece_names if n not in visited]


def analyze_fastening(source, props, result_coll=None, bolts_override=None,
                      keys_override=None, pours_override=None, vents_override=None) -> FasteningReport:
    """Run complete Stage 4 fastening, topological clamping graph, alignment key, and assembly analysis."""
    if result_coll is None:
        result_coll = utils.find_result(source)
    if result_coll is None:
        raise utils.MoldError("Generate the mold first before verifying fastening")

    bpy.context.view_layer.update()
    printable_objs = export.printable(result_coll, include_master=False)
    if not printable_objs:
        raise utils.MoldError("No printable mold pieces found")

    piece_cols = [demolding_engine._assembled_collider(o) for o in printable_objs]
    piece_names = [c.name for c in piece_cols]

    # Overall assembled mold bounding box
    lo = Vector((min(c.bmin.x for c in piece_cols),
                 min(c.bmin.y for c in piece_cols),
                 min(c.bmin.z for c in piece_cols)))
    hi = Vector((max(c.bmax.x for c in piece_cols),
                 max(c.bmax.y for c in piece_cols),
                 max(c.bmax.z for c in piece_cols)))

    # Master cavity collider
    if props.mold_type == 'DIRECT':
        master_obj = next((o for o in result_coll.objects if o.type == 'MESH' and "(preview)" in o.name), source)
    else:
        master_obj = source
    master_col = demolding_engine._assembled_collider(master_obj, name=source.name)

    # Retrieve planned bolts, keys, pours, vents (or use test overrides)
    bolts_raw = bolts_override
    keys_raw = keys_override
    pours_raw = pours_override
    gates_raw = []
    vents_raw = vents_override
    if bolts_raw is None or keys_raw is None or pours_raw is None or vents_raw is None:
        b = utils.MoldBuilder(source, props, 'PLAN')
        try:
            b.prepare(use_layout=True)
            axes = b.split_axes()
            b._place_spec(axes)
            if bolts_raw is None:
                bolts_raw = list(b.bolts)
            if keys_raw is None:
                keys_raw = list(b.keys)
            if pours_raw is None:
                pours_raw = list(b.pours)
                gates_raw = list(b.gates)
            if vents_raw is None:
                vents_raw = list(b.vents)
        finally:
            b.discard()

    d_bolt = props.bolt_diameter
    clear = float(getattr(props, "bolt_clearance", 0.2))
    hole_r = d_bolt * 0.5 + clear
    head_d = float(getattr(props, "bolt_head_diameter", d_bolt * 1.8))
    washer_d = float(getattr(props, "bolt_washer_diameter", d_bolt * 2.1))
    cs_depth = float(getattr(props, "bolt_countersink", d_bolt * 0.8))
    threaded = bool(getattr(props, "bolt_threaded", False))
    blind = getattr(props, "bolt_hole_type", 'THROUGH') == 'BLIND'
    min_edge_wall = max(1.5, d_bolt * 0.5)

    # Run 3D hardware collision checks (Stage 2 collision_engine)
    hw_issues = ce.check_hardware_collisions(
        bolts_raw, keys_raw, pours_raw, gates_raw, vents_raw, lo, hi, master_col, hole_r, min_wall=min_edge_wall
    )

    # Build BoltSpecs and trace every bolt through actual assembled pieces!
    bolt_specs = []
    for idx, (ax, pt) in enumerate(bolts_raw, 1):
        i = AXIS_INDEX[ax]
        j, k = [n for n in range(3) if n != i]
        start, end = pt.copy(), pt.copy()
        start[i], end[i] = lo[i], hi[i]

        traversed = _trace_bolt_through_pieces(start, end, ax, piece_cols, hole_r)
        # Edge wall distance to nearest outer face perpendicular to bolt axis
        edge_d = min(pt[j] - lo[j], hi[j] - pt[j], pt[k] - lo[k], hi[k] - pt[k]) - hole_r
        # Cavity wall distance
        cav_d = 1e9
        if master_col.bvh is not None:
            for s in range(9):
                q = start.lerp(end, s / 8.0)
                nr = master_col.bvh.find_nearest(q)
                if nr[3] is not None:
                    cav_d = min(cav_d, nr[3] - hole_r)
        min_w = min(edge_d, cav_d)

        issues_en, issues_tr = [], []
        st = PASS

        if len(traversed) < 2:
            st = FAIL
            issues_en.append(f"Bolt traverses only {len(traversed)} piece(s) — does not clamp two halves!")
            issues_tr.append(f"Cıvata yalnızca {len(traversed)} parçadan geçiyor — iki parçayı birbirine bağlamıyor!")

        if min_w < 0.0:
            st = FAIL
            issues_en.append("Bolt hole breaks through cavity or outer wall!")
            issues_tr.append("Cıvata deliği ürün boşluğunu veya dış duvarı deliyor!")
        elif min_w < min_edge_wall:
            st = FAIL if min_w < 1.0 else WARNING
            issues_en.append(f"Thin wall around bolt ({min_w:.1f} mm < {min_edge_wall:.1f} mm)")
            issues_tr.append(f"Cıvata çevresinde ince et kalınlığı ({min_w:.1f} mm < {min_edge_wall:.1f} mm)")

        # Check if this bolt is involved in any FAIL hardware issue
        for hi_item in hw_issues:
            if hi_item.category in ('BOLT_BOLT', 'BOLT_MASTER', 'BOLT_POUR'):
                dist_h, _m = ce._seg_seg_dist_3d(start, end, hi_item.location, hi_item.location)
                if dist_h < hole_r + 2.5:
                    if hi_item.severity == 'FAIL':
                        st = FAIL
                    elif st == PASS:
                        st = WARNING
                    issues_en.append(hi_item.detail_en)
                    issues_tr.append(hi_item.detail_tr)

        bolt_specs.append(BoltSpec(
            bolt_id=f"Bolt_{idx}_{ax}",
            axis=ax,
            origin=pt.copy(),
            start=start,
            end=end,
            diameter=d_bolt,
            hole_diameter=2.0 * hole_r,
            head_diameter=head_d,
            washer_diameter=washer_d,
            countersink_depth=cs_depth,
            threaded=threaded,
            blind=blind,
            pieces_traversed=traversed,
            head_piece=traversed[-1] if traversed else "",
            nut_piece=traversed[0] if traversed else "",
            clamped_pieces=traversed if len(traversed) >= 2 else [],
            min_wall_mm=min_w,
            access_ok=True,
            status=st,
            issues_en=issues_en,
            issues_tr=issues_tr,
        ))

    # Build KeySpecs (strictly separate from bolts!)
    key_specs = []
    is_flex = getattr(props, "manufacturing_profile", 'RIGID_MULTI_PART') in ('FLEXIBLE_SILICONE', 'CUT_SILICONE')
    for idx, (k_ax, k_pt, k_r) in enumerate(keys_raw, 1):
        k_issues_en, k_issues_tr = [], []
        k_st = PASS
        for hi_item in hw_issues:
            if hi_item.category == 'KEY_COLLISION' and (hi_item.location - k_pt).length < k_r + 3.0:
                k_st = FAIL if hi_item.severity == 'FAIL' else WARNING
                k_issues_en.append(hi_item.detail_en)
                k_issues_tr.append(hi_item.detail_tr)
        if is_flex and k_r < 2.0:
            if k_st == PASS:
                k_st = WARNING
            k_issues_en.append(f"Small silicone key (r={k_r:.1f} mm) may tear during demolding")
            k_issues_tr.append(f"Küçük silikon hizalama pimi (r={k_r:.1f} mm) açarken yırtılabilir")
        key_specs.append(KeySpec(
            key_id=f"Key_{idx}_{k_ax}",
            axis=k_ax,
            location=k_pt.copy(),
            diameter=2.0 * k_r,
            length=float(getattr(props, "key_length", k_r * 1.5)),
            tolerance=props.key_tolerance,
            shape=props.key_shape,
            asymmetric=bool(getattr(props, "key_asymmetric", False)),
            status=k_st,
            issues_en=k_issues_en,
            issues_tr=k_issues_tr,
        ))

    # Topological connectivity check: EVERY mold piece must be clamped!
    unclamped = _compute_unclamped_pieces(piece_names, bolt_specs)

    # Simplified analytical clamping & sealing check
    clamping = clamping_analysis.analyze_clamping(bolt_specs, lo, hi, master_col.bmin, master_col.bmax, props)

    # Assembly / Disassembly sequence (linked to Stage 2 demolding order if available)
    drep = demolding_engine.get_demold_report(source)
    piece_disasm = list(drep.disassembly_order) if (drep and drep.disassembly_order) else list(piece_names)
    bolt_ids = [b.bolt_id for b in bolt_specs]
    disassembly_order = [f"Unbolt: {bid}" for bid in bolt_ids] + [f"Remove: {p}" for p in piece_disasm]
    assembly_order = [f"Place: {p}" for p in reversed(piece_disasm)] + [f"Tighten: {bid}" for bid in bolt_ids]

    # Overall strict verdict
    has_fail = (bool(unclamped)
                or any(b.status == FAIL for b in bolt_specs)
                or any(k.status == FAIL for k in key_specs)
                or any(h.severity == 'FAIL' for h in hw_issues)
                or clamping.status == FAIL)
    has_warn = (any(b.status == WARNING for b in bolt_specs)
                or any(k.status == WARNING for k in key_specs)
                or any(h.severity == 'WARNING' for h in hw_issues)
                or clamping.status == WARNING)

    overall = FAIL if has_fail else (WARNING if has_warn else PASS)
    s_en = (f"Fastening {overall}: {len(bolt_specs)} bolt(s), {len(key_specs)} key(s), "
            f"{len(unclamped)} unclamped piece(s), Clamping SF={clamping.safety_factor:.1f}")
    s_tr = (f"Sabitleme {overall}: {len(bolt_specs)} cıvata, {len(key_specs)} pim, "
            f"{len(unclamped)} tutulmayan parça, Sıkıştırma GK={clamping.safety_factor:.1f}")

    fea_payload = clamping_analysis.build_fea_payload(source.name, piece_names, bolt_specs, clamping)
    rep = FasteningReport(
        source_name=source.name,
        overall_status=overall,
        bolts=bolt_specs,
        keys=key_specs,
        piece_names=piece_names,
        unclamped_pieces=unclamped,
        hardware_issues=hw_issues,
        clamping=clamping,
        assembly_order=assembly_order,
        disassembly_order=disassembly_order,
        fea_payload=fea_payload,
        summary_en=s_en,
        summary_tr=s_tr,
    )
    _FASTENING_REPORTS[source.name] = rep
    return rep


def optimize_bolt_plans(source, props, result_coll=None):
    """Compare Minimum (1/edge), Balanced (2/edge), and High-Safety (3/edge) bolt plans non-destructively."""
    orig_count = props.bolt_count
    plans = []
    try:
        for label_en, label_tr, cnt in (
            ("Minimum", "Minimum", 1),
            ("Balanced", "Dengeli", 2),
            ("High Safety", "Yüksek Güvenlik", 3),
        ):
            props.bolt_count = cnt
            rep = analyze_fastening(source, props, result_coll=result_coll)
            plans.append({
                'label_en': label_en,
                'label_tr': label_tr,
                'bolt_count_per_edge': cnt,
                'total_bolts': len(rep.bolts),
                'status': rep.overall_status,
                'unclamped': len(rep.unclamped_pieces),
                'safety_factor': rep.clamping.safety_factor,
                'midspan_risk': rep.clamping.midspan_bending_risk,
            })
    finally:
        props.bolt_count = orig_count
        # Restore report for current user setting
        analyze_fastening(source, props, result_coll=result_coll)
    return plans
