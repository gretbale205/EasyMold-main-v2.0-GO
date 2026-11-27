# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Multi-Directional Air Venting & Blind-Pocket Verification Engine (Stage 6).

Improvements over legacy +Z-only `air_traps`:
1. Supports ANY fill direction `fill_dir` (not hardcoded to +Z).
2. Evaluates multiple candidate exit directions (+fill_dir, ±X, ±Y, +Z, angled) to find
   a clear, unobstructed path out of the mold block.
3. Explicitly verifies that every vent channel physically reaches outside air;
   any blind / blocked vent that terminates inside solid material is marked FAIL!
4. Reports surface mark coordinates on the product.
"""
from dataclasses import dataclass, field

import numpy as np
from mathutils import Vector

from . import collision_engine as ce, material_profiles


@dataclass
class VentChannelSpec:
    vent_id: str
    origin: Vector                       # point on product surface (leaves mark here)
    exit_point: Vector                   # point on outer mold boundary (None if blocked/blind)
    direction: Vector                    # unit vent exit direction
    radius_mm: float
    length_mm: float
    reaches_outside: bool
    status: str                          # PASS, WARNING, FAIL
    detail_en: str = ""
    detail_tr: str = ""

    def to_dict(self):
        return {
            'vent_id': self.vent_id,
            'origin': [round(c, 2) for c in self.origin],
            'exit_point': [round(c, 2) for c in self.exit_point] if self.exit_point else None,
            'direction': [round(c, 3) for c in self.direction],
            'radius_mm': round(self.radius_mm, 2),
            'length_mm': round(self.length_mm, 2),
            'reaches_outside': self.reaches_outside,
            'status': self.status,
            'detail_en': self.detail_en,
            'detail_tr': self.detail_tr,
        }


@dataclass
class VentingReport:
    status: str                          # PASS, WARNING, FAIL
    fill_direction: Vector
    traps_detected: int
    vents: list = field(default_factory=list)
    blind_vents: int = 0
    warnings_en: list = field(default_factory=list)
    warnings_tr: list = field(default_factory=list)

    def to_dict(self):
        return {
            'status': self.status,
            'fill_direction': [round(c, 3) for c in self.fill_direction],
            'traps_detected': self.traps_detected,
            'blind_vents': self.blind_vents,
            'vents': [v.to_dict() for v in self.vents],
            'warnings_en': list(self.warnings_en),
            'warnings_tr': list(self.warnings_tr),
        }


_VENTING_REPORTS = {}


def get_venting_report(source):
    return _VENTING_REPORTS.get(source.name) if source is not None else None


def clear_venting_reports():
    _VENTING_REPORTS.clear()


def find_multidir_air_traps(master_col: ce.MeshCollider, fill_dir: Vector, merge_radius: float = 4.0):
    """Find local maxima along arbitrary `fill_dir` where air gets trapped during filling."""
    mesh = master_col.obj.data
    n_v = len(master_col.co)
    if n_v == 0:
        return []
    fdir = fill_dir.normalized()
    f_np = np.array((fdir.x, fdir.y, fdir.z), dtype=np.float64)
    h = master_col.co @ f_np

    edges = np.empty(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)

    is_max = np.ones(n_v, dtype=bool)
    ha, hb = h[edges[:, 0]], h[edges[:, 1]]
    is_max[edges[ha < hb - 1e-6, 0]] = False
    is_max[edges[hb < ha - 1e-6, 1]] = False

    facing = master_col.vnormals @ f_np
    cands = np.nonzero(is_max & (facing > 0.25))[0]
    cands = cands[np.argsort(-h[cands])]

    kept = []
    for idx in cands:
        p = Vector(master_col.co[idx])
        if all((p - q).length > merge_radius for q in kept):
            kept.append(p)
            if len(kept) >= 16:
                break
    return kept


def _ray_box_exit(origin: Vector, d: Vector, lo: Vector, hi: Vector):
    """Compute distance `t > 0` where ray `(origin, d)` exits the AABB `[lo, hi]`."""
    t_exit = 1e9
    for i in range(3):
        if abs(d[i]) > 1e-8:
            bound = hi[i] if d[i] > 0 else lo[i]
            t = (bound - origin[i]) / d[i]
            if t > 0.0:
                t_exit = min(t_exit, t)
    return t_exit if t_exit < 1e8 else None


def verify_vent_reaches_outside(origin: Vector, direction: Vector, radius: float,
                                master_col: ce.MeshCollider, lo: Vector, hi: Vector,
                                vent_id="Vent"):
    """Verify a vent channel exits the outer mold wall cleanly without re-entering the product."""
    d = direction.normalized()
    t_exit = _ray_box_exit(origin, d, lo, hi)
    if t_exit is None or t_exit <= 0.1:
        return VentChannelSpec(
            vent_id=vent_id, origin=origin.copy(), exit_point=None, direction=d,
            radius_mm=radius, length_mm=0.0, reaches_outside=False, status='FAIL',
            detail_en="Blind vent: does not reach outer mold surface!",
            detail_tr="Kör hava kanalı: kalıp dış yüzeyine ulaşmıyor!",
        )

    # Check if the vent ray hits the product itself on the way out (blocked!)
    if master_col.bvh is not None:
        hit = master_col.bvh.ray_cast(origin + d * 0.25, d, t_exit - 0.1)
        if hit[0] is not None:
            return VentChannelSpec(
                vent_id=vent_id, origin=origin.copy(), exit_point=None, direction=d,
                radius_mm=radius, length_mm=float(hit[3]), reaches_outside=False, status='FAIL',
                detail_en=f"Blocked vent: hits product again at {hit[3]:.1f} mm before exiting mold!",
                detail_tr=f"Tıkalı hava kanalı: dışarı çıkmadan {hit[3]:.1f} mm'de tekrar ürüne çarpıyor!",
            )

    exit_pt = origin + d * t_exit
    return VentChannelSpec(
        vent_id=vent_id, origin=origin.copy(), exit_point=exit_pt, direction=d,
        radius_mm=radius, length_mm=float(t_exit), reaches_outside=True, status='PASS',
        detail_en=f"Exits cleanly ({t_exit:.1f} mm) — mark at ({origin.x:.1f}, {origin.y:.1f}, {origin.z:.1f})",
        detail_tr=f"Dışarı temiz çıkıyor ({t_exit:.1f} mm) — iz: ({origin.x:.1f}, {origin.y:.1f}, {origin.z:.1f})",
    )


def analyze_venting(source, props, fill_dir=None, custom_vents=None) -> VentingReport:
    """Detect multi-directional air traps and plan/verify clear exit vents."""
    cast_prof = material_profiles.get_active_cast_profile(props)
    master_col = ce.MeshCollider(source)
    m = props.margin if props.mold_type == 'DIRECT' else (props.silicone_thickness + props.wall_thickness)
    lo = master_col.bmin - Vector((m, m, m))
    hi = master_col.bmax + Vector((m, m, m))

    fdir = (fill_dir.normalized() if fill_dir is not None else Vector((0.0, 0.0, 1.0)))
    vent_r = max(float(props.vent_radius), 0.4)
    traps = find_multidir_air_traps(master_col, fdir, merge_radius=max(vent_r * 3.5, 4.0))

    # Candidate vent directions: primary fill direction first, then tilted & lateral directions
    cand_dirs = [
        fdir,
        (fdir + Vector((0.4, 0.0, 0.0))).normalized(),
        (fdir + Vector((-0.4, 0.0, 0.0))).normalized(),
        (fdir + Vector((0.0, 0.4, 0.0))).normalized(),
        (fdir + Vector((0.0, -0.4, 0.0))).normalized(),
        Vector((1, 0, 0)), Vector((-1, 0, 0)),
        Vector((0, 1, 0)), Vector((0, -1, 0)),
    ]

    vents = []
    if custom_vents is not None:
        # Verify user/test-supplied vents (origin, direction) directly!
        for idx, (orig, vdir) in enumerate(custom_vents, 1):
            vents.append(verify_vent_reaches_outside(orig, vdir, vent_r, master_col, lo, hi, f"Vent_{idx}"))
    else:
        limit = max(int(props.vent_count), 1) if props.use_sprues else 0
        for idx, pt in enumerate(traps[:limit], 1):
            best_v = None
            for d in cand_dirs:
                vspec = verify_vent_reaches_outside(pt, d, vent_r, master_col, lo, hi, f"Vent_{idx}")
                if vspec.reaches_outside:
                    best_v = vspec
                    break
                if best_v is None:
                    best_v = vspec
            if best_v is not None:
                vents.append(best_v)

    blind = sum(1 for v in vents if not v.reaches_outside)
    warns_en, warns_tr = [], []
    status = 'PASS'

    if blind > 0:
        status = 'FAIL'
        warns_en.append(f"{blind} air vent(s) are blind/blocked and do NOT reach outside air!")
        warns_tr.append(f"{blind} hava kanalı tıkalı/kör ve dışarıya açılmıyor!")
    elif len(traps) > len(vents) and cast_prof.vent_requirement in ('HIGH', 'MEDIUM'):
        status = 'WARNING'
        warns_en.append(f"{len(traps)} air traps detected, only {len(vents)} vent(s) assigned for {cast_prof.name_en}")
        warns_tr.append(f"{len(traps)} hava cebi tespit edildi, {cast_prof.name_tr} için yalnızca {len(vents)} kanal var")

    if vent_r < cast_prof.recommended_vent_r_mm * 0.7:
        if status == 'PASS':
            status = 'WARNING'
        warns_en.append(f"Vent radius ({vent_r:.1f} mm) is small for {cast_prof.name_en} (recommended >= {cast_prof.recommended_vent_r_mm:.1f} mm)")
        warns_tr.append(f"Hava kanalı yarıçapı ({vent_r:.1f} mm) {cast_prof.name_tr} için dar (önerilen >= {cast_prof.recommended_vent_r_mm:.1f} mm)")

    rep = VentingReport(
        status=status,
        fill_direction=fdir,
        traps_detected=len(traps),
        vents=vents,
        blind_vents=blind,
        warnings_en=warns_en,
        warnings_tr=warns_tr,
    )
    _VENTING_REPORTS[source.name] = rep
    return rep
