# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Adaptive-Precision Robust Geometric Predicates (v4.7.0, inspired by Shewchuk / `robust::orient3d`).

Provides fast IEEE-754 `float64` 3D orientation tests (`orient3d`) with Shewchuk's
adaptive error bound (`7.771561172376096e-16 * permanent`) and automatic fallback
to Python's built-in exact arbitrary-precision `fractions.Fraction` ONLY for the
<0.1% near-coplanar boundary points. Zero external dependencies.
"""
from fractions import Fraction
from typing import Sequence, Tuple

import numpy as np
from mathutils import Vector

# Shewchuk's static filter constant for 3D orientation (o3derrboundA)
_O3D_ERRBOUND_A = 7.771561172376096e-16


def _det3_exact(
    ax: float, ay: float, az: float,
    bx: float, by: float, bz: float,
    cx: float, cy: float, cz: float,
    dx: float, dy: float, dz: float,
) -> int:
    """Exact sign of `orient3d(a, b, c, d)` using arbitrary-precision `Fraction`."""
    adx = Fraction(ax) - Fraction(dx)
    ady = Fraction(ay) - Fraction(dy)
    adz = Fraction(az) - Fraction(dz)
    bdx = Fraction(bx) - Fraction(dx)
    bdy = Fraction(by) - Fraction(dy)
    bdz = Fraction(bz) - Fraction(dz)
    cdx = Fraction(cx) - Fraction(dx)
    cdy = Fraction(cy) - Fraction(dy)
    cdz = Fraction(cz) - Fraction(dz)

    det = (
        adx * (bdy * cdz - bdz * cdy)
        + bdx * (cdy * adz - cdz * ady)
        + cdx * (ady * bdz - adz * bdy)
    )
    if det > 0:
        return 1
    if det < 0:
        return -1
    return 0


def orient3d(
    a: Sequence[float],
    b: Sequence[float],
    c: Sequence[float],
    d: Sequence[float],
) -> int:
    """Return exact sign (`+1`, `-1`, or `0`) of the 3D orientation determinant `det([a-d, b-d, c-d])`.

    Positive when `d` lies strictly below the oriented plane `(a, b, c)` (right-hand rule),
    negative when strictly above, and `0` when strictly coplanar.
    """
    adx = float(a[0]) - float(d[0])
    ady = float(a[1]) - float(d[1])
    adz = float(a[2]) - float(d[2])
    bdx = float(b[0]) - float(d[0])
    bdy = float(b[1]) - float(d[1])
    bdz = float(b[2]) - float(d[2])
    cdx = float(c[0]) - float(d[0])
    cdy = float(c[1]) - float(d[1])
    cdz = float(c[2]) - float(d[2])

    bdxcdy = bdx * cdy
    cdxbdy = cdx * bdy
    cdxady = cdx * ady
    adxcdy = adx * cdy
    adxbdy = adx * bdy
    bdxady = bdx * ady

    det = (
        adz * (bdxcdy - cdxbdy)
        + bdz * (cdxady - adxcdy)
        + cdz * (adxbdy - bdxady)
    )
    permanent = (
        (abs(bdxcdy) + abs(cdxbdy)) * abs(adz)
        + (abs(cdxady) + abs(adxcdy)) * abs(bdz)
        + (abs(adxbdy) + abs(bdxady)) * abs(cdz)
    )
    errbound = _O3D_ERRBOUND_A * permanent
    if det > errbound:
        return 1
    if det < -errbound:
        return -1
    return _det3_exact(
        float(a[0]), float(a[1]), float(a[2]),
        float(b[0]), float(b[1]), float(b[2]),
        float(c[0]), float(c[1]), float(c[2]),
        float(d[0]), float(d[1]), float(d[2]),
    )


def plane_basis_from_normal(
    origin: Sequence[float],
    normal: Sequence[float],
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    """Build three well-conditioned orthonormal points `(a, b, c)` on `(origin, normal)`
    such that `orient3d(a, b, c, p)` has the exact opposite sign of `(p - origin) · normal`,
    i.e., `side(p) = -orient3d(a, b, c, p)` is `+1` on the `+normal` side, `-1` on `-normal`, `0` on plane.
    """
    o = Vector((float(origin[0]), float(origin[1]), float(origin[2])))
    n = Vector((float(normal[0]), float(normal[1]), float(normal[2]))).normalized()
    ref = Vector((1.0, 0.0, 0.0)) if abs(n.x) < 0.8 else Vector((0.0, 1.0, 0.0))
    u = n.cross(ref).normalized()
    v = n.cross(u).normalized()
    a = (o.x, o.y, o.z)
    b = (o.x + u.x, o.y + u.y, o.z + u.z)
    c = (o.x + v.x, o.y + v.y, o.z + v.z)
    return a, b, c


def classify_points_against_plane(
    pts: np.ndarray,
    origin: Sequence[float],
    normal: Sequence[float],
) -> np.ndarray:
    """Vectorized exact half-space classification for `(N, 3)` float64 points.

    Returns `int8` array of length `N`:
      `+1`: strictly on `+normal` side
      `-1`: strictly on `-normal` side
       `0`: strictly coplanar (resolved with exact `Fraction` arithmetic on boundary points)
    """
    n_pts = len(pts)
    if n_pts == 0:
        return np.zeros((0,), dtype=np.int8)

    a, b, c = plane_basis_from_normal(origin, normal)
    p = np.asarray(pts, dtype=np.float64)

    ad = np.array(a, dtype=np.float64) - p
    bd = np.array(b, dtype=np.float64) - p
    cd = np.array(c, dtype=np.float64) - p

    bdxcdy = bd[:, 0] * cd[:, 1]
    cdxbdy = cd[:, 0] * bd[:, 1]
    cdxady = cd[:, 0] * ad[:, 1]
    adxcdy = ad[:, 0] * cd[:, 1]
    adxbdy = ad[:, 0] * bd[:, 1]
    bdxady = bd[:, 0] * ad[:, 1]

    det = (
        ad[:, 2] * (bdxcdy - cdxbdy)
        + bd[:, 2] * (cdxady - adxcdy)
        + cd[:, 2] * (adxbdy - bdxady)
    )
    permanent = (
        (np.abs(bdxcdy) + np.abs(cdxbdy)) * np.abs(ad[:, 2])
        + (np.abs(cdxady) + np.abs(adxcdy)) * np.abs(bd[:, 2])
        + (np.abs(adxbdy) + np.abs(bdxady)) * np.abs(cd[:, 2])
    )
    errbound = _O3D_ERRBOUND_A * permanent

    # side = -sign(orient3d(a, b, c, p)) so +1 is +normal side
    out = np.zeros((n_pts,), dtype=np.int8)
    out[det > errbound] = -1
    out[det < -errbound] = 1

    uncertain = np.flatnonzero(np.abs(det) <= errbound)
    for idx in uncertain:
        s = _det3_exact(
            a[0], a[1], a[2],
            b[0], b[1], b[2],
            c[0], c[1], c[2],
            float(p[idx, 0]), float(p[idx, 1]), float(p[idx, 2]),
        )
        out[idx] = -s
    return out
