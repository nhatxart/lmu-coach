"""Line geometry (optimal line design 12/4/2026 §4): a line n(s) on a track
corridor's rows (car centre, metres, + = right of travel) as the 3D line the
ideal-lap solver drives, on a uniform arc-length grid of the line's OWN path.

Path P(s) = C(s) + n(s) R(s) (track_corridor.world_at), arc length sigma
along P. Horizontal curvature kappa_h (+ = left turn), height y from the
topography at (s, n), grade = dy/dsigma, vertical curvature kappa_v =
d2y/dsigma2, bank phi = the rise of the LEFT side (= -atan of the
topography's cross slope, which is + rising to the RIGHT). The specific force
the tyres must give (point mass, quasi-steady, g up), in the solver's units:
    gy = ks v^2 / g + gy0,  ks  = kappa_h cos(phi) + kappa_v sin(phi),  gy0 = sin(phi)
    gz = kv v^2 / g + gz0,  kv  = -kappa_h sin(phi) + kappa_v cos(phi), gz0 = cos(phi) - 1
(gy and gy0 times GY_SIGN, see there). ideal_solver adds gy0 / gz0 wherever it
forms its demand from ks / kv.

Design §11 R1: the recorded G Force Lat / Vert are KINEMATIC (mLocalAccel),
so ks v^2 / g is the part to compare with G Force Lat (V-G), and the input
maps (ideal_inputs) are fed ks v^2 / g only, never gy0.

No I/O. `corridor_from_centreline` builds an in-memory corridor (tests,
synthetic tracks) with track_corridor's keys and semantics.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .track_corridor import ROW_STEP_M, world_at
from .track_topography import _row_centres, cross_slope, lookup_height

# The solver's ks / gy sign against the geometric left-positive kappa_h:
# ks = GY_SIGN * (kappa_h cos(phi) + kappa_v sin(phi)), gy0 = GY_SIGN sin(phi).
# +1: the recorded G Force Lat (recorder.py: mLocalAccel.x / 9.81, rF2 local
# +x = left) is positive in a left turn, and line_of's ks = g G Force Lat / v^2
# has that sign. Pinned by test_line_geometry.test_ks_sign_matches_recorded on
# the synthetic ring (driven counter-clockwise: every corner a left-hander).
GY_SIGN = 1

# WHY a light Gaussian on kappa_h (sigma 3.5 m of path): the corridor's centre
# path carries centimetre noise row to row, and a curvature from three points
# 2 m apart turns 1 cm into ~0.005 1/m. 3.5 m is the standard deviation of
# line_of's 0.3 s box (15 samples at 50 Hz) at ~40 m/s (12 m / sqrt(12)), so
# the geometric ks is as sharp as the recorded one and no smoother: the
# optimiser (Task 6) moves the line by its curvature, so more would hide the
# very corners it shapes.
KAPPA_H_SIGMA_M = 3.5
# WHY ~25 m for grade and kappa_v: line_of smooths gz and the grade over 0.5 s
# (25 samples at 50 Hz), ~25 m at the speeds where vertical curvature matters
# (design §4 [Opus]); the topography rows are linear between 2 m rows, so their
# second difference is spiky without it.
VERT_SMOOTH_M = 25.0


def _smooth_periodic_ma(a: np.ndarray, n: int) -> np.ndarray:
    """Periodic moving average over n (odd) points."""
    if n <= 1:
        return np.asarray(a, float)
    h = n // 2
    return np.convolve(np.pad(np.asarray(a, float), h, mode="wrap"), np.ones(n) / n, mode="valid")


def _dperiodic(a: np.ndarray, d: float) -> np.ndarray:
    """Periodic central difference on a uniform grid of step d."""
    return (np.roll(a, -1) - np.roll(a, 1)) / (2.0 * d)


def corridor_from_centreline(x, z, w_left, w_right) -> dict:
    """A corridor layout (track_corridor's keys) from a closed centre polyline
    in world x/z (the closing segment from the last point back to the first is
    implied; a repeated first point is dropped) and half-widths (scalars or one
    per polyline point). Rows every ROW_STEP_M of the polyline's arc length;
    b = w (no kerb allowance), every edge "measured" (src 2), right of travel
    = (dz, -dx) (normal_sign +1), lateral_sign +1. For tests and Task 6."""
    x, z = np.asarray(x, float), np.asarray(z, float)
    if len(x) > 1 and x[0] == x[-1] and z[0] == z[-1]:
        x, z = x[:-1], z[:-1]
    m = len(x)
    wl = np.broadcast_to(np.asarray(w_left, float), (m,)).astype(float)
    wr = np.broadcast_to(np.asarray(w_right, float), (m,)).astype(float)
    xc, zc = np.append(x, x[0]), np.append(z, z[0])
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xc), np.diff(zc)))])
    L = float(cum[-1])
    N = int(math.ceil(L / ROW_STEP_M - 1e-9))
    c = _row_centres(L, N, ROW_STEP_M)
    rx, rz = np.interp(c, cum, xc), np.interp(c, cum, zc)
    rwl = np.interp(c, cum, np.append(wl, wl[0]))
    rwr = np.interp(c, cum, np.append(wr, wr[0]))
    head = np.arctan2(np.roll(rz, -1) - np.roll(rz, 1), np.roll(rx, -1) - np.roll(rx, 1))
    lst = lambda a: [float(v) for v in a]                       # noqa: E731
    f = [False] * N
    return {
        "schema": 1, "built": "in-memory", "length_m": L, "row_step_m": ROW_STEP_M, "rows": N,
        "x": lst(rx), "z": lst(rz), "heading": lst(head),
        "w_left": lst(rwl), "w_right": lst(rwr), "b_left": lst(rwl), "b_right": lst(rwr),
        "src_left": [2] * N, "src_right": [2] * N,
        "driven_left": [0.0] * N, "driven_right": [0.0] * N,
        "unstable": list(f), "unstable_left": list(f), "unstable_right": list(f),
        "n": [0] * N, "lateral_sign": {"value": 1},
        "normal_sign": {"value": 1, "spread_ratio": None},
        "coverage": {"both": 1.0, "left_only": 0.0, "right_only": 0.0, "none": 0.0},
        "sources": {"files": 0, "laps": 0, "survey_files": 0},
    }


def _menger(px: np.ndarray, pz: np.ndarray) -> np.ndarray:
    """Signed curvature of a closed polyline at each vertex: 1 / radius of the
    circle through it and its two neighbours, + turning towards (-dz, dx).
    WHY the three-point circle, not second differences: the corridor's last
    row may be short (non-uniform spacing at the wrap) and the path's step
    changes with n (2 m (1 - n kappa)); the circle is exact for any spacing."""
    ax, az = px - np.roll(px, 1), pz - np.roll(pz, 1)
    bx, bz = np.roll(px, -1) - px, np.roll(pz, -1) - pz
    cx, cz = np.roll(px, -1) - np.roll(px, 1), np.roll(pz, -1) - np.roll(pz, 1)
    den = np.hypot(ax, az) * np.hypot(bx, bz) * np.hypot(cx, cz)
    return 2.0 * (ax * bz - az * bx) / np.maximum(den, 1e-12)


def _turning_curvature(px: np.ndarray, pz: np.ndarray) -> np.ndarray:
    """Signed curvature of a closed polyline at each vertex as its HEADING
    CHANGE over arc length: the turning angle between the segments into and
    out of the vertex (wrapped to (-pi, pi]) divided by the mean of their
    lengths; + turning towards (-dz, dx), the sign of _menger.
    WHY not _menger (three-point circle, 2 sin(theta) / chord): equal for the
    few degrees a line turns per 2 m (a circle of radius 103 m: 1.6e-5
    relative), but it saturates for a sharp turn: 156 deg at one vertex reads
    as sin 156 = 0.41 of its 2.7 rad. The optimiser (optimal_line fix round
    4) found that and folded COTA's hairpins into zigzags the solver saw as
    28 deg of a 134 deg turn (114.5 s against 119.6). The heading change
    counts every degree, so the integral of kappa over the lap is the line's
    true total turn at any angle (optimal line fix round 5)."""
    dx, dz = np.roll(px, -1) - px, np.roll(pz, -1) - pz
    seg = np.hypot(dx, dz)
    h = np.arctan2(dz, dx)                                   # heading of segment r -> r + 1
    turn = np.angle(np.exp(1j * (h - np.roll(h, 1))))       # at vertex r: from segment r-1 to r
    return turn / np.maximum(0.5 * (seg + np.roll(seg, 1)), 1e-12)


def line_from_offsets(cor: dict, topo: dict | None, n, ds: float = 2.0) -> dict:
    """The solver line of n (one value per corridor row, + = right) on a
    uniform arc-length grid of its own path, periodic.

    Returns the solver keys s, ks, kv, grade, gy0, gz0, ds (ds = the path
    length / the number of points: ~`ds`, exact for the closed lap), plus
    lap_dist (corridor s per grid point, 0 at the first point, increasing,
    < length_m), n, x, z (world) per grid point, sigma_of_row (arc length of
    each corridor row along the path, from the point at s = 0), and
    kappa_h, kappa_v, phi, y (the geometry the solver keys are formed from).
    topo None: flat (grade, kappa_v, phi 0: kv = gy0 = gz0 = 0)."""
    L = float(cor["length_m"])
    N = int(cor["rows"])
    c = _row_centres(L, N, float(cor["row_step_m"]))
    n = np.asarray(n, float)
    if n.shape != (N,):
        raise ValueError(f"n must hold one value per corridor row ({N}), got shape {n.shape}")
    sgn = int(cor["normal_sign"]["value"])

    # path at the rows; seg[r] runs from row r to row r + 1 (the last closes it)
    px, pz = world_at(cor, c, n)
    seg = np.hypot(np.roll(px, -1) - px, np.roll(pz, -1) - pz)
    LP = float(seg.sum())
    sig = np.concatenate([[0.0], np.cumsum(seg[:-1])])
    # the path point at corridor s = 0 (= L) lies on the closing segment from
    # row N-1 (s = c[-1]) to row 0 (s = c[0] + L): sigma counts from there
    frac = (L - c[-1]) / (c[0] + L - c[-1])
    sigma_of_row = sig - (sig[-1] + frac * seg[-1] - LP)

    # horizontal curvature at the rows, left-positive in the corridor's own
    # handedness (left = -right = -sgn (hz, -hx)), lightly smoothed
    # PREVIOUSLY sgn * _menger(px, pz) (see _turning_curvature)
    kap = sgn * _turning_curvature(px, pz)
    step = LP / N
    kap = gaussian_filter1d(kap, KAPPA_H_SIGMA_M / step, mode="wrap")

    # uniform grid along the path
    M = max(int(round(LP / ds)), 8)
    dse = LP / M
    sg = np.arange(M) * dse
    # unwrapped row tables (one row each side) so interpolation across the
    # wrap stays monotonic in s
    xs = np.concatenate([[sigma_of_row[-1] - LP], sigma_of_row, [sigma_of_row[0] + LP]])
    ext = lambda a, off=0.0: np.concatenate([[a[-1] - off], a, [a[0] + off]])   # noqa: E731
    lap_dist = np.clip(np.interp(sg, xs, ext(c, L)), 0.0, np.nextafter(L, 0.0))
    ng = np.interp(sg, xs, ext(n))
    kh = np.interp(sg, xs, ext(kap))
    gxw, gzw = world_at(cor, lap_dist, ng)

    if topo is None:
        y = np.zeros(M)
        grade = np.zeros(M)
        kvert = np.zeros(M)
        phi = np.zeros(M)
    else:
        w = max(1, int(round(VERT_SMOOTH_M / dse)) | 1)       # odd
        y = lookup_height(topo, lap_dist, ng)
        grade = _smooth_periodic_ma(_dperiodic(y, dse), w)
        kvert = _smooth_periodic_ma(_dperiodic(grade, dse), w)
        phi = -np.arctan(cross_slope(topo, lap_dist, ng))

    cphi, sphi = np.cos(phi), np.sin(phi)
    ks = GY_SIGN * (kh * cphi + kvert * sphi)
    kv = -kh * sphi + kvert * cphi
    return dict(s=sg, ks=ks, kv=kv, grade=grade, gy0=GY_SIGN * sphi, gz0=cphi - 1.0, ds=dse,
                lap_dist=lap_dist, n=ng, x=gxw, z=gzw, sigma_of_row=sigma_of_row,
                kappa_h=kh, kappa_v=kvert, phi=phi, y=y)
