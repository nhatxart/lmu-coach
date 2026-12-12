"""Optimal line, the optimiser (design 2026-12-04-optimal-line-design.md §5,
§11 R1 / R4 / R5). No I/O.

A line is n per corridor row (car centre, metres, + = right of travel) with
-b_left <= n <= b_right. Its lap time is the ideal lap's solver on the line's
own 3D geometry (line_geometry.line_from_offsets: ks, kv, grade and the bank
offsets gy0 / gz0, the physically right tyre demand of §11 R1) with the plain
model: mode "balanced", clamp=False, no measured-power offset p_off, no
v_clamp (§5: there is no measurement on a new line).

- min_curvature: start A, pure geometry (§5.1).
- optimise: minimum time from each start (§5.3), the best one wins (R4: the
  caller adds laps that beat the line as extra starts; Task 7's run_file).

Method (design §12 leaves it to the builder; measured in the task-6 report):
- Parameterisation: a periodic cubic B-spline on knots ~8 m apart in corners
  and up to 30 m on straights (from the start line's |curvature|).
  WHY a B-spline, not interpolation through the control points: its basis
  functions are >= 0 and sum to 1, so every row is a convex combination of
  the control points whose support covers it; with each control point boxed
  by the tightest row bounds over its support, every row is inside its own
  bounds by construction (no clipping, so the gradient stays exact). It is
  also C2, so the line has no curvature spikes at the control points.
- Objective: the solver's lap time on a FIXED number of grid points (the
  start's), plus lambda * sum (dkappa_h/dsigma)^2 dsigma (§5.3, the stand-in
  for the missing yaw inertia). WHY a fixed grid size: line_from_offsets
  rounds path length / 2 m to the number of points, and a change of that
  number is a small jump in the time that breaks the line search.
- Gradient: an ADJOINT through the solver's own binding chain instead of
  §5.3's windowed finite differences. In the solved profile every point's
  speed is set by exactly one thing: its corner limit vc, a forward
  (acceleration) step from the point before, or a backward (braking) step
  from the point after. That makes a forest whose roots are the corner-limit
  points; dT/dv is carried from the leaves to the roots in one pass, and the
  local derivatives (vc, drive / brake demand, power, drag against v, the
  lateral and the normal demand) are central differences of vectorised point
  functions. The geometry's derivative against each control point is a
  central difference of line_from_offsets (pure numpy, ~1 ms per call).
  WHY: profiled 12/6/2026, solve() costs ~0.1 ms per point (0.25 s on a 5 km
  lap); finite differences need one (windowed) re-solve per control point
  (~300 on a real track) per gradient, the adjoint costs about one solve.
  Every function value L-BFGS-B sees IS a full solve, so every accepted step
  is checked against the full solver; the result is the best line by
  lap_time() (the public grid) among the optima and the raw starts, so it is
  never slower than a start.
- Deterministic: no randomness anywhere; the optimiser is L-BFGS-B with
  fixed options.
- Fix round 4 (review D2, 12/7/2026): the descent runs per SECTOR (pieces
  between long straights, solved on open windows, _sectors /
  _WindowObjective) in worker processes, with full-lap rounds as the
  convergence check (_converge_many); lines turning > KINK_MAX_DEG at a row
  are refused (check_kinks); the converged starts are spliced sector by
  sector (_sector_splice).
- Budget (spec §11 R9, D2 revised by the user): default_budget_s =
  max(900 s, 162 s per km of layout), the 2 ms rule unchanged. Measured at
  af8f50f with the default settings on this PC (task-6 report, fix round 5;
  starts A = minimum curvature, B = centre line): COTA (5.5 km, 900 s) both
  starts converge (A 612 s, B 841 s), the splice re-convergence is stopped
  by the budget; Le Mans (13.6 km, now 2207 s) start A converges in 1246 s,
  the centre-line start B was still descending at the 40-round cap (run of
  2190 s). So D2 as revised holds for the minimum-curvature start; a start
  as far off as the centre line may still end at its caps. A run the budget
  or a cap stops returns its best line with `converged: False`.
"""
from __future__ import annotations

import math
import time as _time

import numpy as np
from scipy import sparse
from scipy.interpolate import BSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.optimize import lsq_linear, minimize
from scipy.sparse.linalg import spsolve

from . import ideal_solver as SV
from .ideal_car import FRONT, LAM_FLOOR, REAR
from .ideal_state import G
from .line_geometry import (GY_SIGN, KAPPA_H_SIGMA_M, VERT_SMOOTH_M, _menger, _turning_curvature,
                            line_from_offsets)
from .track_corridor import centre_at, world_at
from .track_topography import _row_centres, cross_slope, lookup_height

# 2 (12/10/2026, spec R11): grip capped at the car's shown lateral envelope
# 3 (12/10/2026, spec R12): the yaw-acceleration speed limit
OPTIMAL_LINE_VERSION = 3
MODE = "balanced"

# control-point layout (design §5.3 [Opus]: ~8 m in corners, up to ~30 m on straights)
CTRL_CORNER_M = 8.0
CTRL_STRAIGHT_M = 30.0
KAPPA_CORNER = 1.0 / 300.0       # |kappa| of the start line at or above which spacing is 8 m
KAPPA_STRAIGHT = 1.0 / 1500.0    # ... at or below which it is 30 m (log-blend between)
# WHY a 60 m max-filter on |kappa| before choosing the spacing: the line
# moves across the track BEFORE the corner (turn-in from the outside) and
# after it (the exit run to the edge), where the start line is still straight
CTRL_REACH_M = 60.0
KAPPA_LAYOUT_SIGMA_M = 5.0
CTRL_SLACK_M = 1.0               # control box beyond the loosest row bound of its support
# the row bounds as a smooth exterior penalty (s per m^2 per row past the
# bound pulled in by BOUND_MARGIN_M); stiff enough that the overshoot
# (~gradient / 2k) stays inside the margin. PREVIOUSLY 1.0 with clipped rows.
OVERSHOOT_S_PER_M2 = 1000.0
BOUND_MARGIN_M = 0.005
# kinks (fix round 4, check_kinks): a line turning more than KINK_MAX_DEG at a
# row is refused; the descent is kept away by a smooth penalty on the turning
# angle above KINK_PEN_DEG (s per rad^2 per row; 30 deg costs ~7 s per row)
KINK_MAX_DEG = 25.0
KINK_PEN_DEG = 15.0
KINK_S_PER_RAD2 = 100.0
# start fit (fix round 3): refine knots while the fit is slower than its line by more than
FIT_LOSS_S = 2e-3
FIT_RES_M = 0.01                 # rows missing the line by more than this mark their interval
FIT_REFINE_MAX = 4
TABLE_CHUNK = 512                # grid points per demand-table chunk (_ChunkedTables)
GRAD_THREADS = 1                 # threads for the gradient's geometry groups (1 = serial)
# apex probes (fix round 3, apex investigation proposal 2)
PROBE_KAPPA = 1.0 / 250.0       # a corner: the line's |curvature| peaks above this
PROBE_SEP_M = 60.0               # corners at least this far apart
PROBE_FIND_M = 60.0              # the apex is searched +- this around the peak
PROBE_HALF_M = 30.0              # the bound is moved over +- this around the apex
# wider by (one probe per corner whose apex is on the inside edge).
# PREVIOUSLY (2.0, 4.0), wider or tighter, every corner: Le Mans 10 probes 163 s
# (fix round 4 run 2, none faster); COTA did not fit at all (fix round 3). Fix
# (review round 4, D2): one depth, only apexes on the edge. 4 m because the 24
# deg bank case needs it (36.123 s at 4 m vs 36.317 at 2 m, fix round 3).
PROBE_D_M = (4.0,)
PROBE_ITERS = 400                # cap per probe stage (forced, then relaxed; 2 ms rule)
PROBE_SPLICE_M = 150.0           # a probe's line replaces the best line over +- this

# smoothness penalty (§5.3): lambda so that it adds this to the objective on
# the calibration start (B, the driven line, when given); design limit < 0.05 s
SMOOTH_TARGET_S = 0.02

# finite-difference steps
FD_N_M = 0.005                   # geometry: control point offset (m)
# how far a change of n reaches in line_from_offsets' output: kappa_h's
# Gaussian (3.5 m, truncated at 4 sigma = 14 m) or the two 25 m moving
# averages of grade and kappa_v (+-25 m), plus a row of interpolation
GEOM_REACH_M = 45.0
FD_V = 1e-3                      # point functions: speed (m/s)
FD_G = 1e-4                      # ... lateral / normal demand (g)
EDGE_BISECT = 40                 # 7.5 g / 2^40: exact to ~1e-11 g
VC_BISECT = 36                   # from a 0.02 m/s bracket
VC_BRACKET = 0.01
# candidates of a point's speed within this of it count as tied (blended);
# above the solver's own table interpolation error (~1-3e-3 m/s measured)
TIE_V = 4e-3
# points this close below their corner limit use the solver-consistent slopes (_adjoint)
NEAR_V = 0.03

# L-BFGS-B
LBFGS_MAXITER = 400
LBFGS_RESTARTS = 4               # a restart after an early stop (line-search failure on a kink)
MIN_GAIN_S = 1e-4                # a restart that gains less ends the descent
LBFGS_FTOL = 1e-9                # relative: ~1e-7 s on a 2-minute lap
SMOOTH_MAX_S = 0.05              # the penalty on the RESULT must stay below this (§5.3)
# iteration caps per stage (deterministic stop; the wall clock is a safety net)
TRIAGE_ITERS = 25
ITERS_FINE = 3000                # safety cap; COTA converges in ~1700 (fix round 1)
ROUNDS_MAX = 8                   # re-knotting rounds per stage
# CONVERGED = a re-knotting round gains less than this (s).
# PREVIOUSLY (fix round 1) 0.05 % of the lap (COTA 0.061 s), chosen so the run
# ended inside the budget: a limit fitted to a budget (review fix round 2).
# Fix: the 2 ms rule, made affordable by _FastCar and the overshoot penalty:
# COTA converges in 521 s (rounds 2.497, 0.134, 0.0025, -0.0011 s).
ROUND_MIN_GAIN_S = 2e-3

MINCURV_REG = 1e-4               # pull towards the previous iterate (straights are flat in kappa), 1/m^2
MINCURV_FD = 1e-3                # m, the Jacobian's central difference
MINCURV_GN_PER_ITER = 3          # Gauss-Newton steps per re-linearisation of the interface's `iters`


# ── Bounds ───────────────────────────────────────────────────────────────────

def _row_bounds(cor: dict) -> tuple[np.ndarray, np.ndarray]:
    """(lo, hi) per row: -b_left, b_right."""
    return -np.asarray(cor["b_left"], float), np.asarray(cor["b_right"], float)


def clip_to_bounds(cor: dict, n) -> tuple[np.ndarray, float]:
    """n clipped to [-b_left, b_right] per row, and the share of rows that were
    clipped by more than 0.1 m (design §11 R3, `clipped_share`)."""
    lo, hi = _row_bounds(cor)
    n = np.asarray(n, float)
    nc = np.minimum(np.maximum(n, lo), hi)
    return nc, float(np.mean(np.abs(nc - n) > 0.1))


# ── Start A: minimum curvature (§5.1) ────────────────────────────────────────

def _rows_s(cor: dict) -> np.ndarray:
    return _row_centres(float(cor["length_m"]), int(cor["rows"]), float(cor["row_step_m"]))


def _right_vectors(cor: dict, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit right-of-travel vector per row (world_at is affine in n)."""
    x0, z0 = world_at(cor, c, np.zeros(len(c)))
    x1, z1 = world_at(cor, c, np.ones(len(c)))
    return x1 - x0, z1 - z0


def min_curvature(cor: dict, n0=None, iters: int = 4) -> np.ndarray:
    """Start A (§5.1): n minimising sum kappa^2 over the rows, kappa the exact
    three-point (Menger) curvature of the path P = C + n R through the rows,
    box bounds, periodic. Each of `iters` re-linearisations is a Gauss-Newton
    step: kappa linearised in n (its exact tridiagonal Jacobian), the box QP
    min |kappa0 + J dn|^2 solved by _box_qp, then a backtracking line search
    on the true sum. Pure geometry: the start, never the answer.
    PREVIOUSLY (first draft) kappa was linearised as the second difference of
    P with the row spacing held fixed: that curvature grows with the radius
    (r dtheta^2 / h^2), so on a circle the "minimum" was the INSIDE edge
    (test_min_curvature_circle_constant_width, 12/6/2026). Fix: the true
    curvature, whose spacing moves with n.
    PREVIOUSLY scipy's lsq_linear (trf + lsmr, as §5.1 suggests): 365 s for
    the 926 rows of the test rectangle (12/6/2026). Fix: the box QP by a
    primal-dual active set on the sparse normal equations (< 1 s)."""
    N = int(cor["rows"])
    c = _rows_s(cor)
    lo, hi = _row_bounds(cor)
    n = np.zeros(N) if n0 is None else clip_to_bounds(cor, n0)[0]
    cx, cz = world_at(cor, c, np.zeros(N))
    rx, rz = _right_vectors(cor, c)
    r = np.arange(N)
    kap = lambda nn: _menger(cx + nn * rx, cz + nn * rz)     # noqa: E731
    eye = sparse.identity(N, format="csr")
    for _ in range(max(1, iters) * MINCURV_GN_PER_ITER):
        k0 = kap(n)
        # exact Jacobian, 3 colours: kappa_r depends on n_{r-1}, n_r, n_{r+1}
        # (rows past the last multiple of 3 get colours of their own, so no
        # two rows of a colour are neighbours across the wrap)
        rows, cols, vals = [], [], []
        Nm = N - N % 3
        for e in _mincurv_colours(N, Nm):
            d = (kap(n + MINCURV_FD * e) - kap(n - MINCURV_FD * e)) / (2 * MINCURV_FD)
            for off in (-1, 0, 1):
                src = (r + off) % N                            # the perturbed row next to r
                m = e[src] > 0
                rows.append(r[m]), cols.append(src[m]), vals.append(d[m])
        J = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(N, N))
        # WHY the small pull towards the current n: on a straight any linear n
        # has kappa 0, so the problem has flat directions there (it also damps
        # the Gauss-Newton step, Levenberg style)
        H = (J.T @ J + MINCURV_REG ** 2 * eye).tocsr()
        q = J.T @ (k0 - J @ n) - MINCURV_REG ** 2 * n
        step = _box_qp(H, q, lo, hi, n) - n
        f0 = float(k0 @ k0)
        t = 1.0
        while t > 1e-3:
            k1 = kap(n + t * step)
            if float(k1 @ k1) <= f0:
                break
            t *= 0.5
        else:
            break                                             # no descent: converged
        n = np.minimum(np.maximum(n + t * step, lo), hi)
    return n


def _mincurv_colours(N: int, Nm: int) -> list[np.ndarray]:
    r = np.arange(N)
    out = [((r % 3) == k) & (r < Nm) for k in range(3)]
    out += [r == j for j in range(Nm, N)]
    return [m.astype(float) for m in out if m.any()]


def _box_qp(H, q, lo, hi, x0, max_iter: int = 200) -> np.ndarray:
    """min 0.5 x'Hx + q'x subject to lo <= x <= hi, H sparse symmetric
    positive definite: primal-dual active set (a bound is active when the
    Newton-diagonal step x - g / H_ii would cross it), each step one sparse
    solve on the free variables; stops when the active sets repeat."""
    x = np.minimum(np.maximum(np.asarray(x0, float), lo), hi)
    Hd = np.maximum(H.diagonal(), 1e-30)
    act_lo = act_hi = None
    for _ in range(max_iter):
        y = x - (H @ x + q) / Hd
        new_lo = y <= lo
        new_hi = (y >= hi) & ~new_lo
        if act_lo is not None and np.array_equal(new_lo, act_lo) and np.array_equal(new_hi, act_hi):
            break
        act_lo, act_hi = new_lo, new_hi
        x = x.copy()
        x[act_lo], x[act_hi] = lo[act_lo], hi[act_hi]
        F = ~(act_lo | act_hi)
        if F.any():
            Hc = H.tocsc()
            HFF = Hc[F][:, F]
            rhs = -(q[F] + Hc[F][:, ~F] @ x[~F])
            x[F] = spsolve(HFF.tocsc(), rhs)
    return np.minimum(np.maximum(x, lo), hi)


# ── Lap time (the plain model) ───────────────────────────────────────────────

def _row_turns(px: np.ndarray, pz: np.ndarray) -> np.ndarray:
    """Turning angle (rad, signed) of the closed row polyline at each row."""
    h = np.arctan2(np.roll(pz, -1) - pz, np.roll(px, -1) - px)
    return np.angle(np.exp(1j * (h - np.roll(h, 1))))


def check_kinks(cor: dict, n) -> float:
    """The largest row turning angle (deg) of the line n; ValueError above
    KINK_MAX_DEG.
    WHY (fix round 4): line_from_offsets' curvature is the three-point
    (Menger) circle, 2 sin(theta) / chord: right for the few degrees a real
    line turns per 2 m row (every converged and driven-like line: <= 10.1
    deg), but it undercounts a sharp kink badly (theta 156 deg -> sin 0.41).
    On COTA the optimiser folded two hairpins into zigzags (69 rows > 20 deg,
    one 155.7 deg): the solver saw 28 deg of a 134 deg turn and the lap read
    114.52 s against 119.60 for the best clean line. Such a line is not a
    line a car can drive; like §11 R5 it is refused, never scored.
    Fix round 5: line_from_offsets now takes the curvature as heading change
    over arc length (exact at any angle), which removes the exploit at its
    root. This check STAYS as a validity check: a quasi-steady point mass
    through a 25 deg turn within one 2 m row is still not a drivable line
    (the curvature's 3.5 m smoothing spreads it into a radius the car could
    take), so such a line is refused rather than scored."""
    px, pz = world_at(cor, _rows_s(cor), np.asarray(n, float))
    worst = float(np.degrees(np.abs(_row_turns(px, pz)).max()))
    if worst > KINK_MAX_DEG:
        raise ValueError(f"line kinked: a row turns {worst:.1f} deg (> {KINK_MAX_DEG} deg; the "
                         "three-point curvature cannot represent it)")
    return worst


def lap_time(car, cor: dict, topo: dict | None, n) -> float:
    """The plain model's lap time (s) on the line n: line_from_offsets on its
    default 2 m grid, ideal_solver.solve(car, ln, "balanced", clamp=False);
    no p_off, no v_clamp (§5). ValueError for a kinked line (check_kinks)."""
    check_kinks(_arrays(cor), n)
    ln = line_from_offsets(_arrays(cor), _arrays(topo), np.asarray(n, float))
    # (the demand tables in cache-sized chunks: the same arrays, ~6x faster on
    # Le Mans; the car itself, not _FastCar)
    return float(SV.solve(car, ln, MODE, clamp=False, tables=_ChunkedTables(car, fast=False))["time"])


def _path_length(cor: dict, c: np.ndarray, n: np.ndarray) -> float:
    px, pz = world_at(cor, c, n)
    return float(np.hypot(np.roll(px, -1) - px, np.roll(pz, -1) - pz).sum())


def _line_fixed(cor: dict, topo: dict | None, c: np.ndarray, n: np.ndarray, M: int) -> dict:
    """line_from_offsets with exactly M grid points."""
    LP = _path_length(cor, c, n)
    ln = line_from_offsets(cor, topo, n, ds=LP / M)
    if len(ln["ks"]) != M:                                # float rounding at x.5: nudge
        ln = line_from_offsets(cor, topo, n, ds=LP / (M + 1e-9))
    return ln


def _smooth_term(ln: dict) -> float:
    """sum (dkappa_h/dsigma)^2 dsigma over the closed line (1/m^3 * m)."""
    k = ln["kappa_h"]
    return float(np.sum((np.roll(k, -1) - k) ** 2) / ln["ds"])


# ── Point functions (vectorised) and their derivatives ───────────────────────

def _edge_demand(car, v, gy, gz, up: bool) -> np.ndarray:
    """The strongest feasible drive (up) or braking demand (g) at (v, gy, gz),
    like ideal_solver.demand_tables' edge but bisected to ~1e-11 g at the
    exact state. No feasible seed among G_TRY: 0 (the solver's fallback)."""
    feas = np.stack([SV._feasible(car, MODE, v, g, gy, gz) for g in SV.G_TRY])
    ok = feas.any(0)
    gt = np.asarray(SV.G_TRY, float)[:, None]
    if up:
        seed, bound = np.where(feas, gt, -np.inf).max(0), SV.GX_MAX
    else:
        seed, bound = np.where(feas, gt, np.inf).min(0), SV.GX_MIN
    seed = np.where(ok, seed, 0.0)
    top = SV._feasible(car, MODE, v, np.full(v.shape, bound), gy, gz)
    lo, hi = seed.copy(), np.full(v.shape, bound)
    for _ in range(EDGE_BISECT):
        mid = 0.5 * (lo + hi)
        good = SV._feasible(car, MODE, v, mid, gy, gz)
        lo, hi = np.where(good, mid, lo), np.where(good, hi, mid)
    out = np.where(top, bound, lo)
    out = np.where(ok, out, 0.0)
    return np.minimum(out, 0.0) if not up else out


def _any_ok(car, v, gy, gz) -> np.ndarray:
    ok = np.zeros(v.shape, bool)
    for g in SV.G_TRY:
        ok |= SV._feasible(car, MODE, v, g, gy, gz)
    return ok


def _vc_precise(car, ks, kv, gy0, gz0, vc0) -> tuple[np.ndarray, np.ndarray]:
    """vc bisected in [vc0 - VC_BRACKET, vc0 + VC_BRACKET] to ~1e-12 m/s (its
    feasible end), and a
    mask of the points whose bracket held (lo feasible, hi not)."""
    def ok(v):
        gy = ks * v * v / G + gy0
        gz = np.clip(kv * v * v / G + gz0, SV.GZ_MIN, SV.GZ_MAX)
        return _any_ok(car, v, gy, gz)
    lo, hi = vc0 - VC_BRACKET, vc0 + VC_BRACKET
    good = ok(lo) & ~ok(hi)
    for _ in range(VC_BISECT):
        mid = 0.5 * (lo + hi)
        g = ok(mid)
        lo, hi = np.where(g, mid, lo), np.where(g, hi, mid)
    # WHY lo, the feasible end: the demand edges are evaluated AT the limit
    # (along-limit derivatives in _adjoint); the midpoint can lie 1e-12 on the
    # infeasible side, where no demand is feasible and the edge jumps to 0
    # (an along-limit derivative of -500 g/g on the test rectangle, 12/6/2026)
    return lo, good


def _accel_brake(car, v, gy, gz, gr):
    """(A, use_power, Bk): the solver's forward-step acceleration
    min(power(v, gy) - grade, up - drag - grade), whether power binds, and the
    backward-step kinematic deceleration dn - drag - grade (negative)."""
    up = _edge_demand(car, v, gy, gz, True)
    dn = _edge_demand(car, v, gy, gz, False)
    p = car.power(v, gy) - gr
    g = up - car.drag(v) - gr
    return np.where(p <= g, p, g), p <= g, dn - car.drag(v) - gr


def _adjoint(car, ln: dict, sol: dict, debug: bool = False, ab=None, open_ends: bool = False) -> dict:
    """dT/d(ks, kv, gy0, gz0, grade) per grid point and dT/d(ds) of the solved
    lap T = sum ds / v (module docstring). Also the share of points whose
    parent was found only loosely (> 1e-3 m/s), a check of the chain.
    `open_ends`: ln is an open window solved with solve(ends=...)."""
    ks, kv, gr, gy0, gz0 = (np.asarray(ln[k], float) for k in ("ks", "kv", "grade", "gy0", "gz0"))
    ds = float(ln["ds"])
    v, vc = np.asarray(sol["v"], float), np.asarray(sol["vc"], float)
    n = len(v)
    gy = ks * v * v / G + gy0
    gz_raw = kv * v * v / G + gz0
    gz = np.clip(gz_raw, SV.GZ_MIN, SV.GZ_MAX)
    unclipped = (gz_raw > SV.GZ_MIN) & (gz_raw < SV.GZ_MAX)

    # the point functions at 7 states in one vectorised call:
    # base, v +-, gy +-, gz +-
    V = np.concatenate([v, v + FD_V, v - FD_V, v, v, v, v])
    GY = np.concatenate([gy, gy, gy, gy + FD_G, gy - FD_G, gy, gy])
    GZ = np.concatenate([gz, gz, gz, gz, gz, gz + FD_G, gz - FD_G])
    GR = np.tile(gr, 7)
    A7, P7, B7 = (ab or _accel_brake)(car, V, GY, GZ, GR)
    A7, B7 = A7.reshape(7, n), B7.reshape(7, n)
    A, Bk = A7[0], B7[0]
    dA_v = (A7[1] - A7[2]) / (2 * FD_V)
    dA_gy = (A7[3] - A7[4]) / (2 * FD_G)
    dA_gz = (A7[5] - A7[6]) / (2 * FD_G)
    dB_v = (B7[1] - B7[2]) / (2 * FD_V)
    dB_gy = (B7[3] - B7[4]) / (2 * FD_G)
    dB_gz = (B7[5] - B7[6]) / (2 * FD_G)
    # totals against v (gy and gz move with v along the line)
    dgy_dv = 2 * ks * v / G
    dgz_dv = np.where(unclipped, 2 * kv * v / G, 0.0)
    dA_vt = dA_v + dA_gy * dgy_dv + dA_gz * dgz_dv
    dB_vt = dB_v + dB_gy * dgy_dv + dB_gz * dgz_dv

    # Points at (or within NEAR_V of) their corner limit.
    # WHY: there the lateral room sqrt(A_j^2 - gy^2) has a square-root edge,
    # so the drive / brake demand's derivatives against v, gy and gz are
    # unbounded (a central difference at v = vc read 492 where a finite
    # difference of the lap time read 17.6, 12/6/2026). The solver itself
    # interpolates its demand table linearly over the last node interval
    # below vc (~0.024 m/s at 25 m/s), so its own slope there is finite. Here:
    # d/dv = the secant over NEAR_V below v (along the line), and d/dgy0,
    # d/dgz0 = the derivative ALONG the moving limit (v = vc(theta) - delta)
    # minus the secant times dvc/dtheta; for a point exactly at its limit the
    # two terms sum to the along-limit derivative, which is finite.
    capped = vc >= SV.VG[-1] - 1e-9
    # R12: points whose corner limit is the yaw limit are not at a grip edge
    # (their drive / brake demands are smooth there); their root's sensitivity
    # goes to kappa_h of the neighbouring points below
    yaw = np.asarray(sol.get("yaw_root", np.zeros(n, bool)), bool)
    near = ((vc - v) < NEAR_V) & ~capped & ~yaw
    dvc_gy = np.zeros(n)
    dvc_gz = np.zeros(n)
    r = np.flatnonzero((near | ((np.abs(vc - v) < TIE_V) & ~capped)) & ~yaw)
    if len(r):
        m = len(r)
        K4 = lambda a: np.tile(a[r], 4)                      # noqa: E731
        d_gy0 = np.concatenate([np.full(m, FD_G), np.full(m, -FD_G), np.zeros(m), np.zeros(m)])
        d_gz0 = np.concatenate([np.zeros(m), np.zeros(m), np.full(m, FD_G), np.full(m, -FD_G)])
        vcp, good = _vc_precise(car, K4(ks), K4(kv), K4(gy0) + d_gy0, K4(gz0) + d_gz0, K4(vc))
        good4 = good.reshape(4, m).all(0)
        vcp4 = vcp.reshape(4, m)
        dvc_gy[r] = np.where(good4, (vcp4[0] - vcp4[1]) / (2 * FD_G), 0.0)
        dvc_gz[r] = np.where(good4, (vcp4[2] - vcp4[3]) / (2 * FD_G), 0.0)
        rn = np.flatnonzero(near[r])                     # positions in r of the near points
        if len(rn):
            q = r[rn]
            mq = len(q)
            delta = np.maximum(vc[q] - v[q], 0.0)
            # along the limit: 4 perturbed states, plus the secant point
            vq = np.concatenate([vcp4[k][rn] - delta for k in range(4)] + [v[q] - NEAR_V])
            g0 = np.concatenate([gy0[q] + FD_G, gy0[q] - FD_G, gy0[q], gy0[q], gy0[q]])
            z0 = np.concatenate([gz0[q], gz0[q], gz0[q] + FD_G, gz0[q] - FD_G, gz0[q]])
            k5, kv5, gr5 = np.tile(ks[q], 5), np.tile(kv[q], 5), np.tile(gr[q], 5)
            gyq = k5 * vq * vq / G + g0
            gzq = np.clip(kv5 * vq * vq / G + z0, SV.GZ_MIN, SV.GZ_MAX)
            Aq, _, Bq = _accel_brake(car, vq, gyq, gzq, gr5)
            Aq, Bq = Aq.reshape(5, mq), Bq.reshape(5, mq)
            ok = good4[rn]
            sA = (A[q] - Aq[4]) / NEAR_V
            sB = (Bk[q] - Bq[4]) / NEAR_V
            aA_gy = (Aq[0] - Aq[1]) / (2 * FD_G)
            aA_gz = (Aq[2] - Aq[3]) / (2 * FD_G)
            aB_gy = (Bq[0] - Bq[1]) / (2 * FD_G)
            aB_gz = (Bq[2] - Bq[3]) / (2 * FD_G)
            dA_vt[q] = sA
            dB_vt[q] = sB
            dA_gy[q] = np.where(ok, aA_gy - sA * dvc_gy[q], 0.0)
            dA_gz[q] = np.where(ok, aA_gz - sA * dvc_gz[q], 0.0)
            dB_gy[q] = np.where(ok, aB_gy - sB * dvc_gy[q], 0.0)
            dB_gz[q] = np.where(ok, aB_gz - sB * dvc_gz[q], 0.0)

    # the three candidates per point j: its corner limit (root), the forward
    # step from j-1, the backward step from j+1
    idx = np.arange(n)
    im, ip = (idx - 1) % n, (idx + 1) % n
    qf = v[im] ** 2 + 2 * G * A[im] * ds
    qb = v[ip] ** 2 - 2 * G * Bk[ip] * ds
    vf = np.sqrt(np.maximum(qf, 4.0))
    vb = np.sqrt(np.maximum(qb, 4.0))
    err = np.abs(np.stack([vc - v, vf - v, vb - v]))
    loose = float(np.mean(err.min(0) > TIE_V))
    # WHY blended weights at ties, not the single closest candidate: where
    # two constraints give the same speed (the corner limit and the exit's
    # acceleration where they meet, every corner has such points) the speed
    # is min() of both and has no gradient; taking one side gave the whole
    # exit's sensitivity to one point's corner limit (492 against a finite
    # difference of 17.6 on the test rectangle, 12/6/2026). The weights
    # 1 - err / TIE_V of the candidates within TIE_V of the speed (normalised)
    # average the two sides, as a finite difference across the kink does.
    w = np.clip(1.0 - err / TIE_V, 0.0, None)
    none = w.sum(0) <= 0
    w[:, none] = 0.0
    w[np.argmin(err[:, none], axis=0), np.flatnonzero(none)] = 1.0
    w /= w.sum(0)
    # a floored step (v 2 m/s) and the top-speed cap carry no sensitivity
    w[1] = np.where(qf < 4.0, 0.0, w[1])
    w[2] = np.where(qb < 4.0, 0.0, w[2])
    w[0] = np.where(vc >= SV.VG[-1] - 1e-9, 0.0, w[0])
    if open_ends:
        # an open window (sector, fix round 4): the first and last points'
        # speeds are held by the rest of the lap (solve(ends=...)); they are
        # roots without a sensitivity of their own, and nothing wraps
        w[:, 0] = w[:, n - 1] = 0.0
        w[0, 0] = w[0, n - 1] = 1.0
        dvc_gy[[0, n - 1]] = 0.0
        dvc_gz[[0, n - 1]] = 0.0

    # local derivatives of point j's forward / backward candidate
    vfs, vbs = np.maximum(vf, 1e-6), np.maximum(vb, 1e-6)
    f_par = (v[im] + G * ds * dA_vt[im]) / vfs          # d vf_j / d v_{j-1}
    f_gy = G * ds * dA_gy[im] / vfs                      # ... / d gy_{j-1}
    f_gz = G * ds * dA_gz[im] / vfs
    f_gr = -G * ds / vfs
    f_ds = G * A[im] / vfs
    b_par = (v[ip] - G * ds * dB_vt[ip]) / vbs          # d vb_j / d v_{j+1}
    b_gy = -G * ds * dB_gy[ip] / vbs
    b_gz = -G * ds * dB_gz[ip] / vbs
    b_gr = G * ds / vbs
    b_ds = -G * Bk[ip] / vbs

    # roots: dvc/dgy0, dvc/dgz0 were found above (ks, kv follow by the
    # implicit-function ratio v^2 / g)

    # adjoint: lam_u = dT/dv_u (direct -ds / v^2) + the children's lam times
    # their weight and step derivative; a periodic tridiagonal system (the
    # weights make it a graph, not a tree, at ties)
    d = -ds / (v * v)
    cf = w[1] * f_par                       # point j depends on j-1 with this gain
    cb = w[2] * b_par                       # ... on j+1
    # (I - C^T) lam = d, C[j, j-1] = cf[j], C[j, j+1] = cb[j]
    Cm = sparse.csr_matrix((np.concatenate([cf, cb]), (np.concatenate([idx, idx]),
                                                       np.concatenate([im, ip]))), shape=(n, n))
    Amat = (sparse.identity(n, format="csr") - Cm.T).tocsc()
    lam = spsolve(Amat, d)
    if not np.all(np.isfinite(lam)):
        lam = d.copy()                       # degenerate cycle: direct terms only
    g_gy = lam * w[0] * dvc_gy
    g_gz = lam * w[0] * dvc_gz
    g_gr = np.zeros(n)
    lf, lb = lam * w[1], lam * w[2]
    np.add.at(g_gy, im, lf * f_gy)
    np.add.at(g_gz, im, lf * f_gz)
    np.add.at(g_gr, im, lf * f_gr)
    np.add.at(g_gy, ip, lb * b_gy)
    np.add.at(g_gz, ip, lb * b_gz)
    np.add.at(g_gr, ip, lb * b_gr)
    g_ds = float(np.sum(1.0 / v) + np.sum(lf * f_ds) + np.sum(lb * b_ds))
    g_kh = _yaw_root_gradient(car, ln, vc, lam * w[0], yaw, periodic=not open_ends)
    v2g = v * v / G
    if debug:
        return dict(locals())
    return dict(ks=g_gy * v2g, gy0=g_gy, kv=np.where(unclipped, g_gz * v2g, 0.0),
                gz0=np.where(unclipped, g_gz, 0.0), grade=g_gr, ds=g_ds, kappa_h=g_kh,
                loose_share=loose, roots=int(np.sum(w[0] > 0.5)))


def _yaw_root_gradient(car, ln: dict, vc: np.ndarray, lw: np.ndarray, yaw: np.ndarray,
                       periodic: bool = True) -> np.ndarray:
    """dT/d kappa_h per grid point through the yaw-limited roots (R12):
    F(v, kappa) = v^2 |kappa'(v)| - ya_env(v) = 0 at v = vc_i, kappa' the
    difference of kappa_h at i +- h(v) / ds (linear interpolation), so
    dv/d kappa_j = -(v^2 sign(kappa') d kappa'/d kappa_j) / (dF/dv), dF/dv by a
    central difference. `lw` = lam * the root weight per point."""
    n = len(vc)
    g = np.zeros(n)
    q = np.flatnonzero(yaw & (np.abs(lw) > 0))
    if not len(q):
        return g
    ds = float(ln["ds"])
    v = vc[q]
    eps = 1e-4

    def F(vv):
        return vv * vv * np.abs(SV.kappa_rate(ln, vv, q, periodic)) - car.yaw_cap(vv)

    dFdv = (F(v + eps) - F(v - eps)) / (2 * eps)
    kp = SV.kappa_rate(ln, v, q, periodic)
    h = np.maximum(ds, 0.5 * SV.YAW_WIN_S * v)
    kh = np.asarray(ln["kappa_h"], float)
    _, a0, a1, wa = SV._interp_idx(kh, q + h / ds, periodic)
    _, b0, b1, wb = SV._interp_idx(kh, q - h / ds, periodic)
    ok = dFdv > 1e-12
    coef = np.where(ok, -(v * v * np.sign(kp)) / (2.0 * h * np.where(ok, dFdv, 1.0)), 0.0) * lw[q]
    # d kappa' / d kappa_j: +(1 - wa) at a0, +wa at a1, -(1 - wb) at b0, -wb at b1, / 2h
    np.add.at(g, a0, coef * (1.0 - wa))
    np.add.at(g, a1, coef * wa)
    np.add.at(g, b0, -coef * (1.0 - wb))
    np.add.at(g, b1, -coef * wb)
    return g


# ── Control points (periodic cubic B-spline) ─────────────────────────────────

def _knots(cor: dict, n_start: np.ndarray, corner_m: float = CTRL_CORNER_M) -> np.ndarray:
    """Knot positions (corridor s, increasing in [0, L)) from the start line's
    |curvature|: CTRL_CORNER_M apart where it bends, up to CTRL_STRAIGHT_M on
    straights (log-blend), CTRL_REACH_M max-filter."""
    L = float(cor["length_m"])
    step = float(cor["row_step_m"])
    c = _rows_s(cor)
    px, pz = world_at(cor, c, n_start)
    kap = np.abs(gaussian_filter1d(_menger(px, pz), KAPPA_LAYOUT_SIGMA_M / step, mode="wrap"))
    env = maximum_filter1d(kap, size=2 * int(round(CTRL_REACH_M / step)) + 1, mode="wrap")
    u = np.clip((np.log(np.maximum(env, 1e-12)) - math.log(KAPPA_STRAIGHT))
                / (math.log(KAPPA_CORNER) - math.log(KAPPA_STRAIGHT)), 0.0, 1.0)
    spacing = CTRL_STRAIGHT_M * (corner_m / CTRL_STRAIGHT_M) ** u
    dens = gaussian_filter1d(1.0 / spacing, 2.0, mode="wrap")
    cum = np.concatenate([[0.0], np.cumsum(dens * np.diff(np.append(c, c[0] + L)))])
    total = cum[-1]
    K = max(8, int(round(total)))
    sx = np.append(c, c[0] + L)
    t = np.interp(np.arange(K) * total / K, cum, sx)
    return np.mod(t, L)


def _basis(cor: dict, knots: np.ndarray) -> sparse.csr_matrix:
    """Periodic cubic B-spline basis at the rows: B (rows x K), >= 0, rows sum to 1."""
    L = float(cor["length_m"])
    c = _rows_s(cor)
    t = np.sort(np.asarray(knots, float))
    K = len(t)
    ext = np.concatenate([t - L, t, t + L, t + 2 * L])
    rows, cols, vals = [], [], []
    for j in range(K):
        te = ext[K + j: K + j + 5]
        be = BSpline.basis_element(te, extrapolate=False)
        acc = np.zeros(len(c))
        for sh in (-L, 0.0, L, 2 * L):
            y = be(c + sh)
            acc += np.nan_to_num(y, nan=0.0)
        nz = np.flatnonzero(acc > 0)
        rows.append(nz)
        cols.append(np.full(len(nz), j))
        vals.append(acc[nz])
    B = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(len(c), K))
    return B


def _ctrl_bounds(cor: dict, B: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    """Per control point, the LOOSEST row bounds over its support (+ 1 m): the
    controls are boxed only to keep them finite; rows are clipped to their
    own bounds in _Objective.n_of.
    PREVIOUSLY the tightest row bounds over the support, so every row was
    inside its bounds by construction. On COTA (width 5-31 m) that made the
    best fit of start A 27 s slower than A itself (rms 0.58 m, up to 5 m off
    where the width changes; 12/6/2026, fix round 1). Fix: clip per row (the
    fit of A then loses 0.16 s at 8 m knots, 0.0005 s at 4 m); the gradient
    leaves out the clipped rows."""
    lo_r, hi_r = _row_bounds(cor)
    Bc = B.tocsc()
    K = B.shape[1]
    lo, hi = np.empty(K), np.empty(K)
    for j in range(K):
        r = Bc.indices[Bc.indptr[j]:Bc.indptr[j + 1]]
        lo[j], hi[j] = lo_r[r].min() - CTRL_SLACK_M, hi_r[r].max() + CTRL_SLACK_M
    return lo, hi


# ── A faster view of the car (same numbers) ──────────────────────────────────

class _FastCar:
    """The fitted CarModel with a faster `axles`: the load terms that do not
    depend on the longitudinal demand (1 + a v^2 + c gy + d gz + e |gy| per
    wheel, and the speed term of mu) are kept for the last (v, gy, gz) arrays
    seen, so ideal_solver.demand_tables' ~36 feasibility calls on the same
    (n x 32) state only add b gx each time. Everything else is the car's own.
    WHY: demand_tables was 0.16 of COTA's 0.26 s solve (12/6/2026, fix round
    2). Measured: solve 0.265 -> 0.150 s, the lap time bit-identical
    (125.74651671030423 both) and the speed profile equal (max |dv| 0.0).
    Used only inside the descent; lap_time() keeps the CarModel itself."""

    def __init__(self, car):
        self._car = car
        self._coef = np.asarray(car.load.coef, float)
        self._memo = None
        # (R11: a grip_envelope.CappedCar's lat_cap reaches ideal_solver._lat_ok
        # through __getattr__; axles() stays the tyres' own)

    def __getattr__(self, k):
        return getattr(self._car, k)

    def _base(self, v, gy, gz):
        m = self._memo
        if m is not None and m[0] is v and m[1] is gy and m[2] is gz:
            return m[3]
        v2, agy, C = v * v, np.abs(gy), self._coef
        out = ([1.0 + C[i, 0] * v2 + C[i, 2] * gy + C[i, 3] * gz + C[i, 4] * agy for i in range(4)],
               (v - 40) / 40)
        self._memo = (v, gy, gz, out)                    # holds the arrays: `is` stays valid
        return out

    def axles(self, v, gx, gy, gz):
        v, gy, gz = (a if isinstance(a, np.ndarray) else np.asarray(a, float) for a in (v, gy, gz))
        base, vt = self._base(v, gy, gz)
        mu1, k, c = self._car.mu1, self._car.k, self._car.c
        out = []
        for j, idx in enumerate((FRONT, REAR)):
            a = 0.0
            for i in idx:
                lam = np.maximum(base[i] + self._coef[i, 1] * gx, LAM_FLOOR)
                a = a + 0.5 * mu1[j] * np.maximum(1 - k[j] * (lam - 1) - c[j] * vt, 0.3) * lam
            out.append(a)
        return out[0], out[1]


_TPOOL = None


def _thread_pool():
    global _TPOOL
    if _TPOOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _TPOOL = ThreadPoolExecutor(max_workers=GRAD_THREADS)
    return _TPOOL


class _ChunkedTables:
    """ideal_solver.demand_tables in cache-sized chunks of TABLE_CHUNK grid
    points, one after the other (each point's table depends only on that
    point, so the result is the same array; checked bit-identical on Le Mans).
    WHY: demand_tables works on (n x 32) arrays with ~36 feasibility calls
    and their temporaries; at 6770 points they are 1.7 MB each and fall out
    of the core's cache. Le Mans, one core: 0.852 s whole, 0.146 s in chunks
    of 512 (fix round 4, scratch/r4_chunks.py).
    PREVIOUSLY (fix round 3) _ThreadedTables: 4 threads of ~1700 points each,
    0.21-0.24 s; threads over the cache-sized chunks gain nothing more (512:
    0.103 s with 2 threads, 0.186 s with 4, GIL contention), so the
    parallelism now comes from worker processes (sectors, starts).
    A car without `.load` (not a fitted CarModel) is used as it is."""

    def __init__(self, car, fast: bool = True):
        base = car._car if isinstance(car, _FastCar) else car
        # PREVIOUSLY _FastCar(base) unconditionally: an AttributeError for a
        # car without `.load` (review round 4 item 5). Fix: as _Objective does.
        self.car = _FastCar(base) if (fast and hasattr(base, "load")) else base

    def __call__(self, car, ln, mode, vc):
        n = len(ln["ks"])
        if n <= TABLE_CHUNK:
            return SV.demand_tables(self.car, ln, mode, vc)
        keys = [x for x in ("ks", "kv", "gy0", "gz0", "cap_scale") if ln.get(x) is not None]
        outs = []
        for a in range(0, n, TABLE_CHUNK):
            b = min(a + TABLE_CHUNK, n)
            outs.append(SV.demand_tables(self.car, {x: np.asarray(ln[x])[a:b] for x in keys}, mode, vc[a:b]))
        return {x: np.concatenate([o[x] for o in outs]) for x in ("V", "up", "dn", "ok")}


# ── The objective with its gradient ──────────────────────────────────────────

def _arrays(layout: dict | None) -> dict | None:
    """A shallow copy of a corridor / topography layout with its per-row lists
    as float arrays.
    WHY: world_at / lookup_height call np.asarray on the layout's lists on
    every call; on COTA (2747 rows) that was 0.7 of the 3.7 s of one objective
    evaluation (12/6/2026). Values are unchanged (float64 either way)."""
    if layout is None:
        return None
    out = dict(layout)
    for k, v in layout.items():
        if isinstance(v, list) and v and isinstance(v[0], (int, float)) and not isinstance(v[0], bool):
            out[k] = np.asarray(v, float)
    return out


def _dlength_dn(cor: dict, c: np.ndarray, n: np.ndarray, rx, rz) -> np.ndarray:
    """d(path length)/dn per row: the closed polyline through P_r = C_r + n_r R_r."""
    px, pz = world_at(cor, c, n)
    dx, dz = np.roll(px, -1) - px, np.roll(pz, -1) - pz
    seg = np.maximum(np.hypot(dx, dz), 1e-12)
    ux, uz = dx / seg, dz / seg                          # unit segment r -> r + 1
    return (np.roll(ux, 1) - ux) * rx + (np.roll(uz, 1) - uz) * rz


class _Objective:
    """f(p) = T(B p) + lambda * smoothness, and its gradient (module docstring).

    Geometry derivative by GROUPED central differences (Curtis-Powell-Reid
    colouring): control points whose rows (padded by GEOM_REACH_M, the reach
    of line_from_offsets' smoothing) do not overlap are moved together in one
    line_from_offsets call, and each grid point's change is credited to the
    control point whose padded window holds it. The path length (ds) part is
    exact from d(length)/dn per row.
    PREVIOUSLY two line_from_offsets calls per control point: 1087 calls, 2.6 of
    the 3.7 s of one COTA evaluation (543 controls, 12/6/2026). Fix: ~20-30
    groups. What a grouped difference leaves out is the re-gridding far from
    a control point (the uniform grid shifts by the length change, < 1 cm),
    which only moves where the lap is sampled (quadrature noise)."""

    def __init__(self, car, cor, topo, B, M, lam, log):
        self.car, self.cor, self.topo, self.B, self.M, self.lam = car, cor, topo, B, M, lam
        if not isinstance(car, _FastCar) and hasattr(car, "load"):
            self.car = _FastCar(car)
        self.solve_kw = {"tables": _ChunkedTables(self.car)}
        # (the adjoint is NOT threaded: its arrays are small and its many short
        # operations contend for the GIL: Le Mans 0.227 s threaded vs 0.112 serial)
        self.ab = None
        self.c = _rows_s(cor)
        self.Bc = B.tocsc()
        self.lo_r, self.hi_r = _row_bounds(cor)
        self.rx, self.rz = _right_vectors(cor, self.c)
        x, z, hx, hz = centre_at(self.cor, self.c)
        sg = int(self.cor["normal_sign"]["value"])
        self.rows = (x, z, sg * hz, -sg * hx)               # world_at = centre + n * right, exactly
        self._kcol = _mincurv_colours(len(self.c), len(self.c) - len(self.c) % 3)
        self.best = (math.inf, None, math.inf)              # (f, p, T)
        self.nfev = 0
        self.log = log
        self.loose = 0.0
        self._groups()

    def _groups(self, ctrl=None):
        """Geometry FD groups over the controls `ctrl` (default all)."""
        N, K = int(self.cor["rows"]), self.B.shape[1]
        pad = int(math.ceil(GEOM_REACH_M / float(self.cor["row_step_m"])))
        ctrl = range(K) if ctrl is None else [int(j) for j in ctrl]
        self.window = {}                                    # padded row mask per control
        for j in ctrl:
            r = self.Bc.indices[self.Bc.indptr[j]:self.Bc.indptr[j + 1]]
            m = np.zeros(N, bool)
            m[r] = True
            # dilate circularly by pad rows
            idx = np.flatnonzero(m)
            ext = (idx[:, None] + np.arange(-pad, pad + 1)[None, :]) % N
            mm = np.zeros(N, bool)
            mm[ext.ravel()] = True
            self.window[j] = mm
        groups, used = [], []
        for j in ctrl:                                      # greedy, in control order: deterministic
            for g, u in zip(groups, used):
                if not (u & self.window[j]).any():
                    g.append(j)
                    u |= self.window[j]
                    break
            else:
                groups.append([j])
                used.append(self.window[j].copy())
        self.groups = groups
        # owner row -> control, per group
        self.owner = []
        for g in groups:
            o = np.full(N, -1, int)
            for j in g:
                o[self.window[j]] = j
            self.owner.append(o)

    def n_eval(self, p):
        """The line the descent evaluates: B p itself (NOT clipped at the row
        bounds; only a far guard at bound +- CTRL_SLACK_M for wild trial
        steps). The bounds act through the smooth penalty `overshoot`.
        PREVIOUSLY (fix rounds 1-2) n = clip(B p) per row: moving the line
        towards an edge clipped the apex rows while their neighbours kept
        moving, a curvature spike with a sharp kink in T (backward slope +3.7
        vs forward -0.2 s per unit on the 24 deg bank probe), and L-BFGS-B
        stopped "converged" on the inside edge although a 4 m wider apex was
        0.22 s faster (apex investigation Q4, 12/6/2026)."""
        raw = self.B @ np.asarray(p, float)
        return np.minimum(np.maximum(raw, self.lo_r - CTRL_SLACK_M), self.hi_r + CTRL_SLACK_M)

    def n_of(self, p):
        """The candidate line: B p inside the row bounds (the penalty keeps B p
        within BOUND_MARGIN_M of the inner limits, so this clip is ~never
        active; the candidate is rescored by lap_time anyway)."""
        return np.minimum(np.maximum(self.B @ p, self.lo_r), self.hi_r)

    def geometry(self, n):
        return _line_fixed(self.cor, self.topo, self.c, n, self.M)

    def value(self, p) -> tuple[float, float, dict, dict] | None:
        n = self.n_eval(p)
        ln = self.geometry(n)
        try:
            sol = SV.solve(self.car, ln, MODE, clamp=False, **self.solve_kw)
        except ValueError:                                  # §11 R5 on a wild trial line
            return None
        T = float(sol["time"])
        return T + self.lam * _smooth_term(ln) + self.overshoot(p)[0] + self.kink(p)[0], T, ln, sol

    def overshoot(self, p):
        """(penalty s, its gradient): the row bounds as a smooth exterior
        penalty, OVERSHOOT_S_PER_M2 * sum over rows of the squared distance by
        which B p passes the bound pulled in by BOUND_MARGIN_M. C1 everywhere,
        so there is no kink at the edge; with the stiffness the overshoot
        stays ~g / (2 OVERSHOOT_S_PER_M2) (< 5 mm for g < 2 s/m per row),
        inside the margin, so the candidate line needs no clipping."""
        raw = self.B @ np.asarray(p, float)
        ex = (np.maximum(raw - (self.hi_r - BOUND_MARGIN_M), 0.0)
              - np.maximum((self.lo_r + BOUND_MARGIN_M) - raw, 0.0))
        return OVERSHOOT_S_PER_M2 * float(ex @ ex), 2.0 * OVERSHOOT_S_PER_M2 * (self.Bc.T @ ex)

    def _turns(self, n):
        cx, cz, rx, rz = self.rows
        return _row_turns(cx + n * rx, cz + n * rz)

    def kink(self, p):
        """(penalty s, its gradient): KINK_S_PER_RAD2 * sum over rows of
        (|turning angle| - KINK_PEN_DEG)+^2 of the evaluated line (check_kinks).
        The gradient is exact in structure: a row's angle depends on n of
        itself and its two neighbours, found by 3-colour central differences
        (as min_curvature's Jacobian); zero (no extra work) while every row is
        below the threshold, i.e. on every reasonable line."""
        n = self.n_eval(p)
        t = self._turns(n)
        ex = np.maximum(np.abs(t) - math.radians(KINK_PEN_DEG), 0.0)
        if not ex.any():
            return 0.0, 0.0
        gt = 2.0 * KINK_S_PER_RAD2 * ex * np.sign(t)        # dP/d turn per row
        N = len(n)
        r = np.arange(N)
        gn = np.zeros(N)
        for e in self._kcol:
            d = (self._turns(n + MINCURV_FD * e) - self._turns(n - MINCURV_FD * e)) / (2 * MINCURV_FD)
            for off in (-1, 0, 1):
                src = (r + off) % N
                m = e[src] > 0
                np.add.at(gn, src[m], gt[m] * d[m])
        raw = self.B @ np.asarray(p, float)                 # rows held at the far guard do not move with p
        gn *= (raw >= self.lo_r - CTRL_SLACK_M) & (raw <= self.hi_r + CTRL_SLACK_M)
        return KINK_S_PER_RAD2 * float(ex @ ex), self.Bc.T @ gn

    def glued(self, p, tol=0.005) -> int:
        """Rows whose B p lies past the TRUE bound by more than tol (the
        candidate's clip would move them)."""
        raw = self.B @ np.asarray(p, float)
        return int(np.sum((raw > self.hi_r + tol) | (raw < self.lo_r - tol)))

    def __call__(self, p):
        p = np.asarray(p, float)
        out = self.value(p)
        if out is None:
            return 1e6, np.zeros_like(p)
        f, T, ln, sol = out
        self.nfev += 1
        if f < self.best[0]:
            self.best = (f, p.copy(), T)
        adj = _adjoint(self.car, ln, sol, ab=self.ab)
        self.loose = max(self.loose, adj["loose_share"])
        return f, self.gradient(p, ln, adj) + self.overshoot(p)[1] + self.kink(p)[1]

    def gradient(self, p, ln, adj):
        raw = self.B @ p
        n = self.n_eval(p)
        # rows only at the far guard do not move with p
        free = (raw >= self.lo_r - CTRL_SLACK_M) & (raw <= self.hi_r + CTRL_SLACK_M)
        N, K, M = len(n), len(p), len(ln["ks"])
        step = float(self.cor["row_step_m"])
        grow = np.clip((np.asarray(ln["lap_dist"]) / step).astype(int), 0, N - 1)   # grid point -> row
        keys = ("ks", "kv", "gy0", "gz0", "grade")
        if np.any(adj.get("kappa_h", 0.0)):                 # R12 yaw-limited roots
            keys = keys + ("kappa_h",)
        grad = np.zeros(K)

        def group(gi):
            g, own = self.groups[gi], self.owner[gi]
            dn = np.zeros(N)
            for j in g:
                col = self.Bc.indices[self.Bc.indptr[j]:self.Bc.indptr[j + 1]]
                dn[col] += self.Bc.data[self.Bc.indptr[j]:self.Bc.indptr[j + 1]]
            dn *= free
            lp = self.geometry(n + FD_N_M * dn)
            lm = self.geometry(n - FD_N_M * dn)
            per = np.zeros(M)
            for k in keys:
                per += np.asarray(adj[k]) * (np.asarray(lp[k]) - np.asarray(lm[k]))
            if self.lam:
                kp, km = np.asarray(lp["kappa_h"]), np.asarray(lm["kappa_h"])
                ep = (np.roll(kp, -1) - kp) ** 2
                em = (np.roll(km, -1) - km) ** 2
                per += self.lam * (ep - em) / ln["ds"]
            o = own[grow]
            m = o >= 0
            return np.bincount(o[m], weights=per[m], minlength=K)

        # groups in threads (fix round 3); summed in group order: deterministic
        gs = range(len(self.groups))
        parts = list(_thread_pool().map(group, gs)) if GRAD_THREADS > 1 else [group(i) for i in gs]
        for part_ in parts:
            grad += part_
        grad /= 2 * FD_N_M
        # the path length part, exact: ds = length / M
        dL = _dlength_dn(self.cor, self.c, n, self.rx, self.rz)
        d_ds = adj["ds"] - (self.lam * _smooth_term(ln) / ln["ds"] if self.lam else 0.0)
        grad += d_ds * (self.Bc.T @ (dL * free)) / M
        return grad


def _descend(obj: _Objective, p0, lo, hi, deadline: float, name: str, hist: list, t0: float,
             max_iter: int, it0: int, stats: dict):
    """L-BFGS-B from p0, restarted after an early stop (a line-search failure
    on a kink) while a restart still gains MIN_GAIN_S. Returns (obj.best,
    iterations used, why): why = converged | max_iter | budget."""
    bounds = list(zip(lo, hi))
    p = np.clip(p0, lo, hi)
    last = math.inf
    it_total = [0]
    stop = {"why": None}

    def cb(xk):
        it_total[0] += 1
        hist.append({"start": name, "iter": it0 + it_total[0], "time_s": round(obj.best[2], 5),
                     "f": round(obj.best[0], 6), "elapsed_s": round(_time.time() - t0, 2)})
        if (it0 + it_total[0]) % 25 == 0:
            obj.log(f"[optimal-line] {name}: iter {it0 + it_total[0]}  T {obj.best[2]:.4f} s  "
                    f"({_time.time() - t0:.0f} s, {obj.nfev} solves)")
        if it_total[0] >= max_iter:
            stop["why"] = "max_iter"
            raise StopIteration
        if _time.time() > deadline:
            stop["why"] = "budget"
            raise StopIteration

    for k in range(LBFGS_RESTARTS + 1):
        if max_iter - it_total[0] <= 0:
            stop["why"] = "max_iter"
            break
        try:
            res = minimize(obj, p, jac=True, method="L-BFGS-B", bounds=bounds, callback=cb,
                           options=dict(maxiter=LBFGS_MAXITER, maxcor=20, ftol=LBFGS_FTOL, gtol=1e-7))
            msg = str(res.message)
        except StopIteration:                       # older scipy re-raises it
            msg = "stopped"
        stats["descents"] = stats.get("descents", 0) + 1
        if "ABNORMAL" in msg:
            stats["line_search_failures"] = stats.get("line_search_failures", 0) + 1
        if k > 0:
            stats["restarts"] = stats.get("restarts", 0) + 1
        f_best, p_best = obj.best[0], obj.best[1]
        obj.log(f"[optimal-line] {name}: descent {k + 1} ended ({stop['why'] or msg}); f {f_best:.4f}")
        if stop["why"] or p_best is None or last - f_best < MIN_GAIN_S:
            break
        last = f_best
        p = p_best.copy()
    return obj.best, it_total[0], stop["why"] or "converged"


def _fit(car, cor, topo, n, T_n, knots):
    """The B-spline fit of the line n (least squares, controls boxed), with
    knots inserted at the midpoints of the knot intervals whose rows miss n by
    more than FIT_RES_M, while the fitted line (clipped) is more than
    FIT_LOSS_S slower than n itself (up to FIT_REFINE_MAX times).
    WHY (apex investigation Q2): with kt 0.5 the 8 m fit of start A was
    0.31 s slower than A, the descent recovered only to 38.626 > 38.533 s,
    and the raw start won unchanged; the quasi-steady speed follows curvature
    instantly, so centimetre wiggles of a fit cost tenths of a second.
    Returns (B, control lo, hi, p0, {knots, loss_s, refinements})."""
    L = float(cor["length_m"])
    c = _rows_s(cor)
    t = np.sort(np.mod(np.asarray(knots, float), L))
    # WHY the target pulled inside the penalty's margin: a start that rides
    # an edge (A does on long stretches) would begin with BOUND_MARGIN_M of
    # overshoot on hundreds of rows, a penalty of seconds that the descent
    # first pays off by moving the whole line inwards (kt 0.5: 38.53 -> 39.10 s
    # in the first 25 iterations, fix round 3)
    # (an affine squeeze of each row's width, not a clip: clipping a line that
    # joins an edge creases its curvature there; that cost the fit 0.16 s)
    lo_r, hi_r = _row_bounds(cor)
    w = np.maximum(hi_r - lo_r, 1e-9)
    sq = np.maximum(w - 2 * BOUND_MARGIN_M, 0.0) / w
    n = (lo_r + BOUND_MARGIN_M) + (np.minimum(np.maximum(n, lo_r), hi_r) - lo_r) * sq
    loss, k_ref = math.inf, 0
    for k_ref in range(FIT_REFINE_MAX + 1):
        B = _basis(cor, t)
        lo, hi = _ctrl_bounds(cor, B)
        p0 = np.clip(lsq_linear(B, n, method="trf", lsq_solver="lsmr", tol=1e-10).x, lo, hi)
        nf = B @ p0
        try:
            loss = lap_time(car, cor, topo, clip_to_bounds(cor, nf)[0]) - T_n
        except ValueError:
            loss = math.inf
        if loss <= FIT_LOSS_S or k_ref == FIT_REFINE_MAX:
            break
        res = np.abs(nf - n)
        bad = c[res > FIT_RES_M]
        if not len(bad):
            break
        # the knot interval of each bad row (periodic), refined once each
        idx = np.unique(np.searchsorted(t, bad, side="right") - 1) % len(t)
        nxt = np.append(t[1:], t[0] + L)
        new = np.mod(0.5 * (t[idx] + nxt[idx]), L)
        t = np.sort(np.concatenate([t, new]))
    return B, lo, hi, p0, {"knots": int(len(t)), "loss_s": round(float(loss), 6), "refinements": k_ref}


def _stage(car, cor, topo, M, lam, n_start, corner_m, max_iter, deadline, name, hist, t0, log,
           stats, it0=0, min_gain_s=None, skipped=None, rounds_max=ROUNDS_MAX, param=None, T_start=None):
    """One stage: re-knotting rounds (knots ~corner_m in corners) from n_start
    until a round gains < ROUND_MIN_GAIN_S (converged), its
    iteration cap or the deadline.
    Returns (n, T, iterations, why, solves, controls, adjoint loose share).
    WHY rounds with new control points: the knots follow the curvature of
    the line they are laid on; once the descent has moved the line, the
    corners it now drives have the wrong spacing. Re-knotting on the current
    best gained 0.18 s on the test rectangle after a first "converged"
    descent (12/6/2026).
    `param` (fix round 4): (B, lo, hi, p) with n_start = clip(B p): the first
    round starts from it when the re-fit would lose more than FIT_LOSS_S.
    stats["param"] = the parameterisation of the returned line (when one of
    the rounds produced it)."""
    n_cur = n_start
    T_cur = lap_time(car, cor, topo, n_start) if T_start is None else T_start
    used, nfev, why, K, loose = 0, 0, "converged", 0, 0.0
    tol = min_gain_s if min_gain_s is not None else ROUND_MIN_GAIN_S
    stats["criterion_s"] = tol
    for rnd in range(rounds_max):
        B, lo, hi, p0, fit = _fit(car, cor, topo, n_cur, T_cur, _knots(cor, n_cur, corner_m))
        if rnd == 0 and param is not None and fit["loss_s"] > FIT_LOSS_S:
            B, lo, hi, p0 = param                     # (see _prepare_job)
            fit = dict(fit, kept_previous=True)
        stats.setdefault("fit", []).append(fit)
        K = B.shape[1]
        obj = _Objective(car, cor, topo, B, M, lam, log)
        (_f, p_best, _T), its, why = _descend(obj, p0, lo, hi, deadline, name, hist, t0,
                                              max_iter - used, it0 + used, stats)
        used += its
        nfev += obj.nfev
        loose = max(loose, obj.loose)
        if p_best is None:
            break
        stats.setdefault("glued_rows", []).append(obj.glued(p_best))
        n_opt = obj.n_of(p_best)
        try:
            T_opt = lap_time(car, cor, topo, n_opt)
        except ValueError as e:                       # §11 R5 on the round's line
            skipped[f"{name}:round{rnd + 1}"] = f"line not solvable: {e}"
            break
        log(f"[optimal-line] {name}: {corner_m:.0f} m round {rnd + 1}, {K} controls: "
            f"{T_cur:.4f} -> {T_opt:.4f} s ({stats['glued_rows'][-1]} rows past a bound)")
        gain = T_cur - T_opt
        stats.setdefault("round_gains_s", []).append(round(gain, 6))
        if T_opt < T_cur:
            n_cur, T_cur = n_opt, T_opt
            stats["param"] = (B, lo, hi, p_best)
        if why != "converged" or gain < tol:
            break
    return n_cur, T_cur, used, why, nfev, K, loose


# ── Sectors: windowed descents between long straights (fix round 4) ─────────
#
# WHY (review round 4, D2): one Le Mans evaluation is a full 13.6 km solve
# (~0.5 s on one core) and L-BFGS-B over ~1000 controls needed > 1500
# iterations per round and still gained 0.1 s per 300 (fix round 3: 2 x 2400
# solves, budget-stopped). The lap time is close to additive over pieces
# separated by long straights: at a straight's top-speed point the speed is
# the meeting of the acceleration out of the corner before and the braking
# into the corner after. A sector = the controls between two such points; it
# is solved on an OPEN window (solve(ends=...)) from a point in the previous
# straight's acceleration part (speed held: it is set by the lap before) to
# a point in the next straight's braking part (speed held as a cap: set by
# the lap after), and the rest of the lap is held (its time scales with the
# grid step only). Sectors run in parallel worker processes; their new
# controls are combined and the combined line is CHECKED with lap_time (each
# sector alone if the combination is not faster). A full-lap round (the
# fix-round-3 descent) then confirms convergence: a start is converged when a
# FULL-LAP re-knotting round gains < 2 ms (the same rule as before).
SECTOR_STRAIGHT_M = 250.0        # a boundary: a stretch below the corner limit at least this long
SECTOR_SLACK_V = 0.5             # m/s below vc: not corner-limited
SECTOR_ACCEL_M = 100.0           # the boundary straight's acceleration part at least this long
SECTOR_BRAKE_M = 60.0            # ... and its braking part
SECTOR_EDGE_FRAC = 0.6           # window ends this far back into the acceleration / on into the braking part
SECTOR_ITERS = 250               # L-BFGS-B iteration cap per sector job and round
SECTOR_ROUNDS_MAX = 40           # rounds per start (sector + full-lap), a deterministic cap
# a sectored line's full-lap round (the convergence check) stops after this many
# iterations and hands back to the sectors when still descending.
# WHY: COTA start B (fix round 4 run): the sector rounds stalled at 122.194 s on
# kinks of the lap time, the full-lap round then descended 1780 solves
# (-1.34 s) on one core until the budget stopped it
FULL_CHECK_ITERS = 300
SPLICE_BLEND_M = 40.0            # the sector splice blends lines over +- this at a boundary
# a sector longer than this is split once at its longest flat-out run meeting
# these relaxed minimums (_boundaries, fix round 5)
SECTOR_SPLIT_M = 3000.0
SECTOR_SPLIT_RUN_M = 150.0
SECTOR_SPLIT_ACCEL_M = 60.0
SECTOR_SPLIT_BRAKE_M = 20.0


def _cyc(a, a0, L):
    """Distance from a0 forward to a on a lap of length L, in [0, L)."""
    return np.mod(np.asarray(a, float) - a0, L)


def _boundaries(ln: dict, sol: dict) -> list[dict]:
    """Sector boundaries of a solved closed line: per long straight (a run of
    points SECTOR_SLACK_V below their corner limit, >= SECTOR_STRAIGHT_M, with
    an acceleration part >= SECTOR_ACCEL_M and a braking part >= SECTOR_BRAKE_M
    around its top-speed point P): P, the grid point `a` SECTOR_EDGE_FRAC back
    into the acceleration part (the entry of the window that starts here) and
    `b` that far on into the braking part (the exit of the window that ends
    here), as grid indices and lap_dist. Sorted by lap_dist of P.
    Then (fix round 5) every sector longer than SECTOR_SPLIT_M is split once at
    the longest flat-out run inside it that meets the relaxed minimums
    SECTOR_SPLIT_RUN_M / SECTOR_SPLIT_ACCEL_M / SECTOR_SPLIT_BRAKE_M.
    WHY: Le Mans' sector from the Ford chicanes to Tertre Rouge (4.35 km, 2419
    points, 384 controls) has no straight with 60 m of braking; its job set the
    time of every round (55-100 s, fix round 4)."""
    v, vc = np.asarray(sol["v"], float), np.asarray(sol["vc"], float)
    M, ds = len(v), float(ln["ds"])
    lap = np.asarray(ln["lap_dist"], float)
    free = v < vc - SECTOR_SLACK_V
    if free.all() or not free.any():
        return []
    start = int(np.argmin(free))                        # a corner-limited point
    order = (np.arange(M) + start) % M
    f2 = free[order]
    runs, k = [], 0
    while k < M:
        if not f2[k]:
            k += 1
            continue
        j = k
        while j < M and f2[j]:
            j += 1
        pts = order[k:j]
        k = j
        cnt = len(pts)
        top = int(np.argmax(v[pts]))
        acc, brk = top * ds, (cnt - 1 - top) * ds
        a = int(pts[int(round((1.0 - SECTOR_EDGE_FRAC) * top))])
        b = int(pts[top + int(round(SECTOR_EDGE_FRAC * (cnt - 1 - top)))])
        P = int(pts[top])
        runs.append(dict(P=P, a=a, b=b, s=float(lap[P]), s_a=float(lap[a]), s_b=float(lap[b]),
                         length=cnt * ds, acc=acc, brk=brk))
    strict = [r for r in runs if r["length"] >= SECTOR_STRAIGHT_M and r["acc"] >= SECTOR_ACCEL_M
              and r["brk"] >= SECTOR_BRAKE_M]
    out = sorted(strict, key=lambda d: d["s"])
    if len(out) >= 2:
        L = M * ds
        extra = []
        for i in range(len(out)):
            s0, s1 = out[i]["s"], out[(i + 1) % len(out)]["s"]
            span = _cyc(s1, s0, L) or L
            if span <= SECTOR_SPLIT_M:
                continue
            inner = [r for r in runs if r not in out and 0 < _cyc(r["s"], s0, L) < span
                     and r["length"] >= SECTOR_SPLIT_RUN_M and r["acc"] >= SECTOR_SPLIT_ACCEL_M
                     and r["brk"] >= SECTOR_SPLIT_BRAKE_M]
            if inner:
                extra.append(max(inner, key=lambda r: (r["length"], -r["s"])))
        out = sorted(out + extra, key=lambda d: d["s"])
    return [{k: r[k] for k in ("P", "a", "b", "s", "s_a", "s_b")} for r in out]


def _sectors(cor: dict, B, ln: dict, sol: dict, bd: list | None = None) -> list[dict]:
    """The sector jobs' geometry on the line (ln, sol): per pair of
    consecutive boundaries k, k+1: the grid window idx (a_k .. b_k+1,
    cyclic), the held speeds v_in = v[a_k], v_out = v[b_k+1], S_out (sum of
    1 / v over the grid points outside the window), Sm_out (the smoothness
    sum of squared kappa_h steps outside it), and the free controls: those
    whose peak lies in [P_k, P_k+1) and whose rows padded by GEOM_REACH_M lie
    inside the window's rows (2 m spare). [] with fewer than two boundaries
    (a short lap: the full-lap descent does it)."""
    bd = _boundaries(ln, sol) if bd is None else bd
    if len(bd) < 2:
        return []
    L, c = float(cor["length_m"]), _rows_s(cor)
    v = np.asarray(sol["v"], float)
    M = len(v)
    Bc = B.tocsc()
    K = B.shape[1]
    peak = np.empty(K)
    lo_s, hi_s = np.empty(K), np.empty(K)                # support relative to its peak (m)
    for j in range(K):
        r = Bc.indices[Bc.indptr[j]:Bc.indptr[j + 1]]
        d = Bc.data[Bc.indptr[j]:Bc.indptr[j + 1]]
        peak[j] = c[r[int(np.argmax(d))]]
        rel = (c[r] - peak[j] + L / 2) % L - L / 2
        lo_s[j], hi_s[j] = rel.min(), rel.max()
    inv = 1.0 / v
    kh = np.asarray(ln["kappa_h"], float)
    d2 = (np.roll(kh, -1) - kh) ** 2                    # step i -> i + 1, held by i
    out = []
    for k in range(len(bd)):
        b0, b1 = bd[k], bd[(k + 1) % len(bd)]
        n_w = (b1["b"] - b0["a"]) % M + 1
        idx = (b0["a"] + np.arange(n_w)) % M
        span = _cyc(b1["s"], b0["s"], L) or L
        W = _cyc(b1["s_b"], b0["s_a"], L)
        own = _cyc(peak, b0["s"], L) < span
        pos = _cyc(peak, b0["s_a"], L)
        inside = (pos + lo_s - GEOM_REACH_M - 2.0 > 0.0) & (pos + hi_s + GEOM_REACH_M + 2.0 < W)
        free = np.flatnonzero(own & inside)
        if not len(free):
            continue
        mask = np.ones(M, bool)
        mask[idx] = False
        out.append(dict(k=k, idx=idx, free=free, v_in=float(v[b0["a"]]), v_out=float(v[b1["b"]]),
                        S_out=float(inv[mask].sum()), Sm_out=float(d2.sum() - d2[idx[:-1]].sum()),
                        s_from=b0["s"], s_to=b1["s"]))
    return out


GRID_PAD = 40                    # grid points each side of a window (the 25 m moving averages twice + slack)


def _line_window(cor: dict, topo: dict | None, n: np.ndarray, M: int, g0: int, cnt: int,
                 rows: tuple) -> dict:
    """The solver keys of line_from_offsets(cor, topo, n, ds = path / M) at the
    grid points g0 .. g0 + cnt - 1 (cyclic) only: the row-level steps (path,
    arc length, curvature with its Gaussian) on the whole lap (cheap: O(rows)),
    the grid-level steps (interpolation, topography lookups, the two moving
    averages) on the window padded by GRID_PAD points, which the moving
    averages and differences do not cross. `rows` = (cx, cz, rx, rz): the
    corridor centre and right vector per row (world_at is x + n * r).
    Agrees with line_from_offsets to rounding (test_line_window_matches).
    WHY: a sector's evaluation called line_from_offsets on the whole 13.6 km
    lap ~40 times per gradient (2 per geometry group), ~45 % of its time
    (fix round 4, scratch/r4_win.py)."""
    L, N = float(cor["length_m"]), int(cor["rows"])
    c = _rows_s(cor)
    cx, cz, rx, rz = rows
    px, pz = cx + n * rx, cz + n * rz
    seg = np.hypot(np.roll(px, -1) - px, np.roll(pz, -1) - pz)
    LP = float(seg.sum())
    sig = np.concatenate([[0.0], np.cumsum(seg[:-1])])
    frac = (L - c[-1]) / (c[0] + L - c[-1])
    sor = sig - (sig[-1] + frac * seg[-1] - LP)
    kap = int(cor["normal_sign"]["value"]) * _turning_curvature(px, pz)     # as line_from_offsets
    kap = gaussian_filter1d(kap, KAPPA_H_SIGMA_M / (LP / N), mode="wrap")
    dse = LP / M
    pad = GRID_PAD
    sg = (g0 - pad + np.arange(cnt + 2 * pad)) * dse        # unwrapped arc length
    xs = np.concatenate([sor - LP, sor, sor + LP])
    lap = np.mod(np.interp(sg, xs, np.concatenate([c - L, c, c + L])), L)
    lap = np.minimum(lap, np.nextafter(L, 0.0))
    ng = np.interp(sg, xs, np.tile(n, 3))
    kh = np.interp(sg, xs, np.tile(kap, 3))
    if topo is None:
        grade = kvert = phi = np.zeros(len(sg))
    else:
        w = max(1, int(round(VERT_SMOOTH_M / dse)) | 1)
        y = lookup_height(topo, lap, ng)

        def dc(a):                                          # central difference, ends copied
            d = np.empty_like(a)
            d[1:-1] = (a[2:] - a[:-2]) / (2.0 * dse)
            d[0], d[-1] = d[1], d[-2]
            return d

        ma = lambda a: np.convolve(a, np.ones(w) / w, mode="same")      # noqa: E731
        grade = ma(dc(y))
        kvert = ma(dc(grade))
        phi = -np.arctan(cross_slope(topo, lap, ng))
    s = slice(pad, pad + cnt)
    kh, kvert, phi, grade = kh[s], kvert[s], phi[s], grade[s]
    cphi, sphi = np.cos(phi), np.sin(phi)
    return dict(ks=GY_SIGN * (kh * cphi + kvert * sphi), kv=-kh * sphi + kvert * cphi, grade=grade,
                gy0=GY_SIGN * sphi, gz0=cphi - 1.0, ds=dse, kappa_h=kh, lap_dist=lap[s])


class _WindowObjective(_Objective):
    """f(x) = the lap time with only the sector's controls x free: the window
    solved open (ends held), the rest of the lap's time held (sum of ds / v
    outside it, times the grid step), plus the smoothness and bound penalties
    of the whole line (only the sector moves them)."""

    KEYS = ("ks", "kv", "gy0", "gz0", "grade")

    def __init__(self, car, cor, topo, B, M, lam, log, p_full, sector):
        self.p_full = np.asarray(p_full, float).copy()
        self.free = np.asarray(sector["free"], int)
        self.idx = np.asarray(sector["idx"], int)
        self.g0, self.cnt = int(self.idx[0]), len(self.idx)
        self.ends = (sector["v_in"], sector["v_out"])
        self.S_out = float(sector["S_out"])
        self.Sm_out = float(sector["Sm_out"])
        self._ctrl = self.free
        super().__init__(car, cor, topo, B, M, lam, log)

    def _groups(self, ctrl=None):
        super()._groups(self._ctrl)

    def full(self, x):
        p = self.p_full.copy()
        p[self.free] = x
        return p

    def geometry(self, n):
        return _line_window(self.cor, self.topo, n, self.M, self.g0, self.cnt, self.rows)

    def smooth(self, ln) -> float:
        """The whole line's smoothness term: the window's own kappa_h steps plus
        the outside ones of the round's line (held), over ds."""
        k = ln["kappa_h"]
        return float((np.sum((k[1:] - k[:-1]) ** 2) + self.Sm_out) / ln["ds"])

    def value(self, x):
        p = self.full(x)
        ln = self.geometry(self.n_eval(p))
        try:
            sol = SV.solve(self.car, ln, MODE, clamp=False, ends=self.ends, **self.solve_kw)
        except ValueError:
            return None
        T = float(sol["time"]) + ln["ds"] * self.S_out
        return T + self.lam * self.smooth(ln) + self.overshoot(p)[0] + self.kink(p)[0], T, ln, sol

    def __call__(self, x):
        x = np.asarray(x, float)
        out = self.value(x)
        if out is None:
            return 1e6, np.zeros_like(x)
        f, T, ln, sol = out
        self.nfev += 1
        if f < self.best[0]:
            self.best = (f, x.copy(), T)
        adj = _adjoint(self.car, ln, sol, open_ends=True)
        self.loose = max(self.loose, adj["loose_share"])
        p = self.full(x)
        kg = self.kink(p)[1]
        return f, self.window_gradient(p, ln, adj) + (self.overshoot(p)[1] + kg)[self.free]

    def window_gradient(self, p, ln, adj):
        """As _Objective.gradient, on the window's grid points only."""
        raw = self.B @ p
        n = self.n_eval(p)
        free_r = (raw >= self.lo_r - CTRL_SLACK_M) & (raw <= self.hi_r + CTRL_SLACK_M)
        N, K = len(n), len(p)
        step = float(self.cor["row_step_m"])
        grow = np.clip((np.asarray(ln["lap_dist"]) / step).astype(int), 0, N - 1)
        ds = ln["ds"]
        grad = np.zeros(K)
        keys = self.KEYS + (("kappa_h",) if np.any(adj.get("kappa_h", 0.0)) else ())   # R12
        for g, own in zip(self.groups, self.owner):
            dn = np.zeros(N)
            for j in g:
                col = self.Bc.indices[self.Bc.indptr[j]:self.Bc.indptr[j + 1]]
                dn[col] += self.Bc.data[self.Bc.indptr[j]:self.Bc.indptr[j + 1]]
            dn *= free_r
            lp = self.geometry(n + FD_N_M * dn)
            lm = self.geometry(n - FD_N_M * dn)
            per = np.zeros(self.cnt)
            for k in keys:
                per += adj[k] * (lp[k] - lm[k])
            if self.lam:
                kp, km = lp["kappa_h"], lm["kappa_h"]
                per[:-1] += self.lam * ((kp[1:] - kp[:-1]) ** 2 - (km[1:] - km[:-1]) ** 2) / ds
            o = own[grow]
            m = o >= 0
            grad += np.bincount(o[m], weights=per[m], minlength=K)
        grad /= 2 * FD_N_M
        dL = _dlength_dn(self.cor, self.c, n, self.rx, self.rz)
        d_ds = adj["ds"] + self.S_out - (self.lam * self.smooth(ln) / ds if self.lam else 0.0)
        grad += d_ds * (self.Bc.T @ (dL * free_r)) / self.M
        return grad[self.free]


def _sector_job(job: dict) -> dict:
    """One sector descent (picklable): L-BFGS-B on the window objective from
    the round's fitted controls; returns the sector's new controls and the
    window objective before / after (lap-time units)."""
    logs: list = []
    car, cor, topo = job["car"], job["cor"], job["topo"]
    sec = job["sector"]
    obj = _WindowObjective(car, job.get("cor_probe") or cor, topo, job["B"], job["M"], job["lam"],
                           logs.append, job["p"], sec)
    x0 = np.asarray(job["p"], float)[sec["free"]]
    out = obj.value(x0)
    f0 = math.inf if out is None else out[0]
    st: dict = {}
    (f, x, _T), its, why = _descend(obj, x0, job["lo"][sec["free"]], job["hi"][sec["free"]],
                                    job["deadline"], job["name"], [], job["t0"], job["cap"], 0, st)
    res = dict(name=job["name"], k=sec["k"], f0=f0, f=f, x=x0 if x is None else x, its=its, why=why,
               nfev=obj.nfev, loose=obj.loose, log=logs, stats=st)
    if job.get("relax"):                                # a probe: then relax on the real corridor
        obj2 = _WindowObjective(car, cor, topo, job["B"], job["M"], job["lam"], logs.append,
                                obj.full(res["x"]), sec)
        (f2, x2, _), its2, why2 = _descend(obj2, res["x"], job["lo"][sec["free"]], job["hi"][sec["free"]],
                                           job["deadline"], job["name"], [], job["t0"], job["cap"], 0, st)
        res.update(forced_x=res["x"], x=res["x"] if x2 is None else x2, f=f2, its=its + its2, why=why2,
                   nfev=obj.nfev + obj2.nfev)
    return res


def _prepare_job(job: dict) -> dict:
    """A round's set-up for one line (picklable): the B-spline fit on knots
    laid on the line, the full solve of the fitted line on the descent's grid,
    and its sectors."""
    car, cor, topo, M = job["car"], job["cor"], job["topo"], job["M"]
    n, T = job["n"], job["T"]
    B, lo, hi, p0, fit = _fit(car, cor, topo, n, T, _knots(cor, n, CTRL_CORNER_M))
    prev = job.get("param")
    # (a fit that cannot be scored, e.g. kinked, has loss inf: _fit)
    if prev is not None and not (fit["loss_s"] <= FIT_LOSS_S):
        # WHY keep the last round's controls when the re-fit loses: n IS
        # clip(B p) of that parameterisation (no loss), and a lossy re-fit
        # cost up to 1.6 s per round on Le Mans (fix round 4, run 1), time the
        # next descent first had to win back
        B, lo, hi, p0 = prev
        fit = dict(fit, kept_previous=True)
    obj = _Objective(car, cor, topo, B, M, job["lam"], lambda *a: None)
    ln = obj.geometry(obj.n_eval(p0))
    sol = SV.solve(obj.car, ln, MODE, clamp=False, **obj.solve_kw)
    bd = _boundaries(ln, sol)
    secs = _sectors(cor, B, ln, sol, bd) if job.get("sectors", True) else []
    try:
        T_fit = T if fit.get("kept_previous") else lap_time(car, cor, topo, obj.n_of(p0))
    except ValueError:                                  # the round must then beat it with a valid line
        T_fit = math.inf
    return dict(name=job["name"], B=B, lo=lo, hi=hi, p0=p0, fit=fit, sectors=secs, T_fit=T_fit,
                bounds=[d["s"] for d in bd])


def _full_round_job(job: dict) -> dict:
    """One full-lap re-knotting round (fix round 3's descent; picklable)."""
    logs: list = []
    stats, skipped, hist = {}, {}, []
    n, T, its, why, nf, K, loose = _stage(job["car"], job["cor"], job["topo"], job["M"], job["lam"], job["n"],
                                          CTRL_CORNER_M, job["cap"], job["deadline"], job["name"], hist,
                                          job["t0"], logs.append, stats, 0, job["min_gain"], skipped,
                                          rounds_max=1, param=job.get("param"), T_start=job.get("T"))
    return dict(name=job["name"], n=n, T=T, its=its, why=why, nfev=nf, K=K, loose=loose, log=logs,
                param=stats.pop("param", None), stats=stats, skipped=skipped)


def _default_workers() -> int:
    """Worker processes when the caller passes none: all cores but two (the
    app and the OS keep some room), at most 14 (two starts' sectors on Le
    Mans), at least 1."""
    import os
    return max(1, min(14, (os.cpu_count() or 2) - 2))


class _Pool:
    """fn over jobs in worker processes (spawn), results in job order (the
    outcome does not depend on scheduling or on the number of processes).
    One pool per optimise call. If processes cannot be created or a worker
    dies (BrokenProcessPool: no /dev/shm in a container, a sandbox, out of
    memory), the jobs run serially in this process from then on, with a log
    line; the results are the same."""

    def __init__(self, workers: int, log):
        self.workers, self.log, self.ex = max(1, int(workers)), log, None

    def map(self, fn, jobs: list, label: str = "", cost: list | None = None) -> list:
        """`cost`: optional estimate per job; jobs are handed out longest
        first (the round waits for the last one), results in job order."""
        t = _time.time()
        if self.workers > 1 and len(jobs) > 1:
            if cost is not None:
                order = sorted(range(len(jobs)), key=lambda i: (-cost[i], i))
                res = self.map(fn, [jobs[i] for i in order], label)
                out = [None] * len(jobs)
                for i, r in zip(order, res):
                    out[i] = r
                return out
            try:
                if self.ex is None:
                    import multiprocessing as mp
                    from concurrent.futures import ProcessPoolExecutor
                    self.ex = ProcessPoolExecutor(max_workers=self.workers, mp_context=mp.get_context("spawn"))
                out = list(self.ex.map(fn, jobs))
                if label:
                    self.log(f"[optimal-line] {label}: {len(jobs)} jobs in {_time.time() - t:.1f} s "
                             f"({min(self.workers, len(jobs))} processes)")
                return out
            except Exception as e:                      # BrokenProcessPool, OSError, PermissionError ...
                from concurrent.futures.process import BrokenProcessPool
                if not isinstance(e, (BrokenProcessPool, OSError, PermissionError, ImportError, EOFError)):
                    raise
                self.log(f"[optimal-line] worker processes unavailable ({type(e).__name__}: {e}); "
                         "running serially")
                self.close()
                self.workers = 1
        out = [fn(j) for j in jobs]
        if label:
            self.log(f"[optimal-line] {label}: {len(jobs)} jobs in {_time.time() - t:.1f} s (serial)")
        return out

    def close(self):
        if self.ex is not None:
            try:
                self.ex.shutdown(wait=True, cancel_futures=True)
            except Exception:                           # a broken pool may refuse; nothing to keep
                pass
            self.ex = None


# ── Whole-start convergence and apex probes (picklable jobs) ─────────────────

def _job(item):
    """Pool dispatcher: (kind, job) -> the job function's result."""
    kind, job = item
    return {"sector": _sector_job, "full": _full_round_job, "prepare": _prepare_job,
            "probe_full": _probe, "probe": _probe_window_job}[kind](job)


def _converge_many(ctx: dict, lines: dict, pool: "_Pool", log) -> dict:
    """Every line of `lines` {name: (n, lambda)} to convergence, together
    (their jobs share the pool; results do not depend on that).

    Per line, rounds of two kinds (fix round 4):
    - sector round: knots laid on the line, the fit, its sectors (_sectors),
      every sector's window descended in parallel, the sectors' controls
      combined and checked with lap_time (each sector alone, best first, if
      the combination is not faster). A line without two long straights
      (a short lap) has no sectors: its rounds are full-lap rounds.
    - full-lap round: fix round 3's descent over all controls (one
      re-knotting round), run when a sector round gained < the criterion.
    CONVERGED = a FULL-LAP round gains < the criterion (2 ms, ROUND_MIN_GAIN_S;
    `min_gain` overrides): the same rule as before, on the same descent; the
    sector rounds only bring the line there faster. Then the smoothness
    penalty check (lambda scaled down and the rounds go on while the penalty
    on the line is >= SMOOTH_MAX_S, at most 3 times).
    Stops otherwise at SECTOR_ROUNDS_MAX rounds, an iteration cap of a job
    (`cap` given) or the deadline (`budget`, not deterministic).
    Returns {name: {n, T, lam, penalty, lines [(T, n, lam)], converged, why,
    iterations, solves, controls, loose, round_gains_s, criterion_s,
    last_gain_s, hist, skipped, log}}."""
    car, cor, topo, M = ctx["car"], ctx["cor"], ctx["topo"], ctx["M"]
    c = _rows_s(cor)
    tol = ctx["min_gain"] if ctx["min_gain"] is not None else ROUND_MIN_GAIN_S
    st = {}
    for k, (n, lam) in lines.items():
        T = lap_time(car, cor, topo, n)
        st[k] = dict(name=k, n=n, T=T, lam=lam, phase="sector", rounds=0, its=0, nfev=0, loose=0.0,
                     why=None, done=False, lines=[(T, n, lam)], round_gains=[], hist=[], skipped={},
                     K=0, k_re=0, last_gain=None, no_sectors=False, sector_rounds=0, full_rounds=0,
                     param=None, reknot=False)

    def finish(s, why):
        s["done"], s["why"] = True, why

    while True:
        act = [s for s in st.values() if not s["done"]]
        for s in act:
            if _time.time() > ctx["deadline"]:
                finish(s, "budget")
            elif s["rounds"] >= SECTOR_ROUNDS_MAX:
                finish(s, "max_rounds")
        act = [s for s in act if not s["done"]]
        if not act:
            break
        sec_act = [s for s in act if s["phase"] == "sector"]
        full_act = [s for s in act if s["phase"] == "full"]
        preps = pool.map(_job, [("prepare", dict(ctx, n=s["n"], T=s["T"], lam=s["lam"], name=s["name"],
                                                     param=None if s["reknot"] else s["param"]))
                                for s in sec_act]) if sec_act else []
        items, owners = [], []
        for s, pr in zip(sec_act, preps):
            s["prep"] = pr
            s["K"] = pr["B"].shape[1]
            if not pr["sectors"]:
                s["phase"], s["no_sectors"] = "full", True
                full_act.append(s)
                continue
            for sec in pr["sectors"]:
                items.append(("sector", dict(ctx, B=pr["B"], p=pr["p0"], lo=pr["lo"], hi=pr["hi"], lam=s["lam"],
                                             sector=sec, name=f"{s['name']}:sector{sec['k']}")))
                owners.append(s["name"])
        for s in full_act:
            # a sectored line's full-lap round is the convergence check from
            # its own controls (no re-fit loss), capped at FULL_CHECK_ITERS; a
            # line without sectors runs fix round 3's rounds unchanged
            cap = ctx["cap_full"] if (s["no_sectors"] or ctx.get("cap_given")) else FULL_CHECK_ITERS
            items.append(("full", dict(ctx, n=s["n"], T=s["T"], lam=s["lam"], name=s["name"], cap=cap,
                                     param=None if s["no_sectors"] else s["param"])))
            owners.append(s["name"])
        labels = sorted({o for o in owners})
        cost = [len(j["sector"]["free"]) * len(j["sector"]["idx"]) if kind == "sector" else 1e18
                for kind, j in items]
        res = pool.map(_job, items, "round " + ", ".join(
            f"{k} {'sectors' if st[k]['phase'] == 'sector' else 'full lap'}" for k in labels), cost)
        by = {}
        for o, (kind, _), r in zip(owners, items, res):
            by.setdefault(o, []).append((kind, r))
        for name, rs in by.items():
            s = st[name]
            for _, r in rs:
                for ln_ in r["log"]:
                    log(ln_)
                s["its"] += r["its"]
                s["nfev"] += r["nfev"]
                s["loose"] = max(s["loose"], r["loose"])
                s["skipped"].update(r.get("skipped", {}))
            T_old = s["T"]
            s["rounds"] += 1
            if s["phase"] == "sector":
                n_new, T_new, info, p_new = _combine(ctx, s["prep"], [r for _, r in rs])
                s["sector_rounds"] += 1
                capped = any(r["why"] == "max_iter" for _, r in rs) and ctx.get("cap_given")
                budget = any(r["why"] == "budget" for _, r in rs)
                gain = T_old - T_new
                if T_new < T_old:
                    s["n"], s["T"] = n_new, T_new
                    pr_ = s["prep"]
                    s["param"] = (pr_["B"], pr_["lo"], pr_["hi"], p_new)
                    s["lines"].append((T_new, n_new, s["lam"]))
                log(f"[optimal-line] {name}: sector round {s['sector_rounds']}"
                    f"{' (new knots)' if s['reknot'] else ''}, {len(rs)} sectors, "
                    f"{s['K']} controls: {T_old:.4f} -> {s['T']:.4f} s ({info}; {_time.time() - ctx['t0']:.0f} s)")
                s["round_gains"].append(round(gain, 6))
                if budget:
                    finish(s, "budget")
                elif capped:
                    finish(s, "max_iter")
                elif gain < tol and not s["reknot"]:
                    s["reknot"] = True                  # a stall: once more on new knots
                elif gain < tol:
                    s["phase"], s["reknot"] = "full", False
                else:
                    s["reknot"] = False
            else:
                (_, r), = rs
                s["full_rounds"] += 1
                s["K"] = r["K"]
                if r["T"] < T_old:
                    s["n"], s["T"] = r["n"], r["T"]
                    s["param"] = r["param"]
                    s["lines"].append((r["T"], r["n"], s["lam"]))
                gain = T_old - s["T"]
                s["round_gains"].append(round(gain, 6))
                s["last_gain"] = gain
                log(f"[optimal-line] {name}: full-lap round {s['full_rounds']}: {T_old:.4f} -> {s['T']:.4f} s "
                    f"({r['why']}, {r['nfev']} solves; {_time.time() - ctx['t0']:.0f} s)")
                if r["why"] == "budget":
                    finish(s, "budget")
                elif r["why"] == "max_iter" and (s["no_sectors"] or ctx.get("cap_given")):
                    finish(s, "max_iter")
                elif r["why"] == "max_iter":
                    s["phase"] = "sector"                # still descending: back to the sectors
                elif gain < tol:
                    pen = s["lam"] * _smooth_term(_line_fixed(cor, topo, c, s["n"], M))
                    if pen >= SMOOTH_MAX_S and s["lam"] > 0 and s["k_re"] < 3:
                        s["lam"] *= SMOOTH_TARGET_S / pen
                        s["k_re"] += 1
                        log(f"[optimal-line] {name}: penalty {pen:.3f} s on the line: lambda -> {s['lam']:.4g}")
                        s["phase"] = "full" if s["no_sectors"] else "sector"
                    else:
                        finish(s, "converged")
                else:
                    s["phase"] = "full" if s["no_sectors"] else "sector"
            s["hist"].append({"start": name, "iter": s["its"], "round": s["rounds"], "time_s": round(s["T"], 5),
                              "elapsed_s": round(_time.time() - ctx["t0"], 2)})
    out = {}
    for k, s in st.items():
        T, n, lam = min(s["lines"], key=lambda x: x[0])
        out[k] = dict(name=k, n=n, T=T, lam=lam, penalty=lam * _smooth_term(_line_fixed(cor, topo, c, n, M)),
                      lines=s["lines"], converged=s["why"] == "converged", why=s["why"], iterations=s["its"],
                      solves=s["nfev"], controls=s["K"], loose=s["loose"], round_gains_s=s["round_gains"],
                      criterion_s=tol, last_gain_s=s["last_gain"], hist=s["hist"], skipped=s["skipped"],
                      sector_rounds=s["sector_rounds"], full_rounds=s["full_rounds"])
    return out


def _combine(ctx: dict, prep: dict, results: list) -> tuple[np.ndarray, float, str, np.ndarray]:
    """The round's line from its sectors' results: all improved sectors at
    once, checked with lap_time; if that is not faster than the fitted line,
    sector by sector (largest predicted gain first), each kept only when the
    lap time improves. Returns (n, T, a note, the controls p of n)."""
    car, cor, topo = ctx["car"], ctx["cor"], ctx["topo"]
    lo_r, hi_r = _row_bounds(cor)
    B, p0 = prep["B"], prep["p0"]
    n_of = lambda p: np.minimum(np.maximum(B @ p, lo_r), hi_r)      # noqa: E731
    secs = {s["k"]: s for s in prep["sectors"]}
    better = [r for r in results if r["f"] < r["f0"] - 1e-9]
    pred = sum(r["f0"] - r["f"] for r in better)
    T_fit = prep["T_fit"]
    if not better:
        return n_of(p0), T_fit, "no sector improved", p0
    p = p0.copy()
    for r in better:
        p[secs[r["k"]]["free"]] = r["x"]
    n_all = n_of(p)
    try:
        T_all = lap_time(car, cor, topo, n_all)
    except ValueError:
        T_all = math.inf
    if T_all < T_fit:
        return n_all, T_all, f"predicted {pred:.4f} s, combined {T_fit - T_all:.4f} s", p
    p, T_cur, kept = p0.copy(), T_fit, 0
    for r in sorted(better, key=lambda r: (-(r["f0"] - r["f"]), r["k"])):
        q = p.copy()
        q[secs[r["k"]]["free"]] = r["x"]
        try:
            Tq = lap_time(car, cor, topo, n_of(q))
        except ValueError:
            continue
        if Tq < T_cur:
            p, T_cur, kept = q, Tq, kept + 1
    return n_of(p), T_cur, f"predicted {pred:.4f} s, combined slower ({T_all - T_fit:+.4f} s): {kept} kept one by one", p


def _sector_splice(ctx: dict, lines: dict, bnd_s: list, log) -> dict | None:
    """R8 D3 / review round 4 item 2: lap time is close to additive over the
    sectors (boundaries at long straights' top-speed points, `bnd_s`), so per
    sector the faster of the converged lines is taken and the pieces are
    blended over +-SPLICE_BLEND_M on the straights. Returns {n, T, predicted,
    choice {sector: name}, sector_times} or None (one line, or every sector
    from the same line)."""
    car, cor, topo = ctx["car"], ctx["cor"], ctx["topo"]
    names = sorted(lines)
    if len(names) < 2 or len(bnd_s) < 2:
        return None
    bnd = np.sort(np.asarray(bnd_s, float))
    Kb = len(bnd)
    times = {}
    for k in names:
        ln = line_from_offsets(cor, topo, lines[k])
        sol = SV.solve(car, ln, MODE, clamp=False, tables=_ChunkedTables(car, fast=False))
        sec = (np.searchsorted(bnd, np.asarray(ln["lap_dist"]), side="right") - 1) % Kb
        times[k] = np.bincount(sec, weights=ln["ds"] / np.asarray(sol["v"]), minlength=Kb)
    choice = [min(names, key=lambda k: (times[k][j], names.index(k))) for j in range(Kb)]
    if len(set(choice)) < 2:
        log(f"[optimal-line] sector splice: every one of {Kb} sectors is fastest on {choice[0]}")
        return None
    L, c = float(cor["length_m"]), _rows_s(cor)
    stacked = np.stack([np.asarray(lines[k], float) for k in names])
    ci = np.asarray([names.index(k) for k in choice])
    sec_r = (np.searchsorted(bnd, c, side="right") - 1) % Kb
    n = stacked[ci[sec_r], np.arange(len(c))]
    for j in range(Kb):                                 # boundary j: sector j-1 -> sector j
        a, b = ci[(j - 1) % Kb], ci[j]
        if a == b:
            continue
        d = (c - bnd[j] + L / 2) % L - L / 2
        m = np.abs(d) < SPLICE_BLEND_M
        w = 0.5 - 0.5 * np.cos(np.pi * (d[m] + SPLICE_BLEND_M) / (2 * SPLICE_BLEND_M))
        n[m] = stacked[a][m] + w * (stacked[b][m] - stacked[a][m])
    n = clip_to_bounds(cor, n)[0]
    try:
        T = lap_time(car, cor, topo, n)
    except ValueError:
        return None
    pred = float(sum(times[k][j] for j, k in enumerate(choice)))
    log(f"[optimal-line] sector splice: {Kb} sectors from {dict(zip(range(Kb), choice))}: "
        f"predicted {pred:.4f} s, lap {T:.4f} s")
    return dict(n=n, T=T, predicted=pred, choice=dict(enumerate(choice)),
                sector_times={k: [round(float(x), 4) for x in times[k]] for k in names})


def _corners(cor: dict, n: np.ndarray) -> list[dict]:
    """Corners of the line n for the apex probes: rows where the line's own
    |curvature| (5 m Gaussian) peaks above PROBE_KAPPA, at least PROBE_SEP_M
    apart. Per corner: the apex row (the line's furthest point to the inside
    within +-PROBE_FIND_M of the peak), the inside side (-1 left / +1 right),
    and whether that apex is on the inside edge (within 5 cm)."""
    N, step = int(cor["rows"]), float(cor["row_step_m"])
    c = _rows_s(cor)
    lo_r, hi_r = _row_bounds(cor)
    px, pz = world_at(cor, c, n)
    kap = int(cor["normal_sign"]["value"]) * gaussian_filter1d(_menger(px, pz), 5.0 / step, mode="wrap")
    a = np.abs(kap)
    sep = int(round(PROBE_SEP_M / step))
    peak = (a >= PROBE_KAPPA) & (a >= maximum_filter1d(a, size=2 * sep + 1, mode="wrap"))
    out = []
    for r in np.flatnonzero(peak):
        side = -1 if kap[r] > 0 else 1                      # left turn: inside is left (n < 0)
        w = (np.arange(r - int(PROBE_FIND_M / step), r + int(PROBE_FIND_M / step) + 1)) % N
        ap = int(w[np.argmin(n[w] * -side)]) if side > 0 else int(w[np.argmin(n[w])])
        edge = (n[ap] - lo_r[ap] < 0.05) if side < 0 else (hi_r[ap] - n[ap] < 0.05)
        out.append({"row": int(r), "apex_row": ap, "s": float(c[ap]), "side": side,
                    "at_edge": bool(edge), "n_apex": float(n[ap])})
    return out


def _probe_corridor(cor: dict, n: np.ndarray, cn: dict, d: float) -> tuple[dict, str]:
    """The corridor with one corner's apex forced `d` m wider (apex on the
    inside edge: the inside bound moved in) or tighter (apex off the edge:
    the outside bound moved to d past the apex towards the inside), over
    +-PROBE_HALF_M around the apex row."""
    N, step = int(cor["rows"]), float(cor["row_step_m"])
    lo_r, hi_r = _row_bounds(cor)
    lo2, hi2 = lo_r.copy(), hi_r.copy()
    rows = (np.arange(-int(PROBE_HALF_M / step), int(PROBE_HALF_M / step) + 1) + cn["apex_row"]) % N
    side, na = cn["side"], cn["n_apex"]
    if cn["at_edge"]:
        kind = "wider"
        if side < 0:
            lo2[rows] = np.minimum(lo_r[rows] + d, hi_r[rows] - 0.2)
        else:
            hi2[rows] = np.maximum(hi_r[rows] - d, lo_r[rows] + 0.2)
    else:
        kind = "tighter"
        if side < 0:
            hi2[rows] = np.maximum(np.minimum(hi_r[rows], na - d), lo_r[rows] + 0.05)
        else:
            lo2[rows] = np.minimum(np.maximum(lo_r[rows], na + d), hi_r[rows] - 0.05)
    out = dict(cor)
    out["b_left"], out["b_right"] = -lo2, hi2
    return out, kind


def _probe(job: dict) -> dict:
    """One apex probe: descend on the probe corridor from the base line (put
    inside it), then relax on the real corridor (both capped at PROBE_ITERS)."""
    logs: list = []
    car, cor, topo, M, lam = job["car"], job["cor"], job["topo"], job["M"], job["lam"]
    pc, kind = _probe_corridor(cor, job["n"], job["corner"], job["d"])
    # WHY a smooth shift, not just a clip into the probe corridor: a clip
    # creases the line where it meets the moved bound (24 deg bank probe:
    # 36.47 -> 37.71 s at the start, and 80 iterations did not recover)
    cn, c, L = job["corner"], _rows_s(cor), float(cor["length_m"])
    dist = np.abs((c - cn["s"] + L / 2) % L - L / 2)
    bump = 0.5 - 0.5 * np.cos(np.pi * np.clip((PROBE_HALF_M + 40.0 - dist) / 40.0, 0.0, 1.0))
    sgn = -cn["side"] if kind == "wider" else cn["side"]
    n0 = clip_to_bounds(pc, job["n"] + sgn * job["d"] * bump)[0]
    name = f"probe{job['k']}:{kind}"
    st1, st2, sk = {}, {}, {}
    try:
        cap = min(PROBE_ITERS, job["cap"])
        n1, T1, i1, w1, f1, _, _ = _stage(car, pc, topo, M, lam, n0, CTRL_CORNER_M, cap,
                                          job["deadline"], name, [], job["t0"], logs.append, st1, 0,
                                          job["min_gain"], sk)
        n2, T2, i2, w2, f2, _, _ = _stage(car, cor, topo, M, lam, n1, CTRL_CORNER_M, cap,
                                          job["deadline"], name, [], job["t0"], logs.append, st2, i1,
                                          job["min_gain"], sk)
    except ValueError as e:
        return dict(k=job["k"], kind=kind, ok=False, note=str(e), solves=0, log=logs)
    return dict(k=job["k"], kind=kind, ok=True, n=n2, T=T2, forced_T=T1, solves=f1 + f2,
                stopped=w2, converged=(w2 == "converged"), log=logs, skipped=sk)


def _probe_window_job(job: dict) -> dict:
    """One apex probe on its sector's window (fix round 4): the line shifted
    smoothly by d at the corner (as _probe), descended on the probe corridor,
    relaxed on the real one, then scored with lap_time on the whole lap."""
    car, cor, topo = job["car"], job["cor"], job["topo"]
    B, p0, sec, cn, d = job["B"], job["p"], job["sector"], job["corner"], job["d"]
    lo_r, hi_r = _row_bounds(cor)
    n_fit = np.minimum(np.maximum(B @ p0, lo_r), hi_r)
    pc, kind = _probe_corridor(cor, n_fit, cn, d)
    c, L = _rows_s(cor), float(cor["length_m"])
    dist = np.abs((c - cn["s"] + L / 2) % L - L / 2)
    bump = 0.5 - 0.5 * np.cos(np.pi * np.clip((PROBE_HALF_M + 40.0 - dist) / 40.0, 0.0, 1.0))
    sgn = -cn["side"] if kind == "wider" else cn["side"]
    delta = clip_to_bounds(pc, n_fit + sgn * d * bump)[0] - n_fit
    free = sec["free"]
    Bf = B.tocsc()[:, free]
    x0 = np.clip(p0[free] + lsq_linear(Bf, delta, method="trf", lsq_solver="lsmr", tol=1e-10).x,
                 job["lo"][free], job["hi"][free])
    p = p0.copy()
    p[free] = x0
    name = f"probe{job['k']}:{kind}"
    r = _sector_job(dict(job, p=p, cor_probe=pc, relax=True, name=name))
    out = dict(k=job["k"], kind=kind, ok=True, solves=r["nfev"], log=r["log"], stopped=r["why"],
               converged=r["why"] == "converged", its=r["its"])
    try:
        pf = p.copy()
        pf[free] = r["forced_x"]
        out["forced_T"] = lap_time(car, cor, topo, clip_to_bounds(pc, B @ pf)[0])
        pr = p.copy()
        pr[free] = r["x"]
        out["n"] = np.minimum(np.maximum(B @ pr, lo_r), hi_r)
        out["T"] = lap_time(car, cor, topo, out["n"])
    except ValueError as e:
        return dict(k=job["k"], kind=kind, ok=False, note=str(e), solves=r["nfev"], log=r["log"])
    return out


def _splice(base: np.ndarray, other: np.ndarray, c: np.ndarray, L: float, s0: float) -> np.ndarray:
    """base with `other` around s0 (+-PROBE_SPLICE_M, cosine blends of 20 m)."""
    d = np.abs((c - s0 + L / 2) % L - L / 2)
    w = np.clip((PROBE_SPLICE_M + 20.0 - d) / 20.0, 0.0, 1.0)
    w = 0.5 - 0.5 * np.cos(np.pi * w)
    return base + w * (other - base)


# R9 D2 revised (user, 12/7/2026): the wall-clock budget scales with the
# track: max(BUDGET_MIN_S, BUDGET_S_PER_KM * layout km) (2.7 min per km; COTA
# 5.5 km -> 900 s, Le Mans 13.6 km -> 2207 s); the 2 ms rule is unchanged
BUDGET_MIN_S = 900.0
BUDGET_S_PER_KM = 162.0


def default_budget_s(cor: dict) -> float:
    """optimise's budget when the caller passes none (spec §11 R9)."""
    return max(BUDGET_MIN_S, BUDGET_S_PER_KM * float(cor["length_m"]) / 1000.0)


def _from_converged_run(cands_row, conv_times: dict) -> bool:
    """True when (T, run) is the final line of a run that converged."""
    T, run = cands_row
    return run is not None and run in conv_times and T == conv_times[run]


def _pick_result(cands: list, conv_times: dict) -> tuple:
    """optimise's result among its candidates (T, start order, start, n, via,
    lambda, run): the fastest; on an equal time, one that is the final line
    of a converged run, then the start order, then the list order.
    PREVIOUSLY the key was (T, start order) only: on COTA 11/9 the raw sector
    splice and its converged re-run ended on the same 124.9088 s, the raw
    candidate (appended first, run None) won, and the result read "not
    converged" with no range although a converged run gave that line
    (12/12/2026)."""
    return min(cands, key=lambda x: (x[0], 0 if _from_converged_run((x[0], x[6]), conv_times) else 1, x[1]))


def optimise(car, cor: dict, topo: dict | None, starts: dict, budget_s: float | None = None,
             log=print, max_iter: int | None = None, round_min_gain_s: float | None = None,
             workers: int | None = None, apex_probes: bool = True) -> dict:
    """Minimum lap time from the starts (§5.3, R4, R8 D3). `starts`: {name: n
    per corridor row} (A = min_curvature, B = the driven line, extra starts
    from laps that beat the line; each clipped to the bounds first).

    Schedule (fix round 4):
    1. EVERY start to convergence (_converge_many: sector rounds in parallel
       worker processes, then full-lap re-knotting rounds; converged = a
       full-lap round gains < 2 ms; lambda scaled down while the smoothness
       penalty on the line is >= 0.05 s).
    2. Sector splice (review round 4 item 2): the converged lines differ by
       local optima (COTA, fix round 3: A 122.757 vs B 121.451 s); per
       sector the faster line's piece is taken (_sector_splice) and the
       spliced line converged again ("splice").
    3. Apex probes on the best line (`apex_probes`): per corner whose apex is
       ON the inside edge, the apex forced PROBE_D_M wider on the corner's
       sector window, then relaxed on the real corridor; improving probes are
       spliced in one by one (kept when lap_time improves) and the merged line
       converged again ("probes"). WHY only corners at the edge and one
       depth (review round 4, D2): the probes exist to cross the ridge to a
       wider apex where a bank pays (apex investigation Q4); "tighter"
       probes of off-edge apexes never won in the fix-round-3 runs.
    Every raw start and every line of every round is a candidate; the result
    is the best by lap_time(), so time_s <= every start's own time (V-T1).

    D3: `time_range_s` = [best, worst] over the CONVERGED runs: each start,
    the splice and the probes re-convergence (`converged_times_s`,
    `converged_lines`). The forced probe variants are NOT in it; they are in
    `probes` (one entry per probe with its time and whether it converged).

    `workers`: processes (None: _default_workers(), all cores but two, <= 14);
    1 = serial in this process. Results do not depend on it.
    Stopping: convergence (2 ms rule, `round_min_gain_s` overrides), the caps
    (SECTOR_ROUNDS_MAX rounds; `max_iter` per descent job when given, else
    SECTOR_ITERS per sector job and ITERS_FINE per full-lap round); the wall
    clock (budget_s; None = default_budget_s(cor), spec §11 R9) is a safety
    net: a run it stops is `deterministic: False`.

    lambda (§5.3): calibrated so the penalty is SMOOTH_TARGET_S on the DRIVEN
    line (B); without B on the first start that is not A, else on the
    centre line. `lambda` and `smooth_penalty_s` are those of the run that
    produced the result (review round 4 item 6).

    `converged` (review round 5): True only when the result IS the final line
    of a run that converged under the 2 ms rule (a start, the splice or the
    probes re-convergence); then convergence_criterion_s /
    converged_round_gain_s are that run's. Otherwise (a budget- or cap-stopped
    run, a raw start, a probe variant gave the best time) converged is False,
    `via` says which, those two are None and time_range_s still spans the
    converged runs only (the result may lie outside it). A stage skipped for
    the deadline (splice, probes) is in `stopped` as "budget".

    Returns {n, time_s, start, via, converged, history, starts {name: best time from it},
     start_raw, time_range_s, converged_times_s, converged_lines, probes,
     splice, lambda, lambda_line, smooth_penalty_s, controls, solves,
     iterations, stopped, deterministic, adjoint_loose_share, skipped,
     convergence_criterion_s, converged_round_gain_s, workers, elapsed_s}."""
    t0 = _time.time()
    if budget_s is None:
        budget_s = default_budget_s(cor)
    deadline = t0 + budget_s
    if not starts:
        raise ValueError("optimise needs at least one start")
    cor, topo = _arrays(cor), _arrays(topo)
    c = _rows_s(cor)
    L = float(cor["length_m"])
    names, raw, raw_times, skipped = [], {}, {}, {}
    for k in starts:
        n0 = clip_to_bounds(cor, starts[k])[0]
        try:
            raw_times[k] = lap_time(car, cor, topo, n0)
        except ValueError as e:                       # §11 R5 on a wild start
            skipped[k] = f"start skipped: {e}"
            log(f"[optimal-line] start {k} skipped: {e}")
            continue
        names.append(k)
        raw[k] = n0
    if not names:
        raise ValueError("optimise: no start can be solved (" + "; ".join(skipped.values()) + ")")
    cal = "B" if "B" in raw else next((k for k in names if k != "A"), None)
    n_cal = raw[cal] if cal else clip_to_bounds(cor, np.zeros(int(cor["rows"])))[0]
    cal = cal or "centre"
    M = max(int(round(_path_length(cor, c, n_cal) / SV.DS)), 8)
    S_cal = _smooth_term(_line_fixed(cor, topo, c, n_cal, M))
    lam0 = SMOOTH_TARGET_S / S_cal if S_cal > 0 else 0.0
    workers = _default_workers() if workers is None else max(1, int(workers))
    log(f"[optimal-line] {len(names)} start(s), {cor['rows']} rows, grid {M}, "
        f"lambda {lam0:.4g} ({SMOOTH_TARGET_S} s on the {cal} line), workers {workers}")
    order = {nm: i for i, nm in enumerate(names)}
    # candidates: (T, start order, start name, n, via, lambda, converged-run key or None)
    cands = [(raw_times[k], order[k], k, raw[k], "start", lam0, None) for k in names]
    hist = [{"start": k, "iter": 0, "time_s": round(raw_times[k], 5), "elapsed_s": 0.0} for k in names]
    out_starts = dict(raw_times)
    cap_given = max_iter is not None
    ctx = dict(car=car, cor=cor, topo=topo, M=M, deadline=deadline, t0=t0, min_gain=round_min_gain_s,
               cap=(max_iter if cap_given else SECTOR_ITERS), cap_given=cap_given)
    ctx_full_cap = max_iter if cap_given else ITERS_FINE
    pool = _Pool(workers, log)
    solves, iters, ctrls, loose, stopped = 0, {}, {}, 0.0, {}
    conv_lines, conv_times, conv_crit = {}, {}, {}

    def absorb(res: dict, owner_of=None):
        nonlocal solves, loose
        for k, r in res.items():
            owner = owner_of or k
            hist.extend(r["hist"])
            solves += r["solves"]
            iters[k] = iters.get(k, 0) + r["iterations"]
            ctrls[k] = r["controls"]
            loose = max(loose, r["loose"])
            skipped.update(r["skipped"])
            stopped[k] = r["why"]
            for T_, n_, lam_ in r["lines"]:
                cands.append((T_, order[owner], owner, n_, k if owner_of else "converge", lam_, k))
            if r["converged"]:
                conv_lines[k], conv_times[k] = r["n"], r["T"]
                conv_crit[k] = (r["criterion_s"], r["last_gain_s"])
            log(f"[optimal-line] {k}: -> {r['T']:.4f} s ({r['why']}, {r['solves']} solves, "
                f"{r['sector_rounds']} sector + {r['full_rounds']} full-lap rounds)")

    try:
        # 1. every start to convergence
        # (a full-lap round's iteration cap is ITERS_FINE unless max_iter is given)
        ctx["cap_full"] = ctx_full_cap
        res = _converge_many(ctx, {k: (raw[k], lam0) for k in names}, pool, log)
        absorb(res)
        for k in names:
            out_starts[k] = min(out_starts[k], res[k]["T"])
        best_k = min(names, key=lambda k: (res[k]["T"], order[k]))
        nb, Tb, lam_b = res[best_k]["n"], res[best_k]["T"], res[best_k]["lam"]

        # 2. sector splice of the converged lines
        splice = None
        if len(names) > 1 and _time.time() >= deadline:
            # PREVIOUSLY a stage skipped for the deadline left no trace, so
            # `deterministic` read True (review round 5 item 2). Fix: recorded.
            stopped["splice"] = "budget"
        elif len(names) > 1:
            prep = _prepare_job(dict(ctx, n=nb, T=Tb, lam=lam_b, name=best_k))
            sp = _sector_splice(ctx, {k: res[k]["n"] for k in names}, prep["bounds"], log)
            if sp is not None:
                splice = dict(time_s=sp["T"], predicted_s=sp["predicted"], choice=sp["choice"],
                              sector_times=sp["sector_times"], before_s=Tb)
                cands.append((sp["T"], order[best_k], best_k, sp["n"], "splice-raw", lam_b, None))
                tol = round_min_gain_s if round_min_gain_s is not None else ROUND_MIN_GAIN_S
                if sp["predicted"] < Tb - tol:
                    r2 = _converge_many(ctx, {"splice": (sp["n"], lam_b)}, pool, log)
                    absorb(r2, owner_of=best_k)
                    splice.update(converged_time_s=r2["splice"]["T"], converged=r2["splice"]["converged"])
                    if r2["splice"]["T"] < Tb:
                        nb, Tb, lam_b = r2["splice"]["n"], r2["splice"]["T"], r2["splice"]["lam"]

        # 3. apex probes on the best line
        probes = []
        if apex_probes and _time.time() >= deadline:
            stopped["probes"] = "budget"                 # (as the splice above)
        elif apex_probes:
            prep = _prepare_job(dict(ctx, n=nb, T=Tb, lam=lam_b, name="probes"))
            corners = [cn for cn in _corners(cor, nb) if cn["at_edge"]]
            items, pairs = [], []
            for i, cn in enumerate(corners):
                for d in PROBE_D_M:
                    sec = next((s for s in prep["sectors"]
                                if _cyc(cn["s"], s["s_from"], L) < (_cyc(s["s_to"], s["s_from"], L) or L)), None)
                    if sec is not None:
                        items.append(("probe", dict(ctx, B=prep["B"], p=prep["p0"], lo=prep["lo"], hi=prep["hi"],
                                                    lam=lam_b, sector=sec, corner=cn, d=d, k=len(pairs))))
                    else:                                # no sectors: the full-lap probe
                        items.append(("probe_full", dict(ctx, cap=min(PROBE_ITERS, ctx["cap"] if cap_given
                                                                      else PROBE_ITERS),
                                                         lam=lam_b, n=nb, corner=cn, d=d, k=len(pairs))))
                    pairs.append((cn, d))
            pres = pool.map(_job, items, f"apex probes ({len(corners)} corners at the edge)") if items else []
            merged, Tm = nb, Tb
            for pr, (cn, d_) in sorted(zip(pres, pairs), key=lambda x: (x[0].get("T", math.inf), x[0]["k"])):
                for ln_ in pr["log"]:
                    log(ln_)
                solves += pr["solves"]
                info = {"corner_s": round(cn["s"], 1), "kind": pr["kind"], "d_m": d_, "at_edge": cn["at_edge"],
                        "ok": pr["ok"]}
                if pr["ok"]:
                    skipped.update(pr.get("skipped", {}))
                    info.update(time_s=pr["T"], forced_time_s=pr["forced_T"], gain_s=Tb - pr["T"],
                                converged=pr["converged"], stopped=pr["stopped"])
                    stopped[f"probe{pr['k']}"] = pr["stopped"]
                    cands.append((pr["T"], order[best_k], best_k, pr["n"], f"probe{pr['k']}", lam_b, None))
                    if Tb - pr["T"] > ROUND_MIN_GAIN_S:
                        trial = clip_to_bounds(cor, _splice(merged, pr["n"], c, L, cn["s"]))[0]
                        try:
                            Tt = lap_time(car, cor, topo, trial)
                        except ValueError:
                            Tt = math.inf
                        info["spliced"] = bool(Tt < Tm - ROUND_MIN_GAIN_S)
                        if info["spliced"]:
                            merged, Tm = trial, Tt
                else:
                    info["note"] = pr.get("note")
                probes.append(info)
            if Tm < Tb - ROUND_MIN_GAIN_S:
                cands.append((Tm, order[best_k], best_k, merged, "probes-merged", lam_b, None))
                r3 = _converge_many(ctx, {"probes": (merged, lam_b)}, pool, log)
                absorb(r3, owner_of=best_k)
            log(f"[optimal-line] apex probes: {len(corners)} corners at the edge, "
                f"{sum(1 for p in probes if p.get('spliced'))} spliced, {Tb:.4f} -> {Tm:.4f} s")
    finally:
        pool.close()

    T_best, _, name_best, n_best, via, lam_res, run = _pick_result(cands, conv_times)
    # converged: the result IS the final line of a run that converged under
    # the 2 ms rule; crit / last_gain only from such a run.
    # PREVIOUSLY they were copied from the splice re-convergence even when the
    # budget had stopped it (COTA 120.676 s, outside time_range_s; review round
    # 5 item 1). Fix: an unconverged best says so (converged False, via).
    converged = _from_converged_run((T_best, run), conv_times)
    crit, last_gain = conv_crit[run] if converged else (None, None)
    n_best, _ = clip_to_bounds(cor, n_best)
    pen_best = lam_res * _smooth_term(_line_fixed(cor, topo, c, n_best, M))
    rng = [float(min(conv_times.values())), float(max(conv_times.values()))] if conv_times else None
    log(f"[optimal-line] result {T_best:.4f} s from {name_best} via {via}, "
        f"{'converged' if converged else 'NOT converged'} ({solves} solves, "
        f"{_time.time() - t0:.0f} s); converged range {rng}")
    for k in names:
        out_starts[k] = min(out_starts[k], *(T_ for T_, _, nm, _, _, _, _ in cands if nm == k))
    return dict(n=n_best, time_s=float(T_best), start=name_best, via=via, converged=bool(converged),
                history=hist,
                starts=out_starts, start_raw=raw_times, time_range_s=rng, converged_times_s=conv_times,
                converged_lines=conv_lines, probes=probes, splice=splice,
                **{"lambda": lam_res}, lambda_line=cal, smooth_penalty_s=pen_best,
                controls=ctrls, solves=solves, iterations=iters, stopped=stopped,
                deterministic=all(v != "budget" for v in stopped.values()),
                adjoint_loose_share=loose, skipped=skipped,
                convergence_criterion_s=crit, converged_round_gain_s=last_gain, workers=workers,
                elapsed_s=round(_time.time() - t0, 2))


# ── Inputs on the optimal line (design §7, §11 R1; plan Task 8) ──────────────
#
# WHY here and not in ideal_inputs.py: the maps and their rules are the ideal
# lap's (ideal_inputs.inputs_on_line, untouched, so every /ideal-lap result
# stays as it was); what is new is only how the optimal line is fed to them.
# No I/O, like the rest of this module (ideal_inputs is imported lazily: the
# optimiser's worker processes never need it).

OPT_RESID_NOTE = "the steering residual is learned on your line and is off on the optimal line"
OPT_INPUTS_NOTE = ("Inputs on the optimal line: the brake and throttle that would drive the optimal line's speed, "
                   "and a steering reference from its path curvature, from the maps fitted on your laps of this "
                   "recording; " + OPT_RESID_NOTE + ". The throttle here is step-shaped (the absolute map, "
                   "no delta form: there is no driven lap on this line), not an instruction to stab the throttle.")
OPT_UNCHECKED_NOTE = " The maps were not checked against your lap here (no reproduce result was given)."


def _window_mask_mod(ld, s0, s1, L):
    """corner_events' window mask on a [0, L) grid; s0 / s1 taken mod L (a
    window across the line has s1 < s0)."""
    ld = np.asarray(ld, float)
    s0, s1 = float(s0) % L, float(s1) % L
    return (ld >= s0) & (ld <= s1) if s1 >= s0 else (ld >= s0) | (ld <= s1)


def _periodic_on(x, xp, fp, L):
    """fp(xp) at x, xp / x taken mod L (closed lap); xp need not be sorted,
    repeated places keep their first sample."""
    xp = np.mod(np.asarray(xp, float), L)
    fp = np.asarray(fp, float)
    o = np.argsort(xp, kind="stable")
    xp, fp = xp[o], fp[o]
    keep = np.concatenate([[True], np.diff(xp) > 0])
    ok = keep & np.isfinite(fp)
    return np.interp(np.mod(np.asarray(x, float), L), xp[ok], fp[ok], period=L)


def _nearest_on(p, ld, L):
    """Grid index nearest to each place p on the closed lap (ld increasing in [0, L))."""
    p = np.mod(np.asarray(p, float), L)
    ld = np.asarray(ld, float)
    n = len(ld)
    k = np.clip(np.searchsorted(ld, p), 0, n)
    lo, hi = (k - 1) % n, k % n
    d_lo = np.abs((p - ld[lo] + L / 2) % L - L / 2)
    d_hi = np.abs((ld[hi] - p + L / 2) % L - L / 2)
    return np.where(d_hi < d_lo, hi, lo).astype(int)


def _corner_rows_in(corners: list, L: float) -> list:
    """corner_events' rows from (n, name, s0, s1) tuples (corner_windows) or
    dicts (kind / n / name / s0 / s1 / where / gain_s); s0 / s1 mod L."""
    out = []
    for c in corners or []:
        if isinstance(c, dict):
            if c.get("kind", "corner") != "corner":
                continue
            d = dict(c, kind="corner")
        else:
            k, name, s0, s1 = c
            d = {"kind": "corner", "n": int(k), "name": str(name), "s0": float(s0), "s1": float(s1),
                 "where": None, "gain_s": None}
        d["s0"], d["s1"] = float(d["s0"]) % L, float(d["s1"]) % L
        d.setdefault("where", None)
        d.setdefault("gain_s", None)
        out.append(d)
    return out


def inputs_on_optimal(car, ln_opt: dict, sol: dict, maps, corners: list, L: float, car_class: str, *,
                      you: dict | None = None, refused: dict | None = None, points_ld=None) -> dict:
    """The ideal inputs on the optimal line (design §7): the /ideal-lap
    `inputs` block's shape where it applies. Never raises: a failure is the
    block's own insufficient_data.

    car: the file's car (its drag / power: the pedal maps were fitted with
    them). ln_opt: line_geometry.line_from_offsets of the optimal line (s, ds,
    ks, grade, lap_dist = corridor s per grid point). sol: the solve of that
    line with the same model as its time ({v, binding}; optimal_line_file.
    _solved). maps: ideal_inputs.InputMaps of the file (fit_input_maps, as the
    ideal lap fits them). corners: (n, name, s0, s1) in corridor s
    (optimal_line_file.corner_windows) or corner dicts. L: the corridor
    length (lap_dist's period). car_class: kept for the block's shape (the
    steering limit belongs to the reproduce check, which is your lap's).
    you: your lap on the corridor, raw samples {lap_dist (corridor s), brk,
    thr (% pedal, 0.2 s smoothed), v (m/s)}: the corner rows' "you" side and
    trace brk_ref / thr_ref (None: the rows have the optimal side only).
    refused: {input: reason} of inputs the ideal lap's reproduce check refused
    on your lap (its block's reproduce.refused); those are not served here
    either (None: not checked, said in the note).
    points_ld: corridor s of the points to put the trace on (None: the
    optimal line's own grid).

    Fed as the maps were fitted (§11 R1): ks for steering and the KINEMATIC
    gy = ks v^2 / g for the understeer and throttle maps (inputs_on_line
    forms it from ks; the bank's gy0 / gz0 are never passed), gxt the
    profile's kinematic one (ideal_lap._kinematic_gxt), ref = None (no delta
    form: there is no driven lap on this line) and no steering residual:
    r(Lap Dist) is learned on your line (OPT_RESID_NOTE). Binding code `yaw`
    (R12) is a cornering-limited point like front / rear: the mode follows
    the state's gxt, only power / traction set the throttle flat.
    The corner rows' "ideal" side is the optimal line's; places are corridor s."""
    from . import ideal_inputs as II
    try:
        return II._clean(_inputs_on_optimal(II, car, ln_opt, sol, maps, corners, L, car_class, you, refused,
                                            points_ld))
    except Exception as exc:               # never fails the comparison
        out = II._empty_block(f"inputs on the optimal line failed: {type(exc).__name__}: {exc}")
        out["note"] = OPT_INPUTS_NOTE
        return out


def _inputs_on_optimal(II, car, ln_opt, sol, maps, corners, L, car_class, you, refused, points_ld) -> dict:
    L = float(L)
    v = np.asarray(sol["v"], float)
    ds = float(ln_opt["ds"])
    grade = np.asarray(ln_opt["grade"], float)
    gxt = (np.roll(v, -1) ** 2 - v ** 2) / (2 * G * ds) + grade + car.drag(v)
    code = sol.get("binding")
    # WHY only these keys: inputs_on_line takes gy from ks (kinematic, R1)
    # whatever else the line holds, and without lap_dist it applies no
    # residual. p_off (A1's measured power) belongs to a driven lap: none here.
    ln = {"s": np.asarray(ln_opt["s"], float), "ds": ds, "ks": np.asarray(ln_opt["ks"], float), "grade": grade}
    got = II.inputs_on_line(car, ln, v, gxt, code, maps, None)

    out_key = {"brake": "brk", "throttle": "thr", "steer": "steer"}
    why, keep = {}, {}
    for k in II.INPUT_KEYS:
        if getattr(maps, k) is None or got[out_key[k]] is None:
            why[k] = maps.refused.get(k) or f"no {k} map"
        elif refused and refused.get(k):
            why[k] = refused[k]                # the map does not reproduce your lap (ideal lap's check)
        else:
            keep[k] = np.asarray(got[out_key[k]], float)
    brk_i, thr_i, steer_i = keep.get("brake"), keep.get("throttle"), keep.get("steer")
    # no residual block when no steering is served (no map, or refused on your lap)
    resid = None
    if steer_i is not None and got["steer_residual"] is not None:
        resid = {"applied": False, "applied_share": 0.0, "note": OPT_RESID_NOTE}

    ld = np.asarray(ln_opt["lap_dist"], float)
    yb = yt = yv = None
    if you is not None:
        yld = you["lap_dist"]
        put = lambda key: None if you.get(key) is None else _periodic_on(ld, yld, you[key], L)   # noqa: E731
        yb, yt, yv = put("brk"), put("thr"), put("v")

    if points_ld is None:
        p, near = ld, np.arange(len(ld))
        at = lambda a: np.asarray(a, float)                       # noqa: E731
    else:
        p = np.mod(np.asarray(points_ld, float), L)
        near = _nearest_on(p, ld, L)
        at = lambda a: _periodic_on(p, ld, a, L)                  # noqa: E731
    pts = lambda a, nd: None if a is None else np.round(at(a), nd)   # noqa: E731
    trace = {"lap_dist": np.round(p, 2), "v_kmh": pts(3.6 * v, 2),
             "brk_ref": pts(yb, 2), "brk_ideal": pts(brk_i, 2),
             "thr_ref": pts(yt, 2), "thr_ideal": pts(thr_i, 2),
             "steer_ref": None, "steer_ideal": pts(steer_i, 4),
             "mode_ideal": II._trace_mode(got["mode"], near, brk_i is not None, thr_i is not None),
             "abs_ideal": np.asarray(got["abs"], bool)[near] if brk_i is not None else None,
             "tc_ideal": np.asarray(got["tc"], bool)[near] if thr_i is not None else None}

    # corner events (brake point, throttle on, full throttle, ...) of the
    # optimal line next to yours, both on the optimal grid's corridor s.
    # WHY your speed for your side: your events after YOUR minimum; without
    # your lap the optimal speed stands in (no "you" events then anyway).
    crn = _corner_rows_in(corners, L)
    rows = II.corner_events(ld, L, crn, {"brk_ref": yb, "thr_ref": yt},
                            {"brk": brk_i, "thr": thr_i,
                             "mode": II._corner_mode(got["mode"], brk_i is not None, thr_i is not None)},
                            v if yv is None else yv, v, {}, _window_mask_mod)

    if brk_i is None and thr_i is None:
        status = "insufficient_data"
    elif len(keep) == len(II.INPUT_KEYS):
        status = "ok"
    else:
        status = "partial"
    reason = None if not why else "; ".join(f"{k}: {why[k]}" for k in II.INPUT_KEYS if k in why)
    note = OPT_INPUTS_NOTE + ("" if refused is not None else OPT_UNCHECKED_NOTE)
    return {"status": status, "reason": reason,
            "maps": {k: (None if getattr(maps, k) is None else getattr(maps, k).to_dict()) for k in II.INPUT_KEYS},
            "reproduce": {"checked": refused is not None, "refused": why, "steer_residual": resid},
            "steer_residual": resid, "trace": trace, "corners": rows, "car_class": car_class,
            "lap_dist_frame": "corridor", "note": note}


# ── the /trackmap frame (design §8, plan Task 9) ─────────────────────────────

FRAME_RMS_MAX_M = 0.5              # §8: refuse the frame above this RMS


def frame_fit(world_xz, trackmap_xz) -> tuple[np.ndarray, np.ndarray, float]:
    """(A, b, rms): the 2D affine map p_map = A @ p_world + b (least squares,
    reflection allowed: the trackmap negates latitude) from paired points
    (k, 2) of world Pos X/Z and their /trackmap x/z; rms = the root mean
    square distance (m) of the fitted points from their targets. Pairs with a
    non-finite value are left out; fewer than 3 pairs -> rms inf."""
    w = np.asarray(world_xz, float).reshape(-1, 2)
    t = np.asarray(trackmap_xz, float).reshape(-1, 2)
    ok = np.isfinite(w).all(axis=1) & np.isfinite(t).all(axis=1)
    w, t = w[ok], t[ok]
    if len(w) < 3:
        return np.eye(2), np.zeros(2), math.inf
    X = np.column_stack([w, np.ones(len(w))])
    M, *_ = np.linalg.lstsq(X, t, rcond=None)
    A, b = M[:2].T.copy(), M[2].copy()
    r = X @ M - t
    return A, b, float(np.sqrt(np.mean(np.sum(r * r, axis=1))))
