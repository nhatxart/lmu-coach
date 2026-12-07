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
from .line_geometry import _menger, line_from_offsets
from .track_corridor import world_at
from .track_topography import _row_centres

OPTIMAL_LINE_VERSION = 1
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
# start fit (fix round 3): refine knots while the fit is slower than its line by more than
FIT_LOSS_S = 2e-3
FIT_RES_M = 0.01                 # rows missing the line by more than this mark their interval
FIT_REFINE_MAX = 4
TABLE_THREADS = 4                # threads for the solver's demand tables in the descent
TABLE_CHUNK_MIN = 400            # grid points per thread at least
# apex probes (fix round 3, apex investigation proposal 2)
PROBE_KAPPA = 1.0 / 250.0       # a corner: the line's |curvature| peaks above this
PROBE_SEP_M = 60.0               # corners at least this far apart
PROBE_FIND_M = 60.0              # the apex is searched +- this around the peak
PROBE_HALF_M = 30.0              # the bound is moved over +- this around the apex
PROBE_D_M = (2.0, 4.0)           # wider / tighter by (each a probe)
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

def lap_time(car, cor: dict, topo: dict | None, n) -> float:
    """The plain model's lap time (s) on the line n: line_from_offsets on its
    default 2 m grid, ideal_solver.solve(car, ln, "balanced", clamp=False);
    no p_off, no v_clamp (§5)."""
    ln = line_from_offsets(_arrays(cor), _arrays(topo), np.asarray(n, float))
    return float(SV.solve(car, ln, MODE, clamp=False)["time"])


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


def _adjoint(car, ln: dict, sol: dict, debug: bool = False, ab=None) -> dict:
    """dT/d(ks, kv, gy0, gz0, grade) per grid point and dT/d(ds) of the solved
    lap T = sum ds / v (module docstring). Also the share of points whose
    parent was found only loosely (> 1e-3 m/s), a check of the chain."""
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
    near = ((vc - v) < NEAR_V) & ~capped
    dvc_gy = np.zeros(n)
    dvc_gz = np.zeros(n)
    r = np.flatnonzero(near | ((np.abs(vc - v) < TIE_V) & ~capped))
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
    v2g = v * v / G
    if debug:
        return dict(locals())
    return dict(ks=g_gy * v2g, gy0=g_gy, kv=np.where(unclipped, g_gz * v2g, 0.0),
                gz0=np.where(unclipped, g_gz, 0.0), grade=g_gr, ds=g_ds,
                loose_share=loose, roots=int(np.sum(w[0] > 0.5)))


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
        _TPOOL = ThreadPoolExecutor(max_workers=TABLE_THREADS)
    return _TPOOL


class _ThreadedTables:
    """ideal_solver.demand_tables split over TABLE_THREADS threads by grid
    point (each point's table depends only on that point, so the result is
    the same array), one _FastCar per chunk (its memo is per object).
    WHY: demand_tables was 0.67 of Le Mans' 0.79 s solve (6770 points x 32
    nodes, fix round 3); numpy releases the GIL on these array operations."""

    def __init__(self, car):
        base = car._car if isinstance(car, _FastCar) else car
        self.cars = [_FastCar(base) for _ in range(TABLE_THREADS)]

    def __call__(self, car, ln, mode, vc):
        n = len(ln["ks"])
        if n < 2 * TABLE_CHUNK_MIN:
            return SV.demand_tables(self.cars[0], ln, mode, vc)
        k = min(TABLE_THREADS, n // TABLE_CHUNK_MIN)
        cuts = np.linspace(0, n, k + 1).astype(int)
        keys = [x for x in ("ks", "kv", "gy0", "gz0", "cap_scale") if ln.get(x) is not None]

        def part(i):
            a, b = cuts[i], cuts[i + 1]
            sub = {x: np.asarray(ln[x])[a:b] for x in keys}
            return SV.demand_tables(self.cars[i], sub, mode, vc[a:b])

        outs = list(_thread_pool().map(part, range(k)))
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
        self.solve_kw = {"tables": _ThreadedTables(self.car)} if TABLE_THREADS > 1 else {}
        # (the adjoint is NOT threaded: its arrays are small and its many short
        # operations contend for the GIL: Le Mans 0.227 s threaded vs 0.112 serial)
        self.ab = None
        self.c = _rows_s(cor)
        self.Bc = B.tocsc()
        self.lo_r, self.hi_r = _row_bounds(cor)
        self.rx, self.rz = _right_vectors(cor, self.c)
        self.best = (math.inf, None, math.inf)              # (f, p, T)
        self.nfev = 0
        self.log = log
        self.loose = 0.0
        self._groups()

    def _groups(self):
        N, K = int(self.cor["rows"]), self.B.shape[1]
        pad = int(math.ceil(GEOM_REACH_M / float(self.cor["row_step_m"])))
        self.window = []                                    # padded row mask per control
        for j in range(K):
            r = self.Bc.indices[self.Bc.indptr[j]:self.Bc.indptr[j + 1]]
            m = np.zeros(N, bool)
            m[r] = True
            # dilate circularly by pad rows
            idx = np.flatnonzero(m)
            ext = (idx[:, None] + np.arange(-pad, pad + 1)[None, :]) % N
            mm = np.zeros(N, bool)
            mm[ext.ravel()] = True
            self.window.append(mm)
        groups, used = [], []
        for j in range(K):                                  # greedy, in control order: deterministic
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
        return T + self.lam * _smooth_term(ln) + self.overshoot(p)[0], T, ln, sol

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
        return f, self.gradient(p, ln, adj) + self.overshoot(p)[1]

    def gradient(self, p, ln, adj):
        raw = self.B @ p
        n = self.n_eval(p)
        # rows only at the far guard do not move with p
        free = (raw >= self.lo_r - CTRL_SLACK_M) & (raw <= self.hi_r + CTRL_SLACK_M)
        N, K, M = len(n), len(p), len(ln["ks"])
        step = float(self.cor["row_step_m"])
        grow = np.clip((np.asarray(ln["lap_dist"]) / step).astype(int), 0, N - 1)   # grid point -> row
        keys = ("ks", "kv", "gy0", "gz0", "grade")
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
        parts = list(_thread_pool().map(group, gs)) if TABLE_THREADS > 1 else [group(i) for i in gs]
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
           stats, it0=0, min_gain_s=None, skipped=None):
    """One stage: re-knotting rounds (knots ~corner_m in corners) from n_start
    until a round gains < ROUND_MIN_GAIN_S (converged), its
    iteration cap or the deadline.
    Returns (n, T, iterations, why, solves, controls, adjoint loose share).
    WHY rounds with new control points: the knots follow the curvature of
    the line they are laid on; once the descent has moved the line, the
    corners it now drives have the wrong spacing. Re-knotting on the current
    best gained 0.18 s on the test rectangle after a first "converged"
    descent (12/6/2026)."""
    n_cur, T_cur = n_start, lap_time(car, cor, topo, n_start)
    used, nfev, why, K, loose = 0, 0, "converged", 0, 0.0
    tol = min_gain_s if min_gain_s is not None else ROUND_MIN_GAIN_S
    stats["criterion_s"] = tol
    for rnd in range(ROUNDS_MAX):
        B, lo, hi, p0, fit = _fit(car, cor, topo, n_cur, T_cur, _knots(cor, n_cur, corner_m))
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
        if why != "converged" or gain < tol:
            break
    return n_cur, T_cur, used, why, nfev, K, loose


# ── Whole-start convergence and apex probes (picklable jobs) ─────────────────

def _converge(job: dict) -> dict:
    """One start to convergence (8 m stage, re-knotting rounds, 2 ms rule),
    then lambda scaled down and the stage re-run while the smoothness penalty
    on the line is >= SMOOTH_MAX_S. A module-level function of plain data, so
    it runs the same in this process or in a worker (deterministic)."""
    logs: list = []
    log = logs.append
    car, cor, topo, M, lam = job["car"], job["cor"], job["topo"], job["M"], job["lam"]
    name, hist, stats, skipped = job["name"], [], {}, {}
    c = _rows_s(cor)
    n, T, its, why, nf, K, loose = _stage(car, cor, topo, M, lam, job["n"], CTRL_CORNER_M, job["cap"],
                                          job["deadline"], name, hist, job["t0"], log, stats, 0,
                                          job["min_gain"], skipped)
    st_all, whys, lines = {"fine": stats}, {"fine": why}, [(T, n)]
    last = "fine"
    pen = lam * _smooth_term(_line_fixed(cor, topo, c, n, M))
    for k_re in range(3):
        if pen < SMOOTH_MAX_S or lam == 0:
            break
        lam *= SMOOTH_TARGET_S / pen
        log(f"[optimal-line] {name}: penalty {pen:.3f} s on the line: lambda -> {lam:.4g}")
        last = f"fine{k_re + 2}"
        st = {}
        n, T, its2, why, nf2, K, lo2 = _stage(car, cor, topo, M, lam, n, CTRL_CORNER_M, job["cap"],
                                              job["deadline"], name, hist, job["t0"], log, st, its,
                                              job["min_gain"], skipped)
        its, nf, loose = its + its2, nf + nf2, max(loose, lo2)
        st_all[last], whys[last] = st, why
        lines.append((T, n))
        pen = lam * _smooth_term(_line_fixed(cor, topo, c, n, M))
    T, n = min(lines, key=lambda x: x[0])
    gains = st_all[last].get("round_gains_s") or [None]
    return dict(name=name, n=n, T=T, lines=lines, stats=st_all, stopped=whys, hist=hist,
                iterations=its, solves=nf, controls=K, loose=loose, skipped=skipped, lam=lam,
                penalty=pen, log=logs, converged=all(w == "converged" for w in whys.values()),
                criterion_s=st_all[last].get("criterion_s"), last_gain_s=gains[-1])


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


def _map(fn, jobs: list, workers: int) -> list:
    """fn over jobs, in worker processes when workers > 1 (spawn; results in
    job order, so the outcome does not depend on scheduling)."""
    if workers <= 1 or len(jobs) <= 1:
        return [fn(j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(fn, jobs))


def _splice(base: np.ndarray, other: np.ndarray, c: np.ndarray, L: float, s0: float) -> np.ndarray:
    """base with `other` around s0 (+-PROBE_SPLICE_M, cosine blends of 20 m)."""
    d = np.abs((c - s0 + L / 2) % L - L / 2)
    w = np.clip((PROBE_SPLICE_M + 20.0 - d) / 20.0, 0.0, 1.0)
    w = 0.5 - 0.5 * np.cos(np.pi * w)
    return base + w * (other - base)


def optimise(car, cor: dict, topo: dict | None, starts: dict, budget_s: float = 900.0,
             log=print, max_iter: int | None = None, round_min_gain_s: float | None = None,
             workers: int = 1, apex_probes: bool = True) -> dict:
    """Minimum lap time from the starts (§5.3, R4, R8 D3). `starts`: {name: n
    per corridor row} (A = min_curvature, B = the driven line, extra starts
    from laps that beat the line; each clipped to the bounds first).

    Schedule (fix round 3):
    1. EVERY start to convergence (8 m knots in corners, 30 m on straights,
       re-knotted per round until a round gains < 2 ms; lambda scaled down
       and re-run while the smoothness penalty on the line is >= 0.05 s). In
       `workers` processes when > 1 (same results as serial).
       PREVIOUSLY (fix rounds 1-2) a 25-iteration triage chose ONE start to
       converge; D3 (spec R8) needs the spread of converged starts.
    2. Apex probes on the best converged line (`apex_probes`): per corner the
       apex forced PROBE_D_M wider (apex on the inside edge) or tighter, the
       descent on that corridor, then relaxed on the real one (apex
       investigation proposal 2). Improving probes are spliced into the best
       line one by one (kept only when lap_time improves), then one more
       stage to convergence from the merged line.
       WHY: the descent converges into one of many near-equal local optima
       and does not cross to an apex on the other side of a ridge (24 deg
       outside bank: inside edge 36.49 s vs a >= 1 m wider apex <= 36.31 s).
    Every raw start, every converged line and every probe line is a
    candidate; the result is the best by lap_time(), so time_s <= every
    start's own time (V-T1).

    D3: `time_range_s` = [best, worst] over the CONVERGED results (each start's
    converged line and each converged probe variant); `converged_lines`
    {name: n} keeps them for per-corner spreads; `converged_times_s` their
    lap times.

    Stopping: convergence (2 ms rule, `round_min_gain_s` overrides) or the
    iteration caps (ITERS_FINE / PROBE_ITERS, `max_iter` per stage when given);
    deterministic. The wall clock (budget_s) is a safety net; a stage it stops
    marks `deterministic: False`.

    lambda (§5.3): calibrated so the penalty is SMOOTH_TARGET_S on the DRIVEN
    line (B); without B on the first start that is not A, else on the
    centre line; `smooth_penalty_s` = the penalty on the RESULT (< 0.05 s).

    Returns {n, time_s, start, history, starts {name: best time from it},
     start_raw, time_range_s, converged_times_s, converged_lines, probes,
     lambda, lambda_line, smooth_penalty_s, controls, solves, iterations,
     stopped, deterministic, descent, adjoint_loose_share, skipped,
     convergence_criterion_s, converged_round_gain_s, elapsed_s}."""
    t0 = _time.time()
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
    log(f"[optimal-line] {len(names)} start(s), {cor['rows']} rows, grid {M}, "
        f"lambda {lam0:.4g} ({SMOOTH_TARGET_S} s on the {cal} line), workers {workers}")
    cap = ITERS_FINE if max_iter is None else max_iter
    order = {nm: i for i, nm in enumerate(names)}
    cands = [(raw_times[k], order[k], k, raw[k], "start") for k in names]
    hist = [{"start": k, "iter": 0, "time_s": round(raw_times[k], 5), "f": None, "elapsed_s": 0.0}
            for k in names]
    out_starts = dict(raw_times)
    base = dict(car=car, cor=cor, topo=topo, M=M, cap=cap, deadline=deadline, t0=t0,
                min_gain=round_min_gain_s)

    # 1. every start to convergence
    res = _map(_converge, [dict(base, lam=lam0, n=raw[k], name=k) for k in names], workers)
    solves, iters, ctrls, loose, stopped, stats = 0, {}, {}, 0.0, {}, {}
    conv_lines, conv_times = {}, {}
    lam_of = {}
    for r in res:
        k = r["name"]
        for ln_ in r["log"]:
            log(ln_)
        hist += r["hist"]
        solves += r["solves"]
        iters[k] = r["iterations"]
        ctrls[k] = r["controls"]
        loose = max(loose, r["loose"])
        stats[k] = r["stats"]
        skipped.update(r["skipped"])
        lam_of[k] = r["lam"]
        for lab, w in r["stopped"].items():
            stopped[f"{k}:{lab}"] = w
        for T_, n_ in r["lines"]:
            cands.append((T_, order[k], k, n_, "converge"))
        out_starts[k] = min(out_starts[k], r["T"])
        if r["converged"]:
            conv_lines[k], conv_times[k] = r["n"], r["T"]
        log(f"[optimal-line] start {k}: {raw_times[k]:.4f} -> {r['T']:.4f} s "
            f"({'converged' if r['converged'] else r['stopped']}, {r['solves']} solves)")
    best_r = min(res, key=lambda r: (r["T"], order[r["name"]]))
    crit, last_gain = best_r["criterion_s"], best_r["last_gain_s"]

    # 2. apex probes on the best converged line
    probes = []
    if apex_probes:
        nb, Tb, kb = best_r["n"], best_r["T"], best_r["name"]
        lam_b = lam_of[kb]
        corners = _corners(cor, nb)
        pairs = [(cn, d) for cn in corners for d in PROBE_D_M]
        jobs = [dict(base, lam=lam_b, n=nb, corner=cn, d=d, k=i) for i, (cn, d) in enumerate(pairs)]
        pres = _map(_probe, jobs, workers)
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
                            converged=pr["converged"])
                stopped[f"probe{pr['k']}"] = pr["stopped"]
                cands.append((pr["T"], order[kb], kb, pr["n"], f"probe{pr['k']}"))
                if pr["converged"]:
                    conv_lines[f"probe{pr['k']}"], conv_times[f"probe{pr['k']}"] = pr["n"], pr["T"]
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
            cands.append((Tm, order[kb], kb, merged, "probes-merged"))
            r = _converge(dict(base, lam=lam_b, n=merged, name="probes"))
            for ln_ in r["log"]:
                log(ln_)
            solves += r["solves"]
            for lab, w in r["stopped"].items():
                stopped[f"probes:{lab}"] = w
            for T_, n_ in r["lines"]:
                cands.append((T_, order[kb], kb, n_, "probes"))
            if r["converged"]:
                conv_lines["probes"], conv_times["probes"] = r["n"], r["T"]
                crit, last_gain = r["criterion_s"], r["last_gain_s"]
        log(f"[optimal-line] apex probes: {len(corners)} corners, "
            f"{sum(1 for p in probes if p.get('spliced'))} spliced, {Tb:.4f} -> {Tm:.4f} s")

    T_best, _, name_best, n_best, via = min(cands, key=lambda x: (x[0], x[1]))
    n_best, _ = clip_to_bounds(cor, n_best)
    lam_res = lam_of.get(name_best, lam_of[best_r["name"]])
    pen_best = lam_res * _smooth_term(_line_fixed(cor, topo, c, n_best, M))
    rng = [float(min(conv_times.values())), float(max(conv_times.values()))] if conv_times else None
    log(f"[optimal-line] result {T_best:.4f} s from {name_best} ({solves} solves, "
        f"{_time.time() - t0:.0f} s); converged range {rng}")
    for k in names:
        out_starts[k] = min(out_starts[k], *(T_ for T_, _, nm, _, _ in cands if nm == k))
    return dict(n=n_best, time_s=float(T_best), start=name_best, via=via, history=hist,
                starts=out_starts, start_raw=raw_times, time_range_s=rng, converged_times_s=conv_times,
                converged_lines=conv_lines, probes=probes,
                **{"lambda": lam_res}, lambda_line=cal, smooth_penalty_s=pen_best,
                controls=ctrls, solves=solves, iterations=iters, stopped=stopped,
                deterministic=all(v != "budget" for v in stopped.values()),
                descent=stats, adjoint_loose_share=loose, skipped=skipped,
                convergence_criterion_s=crit, converged_round_gain_s=last_gain,
                elapsed_s=round(_time.time() - t0, 2))
