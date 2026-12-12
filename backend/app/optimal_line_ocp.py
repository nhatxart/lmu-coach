"""Optimal line, stage 2: a planar single-track car with yaw inertia and
combined-slip axles, solved as an optimal-control problem (design
docs/superpowers/specs/2026-12-11-optimal-line-stage2-design.md §2-§5, user
decisions §10). Direct collocation (trapezoid) in the corridor centre line's
arc length sigma, CasADi + IPOPT (spike s2_corner_ocp.py).

casadi is a HOST-TOOL dependency only (tools/OPTIMAL_LINE.ps1 adds
`--with casadi`); it is imported inside the functions that need it, so the
backend and the default test suite import this module without it.

States (per node, 2 m of centre arc): n (+ LEFT of the centre line; the
corridor's n is + right), xi (heading against the centre line), vx, vy (body
frame, + forward / + left), r (yaw rate, + left), d (road-wheel steer, + left).
Controls: dd (steer rate, |dd| <= DMAX), fd (drive force on the rear axle,
>= 0), fbf / fbr (brake force per axle, <= 0), forces in g (per unit mass).

Grip (§3.2): the ideal-lap CarModel's axle capacity A_j(v, gx, gy, gz) (the
lateral g of the CAR when axle j saturates) as the axle's peak lateral force
D_j = g w_j A_j with w_f = b / L, w_r = a / L (the steady split, so a steady
corner saturates axle j exactly at gy = A_j, as in stage 1); the load floor
and the mu floor become softplus floors. Longitudinal semi-axes: braking
kb s_j A_j per axle, drive kt s_r A_r on the rear (ideal_solver._feasible's
edges). Shape: Magic Formula sin(C atan(B alpha)), B from tyre model v3's peak
slip per axle (C = 1.5). Combined slip: friction ellipse per axle.
WHY the brake split is free (two brake forces), not the recorded bias: stage 1
(ideal_solver._feasible) brakes with kb (s_f r_f + s_r r_r), i.e. each axle
at its own room; a fixed bias would make stage 2 slower than stage 1 for a
reason that is not dynamics (V-D3), and none of the three V-D1 files records
`Rear Brake Bias`.

Load-model inputs (WHY not the exact accelerations: they depend on the
forces being computed): gx = (fd + fbf + fbr) - drag(v) (ideal_solver._lat_ok's
gxt - drag), gy = vx r / g + gy0 (steady lateral + bank), gz = kv vx^2 / g + gz0.

Gravity (§2, line_geometry's convention): the tyres' lateral demand is the
kinematic lateral acceleration + g sin(phi) (gy0); grade enters m vx' as
-g grade (ideal_solver: gxt = gx + grade + drag); gz0 / kv the normal load.

Limits (§3.4): |alpha_j| <= alpha_env_j(v), |vy| <= tan(beta_env(v)) vx,
|tyre lateral force| / g <= R11 env(v), |r'| <= R12 ya_env(v), |dd| <= DMAX.
"""
from __future__ import annotations

import math
import time as _time
from dataclasses import dataclass, field

import numpy as np

G = 9.81
C_MF = 1.5
DMAX_PRIOR = 1.0                 # rad/s road-wheel steer rate (spec §3.3 prior; reported)
DELTA_MAX = 0.6                  # rad road-wheel
LAM_FLOOR = 0.02                 # = ideal_car.LAM_FLOOR
MU_FLOOR = 0.3                   # ideal_car.axle_capacity's mu floor
SOFT_K = 60.0                    # softplus sharpness (1/unit): the floors are exact within ~0.02
EXIT_REWARD_M = 200.0            # free windows: time to cover this at the exit speed (spike S2)
BIND_TOL = 0.01                  # a limit binds where the value is within 1 % of it
REG_DD = 1e-4                    # control regularisation (tiny: s per (rad/s)^2 per node)
REG_F = 1e-4
TIME_SCALE = 500.0               # objective scale of the time modes (see solve)
FX_SOFT_K = 100.0                # drive = softplus(fx): 0.007 g of each at fx = 0
# second-difference weights (see solve): per unit^2 of r (rad/s), vy (m/s), d (rad), fx (g)
SMOOTH_W = {"r": 10.0, "vy": 1.0, "d": 100.0, "fx": 1.0}
N_SMOOTH_M = 3.5                 # = line_geometry.KAPPA_H_SIGMA_M (see line_on_nodes)


@dataclass
class Stage2Car:
    car: object                          # ideal_car.CarModel (uncapped)
    a: float
    b: float
    izz_over_m: float                    # m^2
    alpha_peak: tuple = (math.radians(5.0), math.radians(4.5))   # rad, front / rear
    C: float = C_MF
    dmax: float = DMAX_PRIOR
    lat_env: dict | None = None          # R11 (g)
    ya_env: dict | None = None           # R12 (rad/s^2)
    slip_env: dict | None = None         # slip_envelope.slip_envelopes (deg)
    notes: list = field(default_factory=list)

    @property
    def L(self) -> float:
        return self.a + self.b

    def B(self, j: int) -> float:
        return math.tan(math.pi / (2 * self.C)) / self.alpha_peak[j]


def stage2_car(car, params: dict, *, lat_env=None, ya_env=None, slip_env=None, peaks_deg: dict | None = None,
               peak_status: dict | None = None, C: float = C_MF, dmax: float = DMAX_PRIOR) -> Stage2Car:
    """The OCP car from the file's CarModel, car_identify params and envelopes.
    peaks_deg {front, rear}: tyre model v3 peak slip (default 5.0 / 4.5 deg,
    the spike's); a `rising_at_edge` axle gets a note (its peak is a lower
    bound, the slip envelope limits there)."""
    from .grip_envelope import uncapped
    pk = peaks_deg or {}
    ap = (math.radians(float(pk.get("front") or 5.0)), math.radians(float(pk.get("rear") or 4.5)))
    notes = []
    for ax, st in (peak_status or {}).items():
        if st == "rising_at_edge":
            notes.append(f"{ax} peak slip is a lower bound (tyre v3 rising_at_edge): the slip envelope limits")
    if not pk:
        notes.append("no tyre v3 peak slip: 5.0 / 4.5 deg assumed")
    return Stage2Car(car=uncapped(car), a=float(params["a"]), b=float(params["b"]),
                     izz_over_m=float(params["izz_over_m"]), alpha_peak=ap, C=C, dmax=dmax,
                     lat_env=lat_env, ya_env=ya_env, slip_env=slip_env, notes=notes)


# ── geometry on the nodes ────────────────────────────────────────────────────

def geometry(cor: dict, topo: dict | None, ds: float = 2.0) -> dict:
    """Nodes on the centre line's own arc length (uniform, ~ds): s (sigma),
    lap_dist (corridor s), kc (centre curvature, + left, line_geometry's
    smoothing), lo / hi (n_left bounds = -b_right / b_left), phi as a
    quadratic in n_left (p0 + p1 n + p2 n^2, from the topography's cross slope
    at 5 offsets; 0 when flat), grade and kv of the centre line (WHY not per
    n: grade and vertical curvature change little across the width; the bank
    is what moves with n), ds."""
    from . import line_geometry as LG
    from .track_topography import _row_centres, cross_slope
    N = int(cor["rows"])
    ln = LG.line_from_offsets(cor, topo, np.zeros(N), ds=ds)
    L = float(cor["length_m"])
    c = _row_centres(L, N, float(cor["row_step_m"]))
    ld = np.asarray(ln["lap_dist"], float)
    bl = np.interp(ld, c, np.asarray(cor["b_left"], float), period=L)
    br = np.interp(ld, c, np.asarray(cor["b_right"], float), period=L)
    M = len(ld)
    p = np.zeros((3, M))
    if topo is not None:
        w = np.maximum(np.minimum(bl, br), 1.0)
        offs = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
        ph = np.array([-np.arctan(cross_slope(topo, ld, -o * w)) for o in offs])   # n_left = o w
        X = offs[:, None] * w[None, :]
        for i in range(M):
            p[::-1, i] = np.polyfit(X[:, i], ph[:, i], 2)
    return {"s": np.asarray(ln["s"], float), "lap_dist": ld, "kc": np.asarray(ln["kappa_h"], float),
            "lo": -br, "hi": bl, "p": p, "grade": np.asarray(ln["grade"], float), "kv": np.asarray(ln["kv"], float),
            "ds": float(ln["ds"]), "L": L, "M": M}


def line_on_nodes(geo: dict, cor: dict, topo: dict | None, n_rows) -> dict:
    """A fixed line (n per corridor row, + right) on the nodes: n_left,
    smoothed with a Gaussian of N_SMOOTH_M. WHY: the stage-1 geometry
    (line_geometry) smooths the path curvature by 3.5 m, and the path
    curvature of a fixed n is kc + n'' (small angles): the same filter on n
    keeps the row-to-row noise of the projected positions out of the yaw rate
    and the steering. Its bank / grade / kv from line_from_offsets of that line."""
    from scipy.ndimage import gaussian_filter1d
    from . import line_geometry as LG
    from .track_topography import _row_centres
    L = geo["L"]
    N = int(cor["rows"])
    c = _row_centres(L, N, float(cor["row_step_m"]))
    nr = np.asarray(n_rows, float)
    n_left = -np.interp(geo["lap_dist"], c, nr, period=L)
    n_left = gaussian_filter1d(n_left, N_SMOOTH_M / geo["ds"], mode="wrap")
    out = {"n": n_left}
    if topo is not None:
        ln = LG.line_from_offsets(cor, topo, nr)
        at = lambda k: np.interp(geo["lap_dist"], ln["lap_dist"], ln[k], period=L)   # noqa: E731
        out.update(phi=at("phi"), grade=at("grade"), kv=at("kv"))
    else:
        z = np.zeros(geo["M"])
        out.update(phi=z, grade=z, kv=z)
    return out


def _take(a, idx):
    a = np.asarray(a)
    return a[..., idx] if a.ndim > 1 else a[idx]


# ── the problem ──────────────────────────────────────────────────────────────

def _pwl(ca, v, x, y):
    """Piecewise-linear y(v) through (x, y), ends held, as an SX expression:
    y0 + sum_i (slope_i - slope_{i-1}) max(v - x_i, 0) with slope 0 outside.
    WHY not ca.interpolant: an explicit expression keeps the whole problem in
    SX (fast evaluation; the MX version took 80-200 s per rectangle solve)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) == 1:
        return y[0] + 0 * v
    sl = np.diff(y) / np.maximum(np.diff(x), 1e-9)
    sl = np.concatenate([[0.0], sl, [0.0]])
    e = float(y[0])
    for i in range(len(x)):
        ds_ = float(sl[i + 1] - sl[i])
        if ds_ != 0.0:
            e = e + ds_ * ca.fmax(v - float(x[i]), 0)
    return e


def _env_expr(ca, env, v, scale=1.0):
    if env is None:
        return None
    return _pwl(ca, v, np.asarray(env["v_kmh"], float) / 3.6, np.asarray(env["g"], float) * scale)


def _softfloor(ca, x, lo):
    """lo + softplus(x - lo): x where x >> lo, lo where x << lo, smooth
    (WHY: ideal_car's max(.., floor) has no derivative at the floor)."""
    z = SOFT_K * (x - lo)
    # the overflow-safe form of log(1 + exp(z))
    return lo + (ca.fmax(z, 0) + ca.log(1 + ca.exp(-ca.fabs(z)))) / SOFT_K


def capacity_ca(ca, car, v, gx, gy, gz):
    """(A_f, A_r) of ideal_car.axle_capacity with softplus floors (casadi)."""
    coef = np.asarray(car.load.coef, float)
    feats = [v * v, gx, gy, gz, ca.sqrt(gy * gy + 1e-4)]
    lam = []
    for i in range(4):
        e = 1.0
        for j in range(5):
            e = e + float(coef[i, j]) * feats[j]
        lam.append(_softfloor(ca, e, LAM_FLOOR))
    out = []
    for j, ii in enumerate(((0, 1), (2, 3))):
        acc = 0
        for i in ii:
            mu = car.mu1[j] * _softfloor(ca, 1 - car.k[j] * (lam[i] - 1) - car.c[j] * (v - 40) / 40, MU_FLOOR)
            acc = acc + 0.5 * mu * lam[i]
        out.append(acc)
    return out[0], out[1]


def _model(ca, s2: Stage2Car, z: dict, geo_k: dict, limits: bool) -> dict:
    """The single-track model at ONE node (SX scalars): z holds n, xi, vx, vy,
    r, d, dd, fd, fbf, fbr; geo_k kc, p0, p1, p2, grade, kv. Returns the
    derivatives (time), sdot, the forces and the §3.4 limit pairs."""
    car = s2.car
    a_, b_ = s2.a, s2.b
    L = a_ + b_
    wf, wr = b_ / L, a_ / L
    sf, sr = car.s_front, 1.0 - car.s_front
    n, xi, vx, vy, r, d = (z[k] for k in ("n", "xi", "vx", "vy", "r", "d"))
    fd, fbf, fbr = z["fd"], z["fbf"], z["fbr"]
    kc = geo_k["kc"]
    phi = geo_k["p0"] + geo_k["p1"] * n + geo_k["p2"] * n * n
    gy0, gz0 = ca.sin(phi), ca.cos(phi) - 1
    drag = car.d0 + car.d2 * vx * vx
    gx_l = fd + fbf + fbr - drag
    gy_l = vx * r / G + gy0
    gz_l = geo_k["kv"] * vx * vx / G + gz0
    Af, Ar = capacity_ca(ca, car, vx, gx_l, gy_l, gz_l)
    Dyf, Dyr = G * wf * Af, G * wr * Ar
    uf = -fbf / (car.kb * sf * Af)
    ur = fd / (car.kt * sr * Ar) - fbr / (car.kb * sr * Ar)
    af = d - ca.atan((vy + a_ * r) / vx)
    ar = -ca.atan((vy - b_ * r) / vx)
    # PREVIOUSLY sqrt(1 - u^2 + 1e-6): NaN at an iterate (or warm start) with
    # u > 1, and IPOPT stopped at iteration 0 (Invalid_Number_Detected). Fix:
    # the radicand floored; u <= 1 is a constraint, so a solution has it >= 0.
    Fyf = Dyf * ca.sin(s2.C * ca.atan(s2.B(0) * af)) * ca.sqrt(ca.fmax(1 - uf * uf, 0) + 1e-4)
    Fyr = Dyr * ca.sin(s2.C * ca.atan(s2.B(1) * ar)) * ca.sqrt(ca.fmax(1 - ur * ur, 0) + 1e-4)
    cd, sd = ca.cos(d), ca.sin(d)
    Fx_b = G * fbf * cd - Fyf * sd + G * (fd + fbr)
    Fy_f = Fyf * cd + G * fbf * sd
    Fy_b = Fy_f + Fyr
    out = {
        "dvx": Fx_b - G * drag - G * geo_k["grade"] + vy * r,
        "dvy": Fy_b - G * gy0 - vx * r,
        "dr": (a_ * Fy_f - b_ * Fyr) / s2.izz_over_m,
        "sdot": (vx * ca.cos(xi) - vy * ca.sin(xi)) / (1 - n * kc),
        "dn": vx * ca.sin(xi) + vy * ca.cos(xi),
        "af": af, "ar": ar, "uf": uf, "ur": ur, "Af": Af, "Ar": Ar, "Fy_b": Fy_b, "gy_l": gy_l, "drag": drag,
    }
    out["dxi"] = r - kc * out["sdot"]
    out["ay"] = Fy_b - G * gy0                     # kinematic lateral (body), m/s^2
    lim = {}
    if limits:
        se = s2.slip_env or {}
        for key, e in (("alpha_f", af), ("alpha_r", ar)):
            cap = _env_expr(ca, se.get(key), vx, math.pi / 180)
            if cap is not None:
                lim[key] = (e, cap)
        cap = _env_expr(ca, se.get("beta"), vx, math.pi / 180)
        if cap is not None:
            lim["beta"] = (vy, ca.tan(cap) * vx)
        cap = _env_expr(ca, s2.lat_env, vx)
        if cap is not None:
            lim["r11_lat"] = (Fy_b, G * cap)
        cap = _env_expr(ca, s2.ya_env, vx)
        if cap is not None:
            lim["r12_yaw"] = (out["dr"], cap)
    out["lim"] = lim
    return out


STATE_KEYS = ("vx", "vy", "r", "d", "n", "xi")
CTRL_KEYS = ("dd", "fd", "fbf", "fbr")


def solve(s2: Stage2Car, geo: dict, *, mode: str, idx=None, line: dict | None = None, v_rec=None,
          periodic: bool = False, entry: dict | None = None, exit_reward_m: float = EXIT_REWARD_M,
          init: dict | None = None, limits: bool = True, max_iter: int = 3000, exit_xi=None,
          print_level: int = 0, n_tol: float = 0.0, smooth_w: dict | None = None,
          n_sigma: float = 0.0) -> dict:
    """One OCP solve.
    mode: 'track' (n fixed to line['n'], minimise mean (v - v_rec)^2),
          'free_on_line' (n fixed, minimise time), 'free' (n in the corridor
          bounds, minimise time).
    idx: node indices (a window, may wrap; None = every node). periodic: the
    closed lap (x(L) = x(0), only with idx None). entry: states fixed at the
    first node ({vx, vy, r, d, n, xi}: any subset). Non-periodic time modes
    add the exit reward exit_reward_m / vx(end). init: arrays per state /
    control for the warm start. limits False: no §3.4 limits (V-D3).
    n_tol > 0 (fixed modes): n within +-n_tol of the line instead of on it.
    n_sigma > 0 (fixed modes): a soft line: n within +-4 n_sigma, penalised
    by sum ((n - line) / n_sigma)^2 (see V-D1 in optimal_line_s2check).
    Returns arrays (n_left, xi, vx, vy, r, d, dd, fd, fbf, fbr, af, ar, ay
    (kinematic lateral, m/s^2), fy_g (tyre lateral, g), rdot, sdot, dt),
    time_s (sum of dt), objective, status, ok, iters, secs, bind_mask
    {limit: bool per node}."""
    import casadi as ca
    M_all = geo["M"]
    if idx is None:
        idx = np.arange(M_all)
    idx = np.asarray(idx, int) % M_all
    if periodic and len(idx) != M_all:
        raise ValueError("periodic needs every node")
    M = len(idx)
    h = geo["ds"]
    fixed = mode in ("track", "free_on_line")
    if fixed and n_sigma > 0:
        n_tol = max(n_tol, 4.0 * n_sigma)
    band = fixed and n_tol > 0
    pinned = fixed and not band
    kc = _take(geo["kc"], idx)
    if fixed:
        if line is None:
            raise ValueError(f"mode {mode} needs a line")
        nl_all = np.asarray(line["n"], float)
        # WHY n and xi are not variables on a fixed line: with n fixed, the
        # trapezoid of n' pins only the SUM of neighbouring xi values; the
        # odd-even mode left free made IPOPT stall (V-D3 rectangle: drive and
        # brake on together along the straights, 8.7 % slower than stage 1 on
        # stage 1's own line, "acceptable level"). The path's heading against
        # the centre line psi = atan2(n', 1 - n kc) is known, so the body
        # heading is xi = psi - beta pointwise and n' holds at every node.
        dn_all = (np.roll(nl_all, -1) - np.roll(nl_all, 1)) / (2 * h)
        psi = _take(np.arctan2(dn_all, 1 - nl_all * geo["kc"]), idx)
        nl = _take(nl_all, idx)
        P = np.vstack([_take(line["phi"], idx), np.zeros(M), np.zeros(M)])
        grade, kv = _take(line["grade"], idx), _take(line["kv"], idx)
    else:
        P = _take(geo["p"], idx)
        grade, kv = _take(geo["grade"], idx), _take(geo["kv"], idx)

    # variables: per node [vx, vy, r, d, dd, fx, bf (, n, xi)]
    # WHY one signed longitudinal force fx (drive = softplus(fx) on the rear,
    # brake = fx - drive, split front bf / rear 1 - bf) and not separate
    # drive and brake forces: with both free IPOPT kept them on together
    # (drive 0.4 g against 0.03-0.2 g of brake, RA L11 and the V-D3
    # rectangle) and converged slowly or not at all.
    keys = ["vx", "vy", "r", "d", "dd", "fx", "bf"] + ([] if pinned else ["n", "xi"])
    nv = len(keys)
    W = ca.SX.sym("w", nv, M)
    lbx = np.full((nv, M), -np.inf)
    ubx = np.full((nv, M), np.inf)
    bnd = {"vx": (5.0, 120.0), "d": (-DELTA_MAX, DELTA_MAX), "dd": (-s2.dmax, s2.dmax), "fx": (-3.0, 3.0),
           "bf": (0.0, 1.0), "xi": (-1.2, 1.2)}
    for i, k in enumerate(keys):
        if k in bnd:
            lbx[i], ubx[i] = bnd[k]
    if band:
        lbx[keys.index("n")], ubx[keys.index("n")] = nl - n_tol, nl + n_tol
    elif not fixed:
        lbx[keys.index("n")] = _take(geo["lo"], idx)
        ubx[keys.index("n")] = _take(geo["hi"], idx)
    if entry:
        for k, val in entry.items():
            if val is not None and k in keys:
                lbx[keys.index(k), 0] = ubx[keys.index(k), 0] = float(val)
    if exit_xi is not None and not periodic and "xi" in keys:
        lbx[keys.index("xi"), M - 1] = ubx[keys.index("xi"), M - 1] = float(exit_xi)

    # one node's model as a Function, mapped over the nodes
    zs = {k: ca.SX.sym(k) for k in STATE_KEYS + CTRL_KEYS}
    gs = {k: ca.SX.sym(k) for k in ("kc", "p0", "p1", "p2", "grade", "kv")}
    mdl = _model(ca, s2, zs, gs, limits)
    lim_keys = list(mdl["lim"])
    outs = ["dvx", "dvy", "dr", "sdot", "dn", "dxi", "af", "ar", "uf", "ur", "Af", "Ar", "Fy_b", "ay", "gy_l", "drag"]
    lim_e = [mdl["lim"][k][0] for k in lim_keys]
    lim_c = [mdl["lim"][k][1] for k in lim_keys]
    zin = [zs[k] for k in STATE_KEYS + CTRL_KEYS] + [gs[k] for k in ("kc", "p0", "p1", "p2", "grade", "kv")]
    F = ca.Function("node", zin, [mdl[k] for k in outs] + lim_e + lim_c)
    Fm = F.map(M)
    row = {k: W[keys.index(k), :] for k in keys}
    fxk = FX_SOFT_K * row["fx"]
    row["fd"] = (ca.fmax(fxk, 0) + ca.log(1 + ca.exp(-ca.fabs(fxk)))) / FX_SOFT_K
    fb = row["fx"] - row["fd"]
    row["fbf"], row["fbr"] = row["bf"] * fb, (1 - row["bf"]) * fb
    if pinned:
        row["n"] = ca.DM(nl).T
        row["xi"] = ca.DM(psi).T - ca.atan(row["vy"] / row["vx"])
    res = Fm(*([row[k] for k in STATE_KEYS + CTRL_KEYS] + [ca.DM(kc).T, ca.DM(P[0]).T, ca.DM(P[1]).T,
                                                           ca.DM(P[2]).T, ca.DM(grade).T, ca.DM(kv).T]))
    E = dict(zip(outs + [f"le_{k}" for k in lim_keys] + [f"lc_{k}" for k in lim_keys], res))

    g, lbg, ubg = [], [], []

    def add(e, lo, hi):
        e = ca.vec(e)
        g.append(e)
        lbg.append(np.broadcast_to(np.asarray(lo, float), (e.shape[0],)))
        ubg.append(np.broadcast_to(np.asarray(hi, float), (e.shape[0],)))

    sdot = E["sdot"]
    der = {"vx": E["dvx"], "vy": E["dvy"], "r": E["dr"], "d": row["dd"], "n": E["dn"], "xi": E["dxi"]}
    link_keys = ["vx", "vy", "r", "d", "xi"] + ([] if pinned else ["n"])
    for k in link_keys:
        x, gk = row[k], der[k] / sdot
        if periodic:
            x1, g1 = ca.horzcat(x[:, 1:], x[:, :1]), ca.horzcat(gk[:, 1:], gk[:, :1])
            add(x1 - x - 0.5 * h * (gk + g1), 0.0, 0.0)
        else:
            add(x[:, 1:] - x[:, :-1] - 0.5 * h * (gk[:, :-1] + gk[:, 1:]), 0.0, 0.0)
    add(E["uf"], -np.inf, 1.0)
    add(E["ur"], -np.inf, 1.0)
    # power(v, gy) is the KINEMATIC acceleration the engine gives (drag already
    # out: ideal_solver.solve compares it with t - drag - grade). PREVIOUSLY
    # fd <= power: the drag was taken twice and the V-D3 rectangle came out
    # 3.4 % slower than stage 1, all of it on the straights.
    # WHY corner_drag is NOT applied: the single-track car's lateral forces at
    # their slip angles already cost speed (Fy sin(alpha), ~0.1 g at 1.5 g);
    # the CarModel's fitted corner_drag gy^2 is the point mass's stand-in for
    # the same loss and would count it twice.
    pw = _pwl(ca, row["vx"], s2.car.power_v, s2.car.power_g)
    add(row["fd"] - E["drag"] - pw, -np.inf, 0.0)
    if fixed:
        add(sdot, 0.1, np.inf)
    for k in lim_keys:
        e, c = E[f"le_{k}"], E[f"lc_{k}"]
        add(e - c, -np.inf, 0.0)
        add(e + c, 0.0, np.inf)

    inv = 1 / sdot
    if periodic:
        T = ca.sum2(0.5 * h * (inv + ca.horzcat(inv[:, 1:], inv[:, :1])))
    else:
        T = ca.sum2(0.5 * h * (inv[:, :-1] + inv[:, 1:]))
    # (bf - s_front)^2: bf is free only while braking; it settles where it does not matter
    reg = (REG_DD * ca.sumsqr(row["dd"]) + REG_F * ca.sumsqr(ca.diff(row["fx"], 1, 1))
           + REG_F * ca.sumsqr(row["bf"] - s2.car.s_front))
    v = ca.sqrt(row["vx"] ** 2 + row["vy"] ** 2)
    if mode == "track":
        vr = ca.DM(_take(np.asarray(v_rec, float), idx)).T
        J = ca.sumsqr(v - vr) / M
        scale = float(M)
    else:
        J = T + (0 if periodic else exit_reward_m / row["vx"][0, M - 1])
        scale = TIME_SCALE
    # WHY scaled: per node, d(time)/dv ~ ds / v^2 ~ 1e-3 and d(mean sq)/dv ~
    # 1e-2; next to the barrier terms IPOPT then crawls (RA L11 12/12:
    # tracking 3000 iterations, 575 s, drive and brake on together and the
    # model 60 km/h below the lap on the straights). IPOPT only scales an
    # objective DOWN by itself (nlp_scaling_max_gradient).
    x0 = np.zeros((nv, M))
    x0[keys.index("vx")] = 30.0
    x0[keys.index("bf")] = s2.car.s_front
    init = dict(init or {})
    if init.get("fx") is None and init.get("fd") is not None:
        init["fx"] = np.asarray(init["fd"], float) + np.asarray(init.get("fbf", 0.0)) + np.asarray(init.get("fbr", 0.0))
    for i, k in enumerate(keys):
        if init and init.get(k) is not None:
            a = np.asarray(init[k], float)
            x0[i] = _take(a, idx) if (a.shape[-1] == M_all and M != M_all) else a
    x0 = np.clip(x0, lbx, ubx)
    # WHY a second-difference penalty: the trapezoid pins only the SUM of
    # neighbouring values in the heading relation (xi' = r - kc sdot), so an
    # odd-even zigzag of r and vy that cancels in the lateral force is nearly
    # free. RA L11 window 12/12: primal feasible, dual infeasibility stuck at
    # 2.6, steps of 1e-5, yaw rate 0.12 rad/s RMS off the recorded while the
    # lateral g matched (0.04 g). A smooth trace pays ~nothing for this term
    # (second difference over 2 m), a zigzag pays its amplitude squared.
    def d2(x):
        if periodic:
            return ca.horzcat(x[:, 1:], x[:, :1]) - 2 * x + ca.horzcat(x[:, -1:], x[:, :-1])
        return x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]
    sw = dict(SMOOTH_W, **(smooth_w or {}))
    smooth = sum(w * ca.sumsqr(d2(row[k])) for k, w in sw.items() if k in row)
    if band and n_sigma > 0:
        smooth = smooth + ca.sumsqr((row["n"] - ca.DM(nl).T) / n_sigma)
    nlp = {"x": ca.vec(W), "f": scale * (J + reg) + smooth, "g": ca.vertcat(*g)}
    opts = {"print_time": 0, "ipopt": {"print_level": int(print_level), "max_iter": int(max_iter), "sb": "yes",
                                        "tol": 1e-6, "acceptable_tol": 1e-4, "mu_strategy": "adaptive"}}
    solver = ca.nlpsol("ocp", "ipopt", nlp, opts)
    t0 = _time.time()
    sol = solver(x0=x0.T.ravel(), lbx=lbx.T.ravel(), ubx=ubx.T.ravel(),
                 lbg=np.concatenate(lbg), ubg=np.concatenate(ubg))
    secs = _time.time() - t0
    st = solver.stats()
    wv = np.asarray(sol["x"], float).ravel().reshape(M, nv).T
    out = {k: wv[i] for i, k in enumerate(keys)}
    if pinned:
        out["n"] = nl.copy()
        out["xi"] = psi - np.arctan(out["vy"] / out["vx"])
    ev = ca.Function("ev", [W], [E[k] for k in E] + [row["fd"], row["fbf"], row["fbr"]])(wv)
    vals = {k: np.asarray(x, float).ravel() for k, x in zip(list(E) + ["fd", "fbf", "fbr"], ev)}
    out.update(fd=vals["fd"], fbf=vals["fbf"], fbr=vals["fbr"])
    out.update({k: vals[k] for k in ("af", "ar", "Af", "Ar", "ay", "sdot", "uf", "ur")})
    out["rdot"] = vals["dr"]
    out["fy_g"] = vals["Fy_b"] / G
    out["n_left"] = out.pop("n")
    out["v"] = np.hypot(out["vx"], out["vy"])
    inv_s = 1 / out["sdot"]
    out["dt"] = (0.5 * h * (inv_s + np.roll(inv_s, -1)) if periodic
                 else np.concatenate([0.5 * h * (inv_s[:-1] + inv_s[1:]), [0.0]]))
    out["time_s"] = float(out["dt"].sum())
    out["objective"] = float(ca.Function("j", [W], [J])(wv))
    out["status"] = st.get("return_status")
    out["ok"] = bool(st.get("success", False))
    out["iters"] = int(st.get("iter_count", -1))
    out["secs"] = secs
    out["idx"] = idx
    out["bind_mask"] = {k: np.abs(vals[f"le_{k}"]) >= (1 - BIND_TOL) * np.abs(vals[f"lc_{k}"]) for k in lim_keys}
    out["bind_mask"]["dmax"] = np.abs(out["dd"]) >= (1 - BIND_TOL) * s2.dmax
    return out


# ── helpers for the warm start, the modes and the corner metrics ────────────

def warm_start(geo: dict, n_left, v, s2: Stage2Car, idx=None, yaw=None, steer=None) -> dict:
    """Initial arrays from a line (n_left on the nodes) and a speed profile:
    xi from the line's slope, r = v kappa_path (or the recorded yaw rate),
    d = L kappa_path (or the recorded steer), vy 0, fd / fb from dv/ds."""
    M = geo["M"]
    h = geo["ds"]
    n = np.asarray(n_left, float)
    kc = geo["kc"]
    dn = (np.roll(n, -1) - np.roll(n, 1)) / (2 * h)
    xi = np.arctan2(dn, 1 - n * kc)
    dxi = (np.roll(xi, -1) - np.roll(xi, 1)) / (2 * h)
    sig = (1 - n * kc) / np.cos(xi)                    # path length per centre metre
    kp = (dxi + kc) / sig
    v = np.asarray(v, float)
    acc = v * (np.roll(v, -1) - np.roll(v, 1)) / (2 * h) / sig / G     # g
    car = s2.car
    tyre = acc + car.d0 + car.d2 * v * v
    fd = np.maximum(tyre, 0.0)
    fb = np.minimum(tyre, 0.0)
    return {"n": n, "xi": xi, "vx": v, "vy": np.zeros(M), "r": v * kp if yaw is None else np.asarray(yaw, float),
            "d": s2.L * kp if steer is None else np.asarray(steer, float), "dd": np.zeros(M),
            "fd": fd, "fbf": fb * car.s_front, "fbr": fb * (1 - car.s_front)}


def bind_shares(res: dict, mask=None) -> dict:
    m = np.ones(len(res["vx"]), bool) if mask is None else np.asarray(mask, bool)
    return {k: float(np.mean(b[m])) if m.any() else 0.0 for k, b in res["bind_mask"].items()}


def window_idx(geo: dict, s0: float, s1: float) -> np.ndarray:
    """Node indices from corridor s0 to s1 (in path order, may wrap)."""
    L, ld = geo["L"], geo["lap_dist"]
    i0 = int(np.argmin(np.abs(((ld - s0 + L / 2) % L) - L / 2)))
    i1 = int(np.argmin(np.abs(((ld - s1 + L / 2) % L) - L / 2)))
    k = (i1 - i0) % geo["M"]
    return (i0 + np.arange(k + 1)) % geo["M"]


def tightest_radius(cor: dict, lap_dist, n_left, win_m: float = 20.0) -> float:
    """Tightest radius of a line over win_m of path (spike S2's metric):
    heading change over win_m of arc."""
    from .track_corridor import world_at
    px, pz = world_at(cor, np.asarray(lap_dist, float), -np.asarray(n_left, float))
    seg = np.hypot(np.diff(px), np.diff(pz))
    hd = np.unwrap(np.arctan2(np.diff(pz), np.diff(px)))
    sig = np.concatenate([[0], np.cumsum(seg)])
    if sig[-1] <= win_m + 2:
        return float("nan")
    hs = np.interp(np.arange(0, sig[-1], 1.0), 0.5 * (sig[:-1] + sig[1:]), hd)
    w = int(win_m)
    kap = (hs[w:] - hs[:-w]) / win_m
    return float(1 / np.max(np.abs(kap)))
