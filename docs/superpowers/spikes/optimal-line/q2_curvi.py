"""Q2d: independent minimum-time solve of ONE corner by direct collocation in
the standard curvilinear form (Perantoni & Limebeer style), IPOPT via CasADi.

Independent variable: centre-line s (fixed 2 m grid), corner 1 of the 600/150
rectangle from a - 120 m (start of its 150 m entry straight + 30 m) to
b + 400 m on the 600 m exit straight. States per node: n (LEFT +, metres),
xi (heading relative to the centre line), v; control: path curvature kappa.
  dn/ds = (1 - n kc) tan xi,  dxi/ds = kappa (1 - n kc) / cos xi - kc,
  dsigma/ds = (1 - n kc) / cos xi  (trapezoid between nodes).
Car: the SAME feasibility as ideal_solver (q2_nlp's tables of A(v), up/dn(v, u)
from _feasible, power(v), drag(v)); the solver's rule: accel limits at the
step's start node, braking at its end node. Objective: sum dsigma / v_mean +
D_REM / v_end. Start state (n, xi, v) fixed to the start line's; end xi = 0.
Args: variant start(opt|A|arc55|...) [--nofix-start] [--profile]."""
import math
import sys
import time
import numpy as np
import casadi as ca
import q2_nlp as P
from common import OL, OUT, HALF_W
import q1b_shape as Q

variant, start = P.variant, P.start
ELLIPSE = "--tables" not in sys.argv
SIMPLE = next((tuple(float(x) for x in a.split("=")[1].split(",")) for a in sys.argv if a.startswith("--simple=")), None)
VMIN, VMAX = float(P.VV[0]), float(P.VV[-1])
DS_C = 2.0
S0, S1 = Q.a - 120.0, Q.b + 400.0
S = np.arange(S0, S1 + 1e-9, DS_C)
M = len(S)
KC = np.where((S >= Q.a) & (S <= Q.b), 1.0 / Q.R, 0.0)
# trapezoid of a step function: use the mid-step value for each step
KCm = np.where((0.5 * (S[:-1] + S[1:]) >= Q.a) & (0.5 * (S[:-1] + S[1:]) <= Q.b), 1.0 / Q.R, 0.0)


def init_from_rows(n_rows):
    """(n_left, xi, kappa, v) on S from a corridor-row line and its real solve,
    and the real solver's time from S0 to S1 (+ the same tail)."""
    ln, sol = Q.solve_line(P.car, Q.cor, None, n_rows)
    ld = ln["lap_dist"]
    o = np.argsort(ld)
    c = OL._rows_s(Q.cor)
    nl = -np.interp(S, c, n_rows)
    dn = np.gradient(nl, DS_C)
    xi = np.arctan(dn / (1 - nl * KC))
    kap = np.interp(S, ld[o], ln["kappa_h"][o])
    v = np.interp(S, ld[o], sol["v"][o])
    g = (ld >= S0) & (ld <= S1)
    t_real = float(np.sum(ln["ds"] / sol["v"][g])) + P.D_REM / v[-1]
    return nl, xi, kap, v, t_real


def build(nl0, xi0, v0, fix_line=None, end_xi=True):
    o = ca.Opti()
    n, xi, v, k = (o.variable(M) for _ in range(4))
    A_i = ca.interpolant("A", "bspline", [P.VV], P.A)
    UP_i = ca.interpolant("UP", "bspline", [P.VV, P.UU], P.UP.ravel(order="F"))
    DN_i = ca.interpolant("DN", "bspline", [P.VV, P.UU], P.DN.ravel(order="F"))
    PW_i = ca.interpolant("PW", "linear", [np.asarray(P.car.power_v, float)], np.asarray(P.car.power_g, float))
    kc = ca.DM(KC)
    sfac = (1 - n * kc) / ca.cos(xi)                       # dsigma/ds at the nodes
    dsig = DS_C * 0.5 * (sfac[:-1] + sfac[1:])
    fn = (1 - n * kc) * ca.tan(xi)
    fxi = k * sfac - kc
    o.subject_to(n[1:] == n[:-1] + DS_C * 0.5 * (fn[:-1] + fn[1:]))
    o.subject_to(xi[1:] == xi[:-1] + DS_C * 0.5 * (fxi[:-1] + fxi[1:]))
    o.subject_to(o.bounded(-HALF_W, n, HALF_W))
    o.subject_to(o.bounded(-0.6, xi, 0.6))
    o.subject_to(o.bounded(-0.08, k, 0.08))
    o.subject_to(n[0] == nl0); o.subject_to(xi[0] == xi0); o.subject_to(v[0] == v0)
    if end_xi:
        o.subject_to(xi[M - 1] == 0)
    o.subject_to(o.bounded(VMIN, v, VMAX))
    gy = k * v * v / P.G
    Av = A_i(v)
    u2 = (gy / Av) ** 2
    a = (v[1:] ** 2 - v[:-1] ** 2) / (2 * P.G * dsig)
    drag = lambda w: P.car.d0 + P.car.d2 * w * w          # noqa: E731
    if SIMPLE:
        # textbook point mass: constant mu friction ellipse, drive / brake caps, no drag
        mu, amax, bmax = SIMPLE
        u2 = (gy / mu) ** 2
        o.subject_to((ca.fmax(a, 0) / amax) ** 2 + u2[:-1] <= 1)
        o.subject_to((ca.fmin(a, 0) / bmax) ** 2 + u2[1:] <= 1)
        o.subject_to(u2 <= 1)
    else:
        o.subject_to(a <= PW_i(v[:-1]))
    if SIMPLE:
        pass
    elif ELLIPSE:
        # friction ellipse fitted to the solver's own edges at u = 0 (q3_caps: the
        # true edges are within ~3 % of an ellipse at u 0.5 / 0.9): smooth, C1
        up0 = UP_i(ca.horzcat(v[:-1], ca.DM.zeros(M - 1)).T).T
        dn0 = -DN_i(ca.horzcat(v[1:], ca.DM.zeros(M - 1)).T).T
        at0 = a + drag(v[:-1])
        at1 = a + drag(v[1:])
        o.subject_to((ca.fmax(at0, 0) / up0) ** 2 + u2[:-1] <= 1)
        o.subject_to((ca.fmin(at1, 0) / dn0) ** 2 + u2[1:] <= 1)
        o.subject_to(u2 <= 1)
    else:
        o.subject_to(o.bounded(-Av, gy, Av))
        u = ca.fmin(ca.sqrt(gy * gy + 1e-8) / Av, 1.0)
        o.subject_to(a <= UP_i(ca.horzcat(v[:-1], u[:-1]).T).T - drag(v[:-1]))
        o.subject_to(a >= DN_i(ca.horzcat(v[1:], u[1:]).T).T - drag(v[1:]))
    if fix_line is not None:
        o.subject_to(n == fix_line)
    J = ca.sum1(2 * dsig / (v[:-1] + v[1:])) + P.D_REM / v[M - 1]
    o.minimize(J)
    return o, (n, xi, v, k), J


def solve(o, vars_, J, init, max_iter=3000):
    for var, val in zip(vars_, init):
        o.set_initial(var, val)
    o.solver("ipopt", {"print_time": 0}, {"print_level": 0, "max_iter": max_iter, "tol": 1e-9,
                                            "acceptable_tol": 1e-7, "sb": "yes"})
    try:
        sol = o.solve()
    except RuntimeError:
        sol = o.debug
    return [np.asarray(sol.value(x)).ravel() for x in vars_], float(sol.value(J)), o.stats()["return_status"]


def describe(n, xi, v, k, tag):
    mid = 0.5 * (Q.a + Q.b)
    rel = S - mid
    cont = np.flatnonzero(n >= HALF_W - 0.05)          # inside = LEFT edge
    out = {}
    if len(cont):
        # heading turned = track heading (from kc) + xi
        th = np.concatenate([[0], np.cumsum(KCm * DS_C)]) + xi
        out.update(contact0=rel[cont[0]], contact1=rel[cont[-1]],
                   head_mid=math.degrees(th[cont[len(cont) // 2]]))
    else:
        out.update(n_in_max=n.max(), at=rel[int(np.argmax(n))])
    iv = int(np.argmin(v))
    off = np.flatnonzero(n > -HALF_W + 0.05)
    out.update(vmin=v[iv] * 3.6, vmin_at=rel[iv], kmax_at=rel[int(np.argmax(k))], Rmin=1 / k.max(),
               leave=rel[off[0]] if len(off) else np.nan, back=rel[off[-1]] if len(off) else np.nan)
    print(f"  {tag}: " + ", ".join(f"{a} {b:+.1f}" for a, b in out.items()), flush=True)
    return out


def to_rows(n_left, base):
    c = OL._rows_s(Q.cor)
    nn = base.copy()
    w = (c >= S0) & (c <= S1)
    nn[w] = -np.interp(c[w], S, n_left)
    return np.clip(nn, -HALF_W, HALF_W)


def run(n_start_rows, base_rows, label):
    nl, xi, kap, v, t_real = init_from_rows(n_start_rows)
    # (a speeds-only evaluation with n fixed is infeasible: n's row-to-row
    # second differences give curvature spikes the real solver smooths away
    # (3.5 m Gaussian); the arbiter is the real lap_time of the result instead)
    o, vs, J = build(nl[0], xi[0], v[0])
    (n3, xi3, v3, k3), J3, st3 = solve(o, vs, J, (nl, xi, v, kap))
    J2 = float("nan")
    print(f"[{variant}] {label}: real solver window {t_real:.4f} s | NLP free {J3:.4f} s ({st3})", flush=True)
    describe(nl, xi, v, kap, "start")
    d = describe(n3, xi3, v3, k3, "free ")
    rows = to_rows(n3, base_rows)
    return rows, (n3, xi3, v3, k3), J2, J3, d


if __name__ == "__main__":
    t0 = time.time()
    TAG = "" if (Q.R == 40.0 and Q.SHORT == 150.0) else f"R{Q.R:g}_"
    f_opt = OUT / (f"{TAG}rect_opt.npy" if variant == "base" else f"{TAG}sweep_{variant}.npy")
    n_opt = np.load(f_opt) if f_opt.exists() else OL.min_curvature(Q.cor)
    if start == "opt":
        n_s = n_opt
    elif start == "A":
        n_s = OL.min_curvature(Q.cor)
    else:
        n_s = Q.two_arc(math.radians(float(start[3:])), n_opt)[0]
    rows, st, J2, J3, d = run(n_s, n_opt, start)
    np.save(OUT / f"{TAG}curvi_rows_{variant}_{start}{'_simple' if SIMPLE else ''}.npy", rows)
    Q.show("NLP line", Q.shape(rows)[0])
    Q.show("optimiser", Q.shape(n_opt)[0])
    print(f"({time.time() - t0:.0f} s)")
    if "--profile" in sys.argv:
        n3, xi3, v3, k3 = st
        mid = 0.5 * (Q.a + Q.b)
        for i in range(0, M, 4):
            if -90 < S[i] - mid < 90:
                print(f"{S[i] - mid:+7.1f} n_left {n3[i]:+6.2f} R {1 / max(abs(k3[i]), 1e-6):7.1f} v {v3[i] * 3.6:6.1f}")
