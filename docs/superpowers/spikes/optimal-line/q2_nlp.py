"""Q2b: independent cross-check. Minimum-time line through corner 1 of the
600/150 rectangle by DIRECT COLLOCATION (simultaneous: curvature AND speed are
the variables, SLSQP), not the nested solve-then-descend of optimise().

Local frame of the corner: centre of the corner at the origin, entry along +X
on Y in [-ro, -ri], exit along +Y on X in [ri, ro] (left turn).
Variables: kappa_k at N+1 nodes uniform in arc length h (clothoid pieces),
v_k at the nodes, h, the start offset Y_0. Path from X = XS (heading 0) to
Y = YF (heading 90 deg). Car: tables of the lateral capacity A(v) and the tyre
demand edges up / dn(v, gy / A) from ideal_solver._feasible (balanced, flat),
power(v) and drag(v) from the car: the SAME feasibility as the solver, its
accel / brake rule (accel at the step's start point, brake at its end point).
Objective: sum 2 h / (v_k + v_k+1) + D_REM / v_N (rest of the straight).
Args: car variant (base | kt0.5 | pow0.35 ...), start (opt | arc55 | A)."""
import dataclasses
import math
import sys
import time
import numpy as np
from scipy.optimize import minimize
from scipy.interpolate import RegularGridInterpolator
from common import OL, OUT, SV, true_car, HALF_W
import q1b_shape as Q
from app import track_corridor as tc

G = 9.81
XS, YF, D_REM = -120.0, 400.0, 120.0     # corner 1's entry straight is the 150 m one
NSEG = 200
ri, ro = Q.R - HALF_W, Q.R + HALF_W

variant = sys.argv[1] if len(sys.argv) > 1 else "base"
start = sys.argv[2] if len(sys.argv) > 2 else "opt"
VAR = {"base": {}, "kt0.5": {"kt": 0.5}, "kt0.3": {"kt": 0.3}, "pow0.35": {"power_g": [0.35] * 7},
       "pow0.2": {"power_g": [0.2] * 7}, "kb2": {"kb": 2.0}, "kb0.5": {"kb": 0.5},
       "strong": {"kt": 3.0, "kb": 3.0, "power_g": [3 * g for g in true_car().power_g]}}
car = dataclasses.replace(true_car(), **VAR[variant])
Q.car = car

# â”€â”€ car tables â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
VV = np.arange(8.0, 90.01, 1.0)
UU = np.linspace(0.0, 1.0, 51)


def _bis(f, lo, hi, it=40):
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        ok = f(mid)
        lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
    return lo


Vg = VV[:, None] * np.ones_like(UU)[None, :]
A = _bis(lambda gy: np.any([SV._feasible(car, "balanced", VV, g, gy, 0.0) for g in SV.G_TRY], 0),
         np.zeros_like(VV), np.full_like(VV, 4.0))
GY = A[:, None] * UU[None, :] * 0.9999
seed = np.full(Vg.shape, np.nan)
for g in sorted(SV.G_TRY):          # any feasible demand as a seed
    ok = SV._feasible(car, "balanced", Vg, g, GY, 0.0)
    seed = np.where(np.isnan(seed) & ok, g, seed)
assert not np.isnan(seed).any()
UP = _bis(lambda t: SV._feasible(car, "balanced", Vg, t, GY, 0.0), seed.copy(), np.full(Vg.shape, 2.0))
DN = _bis(lambda t: SV._feasible(car, "balanced", Vg, t, GY, 0.0), seed.copy(), np.full(Vg.shape, -5.5))
fA = lambda v: np.interp(v, VV, A)                                          # noqa: E731
_up = RegularGridInterpolator((VV, UU), UP, bounds_error=False, fill_value=None)
_dn = RegularGridInterpolator((VV, UU), DN, bounds_error=False, fill_value=None)


def fup(v, u):
    return _up(np.stack([v, np.clip(u, 0, 1)], -1))


def fdn(v, u):
    return _dn(np.stack([v, np.clip(u, 0, 1)], -1))


power = lambda v: np.interp(v, car.power_v, car.power_g)                    # noqa: E731
drag = lambda v: car.d0 + car.d2 * v * v                                    # noqa: E731

# â”€â”€ path â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
N = NSEG


def path(z):
    k, h, y0 = z[:N + 1], z[2 * N + 2], z[2 * N + 3]
    psi = np.concatenate([[0.0], np.cumsum(h * 0.5 * (k[:-1] + k[1:]))])
    pm = 0.5 * (psi[:-1] + psi[1:])
    X = XS + np.concatenate([[0.0], np.cumsum(h * np.cos(pm))])
    Y = y0 + np.concatenate([[0.0], np.cumsum(h * np.sin(pm))])
    return psi, X, Y


def radial(X, Y):
    return np.where(Y > 0, X, np.where(X < 0, -Y, np.hypot(X, Y)))


def cons(z):
    k, v, h = z[:N + 1], z[N + 1:2 * N + 2], z[2 * N + 2]
    psi, X, Y = path(z)
    rr = radial(X, Y)
    gy = k * v * v / G
    Av = fA(v)
    u = np.abs(gy) / Av
    a = (v[1:] ** 2 - v[:-1] ** 2) / (2 * G * h)
    return np.concatenate([
        rr - ri, ro - rr,
        Av - np.abs(gy),
        power(v[:-1]) - a,
        fup(v[:-1], u[:-1]) - drag(v[:-1]) - a,
        a - (fdn(v[1:], u[1:]) - drag(v[1:])),
    ])


def eqs(z, v0):
    psi, X, Y = path(z)
    return np.array([psi[-1] - math.pi / 2, (Y[-1] - YF) / 10.0, z[N + 1] - v0])


def obj(z):
    v, h = z[N + 1:2 * N + 2], z[2 * N + 2]
    return float(np.sum(2 * h / (v[:-1] + v[1:])) + D_REM / v[-1])


# â”€â”€ frame and initial guesses â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
corA = OL._arrays(Q.cor)
x0, z0, hx, hz = tc.centre_at(corA, np.array([Q.a - 30]))
F = np.array([hx[0], hz[0]]); Lv = np.array([-hz[0], hx[0]])
O = np.array([x0[0], z0[0]]) + 30 * F + Q.R * Lv


def to_local(wx, wz):
    d = np.stack([wx - O[0], wz - O[1]], -1)
    return d @ F, d @ Lv


def to_world(X, Y):
    return O[0] + X * F[0] + Y * Lv[0], O[1] + X * F[1] + Y * Lv[1]


def guess_from_n(n_rows):
    ln, sol = Q.solve_line(car, Q.cor, None, n_rows)
    X, Y = to_local(ln["x"], ln["z"])
    # the grid point nearest the window ends, then resample uniformly in arc length
    on_entry = (Y > -ro - 1) & (Y < -ri + 1)
    on_exit = (X > ri - 1) & (X < ro + 1)
    i0 = int(np.argmin(np.abs(X - XS) + 1e6 * ~on_entry))
    i1 = int(np.argmin(np.abs(Y - YF) + 1e6 * ~on_exit))
    idx = np.arange(i0, i1 + 1) % len(X)
    Xs, Ys, vs = X[idx], Y[idx], sol["v"][idx]
    sg = np.concatenate([[0], np.cumsum(np.hypot(np.diff(Xs), np.diff(Ys)))])
    h = sg[-1] / N
    st = np.linspace(0, sg[-1], N + 1)
    Xi, Yi = np.interp(st, sg, Xs), np.interp(st, sg, Ys)
    psi = np.unwrap(np.arctan2(np.gradient(Yi), np.gradient(Xi)))
    k = np.gradient(psi, h)
    v = np.interp(st, sg, vs)
    # window time of the real solver between the same points + the same tail
    t_real = float(np.sum(ln["ds"] / sol["v"][idx][:-1])) + D_REM / vs[-1]
    global LAST_XY
    LAST_XY = (psi - psi[0], Xi, Yi)
    return np.concatenate([k, v, [h, Yi[0]]]), t_real, sol["v"][idx][0]


LAST_XY = None


def solve_v_only(z):
    """Fix the line, optimise speeds only: the evaluator's own lap time of a line."""
    zk = z.copy()

    def o(vv):
        zz = zk.copy(); zz[N + 1:2 * N + 2] = vv
        return obj(zz)

    def c(vv):
        zz = zk.copy(); zz[N + 1:2 * N + 2] = vv
        return cons(zz)[2 * (N + 1):]
    v0 = z[N + 1]
    r = minimize(o, z[N + 1:2 * N + 2], method="SLSQP", constraints=[
        {"type": "ineq", "fun": c}, {"type": "eq", "fun": lambda vv: np.array([vv[0] - v0])}],
        bounds=[(5, 90)] * (N + 1), options={"maxiter": 500, "ftol": 1e-10})
    return r.fun, r


def rows_from_z(z, base):
    psi, X, Y = path(z)
    wx, wz = to_world(X, Y)
    sg = np.concatenate([[0], np.cumsum(np.hypot(np.diff(X), np.diff(Y)))])
    s, n = tc.project_on_corridor(corA, Q.a + XS + sg, wx, wz, iters=10)
    c = OL._rows_s(Q.cor)
    win = (c > s.min() + 1) & (c < s.max() - 1)
    o = np.argsort(s)
    nn = base.copy()
    nn[win] = np.interp(c[win], s[o], n[o])
    return np.clip(nn, -HALF_W, HALF_W)


if __name__ == "__main__":
    t0 = time.time()
    f_opt = OUT / ("rect_opt.npy" if variant == "base" else f"sweep_{variant}.npy")
    n_opt = np.load(f_opt) if f_opt.exists() else OL.min_curvature(Q.cor)
    z_opt, t_real_opt, v0 = guess_from_n(n_opt)
    t_eval_opt, _ = solve_v_only(z_opt)
    print(f"[{variant}] optimiser line: real solver window {t_real_opt:.4f} s, collocation evaluator "
          f"{t_eval_opt:.4f} s (speed-only)", flush=True)
    if start == "opt":
        z_init = z_opt
    elif start == "A":
        z_init = guess_from_n(OL.min_curvature(Q.cor))[0]
    else:
        z_init = guess_from_n(Q.two_arc(math.radians(float(start[3:])), n_opt)[0])[0]
    z_init[N + 1] = v0
    bnds = [(-0.06, 0.06)] * (N + 1) + [(5, 90)] * (N + 1) + [(1.0, 6.0), (-ro, -ri)]
    r = minimize(obj, z_init, method="SLSQP", bounds=bnds,
                 constraints=[{"type": "ineq", "fun": cons}, {"type": "eq", "fun": lambda z: eqs(z, v0)}],
                 options={"maxiter": 1500, "ftol": 1e-10})
    z = r.x
    viol = min(0.0, cons(z).min())
    print(f"[{variant}] collocation from {start}: {r.fun:.4f} s ({r.message}, {r.nit} it, min constraint "
          f"{viol:.2e}, {time.time() - t0:.0f} s)", flush=True)
    np.save(OUT / f"nlp_{variant}_{start}.npy", z)
    # shape of the collocation line
    psi, X, Y = path(z)
    rr = radial(X, Y)
    sg = np.arange(N + 1) * z[2 * N + 2]
    cont = np.flatnonzero(rr <= ri + 0.05)
    k, v = z[:N + 1], z[N + 1:2 * N + 2]
    # position along the centre line relative to the corner midpoint: arc angle -> R * (theta - pi/4)
    def cl(i):
        if Y[i] > 0:
            return Q.R * math.pi / 4 + Y[i]
        if X[i] < 0:
            return X[i] - Q.R * math.pi / 4
        return Q.R * (math.atan2(X[i], -Y[i]) - math.pi / 4)
    if len(cont):
        print(f"  contact {cl(cont[0]):+.1f} .. {cl(cont[-1]):+.1f} m, heading at contact mid "
              f"{math.degrees(psi[cont[len(cont) // 2]]):.1f} deg")
    else:
        i = int(np.argmin(rr)); print(f"  no contact; closest {rr[i] - ri:.2f} m at {cl(i):+.1f} m, heading {math.degrees(psi[i]):.1f}")
    iv = int(np.argmin(v))
    print(f"  vmin {v[iv] * 3.6:.1f} km/h at {cl(iv):+.1f} m; kmax at {cl(int(np.argmax(k))):+.1f} (R {1 / k.max():.1f})")
    # back on the real model
    nn = rows_from_z(z, n_opt)
    d = Q.shape(nn)[0]
    Q.show("NLP line", d)
    Q.show("optimiser", Q.shape(n_opt)[0])
    np.save(OUT / f"nlp_rows_{variant}_{start}.npy", nn)
