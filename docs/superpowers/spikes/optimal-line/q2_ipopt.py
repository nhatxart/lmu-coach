"""Q2c: the collocation problem of q2_nlp.py (same car tables, constraints and
objective) solved by IPOPT through CasADi with exact derivatives, in stages:
 1. geometry: the path variables fitted to the start line (least squares) under
    the end constraints (no speeds);
 2. speeds only on that fixed path (= this evaluator's time of the start line);
 3. everything free from there.
Args: variant start [--profile].  Needs `--with casadi`."""
import math
import sys
import time
import numpy as np
import casadi as ca
import q2_nlp as P
from common import OL, OUT
import q1b_shape as Q

N = P.N
variant, start = P.variant, P.start
VMIN, VMAX = float(P.VV[0]), float(P.VV[-1])


class Prob:
    def __init__(self):
        o = self.opti = ca.Opti()
        self.k, self.v = o.variable(N + 1), o.variable(N + 1)
        self.psi, self.X, self.Y = o.variable(N + 1), o.variable(N + 1), o.variable(N + 1)
        self.h = o.variable()

    def geometry(self):
        o, k, psi, X, Y, h = self.opti, self.k, self.psi, self.X, self.Y, self.h
        o.subject_to(psi[0] == 0)
        o.subject_to(X[0] == P.XS)
        pm = 0.5 * (psi[:-1] + psi[1:])
        o.subject_to(psi[1:] == psi[:-1] + h * 0.5 * (k[:-1] + k[1:]))
        o.subject_to(X[1:] == X[:-1] + h * ca.cos(pm))
        o.subject_to(Y[1:] == Y[:-1] + h * ca.sin(pm))
        o.subject_to(psi[N] == math.pi / 2)
        o.subject_to(Y[N] == P.YF)
        # corridor: entry straight (X < 0) on Y, exit straight (Y > 0) on X, the arc in between
        rr = ca.if_else(Y > 0, X, ca.if_else(X < 0, -Y, ca.sqrt(X * X + Y * Y + 1e-9)))
        o.subject_to(o.bounded(P.ri, rr, P.ro))
        o.subject_to(o.bounded(1.0, h, 6.0))
        o.subject_to(o.bounded(-0.08, k, 0.08))

    def speeds(self, v0):
        o, k, v, h = self.opti, self.k, self.v, self.h
        A_i = ca.interpolant("A", "bspline", [P.VV], P.A)
        UP_i = ca.interpolant("UP", "bspline", [P.VV, P.UU], P.UP.ravel(order="F"))
        DN_i = ca.interpolant("DN", "bspline", [P.VV, P.UU], P.DN.ravel(order="F"))
        PW_i = ca.interpolant("PW", "linear", [np.asarray(P.car.power_v, float)],
                              np.asarray(P.car.power_g, float))
        o.subject_to(v[0] == v0)
        o.subject_to(o.bounded(VMIN, v, VMAX))
        gy = k * v * v / P.G
        Av = A_i(v)
        o.subject_to(o.bounded(-Av, gy, Av))
        u = ca.fmin(ca.sqrt(gy * gy + 1e-8) / Av, 1.0)
        a = (v[1:] ** 2 - v[:-1] ** 2) / (2 * P.G * h)
        drag = lambda w: P.car.d0 + P.car.d2 * w * w          # noqa: E731
        o.subject_to(a <= PW_i(v[:-1]))
        o.subject_to(a <= UP_i(ca.horzcat(v[:-1], u[:-1]).T).T - drag(v[:-1]))
        o.subject_to(a >= DN_i(ca.horzcat(v[1:], u[1:]).T).T - drag(v[1:]))
        self.J = ca.sum1(2 * h / (v[:-1] + v[1:])) + P.D_REM / v[N]

    def init(self, z, psi, X, Y):
        o = self.opti
        o.set_initial(self.k, z[:N + 1]); o.set_initial(self.v, np.clip(z[N + 1:2 * N + 2], VMIN, VMAX))
        o.set_initial(self.h, z[2 * N + 2]); o.set_initial(self.psi, psi)
        o.set_initial(self.X, X); o.set_initial(self.Y, Y)

    def run(self, J, max_iter=3000):
        o = self.opti
        # every variable must appear (Opti refuses .value of unused ones): a negligible term
        J = J + 1e-12 * (ca.sumsqr(self.v) + ca.sumsqr(self.X) + ca.sumsqr(self.Y) + ca.sumsqr(self.psi))
        o.minimize(J)
        o.solver("ipopt", {"print_time": 0}, {"print_level": 0, "max_iter": max_iter, "tol": 1e-8,
                                                "acceptable_tol": 1e-6, "sb": "yes"})
        try:
            sol = o.solve()
        except RuntimeError:
            sol = o.debug
        st = o.stats()["return_status"]
        z = np.concatenate([sol.value(self.k), sol.value(self.v), [sol.value(self.h), sol.value(self.Y)[0]]])
        return z, (sol.value(self.psi), sol.value(self.X), sol.value(self.Y)), st, float(sol.value(J))


def stage_fit(z0):
    """1: geometry fitted to the start's path (the resampled line itself, not
    the integral of its finite-difference curvature, which drifts)."""
    psi0, X0, Y0 = P.LAST_XY
    p = Prob(); p.geometry()
    p.init(z0, psi0, X0, Y0)
    J = ca.sumsqr(p.X - X0) + ca.sumsqr(p.Y - Y0) + 1e3 * ca.sumsqr(ca.diff(p.k))
    z, pxy, st, _ = p.run(J)
    return z, pxy, st


def stage_speeds(z, pxy, v0):
    """2: the path fixed, speeds free."""
    p = Prob(); p.speeds(v0)
    o = p.opti
    o.subject_to(p.k == z[:N + 1]); o.subject_to(p.h == z[2 * N + 2])
    p.init(z, *pxy)
    zz, _, st, J = p.run(p.J)
    return zz, st, J


def stage_full(z, pxy, v0):
    p = Prob(); p.geometry(); p.speeds(v0)
    p.init(z, *pxy)
    return p.run(p.J)


def cl(X, Y, i):
    """Centre-line position of a path point relative to the corner midpoint."""
    if Y[i] > 0:
        return Q.R * math.pi / 4 + Y[i]
    if X[i] < 0:
        return X[i] - Q.R * math.pi / 4
    return Q.R * (math.atan2(X[i], -Y[i]) - math.pi / 4)


def describe(z, pxy, tag):
    psi, X, Y = pxy
    rr = P.radial(X, Y)
    kk, vv = z[:N + 1], z[N + 1:2 * N + 2]
    out = {}
    cont = np.flatnonzero(rr <= P.ri + 0.05)
    if len(cont):
        out.update(contact0=cl(X, Y, cont[0]), contact1=cl(X, Y, cont[-1]),
                   head_mid=math.degrees(psi[cont[len(cont) // 2]]))
    iv = int(np.argmin(vv))
    off = np.flatnonzero(rr < P.ro - 0.05)
    out.update(vmin=vv[iv] * 3.6, vmin_at=cl(X, Y, iv), kmax_at=cl(X, Y, int(np.argmax(kk))), Rmin=1 / kk.max(),
               leave=cl(X, Y, int(off[0])) if len(off) else np.nan,
               back=cl(X, Y, int(off[-1])) if len(off) else np.nan)
    print(f"  {tag}: " + ", ".join(f"{k} {v:+.1f}" for k, v in out.items()), flush=True)
    return out


def run(n_start, n_base, v0=None, label=""):
    z0, t_real, v0r = P.guess_from_n(n_start)
    v0 = v0r if v0 is None else v0
    zf, pxy, st1 = stage_fit(z0)
    zs, st2, Js = stage_speeds(zf, pxy, v0)
    zz, pxy3, st3, J3 = stage_full(zs, pxy, v0)
    print(f"[{variant}] {label}: real solver window {t_real:.4f} s | fit {st1} | speeds-only {Js:.4f} s ({st2}) "
          f"| free {J3:.4f} s ({st3})", flush=True)
    describe(zs, pxy, "start (fitted)")
    d = describe(zz, pxy3, "free optimum")
    return zz, pxy3, J3, Js, v0, d


if __name__ == "__main__":
    t0 = time.time()
    f_opt = OUT / ("rect_opt.npy" if variant == "base" else f"sweep_{variant}.npy")
    n_opt = np.load(f_opt) if f_opt.exists() else OL.min_curvature(Q.cor)
    v0 = P.guess_from_n(n_opt)[2]
    if start == "opt":
        n_s = n_opt
    elif start == "A":
        n_s = OL.min_curvature(Q.cor)
    else:
        n_s = Q.two_arc(math.radians(float(start[3:])), n_opt)[0]
    zz, pxy, J, Js, v0, d = run(n_s, n_opt, v0, start)
    np.save(OUT / f"ipopt_{variant}_{start}.npy", zz)
    nn = P.rows_from_z(zz, n_opt)
    np.save(OUT / f"ipopt_rows_{variant}_{start}.npy", nn)
    Q.show("NLP", Q.shape(nn)[0])
    Q.show("optimiser", Q.shape(n_opt)[0])
    print(f"({time.time() - t0:.0f} s)")
    if "--profile" in sys.argv:
        psi, X, Y = pxy
        rr = P.radial(X, Y)
        for i in range(0, N + 1, 4):
            print(f"{cl(X, Y, i):+7.1f} rr-ri {rr[i] - P.ri:5.2f} R {1 / max(abs(zz[i]), 1e-6):7.1f} "
                  f"v {zz[N + 1 + i] * 3.6:6.1f} psi {math.degrees(psi[i]):5.1f}")
