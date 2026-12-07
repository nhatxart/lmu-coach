"""Q1b: the corner shape of the optimum vs textbook two-arc lines (corner 1 of
the 600/150 rectangle): heading turned at the inside contact (45 deg =
symmetric for a 90 deg corner), throttle-on point, min speed, peak curvature,
corner time over a fixed window. Two-arc lines are spliced into the optimum."""
import math
import sys
import numpy as np
from common import OL, OUT, rect, true_car, solve_line, HALF_W
from app import track_corridor as tc

import os
R = float(os.environ.get("SPIKE_R", "40"))
SHORT = float(os.environ.get("SPIKE_SHORT", "150"))
cor, corners = rect(R=R, short=SHORT)
car = true_car()
n_opt = np.load(OUT / "rect_opt.npy") if R == 40.0 and SHORT == 150.0 else OL.min_curvature(cor)
c = OL._rows_s(cor)
a, b = corners[1]
mid = 0.5 * (a + b)
win = (c > a - 100) & (c < b + 150)


def two_arc(phi, base):
    corA = OL._arrays(cor)
    x0, z0, hx, hz = tc.centre_at(corA, np.array([a - 30]))
    f = np.array([hx[0], hz[0]]); l = np.array([-hz[0], hx[0]])
    O = np.array([x0[0], z0[0]]) + 30 * f + R * l
    ri, ro = R - HALF_W, R + HALF_W
    u = np.array([math.sin(phi), -math.cos(phi)])
    r1 = (ro - ri * math.cos(phi)) / (1 - math.cos(phi))
    r2 = (ro - ri * math.sin(phi)) / (1 - math.sin(phi))
    O1, O2 = (ri - r1) * u, (ri - r2) * u
    pts = []
    E = np.array([O1[0], -ro]); X = np.array([ro, O2[1]])
    for t in np.arange(-200, E[0], 0.25):
        pts.append((t, -ro))
    for q in np.arange(0, phi, 0.25 / r1):
        pts.append(tuple(O1 + r1 * np.array([math.sin(q), -math.cos(q)])))
    for q in np.arange(phi, math.pi / 2, 0.25 / r2):
        pts.append(tuple(O2 + r2 * np.array([math.sin(q), -math.cos(q)])))
    for t in np.arange(X[1], 250, 0.25):
        pts.append((ro, t))
    P = np.array(pts)
    wx = O[0] + P[:, 0] * f[0] + P[:, 1] * l[0]
    wz = O[1] + P[:, 0] * f[1] + P[:, 1] * l[1]
    seg = np.concatenate([[0], np.cumsum(np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1])))])
    s, n = tc.project_on_corridor(corA, a - 200 + seg, wx, wz, iters=10)
    o = np.argsort(s)
    nn = base.copy()
    nn[win] = np.interp(c[win], s[o], n[o])
    return np.clip(nn, -HALF_W, HALF_W), r1, r2


def shape(n):
    ln, sol = solve_line(car, cor, None, n)
    ld, v, kh, ds = ln["lap_dist"], sol["v"], ln["kappa_h"], ln["ds"]
    gw = np.flatnonzero((ld > a - 100) & (ld < b + 150))
    head = np.cumsum(kh[gw]) * ds                    # heading turned since a-100 (rad)
    ng = ln["n"][gw]
    cont = np.flatnonzero(ng <= -HALF_W + 0.05)
    if len(cont):
        ci = gw[cont[len(cont) // 2]]
        hc = math.degrees(head[cont[len(cont) // 2]])
        cs = ld[ci] - mid
    else:
        ci = gw[np.argmin(ng)]; hc = math.degrees(head[np.argmin(ng)]); cs = ld[ci] - mid
    iv = gw[np.argmin(v[gw])]
    gx = (np.roll(v, -1) ** 2 - v ** 2) / (2 * 9.81 * ds)
    after = gw[(gw > iv) & (gx[gw] > 0.02)]
    thr_on = ld[after[0]] - mid if len(after) else np.nan
    brk = gw[(gx[gw] < -0.1)]
    brk_start = ld[brk[0]] - mid if len(brk) else np.nan
    t_win = float(np.sum(ds / v[gw]))
    return dict(T=sol["time"], t_win=t_win, contact=cs, head_at_contact=hc,
                total_turn=math.degrees(head[-1]), vmin=v[iv] * 3.6, vmin_at=ld[iv] - mid,
                kmax_at=ld[gw[np.argmax(np.abs(kh[gw]))]] - mid, Rmin=1 / np.abs(kh[gw]).max(),
                brake_on=brk_start, throttle_on=thr_on,
                v_exit_100=np.interp(b + 100, ld[gw], v[gw]) * 3.6), ln, sol


def show(name, d):
    print(f"{name:10s} T {d['T']:.4f} win {d['t_win']:.4f} contact {d['contact']:+6.1f} m head@contact "
          f"{d['head_at_contact']:5.1f} deg vmin {d['vmin']:.1f} km/h at {d['vmin_at']:+6.1f} "
          f"kmax at {d['kmax_at']:+6.1f} (R {d['Rmin']:.1f}) brake_on {d['brake_on']:+6.1f} "
          f"thr_on {d['throttle_on']:+6.1f} v(b+100) {d['v_exit_100']:.1f}")


if __name__ == "__main__":
    d, ln, sol = shape(n_opt)
    show("optimum", d)
    show("minCurv A", shape(OL.min_curvature(cor))[0])
    for deg in (45, 50, 55, 60):
        nn, r1, r2 = two_arc(math.radians(deg), n_opt)
        show(f"2arc {deg}", shape(nn)[0])
    if "--profile" in sys.argv:
        ld = ln["lap_dist"]
        gw = np.flatnonzero((ld > a - 60) & (ld < b + 60))
        for i in gw[::2]:
            print(f"{ld[i] - mid:+7.1f} n {ln['n'][i]:+6.2f} R {1 / max(abs(ln['kappa_h'][i]), 1e-6):7.1f} "
                  f"v {sol['v'][i] * 3.6:6.1f} {sol['binding'][i]}")
