"""Stage 2 spike S2 (12/11/2026): one Road Atlanta corner, minimum time by direct
collocation (CasADi + IPOPT), two car models with the SAME tyres and loads:
  pm  : quasi-steady point mass (stage 1's physics): path curvature is a control,
        axle lateral forces = the steady split m v^2 kappa (b/L, a/L), each axle
        inside its own friction circle (perfect combined slip, no yaw transient)
  dyn : planar single-track (bicycle) with yaw inertia Izz, slip angles, MF
        lateral curve per axle, friction-ellipse combined slip, longitudinal load
        transfer, steering as a state (rate-limited), drive rear / brake split.
Flat track (no banking / grade) on the real corridor centre and bounds.
Read-only use of backend/app and data/. Usage (repo root):
  uv run --no-project --with casadi --with numpy --with scipy --with duckdb --with fastapi --with pydantic \
     python -u docs/superpowers/spikes/optimal-line-stage2/s2_corner_ocp.py [s0 s1] [key=value ...]
keys: izz (x m a b), h, dmax (rad/s steering rate), ap_f, ap_r (peak slip deg), ds
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import casadi as ca

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "backend"))
from app import line_geometry as LG  # noqa: E402
from app import track_corridor as TC  # noqa: E402
from app.track_topography import _row_centres  # noqa: E402

args = [a for a in sys.argv[1:] if "=" not in a]
kw = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
S0, S1 = (float(args[0]), float(args[1])) if len(args) >= 2 else (650.0, 1150.0)
DS = float(kw.get("ds", 2.0))
D_REM = 200.0                      # exit reward: time to cover D_REM more metres at the exit speed

# ── car (Porsche 911 GT3 R, spike values; [id] = identified in S1, [a] = assumed) ──
G = 9.81
m = 1350.0                         # [a] GT3 + driver + fuel
a_, b_ = 1.33, 1.07                # [id] kinematic CG -> axles (S1: 1.29/1.05 raw, /c_vy 1.34/1.07)
L = a_ + b_
h = float(kw.get("h", 0.45))       # [a] GT3 CG height
Izz = float(kw.get("izz", 0.67)) * m * a_ * b_   # [id on Ferrari 499P: Izz / (m a b) = 0.67]
mu_f, mu_r = 1.40, 1.50            # [a] ~ ideal-lap mu1 front/rear 1.33/1.48 (front-limited)
k_load = 0.10                      # [a] load sensitivity of mu
kdf, df_front = float(kw.get("kdf", 1.5)), 0.45   # [a] downforce N/(m/s)^2: +20 % load at 150 km/h
cd = m * G * 4.8e-5                # ideal_car DRAG_PRIOR LMGT3 (g per (m/s)^2)
P_max = 330e3                      # [a] W at the wheels
bias_f = 0.60                      # [a] brake share front
DMAX = float(kw.get("dmax", 1.0))  # [a] road-wheel steering rate, rad/s
ap_f, ap_r = math.radians(float(kw.get("ap_f", 5.0))), math.radians(float(kw.get("ap_r", 4.5)))
C_MF = 1.5
B_f, B_r = math.tan(math.pi / (2 * C_MF)) / ap_f, math.tan(math.pi / (2 * C_MF)) / ap_r

# ── geometry: Road Atlanta corridor, centre curvature (left +), bounds ──
cor = json.load(open(ROOT / "data/track_reference/road_atlanta.corridor.json"))["layouts"][0]
Lc, Nr = float(cor["length_m"]), int(cor["rows"])
rows_c = _row_centres(Lc, Nr, float(cor["row_step_m"]))
ln0 = LG.line_from_offsets(cor, None, np.zeros(Nr), ds=1.0)
ld, kh = np.asarray(ln0["lap_dist"]), np.asarray(ln0["kappa_h"])
S = np.arange(S0, S1 + 1e-9, DS)
M = len(S)
KC = np.interp(S, ld, kh)
SM = 0.5 * (S[:-1] + S[1:])
KCm = np.interp(SM, ld, kh)
bl = np.interp(S, rows_c, np.asarray(cor["b_left"], float))
br = np.interp(S, rows_c, np.asarray(cor["b_right"], float))
NL_LO, NL_HI = -br + 0.0, bl - 0.0          # n_left in [-b_right, b_left]


def recorded_speed(s):
    """median Ground Speed of the Manthey 10/26 file at Lap Dist s (all laps, > 30 m/s)."""
    import duckdb
    f = ROOT / "data/sessions/Michelin Raceway Road Atlanta-The Bend Manthey 2026 _92_WEC-2026-10-26T04_07_00Z.duckdb"
    c = duckdb.connect(str(f), read_only=True)
    lap = np.asarray([r[0] for r in c.execute('select value from "Lap Dist"').fetchall()], float)
    v = np.asarray([r[0] for r in c.execute('select value from "Ground Speed"').fetchall()], float) / 3.6
    k = len(v) / len(lap)
    vv = v[(np.arange(len(lap)) * k).astype(int).clip(0, len(v) - 1)]
    sel = (abs(lap - s) < 4) & (vv > 30)
    return float(np.median(vv[sel])), float(np.max(vv[sel]))


V0, V0max = recorded_speed(S0)


def loads(v, Fx):
    """axle loads with downforce and longitudinal transfer (ax from the force, quasi-static)."""
    ax = (Fx - cd * v * v) / m
    Fzf = m * G * b_ / L + kdf * df_front * v * v - m * ax * h / L
    Fzr = m * G * a_ / L + kdf * (1 - df_front) * v * v + m * ax * h / L
    return Fzf, Fzr


def mu_of(mu0, Fz, Fz0):
    return mu0 * (1 - k_load * (Fz / Fz0 - 1))


Fz0f, Fz0r = m * G * b_ / L, m * G * a_ / L


def axle_forces(v, Fd, Fb):
    Fx = Fd + Fb
    Fzf, Fzr = loads(v, Fx)
    Df, Dr = mu_of(mu_f, Fzf, Fz0f) * Fzf, mu_of(mu_r, Fzr, Fz0r) * Fzr
    return Fzf, Fzr, Df, Dr, bias_f * Fb, Fd + (1 - bias_f) * Fb


def trap(o, x, f, dsv):
    o.subject_to(x[1:] == x[:-1] + dsv * 0.5 * (f[:-1] + f[1:]))


def solve_pm(init=None):
    o = ca.Opti()
    n, xi, v, k, Fd, Fb = (o.variable(M) for _ in range(6))
    kc = ca.DM(KC)
    Fzf, Fzr, Df, Dr, Fxf, Fxr = axle_forces(v, Fd, Fb)
    sf = (1 - n * kc) / ca.cos(xi)                     # dsigma/ds
    trap(o, n, (1 - n * kc) * ca.tan(xi), DS)
    trap(o, xi, k * sf - kc, DS)
    ax = (Fd + Fb - cd * v * v) / m
    trap(o, v, ax / v * sf, DS)                       # dv/ds = (dv/dt) / (ds/dt), ds/dt = v / sf
    Fyf, Fyr = m * v * v * k * b_ / L, m * v * v * k * a_ / L
    o.subject_to(Fxf ** 2 + Fyf ** 2 <= Df ** 2)
    o.subject_to(Fxr ** 2 + Fyr ** 2 <= Dr ** 2)
    o.subject_to(Fd * v <= P_max)
    o.subject_to(Fd >= 0); o.subject_to(Fb <= 0)
    o.subject_to(o.bounded(ca.DM(NL_LO), n, ca.DM(NL_HI)))
    o.subject_to(o.bounded(-0.8, xi, 0.8)); o.subject_to(o.bounded(-0.1, k, 0.1))
    o.subject_to(o.bounded(10, v, 90))
    o.subject_to(v[0] == V0); o.subject_to(xi[0] == 0); o.subject_to(xi[M - 1] == 0)
    J = ca.sum1(DS * 0.5 * (sf[:-1] / v[:-1] + sf[1:] / v[1:])) + D_REM / v[M - 1]
    # kreg: a small curvature-rate penalty (s per (1/m per m)^2) so IPOPT can restore feasibility
    o.minimize(J + 1e-9 * ca.sumsqr(ca.diff(Fd)) + 1e-9 * ca.sumsqr(ca.diff(Fb))
               + float(kw.get("kreg", 0.0)) * ca.sumsqr(ca.diff(k) / DS))
    o.set_initial(v, V0 * 0.8); o.set_initial(k, KC); o.set_initial(Fd, 0); o.set_initial(Fb, 0)
    if init:
        for var, val in zip((n, xi, v, k, Fd, Fb), init):
            o.set_initial(var, val)
    o.solver("ipopt", {"print_time": 0}, {"print_level": 0, "max_iter": 3000, "sb": "yes", "tol": 1e-8})
    t = time.time()
    try:
        sol = o.solve()
    except RuntimeError:
        sol = o.debug
    out = {x: np.asarray(sol.value(y)).ravel() for x, y in zip(("n", "xi", "v", "k", "Fd", "Fb"), (n, xi, v, k, Fd, Fb))}
    out.update(J=float(sol.value(J)), status=o.stats()["return_status"], secs=time.time() - t,
               iters=o.stats()["iter_count"])
    return out


def solve_dyn(pm):
    o = ca.Opti()
    n, xi, vx, vy, r, d, dd, Fd, Fb = (o.variable(M) for _ in range(9))
    kc = ca.DM(KC)
    Fzf, Fzr, Df, Dr, Fxf, Fxr = axle_forces(vx, Fd, Fb)
    af = d - ca.atan((vy + a_ * r) / vx)
    ar = -ca.atan((vy - b_ * r) / vx)
    # combined slip: the lateral force shrinks by the friction ellipse of the axle's Fx
    cf = ca.sqrt(ca.fmax(1 - (Fxf / Df) ** 2, 1e-4))
    cr = ca.sqrt(ca.fmax(1 - (Fxr / Dr) ** 2, 1e-4))
    Fyf = Df * ca.sin(C_MF * ca.atan(B_f * af)) * cf
    Fyr = Dr * ca.sin(C_MF * ca.atan(B_r * ar)) * cr
    o.subject_to(Fxf ** 2 <= Df ** 2); o.subject_to(Fxr ** 2 <= Dr ** 2)
    if "alim" in kw:      # slip angles held inside what the car has shown (deg)
        al = math.radians(float(kw["alim"]))
        o.subject_to(o.bounded(-al, af, al)); o.subject_to(o.bounded(-al, ar, al))
    if "blim" in kw:      # body slip held inside what the car has shown (deg)
        o.subject_to(o.bounded(-math.tan(math.radians(float(kw["blim"]))) * vx, vy,
                               math.tan(math.radians(float(kw["blim"]))) * vx))
    sdot = (vx * ca.cos(xi) - vy * ca.sin(xi)) / (1 - n * kc)
    dvx = (Fxf * ca.cos(d) - Fyf * ca.sin(d) + Fxr - cd * vx * vx) / m + vy * r
    dvy = (Fyf * ca.cos(d) + Fxf * ca.sin(d) + Fyr) / m - vx * r
    dr = (a_ * (Fyf * ca.cos(d) + Fxf * ca.sin(d)) - b_ * Fyr) / Izz
    dn = vx * ca.sin(xi) + vy * ca.cos(xi)
    dxi = r - kc * sdot
    for x, f in ((n, dn), (xi, dxi), (vx, dvx), (vy, dvy), (r, dr), (d, dd)):
        trap(o, x, f / sdot, DS)
    o.subject_to(Fd * vx <= P_max)
    o.subject_to(Fd >= 0); o.subject_to(Fb <= 0)
    o.subject_to(o.bounded(-DMAX, dd, DMAX))
    o.subject_to(o.bounded(-0.4, d, 0.4))
    o.subject_to(o.bounded(ca.DM(NL_LO), n, ca.DM(NL_HI)))
    o.subject_to(o.bounded(-0.8, xi, 0.8)); o.subject_to(o.bounded(10, vx, 90))
    o.subject_to(vx[0] == V0); o.subject_to(xi[0] == 0); o.subject_to(vy[0] == 0)
    o.subject_to(r[0] == V0 * KC[0]); o.subject_to(xi[M - 1] == 0)
    J = ca.sum1(DS * 0.5 * (1 / sdot[:-1] + 1 / sdot[1:])) + D_REM / vx[M - 1]
    o.minimize(J + 1e-9 * ca.sumsqr(ca.diff(Fd)) + 1e-9 * ca.sumsqr(ca.diff(Fb)) + 1e-6 * ca.sumsqr(dd))
    # warm start from the point mass: vy 0, r = v kappa, delta = L kappa (kinematic)
    o.set_initial(n, pm["n"]); o.set_initial(xi, pm["xi"]); o.set_initial(vx, pm["v"])
    o.set_initial(vy, 0); o.set_initial(r, pm["v"] * pm["k"]); o.set_initial(d, L * pm["k"])
    o.set_initial(dd, 0); o.set_initial(Fd, pm["Fd"]); o.set_initial(Fb, pm["Fb"])
    o.solver("ipopt", {"print_time": 0}, {"print_level": 0, "max_iter": 5000, "sb": "yes", "tol": 1e-8})
    t = time.time()
    try:
        sol = o.solve()
    except RuntimeError:
        sol = o.debug
    names = ("n", "xi", "vx", "vy", "r", "d", "dd", "Fd", "Fb")
    out = {x: np.asarray(sol.value(y)).ravel() for x, y in zip(names, (n, xi, vx, vy, r, d, dd, Fd, Fb))}
    out["af"] = np.asarray(sol.value(af)).ravel(); out["ar"] = np.asarray(sol.value(ar)).ravel()
    out.update(J=float(sol.value(J)), status=o.stats()["return_status"], secs=time.time() - t,
               iters=o.stats()["iter_count"])
    out["v"] = np.hypot(out["vx"], out["vy"])
    return out


def path_radius(n_left, win_m=20.0):
    """tightest radius of the line, curvature averaged over win_m of path."""
    px, pz = TC.world_at(cor, S, -n_left)
    seg = np.hypot(np.diff(px), np.diff(pz))
    h_ = np.unwrap(np.arctan2(np.diff(pz), np.diff(px)))
    sig = np.concatenate([[0], np.cumsum(seg)])
    hs = np.interp(np.arange(0, sig[-1], 1.0), 0.5 * (sig[:-1] + sig[1:]), h_)
    w = int(win_m)
    kap = (hs[w:] - hs[:-w]) / win_m
    i = int(np.argmax(abs(kap)))
    return 1 / abs(kap[i]), float(S0 + i + w / 2), float(sig[-1])


def report(tag, res):
    rad, at, plen = path_radius(res["n"])
    iv = int(np.argmin(res["v"]))
    print(f" {tag}: J {res['J']:.4f} s ({res['status']}, {res['iters']} it, {res['secs']:.1f} s) | "
          f"vmin {res['v'][iv] * 3.6:.1f} km/h at s {S[iv]:.0f} | v_end {res['v'][-1] * 3.6:.1f} | "
          f"tightest R(20 m) {rad:.1f} m at s {at:.0f} | path {plen:.1f} m | n_left at vmin {res['n'][iv]:+.2f}", flush=True)
    return rad


if __name__ == "__main__":
    print(f"Road Atlanta s {S0:.0f}..{S1:.0f}, ds {DS}, V0 {V0 * 3.6:.1f} km/h (max of laps {V0max * 3.6:.1f}), "
          f"Izz {Izz:.0f} kg m2 ({Izz / (m * a_ * b_):.2f} m a b), h {h}, dmax {DMAX}, alpha_peak {math.degrees(ap_f):.1f}/{math.degrees(ap_r):.1f} deg; "
          f"centre kappa max {abs(KC).max():.4f} 1/m at s {S[int(np.argmax(abs(KC)))]:.0f}", flush=True)
    # simple start: the centre line at a constant speed the corner allows (2 g on the centre)
    vstart = np.clip(np.sqrt(1.5 * G / np.maximum(np.abs(KC), 1e-4)), 15, V0)
    vstart = np.minimum.accumulate(vstart[::-1])[::-1] * 0 + vstart.min()
    seed = {"n": np.zeros(M), "xi": np.zeros(M), "v": vstart, "k": KC, "Fd": np.zeros(M), "Fb": np.zeros(M)}
    pm = solve_pm([seed[k] for k in ("n", "xi", "v", "k", "Fd", "Fb")])
    if pm["status"] != "Solve_Succeeded":
        dyn0 = solve_dyn(seed)
        report("dyn (from seed)", dyn0)
        kk = np.gradient(dyn0["xi"], DS) / ((1 - dyn0["n"] * KC) / np.cos(dyn0["xi"])) + KC / ((1 - dyn0["n"] * KC) / np.cos(dyn0["xi"]))
        pm = solve_pm([dyn0["n"], dyn0["xi"], dyn0["vx"], kk, dyn0["Fd"], dyn0["Fb"]])
    report("pm ", pm)
    dyn = solve_dyn(pm)
    report("dyn", dyn)
    print(f"  dyn - pm: {dyn['J'] - pm['J']:+.4f} s; dyn max |beta| {np.degrees(np.max(abs(np.arctan2(dyn['vy'], dyn['vx'])))):.2f} deg, "
          f"max |alpha_f| {np.degrees(abs(dyn['af']).max()):.2f}, |alpha_r| {np.degrees(abs(dyn['ar']).max()):.2f} deg, "
          f"max |ddelta| {abs(dyn['dd']).max():.3f} rad/s, max |r'| ~ {np.max(abs(np.diff(dyn['r']) / DS * dyn['vx'][:-1])):.2f} rad/s2")
    tag = "_".join(f"{k}{v}" for k, v in kw.items())
    np.savez(Path(__file__).parent / "out" / f"s2_{int(S0)}_{int(S1)}_{tag}.npz", S=S, **{f"pm_{k}": v for k, v in pm.items() if isinstance(v, np.ndarray)},
             **{f"dyn_{k}": v for k, v in dyn.items() if isinstance(v, np.ndarray)})
