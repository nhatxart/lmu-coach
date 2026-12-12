"""Stage 2 spike S1 (12/11/2026): what can be identified from one recording.
Read-only on data/sessions. Usage:
  uv run --no-project --with duckdb --with numpy python -u s1_identify.py <file.duckdb>

Kinematics (every recorder file of hf1 with the wheel ground-velocity channels):
  rear axle lateral ground velocity = vy - b r          -> b (CG to rear axle)
  front axle (small steer) = vy + a r - delta vx         -> a, steer gain
  long. ground velocity left - right = t r              -> track widths
Dynamics (only files whose Tire Lateral / Longitudinal Force / Tire Load are populated):
  m ay = sum Fy                                          -> mass
  Izz r' = a Fyf - b Fyr + t/2 (dFx)                     -> Izz
  sum Fz left - right = 2 m ay h / t                     -> CG height
Signs are not assumed: every regression has free coefficients and the fit says the sign.
"""
import sys
import numpy as np
import duckdb

f = sys.argv[1]
c = duckdb.connect(f, read_only=True)
tabs = {r[0] for r in c.execute("select table_name from information_schema.tables").fetchall()}
units = {r[0]: r[2] for r in c.execute("select * from channelsList").fetchall()}


def one(name):
    return np.asarray([r[0] for r in c.execute(f'select value from "{name}"').fetchall()], float)


def four(name):
    return np.asarray(c.execute(f'select value1, value2, value3, value4 from "{name}"').fetchall(), float).T


def ok(name):
    return name in tabs and units.get(name) != "unpopulated_by_lmu"


vxl, vyl, vzl = one("Local Vel X"), one("Local Vel Y"), one("Local Vel Z")
r = one("Yaw Rate")
ra = one("Yaw Accel")
gy = one("G Force Lat")
gx = one("G Force Long")
steer = one("Steering Pos")
lat = four("Lateral Ground Vel")
lon = four("Longitudinal Ground Vel")
n = min(len(vxl), len(r), lat.shape[1])
vxl, vyl, vzl, r, ra, gy, gx, steer = (a[:n] for a in (vxl, vyl, vzl, r, ra, gy, gx, steer))
lat, lon = lat[:, :n], lon[:, :n]
surf = four("Surface Type")[:, :n] if ok("Surface Type") else np.zeros((4, n))
fwd = -vzl                                       # ISI frame: +z rear
vy = vxl                                         # +x left
spd = np.hypot(fwd, vy)
m = (spd > 25) & np.all(surf <= 1, axis=0) & np.all(np.isfinite(lat), axis=0)
print(f"{f.split(chr(92))[-1]}\n samples {n}, used {m.sum()} (v > 25 m/s, on track)")


def lsq(y, X, names, mask=m):
    A = np.column_stack([x[mask] for x in X])
    coef, *_ = np.linalg.lstsq(A, y[mask], rcond=None)
    res = y[mask] - A @ coef
    r2 = 1 - res.var() / y[mask].var()
    print("   " + ", ".join(f"{k} {v:+.4f}" for k, v in zip(names, coef)) + f"  (R2 {r2:.4f}, rms {res.std():.4f})")
    return coef


one_ = np.ones(n)
print(" yaw rate sign vs lateral g * v (curvature): corr", np.corrcoef(r[m], (gy * 9.81 / np.maximum(spd, 1))[m])[0, 1].round(3))
for lbl, idx in (("rear", (2, 3)), ("front", (0, 1))):
    vl = lat[list(idx)].mean(axis=0)
    print(f" {lbl} axle lateral ground vel = c0 + c_vy vy + c_r r" + (" + c_d steer*v" if lbl == "front" else ""))
    X, nm = [one_, vy, r], ["c0", "c_vy", "c_r"]
    if lbl == "front":
        X.append(steer * spd); nm.append("c_d")
    lsq(vl, X, nm)
for lbl, (i, j) in (("front", (0, 1)), ("rear", (2, 3))):
    print(f" {lbl} long ground vel left - right = c0 + c_r r   (|c_r| = track)")
    lsq(lon[i] - lon[j], [one_, r], ["c0", "c_r"])
# slip-angle check: atan(lat/lon) vs body slip
beta = np.degrees(np.arctan2(vy, fwd))
print(f" body slip |beta| p50 / p99 (deg): {np.percentile(abs(beta[m]), 50):.2f} / {np.percentile(abs(beta[m]), 99):.2f}")

if ok("Tire Lateral Force") and ok("Tire Load"):
    fy = four("Tire Lateral Force")[:, :n]
    fxw = four("Tire Longitudinal Force")[:, :n]
    fz = four("Tire Load")[:, :n]
    print(" DYNAMICS (forces populated)")
    print("  sum Fy = m * (G Lat * 9.81)  ->  m")
    lsq(fy.sum(axis=0), [gy * 9.81], ["m"])
    print("  sum Fz = W0 + k v^2  (static weight, downforce)")
    lsq(fz.sum(axis=0), [one_, spd ** 2], ["W0", "k"])
    fyf, fyr = fy[0] + fy[1], fy[2] + fy[3]
    print("  yaw accel = (cf Fyf + cr Fyr + cxf dFx_f + cxr dFx_r) / Izz")
    co = lsq(ra, [fyf, fyr, fxw[0] - fxw[1], fxw[2] - fxw[3]], ["a/I", "-b/I", "tf/2I", "tr/2I"])
    # smoothed (0.1 s box) and with the yaw accel from the yaw rate's own derivative
    k5 = np.ones(10) / 10
    sm = lambda x: np.convolve(x, k5, "same")  # noqa: E731
    gt = one("GPS Time")[:n]
    rd = np.gradient(sm(r), gt)
    for lbl, y in (("Yaw Accel 0.1 s", sm(ra)), ("d(yaw rate)/dt 0.1 s", rd)):
        print(f"  {lbl}: yaw accel x 1000 = (a/I Fyf - b/I Fyr + dFx terms) x 1000")
        co = lsq(1000 * y, [sm(fyf), sm(fyr), sm(fxw[0] - fxw[1]), sm(fxw[2] - fxw[3])], ["a/I", "-b/I", "tf/2I", "tr/2I"])
        print(f"   Izz from a = 1.68: {1.68 / abs(co[0]) * 1000:.0f} kg m2, from b = 1.44: {1.44 / abs(co[1]) * 1000:.0f}")
    # a, b from kinematics above are printed; Izz from each arm
    print("  lateral transfer: (FzL - FzR) = c * m ay  -> c = 2h/t")
    lsq((fz[0] + fz[2]) - (fz[1] + fz[3]), [one_, gy * 9.81], ["c0", "2h/t*m"])
    print("  longitudinal transfer: (Fzf - Fzr) = c0 + c1 v^2 + c2 m ax -> c2 = 2h/L")
    lsq((fz[0] + fz[1]) - (fz[2] + fz[3]), [one_, spd ** 2, gx * 9.81], ["c0", "c_v2", "2h/L*m"])
    # per-axle cornering: Fy_axle / Fz_axle vs slip angle (rad) at small slip -> cornering stiffness coefficient
    sl = four("Slip Angle")[:, :n]
    for lbl, (i, j) in (("front", (0, 1)), ("rear", (2, 3))):
        mu = (fy[i] + fy[j]) / np.maximum(fz[i] + fz[j], 1)
        a_ = 0.5 * (sl[i] + sl[j])
        mm = m & (abs(a_) < np.radians(1.5))
        print(f"  {lbl}: Fy/Fz per rad of slip at |alpha| < 1.5 deg (normalised cornering stiffness)")
        lsq(mu, [one_, a_], ["c0", "CS/Fz"], mm)
else:
    print(" forces not populated: dynamics need priors / indirect identification")
