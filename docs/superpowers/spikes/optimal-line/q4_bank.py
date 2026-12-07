"""Q4: banking across the width on corner 1 of the 600/150 R40 rectangle.
Cross slope linear across the width from t_in (inside edge) to t_out (outside
edge), as the test's _bank_topo (bank + camber2) with 40 m ramps.
Per scenario: lap time of the flat optimum, a one-parameter "apex wider"
family (inside parts of the line moved out by d * their insideness), and
optimise() from the flat optimum (max_iter 120, as the test).
Args: scenario names (default all), --noopt to skip optimise."""
import math
import sys
import time
import numpy as np
from common import OL, LG, OUT, rect, true_car, HALF_W, solve_line

cor, corners = rect()
car = true_car()
n_flat = np.load(OUT / "rect_opt.npy")
c = OL._rows_s(cor)
a, b = corners[1]
mid = 0.5 * (a + b)


def topo(deg_in, deg_out, ramp=40.0):
    wgt = np.clip(np.minimum((c - (a - ramp)) / ramp, ((b + ramp) - c) / ramp), 0.0, 1.0)
    ti, to = math.tan(math.radians(deg_in)), math.tan(math.radians(deg_out))
    # slope(lat) = bank + 2 camber2 lat; lat -W (inside, left) -> ti, +W -> to
    bank = (ti + to) / 2
    camber2 = (to - ti) / (4 * HALF_W)
    return {"length_m": cor["length_m"], "row_step_m": cor["row_step_m"], "rows": cor["rows"],
            "h": [0.0] * cor["rows"], "bank": list(bank * wgt), "camber2": list(camber2 * wgt)}


SCEN = {"flat": None, "out6": (0, 6), "out12": (0, 12), "out24": (0, 24), "out36": (0, 36),
        "uniform6": (6, 6), "offcamber6": (0, -6)}


def apex(n, tp):
    ln, sol = solve_line(car, cor, tp, n)
    ld = ln["lap_dist"]
    gw = np.flatnonzero((ld > a - 100) & (ld < b + 150))
    head = np.degrees(np.cumsum(ln["kappa_h"][gw]) * ln["ds"])
    i = int(np.argmin(ln["n"][gw]))
    cont = np.flatnonzero(ln["n"][gw] <= ln["n"][gw][i] + 0.05)
    j = cont[len(cont) // 2]
    iv = gw[np.argmin(sol["v"][gw])]
    gy0 = ln["gy0"][gw]
    return dict(T=sol["time"], n_apex=ln["n"][gw][i], apex_at=ld[gw[j]] - mid, head=head[j],
                vmin=sol["v"][iv] * 3.6, vmin_at=ld[iv] - mid, gy0_min=gy0.min(), gy0_max=gy0.max())


def widen(n, d):
    w = np.clip(-n / HALF_W, 0.0, 1.0) * ((c > a - 100) & (c < b + 100))
    return np.clip(n + d * w, -HALF_W, HALF_W)


if __name__ == "__main__":
    names = [x for x in sys.argv[1:] if not x.startswith("--")] or list(SCEN)
    for nm in names:
        t0 = time.time()
        tp = None if SCEN[nm] is None else topo(*SCEN[nm])
        d0 = apex(n_flat, tp)
        scan = []
        for d in (0.5, 1.0, 2.0, 4.0, 6.0):
            scan.append(f"{d:g}:{1e3 * (OL.lap_time(car, cor, tp, widen(n_flat, d)) - d0['T']):+.0f}")
        print(f"[{nm}] flat-optimum line: T {d0['T']:.4f}, gy0 {d0['gy0_min']:+.3f}..{d0['gy0_max']:+.3f}, "
              f"apex n {d0['n_apex']:+.2f} | widen d m: dT ms " + " ".join(scan), flush=True)
        if "--noopt" in sys.argv or tp is None:
            continue
        res = OL.optimise(car, cor, tp, {"flat": n_flat}, log=lambda *x: None, max_iter=120)
        np.save(OUT / f"bank_{nm}.npy", res["n"])
        d1 = apex(res["n"], tp)
        print(f"   optimised: T {d1['T']:.4f} apex n {d1['n_apex']:+.2f} at {d1['apex_at']:+.1f} "
              f"(heading {d1['head']:.1f}), vmin {d1['vmin']:.1f} at {d1['vmin_at']:+.1f} "
              f"[{time.time() - t0:.0f} s]", flush=True)
