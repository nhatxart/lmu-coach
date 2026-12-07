"""Q4b: the exact marginal trade-off of a wider apex: optimise() with the
INSIDE bound of corner 1 moved out by d (rows a-30 .. b+30), from the flat
optimum clipped to it, to convergence. T(d) - T(0) per bank scenario.
Args: scenario names (q4_bank.SCEN)."""
import sys
import time
import numpy as np
from common import OL, OUT
import q4_bank as B

D = (0.0, 1.0, 2.0, 4.0)
for nm in sys.argv[1:]:
    tp = None if B.SCEN[nm] is None else B.topo(*B.SCEN[nm])
    row = []
    for d in D:
        t0 = time.time()
        cor = dict(B.cor)
        bl = np.asarray(cor["b_left"], float).copy()
        win = (B.c > B.a - 30) & (B.c < B.b + 30)
        bl[win] -= d
        cor["b_left"] = list(bl)
        n0 = np.maximum(B.n_flat, -bl)
        res = OL.optimise(B.car, cor, tp, {"flat": n0}, log=lambda *x: None)
        np.save(OUT / f"bound_{nm}_{d:g}.npy", res["n"])
        ap = B.apex(res["n"], tp)
        row.append((d, res["time_s"], ap))
        print(f"[{nm}] d {d:g}: T {res['time_s']:.4f} apex n {ap['n_apex']:+.2f} heading {ap['head']:.1f} "
              f"vmin {ap['vmin']:.1f} ({res['stopped']}, {time.time() - t0:.0f} s)", flush=True)
    t0v = row[0][1]
    print(f"[{nm}] T(d) - T(0) ms: " + " ".join(f"{d:g}:{1e3 * (t - t0v):+.0f}" for d, t, _ in row), flush=True)
