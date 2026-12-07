"""Q4e: the optimiser's gradient at the banked inside-edge optimum, along the
direction to the (faster) wide line: optimiser gradient . dp vs central
differences of the objective, and the adjoint split by solver key
(ks, kv, gy0, gz0, grade, ds) along the same row direction."""
import sys
import numpy as np
from scipy.optimize import lsq_linear
from common import OL, LG, SV, OUT
import q4_bank as B

for nm in sys.argv[1:]:
    tp = OL._arrays(B.topo(*B.SCEN[nm]))
    cor = OL._arrays(B.cor)
    ne = np.load(OUT / f"bound_{nm}_0.npy")
    nw = np.load(OUT / f"restart_{nm}.npy")
    M = len(LG.line_from_offsets(cor, tp, ne)["ks"])
    knots = OL._knots(cor, ne, OL.CTRL_CORNER_M)
    Bm = OL._basis(cor, knots)
    obj = OL._Objective(B.car, cor, tp, Bm, M, 0.0, lambda *a: None)
    fit = lambda n: lsq_linear(Bm, n, method="trf", lsq_solver="lsmr", tol=1e-10).x   # noqa: E731
    pe, pw = fit(ne), fit(nw)
    dp = pw - pe
    f0, g = obj(pe)
    raw = Bm @ pe
    print(f"[{nm}] f(pe) {f0:.4f} (lap_time edge {OL.lap_time(B.car, cor, tp, ne):.4f}); f(pw) {obj(pw)[0]:.4f}; "
          f"rows past the inside bound {int(np.sum(raw < obj.lo_r - 1e-6))}, max past {np.max(obj.lo_r - raw):.3f} m")
    print(f"   optimiser gradient . dp = {g @ dp:+.4f} s per unit")
    for eps in (0.01, 0.03, 0.1):
        fp, fm = obj.value(pe + eps * dp)[0], obj.value(pe - eps * dp)[0]
        print(f"   FD eps {eps}: (f+ - f-)/2eps = {(fp - fm) / (2 * eps):+.4f}, one-sided (f+ - f0)/eps = {(fp - f0) / eps:+.4f}")
    # adjoint split along the ROW direction dn = n(pe + e dp) - n(pe - e dp)
    e = 0.01
    n_p, n_m = obj.n_of(pe + e * dp), obj.n_of(pe - e * dp)
    ln0 = obj.geometry(obj.n_of(pe))
    sol0 = SV.solve(obj.car, ln0, "balanced", clamp=False)
    adj = OL._adjoint(obj.car, ln0, sol0)
    lp, lm = obj.geometry(n_p), obj.geometry(n_m)
    parts = {k: float(np.sum(np.asarray(adj[k]) * (np.asarray(lp[k]) - np.asarray(lm[k]))) / (2 * e))
             for k in ("ks", "kv", "gy0", "gz0", "grade")}
    parts["ds"] = float(adj["ds"] * (lp["ds"] - lm["ds"]) / (2 * e))
    Tp = SV.solve(obj.car, lp, "balanced", clamp=False)["time"]
    Tm = SV.solve(obj.car, lm, "balanced", clamp=False)["time"]
    print(f"   adjoint split: " + ", ".join(f"{k} {v:+.4f}" for k, v in parts.items()) +
          f" | sum {sum(parts.values()):+.4f} vs FD of T on the same lines {(Tp - Tm) / (2 * e):+.4f}", flush=True)
