"""Q2a: why does optimise() not move from A when kt = 0.5? Log of the run,
two-arc lines under that car, and a finite-difference probe of lap_time."""
import dataclasses
import math
import numpy as np
from common import OL, true_car
import q1b_shape as Q

car = dataclasses.replace(true_car(), kt=0.5)
Q.car = car
nA = OL.min_curvature(Q.cor)
print("A", Q.shape(nA)[0]["T"])
for deg in (45, 50, 55, 60):
    nn, _, _ = Q.two_arc(math.radians(deg), nA)
    Q.show(f"2arc {deg}", Q.shape(nn)[0])
res = OL.optimise(car, Q.cor, None, {"A": nA}, log=print)
print({k: res[k] for k in ("time_s", "start", "stopped") if k in res})
print("history", res.get("history")[:10] if res.get("history") else None)
print("max |n - A|", np.abs(res["n"] - nA).max())
# FD probe: a Gaussian bump (sigma 6 m, 0.2 m) moved along corner 1
c = OL._rows_s(Q.cor)
T0 = OL.lap_time(car, Q.cor, None, nA)
for off in range(-80, 81, 10):
    bump = 0.2 * np.exp(-0.5 * ((c - (Q.mid + off)) / 6.0) ** 2)
    tp = OL.lap_time(car, Q.cor, None, np.clip(nA + bump, -6, 6))
    tm = OL.lap_time(car, Q.cor, None, np.clip(nA - bump, -6, 6))
    print(f"bump at {off:+4d}: dT(+) {1e3 * (tp - T0):+8.3f} ms  dT(-) {1e3 * (tm - T0):+8.3f} ms")
