"""Q3b: optimum shape of corner 1 vs the car's exit / entry capacities.
Each variant: optimise from A (min curvature) on the 600/150 rectangle, then
q1b's shape metrics. Args: names of variants (default all)."""
import dataclasses
import sys
import time
import numpy as np
from common import OL, OUT, rect, true_car
import q1b_shape as Q

base = true_car()
VARIANTS = {
    "base": base,
    "kt0.5": dataclasses.replace(base, kt=0.5),
    "kt0.3": dataclasses.replace(base, kt=0.3),
    "pow0.35": dataclasses.replace(base, power_g=[0.35] * 7),
    "pow0.2": dataclasses.replace(base, power_g=[0.2] * 7),
    "kb2": dataclasses.replace(base, kb=2.0),
    "kb0.5": dataclasses.replace(base, kb=0.5),
    "strong": dataclasses.replace(base, kt=3.0, kb=3.0, power_g=[3 * g for g in base.power_g]),
}
names = sys.argv[1:] or list(VARIANTS)
for nm in names:
    car = VARIANTS[nm]
    tag = "" if (Q.R == 40.0 and Q.SHORT == 150.0) else f"R{Q.R:g}_"
    f = OUT / (f"{tag}rect_opt.npy" if nm == "base" and tag else f"{tag}sweep_{nm}.npy")
    t0 = time.time()
    if f.exists():
        n = np.load(f)
    else:
        res = OL.optimise(car, Q.cor, None, {"A": OL.min_curvature(Q.cor)}, log=lambda *a: None)
        n = res["n"]
        np.save(f, n)
    Q.car = car
    d = Q.shape(n)[0]
    dA = Q.shape(OL.min_curvature(Q.cor))[0]
    Q.show(nm, d)
    print(f"{'':10s} gain vs A {dA['T'] - d['T']:.4f} s   ({time.time() - t0:.0f} s)", flush=True)
