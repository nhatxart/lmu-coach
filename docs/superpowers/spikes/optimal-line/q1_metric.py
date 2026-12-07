"""Q1: where is the apex of the current optimum (rectangle 600/150, R40, w 12,
true_car) by each definition? Saves out/rect_opt.npy."""
import time
import numpy as np
from common import OL, OUT, rect, true_car, corner_report, fmt

cor, corners = rect()
car = true_car()
f = OUT / "rect_opt.npy"
if f.exists():
    n = np.load(f)
else:
    t0 = time.time()
    res = OL.optimise(car, cor, None, {"A": OL.min_curvature(cor)}, log=lambda *a: None)
    n = res["n"]
    np.save(f, n)
    print(f"optimise {res['time_s']:.4f} s in {time.time() - t0:.0f} s, stopped {res['stopped']}")
print("lap", OL.lap_time(car, cor, None, n))
for k, cr in enumerate(corners):
    print(k, fmt(corner_report(car, cor, None, n, cr)))
nA = OL.min_curvature(cor)
print("min-curvature start A, lap", OL.lap_time(car, cor, None, nA))
for k, cr in enumerate(corners):
    print(k, fmt(corner_report(car, cor, None, nA, cr)))
