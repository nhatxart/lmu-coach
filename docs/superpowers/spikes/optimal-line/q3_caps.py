"""Q3a: the car's capacities vs speed (true_car, flat, straight and at
gy = 0 / 50 % / 90 % of lateral capacity): braking tyre demand, traction, power, drag."""
import numpy as np
from common import SV, true_car

car = true_car()


def edge(v, gy, up):
    lo, hi = (0.0, 2.0) if up else (0.0, -5.5)
    if not SV._feasible(car, "balanced", v, lo, gy, 0.0):
        return np.nan
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if SV._feasible(car, "balanced", v, mid, gy, 0.0):
            lo = mid
        else:
            hi = mid
    return lo


def latcap(v):
    lo, hi = 0.0, 4.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if any(SV._feasible(car, "balanced", v, g, mid, 0.0) for g in SV.G_TRY):
            lo = mid
        else:
            hi = mid
    return lo


print(" v m/s | A_lat g | brake tyre g (gy 0/.5A/.9A) | traction tyre g (0/.5A/.9A) | power g | drag g")
for v in (15, 20, 25, 30, 35, 40, 50, 60, 70):
    A = latcap(v)
    b = [edge(v, f * A, False) for f in (0, .5, .9)]
    t = [edge(v, f * A, True) for f in (0, .5, .9)]
    print(f"{v:5.0f} | {A:.3f} | " + " ".join(f"{x:+.3f}" for x in b) + " | "
          + " ".join(f"{x:+.3f}" for x in t) + f" | {float(car.power(v, 0)):.3f} | {float(car.drag(v)):.3f}")
