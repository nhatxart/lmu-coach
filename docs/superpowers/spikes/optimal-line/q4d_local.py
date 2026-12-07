"""Q4d: is the inside-edge banked optimum a true LOCAL minimum? Lap time along
the straight path from it to the wide optimum (n = (1-t) n_edge + t n_wide), and
small widenings of its apex."""
import sys
import numpy as np
from common import OL, OUT
import q4_bank as B

for nm in [a for a in sys.argv[1:] if not a.startswith("--")]:
    tp = B.topo(*B.SCEN[nm])
    ne = np.load(OUT / f"bound_{nm}_0.npy")
    nw = np.load(OUT / (f"restart_{nm}.npy" if "--to-bound4" not in sys.argv else f"bound_{nm}_4.npy"))
    T0 = OL.lap_time(B.car, B.cor, tp, ne)
    path = [f"{t:g}:{1e3 * (OL.lap_time(B.car, B.cor, tp, (1 - t) * ne + t * nw) - T0):+.0f}"
            for t in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)]
    wid = [f"{d:g}:{1e3 * (OL.lap_time(B.car, B.cor, tp, B.widen(ne, d)) - T0):+.1f}" for d in (0.05, 0.1, 0.25, 0.5)]
    print(f"[{nm}] T_edge {T0:.4f}; along edge->wide, t: dT ms {' '.join(path)}")
    print(f"[{nm}] widen the edge optimum by d m: dT ms {' '.join(wid)}", flush=True)
