"""Q4c: optimise() with the FULL width from the forced-wide (d = 4) optimum:
does it stay wide (the inside-edge result was a local optimum) or go back?"""
import sys
import numpy as np
from common import OL, OUT
import q4_bank as B

for nm in sys.argv[1:]:
    tp = B.topo(*B.SCEN[nm])
    n4 = np.load(OUT / f"bound_{nm}_4.npy")
    n0 = np.load(OUT / f"bound_{nm}_0.npy")
    res = OL.optimise(B.car, B.cor, tp, {"edge": n0, "wide": n4}, log=lambda *x: None)
    ap = B.apex(res["n"], tp)
    print(f"[{nm}] full width, starts edge {res['starts']['edge']:.4f} / wide {res['starts']['wide']:.4f} -> "
          f"{res['time_s']:.4f} from {res['start']}; apex n {ap['n_apex']:+.2f} (heading {ap['head']:.1f}), "
          f"vmin {ap['vmin']:.1f}, {res['stopped']}", flush=True)
    np.save(OUT / f"restart_{nm}.npy", res["n"])
