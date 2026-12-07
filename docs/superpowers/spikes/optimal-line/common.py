"""Shared helpers for the apex investigation spikes (12/6/2026). Read-only use
of backend/app and backend/tests (rectangle builder copied from
test_optimal_line so the test module is not imported)."""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "tests"))

import numpy as np  # noqa: E402

from app import line_geometry as LG  # noqa: E402
from app import optimal_line as OL  # noqa: E402
from app import ideal_solver as SV  # noqa: E402
from app import ideal_car as C  # noqa: E402
from synthetic_ideal import true_car  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
HALF_W = 6.0


def rect(long=600.0, short=150.0, w=HALF_W, step=0.25, R=40.0, sweep=math.pi / 2):
    """test_optimal_line._rect, generalised: four left corners of radius R."""
    pts, corners = [], []
    s, x, z, h = 0.0, 0.0, 0.0, 0.0
    for L in (long, short, long, short):
        k = int(round(L / step))
        for i in range(k):
            pts.append((x + math.cos(h) * i * step, z + math.sin(h) * i * step))
        x, z = x + math.cos(h) * L, z + math.sin(h) * L
        s += L
        cx, cz = x - math.sin(h) * R, z + math.cos(h) * R
        k = int(round(R * sweep / step))
        for i in range(k):
            a = h + i * step / R
            pts.append((cx + math.sin(a) * R, cz - math.cos(a) * R))
        corners.append((s, s + R * sweep))
        s += R * sweep
        h += sweep
        x, z = cx + math.sin(h) * R, cz - math.cos(h) * R
    p = np.array(pts)
    return LG.corridor_from_centreline(p[:, 0], p[:, 1], w, w), corners


def track(segs, w=HALF_W, step=0.25):
    """Closed track from (kind, a, b) segments: ('S', L) straight,
    ('C', R, sweep_rad) left arc. Returns corridor and the arcs' (start, end) s."""
    pts, corners = [], []
    s, x, z, h = 0.0, 0.0, 0.0, 0.0
    for sg in segs:
        if sg[0] == "S":
            L = sg[1]
            k = int(round(L / step))
            for i in range(k):
                pts.append((x + math.cos(h) * i * step, z + math.sin(h) * i * step))
            x, z = x + math.cos(h) * L, z + math.sin(h) * L
            s += L
        else:
            R, sw = sg[1], sg[2]
            cx, cz = x - math.sin(h) * R, z + math.cos(h) * R
            k = int(round(R * sw / step))
            for i in range(k):
                a = h + i * step / R
                pts.append((cx + math.sin(a) * R, cz - math.cos(a) * R))
            corners.append((s, s + R * sw))
            s += R * sw
            h += sw
            x, z = cx + math.sin(h) * R, cz - math.cos(h) * R
    p = np.array(pts)
    return LG.corridor_from_centreline(p[:, 0], p[:, 1], w, w), corners


def solve_line(car, cor, topo, n):
    ln = LG.line_from_offsets(cor, topo, n)
    sol = SV.solve(car, ln, "balanced", clamp=False)
    return ln, sol


def corner_report(car, cor, topo, n, corner, tol=0.05):
    """Apex candidates relative to the corner's geometric midpoint (centre-line s):
    inside-contact stretch (n within tol of the left bound), min speed, peak |kappa_h|."""
    ln, sol = solve_line(car, cor, topo, n)
    c = OL._rows_s(cor)
    bl = np.asarray(cor["b_left"])
    a, b = corner
    mid = 0.5 * (a + b)
    win = (c > a - 60) & (c < b + 60)
    idx = np.flatnonzero(win)
    contact = idx[n[idx] <= -bl[idx] + tol]
    out = {"mid": mid, "argmin_n": float(c[idx[np.argmin(n[idx])]] - mid),
           "n_min": float(n[idx].min())}
    if len(contact):
        out["contact_start"] = float(c[contact[0]] - mid)
        out["contact_end"] = float(c[contact[-1]] - mid)
        out["contact_mid"] = 0.5 * (out["contact_start"] + out["contact_end"])
    ld = ln["lap_dist"]
    gw = (ld > a - 60) & (ld < b + 60)
    gi = np.flatnonzero(gw)
    v = sol["v"]
    out["vmin_at"] = float(ld[gi[np.argmin(v[gi])]] - mid)
    out["vmin_kmh"] = float(v[gi].min() * 3.6)
    kh = np.abs(ln["kappa_h"])
    out["kmax_at"] = float(ld[gi[np.argmax(kh[gi])]] - mid)
    out["kmax_R"] = float(1 / kh[gi].max())
    # curvature-weighted centroid of the turn (where the heading change happens)
    w = kh[gi]
    out["kcentroid"] = float(np.sum(w * (ld[gi] - mid)) / np.sum(w))
    out["time_s"] = sol["time"]
    return out


def fmt(d):
    return ", ".join(f"{k} {v:+.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in d.items())
