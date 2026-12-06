"""Line geometry (optimal line design 12/4/2026 §4, plan Task 4): a line n(s)
on the corridor rows as the solver's 3D line (ks, kv, grade, gy0, gz0) on a
uniform arc-length grid of its own path.

Checked on an in-memory circle (corridor_from_centreline) and on the
synthetic stadium ring (synthetic_track), whose geometry is known exactly:
every corner is a left-hander, the second semicircle (s 1000-1200 m) is
banked 0.08 m/m rising to the RIGHT of travel (the outside)."""

import math

import numpy as np
import pytest

from app import ideal_solver as SV
from app import line_geometry as LG
from app import track_corridor as tc
from app import track_topography as tt
from app.ideal_state import GRID_HZ, G, lap_raw
from synthetic_track import BANK, RADIUS_M, write_hilly_session


def _circle(r=100.0, n_pts=4000):
    """Counter-clockwise in world x/z: with the corridor's normal_sign +1
    (right = (dz, -dx)) the centre of the circle lies on the LEFT."""
    th = np.linspace(0.0, 2 * np.pi, n_pts, endpoint=False)
    return r * np.cos(th), r * np.sin(th)


def test_circle_curvature():
    x, z = _circle(100.0)
    cor = LG.corridor_from_centreline(x, z, 6.0, 6.0)
    for k in ("length_m", "row_step_m", "rows", "x", "z", "heading", "w_left", "w_right",
              "b_left", "b_right", "src_left", "src_right", "unstable", "lateral_sign", "normal_sign"):
        assert k in cor, k
    assert cor["length_m"] == pytest.approx(2 * np.pi * 100.0, rel=1e-4)
    assert np.allclose(tc.bounds_at(cor, np.array([0.0, 300.0])), 6.0)
    # n = +3: right of travel = the outside of this left turn, radius 103
    ln = LG.line_from_offsets(cor, None, np.full(cor["rows"], 3.0))
    assert np.allclose(np.abs(ln["ks"]), 1 / 103.0, rtol=0.005)
    assert np.all(ln["ks"] > 0) == (LG.GY_SIGN > 0)          # a left turn: ks has GY_SIGN's sign
    assert ln["ds"] == pytest.approx(2.0, rel=0.01)
    assert len(ln["s"]) * ln["ds"] == pytest.approx(2 * np.pi * 103.0, rel=1e-3)
    # flat: no grade, no vertical curvature, no offsets
    for k in ("grade", "kv", "gy0", "gz0"):
        assert np.all(ln[k] == 0.0), k
    # the grid points lie on the radius-103 circle
    assert np.allclose(np.hypot(ln["x"], ln["z"]), 103.0, atol=0.01)
    assert len(ln["sigma_of_row"]) == cor["rows"]


def _topo_for(cor, h, bank):
    """An in-memory topography layout on the corridor's rows."""
    return {"length_m": cor["length_m"], "row_step_m": cor["row_step_m"], "rows": cor["rows"],
            "h": list(map(float, h)), "bank": list(map(float, bank))}


def test_wrap_continuous():
    x, z = _circle(100.0)
    cor = LG.corridor_from_centreline(x, z, 6.0, 6.0)
    s = tt._row_centres(cor["length_m"], cor["rows"], cor["row_step_m"])
    L = cor["length_m"]
    n = 2.0 * np.sin(2 * np.pi * 3 * s / L + 0.7)
    topo = _topo_for(cor, 5.0 * np.sin(2 * np.pi * s / L + 0.3), 0.03 * np.cos(2 * np.pi * 2 * s / L))
    ln = LG.line_from_offsets(cor, topo, n)
    for k in ("ks", "grade", "n", "kv", "gy0"):
        a = np.asarray(ln[k], float)
        steps = np.abs(np.diff(a))
        wrap = abs(a[0] - a[-1])
        assert wrap <= 3 * np.median(steps) + 1e-12, (k, wrap, np.median(steps))
    # the grid starts at Lap Dist 0 and runs once around, monotonic
    assert ln["lap_dist"][0] == pytest.approx(0.0, abs=1e-9)
    assert np.all(np.diff(ln["lap_dist"]) > 0) and ln["lap_dist"][-1] < L


# ── the synthetic ring ──────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def ring(tmp_path_factory):
    path = write_hilly_session(tmp_path_factory.mktemp("lg") / "ring.duckdb",
                               lap_offsets=(0.0, 1.5, -1.5))
    c = tc.build_corridor([path], "synthetic-line-geometry", "Synthetic", {})
    assert c is not None and len(c["layouts"]) == 1
    topo = tt.pick_layout(tt.build_topography([path], "synthetic", "Synthetic"), None)
    assert topo is not None
    return path, c["layouts"][0], topo


def _lap(path, n):
    from app.telemetry import load_telemetry_file
    laps = load_telemetry_file(path, grid_hz=GRID_HZ)
    return next(l for l in laps if int(l.lap_number) == n)


def _semicircles(ld, margin=20.0):
    ld = np.mod(ld, 1200.0)
    return (((ld > 400 + margin) & (ld < 600 - margin))
            | ((ld > 1000 + margin) & (ld < 1200 - margin)))


@pytest.mark.parametrize("lap_no", [1, 2])
def test_ks_sign_matches_recorded(ring, lap_no):
    """The geometric ks against line_of's ks = g G Force Lat / v^2 on a lap's own
    line (lap 1: offset 1.5 with its kerb run to 5 m at s 540-700; lap 2:
    offset -1.5). Same sign, within 5 % RMS on the semicircles."""
    path, cor, topo = ring
    lap = _lap(path, lap_no)
    raw = lap_raw(lap)
    ref = SV.line_of(raw)
    # the lap's own lat on the corridor rows
    rows_s = tt._row_centres(cor["length_m"], cor["rows"], cor["row_step_m"])
    ld = SV.unwrap_lap_dist(lap.lap_dist_raw)
    lat = int(cor["lateral_sign"]["value"]) * np.asarray(lap.channels["Path Lateral"], float)
    keep = np.isfinite(ld) & np.isfinite(lat)
    n = np.interp(rows_s, ld[keep], lat[keep], period=cor["length_m"])
    ln = LG.line_from_offsets(cor, topo, n)
    mine = np.interp(np.mod(ref["lap_dist"], cor["length_m"]), ln["lap_dist"], ln["ks"],
                     period=cor["length_m"])
    m = _semicircles(ref["lap_dist"])
    assert m.sum() > 100
    assert np.all(np.sign(mine[m]) == np.sign(ref["ks"][m]))
    rel = np.sqrt(np.mean((mine[m] - ref["ks"][m]) ** 2)) / np.sqrt(np.mean(ref["ks"][m] ** 2))
    print(f"lap {lap_no}: ks RMS difference {100 * rel:.2f} % of the recorded RMS")
    assert rel <= 0.05, rel


def test_bank_reduces_lateral_demand(ring):
    """Second semicircle: a left turn on a road rising to the right (the
    outside). phi (rise of the LEFT side) < 0; the bank takes part of the
    lateral demand (gy0 opposes ks v^2/g) and adds normal load; every output
    follows the §4 formulas."""
    _, cor, topo = ring
    ln = LG.line_from_offsets(cor, topo, np.zeros(cor["rows"]))
    ld = ln["lap_dist"]
    mid = (ld > 1040) & (ld < 1160)
    phi = ln["phi"]
    assert np.allclose(phi[mid], -math.atan(BANK), atol=0.01)
    assert np.allclose(phi[(ld > 440) & (ld < 560)], 0.0, atol=0.005)    # first semicircle: flat across
    assert np.allclose(phi, -np.arctan(tt.cross_slope(topo, ld, ln["n"])), atol=1e-12)
    # §4 formulas, within 1e-6
    kh, kz = ln["kappa_h"], ln["kappa_v"]
    c, s_ = np.cos(phi), np.sin(phi)
    assert np.allclose(ln["ks"], LG.GY_SIGN * (kh * c + kz * s_), atol=1e-6, rtol=0)
    assert np.allclose(ln["gy0"], LG.GY_SIGN * s_, atol=1e-6, rtol=0)
    assert np.allclose(ln["kv"], -kh * s_ + kz * c, atol=1e-6, rtol=0)
    assert np.allclose(ln["gz0"], c - 1.0, atol=1e-6, rtol=0)
    # the left turn: kappa_h ~ 1/R
    assert np.allclose(kh[mid], 1 / RADIUS_M, rtol=0.03)
    v = 40.0
    kin = ln["ks"][mid] * v * v / G
    tot = kin + ln["gy0"][mid]
    assert np.all(np.abs(tot) < np.abs(kin))
    assert np.all(ln["gz0"][mid] <= 0.0)
    assert np.all(ln["kv"][mid] * v * v / G + ln["gz0"][mid] > 0.0)       # normal load up: f_n / g - 1 > 0
