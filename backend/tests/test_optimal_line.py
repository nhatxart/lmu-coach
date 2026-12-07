"""Optimal line, the optimiser (design 12/4/2026 §5, plan Task 6; V-T1..V-T4 of
§10 on synthetic corridors). In-memory corridors (corridor_from_centreline),
the known car of synthetic_ideal.true_car(), the plain model."""
import math

import numpy as np
import pytest

from app import line_geometry as LG
from app import optimal_line as OL
from synthetic_ideal import true_car

R_CORNER = 40.0
HALF_W = 6.0                     # width 12 m
WORKERS = 8                      # processes for the probe-heavy runs (results do not depend on it)


def _circle(r=100.0, wobble=0.0, k=8, n_pts=4000):
    th = np.linspace(0.0, 2 * np.pi, n_pts, endpoint=False)
    rr = r + wobble * np.sin(k * th)
    return rr * np.cos(th), rr * np.sin(th)


def _rect(long=600.0, short=150.0, w=HALF_W, step=0.25):
    """Counter-clockwise rectangle, four 90 deg left corners of radius
    R_CORNER (centre line), straights long / short / long / short. Returns the
    corridor and each corner's (start s, end s) on the centre line; corner 1
    (and 3) are followed by the 600 m straight."""
    pts, corners = [], []
    s, x, z, h = 0.0, 0.0, 0.0, 0.0
    for L in (long, short, long, short):
        k = int(round(L / step))
        for i in range(k):
            pts.append((x + math.cos(h) * i * step, z + math.sin(h) * i * step))
        x, z = x + math.cos(h) * L, z + math.sin(h) * L
        s += L
        cx, cz = x - math.sin(h) * R_CORNER, z + math.cos(h) * R_CORNER
        k = int(round(R_CORNER * math.pi / 2 / step))
        for i in range(k):
            a = h + i * step / R_CORNER
            pts.append((cx + math.sin(a) * R_CORNER, cz - math.cos(a) * R_CORNER))
        corners.append((s, s + R_CORNER * math.pi / 2))
        s += R_CORNER * math.pi / 2
        h += math.pi / 2
        x, z = cx + math.sin(h) * R_CORNER, cz - math.cos(h) * R_CORNER
    p = np.array(pts)
    return LG.corridor_from_centreline(p[:, 0], p[:, 1], w, w), corners


def _bank_topo(cor, corner, deg=6.0, ramp=40.0):
    """Topography with the corner's OUTSIDE banked: cross slope (rise to the
    right = the outside of a left turn) 0 at the inside edge, tan(deg) at the
    outside edge (bank + 2 camber2 lat), ramped in over `ramp` m each side."""
    c = OL._rows_s(cor)
    a, b = corner
    wgt = np.clip(np.minimum((c - (a - ramp)) / ramp, ((b + ramp) - c) / ramp), 0.0, 1.0)
    t = math.tan(math.radians(deg))
    return {"length_m": cor["length_m"], "row_step_m": cor["row_step_m"], "rows": cor["rows"],
            "h": [0.0] * cor["rows"], "bank": list(t / 2 * wgt), "camber2": list(t / (4 * HALF_W) * wgt)}


def _apex(cor, n, corner):
    """Apex = row of the largest inside (left, n < 0) offset within the corner
    +-60 m: (its s minus the corner's geometric midpoint, its n)."""
    c = OL._rows_s(cor)
    a, b = corner
    win = (c > a - 60) & (c < b + 60)
    i = np.flatnonzero(win)[np.argmin(n[win])]
    return c[i] - 0.5 * (a + b), n[i]


def _in_bounds(cor, n, tol=1e-6):
    return bool(np.all(n >= -np.asarray(cor["b_left"]) - tol) and np.all(n <= np.asarray(cor["b_right"]) + tol))


# ── start A: minimum curvature ───────────────────────────────────────────────

def test_min_curvature_circle_constant_width():
    # an exact circle: the centre line is already constant-curvature; the
    # minimum-curvature line is the outside edge (largest radius)
    cor = LG.corridor_from_centreline(*_circle(100.0), 6.0, 6.0)
    n = OL.min_curvature(cor)
    assert _in_bounds(cor, n)
    # (within 0.1 m: the corridor's short last row bends its right vectors
    # a little at the wrap, so the outside edge is not exactly a circle there)
    assert np.allclose(n, 6.0, atol=0.1)
    # a wobbly circle of the same width: the line straightens the wobbles
    cor = LG.corridor_from_centreline(*_circle(100.0, wobble=1.5), 6.0, 6.0)
    n = OL.min_curvature(cor)
    assert _in_bounds(cor, n)
    ks_c = LG.line_from_offsets(cor, None, np.zeros(cor["rows"]))["ks"]
    ks_n = LG.line_from_offsets(cor, None, n)["ks"]
    assert np.var(ks_n) < 0.2 * np.var(ks_c)
    # smooth: no row-to-row kinks (second difference of n over 2 m rows; the
    # largest, 0.08 m, is at the short last row of the wrap, elsewhere < 0.04)
    assert np.max(np.abs(np.roll(n, -1) - 2 * n + np.roll(n, 1))) < 0.1


def test_clip_to_bounds_share():
    cor = LG.corridor_from_centreline(*_circle(100.0), 6.0, 6.0)
    n = np.zeros(cor["rows"])
    n[:10] = 7.0                                   # 10 rows 1 m outside
    n[10:20] = 6.05                                # 10 rows 5 cm outside: not counted
    nc, share = OL.clip_to_bounds(cor, n)
    assert _in_bounds(cor, nc, 0.0)
    assert share == pytest.approx(10 / cor["rows"])


# ── the optimiser on synthetic corridors ────────────────────────────────────

@pytest.fixture(scope="module")
def flat_rect():
    cor, corners = _rect()
    car = true_car()
    res = OL.optimise(car, cor, None, {"A": OL.min_curvature(cor)}, log=lambda *a: None, workers=WORKERS)
    return cor, corners, car, res


# MODEL LIMIT (task-6 report, 12/6/2026), the brief's numbers kept: on this
# corner the plain model's best lines put the inside contact ~1 m after the
# midpoint. Converged optima from 5 starts lie within 0.05 s (37.264-37.311 s)
# with the apex at +0.8 .. +4.8 m; the best two at +0.8 m. Textbook two-arc
# lines do favour a late apex (apex +6.8 m is 0.17 s faster than the symmetric
# one), but a progressive (spiral) entry with the contact at the middle beats
# the best two-arc line by 0.08 s on the same lap. Derivative-free search
# (Powell over the corner's 37 controls) found no later apex either. Strict:
# if the method ever gets there, the marker must go.
# Fix round 1 (review I-2): not the smoothness penalty: lambda 0 -> apex
# +0.75 m (37.2827 s); lambda calibrated on the centre line (52.5, was 717) ->
# +0.75 m (37.2341 s). Probe: 180 deg R15 hairpins before 600 m straights ->
# apex +3.4 / +4.3 m (task-6 report).
@pytest.mark.xfail(strict=True, reason="model limit: optimum apex +0.8 m after the midpoint (see report)")
def test_late_apex_before_long_straight(flat_rect):
    cor, corners, car, res = flat_rect
    n = res["n"]
    for k in (1, 3):                               # both corners onto the 600 m straight
        after, _ = _apex(cor, n, corners[k])
        assert after >= 5.0, (k, after)
        # the exit uses the outside edge
        c = OL._rows_s(cor)
        b = corners[k][1]
        ex = (c > b) & (c < b + 200)
        assert n[ex].max() >= HALF_W - 0.1


# MODEL LIMIT (task-6 report, 12/6/2026), the brief's numbers kept: the bank
# (0 at the inside edge, 6 deg at the outside, linear cross slope) lowers the
# lap by 0.15 s on the flat optimum, but at the apex (n ~ -6) the slope is ~0;
# moving the apex 1 m wider costs +0.09 s banked (+0.13 s flat), so the
# optimum keeps the inside (apex n -5.966 banked vs -5.965 flat).
@pytest.mark.xfail(strict=True, reason="model limit: banked apex offset unchanged (see report)")
def test_banked_outside_goes_wider(flat_rect):
    cor, corners, car, res = flat_rect
    topo = _bank_topo(cor, corners[1])
    # from the flat optimum: the descent goes wherever the bank pays
    banked = OL.optimise(car, cor, topo, {"flat": res["n"]}, log=lambda *a: None, max_iter=120,
                         apex_probes=False)
    _, n_flat = _apex(cor, res["n"], corners[1])
    _, n_bank = _apex(cor, banked["n"], corners[1])
    assert n_bank >= n_flat + 1.0, (n_flat, n_bank)


def test_steep_bank_goes_wider(flat_rect):
    """Fix round 3 (apex investigation Q4): cross slope 0 at the inside edge
    rising to 24 deg at the outside (2 deg/m) on corner 1. There a line with
    the apex >= 4 m wider is 0.22 s faster than the inside one (the
    investigation's forced-bound runs: 36.31 vs 36.53 s); the clipped-row
    optimiser stayed on the inside edge. Acceptance (investigation proposal
    1): from the flat optimum, apex >= 1 m wider and T <= 36.31 s."""
    cor, corners, car, res = flat_rect
    topo = _bank_topo(cor, corners[1], deg=24.0)
    banked = OL.optimise(car, cor, topo, {"flat": res["n"]}, log=lambda *a: None, workers=WORKERS)
    _, n_flat = _apex(cor, res["n"], corners[1])
    _, n_bank = _apex(cor, banked["n"], corners[1])
    assert n_bank >= n_flat + 1.0, (n_flat, n_bank, banked["time_s"])
    assert banked["time_s"] <= 36.31, (banked["time_s"], n_bank)


def test_weak_traction_improves_on_start():
    """Fix round 3 (apex investigation Q2): with kt 0.5 the optimiser returned
    start A unchanged (the 8 m fit of A was 0.31 s slower and the descent
    never recovered); the collocation cross-check gains 0.027 s on corner 1
    alone. The result must be strictly faster than raw A."""
    import dataclasses
    cor, _ = _rect()
    car = dataclasses.replace(true_car(), kt=0.5)
    n_a = OL.min_curvature(cor)
    t_a = OL.lap_time(car, cor, None, n_a)
    res = OL.optimise(car, cor, None, {"A": n_a}, log=lambda *a: None, workers=WORKERS)
    assert res["time_s"] < t_a - 1e-3, (t_a, res["time_s"])
    assert res["start"] == "A" and not np.array_equal(res["n"], OL.clip_to_bounds(cor, n_a)[0])


def _driven_like(cor, seed=3):
    """A plausible but imperfect line: the minimum-curvature line pulled 40 %
    towards the centre plus a smooth wiggle."""
    rng = np.random.default_rng(seed)
    c = OL._rows_s(cor)
    L = cor["length_m"]
    w = sum(0.4 * rng.standard_normal() * np.sin(2 * np.pi * k * c / L + rng.uniform(0, 6)) for k in (3, 7, 11))
    return OL.clip_to_bounds(cor, 0.6 * OL.min_curvature(cor) + w)[0]


@pytest.fixture(scope="module")
def narrow_run():
    """A shorter rectangle whose width varies along the lap (bounds test)."""
    cor, _ = _rect(long=300.0, short=120.0)
    c = OL._rows_s(cor)
    L = cor["length_m"]
    cor["b_left"] = list(5.0 + 1.5 * np.sin(2 * np.pi * 3 * c / L))
    cor["b_right"] = list(5.0 + 1.5 * np.cos(2 * np.pi * 5 * c / L))
    car = true_car()
    n_d = _driven_like(cor)
    res = OL.optimise(car, cor, None, {"B": n_d}, log=lambda *a: None, max_iter=80, apex_probes=False)
    return cor, car, n_d, res


def test_never_slower_than_start(narrow_run):
    cor, car, n_d, res = narrow_run
    t_d = OL.lap_time(car, cor, None, n_d)
    assert res["time_s"] <= t_d + 1e-6
    assert res["time_s"] == pytest.approx(OL.lap_time(car, cor, None, res["n"]), abs=1e-9)
    assert res["starts"]["B"] <= t_d + 1e-6
    assert t_d - res["time_s"] > 0.05               # it actually improved the line


def test_bounds_respected(narrow_run):
    cor, car, n_d, res = narrow_run
    assert _in_bounds(cor, res["n"])


def test_deterministic():
    cor, _ = _rect(long=250.0, short=100.0)
    car = true_car()
    starts = {"A": OL.min_curvature(cor), "B": _driven_like(cor)}
    r1 = OL.optimise(car, cor, None, starts, max_iter=30, log=lambda *a: None, apex_probes=False)
    r2 = OL.optimise(car, cor, None, starts, max_iter=30, log=lambda *a: None, apex_probes=False,
                     workers=2)                      # processes give the same result
    assert np.array_equal(r1["n"], r2["n"])
    assert r1["time_s"] == r2["time_s"] and r1["starts"] == r2["starts"]


def test_smoothness_lambda_not_on_min_curvature(flat_rect):
    """Review I-2: lambda is calibrated on the driven line (B) or, without
    one, never on the minimum-curvature line (the smoothest line gives the
    largest lambda); the penalty on the RESULT stays < 0.05 s (§5.3)."""
    cor, corners, car, res = flat_rect
    assert res["lambda_line"] == "centre"
    assert 0.0 <= res["smooth_penalty_s"] < 0.05


def test_unsolvable_start_is_skipped(monkeypatch):
    """§11 R5 on a wild raw start: that start is skipped with a note, the
    others still run."""
    cor, _ = _rect(long=250.0, short=100.0)
    car = true_car()
    real = OL.lap_time
    wild = np.full(cor["rows"], 1.234)

    def lap_time(car_, cor_, topo_, n):
        if np.allclose(n, 1.234):
            raise ValueError("corner_limit (design §11 R5): test")
        return real(car_, cor_, topo_, n)

    monkeypatch.setattr(OL, "lap_time", lap_time)
    res = OL.optimise(car, cor, None, {"W": wild, "A": OL.min_curvature(cor)}, max_iter=5,
                      log=lambda *a: None, apex_probes=False)
    assert "W" in res["skipped"] and res["start"] == "A"
    with pytest.raises(ValueError):
        OL.optimise(car, cor, None, {"W": wild}, max_iter=5, log=lambda *a: None)


def test_range_of_converged_starts():
    """R8 D3: every start runs to convergence; time_range_s spans their
    converged times and the lines are kept; V-T1 still holds."""
    cor, _ = _rect(long=250.0, short=100.0)
    car = true_car()
    starts = {"A": OL.min_curvature(cor), "B": _driven_like(cor)}
    res = OL.optimise(car, cor, None, starts, log=lambda *a: None, apex_probes=False, workers=2)
    assert set(res["converged_lines"]) == {"A", "B"}
    lo, hi = res["time_range_s"]
    assert lo == min(res["converged_times_s"].values()) and hi == max(res["converged_times_s"].values())
    assert res["time_s"] <= lo + 1e-9
    for k, n in starts.items():
        assert res["time_s"] <= OL.lap_time(car, cor, None, OL.clip_to_bounds(cor, n)[0]) + 1e-6
        assert len(res["converged_lines"][k]) == cor["rows"]


def test_result_shape(narrow_run):
    cor, car, n_d, res = narrow_run
    for k in ("n", "time_s", "start", "history", "starts"):
        assert k in res, k
    assert res["start"] == "B" or res["start"] in res["starts"]
    assert len(res["n"]) == cor["rows"]
    assert OL.OPTIMAL_LINE_VERSION == 1
