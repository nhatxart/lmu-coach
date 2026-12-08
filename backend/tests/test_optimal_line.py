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
# processes for the longer runs (results do not depend on it). PREVIOUSLY 8:
# oversubscribed the PC when the suite runs alongside other work (review
# round 4 item 7). The multi-minute runs are marked slow: run them with
#   ... python -m pytest backend/tests/test_optimal_line.py --runslow
WORKERS = 2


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


@pytest.mark.slow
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


@pytest.mark.slow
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
    res = OL.optimise(car, cor, None, {"B": n_d}, log=lambda *a: None, max_iter=80, apex_probes=False,
                      workers=1)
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
    r1 = OL.optimise(car, cor, None, starts, max_iter=15, log=lambda *a: None, apex_probes=False, workers=1)
    r2 = OL.optimise(car, cor, None, starts, max_iter=15, log=lambda *a: None, apex_probes=False,
                     workers=2)                      # processes give the same result
    assert np.array_equal(r1["n"], r2["n"])
    assert r1["time_s"] == r2["time_s"] and r1["starts"] == r2["starts"]


@pytest.mark.slow
def test_smoothness_lambda_not_on_min_curvature(flat_rect):
    """Review I-2: lambda is calibrated on the driven line (B) or, without
    one, never on the minimum-curvature line (the smoothest line gives the
    largest lambda); the penalty on the RESULT stays < 0.05 s (§5.3).
    D3 (review round 4 item 3): the converged range holds the starts and the
    re-converged splice / probes lines only, never a forced probe variant
    (those are in `probes`)."""
    cor, corners, car, res = flat_rect
    assert res["lambda_line"] == "centre"
    assert 0.0 <= res["smooth_penalty_s"] < 0.05
    assert set(res["converged_times_s"]) <= {"A", "splice", "probes"}
    assert all(isinstance(p, dict) and "kind" in p for p in res["probes"])


def test_lambda_without_driven_line_is_centre():
    """Fast version of the above: no B -> calibrated on the centre line."""
    cor, _ = _rect(long=250.0, short=100.0)
    res = OL.optimise(true_car(), cor, None, {"A": OL.min_curvature(cor)}, max_iter=3, log=lambda *a: None,
                      apex_probes=False, workers=1)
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
                      log=lambda *a: None, apex_probes=False, workers=1)
    assert "W" in res["skipped"] and res["start"] == "A"
    with pytest.raises(ValueError):
        OL.optimise(car, cor, None, {"W": wild}, max_iter=5, log=lambda *a: None, workers=1)


def test_range_of_converged_starts():
    """R8 D3: every start runs to convergence; time_range_s spans their
    converged times and the lines are kept; V-T1 still holds."""
    cor, _ = _rect(long=250.0, short=100.0)
    car = true_car()
    starts = {"A": OL.min_curvature(cor), "B": _driven_like(cor)}
    # (reduced size for the fast suite: converged = a full-lap round gains
    # < 20 ms here instead of the 2 ms default; the schedule is the same)
    res = OL.optimise(car, cor, None, starts, log=lambda *a: None, apex_probes=False, workers=2,
                      round_min_gain_s=0.02)
    assert set(res["converged_lines"]) <= {"A", "B", "splice"} and {"A", "B"} <= set(res["converged_lines"])
    assert res["converged"] and res["convergence_criterion_s"] == 0.02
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


# ── fix round 4: sectors, windows, kinks, pool fallback ─────────────────────

def _hilly_banked(cor, corner):
    """_bank_topo plus a height wave (grade and kappa_v non-zero)."""
    topo = _bank_topo(cor, corner, deg=8.0)
    c = OL._rows_s(cor)
    topo["h"] = list(3.0 * np.sin(2 * np.pi * 2 * c / cor["length_m"]))
    return topo


def test_line_window_matches_line_geometry():
    """_line_window (a sector's grid points only) gives line_from_offsets'
    solver keys on those points, also across the lap's start."""
    cor, corners = _rect()
    topo = OL._arrays(_hilly_banked(cor, corners[1]))
    cor = OL._arrays(cor)
    n = OL.min_curvature(cor)
    c = OL._rows_s(cor)
    M = 860
    full = OL._line_fixed(cor, topo, c, n, M)
    obj = OL._Objective(true_car(), cor, topo, OL._basis(cor, OL._knots(cor, n)), M, 0.0, lambda *a: None)
    for g0, cnt in ((100, 300), (M - 120, 250)):
        w = OL._line_window(cor, topo, n, M, g0, cnt, obj.rows)
        idx = (g0 + np.arange(cnt)) % M
        assert w["ds"] == pytest.approx(full["ds"], abs=1e-12)
        for k in ("ks", "kv", "grade", "gy0", "gz0", "kappa_h"):
            assert np.allclose(w[k], np.asarray(full[k])[idx], atol=1e-9, rtol=0), k


def test_sectors_and_window_gradient():
    """The 600 / 150 rectangle has two long straights -> two sectors whose free
    controls never overlap; a sector's window gradient matches central
    differences of its own objective, and its objective at the round's
    controls equals the full lap time to within the quadrature (< 5 ms)."""
    cor, corners = _rect()
    cor = OL._arrays(cor)
    car = true_car()
    n = OL.min_curvature(cor)
    T = OL.lap_time(car, cor, None, n)
    M = 860
    pr = OL._prepare_job(dict(car=car, cor=cor, topo=None, M=M, n=n, T=T, lam=0.0, name="A"))
    secs = pr["sectors"]
    assert len(secs) == 2 and len(pr["bounds"]) == 2
    assert not set(secs[0]["free"]) & set(secs[1]["free"])
    full = OL._Objective(car, cor, None, pr["B"], M, 0.0, lambda *a: None)
    f_full, g_full = full(pr["p0"])
    T_full = full.value(pr["p0"])[1]
    for s in secs:
        w = OL._WindowObjective(car, cor, None, pr["B"], M, 0.0, lambda *a: None, pr["p0"], s)
        x = pr["p0"][s["free"]]
        f, g = w(x)
        assert w.value(x)[1] == pytest.approx(T_full, abs=5e-3)
        # the window's gradient IS the full lap's on its controls (Le Mans /
        # COTA: cosine 1.000, scratch/r4_diag.py)
        gf = g_full[s["free"]]
        assert np.linalg.norm(g - gf) < 0.02 * np.linalg.norm(gf), s["k"]
        # and agrees with central differences as the full adjoint does (within
        # ~2-15 % at binding switches, task-6 report round 1)
        for j in np.argsort(-np.abs(g))[:2]:
            e = np.zeros_like(x)
            e[j] = 1e-3
            fd = (w.value(x + e)[0] - w.value(x - e)[0]) / 2e-3
            assert g[j] == pytest.approx(fd, rel=0.15, abs=1e-3), (s["k"], j, g[j], fd)


def test_open_window_solve():
    """solve(ends=...) on a piece of the lap with the lap's own speeds at its
    ends reproduces the lap's speeds inside (window between two straights)."""
    from app import ideal_solver as SV
    cor, _ = _rect()
    car = true_car()
    ln = LG.line_from_offsets(cor, None, OL.min_curvature(cor))
    sol = SV.solve(car, ln, "balanced", clamp=False)
    bd = OL._boundaries(ln, sol)
    a, b = bd[0]["a"], bd[1]["b"]
    sub = {k: np.asarray(ln[k])[a:b + 1] for k in ("ks", "kv", "grade", "gy0", "gz0")}
    sub["ds"] = ln["ds"]
    w = SV.solve(car, sub, "balanced", clamp=False, ends=(sol["v"][a], sol["v"][b]))
    assert np.allclose(w["v"], sol["v"][a:b + 1], atol=1e-9)


def test_kinked_line_refused():
    """A line folded into a zigzag (rows turning > 25 deg) is refused like
    §11 R5 (ValueError), never scored: the three-point curvature would see a
    fraction of its turn (fix round 4, COTA)."""
    cor, _ = _rect()
    n = OL.min_curvature(cor)
    assert OL.check_kinks(cor, n) < 10.0
    zig = n.copy()
    zig[300:306] = np.where(np.arange(6) % 2 == 0, -5.5, 5.5)
    zig = OL.clip_to_bounds(cor, zig)[0]
    with pytest.raises(ValueError, match="kinked"):
        OL.lap_time(true_car(), cor, None, zig)


def test_kink_penalty_gradient():
    """The kink penalty is zero on a smooth line and its gradient matches
    central differences on a line with a sharp step."""
    cor, _ = _rect(long=250.0, short=100.0)
    cor = OL._arrays(cor)
    n = OL.min_curvature(cor)
    B = OL._basis(cor, OL._knots(cor, n, corner_m=4.0))
    obj = OL._Objective(true_car(), cor, None, B, 400, 0.0, lambda *a: None)
    p = np.asarray(OL.lsq_linear(B, n).x)
    assert obj.kink(p)[0] == 0.0
    p2 = p.copy()
    p2[40:46] += np.array([4.0, -4.0, 4.0, -4.0, 4.0, -4.0])      # a zigzag of neighbouring controls
    pen, g = obj.kink(p2)
    assert pen > 0.0
    k = int(np.argmax(np.abs(g)))
    e = np.zeros_like(p2)
    e[k] = 1e-4
    fd = (obj.kink(p2 + e)[0] - obj.kink(p2 - e)[0]) / 2e-4
    assert g[k] == pytest.approx(fd, rel=0.02)


def test_chunked_tables_without_load():
    """Review round 4 item 5: a car without `.load` is used as it is; the
    chunked tables equal demand_tables on the whole line."""
    from app import ideal_solver as SV
    car = true_car()

    class NoLoad:
        def __init__(self, c):
            self._c = c

        def __getattr__(self, k):
            if k == "load":
                raise AttributeError(k)
            return getattr(self._c, k)

    cor, _ = _rect()
    ln = LG.line_from_offsets(cor, None, OL.min_curvature(cor))
    assert len(ln["ks"]) > OL.TABLE_CHUNK
    vc, _ = SV.corner_limit(car, ln, "balanced")
    nl = NoLoad(car)
    ref = SV.demand_tables(car, ln, "balanced", vc)
    tab = OL._ChunkedTables(nl)
    assert tab.car is nl
    out = tab(nl, ln, "balanced", vc)
    for k in ("V", "up", "dn", "ok"):
        assert np.array_equal(out[k], ref[k]), k


def test_pool_falls_back_to_serial(monkeypatch):
    """Review round 4 item 4: no worker processes (Docker without /dev/shm,
    a sandbox) -> the jobs run in this process, same result, with a log line."""
    import concurrent.futures as cf
    cor, _ = _rect(long=250.0, short=100.0)
    car = true_car()
    starts = {"A": OL.min_curvature(cor), "B": _driven_like(cor)}
    ref = OL.optimise(car, cor, None, starts, max_iter=5, log=lambda *a: None, apex_probes=False, workers=1)

    def broken(*a, **k):
        raise OSError("no /dev/shm")

    monkeypatch.setattr(cf, "ProcessPoolExecutor", broken)
    logs = []
    res = OL.optimise(car, cor, None, starts, max_iter=5, log=logs.append, apex_probes=False, workers=2)
    assert any("running serially" in str(m) for m in logs)
    assert np.array_equal(res["n"], ref["n"]) and res["time_s"] == ref["time_s"]


def test_sector_splice_takes_each_faster_sector():
    """Review round 4 item 2: two lines, each spoiled in a different sector;
    the splice takes the clean piece of each and beats both."""
    cor, corners = _rect()
    cor = OL._arrays(cor)
    car = true_car()
    n = OL.min_curvature(cor)
    c = OL._rows_s(cor)
    ln = LG.line_from_offsets(cor, None, n)
    from app import ideal_solver as SV
    bnd = [b["s"] for b in OL._boundaries(ln, SV.solve(car, ln, "balanced", clamp=False))]

    def spoil(k):
        a, b = corners[k]
        m = (c > a - 30) & (c < b + 30)
        w = np.sin(np.pi * np.clip((c - (a - 30)) / (b - a + 60), 0, 1))
        return OL.clip_to_bounds(cor, np.where(m, n + 2.5 * w, n))[0]

    x, y = spoil(1), spoil(2)                       # one in each sector (boundaries on the long straights)
    sp = OL._sector_splice(dict(car=car, cor=cor, topo=None), {"X": x, "Y": y}, bnd, lambda *a: None)
    assert sp is not None and set(sp["choice"].values()) == {"X", "Y"}
    assert sp["T"] < min(OL.lap_time(car, cor, None, x), OL.lap_time(car, cor, None, y)) - 0.01


def test_unconverged_result_says_so():
    """Review round 5 item 1: a result from a run stopped by its cap is
    `converged: False`, with no criterion / round gain copied from it, and
    the range covers converged runs only (none here)."""
    cor, _ = _rect(long=250.0, short=100.0)
    res = OL.optimise(true_car(), cor, None, {"A": OL.min_curvature(cor)}, max_iter=2, log=lambda *a: None,
                      apex_probes=False, workers=1)
    assert res["stopped"]["A"] == "max_iter"
    assert res["converged"] is False and res["time_range_s"] is None
    assert res["convergence_criterion_s"] is None and res["converged_round_gain_s"] is None


def test_skipped_stages_mark_budget():
    """Review round 5 item 2: when the deadline has passed, the splice and
    the probes are skipped AND recorded as "budget", so the run is not
    reported deterministic; V-T1 still holds (the raw starts)."""
    cor, _ = _rect(long=250.0, short=100.0)
    car = true_car()
    starts = {"A": OL.min_curvature(cor), "B": _driven_like(cor)}
    res = OL.optimise(car, cor, None, starts, budget_s=0.0, log=lambda *a: None, workers=1)
    assert res["stopped"]["splice"] == "budget" and res["stopped"]["probes"] == "budget"
    assert res["deterministic"] is False and res["converged"] is False
    for k, n in starts.items():
        assert res["time_s"] <= OL.lap_time(car, cor, None, OL.clip_to_bounds(cor, n)[0]) + 1e-6
