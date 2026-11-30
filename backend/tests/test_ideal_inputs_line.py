"""Ideal inputs on the line (design 2026-11-24-ideal-inputs-1lite §2.1-§2.4,
§3.1-§3.2 T13 / T14): the fitted maps turn a speed profile on the 2 m line into
pedals and a steering reference; "reproduce your lap" feeds the driven profile
through the ABSOLUTE maps; the ideal of the true car (no capacity noise) from the
fitted maps equals the true maps' pedals.

Maps: fitted on the T12 fixture of test_ideal_inputs_maps (6 noisy perfect laps,
brake sweep in the brake fit, throttle sweep in the throttle fit, perfect laps
only in the steering fit)."""
from functools import lru_cache

import numpy as np
import pytest

from app import ideal_inputs as I
from app import ideal_solver as SV
from app.ideal_state import G
from synthetic_ideal import _telemetry, lap_code, line, perfect_laps, true_car, with_inputs
from test_ideal_inputs_maps import N_PERFECT, SEEDS, synthetic_file, throttle_file

SEED = SEEDS[0]


def rms(x) -> float:
    x = np.asarray(x, float)
    assert len(x) > 0
    return float(np.sqrt(np.mean(x * x)))


def kin_gxt(car, ln, v) -> np.ndarray:
    """Tyre-side demand of profile v on the line (ideal_lap._kinematic_gxt)."""
    return (np.roll(v, -1) ** 2 - v ** 2) / (2 * G * ln["ds"]) + ln["grade"] + car.drag(v)


@lru_cache(maxsize=None)
def fitted_maps(seed: int = SEED):
    car, _, states = synthetic_file(seed)
    _, _, tstates = throttle_file(seed)
    bm, tm, sm = (I.fit_brake_map(states, car), I.fit_throttle_map(tstates, car),
                  I.fit_steer_map(states[:N_PERFECT]))
    for m in (bm, tm, sm):
        assert not isinstance(m, str), m
    return I.InputMaps(brake=bm, throttle=tm, steer=sm, refused={})


@lru_cache(maxsize=None)
def reproduce_case(seed: int = SEED, lap: int = 0):
    """(car, ln, gxt_ref, ref): one noisy perfect lap's own line (T13)."""
    car, raws, _ = synthetic_file(seed)
    raw = raws[lap]
    ln = SV.line_of(raw)
    ln["p_off"] = SV.power_offset(car, ln)
    return car, ln, kin_gxt(car, ln, ln["v"]), I.driven_on_line(ln, raw)


@lru_cache(maxsize=None)
def ideal_case(seed: int = SEED):
    """T14 (controller ruling R4). The true car solved on line() WITHOUT capacity
    noise is the ideal; its TRUE pedals are with_inputs(noise=False) of that
    solve's telemetry. "Your lap" (ref) is a DIFFERENT perfect lap, with
    capacity noise and pedal noise, on the same line: its driven speed and
    pedals go on the line grid (by Lap Dist, exact here), so the delta form
    works on a lap that is not the ideal."""
    car, lt = true_car("B"), line()
    n = len(lt["ks"])
    sol = SV.solve(car, lt, "balanced")
    raw_t = _telemetry(car, lt, sol, np.ones(n), 0)
    raw_t = with_inputs(raw_t, car, None, noise=False, code=lap_code(raw_t, sol, lt["ds"]))
    truth = I.driven_on_line(lt, raw_t)
    rng = np.random.default_rng(seed + 11)
    raws, sols, _ = perfect_laps(car, lt, 2, rng)
    raw_r = with_inputs(raws[1], car, rng, noise=True, code=lap_code(raws[1], sols[1], lt["ds"]))
    on = lambda a: np.interp(lt["s"], raw_r["lapdist"], a)  # noqa: E731
    ln = dict(lt, v=on(raw_r["v"]), thr=on(raw_r["thr"]), brk=on(raw_r["brk"]), tc=on(raw_r["tc"]))
    ln["p_off"] = SV.power_offset(car, ln)
    ref = I.driven_on_line(ln, raw_r)
    return car, ln, sol, truth, ref


@lru_cache(maxsize=None)
def twin_case(seed: int = SEED):
    """T13 (controller ruling R14: T13 measures MAP error, not pedal noise):
    the noise-free twin of a HELD-OUT perfect lap (own rng, not one of the laps
    the maps were fitted on): with_inputs(noise=False, code=its binding)."""
    car, lt = true_car("B"), line()
    rng = np.random.default_rng(seed + 101)
    raws, sols, _ = perfect_laps(car, lt, 1, rng)
    raw = with_inputs(raws[0], car, None, noise=False, code=lap_code(raws[0], sols[0], lt["ds"]))
    ln = SV.line_of(raw)
    ln["p_off"] = SV.power_offset(car, ln)
    return car, ln, kin_gxt(car, ln, ln["v"]), I.driven_on_line(ln, raw)


@pytest.mark.parametrize("seed", SEEDS)
def test_T13_reproduce_throttle_and_steer(seed):
    car, ln, gxt_ref, ref = twin_case(seed)
    r = I.reproduce(car, ln, gxt_ref, fitted_maps(seed), ref, "LMGT3")
    print(f"\nT13 [{seed}]: brake {r['brake_rms']:.3f} % pts, throttle {r['throttle_rms']:.3f} % pts "
          f"(excluded {r['throttle_excluded_share']:.3f}), steer {r['steer_rms_pct_lock']:.3f} % of lock")
    assert r["throttle_rms"] <= 4.0 and r["steer_rms_pct_lock"] <= 3.0
    assert r["throttle_excluded_share"] < 0.5
    assert r["pass"]["throttle"] and r["pass"]["steer"] and r["pass"]["brake"]   # the real §3.1 limits
    assert set(r["pass"]) == {"brake", "throttle", "steer"}


BRAKE_ON = 0.5          # % pts: the reference lap's (0.2 s smoothed) pedal counts as braking


def brake_zone_interior(ln, ref) -> np.ndarray:
    """Points inside the reference lap's brake zones, more than one 0.2 s
    smoothing window (in time at its speed) from a brake on/off edge."""
    on = np.asarray(ref["brk_ref"]) > BRAKE_ON
    edge = on != np.roll(on, 1)                      # first point of a zone / first point after it
    return on & ~_near_tc_independent(ln, edge, 0.2)


@pytest.mark.parametrize("seed", SEEDS)
def test_T13_reproduce_brake(seed):
    """Ruling R18. (a) the MAP error, the spec's T13 limit: RMS inside the brake
    zones, away from the on/off edges, <= 1.5 % pts. (b) whole-lap RMS <= 2.5 %
    pts, a regression guard only: the perfect driver steps the pedal 0 -> 100
    within one sample, and the map evaluated on the 0.2 s smoothed state cannot
    follow that step through the smoothing (it reads 0 until the smoothed gxt
    crosses the brake-mode margin while the smoothed pedal is already 10-20 %),
    so ~98 % of the whole-lap error sits at the edges. Brake-point timing is
    T14's check. Production reproduce keeps the whole-lap 3.5 gate (§3.1)."""
    car, ln, gxt_ref, ref = twin_case(seed)
    maps = fitted_maps(seed)
    r = I.reproduce(car, ln, gxt_ref, maps, ref, "LMGT3")
    got = I.reproduce_inputs(car, ln, gxt_ref, maps, ref)
    inner = brake_zone_interior(ln, ref)
    assert inner.sum() > 100
    e_in = rms((got["brk"] - ref["brk_ref"])[inner])
    print(f"\nT13 brake [{seed}]: in-zone {e_in:.3f} % pts over {inner.sum()} pts, whole lap {r['brake_rms']:.3f}")
    assert e_in <= 1.5
    assert r["brake_rms"] <= 2.5


def test_reproduce_fails_a_wrong_map():
    """The reproduce check can fail: a brake map with a 10 % weaker a, and a
    steering map with c0 off by 15 % of lock, miss their limits."""
    car, ln, gxt_ref, ref = reproduce_case()
    m = fitted_maps()
    bad = I.InputMaps(brake=I.BrakeMap.from_dict(dict(m.brake.to_dict(), a=0.8 * m.brake.a)),
                      throttle=m.throttle,
                      steer=I.SteerMap.from_dict(dict(m.steer.to_dict(), c0=m.steer.c0 + 0.15 * m.steer.lock_p995)),
                      refused={})
    r = I.reproduce(car, ln, gxt_ref, bad, ref, "LMGT3")
    assert r["brake_rms"] > I.LIMITS["brake"] and not r["pass"]["brake"]
    assert r["steer_rms_pct_lock"] > I.LIMITS["steer_other"] and not r["pass"]["steer"]
    assert r["pass"]["throttle"]


def test_reproduce_fails_a_wrong_throttle_map():
    """Review fix: a throttle map whose drive-fraction table is 25 % too strong
    (every bin, so flat out reads part throttle) misses the throttle limit;
    brake and steering still pass."""
    car, ln, gxt_ref, ref = reproduce_case()
    m = fitted_maps()
    tab = np.asarray(m.throttle.table, float)
    bad = I.ThrottleMap.from_dict(dict(m.throttle.to_dict(), table=list(1.25 * tab)))
    r = I.reproduce(car, ln, gxt_ref, I.InputMaps(m.brake, bad, m.steer, {}), ref, "LMGT3")
    assert r["throttle_rms"] > I.LIMITS["throttle"] and not r["pass"]["throttle"]
    assert "throttle" not in r["refused"]                 # a failed check, not a refusal
    assert r["pass"]["brake"] and r["pass"]["steer"]
    ok = I.reproduce(car, ln, gxt_ref, m, ref, "LMGT3")
    assert ok["pass"]["throttle"] and ok["throttle_rms"] < 4.0


def test_throttle_gate_boundaries():
    """Controller values: >= 250 drive points left AND excluded share <= 0.6."""
    assert (I.REPRO_THR_MIN_N, I.REPRO_THR_MAX_EXCL) == (250, 0.6)
    assert I.throttle_gate(250, 0.6) is None
    assert I.throttle_gate(250, 0.0) is None
    assert I.throttle_gate(1000, 0.6) is None
    assert I.throttle_gate(249, 0.6) == ("too little throttle outside TC zones to check the map "
                                         "(excluded 60 %, 249 points left)")
    assert I.throttle_gate(249, 0.0) is not None
    assert I.throttle_gate(250, 0.6 + 1e-9) is not None
    assert I.throttle_gate(1000, 0.75) == ("too little throttle outside TC zones to check the map "
                                           "(excluded 75 %, 1000 points left)")


def test_reproduce_refuses_throttle_when_tc_covers_the_lap():
    """The gate inside reproduce: flag ever more of your drive points as TC; the
    throttle check is refused (reason, rms None, pass False) exactly when the
    gate says so, both outcomes occur, and brake / steering are not affected."""
    car, ln, gxt_ref, ref = reproduce_case()
    maps = fitted_maps()
    drive_idx = np.flatnonzero((ref["thr_ref"] > 2) & (ref["brk_ref"] < 1))
    seen = set()
    for frac in (0.0, 0.3, 0.5, 0.6, 0.7, 0.9, 1.0):
        tc = np.asarray(ln["tc"], float).copy()            # your own TC stays, more is added
        tc[drive_idx[: int(frac * len(drive_idx))]] = 1.0
        r = I.reproduce(car, dict(ln, tc=tc), gxt_ref, maps, ref, "LMGT3")
        gate = I.throttle_gate(r["throttle_points_left"], r["throttle_excluded_share"])
        if gate is None:
            assert isinstance(r["throttle_rms"], float) and r["pass"]["throttle"]
            assert "throttle" not in r["refused"]
        else:
            assert r["throttle_rms"] is None and r["pass"]["throttle"] is False
            assert r["refused"]["throttle"] == gate and gate.startswith("too little throttle outside TC zones")
        assert r["pass"]["brake"] and r["pass"]["steer"]
        seen.add(gate is None)
    assert seen == {True, False}
    heavy = I.reproduce(car, dict(ln, tc=np.ones(len(ln["v"]))), gxt_ref, maps, ref, "LMGT3")
    assert heavy["throttle_points_left"] < I.REPRO_THR_MIN_N and heavy["throttle_excluded_share"] > 0.6
    assert "too little throttle" in heavy["refused"]["throttle"]


def test_reproduce_without_a_map_is_a_reason():
    """A missing map: no number for that input, a reason string, pass False."""
    car, ln, gxt_ref, ref = reproduce_case()
    m = fitted_maps()
    r = I.reproduce(car, ln, gxt_ref, I.InputMaps(brake=m.brake, throttle=m.throttle, steer=None,
                                                  refused={"steer": "steering map R2 0.900 < 0.95"}), ref, "Hypercar")
    assert r["steer_rms_pct_lock"] is None and r["pass"]["steer"] is False
    assert isinstance(r["refused"]["steer"], str) and "R2" in r["refused"]["steer"]
    assert isinstance(r["brake_rms"], float) and np.isfinite(r["brake_rms"])


def test_reproduce_is_flat_where_your_tc_worked():
    """§2.2 traction rule on the driven profile: where your recorded TC was
    active in drive mode the reproduced pedal is 100 % (the absolute map cannot
    give it: A1's p_off leaves TC samples out). Away from TC it is the plain
    absolute map."""
    car, ln, gxt_ref, ref = reproduce_case()
    maps = fitted_maps()
    got = I.reproduce_inputs(car, ln, gxt_ref, maps, ref)
    plain = I.inputs_on_line(car, ln, ln["v"], gxt_ref, None, maps, ref, absolute=True, smooth_pedals=False)
    tc = (np.asarray(ln["tc"]) >= 0.5) & (got["mode"] == 1)
    inner = _interior(tc, 8)
    assert inner.sum() > 20
    assert np.allclose(got["thr"][inner], 100.0, atol=1e-6)
    assert np.median(plain["thr"][inner]) < 90            # the map alone is not flat there
    far = _interior(np.asarray(ln["tc"]) <= 0, 8)           # 16 m and more from any TC
    assert far.sum() > 500 and np.allclose(got["thr"][far], plain["thr"][far], atol=1e-9)
    assert np.array_equal(got["tc"], tc)


def _runs(m: np.ndarray):
    """(start, stop) of the True runs of m (not wrapping)."""
    d = np.diff(np.r_[0, m.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def test_tc_flag_makes_a_cut_stretch_flat():
    """Ruling R15 (Q2 "flat, let TC work"): a drive stretch whose gxa is cut
    well below the engine curve (part throttle by the map) reproduces as 100 %
    once YOUR TC flag is set there, and as the map's part throttle without it."""
    car, ln, gxt_ref, ref = reproduce_case()
    maps = fitted_maps()
    plain = I.reproduce_inputs(car, ln, gxt_ref, maps, ref)
    v = ln["v"]
    gy = ln["ks"] * v * v / G
    # a flat-out stretch of your lap without TC; there, cut gxa to halfway between
    # coast and the engine curve (what TC does to the drive), so the map reads part throttle
    flat = (plain["mode"] == 1) & (np.asarray(ln["tc"]) <= 0) & (plain["thr"] >= 98)
    a, b = max(_runs(flat), key=lambda r: r[1] - r[0])
    assert b - a >= 30, (a, b)
    a, b = a + 5, b - 5
    eng = car.power(v, gy) + ln["p_off"]
    coast = maps.throttle.coast_g(v, gy)
    gxt = gxt_ref.copy()
    gxt[a:b] = (0.5 * (coast + eng) + car.drag(v))[a:b]
    assert np.all((gxt - car.drag(v))[a:b] < eng[a:b] - 0.05)       # cut below the engine curve
    no_flag = I.reproduce_inputs(car, ln, gxt, maps, ref)
    stretch = np.zeros(len(v), bool)
    stretch[a:b] = True
    flag = np.where(stretch, 1.0, np.asarray(ln["tc"], float))     # your other TC points unchanged
    got = I.reproduce_inputs(car, dict(ln, tc=flag), gxt, maps, ref)
    inner = _interior(stretch, 8)
    assert inner.sum() >= 4
    assert np.allclose(got["thr"][inner], 100.0, atol=1e-9) and np.all(got["tc"][a:b])
    assert np.all(no_flag["thr"][inner] < 90) and not np.any(no_flag["tc"][a:b])
    out = _interior(~stretch, 8)
    assert np.allclose(got["thr"][out], no_flag["thr"][out], atol=1e-9)


def _near_tc_independent(ln, tc_mask, win_s):
    """Points within win_s seconds (time at the profile speed, closed lap) of a TC point."""
    t = np.concatenate([[0.0], np.cumsum(ln["ds"] / np.maximum(ln["v"], 1.0))])
    T, t = t[-1], t[:-1]
    tt = t[tc_mask]
    d = np.abs(t[:, None] - tt[None, :])
    return np.minimum(d, T - d).min(axis=1) <= win_s + 1e-12


def test_throttle_rms_excludes_the_tc_zone():
    """Ruling R17: the throttle RMS leaves out drive points within 0.2 s of a
    TC-active point of your lap (set by the TC rule, not the map) and says
    which share it left out."""
    car, ln, gxt_ref, ref = reproduce_case()
    maps = fitted_maps()
    r = I.reproduce(car, ln, gxt_ref, maps, ref, "LMGT3")
    got = I.reproduce_inputs(car, ln, gxt_ref, maps, ref)
    drive = (ref["thr_ref"] > 2) & (ref["brk_ref"] < 1)
    near = _near_tc_independent(ln, np.asarray(ln["tc"]) >= 0.5, 0.2)
    keep = drive & ~near
    want = rms((got["thr"] - ref["thr_ref"])[keep])
    assert r["throttle_rms"] == pytest.approx(want, rel=1e-12)
    assert r["throttle_excluded_share"] == pytest.approx((drive & near).sum() / drive.sum(), rel=1e-12)
    assert 0.05 < r["throttle_excluded_share"] < 0.6
    assert r["throttle_rms"] < rms((got["thr"] - ref["thr_ref"])[drive]) - 1.0    # the zone mattered
    r0 = I.reproduce(car, dict(ln, tc=np.zeros(len(ln["v"]))), gxt_ref, maps, ref, "LMGT3")
    assert r0["throttle_excluded_share"] == 0.0


def _rising(x: np.ndarray, thr: float) -> np.ndarray:
    """Indices where x crosses up through thr (closed lap)."""
    return np.flatnonzero((x >= thr) & (np.roll(x, 1) < thr))


def test_T14_ideal_equals_truth():
    car, ln, sol, truth, ref = ideal_case()
    v, ds = sol["v"], ln["ds"]
    got = I.inputs_on_line(car, ln, v, sol["gxt"], sol["binding"], fitted_maps(), ref)
    brk_fit, thr_fit = got["brk"], got["thr"]
    brk_true, thr_true = truth["brk_ref"], truth["thr_ref"]
    drive = (thr_true > 2) & (brk_true < 1)
    e_b, e_t = rms(brk_fit - brk_true), rms((thr_fit - thr_true)[drive])
    # brake points: first >= 10 % of each braking zone (truth onsets, matched to
    # the nearest fitted onset); same count, or a zone was lost or invented
    ob, of = _rising(brk_true, 10.0), _rising(brk_fit, 10.0)
    assert len(ob) >= 5 and len(ob) == len(of), (ob, of)
    L = len(v) * ds
    db = [((ds * (of[np.argmin(np.abs(of - i))] - i) + L / 2) % L) - L / 2 for i in ob]
    # throttle pick-up: first thr >= 20 % after the minimum speed between two brake points
    t = np.concatenate([[0.0], np.cumsum(ds / v)])[:-1]
    dt = []
    for a, b in zip(ob, np.r_[ob[1:], ob[0] + len(v)]):
        w = np.arange(a, b) % len(v)
        k = int(np.argmin(v[w]))
        after = w[k:]
        pt, pf = after[thr_true[after] >= 20], after[thr_fit[after] >= 20]
        assert len(pt) and len(pf), (a, b)
        dt.append(((t[pf[0]] - t[pt[0]]) + t[-1] / 2) % (t[-1] + ds / v[-1]) - t[-1] / 2)
    print(f"\nT14: brake rms {e_b:.3f} % pts, throttle rms (drive) {e_t:.3f} % pts, "
          f"brake points {np.round(db, 2).tolist()} m, pick-ups {np.round(dt, 3).tolist()} s")
    assert e_b <= 3.0 and e_t <= 6.0
    assert all(abs(d) <= 4.0 for d in db)
    assert all(abs(d) <= 0.10 for d in dt)


def test_T14_delta_form_is_exercised():
    """Your lap is not the ideal: its pedals differ from the truth by well over
    T14's limits, so a pass is not 'return the ref'."""
    car, ln, sol, truth, ref = ideal_case()
    drive = (truth["thr_ref"] > 2) & (truth["brk_ref"] < 1)
    assert rms((ref["thr_ref"] - truth["thr_ref"])[drive]) > 6.0
    assert rms(ref["brk_ref"] - truth["brk_ref"]) > 3.0


def _drive_part(car, ln, v, gxt, tm, lo=5.0, hi=80.0):
    """Ideal drive-mode points whose absolute throttle is part throttle."""
    gy = ln["ks"] * v * v / G
    gxa = gxt - car.drag(v)
    pw = car.power(v, gy) + ln.get("p_off", 0.0)
    ped = tm.pedal(tm.fraction(gxa, v, gy, pw))
    return (gxa > tm.coast_g(v, gy) + 0.03) & (ped > lo) & (ped < hi)


def _interior(m: np.ndarray, k: int) -> np.ndarray:
    """m eroded by k points each side (no smoothing edge)."""
    out = m.copy()
    for j in range(1, k + 1):
        out &= np.roll(m, j) & np.roll(m, -j)
    return out


def test_power_and_traction_codes_are_flat():
    car, ln, sol, _, ref = ideal_case()
    maps = fitted_maps()
    v, gxt = sol["v"], sol["gxt"]
    part = _drive_part(car, ln, v, gxt, maps.throttle)
    assert part.sum() > 50
    for name, tc in (("traction", True), ("power", False)):
        code = np.where(part, name, "front").astype(object)
        got = I.inputs_on_line(car, ln, v, gxt, code, maps, ref)
        inner = _interior(part, 8)
        assert inner.sum() > 20
        assert np.all(got["thr"][inner] == 100.0), name
        assert np.all(got["tc"][inner] == tc) and not np.any(got["tc"][~part])
    # the same points without the code rule are part throttle (the rule is what makes them 100)
    plain = I.inputs_on_line(car, ln, v, gxt, np.full(len(v), "front", dtype=object), maps, ref)
    assert np.median(plain["thr"][_interior(part, 8)]) < 90


def test_driven_points_return_your_pedal():
    car, ln, gxt_ref, ref = reproduce_case()
    maps = fitted_maps()
    for name in ("driven", "measured"):
        got = I.inputs_on_line(car, ln, ln["v"], gxt_ref, np.full(len(ln["v"]), name, dtype=object), maps, ref)
        on = got["mode"] == 1
        assert on.sum() > 200
        assert np.allclose(got["thr"][on], ref["thr_ref"][on], rtol=0, atol=1e-9), name
    # the absolute form is not your pedal there (the noise and the map's error)
    ab = I.inputs_on_line(car, ln, ln["v"], gxt_ref, None, maps, ref, absolute=True)
    m = (got["mode"] == 1) & (ref["thr_ref"] > 5) & (ref["thr_ref"] < 95)
    assert m.sum() > 50 and rms((ab["thr"] - ref["thr_ref"])[m]) > 0.3


def test_abs_cap():
    """Review Focus 4: a decel beyond what the pedal map gives at the cap reads
    the cap with abs True; below it, abs False."""
    car, ln, sol, _, ref = ideal_case()
    maps = fitted_maps()
    bm = maps.brake
    v = sol["v"].copy()
    gxt = sol["gxt"].copy()
    zone = np.zeros(len(v), bool)
    zone[300:350] = True                          # 100 m
    need = bm.decel(bm.cap, v[zone]) + 0.4        # 0.4 g more than the pedal at the cap gives
    gxt[zone] = -need
    got = I.inputs_on_line(car, ln, v, gxt, sol["binding"], maps, ref)
    inner = _interior(zone, 8)
    assert np.allclose(got["brk"][inner], bm.cap, atol=1e-9)
    assert np.all(got["abs"][zone]) and np.all(got["mode"][zone] == -1)
    # abs is decided on the map's UNSMOOTHED need (§2.1); the smoothed pedal near
    # an abs point can read below the cap, so select by the need, not by brk.
    # PREVIOUSLY selected by 5 < brk < cap - 5: smoothing ramps of the solve's own
    # at-limit points fell in that band with abs True (a wrong test, not code).
    need_all = bm.pedal(-gxt, v)
    braking = (got["mode"] == -1) & ~zone & (need_all > 5) & (need_all < bm.cap - 5)
    assert braking.sum() > 20 and not np.any(got["abs"][braking])
    over = (got["mode"] == -1) & (need_all > bm.cap)
    assert np.array_equal(got["abs"], over)
    assert np.all(got["brk"] <= bm.cap + 1e-9) and np.all(got["brk"] >= 0)


def test_one_pedal_per_point():
    car, ln, sol, _, ref = ideal_case()
    maps = fitted_maps()
    got = I.inputs_on_line(car, ln, sol["v"], sol["gxt"], sol["binding"], maps, ref)
    assert (got["brk"] > 0).sum() > 100 and (got["thr"] > 0).sum() > 100
    assert not np.any((got["brk"] > 0) & (got["thr"] > 0))
    # an abrupt brake -> drive step with no coast between: the 0.2 s smoothing
    # of each pedal alone would overlap them
    v = np.full(len(sol["v"]), 40.0)
    gxt = np.where(np.arange(len(v)) % 200 < 100, -1.5, 0.5)
    step = I.inputs_on_line(car, ln, v, gxt, np.full(len(v), "front", dtype=object), maps, ref)
    assert (step["brk"] > 0).sum() > 100 and (step["thr"] > 0).sum() > 100
    assert not np.any((step["brk"] > 0) & (step["thr"] > 0))
    car2, ln2, gxt2, ref2 = reproduce_case()
    rep = I.inputs_on_line(car2, ln2, ln2["v"], gxt2, None, maps, ref2, absolute=True)
    assert not np.any((rep["brk"] > 0) & (rep["thr"] > 0))


def test_mode_follows_the_ideal_state():
    """§2.4: brake where -gxt > e1 v + e0 + 0.05, drive where gxa > coast + 0.03, else coast."""
    car, ln, sol, _, ref = ideal_case()
    maps = fitted_maps()
    v, gxt = sol["v"], sol["gxt"]
    got = I.inputs_on_line(car, ln, v, gxt, sol["binding"], maps, ref)
    bm, tm = maps.brake, maps.throttle
    gy = ln["ks"] * v * v / G
    brake = -gxt > bm.e1 * v + bm.e0 + 0.05
    drive = ~brake & (gxt - car.drag(v) > tm.coast_g(v, gy) + 0.03)
    want = np.where(brake, -1, np.where(drive, 1, 0))
    assert np.array_equal(got["mode"], want)
    assert set(np.unique(want)) == {-1, 0, 1}


def test_driven_on_line_smooths_and_puts_on_the_grid():
    car, raws, _ = synthetic_file(SEED)
    raw = raws[0]
    ln = SV.line_of(raw)
    d = I.driven_on_line(ln, raw)
    for k in ("brk_ref", "thr_ref", "steer_ref", "k_line"):
        assert d[k].shape == ln["s"].shape and np.all(np.isfinite(d[k]))
    from app.ideal_state import SMOOTH_N, smooth
    i = len(ln["s"]) // 3
    assert d["thr_ref"][i] == pytest.approx(np.interp(ln["s"][i], raw["s"], smooth(raw["thr"], SMOOTH_N)))
    k = smooth(raw["yaw"], SMOOTH_N) / np.maximum(smooth(raw["v"], SMOOTH_N), 5.0)
    assert d["k_line"][i] == pytest.approx(np.interp(ln["s"][i], raw["s"], k))
    # without steering / yaw in the file: None, not NaN
    d2 = I.driven_on_line(ln, dict(raw, steer=None, yaw=None))
    assert d2["steer_ref"] is None and d2["k_line"] is None


def test_lag_shifts_the_pedal_earlier():
    """§2.2: the pedal at s is the map at s + lag v(s). With a 0.1 s throttle lag
    the throttle pick-up moves 0.1 s x v earlier on the line."""
    car, ln, sol, _, ref = ideal_case()
    m = fitted_maps()
    v = sol["v"]
    tm0 = I.ThrottleMap.from_dict(dict(m.throttle.to_dict(), lag_s=0.0))
    tm1 = I.ThrottleMap.from_dict(dict(m.throttle.to_dict(), lag_s=0.1))
    code = np.full(len(v), "front", dtype=object)
    g0 = I.inputs_on_line(car, ln, v, sol["gxt"], code, I.InputMaps(m.brake, tm0, m.steer, {}), ref, absolute=True)
    g1 = I.inputs_on_line(car, ln, v, sol["gxt"], code, I.InputMaps(m.brake, tm1, m.steer, {}), ref, absolute=True)
    r0, r1 = _rising(g0["thr"], 20.0), _rising(g1["thr"], 20.0)
    assert len(r0) >= 5 and len(r0) == len(r1)
    shift_m = (r0 - r1) * ln["ds"]
    want = 0.1 * v[r0]
    assert np.all(np.abs(shift_m - want) <= 2 * ln["ds"] + 1e-9), (shift_m, want)


def test_limits_constant():
    assert I.LIMITS == {"brake": 3.5, "throttle": 15.0, "steer_hypercar": 10.0, "steer_other": 13.0}
