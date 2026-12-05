"""Ideal inputs (design 2026-11-24-ideal-inputs-1lite §2.1, §3.2 T12): the input
maps fitted per file recover the synthetic truth (synthetic_ideal.TRUE_INPUTS).

Fixture per seed (the "file"): 6 perfect laps of true_car("B") on line(), given
the true pedals, steering, yaw and signed slip by with_inputs (3 % pts pedal
noise, 0.02 steer noise), plus one brake sweep lap (brake_sweep_raw, ruling R9:
the perfect driver brakes straight only at the limit, where e0 and e1 cannot be
told apart from a). Built once per seed and cached for the module."""
import json
from dataclasses import fields, replace
from functools import lru_cache

import numpy as np
import pytest

from app import ideal_inputs as I
from app.ideal_state import SMOOTH_N, State, lap_state, smooth
from synthetic_ideal import (TRUE_COAST_C0, TRUE_INPUTS, brake_sweep_raw, lap_code, line, perfect_laps, true_car,
                             throttle_sweep_raw, true_coast, true_us, with_inputs)

SEEDS = (2026, 7, 99)
N_PERFECT = 6


@lru_cache(maxsize=None)
def synthetic_file(seed: int):
    """(car, raws, states): the N_PERFECT perfect laps first, the sweep lap last."""
    car, ln = true_car("B"), line()
    rng = np.random.default_rng(seed)
    raws, sols, _ = perfect_laps(car, ln, N_PERFECT, rng)
    raws = [with_inputs(r, car, rng, noise=True, code=lap_code(r, s, ln["ds"])) for r, s in zip(raws, sols)]
    raws.append(brake_sweep_raw(car, rng, noise=True, lap_no=N_PERFECT))
    return car, raws, [lap_state(r) for r in raws]


@pytest.fixture(scope="module")
def file2026():
    return synthetic_file(SEEDS[0])


@pytest.mark.parametrize("seed", SEEDS)
def test_T12_brake_map_recovers_the_truth(seed):
    car, _, states = synthetic_file(seed)
    bm = I.fit_brake_map(states, car)
    assert not isinstance(bm, str), bm
    print(f"\nseed {seed}: a {bm.a:.4f} e0 {bm.e0:.4f} e1 {bm.e1:.6f} r2 {bm.r2:.4f} "
          f"rms {bm.rms_pct:.2f} % pts n {bm.n} cap {bm.cap:.1f} abs {[round(x, 3) for x in bm.abs_share]}")
    for k in ("a", "e0", "e1"):
        assert getattr(bm, k) == pytest.approx(TRUE_INPUTS["brake"][k], rel=0.02)
    assert bm.r2 > 0.95 and bm.cap == pytest.approx(100, abs=1) and len(bm.abs_share) == 5
    assert bm.rms_pct < 1.5                       # held out, at the noise level (T13's brake limit)


def test_brake_map_refuses_without_braking(file2026):
    car, raws, _ = file2026
    states = [lap_state(dict(r, brk=np.zeros(len(r["brk"])))) for r in raws]
    got = I.fit_brake_map(states, car)
    assert isinstance(got, str) and "braking samples" in got


def test_abs_share_empty_bin_is_none(file2026):
    """An empty 20 % pedal bin has no ABS share: None (JSON null), not 0.0."""
    car, raws, _ = file2026
    states = [lap_state(dict(r, brk=np.minimum(np.asarray(r["brk"], float), 70.0))) for r in raws]
    bm = I.fit_brake_map(states, car)
    assert not isinstance(bm, str), bm
    assert bm.abs_share[-1] is None                     # 80-100 %: no samples
    assert all(isinstance(x, float) for x in bm.abs_share[:-1])
    s = json.dumps(bm.to_dict(), allow_nan=False)
    assert json.loads(s)["abs_share"][-1] is None
    assert I.BrakeMap.from_dict(json.loads(s)) == bm
    # the full file fills every bin: numbers only
    full = I.fit_brake_map(file2026[2], car)
    assert all(isinstance(x, float) for x in full.abs_share)


def test_brake_map_round_trips_to_dict(file2026):
    car, _, states = file2026
    bm = I.fit_brake_map(states, car)
    back = I.BrakeMap.from_dict(json.loads(json.dumps(bm.to_dict())))
    assert back == bm
    v = np.array([20.0, 50.0])
    # pedal() inverts decel()
    assert np.allclose(back.pedal(back.decel(np.array([30.0, 80.0]), v), v), [30.0, 80.0])


def _coefs(bm):
    assert not isinstance(bm, str), bm
    return np.array([bm.a, bm.e0, bm.e1])


@pytest.mark.parametrize("bad", ["abs", "gy", "thr"])
def test_brake_map_mask_excludes_abs_cornering_and_throttle(file2026, bad):
    """Review I1: braking samples the mask must drop (ABS on, |gy| 0.6, throttle
    20 %), each with 0.5 g of extra decel. Added to the file, they must not move
    the map; the same lap without the excluding term must move it (so the test
    sees a dropped or inverted mask term)."""
    car, _, states = file2026
    base = _coefs(I.fit_brake_map(states, car))
    sw = brake_sweep_raw(car, None, noise=False, lap_no=50, repeats=1)
    n = len(sw["v"])
    wrong = dict(sw, gx=sw["gx"] - 0.5)                          # 0.5 g more decel than the map
    marked = dict(wrong, **{"abs": dict(abs=np.ones(n)), "gy": dict(gy=np.full(n, 0.6)),
                            "thr": dict(thr=np.full(n, 20.0))}[bad])
    with_bad = _coefs(I.fit_brake_map(states + [lap_state(marked)], car))
    assert with_bad == pytest.approx(base, rel=1e-9, abs=1e-12)
    unmarked = _coefs(I.fit_brake_map(states + [lap_state(wrong)], car))
    assert abs(unmarked[1] - base[1]) > 0.02                     # e0 moves when the samples get in


def test_heldout_r2_sees_an_offset(file2026):
    """Review I2: a map with e0 shifted by 0.05 g scores a lower held-out r2."""
    car, _, states = file2026
    bm = I.fit_brake_map(states[0::2], car)
    r2, rms = I.score_brake(bm, states[1::2], car)
    shifted = I.BrakeMap.from_dict(dict(bm.to_dict(), e0=bm.e0 + 0.05))
    r2s, rmss = I.score_brake(shifted, states[1::2], car)
    assert r2s < r2 - 0.02 and rmss > rms


def test_brake_map_refuses_a_pedal_without_spread(file2026):
    """Review I3: a constant 50 % pedal cannot separate a from e0 -> refusal, not numbers."""
    car, _, _ = file2026
    sw = brake_sweep_raw(car, None, noise=False, lap_no=0)
    got = I.fit_brake_map([lap_state(dict(sw, brk=np.full(len(sw["v"]), 50.0)))], car)
    assert isinstance(got, str) and "degenerate" in got


def test_brake_map_no_heldout_score_from_a_thin_half(file2026):
    """Review I3: lap 1 (the odd half) has < 100 masked samples -> r2 / rms None;
    the map itself is still served from all laps."""
    car, _, _ = file2026
    sw = brake_sweep_raw(car, None, noise=False, lap_no=0, repeats=1)
    k = 125                                         # gap + the first run (15 % from 80 m/s) + gap
    thin = {key: (val[..., :k] if isinstance(val, np.ndarray) else val) for key, val in sw.items()}
    thin["n"] = 1
    states = [lap_state(sw), lap_state(thin)]
    d = I._brake_arrays(states[1:], car)
    assert 0 < I._brake_mask(d).sum() < 100
    bm = I.fit_brake_map(states, car)
    assert not isinstance(bm, str) and bm.r2 is None and bm.rms_pct is None


def test_brake_map_one_lap_has_no_heldout_score(file2026):
    car, _, states = file2026
    # one perfect lap has < 200 braking samples: join three into one State
    one = State(**{f.name: (np.concatenate([getattr(s, f.name) for s in states[:3]], axis=-1)
                            if isinstance(getattr(states[0], f.name), np.ndarray) else getattr(states[0], f.name))
                   for f in fields(State)})
    bm = I.fit_brake_map([one], car)
    assert not isinstance(bm, str) and bm.r2 is None and bm.rms_pct is None
    assert bm.a == pytest.approx(TRUE_INPUTS["brake"]["a"], rel=0.05)


def test_abs_margin_is_plus_minus_half_the_smoothing_per_lap(file2026):
    """Task 9 item 3: a sample counts as ABS when an ABS sample lies within
    +-SMOOTH_N // 2 samples OF ITS OWN LAP. Both sides of the window edge, and
    an ABS sample at the end of lap 0 does not mark the start of lap 1. The
    plain flag (abs_share) is unchanged. State.abs (lap_state smooths the
    recorded flag 0.1 s) is set directly, so one sample is exactly one ABS
    sample."""
    car, _, _ = file2026
    sw = brake_sweep_raw(car, None, noise=False, lap_no=0, repeats=1)
    n = len(sw["v"])
    a0 = np.zeros(n)
    a0[[300, n - 1]] = 1.0
    states = [replace(lap_state(sw), abs=a0), replace(lap_state(dict(sw, n=1)), abs=np.zeros(n))]
    d = I._brake_arrays(states, car)
    w = SMOOTH_N // 2
    near = d["abs_near"]
    assert near[300 - w] and near[300 + w] and not near[300 - w - 1] and not near[300 + w + 1]
    assert near[n - 1 - w] and not near[n - 2 - w]
    assert not near[n:n + w + 1].any()                       # lap 1 starts clean
    assert int(near.sum()) == (2 * w + 1) + (w + 1)
    assert np.array_equal(d["abs"] > I.ABS_OFF, np.r_[a0, np.zeros(n)] > I.ABS_OFF)   # the plain flag


def test_abs_margin_flags_a_short_abs_blip(file2026):
    """Ruling R29: one 50 Hz ABS sample, smoothed 0.1 s by lap_state, reads 0.2
    (< ABS_OFF). Any ABS (> 0) counts for the fit margin, so the blip's smoothed
    spread plus +-ABS_MARGIN_N is flagged, and the brake fit drops those samples
    (0.5 g of extra decel on them does not move the map)."""
    car, _, states = file2026
    sw = brake_sweep_raw(car, None, noise=False, lap_no=50, repeats=1)
    n = len(sw["v"])
    brk = np.asarray(sw["brk"], float)
    k = int(np.flatnonzero(brk >= 50.0)[20])                       # inside a braking run
    raw_abs = np.zeros(n)
    raw_abs[k] = 1.0
    st = lap_state(dict(sw, abs=raw_abs))
    assert 0 < st.abs.max() < I.ABS_OFF                            # the smoothed blip hides under 0.5
    h, w = 5 // 2, I.ABS_MARGIN_N
    near = I._abs_near(st.abs, w)
    assert near[k - h - w:k + h + w + 1].all()
    assert not near[k - h - w - 1] and not near[k + h + w + 1] and int(near.sum()) == 2 * (h + w) + 1
    base = _coefs(I.fit_brake_map(states + [st], car))
    gx = np.asarray(sw["gx"], float).copy()
    gx[k - 2:k + 3] -= 0.5            # raw; the 0.2 s smoothing spreads it to k-6..k+7, inside the window
    with_bad = _coefs(I.fit_brake_map(states + [lap_state(dict(sw, gx=gx, abs=raw_abs))], car))
    assert with_bad == pytest.approx(base, rel=1e-9, abs=1e-12)


def test_abs_near_keeps_the_length_of_a_short_lap():
    a = np.array([0.0, 1.0, 0.0, 0.0, 0.0])            # shorter than 2 * ABS_MARGIN_N + 1
    got = I._abs_near(a, I.ABS_MARGIN_N)
    assert len(got) == 5 and got.all()


def _sweep_with_abs_episodes(car):
    """The noise-free brake sweep with an ABS episode inside every run at 75 %
    pedal or more: 15 samples where the driver presses 100 % (flag on) while the
    car keeps the run's decel (at the limit more pedal gives no more decel).
    The 0.2 s smoothing carries the 100 % pedal onto the unflagged samples next
    to the episode."""
    sw = brake_sweep_raw(car, None, noise=False, lap_no=0, repeats=1)
    brk = np.asarray(sw["brk"], float).copy()
    ab = np.zeros(len(brk))
    on = brk >= 75.0
    starts = np.flatnonzero(on & ~np.r_[False, on[:-1]])
    ends = np.flatnonzero(on & ~np.r_[on[1:], False])
    k = 0
    for a, b in zip(starts, ends):
        if b - a >= 40:
            m = (a + b) // 2
            brk[m - 7:m + 8] = 100.0
            ab[m - 7:m + 8] = 1.0
            k += 1
    assert k >= 4
    return lap_state(dict(sw, brk=brk, abs=ab))


def test_abs_margin_unbiases_the_brake_slope(file2026, monkeypatch):
    """Task 9 item 3 (investigation finding 3): with the +-SMOOTH_N // 2 margin
    the samples next to an ABS episode (smoothed ABS-time pedal, unflagged) stay
    out and the slope a is the truth; without it (margin 0, the old per-sample
    flag) they flatten a. Measured: 1.8001 with the margin, 1.7842 without
    (true 1.80): the separation is >= 0.5 % against <= 0.1 %. Since R29 the
    margin counts any ABS > 0, so "without" is the old flag stubbed in
    (per sample, >= ABS_OFF); margin 0 alone now reads 1.7944."""
    car, _, _ = file2026
    st = _sweep_with_abs_episodes(car)
    a_true = TRUE_INPUTS["brake"]["a"]
    bm = I.fit_brake_map([st], car)
    assert not isinstance(bm, str), bm
    monkeypatch.setattr(I, "_abs_near", lambda a, w: np.asarray(a, float) >= I.ABS_OFF)
    plain = I.fit_brake_map([st], car)
    print(f"\nabs margin: a {bm.a:.4f} | no margin: a {plain.a:.4f} (true {a_true})")
    assert bm.a == pytest.approx(a_true, rel=0.001)
    assert abs(plain.a - a_true) / a_true > 0.005
    # abs_share reports ABS use on the PLAIN flag, not the wider fit margin
    monkeypatch.undo()
    d = I._brake_arrays([st], car)
    top = (d["brk"] > I.BRK_ON) & (d["thr"] < I.THR_OFF) & (d["brk"] >= 80.0)
    assert bm.abs_share[-1] == pytest.approx(float((d["abs"][top] > I.ABS_OFF).mean()), abs=1e-12)
    assert bm.abs_share[-1] < float(d["abs_near"][top].mean()) - 0.01        # the margin would read more


# ---------------------------------------------------------------------------
# Throttle map (design §1.2 / §2.2, T12 throttle)

@lru_cache(maxsize=None)
def throttle_file(seed: int) -> tuple:
    """(car, raws, states) for the throttle fit: the perfect laps plus one
    throttle sweep lap (ruling R11: the perfect laps fill only 3-4 of the ten
    pedal bins). The brake sweep lap is left out: its coast gaps are not the
    true coast law. The sweep has its own rng, so the brake fixture is unchanged."""
    car, raws, states = synthetic_file(seed)
    sweep = throttle_sweep_raw(car, np.random.default_rng(seed + 1), noise=True, lap_no=N_PERFECT + 1)
    return car, raws[:N_PERFECT] + [sweep], states[:N_PERFECT] + [lap_state(sweep)]


def throttle_states(seed: int) -> tuple:
    car, _, states = throttle_file(seed)
    return car, states


def _thr_fit(states, car):
    tm = I.fit_throttle_map(states, car)
    assert not isinstance(tm, str), tm
    return tm


def _moved(a, b) -> float:
    """Largest change of table or coast between two throttle maps."""
    return max(np.abs(np.subtract(a.table, b.table)).max(), np.abs(np.subtract(a.coast, b.coast)).max())


@pytest.mark.parametrize("bad", ["tc", "v"])
def test_throttle_map_mask_excludes_tc_and_slow_samples(bad):
    """Review (task 3, I1): drive samples the mask must drop, each 0.3 g below
    the law: TC on (tc = 1), or v < 8 m/s (the sweep at 9 % of its speed).
    Added to the file they must not move the map; the same lap unmarked (tc 0,
    the sweep's own speeds) must move it, so a dropped term is seen."""
    car, _, states = throttle_file(SEEDS[0])
    base = _thr_fit(states, car)
    sw = throttle_sweep_raw(car, None, noise=False, lap_no=50)
    n = len(sw["v"])
    wrong = dict(sw, gx=sw["gx"] - 0.3)                    # 0.3 g less drive than the law
    marked = dict(wrong, **{"tc": dict(tc=np.ones(n)), "v": dict(v=0.09 * sw["v"])}[bad])
    assert bad != "v" or marked["v"].max() < I.THR_V_MIN
    with_bad = _thr_fit(states + [lap_state(marked)], car)
    assert with_bad.table == pytest.approx(base.table, abs=1e-12)
    assert with_bad.coast == pytest.approx(base.coast, abs=1e-12) and with_bad.lag_s == base.lag_s
    unmarked = _thr_fit(states + [lap_state(wrong)], car)
    assert _moved(unmarked, base) > 0.03


@pytest.mark.parametrize("lead", [2, 3])
def test_throttle_lag_is_found(lead):
    """Review (task 3, I2): the pedals lead the car's response by `lead`
    samples on every lap (thr AND brk moved `lead` samples earlier against gx:
    the fit delays both, so its brake-off mask follows the same lag); the fit
    finds lag = lead / 50 Hz and still recovers the table."""
    car, raws, _ = throttle_file(SEEDS[0])
    early = lambda a: np.r_[a[lead:], np.full(lead, a[-1])]  # noqa: E731
    states = [lap_state(dict(r, thr=early(np.asarray(r["thr"], float)), brk=early(np.asarray(r["brk"], float))))
              for r in raws]
    tm = _thr_fit(states, car)
    print(f"\nlead {lead}: lag {tm.lag_s:.2f} max|err| {np.abs(np.subtract(tm.table, TRUE_INPUTS['table'])).max():.4f}")
    assert tm.lag_s == pytest.approx(lead / 50.0)
    assert np.allclose(tm.table, TRUE_INPUTS["table"], atol=0.03)


def _arrays_with_n_coast(car, states, n_coast: int) -> dict:
    """_throttle_arrays (lag 0) of `states` with only the first `n_coast` coast
    samples left in the base mask (the others dropped, drive samples kept)."""
    d = dict(I._throttle_arrays(states, car))
    cm = np.flatnonzero(d["base"] & (d["thr"] < I.THR_COAST))
    assert len(cm) > n_coast
    base = d["base"].copy()
    base[cm[n_coast:]] = False
    d["base"] = base
    assert (d["base"] & (d["thr"] < I.THR_COAST)).sum() == n_coast
    return d


def test_throttle_coast_floor_is_five_samples():
    """Task 9 (gate investigation finding 1): the coast law is one median offset,
    so THR_COAST_MIN_N is 5 (PREVIOUSLY 200, a guard for the 4-coefficient
    law). Both sides of the boundary: 4 coast samples refuse, naming the count;
    5 fit."""
    car, states = throttle_states(SEEDS[0])
    assert I.THR_COAST_MIN_N == 5
    got = I._fit_throttle_core(_arrays_with_n_coast(car, states, 4), 0, "file", car)
    assert isinstance(got, str) and "fewer than 5 coast samples" in got and ": 4" in got
    tm = I._fit_throttle_core(_arrays_with_n_coast(car, states, 5), 0, "file", car)
    assert isinstance(tm, I.ThrottleMap), tm


def test_throttle_map_refuses_without_coast_samples():
    """Ferrari RA (investigation: 0 coast samples): no coast at all is a refusal
    with the count, through the public fit (every lag, even half and all laps)."""
    car, raws, _ = throttle_file(SEEDS[0])
    states = [lap_state(dict(r, thr=np.maximum(np.asarray(r["thr"], float), 30.0))) for r in raws]
    got = I.fit_throttle_map(states, car)
    assert isinstance(got, str) and "fewer than 5 coast samples" in got and ": 0" in got


def test_throttle_coast_is_drag_plus_offset():
    """The coast law is -drag(v) + c0 in the [1, v, v^2, gy^2] slots:
    [c0 - d0, 0, -d2, 0], c0 = median(gxa + drag(v)) over the coast samples
    (here the true c0, within the T12 tolerance)."""
    car, states = throttle_states(SEEDS[0])
    tm = _thr_fit(states, car)
    assert tm.coast[1] == 0.0 and tm.coast[3] == 0.0 and tm.coast[2] == pytest.approx(-car.d2, rel=1e-12)
    c0 = tm.coast[0] + car.d0
    assert c0 < 0 and c0 == pytest.approx(TRUE_COAST_C0, abs=0.02)
    v = np.array([10.0, 40.0, 80.0])
    assert np.allclose(tm.coast_g(v, np.array([0.0, 1.0, 2.0])), -car.drag(v) + c0, rtol=0, atol=1e-12)


def test_throttle_coast_offset_is_clipped_to_zero():
    """c0 <= 0: coasting cannot add drive. Coast samples moved 0.5 g up (median
    gxa + drag > 0) give c0 = 0 exactly; the same samples unmoved keep their
    measured c0 < 0 (both sides of the clip)."""
    car, states = throttle_states(SEEDS[0])
    d = _arrays_with_n_coast(car, states, 400)
    cm = d["base"] & (d["thr"] < I.THR_COAST)
    up = dict(d, gxa=np.where(cm, d["gxa"] + 0.5, d["gxa"]))
    assert np.median(up["gxa"][cm] + car.drag(up["v"][cm])) > 0
    tm = I._fit_throttle_core(up, 0, "file", car)
    assert not isinstance(tm, str), tm
    assert tm.coast[0] + car.d0 == 0.0
    kept = I._fit_throttle_core(d, 0, "file", car)
    assert kept.coast[0] + car.d0 == pytest.approx(np.median(d["gxa"][cm] + car.drag(d["v"][cm])), abs=1e-12)
    assert kept.coast[0] + car.d0 < -0.01


CORNER_COAST_V = (30.0, 50.0)       # m/s: coast samples only at corner speeds
CORNER_COAST_CURV = 6e-4            # g per (m/s)^2 around 40 m/s: the real files' positive v^2 term


def _corner_only_coast_file(car) -> list:
    """Gate investigation findings 1-2, the regression fixture: the throttle
    sweep (noise free) whose coast samples are kept ONLY in corners (|gy| >= 0.8,
    v 30-50 m/s), with a coast decel that curves up with speed there (+6e-4 g
    per (m/s)^2 around 40 m/s; the real Fuji files fit +1e-4 to +4e-4); every
    other coast sample has TC on (out of the base mask). Plus a long straight
    driven flat out, 55 -> 85 m/s at the engine curve (gxa = power(v, 0))."""
    sw = throttle_sweep_raw(car, None, noise=False, lap_no=0)
    v, gy, thr = np.asarray(sw["v"], float), np.asarray(sw["gy"], float), np.asarray(sw["thr"], float)
    coast = smooth(thr, SMOOTH_N) < 5.0                     # gap samples (and their smoothed edges)
    corner = coast & (np.abs(gy) >= 0.8) & (v >= CORNER_COAST_V[0]) & (v <= CORNER_COAST_V[1])
    gx = np.where(corner, -car.drag(v) + TRUE_COAST_C0 + CORNER_COAST_CURV * (v - 40.0) ** 2, sw["gx"])
    # TC on wherever a coast sample of ANY searched lag (pedal delayed 0..THR_LAG_MAX)
    # could sit, except the corner coast itself: no other sample enters a coast mask
    later = coast.copy()
    for j in range(1, I.THR_LAG_MAX + 1):
        later[j:] |= coast[:-j]
    tc = np.where(later & ~corner, 1.0, 0.0)
    sw = dict(sw, gx=gx, tc=tc)
    dt, vs = 1.0 / 50.0, [55.0]
    while vs[-1] < 85.0:
        vs.append(vs[-1] + 9.80665 * float(car.power(np.array([vs[-1]]), np.zeros(1))[0]) * dt)
    vv = np.array(vs)
    n = len(vv)
    z = np.zeros(n)
    st = dict(sw, n=1, time=n * dt, t=np.arange(n) * dt, v=vv, gx=car.power(vv, z), gy=z.copy(), gz=z.copy(),
              thr=np.full(n, 100.0), brk=z.copy(), abs=z.copy(), tc=z.copy(), steer=z.copy(), yaw=z.copy(),
              yawacc=z.copy(), grade=z.copy(), slip=np.zeros((4, n)),
              s=np.concatenate([[0.0], np.cumsum(0.5 * (vv[1:] + vv[:-1]) * dt)]))
    st["lapdist"] = st["s"]
    return [lap_state(sw), lap_state(st)], st


def test_corner_only_coast_does_not_turn_a_flat_straight_into_coast():
    """Finding 2 regression: coast samples only in corners made the old
    four-coefficient law's v^2 term positive, and its coast rose above the
    engine curve on the Fuji straight, so flat-out points were put in coast mode
    and read 0-37 % pedal. With coast = -drag(v) + c0 the straight is drive
    and reproduce reads flat out all along it: >= 94 %, since a point exactly on
    the engine curve (fraction 1.0) reads 94.9, just under the table's top knot
    (table[-1] = 1 + 9e-4 from the strictly-increasing step).
    Measured on the old law (HEAD module, scratch run): 80 % of the points above
    65 m/s in coast mode, pedal min 0.0."""
    car = true_car("B")
    states, st = _corner_only_coast_file(car)
    d = I._throttle_arrays(states, car)
    cm = d["base"] & (d["thr"] < I.THR_COAST)
    assert cm.sum() >= 200 and np.all(np.abs(d["gy"][cm]) >= 0.8)          # corner-only, enough for the old law
    tm = _thr_fit(states, car)
    maps = I.InputMaps(brake=None, throttle=tm, steer=None, refused={})
    ds = 2.0
    s = np.arange(0.0, float(st["s"][-1]), ds)
    vv = np.interp(s, st["s"], st["v"])
    z = np.zeros(len(s))
    ln = dict(s=s, ds=ds, ks=z, grade=z, v=vv, p_off=z)
    gxt = car.power(vv, z) + car.drag(vv)                                  # flat out: gxa = power
    got = I.reproduce_inputs(car, ln, gxt, maps, {})
    fast = vv > 65.0
    assert fast.sum() > 100
    assert np.all(got["mode"][fast] == 1), np.unique(got["mode"][fast], return_counts=True)
    assert np.all(got["thr"][fast] >= 94.0), float(np.min(got["thr"][fast]))
    # the coast law stays below the engine curve over the straight
    assert np.all(tm.coast_g(vv, z) < car.power(vv, z))


def test_throttle_lag_search_falls_back_to_all_laps():
    """Task 9 item 2: when the even half refuses at every lag (here: no coast
    samples in the even laps, TC on at every lag's coast samples), the lag is
    searched on all laps (in-sample); the map is served with no held-out score
    (r2, rms_pct_part None: the even half cannot fit). The other side: the same
    file with the even laps' coast left in has a held-out score."""
    lead = 2
    car, raws, _ = throttle_file(SEEDS[0])
    early = lambda a: np.r_[a[lead:], np.full(lead, a[-1])]  # noqa: E731

    def lap(i, r, hide):
        thr, brk = early(np.asarray(r["thr"], float)), early(np.asarray(r["brk"], float))
        tc = np.asarray(r["tc"], float).copy()
        if hide and i % 2 == 0:
            m = smooth(thr, SMOOTH_N) < 2 * I.THR_COAST      # coast at any lag 0..THR_LAG_MAX: tc on
            mm = m.copy()
            for j in range(1, I.THR_LAG_MAX + 1):
                mm[j:] |= m[:-j]
            tc = np.where(mm, 1.0, tc)
        return lap_state(dict(r, thr=thr, brk=brk, tc=tc))

    states = [lap(i, r, True) for i, r in enumerate(raws)]
    ev, od = I._halves(states)
    for k in range(I.THR_LAG_MAX + 1):
        assert isinstance(I._fit_throttle_core(I._throttle_arrays(ev, car, k), k, "file", car), str)
    assert (lambda d: (d["base"] & (d["thr"] < I.THR_COAST)).sum())(I._throttle_arrays(od, car)) >= I.THR_COAST_MIN_N
    tm = _thr_fit(states, car)
    assert tm.lag_s == pytest.approx(lead / 50.0)
    assert tm.r2 is None and tm.rms_pct_part is None
    shown = _thr_fit([lap(i, r, False) for i, r in enumerate(raws)], car)
    assert shown.lag_s == pytest.approx(lead / 50.0) and shown.r2 is not None


def test_shift_is_safe_on_short_arrays():
    assert len(I._shift(np.zeros(0), 3)) == 0
    assert np.array_equal(I._shift(np.array([1.0, 2.0]), 5), [1.0, 1.0])
    assert np.array_equal(I._shift(np.array([1.0, 2.0, 3.0]), 1), [1.0, 1.0, 2.0])   # delayed, edge-held


@pytest.mark.parametrize("seed", SEEDS)
def test_T12_throttle_table_recovers_the_truth(seed):
    car, states = throttle_states(seed)
    tm = I.fit_throttle_map(states, car)
    assert not isinstance(tm, str), tm
    err = np.abs(np.array(tm.table) - TRUE_INPUTS["table"])
    print(f"\nseed {seed}: table {np.round(tm.table, 3).tolist()} max|err| {err.max():.4f} "
          f"coast {np.round(tm.coast, 6).tolist()} lag {tm.lag_s:.2f} r2 {tm.r2} "
          f"rms part {tm.rms_pct_part} bins {tm.n_bins}")
    assert np.allclose(tm.table, TRUE_INPUTS["table"], atol=0.03)
    assert all(np.diff(tm.table) > 0)                    # strictly increasing: the inverse is defined
    assert 0.0 <= tm.lag_s <= 0.10
    v, gy = np.array([20.0, 50.0, 70.0]), np.array([0.0, 1.0, 1.5])
    assert np.allclose(tm.coast_g(v, gy), true_coast(v, gy), atol=0.02)


def test_throttle_inverse_round_trips(file2026):
    car, states = throttle_states(SEEDS[0])
    tm = I.fit_throttle_map(states, car)
    assert not isinstance(tm, str), tm
    p = np.linspace(5.0, 94.9, 60)           # 95 itself maps to table[-1], which pedal() reads as flat (100)
    assert np.allclose(tm.pedal(tm.fraction_of(p)), p, atol=1e-6)
    assert float(tm.pedal(tm.table[-1])) == 100.0 and float(tm.pedal(tm.table[-1] + 0.2)) == 100.0
    back = I.ThrottleMap.from_dict(json.loads(json.dumps(tm.to_dict())))
    assert back == tm
    # fraction() is the drive fraction of the engine curve: gxa at full power reads 1
    v, gy = np.array([30.0]), np.array([0.5])
    pw = car.power(v, gy)
    assert np.allclose(tm.fraction(pw, v, gy, pw), 1.0) and np.allclose(tm.fraction(tm.coast_g(v, gy), v, gy, pw), 0.0)


def test_throttle_map_refuses_with_too_few_bins(file2026):
    car, states = throttle_states(SEEDS[0])
    raws = synthetic_file(SEEDS[0])[1][:N_PERFECT]
    # thr only 0 / 100: whole laps at one stop (an on/off pedal inside a lap
    # would populate every bin through the 0.2 s smoothing ramps)
    bang = [lap_state(dict(r, thr=np.full(len(r["thr"]), 100.0 * (i % 2)))) for i, r in enumerate(raws)]
    got = I.fit_throttle_map(bang, car)
    assert isinstance(got, str) and "populated bins" in got


# ---------------------------------------------------------------------------
# Steering map (design §1.3 / §2.3, T12 steering)

def steer_states(seed: int) -> tuple:
    """(raws, states) of the perfect laps only: the sweep laps carry gy = 0 and
    a constant steer, which is not the steering law."""
    _, raws, states = synthetic_file(seed)
    return raws[:N_PERFECT], states[:N_PERFECT]


def _steer_fit(states):
    sm = I.fit_steer_map(states)
    assert not isinstance(sm, str), sm
    return sm


def _sco(sm) -> np.ndarray:
    return np.array([sm.a, sm.b, sm.c0, *sm.us])


@pytest.mark.parametrize("seed", SEEDS)
def test_T12_steer_map_recovers_the_truth(seed):
    _, states = steer_states(seed)
    sm = _steer_fit(states)
    print(f"\nseed {seed}: a {sm.a:.4f} b {sm.b:.4f} c0 {sm.c0:.5f} us {np.round(sm.us, 5).tolist()} "
          f"lock {sm.lock_p995:.4f} lag {sm.lag_s:.2f} r2 meas {sm.r2_measured:.4f} us {sm.r2_us} n {sm.n}")
    t = TRUE_INPUTS["steer"]
    assert sm.a == pytest.approx(t["a"], rel=0.03) and sm.b == pytest.approx(t["b"], rel=0.03)
    assert abs(sm.c0 - t["c0"]) < 0.01
    assert sm.us == pytest.approx(TRUE_INPUTS["us"], rel=0.05)
    assert sm.r2_measured >= I.STEER_R2_MIN and sm.r2_us is not None and sm.r2_us >= 0.9
    assert sm.lag_s == 0.0                       # the synthetic steering has no lag
    gy = np.array([-1.5, -0.3, 0.4, 1.8])
    assert np.allclose(sm.us_rad(gy), true_us(gy), atol=5e-4)


@pytest.mark.parametrize("missing,word", [("yaw", "Yaw Rate"), ("slip", "Slip Angle"), ("steer", "Steering Pos")])
def test_steer_map_refuses_without_yaw_or_slip(missing, word):
    raws, _ = steer_states(SEEDS[0])
    got = I.fit_steer_map([lap_state(dict(r, **{missing: None})) for r in raws])
    assert isinstance(got, str) and word in got


def test_steer_map_refuses_below_r2_095():
    raws, _ = steer_states(SEEDS[0])
    rng = np.random.default_rng(5)
    got = I.fit_steer_map([lap_state(dict(r, steer=rng.normal(0, 0.1, len(r["v"])))) for r in raws])
    assert isinstance(got, str) and "R2" in got and "< 0.95" in got


def test_steering_in_percent_units_gives_the_same_percent_of_lock():
    """Review Focus 2: the recorded unit does not matter. Steering x 100 scales
    a, b, c0 and lock by 100; steer(k, gy) / lock is unchanged."""
    raws, states = steer_states(SEEDS[0])
    sm = _steer_fit(states)
    pc = _steer_fit([lap_state(dict(r, steer=100 * np.asarray(r["steer"], float))) for r in raws])
    for f in ("a", "b", "c0", "lock_p995"):
        assert getattr(pc, f) == pytest.approx(100 * getattr(sm, f), rel=1e-9, abs=1e-12)
    assert pc.us == pytest.approx(sm.us, rel=1e-9) and pc.lag_s == sm.lag_s
    assert pc.r2_measured == pytest.approx(sm.r2_measured, rel=1e-9)
    k, gy = np.linspace(-0.02, 0.02, 9), np.linspace(-2.0, 2.0, 9)
    assert np.allclose(pc.steer(k, gy) / pc.lock_p995, sm.steer(k, gy) / sm.lock_p995, rtol=0, atol=1e-9)


def test_steer_map_round_trips_to_dict():
    _, states = steer_states(SEEDS[0])
    sm = _steer_fit(states)
    back = I.SteerMap.from_dict(json.loads(json.dumps(sm.to_dict())))
    assert back == sm
    k, gy = np.array([0.01, -0.005]), np.array([1.2, -0.6])
    assert np.allclose(back.steer(k, gy), sm.a * k + sm.b * (sm.us[0] * gy + sm.us[1] * gy * np.abs(gy)) + sm.c0)


@pytest.mark.parametrize("bad", ["v", "gy"])
def test_steer_map_mask_excludes_slow_and_straight_samples(bad):
    """Samples the mask must drop, each 0.3 steering units off the law: v <= 12
    m/s, or |gy| <= 0.05. Added as a 7th lap (an even one: it is in the lag
    search and the held-out fit too) they must not move the map; the same lap
    unmarked (its own v and gy) must move it, so a dropped mask term is seen."""
    raws, states = steer_states(SEEDS[0])
    base = _steer_fit(states)
    r = raws[1]
    wrong = dict(r, steer=np.asarray(r["steer"], float) + 0.3, n=50)
    n = len(r["v"])
    marked = dict(wrong, **{"v": dict(v=np.minimum(np.asarray(r["v"], float), 11.0)),
                            "gy": dict(gy=np.full(n, 0.03))}[bad])
    with_bad = _steer_fit(states + [lap_state(marked)])
    assert _sco(with_bad) == pytest.approx(_sco(base), rel=1e-9, abs=1e-12)
    assert with_bad.lag_s == base.lag_s and with_bad.n == base.n
    assert with_bad.r2_measured == pytest.approx(base.r2_measured, rel=1e-9)
    # Unmarked, the samples get in: the all-laps fit moves c0 by ~0.3 / 7, and
    # the held-out R2 then fails the gate (the public fit refuses).
    unmarked = states + [lap_state(wrong)]
    core = I._fit_steer_core(I._steer_arrays(unmarked, 0), I.STEER_MIN_N)
    assert abs(core[2][2] - base.c0) > 0.02
    got = I.fit_steer_map(unmarked)
    assert isinstance(got, str) and "R2" in got


@pytest.mark.parametrize("lead", [5, 12])
def test_steer_lag_is_found(lead):
    """The steering leads the yaw / slip response by `lead` samples on every lap
    (steer moved `lead` samples earlier): the fit finds lag = lead / 50 Hz and
    still recovers a and b."""
    raws, _ = steer_states(SEEDS[0])
    early = lambda a: np.r_[a[lead:], np.full(lead, a[-1])]  # noqa: E731
    sm = _steer_fit([lap_state(dict(r, steer=early(np.asarray(r["steer"], float)))) for r in raws])
    print(f"\nlead {lead}: lag {sm.lag_s:.2f} a {sm.a:.4f} b {sm.b:.4f}")
    assert sm.lag_s == pytest.approx(lead / 50.0)
    t = TRUE_INPUTS["steer"]
    assert sm.a == pytest.approx(t["a"], rel=0.03) and sm.b == pytest.approx(t["b"], rel=0.03)


def test_steer_gate_lag_is_found_with_the_served_lag(lead=7):
    """Steering leading BOTH k and the slips: the gate lag and the served lag
    are the same (the existing single-lag case)."""
    raws, _ = steer_states(SEEDS[0])
    early = lambda a: np.r_[a[lead:], np.full(lead, a[-1])]  # noqa: E731
    sm = _steer_fit([lap_state(dict(r, steer=early(np.asarray(r["steer"], float)))) for r in raws])
    assert sm.gate_lag_s == pytest.approx(lead / 50.0) and sm.lag_s == pytest.approx(lead / 50.0)


STEER_K_LAG = 5          # samples (0.10 s): k and gy respond after the wheel; the slips with it


@lru_cache(maxsize=None)
def _slips_with_wheel_k_lags() -> tuple:
    """Gate investigation finding 4: the slips respond together with the wheel,
    k (and gy, which the served form uses in place of the slips) 0.1 s after it.
    From the perfect laps of all three seeds (18 laps): alpha_f - alpha_r =
    US(gy) + a lap-specific part (a 3-sample correlated field, sd 0.006 rad,
    independent of gy: what US(gy) cannot carry), steer = a k + b
    (alpha_f - alpha_r) at the wheel's time; then k (yaw / v) and gy are
    delayed by STEER_K_LAG samples."""
    raws = [r for seed in SEEDS for r in steer_states(seed)[0]]
    rng = np.random.default_rng(0)
    t = TRUE_INPUTS["steer"]
    out = []
    for r in raws:
        v = np.maximum(np.asarray(r["v"], float), 1.0)
        n = len(v)
        e = np.convolve(rng.standard_normal(n + 6), np.ones(3) / 3, mode="same")[3:-3]
        da = true_us(np.asarray(r["gy"], float)) + 0.006 * e / e.std()
        steer = t["a"] * np.asarray(r["yaw"], float) / v + t["b"] * da + t["c0"]
        late = lambda a: I._shift(np.asarray(a, float), STEER_K_LAG)  # noqa: E731
        out.append(lap_state(dict(r, steer=steer, slip=np.vstack([da / 2, da / 2, -da / 2, -da / 2]),
                                  yaw=late(np.asarray(r["yaw"], float) / v) * v, gy=late(r["gy"]))))
    return tuple(out)


def test_steer_gate_lag_and_served_lag_are_found_separately():
    """Task 9 item 4: the gate (measured-slip form, I3) keeps its own lag, 0
    here (the slips respond with the wheel); the served map (US-map form) is
    fitted at the lag of ITS best fit, 0.1 s (k and gy lag the wheel). Both
    lags in the map; r2_measured is the gate's, at lag 0.
    The served form's R2 peak is broad (k changes over ~1 s, the lag is 0.1 s):
    over 8 draws of the lap-specific field the served lag was 0.10 s seven
    times and 0.08 once (scratch run), so the served lag is checked to within
    one sample. One lag for both jobs (the old fit) gives 0 here."""
    sm = _steer_fit(list(_slips_with_wheel_k_lags()))
    print(f"\ngate lag {sm.gate_lag_s:.2f} served lag {sm.lag_s:.2f} a {sm.a:.3f} b {sm.b:.3f} "
          f"r2 meas {sm.r2_measured:.4f} r2 us {sm.r2_us}")
    assert sm.gate_lag_s == 0.0
    assert abs(sm.lag_s - STEER_K_LAG / 50.0) <= 1 / 50.0 + 1e-12
    assert sm.r2_measured >= I.STEER_R2_MIN
    # served a, b at the served lag: the truth (at the gate's lag 0 the k term is 0.1 s off)
    t = TRUE_INPUTS["steer"]
    assert sm.a == pytest.approx(t["a"], rel=0.03)


def test_steer_map_from_an_old_dict_takes_its_lag_as_the_gate_lag():
    """INPUTS_VERSION 1 maps had one lag for both jobs: from_dict of such a dict
    sets gate_lag_s = lag_s (tolerant of old dicts)."""
    _, states = steer_states(SEEDS[0])
    d = _steer_fit(states).to_dict()
    assert "gate_lag_s" in d and I.INPUTS_VERSION == 4        # 3: + the C5 residual (task 11); 4: UI fields
    old = {k: v for k, v in d.items() if k != "gate_lag_s"}
    old["lag_s"] = 0.12
    back = I.SteerMap.from_dict(old)
    assert back.gate_lag_s == 0.12 and back.lag_s == 0.12


def test_steer_map_round_trips_two_different_lags():
    """Task 9 item 4: gate_lag_s survives to_dict -> JSON -> from_dict when it
    differs from lag_s (the round-trip test above has equal lags, where the old-
    dict fallback alone would restore it)."""
    _, states = steer_states(SEEDS[0])
    sm = replace(_steer_fit(states), gate_lag_s=0.0, lag_s=0.1)
    back = I.SteerMap.from_dict(json.loads(json.dumps(sm.to_dict())))
    assert back.gate_lag_s == 0.0 and back.lag_s == 0.1 and back == sm


def test_steer_map_refuses_when_gy_has_no_spread():
    """The US map over [gy, gy|gy|] with one gy value is rank deficient: refusal, not numbers."""
    raws, _ = steer_states(SEEDS[0])
    got = I.fit_steer_map([lap_state(dict(r, gy=np.full(len(r["v"]), 0.8))) for r in raws])
    assert isinstance(got, str) and "degenerate" in got


def test_steer_map_refuses_without_slip_difference():
    """alpha_f - alpha_r = 0 everywhere: b cannot be separated from c0 -> refusal."""
    raws, _ = steer_states(SEEDS[0])
    got = I.fit_steer_map([lap_state(dict(r, slip=np.zeros((4, len(r["v"]))))) for r in raws])
    assert isinstance(got, str) and "degenerate" in got


def test_steer_map_refuses_non_finite_coefficients(monkeypatch):
    """Never a number from a failed map: a full-rank solve with a NaN coefficient is a refusal."""
    _, states = steer_states(SEEDS[0])
    real = np.linalg.lstsq

    def nan_lstsq(X, y, rcond=None):
        co, res, rank, sv = real(X, y, rcond=rcond)
        return np.full_like(co, np.nan), res, rank, sv
    monkeypatch.setattr(I.np.linalg, "lstsq", nan_lstsq)
    got = I.fit_steer_map(states)
    assert isinstance(got, str) and "degenerate" in got


def test_steer_map_drops_non_finite_samples():
    raws, states = steer_states(SEEDS[0])
    base = _steer_fit(states)
    bad = np.asarray(raws[0]["steer"], float).copy()
    bad[300:310] = np.nan
    sm = _steer_fit([lap_state(dict(raws[0], steer=bad))] + states[1:])
    assert np.all(np.isfinite(_sco(sm))) and sm.a == pytest.approx(base.a, rel=0.01)


def test_steer_map_refuses_without_a_heldout_score():
    """One lap, or an odd half with too few steering samples: no held-out R2,
    so the R2 >= 0.95 gate cannot pass -> refusal."""
    raws, states = steer_states(SEEDS[0])
    got = I.fit_steer_map(states[:1])
    assert isinstance(got, str) and "held-out" in got
    r = raws[1]
    thin = {key: (val[..., :40] if isinstance(val, np.ndarray) and val.shape[-1] == len(r["v"]) else val)
            for key, val in r.items()}
    got = I.fit_steer_map([states[0], lap_state(thin)])
    assert isinstance(got, str) and "held-out" in got


def test_steer_map_without_laps_says_so():
    """Final review minor: an empty list is "no laps", not "no Yaw Rate"."""
    got = I.fit_steer_map([])
    assert isinstance(got, str) and got.startswith("no laps") and "Yaw Rate" not in got
