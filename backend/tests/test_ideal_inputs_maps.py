"""Ideal inputs (design 2026-11-24-ideal-inputs-1lite §2.1, §3.2 T12): the input
maps fitted per file recover the synthetic truth (synthetic_ideal.TRUE_INPUTS).

Fixture per seed (the "file"): 6 perfect laps of true_car("B") on line(), given
the true pedals, steering, yaw and signed slip by with_inputs (3 % pts pedal
noise, 0.02 steer noise), plus one brake sweep lap (brake_sweep_raw, ruling R9:
the perfect driver brakes straight only at the limit, where e0 and e1 cannot be
told apart from a). Built once per seed and cached for the module."""
import json
from dataclasses import fields
from functools import lru_cache

import numpy as np
import pytest

from app import ideal_inputs as I
from app.ideal_state import State, lap_state
from synthetic_ideal import (TRUE_INPUTS, brake_sweep_raw, lap_code, line, perfect_laps, true_car,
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


def test_throttle_map_refuses_with_too_few_coast_samples():
    """Minor (task 3 review): a handful of coast samples (here 4..199: enough
    for lstsq, too few for the minimum) is a refusal, not a coast law."""
    car, raws, _ = throttle_file(SEEDS[0])
    K = 400                                       # coast left only in the sweep's first 400 samples
    states = [lap_state(dict(r, thr=np.where((np.arange(len(r["thr"])) < K) & (i == len(raws) - 1),
                                             r["thr"], np.maximum(np.asarray(r["thr"], float), 30.0))))
              for i, r in enumerate(raws)]
    d = I._throttle_arrays(states, car)
    assert 4 <= (d["base"] & (d["thr"] < I.THR_COAST)).sum() < I.THR_COAST_MIN_N
    got = I.fit_throttle_map(states, car)
    assert isinstance(got, str) and "coast samples" in got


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
