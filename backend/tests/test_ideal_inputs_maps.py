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
                             with_inputs)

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
