"""Ideal inputs (design 2026-11-24-ideal-inputs-1lite §2.1, §3.2 T12): the input
maps fitted per file recover the synthetic truth (synthetic_ideal.TRUE_INPUTS).

Fixture: 6 perfect laps of true_car("B") on line(), given the true pedals,
steering, yaw and signed slip by with_inputs (3 % pts pedal noise, 0.02 steer
noise). Built once per module: the solves take tens of seconds."""
from dataclasses import fields

import numpy as np
import pytest

from app import ideal_inputs as I
from app.ideal_state import State, lap_state
from synthetic_ideal import TRUE_INPUTS, lap_code, line, perfect_laps, true_car, with_inputs


@pytest.fixture(scope="module")
def six():
    car, ln = true_car("B"), line()
    rng = np.random.default_rng(2026)
    raws, sols, _ = perfect_laps(car, ln, 6, rng)
    raws = [with_inputs(r, car, rng, noise=True, code=lap_code(r, s, ln["ds"])) for r, s in zip(raws, sols)]
    return car, raws, [lap_state(r) for r in raws]


def test_T12_brake_map_recovers_the_truth(six):
    car, _, states = six
    bm = I.fit_brake_map(states, car)
    assert not isinstance(bm, str), bm
    print(f"\nfit a {bm.a:.4f} e0 {bm.e0:.4f} e1 {bm.e1:.6f} r2 {bm.r2:.4f} rms {bm.rms_pct:.2f} % pts "
          f"n {bm.n} cap {bm.cap:.1f} abs {bm.abs_share}")
    assert bm.a == pytest.approx(TRUE_INPUTS["brake"]["a"], rel=0.02)
    assert bm.r2 > 0.95 and bm.cap == pytest.approx(100, abs=1) and len(bm.abs_share) == 5
    assert bm.rms_pct < 1.5                       # held out, at the noise level (T13's brake limit)


@pytest.mark.xfail(strict=True, reason=(
    "controller ruling R3, open: the perfect driver brakes straight only at the limit, so the "
    "fitted samples sit at pedal 80-98 %, v 44-70 m/s; e0 and e1 are poorly separated from a "
    "(noise-free: e0 -15 %). Tolerance kept at 2 %; see task-2-report.md"))
def test_T12_brake_map_offsets_within_2pct(six):
    car, _, states = six
    bm = I.fit_brake_map(states, car)
    for k in ("e0", "e1"):
        assert getattr(bm, k) == pytest.approx(TRUE_INPUTS["brake"][k], rel=0.02)


def test_brake_map_refuses_without_braking(six):
    car, raws, _ = six
    states = [lap_state(dict(r, brk=np.zeros(len(r["brk"])))) for r in raws]
    got = I.fit_brake_map(states, car)
    assert isinstance(got, str) and "braking samples" in got


def test_brake_map_round_trips_to_dict(six):
    car, _, states = six
    bm = I.fit_brake_map(states, car)
    d = bm.to_dict()
    import json
    back = I.BrakeMap.from_dict(json.loads(json.dumps(d)))
    assert back == bm
    v = np.array([20.0, 50.0])
    # pedal() inverts decel()
    assert np.allclose(back.pedal(back.decel(np.array([30.0, 80.0]), v), v), [30.0, 80.0])


def test_brake_map_one_lap_has_no_heldout_score(six):
    car, _, states = six
    # one lap of the fixture has < 200 braking samples: join three into one State
    one = State(**{f.name: (np.concatenate([getattr(s, f.name) for s in states[:3]], axis=-1)
                            if isinstance(getattr(states[0], f.name), np.ndarray) else getattr(states[0], f.name))
                   for f in fields(State)})
    bm = I.fit_brake_map([one], car)
    assert not isinstance(bm, str) and bm.r2 is None and bm.rms_pct is None
    assert bm.a == pytest.approx(TRUE_INPUTS["brake"]["a"], rel=0.05)
