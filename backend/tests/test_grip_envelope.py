"""Spec R11 (12/10/2026): the lateral envelope builder and the capped car."""
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from app import grip_envelope as GE
from synthetic_ideal import true_car


def _red(v_kmh, g):
    st = SimpleNamespace(v=np.asarray(v_kmh, float) / 3.6, gy=np.asarray(g, float))
    return SimpleNamespace(laps=[st])


def test_p995_per_bin_and_ends_held():
    rng = np.random.default_rng(1)
    v = np.concatenate([rng.uniform(100, 110, 5000), rng.uniform(150, 160, 5000)])
    g = np.concatenate([rng.uniform(0, 1.5, 5000), rng.uniform(0, 2.0, 5000)])
    env = GE.lateral_envelope([_red(v, g)])
    assert len(env["v_kmh"]) == 2
    assert env["g"][0] == pytest.approx(np.percentile(g[:5000], 99.5), abs=1e-3)
    assert env["g"][1] == pytest.approx(np.percentile(g[5000:], 99.5), abs=1e-3)
    # ends held: below the lowest / above the highest populated bin
    assert GE.env_at(env, 50 / 3.6) == pytest.approx(env["g"][0])
    assert GE.env_at(env, 300 / 3.6) == pytest.approx(env["g"][1])
    # signed g: |G lat|
    env2 = GE.lateral_envelope([_red(v, -g)])
    assert env2["g"] == env["g"]


def test_contact_spikes_are_not_grip():
    """A collision (|G lat| 13 g for a few samples, Road Atlanta 10/27 lap 7)
    with its +-0.5 s ramp is left out: the envelope stays at the grip level."""
    rng = np.random.default_rng(3)
    v = rng.uniform(70, 90, 3000)
    g = rng.uniform(0, 1.5, 3000)
    g[1500:1505] = [3.0, 9.0, 13.0, 9.0, 3.0]
    g[1490:1500] = np.linspace(1.5, 2.9, 10)          # the smoothed ramp into the spike
    env = GE.lateral_envelope([_red(v, g)])
    assert max(env["g"]) < 1.6, env["g"]
    assert env["contact_samples_dropped"] == 2 * 25 + 3


def test_sparse_bins_are_merged():
    """A bin with < 200 samples is merged into its neighbour (the one with
    fewer samples; an end bin into its only neighbour)."""
    v = np.concatenate([np.full(1000, 105.0), np.full(50, 115.0), np.full(1000, 125.0), np.full(30, 135.0)])
    g = np.concatenate([np.full(1000, 1.0), np.full(50, 3.0), np.full(1000, 1.5), np.full(30, 4.0)])
    env = GE.envelope_from_samples(v, g)
    assert all(n >= 200 for n in env["n"])
    assert sum(env["n"]) == len(v)
    assert len(env["n"]) == 2
    assert env["lo_kmh"][0] == 100.0 and env["hi_kmh"][-1] == 140.0
    # too few samples overall: no envelope
    assert GE.envelope_from_samples(v[:100], g[:100]) is None


def test_no_invented_rise():
    """The 3-point median smoothing only ever returns measured bin values:
    no point of the envelope exceeds the largest raw value around it, and an
    outlier bin is pulled to its neighbours."""
    rng = np.random.default_rng(2)
    centres = [85, 95, 105, 115, 125]
    level = [1.5, 1.6, 2.6, 1.7, 1.8]               # bin 105 an outlier
    v = np.concatenate([rng.uniform(c - 5, c + 5, 2000) for c in centres])
    g = np.concatenate([np.full(2000, lv) for lv in level])
    env = GE.envelope_from_samples(v, g)
    raw, sm = np.asarray(env["raw_g"]), np.asarray(env["g"])
    for i in range(len(sm)):
        assert sm[i] in raw[max(0, i - 1):i + 2]
    assert sm[2] == pytest.approx(1.7)
    assert sm[0] == pytest.approx(raw[0]) and sm[-1] == pytest.approx(raw[-1])


def _red_yaw(v_kmh, g, ya):
    st = SimpleNamespace(v=np.asarray(v_kmh, float) / 3.6, gy=np.asarray(g, float), yawacc=np.asarray(ya, float))
    return SimpleNamespace(laps=[st])


def test_yaw_envelope_like_the_lateral_one():
    """R12: |Yaw Accel| p99.5 per bin, collision samples (by |G lat|) out,
    a file without the channel (all zero) gives none."""
    rng = np.random.default_rng(4)
    v = rng.uniform(100, 120, 6000)
    g = rng.uniform(0, 1.5, 6000)
    ya = rng.uniform(-2.0, 2.0, 6000)
    g[3000:3003], ya[3000:3003] = 9.0, 40.0             # a collision: huge yaw accel too
    env = GE.yaw_envelope([_red_yaw(v, g, ya)])
    assert env["unit"] == "rad/s^2" and max(env["g"]) < 2.0
    assert env["contact_samples_dropped"] == 2 * 25 + 3
    assert GE.yaw_envelope([_red_yaw(v, g, np.zeros_like(ya))]) is None


def test_yaw_envelope_drops_impacts_on_every_axis():
    """Review fix round 1: a longitudinal impact (|G long| 6 g, no lateral g)
    spikes the yaw acceleration: left out of the yaw envelope; the lateral
    envelope (|G lat| itself) is unaffected by it."""
    rng = np.random.default_rng(5)
    v = rng.uniform(100, 120, 6000)
    gy = rng.uniform(0, 1.5, 6000)
    gx = rng.uniform(-1.0, 1.0, 6000)
    ya = rng.uniform(-2.0, 2.0, 6000)
    gx[3000:3003], ya[3000:3003] = 6.0, 30.0
    st = SimpleNamespace(v=v / 3.6, gy=gy, gx=gx, gz=np.zeros_like(v), yawacc=ya)
    red = SimpleNamespace(laps=[st])
    env = GE.yaw_envelope([red])
    assert max(env["g"]) < 2.0 and env["contact_samples_dropped"] == 2 * 25 + 3
    lat = GE.lateral_envelope([red])
    assert lat["contact_samples_dropped"] == 0


def test_capped_car_yaw_cap():
    car = true_car()
    cc = GE.CappedCar(car, None, {"v_kmh": [50.0, 150.0], "g": [3.0, 1.0]})
    assert cc.has_yaw_cap and cc.yaw_cap(100 / 3.6) == pytest.approx(2.0)
    assert np.all(np.isinf(cc.lat_cap(np.array([20.0, 40.0]))))      # no lateral envelope: no lateral cap
    back = pickle.loads(pickle.dumps(cc))
    assert back.has_yaw_cap and back.yaw_cap(100 / 3.6) == pytest.approx(2.0)
    assert not GE.CappedCar(car, {"v_kmh": [50.0], "g": [2.0]}).has_yaw_cap
    assert not getattr(car, "has_yaw_cap", False)        # a fitted car: no limit, the ideal lap unchanged


def test_capped_car_min_and_pickle():
    car = true_car()
    env = {"v_kmh": [50.0, 150.0], "g": [2.5, 1.2]}
    cc = GE.CappedCar(car, env)
    v = np.linspace(10, 60, 11)
    z = np.zeros_like(v)
    Af, Ar = car.axles(v, z, z + 1.0, z)
    Cf, Cr = cc.lateral_capacity(v, z, z + 1.0, z)
    e = GE.env_at(env, v)
    assert np.allclose(Cf, np.minimum(Af, e)) and np.allclose(Cr, np.minimum(Ar, e))
    # axles() (the friction circle, longitudinal room) is the car's own
    assert np.allclose(cc.axles(v, z, z + 1.0, z)[0], Af)
    assert np.allclose(cc.lat_cap(v), e)
    assert cc.kt == car.kt and cc.drag(30.0) == car.drag(30.0)
    back = pickle.loads(pickle.dumps(cc))
    assert np.allclose(back.lateral_capacity(v, z, z + 1.0, z)[0], Cf)
    assert GE.uncapped(cc) is car and GE.uncapped(car) is car
