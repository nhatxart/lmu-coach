"""Slip-angle and body-slip envelopes (stage-2 spec §3.4, U3), built like
grip_envelope (R11): p99.5 per 10 km/h bin, contact samples out, sparse bins
merged, ends held."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from app import slip_envelope as SE

HZ = 100.0


def _lap(v_kmh, af_deg, ar_deg, beta_deg, gy=None):
    n = len(v_kmh)
    t = np.arange(n) / HZ
    ch = {"Ground Speed": np.asarray(v_kmh, float)}
    for w, a in (("FL", af_deg), ("FR", af_deg), ("RL", ar_deg), ("RR", ar_deg)):
        ch[f"Slip Angle {w}"] = np.radians(np.asarray(a, float))
    v = np.asarray(v_kmh, float) / 3.6
    ch["Local Vel Z"] = -v * np.cos(np.radians(beta_deg))
    ch["Local Vel X"] = v * np.sin(np.radians(beta_deg))
    ch["G Force Lat"] = np.zeros(n) if gy is None else gy
    ch["G Force Long"] = np.zeros(n)
    ch["G Force Vert"] = np.zeros(n)
    return SimpleNamespace(channels=ch, time_s=t)


def test_envelope_levels_per_bin_and_signs_ignored():
    rng = np.random.default_rng(0)
    n = 40000
    v = np.where(np.arange(n) < n // 2, 105.0, 155.0)          # two bins: 100-110, 150-160
    # constant magnitude per bin, sign flipping in 2 s blocks (left / right
    # corners; the 0.2 s smoothing only touches the flips): p99.5 of |x| is the level
    sgn = np.repeat(rng.choice([-1.0, 1.0], n // 200), 200)
    af = sgn * np.where(v < 120, 6.0, 4.0)
    ar = sgn * np.where(v < 120, 5.0, 3.0)
    be = sgn * np.where(v < 120, 4.0, 2.0)
    env = SE.slip_envelopes([SE.lap_samples(_lap(v, af, ar, be))])
    assert env["alpha_f"]["g"] == pytest.approx([6.0, 4.0], abs=0.05)
    assert env["alpha_r"]["g"] == pytest.approx([5.0, 3.0], abs=0.05)
    assert env["beta"]["g"] == pytest.approx([4.0, 2.0], abs=0.05)
    assert env["alpha_f"]["unit"] == "deg"
    # ends held, radians
    assert SE.env_rad(env["alpha_f"], np.array([10.0, 80.0])) == pytest.approx(
        [math.radians(6.0), math.radians(4.0)], abs=1e-3)


def test_contact_samples_left_out():
    n = 20000
    v = np.full(n, 105.0)
    af = np.full(n, 5.0)
    af[10000:10020] = 40.0                                      # a hit: huge slip
    gy = np.zeros(n)
    gy[10010] = 6.0                                             # > 4 g: contact
    env = SE.slip_envelopes([SE.lap_samples(_lap(v, af, af, af, gy))])
    assert env["alpha_f"]["g"][0] == pytest.approx(5.0, abs=0.05)
    assert env["alpha_f"]["contact_samples_dropped"] > 0


def test_slide_after_contact_left_out_slide_without_contact_kept():
    """RA 10/27 L7: a hit, then a 3.5 s spin outside the +-0.5 s contact
    window. The spin connected to the hit goes; a slide without contact stays."""
    n = 30000
    v = np.full(n, 105.0)
    ar = np.full(n, 5.0)
    ar[10000:10400] = 30.0                                      # spin: 4 s
    gy = np.zeros(n)
    gy[10005] = 6.0                                             # hit at its start
    env = SE.slip_envelopes([SE.lap_samples(_lap(v, ar, ar, ar, gy))])
    assert env["alpha_r"]["g"][0] == pytest.approx(5.0, abs=0.05)
    ar2 = ar.copy()
    ar2[20000:20400] = 12.0                                     # a slide, no contact
    env = SE.slip_envelopes([SE.lap_samples(_lap(v, ar2, ar2, ar2, gy))])
    assert env["alpha_r"]["g"][0] == pytest.approx(12.0, abs=0.1)


def test_sparse_bins_merged_and_none_without_data():
    v = np.concatenate([np.full(5000, 105.0), np.full(50, 175.0)])   # 50 samples < 200: merged
    a = np.concatenate([np.full(5000, 5.0), np.full(50, 9.0)])
    env = SE.slip_envelopes([SE.lap_samples(_lap(v, a, a, a))])
    assert len(env["alpha_f"]["g"]) == 1
    assert SE.slip_envelopes([]) == {"alpha_f": None, "alpha_r": None, "beta": None}
    assert np.all(np.isinf(SE.env_rad(None, np.array([30.0]))))


def test_lap_without_slip_angle_is_none():
    lap = _lap(np.full(100, 100.0), np.zeros(100), np.zeros(100), np.zeros(100))
    del lap.channels["Slip Angle FL"]
    assert SE.lap_samples(lap) is None
