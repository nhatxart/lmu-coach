"""Stage-2 car identification (spec 2026-12-11 §3.1, U2) on synthetic laps
with known a, b, steering gain, m, Izz and h: each recovered within 3 %."""
from types import SimpleNamespace

import numpy as np
import pytest

from app import car_identify as CI

G = 9.81
HZ = 100.0


def _sig(t, rng, amp, periods=(3.1, 5.3, 8.9, 13.7)):
    return sum(amp * rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * t / p + rng.uniform(0, 6)) for p in periods)


def synthetic_lap(rng, a=1.30, b=1.10, gain=0.30, c_vy=0.99, forces=False, m=1110.0, izz=1800.0, h=0.30,
                  tf=1.70, tr=1.65, w0=11800.0, k=2.8, dur=60.0, yaw_sign=-1.0, steer_sign=1.0):
    t = np.arange(0, dur, 1 / HZ)
    n = len(t)
    vx = 50 + _sig(t, rng, 8.0)
    vy = _sig(t, rng, 0.8)
    r = _sig(t, rng, 0.35)
    st = _sig(t, rng, 0.25)
    spd = np.hypot(vx, vy)
    ch = {"Local Vel X": vy, "Local Vel Z": -vx, "Yaw Rate": yaw_sign * r, "Steering Pos": steer_sign * st}
    # the car's lateral g follows its yaw rate (a left turn: r > 0, gy > 0)
    gy = vx * r / G
    ch["G Force Lat"] = gy
    rear = c_vy * (vy - b * r)
    front = c_vy * (vy + a * r - gain * st * spd)
    for w, val in zip(CI.WHEELS, (front, front, rear, rear)):
        ch[f"Lateral Ground Vel {w}"] = val
        ch[f"Surface Type {w}"] = np.zeros(n)
    ch["Yaw Accel"] = np.zeros(n)
    if forces:
        racc = np.gradient(r, 1 / HZ)
        ch["Yaw Accel"] = racc
        gx = _sig(t, rng, 0.6)
        ch["G Force Long"] = gx
        dxf, dxr = _sig(t, rng, 300.0), _sig(t, rng, 500.0)
        # m ay = Fyf + Fyr ; Izz r' = a Fyf - b Fyr + tf/2 dxf + tr/2 dxr
        L = a + b
        rhs = izz * racc - tf / 2 * dxf - tr / 2 * dxr
        fyf = (b * m * gy * G + rhs) / L
        fyr = m * gy * G - fyf
        fz = w0 + k * spd ** 2
        dfr = 800.0 + 0.5 * spd ** 2 - 2 * m * gx * G * h / L
        dlr = 2 * h * m * gy * G / (0.5 * (tf + tr))
        fzf, fzr = (fz + dfr) / 2, (fz - dfr) / 2
        loads = (fzf / 2 + dlr / 4, fzf / 2 - dlr / 4, fzr / 2 + dlr / 4, fzr / 2 - dlr / 4)
        for i, w in enumerate(CI.WHEELS):
            ch[f"Tire Lateral Force {w}"] = (fyf if i < 2 else fyr) / 2
            ch[f"Tire Load {w}"] = loads[i]
        ch["Tire Longitudinal Force FL"], ch["Tire Longitudinal Force FR"] = dxf / 2, -dxf / 2
        ch["Tire Longitudinal Force RL"], ch["Tire Longitudinal Force RR"] = dxr / 2, -dxr / 2
    return SimpleNamespace(channels=ch, time_s=t, meta={}, car_name="", lap_number=1)


def test_geometry_recovered_within_3pct():
    rng = np.random.default_rng(1)
    laps = [synthetic_lap(rng) for _ in range(2)]
    g = CI.identify_geometry(laps)
    assert g["ok"]
    assert g["a"] == pytest.approx(1.30, rel=0.03)
    assert g["b"] == pytest.approx(1.10, rel=0.03)
    assert g["steer_gain"] == pytest.approx(0.30, rel=0.03)
    assert g["wheelbase"] == pytest.approx(2.40, rel=0.03)
    # conventions measured against G Force Lat (+ left)
    assert g["yaw_sign"] == -1.0 and g["steer_sign"] == 1.0


def test_geometry_none_without_channels():
    rng = np.random.default_rng(2)
    lap = synthetic_lap(rng)
    for w in CI.WHEELS:
        del lap.channels[f"Lateral Ground Vel {w}"]
    assert CI.identify_geometry([lap]) is None


def test_mass_inertia_height_recovered_within_3pct():
    rng = np.random.default_rng(3)
    laps = [synthetic_lap(rng, forces=True) for _ in range(2)]
    g = CI.identify_geometry(laps)
    d = CI.identify_mass_inertia(laps, g, track_width=1.675)
    assert d["m"] == pytest.approx(1110.0, rel=0.03)
    assert d["izz"] == pytest.approx(1800.0, rel=0.03)
    assert d["h"] == pytest.approx(0.30, rel=0.03)
    assert d["h_lat"] == pytest.approx(0.30, rel=0.03)
    assert d["w0"] == pytest.approx(11800.0, rel=0.03)
    assert d["downforce_k"] == pytest.approx(2.8, rel=0.03)


def test_no_forces_gives_none_and_class_priors():
    rng = np.random.default_rng(4)
    laps = [synthetic_lap(rng)]
    g = CI.identify_geometry(laps)
    assert CI.identify_mass_inertia(laps, g) is None
    p = CI.params_from(g, None, "LMGT3", {"wheelbase": 2.5})
    assert p["m"] == 1330.0 and p["h"] == 0.42
    assert p["izz"] == pytest.approx(0.67 * 1330.0 * p["a"] * p["b"])
    assert p["source"]["a"] == "identified" and p["source"]["m"] == "class_prior"
    assert p["source"]["izz"] == "class_prior"


def _turning_lap(rng, yaw_sign, steer_sign, lateral_vel=False):
    """Steering and yaw rate that follow the lateral g (a car turning)."""
    lap = synthetic_lap(rng, yaw_sign=yaw_sign, steer_sign=steer_sign)
    gy = lap.channels["G Force Lat"]
    lap.channels["Steering Pos"] = steer_sign * 0.1 * gy + 0.01 * rng.standard_normal(len(gy))
    if not lateral_vel:
        for w in CI.WHEELS:
            del lap.channels[f"Lateral Ground Vel {w}"]
    return lap


@pytest.mark.parametrize("ys,ss", [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0)])
def test_signs_measured_without_the_geometry_fit(ys, ss):
    rng = np.random.default_rng(5)
    laps = [_turning_lap(rng, ys, ss)]
    assert CI.identify_geometry(laps) is None              # no geometry fit possible
    sg = CI.measure_signs(laps)
    assert sg["yaw_sign"] == ys and sg["steer_sign"] == ss
    assert sg["yaw_agree"] > 0.99 and sg["steer_agree"] > 0.95
    p = CI.params_from(None, None, "LMGT3", {"wheelbase": 2.5}, signs=sg)
    assert p["yaw_sign"] == ys and p["steer_sign"] == ss
    assert p["source"]["yaw_sign"] == "measured" and p["source"]["steer_sign"] == "measured"


def test_sign_not_measured_when_rows_disagree():
    rng = np.random.default_rng(6)
    lap = synthetic_lap(rng)                                  # Steering Pos independent of G Force Lat
    sg = CI.measure_signs([lap])
    assert sg["yaw_sign"] == -1.0
    assert sg["steer_sign"] is None and sg["steer_agree"] < CI.SIGN_AGREE_MIN
    p = CI.params_from(None, None, "LMGT3", {"wheelbase": 2.5}, signs=sg)
    assert p["source"]["steer_sign"] == "assumed"


def test_class_without_a_sourced_prior_is_marked_default():
    p = CI.params_from(None, None, "LMP2", {"wheelbase": 3.0})
    assert p["m"] == CI.CLASS_PRIOR_DEFAULT["m"] and p["source"]["m"] == "class_prior_default"
    assert CI.params_from(None, None, "Hypercar", {"wheelbase": 3.15})["source"]["m"] == "class_prior"


def test_wheelbase_fallback_from_car_models():
    p = CI.params_from(None, None, "LMGT3", {"wheelbase": 2.5}, s_front=0.44)
    assert p["wheelbase"] == pytest.approx(2.5)
    assert p["b"] == pytest.approx(0.44 * 2.5)
    assert p["source"]["a"] == "car_models"
