"""Ideal lap validation tool, design §15 V5 / §15.x 3: the gate row of a pair and
the V2 statistic (the 0.75 quantile, median reported)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

_P = Path(__file__).resolve().parents[1] / "tools" / "ideal_lap_report.py"
_spec = importlib.util.spec_from_file_location("ideal_lap_report", _P)
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


def test_gate_rows():
    assert R.gate_row("Hypercar", 3, "medium") == {"gated": True, "row": "main", "reason": None}
    # low confidence stays in the gate, in its own row (§15.x 3)
    assert R.gate_row("LMGT3", 6, "low") == {"gated": True, "row": "low_confidence", "reason": None}
    assert R.gate_row("Hypercar", 4, "low")["row"] == "low_confidence"


@pytest.mark.parametrize("cls,n,conf", [("LMGT3", 2, "medium"), ("Hypercar", 2, "medium"),   # Genesis Sarthe
                                        ("Hypercar", 1, "low"), ("Hypercar", 0, "medium")])
def test_fewer_than_three_fit_laps_are_excluded_in_every_class(cls, n, conf):
    out = R.gate_row(cls, n, conf)
    assert not out["gated"] and out["row"] == "excluded_few_laps" and "< 3" in out["reason"]


@pytest.mark.parametrize("by,legacy", [("lmu-coach-recorder hf1", False), ("lmu-coach-recorder v4", True),
                                       ("lmu-coach-recorder v3 (full-session)", True),
                                       ("lmu-coach-recorder (shared memory)", True), (None, True)])
def test_legacy_recorder_from_recorded_by(by, legacy):
    assert R.legacy_recorder({} if by is None else {"RecordedBy": by}) is legacy


def test_old_recorder_pairs_are_excluded_with_their_reason():
    """Gate decision 11/23/2026 (§16): old-recorder pairs are out of the gate."""
    out = R.gate_row("Hypercar", 8, "low", legacy=True)
    assert out["gated"] is False and out["row"] == "excluded_legacy_recorder" and "old recorder" in out["reason"]
    assert R.gate_row("Hypercar", 8, "low", legacy=False)["row"] == "low_confidence"


def _inputs_rows_on_synthetic_laps(odd=(1, 3, 5)):
    """--inputs (ideal inputs design 2026-11-24 §7) on the synthetic laps: the T12
    fixture's maps, the odd perfect laps as the test laps, analyse_lap with a known car."""
    from app.ideal_lap import analyse_lap
    from test_ideal_endpoint import FakeStore
    from test_ideal_inputs_line import SEED, fitted_maps
    from test_ideal_inputs_maps import N_PERFECT, synthetic_file
    car, raws, states = synthetic_file(SEED)
    maps = fitted_maps(SEED)
    info = FakeStore(car).info
    laps = []
    for i in odd:
        res = analyse_lap(car, dict(info), raws[i], float(raws[i]["time"]), input_maps=maps,
                          input_others=states[:N_PERFECT], car_class="LMGT3")
        laps.append(R.lap_inputs(res, added_s=0.05))
    return R.inputs_rows(car, "LMGT3", maps, maps, [states[i] for i in odd], laps, fit_s=0.2)


def test_inputs_rows_i1_to_i8_with_threshold_and_pass():
    out = _inputs_rows_on_synthetic_laps()
    for k in ("i1", "i2", "i3", "i4", "i5", "i6", "i7", "i8"):
        assert k in out, k
        assert "threshold" in out[k] and isinstance(out[k]["pass"], bool), (k, out[k])
    # the gate (§7): I1-I5 gated, I6-I8 reported only
    assert {"gated", "pass", "failed"} <= set(out["gate"])
    assert out["gate"]["gated"] == ["i1", "i2", "i3", "i4", "i5"]
    for k in ("i6", "i7", "i8"):
        assert out[k]["report_only"] is True
    # the synthetic laps have steering (yaw and slips): steering rows apply
    assert out["i3"]["applies"] and out["i4"]["steer"]["applies"] and out["i5"]["steer"]["applies"]
    # I5 ("another lap", inp_p3 method): 3 test laps -> 6 ordered pairs
    assert out["i5"]["pairs"] == 6
    for k in ("brake", "throttle", "steer"):
        assert out["i5"][k]["rms_differ"] is not None and np.isfinite(out["i5"][k]["rms_differ"])
    # the brake map recovers the truth at the noise level and the ideal is plausible
    # (the T12 throttle fixture is sweep-fitted: its part-throttle inverse on the
    # perfect laps is not an I2 target, so no pass is asserted for it)
    assert out["i1"]["pass"] and out["i7"]["pass"]
    assert out["i4"]["brake"]["pass"] and out["i4"]["throttle"]["pass"]


def test_i5_with_one_test_lap_is_excluded_not_gated():
    """Review minor 2: one test lap has no pair; I5 is excluded with that reason,
    not a failure of the gate."""
    out = _inputs_rows_on_synthetic_laps(odd=(1,))
    assert out["i5"]["pairs"] == 0 and "no pair" in out["i5"]["excluded"]
    assert "i5" in out["gate"]["not_gated"] and "i5" not in out["gate"]["failed"]
    assert _inputs_rows_on_synthetic_laps()["i5"]["excluded"] is None


def test_i7_skips_a_corner_without_a_minimum_speed():
    """Review minor 3: a None minimum speed is skipped (PREVIOUSLY read as 0, so an
    ideal 80 km/h against a missing yours counted as 'faster')."""
    lap = {"L": 1000.0, "trace": {"lap_dist": [0.0, 999.0], "v_kmh": [100.0, 100.0], "v_ref_kmh": [100.0, 100.0]},
           "corners": [{"kind": "corner", "n": 1, "vmin_ideal_kmh": 80.0, "vmin_ref_kmh": None}],
           "inputs": {"trace": {}, "maps": {}, "corners": [{"n": 1, "brake_point_m": {"ideal": 100.0, "delta": -10.0}}]}}
    out = R._i7([lap])
    assert out["violations"] == 0 and out["skipped_no_min_speed"] == 1 and out["pass"]
    lap["corners"][0]["vmin_ref_kmh"] = 70.0                           # both known: a real violation
    assert R._i7([lap])["brake_point_before_yours"] == 1


def _i6_lap(windows, brake_at):
    """A lap_inputs-shaped dict: corner windows {n: s0}, the ideal brake point per n."""
    return {"L": 1000.0, "trace": {"lap_dist": [0.0, 999.0], "v_kmh": [100.0, 100.0]},
            "corners": [{"kind": "corner", "n": n, "s0": s0} for n, s0 in windows.items()],
            "inputs": {"corners": [{"n": n, "brake_point_m": {"ideal": x}, "throttle_on": {"ideal_m": None}}
                                   for n, x in brake_at.items()]}}


def test_i6_matches_corners_by_position_not_number():
    """A lap that misses a window numbers the next corners one lower: the spread is
    taken per window position (PREVIOUSLY per n: a 1204 m 'spread' on Ferrari COTA)."""
    a = _i6_lap({1: 100.0, 2: 500.0, 3: 530.0}, {1: 120.0, 2: 520.0, 3: 560.0})
    b = _i6_lap({1: 500.0, 2: 530.0}, {1: 523.0, 2: 561.0})            # missed the corner at 100 m
    rows = {round(r["s0"]): r for r in R._i6([a, b])["corners"]}
    assert rows[100]["brake_m"] is None                                 # one lap only
    assert rows[500]["brake_m"] == pytest.approx(3.0) and rows[530]["brake_m"] == pytest.approx(1.0)
    # two windows of one lap 30 m apart stay two corners
    one = {round(r["s0"]): r["laps"][0] for r in R._i6([a])["corners"]}
    assert one == {100: 1, 500: 1, 530: 1}


def test_v2_statistic_is_the_075_quantile():
    x = np.random.default_rng(3).normal(0.0, 0.05, 4000)
    s = R._stat(x)
    assert s["shift"] == pytest.approx(np.quantile(x, 0.75)) and s["median"] == pytest.approx(np.median(x))
    assert R._stat(np.zeros(0))["shift"] is None


def test_probe_block_and_i3_report_both_steering_lags():
    """Task 9 items 4-5: the probe block reports the gate lag (measured-slip form,
    `steer`) AND the served lag (US-map form, `steer_served`), with the fixed
    0.10 s like-for-like row kept; the I3 row carries both lags of the app map.
    On the synthetic case of the two-lag test (slips with the wheel, k 0.1 s
    later): gate 0, served within one sample of 0.10 s."""
    from app import ideal_inputs as II
    from test_ideal_inputs_maps import STEER_K_LAG, _slips_with_wheel_k_lags
    states = list(_slips_with_wheel_k_lags())
    sm = II.fit_steer_map(states)
    assert not isinstance(sm, str), sm
    maps = II.InputMaps(brake=None, throttle=None, steer=sm, refused={})
    out = R.probe_block(maps, states[0::2], states[1::2], car=None)
    assert out["steer"]["lag_s"] == 0.0
    assert abs(out["steer_served"]["lag_s"] - STEER_K_LAG / 50.0) <= 1 / 50.0 + 1e-12
    assert out["steer_served"]["lag_s"] == sm.lag_s and out["steer"]["lag_s"] == sm.gate_lag_s
    assert {"a", "b", "c0", "us", "r2_fit"} <= set(out["steer_served"]) and "steer_lag010" in out
    i3 = R._map_rows(maps, True)["i3"]
    assert i3["gate_lag_s"] == sm.gate_lag_s and i3["lag_s"] == sm.lag_s
