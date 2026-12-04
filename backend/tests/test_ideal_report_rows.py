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


# ── User decisions 12/3/2026 (gate): D2 one-sided ABS + GT3 brake I5 limit, D3 data limits ──

def test_i5_brake_error_is_one_sided_at_abs_points():
    """D2 (R31): where the lap playing the ideal had ABS (margin mask), the decel is
    capped by the tyre, so the map returns the pedal that capped decel implies and the
    recorded pedal exceeds it: a map pedal BELOW the recorded one is forgiven (error =
    max(pred - rec, 0)), one ABOVE it still counts. Elsewhere the normal signed error."""
    pred = np.array([50.0, 50.0, 50.0, 50.0])
    rec = np.array([60.0, 40.0, 60.0, 40.0])
    on_abs = np.array([True, True, False, False])
    e, one = R._brake_error(pred, rec, on_abs)
    assert e.tolist() == [0.0, 10.0, -10.0, 10.0]
    assert one.tolist() == [True, True, False, False]
    # no ABS anywhere: the plain signed error
    e, one = R._brake_error(pred, rec, np.zeros(4, bool))
    assert e.tolist() == [-10.0, 10.0, -10.0, 10.0] and not one.any()


def test_i5_abs_mask_uses_the_module_margin():
    """The ABS points are the module's margin mask (_abs_near, ABS_MARGIN_N), any ABS > 0."""
    from app import ideal_inputs as II
    a = np.zeros(40)
    a[20] = 0.2                                       # one short blip on the smoothed flag
    m = R._abs_points(a)
    w = II.ABS_MARGIN_N
    assert m[20 - w] and m[20 + w] and not m[20 - w - 1] and not m[20 + w + 1]


def test_i5_reports_the_one_sided_share():
    out = _inputs_rows_on_synthetic_laps()
    b = out["i5"]["brake"]
    assert "one_sided_share" in b and "one_sided_share_differ" in b
    assert 0.0 <= b["one_sided_share"] <= 1.0


@pytest.mark.parametrize("cls,lim", [("LMGT3", 4.5), ("LMP2", 4.5), ("Hypercar", 3.5)])
def test_i5_brake_limit_by_class(cls, lim):
    """D2: I5 brake 4.5 % pts for GT3 (any non-Hypercar class), 3.5 for Hypercar."""
    assert R._i5_limits(cls)["brake"] == lim


@pytest.mark.parametrize("rms,cls,ok", [(4.4, "LMGT3", True), (4.6, "LMGT3", False),
                                        (3.4, "Hypercar", True), (3.6, "Hypercar", False),
                                        (4.0, "Hypercar", False)])
def test_i5_brake_pass_on_the_class_limit(rms, cls, ok):
    st = R._i5_input_status("brake", {"rms_differ": rms, "applies": True}, R._i5_limits(cls), {})
    assert (st["status"] == "pass") is ok
    if not ok:
        assert st["status"] == "fail"                  # a measured number over its limit


def test_i1_and_i4_brake_limits_stay_35_for_every_class():
    from app import ideal_inputs as II
    assert R.I_LIMITS["i1"]["rms"] == 3.5 and II.LIMITS["brake"] == 3.5


class _M:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _maps(brake=None, throttle=None, steer=None, refused=None):
    from app import ideal_inputs as II
    return II.InputMaps(brake, throttle, steer, refused or {})


@pytest.mark.parametrize("r2,rms,status", [(0.80, 3.4, "pass"), (0.99, 3.4, "pass"), (0.99, 3.6, "fail"),
                                           (0.928, 3.20, "pass")])           # Imola 12/3
def test_i1_gates_on_rms_only_and_reports_r2(r2, rms, status):
    out = R._map_rows(_maps(brake=_M(r2=r2, rms_pct=rms)), False)["i1"]
    assert out["status"] == status and out["pass"] is (status == "pass")
    assert out["r2"] == r2 and out["r2_would_pass"] is (r2 >= 0.93)
    assert out["gated_on"] == "rms"


def test_i1_refused_or_thin_half_is_data_limited():
    out = R._map_rows(_maps(refused={"brake": "fewer than 400 braking samples"}), False)["i1"]
    assert out["status"] == "data_limited" and "fewer than 400" in out["data_limits"][0]
    out = R._map_rows(_maps(brake=_M(r2=None, rms_pct=None)), False)["i1"]
    assert out["status"] == "data_limited" and "too thin" in out["data_limits"][0]


@pytest.mark.parametrize("r2,rms,status", [
    (0.95, 9.0, "pass"), (0.90, 9.0, "pass"),
    (0.8996, 9.0, "data_limited"),                   # Barcelona 10/26 a: below by < 0.001
    (0.8985, 9.0, "fail"),                           # below by > 0.001
    (0.8996, 10.5, "fail"),                          # part RMS fails: no data limit
    (0.95, 10.5, "fail")])
def test_i2_r2_within_a_thousandth_is_data_limited_only_with_rms_passing(r2, rms, status):
    out = R._map_rows(_maps(throttle=_M(r2=r2, rms_pct_part=rms)), False)["i2"]
    assert out["status"] == status, out


@pytest.mark.parametrize("r2,status", [(0.70, "fail"), (0.8985, "fail"),
                                       (0.8995, "data_limited"), (0.95, "data_limited")])
def test_i2_measured_r2_without_part_rms_is_not_hidden(r2, status):
    """Fix round 2: score_throttle returns (r2, None) when the held-out half has too
    few part-throttle samples; a measured R2 below its limit (beyond the slack) is
    still fail, only a passing (or within-slack) R2 is a thin-half data limit."""
    out = R._map_rows(_maps(throttle=_M(r2=r2, rms_pct_part=None)), False)["i2"]
    assert out["status"] == status, out


def test_i2_refused_throttle_is_data_limited():
    out = R._map_rows(_maps(refused={"throttle": "throttle map: fewer than 5 coast samples"}), False)["i2"]
    assert out["status"] == "data_limited" and "coast" in out["data_limits"][0]


R2_REFUSAL = "steering map R2 0.912 < 0.95"


def test_i3_served_steering_refused_by_r2_is_a_fail():
    """R32: the app's (served, all-lap) steering map refused by its R2 gate is a
    measured number under its limit: fail, so I3 can fail."""
    out = R._map_rows(_maps(refused={"steer": R2_REFUSAL}), True)["i3"]
    assert out["status"] == "fail" and out["r2_measured"] == pytest.approx(0.912) and not out["data_limits"]
    sm = _M(r2_measured=0.97, r2_us=0.96, gate_lag_s=0.0, lag_s=0.1)
    assert R._map_rows(_maps(steer=sm), True)["i3"]["status"] == "pass"


@pytest.mark.parametrize("reason", [
    "no Yaw Rate in the recording (the steering map needs Steering Pos, Yaw Rate and Slip Angle)",
    "no laps to fit the steering map on",
    "no held-out steering R2: the odd laps have fewer than 200 steering samples or the even laps do not fit (3 odd samples)"])
def test_i3_other_steering_refusals_stay_data_limited(reason):
    out = R._map_rows(_maps(refused={"steer": reason}), True)["i3"]
    assert out["status"] == "data_limited" and out["data_limits"] == [reason]


def test_i5_steer_even_split_refused_by_r2_is_data_limited_only_with_served_map_fine():
    """R32: the report's even-lap (half split) steering map refused by R2 is a data
    limit while the served map is not refused; with the served map refused by R2 too,
    I5 steering is fail."""
    lims = R._i5_limits("LMGT3")
    r = {"rms_differ": None, "applies": True}
    ok = R._i5_input_status("steer", r, lims, {"steer": R2_REFUSAL}, served_refused={})
    assert ok["status"] == "data_limited"
    bad = R._i5_input_status("steer", r, lims, {"steer": R2_REFUSAL}, served_refused={"steer": R2_REFUSAL})
    assert bad["status"] == "fail" and not bad["data_limits"]
    # a missing channel stays a data limit even when the served map is refused for it
    miss = "no Slip Angle in the recording (the steering map needs Steering Pos, Yaw Rate and Slip Angle)"
    assert R._i5_input_status("steer", r, lims, {"steer": miss}, served_refused={"steer": miss})["status"] == "data_limited"


def test_i4_steer_with_the_served_map_refused_by_r2_is_a_fail():
    """R32: I4 uses the served map; its R2 refusal makes the steering row fail."""
    def lap(reason):
        rep = {"brake_rms": 2.0, "throttle_rms": 5.0, "steer_rms_pct_lock": None,
               "pass": {"brake": True, "throttle": True, "steer": False}, "refused": {"steer": reason}}
        return {"inputs": {"reproduce": rep}}
    out = R._i4([lap(R2_REFUSAL)], "LMGT3", True)
    assert out["steer"]["status"] == "fail" and out["status"] == "fail"
    out = R._i4([lap("no Yaw Rate in the recording")], "LMGT3", True)
    assert out["steer"]["status"] == "data_limited" and out["status"] == "data_limited"


def _i4_lap(brake_rms, brake_pass, reason=None):
    rep = {"brake_rms": brake_rms, "throttle_rms": 5.0, "steer_rms_pct_lock": 5.0,
           "pass": {"brake": brake_pass, "throttle": True, "steer": True},
           "refused": {"brake": reason} if reason else {}}
    return {"inputs": {"reproduce": rep}}


def test_i4_refusal_is_data_limited_measured_over_limit_fails():
    out = R._i4([_i4_lap(2.0, True), _i4_lap(None, False, "brake map refused: fewer than 400 samples")],
                "LMGT3", False)
    assert out["brake"]["status"] == "data_limited" and out["status"] == "data_limited"
    out = R._i4([_i4_lap(2.0, True), _i4_lap(3.9, False)], "LMGT3", False)
    assert out["brake"]["status"] == "fail" and out["status"] == "fail"
    out = R._i4([_i4_lap(2.0, True), _i4_lap(3.0, True)], "LMGT3", False)
    assert out["status"] == "pass"


def test_i5_refused_map_is_data_limited():
    st = R._i5_input_status("throttle", {"rms_differ": None, "applies": True}, R._i5_limits("Hypercar"),
                            {"throttle": "throttle map: fewer than 5 coast samples"})
    assert st["status"] == "data_limited" and "coast" in st["data_limits"][0]


def _rows(**status):
    """Minimal I1-I5 rows with the given status (default pass)."""
    out = {}
    for k in R.I_GATED:
        s = status.get(k, "pass")
        out[k] = {"status": s, "pass": s == "pass", "data_limits": ["why " + k] if s == "data_limited" else []}
    out["i5"]["excluded"] = None
    return out


@pytest.mark.parametrize("st,want", [({}, "pass"), ({"i2": "data_limited"}, "data_limited"),
                                     ({"i2": "data_limited", "i3": "data_limited"}, "data_limited"),
                                     ({"i2": "data_limited", "i4": "fail"}, "fail"), ({"i1": "fail"}, "fail")])
def test_gate_status_pass_data_limited_fail(st, want):
    g = R._gate(_rows(**st), gate_steer=True, has_steer=True)
    assert g["status"] == want and g["pass"] is (want == "pass")
    assert g["counts_against_ui"] is (want == "fail")
    if want == "data_limited":
        assert {d["row"] for d in g["data_limited"]} == set(st) and all(d["reasons"] for d in g["data_limited"])


def test_gate_skips_i3_when_steering_not_gated():
    g = R._gate(_rows(i3="fail"), gate_steer=False, has_steer=True)
    assert g["status"] == "pass" and "i3" in g["not_gated"]


def test_run_summary_counts_and_verdict():
    res = [{"inputs": {"gate": {"status": "pass"}}}, {"inputs": {"gate": {"status": "data_limited"}}},
           {"inputs": {"excluded": "2 qualifying laps (< 3)"}}]
    s = R.summarize_inputs(res)
    assert s["counts"] == {"pass": 1, "data_limited": 1, "fail": 0, "excluded_laps": 1, "excluded_fit_laps": 0,
                           "known_exception": 0, "no_result": 0}
    assert s["ui_gate_pass"] is True and s["provisional"] is None
    s = R.summarize_inputs(res + [{"inputs": {"gate": {"status": "fail"}}}])
    assert s["counts"]["fail"] == 1 and s["ui_gate_pass"] is False


def test_run_summary_is_provisional_with_a_missing_result():
    """Fix round 2 (minor 1): a file without a result (a crash) must not read as a
    UI-gate PASS: the verdict is provisional and ui_gate_pass is None."""
    s = R.summarize_inputs([{"inputs": {"gate": {"status": "pass"}}}, None])
    assert s["counts"]["no_result"] == 1 and s["ui_gate_pass"] is None
    assert s["provisional"] == "PROVISIONAL: 1 file(s) without a result"
    assert "PROVISIONAL" in R.summary_line(s) and "UI gate PASS" not in R.summary_line(s)
    s = R.summarize_inputs([{"inputs": {"gate": {"status": "fail"}}}, None])
    assert s["ui_gate_pass"] is False                    # a fail is a fail whatever is missing
    assert "UI gate PASS" in R.summary_line(R.summarize_inputs([{"inputs": {"gate": {"status": "pass"}}}]))


def test_e1_inputs_gate_reuses_the_ideal_lap_fit_lap_minimum():
    """E1 (user 12/4/2026): the same < 3 fit-lap rule as gate_row, one constant."""
    assert R.MIN_FIT_LAPS == 3
    assert R.gate_row("LMGT3", R.MIN_FIT_LAPS - 1, "medium")["row"] == "excluded_few_laps"
    assert R.gate_row("LMGT3", R.MIN_FIT_LAPS, "medium")["row"] == "main"


@pytest.mark.parametrize("st", [{}, {"i1": "fail"}, {"i2": "data_limited"}])
def test_e1_two_fit_laps_exclude_the_inputs_gate_whatever_the_rows(st):
    g = R._gate(_rows(**st), gate_steer=True, has_steer=True, n_fit_laps=2)
    assert g["status"] == "excluded" and g["excluded_reason"] == "2 fit laps (< 3)"
    assert g["pass"] is False and g["counts_against_ui"] is False
    # the rows are still evaluated and reported
    assert g["failed"] == [k for k, v in st.items() if v == "fail"]


@pytest.mark.parametrize("st,want", [({}, "pass"), ({"i1": "fail"}, "fail"), ({"i2": "data_limited"}, "data_limited")])
def test_e1_three_fit_laps_are_evaluated_as_before(st, want):
    g = R._gate(_rows(**st), gate_steer=True, has_steer=True, n_fit_laps=3)
    assert g["status"] == want and g["excluded_reason"] is None
    assert R._gate(_rows(**st), gate_steer=True, has_steer=True)["status"] == want   # no count: as before


def test_e1_inputs_rows_with_two_fit_laps_keep_their_rows_and_count_as_excluded():
    out = _inputs_rows_n_fit(2)
    assert out["gate"]["status"] == "excluded" and out["gate"]["excluded_reason"] == "2 fit laps (< 3)"
    assert all(k in out for k in ("i1", "i2", "i3", "i4", "i5", "i6", "i7", "i8"))
    s = R.summarize_inputs([{"pair": {"sim": "x.duckdb"}, "inputs": out}])
    assert s["counts"]["excluded_fit_laps"] == 1 and s["counts"]["excluded_laps"] == 0
    assert s["counts"]["pass"] == 0 and s["counts"]["fail"] == 0
    assert _inputs_rows_n_fit(3)["gate"]["status"] != "excluded"


def _inputs_rows_n_fit(n):
    from app.ideal_lap import analyse_lap
    from test_ideal_endpoint import FakeStore
    from test_ideal_inputs_line import SEED, fitted_maps
    from test_ideal_inputs_maps import N_PERFECT, synthetic_file
    car, raws, states = synthetic_file(SEED)
    maps = fitted_maps(SEED)
    info = FakeStore(car).info
    laps = [R.lap_inputs(analyse_lap(car, dict(info), raws[i], float(raws[i]["time"]), input_maps=maps,
                                     input_others=states[:N_PERFECT], car_class="LMGT3"), added_s=0.05)
            for i in (1, 3, 5)]
    return R.inputs_rows(car, "LMGT3", maps, maps, [states[i] for i in (1, 3, 5)], laps, fit_s=0.2, n_fit_laps=n)


BMW = "BMW_Hybrid_15_LM-2026-10-29T03_48_22Z.duckdb"


DAYTONA_FAILS = {"i4": ["steer"], "i5": ["steer"]}          # Daytona's real failures (v6 run)


def _inp(status, fails=None, fit=None):
    """An --inputs JSON block: gate `status`; `fails` = {row: [failing inputs]} (I1-I3: the
    row's own input), each listed input with status fail, the others pass."""
    fails = fails or {}
    out = {"gate": {"status": status, "failed": sorted(fails), "steer_gated": True}}
    for row in ("i4", "i5"):
        if row in fails:
            out[row] = {"status": "fail",
                        **{k: {"status": "fail" if k in fails[row] else "pass"} for k in ("brake", "throttle", "steer")}}
    for row in ("i1", "i2", "i3"):
        if row in fails:
            out[row] = {"status": "fail"}
    if fit is not None:
        out["n_laps"] = {"fit": fit}
    return out


def _res(name, status, fails=None, fit=None):
    if status == "fail" and fails is None:
        fails = DAYTONA_FAILS
    return {"pair": {"sim": name}, "inputs": _inp(status, fails, fit)}


def test_e2_known_exception_is_listed_once_in_the_tool():
    assert R.known_exception(BMW) is not None and "countersteer" in R.known_exception(BMW)
    assert R.known_exception("Porsche-2026-10-29T03_48_22Z.duckdb") is None
    # Important 2: the entry lists the rows and inputs it covers
    assert R.KNOWN_EXCEPTIONS["_15_LM-2026-10-29T03_48_22Z"]["rows"] == DAYTONA_FAILS


def test_e2_listed_file_failing_only_covered_rows_is_a_known_exception():
    s = R.summarize_inputs([_res(BMW, "fail", DAYTONA_FAILS), _res("a.duckdb", "pass")])
    assert s["counts"]["known_exception"] == 1 and s["counts"]["fail"] == 0 and s["ui_gate_pass"] is True
    s = R.summarize_inputs([_res(BMW, "fail", {"i4": ["steer"]})])          # a subset is covered too
    assert s["counts"]["known_exception"] == 1 and s["ui_gate_pass"] is True


@pytest.mark.parametrize("fails,uncovered", [
    ({"i1": ["brake"], "i4": ["steer"], "i5": ["steer"]}, "i1 brake"),
    ({"i4": ["steer", "brake"], "i5": ["steer"]}, "i4 brake"),
    ({"i5": ["throttle"]}, "i5 throttle")])
def test_e2_listed_file_with_an_uncovered_failure_fails(fails, uncovered):
    s = R.summarize_inputs([_res(BMW, "fail", fails), _res("a.duckdb", "pass")])
    assert s["counts"]["fail"] == 1 and s["counts"]["known_exception"] == 0 and s["ui_gate_pass"] is False
    assert s["known_exceptions"] == []
    line = R.summary_line(s)
    assert "UI gate FAIL" in line and uncovered in line and "not covered" in line


@pytest.mark.parametrize("row", ["i4", "i5"])
def test_e2_errored_steer_is_never_covered_by_a_known_exception(row):
    """R37: a crash in a covered row/input is a bug, not the accepted driving limit."""
    err = "steer map failed: ValueError: bad shape"
    res = _res(BMW, "fail", DAYTONA_FAILS)
    if row == "i4":
        res["inputs"]["i4"]["steer"]["errors"] = [err]
    else:
        res["inputs"]["i5"]["steer"]["error"] = err
    s = R.summarize_inputs([res, _res("a.duckdb", "pass")])
    assert s["counts"]["fail"] == 1 and s["counts"]["known_exception"] == 0 and s["ui_gate_pass"] is False
    line = R.summary_line(s)
    assert "UI gate FAIL" in line and f"{row} steer" in line and err in line
    assert R.known_exception_note(BMW, res["inputs"]).startswith("KNOWN EXCEPTION NOT COVERING")
    # the same rows failing on a measured number stay covered
    s = R.summarize_inputs([_res(BMW, "fail", DAYTONA_FAILS), _res("a.duckdb", "pass")])
    assert s["counts"]["known_exception"] == 1 and s["ui_gate_pass"] is True


def test_e2_errored_i3_is_never_covered():
    old = dict(R.KNOWN_EXCEPTIONS)
    try:
        R.KNOWN_EXCEPTIONS["_15_LM-2026-10-29T03_48_22Z"] = {"rows": {"i3": ["steer"]}, "reason": "test"}
        res = _res(BMW, "fail", {"i3": ["steer"]})
        assert R.summarize_inputs([res])["counts"]["known_exception"] == 1
        res["inputs"]["i3"]["error"] = "steer map failed: KeyError: 'x'"
        s = R.summarize_inputs([res])
        assert s["counts"]["fail"] == 1 and s["ui_gate_pass"] is False
    finally:
        R.KNOWN_EXCEPTIONS.clear()
        R.KNOWN_EXCEPTIONS.update(old)


def test_e2_fail_without_row_detail_is_not_covered():
    """A JSON whose failing rows cannot be read is not excused (nothing proves coverage)."""
    s = R.summarize_inputs([{"pair": {"sim": BMW}, "inputs": {"gate": {"status": "fail"}}}])
    assert s["counts"]["fail"] == 1 and s["ui_gate_pass"] is False


def test_e2_listed_fail_is_a_known_exception_and_the_verdict_passes():
    s = R.summarize_inputs([_res(BMW, "fail"), _res("a.duckdb", "pass"), _res("b.duckdb", "data_limited")])
    assert s["counts"]["known_exception"] == 1 and s["counts"]["fail"] == 0
    assert s["ui_gate_pass"] is True
    assert [k["file"] for k in s["known_exceptions"]] == [BMW]
    line = R.summary_line(s)
    assert "known_exception 1" in line and BMW in line and "UI gate PASS" in line


def test_e2_unlisted_fail_still_fails_the_verdict():
    s = R.summarize_inputs([_res(BMW, "fail"), _res("other.duckdb", "fail")])
    assert s["counts"]["fail"] == 1 and s["counts"]["known_exception"] == 1 and s["ui_gate_pass"] is False
    assert "UI gate FAIL" in R.summary_line(s)


def test_e2_listed_file_that_passes_says_the_exception_is_no_longer_needed():
    s = R.summarize_inputs([_res(BMW, "pass")])
    assert s["counts"]["pass"] == 1 and s["counts"]["known_exception"] == 0 and s["known_exceptions"] == []
    assert s["exceptions_not_needed"] == [BMW]
    assert "no longer needed" in R.summary_line(s) and BMW in R.summary_line(s)


def test_e2_file_line_prints_known_exception():
    assert R.known_exception_note(BMW, _inp("fail", DAYTONA_FAILS)).startswith("KNOWN EXCEPTION: ")
    assert "no longer needed" in R.known_exception_note(BMW, _inp("pass"))
    assert R.known_exception_note("other.duckdb", _inp("fail", DAYTONA_FAILS)) is None
    note = R.known_exception_note(BMW, _inp("fail", {"i1": ["brake"], "i4": ["steer"]}))
    assert note.startswith("KNOWN EXCEPTION NOT COVERING: i1 brake")


# Important 3 / cheap (a): the summary splits < 3 qualifying laps from E1 and lists the
# E1-excluded files that would fail
def test_summary_splits_excluded_and_lists_e1_files_that_would_fail():
    bar = "Porsche-_91-2026-10-18.duckdb"
    res = [{"pair": {"sim": "g.duckdb"}, "inputs": {"excluded": "2 qualifying laps (< 3)"}},
           {"pair": {"sim": bar}, "inputs": _inp("excluded", {"i1": ["brake"], "i2": ["throttle"]}, fit=2)},
           {"pair": {"sim": "v.duckdb"}, "inputs": _inp("excluded", fit=2)},
           _res("a.duckdb", "pass", fit=3)]
    s = R.summarize_inputs(res)
    assert s["counts"]["excluded_laps"] == 1 and s["counts"]["excluded_fit_laps"] == 2
    assert s["counts"]["pass"] == 1 and s["counts"]["fail"] == 0 and s["ui_gate_pass"] is True
    assert s["e1_would_fail"] == [{"file": bar, "rows": ["i1", "i2"]}]
    line = R.summary_line(s)
    assert "excluded_laps 1" in line and "excluded_fit_laps 2" in line
    assert f"E1-excluded files that would fail: {bar} (i1,i2)" in line


@pytest.mark.parametrize("fit,status,want", [(2, "fail", "excluded_fit_laps"), (2, "pass", "excluded_fit_laps"),
                                             (3, "fail", "fail"), (3, "pass", "pass")])
def test_summary_applies_e1_to_json_written_before_e1(fit, status, want):
    """A JSON from before Task 12 has no `excluded` gate status: its n_laps.fit decides."""
    s = R.summarize_inputs([{"pair": {"sim": "old.duckdb"}, "inputs": _inp(status, {"i1": ["brake"]}
                                                                          if status == "fail" else None, fit=fit)}])
    assert s["counts"][want] == 1
    if want == "excluded_fit_laps" and status == "fail":
        assert s["e1_would_fail"] == [{"file": "old.duckdb", "rows": ["i1"]}]


def test_i2_slack_message_shows_the_gap_not_a_rounded_r2():
    """Cheap (b): R2 0.89996 printed as "0.9000 below 0.9" hid the gap."""
    out = R._map_rows(_maps(throttle=_M(r2=0.89996, rms_pct_part=9.0)), False)["i2"]
    assert out["status"] == "data_limited" and "0.89996" in out["data_limits"][0]


# Important 1: a code exception is a bug (fail, reason shown), a genuine refusal a data limit
CRASH_B = "brake map failed: ValueError: bad shape"
CRASH_INPUTS = "ideal inputs failed: RuntimeError: maps broke"


def test_i1_map_exception_is_a_fail_with_the_reason_refusal_stays_data_limited():
    out = R._map_rows(_maps(refused={"brake": CRASH_B}), False)["i1"]
    assert out["status"] == "fail" and out["data_limits"] == [] and out["error"] == CRASH_B
    out = R._map_rows(_maps(refused={"brake": "fewer than 400 braking samples"}), False)["i1"]
    assert out["status"] == "data_limited" and out.get("error") is None


def test_i2_i3_map_exception_is_a_fail():
    out = R._map_rows(_maps(refused={"throttle": "throttle map failed: KeyError: 'x'",
                                     "steer": "steer map failed: KeyError: 'y'"}), True)
    assert out["i2"]["status"] == "fail" and out["i3"]["status"] == "fail"
    assert out["i3"]["error"].startswith("steer map failed")


@pytest.mark.parametrize("reason,status", [(CRASH_INPUTS, "fail"), (CRASH_B, "fail"),
                                           ("brake map refused: fewer than 400 samples", "data_limited")])
def test_i4_exception_is_a_fail_refusal_is_data_limited(reason, status):
    out = R._i4([_i4_lap(2.0, True), _i4_lap(None, False, reason)], "LMGT3", False)
    assert out["brake"]["status"] == status and out["status"] == status
    if status == "fail":
        assert out["brake"]["errors"] == [reason] and out["data_limits"] == []
    # the block-level reason (no per-input refusal), as analyse_lap gives it
    lap = {"inputs": {"reason": reason, "reproduce": None}}
    out = R._i4([lap], "LMGT3", False)
    assert out["brake"]["status"] == status and out["throttle"]["status"] == status


def test_i5_map_exception_is_a_fail():
    r = {"rms_differ": None, "applies": True}
    st = R._i5_input_status("brake", r, R._i5_limits("LMGT3"), {"brake": CRASH_B})
    assert st["status"] == "fail" and st["error"] == CRASH_B and st["data_limits"] == []


def test_gate_lists_the_errors_of_failing_rows():
    rows = _rows(i1="fail")
    rows["i1"]["error"] = CRASH_B
    g = R._gate(rows, gate_steer=True, has_steer=True)
    assert g["status"] == "fail" and g["errors"] == [{"row": "i1", "reasons": [CRASH_B]}]


def _i5_lap(abs_on: bool) -> dict:
    """One _another_lap_arrays-shaped lap: recorded brake 60, map pedal 50 (the map
    reads 10 pts low), steady speed, ABS on everywhere or nowhere."""
    n = 200
    return {"v": np.full(n, 40.0), "ld": np.arange(n) * 2.0, "brk": np.full(n, 60.0), "p_brk": np.full(n, 50.0),
            "thr": np.zeros(n), "p_thr": None, "steer": None, "p_steer": None, "mode": np.full(n, -1.0),
            "abs_pts": np.full(n, 1.0 if abs_on else 0.0)}


def test_i5_one_sided_uses_the_lap_playing_the_ideal_not_the_reference():
    """Fix round 2 (minor 3): A = lap i (the reference), B = lap j (playing the ideal).
    ABS on the reference only: no forgiveness; ABS on lap j only: forgiven. Swapping
    A and B in the code fails this test."""
    ref_abs = R._i5_pair(_i5_lap(True), _i5_lap(False), lock=None)
    e, one = ref_abs["brake"][0], ref_abs["brake"][2]
    assert not one.any() and np.allclose(e, -10.0)
    ideal_abs = R._i5_pair(_i5_lap(False), _i5_lap(True), lock=None)
    e, one = ideal_abs["brake"][0], ideal_abs["brake"][2]
    assert one.all() and np.allclose(e, 0.0)


def test_inputs_rows_carry_status_and_gate_status():
    out = _inputs_rows_on_synthetic_laps()
    for k in R.I_GATED:
        assert out[k]["status"] in ("pass", "data_limited", "fail"), (k, out[k])
    assert out["gate"]["status"] in ("pass", "data_limited", "fail")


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
