"""The solved laps for the coach (coach_solved.py) and their wiring into /analyze.

summarise_solved runs on synthetic ideal-lap / optimal-line responses; the /analyze
tests reuse test_analyze_v3's client (synthetic laps, stub LLM, temp profiles) and
replace solved_laps_for, so nothing is solved or read from data/.
"""
import json
import time

from app import coach, coach_solved as cs, main
from test_analyze_v3 import client, _post   # noqa: F401  (pytest fixture)


def _ideal_corner(n, gain, verdict="time_available", **kw):
    c = {"kind": "corner", "n": n, "name": f"T{n}", "s0": 100.0 * n, "s1": 100.0 * n + 80,
         "gain_s": gain, "gain_min_s": gain / 2, "verdict": verdict, "where": "mid" if verdict != "at_limit" else None,
         "binding": "traction", "vmin_ref_kmh": 80.04, "vmin_ideal_kmh": 83.6, "extrapolated": False}
    c.update(kw)
    return c


def _ideal(corners, **kw):
    d = {"status": "ok", "lap_time_s": 100.0,
         "ideal": {"time_s": 99.7, "gain_s": 0.3, "gain_min_s": 0.2, "gain_max_s": 0.41},
         "ceiling": {"time_s": 99.0, "gain_s": 1.0},
         "fit": {"confidence": "high", "notes": []},
         "corners": [{"kind": "straight", "n": None, "name": "straight", "gain_s": 0.5}] + corners,
         "inputs": {"status": "ok", "reproduce": {"refused": {}},
                    "corners": [{"n": c["n"], "name": c["name"], "lines": ["Brake 4 m later"]} for c in corners]},
         "public_check": "ok"}
    d.update(kw)
    return d


def _opt_corner(n, gain, unc=False, turn="right", **kw):
    c = {"n": n, "name": f"T{n}", "s0": 100.0 * n, "s1": 100.0 * n + 80, "turn": turn, "gain_s": gain,
         "gain_range_s": [-0.1 if unc else gain, gain + 0.05], "within_uncertainty": unc,
         "vmin_you_kmh": 80.0, "vmin_opt_kmh": 85.0,
         "turn_in": {"you": {"s": 10.0, "n": 2.0}, "opt": {"s": 10.0, "n": 2.0}},
         "apex": {"you": {"s": 50.0, "n": 4.0}, "opt": {"s": 60.0, "n": 2.0}},
         "exit": {"you": {"s": 90.0, "n": -3.0}, "opt": {"s": 90.0, "n": -3.2}},
         "edge_limited": False, "extrapolated": False}
    c.update(kw)
    return c


def _optimal(corners, **kw):
    d = {"status": "ok",
         "optimal": {"line_gain_s": 1.2345, "line_gain_range_s": [0.9, 1.2345], "converged": True,
                     "within_uncertainty": False, "model": "stage1"},
         "corners": corners,
         "inputs": {"corners": [{"n": c["n"], "name": c["name"],
                                 "brake_point_m": {"delta": 6.9},
                                 "throttle_on": {"delta_m": 4.9, "delta_s": 0.25},
                                 "full_throttle": {"delta_m": -27.7, "delta_s": -1.4}} for c in corners]},
         "public": {"pct_estimate": 101.33, "band_estimate": "Competitive"},
         "public_check": "ok", "t_est_s": 98.77, "confidence": "high",
         "notes": ["t_est_ideal_s is an estimate: ..."]}
    d.update(kw)
    return d


# ── summarise_solved ──────────────────────────────────────────────────────

def test_headlines_rounded_with_ranges_and_caveats():
    s = cs.summarise_solved({"ideal": _ideal([]), "optimal": _optimal([])})
    il, ol = s["ideal_lap"], s["optimal_line"]
    assert il["gain_s"] == 0.3 and il["gain_range_s"] == [0.2, 0.41] and il["confidence"] == "high"
    assert ol["line_gain_s"] == 1.23 and ol["line_gain_range_s"] == [0.9, 1.23]
    assert ol["vs_public_best"] == {"pct_estimate": 101.3, "band": "Competitive"}
    assert "notes" not in ol                       # the t_est_ideal note goes with the number it explains
    text = " ".join(s["caveats"])
    assert "same" in text.lower() or "YOUR line" in text
    assert "point-mass" in text and "uncertain" in text and "step-shaped" in text


def test_corners_merged_by_number_ordered_and_capped():
    ideal = [_ideal_corner(n, 0.05 + 0.01 * n) for n in range(1, 5)]
    opt = [_opt_corner(n, 0.1 * n) for n in range(1, 10)]
    s = cs.summarise_solved({"ideal": _ideal(ideal), "optimal": _optimal(opt)})
    rows = s["corners"]
    assert len(rows) == cs.MAX_CORNERS and s["corners_left_out"] == 9 - cs.MAX_CORNERS
    t1 = next(r for r in rows if r["n"] == 1)
    assert "ideal" in t1 and "optimal_line" in t1          # one row per corner, both parts
    # every corner with a firm ideal gain is kept although bigger line-only corners exist
    assert {1, 2, 3, 4} <= {r["n"] for r in rows}
    ranks = [r.get("ideal", {}).get("gain_s", 0) + r["optimal_line"]["gain_s"] for r in rows]
    assert ranks == sorted(ranks, reverse=True)
    assert t1["ideal"]["min_speed_kmh"] == {"you": 80, "ideal": 84}
    assert t1["ideal"]["change"] == ["Brake 4 m later"]


def test_line_and_input_words():
    s = cs.summarise_solved({"ideal": {"status": "error", "reason": "x"},
                             "optimal": _optimal([_opt_corner(3, 0.3)])})
    o = s["corners"][0]["optimal_line"]
    # right turn: n + is right = inside, so moving from n=4 to n=2 is 2 m wider
    assert o["line"] == "apex 10 m later, 2.0 m wider"
    assert o["inputs"] == "brake 7 m later; throttle on 5 m (0.2 s) later; full throttle 28 m (1.4 s) earlier"
    left = cs.summarise_solved({"optimal": _optimal([_opt_corner(3, 0.3, turn="left")])})
    assert "2.0 m tighter" in left["corners"][0]["optimal_line"]["line"]


def test_small_at_limit_and_uncertain_items_dropped_notable_ones_flagged():
    ideal = [_ideal_corner(1, 0.02), _ideal_corner(2, 0.04, verdict="at_limit"), _ideal_corner(3, 0.05)]
    opt = [_opt_corner(4, 0.1, unc=True), _opt_corner(5, 0.25, unc=True, extrapolated=True),
           _opt_corner(6, 0.02), _opt_corner(7, 0.2, edge_limited=True)]
    s = cs.summarise_solved({"ideal": _ideal(ideal), "optimal": _optimal(opt)})
    by_n = {r["n"]: r for r in s["corners"]}
    assert set(by_n) == {3, 5, 7}
    assert by_n[5]["optimal_line"]["flags"] == ["uncertain", "extrapolated"]
    assert by_n[7]["optimal_line"]["flags"] == ["edge_limited"]
    assert by_n[3]["ideal"]["where"] == "mid"


def test_repaired_corner_flagged():
    s = cs.summarise_solved({"optimal": _optimal([_opt_corner(4, 0.3, repaired=True), _opt_corner(5, 0.3)])})
    by_n = {r["n"]: r for r in s["corners"]}
    assert by_n[4]["optimal_line"]["flags"] == ["repaired"]
    assert "flags" not in by_n[5]["optimal_line"]
    assert '"repaired"' in coach.SYSTEM_PROMPT


def test_missing_parts_keep_status_and_reason():
    s = cs.summarise_solved({"ideal": {"status": "insufficient_data", "reason": "no fit for this car"},
                             "optimal": {"status": "not_computed", "reason": None, "command": "..."}})
    assert s["ideal_lap"] == {"status": "insufficient_data", "reason": "no fit for this car"}
    assert s["optimal_line"]["status"] == "not_computed" and "offline" in s["optimal_line"]["reason"]
    assert s["corners"] == [] and s["caveats"] == []
    assert cs.summarise_solved(None)["ideal_lap"]["status"] == "missing"


def test_warnings_passed_through():
    il = _ideal([], public_check="faster_than_public_best")
    il["fit"]["confidence"] = "low"
    ol = _optimal([], public_check="faster_than_public_best", confidence="low")
    s = cs.summarise_solved({"ideal": il, "optimal": ol})
    assert s["ideal_lap"]["confidence"] == "low" and "faster_than_public_best" in s["ideal_lap"]["warning"]
    assert s["optimal_line"]["confidence"] == "low" and "warning" in s["optimal_line"]


def test_line_words_wrap_across_start_finish():
    c = _opt_corner(1, 0.3, turn_in={"you": {"s": 995.0, "n": 2.0}, "opt": {"s": 5.0, "n": 2.0}},
                    apex={"you": {"s": 50.0, "n": 4.0}, "opt": {"s": 50.0, "n": 4.0}})
    o = cs.summarise_solved({"optimal": _optimal([c], corridor={"length_m": 1000.0})})
    assert o["corners"][0]["optimal_line"]["line"] == "turn-in 10 m later"
    assert cs._wrap(-990.0, 1000.0) == 10.0 and cs._wrap(990.0, 1000.0) == -10.0 and cs._wrap(7.0, None) == 7.0


def test_far_turn_in_exit_moves_dropped_apex_uses_apex_shift():
    # window 80 m -> moves over 40 m are another bend's point
    c = _opt_corner(1, 0.3, exit={"you": {"s": 90.0, "n": -3.0}, "opt": {"s": 215.0, "n": 0.0}},
                    turn_in={"you": {"s": 10.0, "n": 2.0}, "opt": {"s": 30.0, "n": 2.0}}, apex_shift_m=12.4)
    line = cs.summarise_solved({"optimal": _optimal([c])})["corners"][0]["optimal_line"]["line"]
    assert line == "turn-in 20 m later; apex 12 m later, 2.0 m wider"
    assert "exit" not in line


def test_unconverged_optimal_line_flags_no_range_and_keeps_the_note():
    opt = _optimal([_opt_corner(1, 0.3, gain_range_s=None), _opt_corner(2, 0.2)],
                   notes=["a", "b", "c", "the run did not converge: gains are upper bounds"])
    opt["optimal"].update(converged=False, line_gain_range_s=None)
    s = cs.summarise_solved({"optimal": opt})
    assert s["optimal_line"]["converged"] is False and "line_gain_range_s" not in s["optimal_line"]
    assert "converge" in s["optimal_line"]["notes"][0]
    rows = s["corners"]
    assert [r["n"] for r in rows] == [2, 1]                 # 0.3 halved ranks below a firm 0.2
    assert rows[1]["optimal_line"]["flags"] == ["no_range"] and "range_s" not in rows[1]["optimal_line"]
    # a small range-less gain is dropped like a small uncertain one
    s = cs.summarise_solved({"optimal": _optimal([_opt_corner(1, 0.1, gain_range_s=None)])})
    assert s["corners"] == []


def test_rows_carry_the_coach_corner_label_and_lap_distance():
    index = [[60, "Hairpin (1)"], [140, "Coca-Cola Corner (2)"], [175, "Esses (3, 4)"], [330, "Turn 4"]]
    ideal = _ideal([_ideal_corner(1, 0.08)])                # window 100-180, middle 140
    opt = _optimal([_opt_corner(3, 0.3, s0=330.0, s1=418.0,
                                apex={"you": {"s": 363.0, "n": 4.0}, "opt": {"s": 363.0, "n": 4.0}})],
                   lap_dist_scale=1.1)
    s = cs.summarise_solved({"ideal": ideal, "optimal": opt}, corner_index=index)
    by_n = {r["n"]: r for r in s["corners"]}
    assert by_n[1]["corner"] == "Coca-Cola Corner (2)" and by_n[1]["map_label"] == "T1"
    # optimal-only row: corridor s / lap_dist_scale -> lap distance 300-380, your apex at 330
    assert by_n[3]["at_m"] == [300, 380] and by_n[3]["corner"] == "Turn 4"
    # no index: the map's name stays, no map_label
    s = cs.summarise_solved({"ideal": ideal})
    assert s["corners"][0]["corner"] == "T1" and "map_label" not in s["corners"][0]


def test_low_confidence_flag_on_each_part():
    il = _ideal([_ideal_corner(1, 0.08)])
    il["fit"]["confidence"] = "low"
    s = cs.summarise_solved({"ideal": il, "optimal": _optimal([_opt_corner(1, 0.3)], confidence="low")})
    row = s["corners"][0]
    assert "low_confidence" in row["ideal"]["flags"] and "low_confidence" in row["optimal_line"]["flags"]


def test_summary_is_compact():
    ideal = [_ideal_corner(n, 0.1) for n in range(1, 15)]
    opt = [_opt_corner(n, 0.2) for n in range(1, 15)]
    s = cs.summarise_solved({"ideal": _ideal(ideal), "optimal": _optimal(opt)})
    assert len(json.dumps(s, separators=(",", ":"))) < 5000


# ── solved_laps_for ───────────────────────────────────────────────────────

def test_solved_laps_for_never_raises_and_time_bounds(tmp_path):
    def boom(*a):
        raise RuntimeError("store exploded")

    def slow(*a):
        time.sleep(0.6)
        return {"status": "ok"}

    t = time.time()
    r = cs.solved_laps_for(tmp_path / "x.duckdb", "sessions", 3, ideal_fn=boom, optimal_fn=slow,
                           optimal_timeout_s=0.2)
    assert time.time() - t < 0.5
    assert r["ideal"]["status"] == "error" and "store exploded" in r["ideal"]["reason"]
    assert r["optimal"]["status"] == "timeout"
    time.sleep(0.6)                                 # let the shared worker drain for the next tests


def test_ideal_first_then_optimal_with_its_own_timeout(tmp_path):
    log_ = []

    def ideal(*a):
        log_.append("ideal start")
        time.sleep(0.4)
        log_.append("ideal end")
        return {"status": "ok"}

    def optimal(*a):
        log_.append("optimal start")
        return {"status": "ok"}

    # the optimal timeout (0.3 s) is shorter than the ideal lap: it counts from the ideal lap's end
    r = cs.solved_laps_for(tmp_path / "y.duckdb", "sessions", 1, ideal_fn=ideal, optimal_fn=optimal,
                           optimal_timeout_s=0.3)
    assert log_ == ["ideal start", "ideal end", "optimal start"]
    assert r["ideal"]["status"] == "ok" and r["optimal"]["status"] == "ok"


def test_ideal_timeout_does_not_wait_for_the_optimal_line(tmp_path):
    def ideal(*a):
        time.sleep(0.5)
        return {"status": "ok"}

    t = time.time()
    r = cs.solved_laps_for(tmp_path / "z.duckdb", "sessions", 1, ideal_fn=ideal,
                           optimal_fn=lambda *a: {"status": "ok"}, ideal_timeout_s=0.1)
    assert time.time() - t < 0.4
    assert r["ideal"]["status"] == "timeout" and "waiting for the ideal lap" in r["optimal"]["reason"]
    time.sleep(0.6)


def test_repeated_calls_join_the_build_in_flight(tmp_path):
    import threading
    calls = []

    def ideal(*a):
        calls.append(a)
        time.sleep(0.4)
        return {"status": "ok"}

    def optimal(*a):
        return {"status": "ok"}

    res = []
    th = [threading.Thread(target=lambda: res.append(cs.solved_laps_for(
        tmp_path / "w.duckdb", "sessions", 2, ideal_fn=ideal, optimal_fn=optimal))) for _ in range(3)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert len(calls) == 1 and len(res) == 3 and all(r["ideal"]["status"] == "ok" for r in res)
    # once done, a new call builds again (the caches below decide whether that is cheap)
    cs.solved_laps_for(tmp_path / "w.duckdb", "sessions", 2, ideal_fn=ideal, optimal_fn=optimal)
    assert len(calls) == 2


def test_ideal_timeout_cancels_the_queued_optimal_job_and_rejoin_requeues_it(tmp_path):
    import threading
    gate, opt_calls = threading.Event(), []

    def ideal(*a):
        gate.wait(2.0)
        return {"status": "ok"}

    def optimal(*a):
        opt_calls.append(a)
        return {"status": "ok"}

    r = cs.solved_laps_for(tmp_path / "c.duckdb", "sessions", 1, ideal_fn=ideal, optimal_fn=optimal,
                           ideal_timeout_s=0.1)
    assert r["ideal"]["status"] == "timeout"
    key = ("sessions", "c.duckdb", 1, ideal, optimal)
    assert cs._INFLIGHT[key][1].cancelled()           # dropped, the ideal lap still runs
    # the next Analyze joins the ideal lap and queues the optimal line again
    th = threading.Thread(target=lambda: res.append(cs.solved_laps_for(
        tmp_path / "c.duckdb", "sessions", 1, ideal_fn=ideal, optimal_fn=optimal)))
    res = []
    th.start()
    time.sleep(0.1)
    gate.set()
    th.join(3.0)
    assert res and res[0]["ideal"]["status"] == "ok" and res[0]["optimal"]["status"] == "ok"
    assert len(opt_calls) == 1
    time.sleep(0.05)
    assert key not in cs._INFLIGHT


def test_more_than_max_inflight_laps_report_busy(tmp_path):
    import threading
    gate = threading.Event()

    def ideal(*a):
        gate.wait(2.0)
        return {"status": "ok"}

    def optimal(*a):
        return {"status": "ok"}

    try:
        for lap in range(cs.MAX_INFLIGHT):
            r = cs.solved_laps_for(tmp_path / "b.duckdb", "sessions", lap, ideal_fn=ideal, optimal_fn=optimal,
                                   ideal_timeout_s=0.05)
            assert r["ideal"]["status"] == "timeout"
        r = cs.solved_laps_for(tmp_path / "b.duckdb", "sessions", 99, ideal_fn=ideal, optimal_fn=optimal)
        assert r["ideal"]["status"] == "busy" and r["optimal"]["status"] == "busy"
        assert "computing" in r["ideal"]["reason"]
    finally:
        gate.set()
    time.sleep(0.2)
    assert not cs._INFLIGHT                          # drained: a new lap is accepted again
    r = cs.solved_laps_for(tmp_path / "b.duckdb", "sessions", 99, ideal_fn=ideal, optimal_fn=optimal)
    assert r["ideal"]["status"] == "ok"


def test_solved_laps_for_passes_file_name_and_lap(tmp_path):
    seen = []
    r = cs.solved_laps_for(tmp_path / "x.duckdb", "reference", 7,
                           ideal_fn=lambda *a: seen.append(a) or {"status": "ok"},
                           optimal_fn=lambda *a: {"status": "not_computed"})
    assert seen == [("reference", "x.duckdb", 7)]
    assert r["optimal"]["status"] == "not_computed"


# ── /analyze ──────────────────────────────────────────────────────────────

def _stub_solved(monkeypatch, fn):
    calls = []

    def stub(path, source, lap_number, **kw):
        calls.append((path.name, source, lap_number))
        return fn()
    monkeypatch.setattr(main, "solved_laps_for", stub)
    return calls


def _capture_prompt(monkeypatch):
    seen = {}

    async def fake_llm(report, baselines, **kw):
        seen["prompt"] = coach.build_user_prompt(report, baselines)
        return "coach text"
    monkeypatch.setattr(main, "get_coaching_analysis", fake_llm)
    return seen


def test_analyze_puts_solved_laps_in_the_prompt(client, monkeypatch):
    calls = _stub_solved(monkeypatch, lambda: {"ideal": _ideal([_ideal_corner(2, 0.08)]),
                                               "optimal": _optimal([_opt_corner(2, 0.3)])})
    seen = _capture_prompt(monkeypatch)
    r = _post(client, lap=1)
    assert r.status_code == 200, r.text
    assert calls == [(client.session.name, "sessions", 1)]
    sl = r.json()["grip_report"]["solved_laps"]
    assert sl["corners"][0]["n"] == 2
    assert '"solved_laps"' in seen["prompt"] and "apex 10 m later" in seen["prompt"]
    # the follow-up session carries it
    sid = r.json()["session_id"]
    assert "solved_laps" in main._analysis_sessions[sid]["grip_report"]


def test_analyze_works_when_both_parts_are_missing(client, monkeypatch):
    _stub_solved(monkeypatch, lambda: {"ideal": {"status": "insufficient_data", "reason": "no fit"},
                                       "optimal": {"status": "not_computed"}})
    seen = _capture_prompt(monkeypatch)
    r = _post(client)
    assert r.status_code == 200, r.text
    sl = r.json()["grip_report"]["solved_laps"]
    assert sl["ideal_lap"]["reason"] == "no fit" and sl["corners"] == []
    assert r.json()["analysis"] == "coach text" and "no fit" in seen["prompt"]


def test_analyze_survives_a_failing_solver(client, monkeypatch, caplog):
    def boom():
        raise RuntimeError("solver exploded")
    _stub_solved(monkeypatch, boom)
    r = _post(client)
    assert r.status_code == 200, r.text
    assert "solved_laps" not in r.json()["grip_report"]
    assert "solver exploded" in caplog.text


def test_analyze_flag_off_skips_solved_laps(client, monkeypatch):
    calls = _stub_solved(monkeypatch, lambda: {"ideal": _ideal([]), "optimal": _optimal([])})
    r = client.post("/analyze", json={"file": client.session.name, "source": "sessions", "lap_number": 1,
                                      "include_solved": False})
    assert r.status_code == 200, r.text
    assert calls == [] and "solved_laps" not in r.json()["grip_report"]


def test_analyze_builds_the_ideal_lap_once_on_a_cold_cache(client, monkeypatch):
    """The real route functions; build_ideal_lap is a slow fake with a cache, and the
    optimal line builds the ideal lap itself as optimal_line_api does: run at the same
    time, both would miss the cache and build it twice."""
    from app import ideal_lap, optimal_line_api
    builds, cache = [], {}

    def fake_build(path, lap_number, store=None, points=None, source=None):
        k = (str(path), lap_number)
        if k not in cache:
            builds.append(k)
            time.sleep(0.3)
            cache[k] = {"status": "insufficient_data", "reason": "fake"}
        return cache[k]

    def fake_optimal(path, lap_number, store, tm, source=None, ideal_points=None):
        ideal_lap.build_ideal_lap(path, lap_number, store=store, points=ideal_points, source=source)
        return {"status": "not_computed", "reason": None}

    monkeypatch.setattr(ideal_lap, "build_ideal_lap", fake_build)
    monkeypatch.setattr(optimal_line_api, "build_optimal_line", fake_optimal)
    monkeypatch.setattr(main, "_ideal_store", lambda: None)
    r = _post(client, lap=1)
    assert r.status_code == 200, r.text
    assert len(builds) == 1
    sl = r.json()["grip_report"]["solved_laps"]
    assert sl["ideal_lap"]["status"] == "insufficient_data" and sl["optimal_line"]["status"] == "not_computed"


def test_system_prompt_explains_solved_laps():
    p = coach.SYSTEM_PROMPT
    assert "On solved_laps" in p and "step-shaped" in p and "never firm advice" in p
    assert "solved_laps gain for that corner" in p
    assert "no_range" in p and "converged is false" in p
    assert "When there is no solved_laps field at all" in p
