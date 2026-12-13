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
        time.sleep(2)
        return {"status": "ok"}

    t = time.time()
    r = cs.solved_laps_for(tmp_path / "x.duckdb", "sessions", 3, ideal_fn=boom, optimal_fn=slow,
                           optimal_timeout_s=0.2)
    assert time.time() - t < 1.5
    assert r["ideal"]["status"] == "error" and "store exploded" in r["ideal"]["reason"]
    assert r["optimal"]["status"] == "timeout"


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


def test_system_prompt_explains_solved_laps():
    p = coach.SYSTEM_PROMPT
    assert "On solved_laps" in p and "step-shaped" in p and "never firm advice" in p
    assert "solved_laps gain for that corner" in p
