"""Per-corner events, lines and steering corrections (design
2026-11-24-ideal-inputs-1lite §4, §2.3, §5 corners[]).

Synthetic corners on a 2 m grid: pedals are linear ramps, so the threshold
crossings (interpolated between grid points) sit at known distances and a
shift of 3 / 4 / 5 m is exact, not rounded to the grid."""
import json

import numpy as np
import pytest

from app import ideal_inputs as I
from app.ideal_lap import _window_mask

L = 1000.0
# 0.5 m grid: a ramp's kink then never sits between the two grid points of a
# crossing (on 2 m it can, and the interpolated crossing moves by up to ~0.5 m,
# a fixture artifact). The threshold tests also run on the app's 2 m grid (LD2).
DS = 0.5
LD = np.arange(0.0, L, DS)
LD2 = np.arange(0.0, L, 2.0)


def ramp(x0, x1, y0, y1, ld=LD):
    """Linear y0 -> y1 between x0 and x1, held outside (pedal ramps)."""
    return np.interp(ld, [x0, x1], [y0, y1])


def pedals(bp=320.0, peak=80.0, rel=400.0, thr0=410.0, ld=LD, L=L):
    """Brake 0 -> peak over 10 m from bp, held, back to 0 over 10 m ending at
    rel; throttle 0 -> 100 over 40 m from thr0, on the distances `ld`.
    brake point (first >= 10 %) = bp + 10 * 10 / peak; release (last >= 5 %)
    = rel - 10 * 5 / peak; pick-up (first >= 20 %) = thr0 + 8; flat = thr0 + 38."""
    brk = np.minimum(ramp(bp, bp + 10, 0, peak, ld), ramp(rel - 10, rel, peak, 0, ld))
    thr = ramp(thr0, thr0 + 40, 0, 100, ld)
    return brk, thr


def speed(vmin_at=400.0, vmin=30.0, flat_to=440.0, ld=LD):
    """60 m/s at 300 down to vmin at vmin_at, flat to flat_to, up to 60 at 500."""
    return np.interp(ld, [0, 300, vmin_at, flat_to, 500, L], [60, 60, vmin, vmin, 60, 60])


def mode_of(brk, thr):
    return np.where(brk > 0, -1, np.where(thr > 0, 1, 0))


def corner(where="entry", n=1, s0=300.0, s1=500.0, gain=0.25):
    return {"kind": "corner", "n": n, "name": f"T{n}", "s0": s0, "s1": s1, "gain_s": gain, "where": where}


def run(you_kw=None, ideal_kw=None, where="entry", v_ref=None, v_i=None, corr=None, corners=None,
        ideal_mode=None, ld=LD, L=L):
    yb, yt = pedals(**(you_kw or {}), ld=ld)
    ib, it = pedals(**(ideal_kw or {}), ld=ld)
    v_ref = speed(ld=ld) if v_ref is None else v_ref
    v_i = speed(ld=ld) if v_i is None else v_i
    you = {"brk_ref": yb, "thr_ref": yt}
    ideal = {"brk": ib, "thr": it, "mode": mode_of(ib, it) if ideal_mode is None else ideal_mode}
    rows = I.corner_events(ld, L, corners or [corner(where)], you, ideal, v_ref, v_i, corr or {}, _window_mask)
    json.dumps(rows, allow_nan=False)            # never NaN in the output
    return rows


# ── brake ──────────────────────────────────────────────────────────────────

def test_brake_8_m_later_gives_the_line():
    row = run(ideal_kw={"bp": 328.0})[0]
    assert row["brake_point_m"]["delta"] == pytest.approx(8, abs=0.5)
    assert row["brake_point_m"]["you"] == pytest.approx(320 + 10 * 10 / 80, abs=0.05)
    assert row["lines"][0].startswith("Brake 8 m later")
    assert row["gain_s"] == 0.25 and row["n"] == 1


@pytest.mark.parametrize("ld", [LD, LD2], ids=["0.5m", "2m"])
def test_3_m_gives_no_line(ld):
    row = run(ideal_kw={"bp": 323.0}, v_ref=speed(ld=ld), v_i=speed(ld=ld), ld=ld)[0]
    assert row["brake_point_m"]["delta"] == pytest.approx(3, abs=0.05)
    assert not any(s.startswith("Brake") for s in row["lines"])


@pytest.mark.parametrize("ld", [LD, LD2], ids=["0.5m", "2m"])
@pytest.mark.parametrize("d", [4.0, 5.0])
def test_4_and_5_m_give_the_line(d, ld):
    row = run(ideal_kw={"bp": 320.0 + d}, v_ref=speed(ld=ld), v_i=speed(ld=ld), ld=ld)[0]
    assert row["brake_point_m"]["delta"] == pytest.approx(d, abs=0.05)
    assert row["lines"] == [f"Brake {d:.0f} m later"]


def test_brake_earlier_less_pressure_release_later():
    # ideal: brake 6 m earlier, peak 65 instead of 80 (15 % less), release 6 m
    # earlier (release = rel - 50 / peak, before the minimum at 400 m; yours 399.375)
    rel_i = 399.375 - 6 + 50 / 65
    row = run(ideal_kw={"bp": 314.0 + (100 / 80 - 100 / 65), "peak": 65.0, "rel": rel_i})[0]
    assert row["brake_peak_pct"]["delta"] == pytest.approx(-15, abs=0.01)
    assert row["release_m"]["you"] == pytest.approx(399.375, abs=0.01)
    assert row["release_m"]["delta"] == pytest.approx(-6, abs=0.05)
    assert row["lines"][0] == "Brake 6 m earlier, 15 % less pressure, release 6 m earlier"


def test_release_counts_only_before_the_minimum():
    # brake held to 420 m, past the minimum at 400 m: the release is the minimum itself
    row = run(you_kw={"rel": 420.0})[0]
    assert row["release_m"]["you"] == pytest.approx(400.0, abs=0.01)


def test_pressure_and_release_below_threshold_have_no_clause():
    # 4 % more pressure (< 5) and release 5 m earlier (< 6): only the point clause
    rel_i = 399.375 - 5 + 50 / 84
    row = run(ideal_kw={"bp": 330.0 + (100 / 80 - 100 / 84), "peak": 84.0, "rel": rel_i})[0]
    assert row["brake_peak_pct"]["delta"] == pytest.approx(4, abs=0.01)
    assert row["release_m"]["delta"] == pytest.approx(-5, abs=0.05)
    assert row["lines"] == ["Brake 10 m later"]


def test_missing_ideal_brake_is_none_not_nan():
    yb, yt = pedals()
    ib, it = pedals()
    rows = I.corner_events(LD, L, [corner()], {"brk_ref": yb, "thr_ref": yt},
                           {"brk": None, "thr": it, "mode": mode_of(np.zeros_like(it), it)},
                           speed(), speed(), {}, _window_mask)
    json.dumps(rows, allow_nan=False)
    r = rows[0]
    assert r["brake_point_m"]["ideal"] is None and r["brake_point_m"]["delta"] is None
    assert r["brake_point_m"]["you"] is not None
    assert r["release_m"]["delta"] is None and r["brake_peak_pct"]["delta"] is None


# ── brake point before the window (final review Important 1, ruling R30) ───

def test_brake_point_before_the_window_walks_back():
    # both brake from 220 m (80 m before s0 = 300), the ideal 8 m later; both
    # are at peak at s0. PREVIOUSLY both points read s0 and the delta 0.
    row = run(you_kw={"bp": 220.0}, ideal_kw={"bp": 228.0})[0]
    bp = row["brake_point_m"]
    assert bp["delta"] == pytest.approx(8, abs=0.05)
    assert bp["you"] == pytest.approx(220 + 10 * 10 / 80, abs=0.05)
    assert bp["ideal"] == pytest.approx(228 + 10 * 10 / 80, abs=0.05)
    assert row["lines"][0].startswith("Brake 8 m later")


def test_brake_point_walk_back_only_for_the_side_braking_at_s0():
    # you from 220 m (before the window), the ideal from 310 m (inside it)
    row = run(you_kw={"bp": 220.0}, ideal_kw={"bp": 310.0})[0]
    assert row["brake_point_m"]["you"] == pytest.approx(221.25, abs=0.05)
    assert row["brake_point_m"]["ideal"] == pytest.approx(311.25, abs=0.05)
    assert row["brake_point_m"]["delta"] == pytest.approx(90, abs=0.05)


def test_brake_point_walk_back_stops_at_the_previous_corner():
    # previous corner 100..250; braking from 200 m would cross its s1 = 250:
    # the walk-back stops there, both points read 250 (no line from the cut)
    c1, c2 = corner("mid", n=1, s0=100.0, s1=250.0), corner("entry", n=2, s0=300.0, s1=500.0)
    rows = run(you_kw={"bp": 200.0}, ideal_kw={"bp": 205.0}, corners=[c2, c1])     # unordered on purpose
    r2 = next(r for r in rows if r["n"] == 2)
    assert r2["brake_point_m"]["you"] == pytest.approx(250.0, abs=1.0)
    assert r2["brake_point_m"]["ideal"] == pytest.approx(250.0, abs=1.0)
    # the side that started braking after s1 = 250 keeps its own point
    rows = run(you_kw={"bp": 200.0}, ideal_kw={"bp": 260.0}, corners=[c1, c2])
    r2 = next(r for r in rows if r["n"] == 2)
    assert r2["brake_point_m"]["you"] == pytest.approx(250.0, abs=1.0)
    assert r2["brake_point_m"]["ideal"] == pytest.approx(261.25, abs=0.05)


def test_brake_point_walk_back_across_the_line():
    # window 20..200 just after the line; braking from 960 m (60 m before s0,
    # across the line), the ideal 6 m later. The previous corner (the last of
    # the lap, 700..900) ends before.
    yb = np.minimum(ramp(0, 10, 0, 80, (LD - 960.0) % L), ramp(130, 140, 80, 0, (LD - 960.0) % L))
    ib = np.minimum(ramp(0, 10, 0, 80, (LD - 966.0) % L), ramp(124, 134, 80, 0, (LD - 966.0) % L))
    thr = ramp(150, 190, 0, 100)
    v = np.interp(LD, [0, 100, 140, 300, L], [50, 30, 30, 60, 50])
    corners = [corner("entry", n=1, s0=20.0, s1=200.0), corner("mid", n=2, s0=700.0, s1=900.0)]
    rows = I.corner_events(LD, L, corners, {"brk_ref": yb, "thr_ref": thr},
                           {"brk": ib, "thr": thr, "mode": mode_of(ib, thr)}, v, v, {}, _window_mask)
    json.dumps(rows, allow_nan=False)
    r = next(r for r in rows if r["n"] == 1)
    assert r["brake_point_m"]["you"] == pytest.approx(961.25, abs=0.05)
    assert r["brake_point_m"]["ideal"] == pytest.approx(967.25, abs=0.05)
    assert r["brake_point_m"]["delta"] == pytest.approx(6, abs=0.05)
    assert r["lines"][0] == "Brake 6 m later"


# ── throttle ───────────────────────────────────────────────────────────────

def test_throttle_line_in_seconds():
    # v_i = 30 m/s at the pick-up: 6 m earlier = 0.2 s earlier
    row = run(where="exit", ideal_kw={"thr0": 404.0})[0]
    t = row["throttle_on"]
    assert t["delta_m"] == pytest.approx(-6, abs=0.05)
    assert t["delta_s"] == pytest.approx(-0.2, abs=0.005)
    assert t["you_m"] == pytest.approx(418, abs=0.05)
    assert row["lines"][0].startswith("Throttle 0.2 s earlier")
    # flat 6 m earlier too (>= 5 m)
    assert row["lines"][0] == "Throttle 0.2 s earlier, flat 6 m earlier"


def test_throttle_below_both_thresholds_gives_no_line():
    # 2.4 m (< 5 m) = 0.08 s (< 0.10 s) earlier
    row = run(where="exit", ideal_kw={"thr0": 407.6})[0]
    assert row["throttle_on"]["delta_s"] == pytest.approx(-0.08, abs=0.005)
    assert row["lines"] == []


def test_throttle_seconds_threshold_alone_is_enough():
    # 4.8 m (< 5 m) at 30 m/s = 0.16 s (>= 0.10 s): "0.10 s or 5 m" (§4), so
    # both clauses show although neither moved 5 m
    row = run(where="exit", ideal_kw={"thr0": 405.2})[0]
    assert row["throttle_on"]["delta_m"] == pytest.approx(-4.8, abs=0.05)
    assert row["full_throttle"]["delta_m"] == pytest.approx(-4.8, abs=0.05)
    assert row["lines"] == ["Throttle 0.2 s earlier, flat 5 m earlier"]


def test_never_full_throttle_is_none():
    yb, _ = pedals()
    yt = np.minimum(ramp(410, 450, 0, 100), 80.0)        # you never reach 95 %
    ib, it = pedals()
    rows = I.corner_events(LD, L, [corner("exit")], {"brk_ref": yb, "thr_ref": yt},
                           {"brk": ib, "thr": it, "mode": mode_of(ib, it)}, speed(), speed(), {}, _window_mask)
    json.dumps(rows, allow_nan=False)
    f = rows[0]["full_throttle"]
    assert f["you_m"] is None and f["delta_m"] is None and f["delta_s"] is None
    assert f["ideal_m"] == pytest.approx(448, abs=0.05)


# ── apex, ordering ─────────────────────────────────────────────────────────

def apex_case(where, v_i=None):
    """You still brake at the ideal's minimum (rel 420 > 400), the ideal drives
    there (its mode 1 at 400); the ideal also brakes 8 m later and picks up
    0.2 s earlier."""
    ib, it = pedals(bp=328.0, rel=398.0, thr0=396.0)
    mode = mode_of(np.where(LD >= 396, 0.0, ib), it)
    assert mode[int(400 / DS)] == 1
    return run(where=where, you_kw={"rel": 420.0, "thr0": 422.0}, ideal_kw={"bp": 328.0, "rel": 398.0, "thr0": 396.0},
               ideal_mode=mode, v_i=v_i)[0]


APEX = "Hold more speed at the apex: less brake, earlier part throttle"


def test_apex_line_mid_first():
    row = apex_case("mid")
    assert len(row["lines"]) == 2                      # three candidates, two kept
    assert row["lines"][0] == APEX


def test_no_apex_line_when_you_drive_at_the_minimum():
    # the ideal drives at its minimum (400 m), but you are off the brake there
    # (brake 0 at 400): only "yours is brake" is missing, so no apex line
    ib, it = pedals(bp=328.0)
    mode = mode_of(ib, it)
    mode[int(400 / DS)] = 1
    row = run(where="mid", ideal_kw={"bp": 328.0}, ideal_mode=mode)[0]
    assert row["lines"] and APEX not in row["lines"]
    # the same with you still braking there gives it (the check can fail)
    row = run(where="mid", you_kw={"rel": 420.0}, ideal_kw={"bp": 328.0}, ideal_mode=mode)[0]
    assert row["lines"][0] == APEX
    # you brake there but the ideal coasts (mode 0) or brakes (-1): no apex line
    for m_at in (0, -1):
        mode2 = mode.copy()
        mode2[int(400 / DS)] = m_at
        row = run(where="mid", you_kw={"rel": 420.0}, ideal_kw={"bp": 328.0}, ideal_mode=mode2)[0]
        assert row["lines"] and APEX not in row["lines"]


def test_entry_puts_brake_first_exit_puts_throttle_first():
    assert apex_case("entry")["lines"][0].startswith("Brake 8 m later")
    assert apex_case("exit")["lines"][0].startswith("Throttle")


def test_at_most_two_lines_largest_first():
    # where None: larger time effect first. The ideal is faster only after the
    # minimum (exit) -> the throttle line leads; then the next-largest.
    v_ref = speed()
    v_i = np.where(LD > 400, v_ref + 5.0, v_ref)
    row = apex_case(None, v_i=v_i)
    assert len(row["lines"]) == 2
    assert row["lines"][0].startswith("Throttle")
    # faster only before the minimum -> the brake line leads
    v_i2 = np.where((LD >= 300) & (LD < 380), v_ref + 5.0, v_ref)
    row2 = apex_case(None, v_i=v_i2)
    assert row2["lines"][0].startswith("Brake")


# ── across the line ────────────────────────────────────────────────────────

def test_corner_across_the_line():
    # window L-60 .. 80; you brake at 960 (point 961.25), the ideal 6 m later;
    # throttle 0.2 s earlier at v 30 m/s around the minimum at 10 m.
    rel = lambda x: (x - 940.0) % L   # noqa: E731
    p = rel(LD)                          # positions along the window, monotone through the line
    yb, yt = pedals(bp=20.0, rel=80.0, thr0=90.0, ld=p)
    ib, it = pedals(bp=26.0, rel=80.0, thr0=84.0, ld=p)
    v = np.interp(p, [0, 80, 110, 140], [60, 30, 30, 60])
    rows = I.corner_events(LD, L, [corner("entry", s0=L - 60, s1=80.0)], {"brk_ref": yb, "thr_ref": yt},
                           {"brk": ib, "thr": it, "mode": mode_of(ib, it)}, v, v, {}, _window_mask)
    json.dumps(rows, allow_nan=False)
    r = rows[0]
    for key in ("brake_point_m", "release_m"):
        assert r[key]["delta"] is not None and abs(r[key]["delta"]) < 50
    assert r["brake_point_m"]["delta"] == pytest.approx(6, abs=0.05)
    assert r["brake_point_m"]["you"] == pytest.approx(961.25, abs=0.05)
    assert r["throttle_on"]["delta_m"] == pytest.approx(-6, abs=0.05)
    assert r["throttle_on"]["you_m"] == pytest.approx((940 + 98) % L, abs=0.05)
    assert r["lines"][0] == "Brake 6 m later"


# ── steering corrections (§2.3) ────────────────────────────────────────────

def lap_steer(noise, seed=0, n=1000):
    """50 Hz lap of 1000 m at 50 m/s (20 s, 1 m per sample): a slow sweep plus
    fast corrections."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 50.0
    ld = (t * 50.0) % L
    steer = 0.3 * np.sin(2 * np.pi * t / 20) + noise * rng.standard_normal(n)
    return steer, ld


def test_corrections_rms_grows_with_corrections():
    lo = I.corrections_rms(*lap_steer(0.005), 300, 500, L, 1.0, _window_mask)
    hi = I.corrections_rms(*lap_steer(0.05), 300, 500, L, 1.0, _window_mask)
    assert lo is not None and hi is not None
    assert hi > 3 * lo
    assert 0 < lo < 1.0                        # % of lock: 0.005 noise, a fraction of a %


def test_corrections_rms_none_cases():
    steer, ld = lap_steer(0.02)
    # window of 12 m at 50 m/s = 12 samples -> a number; 8 m -> 8 samples -> None
    assert I.corrections_rms(steer, ld, 300, 312, L, 1.0, _window_mask) is not None
    assert I.corrections_rms(steer, ld, 300, 307.5, L, 1.0, _window_mask) is None
    assert I.corrections_rms(steer, np.full_like(ld, np.nan), 300, 500, L, 1.0, _window_mask) is None
    assert I.corrections_rms(steer, ld, 300, 500, L, 0.0, _window_mask) is None
    # NaN steering inside the window: the rest still counts, never NaN
    s2 = steer.copy()
    s2[(ld > 350) & (ld < 360)] = np.nan
    r = I.corrections_rms(s2, ld, 300, 500, L, 1.0, _window_mask)
    assert r is not None and np.isfinite(r)


def test_corrections_without_other_laps():
    row = run(corr={1: (2.0, [])})[0]
    assert row["corrections"] == {"you": 2.0, "laps_median": None, "flagged": False}
    row = run(corr={})[0]                      # no value for this corner at all
    assert row["corrections"] == {"you": None, "laps_median": None, "flagged": False}


def test_corrections_flagged_in_worst_20pct():
    others = [1.0, 1.1, 1.2, 1.3, 1.4]
    row = run(corr={1: (2.0, others)})[0]
    assert row["corrections"]["flagged"] is True
    assert row["corrections"]["laps_median"] == pytest.approx(1.2)
    assert row["lines"] == ["More steering corrections than on your other laps here"]
    # below the 0.8 quantile (1.32): not flagged, no line
    row = run(corr={1: (1.25, others)})[0]
    assert row["corrections"]["flagged"] is False and row["lines"] == []


def test_straight_rows_are_skipped():
    rows = run(corners=[{"kind": "straight", "n": None, "s0": 0.0, "s1": 290.0, "gain_s": 0.0},
                        corner("entry")])
    assert [r["n"] for r in rows] == [1]


# ── UI wording (Task 1 of the ideal-inputs UI plan) ────────────────────────

def test_throttle_clause_in_metres_when_seconds_round_to_zero():
    # 6 m earlier at 200 m/s = 0.03 s: "0.0 s" would be printed. PREVIOUSLY
    # "Throttle 0.0 s earlier"; now the metres.
    fast = np.full(len(LD), 200.0)
    row = run(where="exit", ideal_kw={"thr0": 404.0}, v_ref=fast, v_i=fast)[0]
    assert row["throttle_on"]["delta_m"] == pytest.approx(-6, abs=0.05)
    assert abs(row["throttle_on"]["delta_s"]) < 0.05
    assert row["lines"][0] == "Throttle 6 m earlier, flat 6 m earlier"
    assert not any("0.0 s" in s for s in row["lines"])


def test_throttle_clause_in_metres_when_seconds_are_none():
    # the ideal's speed 0 at its pick-up: delta_s None (no time), the metres show
    v_i = np.zeros(len(LD))
    row = run(where="exit", ideal_kw={"thr0": 404.0}, v_i=v_i)[0]
    assert row["throttle_on"]["delta_s"] is None and row["throttle_on"]["delta_m"] == pytest.approx(-6, abs=0.05)
    assert row["lines"][0].startswith("Throttle 6 m earlier")
    assert not any(" s " in s for s in row["lines"])


NO_BRAKE = "No braking needed here: carry the speed"


def test_no_braking_needed_when_the_ideal_never_brakes():
    row = run(ideal_kw={"peak": 0.0})[0]
    assert row["brake_peak_pct"]["delta"] == pytest.approx(-80, abs=0.01)
    assert row["lines"] == [NO_BRAKE]
    assert not any("pressure" in s for s in row["lines"])
    assert I.NO_BRAKE_LINE == NO_BRAKE


def test_no_braking_line_needs_your_brake_and_an_ideal_without():
    # neither brakes: no brake line at all
    assert run(you_kw={"peak": 0.0}, ideal_kw={"peak": 0.0})[0]["lines"] == []
    # you barely touch it (4 % <= 5): no line
    assert run(you_kw={"peak": 4.0}, ideal_kw={"peak": 0.0})[0]["lines"] == []
    # the ideal brakes a little (20 %): the pressure clause, not "no braking"
    row = run(ideal_kw={"peak": 20.0, "bp": 330.0})[0]
    assert row["lines"] and NO_BRAKE not in row["lines"] and "less pressure" in row["lines"][0]
    # without an ideal brake map nothing is known: no line either
    yb, yt = pedals()
    rows = I.corner_events(LD, L, [corner()], {"brk_ref": yb, "thr_ref": yt},
                           {"brk": None, "thr": yt, "mode": mode_of(np.zeros_like(yt), yt)},
                           speed(), speed(), {}, _window_mask)
    assert NO_BRAKE not in rows[0]["lines"]


def test_short_window_row_is_kept_with_none_events():
    # c2's window (301.0..301.5 m on the 2 m grid) holds no grid point: the row
    # stays (alignment by n) with None events and no lines. PREVIOUSLY dropped.
    c1, c2 = corner("entry", n=1), corner("mid", n=2, s0=301.0, s1=301.5)
    rows = run(corners=[c1, c2], v_ref=speed(ld=LD2), v_i=speed(ld=LD2), ld=LD2)
    assert [r["n"] for r in rows] == [1, 2]
    r = rows[1]
    assert r["name"] == "T2" and r["where"] == "mid" and r["gain_s"] == 0.25 and r["lines"] == []
    for k in ("brake_point_m", "brake_peak_pct", "release_m", "throttle_on", "full_throttle",
              "corner_throttle_pct", "corrections"):
        assert r[k] is None, k
    assert rows[0]["brake_point_m"] is not None            # the normal row still has its events
