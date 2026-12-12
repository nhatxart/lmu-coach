"""Inputs on the optimal line (optimal line design 2026-12-04 §7, §11 R1 / R12;
plan Task 8): optimal_line.inputs_on_optimal feeds the file's input maps the
optimal line's speed, its kinematic gxt, ks for steering and the KINEMATIC
gy = ks v^2 / g (never the bank's gy0), ref = None and no steering residual.

The "optimal line" here is synthetic_ideal.line() solved with the true car
(its lap_dist = s): the true pedals of that solve are known
(with_inputs(noise=False)), the maps are the T12 fits (test_ideal_inputs_line)."""
from functools import lru_cache

import numpy as np
import pytest

from app import ideal_inputs as I
from app import ideal_solver as SV
from app import optimal_line as OL
from app.ideal_state import G
from synthetic_ideal import _telemetry, lap_code, line, true_car, with_inputs
from test_ideal_inputs_line import _rising, fitted_maps


def _corners(ln: dict, L: float) -> list:
    """(n, name, s0, s1) of every curvature run tighter than 300 m, padded
    120 m before (the braking) and 80 m after (the exit)."""
    on = np.abs(ln["ks"]) > 1 / 300.0
    s, out = ln["s"], []
    edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
    for k, (a, b) in enumerate(zip(edges[0::2], edges[1::2])):
        out.append((k + 1, f"C{k + 1}", (s[a] - 120.0) % L, (s[b - 1] + 80.0) % L))
    return out


@lru_cache(maxsize=None)
def case():
    """(car, ln_opt, sol, truth, corners, L): the true car's solve of line()
    as the optimal line; truth = its true pedals on the grid."""
    car, lt = true_car("B"), line()
    n = len(lt["ks"])
    sol = SV.solve(car, lt, "balanced")
    raw_t = _telemetry(car, lt, sol, np.ones(n), 0)
    raw_t = with_inputs(raw_t, car, None, noise=False, code=lap_code(raw_t, sol, lt["ds"]))
    truth = I.driven_on_line(lt, raw_t)
    L = n * lt["ds"]
    ln_opt = dict(lt, lap_dist=lt["s"].copy(), gy0=np.zeros(n), gz0=np.zeros(n))
    for k in ("v", "thr", "brk", "time"):              # a solver line has no driven profile
        ln_opt.pop(k)
    return car, ln_opt, {"v": sol["v"], "binding": sol["binding"]}, truth, _corners(lt, L), L, raw_t


def run(**kw):
    car, ln, sol, _, corners, L, _ = case()
    args = dict(car=car, ln_opt=ln, sol=sol, maps=fitted_maps(), corners=corners, L=L, car_class="LMGT3")
    args.update(kw)
    return OL.inputs_on_optimal(args.pop("car"), args.pop("ln_opt"), args.pop("sol"), args.pop("maps"),
                                args.pop("corners"), args.pop("L"), args.pop("car_class"), **args)


def test_traces_present_and_block_shape():
    b = run(refused={})
    _, ln, _, _, _, _, _ = case()
    n = len(ln["s"])
    assert b["status"] == "ok" and b["reason"] is None
    for k in ("status", "reason", "maps", "reproduce", "trace", "corners", "note"):
        assert k in b, k                                    # /ideal-lap's inputs keys
    tr = b["trace"]
    for k in ("brk_ideal", "thr_ideal", "steer_ideal", "mode_ideal", "abs_ideal", "tc_ideal", "lap_dist", "v_kmh"):
        assert tr[k] is not None and len(tr[k]) == n, k
        assert all(x is not None for x in tr[k]), k
    assert max(tr["brk_ideal"]) > 30 and max(tr["thr_ideal"]) > 95
    assert set(tr["mode_ideal"]) == {-1, 0, 1}
    assert set(b["maps"]) == {"brake", "throttle", "steer"} and all(b["maps"].values())
    assert b["trace"]["brk_ref"] is None and b["trace"]["thr_ref"] is None       # no lap of yours given


def test_brake_points_match_the_true_pedals():
    """The brake map is absolute (no delta form), so on the optimal line it
    must find the true car's brake points like T14 does on your line."""
    _, ln, sol, truth, _, L, _ = case()
    b = run(refused={})
    brk = np.asarray(b["trace"]["brk_ideal"], float)
    ob, of = _rising(truth["brk_ref"], 10.0), _rising(brk, 10.0)
    assert len(ob) >= 5 and len(ob) == len(of), (ob, of)
    ds = ln["ds"]
    db = [((ds * (of[np.argmin(np.abs(of - i))] - i) + L / 2) % L) - L / 2 for i in ob]
    # throttle pick-up (absolute map, no delta form): first >= 20 % after the
    # minimum speed between two brake points, T14's 0.10 s
    v, thr, thr_true = sol["v"], np.asarray(b["trace"]["thr_ideal"], float), truth["thr_ref"]
    t = np.concatenate([[0.0], np.cumsum(ds / v)])[:-1]
    dt = []
    for a, c in zip(ob, np.r_[ob[1:], ob[0] + len(v)]):
        w = np.arange(a, c) % len(v)
        after = w[int(np.argmin(v[w])):]
        pt, pf = after[thr_true[after] >= 20], after[thr[after] >= 20]
        assert len(pt) and len(pf), (a, c)
        dt.append(((t[pf[0]] - t[pt[0]]) + t[-1] / 2) % (t[-1] + ds / v[-1]) - t[-1] / 2)
    # same numbers as T14 on your line (the brake map is absolute in both)
    print(f"\nbrake points vs truth: {np.round(db, 2).tolist()} m, pick-ups {np.round(dt, 3).tolist()} s")
    assert all(abs(d) <= 4.0 for d in db)
    assert all(abs(d) <= 0.10 for d in dt)


def test_steer_from_ks_with_kinematic_gy_and_residual_off(monkeypatch):
    """Steering = the base map at (ks, ks v^2 / g), lag-shifted; the residual
    is off even when the map has one (said in the note)."""
    car, ln, sol, _, _, L, _ = case()
    maps = fitted_maps()
    sm = maps.steer
    v = np.asarray(sol["v"], float)
    s = ln["s"]
    ks = np.asarray(ln["ks"], float)
    want = sm.steer(I._ahead(ks, s, v, sm.lag_s, L), I._ahead(ks * v * v / G, s, v, sm.lag_s, L))
    b = run(refused={})
    assert np.allclose(b["trace"]["steer_ideal"], np.round(want, 4), atol=1e-9)
    r = b["steer_residual"]
    assert r == {"applied": False, "applied_share": 0.0, "note": OL.OPT_RESID_NOTE}
    assert b["reproduce"]["steer_residual"] == r
    assert OL.OPT_RESID_NOTE in b["note"]
    # a map WITH a residual: on your line it would apply, here it stays off
    cls = type(sm)
    monkeypatch.setattr(cls, "resid_reason", lambda self, exclude_lap=None: None)
    monkeypatch.setattr(cls, "resid", lambda self, at, exclude_lap=None: np.full(len(at), 0.5))
    monkeypatch.setattr(cls, "resid_applied", lambda self, at, exclude_lap=None: np.ones(len(at), bool))
    on_yours = I.inputs_on_line(car, dict(ln), v, OL_gxt(car, ln, v), sol["binding"], maps, None)
    assert on_yours["steer_residual"]["applied"]                       # the check bites
    b2 = run(refused={})
    assert b2["trace"]["steer_ideal"] == b["trace"]["steer_ideal"]
    assert b2["steer_residual"]["applied"] is False


def OL_gxt(car, ln, v):
    return (np.roll(v, -1) ** 2 - v ** 2) / (2 * G * ln["ds"]) + ln["grade"] + car.drag(v)


def test_bank_offsets_are_not_fed_to_the_maps(monkeypatch):
    """§11 R1: the maps were fitted on KINEMATIC gy; the bank's gy0 / gz0 on
    the line must not change any input, and the gy the maps get is ks v^2 / g."""
    _, ln, sol, _, _, _, _ = case()
    n = len(ln["s"])
    banked = dict(ln, gy0=0.05 * np.sin(np.arange(n) / 40.0), gz0=np.full(n, -0.01))
    a = run(refused={})
    seen = []
    modes, thr_abs = I._modes, I._thr_abs

    def spy_modes(maps, car, v, gxt, gy):
        seen.append(("modes", np.array(gy, float)))
        return modes(maps, car, v, gxt, gy)

    def spy_thr(tm, car, v, gxt, gy, poff):
        seen.append(("thr", np.array(gy, float)))
        return thr_abs(tm, car, v, gxt, gy, poff)
    monkeypatch.setattr(I, "_modes", spy_modes)
    monkeypatch.setattr(I, "_thr_abs", spy_thr)
    b = run(ln_opt=banked, refused={})
    assert a["trace"] == b["trace"] and a["corners"] == b["corners"]
    v = np.asarray(sol["v"], float)
    want = np.asarray(ln["ks"], float) * v * v / G
    assert {k for k, _ in seen} == {"modes", "thr"}
    for k, gy in seen:
        assert np.allclose(gy, want, rtol=0, atol=1e-12), k


def test_yaw_code_is_a_cornering_point():
    """R12: a point bound by `yaw` gets the same inputs as one bound by the
    axle grip (mode from gxt, no flat throttle); `power` there would be flat."""
    _, _, sol, _, _, _, _ = case()
    code = np.asarray(sol["binding"], dtype=object)
    corner = np.isin(code, ("front", "rear"))
    assert corner.sum() >= 20                            # 35 here, ~30 of them in drive mode
    as_yaw = np.where(corner, "yaw", code).astype(object)
    a = run(refused={})
    b = run(sol=dict(sol, binding=as_yaw), refused={})
    assert a["trace"] == b["trace"]
    # the codes do matter: the same points as `power` read flat where in drive
    as_pow = np.where(corner, "power", code).astype(object)
    c = run(sol=dict(sol, binding=as_pow), refused={})
    assert c["trace"]["thr_ideal"] != a["trace"]["thr_ideal"]


def test_corner_events_for_every_corner_next_to_yours():
    """One row per corner (never dropped); with your lap given, both sides.
    Your lap here is the true pedals of the same solve, so the brake points
    agree within T14's 4 m where both brake."""
    _, ln, sol, truth, corners, L, raw = case()
    you = {"lap_dist": ln["s"], "brk": truth["brk_ref"], "thr": truth["thr_ref"], "v": sol["v"]}
    b = run(you=you, refused={})
    assert [r["n"] for r in b["corners"]] == [c[0] for c in corners]
    both = 0
    for r in b["corners"]:
        for k in ("brake_point_m", "throttle_on", "full_throttle"):
            assert k in r and r[k] is not None, k
        bp = r["brake_point_m"]
        if bp["you"] is not None and bp["ideal"] is not None:
            both += 1
            assert abs(bp["delta"]) <= 4.0, r
    assert both >= 3
    assert any(r["throttle_on"]["ideal_m"] is not None for r in b["corners"])
    assert b["trace"]["brk_ref"] is not None and b["trace"]["thr_ref"] is not None
    # without your lap: the rows stay, your side is empty
    b0 = run(refused={})
    assert [r["n"] for r in b0["corners"]] == [c[0] for c in corners]
    assert all(r["brake_point_m"]["you"] is None for r in b0["corners"])
    assert any(r["brake_point_m"]["ideal"] is not None for r in b0["corners"])


def test_a_too_short_corner_keeps_its_row():
    _, _, _, _, corners, L, _ = case()
    tiny = list(corners) + [(99, "tiny", 100.0, 100.5)]
    b = run(corners=tiny, refused={})
    row = b["corners"][-1]
    assert row["n"] == 99 and row["brake_point_m"] is None and row["lines"] == []


def test_refused_inputs_are_not_served():
    """Inputs the ideal lap's reproduce check refused on your lap are not
    served on the optimal line either; both pedals refused -> insufficient."""
    b = run(refused={"throttle": "map does not reproduce your lap: throttle RMS 20.0"})
    assert b["status"] == "partial" and "throttle: map does not reproduce" in b["reason"]
    assert b["trace"]["thr_ideal"] is None and b["trace"]["tc_ideal"] is None
    assert b["trace"]["brk_ideal"] is not None
    assert all(m in (-1, 0, None) for m in b["trace"]["mode_ideal"])
    b2 = run(refused={"brake": "x", "throttle": "y"})
    assert b2["status"] == "insufficient_data" and b2["trace"]["mode_ideal"] is None
    # steering refused: no steering served, so no residual block either
    b4 = run(refused={"steer": "map does not reproduce your lap: steering RMS 9.0"})
    assert b4["trace"]["steer_ideal"] is None and b4["steer_residual"] is None
    assert b4["reproduce"]["steer_residual"] is None
    # not checked against your lap: served, and the note says so
    b3 = run()
    assert b3["status"] == "ok" and b3["reproduce"]["checked"] is False and OL.OPT_UNCHECKED_NOTE.strip() in b3["note"]


def test_missing_map_has_its_reason():
    m = fitted_maps()
    maps = I.InputMaps(brake=m.brake, throttle=None, steer=None,
                       refused={"throttle": "too few drive samples", "steer": "no Steering Pos"})
    b = run(maps=maps, refused={})
    assert b["status"] == "partial"
    assert b["trace"]["thr_ideal"] is None and b["trace"]["steer_ideal"] is None
    assert b["steer_residual"] is None
    assert "throttle: too few drive samples" in b["reason"] and "steer: no Steering Pos" in b["reason"]


def test_trace_on_given_points():
    _, ln, _, _, _, L, _ = case()
    b = run(refused={})
    p = np.array([1.0, 500.3, L - 0.5, L + 3.0])
    c = run(points_ld=p, refused={})
    tr = c["trace"]
    assert tr["lap_dist"] == [round(float(x), 2) for x in np.mod(p, L)]
    want = np.interp(np.mod(p, L), ln["lap_dist"], np.asarray(b["trace"]["brk_ideal"], float), period=L)
    assert np.allclose(tr["brk_ideal"], want, atol=0.02)
    assert len(tr["mode_ideal"]) == 4 and len(tr["abs_ideal"]) == 4


def test_failure_is_its_own_insufficient_data():
    _, ln, _, _, _, _, _ = case()
    bad = dict(ln)
    bad.pop("ks")
    b = run(ln_opt=bad, refused={})
    assert b["status"] == "insufficient_data" and b["reason"].startswith("inputs on the optimal line failed")
    assert b["note"] == OL.OPT_INPUTS_NOTE


def test_note_says_the_throttle_is_step_shaped():
    b = run(refused={})
    assert "step-shaped" in b["note"] and "not an instruction to stab the throttle" in b["note"]

