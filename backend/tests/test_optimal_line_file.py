"""Optimal line per recording (design 12/4/2026 §6, §11 R2 / R3 / R4 / R7 /
R8 D3; plan Task 7): run_file, the cache, compare and the public grounding,
on the synthetic hilly ring (tests/synthetic_track.py) with a corridor and
topography built from it and a store fake with a known car (as
test_ideal_endpoint's FakeStore). Small iteration caps keep it fast."""
import json
import os

import numpy as np
import pytest

from app import optimal_line as OL
from app import optimal_line_file as OF
from app import public_laptimes as PL
from app import track_corridor as tc
from app import track_topography as tt
from synthetic_track import write_hilly_session
from test_ideal_solver import _car

RUN_KW = dict(workers=1, max_iter=20, round_min_gain_s=0.01, apex_probes=False, budget_s=300)
PUBLIC_KEY = {"slug": "synthetic", "layout_len_m": None, "car_model": "Synthetic GT3",
              "car_class": "LMGT3", "game_version": "14200"}


class FakeStore:
    def __init__(self, car, fp="f0"):
        self.car, self.fp = car, fp

    def car_for_lap(self, path, lap_number=None):
        return self.car, {"fingerprint": self.fp, "confidence": "high", "notes": []}


@pytest.fixture(scope="module")
def ring(tmp_path_factory):
    d = tmp_path_factory.mktemp("olf")
    path = write_hilly_session(d / "Synthetic Hill Ring-Synthetic Car #1-2026-11-01T10_00_00Z.duckdb",
                               lap_offsets=(0.0, 1.5, -1.5, 0.5), scoring_hold=True, cross_offset_ticks=3,
                               g_vert=True)
    c = tc.build_corridor([path], "synthetic-olf", "Synthetic", {})
    cor = c["layouts"][0]
    topo = tt.pick_layout(tt.build_topography([path], "synthetic", "Synthetic"), None)
    cor_id = {"slug": "synthetic", "length_m": round(cor["length_m"], 3), "rows": cor["rows"], "built": cor["built"]}
    topo_id = {"built": "t0"}
    state = {"cor": cor, "cor_id": cor_id}
    layouts = lambda track, lap_len: (state["cor"], state["cor_id"], topo, topo_id)   # noqa: E731
    store = FakeStore(_car(mu=(1.6, 1.7), power=0.6))
    prof = d / "profiles"
    logs = []
    res = OF.run_file(path, store, log=logs.append, layouts=layouts, profiles_dir=prof, **RUN_KW)
    return dict(path=path, cor=cor, topo=topo, store=store, layouts=layouts, prof=prof, res=res,
                state=state, logs=logs)


def test_cache_written_and_reloaded(ring):
    r = ring["res"]
    p = OF.cache_path(ring["prof"], ring["path"].stem, "f0")
    assert p.name == f"{ring['path'].stem}_f0_v{OL.OPTIMAL_LINE_VERSION}.json" and p.parent.name == "optimal_line"
    assert p.exists()
    back = OF.load_cached(ring["path"], ring["store"], layouts=ring["layouts"], profiles_dir=ring["prof"])
    assert back is not None and back["time_s"] == pytest.approx(r["time_s"])
    for k in ("version", "file", "fingerprint", "layout_len_m", "n", "time_s", "starts", "laps", "built",
              "converged_lines", "converged_times_s", "time_range_s", "corridor", "topography"):
        assert k in back, k
    assert len(back["n"]) == ring["cor"]["rows"]
    assert set(back["laps"]) == {"0", "1", "2", "3"}
    # every converged start's line is kept (per-corner spread, R8 D3)
    assert all(len(v) == ring["cor"]["rows"] for v in back["converged_lines"].values())


def test_cache_stale(ring, tmp_path):
    kw = dict(layouts=ring["layouts"], profiles_dir=ring["prof"])
    # another fit fingerprint: another key, nothing cached under it
    assert OF.load_cached(ring["path"], FakeStore(ring["store"].car, fp="f1"), **kw) is None
    # a rebuilt corridor makes it stale
    old = ring["state"]["cor_id"]
    ring["state"]["cor_id"] = dict(old, built="rebuilt")
    try:
        assert OF.load_cached(ring["path"], ring["store"], **kw) is None
    finally:
        ring["state"]["cor_id"] = old
    assert OF.load_cached(ring["path"], ring["store"], **kw) is not None
    # touching the recording makes it stale (the file is a copy: data/sessions stays read-only)
    st = os.stat(ring["path"])
    os.utime(ring["path"], ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
    try:
        assert OF.load_cached(ring["path"], ring["store"], **kw) is None
    finally:
        os.utime(ring["path"], ns=(st.st_atime_ns, st.st_mtime_ns))


def test_v_t1_every_qualifying_lap(ring):
    r = ring["res"]
    assert r["v_t1"]["ok"], r["v_t1"]
    assert r["laps"] and all(T >= r["time_s"] - 1e-6 for T in r["laps"].values())
    # the starts A and B were run; B is the best lap's line
    assert {"A", "B"} <= set(r["starts"])
    assert r["best_lap"] == int(min(r["lap_times_s"], key=lambda k: r["lap_times_s"][k]))


def test_r4_faster_laps_become_extra_starts(ring, tmp_path, monkeypatch):
    """R4: when a qualifying lap beats the first pass's line, it becomes an
    extra start (at most 3) and V-T1 holds afterwards. The first pass is
    replaced by a fake that returns the SLOWEST lap's own line, so the other
    laps beat it."""
    laps, qual = OF.file_laps(ring["path"])
    lines = OF.lap_lines(ring["path"], qual, ring["cor"])
    times, _, _ = OF._lap_model_times(ring["store"].car, ring["cor"], ring["topo"], lines)
    slow = max(times, key=times.get)
    n_slow = OF.driven_line(ring["cor"], lines[slow])[0]
    real, calls = OL.optimise, []

    def fake(car, cor, topo, starts, **kw):
        calls.append(sorted(starts))
        if len(calls) == 1:
            return dict(n=n_slow, time_s=times[slow], converged_times_s={}, converged_lines={}, converged=False,
                        deterministic=True, start="B", via="start", stopped={}, starts={"B": times[slow]})
        return real(car, cor, topo, starts, **kw)

    monkeypatch.setattr(OL, "optimise", fake)
    r = OF.run_file(ring["path"], ring["store"], log=lambda *a: None, layouts=ring["layouts"],
                    profiles_dir=tmp_path, **RUN_KW)
    faster = [k for k, T in times.items() if T < times[slow] and k != r["best_lap"]]
    assert len(calls) == 2 and r["extra_starts"]
    assert len(r["extra_starts"]) <= 3 and set(r["extra_starts"]) <= set(faster)
    assert "P1" in calls[1] and all(f"L{k}" in calls[1] for k in r["extra_starts"])
    assert r["v_t1"]["ok"] and all(T >= r["time_s"] - 1e-6 for T in r["laps"].values())
    # Task 9 review fix round 1: the range holds the headline, or is None when it did not converge
    if r["converged"]:
        assert r["time_range_s"] is None or r["time_range_s"][0] <= r["time_s"] <= r["time_range_s"][1]
    else:
        assert r["time_range_s"] is None


def test_grip_cap_in_run_file_and_compare(ring, tmp_path):
    """Spec R11: with an envelope below the car's grip every lap's T_d and the
    optimal line are slower than uncapped (both use the capped car), the cache
    keeps the envelope and the cap-binding share, compare caps from the cache."""
    env = {"v_kmh": [50.0, 150.0], "g": [1.0, 1.0]}
    r = OF.run_file(ring["path"], ring["store"], log=lambda *a: None, layouts=ring["layouts"],
                    profiles_dir=tmp_path, envelope=env, **RUN_KW)
    assert r["grip_envelope"] == env and r["cap_binding_share"] > 0.0
    for k, T in r["laps"].items():
        assert T > ring["res"]["laps"][k] + 0.05, k
    assert r["time_s"] > ring["res"]["time_s"] + 0.05
    assert r["v_t1"]["ok"]
    back = OF.load_cached(ring["path"], ring["store"], layouts=ring["layouts"], profiles_dir=tmp_path)
    assert back["grip_envelope"] == env
    n1, lt = _lap_line(ring, 1)
    c = OF.compare(ring["store"].car, ring["cor"], ring["topo"], back, n1, [], lap_time_s=lt[1],
                   public_key=PUBLIC_KEY, sheet={})
    assert c["driven"]["time_model_s"] == pytest.approx(r["laps"]["1"], abs=1e-3)
    assert c["cap_binding_share"]["optimal"] > 0.0 and c["cap_binding_share"]["driven"] > 0.0
    # no envelope (the store has no group reductions): not capped, said so
    c0 = OF.compare(ring["store"].car, ring["cor"], ring["topo"], ring["res"], n1, [], lap_time_s=lt[1],
                    public_key=PUBLIC_KEY, sheet={})
    assert c0["cap_binding_share"] is None and any("not capped" in s for s in c0["notes"])


def test_yaw_limit_in_run_file_and_compare(ring, tmp_path):
    """Spec R12: with a tight yaw-acceleration envelope every lap's T_d is
    slower than without (the driven lines use the limit too), the cache keeps
    the envelope and the binding share, compare reports it for both lines."""
    ya = {"v_kmh": [50.0, 150.0], "g": [0.3, 0.3]}
    r = OF.run_file(ring["path"], ring["store"], log=lambda *a: None, layouts=ring["layouts"],
                    profiles_dir=tmp_path, yaw_env=ya, **RUN_KW)
    assert r["yaw_envelope"] == ya and r["grip_envelope"] is None
    assert r["yaw_binding_share"] is not None
    slower = [k for k, T in r["laps"].items() if T > ring["res"]["laps"][k] + 1e-3]
    assert slower, (r["laps"], ring["res"]["laps"])
    assert r["v_t1"]["ok"]
    n1, lt = _lap_line(ring, 1)
    c = OF.compare(ring["store"].car, ring["cor"], ring["topo"], r, n1, [], lap_time_s=lt[1],
                   public_key=PUBLIC_KEY, sheet={})
    assert c["driven"]["time_model_s"] == pytest.approx(r["laps"]["1"], abs=1e-3)
    assert set(c["yaw_binding_share"]) == {"optimal", "driven"}


def _lap_line(ring, lap):
    laps, qual = OF.file_laps(ring["path"])
    lines = OF.lap_lines(ring["path"], qual, ring["cor"])
    return lines[lap], {int(l.lap_number): l.lap_time_s for l in qual}


def test_lap_lines_from_positions(ring):
    """The driven line is the positions projected on the corridor: lap 1 runs
    at +1.5 m (right) on most of the lap, lap 2 at -1.5 m."""
    laps, qual = OF.file_laps(ring["path"])
    lines = OF.lap_lines(ring["path"], qual, ring["cor"])
    assert np.median(lines[1]) == pytest.approx(1.5, abs=0.25)
    assert np.median(lines[2]) == pytest.approx(-1.5, abs=0.25)


def test_compare_rows_for_both_lines(ring):
    n1, lt = _lap_line(ring, 1)
    corners = OF.corner_windows("Synthetic Hill Ring", "", ring["res"]["layout_len_m"], ring["cor"], ring["topo"], n1)
    assert len(corners) >= 2                             # the two semicircles
    c = OF.compare(ring["store"].car, ring["cor"], ring["topo"], ring["res"], n1, corners, lap_time_s=lt[1],
                   public_key=PUBLIC_KEY, sheet={})
    assert c["optimal"]["line_gain_s"] >= -1e-6
    assert c["driven"]["time_model_s"] == pytest.approx(ring["res"]["laps"]["1"], abs=1e-3)
    assert c["optimal"]["time_model_s"] == pytest.approx(ring["res"]["time_s"], abs=1e-3)
    assert c["clipped_share"] <= 0.02
    assert c["corners"]
    for row in c["corners"]:
        for k in ("turn_in", "apex", "exit"):
            assert set(row[k]) == {"you", "opt"} and {"s", "n"} <= set(row[k]["you"]) and {"s", "n"} <= set(row[k]["opt"])
        for k in ("gain_s", "vmin_you_kmh", "vmin_opt_kmh", "apex_shift_m", "edge_limited", "extrapolated",
                  "spread_s", "within_uncertainty", "gain_range_s"):
            assert k in row
    # R8 D3: the gain as a range over the converged starts (A and B at least)
    rng = c["optimal"]["line_gain_range_s"]
    if len(ring["res"]["converged_lines"]) >= 2:
        assert rng is not None and rng[0] <= rng[1] + 1e-9
    # R8 D3 flags: lap gain < 0.3 s; corner gain smaller than its own spread
    assert c["optimal"]["within_uncertainty"] == (c["optimal"]["line_gain_s"] < OF.GAIN_UNCERTAIN_S)
    if c["optimal"]["within_uncertainty"]:
        assert any("within the method's uncertainty" in s for s in c["notes"])
    for row in c["corners"]:
        if row["spread_s"] is not None:
            assert row["within_uncertainty"] == (row["gain_s"] < row["spread_s"])
    # no sheet: not grounded
    assert c["public"] is None and c["public_check"] is None
    assert any("no public reference" in s for s in c["notes"]) and c["confidence"] in ("medium", "low")
    assert c["t_est_s"] == pytest.approx(lt[1] - c["optimal"]["line_gain_s"], abs=1e-3)


def test_compare_clipped_out_lap_is_low(ring):
    """A lap whose lat runs beyond the bounds (an out-lap off the track) over
    more than 2 % of the rows: clipped_share > 0.02, the note and low."""
    cor = ring["cor"]
    # a smooth excursion 2 m past the right bound over ~10 % of the lap
    # (raised-cosine ramps of 40 rows: a lap drives it, no kink of its own)
    r = np.arange(cor["rows"])
    a, b, ramp = 100, 100 + int(0.12 * cor["rows"]), 40
    w = np.clip(np.minimum((r - a) / ramp, (b - r) / ramp), 0.0, 1.0)
    n = (np.asarray(cor["b_right"]) + 2.0) * (0.5 - 0.5 * np.cos(np.pi * w))
    c = OF.compare(ring["store"].car, cor, ring["topo"], ring["res"], n, [], lap_time_s=40.0,
                   public_key=PUBLIC_KEY, sheet={})
    assert c["clipped_share"] > 0.02 and c["confidence"] == "low"
    assert any("leaves the corridor" in s for s in c["notes"])


def test_driven_line_at_a_bound_step_is_drivable():
    """A bound that steps 8 m -> 0 (an edge that stops being known, as COTA's
    left at the line): a lap 3 m left of centre there is pushed inside without
    a kink lap_time would refuse; a lap crossing the centre steeply but INSIDE
    the bounds is left as driven (the first draft's slope envelope bent it)."""
    from app import line_geometry as LG
    th = np.linspace(0.0, 2 * np.pi, 4000, endpoint=False)
    x, z = 300 * np.cos(th), 300 * np.sin(th)
    wl = np.where((th > 1.0) & (th < 1.5), 0.0, 8.0)
    cor = LG.corridor_from_centreline(x, z, wl, 8.0)
    n = np.full(cor["rows"], -3.0)
    nd, share = OF.driven_line(cor, n)
    assert share > 0.02
    lo, hi = OL._row_bounds(cor)
    assert np.all(nd >= lo - 1e-9) and np.all(nd <= hi + 1e-9)
    assert OL.check_kinks(cor, nd) < 10.0
    with pytest.raises(ValueError):                  # the plain clip kinks there
        OL.check_kinks(cor, OL.clip_to_bounds(cor, n)[0])
    # inside the bounds: unchanged (a smooth S across the centre, 0.5 m per m)
    cor = LG.corridor_from_centreline(x, z, 8.0, 8.0)
    c = OL._rows_s(cor)
    s_mid = 0.6 * cor["length_m"]
    n2 = 3.0 * np.tanh((c - s_mid) / 6.0)
    nd2, share2 = OF.driven_line(cor, n2)
    m = np.abs(c - s_mid) < 200
    assert share2 == 0.0 and np.allclose(nd2[m], n2[m], atol=1e-9)


def test_close_line_keeps_the_laps_shape():
    """close_line smooths out only the step across the start/finish: a lap
    with a real S just before the line (3.5 m in 40 m, as Road Atlanta's last
    corner) keeps it; the correction adds at most CLOSE_KAPPA_MAX of n''
    (12/9/2026: the 12/8 straight ramp cut the S and kinked, 2 s of T_d)."""
    from app import line_geometry as LG
    th = np.linspace(0.0, 2 * np.pi, 4000, endpoint=False)
    cor = LG.corridor_from_centreline(300 * np.cos(th), 300 * np.sin(th), 8.0, 8.0)
    c, L = OL._rows_s(cor), float(cor["length_m"])
    d = np.where(c > L / 2, c - L, c)
    for J in (0.2, 5.0):
        # the S: -0.25 -> -3.75 m before the line, back again at d = 400 m
        # (n periodic apart from the step), plus a slow drift J over the lap:
        # a step of J at the line only
        n = -2.0 - 1.75 * np.tanh((d + 30.0) / 8.0) + 1.75 * np.tanh((d - 400.0) / 8.0) + 1.75
        n = n - J * c / L
        nc, b = OF.close_line(cor, n)
        assert b >= OF.WRAP_BLEND_M and (J < 1 or b > OF.WRAP_BLEND_M)
        corr = nc - n
        far = np.abs(d) >= b
        assert np.allclose(corr[far], 0.0)                         # untouched away from the line
        # continuous across the line: the step is gone
        assert abs(nc[0] - nc[-1]) < 0.05 + abs(n[1] - n[0]) + abs(n[-1] - n[-2])
        # the correction's own n'' stays below the limit
        h = float(cor["row_step_m"])
        d2 = np.abs(np.diff(corr, 2)) / h ** 2
        # the step itself and the Hermite refill sit within CLOSE_GAP_M of the line
        inner = np.abs(d[1:-1]) > OF.CLOSE_GAP_M + 2 * h
        assert np.max(d2[inner]) <= 1.1 * OF.CLOSE_KAPPA_MAX
        # the S is kept: the swing over the 40 m before the line is as driven
        # up to the shared-out step (a straight ramp from n(-40) to n(+40)
        # halved it)
        m = (d > -40) & (d < -2)
        assert np.ptp(nc[m]) == pytest.approx(np.ptp(n[m]), abs=0.05 + 0.5 * J)
        assert np.ptp(nc[m]) > 0.8 * np.ptp(n[m])
        OL.check_kinks(cor, nc)


def test_driven_line_edit_is_measured(ring):
    """Review fix round 1: driven_line reports what it changed. A lap inside
    the bounds is not pushed (push 0, dT_edit 0); an excursion past a bound is
    pushed back with the smallest smooth correction: rows far from it keep
    their n, and dT_edit is the time the push adds against the closure-only
    line. The cache has the per-lap edits; compare reports the lap's."""
    from app import line_geometry as LG
    r = ring["res"]
    assert set(r["laps_edit"]) == set(r["laps"])
    for e in r["laps_edit"].values():
        assert {"close_step_m", "close_blend_m", "push_max_m", "push_inside_max_m", "dT_edit_s"} <= set(e)
    n1, lt = _lap_line(ring, 1)
    c = OF.compare(ring["store"].car, ring["cor"], ring["topo"], r, n1, [], lap_time_s=lt[1],
                   public_key=PUBLIC_KEY, sheet={})
    assert c["edit"]["push_max_m"] == pytest.approx(r["laps_edit"]["1"]["push_max_m"], abs=1e-3)
    # an excursion 1.5 m past the right bound over 60 m of a circle
    th = np.linspace(0.0, 2 * np.pi, 4000, endpoint=False)
    cor = LG.corridor_from_centreline(300 * np.cos(th), 300 * np.sin(th), 6.0, 6.0)
    cs = OL._rows_s(cor)
    n = 2.0 + 5.5 * np.exp(-0.5 * ((cs - 600.0) / 20.0) ** 2)        # peaks at 7.5 m, bound 6
    e = OF.driven_line_edit(cor, n)
    lo, hi = OL._row_bounds(cor)
    assert np.all(e["n"] <= hi + 1e-9) and e["push_max_m"] == pytest.approx(1.5, abs=0.05)
    # the push stays local (it decays over ~PUSH_LEN_M with a small fourth-
    # order ring: 2 mm at 200 m)
    far = np.abs(cs - 600.0) > 300.0
    assert np.allclose(e["n"][far], e["closed"][far], atol=1e-3)
    assert e["push_inside_max_m"] < e["push_max_m"]
    car = ring["store"].car
    dT = OF.edit_dT_s(car, cor, None, e)
    assert dT is not None and abs(dT) < 0.5
    inside = OF.driven_line_edit(cor, np.full(cor["rows"], 1.0))
    assert inside["push_max_m"] == 0.0 and OF.edit_dT_s(car, cor, None, inside) == 0.0


def test_revisit_spans_find_a_spin_and_a_projection_jump():
    """12/12/2026: positions that come back over corridor s already passed.
    A spin (s 2645 -> 2614 at walking pace, then on again) is 'reversed'
    over [2614, 2645]; a sample jumping 30 m back is 'jump'; a clean lap
    (and a lap starting on the previous lap's end) has none."""
    cor = {"length_m": 5500.0}
    fwd = np.arange(0.0, 5500.0, 0.6)
    assert OF.revisit_spans(cor, np.concatenate([[5499.5], fwd])) == []
    a = np.arange(0.0, 2645.0, 0.6)
    back = np.linspace(2645.0, 2614.0, 400)                  # 4 s backwards
    b = np.arange(2614.0, 5500.0, 0.6)
    sp = OF.revisit_spans(cor, np.concatenate([a, back, b]))
    assert len(sp) == 1 and sp[0]["kind"] == "reversed"
    assert sp[0]["s0"] == pytest.approx(2614.0, abs=0.7) and sp[0]["s1"] == pytest.approx(2645.0, abs=0.7)
    j = np.concatenate([np.arange(0.0, 1000.0, 0.6), np.arange(970.0, 5500.0, 0.6)])
    sp = OF.revisit_spans(cor, j)
    assert len(sp) == 1 and sp[0]["kind"] == "jump" and sp[0]["s1"] - sp[0]["s0"] == pytest.approx(30.0, abs=1.0)


def _glitched(ring, s0=600.0, s1=650.0):
    """Lap 1's line with rows in [s0, s1] zigzagging between two passes 4 m
    apart (as lap_line_offsets interleaves a spin's passes: COTA L12)."""
    n1, lt = _lap_line(ring, 1)
    cs = OL._rows_s(ring["cor"])
    m = (cs >= s0) & (cs <= s1)
    g = n1.copy()
    g[m] = n1[m] + np.where(np.arange(m.sum()) % 2 == 0, 2.0, -2.0)
    return n1, g, lt, [{"kind": "reversed", "s0": s0, "s1": s1}]


def test_a_projection_glitch_is_bridged_and_the_lap_compared(ring):
    """12/12/2026 (COTA 11/09 L12): a lap whose n zigzags over a span its
    positions passed twice was refused whole (check_kinks, 'line kinked').
    With the lap's revisit spans the span is bridged: the line is drivable,
    the rows outside the span are the lap's own, the repaired span is in the
    edit metrics, and compare returns the comparison at low confidence with
    the note, no estimate, and the corner over the span flagged."""
    cor = ring["cor"]
    n1, g, lt, spans = _glitched(ring)
    with pytest.raises(ValueError, match="kinked"):
        OL.check_kinks(cor, OF.close_line(cor, g)[0])        # the bug: refused as is
    e = OF.driven_line_edit(cor, g, spans)
    OL.check_kinks(cor, e["n"])
    assert len(e["repaired"]) == 1 and e["repaired"][0]["kind"] == "reversed"
    assert e["repaired"][0]["s0"] == pytest.approx(590.0, abs=0.1)
    assert e["repaired"][0]["s1"] == pytest.approx(660.0, abs=0.1)
    assert e["repaired_m"] == pytest.approx(70.0, abs=0.2)
    clean = OF.driven_line_edit(cor, n1)
    cs = OL._rows_s(cor)
    # far = beyond the bridge and 2 x PUSH_LEN_M (lap 1 rides the bound there,
    # so the push next to the span changes with it); 1 cm: the push's QP is
    # global, its fourth-order ring reaches ~100 m at a few mm
    far = (cs < 590.0 - 2 * OF.PUSH_LEN_M) | (cs > 660.0 + 2 * OF.PUSH_LEN_M)
    assert np.allclose(e["n"][far], clean["n"][far], atol=1e-2)
    assert clean["repaired"] == [] and clean["repaired_m"] == 0.0
    corners = [(1, "T1", 560.0, 700.0), (2, "T2", 50.0, 200.0)]
    c = OF.compare(ring["store"].car, cor, ring["topo"], ring["res"], g, corners, lap_time_s=lt[1],
                   public_key=PUBLIC_KEY, sheet={}, lap_spans=spans)
    assert c["confidence"] == "low" and c["t_est_s"] is None
    assert any("bridged over 70 m" in s and "spin" in s for s in c["notes"])
    assert any("no estimate" in s for s in c["notes"])
    assert c["edit"]["repaired"] == e["repaired"] and c["edit"]["repaired_m"] == pytest.approx(70.0, abs=0.2)
    by = {r["name"]: r for r in c["corners"]}
    assert by["T1"]["repaired"] is True and by["T2"]["repaired"] is False
    # the bridged line's time is near the clean lap's: within 1 % (measured
    # -0.17 s of 28.6: 70 m of a 1.2 km ring bridged by a smooth cubic, which
    # is why a bridged lap is neither V-T1 checked nor an R4 start)
    assert c["driven"]["time_model_s"] == pytest.approx(ring["res"]["laps"]["1"], rel=0.01)


def test_a_kink_without_spans_is_bridged_not_refused(ring):
    """Without the lap's spans (a kink the positions do not explain, or a lap
    off the track where the push folds the line) the kinked rows are bridged
    and said (kind 'kink' / 'off'), never a refusal of the whole lap."""
    cor = ring["cor"]
    n1, g, lt, _ = _glitched(ring)
    e = OF.driven_line_edit(cor, g)
    OL.check_kinks(cor, e["n"])
    assert e["repaired"] and all(set(r["kind"].split("+")) <= {"kink", "off"} for r in e["repaired"])
    c = OF.compare(ring["store"].car, cor, ring["topo"], ring["res"], g, [], lap_time_s=lt[1],
                   public_key=PUBLIC_KEY, sheet={})
    assert c["confidence"] == "low" and any("bridged" in s for s in c["notes"])
    # a pit-lane-like excursion 25 m outside over 150 m: bridged as 'off'
    cs = OL._rows_s(cor)
    p = n1.copy()
    m = (cs > 300.0) & (cs < 450.0)
    p[m] = np.asarray(cor["b_right"], float)[m] + 25.0
    e = OF.driven_line_edit(cor, p)
    OL.check_kinks(cor, e["n"])
    assert any("off" in r["kind"] for r in e["repaired"])


def test_clean_laps_are_not_repaired(ring):
    """The ring's laps have no revisit spans and no kinks: nothing bridged,
    V-T1 lists no repaired lap (the cached times keep their meaning)."""
    laps, qual = OF.file_laps(ring["path"])
    sp = {}
    OF.lap_lines(ring["path"], qual, ring["cor"], spans=sp)
    assert sp and all(v == [] for v in sp.values())
    r = ring["res"]
    assert r["v_t1"]["repaired"] == []
    assert all(e["repaired"] == [] for e in r["laps_edit"].values())


def test_a_bridged_qualifying_lap_is_neither_checked_nor_a_start(ring, tmp_path, monkeypatch):
    """12/12/2026 final review: run_file with one qualifying lap glitched (its
    line zigzags over a revisited span) lists it in v_t1.repaired, never in
    the violations and never as an R4 start, although the first pass's line
    (the slowest lap's, as in the R4 test) is slower than it."""
    laps, qual = OF.file_laps(ring["path"])
    clean = OF.lap_lines(ring["path"], qual, ring["cor"])
    times, _, _ = OF._lap_model_times(ring["store"].car, ring["cor"], ring["topo"], clean)
    slow = max(times, key=times.get)
    best = int(min(qual, key=lambda l: l.lap_time_s).lap_number)
    k = min((x for x in times if x not in (slow, best)), key=times.get)
    real_lines, cs = OF.lap_lines, OL._rows_s(ring["cor"])

    def glitched_lines(path, lps, cor, spans=None):
        out = real_lines(path, lps, cor, spans=spans)
        if k in out:
            m = (cs >= 600.0) & (cs <= 650.0)
            g = np.asarray(out[k], float).copy()
            g[m] += np.where(np.arange(m.sum()) % 2 == 0, 2.0, -2.0)
            out[k] = g
            if spans is not None:
                spans[k] = [{"kind": "reversed", "s0": 600.0, "s1": 650.0}]
        return out

    n_slow = OF.driven_line(ring["cor"], clean[slow])[0]

    def fake(car, cor, topo, starts, **kw):           # both passes: the slowest lap's line
        return dict(n=n_slow, time_s=times[slow], converged_times_s={}, converged_lines={}, converged=False,
                    deterministic=True, start="B", via="start", stopped={}, starts={"B": times[slow]})

    monkeypatch.setattr(OF, "lap_lines", glitched_lines)
    monkeypatch.setattr(OL, "optimise", fake)
    r = OF.run_file(ring["path"], ring["store"], log=lambda *a: None, layouts=ring["layouts"],
                    profiles_dir=tmp_path, **RUN_KW)
    assert r["laps"][str(k)] < r["time_s"]             # it would be a violation and a start
    assert r["v_t1"]["repaired"] == [k]
    assert str(k) not in r["v_t1"]["violations"] and k not in r["v_t1"]["violations"]
    assert k not in r["extra_starts"]
    assert r["laps_edit"][str(k)]["repaired"]


def test_compare_gives_no_estimate_for_a_short_recorded_time(ring):
    """12/12/2026 final review (COTA L22): a recorded time far below the driven
    line's model time (a lap the recording ends during) gives no t_est."""
    n1, lt = _lap_line(ring, 1)
    kw = dict(public_key=PUBLIC_KEY, sheet={})
    ok = OF.compare(ring["store"].car, ring["cor"], ring["topo"], ring["res"], n1, [], lap_time_s=lt[1], **kw)
    assert ok["t_est_s"] is not None
    short = 0.5 * ok["driven"]["time_model_s"]
    c = OF.compare(ring["store"].car, ring["cor"], ring["topo"], ring["res"], n1, [], lap_time_s=short, **kw)
    assert c["t_est_s"] is None and c["confidence"] == "low"
    assert any("not a whole lap" in s for s in c["notes"])


def test_survey_entries_are_part_of_the_cache_identity(ring, tmp_path):
    """Review fix round 1: listing (or unlisting) a lap of the file as a survey
    lap makes the cache stale; the run leaves that lap out."""
    kw = dict(layouts=ring["layouts"], profiles_dir=ring["prof"])
    name = ring["path"].name
    assert OF.load_cached(ring["path"], ring["store"], survey={}, **kw) is not None
    assert OF.load_cached(ring["path"], ring["store"], survey={name: {2}}, **kw) is None
    assert OF.load_cached(ring["path"], ring["store"], survey={"other.duckdb": {2}}, **kw) is not None
    r = OF.run_file(ring["path"], ring["store"], log=lambda *a: None, layouts=ring["layouts"],
                    profiles_dir=tmp_path, survey={name: {2}}, **RUN_KW)
    assert "2" not in r["laps"] and r["survey"] == OF.survey_token(ring["path"], {name: {2}}) != ""
    kw2 = dict(layouts=ring["layouts"], profiles_dir=tmp_path)
    assert OF.load_cached(ring["path"], ring["store"], survey={name: {2}}, **kw2) is not None
    assert OF.load_cached(ring["path"], ring["store"], survey={}, **kw2) is None
    # every lap a survey lap: no qualifying lap
    with pytest.raises(OF.FileRefused):
        OF.run_file(ring["path"], ring["store"], log=lambda *a: None, layouts=ring["layouts"],
                    profiles_dir=tmp_path, survey={name: None}, **RUN_KW)


def test_gain_range_only_over_converged_results_with_the_headline(ring):
    """Task 9 review fix round 1 (3): the line gain's range spans converged
    results incl. the headline (never a headline outside its own range); an
    unconverged headline has no range, said so. run_file's time_range_s
    follows the same rule."""
    r = ring["res"]
    n1, lt = _lap_line(ring, 1)
    cor_a = OL._arrays(ring["cor"])
    # two converged lines, both slower than the headline: the range must still hold it
    mc = OL.min_curvature(cor_a)
    cached = dict(r, converged=True, converged_lines={"a": list(mc), "b": list(0.5 * np.asarray(mc))})
    corners = OF.corner_windows("Synthetic", "", r["layout_len_m"], ring["cor"], ring["topo"], n1)
    kw = dict(lap_time_s=lt[1], public_key=PUBLIC_KEY, sheet={})
    c = OF.compare(ring["store"].car, ring["cor"], ring["topo"], cached, n1, corners, **kw)
    lo, hi = c["optimal"]["line_gain_range_s"]
    assert lo <= c["optimal"]["line_gain_s"] <= hi
    for row in c["corners"]:
        if row["gain_range_s"] is not None:
            assert row["gain_range_s"][0] <= row["gain_s"] <= row["gain_range_s"][1] + 1e-4
    c = OF.compare(ring["store"].car, ring["cor"], ring["topo"], dict(cached, converged=False), n1, corners, **kw)
    assert c["optimal"]["line_gain_range_s"] is None
    assert "the optimal line did not converge; no range" in c["notes"]
    assert all(row["gain_range_s"] is None for row in c["corners"])
    if r["converged"]:
        assert r["time_range_s"][0] <= r["time_s"] <= r["time_range_s"][1]
    else:
        assert r["time_range_s"] is None


def _sheet(tmp_path, ref_s):
    p = tmp_path / "public_laptimes.json"
    p.write_text(json.dumps({"sheet_updated": "test", "layouts": {"Synthetic": {
        "slug": "synthetic", "layout_len_m": None,
        "class_ref": {"LMGT3": {"time_s": ref_s, "patch": "1.42"}}, "cars": []}}}), encoding="utf-8")
    return PL.load(p)


def test_public_grounding_flags_a_t_est_below_the_reference(ring, tmp_path):
    n1, lt = _lap_line(ring, 1)
    # a class reference 5 % slower than the lap: T_est beats it x 0.995
    c = OF.compare(ring["store"].car, ring["cor"], ring["topo"], ring["res"], n1, [], lap_time_s=lt[1],
                   public_key=PUBLIC_KEY, sheet=_sheet(tmp_path, lt[1] * 1.05))
    assert c["public_check"] == "faster_than_public_best" and c["confidence"] == "low"
    assert c["public"]["kind"] == "class" and c["public"]["reference_s"] == pytest.approx(lt[1] * 1.05)
    assert any("beats the public best" in s for s in c["notes"])
    assert c["public"]["band_estimate"] and c["public"]["pct_estimate"] < 99.5
    # a reference well below: ok, numbers visible, nothing clamped
    c = OF.compare(ring["store"].car, ring["cor"], ring["topo"], ring["res"], n1, [], lap_time_s=lt[1],
                   public_key=PUBLIC_KEY, sheet=_sheet(tmp_path, lt[1] * 0.8))
    assert c["public_check"] == "ok" and c["t_est_s"] == pytest.approx(lt[1] - c["optimal"]["line_gain_s"], abs=1e-3)


def test_compare_carries_inputs_on_the_optimal_line(ring):
    """Task 8 wiring: compare's `inputs` block from the same solve as the
    optimal time; one corner row per window, yours next to the optimal's;
    no maps -> the block's own insufficient_data with the reason."""
    from test_ideal_inputs_line import fitted_maps
    laps, qual = OF.file_laps(ring["path"])
    lines = OF.lap_lines(ring["path"], qual, ring["cor"])
    lap = next(l for l in qual if int(l.lap_number) == 1)
    you = OF.you_inputs(lap, ring["cor"])
    assert you is not None and len(you["lap_dist"]) == len(lap.time_s) and you["thr"] is not None
    corners = OF.corner_windows("Synthetic Hill Ring", "", ring["res"]["layout_len_m"], ring["cor"], ring["topo"],
                                lines[1])
    kw = dict(lap_time_s=lap.lap_time_s, public_key=PUBLIC_KEY, sheet={})
    c = OF.compare(ring["store"].car, ring["cor"], ring["topo"], ring["res"], lines[1], corners,
                   inputs={"maps": fitted_maps(), "car_class": "LMGT3", "you": you, "refused": {}}, **kw)
    b = c["inputs"]
    assert b["status"] in ("ok", "partial"), b["reason"]
    assert b["steer_residual"]["applied"] is False
    assert [r["n"] for r in b["corners"]] == [k for k, *_ in corners]
    gains = {r["n"]: r["gain_s"] for r in c["corners"]}
    assert all(r["gain_s"] == gains.get(r["n"]) for r in b["corners"])
    assert b["trace"]["thr_ref"] is not None and len(b["trace"]["lap_dist"]) == len(b["trace"]["v_kmh"])
    # the trace's speed is the optimal line's (the same solve as its time)
    opt = OF._solved(ring["store"].car, ring["cor"], ring["topo"], OL.clip_to_bounds(ring["cor"], ring["res"]["n"])[0])
    assert np.allclose(b["trace"]["v_kmh"], np.round(3.6 * opt["v"], 2), atol=1e-9)
    assert b["trace"]["lap_dist"] == [round(float(x), 2) for x in opt["ln"]["lap_dist"]]
    # without inputs: none; without maps: the reason
    assert OF.compare(ring["store"].car, ring["cor"], ring["topo"], ring["res"], lines[1], [], **kw)["inputs"] is None
    c0 = OF.compare(ring["store"].car, ring["cor"], ring["topo"], ring["res"], lines[1], [],
                    inputs={"maps": None, "reason": "no qualifying laps in this recording"}, **kw)
    assert c0["inputs"]["status"] == "insufficient_data"
    assert c0["inputs"]["reason"] == "no qualifying laps in this recording"
    # a store without reductions (the fake): maps None with a reason, never raises
    got = OF.file_input_maps(ring["path"], ring["store"])
    assert got["maps"] is None and got["reason"]


def test_compare_inputs_assembles_maps_you_and_refusals(ring, monkeypatch):
    """compare_inputs: the maps as the ideal lap fits them (own reduction, the
    group only below MIN_FILE_LAPS), your lap, and the refusals of your lap's
    /ideal-lap block, which are not served on the optimal line either."""
    from types import SimpleNamespace
    from app import ideal_inputs as II
    from test_ideal_inputs_line import fitted_maps
    seen = {}

    class RedStore(FakeStore):
        def _reduction(self, path):
            return SimpleNamespace(laps=[1, 2], car_class="LMGT3", car_model="Synthetic GT3")

        def group_reductions(self, path):
            seen["group"] = True
            return ["g"]

    def fake_fit(own, group, car, car_key=None):
        seen["fit"] = (len(own.laps), list(group), car_key)
        return fitted_maps()
    monkeypatch.setattr(II, "fit_input_maps", fake_fit)
    st = RedStore(ring["store"].car)
    laps, qual = OF.file_laps(ring["path"])
    lines = OF.lap_lines(ring["path"], qual, ring["cor"])
    lap = next(l for l in qual if int(l.lap_number) == 1)
    blk = {"reproduce": {"refused": {"throttle": "map does not reproduce your lap"}}}
    got = OF.compare_inputs(ring["path"], st, lap, ring["cor"], ideal_inputs_block=blk)
    assert seen["fit"] == (2, ["g"], (str(ring["path"]), "f0")) and seen.get("group")
    assert got["car_class"] == "LMGT3" and got["you"] is not None
    assert got["refused"] == {"throttle": "map does not reproduce your lap"}
    corners = OF.corner_windows("Synthetic Hill Ring", "", ring["res"]["layout_len_m"], ring["cor"], ring["topo"],
                                lines[1])
    b = OF.compare(st.car, ring["cor"], ring["topo"], ring["res"], lines[1], corners, lap_time_s=lap.lap_time_s,
                   public_key=PUBLIC_KEY, sheet={}, inputs=got)["inputs"]
    assert b["status"] == "partial" and b["trace"]["thr_ideal"] is None and b["trace"]["brk_ideal"] is not None
    assert "throttle" in b["reason"] and b["reproduce"]["checked"] is True
    # no block to read (the ideal lap refused as a whole): not checked, said in the note
    got2 = OF.compare_inputs(ring["path"], st, lap, ring["cor"], ideal_inputs_block={"reproduce": None})
    assert got2["refused"] is None
    b2 = OF.compare(st.car, ring["cor"], ring["topo"], ring["res"], lines[1], corners, lap_time_s=lap.lap_time_s,
                    public_key=PUBLIC_KEY, sheet={}, inputs=got2)["inputs"]
    assert b2["reproduce"]["checked"] is False and OL.OPT_UNCHECKED_NOTE.strip() in b2["note"]
    assert got2["you_reason"] is None and got2["check_reason"] is None


def test_compare_inputs_says_why_a_side_is_missing(ring, monkeypatch):
    """A failure of your side or of the ideal lap's check is recorded with its
    reason and said in the block's note (not blamed on a missing result)."""
    from types import SimpleNamespace
    from app import ideal_inputs as II
    from app import ideal_lap as IL
    from test_ideal_inputs_line import fitted_maps

    class RedStore(FakeStore):
        def _reduction(self, path):
            return SimpleNamespace(laps=[1, 2, 3, 4, 5, 6, 7, 8], car_class="LMGT3", car_model="Synthetic GT3")

    def boom_you(lap, cor):
        raise ValueError("no corridor projection")

    def boom_ideal(path, lap_number, store, *a, **k):
        raise RuntimeError("ideal lap exploded")
    monkeypatch.setattr(II, "fit_input_maps", lambda own, group, car, car_key=None: fitted_maps())
    monkeypatch.setattr(OF, "you_inputs", boom_you)
    monkeypatch.setattr(IL, "build_ideal_lap", boom_ideal)
    st = RedStore(ring["store"].car)
    laps, qual = OF.file_laps(ring["path"])
    lines = OF.lap_lines(ring["path"], qual, ring["cor"])
    lap = next(l for l in qual if int(l.lap_number) == 1)
    got = OF.compare_inputs(ring["path"], st, lap, ring["cor"])
    assert got["maps"] is not None and got["you"] is None and got["refused"] is None
    assert got["you_reason"] == "ValueError: no corridor projection"
    assert got["check_reason"] == "RuntimeError: ideal lap exploded"
    corners = OF.corner_windows("Synthetic Hill Ring", "", ring["res"]["layout_len_m"], ring["cor"], ring["topo"],
                                lines[1])
    b = OF.compare(st.car, ring["cor"], ring["topo"], ring["res"], lines[1], corners, lap_time_s=lap.lap_time_s,
                   public_key=PUBLIC_KEY, sheet={}, inputs=got)["inputs"]
    assert b["reproduce"]["checked"] is False
    assert "RuntimeError: ideal lap exploded" in b["note"] and "ValueError: no corridor projection" in b["note"]
    assert "no reproduce result was given" not in b["note"]
    # no maps (the reason) plus your side failing: both said
    b0 = OF.compare(st.car, ring["cor"], ring["topo"], ring["res"], lines[1], [], lap_time_s=lap.lap_time_s,
                    public_key=PUBLIC_KEY, sheet={},
                    inputs={"maps": None, "reason": "no maps", "you_reason": "ValueError: x"})["inputs"]
    assert b0["reason"] == "no maps" and "ValueError: x" in b0["note"]


def test_file_input_maps_never_raises_when_the_store_does(ring):
    class BadStore(FakeStore):
        def car_for_lap(self, path, lap_number):
            raise OSError("store is gone")
    got = OF.file_input_maps(ring["path"], BadStore(ring["store"].car))
    assert got["maps"] is None and "OSError: store is gone" in got["reason"]
    laps, qual = OF.file_laps(ring["path"])
    lap = next(l for l in qual if int(l.lap_number) == 1)
    got2 = OF.compare_inputs(ring["path"], BadStore(ring["store"].car), lap, ring["cor"])
    assert got2["maps"] is None and got2["you"] is not None and got2["refused"] is None


def test_reproduce_refusals():
    assert OF.reproduce_refusals(None) is None
    assert OF.reproduce_refusals({"reproduce": None}) is None
    blk = {"reproduce": {"refused": {"throttle": "map does not reproduce your lap: throttle RMS 20.0"}}}
    assert OF.reproduce_refusals(blk) == {"throttle": "map does not reproduce your lap: throttle RMS 20.0"}
