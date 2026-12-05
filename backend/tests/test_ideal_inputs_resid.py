"""Steering reference C5 (user decision D1, 12/3/2026; gate investigation "D1:
steering computation under the strict limits"): the served steering is the base
map a k + b US(gy) + c0 plus r(Lap Dist), the per-place residual of the base map
learned on the file's OTHER qualifying laps (never the lap being reproduced or
analysed): per lap the mean residual in 2 m bins of unwrapped Lap Dist, per bin
the median over laps (a bin needs >= 2 laps, else 0), smoothed over 10 m,
circular over the lap.

Synthetic file: the 6 perfect laps of test_ideal_inputs_maps with a
place-dependent steering offset on the straights (at least 60 m from any
curvature), the same on every lap. The steering map's fit mask (|gy| > 0.05)
never sees it, so I3 is unchanged (R2 0.983), but the base map reads c0 there:
reproduce of lap 0 is 17.4 % of lock with the base map alone (scratch
calibration, amplitude 0.4 lock), over the strict GT3 limit of 13."""
import json
from dataclasses import replace
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pytest

from app import ideal_inputs as I
from app import ideal_solver as SV
from app.ideal_state import lap_state
from synthetic_ideal import line
from test_ideal_inputs_maps import SEEDS, steer_states, synthetic_file

OFF_AMP = 0.4            # x lock: the place offset's amplitude
OFF_WAVE_M = 150.0       # m: its wavelength along the straights


@lru_cache(maxsize=None)
def _straight_far() -> tuple:
    """(far mask on line()'s 2 m grid: >= 60 m from any curvature, L, ds)."""
    lt = line()
    curv = np.abs(lt["ks"]) > 1e-9
    far = np.convolve(curv.astype(float), np.ones(61), mode="same") == 0
    return far, float(lt["s"][-1] + lt["ds"]), float(lt["ds"])


def place_offset(ld, lock: float, amp: float = OFF_AMP) -> np.ndarray:
    far, L, ds = _straight_far()
    ld = np.asarray(ld, float) % L
    w = far[np.minimum((ld / ds).astype(int), len(far) - 1)]
    return amp * lock * np.sin(2 * np.pi * ld / OFF_WAVE_M) * w


@lru_cache(maxsize=None)
def _lock() -> float:
    _, states = steer_states(SEEDS[0])
    sm = I.fit_steer_map(states)
    assert not isinstance(sm, str), sm
    return sm.lock_p995


@lru_cache(maxsize=None)
def offset_file(only_lap: int | None = None, n_laps: int = 6) -> tuple:
    """(raws, states, map): the perfect laps with the place offset on every lap
    (only_lap=None) or on lap `only_lap` alone; the first n_laps laps."""
    raws, _ = steer_states(SEEDS[0])
    raws = raws[:n_laps]
    lock = _lock()
    out = [dict(r, steer=np.asarray(r["steer"], float)
                + (place_offset(r["lapdist"], lock) if only_lap in (None, r["n"]) else 0.0)) for r in raws]
    states = [lap_state(r) for r in out]
    sm = I.fit_steer_map(states)
    assert not isinstance(sm, str), sm
    return out, states, sm


def _repro(raw, sm, lap_number):
    ln = SV.line_of(raw)
    ref = I.driven_on_line(ln, raw)
    return I.reproduce(None, ln, np.zeros(len(ln["s"])), I.InputMaps(None, None, sm, {}), ref, "LMGT3",
                       lap_number=lap_number)


def _no_resid(sm):
    return replace(sm, resid_rows=None, resid_keys=())


def test_c5_reproduces_a_place_offset_the_base_map_cannot():
    raws, _, sm = offset_file()
    assert sm.r2_measured >= I.STEER_R2_MIN                  # I3 does not see the offset
    assert sm.resid_rows is not None and list(sm.resid_keys) == [0, 1, 2, 3, 4, 5]
    base = _repro(raws[0], _no_resid(sm), 0)
    c5 = _repro(raws[0], sm, 0)                              # the residual of laps 1-5 only
    print(f"\nC5: base {base['steer_rms_pct_lock']:.2f} c5 {c5['steer_rms_pct_lock']:.2f} % of lock")
    assert base["steer_rms_pct_lock"] > I.LIMITS["steer_other"] and not base["pass"]["steer"]
    assert c5["steer_rms_pct_lock"] <= I.LIMITS["steer_other"] and c5["pass"]["steer"]
    assert c5["steer_rms_pct_lock"] < 0.5 * base["steer_rms_pct_lock"]
    assert c5["steer_residual"]["applied"] and c5["steer_residual"]["note"] is None


def test_c5_residual_learns_the_shared_offset():
    """r at the bin centres follows the offset where it is (laps 1-5, lap 0 excluded)."""
    _, _, sm = offset_file()
    far, L, ds = _straight_far()
    x = np.arange(0.0, L, ds) + 1.0
    want = place_offset(x, sm.lock_p995)
    got = sm.resid(x, exclude_lap=0)
    on = np.abs(want) > 0.5 * OFF_AMP * sm.lock_p995
    assert on.sum() > 100
    # 10 m smoothing of a 150 m sine keeps ~98.8 % of it; the fit noise is small
    assert np.corrcoef(got[on], want[on])[0, 1] > 0.97
    assert np.sqrt(np.mean((got - want)[on] ** 2)) < 0.1 * OFF_AMP * sm.lock_p995


def test_leakage_own_offset_is_not_learned():
    """Two laps; only lap 0 carries the offset. Its residual (lap 0 excluded)
    has one lap per bin, so it is 0 everywhere, and its reproduce is the base
    map's. With lap 0 included the median of two laps would learn half the
    offset: the test can see a leak."""
    raws, _, sm = offset_file(only_lap=0, n_laps=2)
    far, L, ds = _straight_far()
    x = np.arange(0.0, L, ds) + 1.0
    assert np.all(sm.resid(x, exclude_lap=0) == 0.0)
    leaked = sm.resid(x, exclude_lap=None)
    on = np.abs(place_offset(x, sm.lock_p995)) > 0.5 * OFF_AMP * sm.lock_p995
    assert np.mean(np.abs(leaked[on])) > 0.15 * OFF_AMP * sm.lock_p995     # what a leak looks like
    own = _repro(raws[0], sm, 0)
    base = _repro(raws[0], _no_resid(sm), 0)
    assert own["steer_rms_pct_lock"] == pytest.approx(base["steer_rms_pct_lock"], rel=0, abs=1e-12)
    assert not own["steer_residual"]["applied"]
    # lap 1 (clean) is NOT the lap with the offset: its residual (lap 0's row
    # alone) is still < 2 laps per bin, 0
    assert np.all(sm.resid(x, exclude_lap=1) == 0.0)


def _hand_map(rows, keys, L=100.0, ds=2.0, **kw) -> I.SteerMap:
    return I.SteerMap(a=1.0, b=0.0, c0=0.0, us=[0.0, 0.0], lock_p995=1.0, lag_s=0.0, r2_measured=0.99,
                      r2_us=0.99, n=1000, scope="file", resid_rows=np.asarray(rows, np.float32),
                      resid_keys=tuple(keys), resid_len=L, resid_ds=ds, **kw)


def test_resid_constants():
    assert (I.RESID_BIN_M, I.RESID_MIN_LAPS, I.RESID_SMOOTH_BINS) == (2.0, 2, 5)


def test_resid_bin_needs_two_laps():
    nb = 50
    rows = np.full((3, nb), np.nan)
    rows[0, 10] = 1.0                       # one lap only: 0
    rows[0, 30] = rows[1, 30] = 1.0         # two laps: their median, 1.0
    sm = _hand_map(rows, [1, 2, 3])
    c = (np.arange(nb) + 0.5) * 2.0
    r = sm.resid(c)
    assert r[10] == pytest.approx(0.0, abs=1e-12) and np.all(r[5:16] == 0.0)
    # smoothed over 5 bins (10 m): 1/5 in bins 28-32, 0 outside
    assert r[30] == pytest.approx(0.2) and r[28] == pytest.approx(0.2) and r[32] == pytest.approx(0.2)
    assert r[27] == pytest.approx(0.0, abs=1e-12) and r[33] == pytest.approx(0.0, abs=1e-12)
    # exclude lap 2: bin 30 has one lap left -> 0
    assert np.all(sm.resid(c, exclude_lap=2) == 0.0)
    # the median, not the mean: three laps 0, 0, 3 at bin 20 -> 0
    rows2 = np.zeros((3, nb))
    rows2[2, 20] = 3.0
    assert np.all(_hand_map(rows2, [1, 2, 3]).resid(c) == 0.0)


def test_resid_wraps_at_the_line():
    nb = 50
    rows = np.zeros((2, nb))
    rows[:, 0] = 1.0                        # the first bin, both laps
    sm = _hand_map(rows, [1, 2])
    c = (np.arange(nb) + 0.5) * 2.0
    r = sm.resid(c)
    # circular smoothing: bins 48, 49 (before the line) and 0, 1, 2 read 1/5
    for i in (48, 49, 0, 1, 2):
        assert r[i] == pytest.approx(0.2)
    assert r[47] == pytest.approx(0.0, abs=1e-12) and r[3] == pytest.approx(0.0, abs=1e-12)
    # unwrapped Lap Dist past the line or before it reads the same place
    assert sm.resid(np.array([1.0 + 100.0]))[0] == pytest.approx(r[0])
    assert sm.resid(np.array([-1.0]))[0] == pytest.approx(r[49])


def test_resid_never_nan():
    rows = np.zeros((2, 50))
    rows[:, 10] = 0.5
    sm = _hand_map(rows, [1, 2])
    got = sm.resid(np.array([np.nan, 21.0, np.inf]))
    assert np.all(np.isfinite(got)) and got[0] == 0.0 and got[2] == 0.0 and got[1] > 0
    assert np.all(_no_resid(sm).resid(np.array([21.0])) == 0.0)


def test_to_dict_has_the_summary_not_the_rows():
    _, _, sm = offset_file()
    d = sm.to_dict()
    for k in ("resid_rows", "resid_keys", "resid_len", "resid_ds", "resid_note"):
        assert k not in d
    assert set(d["residual"]) == {"bins", "laps", "rms", "note"}
    assert d["residual"]["laps"] == 6 and d["residual"]["bins"] == len(sm.resid_rows[0])
    assert d["residual"]["rms"] > 0 and d["residual"]["note"] is None
    s = json.dumps(d, allow_nan=False)               # no NaN anywhere
    assert len(s) < 2000                             # compact: no per-bin arrays
    back = I.SteerMap.from_dict(json.loads(s))
    assert back == sm and back.resid_rows is None    # the rows live in the map cache only


def test_inputs_version_is_4_and_invalidates_the_map_cache(monkeypatch):
    # 4 (UI plan Task 1): null ABS bins, kept corner rows, applied_share, wording
    assert I.INPUTS_VERSION == 4
    car, _, states = synthetic_file(SEEDS[0])
    own = SimpleNamespace(file="v.duckdb", mtime=1.0, size=2, meta={}, track="T", laps=states[:3])
    I._MAPS_CACHE.clear()
    m1 = I.fit_input_maps(own, [], car, car_key="k")
    assert I.fit_input_maps(own, [], car, car_key="k") is m1
    monkeypatch.setattr(I, "INPUTS_VERSION", 99)
    assert I.fit_input_maps(own, [], car, car_key="k") is not m1


def test_no_lap_dist_gives_zero_with_a_note():
    raws, _ = steer_states(SEEDS[0])
    states = [replace(lap_state(r), ld=None) for r in raws]
    sm = I.fit_steer_map(states)
    assert not isinstance(sm, str), sm
    assert sm.resid_rows is None and "Lap Dist" in (sm.resid_note or "")
    assert sm.to_dict()["residual"]["laps"] == 0 and "Lap Dist" in sm.to_dict()["residual"]["note"]
    # all-NaN Lap Dist on every lap: the same
    sm2 = I.fit_steer_map([replace(lap_state(r), ld=np.full(len(r["v"]), np.nan)) for r in raws])
    assert sm2.resid_rows is None and "Lap Dist" in sm2.resid_note
    # a map WITH rows on a line without lap_dist: r = 0 and the note
    raws_o, _, smo = offset_file()
    raw = raws_o[0]
    ln = SV.line_of(raw)
    ref = I.driven_on_line(ln, raw)
    ln.pop("lap_dist")
    got = I.inputs_on_line(None, ln, ln["v"], np.zeros(len(ln["s"])), None, I.InputMaps(None, None, smo, {}), ref,
                           absolute=True, smooth_pedals=False, lap_number=0)
    base = I.inputs_on_line(None, ln, ln["v"], np.zeros(len(ln["s"])), None,
                            I.InputMaps(None, None, _no_resid(smo), {}), ref, absolute=True, smooth_pedals=False)
    assert np.all(np.isfinite(got["steer"])) and np.array_equal(got["steer"], base["steer"])
    assert not got["steer_residual"]["applied"] and "Lap Dist" in got["steer_residual"]["note"]


def _red(name, track, states, meta=None):
    return SimpleNamespace(file=name, mtime=1.0, size=len(states), meta=meta or {}, track=track, laps=states)


def test_group_scope_residual_only_from_the_same_layout():
    """Own file with 2 laps (group scope): rows from own laps (keyed by lap
    number), from a group file of the same track and layout (keyed by file and
    lap, never excluded by the analysed lap's number), not from another track or
    a layout > 3 % longer."""
    car, _, states = synthetic_file(SEEDS[0])
    st = states[:6]
    own = _red("own.duckdb", "T", st[:2])
    same = _red("same.duckdb", "T", st[2:4])
    other_track = _red("other.duckdb", "U", st[4:6])
    longer = _red("long.duckdb", "T", [replace(s, ld=s.ld * 1.05) for s in st[4:6]])
    I._MAPS_CACHE.clear()
    maps = I.fit_input_maps(own, [own, same, other_track, longer], car, car_key="g")
    sm = maps.steer
    assert sm is not None, maps.refused
    assert list(sm.resid_keys) == [0, 1, "same.duckdb#2", "same.duckdb#3"]
    # analysing lap 0: its own row out, the same-numbered rows of other files stay
    rows_used = sm._resid_rows_for(0)
    assert rows_used.shape[0] == 3


def test_kept_file_lap_is_excluded_in_its_original():
    """A kept file (one lap of its original, same lap number) fitted on the
    group without itself: the original's laps count as own laps (int keys), so
    analysing the kept lap excludes its own copy in the original."""
    car, _, states = synthetic_file(SEEDS[0])
    st = states[:4]
    orig = _red("orig.duckdb", "T", st)
    kept = _red("kept.duckdb", "T", [st[2]], meta={"KeptFromFile": "orig.duckdb", "KeptLap": "2"})
    I._MAPS_CACHE.clear()
    sm = I.fit_input_maps(kept, [kept, orig], car, car_key="kp").steer
    assert sm is not None
    assert list(sm.resid_keys) == [0, 1, 2, 3]
    assert sm._resid_rows_for(2).shape[0] == 3


def _report():
    import importlib.util
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "tools" / "ideal_lap_report.py"
    spec = importlib.util.spec_from_file_location("ideal_lap_report_t11", p)
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    return R


def test_report_i5_steering_uses_the_fit_laps_residual():
    """I5: the even-lap map (fit laps only) + its residual, looked up at the test
    lap's own Lap Dist; the odd test laps are not among its rows. With C5 the
    steering error is well under the base map's on the offset file."""
    R = _report()
    car = synthetic_file(SEEDS[0])[0]
    _, states, _ = offset_file()
    ev, od = states[0::2], states[1::2]
    sm = I.fit_steer_map(ev)
    assert not isinstance(sm, str), sm
    assert list(sm.resid_keys) == [0, 2, 4]
    maps = I.InputMaps(None, None, sm, {})
    d = R._another_lap_arrays(car, maps, od[0])
    want = sm.steer(od[0].yaw / np.maximum(od[0].v, 5.0), od[0].gy) + sm.resid(d["ld"], exclude_lap=None)
    assert np.allclose(d["p_steer"], want, rtol=0, atol=1e-12)
    d0 = R._another_lap_arrays(car, I.InputMaps(None, None, _no_resid(sm), {}), od[0])
    assert not np.allclose(d["p_steer"], d0["p_steer"])
    c5 = R.another_lap(car, maps, od, "LMGT3", True)["steer"]["rms_lap"]
    base = R.another_lap(car, I.InputMaps(None, None, _no_resid(sm), {}), od, "LMGT3", True)["steer"]["rms_lap"]
    print(f"\nI5 steer rms_lap: base {base:.2f} c5 {c5:.2f} % of lock")
    assert base > I.LIMITS["steer_other"] and c5 < 0.5 * base
    # without a recorded Lap Dist: r = 0 (the cumsum stand-in is no place)
    dn = R._another_lap_arrays(car, maps, replace(od[0], ld=None))
    assert np.allclose(dn["p_steer"], d0["p_steer"], rtol=0, atol=1e-12)


def test_report_probe_block_reports_the_residual_summary():
    R = _report()
    _, states, _ = offset_file()
    sm = I.fit_steer_map(states[0::2])
    out = R.probe_block(I.InputMaps(None, None, sm, {}), states[0::2], states[1::2], car=None)
    assert out["steer_residual"] == sm.residual_summary() and out["steer_residual"]["laps"] == 3


def test_inputs_block_reproduces_without_the_analysed_lap(monkeypatch):
    """The app path: _inputs_block hands the analysed lap's number (raw["n"]) to
    reproduce and to the ideal's steering."""
    seen = {}
    real_rep, real_on = I.reproduce, I.inputs_on_line

    def rep(*a, **kw):
        seen["reproduce"] = kw.get("lap_number")
        return real_rep(*a, **kw)

    def on(*a, **kw):
        seen.setdefault("on_line", []).append(kw.get("lap_number"))
        return real_on(*a, **kw)
    monkeypatch.setattr(I, "reproduce", rep)
    monkeypatch.setattr(I, "inputs_on_line", on)
    car = synthetic_file(SEEDS[0])[0]
    raws, states, sm = offset_file()
    raw = raws[3]
    ln = SV.line_of(raw)
    ln["lap_dist_mono"] = ln["lap_dist"]
    n = len(ln["s"])
    blk = I.inputs_block(car, ln, raw, ln["v"], np.zeros(n), None, I.InputMaps(None, None, sm, {}), [],
                         float(n * ln["ds"]), "LMGT3", lambda a: a, np.arange(n), lambda *a: None, states)
    assert seen["reproduce"] == 3 and 3 in seen["on_line"], (seen, blk.get("reason"))
    assert blk["reproduce"]["steer_residual"]["applied"]


def test_applied_share_is_the_share_of_applied_points():
    raws, _, sm = offset_file()
    raw = raws[0]
    ln = SV.line_of(raw)
    ref = I.driven_on_line(ln, raw)
    n = len(ln["s"])

    def on(ln_, m):
        return I.inputs_on_line(None, ln_, ln_["v"], np.zeros(n), None, I.InputMaps(None, None, m, {}), ref,
                                absolute=True, smooth_pedals=False, lap_number=0)["steer_residual"]
    full = on(ln, sm)
    at = np.asarray(ln["lap_dist"], float) + sm.lag_s * np.asarray(ln["v"], float)
    want = float(sm.resid_applied(at, exclude_lap=0).mean())
    assert full["applied"] is True and full["applied_share"] == pytest.approx(want) and want > 0.5
    k = n // 4
    ln2 = dict(ln, lap_dist=np.r_[np.full(k, np.nan), np.asarray(ln["lap_dist"], float)[k:]])
    part = on(ln2, sm)
    want2 = float(sm.resid_applied(at[k:], exclude_lap=0).sum() / n)
    assert part["applied"] is True and part["applied_share"] == pytest.approx(want2) and want2 < want
    none = on(ln, _no_resid(sm))
    assert none["applied"] is False and none["applied_share"] == 0.0
    # it reaches the reproduce block
    assert _repro(raw, sm, 0)["steer_residual"]["applied_share"] == pytest.approx(want)


def test_resid_applied_counts_covered_bins_only():
    """Bins 0-24 have two laps, 25-49 one: r spills (smoothing) into 25-26 but
    is not applied there. The share counts the covered bins, not finite Lap Dist."""
    nb = 50
    rows = np.full((2, nb), np.nan)
    rows[:, :25] = 1.0
    rows[0, 25:] = 1.0
    sm = _hand_map(rows, [1, 2])
    c = (np.arange(nb) + 0.5) * 2.0
    got = sm.resid_applied(c)
    assert got[:25].all() and not got[25:].any()
    assert sm.resid(c)[25] > 0                              # the spill resid_applied leaves out
    assert not sm.resid_applied(np.array([np.nan, np.inf])).any()
    assert not sm.resid_applied(c, exclude_lap=2).any()     # one lap left: nothing applied
    assert sm.resid_applied(np.array([1.0 + 100.0, -1.0])).tolist() == [True, False]   # wraps


def test_resid_keys_never_pool_two_unknown_tracks():
    car, _, states = synthetic_file(SEEDS[0])
    st = states[:4]
    own = _red("own.duckdb", None, st[:2])
    other = _red("other.duckdb", None, st[2:4])
    assert I._resid_keys(own, [own, other]) == [0, 1, None, None]
    # the same with a known track pools (the rule can fail)
    own_t, other_t = _red("own.duckdb", "T", st[:2]), _red("other.duckdb", "T", st[2:4])
    assert I._resid_keys(own_t, [own_t, other_t]) == [0, 1, "other.duckdb#2", "other.duckdb#3"]


RMS_WORDS = "over all laps of the file (map-level), not the residual served to the analysed lap"


def test_residual_rms_is_documented_as_map_level():
    from pathlib import Path
    norm = lambda s: " ".join(s.split())  # noqa: E731
    assert RMS_WORDS in norm(I.SteerMap.residual_summary.__doc__)
    handoff = Path(__file__).resolve().parents[2] / "docs" / "HANDOFF.md"
    assert RMS_WORDS in norm(handoff.read_text(encoding="utf-8"))
