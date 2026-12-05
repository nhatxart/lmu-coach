"""Ideal inputs, phase 1-lite, Task 7: the `inputs` block of /ideal-lap
(design 2026-11-24-ideal-inputs-1lite-design.md §5).

The synthetic hilly ring is all throttle and no brake, so the REAL fit refuses
the brake map (and the throttle map: no coast samples). Controller ruling R5:
the schema test injects hand-set maps (ideal_inputs.fit_input_maps) so the
block is populated on the ring; a separate test keeps the real fit path. The
per-input refusals (no steering, brake stuck at 0, a spin) run analyse_lap on
the ring's lap with a modified raw."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from app import ideal_inputs as II
from app import ideal_lap, main
from app.ideal_state import GRID_HZ, lap_raw, load_reduction
from test_ideal_endpoint import FakeStore, _get, session  # noqa: F401  (session: fixture)
from test_ideal_solver import _car

INPUTS = {"status", "reason", "maps", "reproduce", "trace", "corners", "note"}
TRACE = {"brk_ref", "brk_ideal", "thr_ref", "thr_ideal", "steer_ref", "steer_ideal", "mode_ideal", "abs_ideal",
         "tc_ideal"}
NOTE = ("Ideal inputs on your own line: the brake and throttle that would drive the ideal lap's speed, from maps "
        "fitted on your laps of this recording; steering is a reference only.")


def CAR():
    return _car(mu=(1.6, 1.7), power=0.6)


def brake_never():
    """A brake map whose brake mode never starts on the ring (it needs -gxt > 5 g):
    ideal brake 0 everywhere = your brake, so it reproduces."""
    return II.BrakeMap(a=1.0, e0=5.0, e1=0.0, r2=0.98, rms_pct=1.0, n=500, abs_share=[0.0] * 5, cap=90.0,
                       scope="file")


def throttle_flat():
    """Coast far below, a low table: every drive point reads flat, as you drove the ring."""
    return II.ThrottleMap(table=list(np.linspace(0.01, 0.10, 10)), coast=[-5.0, 0.0, 0.0, 0.0], lag_s=0.0,
                          r2=0.9, rms_pct_part=5.0, n_bins=10, scope="file")


def steer_any():
    return II.SteerMap(a=2.0, b=1.0, c0=0.0, us=[0.01, 0.0], lock_p995=1.0, lag_s=0.0, r2_measured=0.97,
                       r2_us=0.96, n=500, scope="file")


def hand_maps(brake=True, throttle=True, steer=True):
    refused = {}
    if not brake:
        refused["brake"] = "fewer than 200 braking samples (brk > 3 %, throttle < 5 %, ABS off, |gy| < 0.4): 0"
    if not throttle:
        refused["throttle"] = "throttle map: fewer than 200 coast samples (throttle < 2 %): 0"
    if not steer:
        refused["steer"] = "no Yaw Rate in the recording (the steering map needs Steering Pos, Yaw Rate and Slip Angle)"
    return II.InputMaps(brake=brake_never() if brake else None, throttle=throttle_flat() if throttle else None,
                        steer=steer_any() if steer else None, refused=refused)


class RealReductionStore(FakeStore):
    """FakeStore whose _reduction is a real reduction of the file (the ring)."""

    def __init__(self, car, cache_dir):
        super().__init__(car)
        self.cache_dir = cache_dir

    def _reduction(self, path):
        return load_reduction(path, self.cache_dir)


@pytest.fixture
def real_store(session, monkeypatch, tmp_path):
    st = RealReductionStore(CAR(), tmp_path / "redcache")
    monkeypatch.setattr(main, "_ideal_store", lambda: st)
    II._MAPS_CACHE.clear()
    return st


# ── the endpoint ─────────────────────────────────────────────────────────────

def test_inputs_block_schema_and_lengths(session, real_store, monkeypatch):
    seen = {}

    def fake_fit(own, group, car, **kw):
        seen["own"], seen["group"] = own, group
        return hand_maps()

    monkeypatch.setattr(II, "fit_input_maps", fake_fit)
    d = _get(session, "ideal-lap", lap=1)
    assert d["status"] == "ok"
    b = d["inputs"]
    assert set(b) == INPUTS and set(b["trace"]) == TRACE
    assert b["note"] == NOTE
    assert b["status"] in ("ok", "partial")
    n = len(_get(session, "trackmap", lap=1)["driven_line"]["lap_dist"])
    tr = b["trace"]
    assert tr["brk_ref"] is not None and tr["thr_ref"] is not None
    assert all(v is None or len(v) == n for v in tr.values())
    # the hand-set pedal maps reproduce the ring (no brake, flat throttle)
    assert tr["brk_ideal"] is not None and tr["thr_ideal"] is not None
    assert b["reproduce"]["pass"]["brake"] and b["reproduce"]["pass"]["throttle"]
    assert max(tr["brk_ideal"]) == 0.0 and min(tr["thr_ideal"]) > 95.0
    assert set(b["maps"]) == {"brake", "throttle", "steer"} and b["maps"]["brake"]["a"] == 1.0
    assert set(tr["mode_ideal"]) <= {-1, 0, 1} and all(isinstance(x, bool) for x in tr["abs_ideal"])
    assert isinstance(b["corners"], list)
    # the file has 3 qualifying laps: own laps, no group
    assert len(seen["own"].laps) >= 3
    json.dumps(d, allow_nan=False)


def test_real_fit_on_the_ring_refuses_brake_with_a_reason(session, real_store):
    d = _get(session, "ideal-lap", lap=1)
    assert d["status"] == "ok"
    b = d["inputs"]
    assert set(b) == INPUTS
    assert b["maps"]["brake"] is None and b["trace"]["brk_ideal"] is None
    assert "brake" in b["reason"] and "braking samples" in b["reason"]
    assert b["status"] in ("insufficient_data", "partial")
    assert b["trace"]["brk_ref"] is not None
    json.dumps(d, allow_nan=False)


def test_refused_ideal_lap_has_inputs_none(session):
    d = _get(session, "ideal-lap", lap=1)               # the real store: no fit on the ring
    assert d["status"] == "insufficient_data" and "inputs" in d and d["inputs"] is None


def test_refusal_helper_has_inputs_none():
    assert ideal_lap._refusal("x")["inputs"] is None


def test_fit_exception_never_fails_the_ideal_lap(session, real_store, monkeypatch):
    def boom(*a, **kw):
        raise ValueError("bad maps")
    monkeypatch.setattr(II, "inputs_on_line", boom)
    monkeypatch.setattr(II, "fit_input_maps", lambda own, group, car, **kw: hand_maps())
    d = _get(session, "ideal-lap", lap=1)
    assert d["status"] == "ok" and d["ideal"] is not None
    b = d["inputs"]
    assert set(b) == INPUTS and b["status"] == "insufficient_data"
    assert b["reason"] == "ideal inputs failed: ValueError: bad maps"


# ── per-input refusals on the ring's lap (analyse_lap directly) ──────────────

def _ring_lap(path, n=1):
    from app.telemetry import load_telemetry_file
    laps = load_telemetry_file(path, grid_hz=GRID_HZ)
    return next(l for l in laps if int(l.lap_number) == n)


def _analyse(path, maps, mutate=None, others=None):
    lap = _ring_lap(path)
    raw = lap_raw(lap)
    if mutate:
        mutate(raw)
    store = FakeStore(CAR())
    car, info = store.car_for_lap(path)
    res = ideal_lap.analyse_lap(car, copy.deepcopy(info), raw, float(lap.lap_time_s), lap_len=None,
                                input_maps=maps, input_others=others or [], car_class="LMGT3")
    return res["inputs"]


def test_analyse_lap_without_maps_has_inputs_none(session):
    lap = _ring_lap(session)
    store = FakeStore(CAR())
    car, info = store.car_for_lap(session)
    res = ideal_lap.analyse_lap(car, info, lap_raw(lap), float(lap.lap_time_s))
    assert res["inputs"] is None


def test_v4_file_without_steering_is_partial(session):
    def no_steer(raw):
        raw["steer"], raw["yaw"] = None, None
    b = _analyse(session, hand_maps(steer=False), no_steer)
    assert b["status"] == "partial"
    assert b["trace"]["steer_ref"] is None and b["trace"]["steer_ideal"] is None
    assert b["trace"]["brk_ideal"] is not None and b["trace"]["thr_ideal"] is not None
    assert b["maps"]["steer"] is None
    assert "steer" in b["reason"] and "Yaw Rate" in b["reason"]
    json.dumps(b, allow_nan=False)


def test_brake_stuck_at_zero_is_refused_per_input(session):
    b = _analyse(session, hand_maps(brake=False))
    assert b["maps"]["brake"] is None and b["trace"]["brk_ideal"] is None and b["trace"]["abs_ideal"] is None
    assert b["trace"]["thr_ideal"] is not None and b["trace"]["brk_ref"] is not None
    assert b["status"] == "partial" and "braking samples" in b["reason"]
    assert b["reproduce"]["refused"]["brake"].startswith("fewer than 200 braking samples")


def test_neither_pedal_is_insufficient_data_but_steer_stays(session):
    maps = hand_maps(brake=False, throttle=False)
    b = _analyse(session, maps)
    assert b["status"] == "insufficient_data"
    assert b["trace"]["brk_ideal"] is None and b["trace"]["thr_ideal"] is None
    assert b["trace"]["mode_ideal"] is None
    assert b["maps"]["steer"] is not None                 # the steering map is still served


def test_reproduce_failure_drops_the_trace_keeps_map_and_rms(session):
    bad = hand_maps()
    # a brake map that brakes everywhere the ring slows: you never braked
    bad.brake = II.BrakeMap(a=1.0, e0=-0.5, e1=0.0, r2=0.9, rms_pct=1.0, n=500, abs_share=[0.0] * 5, cap=90.0,
                            scope="file")
    b = _analyse(session, bad)
    rms = b["reproduce"]["brake_rms"]
    assert rms is not None and rms > II.LIMITS["brake"]
    assert b["trace"]["brk_ideal"] is None and b["maps"]["brake"] is not None
    assert b["reproduce"]["refused"]["brake"] == "map does not reproduce your lap: brake RMS %.1f" % rms
    assert "map does not reproduce your lap: brake" in b["reason"]


def _spin(raw):
    """Steering pinned at +-1 (sawing) for 3 s a third into the lap."""
    st = np.asarray(raw["steer"], float).copy()
    k0 = len(st) // 3
    k1 = k0 + int(3 * GRID_HZ)
    st[k0:k1] = np.where(np.arange(k1 - k0) % 50 < 25, 1.0, -1.0)
    raw["steer"] = st


def test_spin_lap_never_500(session):
    """Review Focus 1: steering pinned at +-1 for 3 s on the analysed lap."""
    b = _analyse(session, hand_maps(), _spin)
    assert set(b) == INPUTS and b["status"] in ("ok", "partial", "insufficient_data")
    assert not b["reason"] or not b["reason"].startswith("ideal inputs failed")
    json.dumps(b, allow_nan=False)


def ring_steer_map(path):
    """A steering map hand-set to the ring's own steering: least squares of the
    analysed lap's 0.2 s smoothed Steering Pos on k = yaw / v and gy (us = [1, 0],
    so b multiplies gy), lag 0, over v > 12 m/s. (fit_steer_map on the ring
    serves the US form at R2 0.54: the ring's slip ramps along the corner while gy
    stays put, so the real fit does not reproduce the ring.)"""
    raw = lap_raw(_ring_lap(path))
    sm_ = lambda a: II.smooth(np.asarray(a, float), II.SMOOTH_N)   # noqa: E731
    v, yaw, st = sm_(raw["v"]), sm_(raw["yaw"]), sm_(raw["steer"])
    k = yaw / np.maximum(v, 5.0)
    gy = yaw * v / II.G
    m = (v > II.REPRO_V_MIN) & np.isfinite(k) & np.isfinite(st)
    a, b, c0 = np.linalg.lstsq(np.c_[k, gy, np.ones(len(k))][m], st[m], rcond=None)[0]
    return II.SteerMap(a=float(a), b=float(b), c0=float(c0), us=[1.0, 0.0],
                       lock_p995=float(np.percentile(np.abs(raw["steer"]), 99.5)), lag_s=0.0, r2_measured=0.99,
                       r2_us=0.99, n=int(m.sum()), scope="file")


def test_spin_refuses_steering_only(session):
    """Review Focus 1 (final review Important 3): with a steering map that
    REPRODUCES the clean ring lap (fitted on the ring itself), the spin lap
    refuses steering with a reason and leaves the pedal traces alone.
    PREVIOUSLY the hand-set steer_any() map already failed reproduce on the
    clean lap (16 % of lock), so the old test could not tell a spin apart.
    (At the time of writing: 10.4 % of lock clean, 104 % with the spin; the
    LMGT3 limit is 13.)"""
    maps = hand_maps()
    maps.steer = ring_steer_map(session)
    base = _analyse(session, maps)
    assert base["reproduce"]["pass"]["steer"] is True
    assert base["trace"]["steer_ideal"] is not None and "steer" not in (base["reproduce"]["refused"] or {})
    spun = _analyse(session, maps, _spin)
    assert spun["reproduce"]["pass"]["steer"] is False
    assert spun["trace"]["steer_ideal"] is None
    assert spun["reproduce"]["refused"]["steer"].startswith("map does not reproduce your lap: steer RMS")
    assert "steer" in spun["reason"]
    # the pedals do not depend on the steering
    assert spun["trace"]["brk_ideal"] == base["trace"]["brk_ideal"] and base["trace"]["brk_ideal"] is not None
    assert spun["trace"]["thr_ideal"] == base["trace"]["thr_ideal"] and base["trace"]["thr_ideal"] is not None
    json.dumps(spun, allow_nan=False)


# ── the trace's mode follows the kept pedals (UI plan Task 1) ─────────────────

def test_trace_mode_only_for_kept_pedals():
    mode = np.array([-1, -1, 0, 1, 1])
    near = np.arange(5)
    assert II._trace_mode(mode, near, True, True) == [-1, -1, 0, 1, 1]
    assert II._trace_mode(mode, near, False, True) == [None, None, 0, 1, 1]      # brake refused
    assert II._trace_mode(mode, near, True, False) == [-1, -1, 0, None, None]    # throttle refused
    assert II._trace_mode(mode, near, False, False) is None


def test_throttle_refused_drive_points_read_null(session, monkeypatch):
    # with the throttle map present the ideal drives on the ring; kept, its
    # drive points read 1
    tr = _analyse(session, hand_maps())["trace"]
    assert tr["thr_ideal"] is not None and 1 in tr["mode_ideal"] and None not in tr["mode_ideal"]
    # the same map refused by reproduce (an impossible limit): no throttle, no
    # TC, and the drive points read null; the brake is still kept
    monkeypatch.setitem(II.LIMITS, "throttle", -1.0)
    b = _analyse(session, hand_maps())
    tr = b["trace"]
    assert tr["thr_ideal"] is None and tr["tc_ideal"] is None and tr["brk_ideal"] is not None
    assert None in tr["mode_ideal"] and 1 not in tr["mode_ideal"]
    json.dumps(b, allow_nan=False)


def test_corner_mode_only_for_kept_pedals():
    mode = np.array([-1, 0, 1])
    assert list(II._corner_mode(mode, True, True)) == [-1, 0, 1]
    assert list(II._corner_mode(mode, True, False)) == [-1, 0, 0]
    assert list(II._corner_mode(mode, False, True)) == [0, 0, 1]
    assert II._corner_mode(mode, False, False) is None


def test_apex_line_never_from_a_refused_throttle_map(session, monkeypatch):
    # "you brake" everywhere (YOU_BRAKE below any pedal), so the apex line comes
    # wherever the ideal drives at its minimum: with the throttle kept it does
    monkeypatch.setattr(II, "YOU_BRAKE", -1.0)
    kept = _analyse(session, hand_maps())
    assert any(II.APEX_LINE in c["lines"] for c in kept["corners"])
    # the same map refused by reproduce: never
    monkeypatch.setitem(II.LIMITS, "throttle", -1.0)
    b = _analyse(session, hand_maps())
    assert b["trace"]["thr_ideal"] is None and b["corners"]
    assert not any(II.APEX_LINE in c["lines"] for c in b["corners"])


def test_json_has_no_nan(session):
    def nan_steer(raw):
        st = np.asarray(raw["steer"], float).copy()
        st[100:110] = np.nan
        raw["steer"] = st
    b = _analyse(session, hand_maps(), nan_steer)
    json.dumps(b, allow_nan=False)
    assert set(b) == INPUTS
    assert not (b["reason"] or "").startswith("ideal inputs failed")      # review minor 2: not the exception path


def test_corrections_use_the_other_laps(session, tmp_path):
    red = load_reduction(session, tmp_path / "c")
    b = _analyse(session, hand_maps(), others=red.laps)
    assert b["corners"]                                                  # review minor 3: the ring has corners
    for c in b["corners"]:
        assert set(c["corrections"]) == {"you", "laps_median", "flagged"}
    assert any(c["corrections"]["laps_median"] is not None for c in b["corners"])


def test_exception_blocks_are_not_cached(session, real_store, monkeypatch):
    """Review minor 4: a failed inputs block must not stick in ideal_lap._CACHE."""
    def boom(*a, **kw):
        raise RuntimeError("maps broke")
    monkeypatch.setattr(II, "fit_input_maps", boom)
    d = _get(session, "ideal-lap", lap=1)
    assert d["status"] == "ok" and d["inputs"]["reason"] == "ideal inputs failed: RuntimeError: maps broke"
    assert len(ideal_lap._CACHE) == 0
    # the block's own exception path (inputs_on_line raising) is not cached either
    monkeypatch.setattr(II, "fit_input_maps", lambda own, group, car, **kw: hand_maps())
    real_on_line = II.inputs_on_line
    monkeypatch.setattr(II, "inputs_on_line", boom)
    d = _get(session, "ideal-lap", lap=1)
    assert d["inputs"]["reason"].startswith("ideal inputs failed") and len(ideal_lap._CACHE) == 0
    # once the problem is gone the next request has a real block, and that one is cached
    monkeypatch.setattr(II, "inputs_on_line", real_on_line)
    d = _get(session, "ideal-lap", lap=1)
    assert not (d["inputs"]["reason"] or "").startswith("ideal inputs failed")
    assert len(ideal_lap._CACHE) == 1


# ── fit_input_maps and the store ─────────────────────────────────────────────

def _fake_states(n, ln0=0):
    return [SimpleNamespace(lap_number=ln0 + i) for i in range(n)]


def _patch_fits(monkeypatch, calls):
    def rec(kind):
        def f(states, *a, scope="file", **kw):
            calls.append((kind, len(states), scope))
            return f"refused {kind}"
        return f
    monkeypatch.setattr(II, "fit_brake_map", rec("brake"))
    monkeypatch.setattr(II, "fit_throttle_map", rec("throttle"))
    monkeypatch.setattr(II, "fit_steer_map", rec("steer"))


def test_fit_input_maps_file_scope_with_three_laps(monkeypatch):
    II._MAPS_CACHE.clear()
    calls = []
    _patch_fits(monkeypatch, calls)
    own = SimpleNamespace(file="a.duckdb", mtime=1.0, size=10, laps=_fake_states(3))
    other = SimpleNamespace(file="b.duckdb", mtime=1.0, size=10, laps=_fake_states(4))
    m = II.fit_input_maps(own, [own, other], object())
    assert {c[2] for c in calls} == {"file"} and {c[1] for c in calls} == {3}
    assert m.brake is None and m.refused["brake"] == "refused brake"
    # cached: a second call fits nothing
    II.fit_input_maps(own, [own, other], object())
    assert len(calls) == 3


def test_fit_input_maps_group_scope_with_fewer_laps(monkeypatch):
    II._MAPS_CACHE.clear()
    calls = []
    _patch_fits(monkeypatch, calls)
    own = SimpleNamespace(file="a.duckdb", mtime=1.0, size=10, laps=_fake_states(2))
    other = SimpleNamespace(file="b.duckdb", mtime=1.0, size=10, laps=_fake_states(4))
    II.fit_input_maps(own, [own, other], object())
    assert {c[2] for c in calls} == {"group"} and {c[1] for c in calls} == {6}


def test_kept_lap_is_not_pooled_twice_with_its_original(monkeypatch):
    """Review Important 1: a kept file (1 lap, KeptFromFile) whose original is in
    the group fits on the group alone; the original already holds that lap."""
    II._MAPS_CACHE.clear()
    calls = []
    _patch_fits(monkeypatch, calls)
    kept = SimpleNamespace(file="kept.duckdb", mtime=1.0, size=5, laps=_fake_states(1, 7),
                           meta={"KeptFromFile": "orig.duckdb"})
    orig = SimpleNamespace(file="orig.duckdb", mtime=1.0, size=10, laps=_fake_states(4))
    other = SimpleNamespace(file="b.duckdb", mtime=1.0, size=10, laps=_fake_states(2))
    II.fit_input_maps(kept, [orig, other], object())
    assert {c[1] for c in calls} == {6} and {c[2] for c in calls} == {"group"}     # 4 + 2, not 1 + 4 + 2
    # original not in the group (deleted): the kept lap counts
    II._MAPS_CACHE.clear()
    calls.clear()
    II.fit_input_maps(kept, [other], object())
    assert {c[1] for c in calls} == {3} and {c[2] for c in calls} == {"group"}


def test_fit_input_maps_without_laps_refuses_every_input():
    II._MAPS_CACHE.clear()
    m = II.fit_input_maps(SimpleNamespace(car_model="x"), [], object())
    assert m.brake is None and m.throttle is None and m.steer is None
    assert set(m.refused) == {"brake", "throttle", "steer"}


def test_group_reductions(tmp_path, monkeypatch):
    from app.ideal_store import IdealStore, Refusal
    st = IdealStore(tmp_path / "root", [tmp_path], reducer=lambda p: SimpleNamespace(file=p.name),
                    indexer=lambda p: {})
    monkeypatch.setattr(st, "group_for", lambda p: SimpleNamespace(
        files=["a.duckdb", "b.duckdb"], paths=[str(tmp_path / "a.duckdb"), str(tmp_path / "b.duckdb")]))
    assert [r.file for r in st.group_reductions(tmp_path / "a.duckdb")] == ["a.duckdb", "b.duckdb"]
    monkeypatch.setattr(st, "group_for", lambda p: Refusal("no"))
    assert st.group_reductions(tmp_path / "a.duckdb") == []
