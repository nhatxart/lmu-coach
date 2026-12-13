"""GET /sessions/{source}/{file}/optimal-line (design 12/4/2026 §8, R7, R8 D3;
plan Task 9) on the synthetic hilly ring with a corridor built from it and a
store fake with a known car (as test_optimal_line_file.py). The endpoint only
reads the cache run_file writes; small iteration caps keep it fast."""
import math
import os
import shutil
from urllib.parse import quote

import duckdb
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import grip_profile, main
from app import optimal_line as OL
from app import optimal_line_api as OA
from app import optimal_line_file as OF
from app import public_laptimes as PL
from app import track_corridor as tc
from app import track_topography as tt
from synthetic_track import write_hilly_session
from test_ideal_solver import _car
from test_optimal_line_file import RUN_KW, FakeStore

NAME = "Synthetic Hill Ring-Synthetic Car #1-2026-11-01T10_00_00Z.duckdb"


@pytest.fixture(scope="module")
def ring(tmp_path_factory):
    d = tmp_path_factory.mktemp("ola")
    sess = d / "sessions"
    sess.mkdir()
    path = write_hilly_session(sess / NAME, lap_offsets=(0.0, 1.5, -1.5, 0.5), scoring_hold=True,
                               cross_offset_ticks=3, g_vert=True)
    c = tc.build_corridor([path], "synthetic-ola", "Synthetic", {})
    cor = c["layouts"][0]
    topo = tt.pick_layout(tt.build_topography([path], "synthetic", "Synthetic"), None)
    cor_id = {"slug": "synthetic", "length_m": round(cor["length_m"], 3), "rows": cor["rows"], "built": cor["built"]}
    layouts = lambda track, lap_len: (cor, cor_id, topo, {"built": "t0"})   # noqa: E731
    store = FakeStore(_car(mu=(1.6, 1.7), power=0.6))
    return dict(d=d, sess=sess, path=path, cor=cor, topo=topo, layouts=layouts, store=store,
                prof=d / "profiles", ran=[])


@pytest.fixture
def app_env(ring, monkeypatch):
    monkeypatch.setattr(main, "OWN_SESSIONS_DIR", ring["sess"])
    monkeypatch.setattr(main, "REFERENCE_LAPS_DIR", ring["d"] / "none")
    monkeypatch.setattr(main, "_ideal_store", lambda: ring["store"])
    monkeypatch.setattr(grip_profile, "PROFILES_DIR", ring["prof"])
    monkeypatch.setattr(OF, "default_layouts", ring["layouts"])
    monkeypatch.setattr(tc, "load_survey", lambda *a, **k: {})
    OA._CACHE.clear()
    yield ring
    OA._CACHE.clear()


def _get(name, what="optimal-line", q="?lap_number=1"):
    r = TestClient(main.app).get(f"/sessions/sessions/{quote(name)}/{what}{q}")
    assert r.status_code == 200, r.text
    return r.json()


def _run(ring):
    if not ring["ran"]:
        ring["ran"].append(OF.run_file(ring["path"], ring["store"], log=lambda *a: None, layouts=ring["layouts"],
                                       profiles_dir=ring["prof"], survey={}, **RUN_KW))
    return ring["ran"][0]


def _seg_dist(p, poly):
    """Distance of each point in p (k, 2) from the polyline poly (m, 2)."""
    a, b = poly[:-1], poly[1:]
    ab = b - a
    out = []
    for q in p:
        t = np.clip(np.sum((q - a) * ab, axis=1) / np.maximum(np.sum(ab * ab, axis=1), 1e-12), 0, 1)
        out.append(np.min(np.hypot(*(a + t[:, None] * ab - q).T)))
    return np.asarray(out)


def test_frame_fit_recovers_reflection_and_rotation():
    rng = np.random.default_rng(1)
    w = rng.uniform(-500, 500, (300, 2))
    th = math.radians(33.0)
    A = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) @ np.diag([1.0, -1.0])
    b = np.array([12.5, -40.0])
    t = w @ A.T + b
    A2, b2, rms = OL.frame_fit(w, t + rng.normal(0, 0.05, t.shape))
    assert np.allclose(A2, A, atol=1e-3) and np.allclose(b2, b, atol=0.05) and rms < 0.1
    assert np.linalg.det(A2) < 0                                     # the reflection is kept
    _, _, rms_bad = OL.frame_fit(w, rng.uniform(-500, 500, (300, 2)))
    assert rms_bad > OL.FRAME_RMS_MAX_M
    assert OL.frame_fit(w[:2], t[:2])[2] == math.inf


def test_not_computed_before_the_tool_with_the_corridor(app_env, tmp_path, monkeypatch):
    monkeypatch.setattr(grip_profile, "PROFILES_DIR", tmp_path / "empty")
    j = _get(NAME)
    assert j["status"] == "not_computed", j["reason"]
    # the name on disk: duckdb 1.1.3 on a Windows host writes it lower-cased
    on_disk = next(app_env["sess"].glob("*.duckdb")).name
    assert j["command"] == f'backend\\tools\\OPTIMAL_LINE.ps1 --file "{on_disk}"'
    assert j["line"] is None and j["optimal"] is None
    cor = j["corridor"]
    N = app_env["cor"]["rows"]
    for k in ("left", "right", "left_known", "right_known", "left_bound", "right_bound"):
        assert len(cor[k]) == N, k
    assert set(cor["coverage"]) >= {"both", "none"}
    assert j["frame"]["rms_m"] <= OL.FRAME_RMS_MAX_M


def test_corridor_edges_align_with_the_trackmap(app_env, tmp_path, monkeypatch):
    monkeypatch.setattr(grip_profile, "PROFILES_DIR", tmp_path / "empty")
    j = _get(NAME)
    tm = _get(NAME, "trackmap")
    assert tm["has_edges"]
    for side in ("left", "right"):
        poly = np.column_stack([tm["track"][f"{side}_x"], tm["track"][f"{side}_z"]])
        pts = np.asarray(j["corridor"][side], float)[np.asarray(j["corridor"][f"{side}_known"], bool)]
        assert len(pts) > 0.5 * app_env["cor"]["rows"], side
        d = _seg_dist(pts[::3], poly)
        assert np.median(d) < 0.5 and np.percentile(d, 95) < 0.5, (side, np.median(d), d.max())


def test_ok_after_run_file(app_env):
    res = _run(app_env)
    j = _get(NAME)
    assert j["status"] == "ok", j["reason"]
    o = j["optimal"]
    for k in ("time_model_s", "line_gain_s", "line_gain_range_s", "converged", "deterministic", "model",
              "within_uncertainty"):
        assert k in o, k
    assert o["model"] == "stage1"
    assert o["time_model_s"] == pytest.approx(res["time_s"], abs=1e-3)
    assert j["driven"]["time_model_s"] == pytest.approx(res["laps"]["1"], abs=1e-3)
    ln = j["line"]
    assert len(ln["x"]) == len(ln["z"]) == len(ln["lap_dist"]) == len(ln["n"]) == len(ln["v_kmh"]) == len(ln["t"])
    assert ln["t"][0] == 0 and ln["t"][-1] < o["time_model_s"] and np.all(np.diff(ln["t"]) > 0)
    # the line lies inside the corridor's bounds on the map
    lb, rb = np.asarray(j["corridor"]["left_bound"]), np.asarray(j["corridor"]["right_bound"])
    poly = np.column_stack([ln["x"], ln["z"]])
    tm = _get(NAME, "trackmap")
    dl = np.column_stack([tm["driven_line"]["x"], tm["driven_line"]["z"]])
    assert np.median(_seg_dist(poly[::10], dl)) < 5.0              # the same frame as the driven line
    assert len(lb) == len(rb)
    for row in j["corners"]:
        for k in ("gain_s", "spread_s", "within_uncertainty", "turn_in", "apex", "exit", "edge_limited",
                  "extrapolated", "apex_shift_m"):
            assert k in row, k
    assert j["t_est_s"] == pytest.approx(j["lap_time_s"] - o["line_gain_s"], abs=2e-3)
    assert j["confidence"] in ("high", "medium", "low") and isinstance(j["notes"], list)
    assert j["limits"] is not None and "cap_binding_share" in j["limits"]
    assert "t_est_ideal_s" in j and "public" in j and "public_check" in j and "inputs" in j


def test_public_check_flag_passes_through(app_env, monkeypatch):
    _run(app_env)
    lap_t = {int(k): v for k, v in app_env["ran"][0]["lap_times_s"].items()}[1]
    monkeypatch.setattr(PL, "match", lambda *a, **k: {"car_best_s": None, "class_ref_s": lap_t * 1.05,
                                                      "class_ref_patch": "1.42", "tab": "t", "car": None})
    j = _get(NAME)
    assert j["status"] == "ok", j["reason"]
    assert j["public_check"] == "faster_than_public_best" and j["confidence"] == "low"
    assert j["public"]["kind"] == "class" and j["public"]["reference_s"] == pytest.approx(lap_t * 1.05)
    assert any("beats the public best" in s for s in j["notes"])


def test_cache_matches_a_copy_with_its_mtime_and_stale_is_not_computed(app_env, tmp_path, monkeypatch):
    """The cache identity is the recording's stem, size and mtime: the same
    file seen through another folder (the Docker mount) matches, also when that
    file system hands back the mtime truncated to whole seconds; a changed
    file is stale -> not_computed, never the old line."""
    _run(app_env)
    mount = tmp_path / "mount"
    mount.mkdir()
    cp = mount / NAME
    shutil.copy2(app_env["path"], cp)
    monkeypatch.setattr(main, "OWN_SESSIONS_DIR", mount)
    assert _get(NAME)["status"] == "ok"
    st = os.stat(app_env["path"])
    # a coarser clock on the mount: whole seconds
    os.utime(cp, ns=(st.st_atime_ns, (st.st_mtime_ns // 10 ** 9) * 10 ** 9))
    OA._CACHE.clear()
    assert OF.stamp_matches({"mtime_ns": st.st_mtime_ns, "size": st.st_size}, OF._file_stamp(cp))
    assert _get(NAME)["status"] == "ok"
    # touched: stale
    os.utime(cp, ns=(st.st_atime_ns, st.st_mtime_ns + 2 * 10 ** 9))
    j = _get(NAME)
    assert j["status"] == "not_computed" and j["line"] is None and j["corridor"] is not None


def test_native_like_file_without_positions_is_insufficient(app_env, tmp_path, monkeypatch):
    sess = tmp_path / "s"
    sess.mkdir()
    name = "Synthetic Hill Ring-Native-2026-11-02T10_00_00Z.duckdb"
    p = write_hilly_session(sess / name, lap_offsets=(0.0, 1.0))
    con = duckdb.connect(str(p))
    con.execute('DROP TABLE "Pos X"')
    con.execute('DROP TABLE "Pos Z"')
    con.close()
    monkeypatch.setattr(main, "OWN_SESSIONS_DIR", sess)
    j = _get(name, q="?lap_number=0")
    assert j["status"] == "insufficient_data"
    assert "Pos X" in j["reason"]


def test_public_sheet_reimport_refreshes_the_cached_response(app_env, tmp_path, monkeypatch):
    """Review fix round 1 (1): the public sheet's stat is in the response key,
    so a re-import refreshes public / public_check / confidence."""
    _run(app_env)
    sheet = tmp_path / "public_laptimes.json"
    monkeypatch.setattr(PL, "default_path", lambda: sheet)
    monkeypatch.setattr(PL, "match", lambda *a, **k: None)
    j0 = _get(NAME)
    assert j0["status"] == "ok" and j0["public"] is None
    lap_t = {int(k): v for k, v in app_env["ran"][0]["lap_times_s"].items()}[1]
    monkeypatch.setattr(PL, "match", lambda *a, **k: {"car_best_s": None, "class_ref_s": lap_t * 1.05,
                                                      "class_ref_patch": "1.42", "tab": "t", "car": None})
    tm = _get(NAME, "trackmap")
    args = (app_env["path"], tm.get("lap_number", 1), app_env["store"], len(tm["driven_line"]["x"]), j0["frame"])
    k0 = OA._cache_key(*args)
    sheet.write_text("{}", encoding="utf-8")                 # the re-import
    k1 = OA._cache_key(*args)
    assert k0 != k1 and k1 == OA._cache_key(*args)
    # a response cached under the old key is not served after the re-import
    OA._CACHE[k0] = dict(j0)
    j1 = _get(NAME)
    assert j1["public"] is not None and j1["public_check"] == "faster_than_public_best"
    assert j1["confidence"] == "low"


def test_trackmap_frame_is_in_the_response_key(app_env):
    """Review fix round 1 (2): another /trackmap frame (here shifted 10 m) is
    another response, not the cached one in the old frame."""
    _run(app_env)
    tm = _get(NAME, "trackmap")
    p, st = app_env["path"], app_env["store"]
    a = OA.build_optimal_line(p, 1, st, tm)
    assert a["status"] == "ok", a["reason"]
    tm2 = dict(tm, driven_line=dict(tm["driven_line"], x=[v + 10.0 for v in tm["driven_line"]["x"]]))
    b = OA.build_optimal_line(p, 1, st, tm2)
    assert b["status"] == "ok", b["reason"]
    assert b["frame"]["b"][0] == pytest.approx(a["frame"]["b"][0] + 10.0, abs=0.05)
    assert np.allclose(np.asarray(b["line"]["x"]) - np.asarray(a["line"]["x"]), 10.0, atol=0.02)
    n = len(tm["driven_line"]["x"])
    assert OA._cache_key(p, 1, st, n, a["frame"]) != OA._cache_key(p, 1, st, n, b["frame"])
    # a response cached under the first frame is not served for the second
    OA._CACHE[OA._cache_key(p, tm.get("lap_number", 1), st, n, a["frame"])] = dict(a)
    c = OA.build_optimal_line(p, 1, st, tm2)
    assert c["frame"]["b"] == b["frame"]["b"]


def test_ideal_lap_and_optimal_solve_once_and_payload_unchanged(app_env, monkeypatch):
    """Review fix round 1 (4, 5): one build_ideal_lap per request (its block
    goes to compare_inputs), and the optimal line solved once (compare's solve
    reused); the line equals a separate solve of the cached n."""
    from app import grip_envelope as GE
    from app import ideal_lap as IL
    res = _run(app_env)
    real_il, real_solved, il_calls, opt_calls = IL.build_ideal_lap, OF._solved, [], []
    cor_a = OL._arrays(app_env["cor"])
    n_o = OL.clip_to_bounds(cor_a, res["n"])[0]

    def il(*a, **k):
        il_calls.append(k.get("points"))
        return real_il(*a, **k)

    def solved(car, cor, topo, n):
        if np.allclose(np.asarray(n, float), n_o):
            opt_calls.append(1)
        return real_solved(car, cor, topo, n)

    monkeypatch.setattr(IL, "build_ideal_lap", il)
    monkeypatch.setattr(OF, "_solved", solved)
    j = _get(NAME)
    assert j["status"] == "ok", j["reason"]
    assert len(il_calls) == 1, il_calls
    assert len(opt_calls) == 1, opt_calls
    env, ya = res.get("grip_envelope"), res.get("yaw_envelope")
    car = app_env["store"].car
    sl = real_solved(GE.CappedCar(car, env, ya) if (env or ya) else car, cor_a, OL._arrays(app_env["topo"]), n_o)
    assert j["line"]["v_kmh"] == OA._r(3.6 * sl["v"])
    assert j["line"]["t"] == OA._r(np.concatenate([[0.0], np.cumsum(sl["dt"][:-1])]), 3)
    assert j["line"]["n"] == OA._r(sl["ln"]["n"], 3) and j["line"]["binding"] == [str(b) for b in sl["binding"]]
    assert "_opt_solve" not in j


def test_unknown_lap_is_said_as_such(app_env):
    """Review fix round 1 (6): a lap with no Lap row, not a frame-fit RMS."""
    j = _get(NAME, q="?lap_number=99")
    assert j["status"] == "insufficient_data"
    assert "lap 99 has no Lap row in this recording" in j["reason"], j["reason"]


def test_incomplete_lap_is_refused_as_the_ideal_lap_does(app_env, monkeypatch):
    """12/12/2026 final review (COTA L22, 12 s of a lap the recording ends
    during): an incomplete lap is insufficient_data, never a t_est."""
    import dataclasses
    _run(app_env)
    tm = _get(NAME, "trackmap")
    real = OF.file_laps

    def laps_with_1_incomplete(path, survey=None):
        laps, qual = real(path, survey)
        return [dataclasses.replace(l, is_complete=False) if int(l.lap_number) == 1 else l for l in laps], qual

    monkeypatch.setattr(OF, "file_laps", laps_with_1_incomplete)
    OA._CACHE.clear()
    j = OA.build_optimal_line(app_env["path"], 1, app_env["store"], tm)
    assert j["status"] == "insufficient_data"
    assert "lap 1 is not a complete lap (the recording ends during it)" in j["reason"]
    assert j.get("t_est_s") is None


def test_command_for_refuses_unquotable_names():
    assert OA.command_for("a b.duckdb") == 'backend\\tools\\OPTIMAL_LINE.ps1 --file "a b.duckdb"'
    for bad in ('a".duckdb', "a`b.duckdb", "a$b.duckdb", "a\nb.duckdb"):
        assert OA.command_for(bad) is None, bad
        assert OA.command_for(bad, "reference_laps") is None, bad


def test_stamp_matches():
    a = {"mtime_ns": 1_700_000_000_123_456_700, "size": 10}
    assert OF.stamp_matches(a, dict(a))
    assert OF.stamp_matches(a, {"mtime_ns": 1_700_000_000_000_000_000, "size": 10})     # truncated to s
    assert OF.stamp_matches(a, {"mtime_ns": 1_700_000_000_123_456_000, "size": 10})     # truncated to us
    assert not OF.stamp_matches(a, {"mtime_ns": 1_700_000_001_000_000_000, "size": 10})
    assert not OF.stamp_matches(a, {"mtime_ns": a["mtime_ns"], "size": 11})
    assert not OF.stamp_matches(None, a)
