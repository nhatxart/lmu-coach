"""Regression 12/12/2026: the host tool (OPTIMAL_LINE.ps1 --file) and the app
built the ideal-lap store differently. The tool's tyre-v3 peaks came from
grip_profile.PROFILES_DIR (the container's /data path, C:\\data on the host)
instead of its --profiles-dir, so the same recording got another car-fit
fingerprint, and the tool's caches (named by it) were never served by
/optimal-line. Both now build it with ideal_store.store_for."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from urllib.parse import quote

from app import grip_profile, main
from app import ideal_store as ST
from app import optimal_line_api as OA
from app import optimal_line_file as OF
from app import track_corridor as tc
from app import track_topography as tt
from app.ideal_state import FileReduction, lap_state
from synthetic_ideal import true_car, line, perfect_laps
from synthetic_track import write_hilly_session
from test_optimal_line_file import RUN_KW

TOOL = Path(__file__).resolve().parents[1] / "tools" / "optimal_line.py"
NAME = "Synthetic Hill Ring-Synthetic Car #1-2026-11-01T10_00_00Z.duckdb"
MODEL = "Synthetic GT"
PEAKS = {"front": 5.34, "rear": 2.28}


def _tool():
    spec = importlib.util.spec_from_file_location("optimal_line_tool_store", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("ols")
    sess, ref, prof = d / "sessions", d / "reference_laps", d / "profiles"
    sess.mkdir(), ref.mkdir(), prof.mkdir()
    path = write_hilly_session(sess / NAME, lap_offsets=(0.0, 1.5, -1.5, 0.5), scoring_hold=True,
                               cross_offset_ticks=3, g_vert=True)
    path = next(sess.glob("*.duckdb"))          # the writer may change the name's case: the name on disk
    # the car's grip profile with tyre-v3 peaks, in the profiles folder
    gp = grip_profile.GripProfile(car_name=MODEL)
    gp.tire_fit_cache = {ax: {"fit": {"peak_slip_deg": v}} for ax, v in PEAKS.items()}
    (prof / f"{ST.safe_name(MODEL)}.json").write_text(json.dumps(gp.to_dict()), encoding="utf-8")
    raws, _, _ = perfect_laps(true_car(), line(), n_laps=8, rng=np.random.default_rng(4), place_sd=0.0, lap_sd=0.0)
    st = path.stat()
    red = FileReduction(file=path.name, mtime=st.st_mtime, size=st.st_size, meta={}, track="Synth", car_model=MODEL,
                        car_class="LMGT3", game_version="1.0", load_source="susp", grade_source="pos_y",
                        laps=[lap_state(r) for r in raws][:6])
    entry = dict(source="sessions", file=path.name, track="Synth", track_slug="synth", car_model=MODEL,
                 car_class="LMGT3", layout_len_m=3900.0, coordinate_system="world_metres", laps=[])
    c = tc.build_corridor([path], "synthetic-ols", "Synthetic", {})
    cor = c["layouts"][0]
    topo = tt.pick_layout(tt.build_topography([path], "synthetic", "Synthetic"), None)
    cor_id = {"slug": "synthetic", "length_m": round(cor["length_m"], 3), "rows": cor["rows"], "built": cor["built"]}
    layouts = lambda track, lap_len: (cor, cor_id, topo, {"built": "t0"})   # noqa: E731
    return dict(d=d, sess=sess, ref=ref, prof=prof, path=path, red=red, entry=entry, layouts=layouts)


def _synthetic(store, w):
    """The recording's reduction and index entry are synthetic (a fit needs
    slip angles of a known car); the construction, the folders and the
    tyre-v3 peaks stay as built."""
    store.reducer = lambda p: w["red"]
    store.indexer = lambda p: dict(w["entry"]) if p.name == w["path"].name else {"error": "other"}
    return store


def _tool_store(w):
    a = argparse.Namespace(sessions=str(w["sess"]), reference=str(w["ref"]), profiles_dir=w["prof"])
    return _synthetic(_tool()._store(a), w)


def _app_store(w, monkeypatch):
    monkeypatch.setattr(main, "OWN_SESSIONS_DIR", w["sess"])
    monkeypatch.setattr(main, "REFERENCE_LAPS_DIR", w["ref"])
    monkeypatch.setattr(grip_profile, "PROFILES_DIR", w["prof"])
    main._IDEAL_STORES.clear()
    return _synthetic(main._ideal_store(), w)


def test_tool_and_app_build_the_same_store(world, tmp_path, monkeypatch):
    # on the host grip_profile.PROFILES_DIR is the container path: no profile there
    monkeypatch.setattr(grip_profile, "PROFILES_DIR", tmp_path / "container_path")
    tool = _tool_store(world)
    assert tool.v3_peaks(MODEL) == pytest.approx(PEAKS)          # from --profiles-dir, not PROFILES_DIR
    assert [Path(p) for p in tool.sessions_dirs] == [world["sess"], world["ref"]]
    assert tool.root == world["prof"] / "ideal_lap"
    got_tool = tool.car_for_lap(world["path"], None)
    assert isinstance(got_tool, tuple), got_tool
    app = _app_store(world, monkeypatch)
    assert [Path(p) for p in app.sessions_dirs] == [Path(p) for p in tool.sessions_dirs]
    assert app.root == tool.root and app.v3_peaks(MODEL) == pytest.approx(PEAKS)
    got_app = app.car_for_lap(world["path"], None)
    assert got_app[1]["fingerprint"] == got_tool[1]["fingerprint"]
    # the peaks are part of it: without them it would differ (the old bug)
    red = world["red"]
    assert ST.fingerprint([red], PEAKS) != ST.fingerprint([red], None)
    main._IDEAL_STORES.clear()


def test_a_cache_written_by_the_tool_store_is_served(world, tmp_path, monkeypatch):
    monkeypatch.setattr(grip_profile, "PROFILES_DIR", tmp_path / "container_path")
    tool = _tool_store(world)
    OF.run_file(world["path"], tool, log=lambda *a: None, layouts=world["layouts"],
                profiles_dir=world["prof"], survey={}, **RUN_KW)
    app = _app_store(world, monkeypatch)
    monkeypatch.setattr(main, "_ideal_store", lambda: app)
    monkeypatch.setattr(OF, "default_layouts", world["layouts"])
    monkeypatch.setattr(tc, "load_survey", lambda *a, **k: {})
    assert OF.load_cached(world["path"], app, layouts=world["layouts"], survey={}) is not None

    OA._CACHE.clear()
    try:
        r = TestClient(main.app).get(f"/sessions/sessions/{quote(world["path"].name)}/optimal-line?lap_number=1")
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["status"] == "ok", j["reason"]
    finally:
        OA._CACHE.clear()
        main._IDEAL_STORES.clear()
