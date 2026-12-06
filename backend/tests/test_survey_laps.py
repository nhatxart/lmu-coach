"""Survey laps (optimal line design 12/4/2026 §3.5): the list in
data/track_reference/survey_laps.json, its exclusion from the ideal-lap fits
(reductions, so car fits and input maps) and from the corridor's driven_side.
Every test uses its own survey file under tmp_path, never the real list."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from app import ideal_state as IS
from app import ideal_store as ST
from app import track_corridor as tc
from synthetic_track import write_hilly_session

TOOLS = Path(__file__).resolve().parents[1] / "tools"


# ── the list ─────────────────────────────────────────────────────────────────

def test_survey_roundtrip(tmp_path):
    p = tmp_path / "survey_laps.json"
    assert tc.load_survey(p) == {}                      # no file: empty list
    tc.add_survey("a.duckdb", [2, 3], path=p)
    tc.add_survey("a.duckdb", [5], path=p)              # adds to the file's laps
    tc.add_survey("b.duckdb", None, path=p)             # every lap
    sv = tc.load_survey(p)
    assert sv == {"a.duckdb": {2, 3, 5}, "b.duckdb": None}
    assert tc.is_survey("a.duckdb", 3, sv) and not tc.is_survey("a.duckdb", 4, sv)
    assert tc.is_survey("b.duckdb", 0, sv) and tc.is_survey("b.duckdb", 99, sv)
    assert not tc.is_survey("c.duckdb", 1, sv)
    tc.add_survey("b.duckdb", [1], path=p)              # None (all) absorbs a list
    tc.add_survey("a.duckdb", None, path=p)
    assert tc.load_survey(p) == {"a.duckdb": None, "b.duckdb": None}
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d == {"entries": [{"file": "a.duckdb", "laps": None}, {"file": "b.duckdb", "laps": None}]}


def test_survey_file_damaged_or_odd(tmp_path):
    p = tmp_path / "survey_laps.json"
    p.write_text("{not json", encoding="utf-8")
    assert tc.load_survey(p) == {}                      # unreadable: no survey laps, no crash
    p.write_text(json.dumps({"entries": [{"file": "x.duckdb", "laps": [1, 1, 2]},
                                         {"laps": [3]}, "junk"]}), encoding="utf-8")
    assert tc.load_survey(p) == {"x.duckdb": {1, 2}}


def test_committed_survey_list_is_valid():
    p = Path(__file__).resolve().parents[2] / "data" / "track_reference" / "survey_laps.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert isinstance(d.get("entries"), list)


def test_tool_survey_arg():
    sys.path.insert(0, str(TOOLS))
    try:
        import build_track_reference as btr
    finally:
        sys.path.remove(str(TOOLS))
    assert btr.parse_survey_arg("Fuji-x.duckdb") == ("Fuji-x.duckdb", None)
    assert btr.parse_survey_arg("Fuji-x.duckdb:2,4") == ("Fuji-x.duckdb", [2, 4])
    assert btr.parse_survey_arg(r"C:\rec\Fuji-x.duckdb:3") == ("Fuji-x.duckdb", [3])
    assert btr.parse_survey_arg(r"C:\rec\Fuji-x.duckdb") == ("Fuji-x.duckdb", None)
    with pytest.raises(ValueError):
        btr.parse_survey_arg("Fuji-x.duckdb:a,b")
    lay = {"length_m": 1200.0, "coverage": {"both": 0.9, "left_only": 0.05, "right_only": 0.025,
                                            "none": 0.025},
           "unstable": [True] + [False] * 9, "sources": {"files": 2, "laps": 5, "survey_files": 1}}
    assert btr.corridor_line("fuji", lay) == ("corridor: fuji L=1200 both=90.0% left_only=5.0% "
                                              "right_only=2.5% none=2.5% unstable=10.0% files=2 survey=1")


# ── exclusion from the ideal-lap fits ────────────────────────────────────────

@pytest.fixture(scope="module")
def ring(tmp_path_factory):
    d = tmp_path_factory.mktemp("svsess")
    return write_hilly_session(d / "ring.duckdb", lap_offsets=(0.0, 1.5, -1.5))


def test_survey_excluded_from_reduction(ring, tmp_path):
    """load_reduction drops survey laps, and the npz cache key follows the
    list (a cached reduction must not keep a lap listed after it was made)."""
    cache = tmp_path / "cache"
    full = IS.load_reduction(ring, cache, survey={})
    laps = [s.lap_number for s in full.laps]
    assert len(laps) >= 2, laps
    one = laps[1]
    part = IS.load_reduction(ring, cache, survey={ring.name: {one}})
    assert [s.lap_number for s in part.laps] == [n for n in laps if n != one]
    none = IS.load_reduction(ring, cache, survey={ring.name: None})
    assert none.laps == []
    # another file's entry does not touch this one (and reuses its cache)
    again = IS.load_reduction(ring, cache, survey={"other.duckdb": None})
    assert [s.lap_number for s in again.laps] == laps
    assert len(list(cache.glob("*.npz"))) == 3


def test_survey_follows_a_kept_lap(ring, tmp_path):
    """A kept lap (metadata KeptFromFile, its lap number kept) of a survey lap
    stays a survey lap: the list names the original."""
    import shutil
    import duckdb
    kept = tmp_path / "kept.duckdb"
    shutil.copy(ring, kept)
    con = duckdb.connect(str(kept))
    try:
        con.execute("INSERT INTO metadata VALUES ('KeptFromFile', ?)", [ring.name])
    finally:
        con.close()
    cache = tmp_path / "cache"
    assert IS.load_reduction(kept, cache, survey={}).laps
    assert IS.load_reduction(kept, cache, survey={ring.name: None}).laps == []


def test_survey_excluded_from_fit(ring, tmp_path):
    """A store whose survey list names every lap of the only file: the file has
    no qualifying laps, so the fit refuses with a reason (no crash); the
    reduction the fit and the input maps read has no lap."""
    sv = tmp_path / "survey_laps.json"
    tc.add_survey(ring.name, None, path=sv)
    store = ST.IdealStore(tmp_path / "root", [ring.parent], survey_path=sv)
    red = store._reduction(ring)
    assert red.laps == []
    g = store.group_for(ring)
    assert isinstance(g, ST.Refusal)
    assert "no qualifying laps" in g.reason
    assert store.group_reductions(ring) == []
    # the list changed (one lap only): the store's in-memory reduction follows
    sv.write_text(json.dumps({"entries": []}), encoding="utf-8")
    import os
    os.utime(sv, ns=(sv.stat().st_atime_ns, sv.stat().st_mtime_ns + 10_000_000))
    assert len(store._reduction(ring).laps) >= 2


def test_survey_in_input_maps_cache_key():
    """ideal_inputs caches maps per reduction identity: dropping a survey lap
    changes the reduction's laps but not its file/mtime/size."""
    from types import SimpleNamespace
    from app import ideal_inputs as II
    a = SimpleNamespace(file="f", mtime=1.0, size=2, laps=[SimpleNamespace(lap_number=n) for n in (1, 2, 3)])
    b = SimpleNamespace(file="f", mtime=1.0, size=2, laps=[SimpleNamespace(lap_number=n) for n in (1, 3)])
    assert II._ident(a) != II._ident(b)


# ── corridor ─────────────────────────────────────────────────────────────────

def test_survey_used_for_edges_not_driven_side(tmp_path):
    """A survey lap at lat -5.5 measures the left edge (w_left 6.0) where no
    racing lap goes left, but it does not widen driven_left."""
    path = write_hilly_session(tmp_path / "edge.duckdb", lap_offsets=(1.0, 2.0, -5.5))
    c_all = tc.build_corridor([path], "synthetic-survey", "Synthetic", {})
    laps_sv = {path.name: {2}}
    c_sv = tc.build_corridor([path], "synthetic-survey", "Synthetic", laps_sv)
    assert c_all is not None and c_sv is not None
    la, ls = c_all["layouts"][0], c_sv["layouts"][0]
    s = np.asarray(tt_rows(ls))
    mid = (s > 100) & (s < 300)
    wl = np.asarray([np.nan if v is None else v for v in ls["w_left"]], float)
    assert np.allclose(wl[mid], 6.0, atol=0.05)
    assert np.all(np.asarray(ls["src_left"])[mid] >= 2)
    assert np.allclose(np.asarray(ls["driven_left"])[mid], 0.0, atol=1e-9)
    assert np.allclose(np.asarray(la["driven_left"])[mid], 5.5, atol=0.05)
    assert ls["sources"]["survey_files"] == 1


def tt_rows(lay):
    from app import track_topography as tt
    return tt._row_centres(lay["length_m"], lay["rows"], lay["row_step_m"])
