"""Track corridor (optimal line design 12/4/2026 §3): centre path, edges and
usable bounds per layout, checked on the synthetic stadium ring whose centre
path (`synthetic_track._centre`), Track Edge (6.0 m) and kerb (beyond lat
5.5 at s 600-640 m, driven by the lap at offset 1.5) are known exactly."""

import shutil

import duckdb
import numpy as np
import pytest

from app import track_corridor as tc
from app import track_topography as tt
from synthetic_track import TRACK_EDGE_M, _centre, write_hilly_session


def _layout(path, survey=None):
    c = tc.build_corridor([path], "synthetic-corridor-test", "Synthetic", survey or {})
    assert c is not None and c["schema"] == tc.CORRIDOR_SCHEMA
    assert len(c["layouts"]) == 1
    return c["layouts"][0]


def _row_s(lay):
    return tt._row_centres(lay["length_m"], lay["rows"], lay["row_step_m"])


def _assert_r10(lay, scoped=False):
    """Spec R10 on every row and side: b = min(b_edge, reach + 0.5), src 4
    exactly where the cap binds; reach >= driven (survey laps only add),
    except in a reach_filter-scoped corridor (scoped=True)."""
    for side in ("left", "right"):
        b = np.asarray(lay[f"b_{side}"], float)
        be = np.asarray(lay[f"b_edge_{side}"], float)
        rc = np.asarray(lay[f"reach_{side}"], float)
        dv = np.asarray(lay[f"driven_{side}"], float)
        src = np.asarray(lay[f"src_{side}"])
        assert np.allclose(b, np.minimum(be, rc + tc.DRIVEN_MARGIN_M), atol=2e-3), side
        cap = rc + tc.DRIVEN_MARGIN_M < be - 2e-3
        assert np.all(src[cap] == 4), side
        assert not np.any(src[~(rc + tc.DRIVEN_MARGIN_M < be + 2e-3)] == 4), side
        if not scoped:
            assert np.all(rc >= dv - 1e-9), side


@pytest.fixture(scope="module", params=[False, True], ids=["plain", "scoring_hold"])
def three(request, tmp_path_factory):
    """The three-lap ring; also with scoring_hold (Lap Dist / Path Lateral /
    Track Edge written twice per 5 Hz value, as in real HF1 files)."""
    path = write_hilly_session(tmp_path_factory.mktemp("corr") / "ring.duckdb",
                               lap_offsets=(0.0, 1.5, -1.5), scoring_hold=request.param)
    return path, _layout(path)


@pytest.fixture(scope="module")
def plain_group(tmp_path_factory):
    """Collected samples of the plain three-lap ring, for tests that edit
    samples before build_layout_corridor."""
    path = write_hilly_session(tmp_path_factory.mktemp("corrg") / "ring.duckdb",
                               lap_offsets=(0.0, 1.5, -1.5))
    groups = tc._collect([path], {})
    assert len(groups) == 1 and all(groups[0]["qualifying"])
    return groups[0]


def _edit_te(group, keep_te):
    """Copies of the group's samples with te_abs set NaN where keep_te(sample
    dict) returns False (a boolean array per sample set)."""
    out = []
    for sm in group["samples"]:
        sm = dict(sm)
        te = np.asarray(sm["te_abs"], float).copy()
        te[~keep_te(sm)] = np.nan
        sm["te_abs"] = te
        out.append(sm)
    return out


def test_centre_recovered(three):
    _, lay = three
    s = _row_s(lay)
    x, z, hx, hz = tc.centre_at(lay, s)
    tx, tz, tdx, tdz = _centre(s)
    err = np.hypot(x - tx, z - tz)
    assert err.max() <= 0.20, (err.max(), s[np.argmax(err)])
    assert np.sqrt(np.mean(err ** 2)) <= 0.10
    # unit heading along travel
    assert np.allclose(np.hypot(hx, hz), 1.0, atol=1e-6)
    assert np.median(hx * tdx + hz * tdz) > 0.999


def test_edges_both_sides(three):
    _, lay = three
    for side in ("left", "right"):
        w = np.asarray(lay[f"w_{side}"], float)
        src = np.asarray(lay[f"src_{side}"])
        known = src >= 2
        assert known.mean() >= 0.9, (side, known.mean())
        assert np.all(np.abs(w[known] - TRACK_EDGE_M) <= 0.05), side
    assert lay["coverage"]["both"] >= 0.9
    assert lay["normal_sign"]["value"] == 1          # synthetic right = (dz, -dx)
    assert lay["normal_sign"]["spread_ratio"] >= 2


def test_one_sided(tmp_path):
    path = write_hilly_session(tmp_path / "one.duckdb", lap_offsets=(1.5, 2.0))
    lay = _layout(path)
    src_l = np.asarray(lay["src_left"])
    assert set(src_l.tolist()) <= {0, 1}
    assert np.allclose(lay["b_left"], 0.0)            # never driven left of the centre
    src_r = np.asarray(lay["src_right"])
    assert (src_r >= 2).mean() >= 0.9
    assert lay["coverage"]["right_only"] >= 0.9


def test_kerb_allow(three):
    path, _ = three
    topo = tt.build_topography([path], "synthetic", "Synthetic")
    paint = tt.pick_layout(topo, None)
    groups = tc._collect([path], {})
    assert len(groups) == 1
    g = groups[0]
    lay = tc.build_layout_corridor(g["samples"], g["qualifying"], g["survey"],
                                   g["length_m"], paint)
    s = _row_s(lay)
    # the §3.3 edge bound (R10 keeps it as b_edge; b is capped at the driven width)
    b = np.asarray(lay["b_edge_right"], float)
    src = np.asarray(lay["src_right"])
    on_kerb = (s >= 600) & (s <= 640)
    assert np.allclose(b[on_kerb], TRACK_EDGE_M + tc.KERB_ALLOW_M, atol=0.05)
    assert np.all(np.isin(src[on_kerb], (3, 4)))
    away = (s < 560) | (s > 690)
    assert np.allclose(b[away & (src >= 2)], TRACK_EDGE_M, atol=0.05)
    # no kerb on the left anywhere
    bl = np.asarray(lay["b_edge_left"], float)
    sl = np.asarray(lay["src_left"])
    assert np.allclose(bl[sl >= 2], TRACK_EDGE_M, atol=0.05)
    _assert_r10(lay)


def _mirror_x(src, dst):
    shutil.copy(src, dst)
    con = duckdb.connect(str(dst))
    try:
        con.execute('UPDATE "Pos X" SET value = -value')
    finally:
        con.close()
    return dst


def test_normal_sign_mirrored(three, tmp_path):
    path, lay = three
    mirrored = _mirror_x(path, tmp_path / "mirror.duckdb")
    lay_m = _layout(mirrored)
    assert lay_m["normal_sign"]["value"] == -lay["normal_sign"]["value"]
    for side in ("left", "right"):
        assert np.allclose(np.asarray(lay_m[f"w_{side}"], float),
                           np.asarray(lay[f"w_{side}"], float), atol=0.05, equal_nan=True)
        assert lay_m[f"src_{side}"] == lay[f"src_{side}"]
    # and the mirrored centre is the mirror of the centre
    s = _row_s(lay)
    x, z, _, _ = tc.centre_at(lay, s)
    xm, zm, _, _ = tc.centre_at(lay_m, s)
    assert np.max(np.hypot(xm + x, zm - z)) <= 0.05


def test_v_c1_reconstruct(three):
    path, lay = three
    groups = tc._collect([path], {})
    for smp in groups[0]["samples"]:
        x, z = tc.world_at(lay, smp["s"], smp["lat"])
        rms = float(np.sqrt(np.mean((x - smp["x"]) ** 2 + (z - smp["z"]) ** 2)))
        assert rms <= 0.5, rms


def test_bounds_and_world_periodic(three):
    _, lay = three
    L = lay["length_m"]
    for s in (3.0, 611.0, L - 0.5):
        assert np.allclose(tc.bounds_at(lay, s), tc.bounds_at(lay, s + L))
        assert np.allclose(tc.world_at(lay, s, 2.0), tc.world_at(lay, s - L, 2.0))
    # R10: laps reach 1.5 m either side, the edge is 6.0: b = 1.5 + 0.5
    bl, br = tc.bounds_at(lay, 200.0)
    assert bl == pytest.approx(1.5 + tc.DRIVEN_MARGIN_M, abs=0.05)
    assert br == pytest.approx(1.5 + tc.DRIVEN_MARGIN_M, abs=0.05)


def _lat9_copy(src, dst, grass: bool):
    """Lap 0 (offset 0) of a copy reads lat 9 on the first straight (s 300-340,
    world x = s, z = 0); with grass=True its right wheels read grass there."""
    shutil.copy(src, dst)
    con = duckdb.connect(str(dst))
    try:
        n_slow = con.execute('SELECT count(*) FROM "Lap Dist"').fetchone()[0]
        # WHY not a constant 9.0: telemetry.held_rows treats a constant run
        # of Path Lateral while moving as held repeats and interpolates over
        # it, so the excursion would shrink to one row. 9.00-9.09 m instead.
        con.execute('UPDATE "Path Lateral" SET value = 9.0 + 0.001 * (rowid % 97) WHERE rowid IN '
                    '(SELECT rowid FROM "Lap Dist" WHERE value BETWEEN 300 AND 340 '
                    f'AND rowid < {n_slow // 3})')
        if grass:
            n_fast = con.execute('SELECT count(*) FROM "Pos X"').fetchone()[0]
            # grass wider than the lat excursion: the interpolated ramp in and
            # out of lat 9 is off track too
            con.execute('UPDATE "Surface Type" SET value2 = 2, value4 = 2 WHERE rowid IN '
                        '(SELECT rowid FROM "Pos X" WHERE value BETWEEN 285 AND 355 '
                        f'AND rowid < {n_fast // 3})')
    finally:
        con.close()
    return dst


def test_driven_side_ignores_offtrack(three, tmp_path):
    """An off (right wheels on grass at lat 9) does not widen b_right."""
    path, _ = three
    lay_off = _layout(_lat9_copy(path, tmp_path / "off.duckdb", grass=True))
    s = _row_s(lay_off)
    zone = (s >= 300) & (s <= 340)
    b = np.asarray(lay_off["b_right"], float)
    assert np.all(b[zone] <= TRACK_EDGE_M + 0.05), b[zone].max()
    # only lap 1 (offset 1.5) is left on the right there
    dr = np.asarray(lay_off["driven_right"], float)
    assert np.all(dr[zone] <= 1.5 + 0.05), dr[zone].max()


def test_driven_side_control_on_track(three, tmp_path):
    """Negative control: the same lat-9 edit with the wheels on track widens
    b_right to ~9, so the edit above provably lands in the zone."""
    path, _ = three
    lay_on = _layout(_lat9_copy(path, tmp_path / "on.duckdb", grass=False))
    s = _row_s(lay_on)
    zone = (s >= 302) & (s <= 338)
    b = np.asarray(lay_on["b_right"], float)
    dr = np.asarray(lay_on["driven_right"], float)
    assert np.all(b[zone] >= 8.9), b[zone].min()
    assert np.all(dr[zone] >= 8.9), dr[zone].min()
    assert np.asarray(lay_on["src_right"])[zone].tolist() == [2] * int(zone.sum())


def test_driven_side_without_surface_type_stops_at_the_edge(three, tmp_path):
    """The lat-9 excursion of a file WITHOUT Surface Type (the 10/2026
    hypercar files): nothing tells grass from asphalt, so it reaches at most
    the measured Track Edge (Road Atlanta 12/9/2026: 32 m wide at T5)."""
    path, _ = three
    p = _lat9_copy(path, tmp_path / "nosurf.duckdb", grass=False)
    con = duckdb.connect(str(p))
    try:
        con.execute('DROP TABLE "Surface Type"')
        con.execute("DELETE FROM channelsList WHERE channelName = 'Surface Type'")
    finally:
        con.close()
    lay = _layout(p)
    s = _row_s(lay)
    zone = (s >= 302) & (s <= 338)
    assert np.all(np.asarray(lay["b_right"], float)[zone] <= TRACK_EDGE_M + tc.KERB_ALLOW_M + 0.05)
    assert np.all(np.asarray(lay["driven_right"], float)[zone] <= TRACK_EDGE_M + tc.KERB_ALLOW_M + 0.05)


def _relat(sm, lo, hi, new_lat):
    """A copy of one lap's samples driven at new_lat on s lo..hi: lat and the
    positions moved together along the sample's normal (normal sign +1 on the
    synthetic ring), so the centre path is unchanged."""
    sm = {k: (np.asarray(v).copy() if isinstance(v, np.ndarray) else v) for k, v in sm.items()}
    m = (sm["s"] >= lo) & (sm["s"] <= hi)
    dl = new_lat - np.asarray(sm["lat"], float)[m]
    sm["lat"] = np.asarray(sm["lat"], float)
    sm["lat"][m] = new_lat
    sm["x"] = np.asarray(sm["x"], float)
    sm["z"] = np.asarray(sm["z"], float)
    sm["x"][m] += dl * np.asarray(sm["rx"], float)[m]
    sm["z"][m] += dl * np.asarray(sm["rz"], float)[m]
    return sm


def _right_lap(g):
    return int(np.argmax([np.median(sm["lat"]) for sm in g["samples"]]))


def test_r10_bound_is_driven_width_plus_margin(plain_group):
    """R10: a row reached only to 3 m with the edge at 6 m -> b = 3.5, src 4,
    b_edge keeps 6.0."""
    g = plain_group
    k = _right_lap(g)
    samples = list(g["samples"])
    samples[k] = _relat(samples[k], 290.0, 350.0, 3.0)
    lay = tc.build_layout_corridor(samples, g["qualifying"], g["survey"], g["length_m"], None)
    s = _row_s(lay)
    zone = (s >= 300) & (s <= 340)
    assert np.allclose(np.asarray(lay["reach_right"], float)[zone], 3.0, atol=0.05)
    assert np.allclose(np.asarray(lay["b_right"], float)[zone], 3.5, atol=0.05)
    assert np.all(np.asarray(lay["src_right"])[zone] == 4)
    assert np.allclose(np.asarray(lay["b_edge_right"], float)[zone], TRACK_EDGE_M, atol=0.05)
    _assert_r10(lay)


def test_r10_survey_lap_confirms_width(plain_group):
    """A survey lap reaching 5.8 m: b = min(6.0 (edge, no kerb here), 6.3) =
    6.0, src 2; the survey lap is not counted as driven (driven_right 0 where
    it is the only lap on the right)."""
    g = plain_group
    k = _right_lap(g)
    samples = list(g["samples"])
    samples[k] = _relat(samples[k], 290.0, 350.0, 5.8)
    survey = [i == k for i in range(len(samples))]
    lay = tc.build_layout_corridor(samples, g["qualifying"], survey, g["length_m"], None)
    s = _row_s(lay)
    zone = (s >= 300) & (s <= 340)
    assert np.allclose(np.asarray(lay["reach_right"], float)[zone], 5.8, atol=0.05)
    assert np.allclose(np.asarray(lay["driven_right"], float)[zone], 0.0, atol=0.05)
    assert np.allclose(np.asarray(lay["b_right"], float)[zone], TRACK_EDGE_M, atol=0.05)
    assert np.all(np.asarray(lay["src_right"])[zone] == 2)
    _assert_r10(lay)


def test_r10_unknown_edge_not_widened_by_a_survey_lap(plain_group):
    """Unknown edge (no Track Edge on s 100-140): the bound stays the
    qualifying driven width (1.5, src 1), as §3.3; a survey lap reaching
    5.8 m there does not widen it: R10's min(edge_bound, reach + 0.5) with
    edge_bound = driven_side (the survey lap only confirms a MEASURED edge)."""
    g = plain_group
    k = _right_lap(g)
    base = _edit_te(g, lambda sm: ~((sm["s"] >= 100.0) & (sm["s"] < 140.0)))
    extra = _relat(base[k], 90.0, 150.0, 5.8)
    samples = base + [extra]
    qual = list(g["qualifying"]) + [True]
    survey = list(g["survey"]) + [True]
    lay = tc.build_layout_corridor(samples, qual, survey, g["length_m"], None)
    s = _row_s(lay)
    zone = (s > 104) & (s < 136)
    assert np.allclose(np.asarray(lay["reach_right"], float)[zone], 5.8, atol=0.05)
    assert np.allclose(np.asarray(lay["b_right"], float)[zone], 1.5, atol=0.05)
    assert np.all(np.asarray(lay["src_right"])[zone] == 1)
    _assert_r10(lay)


def test_reach_filter_scopes_reach_only(three):
    """build_corridor(reach_filter=...): only the accepted files define
    reach_side; centre, edges and driven_side are unchanged (R10 scope
    experiment, 12/10/2026; the saved corridors use no filter)."""
    path, lay = three
    lay_none = tc.build_corridor([path], "synthetic-corridor-test", "Synthetic", {},
                                 reach_filter=lambda name: False)["layouts"][0]
    for k in ("x", "z", "w_left", "w_right", "driven_left", "driven_right", "b_edge_left", "b_edge_right"):
        assert lay_none[k] == lay[k], k
    assert np.allclose(lay_none["reach_left"], 0.0) and np.allclose(lay_none["reach_right"], 0.0)
    _assert_r10(lay_none, scoped=True)
    # no lap defines reach: every known-edge row is capped at the margin
    for side in ("left", "right"):
        src = np.asarray(lay_none[f"src_{side}"])
        assert np.allclose(np.asarray(lay_none[f"b_{side}"], float)[src == 4], tc.DRIVEN_MARGIN_M)
    lay_all = tc.build_corridor([path], "synthetic-corridor-test", "Synthetic", {},
                                reach_filter=lambda name: True)["layouts"][0]
    assert lay_all["b_left"] == lay["b_left"] and lay_all["b_right"] == lay["b_right"]


def test_kerb_left_side(three):
    """Kerb paint mirrored to the left (negative lat): b_left = w + 0.8 there,
    the right side keeps 6.0."""
    path, _ = three
    topo = tt.build_topography([path], "synthetic", "Synthetic")
    paint = dict(tt.pick_layout(topo, None))
    assert any(int(k) == tc.KERB_KIND for _, _, k in paint["paint"])
    paint["paint"] = [[r, -c, k] for r, c, k in paint["paint"]]
    g = tc._collect([path], {})[0]
    lay = tc.build_layout_corridor(g["samples"], g["qualifying"], g["survey"],
                                   g["length_m"], paint)
    s = _row_s(lay)
    on_kerb = (s >= 600) & (s <= 640)
    bl, sl = np.asarray(lay["b_edge_left"], float), np.asarray(lay["src_left"])
    assert np.allclose(bl[on_kerb], TRACK_EDGE_M + tc.KERB_ALLOW_M, atol=0.05)
    assert np.all(np.isin(sl[on_kerb], (3, 4)))
    away = (s < 560) | (s > 690)
    assert np.allclose(bl[away & (sl >= 2)], TRACK_EDGE_M, atol=0.05)
    br, sr = np.asarray(lay["b_edge_right"], float), np.asarray(lay["src_right"])
    assert not np.any(sr == 3)
    # right side: the edge, or lap 1's own kerb run (lat 5.0) where it is wider
    assert np.all(br[sr >= 2] <= TRACK_EDGE_M + 0.05)
    _assert_r10(lay)


def test_unstable_rows_take_smaller_file_median(tmp_path):
    """Two files of the same ring; the second reads Track Edge 7.0 (not 6.0)
    on s 200-260: those rows are unstable and take the smaller median."""
    a = write_hilly_session(tmp_path / "a.duckdb", lap_offsets=(0.0, 1.5, -1.5))
    b = tmp_path / "b.duckdb"
    shutil.copy(a, b)
    con = duckdb.connect(str(b))
    try:
        con.execute('UPDATE "Track Edge" SET value = sign(value) * 7.0 WHERE rowid IN '
                    '(SELECT rowid FROM "Lap Dist" WHERE value BETWEEN 200 AND 260)')
    finally:
        con.close()
    c = tc.build_corridor([a, b], "synthetic-corridor-test", "Synthetic", {})
    assert c is not None and len(c["layouts"]) == 1
    lay = c["layouts"][0]
    assert lay["sources"]["files"] == 2
    s = _row_s(lay)
    inner = (s >= 206) & (s <= 254)       # away from the interpolated ends
    outer = (s < 190) | (s > 270)
    unst = np.asarray(lay["unstable"])
    for side in ("left", "right"):
        w = np.asarray(lay[f"w_{side}"], float)
        u = np.asarray(lay[f"unstable_{side}"])
        assert np.all(u[inner]), side
        assert np.allclose(w[inner], TRACK_EDGE_M, atol=0.05), side
        assert not np.any(u[outer]), side
    assert np.all(unst[inner]) and not np.any(unst[outer])
    # the pooled median there would be 6.5 (half the samples read 7.0)
    assert np.allclose(np.asarray(lay["b_edge_right"], float)[inner], TRACK_EDGE_M, atol=0.05)


def test_min_edge_samples_gate(plain_group):
    """Row s 100-102: the left side has exactly 5 edge samples per row (one
    lap at -1.5, 100 Hz at 40 m/s). Keeping 4 makes the edge unknown there
    (driven only: b = 1.5, src 1); keeping 5 keeps it known."""
    g = plain_group
    L = g["length_m"]

    def build(n_keep):
        def keep(sm):
            m = np.ones(len(sm["s"]), bool)
            left_row = np.flatnonzero((sm["s"] >= 100.0) & (sm["s"] < 102.0) & (sm["lat"] < 0))
            m[left_row[n_keep:]] = False
            return m
        return tc.build_layout_corridor(_edit_te(g, keep), g["qualifying"], g["survey"], L, None)

    r = 50                                         # the row of s 100-102
    lay5 = build(5)
    assert lay5["n"][r] >= 15
    # known edge: src 2, or 4 where R10's driven-width cap binds (here: reach 1.5)
    assert lay5["src_left"][r] in (2, 4) and lay5["w_left"][r] == pytest.approx(TRACK_EDGE_M, abs=0.05)
    lay4 = build(4)
    assert lay4["w_left"][r] is None
    assert lay4["src_left"][r] == 1
    assert lay4["b_left"][r] == pytest.approx(1.5, abs=0.05)
    assert lay4["driven_left"][r] == pytest.approx(1.5, abs=0.05)
    # the right side of that row and the neighbouring rows are unaffected
    assert lay4["src_right"][r] in (2, 4)
    assert lay4["src_left"][r - 1] in (2, 4) and lay4["src_left"][r + 1] in (2, 4)


def test_unknown_edge_uses_driven_extent(plain_group):
    """No Track Edge at all on s 100-140: both sides fall back to what was
    driven (src 1): right 1.5 (lap 1), left 1.5 (lap 2)."""
    g = plain_group
    samples = _edit_te(g, lambda sm: ~((sm["s"] >= 100.0) & (sm["s"] < 140.0)))
    lay = tc.build_layout_corridor(samples, g["qualifying"], g["survey"], g["length_m"], None)
    s = _row_s(lay)
    zone = (s > 100) & (s < 140)
    for side in ("left", "right"):
        src = np.asarray(lay[f"src_{side}"])
        assert np.all(src[zone] == 1), side
        assert all(v is None for v, z in zip(lay[f"w_{side}"], zone) if z), side
        assert np.allclose(np.asarray(lay[f"b_{side}"], float)[zone], 1.5, atol=0.05), side
        # (rows right after the line are left out: the lap blends there)
        # known edge: 2, here 4 (R10: the laps reach 1.5, the edge is 6.0)
        assert np.all(np.isin(src[((s > 10) & (s < 90)) | ((s > 150) & (s < 500))], (2, 4))), side
    assert lay["coverage"]["none"] >= 20 / lay["rows"] - 1e-9


def test_save_load_roundtrip(three, tmp_path, monkeypatch):
    path, _ = three
    import app.track_reference as tr
    monkeypatch.setattr(tr, "_reference_dir", lambda: tmp_path)
    monkeypatch.setattr(tc, "slug_for_track", lambda name: "synthetic-corridor-test")
    c = tc.build_corridor([path], "synthetic-corridor-test", "Synthetic", {})
    p = tc.save_corridor(c)
    assert p == tmp_path / "synthetic-corridor-test.corridor.json"
    lay = tc.load_corridor("Synthetic Hill Ring", c["layouts"][0]["length_m"])
    assert lay is not None and lay["rows"] == c["layouts"][0]["rows"]
    assert tc.load_corridor("Synthetic Hill Ring", 2000.0) is None
    assert tc.load_corridor("Synthetic Hill Ring", None) is not None


def test_load_corridor_corrupt_json(tmp_path, monkeypatch):
    import app.track_reference as tr
    monkeypatch.setattr(tr, "_reference_dir", lambda: tmp_path)
    monkeypatch.setattr(tc, "slug_for_track", lambda name: "broken-track")
    (tmp_path / "broken-track.corridor.json").write_text("{not json", encoding="utf-8")
    assert tc.load_corridor("Broken Track", 1200.0) is None
    assert tc.load_corridor("Broken Track", None) is None


def test_refuse_without_lateral_variety(tmp_path):
    """Every lap on the same line: centre samples agree under both normal
    signs, so the handedness cannot be told and the layout is refused."""
    path = write_hilly_session(tmp_path / "same.duckdb", lap_offsets=(1.0, 1.0))
    groups = tc._collect([path], {})
    with pytest.raises(tc.CorridorRefused):
        tc.detect_normal_sign(groups[0]["samples"], groups[0]["length_m"])
    assert tc.build_corridor([path], "x", "X", {}) is None


def test_survey_laps_not_driven(tmp_path):
    """A survey lap (lat 2.0) feeds edges and centre but not driven_side."""
    path = write_hilly_session(tmp_path / "sv.duckdb", lap_offsets=(1.0, -1.0, 2.0))
    lay_all = _layout(path)
    lay_sv = _layout(path, {path.name: {2}})
    assert lay_sv["sources"]["survey_files"] == 1
    assert lay_all["sources"]["survey_files"] == 0
    # straight rows away from the lap blends. The edge (6.0) dominates b there
    # either way, so the driven extent is checked on driven_right: 2.0 with
    # every lap, 1.0 once the lap at 2.0 is a survey lap.
    s = _row_s(lay_sv)
    mid = (s > 100) & (s < 300)
    assert np.allclose(np.asarray(lay_all["driven_right"])[mid], 2.0, atol=0.05)
    assert np.allclose(np.asarray(lay_sv["driven_right"])[mid], 1.0, atol=0.05)


@pytest.mark.parametrize("cross", [3, -8])
def test_corridor_length_line_between_rows(tmp_path, cross):
    """Crossings between two 10 Hz rows (real laps): the lap's first rows still
    read the previous lap's last Lap Dist. PREVIOUSLY _corridor_length took
    that as the lap's largest value and integrated the whole lap after it
    (2400 m for the 1200 m ring; Fuji 9010 m on the 12/6/2026 rebuild)."""
    from app.telemetry import load_telemetry_file
    path = write_hilly_session(tmp_path / "x.duckdb", lap_offsets=(0.0, 1.5, -1.5),
                               cross_offset_ticks=cross, scoring_hold=True)
    laps = [l for l in load_telemetry_file(path, grid_hz=tc.CORRIDOR_GRID_HZ) if l.is_complete]
    assert len(laps) == 3
    for lap in laps:
        assert tc._corridor_length(lap) == pytest.approx(1200.0, abs=1.5), lap.lap_number
    lay = _layout(path)
    assert lay["length_m"] == pytest.approx(1200.0, abs=1.5)

def test_centre_one_vote_per_lap():
    """A lap that stood still on a few Lap Dist values (an off, a spin) must
    not own the row: PREVIOUSLY its 80+ samples outvoted the ~40 of all other
    laps together (Sarthe s ~12.2 km, 12/6/2026) and the centre path tied a
    knot. Rows 0..9; three laps at z = 0 with 5 samples per row, one lap with
    100 samples in row 5 at z = 8."""
    N = 10
    row = np.concatenate([np.repeat(np.arange(N), 5)] * 3 + [np.full(100, 5)])
    lap = np.concatenate([np.full(5 * N, i) for i in range(3)] + [np.full(100, 3)])
    cx = row * 2.0 + 1.0
    cz = np.where(lap == 3, 8.0, 0.0)
    _, z_old, _, _ = tc._centre_rows(cx, cz, row, N)
    _, z_new, _, _ = tc._centre_rows(cx, cz, row, N, lap_id=lap)
    assert z_old[5] > 1.0                     # the old per-sample median: pulled away
    assert np.allclose(z_new, 0.0, atol=1e-9)

class _Lap:
    def __init__(self, t):
        self.lap_number = 1
        self.time_s = t
        self.lap_dist_raw = None
        self.channels = {}


def _upd(lead_s, n=200, v=50.0):
    """Scoring updates every 0.1 s of a car at v m/s; each value is what the
    car reached lead_s AFTER the row that shows it (lead_s > 0: the value
    runs ahead of the positions, lam = -lead_s)."""
    hi = np.arange(n) * 0.1
    return {"hi": hi, "lo": hi - 0.1, "ld": v * (hi + lead_s), "wraps": np.zeros(n),
            "pl": np.zeros(n), "starts": {1: 0.0}}


@pytest.mark.parametrize("lam", [-0.031, 0.04])
def test_retime_window_follows_steady_lag(lam):
    """PREVIOUSLY the window [0, w) clipped every update: an hf1 file whose
    scoring runs a steady 31 ms ahead of the positions (Road Atlanta Ferrari
    10/18) kept a 1.5 m along-track offset. Now the window moves by the part
    of the local median lag outside it; a lag inside the window is kept as
    it was."""
    upd = _upd(-lam)
    t = np.arange(1000, 1700) * 0.01                  # 10-17 s of the session
    k = np.flatnonzero((upd["hi"] >= t[0] - 1) & (upd["hi"] <= t[-1] + 1))
    lags = {"k": k, "lam": np.full(len(k), lam), "w": np.full(len(k), 0.1), "L": 1e6}
    lap = _Lap(t)
    clipped = tc.retime_lap(lap, upd, lags)
    assert clipped == 0.0
    assert np.allclose(lap.lap_dist_raw, 50.0 * t, atol=1e-6)


def test_retime_single_update_cannot_leave_window():
    """One stray lag among in-window ones is still clipped to [0, w)."""
    upd = _upd(0.0)
    t = np.arange(1000, 1700) * 0.01
    k = np.flatnonzero((upd["hi"] >= t[0] - 1) & (upd["hi"] <= t[-1] + 1))
    lam = np.full(len(k), 0.05)
    lam[len(k) // 2] = -0.08
    lags = {"k": k, "lam": lam, "w": np.full(len(k), 0.1), "L": 1e6}
    assert tc.retime_lap(_Lap(t), upd, lags) == pytest.approx(1.0 / len(k))

def test_retime_shift_capped_and_counted():
    """A lead beyond WINDOW_SHIFT_MAX_S (here 80 ms, like an off lap's
    garbage lam) moves the window only by the cap; every update is counted
    as shifted and capped, and the summary carries the numbers."""
    upd = _upd(0.08)
    t = np.arange(1000, 1700) * 0.01
    k = np.flatnonzero((upd["hi"] >= t[0] - 1) & (upd["hi"] <= t[-1] + 1))
    lags = {"k": k, "lam": np.full(len(k), -0.08), "w": np.full(len(k), 0.1), "L": 1e6}
    lap = _Lap(t)
    st = {}
    tc.retime_lap(lap, upd, lags, stats=st)
    assert st["updates"] == len(k) and st["shifted"] == len(k) and st["capped"] == len(k)
    # placed at hi + 0.05 instead of hi + 0.08: 0.03 s x 50 m/s short
    assert np.allclose(lap.lap_dist_raw, 50.0 * (t + 0.03), atol=1e-6)
    sm = tc.shift_summary(st)
    assert sm["shifted_share"] == 1.0 and sm["capped"] == len(k)
    assert sm["shift_max_s"] == pytest.approx(tc.WINDOW_SHIFT_MAX_S)
    assert tc.shift_summary({}) == {"shifted_share": 0.0, "shifted": 0, "capped": 0,
                                   "shift_median_s": 0.0, "shift_max_s": 0.0}


def test_retime_allow_shift_off():
    """allow_shift=False: the plain [0, w) window (the validate tool's
    'retimed without the shift' comparison)."""
    upd = _upd(0.031)
    t = np.arange(1000, 1700) * 0.01
    k = np.flatnonzero((upd["hi"] >= t[0] - 1) & (upd["hi"] <= t[-1] + 1))
    lags = {"k": k, "lam": np.full(len(k), -0.031), "w": np.full(len(k), 0.1), "L": 1e6}
    lap = _Lap(t)
    st = {}
    assert tc.retime_lap(lap, upd, lags, stats=st, allow_shift=False) == 1.0   # all clipped
    assert st["shifted"] == 0
    assert np.allclose(lap.lap_dist_raw, 50.0 * (t + 0.031), atol=1e-6)


def test_layout_timing_has_shift_stats(three):
    _, lay = three
    tm = lay["timing"]
    for key in ("shifted_share", "shifted", "capped", "shift_median_s", "shift_max_s"):
        assert key in tm
    assert tm["capped"] == 0 and tm["shift_max_s"] <= tc.WINDOW_SHIFT_MAX_S