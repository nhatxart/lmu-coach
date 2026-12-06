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


@pytest.fixture(scope="module")
def three(tmp_path_factory):
    path = write_hilly_session(tmp_path_factory.mktemp("corr") / "ring.duckdb",
                               lap_offsets=(0.0, 1.5, -1.5))
    return path, _layout(path)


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
    b = np.asarray(lay["b_right"], float)
    src = np.asarray(lay["src_right"])
    on_kerb = (s >= 600) & (s <= 640)
    assert np.allclose(b[on_kerb], TRACK_EDGE_M + tc.KERB_ALLOW_M, atol=0.05)
    assert np.all(src[on_kerb] == 3)
    away = (s < 560) | (s > 690)
    assert np.allclose(b[away & (src >= 2)], TRACK_EDGE_M, atol=0.05)
    # no kerb on the left anywhere
    bl = np.asarray(lay["b_left"], float)
    sl = np.asarray(lay["src_left"])
    assert np.allclose(bl[sl >= 2], TRACK_EDGE_M, atol=0.05)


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
    bl, br = tc.bounds_at(lay, 200.0)
    assert bl == pytest.approx(TRACK_EDGE_M, abs=0.05)
    assert br == pytest.approx(TRACK_EDGE_M, abs=0.05)


def test_driven_side_ignores_offtrack(three, tmp_path):
    """Lap 0 (offset 0) reads lat 9 with its right wheels on grass on the
    first straight (s 300-340, world x = s, z = 0): an off, not track."""
    path, lay = three
    off = tmp_path / "off.duckdb"
    shutil.copy(path, off)
    con = duckdb.connect(str(off))
    try:
        n_slow = con.execute('SELECT count(*) FROM "Lap Dist"').fetchone()[0]
        lap0_slow = n_slow // 3
        con.execute('UPDATE "Path Lateral" SET value = 9.0 WHERE rowid IN '
                    '(SELECT rowid FROM "Lap Dist" WHERE value BETWEEN 300 AND 340 '
                    f'AND rowid < {lap0_slow})')
        n_fast = con.execute('SELECT count(*) FROM "Pos X"').fetchone()[0]
        # grass wider than the lat excursion: the interpolated ramp in and
        # out of lat 9 is off track too
        con.execute('UPDATE "Surface Type" SET value2 = 2, value4 = 2 WHERE rowid IN '
                    '(SELECT rowid FROM "Pos X" WHERE value BETWEEN 285 AND 355 '
                    f'AND rowid < {n_fast // 3})')
    finally:
        con.close()
    lay_off = _layout(off)
    s = _row_s(lay_off)
    zone = (s >= 300) & (s <= 340)
    b = np.asarray(lay_off["b_right"], float)
    assert np.all(b[zone] <= TRACK_EDGE_M + 0.05), b[zone].max()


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
    # straight rows away from the lap blends
    s = _row_s(lay_sv)
    mid = (s > 100) & (s < 300)
    # edges known on both sides; driven right bound would be 2.0 / 1.0 but the
    # edge (6.0) dominates either way: check the driven part via unknown-edge
    # logic instead -> compare internal driven arrays
    assert np.allclose(np.asarray(lay_all["driven_right"])[mid], 2.0, atol=0.05)
    assert np.allclose(np.asarray(lay_sv["driven_right"])[mid], 1.0, atol=0.05)
