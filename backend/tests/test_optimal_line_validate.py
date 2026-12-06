"""Validation gates V-C1 / V-G (optimal line design 12/4/2026 §4, §10 P0, §11 R1;
app/line_validate.py) on the synthetic hilly ring, whose centre path, banking and
heights are known: the ring must pass both gates, and the scores must notice a
wrong recording (scaled or offset G, a spin, a 5 Hz clock)."""

import math

import numpy as np
import pytest

from app import line_validate as lv
from app import track_corridor as tc
from app import track_topography as tt
from app.ideal_state import qualifying_laps
from app.telemetry import load_telemetry_file
from synthetic_track import write_hilly_session


@pytest.fixture(scope="module", params=[False, True], ids=["plain", "scoring_hold"])
def ring(request, tmp_path_factory):
    """Three laps (offsets 0, +1.5, -1.5 m), corridor and topography built from
    them, laps loaded on the corridor's 100 Hz grid; with scoring_hold the
    Lap Dist / Path Lateral hold for two 10 Hz rows as in real hf1 files and
    the crossings fall between rows."""
    path = write_hilly_session(tmp_path_factory.mktemp("vg") / "ring.duckdb",
                               lap_offsets=(0.0, 1.5, -1.5), scoring_hold=request.param,
                               cross_offset_ticks=3 if request.param else 0, g_vert=True)
    c = tc.build_corridor([path], "synthetic-vg", "Synthetic", {})
    assert c is not None and len(c["layouts"]) == 1
    topo = tt.pick_layout(tt.build_topography([path], "synthetic", "Synthetic"), None)
    assert topo is not None and topo.get("has_heights")
    laps = load_telemetry_file(path, grid_hz=tc.CORRIDOR_GRID_HZ)
    qual = qualifying_laps(laps, tt._read_pit_laps(path))
    assert len(qual) == 3
    return path, c["layouts"][0], topo, qual


def _args(cor, topo, lap, gy_scale=1.0, gy_add=0.0):
    ch = lap.channels
    sign = int(cor["lateral_sign"]["value"])
    gy = gy_scale * np.asarray(ch["G Force Lat"], float) + gy_add
    return (cor, topo, lap.time_s, np.asarray(ch["Ground Speed"], float) / 3.6, lap.lap_dist_raw,
            sign * np.asarray(ch["Path Lateral"], float), gy, ch.get("G Force Vert"))


def test_ring_passes_vc1(ring):
    _, cor, _, laps = ring
    sign = int(cor["lateral_sign"]["value"])
    rms = [lv.vc1_lap_rms(cor, tc.corridor_samples(lap, sign)) for lap in laps]
    out = lv.track_vc1(rms)
    print("V-C1", out, [round(r, 3) for r in rms])
    assert out["laps"] == 3 and out["pass"]


@pytest.mark.parametrize("from_positions", [True, False], ids=["positions", "path_lateral"])
def test_ring_passes_vg(ring, from_positions):
    """Both forms of the lap's n (the gate: positions projected on the
    corridor; beside it: Path Lateral) pass every limit on every lap,
    vertical included (the ring has hills: kv is not 0)."""
    _, cor, topo, laps = ring
    for lap in laps:
        xz = (lap.channels["Pos X"], lap.channels["Pos Z"]) if from_positions else None
        r = lv.vg_lap(*_args(cor, topo, lap), xz=xz)
        print(lap.lap_number, {k: r[k] for k in ("lat_rms", "lat_bias", "vert_rms", "samples")})
        assert r["samples"] > 1000
        assert r["lat_rms"] <= lv.VG_LAT_RMS_MAX and abs(r["lat_bias"]) <= lv.VG_BIAS_MAX
        assert r["vert_rms"] is not None and r["vert_rms"] <= lv.VG_VERT_RMS_MAX
        assert r["ok"]


def test_vg_notices_wrong_recording(ring):
    """A G Force Lat 30 % off fails the RMS; 0.05 g added fails the bias."""
    _, cor, topo, laps = ring
    lap = laps[0]
    xz = (lap.channels["Pos X"], lap.channels["Pos Z"])
    r = lv.vg_lap(*_args(cor, topo, lap, gy_scale=1.3), xz=xz)
    assert not r["pass_lat"] and r["lat_rms"] > lv.VG_LAT_RMS_MAX
    r = lv.vg_lap(*_args(cor, topo, lap, gy_add=0.05), xz=xz)
    assert not r["pass_lat"] and r["lat_bias"] == pytest.approx(-0.05, abs=0.01)


def test_vg_flat_geometry_shows_in_vertical(ring):
    """Flat geometry (no topography) against the hilly ring's G Force Vert:
    the vertical score must see the missing hills (it is not a free pass).
    WHY 1.5x, not more: with heights the error is ~0.037 g, nearly all of it
    the synthetic chassis roll (1.5 deg x ~2.6 g lateral on the semicircles,
    not part of the geometry, as in a real car); the ring's hills add only
    ~0.06 g. A single instead of a double 25 m kappa_v smoothing changed it
    by < 0.001 g (12/6/2026)."""
    _, cor, topo, laps = ring
    lap = laps[0]
    with_h = lv.vg_lap(*_args(cor, topo, lap))
    flat = lv.vg_lap(*_args(cor, None, lap))
    print("vert with heights", with_h["vert_rms"], "flat", flat["vert_rms"])
    assert flat["vert_rms"] > 1.5 * with_h["vert_rms"]


def test_project_on_corridor_round_trip(ring):
    _, cor, _, laps = ring
    ch = laps[1].channels
    s, n = tc.project_on_corridor(cor, laps[1].lap_dist_raw, ch["Pos X"], ch["Pos Z"])
    x, z = tc.world_at(cor, s, n)
    ok = np.isfinite(s)
    assert np.sqrt(np.nanmean((x - ch["Pos X"])[ok] ** 2 + (z - ch["Pos Z"])[ok] ** 2)) < 0.02
    # lap 1 drives at +1.5 m (right) on most of the lap
    assert np.nanmedian(n) == pytest.approx(1.5, abs=0.2)


def test_slide_mask():
    """Samples where the rear slip exceeds SLIDE_MAX_DEG, +-SLIDE_MARGIN_S."""
    t = np.arange(1000) * 0.01
    a = np.full(1000, math.radians(2.0))
    a[500:520] = math.radians(50.0)
    m = lv.slide_mask(t, [a, -a])
    h = int(lv.SLIDE_MARGIN_S * 100)
    assert m[500 - h:520 + h].all() and not m[:500 - h - 1].any() and not m[520 + h + 1:].any()
    assert lv.slide_mask(t, None) is None


def test_vg_skips_a_spin(ring):
    """A spin painted into G Force Lat (-1 g against the path for 0.5 s) is
    left out when the rear slip says the car slid, and counted."""
    _, cor, topo, laps = ring
    lap = laps[0]
    args = list(_args(cor, topo, lap))
    i0 = int(np.flatnonzero(np.mod(lap.lap_dist_raw, cor["length_m"]) > 500)[0])
    gy = np.array(args[6])
    gy[i0:i0 + 50] -= 3.0
    args[6] = gy
    slip = np.zeros(len(gy))
    slip[i0:i0 + 50] = math.radians(45.0)
    xz = (lap.channels["Pos X"], lap.channels["Pos Z"])
    assert not lv.vg_lap(*args, xz=xz)["pass_lat"]
    r = lv.vg_lap(*args, rear_slip_rad=[slip, slip], xz=xz)
    assert r["slide_samples"] >= 50 and r["pass_lat"]


def test_clock_quantised():
    assert not lv.clock_quantised(np.arange(1000) * 0.01)
    t5 = np.repeat(np.arange(200) * 0.2, 20)            # 100 Hz rows on a 5 Hz clock
    assert lv.clock_quantised(t5)
    assert not lv.clock_quantised([])


def test_vg_counts_start_finish_exclusion(ring):
    """The samples within WRAP_EXCLUDE_M of the line are counted, not scored:
    at 40 m/s and 100 Hz ~2 x 40 m / 0.4 m = ~200 per lap."""
    _, cor, topo, laps = ring
    r = lv.vg_lap(*_args(cor, topo, laps[0]))
    assert 150 <= r["wrap_samples"] <= 260, r["wrap_samples"]