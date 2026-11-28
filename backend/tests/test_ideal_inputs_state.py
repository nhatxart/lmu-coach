"""Ideal inputs phase 1-lite, task 1: the per-lap reduction keeps steering,
yaw, signed axle slip and the unwrapped Lap Dist for the input-map fits."""
import numpy as np

from app import ideal_state as S


def _raw(n=200, **extra):
    z = np.zeros(n)
    d = dict(n=3, time=n / S.GRID_HZ, t=np.arange(n) / S.GRID_HZ, v=np.full(n, 40.0),
             s=np.arange(n) * 0.8, gx=z, gy=z, gz=z, grade=z, thr=z, brk=z, abs=z, tc=z,
             yaw=None, yawacc=z, posy=None, lapdist=None, load=None, susp=None, fy=None, fx=None,
             gf=None, slip=None, grade_source="none")
    d.update(extra)
    return d


def test_lap_state_carries_the_input_channels():
    n = 200
    slip = np.vstack([np.full(n, a) for a in (0.02, 0.04, -0.01, -0.03)])
    ld = (900.0 + np.arange(n) * 1.0) % 1000.0              # wraps at 1000 mid-lap
    raw = _raw(n, slip=slip, yaw=0.1 * np.sin(np.arange(n) / 20), steer=np.linspace(-0.5, 0.5, n),
               lapdist=ld)
    st = S.lap_state(raw)
    assert st.alpha.shape == (2, n)
    assert np.allclose(st.alpha[:, 50], [0.03, -0.02], atol=1e-9)      # signed, rad, axle means
    assert np.array_equal(st.steer, raw["steer"])                        # unsmoothed, like thr/brk
    assert st.yaw is not None and np.allclose(st.yaw, S.smooth(raw["yaw"], S.SMOOTH_N))
    assert (np.diff(st.ld) >= -1e-9).all()                               # unwrapped
    # no jump at the wrap (unwrap's L defaults to the largest value, 999: within one sample)
    assert abs((st.ld[-1] - st.ld[0]) - (n - 1)) <= 1.0 + 1e-9
    assert (st.slip >= 0).all()                                          # the old |deg| field is unchanged
    assert np.allclose(st.slip[0, 50], np.degrees(0.02))


def test_missing_channels_are_none_and_survive_the_npz(tmp_path):
    bare = S.lap_state(_raw())                                           # no yaw / slip / steer / lapdist
    assert bare.steer is None and bare.yaw is None and bare.alpha is None and bare.ld is None
    n = 200
    full = S.lap_state(_raw(n, slip=np.full((4, n), 0.01), yaw=np.full(n, 0.2), steer=np.full(n, 0.3),
                            lapdist=np.arange(n, dtype=float)))
    red = S.FileReduction(file="x.duckdb", mtime=1.0, size=2, meta={}, track="T", car_model="M",
                          car_class="C", game_version="1", load_source=None, grade_source="none",
                          laps=[bare, full])
    p = tmp_path / "r.npz"
    S._save_npz(red, p)
    back = S._load_npz(p)
    b0, b1 = back.laps
    assert b0.steer is None and b0.yaw is None and b0.alpha is None and b0.ld is None
    for k in ("steer", "yaw", "alpha", "ld"):
        assert np.array_equal(getattr(b1, k), getattr(full, k))


def test_lap_raw_reads_steering_pos():
    class Lap:
        lap_number, lap_time_s = 1, 2.0
        time_s = np.arange(100) / S.GRID_HZ
        channels = {"Ground Speed": np.full(100, 144.0), "Steering Pos": np.linspace(-1, 1, 100)}
        lap_dist_raw = None
    assert np.array_equal(S.lap_raw(Lap())["steer"], Lap.channels["Steering Pos"])

    class NoSteer(Lap):
        channels = {"Ground Speed": np.full(100, 144.0)}
    assert S.lap_raw(NoSteer())["steer"] is None


def test_reduction_version_is_3():
    assert S.REDUCTION_VERSION == 3
