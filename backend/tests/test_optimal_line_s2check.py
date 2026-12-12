"""Stage-2 V-D1 helpers (no casadi needed): the windows tile the lap once,
the model traces are smoothed in time like the recorded channels, the
tyre-peak reader."""
import json

import numpy as np
import pytest

from app import optimal_line_s2check as S2


def test_windows_tile_the_lap_once():
    geo = {"M": 2039, "ds": 2.0}
    seen = np.zeros(geo["M"], int)
    for idx, keep in S2._windows(geo):
        assert set(keep.tolist()) <= set(idx.tolist())
        # the scored part keeps >= 40 m from both window ends
        pos = {int(k): i for i, k in enumerate(idx)}
        p = np.array([pos[int(k)] for k in keep])
        assert p.min() >= 20 and p.max() <= len(idx) - 21
        seen[keep] += 1
    assert np.all(seen == 1)


def test_smooth_like_recorded_in_time():
    n = 400
    dt = np.full(n, 0.05)                         # 2 m at 40 m/s
    const = np.full(n, 0.3)
    assert np.allclose(S2.smooth_like_recorded(const, dt, 0.2), 0.3)
    zig = 0.1 * (-1.0) ** np.arange(n)             # node-to-node zigzag
    assert np.abs(S2.smooth_like_recorded(zig, dt, 0.2)).max() < 0.03
    slow = np.sin(2 * np.pi * np.arange(n) / 200)  # 10 s period: kept
    assert np.allclose(S2.smooth_like_recorded(slow, dt, 0.2), slow, atol=0.01)


def test_tyre_peaks_from_profile(tmp_path):
    prof = {"tire_fit_cache": {"front": {"fit": {"peak_slip_deg": 4.0, "peak_observed": True}},
                               "rear": {"fit": {"peak_slip_deg": 3.9, "peak_observed": False}}}}
    (tmp_path / "Car X.json").write_text(json.dumps(prof), encoding="utf-8")
    pk, st = S2.tyre_peaks("Car X", tmp_path)
    assert pk == {"front": 4.0, "rear": 3.9}
    assert st == {"front": "observed", "rear": "rising_at_edge"}
    assert S2.tyre_peaks("Missing", tmp_path) == (None, None)
