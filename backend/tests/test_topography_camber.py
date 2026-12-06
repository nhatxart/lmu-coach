"""Optional camber2 per topography row (spec 2026-12-04-optimal-line §3.6):
y = h + bank*lat + camber2*lat^2, fitted only where the row's probes span
>= 6 m of lat with probes in both outer thirds and the quadratic term lowers
the weighted residual by >= 20 %; else 0."""

import numpy as np
import pytest

from app import track_topography as tt

L = 600.0


def _ps(s, lat, y):
    n = len(s)
    return tt.ProbeSet(s=s, lat=lat, y=y, w=np.ones(n), paint_s=np.array([]),
                       paint_lat=np.array([]), paint_kind=np.array([], dtype=int))


def _grid(lat_lo, lat_hi, n_lat=15):
    s0 = np.arange(0.0, L, 0.5)
    lats = np.linspace(lat_lo, lat_hi, n_lat)
    S, LAT = np.meshgrid(s0, lats)
    return S.ravel(), LAT.ravel()


def test_wide_probes_recover_camber2():
    s, lat = _grid(-7.0, 7.0)
    y = 0.03 * lat + 0.004 * lat ** 2
    lay = tt.build_layout_topography([_ps(s, lat, y)], L)
    c2 = np.asarray(lay["camber2"])
    assert np.max(np.abs(c2 - 0.004)) < 0.0005
    assert np.max(np.abs(np.asarray(lay["bank"]) - 0.03)) < 0.002
    assert np.max(np.abs(np.asarray(lay["h"]))) < 0.01      # h stays the height at lat 0
    q = np.arange(0.0, L, 3.0)
    for la in (-6.0, 0.0, 6.0):
        err = tt.lookup_height(lay, q, np.full_like(q, la)) - (0.03 * la + 0.004 * la ** 2)
        assert np.max(np.abs(err)) < 0.02, la
        assert np.allclose(tt.cross_slope(lay, q, np.full_like(q, la)),
                           0.03 + 2 * 0.004 * la, atol=0.008)
    grade, bank = tt.grade_bank(lay, q)                      # bank at lat 0, as before
    assert np.allclose(bank, 0.03, atol=0.002)


def test_narrow_probes_give_zero_camber2():
    s, lat = _grid(-2.0, 2.0)
    y = 0.03 * lat + 0.004 * lat ** 2
    lay = tt.build_layout_topography([_ps(s, lat, y)], L)
    assert np.all(np.asarray(lay["camber2"]) == 0.0)


def test_one_outer_third_nearly_empty_gives_zero_camber2():
    """>= 6 m span, but the highest third holds only a few stray probes: the
    curvature would rest on them alone (a bank error at one edge, a kerb)."""
    s, lat = _grid(-7.0, -1.5, n_lat=12)
    s_far = np.arange(0.0, L, 4.0)                 # ~1 probe per 2 m row out at +2
    s, lat = np.r_[s, s_far], np.r_[lat, np.full_like(s_far, 2.0)]
    y = 0.03 * lat + 0.004 * lat ** 2
    lay = tt.build_layout_topography([_ps(s, lat, y)], L)
    assert np.all(np.asarray(lay["camber2"]) == 0.0)

def test_small_improvement_gives_zero_camber2():
    """A wide row whose quadratic term explains < 20 % of the residual."""
    rng = np.random.default_rng(3)
    s, lat = _grid(-7.0, 7.0)
    noise = rng.normal(0.0, 0.05, len(s))
    y = 0.03 * lat + 0.0003 * lat ** 2 + noise
    lay = tt.build_layout_topography([_ps(s, lat, y)], L)
    assert np.all(np.asarray(lay["camber2"]) == 0.0)


def test_old_layout_without_camber2_reads_zero():
    lay = {"length_m": 100.0, "row_step_m": 2.0, "rows": 50,
           "h": [1.0] * 50, "bank": [0.05] * 50}
    q = np.array([1.0, 50.0, 99.0])
    assert np.allclose(tt.cross_slope(lay, q, np.array([-5.0, 0.0, 5.0])), 0.05)
    assert np.allclose(tt.lookup_height(lay, q, np.array([-5.0, 0.0, 5.0])),
                       [0.75, 1.0, 1.25])
