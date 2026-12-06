"""ideal_solver with the lateral / normal offsets of a 3D line (optimal line
design 12/4/2026 §4 and §11 R5): gy = ks v^2 / g + gy0, gz = kv v^2 / g + gz0.
A line without them (every driven line) is solved exactly as before."""

import numpy as np
import pytest

from app import ideal_solver as SV
from app.ideal_state import G
from synthetic_ideal import line, true_car


def test_offsets_zero_identical():
    car, ln = true_car(), line()
    a = SV.solve(car, ln)
    z = np.zeros(len(ln["ks"]))
    b = SV.solve(car, dict(ln, gy0=z, gz0=z.copy()))
    for k in ("v", "vc", "gxt"):
        assert np.array_equal(a[k], b[k]), k
    assert list(a["binding"]) == list(b["binding"])
    assert a["time"] == b["time"]
    # the other gy / gz sites
    uf, ur = SV.usage_on_line(car, ln, a["v"], a["gxt"])
    uf0, ur0 = SV.usage_on_line(car, dict(ln, gy0=z, gz0=z), a["v"], a["gxt"])
    assert np.array_equal(uf, uf0) and np.array_equal(ur, ur0)
    assert np.array_equal(SV.axle_limit(car, ln, 0), SV.axle_limit(car, dict(ln, gy0=z, gz0=z), 0))


def _const_line(ks, n=100, **kw):
    z = np.zeros(n)
    return dict(s=np.arange(n) * 2.0, ks=np.full(n, ks), kv=z, grade=z.copy(), v=z + 30.0,
                thr=z.copy(), brk=z.copy(), ds=2.0, time=0.0, **kw)


def test_offset_raises_vc():
    car = true_car()
    ks = 1 / 100.0
    base = _const_line(ks)
    vc0, _ = SV.corner_limit(car, base)
    vc1, _ = SV.corner_limit(car, _const_line(ks, gy0=np.full(100, -0.05)))
    vc2, _ = SV.corner_limit(car, _const_line(ks, gy0=np.full(100, +0.05)))
    assert np.all(vc1 > vc0 + 0.1) and np.all(vc2 < vc0 - 0.1)
    # the scan reference agrees with the direct bisection with offsets too
    vs, _ = SV.corner_limit(car, _const_line(ks, gy0=np.full(100, -0.05)), scan=True)
    assert np.allclose(vs, vc1, atol=1e-3)
    # gz0 > 0 (more normal load) raises it as well
    vc3, _ = SV.corner_limit(car, _const_line(ks, gz0=np.full(100, 0.1)))
    assert np.all(vc3 > vc0)
    # whole solve on the opposing offset: faster
    assert SV.solve(car, _const_line(ks, gy0=np.full(100, -0.05)))["time"] < SV.solve(car, base)["time"]


@pytest.mark.parametrize("scan", [False, True])
def test_r5_infeasible_low_feasible_high_raises(scan):
    """§11 R5: a point infeasible at 6 m/s while feasible at a higher speed
    breaks the bisection's premise and is an error, not a silent 6 m/s."""
    car = true_car()
    ks = 3.0 * G / 115.0 ** 2          # ks v^2 / g cancels gy0 = -3 at 115 m/s
    with pytest.raises(ValueError, match="R5"):
        SV.corner_limit(car, _const_line(ks, n=20, gy0=np.full(20, -3.0)), scan=scan)
    # cancelling in the middle of the speed range (not at 115): caught too
    ks = 3.0 * G / 60.0 ** 2
    with pytest.raises(ValueError, match="R5"):
        SV.corner_limit(car, _const_line(ks, n=20, gy0=np.full(20, -3.0)), scan=scan)
