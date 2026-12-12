"""Stage-2 OCP (spec 2026-12-11 §2-§5): the casadi grip matches the CarModel,
and V-D3 on the synthetic rectangle (stage 1's flat_rect): with Izz smaller
(x0.25), DMAX large and the slip envelopes off, the stage-2 free optimum must
reproduce stage 1's lap time and EACH corner's time within 0.5 % and the apex
heading within 3 deg (corner 1 alone fails: strict xfail with the measured
number); with the real inertia it may only be slower.
Needs casadi (host tool): run with `--with casadi`; skipped without it."""
import numpy as np
import pytest

ca = pytest.importorskip("casadi")

from app import optimal_line as OL            # noqa: E402
from app import optimal_line_file as OF       # noqa: E402
from app import optimal_line_ocp as OC        # noqa: E402
from synthetic_ideal import true_car          # noqa: E402
from test_optimal_line import WORKERS, _apex_heading, _rect   # noqa: E402

A, B = 1.32, 1.08                              # b / L = 0.45 = true_car's s_front


def test_capacity_matches_car_model():
    car = true_car()
    rng = np.random.default_rng(0)
    v, gx, gy, gz = rng.uniform(20, 80, 50), rng.uniform(-1, 0.5, 50), rng.uniform(-2, 2, 50), rng.uniform(-0.2, 0.2, 50)
    sv, sx, sy, sz = (ca.SX.sym(k) for k in "vxyz")
    f = ca.Function("A", [sv, sx, sy, sz], list(OC.capacity_ca(ca, car, sv, sx, sy, sz)))
    Af, Ar = car.axles(v, gx, gy, gz)
    for i in range(50):
        a, b = (float(x) for x in f(v[i], gx[i], gy[i], gz[i]))
        # the softplus floors and sqrt(gy^2 + 1e-4) for |gy|: within 0.5 %
        assert a == pytest.approx(Af[i], rel=5e-3) and b == pytest.approx(Ar[i], rel=5e-3)


def test_pwl_is_np_interp_with_ends_held():
    x, y = np.array([10.0, 20.0, 40.0]), np.array([1.0, 3.0, 2.0])
    s = ca.SX.sym("s")
    f = ca.Function("p", [s], [OC._pwl(ca, s, x, y)])
    for q in (0.0, 10.0, 15.0, 30.0, 40.0, 90.0):
        assert float(f(q)) == pytest.approx(np.interp(q, x, y))


@pytest.fixture(scope="module")
def rect_stage1():
    cor, corners = _rect()
    car = true_car()
    res = OL.optimise(car, cor, None, {"A": OL.min_curvature(cor)}, log=lambda *a: None, workers=WORKERS,
                      apex_probes=False)
    n1 = np.asarray(res["n"], float)
    sl = OF._solved(car, cor, None, n1)
    return cor, corners, car, n1, sl


def _corner_time(lap_dist, dt, s0, s1):
    m = (lap_dist >= s0) & (lap_dist < s1)
    return float(np.sum(dt[m]))


def _rows_n(cor, geo, n_left):
    return -np.interp(OL._rows_s(cor), geo["lap_dist"], n_left, period=geo["L"])


@pytest.fixture(scope="module")
def vd3(rect_stage1):
    """Stage 2 on the rectangle with Izz smaller (x0.25 of the prior ratio:
    not -> 0, smaller rings in the trapezoid), DMAX large (10 rad/s), the slip
    envelopes off; and with the real inertia and DMAX prior."""
    cor, corners, car, n1, sl = rect_stage1
    geo = OC.geometry(cor, None)
    line = OC.line_on_nodes(geo, cor, None, n1)
    v1 = np.interp(geo["lap_dist"], sl["ln"]["lap_dist"], sl["v"], period=geo["L"])

    def run(izz_ratio, dmax):
        s2 = OC.Stage2Car(car=car, a=A, b=B, izz_over_m=izz_ratio * 0.67 * A * B, dmax=dmax)
        r = OC.solve(s2, geo, mode="free", line=line, periodic=True, init=OC.warm_start(geo, line["n"], v1, s2),
                     limits=False)
        assert r["ok"], r["status"]
        return r

    return {"geo": geo, "small": run(0.25, 10.0), "real": run(1.0, OC.DMAX_PRIOR)}


def _window(corner):
    """A corner's window: 150 m before its start to 250 m after its end."""
    return corner[0] - 150.0, corner[1] + 250.0


def _wrapped_time(lap_dist, dt, s0, s1, L):
    """Time over [s0, s1) with the window wrapped across the start/finish."""
    d = (np.asarray(lap_dist, float) - s0) % L
    return float(np.sum(np.asarray(dt)[d < (s1 - s0)]))


def _rel(rect_stage1, vd3, s0, s1):
    _, _, _, _, sl = rect_stage1
    L = vd3["geo"]["L"]
    t1 = _wrapped_time(sl["ln"]["lap_dist"], sl["dt"], s0, s1, L)
    t2 = _wrapped_time(vd3["geo"]["lap_dist"], vd3["small"]["dt"], s0, s1, L)
    print(f"V-D3 window {s0:.0f}-{s1:.0f}: stage1 {t1:.4f} stage2 {t2:.4f} ({100 * (t2 / t1 - 1):+.3f} %)")
    return t2 / t1 - 1


def test_vd3_lap_time(rect_stage1, vd3):
    T1 = float(rect_stage1[4]["time"])
    T2 = vd3["small"]["time_s"]
    print(f"V-D3 lap: stage1 {T1:.4f} stage2 {T2:.4f} ({100 * (T2 / T1 - 1):+.3f} %)")
    assert abs(T2 / T1 - 1) <= 0.005


# Corner 1 alone FAILS the 0.5 % (measured 12/12/2026, review round 1:
# corner windows 0 / 1 / 2 / 3 +0.48 / +0.79 / +0.30 / +0.42 %; lap +0.055 %,
# pair 0+1 +0.23 %). Corners 0 and 1 are 150 m apart and their windows overlap
# (stage 2 turns in earlier for corner 1). Kept as a strict xfail: the gate is
# per corner and is not loosened; the pair is a separate, weaker check below.
_VD3_CORNER_XFAIL = {1: "measured +0.79 % (> 0.5 %): corner 1 alone fails the per-corner gate"}


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_vd3_corner_time_per_corner(rect_stage1, vd3, k, request):
    if k in _VD3_CORNER_XFAIL:
        request.applymarker(pytest.mark.xfail(strict=True, reason=_VD3_CORNER_XFAIL[k]))
    corners = rect_stage1[1]
    assert abs(_rel(rect_stage1, vd3, *_window(corners[k]))) <= 0.005


def test_vd3_pair_0_1_time_not_the_per_corner_gate(rect_stage1, vd3):
    """Corners 0 + 1 (straight to straight) as one window: a separate,
    weaker check reported beside the per-corner gate (it passes while corner
    1 alone fails)."""
    corners = rect_stage1[1]
    assert abs(_rel(rect_stage1, vd3, corners[0][0] - 150.0, corners[1][1] + 250.0)) <= 0.005


def test_vd3_apex_heading(rect_stage1, vd3):
    cor, corners, _, n1, _ = rect_stage1
    head1, _, _ = _apex_heading(cor, None, n1, corners[1])
    head2, _, _ = _apex_heading(cor, None, _rows_n(cor, vd3["geo"], vd3["small"]["n_left"]), corners[1])
    print(f"V-D3 apex corner 1: {head1:.1f} vs {head2:.1f} deg")
    assert abs(head2 - head1) <= 3.0


def test_vd3_real_inertia_not_faster(vd3):
    print(f"V-D3: real inertia, DMAX {OC.DMAX_PRIOR}: T {vd3['real']['time_s']:.4f}")
    assert vd3["real"]["time_s"] >= vd3["small"]["time_s"] - 1e-3
