"""Synthetic "perfect driver" laps for the ideal-lap tests (design §8 T6).

A known car (ideal_car.CarModel) is solved on a closed synthetic line with
slow, medium and fast corners and crests; each solved speed profile becomes
50 Hz telemetry in the shape of ideal_state.lap_raw: speed, kinematic gx, gy,
gz, grade, pedals, ABS / TC where brakes / traction bind, Susp Force per wheel
from the true load model, Grip Fraction LOW and the slip angle past the knee
where an axle is at its limit.

Round 1 (design §13 R1): the noise is on the CAPACITY, not on gy. The true
capacity of both axles is multiplied by a field over lap distance: a place part
(the same on every lap) times a lap part (new on every lap), each log sd 0.035
with a 50 m correlation length. The perfect driver drives every lap at that
lap's capacity; gy, speed and the line are exact. (The first version put 5 %
noise on gy, which also bends the line: no recording does that.)
"""
import numpy as np

from app import ideal_car as C
from app import ideal_solver as SV
from app.ideal_state import G, GRID_HZ

DS = 2.0
KNEE_DEG = 4.0


def true_car(kind: str = "B") -> C.CarModel:
    """B: front-limited at speed (rear aero), rear-limited when slow; on line()
    each axle saturates on hundreds of samples per lap.
    A: rear-limited almost everywhere (the front saturates only at speed)."""
    a_f, a_r = (0.6e-4, 2.4e-4) if kind == "B" else (1.0e-4, 1.6e-4)
    lm = C.LoadModel(static=np.array([3000.0, 3000.0, 3667.0, 3667.0]),     # static front share 0.45
                     coef=np.array([[a_f, -0.12, +0.30, 0.9, +0.05],
                                    [a_f, -0.12, -0.30, 0.9, +0.05],
                                    [a_r, +0.12, +0.25, 0.9, -0.05],
                                    [a_r, +0.12, -0.25, 0.9, -0.05]]),
                     source="susp")
    d0, d2 = C.DRAG_PRIOR["LMGT3"]                     # the fit takes the class prior
    pv = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0]
    pg = [0.85, 0.85, 0.70, 0.50, 0.33, 0.20, 0.10]
    return C.CarModel(load=lm, mu1=[1.42, 1.40], k=[0.06, 0.04], c=[0.10, 0.15], s_front=0.45,
                      kb=0.95, kt=0.90, d0=d0, d2=d2, power_v=pv, power_g=pg, corner_drag=0.0)


def line(ds: float = DS) -> dict:
    """Closed line, about 3.9 km: hairpin, medium and fast corners, an S, crests."""
    segs = [(400, 0), (120, 1 / 45), (350, 0), (260, -1 / 130), (300, 0), (420, 1 / 260),
            (250, 0), (110, -1 / 70), (90, 1 / 70), (500, 0), (300, 1 / 180), (400, 0),
            (180, -1 / 90), (450, 0)]
    ks = np.concatenate([np.full(int(L / ds), k) for L, k in segs])
    ks = np.convolve(np.pad(ks, 15, mode="wrap"), np.ones(31) / 31, mode="valid")    # 60 m transitions
    s = np.arange(len(ks)) * ds
    L = s[-1] + ds
    h = 6.0 * np.sin(2 * np.pi * 3 * s / L) + 2.0 * np.sin(2 * np.pi * 7 * s / L)
    grade = np.gradient(h, ds)
    kv = np.gradient(grade, ds)                        # crest (h'' < 0) gives gz < 0
    z = np.zeros(len(ks))
    return dict(s=s, ks=ks, kv=kv, grade=grade, v=z + 30.0, thr=z, brk=z, ds=ds, time=0.0)


def noise_field(n: int, ds: float, sd: float, corr_m: float, rng) -> np.ndarray:
    """Periodic Gaussian field over the lap, log sd `sd`, correlated over
    `corr_m` (moving average of white noise over that length)."""
    if sd <= 0:
        return np.zeros(n)
    w = max(1, int(round(corr_m / ds)))
    e = rng.standard_normal(n)
    f = np.convolve(np.pad(e, (w, w), mode="wrap"), np.ones(w) / w, mode="same")[w:-w]
    return sd * (f - f.mean()) / f.std()


def perfect_laps(car, ln: dict, n_laps: int, rng, place_sd: float = 0.035, lap_sd: float = 0.035,
                 corr_m: float = 50.0, gf_usage: str = "combined") -> tuple:
    """(raws, sols, scales): n_laps lap_raw-shaped dicts of the car driven at
    its limit, each lap at its own capacity exp(place + lap) on the grid of
    `ln`; the true solves and the capacity scales per lap.
    gf_usage: "combined" (as the game: the usage of §5.5, drive and braking
    included) or "lateral" (|gy| / A only), to test a mechanism without the
    combined-slip bias of the lateral fit."""
    n, ds = len(ln["ks"]), ln["ds"]
    place = noise_field(n, ds, place_sd, corr_m, rng)
    raws, sols, scales = [], [], []
    for k in range(n_laps):
        scale = np.exp(place + noise_field(n, ds, lap_sd, corr_m, rng))
        sol = SV.solve(car, dict(ln, cap_scale=scale), "balanced")
        raws.append(_telemetry(car, ln, sol, scale, k, gf_usage))
        sols.append(sol)
        scales.append(scale)
    return raws, sols, scales


def _telemetry(car, ln, sol, scale, lap_no, gf_usage="combined"):
    v, ds = sol["v"], ln["ds"]
    t_grid = np.concatenate([[0.0], np.cumsum(ds / v)])     # time at each grid point (closing point too)
    T = t_grid[-1]
    s_grid = np.arange(len(v) + 1) * ds
    t = np.arange(0.0, T, 1.0 / GRID_HZ)
    s = np.interp(t, t_grid, s_grid)
    per = lambda a: np.interp(s, s_grid, np.append(a, a[0]))      # noqa: E731
    vt = per(v)
    gxt = per(sol["gxt"])
    grade = per(ln["grade"])
    gx = gxt - grade - car.drag(vt)
    gy = per(ln["ks"]) * vt * vt / G
    gz = np.clip(per(ln["kv"]) * vt * vt / G, SV.GZ_MIN, SV.GZ_MAX)
    code = sol["binding"][np.minimum((s / ds).astype(int), len(v) - 1)]
    thr = np.where(np.isin(code, ("power", "traction")), 100.0, np.where(gxt > 0, 40.0, 0.0))
    brk = np.where(code == "brake", 100.0, np.where(gxt < -0.3, 50.0, 0.0))
    abs_ = (code == "brake").astype(float)
    tc = (code == "traction").astype(float)
    sc = per(scale)
    uf, ur = SV.usage(car, vt, gxt, gy, gz)
    if gf_usage == "lateral":
        Af, Ar = car.axles(vt, gx, gy, gz)
        uf, ur = np.abs(gy) / Af, np.abs(gy) / Ar
    uf, ur = uf / sc, ur / sc                      # usage against THIS lap's capacity
    susp = car.load.static[:, None] * car.lam(vt, gx, gy, gz)
    gf, slip = [], []
    for u in (uf, uf, ur, ur):
        sat = u >= 0.995
        gf.append(np.where(sat, 0.15, 0.35 + 0.65 * np.clip(1 - u, 0, 1)))
        slip.append(np.radians(np.where(sat, KNEE_DEG + 1.5, KNEE_DEG * np.clip(u, 0, 1))))
    return dict(n=lap_no, time=float(T), t=t, v=vt,
                s=np.concatenate([[0.0], np.cumsum(0.5 * (vt[1:] + vt[:-1]) / GRID_HZ)]),
                gx=gx, gy=gy, gz=gz, thr=thr, brk=brk, abs=abs_, tc=tc, steer=None, yaw=None,
                yawacc=np.zeros(len(t)), posy=None, lapdist=s, load=None, susp=susp, fy=None, fx=None,
                gf=np.vstack(gf), slip=np.vstack(slip), grade=grade, grade_source="pos_y")


# ---------------------------------------------------------------------------
# Ideal inputs (design 2026-11-24-ideal-inputs-1lite §3.2, T12-T14): known
# input maps. brake: -gxt = a brk/100 + e1 v + e0; coast: gxa over
# [1, v, v^2, gy^2]; table: drive fraction f at pedal 5, 15, ..., 95 %;
# steer = a k + b US(gy) + c0 with k = yaw / v; US(gy) = u1 gy + u2 gy|gy|
# (= alpha_f - alpha_r, rad).
# Coast (task 9, 12/1/2026): the app's coast law is the car's own drag plus one
# offset, coast = -drag(v) + c0. PREVIOUSLY the true law was
# [-0.05, 0, -4.0e-5, -0.02] (its own v^2 and a gy^2 term), which the new law
# cannot represent. Fix: the true law is drag-shaped for true_car's drag (the
# LMGT3 prior), c0 = TRUE_COAST_C0: [c0 - d0, 0, -d2, 0]. Test data, not tolerances.
TRUE_COAST_C0 = -0.035
_D0, _D2 = C.DRAG_PRIOR["LMGT3"]
TRUE_INPUTS = {"brake": {"a": 1.80, "e1": 0.0015, "e0": 0.10},
               "coast": [TRUE_COAST_C0 - _D0, 0.0, -_D2, 0.0],
               "table": [0.05, 0.15, 0.26, 0.37, 0.48, 0.58, 0.68, 0.77, 0.86, 1.0],
               "steer": {"a": 9.0, "b": -2.8, "c0": 0.0},
               "us": [0.012, 0.004]}
PEDAL_BINS = np.arange(5.0, 100.0, 10.0)        # centres of the 10 % pedal bins


def true_coast(v, gy):
    c = TRUE_INPUTS["coast"]
    return c[0] + c[1] * v + c[2] * v * v + c[3] * gy * gy


def true_us(gy):
    u1, u2 = TRUE_INPUTS["us"]
    return u1 * gy + u2 * gy * np.abs(gy)


def true_throttle_frac(thr):
    """F(pedal %): the table, linear between bin centres, 0 at 0 % and 1 at >= 95 %."""
    return np.interp(thr, np.r_[0.0, PEDAL_BINS], np.r_[0.0, TRUE_INPUTS["table"]])


def true_throttle_pedal(frac):
    """F^-1: pedal % for a drive fraction; a fraction >= 1 (the engine curve) is 100 %."""
    f = np.asarray(frac, float)
    p = np.interp(f, np.r_[0.0, TRUE_INPUTS["table"]], np.r_[0.0, PEDAL_BINS])
    return np.where(f >= 1.0, 100.0, p)


PEDAL_NOISE, STEER_NOISE = 3.0, 0.02                # % pts, steering units (design §3.2)


def pedal_noise(p, rng) -> np.ndarray:
    """N(0, PEDAL_NOISE) on a pedal trace where the foot holds it between the
    stops (0 < p < 100), clipped to 0..100; a pedal at a stop (released, or
    flat) reads exactly 0 / 100, as in the recordings.
    PREVIOUSLY the noise was on every sample and clipped: a released pedal read
    a half-normal floor of ~1.2 % (and flat ~98.8 %), which biased the brake
    map's e0 by about -8 % (task-2 report, fix round)."""
    p = np.asarray(p, float)
    held = (p > 0) & (p < 100)
    return np.where(held, np.clip(p + rng.normal(0, PEDAL_NOISE, len(p)), 0, 100), p)


def lap_code(raw: dict, sol: dict, ds: float = DS) -> np.ndarray:
    """The solve's binding code at each 50 Hz sample of `raw` (as _telemetry)."""
    n = len(sol["binding"])
    return sol["binding"][np.minimum((np.asarray(raw["lapdist"]) / ds).astype(int), n - 1)]


def with_inputs(raw: dict, car, rng, noise: bool = True, code=None) -> dict:
    """A copy of a perfect_laps raw with brk, thr, steer, yaw and signed slip
    from TRUE_INPUTS. Mode per sample as design §2.4 (on the unsmoothed state):
    brake if -gxt > e1 v + e0 + 0.05 g, drive if gxa > coast + 0.03 g, else
    coast (both pedals 0). Brake: the true map, clipped 0..100; `abs` = 1 only
    where the map would need more than 100 % (replaces _telemetry's abs). Drive: F^-1 of
    (gxa - coast) / (power - coast), and 100 where `code` (the solve's binding
    code per sample, see lap_code) is power or traction; code=None: no such rule.
    noise: pedal_noise on both pedals, N(0, 0.02) on steer.

    These laps are for the INPUT MAPS only. Their slip (+-US/2 per axle) is not
    the knee model's, so they are not for axle fits."""
    out = dict(raw)
    v, gy = np.asarray(raw["v"], float), np.asarray(raw["gy"], float)
    gxa = np.asarray(raw["gx"], float) + np.asarray(raw["grade"], float)
    gxt = gxa + car.drag(v)
    b = TRUE_INPUTS["brake"]
    coast = true_coast(v, gy)
    braking = -gxt > b["e1"] * v + b["e0"] + 0.05
    driving = ~braking & (gxa > coast + 0.03)
    need = 100 * (-gxt - b["e1"] * v - b["e0"]) / b["a"]
    brk = np.where(braking, np.clip(need, 0, 100), 0.0)
    # ABS: _telemetry marks every brake-bound sample, but this driver modulates
    # the pedal to the limit through the map, so ABS works only where the map at
    # 100 % cannot give the decel (design §2.1). Kept as _telemetry, every brake
    # sample would be ABS and no brake map could be fitted.
    abs_ = (braking & (need > 100)).astype(float)
    span = np.maximum(car.power(v, gy) - coast, 1e-6)
    thr = np.where(driving, true_throttle_pedal((gxa - coast) / span), 0.0)
    if code is not None:
        thr = np.where(driving & np.isin(code, ("power", "traction")), 100.0, thr)
    vs = np.maximum(v, 1.0)                         # yaw / v and gy / v: no blow-up at a standstill
    yaw = G * gy / vs
    us = true_us(gy)
    s = TRUE_INPUTS["steer"]
    steer = s["a"] * yaw / vs + s["b"] * us + s["c0"]
    if noise:
        brk, thr = pedal_noise(brk, rng), pedal_noise(thr, rng)
        steer = steer + rng.normal(0, STEER_NOISE, len(v))
    out.update(brk=brk, thr=thr, abs=abs_, steer=steer, yaw=yaw,
               slip=np.vstack([us / 2, us / 2, -us / 2, -us / 2]))
    return out


SWEEP_PEDALS = (15.0, 25.0, 35.0, 45.0, 55.0, 65.0, 75.0, 85.0, 95.0)
SWEEP_STARTS = (80.0, 60.0, 40.0, 25.0)            # m/s
SWEEP_RUN_S, SWEEP_GAP_S, SWEEP_V_MIN = 1.5, 1.0, 12.0
# 4 passes (~11 400 samples, ~3.8 min of "lap"): the sweep alone fits the map
# exactly; what is left comes from the perfect laps' at-limit samples (errors
# in the pedal the car did not feel), diluted by the sweep. Measured, 6 perfect
# laps + sweep, 8 seeds, worst |error| a / e0 / e1: 1 pass 0.19 / 2.44 / 2.47 %,
# 2 passes 0.13 / 1.66 / 1.55 %, 4 passes 0.09 / 1.02 / 0.91 %.
SWEEP_REPEATS = 4


def brake_sweep_raw(car, rng, noise: bool = True, lap_no: int = 99, repeats: int = SWEEP_REPEATS) -> dict:
    """A lap_raw-shaped "lap" of straight-line braking runs on the TRUE brake
    map (controller ruling R9): every pedal of SWEEP_PEDALS from every speed of
    SWEEP_STARTS, `repeats` times over (each with its own noise; see
    SWEEP_REPEATS), SWEEP_RUN_S each (or until SWEEP_V_MIN), gy = 0, grade 0,
    thr 0, ABS off (95 % needs < 100 %, so the map never runs out).
    WHY: the perfect driver brakes straight only at the limit (pedal 80-98 %,
    v 44-70 m/s), where e0 and e1 cannot be told apart from a.
    Runs are separated by SWEEP_GAP_S at pedal 0, where the decel is the brake
    map at 0 % (-gxt = e1 v + e0), so the signal is linear in the pedal across
    the edges and the 0.2 s smoothing adds no bias. The speed steps to the next
    run's start in the middle of a gap (far from any brk > 3 % window).
    The gaps are NOT the TRUE coast law: leave this lap out of coast/throttle
    fits. Noise: pedal_noise on the held pedal (3 % pts), applied as the
    driver's input (see the loop), N(0, 0.02) on steer."""
    b, dt = TRUE_INPUTS["brake"], 1.0 / GRID_HZ
    v_l, brk_l = [], []

    decel = lambda p, v: G * (b["a"] * p / 100 + b["e1"] * v + b["e0"] + car.drag(v))  # noqa: E731  -G gx, m/s^2

    def coast(v0, n, back=False):
        """n samples at pedal 0 from v0 (back=True: n samples ENDING just before v0)."""
        v = np.empty(n)
        for i in range(n):
            if back:
                v0 += decel(0.0, v0) * dt
            v[i] = v0
            if not back:
                v0 -= decel(0.0, v0) * dt
        return v[::-1] if back else v

    ng, nrun = int(SWEEP_GAP_S * GRID_HZ), int(SWEEP_RUN_S * GRID_HZ)
    for v_start, p in [(v0, p) for _ in range(repeats) for v0 in SWEEP_STARTS for p in SWEEP_PEDALS]:
        v_l.append(coast(v_start, ng // 2, back=True))      # second half of the gap before the run
        brk_l.append(np.zeros(ng // 2))
        # Noise is the driver's foot: it goes on the pedal BEFORE the car
        # responds, so the decel follows the noisy pedal through the true map.
        # PREVIOUSLY (noise added after the decel, as with_inputs must: there the
        # pedal is derived from the solver's decel) the pedal carried noise the
        # car never felt, and least squares attenuated a by var(noise)/var(pedal)
        # and pushed e0 up ~0.8 % (errors in variables).
        pr = np.full(nrun, p)
        pr = pedal_noise(pr, rng) if noise else pr
        v, vs = v_start, []
        for pi in pr:
            if v < SWEEP_V_MIN:
                break
            vs.append(v)
            v -= decel(pi, v) * dt
        v_l.append(np.array(vs))
        brk_l.append(pr[:len(vs)])
        v_l.append(coast(v, ng - ng // 2))                  # first half of the next gap
        brk_l.append(np.zeros(ng - ng // 2))
    v, brk = np.concatenate(v_l), np.concatenate(brk_l)
    n = len(v)
    gxt = -(b["a"] * brk / 100 + b["e1"] * v + b["e0"])
    gx = gxt - car.drag(v)                                       # grade 0
    t = np.arange(n) * dt
    s = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)])
    thr, steer = np.zeros(n), np.full(n, TRUE_INPUTS["steer"]["c0"])  # thr released: at its stop, no noise
    if noise:
        steer = steer + rng.normal(0, STEER_NOISE, n)
    z = np.zeros(n)
    return dict(n=lap_no, time=float(n * dt), t=t, v=v, s=s, gx=gx, gy=z, gz=z.copy(), thr=thr, brk=brk,
                abs=z.copy(), tc=z.copy(), steer=steer, yaw=z.copy(), yawacc=z.copy(), posy=None, lapdist=s,
                load=None, susp=None, fy=None, fx=None, gf=None, slip=np.zeros((4, n)), grade=z.copy(),
                grade_source="pos_y")


THR_SWEEP_PEDALS = tuple(float(p) for p in PEDAL_BINS)   # 5, 15, ..., 95 %: one run per table bin
THR_SWEEP_STARTS = (20.0, 40.0, 60.0, 75.0)              # m/s
THR_SWEEP_GY = (0.0, 0.8, -1.5)                          # g: straight and cornering (coast has gy^2)
THR_SWEEP_RUN_S, THR_SWEEP_GAP_S = 1.5, 1.0
THR_SWEEP_V = (15.0, 80.0)                               # a run stops outside this speed band
THR_SWEEP_REPEATS = 1


def throttle_sweep_raw(car, rng, noise: bool = True, lap_no: int = 98,
                       repeats: int = THR_SWEEP_REPEATS) -> dict:
    """A lap_raw-shaped "lap" of drive runs on the TRUE throttle law (controller
    ruling R11): every pedal of THR_SWEEP_PEDALS from every speed of
    THR_SWEEP_STARTS at every lateral g of THR_SWEEP_GY, THR_SWEEP_RUN_S each
    (or until the speed leaves THR_SWEEP_V), separated by THR_SWEEP_GAP_S of
    coast (pedal 0, gxa = true_coast). gxa = coast + F(pedal) (power - coast)
    over the TRUE engine curve car.power(v, gy); grade 0, brake 0, TC off.
    WHY: the perfect driver is flat on the power- and traction-bound samples and
    off elsewhere; part throttle fills 3-4 of the ten 10 % bins (measured,
    seed 2026), and the coast samples sit at few (v, gy) pairs.
    The gaps ARE the true coast law (unlike brake_sweep_raw's), so they also
    make the coast fit identifiable over v and gy. Speed and gy step to the next
    run's values in the middle of a gap (pedal 0 on both sides). Noise:
    pedal_noise on the held pedal applied as the driver's input (the car
    responds to the noisy pedal, see brake_sweep_raw), N(0, 0.02) on steer."""
    dt = 1.0 / GRID_HZ
    accel = lambda p, v, gy: G * (true_coast(v, gy) + true_throttle_frac(p) * (car.power(v, gy) - true_coast(v, gy)))  # noqa: E731

    def coast(v0, gy, n, back=False):
        """n samples at pedal 0 from v0 (back=True: n samples ENDING just before v0)."""
        v = np.empty(n)
        for i in range(n):
            if back:
                v0 -= accel(0.0, v0, gy) * dt
            v[i] = v0
            if not back:
                v0 += accel(0.0, v0, gy) * dt
        return v[::-1] if back else v

    ng, nrun = int(THR_SWEEP_GAP_S * GRID_HZ), int(THR_SWEEP_RUN_S * GRID_HZ)
    v_l, thr_l, gy_l = [], [], []
    runs = [(gy, v0, p) for _ in range(repeats) for gy in THR_SWEEP_GY for v0 in THR_SWEEP_STARTS
            for p in THR_SWEEP_PEDALS]
    for gy, v_start, p in runs:
        v_l.append(coast(v_start, gy, ng // 2, back=True))
        thr_l.append(np.zeros(ng // 2))
        pr = np.full(nrun, p)
        pr = pedal_noise(pr, rng) if noise else pr
        v, vs = v_start, []
        for pi in pr:
            if not THR_SWEEP_V[0] <= v <= THR_SWEEP_V[1]:
                break
            vs.append(v)
            v += accel(pi, v, gy) * dt
        v_l.append(np.array(vs))
        thr_l.append(pr[:len(vs)])
        v_l.append(coast(v, gy, ng - ng // 2))
        thr_l.append(np.zeros(ng - ng // 2))
        gy_l.append(np.full(ng + len(vs), gy))
    v, thr, gy = np.concatenate(v_l), np.concatenate(thr_l), np.concatenate(gy_l)
    n = len(v)
    gx = true_coast(v, gy) + true_throttle_frac(thr) * (car.power(v, gy) - true_coast(v, gy))   # = gxa, grade 0
    t = np.arange(n) * dt
    s = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)])
    steer = np.full(n, TRUE_INPUTS["steer"]["c0"])
    if noise:
        steer = steer + rng.normal(0, STEER_NOISE, n)
    z = np.zeros(n)
    return dict(n=lap_no, time=float(n * dt), t=t, v=v, s=s, gx=gx, gy=gy, gz=z.copy(), thr=thr, brk=z.copy(),
                abs=z.copy(), tc=z.copy(), steer=steer, yaw=z.copy(), yawacc=z.copy(), posy=None, lapdist=s,
                load=None, susp=None, fy=None, fx=None, gf=None, slip=np.zeros((4, n)), grade=z.copy(),
                grade_source="pos_y")
