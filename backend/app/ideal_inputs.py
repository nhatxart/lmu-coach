"""Ideal driver inputs, phase 1-lite (design 2026-11-24-ideal-inputs-1lite-design.md):
inverse input maps fitted per recording, which turn the ideal lap's speed
profile into ideal pedals. Pure numpy, no FastAPI.

This module so far: the brake map and the throttle map (§1.2 / §2.2, see
the throttle section below). The brake map (§1.1 measured, §2.1 the app's map):
    -gxt = a * brk/100 + e1 * v + e0
gxt = gx + grade + drag(v), the tyre-side longitudinal g the solver uses.
Fitted by least squares on the 0.2 s smoothed pedal, on samples with
brk > 3 %, throttle < 5 %, ABS off and |gy| < 0.4, lag 0 (measured: none at
50 Hz with 0.2 s smoothing).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .ideal_state import GRID_HZ, SMOOTH_N, State, smooth

INPUTS_VERSION = 1
BRAKE_MIN_N = 200            # braking samples (4 s at 50 Hz) for a brake map
BRK_ON, THR_OFF = 3.0, 5.0   # % pedal: braking, and not on the throttle (§2.1)
ABS_OFF = 0.5
GY_STRAIGHT = 0.4            # g: braking in a straight line (no combined slip)
ABS_BINS = np.arange(0.0, 101.0, 20.0)


@dataclass
class BrakeMap:
    """One file's brake map. r2 / rms_pct are HELD OUT (fit on the even-index
    laps, scored on the odd ones; None with one lap); a, e0, e1 are fitted on
    all laps (the plan's call: §2.1 stores the held-out score, not which
    coefficients are served). rms_pct = decel RMS in pedal % pts (g / a)."""
    a: float
    e0: float
    e1: float
    r2: float | None
    rms_pct: float | None
    n: int
    abs_share: list          # share of ABS active per 20 % pedal bin, 0-20 ... 80-100 %
    cap: float               # p99 of the pedal while braking (brk_cap, §2.1)
    scope: str

    def decel(self, brk, v) -> np.ndarray:
        """-gxt (g) the pedal gives at speed v."""
        return self.a * np.asarray(brk, float) / 100 + self.e1 * np.asarray(v, float) + self.e0

    def pedal(self, neg_gxt, v) -> np.ndarray:
        """Pedal % for a decel -gxt at speed v; unclipped (the caller clips to cap)."""
        return 100 * (np.asarray(neg_gxt, float) - self.e1 * np.asarray(v, float) - self.e0) / self.a

    def to_dict(self) -> dict:
        d = asdict(self)
        d["abs_share"] = [float(x) for x in self.abs_share]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "BrakeMap":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


def _cat(states: list[State], f) -> np.ndarray:
    """f(state) of every lap, concatenated (per lap first: no smoothing or shift
    runs across a lap boundary)."""
    return np.concatenate([np.asarray(f(s), float) for s in states]) if states else np.zeros(0)


def _brake_arrays(states: list[State], car) -> dict:
    """Concatenated per-sample arrays of `states` (the pedals 0.2 s smoothed, as
    the other signals in a State are)."""
    cat = lambda f: _cat(states, f)  # noqa: E731
    v = cat(lambda s: s.v)
    return dict(v=v, ngxt=-(cat(lambda s: s.gx + s.grade) + car.drag(v)),
                brk=cat(lambda s: smooth(s.brk, SMOOTH_N)), thr=cat(lambda s: smooth(s.thr, SMOOTH_N)),
                abs=cat(lambda s: s.abs), gy=cat(lambda s: s.gy))


def _brake_mask(d: dict) -> np.ndarray:
    return (d["brk"] > BRK_ON) & (d["thr"] < THR_OFF) & (d["abs"] < ABS_OFF) & (np.abs(d["gy"]) < GY_STRAIGHT)


def _lstsq_brake(d: dict, m: np.ndarray) -> np.ndarray | None:
    """(a, e1, e0), or None when the columns are rank deficient (a constant
    pedal or speed: lstsq would return a minimum-norm answer, not the map)."""
    if m.sum() < 3:
        return None
    X = np.c_[d["brk"][m] / 100, d["v"][m], np.ones(int(m.sum()))]
    co, _, rank, _ = np.linalg.lstsq(X, d["ngxt"][m], rcond=None)
    return co if rank == 3 else None


def _usable(co) -> bool:
    """Never a number from a failed map: finite and a > 0 (pedal() divides by a)."""
    return co is not None and bool(np.all(np.isfinite(co))) and co[0] > 0


def _heldout_r2(y: np.ndarray, pred: np.ndarray, min_n: int) -> float | None:
    """1 - mean(res^2) / var(y), the standard held-out R2: a constant offset
    lowers it. PREVIOUSLY 1 - var(res) / var(y), which removes the residual's
    mean and so could not see an offset (review I2). None with fewer than
    `min_n` samples or no spread in y."""
    if len(y) < max(min_n, 1) or not np.var(y) > 0:
        return None
    return float(1 - np.mean((y - pred) ** 2) / np.var(y))


def _halves(states: list[State]) -> tuple[list[State], list[State]]:
    """(fit, score) laps of the held-out check: even-index laps fit, odd ones score."""
    return states[0::2], states[1::2]


def score_brake(bm: "BrakeMap", states: list[State], car, min_n: int = 1) -> tuple:
    """(r2, rms_pct) of `bm` on the braking samples (fit mask) of `states`, or
    (None, None) with fewer than `min_n` of them or no decel spread."""
    d = _brake_arrays(states, car)
    m = _brake_mask(d)
    y = d["ngxt"][m]
    pred = bm.decel(d["brk"][m], d["v"][m])
    r2 = _heldout_r2(y, pred, min_n)
    if r2 is None:
        return None, None
    return r2, float(100 * np.sqrt(np.mean((y - pred) ** 2)) / bm.a)


def fit_brake_map(states: list[State], car, scope: str = "file") -> BrakeMap | str:
    """The file's brake map (§2.1), or the refusal reason."""
    d = _brake_arrays(states, car)
    m = _brake_mask(d)
    if m.sum() < BRAKE_MIN_N:
        return f"fewer than {BRAKE_MIN_N} braking samples (brk > 3 %, throttle < 5 %, ABS off, |gy| < 0.4): {int(m.sum())}"
    co = _lstsq_brake(d, m)
    if co is None:
        return "brake map is degenerate: pedal and speed on the braking samples do not separate a, e1, e0"
    a, e1, e0 = co
    if not _usable(co):
        return f"brake map is degenerate: a {a:.4g}, e1 {e1:.4g}, e0 {e0:.4g} (needs finite values, a > 0)"
    r2 = rms = None
    if len(states) >= 2:
        # Held out only when each half has enough samples on its own: with a
        # handful, the half fit has as many parameters as data and scores nothing.
        ev, od = _halves(states)
        de = _brake_arrays(ev, car)
        me = _brake_mask(de)
        half = _lstsq_brake(de, me) if me.sum() >= BRAKE_MIN_N // 2 else None
        if half is not None and _usable(half):
            r2, rms = score_brake(BrakeMap(a=float(half[0]), e1=float(half[1]), e0=float(half[2]), r2=None,
                                           rms_pct=None, n=int(me.sum()), abs_share=[], cap=100.0, scope=scope),
                                  od, car, min_n=BRAKE_MIN_N // 2)
    on = (d["brk"] > BRK_ON) & (d["thr"] < THR_OFF)
    share = []
    for lo, hi in zip(ABS_BINS[:-1], ABS_BINS[1:]):
        mm = on & (d["brk"] >= lo) & ((d["brk"] < hi) if hi < 100 else (d["brk"] <= hi))
        share.append(float((d["abs"][mm] > ABS_OFF).mean()) if mm.any() else 0.0)    # empty bin: 0
    # cap on the RAW pedal (the driver's real travel; smoothing rounds the peak off)
    raw = np.concatenate([np.asarray(s.brk, float) for s in states])
    cap = float(np.percentile(raw[raw > BRK_ON], 99))
    return BrakeMap(a=float(a), e0=float(e0), e1=float(e1), r2=r2, rms_pct=rms, n=int(m.sum()),
                    abs_share=share, cap=cap, scope=scope)


# ---------------------------------------------------------------------------
# Throttle (§1.2 measured, §2.2 the app's map):
#     gxa = coast(v, gy) + F(thr) * (power(v, gy) - coast(v, gy))
# gxa = gx + grade (the engine curve's own quantity); coast over [1, v, v^2, gy^2]
# by least squares on throttle < 2 %; F = the median drive fraction per 10 %
# pedal bin. Samples: brake off (< 1 %), TC off, v > 8 m/s. The engine curve is
# car.power(v, gy) WITHOUT A1's p_off: the fit laps are not the ideal's line.

PEDAL_CENTRES = np.arange(5.0, 100.0, 10.0)   # bins 0-10, ..., 90-100 % (100 itself is the stop)
THR_COAST, THR_DRIVE = 2.0, 2.0     # % pedal: coast below, drive above
THR_BRK_OFF, THR_TC_OFF, THR_V_MIN = 1.0, 0.05, 8.0
THR_BIN_MIN, THR_MIN_BINS = 20, 5   # samples per populated bin; populated bins for a map
THR_LAG_MAX = 5                     # samples (0.10 s at 50 Hz) of pedal lead searched
SPAN_MIN = 0.05                     # g: floor on power - coast (no blow-up where they meet)
THR_COAST_MIN_N = 200               # coast samples (4 s): four coefficients from a spread, not a handful
THROTTLE_MIN_N = THR_MIN_BINS * THR_BIN_MIN   # drive samples a held-out half must have


@dataclass
class ThrottleMap:
    """One file's throttle map. table = F at PEDAL_CENTRES (strictly
    increasing), coast over [1, v, v^2, gy^2], both fitted on all laps at the
    lag found on the even laps. r2 (gxa, drive samples) and rms_pct_part
    (pedal from gxa through the inverse, 5-95 % pedal, % pts) are HELD OUT
    (fit even laps, score odd ones; None with one lap or a thin half)."""
    table: list
    coast: list
    lag_s: float
    r2: float | None
    rms_pct_part: float | None
    n_bins: int                 # populated bins (the rest interpolated)
    scope: str

    def coast_g(self, v, gy) -> np.ndarray:
        v, gy = np.asarray(v, float), np.asarray(gy, float)
        c = self.coast
        return c[0] + c[1] * v + c[2] * v * v + c[3] * gy * gy

    def fraction(self, gxa, v, gy, pw) -> np.ndarray:
        """Drive fraction of gxa between coast (0) and the engine curve pw (1)."""
        cg = self.coast_g(v, gy)
        return (np.asarray(gxa, float) - cg) / np.maximum(np.asarray(pw, float) - cg, SPAN_MIN)

    def _knots(self) -> tuple[np.ndarray, np.ndarray]:
        """(pedal %, F) with 0 % at F = 0 (coast is pedal 0 by construction), or
        just under table[0] when the table starts at or below 0 (kept increasing)."""
        t = np.asarray(self.table, float)
        return np.r_[0.0, PEDAL_CENTRES], np.r_[min(0.0, t[0] - 1e-4), t]

    def fraction_of(self, pedal) -> np.ndarray:
        p, f = self._knots()
        return np.interp(np.asarray(pedal, float), p, f)        # >= 95 %: table[-1]

    def pedal(self, frac) -> np.ndarray:
        """Pedal % for a drive fraction: the inverse of the table; 100 (flat) at
        or above table[-1], 0 below the 0 % knot."""
        p, f = self._knots()
        fr = np.asarray(frac, float)
        return np.where(fr >= f[-1], 100.0, np.interp(fr, f, p))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["table"] = [float(x) for x in self.table]
        d["coast"] = [float(x) for x in self.coast]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ThrottleMap":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


def _shift(a: np.ndarray, k: int) -> np.ndarray:
    """a delayed by k samples (edge-held): the pedal at t - k against the car at t.
    Same length as a; an empty a stays empty, k >= len(a) holds a[0] throughout."""
    k = min(k, len(a))
    return a if k == 0 else np.concatenate([np.full(k, a[0]), a[:len(a) - k]])


def _throttle_arrays(states: list[State], car, lag: int = 0) -> dict:
    """Concatenated per-sample arrays, pedals 0.2 s smoothed and delayed by `lag`
    samples per lap; base = the sample mask (brake off, TC off, v > 8)."""
    cat = lambda f: _cat(states, f)  # noqa: E731
    v, gy = cat(lambda s: s.v), cat(lambda s: s.gy)
    d = dict(v=v, gy=gy, gxa=cat(lambda s: s.gx + s.grade), pw=car.power(v, gy),
             thr=cat(lambda s: _shift(smooth(s.thr, SMOOTH_N), lag)),
             brk=cat(lambda s: _shift(smooth(s.brk, SMOOTH_N), lag)), tc=cat(lambda s: s.tc))
    d["base"] = (d["brk"] < THR_BRK_OFF) & (d["tc"] < THR_TC_OFF) & (v > THR_V_MIN)
    return d


def _coast_X(v, gy) -> np.ndarray:
    return np.c_[np.ones(len(v)), v, v * v, gy * gy]


def _fit_throttle_core(d: dict, lag: int, scope: str) -> ThrottleMap | str:
    """Coast + table on the arrays `d` (no held-out score), or the refusal."""
    cm = d["base"] & (d["thr"] < THR_COAST)
    if cm.sum() < THR_COAST_MIN_N:
        return f"throttle map: fewer than {THR_COAST_MIN_N} coast samples (throttle < 2 %): {int(cm.sum())}"
    co, _, rank, _ = np.linalg.lstsq(_coast_X(d["v"][cm], d["gy"][cm]), d["gxa"][cm], rcond=None)
    if rank != 4 or not np.all(np.isfinite(co)):
        return "throttle map is degenerate: speed and lateral g on the coast samples do not separate the coast law"
    tm = ThrottleMap(table=list(PEDAL_CENTRES / 100), coast=[float(x) for x in co], lag_s=lag / GRID_HZ,
                     r2=None, rms_pct_part=None, n_bins=0, scope=scope)
    f = tm.fraction(d["gxa"], d["v"], d["gy"], d["pw"])
    drive = d["base"] & (d["thr"] > THR_DRIVE)
    tab = np.full(len(PEDAL_CENTRES), np.nan)
    for i, lo in enumerate(PEDAL_CENTRES - 5):
        mm = drive & (d["thr"] >= lo) & (d["thr"] < lo + 10)
        if mm.sum() >= THR_BIN_MIN:
            tab[i] = np.median(f[mm])
    ok = np.isfinite(tab)
    if ok.sum() < THR_MIN_BINS:
        return (f"throttle table has fewer than {THR_MIN_BINS} populated bins "
                f"(>= {THR_BIN_MIN} drive samples per 10 % pedal bin): {int(ok.sum())}")
    tab = np.interp(PEDAL_CENTRES, PEDAL_CENTRES[ok], tab[ok])     # empty bins: interpolated
    # Monotone, then STRICTLY increasing: pedal() inverts it by interpolation.
    tab = np.maximum.accumulate(tab) + 1e-4 * np.arange(len(tab))
    tm.table, tm.n_bins = [float(x) for x in tab], int(ok.sum())
    return tm


def _predict_gxa(tm: ThrottleMap, d: dict) -> np.ndarray:
    cg = tm.coast_g(d["v"], d["gy"])
    return cg + tm.fraction_of(d["thr"]) * (d["pw"] - cg)


def score_throttle(tm: ThrottleMap, states: list[State], car, min_n: int = 1) -> tuple:
    """(r2, rms_pct_part) of `tm` on the drive samples of `states` at tm's lag:
    gxa R2, and the RMS (% pts) of the pedal the inverse reads from gxa against
    the driver's, on part throttle (5-95 %). (None, None) with fewer than min_n
    drive samples; rms None without min_n part-throttle samples."""
    d = _throttle_arrays(states, car, int(round(tm.lag_s * GRID_HZ)))
    drive = d["base"] & (d["thr"] > THR_DRIVE)
    r2 = _heldout_r2(d["gxa"][drive], _predict_gxa(tm, d)[drive], min_n)
    if r2 is None:
        return None, None
    part = drive & (d["thr"] > 5) & (d["thr"] < 95)
    if part.sum() < max(min_n, 1):
        return r2, None
    ped = tm.pedal(tm.fraction(d["gxa"], d["v"], d["gy"], d["pw"]))[part]
    return r2, float(np.sqrt(np.mean((ped - d["thr"][part]) ** 2)))


def fit_throttle_map(states: list[State], car, scope: str = "file") -> ThrottleMap | str:
    """The file's throttle map (§2.2), or the refusal reason. The lag (0-0.10 s)
    is the one with the best gxa R2 on the even laps (all laps with one)."""
    ev, od = _halves(states)
    best, first_refusal = None, None
    for k in range(THR_LAG_MAX + 1):
        de = _throttle_arrays(ev, car, k)
        tm = _fit_throttle_core(de, k, scope)
        if isinstance(tm, str):
            first_refusal = first_refusal or tm
            continue
        drive = de["base"] & (de["thr"] > THR_DRIVE)
        r2 = _heldout_r2(de["gxa"][drive], _predict_gxa(tm, de)[drive], 1)
        if r2 is not None and (best is None or r2 > best[0]):
            best = (r2, k)
    if best is None:
        return first_refusal or "throttle map: no drive samples with spread in gxa"
    lag = best[1]
    tm = _fit_throttle_core(_throttle_arrays(states, car, lag), lag, scope)
    if isinstance(tm, str):
        return tm
    if od:
        # Held out only when the even half fits on its own and the odd half has
        # enough drive samples (as the brake map's thin-half rule).
        half = _fit_throttle_core(_throttle_arrays(ev, car, lag), lag, scope)
        if not isinstance(half, str):
            tm.r2, tm.rms_pct_part = score_throttle(half, od, car, min_n=THROTTLE_MIN_N // 2)
    return tm
