"""Ideal driver inputs, phase 1-lite (design 2026-11-24-ideal-inputs-1lite-design.md):
inverse input maps fitted per recording, which turn the ideal lap's speed
profile into ideal pedals. Pure numpy, no FastAPI.

This module: the brake map, the throttle map (§1.2 / §2.2), the steering map
(§1.3 / §2.3), the inputs on the line, "reproduce your lap", the per-corner
rows and the /ideal-lap `inputs` block (§5, inputs_block), see their sections below. The brake map (§1.1 measured, §2.1 the app's map):
    -gxt = a * brk/100 + e1 * v + e0
gxt = gx + grade + drag(v), the tyre-side longitudinal g the solver uses.
Fitted by least squares on the 0.2 s smoothed pedal, on samples with
brk > 3 %, throttle < 5 %, ABS off and |gy| < 0.4, lag 0 (measured: none at
50 Hz with 0.2 s smoothing). "ABS off" = no ABS sample (any ABS > 0 of the
0.1 s smoothed flag, so short blips count) within +-ABS_MARGIN_N samples of
the same lap (task 9, ruling R29, see _abs_near).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

import numpy as np

from .ideal_state import GRID_HZ, LRU, SMOOTH_N, G, State, smooth

# 2 (task 9, 12/1/2026): the coast law is -drag(v) + c0, the brake mask has the
# ABS margin, the steering map has its own served lag. Cached maps change.
# 3 (task 11, 12/4/2026, user decision D1 = C5): the served steering adds the
# per-Lap-Dist residual r(LD) of the file's other laps.
# 4 (UI plan Task 1, 12/4/2026): empty ABS bins are None, corner rows are never
# dropped, steer_residual.applied_share, the trace's mode only for kept pedals,
# the throttle clause in metres when the seconds round to 0.0, "No braking
# needed here", no residual pooling between two files of unknown track.
INPUTS_VERSION = 4
BRAKE_MIN_N = 200            # braking samples (4 s at 50 Hz) for a brake map
BRK_ON, THR_OFF = 3.0, 5.0   # % pedal: braking, and not on the throttle (§2.1)
ABS_OFF = 0.5
ABS_MARGIN_N = SMOOTH_N // 2   # samples each side of an ABS sample that count as ABS (the smoothing window)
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
    abs_share: list          # share of ABS active per 20 % pedal bin, 0-20 ... 80-100 %; None: no samples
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
        d["abs_share"] = [None if x is None else float(x) for x in self.abs_share]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "BrakeMap":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


def _cat(states: list[State], f) -> np.ndarray:
    """f(state) of every lap, concatenated (per lap first: no smoothing or shift
    runs across a lap boundary)."""
    return np.concatenate([np.asarray(f(s), float) for s in states]) if states else np.zeros(0)


def _abs_near(a, w: int) -> np.ndarray:
    """True where an ABS sample (any ABS: > 0) of THIS array lies within +-w samples.
    Called per lap, so a window never reaches across a lap boundary.

    PREVIOUSLY an ABS sample was >= ABS_OFF. State.abs is the recorded flag
    smoothed over 0.1 s (lap_state), so a short ABS blip (one 50 Hz sample reads
    0.2) stayed under 0.5 and was neither flagged nor margined; the owner
    measured such blips on Barcelona 10-26 b (ruling R29). Fix: any ABS > 0
    counts here. abs_share keeps the plain >= ABS_OFF flag.
    PREVIOUSLY np.convolve(mode="same") returned max(len(a), 2w+1) samples, so a
    lap shorter than 2w+1 came back too long. Fix: the "full" convolution sliced
    to exactly len(a), centred."""
    on = np.asarray(a, float) > 0
    if w <= 0 or not on.any():
        return on
    return np.convolve(on.astype(float), np.ones(2 * w + 1), mode="full")[w:w + len(on)] > 0.5


def _brake_arrays(states: list[State], car) -> dict:
    """Concatenated per-sample arrays of `states` (the pedals 0.2 s smoothed, as
    the other signals in a State are). abs = the plain flag (abs_share);
    abs_near = ABS within +-ABS_MARGIN_N samples of the same lap (the fit mask)."""
    cat = lambda f: _cat(states, f)  # noqa: E731
    v = cat(lambda s: s.v)
    return dict(v=v, ngxt=-(cat(lambda s: s.gx + s.grade) + car.drag(v)),
                brk=cat(lambda s: smooth(s.brk, SMOOTH_N)), thr=cat(lambda s: smooth(s.thr, SMOOTH_N)),
                abs=cat(lambda s: s.abs), abs_near=cat(lambda s: _abs_near(s.abs, ABS_MARGIN_N)).astype(bool),
                gy=cat(lambda s: s.gy))


def _brake_mask(d: dict) -> np.ndarray:
    # PREVIOUSLY "ABS off" was the sample's own flag. The pedal is 0.2 s smoothed,
    # so the unflagged samples next to an ABS event still carry ABS-time pedal
    # against a decel the tyre limits; they flattened a by 5-13 % on GT3 files
    # (gate investigation finding 3, as ruling R17 for TC). Fix: no ABS sample
    # within +-ABS_MARGIN_N samples (the smoothing window) of the same lap, where
    # any ABS > 0 counts: the 0.1 s smoothed flag hides short blips under 0.5 (R29).
    return (d["brk"] > BRK_ON) & (d["thr"] < THR_OFF) & ~d["abs_near"] & (np.abs(d["gy"]) < GY_STRAIGHT)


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
        # PREVIOUSLY an empty bin read 0.0, which says "no ABS" where nothing
        # was measured (the UI would show it as a share). Fix: None (JSON null).
        share.append(float((d["abs"][mm] > ABS_OFF).mean()) if mm.any() else None)
    # cap on the RAW pedal (the driver's real travel; smoothing rounds the peak off)
    raw = np.concatenate([np.asarray(s.brk, float) for s in states])
    cap = float(np.percentile(raw[raw > BRK_ON], 99))
    return BrakeMap(a=float(a), e0=float(e0), e1=float(e1), r2=r2, rms_pct=rms, n=int(m.sum()),
                    abs_share=share, cap=cap, scope=scope)


# ---------------------------------------------------------------------------
# Throttle (§1.2 measured, §2.2 the app's map):
#     gxa = coast(v, gy) + F(thr) * (power(v, gy) - coast(v, gy))
# gxa = gx + grade (the engine curve's own quantity); coast(v) = -drag(v) + c0,
# c0 = min(0, median(gxa + drag(v))) over throttle < 2 %; F = the median drive
# fraction per 10 % pedal bin. Samples: brake off (< 1 %), TC off, v > 8 m/s.
# The engine curve is car.power(v, gy) WITHOUT A1's p_off: the fit laps are not
# the ideal's line.
# PREVIOUSLY coast was a least-squares law over [1, v, v^2, gy^2] with a 200
# sample floor. Drivers lift in corners, not on straights (almost every coast
# sample is at |gy| > 0.5 g), so the law was fitted on corner speeds and
# extrapolated: its v^2 term came out POSITIVE on every Fuji file, coast rose
# above the engine curve on the straight, flat-out points went to coast mode and
# read 0-37 % pedal (the spec's "BMW 49 %" misread was the same symptom); with
# few samples it blew up (I2 R2 down to -7.7e6). Fix (gate investigation
# findings 1-2): the car's own drag plus ONE offset (engine braking, rolling and
# cornering drag together), clipped to <= 0 (coasting cannot add drive), stored
# in the same four slots [c0 - d0, 0, -d2, 0] so coast_g and _modes are
# unchanged; a median of one offset needs no spread, so the floor is 5.

PEDAL_CENTRES = np.arange(5.0, 100.0, 10.0)   # bins 0-10, ..., 90-100 % (100 itself is the stop)
THR_COAST, THR_DRIVE = 2.0, 2.0     # % pedal: coast below, drive above
THR_BRK_OFF, THR_TC_OFF, THR_V_MIN = 1.0, 0.05, 8.0
THR_BIN_MIN, THR_MIN_BINS = 20, 5   # samples per populated bin; populated bins for a map
THR_LAG_MAX = 5                     # samples (0.10 s at 50 Hz) of pedal lead searched
SPAN_MIN = 0.05                     # g: floor on power - coast (no blow-up where they meet)
THR_COAST_MIN_N = 5                 # coast samples for c0 (one median offset; PREVIOUSLY 200, see above)
THROTTLE_MIN_N = THR_MIN_BINS * THR_BIN_MIN   # drive samples a held-out half must have


@dataclass
class ThrottleMap:
    """One file's throttle map. table = F at PEDAL_CENTRES (strictly
    increasing), coast = -drag(v) + c0 stored over [1, v, v^2, gy^2] as
    [c0 - d0, 0, -d2, 0], both fitted on all laps at the lag found on the even
    laps (on all laps when the even half cannot fit). r2 (gxa, drive samples) and rms_pct_part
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


def _fit_throttle_core(d: dict, lag: int, scope: str, car) -> ThrottleMap | str:
    """Coast + table on the arrays `d` (no held-out score), or the refusal.
    Coast: -car.drag(v) + c0 (car.drag = d0 + d2 v^2), see the section header."""
    cm = d["base"] & (d["thr"] < THR_COAST)
    if cm.sum() < THR_COAST_MIN_N:
        return (f"throttle map: fewer than {THR_COAST_MIN_N} coast samples "
                f"(throttle < 2 %, brake < 1 %, TC off, v > 8 m/s): {int(cm.sum())}")
    med = float(np.median(d["gxa"][cm] + car.drag(d["v"][cm])))
    coast = [min(0.0, med) - float(car.d0), 0.0, -float(car.d2), 0.0]    # min() would hide a NaN: check med too
    if not (np.isfinite(med) and np.all(np.isfinite(coast))):
        return "throttle map is degenerate: the coast offset is not finite"
    tm = ThrottleMap(table=list(PEDAL_CENTRES / 100), coast=coast, lag_s=lag / GRID_HZ,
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
    is the one with the best gxa R2 (in-sample) on the even laps; when the even
    half refuses at every lag, on all laps. The held-out score stays even ->
    odd, and is None when the even half cannot fit."""
    ev, od = _halves(states)
    # PREVIOUSLY the lag was searched on the even laps only, so a file whose even
    # half refused at every lag (BMW Fuji 10/15: 410 coast samples, 160 in the
    # even half under the old floor) refused the whole map. The lag only picks
    # the alignment. Fix: fall back to all laps (task 9 item 2).
    best = None
    for src in ((ev, states) if od else (ev,)):
        first_refusal = None              # the reason given is the last search's (all laps)
        for k in range(THR_LAG_MAX + 1):
            de = _throttle_arrays(src, car, k)
            tm = _fit_throttle_core(de, k, scope, car)
            if isinstance(tm, str):
                first_refusal = first_refusal or tm
                continue
            drive = de["base"] & (de["thr"] > THR_DRIVE)
            r2 = _heldout_r2(de["gxa"][drive], _predict_gxa(tm, de)[drive], 1)
            if r2 is not None and (best is None or r2 > best[0]):
                best = (r2, k)
        if best is not None:
            break
    if best is None:
        return first_refusal or "throttle map: no drive samples with spread in gxa"
    lag = best[1]
    tm = _fit_throttle_core(_throttle_arrays(states, car, lag), lag, scope, car)
    if isinstance(tm, str):
        return tm
    if od:
        # Held out only when the even half fits on its own and the odd half has
        # enough drive samples (as the brake map's thin-half rule).
        half = _fit_throttle_core(_throttle_arrays(ev, car, lag), lag, scope, car)
        if not isinstance(half, str):
            tm.r2, tm.rms_pct_part = score_throttle(half, od, car, min_n=THROTTLE_MIN_N // 2)
    return tm

# ---------------------------------------------------------------------------
# Steering (§1.3 measured, §2.3 the app's map; a REFERENCE trace, no advice):
#     steer = a k + b US(gy) + c0,   US(gy) = u1 gy + u2 gy|gy|  (~ alpha_f - alpha_r)
# k = yaw / max(v, 5) (path curvature). The ideal lap has no slip angles, so the
# served a, b, c0 are refitted with the understeer map in place of the measured
# slip difference (inp_p2 line 109). Gate: held-out R2 of the measured-slip
# form >= STEER_R2_MIN. Samples: v > 12 m/s, |gy| > 0.05 g (no curvature on a
# straight: steer there is only c0 plus noise). Unit-free: the recorded unit
# (-1..1 or %) scales a, b, c0 and lock alike, so steer / lock is the same.

STEER_R2_MIN = 0.95
STEER_V_MIN, STEER_GY_MIN = 12.0, 0.05
STEER_LAG_MAX = 15                  # samples (0.30 s at 50 Hz) of steering lead searched
STEER_MIN_N = 200                   # steering samples (4 s); a held-out half needs half of it

# C5 (user decision D1, 12/3/2026; gate investigation "D1: steering computation
# under the strict limits"): the served steering is
#     steer = a k + b US(gy) + c0 + r(LD),  all at the lagged point s + lag_s v,
# r = the per-place residual of that base map on the file's OTHER qualifying laps
# (never the lap being reproduced or analysed): per lap the mean of (steering
# delayed by the served lag - base map at the lap's own state) in RESID_BIN_M
# bins of unwrapped Lap Dist (samples v > STEER_V_MIN); per bin the median over
# laps, 0 where fewer than RESID_MIN_LAPS laps have the bin; then a circular
# moving average over RESID_SMOOTH_BINS bins (10 m). It carries what repeats at
# the same place lap after lap (camber, banking, kerbs, the usual line) and is
# not a function of gy. Rows come only from laps of the same track and layout.
RESID_BIN_M = 2.0
RESID_MIN_LAPS = 2
RESID_SMOOTH_BINS = 5
RESID_FIELDS = ("resid_rows", "resid_keys", "resid_len", "resid_ds", "resid_note")
RESID_NO_LD = "no Lap Dist on the laps: steering reference without the per-place residual (r = 0)"
RESID_NO_LD_LINE = "no Lap Dist on this lap: steering reference without the per-place residual (r = 0)"


@dataclass
class SteerMap:
    """One file's steering map. Two lags (task 9): gate_lag_s, the best fit of
    the measured-slip form on the even laps, where r2_measured (a k + b
    (alpha_f - alpha_r) + c0, the I3 gate) is scored; lag_s, the best fit of the
    SERVED form (US map in place of the slips) on the even laps, where a, b, c0,
    us are fitted on all laps and r2_us is scored. Both R2 are HELD OUT: fit even
    laps, score odd ones. No held-out r2_measured is a refusal (the gate cannot
    pass), so it is always a number here; r2_us is None only if its refit fails.
    lock_p995 = p99.5 of |steer| (raw, all samples): "full lock" for % of lock.
    C5 residual (RESID_FIELDS): resid_rows[i] = lap resid_keys[i]'s mean
    residual per bin (float32, NaN = no sample), bins of resid_ds over the lap
    length resid_len (circular); keys: the lap number for the file's own laps,
    "<file>#<lap>" for a group file's (never the analysed lap). They stay in
    the in-memory map cache: to_dict carries only the summary, and they are not
    part of ==."""
    a: float
    b: float
    c0: float
    us: list
    lock_p995: float
    lag_s: float
    r2_measured: float
    r2_us: float | None
    n: int
    scope: str
    gate_lag_s: float = 0.0
    resid_rows: np.ndarray | None = field(default=None, repr=False, compare=False)
    resid_keys: tuple = field(default=(), repr=False, compare=False)
    resid_len: float = field(default=0.0, repr=False, compare=False)
    resid_ds: float = field(default=RESID_BIN_M, repr=False, compare=False)
    resid_note: str | None = field(default=None, repr=False, compare=False)

    def us_rad(self, gy) -> np.ndarray:
        """alpha_f - alpha_r (rad) the understeer map gives at lateral g gy."""
        gy = np.asarray(gy, float)
        return self.us[0] * gy + self.us[1] * gy * np.abs(gy)

    def steer(self, k, gy) -> np.ndarray:
        """Base steering (recorded unit) at curvature k (1/m) and lateral g gy;
        the served reference adds resid() at the same point."""
        return self.a * np.asarray(k, float) + self.b * self.us_rad(gy) + self.c0

    def _resid_rows_for(self, exclude_lap=None) -> np.ndarray:
        """The rows the residual of lap `exclude_lap` may use: every row but that
        lap's own (an int key; a group file's "<file>#<lap>" key never matches)."""
        if self.resid_rows is None or not len(self.resid_keys):
            return np.zeros((0, 0), np.float32)
        keep = [i for i, k in enumerate(self.resid_keys)
                if exclude_lap is None or not (isinstance(k, (int, np.integer)) and int(k) == int(exclude_lap))]
        return np.asarray(self.resid_rows)[keep]

    @staticmethod
    def _resid_ok(P: np.ndarray) -> np.ndarray | None:
        """Bins of rows P with >= RESID_MIN_LAPS finite laps, or None when there
        are too few rows or no such bin (no residual at all)."""
        if P.shape[0] < RESID_MIN_LAPS or P.shape[1] == 0:
            return None
        ok = np.sum(np.isfinite(P), axis=0) >= RESID_MIN_LAPS
        return ok if ok.any() else None

    def resid_applied(self, ld, exclude_lap=None) -> np.ndarray:
        """True where resid(ld, exclude_lap) comes from a bin of its own with
        >= RESID_MIN_LAPS laps (finite ld in a covered bin); False elsewhere,
        where r is 0 or only the smoothing's spill from a neighbour."""
        ld = np.asarray(ld, float)
        out = np.zeros(ld.shape, bool)
        ok = self._resid_ok(self._resid_rows_for(exclude_lap).astype(float))
        if ok is None or not self.resid_len > 0:
            return out
        fin = np.isfinite(ld)
        b = np.clip((np.mod(ld[fin], self.resid_len) / self.resid_ds).astype(int), 0, len(ok) - 1)
        out[fin] = ok[b]
        return out

    def resid_bins(self, exclude_lap=None) -> np.ndarray | None:
        """r per bin (median over the other laps, RESID_MIN_LAPS per bin else 0,
        circular moving average over RESID_SMOOTH_BINS), or None without rows."""
        P = self._resid_rows_for(exclude_lap).astype(float)
        ok = self._resid_ok(P)
        if ok is None:
            return None
        med = np.zeros(P.shape[1])
        med[ok] = np.nanmedian(P[:, ok], axis=0)
        w = RESID_SMOOTH_BINS
        h = w // 2
        # circular: the bins either side of the line are neighbours
        return np.convolve(np.pad(med, (h, w - 1 - h), mode="wrap"), np.ones(w) / w, mode="valid")

    def resid(self, ld, exclude_lap=None) -> np.ndarray:
        """r at unwrapped Lap Dist `ld` (any lap: taken modulo resid_len), for lap
        `exclude_lap` (its own row left out; None = all rows). 0 where there is
        no residual or ld is not finite: never NaN."""
        ld = np.asarray(ld, float)
        r = self.resid_bins(exclude_lap)
        if r is None or not self.resid_len > 0:
            return np.zeros(ld.shape)
        fin = np.isfinite(ld)
        out = np.zeros(ld.shape)
        c = (np.arange(len(r)) + 0.5) * self.resid_ds
        out[fin] = np.interp(np.mod(ld[fin], self.resid_len), c, r, period=self.resid_len)
        return out

    def resid_reason(self, exclude_lap=None) -> str | None:
        """Why lap `exclude_lap` gets no residual (r = 0), or None when it has one."""
        if self.resid_bins(exclude_lap) is not None:
            return None
        return self.resid_note or (f"fewer than {RESID_MIN_LAPS} other laps of this layout per place: "
                                   "steering reference without the per-place residual (r = 0)")

    def residual_summary(self) -> dict:
        """The compact /ideal-lap summary: bins, laps (rows), rms and the note
        when there is none. rms: % of lock of r over the bins, over all laps of
        the file (map-level), not the residual served to the analysed lap (that
        one leaves the lap's own row out; see steer_residual in reproduce)."""
        r = self.resid_bins(None)
        rows = 0 if self.resid_rows is None else int(len(self.resid_keys))
        rms = (float(100.0 * np.sqrt(np.mean(r * r)) / self.lock_p995)
               if r is not None and self.lock_p995 > 0 else None)
        note = self.resid_reason(None)
        return {"bins": 0 if self.resid_rows is None else int(np.asarray(self.resid_rows).shape[1]),
                "laps": rows, "rms": rms if rms is None or np.isfinite(rms) else None, "note": note}

    def to_dict(self) -> dict:
        # PREVIOUSLY asdict(self): every field went out. The C5 rows (COTA: 20
        # laps x ~2750 bins) must not grow the /ideal-lap response. Fix: the
        # rows stay in the map cache, the API gets residual_summary().
        d = {f.name: getattr(self, f.name) for f in fields(self) if f.name not in RESID_FIELDS}
        d["us"] = [float(x) for x in self.us]
        d["residual"] = self.residual_summary()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "SteerMap":
        # INPUTS_VERSION 1 dicts have one lag for both jobs: it was the gate's.
        # The residual rows are not in a dict (to_dict leaves them out): none.
        kw = dict(d)
        kw.setdefault("gate_lag_s", kw["lag_s"])
        return cls(**{k: kw[k] for k in cls.__dataclass_fields__ if k not in RESID_FIELDS})


def _steer_arrays(states: list[State], lag: int = 0) -> dict:
    """Concatenated arrays; steer 0.2 s smoothed and delayed by `lag` samples per
    lap (the wheel at t - lag against the car at t). m = the sample mask, with
    non-finite samples dropped (a NaN in lstsq is not a map)."""
    cat = lambda f: _cat(states, f)  # noqa: E731
    v, gy = cat(lambda s: s.v), cat(lambda s: s.gy)
    d = dict(v=v, gy=gy, k=cat(lambda s: s.yaw / np.maximum(s.v, 5.0)), da=cat(lambda s: s.alpha[0] - s.alpha[1]),
             s=cat(lambda s: _shift(smooth(s.steer, SMOOTH_N), lag)))
    fin = np.isfinite(d["k"]) & np.isfinite(d["da"]) & np.isfinite(d["s"]) & np.isfinite(gy)
    d["m"] = fin & (v > STEER_V_MIN) & (np.abs(gy) > STEER_GY_MIN)
    return d


def _lstsq(X: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    """Least squares, or None when rank deficient or not finite."""
    if len(y) < X.shape[1]:
        return None
    co, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    return co if rank == X.shape[1] and np.all(np.isfinite(co)) else None


def _X_meas(d: dict) -> np.ndarray:
    return np.c_[d["k"], d["da"], np.ones(len(d["k"]))]


def _X_us(d: dict, uco) -> np.ndarray:
    U = np.c_[d["gy"], d["gy"] * np.abs(d["gy"])]
    return np.c_[d["k"], U @ uco, np.ones(len(d["k"]))]


def _fit_steer_core(d: dict, min_n: int):
    """(measured-form coefs, US coefs, served coefs) on the masked samples of d,
    or the refusal reason."""
    m = d["m"]
    if m.sum() < min_n:
        return f"fewer than {min_n} steering samples (v > 12 m/s, |gy| > 0.05): {int(m.sum())}"
    co = _lstsq(_X_meas(d)[m], d["s"][m])
    if co is None:
        return "steering map is degenerate: curvature and slip difference do not separate a, b, c0"
    gy = d["gy"][m]
    uco = _lstsq(np.c_[gy, gy * np.abs(gy)], d["da"][m])
    if uco is None:
        return "understeer map is degenerate: lateral g has no spread to separate u1, u2"
    cob = _lstsq(_X_us(d, uco)[m], d["s"][m])
    if cob is None:
        return "steering map is degenerate: curvature and the understeer map do not separate a, b, c0"
    return co, uco, cob


def steer_lag_search(states: list[State], form: str):
    """(in-sample R2, lag in samples, core) of the best lag 0..STEER_LAG_MAX for
    `form` on `states`: "measured" (a k + b (alpha_f - alpha_r) + c0, the gate's)
    or "us" (a k + b US(gy) + c0, the served map's). None and the first refusal
    when no lag fits: (None, reason)."""
    best, first_refusal = None, None
    for k in range(STEER_LAG_MAX + 1):
        d = _steer_arrays(states, k)
        core = _fit_steer_core(d, STEER_MIN_N // 2)
        if isinstance(core, str):
            first_refusal = first_refusal or core
            continue
        m = d["m"]
        pred = (_X_meas(d) @ core[0]) if form == "measured" else (_X_us(d, core[1]) @ core[2])
        r2 = _heldout_r2(d["s"][m], pred[m], 1)
        if r2 is not None and (best is None or r2 > best[0]):
            best = (r2, k, core)
    return (best, None) if best is not None else (None, first_refusal)


def _lap_ld(s: State) -> np.ndarray | None:
    """The lap's unwrapped Lap Dist on its own samples (NaN past a short ld), or
    None when it has none or no finite value."""
    if getattr(s, "ld", None) is None:
        return None
    n = len(s.v)
    ld = np.asarray(s.ld, float)[:n]
    if len(ld) < n:
        ld = np.r_[ld, np.full(n - len(ld), np.nan)]
    return ld if np.isfinite(ld).any() else None


def layout_len(states: list[State]) -> float | None:
    """The layout length the laps' Lap Dist spans: the median over laps of their
    largest unwrapped Lap Dist (unwrap_lap_dist's own default L), or None."""
    tops = [float(np.nanmax(ld)) for ld in (_lap_ld(s) for s in states) if ld is not None]
    tops = [t for t in tops if np.isfinite(t) and t > 0]
    return float(np.median(tops)) if tops else None


def _steer_resid_rows(states: list[State], keys: list, sm: SteerMap, lag: int) -> tuple:
    """C5 rows (see RESID_BIN_M): (rows float32 [laps, bins], keys, L, ds, note).
    Only the laps whose key is not None and that carry Lap Dist; L from them,
    bins = round(L / RESID_BIN_M) of ds = L / bins (whole bins round the lap)."""
    use = [(s, k, _lap_ld(s)) for s, k in zip(states, keys) if k is not None]
    use = [(s, k, ld) for s, k, ld in use if ld is not None]
    if not use:
        return None, (), 0.0, RESID_BIN_M, RESID_NO_LD
    L = layout_len([s for s, _, _ in use])
    if L is None:
        return None, (), 0.0, RESID_BIN_M, RESID_NO_LD
    nb = max(1, int(round(L / RESID_BIN_M)))
    ds = L / nb
    rows, out_keys = [], []
    for s, k, ld in use:
        d = _steer_arrays([s], lag)
        r = d["s"] - sm.steer(d["k"], d["gy"])          # the base map at the lap's own state
        m = np.isfinite(r) & np.isfinite(ld) & (d["v"] > STEER_V_MIN)
        b = np.minimum((np.mod(ld[m], L) / ds).astype(int), nb - 1)
        acc, cnt = np.zeros(nb), np.zeros(nb)
        np.add.at(acc, b, r[m])
        np.add.at(cnt, b, 1)
        rows.append(np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan))
        out_keys.append(k)
    return np.asarray(rows, np.float32), tuple(out_keys), float(L), float(ds), None


def fit_steer_map(states: list[State], scope: str = "file", resid_keys: list | None = None) -> SteerMap | str:
    """The file's steering map (§2.3), or the refusal reason. Two lags
    (0-0.30 s), each the best R2 of its own form on the even laps: the gate lag
    (measured-slip form; I3 = r2_measured is scored there) and the served lag
    (US-map form; a, b, c0, us, r2_us at it). The gate does not re-check R2 at
    the served lag. resid_keys (one per state; None = not used for C5, e.g. a
    group file of another layout): the C5 residual rows' keys, default each
    lap's number (all laps of one file)."""
    # PREVIOUSLY an empty list fell into the loop below and read "no Yaw Rate in
    # the recording" (final review minor). Fix: its own reason.
    if not states:
        return "no laps to fit the steering map on"
    for f, name in (("yaw", "Yaw Rate"), ("alpha", "Slip Angle"), ("steer", "Steering Pos")):
        if any(getattr(s, f) is None for s in states):
            return f"no {name} in the recording (the steering map needs Steering Pos, Yaw Rate and Slip Angle)"
    if len(states) < 2:
        return "no held-out steering R2 with one lap (the R2 >= 0.95 gate needs two)"
    ev, od = _halves(states)
    # PREVIOUSLY one lag, searched on the measured-slip form, served both jobs.
    # The slips respond together with the wheel, so that form picks lag 0 on
    # every real file; the served form replaces the slips with gy, which lags
    # the wheel like k does (0.08-0.20 s by its own fit). Fix (gate
    # investigation finding 4): each form at its own lag.
    gate, why = steer_lag_search(ev, "measured")
    if gate is None:
        return why or "steering map: no steering samples with spread"
    served, why = steer_lag_search(ev, "us")
    if served is None:
        return why or "steering map: no steering samples with spread"
    lg, ls = gate[1], served[1]
    # Gate, held out (as the brake map's thin-half rule): the even half fits on
    # its own, the odd half has enough samples; else no score, and so no map.
    r2m = None
    half = _fit_steer_core(_steer_arrays(ev, lg), STEER_MIN_N // 2)
    do = _steer_arrays(od, lg)
    if not isinstance(half, str):
        r2m = _heldout_r2(do["s"][do["m"]], (_X_meas(do) @ half[0])[do["m"]], STEER_MIN_N // 2)
    if r2m is None:
        return (f"no held-out steering R2: the odd laps have fewer than {STEER_MIN_N // 2} steering "
                f"samples or the even laps do not fit ({int(do['m'].sum())} odd samples)")
    if r2m < STEER_R2_MIN:
        return "steering map R2 %.3f < 0.95" % r2m
    # Served map at its own lag: fitted on all laps, r2_us held out
    d = _steer_arrays(states, ls)
    core = _fit_steer_core(d, STEER_MIN_N)
    if isinstance(core, str):
        return core
    _, uco, cob = core
    r2u = None
    half_s = _fit_steer_core(_steer_arrays(ev, ls), STEER_MIN_N // 2)
    if not isinstance(half_s, str):
        dos = _steer_arrays(od, ls)
        r2u = _heldout_r2(dos["s"][dos["m"]], (_X_us(dos, half_s[1]) @ half_s[2])[dos["m"]], STEER_MIN_N // 2)
    raw = np.abs(_cat(states, lambda s: s.steer))
    lock = float(np.percentile(raw[np.isfinite(raw)], 99.5))
    sm = SteerMap(a=float(cob[0]), b=float(cob[1]), c0=float(cob[2]), us=[float(x) for x in uco],
                  lock_p995=lock, lag_s=ls / GRID_HZ, r2_measured=r2m, r2_us=r2u, n=int(d["m"].sum()),
                  scope=scope, gate_lag_s=lg / GRID_HZ)
    # C5 (D1): the per-lap residual rows of the served map at the served lag
    keys = [s.lap_number for s in states] if resid_keys is None else list(resid_keys)
    rows, rk, rl, rds, note = _steer_resid_rows(states, keys, sm, ls)
    sm.resid_rows, sm.resid_keys, sm.resid_len, sm.resid_ds, sm.resid_note = rows, rk, rl, rds, note
    return sm


# ---------------------------------------------------------------------------
# Inputs on the line (§2.1-§2.4) and "reproduce your lap" (§3.1).
# A profile v on the 2 m line (the ideal's, or the driven ln["v"]) with its
# tyre-side demand gxt (callers pass it in: ideal_lap._kinematic_gxt) becomes
# pedals and a steering reference per grid point. State per point:
# gy = ks v^2 / G, gxa = gxt - drag(v), engine curve power(v, gy) + p_off (A1).

LIMITS = {"brake": 3.5, "throttle": 15.0, "steer_hypercar": 10.0, "steer_other": 13.0}   # §3.1
MODE_BRAKE_G, MODE_DRIVE_G = 0.05, 0.03       # §2.4 mode margins (g)
FLAT_CODES = ("power", "traction")            # §2.2: 100 % (traction: with TC)
REPRO_THR_ON, REPRO_BRK_OFF, REPRO_V_MIN = 2.0, 1.0, 12.0   # §3.1 score masks


@dataclass
class InputMaps:
    """A file's three maps; a None map has its reason in `refused` (key brake /
    throttle / steer)."""
    brake: BrakeMap | None
    throttle: ThrottleMap | None
    steer: SteerMap | None
    refused: dict


def driven_on_line(ln: dict, raw: dict) -> dict:
    """Your inputs on the line grid: brake, throttle and steering smoothed 0.2 s
    at 50 Hz on the raw samples, then put on ln["s"] by raw["s"] (the line's
    own coordinate); k_line = smoothed yaw / max(smoothed v, 5) (the steering
    map's k). steer_ref / k_line are None without Steering Pos / Yaw Rate."""
    put = lambda a: np.interp(ln["s"], raw["s"], smooth(a, SMOOTH_N))  # noqa: E731
    steer, yaw = raw.get("steer"), raw.get("yaw")
    k = None
    if yaw is not None:
        k = np.interp(ln["s"], raw["s"], smooth(yaw, SMOOTH_N) / np.maximum(smooth(raw["v"], SMOOTH_N), 5.0))
    return dict(brk_ref=put(raw["brk"]), thr_ref=put(raw["thr"]),
                steer_ref=None if steer is None else put(steer), k_line=k)


def _smooth_time(a: np.ndarray, v: np.ndarray, ds: float) -> np.ndarray:
    """0.2 s moving average IN TIME at the profile's speed (§2.4: like with like
    against your 0.2 s smoothed pedal): resample along t = cumsum(ds / v) to
    50 Hz (closed lap: periodic), smooth SMOOTH_N, back to the grid."""
    dt = ds / np.maximum(v, 1.0)
    tg = np.concatenate([[0.0], np.cumsum(dt)[:-1]])
    T = float(np.sum(dt))
    pad = SMOOTH_N / GRID_HZ
    t50 = np.arange(-pad, T + pad, 1.0 / GRID_HZ)
    return np.interp(tg, t50, smooth(np.interp(t50, tg, a, period=T), SMOOTH_N))


def _ahead(a: np.ndarray, s: np.ndarray, v: np.ndarray, lag_s: float, L: float) -> np.ndarray:
    """a at s + lag v(s) (closed lap): the input LEADS the state it makes (§2.2,
    §2.3), so the input at s is the map at the state lag seconds later."""
    if lag_s == 0:
        return np.asarray(a, float)
    return np.interp(s + lag_s * v, s, np.asarray(a, float), period=L)


def _ahead_idx(s: np.ndarray, v: np.ndarray, lag_s: float, ds: float) -> np.ndarray:
    """Grid index of s + lag v(s) (nearest; closed lap), for codes and masks."""
    return np.rint((s + lag_s * v) / ds).astype(int) % len(s)


def _modes(maps: InputMaps, car, v, gxt, gy):
    """(brake, drive) masks of a state per §2.4; a missing map has no mode."""
    brake = np.zeros(len(v), bool)
    if maps.brake is not None:
        bm = maps.brake
        brake = -gxt > bm.e1 * v + bm.e0 + MODE_BRAKE_G
    drive = np.zeros(len(v), bool)
    if maps.throttle is not None:
        drive = ~brake & (gxt - car.drag(v) > maps.throttle.coast_g(v, gy) + MODE_DRIVE_G)
    return brake, drive


def _thr_abs(tm: ThrottleMap, car, v, gxt, gy, poff) -> np.ndarray:
    """F^-1(state) in % pedal (absolute map, §2.2): a flat-out point (the engine
    curve with A1's p_off) reads 100 by itself."""
    return tm.pedal(tm.fraction(gxt - car.drag(v), v, gy, car.power(v, gy) + poff))


def inputs_on_line(car, ln: dict, v, gxt, code, maps: InputMaps, ref: dict | None,
                   absolute: bool = False, smooth_pedals: bool = True, lap_number=None) -> dict:
    """Ideal inputs of profile (v, gxt) on the line (§2.1-§2.4). `code`: binding
    code per point (object array; None = no code rules). `ref`: driven_on_line
    of your lap on this line (thr_ref for the delta form, k_line for steering).
    absolute=True: the absolute maps only, no delta, no code rules (reproduce).
    smooth_pedals=False: no 0.2 s pedal smoothing, for a profile that is
    ALREADY 0.2 s smoothed (the driven ln["v"] of line_of): the maps were fitted
    on smoothed pedals against smoothed states, so the map at that state is
    already the smoothed pedal, and smoothing again would blur it twice.
    lap_number: the analysed / reproduced lap; its own row is left out of the
    steering residual (C5; None = every row, for a lap not among the map's).
    Returns brk, thr, steer (None where the map is missing), mode (-1 brake,
    0 coast, 1 drive: the ideal state's, §2.4), abs and tc (bool), and
    steer_residual {applied, applied_share, note} (None without a steering map)."""
    s, ds = np.asarray(ln["s"], float), float(ln["ds"])
    n, L = len(s), len(s) * float(ln["ds"])
    v, gxt = np.asarray(v, float), np.asarray(gxt, float)
    gy = np.asarray(ln["ks"], float) * v * v / G
    poff = np.broadcast_to(np.asarray(ln.get("p_off", 0.0), float), (n,))
    code = np.full(n, "", dtype=object) if (code is None or absolute) else np.asarray(code, dtype=object)
    sm_t = (lambda a, vv: _smooth_time(a, vv, ds)) if smooth_pedals else (lambda a, vv: np.asarray(a, float))  # noqa: E731
    brake, drive = _modes(maps, car, v, gxt, gy)
    mode = np.where(brake, -1, np.where(drive, 1, 0)).astype(int)
    out = dict(brk=None, thr=None, steer=None, mode=mode, abs=np.zeros(n, bool), tc=np.zeros(n, bool),
               steer_residual=None)
    brk_raw = thr_raw = None
    if maps.brake is not None:
        # §2.1: absolute, clipped to the cap; abs where the map needs more than the cap. Lag 0.
        bm = maps.brake
        need = bm.pedal(-gxt, v)
        brk_raw = np.where(brake, np.clip(need, 0.0, bm.cap), 0.0)
        out["abs"] = brake & (need > bm.cap)
        out["brk"] = np.clip(sm_t(brk_raw, v), 0.0, bm.cap)
    if maps.throttle is not None:
        tm = maps.throttle
        lag = tm.lag_s
        j = _ahead_idx(s, v, lag, ds)
        thr_I = np.where(drive, np.clip(_thr_abs(tm, car, v, gxt, gy, poff), 0.0, 100.0), 0.0)
        flat = drive & np.isin(code, FLAT_CODES)
        thr_I = np.where(flat, 100.0, thr_I)
        thr_raw = _ahead(thr_I, s, v, lag, L)
        thr = sm_t(thr_raw, v)
        if not absolute and ref is not None:
            # §2.2 delta form: your pedal + [F^-1(ideal) - F^-1(yours)] where both
            # are in drive mode and no flat code applies (a 9-11 vs 10-49 % pts
            # error, and exactly your pedal where the ideal is your lap). Both
            # terms are shifted and smoothed the same way, each at its own speed,
            # so the difference is exactly 0 where the ideal is your lap.
            vr = np.asarray(ln["v"], float)
            gxt_r = (np.roll(vr, -1) ** 2 - vr ** 2) / (2 * G * ds) + np.asarray(ln["grade"], float) + car.drag(vr)
            gy_r = np.asarray(ln["ks"], float) * vr * vr / G
            _, drive_r = _modes(maps, car, vr, gxt_r, gy_r)
            thr_R = np.where(drive_r, np.clip(_thr_abs(tm, car, vr, gxt_r, gy_r, poff), 0.0, 100.0), 0.0)
            thr_R = sm_t(_ahead(thr_R, s, vr, lag, L), vr)
            jr = _ahead_idx(s, vr, lag, ds)
            delta = (drive & ~flat)[j] & drive_r[jr]
            thr = np.where(delta, np.asarray(ref["thr_ref"], float) + thr - thr_R, thr)
        out["thr"] = np.clip(thr, 0.0, 100.0)
        out["tc"] = drive & (code == "traction")
    if out["brk"] is not None and out["thr"] is not None:
        # §2.4 one pedal per point: where the 0.2 s smoothing ramps of the two
        # pedals meet, keep the one that is on before smoothing at that point
        # (both or neither: the larger).
        b, t = out["brk"], out["thr"]
        both = (b > 0) & (t > 0)
        keep_b = np.where((brk_raw > 0) != (thr_raw > 0), brk_raw > 0, b >= t)
        out["brk"] = np.where(both & ~keep_b, 0.0, b)
        out["thr"] = np.where(both & keep_b, 0.0, t)
    if maps.steer is not None:
        # §2.3: the absolute map at the state, shifted by the steering lag; k
        # from your yaw on this line (the line's own path curvature without it).
        sm = maps.steer
        k = ref.get("k_line") if ref is not None else None
        k = np.asarray(ln["ks"], float) if k is None else np.asarray(k, float)
        steer = sm.steer(_ahead(k, s, v, sm.lag_s, L), _ahead(gy, s, v, sm.lag_s, L))
        # PREVIOUSLY the base map alone: it cannot carry what repeats at one place
        # of the track (camber, kerbs, the usual line), and 4 of 17 files failed
        # the strict steering limits on it. Fix (D1 = C5): + r(Lap Dist) of the
        # OTHER laps (lap_number's own row left out), at the same lagged point.
        # Lap Dist advances at the speed, so the point lag_s ahead is ld + lag_s v
        # (not _ahead: interpolating the unwrapped ld round the closed line would
        # blend L and 0 in the last grid step).
        note = sm.resid_reason(lap_number)
        ld = ln.get("lap_dist")
        ld = None if ld is None else np.asarray(ld, float)
        if note is None and (ld is None or len(ld) != n or not np.isfinite(ld).any()):
            note = RESID_NO_LD_LINE
        applied = note is None
        share = 0.0
        if applied:
            at = ld + sm.lag_s * v
            steer = steer + sm.resid(at, exclude_lap=lap_number)
            # the share of the line that really got a residual: a finite Lap
            # Dist in a bin with >= RESID_MIN_LAPS other laps (elsewhere r is 0
            # or a neighbour's smoothing spill); the UI says so when < 1
            share = float(sm.resid_applied(at, exclude_lap=lap_number).mean()) if n else 0.0
        out["steer"] = steer
        out["steer_residual"] = {"applied": applied, "applied_share": share, "note": note}
    return out


def reproduce_inputs(car, ln: dict, gxt_ref, maps: InputMaps, ref: dict, lap_number=None) -> dict:
    """The inputs `reproduce` scores: your driven profile through the ABSOLUTE
    maps (inputs_on_line, absolute=True), plus the TC rule on YOUR recorded TC
    (controller ruling R15): where ln["tc"] >= 0.5 in drive mode the pedal is
    100 % and tc True. The rule blends to 100 by the TC share smoothed 0.2 s in
    time, like your pedal (§2.4): exactly 100 inside a TC run, the plain
    absolute map away from TC. No binding codes are used (your lap has none).
    lap_number: your lap; the steering residual leaves its own row out (C5)."""
    # ln["v"] is your 0.2 s smoothed speed: no second smoothing (see inputs_on_line).
    got = inputs_on_line(car, ln, ln["v"], gxt_ref, None, maps, ref, absolute=True, smooth_pedals=False,
                         lap_number=lap_number)
    if got["thr"] is not None and ln.get("tc") is not None:
        # WHY (§1.2, §2.2, §10 Q2 "flat, let TC work", answered 11/24/2026): while
        # TC cuts, drivers hold the pedal flat (p50 97-99 %), so the pedal no longer
        # follows the drive the car gets. The absolute map cannot say so: A1's p_off
        # leaves TC samples out (ideal_solver.power_offset), so the TC-cut gxa reads
        # part throttle (synthetic: ~47 % pts RMS on TC points, 22 % of drive points).
        tc = (np.asarray(ln["tc"], float) >= 0.5) & (got["mode"] == 1)
        # blend towards 100 by the 0.2 s smoothed TC share: exactly 100 inside a TC run
        w = np.clip(_smooth_time(tc.astype(float), np.asarray(ln["v"], float), float(ln["ds"])), 0.0, 1.0)
        thr = np.clip(got["thr"] + w * (100.0 - got["thr"]), 0.0, 100.0)
        got["thr"] = np.where(got["mode"] == 1, thr, got["thr"])     # one pedal per point stays
        got["tc"] = tc
    return got


def _near_in_time(mask: np.ndarray, v: np.ndarray, ds: float, win_s: float) -> np.ndarray:
    """Points within win_s seconds of a True point of `mask`, in time along the
    closed lap at speed v (t = cumsum(ds / v))."""
    if not mask.any():
        return np.zeros(len(mask), bool)
    dt = ds / np.maximum(v, 1.0)
    t = np.concatenate([[0.0], np.cumsum(dt)[:-1]])
    T = float(np.sum(dt))
    tt = t[mask]
    ext = np.concatenate([tt - T, tt, tt + T])               # wrap the lap
    j = np.clip(np.searchsorted(ext, t), 1, len(ext) - 1)
    d = np.minimum(np.abs(t - ext[j - 1]), np.abs(ext[j] - t))
    return d <= win_s + 1e-12


# Review fix (Important 1, controller values): R17 leaves the TC zones out of the
# throttle RMS, so on a lap with heavy TC (GT3) the pass could rest on a small
# remainder. The check needs at least REPRO_THR_MIN_N drive points left (counted
# on the 2 m line grid; the controller's "5 s at 50 Hz") and an excluded share of
# at most REPRO_THR_MAX_EXCL; otherwise throttle is refused with this reason.
REPRO_THR_MIN_N = 250
REPRO_THR_MAX_EXCL = 0.6


def throttle_gate(n_left: int, excluded_share: float) -> str | None:
    """None if the throttle reproduce has enough to check, else the reason."""
    if n_left >= REPRO_THR_MIN_N and excluded_share <= REPRO_THR_MAX_EXCL:
        return None
    return (f"too little throttle outside TC zones to check the map "
            f"(excluded {100 * excluded_share:.0f} %, {n_left} points left)")


def reproduce(car, ln: dict, gxt_ref, maps: InputMaps, ref: dict, car_class: str, lap_number=None) -> dict:
    """§3.1 "reproduce your lap": your driven profile (ln["v"], its kinematic
    gxt) through the ABSOLUTE maps (with the TC rule, reproduce_inputs) against
    your smoothed inputs. RMS: brake over
    the lap, throttle over your drive points (thr_ref > 2, brk_ref < 1) more than
    0.2 s from your TC (R17; `throttle_excluded_share` = drive points left out,
    `throttle_points_left` = the rest; refused by throttle_gate), steering
    over v > 12 m/s in % of lock_p995. An input with no map or no samples has
    rms None, pass False and its reason in `refused` (never a NaN number).
    lap_number: your lap. The steering is the served reference (C5), whose
    residual must NOT be learned from the lap it reproduces: its row is left
    out (`steer_residual` says whether a residual was applied, and why not)."""
    got = reproduce_inputs(car, ln, gxt_ref, maps, ref, lap_number=lap_number)
    refused = {k: r for k, r in maps.refused.items() if k in ("brake", "throttle", "steer")}
    brk_ref, thr_ref = np.asarray(ref["brk_ref"], float), np.asarray(ref["thr_ref"], float)

    def score(name, pred, want, m, scale=1.0):
        if pred is None or want is None:
            refused.setdefault(name, f"no {name} map")
            return None
        if not m.any():
            refused[name] = f"no {name} samples to compare on this lap"
            return None
        e = (np.asarray(pred, float) - np.asarray(want, float))[m] * scale
        return float(np.sqrt(np.mean(e * e)))

    n = len(brk_ref)
    b = score("brake", got["brk"], brk_ref, np.ones(n, bool))
    # Ruling R17: drive points within 0.2 s (one SMOOTH_N window, in time at your
    # speed) of a TC point of your lap are set by the TC rule, not the map: they
    # are left out of the throttle RMS, and the share left out is returned.
    drive = (thr_ref > REPRO_THR_ON) & (brk_ref < REPRO_BRK_OFF)
    tc_on = np.zeros(n, bool) if ln.get("tc") is None else np.asarray(ln["tc"], float) >= 0.5
    near = _near_in_time(tc_on, np.asarray(ln["v"], float), float(ln["ds"]), SMOOTH_N / GRID_HZ)
    excl = float((drive & near).sum() / drive.sum()) if drive.any() else 0.0
    n_left = int((drive & ~near).sum())
    # gate first (with a map and drive points): a pass on a small remainder would
    # say nothing about the map, and "all excluded" is the gate's reason too
    gate = throttle_gate(n_left, excl) if (got["thr"] is not None and drive.any()) else None
    if gate is not None:
        refused["throttle"] = gate
        t = None
    else:
        t = score("throttle", got["thr"], thr_ref, drive & ~near)
    st = None
    if maps.steer is not None and ref.get("steer_ref") is None:
        refused["steer"] = "no Steering Pos in the recording"
    else:
        st = score("steer", got["steer"], ref.get("steer_ref"), np.asarray(ln["v"], float) > REPRO_V_MIN,
                   100.0 / maps.steer.lock_p995 if maps.steer is not None else 1.0)
    lim_s = LIMITS["steer_hypercar"] if car_class == "Hypercar" else LIMITS["steer_other"]
    ok = lambda x, lim: x is not None and x <= lim  # noqa: E731
    return {"brake_rms": b, "throttle_rms": t, "throttle_excluded_share": excl, "throttle_points_left": n_left,
            "steer_rms_pct_lock": st, "steer_residual": got.get("steer_residual"),
            "pass": {"brake": ok(b, LIMITS["brake"]), "throttle": ok(t, LIMITS["throttle"]), "steer": ok(st, lim_s)},
            "refused": refused}


# ---------------------------------------------------------------------------
# Per-corner summary (§4) and steering corrections (§2.3). Events on the 2 m
# grid, you and the ideal on the same Lap Dist axis; a crossing is interpolated
# between grid points (a 2 m grid would otherwise round a 3 m shift to 2 or 4).
# Every missing event is None (JSON-safe), never NaN.

# §4 resolution table: a line (clause) only at or above these.
TH = {"brake_point_m": 4, "brake_peak_pct": 5, "release_m": 6, "throttle_s": 0.10, "throttle_m": 5,
      "corner_throttle_pct": 15, "corr_quantile": 0.8}
EV_BRAKE_ON, EV_RELEASE, EV_THR_ON, EV_FULL = 10.0, 5.0, 20.0, 95.0    # % pedal, §4
YOU_BRAKE, YOU_DRIVE = 5.0, 2.0       # % pedal: your mode at a point (ruling: apex line)
CORR_SHORT_S, CORR_LONG_S = 0.2, 1.0  # §2.3: steering 0.2 s minus steering 1.0 s
CORR_MIN_N = 10                       # samples in the window for a corrections value
CORR_MIN_OTHERS = 4                   # other laps (5 with yours) before "worst 20 %" means anything
APEX_LINE = "Hold more speed at the apex: less brake, earlier part throttle"
CORR_LINE = "More steering corrections than on your other laps here"
NO_BRAKE_LINE = "No braking needed here: carry the speed"


def _num(x, nd: int = 3):
    """A finite float rounded, else None (never NaN in JSON)."""
    return round(float(x), nd) if x is not None and np.isfinite(x) else None


def corrections_rms(steer, ld, s0: float, s1: float, L: float, lock: float, mask_fn) -> float | None:
    """§2.3 corrections of ONE lap (50 Hz arrays): RMS of steer smoothed 0.2 s
    minus steer smoothed 1.0 s inside the window, in % of `lock`. Smoothed over
    the whole lap first (no edge ramp at the window's ends). None with fewer
    than CORR_MIN_N finite samples in the window, no lock, or no steering."""
    if steer is None or ld is None or not (lock is not None and np.isfinite(lock) and lock > 0):
        return None
    steer, ld = np.asarray(steer, float), np.asarray(ld, float)
    n = min(len(steer), len(ld))      # Task 1: ld may be a sample short at the wrap
    steer, ld = steer[:n], ld[:n]
    if n == 0:
        return None
    # NaN steering would spread through the moving average: hold the last good
    # value for the smoothing, then leave those samples out of the RMS
    good = np.isfinite(steer)
    if not good.any():
        return None
    idx = np.where(good, np.arange(n), 0)
    np.maximum.accumulate(idx, out=idx)
    filled = steer[idx]
    filled[:np.argmax(good)] = steer[np.argmax(good)]
    d = smooth(filled, int(round(CORR_SHORT_S * GRID_HZ))) - smooth(filled, int(round(CORR_LONG_S * GRID_HZ)))
    with np.errstate(invalid="ignore"):
        m = np.asarray(mask_fn(ld, s0, s1, L), bool) & np.isfinite(ld) & good
    if m.sum() < CORR_MIN_N:
        return None
    r = float(100.0 * np.sqrt(np.mean(d[m] ** 2)) / lock)
    return r if np.isfinite(r) else None


def _first_up(p, a, th, start=0):
    """Window position of the first a >= th at or after index `start`,
    interpolated from the sample before (not before `start`); None if never."""
    if a is None or start is None:
        return None
    hit = np.flatnonzero(a[start:] >= th)
    if not len(hit):
        return None
    j = start + int(hit[0])
    if j > start and np.isfinite(a[j - 1]) and a[j] > a[j - 1]:
        return float(p[j - 1] + (th - a[j - 1]) / (a[j] - a[j - 1]) * (p[j] - p[j - 1]))
    return float(p[j])


def _last_up(p, a, th, end):
    """Window position of the last a >= th at or before index `end`,
    interpolated to the sample after (not after `end`); None if never."""
    if a is None or end is None:
        return None
    hit = np.flatnonzero(a[:end + 1] >= th)
    if not len(hit):
        return None
    j = int(hit[-1])
    if j < end and np.isfinite(a[j + 1]) and a[j] > a[j + 1]:
        return float(p[j] + (a[j] - th) / (a[j] - a[j + 1]) * (p[j + 1] - p[j]))
    return float(p[j])


def _events(p, brk, thr, v) -> dict:
    """Window positions (m from s0) of one side's §4 events, and its peak brake
    and mean throttle from the minimum to full throttle."""
    with np.errstate(invalid="ignore"):
        vv = np.where(np.isfinite(v), v, np.inf)
    k = int(np.argmin(vv)) if np.isfinite(vv).any() else None
    full = _first_up(p, thr, EV_FULL, k)
    amount = None
    if thr is not None and k is not None:
        j1 = len(p) - 1 if full is None else int(np.searchsorted(p, full))
        seg = thr[k:j1 + 1]
        amount = float(np.nanmean(seg)) if np.isfinite(seg).any() else None
    peak = None
    if brk is not None and np.isfinite(brk).any():
        peak = float(np.nanmax(brk))
    return dict(k=k, brake=_first_up(p, brk, EV_BRAKE_ON), peak=peak, release=_last_up(p, brk, EV_RELEASE, k),
                thr_on=_first_up(p, thr, EV_THR_ON, k), full=full, amount=amount)


def _back_limit(s0: float, s1: float, ps1: float, L: float, same: bool) -> float:
    """Window position (m from s0, <= 0) of the previous corner's s1: how far a
    brake point may be walked back before s0 (ruling R30). The previous corner
    is the one before in lap order (wrap-aware; for the first corner the last
    one of the lap; for a lap with one corner, the corner itself). 0 when the
    previous corner's s1 lies inside this window (windows that overlap)."""
    if same:
        return -((s0 - s1) % L)
    if (ps1 - s0) % L <= (s1 - s0) % L:
        return 0.0
    return -((s0 - ps1) % L)


def _brake_back(p, a_full, idx, ld, L: float, lim: float):
    """Ruling R30: when this side's brake is >= EV_BRAKE_ON at the window's
    first point, the stretch before it on the full lap grid (closed lap: index
    0 wraps to the last) while the brake stays >= EV_RELEASE, plus the first
    sample below it (the crossing is interpolated from there), never past window
    position `lim`. (positions < p[0], values) in lap order, or None."""
    if a_full is None or not len(idx):
        return None
    i0, n = int(idx[0]), len(ld)
    if not (np.isfinite(a_full[i0]) and a_full[i0] >= EV_BRAKE_ON):
        return None
    xs, vs = [], []
    x, j = float(p[0]), i0
    for _ in range(max(n - len(idx), 0)):
        jp = (j - 1) % n
        step = (ld[j] - ld[jp]) % L
        if not np.isfinite(step):
            break
        x -= step
        if x < lim - 1e-9:
            break
        xs.append(x)
        vs.append(a_full[jp])
        j = jp
        if not (np.isfinite(a_full[jp]) and a_full[jp] >= EV_RELEASE):
            break
    if not xs:
        return None
    return np.asarray(xs[::-1], float), np.asarray(vs[::-1], float)


def _brake_point(p, a_full, idx, ld, L: float, lim: float):
    """The §4 brake point (first >= EV_BRAKE_ON, interpolated) of one side in
    window positions, on the window extended back by _brake_back.

    PREVIOUSLY only inside the window: a corner window is a curvature run padded
    40 m, a heavy stop starts well over 100 m before it, so where you and the
    ideal were both braking at s0 both points read s0, the delta 0 and no line
    (30-65 % of the ideal's brake points on real files sat within 3 m of s0).
    Fix (final review Important 1, ruling R30): walk back from s0 while that
    side brakes, up to the previous corner's s1. Peak and release stay inside
    the window."""
    if a_full is None:
        return None
    back = _brake_back(p, a_full, idx, ld, L, lim)
    if back is None:
        return _first_up(p, a_full[idx], EV_BRAKE_ON)
    return _first_up(np.r_[back[0], p], np.r_[back[1], a_full[idx]], EV_BRAKE_ON)


def _side(d: dict, *keys):
    for key in keys:
        if d.get(key) is not None:
            return np.asarray(d[key], float)
    return None


def _wd(dir_pos: bool, later: str, earlier: str) -> str:
    return later if dir_pos else earlier


def corner_events(ld, L: float, corners: list, you: dict, ideal: dict, v_ref, v_i, corr: dict, mask_fn) -> list:
    """§4 / §5 corners[]: one row per `kind == "corner"` row of analyse_lap.
    you: brk_ref / thr_ref on the grid (driven_on_line); ideal: brk / thr /
    mode (inputs_on_line; brk or thr None without that map). v_ref, v_i: your
    and the ideal's speed on the grid. corr: {n: (your corrections, [your other
    laps' corrections])} from corrections_rms. delta = ideal - you in metres
    along the lap (positive: the ideal does it later); throttle delta_s =
    delta_m / v_i at the ideal's event. The brake point of a side already
    braking at s0 is walked back (ruling R30, _brake_point) up to the previous
    corner's s1 (corners in any order; lap order is taken from s0). ld must be
    the full lap grid in lap order, as the pedal arrays."""
    ld = np.asarray(ld, float)
    v_ref, v_i = np.asarray(v_ref, float), np.asarray(v_i, float)
    yb, yt = _side(you, "brk_ref", "brk"), _side(you, "thr_ref", "thr")
    ib, it = _side(ideal, "brk"), _side(ideal, "thr")
    mode = ideal.get("mode")
    dd = np.diff(ld)
    dd = dd[np.isfinite(dd) & (dd > 0)]
    ds = float(np.median(dd)) if len(dd) else 1.0
    dt_gain = np.nan_to_num(ds / np.maximum(v_ref, 1.0) - ds / np.maximum(v_i, 1.0))
    rows = []
    # R30: each corner's previous one in lap order (wrap-aware), for the walk-back
    crn = [c for c in corners if c.get("kind") == "corner"]
    lap_order = sorted(range(len(crn)), key=lambda i: float(crn[i]["s0"]) % L)
    prev_of = {i: lap_order[j - 1] for j, i in enumerate(lap_order)}
    for ci, c in enumerate(crn):
        s0, s1 = float(c["s0"]), float(c["s1"])
        pc = prev_of[ci]
        lim = _back_limit(s0, s1, float(crn[pc]["s1"]), L, pc == ci)
        with np.errstate(invalid="ignore"):
            idx = np.flatnonzero(np.asarray(mask_fn(ld, s0, s1, L), bool) & np.isfinite(ld))
        # position along the window from s0: monotone through the line (s0 > s1)
        pos = (ld[idx] - s0) % L
        o = np.argsort(pos, kind="stable")
        idx, pos = idx[o], pos[o]
        if len(idx) < 2:
            # PREVIOUSLY `continue`: the row was dropped, and the UI pairs these
            # rows with analyse_lap's corner rows by n. Fix: the row stays, with
            # no events (too short a window to place one) and no lines.
            rows.append({"n": c.get("n"), "name": c.get("name"), "where": c.get("where"),
                         "gain_s": c.get("gain_s"), "brake_point_m": None, "brake_peak_pct": None,
                         "release_m": None, "throttle_on": None, "full_throttle": None,
                         "corner_throttle_pct": None, "corrections": None, "lines": []})
            continue
        cut = lambda a: None if a is None else a[idx]  # noqa: E731
        Y = _events(pos, cut(yb), cut(yt), v_ref[idx])
        Z = _events(pos, cut(ib), cut(it), v_i[idx])
        # R30: the brake point may sit before s0 (a negative window position)
        Y["brake"] = _brake_point(pos, yb, idx, ld, L, lim)
        Z["brake"] = _brake_point(pos, ib, idx, ld, L, lim)
        at_ld = lambda x: None if x is None else _num((s0 + x) % L, 2)  # noqa: E731
        dlt = lambda a, b: None if a is None or b is None else b - a    # noqa: E731

        def pair(key, lapdist=True):
            a, b = Y[key], Z[key]
            f = at_ld if lapdist else (lambda x: _num(x, 1))
            return {"you": f(a), "ideal": f(b), "delta": _num(dlt(a, b), 2)}

        def thr_pair(key):
            a, b = Y[key], Z[key]
            dm = dlt(a, b)
            vz = None if b is None else float(np.interp(b, pos, v_i[idx]))
            dsec = dm / vz if (dm is not None and vz is not None and np.isfinite(vz) and vz > 0) else None
            return {"you_m": at_ld(a), "ideal_m": at_ld(b), "delta_m": _num(dm, 2), "delta_s": _num(dsec, 3)}

        bp, pk, rl = pair("brake"), pair("peak", False), pair("release")
        ton, tfull = thr_pair("thr_on"), thr_pair("full")
        amount = pair("amount", False)

        # corrections (§2.3): flagged in the worst 20 % of your laps at this corner
        cy, others = (corr.get(c.get("n")) or (None, []))
        cy = _num(cy, 3)
        others = [float(x) for x in (others or []) if x is not None and np.isfinite(x)]
        med = _num(np.median(others), 3) if others else None
        flagged = bool(cy is not None and len(others) >= CORR_MIN_OTHERS
                       and cy > float(np.quantile(others, TH["corr_quantile"])))

        # candidate lines with their time effect (s gained by the ideal in the
        # part of the window the line is about: entry up to the ideal's minimum,
        # exit after it, apex the middle third)
        g = dt_gain[idx]
        kz = Z["k"] if Z["k"] is not None else len(idx) // 2
        thirds = np.array_split(np.arange(len(idx)), 3)
        eff = {"brake": float(g[:kz + 1].sum()), "throttle": float(g[kz + 1:].sum()),
               "apex": float(g[thirds[1]].sum()), "corr": 0.0}
        cand = {}
        cl = []
        if bp["delta"] is not None and abs(bp["delta"]) >= TH["brake_point_m"]:
            cl.append("Brake %.0f m %s" % (abs(bp["delta"]), _wd(bp["delta"] > 0, "later", "earlier")))
        if pk["delta"] is not None and abs(pk["delta"]) >= TH["brake_peak_pct"]:
            cl.append("%.0f %% %s pressure" % (abs(pk["delta"]), _wd(pk["delta"] < 0, "less", "more")))
        if rl["delta"] is not None and abs(rl["delta"]) >= TH["release_m"]:
            cl.append("release %.0f m %s" % (abs(rl["delta"]), _wd(rl["delta"] > 0, "later", "earlier")))
        # PREVIOUSLY an ideal that never brakes where you do read "Brake with
        # 80 % less pressure": it is no braking at all. Fix: its own line
        # (your peak > YOU_BRAKE, the ideal's below BRK_ON, the maps' "braking").
        no_brake = (Z["peak"] is not None and Z["peak"] < BRK_ON
                    and Y["peak"] is not None and Y["peak"] > YOU_BRAKE)
        if no_brake:
            cand["brake"] = NO_BRAKE_LINE
        elif cl:
            # without the point clause the line still names the brake
            head = cl[0] if cl[0].startswith("Brake") else ("Brake with " + cl[0] if "pressure" in cl[0] else "Brake " + cl[0])
            cand["brake"] = ", ".join([head] + cl[1:])
        tl = []
        if ton["delta_m"] is not None and (abs(ton["delta_m"]) >= TH["throttle_m"]
                                           or (ton["delta_s"] is not None and abs(ton["delta_s"]) >= TH["throttle_s"])):
            word = _wd(ton["delta_m"] < 0, "earlier", "later")
            ts = ton["delta_s"]
            # PREVIOUSLY a missing or tiny time read "Throttle 0.0 s earlier" (a
            # 6 m shift at 200 m/s is 0.03 s). Fix: the metres when the seconds
            # would print 0.0 (only the >= 5 m rule can bring the clause then).
            if ts is None or "%.1f" % abs(ts) == "0.0":
                tl.append("Throttle %.0f m %s" % (abs(ton["delta_m"]), word))
            else:
                tl.append("Throttle %.1f s %s" % (abs(ts), word))
        if tfull["delta_m"] is not None and (abs(tfull["delta_m"]) >= TH["throttle_m"]
                                             or (tfull["delta_s"] is not None and abs(tfull["delta_s"]) >= TH["throttle_s"])):
            word = _wd(tfull["delta_m"] < 0, "earlier", "later")
            tl.append(("flat %.0f m %s" if tl else "Flat throttle %.0f m %s") % (abs(tfull["delta_m"]), word))
        if tl:
            cand["throttle"] = ", ".join(tl)
        # ruling: the ideal drives at its minimum-speed point and you brake there
        if Z["k"] is not None and mode is not None and yb is not None:
            gi = idx[Z["k"]]
            you_brake = yb[gi] > YOU_BRAKE
            if int(np.asarray(mode)[gi]) == 1 and you_brake:
                cand["apex"] = APEX_LINE
        if flagged:
            cand["corr"] = CORR_LINE
        # ruling on order: the corner's `where` puts its line first, the rest by
        # larger time effect; at most two lines (§4)
        first = {"entry": "brake", "exit": "throttle", "mid": "apex"}.get(c.get("where"))
        order = sorted(cand, key=lambda key: (key != first, -eff[key]))
        rows.append({"n": c.get("n"), "name": c.get("name"), "where": c.get("where"), "gain_s": c.get("gain_s"),
                     "brake_point_m": bp, "brake_peak_pct": pk, "release_m": rl,
                     "throttle_on": ton, "full_throttle": tfull, "corner_throttle_pct": amount,
                     "corrections": {"you": cy, "laps_median": med, "flagged": flagged},
                     "lines": [cand[key] for key in order[:2]]})
    return rows


# ---------------------------------------------------------------------------
# The /ideal-lap `inputs` block (§5): the maps of a recording (file scope, or
# pooled over the fit group when the file has fewer than 3 qualifying laps),
# "reproduce your lap" per input, the traces on /trackmap's driven-line points
# and the per-corner rows. Never raises: any failure is insufficient_data.

INPUTS_NOTE = ("Ideal inputs on your own line: the brake and throttle that would drive the ideal lap's speed, "
               "from maps fitted on your laps of this recording; steering is a reference only.")
MIN_FILE_LAPS = 3            # qualifying laps of the file itself before file scope
INPUT_KEYS = ("brake", "throttle", "steer")
_MAPS_CACHE = LRU(32)        # (file, mtime, size, INPUTS_VERSION, car key, scope files) -> InputMaps


def _ident(r) -> tuple:
    # PREVIOUSLY (file, mtime, size) only: a lap newly listed as a survey lap
    # (optimal line spec §3.5) leaves the reduction but not the file unchanged,
    # so the cached maps kept it. Fix: the reduction's lap numbers too.
    laps = tuple(getattr(s, "lap_number", None) for s in (getattr(r, "laps", None) or []))
    return (getattr(r, "file", None), getattr(r, "mtime", None), getattr(r, "size", None), laps)


def _resid_keys(own, reds: list) -> list:
    """C5 residual key per state of `reds` (in order), None where the lap may
    not give a row. Own laps (and, for a kept file, its original's laps: the
    kept lap keeps its lap number there) are keyed by lap number, so the
    analysed lap's own row can be left out; a group file's laps by
    "<file>#<lap>", and only when it is the same track and layout as `own`
    (layout length within ideal_store.LAYOUT_TOLERANCE): Lap Dist of another
    layout is another place. Without a layout length for `own`, own laps only."""
    from .ideal_store import LAYOUT_TOLERANCE          # local: ideal_store imports the fit modules
    name = getattr(own, "file", None)
    origin = (getattr(own, "meta", None) or {}).get("KeptFromFile")
    track = getattr(own, "track", None)
    L0 = layout_len(list(getattr(own, "laps", None) or []))
    out = []
    for r in reds:
        rname = getattr(r, "file", None)
        laps = list(getattr(r, "laps", None) or [])
        if r is own or rname == name or (origin and rname == origin):
            out += [s.lap_number for s in laps]
            continue
        L1 = layout_len(laps)
        # PREVIOUSLY two files without a track name matched (None == None) and
        # pooled on layout length alone. Fix: an unknown track is no place.
        same = (L0 is not None and L1 is not None and track is not None and getattr(r, "track", None) == track
                and abs(L1 - L0) <= LAYOUT_TOLERANCE * min(L0, L1))
        out += [f"{rname}#{s.lap_number}" if same else None for s in laps]
    return out


def fit_input_maps(own, group: list, car, car_key=None) -> InputMaps:
    """The three maps of `own` (a FileReduction): its own qualifying laps with
    >= MIN_FILE_LAPS of them (scope "file"), else pooled with the other files of
    `group` (scope "group"). Each fit's refusal or failure is its reason in
    `refused`; never raises for data reasons. car_key: what identifies `car`
    (the fit fingerprint and path): the pedal maps depend on its drag / power.
    The steering residual (C5) takes rows only from laps of the same track and
    layout (_resid_keys)."""
    own_laps = list(getattr(own, "laps", None) or [])
    if len(own_laps) >= MIN_FILE_LAPS:
        reds = [own]
    else:
        name = getattr(own, "file", None)
        rest = [r for r in (group or []) if getattr(r, "file", None) != name]
        # PREVIOUSLY `own` was always pooled: a kept file (one lap of its original,
        # metadata KeptFromFile) pooled with that original counted the lap twice,
        # weighing the maps toward the analysed lap (review Important 1). Fix: when
        # the original is in the group, fit on the group alone (as ideal_store
        # leaves a kept file out while its original is there).
        origin = (getattr(own, "meta", None) or {}).get("KeptFromFile")
        if origin and any(getattr(r, "file", None) == origin for r in rest):
            reds = rest
        else:
            reds = [own] + rest
        reds = [r for r in reds if getattr(r, "laps", None)]
    scope = "file" if all(r is own for r in reds) else "group"
    key = _ident(own) + (INPUTS_VERSION, car_key, tuple(_ident(r) for r in reds))
    if key in _MAPS_CACHE:
        return _MAPS_CACHE[key]
    states = [s for r in reds for s in (getattr(r, "laps", None) or [])]
    if not states:
        why = "no qualifying laps in this recording"
        return InputMaps(None, None, None, {k: why for k in INPUT_KEYS})
    got, refused = {}, {}
    for k, fit in (("brake", lambda: fit_brake_map(states, car, scope=scope)),
                   ("throttle", lambda: fit_throttle_map(states, car, scope=scope)),
                   ("steer", lambda: fit_steer_map(states, scope=scope, resid_keys=_resid_keys(own, reds)))):
        try:
            m = fit()
        except Exception as exc:              # one odd fit must not take the others with it
            m = f"{k} map failed: {type(exc).__name__}: {exc}"
        if isinstance(m, str):
            got[k], refused[k] = None, m
        else:
            got[k] = m
    maps = InputMaps(brake=got["brake"], throttle=got["throttle"], steer=got["steer"], refused=refused)
    _MAPS_CACHE[key] = maps
    return maps


def _clean(x):
    """JSON-safe: numpy scalars to Python, every non-finite float to None."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_clean(v) for v in x.tolist()]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def _empty_block(reason: str) -> dict:
    return {"status": "insufficient_data", "reason": reason, "maps": None, "reproduce": None, "trace": None,
            "corners": None, "note": INPUTS_NOTE}


def _trace_mode(mode, near, brake_kept: bool, throttle_kept: bool) -> list | None:
    """The ideal's mode at the driven-line points (-1 brake, 0 coast, 1 drive),
    None where that mode's pedal is not kept (no map, or it does not reproduce
    your lap); the whole array None when neither pedal is kept.
    PREVIOUSLY the mode was served whole as soon as one pedal was kept, so a
    refused throttle still showed drive points the UI could not back with a
    pedal. Fix: a mode only for kept pedals."""
    if not (brake_kept or throttle_kept):
        return None
    m = np.asarray(mode, int)[np.asarray(near, int)]
    hide = ((m == -1) & (not brake_kept)) | ((m == 1) & (not throttle_kept))
    return [None if h else int(x) for x, h in zip(m, hide)]


def _corner_mode(mode, brake_kept: bool, throttle_kept: bool) -> np.ndarray | None:
    """The ideal's grid mode for corner_events under _trace_mode's rule: a
    refused pedal's points read coast (0), None when neither pedal is kept."""
    if not (brake_kept or throttle_kept):
        return None
    m = np.asarray(mode, int).copy()
    if not brake_kept:
        m[m == -1] = 0
    if not throttle_kept:
        m[m == 1] = 0
    return m


def inputs_block(car, ln: dict, raw: dict, v_i, gxt_i, code, maps: InputMaps, corners: list, L: float,
                 car_class: str, points_at, nearest, mask_fn, others: list) -> dict:
    """The §5 `inputs` block. points_at(a): a grid array at the driven-line
    points (interpolated, for pedals and steering); nearest: the grid index of
    each point (mode / abs / tc). others: the file's qualifying States (steering
    corrections); the analysed lap is left out by lap number. Any exception
    becomes insufficient_data with "ideal inputs failed: <type>: <msg>"."""
    try:
        return _clean(_inputs_block(car, ln, raw, v_i, gxt_i, code, maps, corners, L, car_class, points_at,
                                    nearest, mask_fn, others))
    except Exception as exc:              # never fails the ideal lap (controller ruling)
        return _empty_block(f"ideal inputs failed: {type(exc).__name__}: {exc}")


def _inputs_block(car, ln, raw, v_i, gxt_i, code, maps, corners, L, car_class, points_at, nearest, mask_fn,
                  others) -> dict:
    from .ideal_solver import unwrap_lap_dist          # local: as ideal_state does
    ref = driven_on_line(ln, raw)
    v_ref = np.asarray(ln["v"], float)
    # your profile's kinematic gxt, as ideal_lap._kinematic_gxt
    gxt_ref = (np.roll(v_ref, -1) ** 2 - v_ref ** 2) / (2 * G * float(ln["ds"])) + np.asarray(ln["grade"], float) \
        + car.drag(v_ref)
    # C5: the analysed lap's own row is left out of the steering residual, in
    # the reproduce check and in the ideal's steering alike (a kept lap leaves
    # out its copy in the original; a group file's rows have "<file>#<lap>"
    # keys and are never left out; see fit_input_maps)
    me = int(raw.get("n", -1))
    rep = reproduce(car, ln, gxt_ref, maps, ref, car_class, lap_number=me)
    ideal = inputs_on_line(car, ln, v_i, gxt_i, code, maps, ref, lap_number=me)
    rms = {"brake": rep["brake_rms"], "throttle": rep["throttle_rms"], "steer": rep["steer_rms_pct_lock"]}
    out_key = {"brake": "brk", "throttle": "thr", "steer": "steer"}
    why, keep = {}, {}
    for k in INPUT_KEYS:
        if getattr(maps, k) is None or ideal[out_key[k]] is None:
            why[k] = maps.refused.get(k) or rep["refused"].get(k) or f"no {k} map"
        elif rep["pass"][k]:
            keep[k] = np.asarray(ideal[out_key[k]], float)
            continue
        elif rep["refused"].get(k):
            why[k] = rep["refused"][k]                  # e.g. the throttle TC-zone gate
        else:
            # §3.1: the map does not reproduce your lap; its map and RMS stay in the block
            why[k] = "map does not reproduce your lap: %s RMS %.1f" % (k, rms[k])
    brk_i, thr_i, steer_i = keep.get("brake"), keep.get("throttle"), keep.get("steer")
    near = np.asarray(nearest, int)
    pts = lambda a, nd: None if a is None else np.round(points_at(np.asarray(a, float)), nd)   # noqa: E731
    trace = {"brk_ref": pts(ref["brk_ref"], 2), "brk_ideal": pts(brk_i, 2),
             "thr_ref": pts(ref["thr_ref"], 2), "thr_ideal": pts(thr_i, 2),
             "steer_ref": pts(ref["steer_ref"], 4), "steer_ideal": pts(steer_i, 4),
             "mode_ideal": _trace_mode(ideal["mode"], near, brk_i is not None, thr_i is not None),
             "abs_ideal": np.asarray(ideal["abs"], bool)[near] if brk_i is not None else None,
             "tc_ideal": np.asarray(ideal["tc"], bool)[near] if thr_i is not None else None}

    # steering corrections (§2.3): this lap and the file's other qualifying laps
    ld = np.asarray(ln["lap_dist_mono"] if ln.get("lap_dist_mono") is not None else ln["s"], float)
    steer_you = raw.get("steer")
    ld_you = None if raw.get("lapdist") is None else unwrap_lap_dist(raw["lapdist"])
    lock = maps.steer.lock_p995 if maps.steer is not None else None
    if lock is None and steer_you is not None:
        a = np.abs(np.asarray(steer_you, float))
        a = a[np.isfinite(a)]
        lock = float(np.percentile(a, 99.5)) if len(a) else None
    rest = [o for o in (others or []) if int(getattr(o, "lap_number", -2)) != me
            and getattr(o, "steer", None) is not None and getattr(o, "ld", None) is not None]
    corr = {}
    for c in corners:
        if c.get("kind") != "corner":
            continue
        s0, s1 = float(c["s0"]), float(c["s1"])
        corr[c.get("n")] = (corrections_rms(steer_you, ld_you, s0, s1, L, lock, mask_fn),
                            [corrections_rms(o.steer, o.ld, s0, s1, L, lock, mask_fn) for o in rest])
    # PREVIOUSLY the ideal's whole mode went to corner_events whenever one pedal
    # was kept. Its drive points come from the throttle map's coast law
    # (_modes), so with that map refused the apex line ("... earlier part
    # throttle") rested on the refused map and contradicted the trace (null
    # there). Fix: the same rule as the trace, a mode only for kept pedals.
    rows = corner_events(ld, L, corners, ref,
                         {"brk": brk_i, "thr": thr_i,
                          "mode": _corner_mode(ideal["mode"], brk_i is not None, thr_i is not None)},
                         v_ref, v_i, corr, mask_fn)

    if brk_i is None and thr_i is None:
        status = "insufficient_data"        # ruling R6: the steering reference still comes if it passed
    elif len(keep) == len(INPUT_KEYS):
        status = "ok"
    else:
        status = "partial"
    reason = None if not why else "; ".join(f"{k}: {why[k]}" for k in INPUT_KEYS if k in why)
    reproduce_out = dict(rep)
    reproduce_out["refused"] = why            # the reason of every input without an ideal trace
    return {"status": status, "reason": reason,
            "maps": {k: (None if getattr(maps, k) is None else getattr(maps, k).to_dict()) for k in INPUT_KEYS},
            "reproduce": reproduce_out, "trace": trace, "corners": rows, "note": INPUTS_NOTE}
