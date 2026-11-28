"""Ideal driver inputs, phase 1-lite (design 2026-11-24-ideal-inputs-1lite-design.md):
inverse input maps fitted per recording, which turn the ideal lap's speed
profile into ideal pedals. Pure numpy, no FastAPI.

This module so far: the brake map (§1.1 measured, §2.1 the app's map):
    -gxt = a * brk/100 + e1 * v + e0
gxt = gx + grade + drag(v), the tyre-side longitudinal g the solver uses.
Fitted by least squares on the 0.2 s smoothed pedal, on samples with
brk > 3 %, throttle < 5 %, ABS off and |gy| < 0.4, lag 0 (measured: none at
50 Hz with 0.2 s smoothing).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .ideal_state import SMOOTH_N, State, smooth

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


def _brake_arrays(states: list[State], car) -> dict:
    """Concatenated per-sample arrays of `states` (the pedals 0.2 s smoothed, as
    the other signals in a State are)."""
    cat = lambda f: np.concatenate([f(s) for s in states]) if states else np.zeros(0)  # noqa: E731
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


def score_brake(bm: "BrakeMap", states: list[State], car, min_n: int = 1) -> tuple:
    """(r2, rms_pct) of `bm` on the braking samples (fit mask) of `states`, or
    (None, None) with fewer than `min_n` of them or no decel spread.
    r2 = 1 - mean(res^2) / var(y), the standard held-out R2: a constant
    offset (an e0 error) lowers it. PREVIOUSLY 1 - var(res) / var(y), which
    removes the residual's mean and so could not see an offset (review I2)."""
    d = _brake_arrays(states, car)
    m = _brake_mask(d)
    y = d["ngxt"][m]
    if m.sum() < max(min_n, 1) or not np.var(y) > 0:
        return None, None
    res = y - bm.decel(d["brk"][m], d["v"][m])
    return float(1 - np.mean(res ** 2) / np.var(y)), float(100 * np.sqrt(np.mean(res ** 2)) / bm.a)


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
        ev = states[0::2]
        de = _brake_arrays(ev, car)
        me = _brake_mask(de)
        half = _lstsq_brake(de, me) if me.sum() >= BRAKE_MIN_N // 2 else None
        if half is not None and _usable(half):
            r2, rms = score_brake(BrakeMap(a=float(half[0]), e1=float(half[1]), e0=float(half[2]), r2=None,
                                           rms_pct=None, n=int(me.sum()), abs_share=[], cap=100.0, scope=scope),
                                  states[1::2], car, min_n=BRAKE_MIN_N // 2)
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
