"""Grip capped at what the car has shown (optimal line design 2026-12-04, §11 R11).

WHY: at Road Atlanta (12/10/2026) the optimal line asked 2.43 g at 186 km/h
where the car's own recordings reached 1.85-2.29 g at 160-200 km/h: the
fitted grip (ideal_car.axle_capacity) was extrapolated on lines nobody
drove, and V-T5 failed (T_est 98.95 % of the public car best).

- lateral_envelope(reductions): env(v) = the p99.5 of |G Force Lat| (the
  kinematic, smoothed state the car was fitted on, R1) per 10 km/h bin over
  the qualifying laps of the fit group's reductions (pit and survey laps are
  already left out of a reduction). Bins with < ENV_MIN_SAMPLES samples are
  merged into a neighbour; the values get a 3-point median (each output is
  one of the measured values: smooth where the data agrees, never a rise the
  data does not have); no monotone forcing. Between bins linear, outside the
  populated range the end value is held.
- CappedCar(car, env): the car with each axle's lateral capacity
  min(A_j(v, ...), env(v)). Used by the optimiser for the optimal line AND
  the driven line's T_d (the comparison stays fair); the ideal lap does not
  use it. optimal_line._FastCar applies the same cap (it recomputes A_j).
"""
from __future__ import annotations

import numpy as np

ENV_BIN_KMH = 10.0
ENV_PCT = 99.5
ENV_MIN_SAMPLES = 200
ENV_MIN_KMH = 20.0                 # below this the lateral g says nothing about grip


def lateral_envelope(reductions: list, bin_kmh: float = ENV_BIN_KMH, pct: float = ENV_PCT,
                     min_samples: int = ENV_MIN_SAMPLES) -> dict | None:
    """{v_kmh [], g [], n [], lo_kmh [], hi_kmh [], raw_g [], pct, laps, samples}
    from the qualifying laps of `reductions` (ideal_state.FileReduction), or
    None when there is not one bin of min_samples."""
    vs, gs, laps = [], [], 0
    for r in reductions or []:
        for st in getattr(r, "laps", []) or []:
            v = np.asarray(st.v, float) * 3.6
            g = np.abs(np.asarray(st.gy, float))
            m = np.isfinite(v) & np.isfinite(g) & (v >= ENV_MIN_KMH)
            if m.any():
                vs.append(v[m])
                gs.append(g[m])
                laps += 1
    if not vs:
        return None
    return envelope_from_samples(np.concatenate(vs), np.concatenate(gs), bin_kmh, pct, min_samples,
                                 laps=laps)


def envelope_from_samples(v_kmh, g, bin_kmh: float = ENV_BIN_KMH, pct: float = ENV_PCT,
                          min_samples: int = ENV_MIN_SAMPLES, laps: int | None = None) -> dict | None:
    v_kmh, g = np.asarray(v_kmh, float), np.abs(np.asarray(g, float))
    if len(v_kmh) < min_samples:
        return None
    b = np.floor(v_kmh / bin_kmh).astype(int)
    ids = sorted(set(b.tolist()))
    # bins as [lo index, hi index] (inclusive) with their sample masks
    bins = [[i, i] for i in ids]
    count = lambda bn: int(np.count_nonzero((b >= bn[0]) & (b <= bn[1])))   # noqa: E731
    while len(bins) > 1:
        cnt = [count(bn) for bn in bins]
        k = int(np.argmin(cnt))
        if cnt[k] >= min_samples:
            break
        # into the neighbour with fewer samples (an end bin has one neighbour)
        if k == 0:
            j = 1
        elif k == len(bins) - 1:
            j = k - 1
        else:
            j = k - 1 if cnt[k - 1] <= cnt[k + 1] else k + 1
        a, c = sorted((k, j))
        bins[a] = [bins[a][0], bins[c][1]]
        del bins[c]
    if count(bins[0]) < min_samples:
        return None
    centre, raw, n, lo, hi = [], [], [], [], []
    for bn in bins:
        m = (b >= bn[0]) & (b <= bn[1])
        centre.append(float(np.median(v_kmh[m])))
        raw.append(float(np.percentile(g[m], pct)))
        n.append(int(m.sum()))
        lo.append(bn[0] * bin_kmh)
        hi.append((bn[1] + 1) * bin_kmh)
    raw_a = np.asarray(raw)
    sm = raw_a.copy()
    for i in range(1, len(raw_a) - 1):
        sm[i] = float(np.median(raw_a[i - 1:i + 2]))
    return {"v_kmh": [round(x, 2) for x in centre], "g": [round(float(x), 4) for x in sm],
            "raw_g": [round(x, 4) for x in raw], "n": n, "lo_kmh": lo, "hi_kmh": hi,
            "pct": pct, "bin_kmh": bin_kmh, "min_samples": min_samples, "laps": laps,
            "samples": int(len(v_kmh))}


def env_at(env: dict, v_ms) -> np.ndarray:
    """env(v) in g at speeds v (m/s): linear between the bins, ends held."""
    return np.interp(np.asarray(v_ms, float) * 3.6, np.asarray(env["v_kmh"], float),
                     np.asarray(env["g"], float))


class CappedCar:
    """A car whose axles' lateral capacity is min(A_j, env(v)); everything else
    is the wrapped car's. Picklable (worker processes)."""

    def __init__(self, car, env: dict):
        self.__dict__["_car"] = car
        self.__dict__["env"] = env
        self.__dict__["_ev"] = np.asarray(env["v_kmh"], float) / 3.6
        self.__dict__["_eg"] = np.asarray(env["g"], float)

    def __getattr__(self, k):
        # WHY the guard: during unpickling __dict__ is empty and a plain
        # getattr(self._car, k) would recurse forever
        if k.startswith("__") or k in ("_car", "env", "_ev", "_eg"):
            raise AttributeError(k)
        return getattr(self.__dict__["_car"], k)

    def __getstate__(self):
        return dict(self.__dict__)

    def __setstate__(self, d):
        self.__dict__.update(d)

    def lat_cap(self, v) -> np.ndarray:
        return np.interp(v, self._ev, self._eg)

    def axles(self, v, gx, gy, gz):
        Af, Ar = self._car.axles(v, gx, gy, gz)
        e = self.lat_cap(v)
        return np.minimum(Af, e), np.minimum(Ar, e)

    def scaled(self, level: float) -> "CappedCar":
        return CappedCar(self._car.scaled(level), self.env)


def uncapped(car):
    return car._car if isinstance(car, CappedCar) else car
