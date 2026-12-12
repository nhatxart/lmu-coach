"""Grip capped at what the car has shown (optimal line design 2026-12-04, §11 R11).

WHY: at Road Atlanta (12/10/2026) the optimal line asked 2.43 g at 186 km/h
where the car's own recordings reached 1.85-2.29 g at 160-200 km/h: the
fitted grip (ideal_car.axle_capacity) was extrapolated on lines nobody
drove, and V-T5 failed (T_est 98.95 % of the public car best; old car fit without the
tyre-v3 peaks, see DevNotes 12/12/2026).

- lateral_envelope(reductions): env(v) = the p99.5 of |G Force Lat| (the
  kinematic, smoothed state the car was fitted on, R1) per 10 km/h bin over
  the qualifying laps of the fit group's reductions (pit and survey laps are
  already left out of a reduction); contact spikes (> 4 g, +-0.5 s) are not
  grip and are left out. Bins with < ENV_MIN_SAMPLES samples are
  merged into a neighbour; the values get a 3-point median (each output is
  one of the measured values: smooth where the data agrees, never a rise the
  data does not have); no monotone forcing. Between bins linear, outside the
  populated range the end value is held.
- CappedCar(car, env): the car with each axle's LATERAL capacity
  min(A_j(v, ...), env(v)) (ideal_solver._lat_ok reads lat_cap; axles() and
  so the longitudinal room are the car's own). Used by the optimiser for the
  optimal line AND the driven line's T_d (the comparison stays fair); the
  ideal lap does not use it. optimal_line._FastCar forwards lat_cap.
"""
from __future__ import annotations

import numpy as np

ENV_BIN_KMH = 10.0
ENV_PCT = 99.5
ENV_MIN_SAMPLES = 200
ENV_MIN_KMH = 20.0                 # below this the lateral g says nothing about grip
# Contact, not grip: no LMU car's tyres give 4 g lateral (the recorded
# envelopes peak at ~2.1 g on GT3). PREVIOUSLY every qualifying-lap sample
# counted: Road Atlanta Manthey 10/27 lap 7 hit something at 35-60 km/h
# (|G lat| up to 13.6 g, 7 samples); the few samples below 60 km/h were
# merged into the 60-80 km/h bins, 0.5 % of those is 3 samples, and the
# envelope read 12.65 g at 77 km/h: no cap at all at the 84 km/h hairpin.
# Fix: samples above ENV_CONTACT_G and ENV_CONTACT_PAD_S either side (the
# spike's smoothed ramp) are left out.
ENV_CONTACT_G = 4.0
ENV_CONTACT_PAD_S = 0.5
STATE_HZ = 50.0                    # = ideal_state.GRID_HZ


def _samples(reductions: list, key: str, axes: tuple = ("gy",)) -> tuple:
    """(v km/h, |key|, laps, contact samples dropped) over the qualifying laps of
    the reductions; collision samples (|G| > ENV_CONTACT_G on any of `axes`,
    +-pad) out."""
    vs, gs, laps, contact = [], [], 0, 0
    pad = int(round(ENV_CONTACT_PAD_S * STATE_HZ))
    for r in reductions or []:
        for st in getattr(r, "laps", []) or []:
            val = getattr(st, key, None)
            if val is None:
                continue
            v = np.asarray(st.v, float) * 3.6
            gl = np.zeros(len(v))
            for ax in axes:
                g_ax = getattr(st, ax, None)
                if g_ax is not None and len(g_ax) == len(v):
                    gl = np.maximum(gl, np.abs(np.nan_to_num(np.asarray(g_ax, float))))
            a = np.abs(np.asarray(val, float))
            m = np.isfinite(v) & np.isfinite(a) & (v >= ENV_MIN_KMH)
            hit = np.flatnonzero(gl > ENV_CONTACT_G)
            if len(hit):
                bad = np.zeros(len(gl), bool)
                for i in hit:
                    bad[max(0, i - pad):i + pad + 1] = True
                contact += int(np.count_nonzero(bad & m))
                m &= ~bad
            if m.any():
                vs.append(v[m])
                gs.append(a[m])
                laps += 1
    if not vs:
        return None, None, 0, contact
    return np.concatenate(vs), np.concatenate(gs), laps, contact


def lateral_envelope(reductions: list, bin_kmh: float = ENV_BIN_KMH, pct: float = ENV_PCT,
                     min_samples: int = ENV_MIN_SAMPLES) -> dict | None:
    """{v_kmh [], g [], n [], lo_kmh [], hi_kmh [], raw_g [], pct, laps, samples}
    from the qualifying laps of `reductions` (ideal_state.FileReduction), or
    None when there is not one bin of min_samples."""
    # lateral only: an impact along or vertical to the car that does not raise
    # |G lat| above the grip level leaves |G lat| (the quantity binned here)
    # as it is, so only lateral impacts can inflate this envelope
    v, g, laps, contact = _samples(reductions, "gy", ("gy",))
    if v is None:
        return None
    env = envelope_from_samples(v, g, bin_kmh, pct, min_samples, laps=laps)
    if env is not None:
        env["contact_samples_dropped"] = contact
    return env


def yaw_envelope(reductions: list, bin_kmh: float = ENV_BIN_KMH, pct: float = ENV_PCT,
                 min_samples: int = ENV_MIN_SAMPLES) -> dict | None:
    """Spec R12: the same envelope of |Yaw Accel| (rad/s^2, the reductions'
    yawacc, smoothed 0.2 s): `g` holds rad/s^2 here. None when the channel is
    missing or all zero (a file without it)."""
    # every axis (review fix round 1): a longitudinal or vertical impact (a
    # nose-on hit, a kerb launch) spins the car without lateral g above the
    # grip level, but spikes the yaw acceleration binned here. gz is the
    # kinematic vertical g (~0 on flat ground, R1), so > 4 g is an impact too.
    v, a, laps, contact = _samples(reductions, "yawacc", ("gx", "gy", "gz"))
    if v is None or not np.any(a > 0):
        return None
    env = envelope_from_samples(v, a, bin_kmh, pct, min_samples, laps=laps)
    if env is not None:
        env["contact_samples_dropped"] = contact
        env["unit"] = "rad/s^2"
    return env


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

    _OWN = ("_car", "env", "_ev", "_eg", "ya_env", "_yv", "_yg", "has_yaw_cap")

    def __init__(self, car, env: dict | None, ya_env: dict | None = None):
        d = self.__dict__
        d["_car"] = car
        d["env"] = env
        d["_ev"] = None if env is None else np.asarray(env["v_kmh"], float) / 3.6
        d["_eg"] = None if env is None else np.asarray(env["g"], float)
        # R12: the yaw acceleration envelope (rad/s^2), read by
        # ideal_solver.corner_limit through has_yaw_cap / yaw_cap
        d["ya_env"] = ya_env
        d["_yv"] = None if ya_env is None else np.asarray(ya_env["v_kmh"], float) / 3.6
        d["_yg"] = None if ya_env is None else np.asarray(ya_env["g"], float)
        d["has_yaw_cap"] = ya_env is not None

    def __getattr__(self, k):
        # WHY the guard: during unpickling __dict__ is empty and a plain
        # getattr(self._car, k) would recurse forever
        if k.startswith("__") or k in self._OWN:
            raise AttributeError(k)
        return getattr(self.__dict__["_car"], k)

    def yaw_cap(self, v) -> np.ndarray:
        """ya_env(v) in rad/s^2 (inf without a yaw envelope)."""
        if self._yv is None:
            return np.full(np.shape(v), np.inf)
        return np.interp(v, self._yv, self._yg)

    def __getstate__(self):
        return dict(self.__dict__)

    def __setstate__(self, d):
        self.__dict__.update(d)

    def lat_cap(self, v) -> np.ndarray:
        """The lateral limit env(v) in g; ideal_solver._lat_ok applies it as
        |gy| <= min(A_f, A_r, env(v)) (lateral only: the longitudinal room
        sqrt(A_j^2 - gy^2) stays the tyres' own). inf without an envelope."""
        if self._ev is None:
            return np.full(np.shape(v), np.inf)
        return np.interp(v, self._ev, self._eg)

    def lateral_capacity(self, v, gx, gy, gz):
        """(min(A_f, env), min(A_r, env)): each axle's lateral capacity under the cap."""
        Af, Ar = self._car.axles(v, gx, gy, gz)
        e = self.lat_cap(v)
        return np.minimum(Af, e), np.minimum(Ar, e)

    def scaled(self, level: float) -> "CappedCar":
        return CappedCar(self._car.scaled(level), self.env, self.ya_env)


def uncapped(car):
    return car._car if isinstance(car, CappedCar) else car
