"""Slip angles and body slip held to what the car has shown (stage-2 spec
2026-12-11 §3.4, user decision U3), built like grip_envelope (R11).

WHY: spike S2 without these caps drove the model car at 15 deg front slip and
10 deg body slip on Road Atlanta T5, angles the car never showed (|alpha_f|
p99.5 6.1-6.5 deg, |beta| 4.1 deg on the Porsche's laps).

- alpha_env_j(v): p99.5 of |axle mean slip angle| (the recorder's Slip Angle,
  mean of the axle's two wheels, smoothed 0.2 s like ideal_state.State.alpha)
  per 10 km/h bin, front and rear.
- beta_env(v): the same of |body slip| = |atan(vy / vx)| from Local Vel
  (vehicle_dynamics.body_slip_from_local_vel_deg's convention).
Over the qualifying laps of the fit group (survey and pit laps are not
qualifying); collision samples (|G| > 4 g on any axis, +-0.5 s) out; sparse
bins merged, 3-point median, ends held, no invented rise: all of it
grip_envelope.envelope_from_samples. Values are in DEGREES under the key "g"
(as the yaw envelope keeps rad/s^2 there), so grip_envelope.env_at reads them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import grip_envelope as GE

SMOOTH_S = 0.2                      # = ideal_state.SMOOTH_N at 50 Hz
KEYS = ("alpha_f", "alpha_r", "beta")
SLIDE_DEG = 10.0                    # = line_validate.SLIDE_MAX_DEG: a slide episode for the contact rule


def _smooth(a, n):
    if n <= 1:
        return np.asarray(a, float)
    h = n // 2
    return np.convolve(np.pad(np.asarray(a, float), (h, n - 1 - h), mode="edge"), np.ones(n) / n, mode="valid")


def lap_samples(lap) -> dict | None:
    """{v (m/s), alpha_f, alpha_r, beta (deg, signed), gx, gy, gz, hz} of one lap
    (telemetry.LapTelemetry loaded with car_identify.ensure_channels()); None
    without Slip Angle. beta None without Local Vel."""
    ch = lap.channels
    t = np.asarray(lap.time_s, float)
    hz = 1.0 / float(np.median(np.diff(t))) if len(t) > 2 else 100.0
    k = max(1, int(round(SMOOTH_S * hz)))
    ks = [f"Slip Angle {w}" for w in ("FL", "FR", "RL", "RR")]
    if not all(x in ch for x in ks) or "Ground Speed" not in ch:
        return None
    sl = np.vstack([np.nan_to_num(np.asarray(ch[x], float)) for x in ks])
    if not np.any(sl):
        return None
    out = {"v": np.asarray(ch["Ground Speed"], float) / 3.6, "hz": hz,
           "alpha_f": np.degrees(_smooth((sl[0] + sl[1]) / 2, k)),
           "alpha_r": np.degrees(_smooth((sl[2] + sl[3]) / 2, k)), "beta": None}
    if "Local Vel X" in ch and "Local Vel Z" in ch:
        vy, vx = np.asarray(ch["Local Vel X"], float), -np.asarray(ch["Local Vel Z"], float)
        b = np.degrees(np.arctan2(vy, np.maximum(vx, 1e-3)))
        out["beta"] = _smooth(np.nan_to_num(b), k)
    for key, name in (("gx", "G Force Long"), ("gy", "G Force Lat"), ("gz", "G Force Vert")):
        out[key] = np.nan_to_num(np.asarray(ch[name], float)) if name in ch else None
    return out


def _with_contact_slides(bad: np.ndarray, s: dict, n: int, pad: int) -> np.ndarray:
    """`bad` grown over every slide episode (any of |alpha_f|, |alpha_r|,
    |beta| > SLIDE_DEG) that touches a contact window, + pad after it.
    WHY: Road Atlanta 10/27 L7 hits something (13.6 g, grip_envelope's note)
    and then spins for 3.5 s (rear slip up to 46 deg) after the +-0.5 s
    contact window ends; those samples read 24 deg rear slip / 25 deg body
    slip as the p99.5 of the 85-115 km/h bins (few slow samples there).
    PREVIOUSLY only the contact window was left out. Fix: the hit's
    consequence lasts as long as the car slides. A slide WITHOUT contact
    stays in (the car showed it)."""
    sl = np.zeros(n, bool)
    for key in KEYS:
        x = s.get(key)
        if x is not None and len(x) >= n:
            sl |= np.abs(np.asarray(x, float)[:n]) > SLIDE_DEG
    if not sl.any():
        return bad
    out = bad.copy()
    # contiguous slide runs
    d = np.diff(np.concatenate([[0], sl.astype(int), [0]]))
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if bad[max(0, a - 1):min(n, b + 1)].any():
            out[max(0, a - pad):min(n, b + pad)] = True
    return out


def _pooled(samples: list, key: str) -> tuple:
    vs, xs, laps, contact = [], [], 0, 0
    for s in samples or []:
        val = None if s is None else s.get(key)
        if val is None:
            continue
        v = np.asarray(s["v"], float) * 3.6
        n = min(len(v), len(val))
        v, a = v[:n], np.abs(np.asarray(val, float)[:n])
        gl = np.zeros(n)
        for ax in ("gx", "gy", "gz"):
            g = s.get(ax)
            if g is not None and len(g) >= n:
                gl = np.maximum(gl, np.abs(np.asarray(g, float)[:n]))
        m = np.isfinite(v) & np.isfinite(a) & (v >= GE.ENV_MIN_KMH)
        hit = np.flatnonzero(gl > GE.ENV_CONTACT_G)
        if len(hit):
            pad = int(round(GE.ENV_CONTACT_PAD_S * float(s.get("hz", 100.0))))
            bad = np.zeros(n, bool)
            for i in hit:
                bad[max(0, i - pad):i + pad + 1] = True
            bad = _with_contact_slides(bad, s, n, pad)
            contact += int(np.count_nonzero(bad & m))
            m &= ~bad
        if m.any():
            vs.append(v[m]); xs.append(a[m]); laps += 1
    if not vs:
        return None, None, 0, contact
    return np.concatenate(vs), np.concatenate(xs), laps, contact


def slip_envelopes(samples: list, bin_kmh: float = GE.ENV_BIN_KMH, pct: float = GE.ENV_PCT,
                   min_samples: int = GE.ENV_MIN_SAMPLES) -> dict:
    """{alpha_f, alpha_r, beta}: each an envelope dict (grip_envelope's shape,
    degrees under "g", unit "deg") or None without data."""
    out = {}
    for key in KEYS:
        v, a, laps, contact = _pooled(samples, key)
        env = None if v is None else GE.envelope_from_samples(v, a, bin_kmh, pct, min_samples, laps=laps)
        if env is not None:
            env["contact_samples_dropped"] = contact
            env["unit"] = "deg"
        out[key] = env
    return out


def env_rad(env: dict | None, v_ms) -> np.ndarray:
    """The envelope at speeds v (m/s) in radians (inf without an envelope)."""
    if env is None:
        return np.full(np.shape(v_ms), np.inf)
    return np.radians(GE.env_at(env, v_ms))


def group_samples(store, path, log=None) -> list:
    """lap_samples of the qualifying laps of every file of `path`'s fit group
    (the files ideal_store fits the car from, as grip_envelope's reductions)."""
    from . import car_identify as CI
    from . import optimal_line_file as OF
    from .ideal_store import Refusal
    CI.ensure_channels()
    g = store.group_for(path)
    paths = [Path(path)] if isinstance(g, Refusal) else [Path(p) for p in g.paths]
    out = []
    for p in paths:
        try:
            _, qual = OF.file_laps(p)
        except Exception as e:                       # one unreadable file must not stop the group
            if log:
                log(f"[slip-envelope] {p.name}: skipped ({type(e).__name__}: {e})")
            continue
        out.extend(s for s in (lap_samples(l) for l in qual) if s is not None)
    return out


def describe(env: dict | None) -> str:
    if env is None:
        return "none"
    return " ".join(f"{v:.0f}:{g:.2f}" for v, g in zip(env["v_kmh"], env["g"]))
