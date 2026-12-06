"""Validation gates of the optimal line's geometry (design 12/4/2026 §4 V-G,
§10 P0 V-C1, §11 R1), scored per lap. No I/O; the tool
`backend/tools/optimal_line.py --validate` runs them on the recordings.

V-C1: a lap's recorded world positions (Pos X / Pos Z) rebuilt from the
corridor as world_at(s, lat) with the lap's own Lap Dist s and lat; per lap
the RMS distance, per track median and p95 over the qualifying laps.

V-G: the lap's own line n through line_geometry.line_from_offsets, and the
KINEMATIC part of the demand (R1: G Force Lat / Vert are mLocalAccel / g)
against the recording at v > 20 m/s: ks v^2 / g vs G Force Lat (smoothed
0.3 s, like line_of) and kv v^2 / g vs G Force Vert (0.5 s). The lap's n is
its positions projected on the corridor (track_corridor.project_on_corridor,
smoothed POS_SMOOTH_S): the gate. The same score with n = its Path Lateral
(smoothed LAT_SMOOTH_S) is reported next to it (`xz` None in vg_lap).
WHY two: on 12/6/2026 the Path Lateral form failed on ~1/4 of the laps by
0.00-0.03 g while the trajectory's own curvature, and the corridor with the
projected n, matched G Force Lat to 0.03-0.07 g: the 5 Hz Path Lateral loses
the curvature of the line between its updates (retiming, cubic
interpolation, a median lag and a smoother centre path were tried; none
closed it). The geometry under test is the same in both.
"""
from __future__ import annotations

import math

import numpy as np

from .ideal_state import G, smooth
from .line_geometry import line_from_offsets
from .track_corridor import _centres, project_on_corridor, world_at

VC1_MEDIAN_MAX_M = 0.5
VC1_P95_MAX_M = 1.5
VG_LAT_RMS_MAX = 0.10
VG_BIAS_MAX = 0.02
VG_VERT_RMS_MAX = 0.10
VG_MIN_SPEED_MS = 20.0
# The lap's own lat before it becomes the line n.
# PREVIOUSLY 0.5 s (the design's §4 wording). Measured 12/6/2026: with the
# lap's EXACT offset (its positions projected on the corridor) the 0.5 s box
# alone gave 0.12-0.14 g lateral RMS against 0.03 g unsmoothed (COTA, Road
# Atlanta): it removes real line changes (turn-in, kerb use) of 20-30 m.
# Fix: one Path Lateral update period (5 Hz -> 0.2 s), which takes out the
# kinks of the linear interpolation between updates and little else; on one
# COTA lap 0.0 / 0.1 / 0.2 / 0.3 s gave 0.100 / 0.082 / 0.062 / 0.068 g.
LAT_SMOOTH_S = 0.2
# The projected positions are 100 Hz; 0.1 s takes out the last tick jitter
# (measured: 0.0 / 0.1 / 0.3 s gave 0.065 / 0.061 / 0.095 g on RA Ferrari L1).
POS_SMOOTH_S = 0.1
GY_SMOOTH_S = 0.3            # line_of: ks from gy over 15 samples at 50 Hz
GZ_SMOOTH_S = 0.5            # line_of: kv from gz over 25 samples
# WHY exclude the start/finish: a lap's lat at its start and at its end
# differ (the car is not on the same line twice), so n(s) is not periodic and
# the closed line gets a kink at s = 0 that the car never drove. Blending the
# last metres into the first value would replace the kink by a made-up
# curvature over the blend (0.5 m over 60 m is ~0.2 g at 60 m/s), so the
# rows within 40 m of the line are left out of the score instead.
WRAP_EXCLUDE_M = 40.0
# WHY slides are left out: G Force Lat is the acceleration along the CAR's
# left axis, the prediction is the one normal to the PATH. They agree while
# the body slip beta is small (error ~ sin(beta) x the longitudinal g); in a
# spin they do not (Sarthe Genesis 10/18 L1: rear slip ~50 deg, yaw 1.4 rad/s
# while the path barely turned, recorded -1.0 g against the trajectory's own
# +0.0 g; that lap's trajectory curvature alone scored 0.18 g). Samples where
# the mean |rear slip angle| exceeds SLIDE_MAX_DEG, +-SLIDE_MARGIN_S, are not
# scored and counted in "slide_samples". Files without Slip Angle: no mask.
SLIDE_MAX_DEG = 10.0
SLIDE_MARGIN_S = 0.5


# WHY: the first v4 recordings (e.g. Road Atlanta Akkodis 9/26 06:11, the
# underscore file name) stamped rows with scoring time mCurrentET (~5 Hz,
# HANDOFF §3): 95 % of the GPS Time steps are 0, so the 100 Hz positions sit
# on the wrong times and neither the lap's line nor its speed can be put
# together (V-C1 4.0 m along the track; V-G with the projected positions
# 0.54-0.62 g). Their laps are printed but not counted (a data limit).
LEGACY_CLOCK_ZERO_STEP_SHARE = 0.5


def clock_quantised(gps_time) -> bool:
    """True when most steps of the file's GPS Time are 0 (see above)."""
    t = np.asarray(gps_time, float)
    t = t[np.isfinite(t)]
    if len(t) < 3:
        return False
    return bool(np.mean(np.diff(t) == 0) > LEGACY_CLOCK_ZERO_STEP_SHARE)


def _hz(t) -> float:
    return 1.0 / float(np.median(np.diff(np.asarray(t, float))))


def vc1_lap_rms(cor: dict, samples: dict) -> float | None:
    """RMS (m) of world_at(cor, s, lat) against the recorded positions of one
    lap's track_corridor.corridor_samples. None without samples."""
    s, lat = np.asarray(samples["s"], float), np.asarray(samples["lat"], float)
    if len(s) == 0:
        return None
    x, z = world_at(cor, s, lat)
    return float(np.sqrt(np.mean((x - samples["x"]) ** 2 + (z - samples["z"]) ** 2)))


def track_vc1(rms: list[float]) -> dict:
    a = np.asarray([r for r in rms if r is not None and math.isfinite(r)], float)
    if len(a) == 0:
        return {"laps": 0, "median": None, "p95": None, "pass": False}
    med, p95 = float(np.median(a)), float(np.percentile(a, 95))
    return {"laps": int(len(a)), "median": med, "p95": p95,
            "pass": bool(med <= VC1_MEDIAN_MAX_M and p95 <= VC1_P95_MAX_M)}


def lap_line_offsets(cor: dict, t, lap_dist_raw, lat, smooth_s: float | None = None) -> np.ndarray:
    """The lap's own lat (+ right, already signed) on the corridor rows:
    smoothed smooth_s (default LAT_SMOOTH_S) in time, then by Lap Dist (one
    lap, unwrapped: the first rows still reading the previous lap's end are
    dropped)."""
    smooth_s = LAT_SMOOTH_S if smooth_s is None else float(smooth_s)
    from .ideal_solver import unwrap_lap_dist
    L = float(cor["length_m"])
    t = np.asarray(t, float)
    ld = np.asarray(lap_dist_raw, float)
    lat = np.asarray(lat, float)
    ok = np.isfinite(ld) & np.isfinite(lat)
    ldu = unwrap_lap_dist(ld[ok], L)
    lat_s = smooth(lat[ok], max(1, int(round(smooth_s * _hz(t)))))
    adv = np.concatenate([[True], np.diff(ldu) > 0])
    keep = adv & (ldu >= 0) & (ldu < L)
    rows = _centres(cor)
    return np.interp(rows, ldu[keep], lat_s[keep], period=L)


def slide_mask(t, rear_slip_rad) -> np.ndarray | None:
    """True where the car slides (see SLIDE_MAX_DEG): rear_slip_rad = the
    rear wheels' slip angles (rad), one array each, or None."""
    if not rear_slip_rad:
        return None
    a = np.nanmean(np.abs(np.vstack([np.asarray(r, float) for r in rear_slip_rad])), axis=0)
    bad = np.nan_to_num(a) > math.radians(SLIDE_MAX_DEG)
    h = int(round(SLIDE_MARGIN_S * _hz(t)))
    if h > 0 and bad.any():
        bad = np.convolve(bad.astype(float), np.ones(2 * h + 1), mode="same") > 0
    return bad


def vg_lap(cor: dict, topo: dict | None, t, v, lap_dist_raw, lat, gy, gz=None,
           rear_slip_rad=None, xz=None) -> dict:
    """V-G of one lap. t (s), v (m/s), lap_dist_raw (the game's Lap Dist),
    lat (+ right, signed with the corridor's lateral sign), gy / gz the
    recorded G Force Lat / Vert (gz None: no vertical score), rear_slip_rad
    the rear wheels' Slip Angle arrays (slides are not scored; None: all
    scored), xz = (Pos X, Pos Z): the line n (and s) from the positions
    projected on the corridor instead of lat (the gate, see module doc).
    Returns the errors predicted - recorded: lat_rms, lat_bias, vert_rms (g),
    samples, slide_samples, wrap_samples (fast samples within WRAP_EXCLUDE_M
    of the line, not scored), and pass flags."""
    L = float(cor["length_m"])
    t, v = np.asarray(t, float), np.asarray(v, float)
    hz = _hz(t)
    if xz is not None:
        lap_dist_raw, lat = project_on_corridor(cor, lap_dist_raw, xz[0], xz[1])
        n = lap_line_offsets(cor, t, lap_dist_raw, lat, POS_SMOOTH_S)
    else:
        n = lap_line_offsets(cor, t, lap_dist_raw, lat)
    ln = line_from_offsets(cor, topo, n)
    s = np.mod(np.asarray(lap_dist_raw, float), L)
    at = lambda key: np.interp(s, ln["lap_dist"], ln[key], period=L)    # noqa: E731
    v2g = v * v / G
    pred_y, pred_z = at("ks") * v2g, at("kv") * v2g
    rec_y = smooth(np.nan_to_num(np.asarray(gy, float)), max(1, int(round(GY_SMOOTH_S * hz))))
    d0 = np.minimum(s, L - s)
    fast = np.isfinite(s) & (v > VG_MIN_SPEED_MS)
    n_wrap = int((fast & ~(d0 > WRAP_EXCLUDE_M)).sum())
    m = fast & (d0 > WRAP_EXCLUDE_M)
    sl = slide_mask(t, rear_slip_rad)
    n_slide = 0
    if sl is not None:
        n_slide = int((m & sl).sum())
        m &= ~sl
    out = {"samples": int(m.sum()), "slide_samples": n_slide, "wrap_samples": n_wrap,
           "lat_rms": None, "lat_bias": None, "vert_rms": None}
    if m.sum() < 10:
        out.update(pass_lat=False, pass_vert=False, ok=False)
        return out
    ey = pred_y[m] - rec_y[m]
    out["lat_rms"] = float(np.sqrt(np.mean(ey ** 2)))
    out["lat_bias"] = float(np.mean(ey))
    out["pass_lat"] = bool(out["lat_rms"] <= VG_LAT_RMS_MAX and abs(out["lat_bias"]) <= VG_BIAS_MAX)
    if gz is not None:
        rec_z = smooth(np.nan_to_num(np.asarray(gz, float)), max(1, int(round(GZ_SMOOTH_S * hz))))
        ez = pred_z[m] - rec_z[m]
        out["vert_rms"] = float(np.sqrt(np.mean(ez ** 2)))
        out["pass_vert"] = bool(out["vert_rms"] <= VG_VERT_RMS_MAX)
    else:
        out["pass_vert"] = None
    out["ok"] = bool(out["pass_lat"] and out["pass_vert"] is not False)
    return out
