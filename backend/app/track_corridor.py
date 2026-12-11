"""
Track corridor per layout (optimal line design 12/4/2026, §3): the centre
path in world metres, the left/right half-widths of the track, and the
usable bounds for the car centre, with which parts of them are measured.

Inputs are the recordings' own scoring channels: `Path Lateral` (the car's
offset from the game's centre path) and `Track Edge` (the half-width of the
track on the side the car is on), both 5 Hz values on the 10 Hz gate, plus
the 100 Hz world position `Pos X` / `Pos Z`. Centre sample = pos - lat * r,
r the right-of-travel unit normal. Rows every ROW_STEP_M of the game's Lap
Dist, periodic in the layout length, like the topography (track_topography).

Conventions: `lat = lateral_sign * Path Lateral`, + = right of travel (the
topography's sign). In world x/z the right normal is
`normal_sign * (dz, -dx) / |.|` for a travel direction (dx, dz); which sign is
right is not documented by the game and is detected from data
(detect_normal_sign).

Files come from the same list as the topography (`topography_files`); laps
pass the same filters (complete, MIN_LAP_S..MAX_LAP_S, not a pit lap) and are
grouped into layouts by length (`_group_by_length`). Survey laps (spec §3.5)
feed the centre and the edges but not `driven_side`.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d

from .track_topography import (MAX_LAP_S, MIN_LAP_S, MIN_SPEED_MS, WHEELS,
                               _group_by_length, _lap_length_m, _periodic_fill,
                               _read_pit_laps, _row_centres, detect_lateral_sign,
                               pick_layout, slug_for_track, topography_path)

CORRIDOR_SCHEMA = 1
ROW_STEP_M = 2.0
# WHY 100 Hz: Pos X / Pos Z are recorded at 100 Hz, so the grid holds every
# recorded position. The 10 Hz scoring channels are interpolated in time onto
# it by load_telemetry_file (Lap Dist / Path Lateral after dropping their held
# repeats, telemetry.held_rows), as /trackmap does with dehold.
CORRIDOR_GRID_HZ = 100.0

MIN_EDGE_SAMPLES = 5             # spec §3.2: per row and side
EDGE_UNSTABLE_M = 0.5            # spec §3.2: per-file medians spread
MIN_FILE_EDGE_SAMPLES = 2        # a file's median of a row/side needs this many
KERB_ALLOW_M = 0.8               # spec §3.3
KERB_KIND = 5
KERB_SEARCH_M = 2.0              # kerb paint up to this far outside the edge
KERB_INSIDE_M = 0.5              # ... and from this far inside it (one paint cell)
TRACK_SURFACES = (0, 1, 5, 6)    # dry, wet, kerb, special (R3); 2/3/4 grass/dirt/gravel
DRIVEN_PCT_NO_SURFACE = 98.0     # R3: files without Surface Type
DRIVEN_MARGIN_M = 0.5            # R10: usable bound = min(edge bound, reach + this)
MIN_SIGN_RATIO = 2.0             # spec §3.1: refuse below
SIGN_MIN_LAT_RANGE_M = 0.5       # a row tells the sign only if its lats differ this much
SIGN_SPREAD_FLOOR_M = 1e-3
SMOOTH_ROWS = 2.0                # Gaussian sigma along s, rows
VEL_SMOOTH_S = 0.1               # velocity smoothing for the per-sample normal
TE_CROSS_WINDOW_S = 0.1          # one 10 Hz step either side of a Track Edge sign flip
RETIME_MIN_SPEED_MS = 10.0       # below this the position says little about the time
WINDOW_SHIFT_UPDATES = 12        # +-12 scoring updates (~5 s) for the local lag (retime_lap)
WINDOW_SHIFT_MIN_S = 0.005       # half a physics tick: smaller excursions are noise
# Cap on the window shift, from the data (12/6/2026 rebuild, cap off): the
# steady leads on clean laps were 13-35 ms (Road Atlanta hf1: Manthey 10/26
# p90 0.017-0.019 s, Ferrari 10/18 p90 0.030 s, max 0.035 s; Imola p99
# 0.017 s). Larger "shifts" came from a few disturbed laps (0.06-0.5 s, lam
# spread over 0.2 s+) and from offs and spins where Lap Dist and positions
# disagree by seconds (|lam| up to 18 s; 374 of Sarthe's 413 shifted updates
# were >= 1 s). 0.05 s keeps every steady lead with ~1.5x margin; what the
# cap holds back is counted (timing.capped).
WINDOW_SHIFT_MAX_S = 0.05
# A sample whose centre point lies this far across the pass-1 centre path is
# left out of the pass-2 centre (an off, a spin: see build_layout_corridor).
CENTRE_OUTLIER_CROSS_M = 1.5
CENTRE_OUTLIER_ALONG_M = 6.0


class CorridorRefused(Exception):
    """The layout's corridor cannot be built honestly (e.g. the handedness of
    "right" in world x/z cannot be told from the data)."""


# ── Samples ──────────────────────────────────────────────────────────────────

def _empty_samples(lateral_sign: int) -> dict:
    z = np.zeros(0)
    return {"s": z, "lat": z, "x": z, "z": z, "rx": z, "rz": z, "te_abs": z,
            "surf_left_ok": np.zeros(0, bool), "surf_right_ok": np.zeros(0, bool),
            "has_surface": False, "lateral_sign": int(lateral_sign)}


def corridor_samples(lap, lateral_sign: int) -> dict:
    """Per-sample inputs of one lap: s (the game's Lap Dist), lat (+ right),
    world x, z, the candidate right normal (rx, rz) = (vz, -vx)/|v| from the
    smoothed world velocity (its true sign is applied by the caller), |Track
    Edge| (NaN where unknown) and whether the two wheels on each side are on
    track surface. Moving samples only, Lap Dist advancing (like lap_probes).
    """
    ch = lap.channels
    raw = getattr(lap, "lap_dist_raw", None)
    ld = raw if raw is not None else ch.get("Lap Dist")
    px, pz, pl = ch.get("Pos X"), ch.get("Pos Z"), ch.get("Path Lateral")
    t = np.asarray(lap.time_s, dtype=float)
    n = len(t)
    if (ld is None or px is None or pz is None or pl is None or n < 3
            or not all(len(a) == n for a in (ld, px, pz, pl))):
        return _empty_samples(lateral_sign)
    ld, px, pz, pl = (np.asarray(a, dtype=float) for a in (ld, px, pz, pl))
    hz = 1.0 / float(np.median(np.diff(t)))

    sig = max(1.0, VEL_SMOOTH_S * hz)
    vx = gaussian_filter1d(np.gradient(px, t), sig, mode="nearest")
    vz = gaussian_filter1d(np.gradient(pz, t), sig, mode="nearest")
    vn = np.hypot(vx, vz)
    with np.errstate(invalid="ignore", divide="ignore"):
        rx, rz = vz / vn, -vx / vn

    gs = ch.get("Ground Speed")
    speed = np.asarray(gs, float) / 3.6 if gs is not None and len(gs) == n else vn

    te = ch.get("Track Edge")
    if te is not None and len(te) == n:
        te = np.asarray(te, dtype=float)
        te_abs = np.abs(te)
        # WHY: Track Edge carries Path Lateral's sign and telemetry
        # interpolates it signed, so between a +w and a -w row it passes
        # through ~0 (main.py takes abs BEFORE interpolating for the same
        # reason). Samples within one 10 Hz step of a sign flip are dropped.
        sg = np.sign(np.nan_to_num(te))
        win = 2 * max(1, int(round(TE_CROSS_WINDOW_S * hz))) + 1
        flip = minimum_filter1d(sg, win, mode="nearest") != maximum_filter1d(sg, win, mode="nearest")
        te_abs[flip | (te_abs <= 0)] = np.nan
    else:
        te_abs = np.full(n, np.nan)

    st = {w: ch.get(f"Surface Type {w}") for w in WHEELS}
    has_surface = all(v is not None and len(v) == n for v in st.values())
    if has_surface:
        ok = {w: np.isin(np.round(np.nan_to_num(np.asarray(v, float))).astype(int),
                         TRACK_SURFACES) for w, v in st.items()}
        left_ok, right_ok = ok["FL"] & ok["RL"], ok["FR"] & ok["RR"]
    else:
        left_ok = right_ok = np.ones(n, dtype=bool)

    advancing = np.diff(ld, prepend=np.inf) > 0
    keep = (np.isfinite(ld) & np.isfinite(pl) & np.isfinite(px) & np.isfinite(pz)
            & np.isfinite(rx) & np.isfinite(rz) & (speed > MIN_SPEED_MS) & advancing)
    lat = int(lateral_sign) * pl
    return {"s": ld[keep], "lat": lat[keep], "x": px[keep], "z": pz[keep],
            "rx": rx[keep], "rz": rz[keep], "te_abs": te_abs[keep],
            "surf_left_ok": left_ok[keep], "surf_right_ok": right_ok[keep],
            "has_surface": bool(has_surface), "lateral_sign": int(lateral_sign)}


# ── Scoring timing (Lap Dist / Path Lateral against the 100 Hz positions) ───
# WHY: Lap Dist and Path Lateral are the game's 5 Hz scoring values on the
# recorder's 10 Hz gate. A value is stamped with the time of the first gate
# row that shows it, so it is 0..0.1 s late (the window from the last row
# still showing the old value to the first row with the new one). Measured on
# the 12/6/2026 rebuild against the 100 Hz positions: hf1 files a constant lag
# per stretch of session (-50..+60 ms against the corridor; it changes where
# the gate re-anchors after skipped ticks), v4 files +-50 ms from update to
# update. At 50-80 m/s that is 2-4 m along the track: V-C1 failed on 6 of 8
# tracks and the corridor's centre was a blend of shifted laps.
# Fix (Task 5): place every update inside its window where the positions put
# it (retime_lap), with the window as a hard limit.

def scoring_updates(path) -> dict | None:
    """The scoring updates of one recording: per update the window (lo, hi]
    in game time it happened in, the Lap Dist (session-unwrapped, `ldu`) and
    the wrap offset the unwrap added (`wrap`), Path Lateral (`pl`, or None),
    and each lap's start time (`starts`: lap number -> game time). None for a
    file without Lap Dist rows on the 10 Hz axis (native exports, v1)."""
    import duckdb
    from . import telemetry as T
    con = duckdb.connect(str(path), read_only=True)
    try:
        tf, ts = T.session_time_axes(con)
        if tf is None or ts is None:
            return None
        try:
            ld = np.array(con.execute('SELECT value FROM "Lap Dist" ORDER BY rowid').fetchall(),
                          float).ravel()
        except duckdb.CatalogException:
            return None
        try:
            pl = np.array(con.execute('SELECT value FROM "Path Lateral" ORDER BY rowid').fetchall(),
                          float).ravel()
        except duckdb.CatalogException:
            pl = None
        try:
            gs = np.array(con.execute('SELECT value FROM "Ground Speed" ORDER BY rowid').fetchall(),
                          float).ravel()
        except duckdb.CatalogException:
            gs = None
        bounds = T._get_lap_boundaries(con)
    finally:
        con.close()
    if len(ld) != len(ts) or len(ld) < 3:
        return None
    if pl is not None and len(pl) != len(ts):
        pl = None
    sp = np.interp(ts, tf, gs) if gs is not None and len(gs) == len(tf) else None
    keep = ~T.held_rows(ld, sp)
    idx = np.flatnonzero(keep)
    lo = ts[np.maximum(idx - 1, 0)]                  # row 0: a zero-width window
    # wraps: how many times Lap Dist fell back to ~0 up to the row. The value
    # on one scale is ld + L * wraps with the layout's L (_ldu).
    # WHY not telemetry's unwrap: it holds the signal flat across the wrap
    # row (the crossing update then repeats the previous value, and nothing
    # can say when the car reached it).
    fin = np.isfinite(ld)
    half = 0.5 * float(np.nanmax(ld)) if fin.any() else 0.0
    drop = np.concatenate([[False], np.diff(np.where(fin, ld, 0.0)) < -half])
    wraps = np.cumsum(drop)
    return {"hi": ts[idx], "lo": lo, "ld": ld[idx], "wraps": wraps[idx].astype(float),
            "pl": None if pl is None else pl[idx],
            "starts": {int(n): float(a) for n, a, _ in bounds}}


def _ldu(upd: dict, L: float) -> np.ndarray:
    return upd["ld"] + float(L) * upd["wraps"]


def _lap_window(upd: dict, lap) -> tuple[np.ndarray, np.ndarray] | None:
    """(absolute grid times of the lap, update indices covering it +-1 s)."""
    start = upd["starts"].get(int(lap.lap_number))
    if start is None:
        return None
    T = start + np.asarray(lap.time_s, float)
    k = np.flatnonzero((upd["hi"] >= T[0] - 1.0) & (upd["hi"] <= T[-1] + 1.0))
    return (T, k) if len(k) >= 3 else None


def update_lags(lap, upd: dict, layout: dict, lateral_sign: int) -> dict | None:
    """For the updates within this lap: lam = hi - (the time the car's
    position reached the update's Lap Dist on the corridor). The along-track
    error of world_at(Lap Dist, lat) against Pos X/Z, added to the lap's Lap
    Dist, is the Lap Dist of the position (to first order); lam is where that
    crosses the update's value. {k (update indices), lam (s; NaN where the
    car was too slow or the value is not reached), w (hi - lo)}."""
    win = _lap_window(upd, lap)
    ch = lap.channels
    if win is None or lap.lap_dist_raw is None or "Pos X" not in ch or "Path Lateral" not in ch:
        return None
    T, k = win
    L = float(layout["length_m"])
    hi, ldu, wrap = upd["hi"], _ldu(upd, L), L * upd["wraps"]
    # the lap's Lap Dist on the session-unwrapped scale, from the update rows
    ldu_g = np.interp(T, hi, ldu)
    wrap_g = wrap[np.clip(np.searchsorted(hi, T, side="right") - 1, 0, len(hi) - 1)]
    raw = ldu_g - wrap_g
    lat = int(lateral_sign) * np.asarray(ch["Path Lateral"], float)
    px, pz = np.asarray(ch["Pos X"], float), np.asarray(ch["Pos Z"], float)
    _, _, hx, hz = centre_at(layout, raw)
    wx, wz = world_at(layout, raw, lat)
    s_pos = ldu_g + np.nan_to_num((px - wx) * hx + (pz - wz) * hz)
    v = np.hypot(np.gradient(px, T), np.gradient(pz, T))
    ok = np.isfinite(s_pos) & (v > RETIME_MIN_SPEED_MS)
    lam = np.full(len(k), np.nan)
    if ok.sum() >= 3:
        sm = np.maximum.accumulate(s_pos[ok])           # monotonic for the inverse
        tt = T[ok]
        target = ldu[k]
        inside = (target >= sm[0]) & (target <= sm[-1])
        # the slow parts must not count: an update reached where v is low
        t_solve = np.interp(target, sm, tt)
        vs = np.interp(t_solve, T, v)
        good = inside & (vs > RETIME_MIN_SPEED_MS)
        lam[good] = hi[k][good] - t_solve[good]
    return {"k": k, "lam": lam, "w": hi[k] - upd["lo"][k], "L": L}


def _rolling_median(a: np.ndarray, ok: np.ndarray, half: int) -> np.ndarray:
    """Median of a[ok] over the updates i-half..i+half (the lap's median
    where that window has no ok value)."""
    out = np.empty(len(a))
    whole = float(np.median(a[ok])) if ok.any() else 0.0
    for i in range(len(a)):
        lo, hi = max(0, i - half), min(len(a), i + half + 1)
        sel = a[lo:hi][ok[lo:hi]]
        out[i] = float(np.median(sel)) if len(sel) else whole
    return out


def retime_lap(lap, upd: dict, lags: dict, anchor_s: float = 0.0,
               stats: dict | None = None, allow_shift: bool = True) -> float:
    """Rewrite the lap's Lap Dist (lap_dist_raw and channels['Lap Dist']) and
    Path Lateral with every update at hi - lag, lag = lam + anchor_s clipped
    to its window [0, w) (moved by the local median lag where that lies
    outside it, see below); updates without lam take the lap's median lag.
    Returns the share of updates whose lag was clipped by > 10 ms (positions
    and the window disagree). stats (a dict, accumulated over calls): updates,
    shifted (window moved), capped (shift hit WINDOW_SHIFT_MAX_S), abs_shift
    (|shift| s of each moved update). allow_shift=False: the plain [0, w)
    window (the validate tool's comparison of what the shift adds)."""
    win = _lap_window(upd, lap)
    if win is None or lags is None:
        return 0.0
    T, _ = win
    k, w = lags["k"], lags["w"]
    lag = lags["lam"] + float(anchor_s)
    fin = np.isfinite(lag)
    fill = float(np.median(lag[fin])) if fin.any() else float(np.median(w)) / 2.0
    lag = np.where(fin, lag, fill)
    hi_room = np.maximum(w - 1e-4, 0.0)
    # PREVIOUSLY the window [0, w) was a hard limit for every update. On some
    # hf1 files (Road Atlanta Ferrari 10/18, Manthey 10/26) the scoring value
    # sits a steady 15-31 ms AHEAD of the positions (lam p10..p90 within
    # 20 ms, all below 0; the same files agree with the corridor at the line,
    # crossing_lag ~0): every update was clipped to 0, the lap kept a -1.7 m
    # along-track offset and V-C1 read 1.82 m. Fix: the window moves by the
    # part of the LOCAL median lag (WINDOW_SHIFT_UPDATES either side) that
    # lies outside it; a lap whose lags sit inside the window (every v4 lap)
    # keeps [0, w) exactly, and single updates still cannot leave it.
    med = _rolling_median(lag, fin, WINDOW_SHIFT_UPDATES)
    shift = med - np.clip(med, 0.0, hi_room)
    # WHY a dead band of WINDOW_SHIFT_MIN_S (5 ms): lags that far outside the
    # window are timing resolution (the crossing anchor itself is measured to
    # a few ms: -2.5 ms on the exact synthetic ring), not a lead. Without it
    # that noise moved every update of the ring 0.1 m and an edge row lost
    # a sample (test_survey_used_for_edges_not_driven_side). 10 ms was tried:
    # it clipped real leads too (Road Atlanta V-C1 median 0.25 -> 0.36 m,
    # COTA p95 0.26 -> 0.40 m); 5 ms keeps them (0.25, 0.26).
    shift = np.where(np.abs(shift) > WINDOW_SHIFT_MIN_S, shift, 0.0)
    if not allow_shift:
        shift = np.zeros_like(shift)
    # The shift is capped at WINDOW_SHIFT_MAX_S (see there); a capped update
    # is counted: the positions want more than the cap allows.
    capped = np.abs(shift) > WINDOW_SHIFT_MAX_S
    shift = np.clip(shift, -WINDOW_SHIFT_MAX_S, WINDOW_SHIFT_MAX_S)
    if stats is not None:
        moved = np.abs(shift) > 0
        stats["updates"] = stats.get("updates", 0) + int(len(shift))
        stats["shifted"] = stats.get("shifted", 0) + int(moved.sum())
        stats["capped"] = stats.get("capped", 0) + int(capped.sum())
        stats.setdefault("abs_shift", []).extend(np.abs(shift[moved]).tolist())
    lo_b, hi_b = shift, hi_room + shift
    clipped = (lag < lo_b - 0.01) | (lag > hi_b + 0.01)
    lag = np.clip(lag, lo_b, hi_b)
    # updates outside the lap keep their row times: the lap's ends interpolate
    # toward them like the loader did
    t_u = upd["hi"].copy()
    t_u[k] = upd["hi"][k] - lag
    t_u = np.maximum.accumulate(t_u)
    L = float(lags["L"])
    ldu_g = np.interp(T, t_u, _ldu(upd, L))
    wrap_g = (L * upd["wraps"])[np.clip(np.searchsorted(t_u, T, side="right") - 1, 0, len(t_u) - 1)]
    lap.lap_dist_raw = ldu_g - wrap_g
    lap.channels["Lap Dist"] = ldu_g - ldu_g[0]
    if upd["pl"] is not None:
        lap.channels["Path Lateral"] = np.interp(T, t_u, upd["pl"])
    return float(np.mean(clipped[fin])) if fin.any() else 0.0


def crossing_lag(lap, layout: dict, lateral_sign: int) -> float | None:
    """The corridor's own lag at the start/finish line, from one lap: the
    lap starts at its crossing, where the true Lap Dist is 0. If the corridor
    was built from Lap Dist values stamped lam late, its s = 0 point lies
    v * lam beyond where the car is at the crossing, so lam = -(along error
    of the car against world_at(0, lat)) / v. None below 20 m/s or without
    positions.
    WHY only recorder.py (hf) files: they stamp the crossing at the physics
    tick where mLapNumber changes (<= 10 ms late, taken as 0); the v4 recorder
    stamped it with scoring time (5 Hz)."""
    ch = lap.channels
    if "Pos X" not in ch or "Path Lateral" not in ch or "Ground Speed" not in ch:
        return None
    if " hf" not in str((lap.meta or {}).get("RecordedBy", "")):
        return None
    v0 = float(ch["Ground Speed"][0]) / 3.6
    if not math.isfinite(v0) or v0 < 20.0:
        return None
    lat0 = int(lateral_sign) * float(ch["Path Lateral"][0])
    _, _, hx, hz = centre_at(layout, 0.0)
    wx, wz = world_at(layout, 0.0, lat0)
    e = (float(ch["Pos X"][0]) - float(wx)) * float(hx) + (float(ch["Pos Z"][0]) - float(wz)) * float(hz)
    return -e / v0


def retime_anchor(all_lags: list[dict], crossings: list[float] | None = None) -> float:
    """The pass-1 corridor's own lag. With crossings (crossing_lag of the hf
    laps) their median: the line is the one place where the true Lap Dist is
    known at a known time.
    Fallback (v4-only tracks): the true lags are uniform over each update's
    window when pooled over updates whose window phase varies (the v4
    recorder's does), so median(lam) = median(w) / 2 - corridor lag.
    PREVIOUSLY (first try, 12/6/2026) the fallback was the only anchor: on
    the synthetic ring, whose values are exact at their rows (lag 0), it
    shifted the corridor 50 ms (2 m) and V-C1 failed there."""
    c = [x for x in (crossings or []) if x is not None and math.isfinite(x)]
    if c:
        return float(np.median(c))
    lam = np.concatenate([d["lam"] for d in all_lags if d is not None] or [np.zeros(0)])
    w = np.concatenate([d["w"] for d in all_lags if d is not None] or [np.zeros(0)])
    lam = lam[np.isfinite(lam)]
    if len(lam) == 0:
        return 0.0
    return float(np.median(w) / 2.0 - np.median(lam))


# ── Row helpers ──────────────────────────────────────────────────────────────

def _rows_of(s: np.ndarray, length_m: float, n_rows: int) -> np.ndarray:
    return np.minimum((np.mod(s, length_m) // ROW_STEP_M).astype(int), n_rows - 1)


def _row_slices(row: np.ndarray, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(row, kind="stable")
    return order, np.searchsorted(row[order], np.arange(n_rows + 1))


def _cat(samples: list[dict], key: str) -> np.ndarray:
    parts = [np.asarray(sm[key]) for sm in samples]
    return np.concatenate(parts) if parts else np.zeros(0)


# ── Normal sign ──────────────────────────────────────────────────────────────

def detect_normal_sign(samples: list[dict], length_m: float) -> tuple[int, float]:
    """(sign, spread ratio) for r = sign * (dz, -dx)/|.| being right of travel.

    With the right sign the centre samples pos - lat*r of one row agree across
    lateral positions; with the wrong one they sit 2*lat apart. The spread is
    measured across the track only (along the row's own normal, so the 2 m of
    travel within a row does not count): median absolute deviation per row,
    median over the rows whose lats differ by >= SIGN_MIN_LAT_RANGE_M. Raises
    CorridorRefused when the two spreads are within MIN_SIGN_RATIO."""
    L = float(length_m)
    N = int(math.ceil(L / ROW_STEP_M))
    s, lat = _cat(samples, "s"), _cat(samples, "lat")
    x, z, rx, rz = (_cat(samples, k) for k in ("x", "z", "rx", "rz"))
    if len(s) == 0:
        raise CorridorRefused("no samples")
    row = _rows_of(s, L, N)
    order, starts = _row_slices(row, N)
    per_sign: dict[int, list[float]] = {1: [], -1: []}
    for r in range(N):
        idx = order[starts[r]:starts[r + 1]]
        if len(idx) < 2 or np.ptp(lat[idx]) < SIGN_MIN_LAT_RANGE_M:
            continue
        nx, nz = float(np.median(rx[idx])), float(np.median(rz[idx]))
        nn = math.hypot(nx, nz) or 1.0
        nx, nz = nx / nn, nz / nn
        for sgn in (1, -1):
            cx = x[idx] - sgn * lat[idx] * rx[idx]
            cz = z[idx] - sgn * lat[idx] * rz[idx]
            d = (cx - np.median(cx)) * nx + (cz - np.median(cz)) * nz
            per_sign[sgn].append(float(np.median(np.abs(d - np.median(d)))))
    if not per_sign[1]:
        raise CorridorRefused("no row has laps at different lateral positions: "
                              "the side of 'right' in world x/z cannot be told")
    sp = {k: max(float(np.median(v)), SIGN_SPREAD_FLOOR_M) for k, v in per_sign.items()}
    sign = 1 if sp[1] <= sp[-1] else -1
    ratio = max(sp.values()) / min(sp.values())
    if ratio < MIN_SIGN_RATIO:
        raise CorridorRefused(f"normal sign inconclusive: spreads {sp[1]:.3f} m (+1) "
                              f"vs {sp[-1]:.3f} m (-1), ratio {ratio:.2f} < {MIN_SIGN_RATIO}")
    return sign, round(float(ratio), 2)


# ── Centre path ──────────────────────────────────────────────────────────────

def _smooth_wrap(v: np.ndarray) -> np.ndarray:
    """Gaussian smoothing (SMOOTH_ROWS, periodic) without the shrink on curves.

    WHY "twicing" (G(v) + G(v - G(v))): a Gaussian of sigma s pulls a curve
    of radius R inward by ~s^2 / 2R - 0.13 m on the synthetic ring's 64 m
    semicircles, ~0.4 m on a 20 m hairpin - and every position world_at
    rebuilds there inherits it. Smoothing the residual once more and adding it
    back cancels that bias to O(s^4) and still removes row-to-row noise."""
    g = gaussian_filter1d(v, SMOOTH_ROWS, mode="wrap")
    return g + gaussian_filter1d(v - g, SMOOTH_ROWS, mode="wrap")


def _corridor_length(lap) -> float | None:
    """Lap length for the corridor's periodic rows: the last advancing Lap
    Dist plus the distance driven from there to the lap's end (the crossing).

    WHY not _lap_length_m (still used to group layouts, like the topography):
    Lap Dist holds flat for the last scoring step before the line (up to
    0.2 s, 4-12 m), and _lap_length_m adds back half a 10 Hz step. On the
    synthetic ring that gave 1198 m for 1200 m, and with a 2 m short period
    the centre path broke at the wrap (0.98 m off at s = 1 m). The car's own
    speed over that last piece measures it instead."""
    raw = getattr(lap, "lap_dist_raw", None)
    if raw is None or len(raw) < 3:
        return None
    t = np.asarray(lap.time_s, dtype=float)
    ok = np.isfinite(np.asarray(raw, dtype=float))
    if not ok.any():
        return None
    # PREVIOUSLY nanargmax ran on the raw Lap Dist. When the line falls
    # between two 10 Hz rows (most real laps) the lap's first rows still
    # read the previous lap's last value, the largest of the lap, so i was 0
    # and the "tail" integrated the whole lap: Fuji 9010 m, Road Atlanta
    # 8121 m (12/6/2026 rebuild). Fix: unwrap first (those rows go negative,
    # ideal_solver.unwrap_lap_dist), then take the largest value.
    from .ideal_solver import unwrap_lap_dist
    ld = np.asarray(raw, dtype=float).copy()
    ld[ok] = unwrap_lap_dist(ld[ok], float(np.nanmax(ld)))
    i = int(np.nanargmax(ld))
    gs = lap.channels.get("Ground Speed")
    if gs is not None and len(gs) == len(t):
        v = np.nan_to_num(np.asarray(gs, float) / 3.6)
    else:
        px, pz = lap.channels.get("Pos X"), lap.channels.get("Pos Z")
        if px is None or pz is None:
            return None
        v = np.hypot(np.gradient(np.asarray(px, float), t), np.gradient(np.asarray(pz, float), t))
    tail = float(np.trapezoid(v[i:], t[i:])) if len(t) - i > 1 else 0.0
    tail += float(v[-1]) * max(0.0, float(lap.lap_time_s) - float(t[-1]))
    return float(ld[i]) + tail


def _centre_rows(cx, cz, row, N, ds=None, ux=None, uz=None, lap_id=None):
    """Row medians, rows without samples filled periodically, smoothed along
    s (Gaussian, SMOOTH_ROWS, wrap), heading from the smoothed polyline.

    lap_id (one per sample): one vote per lap and row - the median of each
    lap's samples in the row first, then the median of those.
    PREVIOUSLY every sample was a vote. On Sarthe (12/6/2026) a lap that went
    off at s ~12.2 km stood almost still on a few Lap Dist values: 80+ of its
    samples in row 6100 against ~40 from all other laps together, so the row
    median WAS that lap, the centre path tied a knot (rows 1.6, 1.3, 0.4 m
    apart) and the V-G curvature there read 274 g. The pass-1 outlier test
    could not catch it (pass 1 was built from the same piled-up samples).
    Fix: a lap's weight in a row no longer grows with the time it spent there.

    ds, (ux, uz): each sample's distance to its row's centre s and its unit
    travel direction; the sample is slid along it onto the row centre first.
    PREVIOUSLY the raw samples' median stood for the row centre: at 100 Hz and
    40 m/s a 2 m row holds 5 samples per lap 0.4 m apart, the median picks
    one of them, and which one depends on the phase of the samples against
    the row, so the centre path wobbled +-0.13 m ALONG the track with a 20 m
    period on the synthetic ring (and up to 0.39 m next to the wrap). Fix:
    move each sample by ds along travel before the median."""
    if ds is not None:
        cx, cz = cx + ds * ux, cz + ds * uz
    mx, mz = np.full(N, np.nan), np.full(N, np.nan)
    if lap_id is None:
        order, starts = _row_slices(row, N)
        for r in range(N):
            idx = order[starts[r]:starts[r + 1]]
            if len(idx):
                mx[r], mz[r] = np.median(cx[idx]), np.median(cz[idx])
    else:
        lap_id = np.asarray(lap_id)
        order = np.lexsort((lap_id, row))           # by row, then lap
        rs, ls = row[order], lap_id[order]
        starts = np.searchsorted(rs, np.arange(N + 1))
        for r in range(N):
            a, b = starts[r], starts[r + 1]
            if a == b:
                continue
            idx = order[a:b]
            cut = np.flatnonzero(np.diff(ls[a:b])) + 1
            px = [np.median(g) for g in np.split(cx[idx], cut)]
            pz = [np.median(g) for g in np.split(cz[idx], cut)]
            mx[r], mz[r] = np.median(px), np.median(pz)
    x, z = _smooth_wrap(_periodic_fill(mx, N)), _smooth_wrap(_periodic_fill(mz, N))
    dx, dz = np.roll(x, -1) - np.roll(x, 1), np.roll(z, -1) - np.roll(z, 1)
    return x, z, np.arctan2(dz, dx), np.bincount(row, minlength=N)


def _heading_at(centres, heading, L, s):
    s = np.mod(np.asarray(s, dtype=float), L)
    hx = np.interp(s, centres, np.cos(heading), period=L)
    hz = np.interp(s, centres, np.sin(heading), period=L)
    nn = np.hypot(hx, hz)
    return hx / nn, hz / nn


# ── Kerbs ────────────────────────────────────────────────────────────────────

def _kerb_lookup(paint_layout: dict | None):
    """has_kerb(s_row, w, side): topography paint kind 5 on that side (side +1
    right, -1 left) in a cell reaching from KERB_INSIDE_M inside the edge to
    KERB_SEARCH_M outside it (cell extent [lat - cell/2, lat + cell/2]
    overlapping [w - KERB_INSIDE_M, w + KERB_SEARCH_M]), in the paint row
    under s_row or its neighbours (controller ruling 12/4).
    WHY a reach inside the edge: kerbs straddle the edge, and the topography
    paints only the cells a wheel touched, which near the edge are mostly the
    kerb's inner part. PREVIOUSLY the cell CENTRE had to lie within half a
    cell inside the edge: on the synthetic ring with 5 Hz scoring hold the
    kerb (which starts at lat 5.5, edge 6.0) was painted in the 5.5 cell over
    half its length and the allowance vanished there. Fix: overlap test with
    KERB_INSIDE_M = one paint cell."""
    if not paint_layout or not paint_layout.get("paint"):
        return lambda s, w, side: False
    Lp = float(paint_layout["length_m"])
    step = float(paint_layout["row_step_m"])
    rows_p = int(paint_layout["rows"])
    cell = float(paint_layout["paint_cell_m"])
    table: dict[int, list[float]] = {}
    for r, c, k in paint_layout["paint"]:
        if int(k) == KERB_KIND:
            table.setdefault(int(r), []).append(int(c) * cell)

    def has_kerb(s, w, side):
        pr = min(int(math.fmod(s, Lp) // step), rows_p - 1)
        for q in (pr - 1, pr, pr + 1):
            for lat in table.get(q % rows_p, ()):
                if (side * lat + cell / 2 >= w - KERB_INSIDE_M
                        and side * lat - cell / 2 <= w + KERB_SEARCH_M):
                    return True
        return False
    return has_kerb


# ── Layout build ─────────────────────────────────────────────────────────────

def build_layout_corridor(samples: list[dict], qualifying: list[bool], survey: list[bool],
                          length_m: float, paint_layout: dict | None,
                          reach_laps: list[bool] | None = None) -> dict:
    """One layout's corridor (spec §3.4 keys) from per-lap samples
    (corridor_samples, optionally with "file"), each lap's qualifying and
    survey flag, and the topography paint of the layout (None: no kerbs).
    Raises CorridorRefused (see detect_normal_sign)."""
    L = float(length_m)
    N = int(math.ceil(L / ROW_STEP_M))
    centres = _row_centres(L, N, ROW_STEP_M)
    sign, ratio = detect_normal_sign(samples, L)

    s, lat = _cat(samples, "s"), _cat(samples, "lat")
    x, z = _cat(samples, "x"), _cat(samples, "z")
    rx, rz = _cat(samples, "rx"), _cat(samples, "rz")
    te = _cat(samples, "te_abs").astype(float)
    ok_l = _cat(samples, "surf_left_ok").astype(bool)
    ok_r = _cat(samples, "surf_right_ok").astype(bool)
    lens = [len(sm["s"]) for sm in samples]
    rep = lambda vals: np.repeat(np.asarray(vals), lens)          # noqa: E731
    files = [str(sm.get("file", "")) for sm in samples]
    file_names = sorted(set(files))
    f_idx = rep([file_names.index(f) for f in files]).astype(int)
    driven = rep([bool(q) and not bool(v) for q, v in zip(qualifying, survey)]).astype(bool)
    has_surf = rep([bool(sm.get("has_surface", False)) for sm in samples]).astype(bool)
    row = _rows_of(s, L, N)
    lap_id = rep(np.arange(len(samples))).astype(int)

    # Centre: pass 1 with the per-sample velocity normal (spec §3.1); pass 2
    # with the normal of the pass-1 centre path at the sample's s.
    # WHY a second pass: a car changing line runs a few degrees off the
    # centre path's direction, and lat * sin(angle) moved its centre sample
    # (0.45 m at lat 5 m and 5 deg on the synthetic kerb run). The game's lat
    # is measured from the centre path, so its own normal is the right one;
    # it is also what world_at (and V-C1) rebuild positions with.
    # (rx, rz) = (vz, -vx)/|v| unsigned, so (-rz, rx) is the travel direction
    ds = centres[row] - np.mod(s, L)
    cx, cz = x - sign * lat * rx, z - sign * lat * rz
    cxr, czr, head, count = _centre_rows(cx, cz, row, N, ds, -rz, rx, lap_id)
    hx, hz = _heading_at(centres, head, L, s)
    cx, cz = x - lat * sign * hz, z + lat * sign * hx
    # PREVIOUSLY every sample went into the row medians. On Sarthe (12/6/2026)
    # one lap went off at s ~12.2 km (11.6 s for 200 m, 292 m of path): its
    # positions no longer matched its Lap Dist / lat, piled up in a few rows
    # (125 samples against ~40) and pulled the centre 10 m aside; the curvature
    # there read 87 g. Fix: samples whose centre point lies more than
    # CENTRE_OUTLIER_CROSS_M across (or CENTRE_OUTLIER_ALONG_M along) the
    # pass-1 centre at their s are left out of the pass-2 centre. Edges and
    # driven extents still use every sample.
    px1 = np.interp(np.mod(s, L), centres, cxr, period=L)
    pz1 = np.interp(np.mod(s, L), centres, czr, period=L)
    ex, ez = cx - px1, cz - pz1
    inl = ((np.abs(ex * hz - ez * hx) <= CENTRE_OUTLIER_CROSS_M)
           & (np.abs(ex * hx + ez * hz) <= CENTRE_OUTLIER_ALONG_M))
    if inl.sum() < 0.5 * len(inl):
        inl[:] = True                 # a broken pass 1, not outliers: keep all
    cnt_all = np.bincount(row, minlength=N)
    cxr, czr, head, _ = _centre_rows(cx[inl], cz[inl], row[inl], N, ds[inl], hx[inl], hz[inl],
                                     lap_id[inl])
    count = cnt_all

    has_kerb = _kerb_lookup(paint_layout)
    order, starts = _row_slices(row, N)
    out = {side: {k: np.zeros(N) for k in ("w", "b", "driven", "reach", "b_edge")}
           for side in ("left", "right")}
    reach_ok = driven | rep([bool(v) for v in survey]).astype(bool)
    if reach_laps is not None:
        # an experiment / scoped corridor: only these laps define reach_side
        # (e.g. one car class); everything else is unchanged
        reach_ok &= rep([bool(v) for v in reach_laps]).astype(bool)
    for side in out:
        out[side]["w"][:] = np.nan
        out[side]["src"] = np.zeros(N, dtype=int)
        out[side]["unstable"] = np.zeros(N, dtype=bool)
    for r in range(N):
        idx = order[starts[r]:starts[r + 1]]
        for side, sel, sok, sgn in (("right", idx[lat[idx] >= 0], ok_r, 1),
                                    ("left", idx[lat[idx] < 0], ok_l, -1)):
            o = out[side]
            g = sel[np.isfinite(te[sel])]
            w = math.nan
            if len(g) >= MIN_EDGE_SAMPLES:
                w = float(np.median(te[g]))
                meds = [float(np.median(te[g[f_idx[g] == fi]]))
                        for fi in np.unique(f_idx[g])
                        if np.count_nonzero(f_idx[g] == fi) >= MIN_FILE_EDGE_SAMPLES]
                if len(meds) >= 2 and max(meds) - min(meds) > EDGE_UNSTABLE_M:
                    # pit merges, run-off changes: trust the narrowest reading
                    w = min(meds)
                    o["unstable"][r] = True
            kerb = has_kerb(float(centres[r]), w, sgn) if math.isfinite(w) else False

            def extent(d):
                """Largest |lat| of samples d with that side's two wheels on
                track; files without Surface Type: p98, capped at the edge."""
                dv = 0.0
                ds = d[has_surf[d] & sok[d]]
                if len(ds):
                    dv = float(np.max(np.abs(lat[ds])))
                dn = d[~has_surf[d]]
                if len(dn):
                    p = float(np.percentile(np.abs(lat[dn]), DRIVEN_PCT_NO_SURFACE))
                    # PREVIOUSLY the p98 of files without Surface Type counted in
                    # full. Road Atlanta 12/9/2026: three hypercar laps of 10/2-10/4
                    # (no Surface Type) ran 25-32 m left of the centre at s 860-1010
                    # (Track Edge ~7 m, positions agree: really off the track); one
                    # lap's samples make the row's p98, b_left became 32 m and the
                    # optimal line cut the corner through it (V-T5 failed, 2 s).
                    # Fix: without Surface Type nothing tells grass from asphalt,
                    # so where the game's Track Edge is measured such samples
                    # reach at most that edge (+ the kerb allowance where painted);
                    # beyond it only laps WITH Surface Type widen the corridor.
                    if math.isfinite(w):
                        p = min(p, w + (KERB_ALLOW_M if kerb else 0.0))
                    dv = max(dv, p)
                return dv

            # driven_side (R3): qualifying, non-survey samples
            dv = extent(sel[driven[sel]])
            # reach_side (R10): qualifying OR survey samples (a survey lap
            # confirms width; it is still not a race lap anywhere else)
            reach = extent(sel[reach_ok[sel]])
            o["driven"][r] = dv
            o["reach"][r] = reach
            if math.isfinite(w):
                o["w"][r] = w
                edge_b = max(w + (KERB_ALLOW_M if kerb else 0.0), dv)
                src = 3 if kerb else 2
            else:
                edge_b = dv
                src = 1 if dv > 0 else 0
            o["b_edge"][r] = edge_b
            # R10 (user, 12/10/2026): the usable bound is the driven width +
            # DRIVEN_MARGIN_M until a lap confirms the edge. WHY: Road Atlanta
            # failed V-T5 (T_est 98.3 % of the public car best) with the line
            # using Track Edge width no lap of 11 recordings drove (apex radii
            # +60 %). Unknown edge: edge_b is already the qualifying driven
            # width and reach >= it, so the cap never binds there (a survey
            # lap does not widen an unknown edge: the old §3.3 bound stays the
            # limit, as the R10 formula says).
            cap = reach + DRIVEN_MARGIN_M
            if cap < edge_b - 1e-9:
                o["b"][r] = cap
                o["src"][r] = 4
            else:
                o["b"][r] = edge_b
                o["src"][r] = src

    # src 4 (limited to driven width) still has a measured edge
    kl, kr = out["left"]["src"] >= 2, out["right"]["src"] >= 2
    rnd = lambda a: [round(float(v), 3) for v in a]                # noqa: E731
    rnd_n = lambda a: [None if not math.isfinite(v) else round(float(v), 3) for v in a]  # noqa: E731
    lap_files = [(f, bool(v)) for f, v in zip(files, survey)]
    return {
        "schema": CORRIDOR_SCHEMA,
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "length_m": round(L, 3),
        "row_step_m": ROW_STEP_M,
        "rows": N,
        "x": rnd(cxr),
        "z": rnd(czr),
        "heading": [round(float(v), 6) for v in head],
        "w_left": rnd_n(out["left"]["w"]),
        "w_right": rnd_n(out["right"]["w"]),
        "b_left": rnd(out["left"]["b"]),
        "b_right": rnd(out["right"]["b"]),
        "src_left": [int(v) for v in out["left"]["src"]],
        "src_right": [int(v) for v in out["right"]["src"]],
        "driven_left": rnd(out["left"]["driven"]),
        "driven_right": rnd(out["right"]["driven"]),
        "b_edge_left": rnd(out["left"]["b_edge"]),
        "b_edge_right": rnd(out["right"]["b_edge"]),
        "reach_left": rnd(out["left"]["reach"]),
        "reach_right": rnd(out["right"]["reach"]),
        "unstable": [bool(a or b) for a, b in zip(out["left"]["unstable"],
                                                  out["right"]["unstable"])],
        "unstable_left": [bool(v) for v in out["left"]["unstable"]],
        "unstable_right": [bool(v) for v in out["right"]["unstable"]],
        "n": [int(v) for v in count],
        "lateral_sign": {"value": int(samples[0].get("lateral_sign", 1)) if samples else 1},
        "normal_sign": {"value": int(sign), "spread_ratio": ratio},
        "coverage": {"both": round(float(np.mean(kl & kr)), 3),
                     "left_only": round(float(np.mean(kl & ~kr)), 3),
                     "right_only": round(float(np.mean(~kl & kr)), 3),
                     "none": round(float(np.mean(~kl & ~kr)), 3)},
        "sources": {"files": len(file_names), "laps": len(samples),
                    "survey_files": len({f for f, v in lap_files if v})},
    }


# ── Survey laps (spec §3.5) ──────────────────────────────────────────────────
# data/track_reference/survey_laps.json:
#   {"entries": [{"file": "<name>.duckdb", "laps": null | [n, ...]}]}
# null = every lap of the file. Survey laps feed the corridor and the
# topography; they are left out of driven_side, the ideal-lap car fits and the
# input maps (ideal_state.load_reduction).

SURVEY_FILE = "survey_laps.json"


def survey_path() -> Path:
    from .track_reference import _reference_dir
    return _reference_dir() / SURVEY_FILE


def load_survey(path: Path | None = None) -> dict[str, set[int] | None]:
    """file name -> set of survey lap numbers, None = every lap. A missing or
    unreadable list is an empty one.
    WHY not raise: the list is read on every reduction of the ideal-lap store;
    a hand edit with a typo must not take /ideal-lap down."""
    p = Path(path) if path is not None else survey_path()
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        if p.exists():
            print(f"[survey] {p.name}: unreadable, no survey laps ({type(e).__name__}: {e})")
        return {}
    out: dict[str, set[int] | None] = {}
    for e in (d.get("entries") if isinstance(d, dict) else None) or []:
        if not isinstance(e, dict) or not isinstance(e.get("file"), str):
            continue
        name, laps = e["file"], e.get("laps")
        if laps is None or out.get(name, set()) is None:
            out[name] = None
        else:
            try:
                out[name] = set(out.get(name) or set()) | {int(n) for n in laps}
            except (TypeError, ValueError):
                continue
    return out


def survey_stamp(path: Path | None = None) -> int:
    """mtime_ns of the survey list (0 when missing): a cheap change marker."""
    try:
        return (Path(path) if path is not None else survey_path()).stat().st_mtime_ns
    except OSError:
        return 0


def is_survey(file_name: str, lap_number: int, survey: dict) -> bool:
    if not survey or file_name not in survey:
        return False
    laps = survey[file_name]
    return laps is None or int(lap_number) in {int(n) for n in laps}


def add_survey(file_name: str, laps: list[int] | None, path: Path | None = None) -> None:
    """Add a file (laps None = every lap) or some of its laps to the list;
    an entry of every lap absorbs later lap lists."""
    p = Path(path) if path is not None else survey_path()
    cur = load_survey(p)
    name = Path(file_name).name
    if laps is None or (name in cur and cur[name] is None):
        cur[name] = None
    else:
        cur[name] = set(cur.get(name) or set()) | {int(n) for n in laps}
    entries = [{"file": f, "laps": None if v is None else sorted(v)} for f, v in sorted(cur.items())]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"entries": entries}, indent=1), encoding="utf-8")


# ── Per-track build ──────────────────────────────────────────────────────────

def _survey_flag(survey: dict, name: str, lap_number: int) -> bool:
    return is_survey(name, lap_number, survey)


def _collect(files: list, survey: dict) -> list[dict]:
    """Per layout (length group): the laps' samples, qualifying and survey
    flags, length and lateral sign. Same file and lap filters as
    build_topography; survey: file name -> set of lap numbers, None = all."""
    from .ideal_state import qualifying_laps
    from .telemetry import load_telemetry_file
    survey = survey or {}
    info = []
    for f in files:
        f = Path(f)
        try:
            laps = load_telemetry_file(f, grid_hz=CORRIDOR_GRID_HZ)
        except Exception as e:                    # one damaged file must not stop the track
            print(f"  {f.name}: skipped ({type(e).__name__}: {e})")
            continue
        pit_laps = _read_pit_laps(f)
        try:
            upd = scoring_updates(f)
        except Exception as e:                    # timing stays as loaded
            print(f"  {f.name}: scoring rows unreadable, not retimed ({type(e).__name__}: {e})")
            upd = None
        qual = {int(l.lap_number) for l in qualifying_laps(laps, pit_laps)}
        for lap in laps:
            if not (lap.is_complete and MIN_LAP_S <= lap.lap_time_s <= MAX_LAP_S):
                continue
            length = _lap_length_m(lap)
            if not length or (pit_laps and lap.lap_number in pit_laps):
                continue
            if "Pos X" not in lap.channels or "Path Lateral" not in lap.channels:
                continue                          # native export / recorder v1
            sv = _survey_flag(survey, f.name, lap.lap_number)
            info.append({"lap": lap, "file": f.name, "length": length, "upd": upd,
                         "corridor_length": _corridor_length(lap) or length,
                         "qualifying": int(lap.lap_number) in qual and not sv, "survey": sv})
    groups = []
    for group in _group_by_length([i["length"] for i in info]):
        members = [info[i] for i in group]
        length_m = float(np.median([m["corridor_length"] for m in members]))

        def cat(name):
            parts = [np.asarray(m["lap"].channels.get(name, []), float) for m in members]
            return np.concatenate(parts) if parts else np.zeros(0)
        surface = {w: cat(f"Surface Type {w}") for w in WHEELS}
        pl, te = cat("Path Lateral"), cat("Track Edge")
        if len(te) != len(pl):
            te = np.full(len(pl), np.nan)
        sign, conf, evidence = detect_lateral_sign(pl, te, surface)
        samples = []
        for m in members:
            sm = corridor_samples(m["lap"], sign)
            sm["file"] = m["file"]
            samples.append(sm)
        groups.append({"samples": samples, "laps": [m["lap"] for m in members],
                       "upds": [m["upd"] for m in members],
                       "qualifying": [m["qualifying"] for m in members],
                       "survey": [m["survey"] for m in members], "length_m": length_m,
                       "lateral_sign": {"value": sign, "confidence": conf, "evidence": evidence}})
    return groups


def _retime_and_rebuild(g: dict, lay: dict, paint: dict | None) -> dict:
    """Pass 2 of the layout (see "Scoring timing"): the scoring updates of
    every lap placed in their windows against the pass-1 corridor, the
    corridor rebuilt from the retimed laps. `timing` in the layout says what
    was done: anchor_s (the pass-1 corridor's own lag, retime_anchor), the
    updates retimed, and the share clipped to their window."""
    sign = int(g["lateral_sign"]["value"])
    lags = [update_lags(lap, u, lay, sign) if u is not None else None
            for lap, u in zip(g["laps"], g["upds"])]
    if not any(d is not None for d in lags):
        lay["timing"] = {"retimed": False}
        return lay
    cross = [crossing_lag(lap, lay, sign) for lap, u in zip(g["laps"], g["upds"]) if u is not None]
    anchor = retime_anchor(lags, cross)
    clipped, n_upd = [], 0
    samples = []
    st: dict = {}
    for lap, u, d, old in zip(g["laps"], g["upds"], lags, g["samples"]):
        if d is not None:
            clipped.append(retime_lap(lap, u, d, anchor, stats=st))
            n_upd += len(d["k"])
            sm = corridor_samples(lap, sign)
            sm["file"] = old.get("file", "")
            samples.append(sm)
        else:
            samples.append(old)
    g["samples"] = samples
    lay = build_layout_corridor(samples, g["qualifying"], g["survey"], g["length_m"], paint,
                                reach_laps=g.get("reach_laps"))
    n_cross = sum(x is not None for x in cross)
    lay["timing"] = {"retimed": True, "anchor_s": round(anchor, 4),
                     "anchor_from": "crossings" if n_cross else "window_median",
                     "crossings": int(n_cross), "updates": int(n_upd),
                     "clipped_share": round(float(np.mean(clipped)) if clipped else 0.0, 4),
                     **shift_summary(st)}
    return lay


def shift_summary(st: dict) -> dict:
    """The window-shift statistics of retime_lap(stats=...): shifted_share
    (of the updates retimed), capped (count), shift_median_s / shift_max_s
    (|shift| of the shifted updates; 0 when none)."""
    n = int(st.get("updates", 0))
    a = np.asarray(st.get("abs_shift", []), float)
    return {"shifted_share": round(st.get("shifted", 0) / n, 4) if n else 0.0,
            "shifted": int(st.get("shifted", 0)), "capped": int(st.get("capped", 0)),
            "shift_median_s": round(float(np.median(a)), 4) if len(a) else 0.0,
            "shift_max_s": round(float(a.max()), 4) if len(a) else 0.0}


def project_on_corridor(layout: dict, lap_dist, x, z, iters: int = 3):
    """(s, n): world positions placed on the corridor - s the lap distance
    whose normal passes through the point (lap_dist as the start, moved by
    the along-track error `iters` times; same scale as lap_dist, not wrapped)
    and n the signed distance from the centre (+ right), so that
    world_at(s, n) gives the point back (to ~1 cm on the real laps).
    WHY (V-G, 12/6/2026): Path Lateral is a 5 Hz value; its curvature
    between updates is lost, and on Road Atlanta / COTA laps it cost 0.06-0.08 g
    of lateral RMS that the 100 Hz positions do not (trajectory curvature vs
    G Force Lat 0.03-0.066 g, the same through the corridor with this n)."""
    s = np.asarray(lap_dist, float).copy()
    x, z = np.asarray(x, float), np.asarray(z, float)
    for _ in range(max(1, int(iters))):
        cx, cz, hx, hz = centre_at(layout, s)
        s = s + (x - cx) * hx + (z - cz) * hz
    cx, cz, hx, hz = centre_at(layout, s)
    sg = int(layout["normal_sign"]["value"])
    n = (x - cx) * sg * hz - (z - cz) * sg * hx
    return s, n


def retime_laps_to_corridor(path, laps: list, layout: dict) -> dict:
    """Retime the scoring channels of already loaded laps of one recording
    against a BUILT corridor layout (its timing is already aligned, so no
    anchor): for the validation and any later user of Lap Dist / lat against
    the corridor. Returns {lap number: clipped share}; laps that cannot be
    retimed (no scoring rows, outside the windows) are left as loaded."""
    try:
        upd = scoring_updates(path)
    except Exception:
        upd = None
    if upd is None:
        return {}
    sign = int(layout["lateral_sign"]["value"])
    out = {}
    for lap in laps:
        d = update_lags(lap, upd, layout, sign)
        if d is not None:
            out[int(lap.lap_number)] = retime_lap(lap, upd, d, 0.0)
    return out


def build_corridor(files: list[Path], slug: str, display_name: str, survey: dict,
                   topography: dict | None = None, reach_filter=None) -> dict | None:
    """Every layout's corridor of one track. `topography` (the track's built
    topography, for kerb paint) defaults to data/track_reference/<slug>.
    topography.json when present. None when no layout could be built.
    `reach_filter(file name) -> bool` (None: every file): only laps of those
    files define reach_side. This is the hook for the PENDING class- / model-
    scoped reach option (Road Atlanta V-T5, 12/10/2026: LMGT3-only reach
    passed by 0.13 %); it is OFF (None) in every saved corridor and in
    BUILD_TRACK_REFERENCE until the user decides (a change of spec R10)."""
    if topography is None:
        p = topography_path(slug)
        if p.exists():
            try:
                topography = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                print(f"  {p.name}: unreadable, no kerb paint ({type(e).__name__}: {e})")
    layouts = []
    for g in _collect(files, survey):
        paint = pick_layout(topography, g["length_m"]) if topography else None
        if reach_filter is not None:
            g["reach_laps"] = [bool(reach_filter(str(sm.get("file", "")))) for sm in g["samples"]]
        try:
            lay = build_layout_corridor(g["samples"], g["qualifying"], g["survey"],
                                        g["length_m"], paint, reach_laps=g.get("reach_laps"))
            lay = _retime_and_rebuild(g, lay, paint)
        except CorridorRefused as e:
            print(f"  layout {g['length_m']:.0f} m: refused ({e})")
            continue
        lay["lateral_sign"] = g["lateral_sign"]
        lay["paint"] = paint is not None
        layouts.append(lay)
    if not layouts:
        return None
    return {"schema": CORRIDOR_SCHEMA, "slug": slug, "display_name": display_name,
            "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "layouts": layouts}


# ── Files ────────────────────────────────────────────────────────────────────

def corridor_path(slug: str) -> Path:
    from .track_reference import _reference_dir
    return _reference_dir() / f"{slug}.corridor.json"


def save_corridor(c: dict) -> Path:
    p = corridor_path(c["slug"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(c, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    return p


_CACHE: dict[str, tuple[int, dict]] = {}


def load_corridor(track_name: str, lap_length_m: float | None) -> dict | None:
    """The corridor layout for a lap of this track, chosen like
    track_topography.pick_layout (within LAYOUT_TOLERANCE of the lap length;
    without a length the best covered layout). None: unknown track, no file,
    no fitting layout. Cached by mtime."""
    slug = slug_for_track(track_name)
    if not slug:
        return None
    p = corridor_path(slug)
    try:
        mtime = p.stat().st_mtime_ns
    except OSError:
        return None
    hit = _CACHE.get(str(p))
    if hit is None or hit[0] != mtime:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            # WHY None, not an exception: a damaged reference file must not
            # break /trackmap or the analysis; the line is simply unavailable
            print(f"[corridor] {p.name}: unreadable ({type(e).__name__}: {e})")
            return None
        if not isinstance(data, dict):
            return None
        hit = (mtime, data)
        _CACHE[str(p)] = hit
    c = hit[1]
    if lap_length_m:
        return pick_layout(c, lap_length_m)
    # pick_layout sorts by a float coverage; the corridor's is a dict
    layouts = c.get("layouts") or []
    return max(layouts, key=lambda l: l["coverage"]["both"]) if layouts else None


# ── Lookups (all periodic in s) ──────────────────────────────────────────────

def _centres(layout: dict) -> np.ndarray:
    return _row_centres(float(layout["length_m"]), int(layout["rows"]),
                        float(layout["row_step_m"]))


def centre_at(layout: dict, s):
    """(x, z, hx, hz): centre path position and unit heading at lap distance s."""
    L = float(layout["length_m"])
    c = _centres(layout)
    sm = np.mod(np.asarray(s, dtype=float), L)
    x = np.interp(sm, c, np.asarray(layout["x"], float), period=L)
    z = np.interp(sm, c, np.asarray(layout["z"], float), period=L)
    hx, hz = _heading_at(c, np.asarray(layout["heading"], float), L, sm)
    return x, z, hx, hz


def world_at(layout: dict, s, n):
    """World (x, z) of the point n metres right of the centre path at s."""
    x, z, hx, hz = centre_at(layout, s)
    sg = int(layout["normal_sign"]["value"])
    n = np.asarray(n, dtype=float)
    return x + n * sg * hz, z - n * sg * hx


def bounds_at(layout: dict, s):
    """(b_left, b_right): usable half-widths for the car centre at s."""
    L = float(layout["length_m"])
    c = _centres(layout)
    sm = np.mod(np.asarray(s, dtype=float), L)
    return (np.interp(sm, c, np.asarray(layout["b_left"], float), period=L),
            np.interp(sm, c, np.asarray(layout["b_right"], float), period=L))
