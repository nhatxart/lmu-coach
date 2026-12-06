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
MIN_SIGN_RATIO = 2.0             # spec §3.1: refuse below
SIGN_MIN_LAT_RANGE_M = 0.5       # a row tells the sign only if its lats differ this much
SIGN_SPREAD_FLOOR_M = 1e-3
SMOOTH_ROWS = 2.0                # Gaussian sigma along s, rows
VEL_SMOOTH_S = 0.1               # velocity smoothing for the per-sample normal
TE_CROSS_WINDOW_S = 0.1          # one 10 Hz step either side of a Track Edge sign flip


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
    ld = np.asarray(raw, dtype=float)
    t = np.asarray(lap.time_s, dtype=float)
    ok = np.isfinite(ld)
    if not ok.any():
        return None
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


def _centre_rows(cx, cz, row, N, ds=None, ux=None, uz=None):
    """Row medians, rows without samples filled periodically, smoothed along
    s (Gaussian, SMOOTH_ROWS, wrap), heading from the smoothed polyline.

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
    order, starts = _row_slices(row, N)
    mx, mz = np.full(N, np.nan), np.full(N, np.nan)
    for r in range(N):
        idx = order[starts[r]:starts[r + 1]]
        if len(idx):
            mx[r], mz[r] = np.median(cx[idx]), np.median(cz[idx])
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
                          length_m: float, paint_layout: dict | None) -> dict:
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
    cxr, czr, head, count = _centre_rows(cx, cz, row, N, ds, -rz, rx)
    hx, hz = _heading_at(centres, head, L, s)
    cx, cz = x - lat * sign * hz, z + lat * sign * hx
    cxr, czr, head, count = _centre_rows(cx, cz, row, N, ds, hx, hz)

    has_kerb = _kerb_lookup(paint_layout)
    order, starts = _row_slices(row, N)
    out = {side: {k: np.zeros(N) for k in ("w", "b", "driven")} for side in ("left", "right")}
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
            # driven_side (R3): qualifying, non-survey samples with that
            # side's two wheels on track; files without Surface Type: p98
            d = sel[driven[sel]]
            dv = 0.0
            ds = d[has_surf[d] & sok[d]]
            if len(ds):
                dv = float(np.max(np.abs(lat[ds])))
            dn = d[~has_surf[d]]
            if len(dn):
                dv = max(dv, float(np.percentile(np.abs(lat[dn]), DRIVEN_PCT_NO_SURFACE)))
            o["driven"][r] = dv
            if math.isfinite(w):
                kerb = has_kerb(float(centres[r]), w, sgn)
                o["w"][r] = w
                o["b"][r] = max(w + (KERB_ALLOW_M if kerb else 0.0), dv)
                o["src"][r] = 3 if kerb else 2
            else:
                o["b"][r] = dv
                o["src"][r] = 1 if dv > 0 else 0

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
            info.append({"lap": lap, "file": f.name, "length": length,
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
        groups.append({"samples": samples, "qualifying": [m["qualifying"] for m in members],
                       "survey": [m["survey"] for m in members], "length_m": length_m,
                       "lateral_sign": {"value": sign, "confidence": conf, "evidence": evidence}})
    return groups


def build_corridor(files: list[Path], slug: str, display_name: str, survey: dict,
                   topography: dict | None = None) -> dict | None:
    """Every layout's corridor of one track. `topography` (the track's built
    topography, for kerb paint) defaults to data/track_reference/<slug>.
    topography.json when present. None when no layout could be built."""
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
        try:
            lay = build_layout_corridor(g["samples"], g["qualifying"], g["survey"],
                                        g["length_m"], paint)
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
