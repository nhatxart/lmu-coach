"""
Track topography (height, banking, kerb/grass/gravel paint) from the game's
own telemetry, for the 3D chase view.

LMU gives no track mesh, but every recorded tick says where the car is
(`Pos Y` = height of the car's reference point), how it is tilted (the `Ori`
matrix, decoded by vehicle_pose) and how far each wheel hangs above the
ground (`Ride Height`). Chassis corner height minus that wheel's ride height
is the ground under that tyre: four ground probes per tick, and the
left/right difference is the banking with the car's own suspension roll
removed. Probes are placed in (lap distance s, lateral offset lat) - the
game's centre-path frame - because that frame is shared by every lap and
every recording of a layout, so laps on different lines add up.

The fit is deliberately simple and local: one plane per 2 m row
(`h + bank*lat`), estimated from the probes of the five rows around it,
rows nobody drove interpolated, then smoothed along the lap. A plane per row
is all a racing line can measure (a car is 1.6 m wide and drives within a
few metres of the centre path); anything more would be invented terrain.

Conventions (docs/superpowers/plans/2026-10-25-chase-view.md):
`lat` positive = right of travel, `bank` = dh/dlat (+ = rises to the right),
`s` = the game's lap distance, periodic in `length_m`.

Surface paint needs no pose at all (`Surface Type` per wheel was recorded
before pose channels existed), so old recordings still give kerbs.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .vehicle_pose import PoseBasis, basis_vectors, detect_pose_basis, ori_matrices

ROW_STEP_M = 2.0
PAINT_CELL_M = 0.5
PAINT_KINDS = {2, 3, 4, 5}       # grass, dirt, gravel, kerb (0 dry / 1 wet / 6 special: no paint)
MIN_SPEED_MS = 8.0

FIT_WINDOW_ROWS = 2              # rows r-2..r+2 feed row r's plane
MIN_FIT_WEIGHT = 3.0
MIN_LAT_STD_M = 0.5              # below this the probes cannot see a slope across the row
MIN_DS_STD_M = 0.5               # ... nor a grade along it
OUTLIER_M = 0.15                 # kerb strikes, airborne ticks
SMOOTH_H_ROWS = 1.5
SMOOTH_BANK_ROWS = 3.0           # also smooths camber2
# camber2 gate (spec 2026-12-04-optimal-line §3.6)
CAMBER_MIN_SPAN_M = 6.0          # probes must span this much lat
CAMBER_THIRD_MIN_SHARE = 0.10    # ... with this share of the weight in each outer third
CAMBER_MIN_GAIN = 0.20           # ... and the quadratic must cut the weighted RMS residual this much
CENTRE_PROBE_WEIGHT = 0.5
OTHER_CAR_WEIGHT = 0.3
OTHER_CAR_REF_HEIGHT_M = 0.30    # cg allowance + a typical ride height
WHEELS = ("FL", "FR", "RL", "RR")

# detect_lateral_sign
EDGE_FRACTION = 0.6
MIN_SIGN_CONTACTS = 20
MIN_SIGN_RATIO = 2.0


@dataclass(frozen=True)
class WheelGeometry:
    """Assumed wheel positions relative to the car's reference point.
    Constant per car; the same error at both sides cancels in the banking."""
    half_track_m: float = 0.80
    front_m: float = 1.45
    rear_m: float = -1.45
    cg_height_m: float = 0.25


DEFAULT_GEOMETRY = WheelGeometry()


@dataclass
class ProbeSet:
    """Ground probes and surface-paint hits of one lap (or one car).

    s is the game lap distance in metres (may run past the lap length; the
    fit wraps it), lat right-positive, y absolute LMU ground height, w weight.
    """
    s: np.ndarray
    lat: np.ndarray
    y: np.ndarray
    w: np.ndarray
    paint_s: np.ndarray
    paint_lat: np.ndarray
    paint_kind: np.ndarray


def _empty() -> np.ndarray:
    return np.zeros(0, dtype=float)


def _probe_set(heights: list, paint: list) -> ProbeSet:
    def cat(parts, i, dtype=float):
        return (np.concatenate([p[i] for p in parts]).astype(dtype)
                if parts else np.zeros(0, dtype=dtype))
    return ProbeSet(cat(heights, 0), cat(heights, 1), cat(heights, 2), cat(heights, 3),
                    cat(paint, 0), cat(paint, 1), cat(paint, 2, int))


# ── Lateral sign ─────────────────────────────────────────────────────────────

def detect_lateral_sign(path_lat: np.ndarray, track_edge: np.ndarray,
                        surface: dict[str, np.ndarray]) -> tuple[int, float, str]:
    """Is `Path Lateral` positive to the right? (sign, confidence, evidence).

    Near an edge, the wheels on that side are the ones that touch kerbs and
    grass. So with positive = right, contacts at positive lat are FR/RR and at
    negative lat FL/RL. Counted are paint-kind contacts (PAINT_KINDS) on
    samples with |path_lat| > 0.6 |track_edge|. Too few contacts or no clear
    winner -> the documented default, with confidence 0.
    """
    pl = np.asarray(path_lat, dtype=float)
    te = np.asarray(track_edge, dtype=float)
    near = np.isfinite(pl) & np.isfinite(te) & (np.abs(pl) > EDGE_FRACTION * np.abs(te))

    def hits(w):
        a = surface.get(w)
        if a is None or len(a) != len(pl):
            return np.zeros(len(pl), dtype=bool)
        a = np.asarray(a, dtype=float)
        return np.isin(np.round(np.nan_to_num(a, nan=0.0)).astype(int), list(PAINT_KINDS))

    right = hits("FR").astype(int) + hits("RR")
    left = hits("FL").astype(int) + hits("RL")
    pos, neg = near & (pl > 0), near & (pl < 0)
    agree = int(right[pos].sum() + left[neg].sum())      # fits positive = right
    disagree = int(left[pos].sum() + right[neg].sum())   # fits positive = left
    total = agree + disagree
    evidence = (f"{total} edge contacts: {agree} on the wheels positive=right predicts, "
                f"{disagree} on the other side")
    dom, minor = max(agree, disagree), min(agree, disagree)
    if total < MIN_SIGN_CONTACTS or dom < MIN_SIGN_RATIO * minor:
        return 1, 0.0, f"inconclusive: default positive=right ({evidence})"
    sign = 1 if agree > disagree else -1
    return sign, round((dom - minor) / total, 3), evidence


# ── Probes ───────────────────────────────────────────────────────────────────

def lap_pose_basis(lap) -> PoseBasis | None:
    """Detect the orientation-matrix layout from one lap (None: no usable pose)."""
    ch = lap.channels
    M = ori_matrices(ch)
    px, pz = ch.get("Pos X"), ch.get("Pos Z")
    if M is None or px is None or pz is None or len(lap.time_s) < 3:
        return None
    t = np.asarray(lap.time_s, dtype=float)
    if len(px) != len(t) or len(M) != len(t):
        return None
    vx, vz = np.gradient(np.asarray(px, float), t), np.gradient(np.asarray(pz, float), t)
    gs = ch.get("Ground Speed")
    speed = np.asarray(gs, float) / 3.6 if gs is not None else np.hypot(vx, vz)
    return detect_pose_basis(M, vx, vz, speed)


def lap_probes(lap, lap_dist_offset: float = 0.0, lateral_sign: int = 1,
               geom: WheelGeometry = DEFAULT_GEOMETRY,
               basis: PoseBasis | None = None) -> ProbeSet:
    """Ground probes and paint hits of one lap on its own grid.

    Four wheel probes (weight 1) need Pos Y, a detected basis and Ride Height;
    with Pos Y alone one centre probe (weight 0.5). Paint needs only Surface
    Type and is collected either way.
    """
    ch = lap.channels
    # BUG FIX / PREVIOUSLY: ld was channels["Lap Dist"], re-zeroed at the lap
    # start with up to one 10 Hz step (4-8 m) lost to the unwrap, so probes sat
    # metres from the game's lap distance that /trackmap looks up with. Fix:
    # use the game's own value (LapTelemetry.lap_dist_raw) when telemetry has
    # it; lap_dist_offset only serves laps built without it.
    raw = getattr(lap, "lap_dist_raw", None)
    ld = raw if raw is not None else ch.get("Lap Dist")
    if raw is not None:
        lap_dist_offset = 0.0
    if ld is None or len(ld) == 0:
        return _probe_set([], [])
    ld = np.asarray(ld, dtype=float)
    n = len(ld)
    gs = ch.get("Ground Speed")
    speed = np.asarray(gs, float) / 3.6 if gs is not None else np.full(n, np.inf)
    pl = ch.get("Path Lateral")
    path_lat = np.asarray(pl, float) if pl is not None else np.zeros(n)
    # Lap Dist must advance while the car moves. telemetry's unwrap holds the
    # last 10 Hz value flat across the start/finish wrap (the final ~0.1 s of
    # every lap reads up to one 10 Hz step short), and pit/reset glitches can
    # run it backwards; probes there would land metres from where they belong.
    # (prepend=+inf drops sample 0: with the game's raw value it still reads the
    # pre-wrap end of the previous lap, a few metres from where the car is)
    advancing = np.diff(ld, prepend=np.inf) > 0
    keep = np.isfinite(ld) & np.isfinite(path_lat) & (speed > MIN_SPEED_MS) & advancing
    s_ref = ld + float(lap_dist_offset)
    lat_ref = lateral_sign * path_lat

    wheels = []   # (label, along, lat offset, left-vector factor)
    for w in WHEELS:
        along = geom.front_m if w[0] == "F" else geom.rear_m
        side = -1.0 if w[1] == "L" else 1.0          # lat offset direction (right +)
        wheels.append((w, along, side * geom.half_track_m, -side * geom.half_track_m))

    heights, paint = [], []
    py = ch.get("Pos Y")
    rides = [ch.get(f"Ride Height {w}") for w in WHEELS]
    have_ride = all(r is not None and len(r) == n for r in rides)
    M = ori_matrices(ch) if basis is not None else None
    if py is not None and len(py) == n:
        py = np.asarray(py, dtype=float)
        if M is not None and len(M) == n and have_ride:
            fwd, left, _ = basis_vectors(M, basis)
            for (w, along, dlat, lfac), rh in zip(wheels, rides):
                y = py + fwd[:, 1] * along + left[:, 1] * lfac - np.asarray(rh, float) \
                    - geom.cg_height_m
                m = keep & np.isfinite(y)
                heights.append((s_ref[m] + along, lat_ref[m] + dlat, y[m], np.ones(int(m.sum()))))
        else:
            rh = (np.nanmean(np.stack([np.asarray(r, float) for r in rides]), axis=0)
                  if have_ride else np.zeros(n))
            y = py - np.nan_to_num(rh) - geom.cg_height_m
            m = keep & np.isfinite(y)
            heights.append((s_ref[m], lat_ref[m], y[m],
                            np.full(int(m.sum()), CENTRE_PROBE_WEIGHT)))

    for w, along, dlat, _ in wheels:
        st = ch.get(f"Surface Type {w}")
        if st is None or len(st) != n:
            continue
        kind = np.round(np.nan_to_num(np.asarray(st, float), nan=0.0)).astype(int)
        m = keep & np.isin(kind, list(PAINT_KINDS))
        paint.append((s_ref[m] + along, lat_ref[m] + dlat, kind[m]))
    return _probe_set(heights, paint)


def other_car_probes(rows: np.ndarray, length_m: float, lateral_sign: int = 1) -> ProbeSet:
    """Centre probes from the `Other Cars` table (ts, slot, pos_x, pos_y,
    pos_z, lap_dist, path_lateral, in_pits). Scoring positions at 10 Hz with
    no pose or ride height, unverified in game: low weight, no paint."""
    r = np.asarray(rows, dtype=float)
    if r.ndim != 2 or r.shape[0] == 0 or r.shape[1] < 8:
        return _probe_set([], [])
    # BUG FIX / PREVIOUSLY: only rows with in_pits = 1 were dropped, but the
    # flag clears at the pit-lane speed-limit line, and the pit-exit road can
    # run beside the track (at another height) for hundreds of metres after
    # that while the game reports Lap Dist / Path Lateral as if on the track
    # (COTA: 2.35 m below the T1 climb, read as a 25-30 deg bank). Fix: drop
    # each slot's whole lap - wrap to wrap of its Lap Dist - when any of it
    # was in the pits (the out-lap from the exit to its next crossing, the
    # in-lap from its last crossing before the entry), as for the player.
    order = np.lexsort((r[:, 0], r[:, 1]))
    r = r[order]
    slot, ld = r[:, 1], r[:, 5]
    new_slot = np.r_[True, slot[1:] != slot[:-1]]
    wrap = np.r_[False, np.diff(ld) < -0.5 * float(length_m)] & ~new_slot
    seg = np.cumsum(new_slot | wrap)                 # one id per slot-lap
    pit_seg = np.unique(seg[r[:, 7] != 0])
    m = ~np.isin(seg, pit_seg) & np.isfinite(r[:, [3, 5, 6]]).all(axis=1)
    r = r[m]
    s = np.mod(r[:, 5], float(length_m))
    return _probe_set([(s, lateral_sign * r[:, 6], r[:, 3] - OTHER_CAR_REF_HEIGHT_M,
                        np.full(len(r), OTHER_CAR_WEIGHT))], [])


# ── Fit ──────────────────────────────────────────────────────────────────────

def _camber_gate(lat, w) -> bool:
    """May this row's probes carry a lat^2 term? Span >= CAMBER_MIN_SPAN_M and
    weight in both outer thirds of [min lat, max lat].

    WHY a weight share, not "a probe": the extreme probes always sit in their
    own outer third, so "probes in both outer thirds" read literally is always
    true. A curvature that rests on a handful of stray probes at one edge (a
    kerb strike, one survey sample) is a bank error, not camber; each outer
    third must hold CAMBER_THIRD_MIN_SHARE of the row's weight."""
    lo, hi = float(lat.min()), float(lat.max())
    span = hi - lo
    if span < CAMBER_MIN_SPAN_M:
        return False
    W = float(w.sum())
    low = float(w[lat <= lo + span / 3.0].sum())
    high = float(w[lat >= hi - span / 3.0].sum())
    return min(low, high) >= CAMBER_THIRD_MIN_SHARE * W


def _plane(lat, y, w, ds):
    """Weighted y = h + bank*lat (+ camber2*lat^2) + grade*ds, ds = distance
    from the row centre.

    Returns (h, bank, m, residuals, camber2): h is the height at the row
    centre and lat 0, bank the slope dh/dlat at lat 0; bank NaN (and h the
    height at the probes' mean lat m instead) when the probes span too little
    lateral range. camber2 is 0 unless the row passes _camber_gate and the
    lat^2 term lowers the weighted RMS residual by >= CAMBER_MIN_GAIN (spec
    2026-12-04-optimal-line §3.6); residuals are those of the model kept.
    None: too little weight.

    The grade term is not in the plan's "y = h + bank*lat": without it the
    five-row (10 m) window sees the hill as scatter - on the synthetic ring's
    4 % grade ~7 % of perfectly clean probes landed beyond OUTLIER_M and were
    dropped, and wherever one lap's samples sat a little further along the
    window than another lap's, the grade leaked into the bank. On a real 10-18 %
    climb (Eau Rouge) the outlier cut would reject most of a row.
    """
    W = float(w.sum())
    if W < MIN_FIT_WEIGHT:
        return None
    m = float((w * lat).sum() / W)
    x = lat - m
    cols = [np.ones_like(lat)]
    has_bank = math.sqrt(float((w * x ** 2).sum() / W)) >= MIN_LAT_STD_M
    if has_bank:
        cols.append(x)
    dm = float((w * ds).sum() / W)
    if math.sqrt(float((w * (ds - dm) ** 2).sum() / W)) >= MIN_DS_STD_M:
        cols.append(ds)
    sw = np.sqrt(w)

    def solve(cs):
        A = np.stack(cs, axis=1)
        coef = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
        res = y - A @ coef
        return coef, res, math.sqrt(float((w * res ** 2).sum() / W))

    coef, res, rms = solve(cols)
    if not has_bank:
        return float(coef[0]), math.nan, m, res, 0.0
    c0, b1, c2 = float(coef[0]), float(coef[1]), 0.0
    # WHY the 1e-6 floor: on noise-free planar probes both residuals are ~0
    # and any "gain" is round-off.
    if rms > 1e-6 and _camber_gate(lat, w):
        q_coef, q_res, q_rms = solve(cols + [x ** 2])
        if q_rms <= (1.0 - CAMBER_MIN_GAIN) * rms:
            c0, b1, c2 = float(q_coef[0]), float(q_coef[1]), float(q_coef[-1])
            res = q_res
    # c0 + b1*x + c2*x^2 with x = lat - m, moved to lat 0
    return c0 - b1 * m + c2 * m * m, b1 - 2.0 * c2 * m, m, res, c2

def _row_centres(length_m: float, rows: int, step: float) -> np.ndarray:
    c = (np.arange(rows) + 0.5) * step
    c[-1] = (step * (rows - 1) + length_m) / 2.0   # the last row may be short
    return c


def _periodic_fill(v: np.ndarray, rows: int) -> np.ndarray:
    ok = np.isfinite(v)
    if not ok.any():
        return np.zeros(rows)
    x = np.arange(rows, dtype=float)
    return np.interp(x, x[ok], v[ok], period=rows)


def build_layout_topography(probes: list[ProbeSet], length_m: float) -> dict | None:
    """Fit one layout's grid from every probe set of that layout (see the
    module docstring and the plan, Task 3, for the algorithm). None when
    there are neither height probes nor paint."""
    L = float(length_m)
    step = ROW_STEP_M
    N = int(math.ceil(L / step))
    def cat(attr):
        return (np.concatenate([np.asarray(getattr(p, attr), float) for p in probes])
                if probes else _empty())

    s, lat, y, w = cat("s"), cat("lat"), cat("y"), cat("w")
    ok = np.isfinite(s) & np.isfinite(lat) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    s, lat, y, w = s[ok], lat[ok], y[ok], w[ok]
    ps, plat, pkind = cat("paint_s"), cat("paint_lat"), cat("paint_kind")
    pok = np.isfinite(ps) & np.isfinite(plat)
    ps, plat, pkind = ps[pok], plat[pok], pkind[pok].astype(int)
    if len(s) == 0 and len(ps) == 0:
        return None

    s = np.mod(s, L)
    row = np.minimum((s // step).astype(int), N - 1)
    centres = _row_centres(L, N, step)
    order = np.argsort(row, kind="stable")
    starts = np.searchsorted(row[order], np.arange(N + 1))
    h_raw = np.full(N, np.nan)
    b_raw = np.full(N, np.nan)
    m_raw = np.zeros(N)
    # WHY 0 and not NaN + _periodic_fill: camber2 is fitted only where the
    # probes are wide enough, which on racing laps is nowhere; filling a gap
    # from the nearest cambered row would invent curvature across the width
    # where nobody measured it. Rows without their own camber2 are flat (0).
    c_raw = np.zeros(N)
    for r in range(N):
        qs = sorted({(r + k) % N for k in range(-FIT_WINDOW_ROWS, FIT_WINDOW_ROWS + 1)})
        idx = np.concatenate([order[starts[q]:starts[q + 1]] for q in qs])
        if len(idx) == 0:
            continue
        # signed distance from this row's centre, across the start/finish wrap
        ds = np.mod(s[idx] - centres[r] + L / 2, L) - L / 2
        fit = _plane(lat[idx], y[idx], w[idx], ds)
        if fit is None:
            continue
        good = np.abs(fit[3]) <= OUTLIER_M
        if not good.all():
            refit = _plane(lat[idx][good], y[idx][good], w[idx][good], ds[good])
            fit = refit if refit is not None else fit
        h_raw[r], b_raw[r], m_raw[r], c_raw[r] = fit[0], fit[1], fit[2], fit[4]

    has_heights = bool(np.isfinite(h_raw).any())
    bank = _periodic_fill(b_raw, N)
    camber2 = (gaussian_filter1d(c_raw, SMOOTH_BANK_ROWS, mode="wrap")
               if has_heights else np.zeros(N))
    # rows fitted without a bank of their own: h was their mean at lat m;
    # move it to lat 0 with the neighbouring bank (and the smoothed camber2
    # that lookup_height will add there, 0 unless a cambered row is near)
    flat_rows = np.isfinite(h_raw) & ~np.isfinite(b_raw)
    h_raw[flat_rows] -= (bank[flat_rows] * m_raw[flat_rows]
                         + camber2[flat_rows] * m_raw[flat_rows] ** 2)
    h = _periodic_fill(h_raw, N)
    if has_heights:
        h = gaussian_filter1d(h, SMOOTH_H_ROWS, mode="wrap")
        bank = gaussian_filter1d(bank, SMOOTH_BANK_ROWS, mode="wrap")
    else:
        h, bank = np.zeros(N), np.zeros(N)

    count = np.bincount(row, minlength=N)
    lat_min = np.full(N, np.inf)
    lat_max = np.full(N, -np.inf)
    np.minimum.at(lat_min, row, lat)
    np.maximum.at(lat_max, row, lat)
    lat_min[count == 0] = 0.0
    lat_max[count == 0] = 0.0

    prow = np.minimum((np.mod(ps, L) // step).astype(int), N - 1)
    pcell = np.round(plat / PAINT_CELL_M).astype(int)
    cells: dict[tuple[int, int], Counter] = {}
    for key, k in zip(zip(prow.tolist(), pcell.tolist()), pkind.tolist()):
        cells.setdefault(key, Counter())[k] += 1
    paint = []
    for (r, c), cnt in sorted(cells.items()):
        if sum(cnt.values()) >= 2:
            kind = max(cnt.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            paint.append([int(r), int(c), int(kind)])

    rnd = lambda a: [round(float(v), 3) for v in a]
    return {
        "length_m": round(L, 3),
        "row_step_m": step,
        "rows": N,
        "h": rnd(h),
        "bank": rnd(bank),
        # optional (schema 1; files without it read as 0). 5 decimals: a
        # useful camber2 is ~0.001-0.01 /m, 3 would keep one digit of it.
        "camber2": [round(float(v), 5) for v in camber2],
        "n": [int(v) for v in count],
        "lat_min": rnd(lat_min),
        "lat_max": rnd(lat_max),
        "paint_cell_m": PAINT_CELL_M,
        "paint": paint,
        "has_heights": has_heights,
        "coverage": round(float(np.mean(count > 0)), 3),
    }


# ── Lookups ──────────────────────────────────────────────────────────────────

def _interp_rows(layout: dict, key: str, s: np.ndarray) -> np.ndarray:
    """Row value `key` at s, periodic. A missing optional key (camber2 in
    files built before it existed) reads 0."""
    if key not in layout:
        return np.zeros(np.shape(np.asarray(s, dtype=float)))
    L = float(layout["length_m"])
    c = _row_centres(L, int(layout["rows"]), float(layout["row_step_m"]))
    return np.interp(np.mod(np.asarray(s, dtype=float), L), c,
                     np.asarray(layout[key], dtype=float), period=L)


def lookup_height(layout: dict, s: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Ground height h(s) + bank(s)*lat + camber2(s)*lat^2, periodic in s."""
    lat = np.asarray(lat, float)
    return (_interp_rows(layout, "h", s) + _interp_rows(layout, "bank", s) * lat
            + _interp_rows(layout, "camber2", s) * lat * lat)


def cross_slope(layout: dict, s: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Local bank dh/dlat at (s, lat): bank(s) + 2*camber2(s)*lat (spec §3.6).
    Equals grade_bank's bank wherever camber2 is 0 or lat is 0."""
    return (_interp_rows(layout, "bank", s)
            + 2.0 * _interp_rows(layout, "camber2", s) * np.asarray(lat, float))


def grade_bank(layout: dict, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(dh/ds, bank) at s, both at lat 0 (the centre path). The grade is a
    central difference over one row each side of s on the interpolated
    height. Off the centre path use cross_slope for the local bank."""
    s = np.asarray(s, dtype=float)
    d = float(layout["row_step_m"])
    grade = (_interp_rows(layout, "h", s + d) - _interp_rows(layout, "h", s - d)) / (2 * d)
    return grade, _interp_rows(layout, "bank", s)


def paint_at(layout: dict, s: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Paint kind of the cell under (s, lat); 0 where none."""
    L = float(layout["length_m"])
    step = float(layout["row_step_m"])
    cell_m = float(layout["paint_cell_m"])
    table = {(int(r), int(c)): int(k) for r, c, k in layout.get("paint", [])}
    s = np.asarray(s, dtype=float)
    rows = np.minimum((np.mod(s, L) // step).astype(int), int(layout["rows"]) - 1)
    cells = np.round(np.asarray(lat, dtype=float) / cell_m).astype(int)
    return np.array([table.get((r, c), 0) for r, c in zip(rows.tolist(), cells.tolist())],
                    dtype=int)


# ── Per-track build, files, loader ───────────────────────────────────────────

TOPOGRAPHY_SCHEMA = 1
LAYOUT_TOLERANCE = 0.03          # laps this close in length share a layout
# The plan said 40 s; the 1200 m synthetic ring laps in 30 s and no LMU circuit
# has a lap under a minute, so 25 s still rejects only fragments.
MIN_LAP_S, MAX_LAP_S = 25.0, 600.0
TOPOGRAPHY_GRID_HZ = 50.0


def topography_path(slug: str) -> Path:
    from .track_reference import _reference_dir
    return _reference_dir() / f"{slug}.topography.json"


def slug_for_track(track_name: str) -> str | None:
    from .track_catalog import find_entry
    entry = find_entry(track_name)
    return entry["slug"] if entry else None


def _lap_length_m(lap) -> float | None:
    """Lap length from the game's Lap Dist. Its last pre-wrap 10 Hz row is
    0-0.1 s short of the line (half a step on average), so add that."""
    raw = getattr(lap, "lap_dist_raw", None)
    if raw is None or len(raw) == 0 or not np.isfinite(raw).any():
        return None
    gs = lap.channels.get("Ground Speed")
    v_ms = float(np.nanmean(np.asarray(gs, float)[-10:])) / 3.6 if gs is not None else 0.0
    return float(np.nanmax(raw)) + 0.05 * v_ms


def _group_by_length(lengths: list[float]) -> list[list[int]]:
    """Indices grouped so every member is within LAYOUT_TOLERANCE of the
    group's shortest."""
    groups: list[list[int]] = []
    for i in sorted(range(len(lengths)), key=lambda k: lengths[k]):
        if groups and lengths[i] <= lengths[groups[-1][0]] * (1 + LAYOUT_TOLERANCE):
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def _read_other_cars(path: Path) -> np.ndarray:
    import duckdb
    con = duckdb.connect(str(path), read_only=True)
    try:
        rows = con.execute('SELECT ts, slot, pos_x, pos_y, pos_z, lap_dist, path_lateral, '
                           'in_pits FROM "Other Cars" ORDER BY ts, slot').fetchall()
    except Exception:
        return np.zeros((0, 8))          # legacy file: no table
    finally:
        con.close()
    return np.asarray(rows, dtype=float).reshape(-1, 8)


def pit_lap_numbers(boundaries: list, pit_events: list) -> set[int]:
    """Lap numbers whose [start, end) overlaps an In Pits = 1 interval.

    boundaries: [(lap_number, start_ts, end_ts or None)] as
    telemetry._get_lap_boundaries gives them (None: the open last lap).
    pit_events: [(ts, value)] of the `In Pits` event table, on change; the
    last interval stays open to the end of the file."""
    on, intervals = None, []
    for ts, v in sorted(pit_events):
        if v and on is None:
            on = float(ts)
        elif not v and on is not None:
            intervals.append((on, float(ts)))
            on = None
    if on is not None:
        intervals.append((on, math.inf))
    out = set()
    for num, a, b in boundaries:
        b = math.inf if b is None else float(b)
        if any(p0 < b and p1 > float(a) for p0, p1 in intervals):
            out.add(int(num))
    return out


def _read_pit_laps(path: Path) -> set[int] | None:
    """Lap numbers of this file that touched the pits; None when the file
    has no `In Pits` table (LMU's native export, very old recordings)."""
    import duckdb
    from .telemetry import _get_lap_boundaries
    con = duckdb.connect(str(path), read_only=True)
    try:
        try:
            ev = con.execute('SELECT ts, value FROM "In Pits" ORDER BY ts').fetchall()
        except Exception:
            return None
        return pit_lap_numbers(_get_lap_boundaries(con), ev)
    finally:
        con.close()


def topography_files(session_files: list, kept_files: list) -> list[Path]:
    """The input files of one track's topography fit: every session file, plus
    each kept file (metadata KeptFromFile) whose original is not among them.

    WHY (spec 4.3 "Topography"): a kept lap is the same lap as lap KeptLap of
    its original; fitting both would give that lap double weight. Once the
    original is cleaned out of the sessions folder, the kept lap is the only
    copy and must feed the fit. Files in the kept-laps folder without
    KeptFromFile (someone else's laps put there by hand) are not ours and are
    left out, as before this folder was read. Metadata is read read-only; an
    unreadable kept file is left out (build_topography would skip it too)."""
    import duckdb                       # local, like the other file readers here
    sessions = [Path(f) for f in session_files]
    names = {p.name for p in sessions}
    out = list(sessions)
    for f in kept_files:
        f = Path(f)
        try:
            con = duckdb.connect(str(f), read_only=True)
            try:
                meta = dict(con.execute("SELECT key, value FROM metadata").fetchall())
            finally:
                con.close()
        except Exception as e:
            print(f"  {f.name}: skipped ({type(e).__name__}: {e})")
            continue
        origin = meta.get("KeptFromFile")
        if origin and origin not in names:
            out.append(f)
    return out


def build_topography(files: list[Path], slug: str, display_name: str) -> dict | None:
    """Fit every layout of one track from all its recordings (see the plan,
    Task 4). None when nothing gave heights or paint."""
    from .telemetry import load_telemetry_file
    laps_info = []                    # dicts: lap, file index, basis, length
    other_by_file: dict[int, np.ndarray] = {}
    pose_ok: dict[int, bool] = {}
    no_pit_flag: dict[int, bool] = {}
    for fi, f in enumerate(files):
        f = Path(f)
        try:
            laps = load_telemetry_file(f, grid_hz=TOPOGRAPHY_GRID_HZ)
        except Exception as e:                    # one damaged file must not stop the track
            print(f"  {f.name}: skipped ({type(e).__name__}: {e})")
            continue
        usable = [l for l in laps if l.is_complete and MIN_LAP_S <= l.lap_time_s <= MAX_LAP_S
                  and _lap_length_m(l)]
        basis, had_matrix = None, False
        for lap in usable:
            had_matrix = had_matrix or ("Ori R0X" in lap.channels)
            basis = lap_pose_basis(lap)
            if basis is not None:
                break
        pose_ok[fi] = basis is not None
        if basis is not None:
            print(f"  {f.name}: pose: {basis.axis_kind}s, fwd alignment {basis.fwd_alignment:.2f}")
        else:
            why = ("orientation matrix does not follow the direction of travel" if had_matrix
                   else "no orientation channels (recorded before pose)")
            print(f"  {f.name}: pose refused: {why}")
        # BUG FIX / PREVIOUSLY: every complete lap fed the fit, out-laps and
        # in-laps included. LMU reports Lap Dist / Path Lateral on the
        # pit-exit road as if it were the track, and at COTA that road climbs
        # beside the T1 hill 2.35 m below it, at Path Lateral ~0 while the
        # racing laps run at ~+4 m: the per-row plane read the step as a
        # 25-30 deg bank. The In Pits flag clears at the speed-limit line,
        # long before the road merges, so dropping flagged samples is not
        # enough. Fix: leave out every lap that touched the pits (out-laps
        # and in-laps; their purpose is tyre warm-up, not the line), for
        # heights and paint alike. Files without an In Pits table keep all
        # their laps (counted in sources.files_without_pit_flag).
        pit_laps = _read_pit_laps(f)
        no_pit_flag[fi] = pit_laps is None
        for lap in usable:
            laps_info.append({"lap": lap, "file": fi, "basis": basis, "length": _lap_length_m(lap),
                              "pit": bool(pit_laps) and lap.lap_number in pit_laps})
        if usable:
            other_by_file[fi] = _read_other_cars(f)

    if not laps_info:
        return None
    layouts = []
    for group in _group_by_length([li["length"] for li in laps_info]):
        pit_n = sum(laps_info[i]["pit"] for i in group)
        members = [laps_info[i] for i in group if not laps_info[i]["pit"]]
        if not members:
            continue                    # only out-/in-laps of this length: nothing to trust
        length_m = float(np.median([m["length"] for m in members]))

        def cat(name):
            parts = [np.asarray(m["lap"].channels.get(name, []), float) for m in members]
            return np.concatenate(parts) if parts else np.zeros(0)
        surface = {w: cat(f"Surface Type {w}") for w in WHEELS}
        pl, te = cat("Path Lateral"), cat("Track Edge")
        if len(te) != len(pl):
            te = np.full(len(pl), np.nan)           # file without Track Edge: no evidence
        sign, conf, evidence = detect_lateral_sign(pl, te, surface)

        probes = [lap_probes(m["lap"], 0.0, sign, basis=m["basis"]) for m in members]
        files_here = sorted({m["file"] for m in members})
        other_n = 0
        for fi in files_here:
            rows = other_by_file.get(fi)
            if rows is not None and len(rows):
                op = other_car_probes(rows, length_m, sign)
                other_n += len(op.s)
                probes.append(op)
        lay = build_layout_topography(probes, length_m)
        if lay is None:
            continue
        lay["lateral_sign"] = {"value": sign, "confidence": conf, "evidence": evidence}
        lay["pose"] = {"files_with_pose": sum(pose_ok[fi] for fi in files_here),
                       "files_refused": sum(not pose_ok[fi] for fi in files_here)}
        lay["sources"] = {"files": len(files_here), "laps": len(members),
                          "other_car_samples": other_n, "pit_laps_excluded": int(pit_n),
                          "files_without_pit_flag": sum(no_pit_flag[fi] for fi in files_here)}
        layouts.append(lay)
    if not layouts:
        return None
    heights = [min(l["h"]) for l in layouts if l["has_heights"]]
    return {"schema": TOPOGRAPHY_SCHEMA, "slug": slug, "display_name": display_name,
            "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "datum_m": round(float(min(heights)), 3) if heights else 0.0,
            "layouts": layouts}


def save_topography(topo: dict) -> Path:
    p = topography_path(topo["slug"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(topo, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    return p


_CACHE: dict[str, tuple[int, dict]] = {}


def load_track_topography(track_name: str) -> dict | None:
    """The built topography file of this track (any layout), or None:
    unknown track or no file. Cached by mtime."""
    slug = slug_for_track(track_name)
    if not slug:
        return None
    p = topography_path(slug)
    try:
        mtime = p.stat().st_mtime_ns
    except OSError:
        return None
    hit = _CACHE.get(str(p))
    if hit is None or hit[0] != mtime:
        hit = (mtime, json.loads(p.read_text(encoding="utf-8")))
        _CACHE[str(p)] = hit
    return hit[1]


def load_topography(track_name: str, lap_length_m: float | None,
                    lap_max_s: float | None = None) -> tuple[dict, dict] | None:
    """(topography, layout) for an analysed lap, or None: unknown track, no
    file, or no layout fits the lap.

    A layout fits when its length is within 3 % of the lap's Lap Dist span (a
    different layout must not borrow another layout's heights) or, failing
    that, when the lap is partial and every Lap Dist it reached fits inside
    the layout (`lap_max_s`, see pick_layout_partial).
    BUG FIX / PREVIOUSLY: only the span was compared, so a partial lap (out-
    lap, in-lap, the session's last lap: often the lap /trackmap auto-picks)
    never matched and the chase view said "no elevation recorded for this
    track yet" on a track that had one (Sarthe lap 8, 131 s).
    """
    topo = load_track_topography(track_name)
    if topo is None:
        return None
    layout = pick_layout(topo, lap_length_m)
    if layout is None and lap_max_s is not None:
        layout = pick_layout_partial(topo, lap_max_s)
    return (topo, layout) if layout else None


def pick_layout_partial(topo: dict, lap_max_s: float) -> dict | None:
    """The layout a partial lap belongs to: every layout whose length (plus
    the 3 % tolerance) holds the furthest Lap Dist the lap reached is a
    candidate; the shortest of them is the closest. None when none holds it.

    Two layouts of one track that both hold the lap (a short and a long
    variant, the lap ended before they part) are told apart by nothing in
    Lap Dist; the closest is the better guess, and the same paint and heights
    sit under both where they share the track.
    """
    if not lap_max_s or not math.isfinite(lap_max_s):
        return None
    fits = [l for l in (topo.get("layouts") or [])
            if lap_max_s <= float(l["length_m"]) * (1 + LAYOUT_TOLERANCE)]
    return min(fits, key=lambda l: float(l["length_m"])) if fits else None


def pick_layout(topo: dict, lap_length_m: float | None,
                tolerance: float | None = LAYOUT_TOLERANCE) -> dict | None:
    """The layout of `topo` closest in length to the lap, within `tolerance`
    (relative; None = no limit, for a partial lap of a file's own track).
    Without a length: the best covered layout."""
    layouts = topo.get("layouts") or []
    if lap_length_m:
        near = [l for l in layouts
                if tolerance is None
                or abs(l["length_m"] - lap_length_m) <= tolerance * l["length_m"]]
        near.sort(key=lambda l: abs(l["length_m"] - lap_length_m))
    else:
        near = sorted(layouts, key=lambda l: -l.get("coverage", 0.0))
    return near[0] if near else None
