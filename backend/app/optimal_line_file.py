"""Optimal line per recording: the run, its cache and the comparison with a
driven lap (design 2026-12-04-optimal-line-design.md §6, §11 R2 / R3 / R4 /
R7 / R8 D3 / R9; plan Task 7).

WHY a module of its own (not optimal_line.py): optimal_line.py is the
optimiser and does no I/O; this module reads the recording, the corridor and
the topography, writes the cache and builds the comparison.

- run_file(path, store): ONE optimal line per FILE (R2): the car is
  store.car_for_lap(path, None) (the file's own trimmed car), the corridor and
  topography are the file's layout. Starts A (minimum curvature) and B (the
  file's best qualifying lap), then R4: every qualifying lap solved on its
  own clipped line; laps faster than the result become extra starts (at most
  3) of a second pass. V-T1 is then checked on every qualifying lap and a
  violation is recorded (and logged), never tolerated silently.
- The driven lines (start B, R4 starts, the analysed lap in compare) are the
  laps' 100 Hz positions retimed and projected on the corridor (HANDOFF rule
  of Task 5, the same code as line_validate / tools/optimal_line.py
  --validate), never raw Path Lateral.
- Cache: <profiles>/optimal_line/<file stem>_<fit fingerprint>_v<VERSION>.json;
  stale when the file (mtime, size), the fit fingerprint, the version, the
  corridor (slug, length, built, rows) or the topography identity changes.
- compare(...): §6 + R3 + R7 + R8 D3 for one lap's line.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import re
import time as _time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import grip_envelope as GE
from . import ideal_solver as SV
from . import line_geometry as LG
from . import line_validate as lv
from . import optimal_line as OL
from . import track_corridor as tcor
from . import track_topography as tt

# WHY its own version: the driven lines (start B, R4, V-T1's lap times) are
# built here; a change of them makes the cache stale without touching the
# optimiser's OPTIMAL_LINE_VERSION. 2 (12/9/2026): close_line keeps the lap's shape.
# 3 (12/10/2026): R11 envelope without contact spikes. 4: the cap is lateral only.
# 5: R12 yaw envelope in the cache. 6: survey entries + per-lap edit data.
FILE_VERSION = 6
PUBLIC_MARGIN = 0.995              # = ideal_lap.PUBLIC_MARGIN (spec R7)
CLIPPED_SHARE_MAX = 0.02           # R3: above this the comparison is low confidence
CAP_BIND_FRAC = 0.95               # R11 report: a point uses >= this share of the capped lateral capacity
EDIT_DT_MATERIAL_S = 0.05          # review fix round 1: driven_line's edits changing T_d by more are material
GAIN_UNCERTAIN_S = 0.3             # R8 D3: a lap gain below this is within the method's uncertainty
R4_EXTRA_MAX = 3                   # R4: at most 3 extra starts
R4_MIN_BUDGET_S = 120.0            # the R4 pass gets the rest of the budget, at least this
EDGE_TOL_M = 0.05                  # the optimal "sits on" a bound within this
EXTRAP_TOL_M = 0.25                # outside the driven lats by more than this: extrapolated
EDGE_SHARE_MEDIUM = 0.10           # more of the line on unknown / unstable edges: confidence <= medium
TURN_IN_FRAC = 0.3                 # §6: turn-in / exit where |kappa_h| > 30 % of the window's peak
CONF = ("high", "medium", "low")
WRAP_BLEND_M = 40.0                # close_line: the shortest blend (= line_validate.WRAP_EXCLUDE_M)
CLOSE_KAPPA_MAX = 2e-4             # close_line: added curvature at most (0.1 g at 250 km/h)
SMOOTHERSTEP_D2_MAX = 5.7735       # max |S''| of 6t^5 - 15t^4 + 10t^3
CLOSE_GAP_M = 4.0                  # close_line: rows this close to the line are refilled (Hermite)
CLOSE_FIT_M = 8.0                  # close_line: the end / start values from straight fits over this
# driven_line: the push inside the bounds decays over ~this. Measured on the
# laps that leave the corridor (review fix round 1): 6 m -> |dT_edit| up to
# 1.96 s, 10 m 0.97 s, 20 m 0.29 s, with kinks <= 7.6 deg
PUSH_LEN_M = 20.0
# Measured-lap repair (12/12/2026): a lap whose positions pass the same corridor
# s more than once (a spin, reversing, a projection jump off the track) or that
# leaves the track by so much that the push kinks it is bridged over that span.
REVERSE_TOL_M = 1.0                # behind the lap's running maximum s by more: driven twice
JUMP_STEP_M = 2.0                  # one 100 Hz sample going back more than this: a projection jump
REPAIR_MARGIN_M = 10.0             # bridge margin either side of a repaired span
T_EST_MIN_SHARE = 0.8              # recorded time below this x the driven model time: no t_est
REPAIR_ROUNDS = 4                  # kink-driven bridging: the margin doubles each round


class FileRefused(Exception):
    """run_file cannot run on this recording (no fit, no corridor, no laps)."""


def _cap(conf: str, at_most: str) -> str:
    return CONF[max(CONF.index(conf), CONF.index(at_most))]


# ── layouts (corridor + topography) ─────────────────────────────────────────

def default_layouts(track_name: str, lap_len_m: float | None):
    """(cor, cor_id, topo, topo_id) for a lap of this track; cor None when no
    corridor layout fits. topo None when the topography is missing or paint
    only (flat: heights unknown), as tools/optimal_line.py --validate."""
    cor = tcor.load_corridor(track_name, lap_len_m)
    if cor is None:
        return None, None, None, None
    slug = tt.slug_for_track(track_name)
    cor_id = {"slug": slug, "length_m": round(float(cor["length_m"]), 3), "rows": int(cor["rows"]),
              "built": cor.get("built")}
    topo, topo_id = None, None
    hit = tt.load_topography(track_name, lap_len_m)
    if hit is not None and hit[1] is not None and hit[1].get("has_heights"):
        topo = hit[1]
        topo_id = {"built": hit[0].get("built"), "length_m": topo.get("length_m"),
                   "rows": topo.get("rows")}
    return cor, cor_id, topo, topo_id


# ── cache ────────────────────────────────────────────────────────────────────

def _profiles_dir(profiles_dir=None) -> Path:
    if profiles_dir is not None:
        return Path(profiles_dir)
    from . import grip_profile
    return Path(grip_profile.PROFILES_DIR)


def _fp_tag(fp) -> str:
    return re.sub(r"[^A-Za-z0-9-]", "", str(fp))[:16] or "none"


def cache_path(profiles_dir, file_stem: str, fingerprint) -> Path:
    """<profiles>/optimal_line/<stem>_<fp>_v<VERSION>.json (spec R2)."""
    return Path(profiles_dir) / "optimal_line" / f"{file_stem}_{_fp_tag(fingerprint)}_v{OL.OPTIMAL_LINE_VERSION}.json"


def _file_stamp(path: Path) -> dict:
    st = path.stat()
    return {"mtime_ns": int(st.st_mtime_ns), "size": int(st.st_size)}


def stamp_matches(cached, now) -> bool:
    """The cached file stamp names the same recording as `now` (_file_stamp):
    the same size and the same mtime, where an mtime truncated or rounded to
    whole microseconds, milliseconds or seconds matches the full one.
    WHY: the tool runs on the host and writes the stamp from NTFS (100 ns);
    the endpoint reads the same file through the Docker bind mount
    (/data/sessions), whose file system may hand back a coarser mtime. A
    real change of the file (another size, or an mtime off by a second or
    more) still never matches."""
    if not isinstance(cached, dict) or not isinstance(now, dict):
        return False
    if cached.get("size") != now.get("size"):
        return False
    a, b = cached.get("mtime_ns"), now.get("mtime_ns")
    if not isinstance(a, int) or not isinstance(b, int):
        return False
    if a == b:
        return True
    for q in (10 ** 3, 10 ** 6, 10 ** 9):
        for coarse, fine in ((a, b), (b, a)):
            if coarse % q == 0 and coarse in ((fine // q) * q, ((fine + q // 2) // q) * q):
                return True
    return False


def _car(store, path):
    from .ideal_store import Refusal
    got = store.car_for_lap(path, None)
    if isinstance(got, Refusal):
        return None, None, got.reason
    return got[0], got[1], None


def load_cached(path, store, layouts=None, profiles_dir=None, survey: dict | None = None) -> dict | None:
    """The cache of this recording, or None when missing or stale (file mtime /
    size, fit fingerprint, version, corridor or topography identity, the
    survey-list entries of the file, the R11 / R12 envelopes)."""
    path = Path(path)
    car, info, why = _car(store, path)
    if car is None:
        return None
    p = cache_path(_profiles_dir(profiles_dir), path.stem, info.get("fingerprint"))
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    try:
        if (data.get("version") != OL.OPTIMAL_LINE_VERSION or data.get("file_version") != FILE_VERSION
                or data.get("fingerprint") != info.get("fingerprint")
                or not stamp_matches(data.get("file_stamp"), _file_stamp(path))):
            return None
    except OSError:
        return None
    # PREVIOUSLY a lap listed as (or removed from) a survey lap after the run
    # kept the cache: its qualifying laps, starts and V-T1 were those of the
    # old list. Fix: the file's survey entries are part of the identity.
    if data.get("survey") != survey_token(path, survey):
        return None
    # a rebuilt corridor / topography makes the line stale too
    cor, cor_id, topo, topo_id = (layouts or default_layouts)(data.get("track"), data.get("layout_len_m"))
    if cor is None or cor_id != data.get("corridor") or topo_id != data.get("topography"):
        return None
    # R11: the group's laps changed -> another envelope -> stale (a store
    # without group reductions, as the tests' fake, is not checked)
    if getattr(store, "group_reductions", None) is not None:
        if file_envelopes(store, path) != (data.get("grip_envelope"), data.get("yaw_envelope")):
            return None
    return data


# ── the laps' lines on the corridor ──────────────────────────────────────────

def lap_lines(path, laps: list, cor: dict, spans: dict | None = None) -> dict:
    """{lap number: n per corridor row} from each lap's 100 Hz positions:
    the scoring channels retimed against the corridor
    (track_corridor.retime_laps_to_corridor), the positions projected on it
    (project_on_corridor) and put on the rows (line_validate.lap_line_offsets,
    POS_SMOOTH_S), as V-G's gate does. NOT clipped. Laps without positions are
    left out. The laps must be loaded at track_corridor.CORRIDOR_GRID_HZ; they
    are retimed in place. `spans` (a dict) receives {lap: revisit_spans(...)}
    for every lap placed (an empty list for a clean lap)."""
    tcor.retime_laps_to_corridor(path, laps, cor)
    out = {}
    for lap in laps:
        ch = lap.channels
        if "Pos X" not in ch or "Pos Z" not in ch:
            continue
        s, n = tcor.project_on_corridor(cor, lap.lap_dist_raw, ch["Pos X"], ch["Pos Z"])
        out[int(lap.lap_number)] = lv.lap_line_offsets(cor, lap.time_s, s, n, lv.POS_SMOOTH_S)
        if spans is not None:
            spans[int(lap.lap_number)] = revisit_spans(cor, s)
    return out


def revisit_spans(cor: dict, s) -> list:
    """[{kind, s0, s1}] (corridor s, s0 < s1 within [0, L]) where a lap's
    projected positions s come back over corridor s they already passed:
    kind 'reversed' (the car went back along the track: a spin, reversing)
    or 'jump' (one sample went back more than JUMP_STEP_M: the projection
    jumped, e.g. far off the track or in the pit lane).
    WHY (12/12/2026, COTA 11/09 L12, 143.8 s): the car spun at s ~ 2645,
    went back to s ~ 2614 and drove through again. lap_line_offsets keeps
    every sample whose s rose since the previous one, so both passes went
    into its interpolation and n zigzagged between them row by row (a row
    turning 101 deg): lap_time refused the line and the whole comparison of
    the lap was refused. The positions are real; only one line per s can be
    compared, so that span is bridged (bridge_spans) and said."""
    from .ideal_solver import unwrap_lap_dist
    L = float(cor["length_m"])
    s = np.asarray(s, float)
    s = s[np.isfinite(s)]
    if len(s) < 2:
        return []
    u = unwrap_lap_dist(s, L)
    m = np.maximum.accumulate(u)
    behind = u < m - REVERSE_TOL_M
    out = []
    if not behind.any():
        return out
    d = np.diff(behind.astype(int))
    starts = list(np.flatnonzero(d == 1) + 1) + ([0] if behind[0] else [])
    ends = list(np.flatnonzero(d == -1) + 1) + ([len(u)] if behind[-1] else [])
    for a, b in zip(sorted(starts), sorted(ends)):
        top = float(m[a])
        low = float(u[a:b].min())
        back = -np.diff(u[max(a - 1, 0):b])
        kind = "jump" if back.size and float(back.max()) > JUMP_STEP_M else "reversed"
        s0, s1 = max(low, 0.0), min(top, L)
        if s1 > s0:
            out.append({"kind": kind, "s0": s0, "s1": s1})
    # merge overlaps (a jump inside a spin: the span is one)
    out.sort(key=lambda x: x["s0"])
    merged = []
    for sp in out:
        if merged and sp["s0"] <= merged[-1]["s1"]:
            merged[-1]["s1"] = max(merged[-1]["s1"], sp["s1"])
            if sp["kind"] == "jump":
                merged[-1]["kind"] = "jump"
        else:
            merged.append(dict(sp))
    return merged


def _span_rows(cor: dict, s0: float, s1: float, margin: float) -> np.ndarray:
    L = float(cor["length_m"])
    return _in_window(OL._rows_s(cor), s0 - margin, s1 + margin, L)


def bridge_rows(n, mask) -> np.ndarray:
    """n with each contiguous run of masked rows (periodic) replaced by a
    cubic Hermite between the unmasked rows either side (their values, and
    slopes from the next unmasked row out). Every row masked: unchanged."""
    n = np.asarray(n, float).copy()
    mask = np.asarray(mask, bool)
    N = len(n)
    if not mask.any() or mask.all():
        return n
    r0 = int(np.flatnonzero(~mask)[0])           # roll so that row 0 is unmasked
    nr, mr = np.roll(n, -r0), np.roll(mask, -r0)
    i = 0
    while i < N:
        if not mr[i]:
            i += 1
            continue
        j = i
        while j < N and mr[j]:
            j += 1
        a, b = i - 1, j % N                      # unmasked rows either side
        h = (j - i) + 1
        ya, yb = nr[a], nr[b]
        ma = ya - nr[a - 1] if not mr[a - 1] else 0.0
        mb = nr[(b + 1) % N] - yb if not mr[(b + 1) % N] else 0.0
        t = np.arange(1, h) / h
        nr[i:j] = ((2 * t ** 3 - 3 * t ** 2 + 1) * ya + (t ** 3 - 2 * t ** 2 + t) * ma * h
                   + (-2 * t ** 3 + 3 * t ** 2) * yb + (t ** 3 - t ** 2) * mb * h)
        i = j
    return np.roll(nr, r0)


def bridge_spans(cor: dict, n, spans: list | None, margin: float = REPAIR_MARGIN_M) -> np.ndarray:
    """n bridged (bridge_rows) over each span (revisit_spans) +- margin."""
    if not spans:
        return np.asarray(n, float).copy()
    mask = np.zeros(len(np.asarray(n)), bool)
    for sp in spans:
        mask |= _span_rows(cor, float(sp["s0"]), float(sp["s1"]), margin)
    return bridge_rows(n, mask)


def _smootherstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


def close_line(cor: dict, n, blend_m: float = WRAP_BLEND_M, info: dict | None = None) -> tuple[np.ndarray, float]:
    """A lap's n made periodic, (closed n, blend length used); `info` (a dict)
    receives step_m (J) and blend_m.
    The step J = n(start) - n(end) across the start/finish line is shared out:
    + J/2 x S(.) on the last b metres, - J/2 x S(.) on the first b metres,
    S a smootherstep (zero slope and curvature at both ends), so the closed
    line is continuous and keeps the lap's own shape everywhere. The added
    curvature is at most J/2 x 5.77 / b^2; b = blend_m, longer for a large
    step so that it stays below CLOSE_KAPPA_MAX, at most L / 4.
    WHY: a lap's lat at its end is not its lat at its start (the car is not
    on the same line twice), so the closed line has a step at s = 0 that the
    car never drove: on the synthetic ring a 1.5 m step in one 2 m row turns
    44 deg there, and lap_time refuses the line (check_kinks).
    PREVIOUSLY (12/8) the rows within 40 m either side were replaced by a
    straight ramp in n from n(L - 40) to n(40). Road Atlanta 12/9: the lap
    swings 3.5 m in those 80 m (a real S out of the last corner, step only
    0.18 m); the ramp cut it and kinked at both ends (0.013 1/m), the model
    car slowed to 123 km/h at the line and T_d gained ~2 s that the driver
    never lost: the line gain came out 9.2 s on an 82 s lap. Fix: keep the
    lap's shape, smooth out only the step."""
    L = float(cor["length_m"])
    c = OL._rows_s(cor)
    n = np.asarray(n, float).copy()
    d = np.where(c > L / 2, c - L, c)                       # signed distance from the line
    # the values at the line from straight fits over CLOSE_FIT_M either side,
    # leaving out the CLOSE_GAP_M at the line. WHY not the last row: the
    # corridor's last row is a sliver at s ~ L (Road Atlanta 1.2 m, the
    # synthetic ring 0.01 m) whose n is the start's, not the end's.
    e = CLOSE_GAP_M
    fb = (d <= -e) & (d >= -e - CLOSE_FIT_M)
    fa = (d >= e) & (d <= e + CLOSE_FIT_M)
    if fb.sum() < 2 or fa.sum() < 2:
        if info is not None:
            info.update(step_m=0.0, blend_m=0.0)
        return n, 0.0
    pb, pa = np.polyfit(d[fb], n[fb], 1), np.polyfit(d[fa], n[fa], 1)
    J = float(np.polyval(pa, 0.0) - np.polyval(pb, 0.0))
    b = max(blend_m, math.sqrt(abs(J) * SMOOTHERSTEP_D2_MAX / (2.0 * CLOSE_KAPPA_MAX)))
    b = min(b, max(blend_m, L / 4.0))
    if info is not None:
        info.update(step_m=J, blend_m=b)
    before, after = (d < 0) & (d > -b), (d >= 0) & (d < b)
    n[before] += 0.5 * J * _smootherstep((d[before] + b) / b)
    n[after] -= 0.5 * J * _smootherstep((b - d[after]) / b)
    # the rows within e of the line: a cubic Hermite between the corrected
    # line at -e and +e (values and slopes of the straight fits there)
    corr = lambda x: 0.5 * J * (_smootherstep((x + b) / b) if x < 0 else -_smootherstep((b - x) / b))  # noqa: E731
    y0, y1 = float(np.polyval(pb, -e)) + corr(-e), float(np.polyval(pa, e)) + corr(e)
    m0, m1 = float(pb[0]), float(pa[0])
    near = np.abs(d) < e
    t = (d[near] + e) / (2 * e)
    h = 2 * e
    n[near] = ((2 * t ** 3 - 3 * t ** 2 + 1) * y0 + (t ** 3 - 2 * t ** 2 + t) * h * m0
               + (-2 * t ** 3 + 3 * t ** 2) * y1 + (t ** 3 - t ** 2) * h * m1)
    return n, b


def driven_line(cor: dict, n, spans: list | None = None) -> tuple[np.ndarray, float]:
    """(the drivable clipped line, clipped_share) of a lap's n (§11 R3).
    clipped_share is optimal_line.clip_to_bounds' (rows moved > 0.1 m by the
    plain clip). The line: closed (close_line), then pushed inside the bounds
    by the smallest smooth correction (_push_qp: min (D2 d)^2 + eps d^2 with
    the bounds as constraints, decay length PUSH_LEN_M). A lap inside the
    bounds is left as driven.
    PREVIOUSLY (12/8-12/10) the plain clip's correction was spread with a
    Gaussian (sigma 6 m) and added until every row was inside: the repeated
    spreading moved rows that were already inside by up to 5 m and changed
    T_d by +1.4 s (Road Atlanta L2), +2.2 / +2.4 s (COTA L6 / L8) against the
    closure-only line (review fix round 1, dT_edit). The QP push: -0.02,
    -0.24, -0.03 s there; the best laps of the three files need no push.
    WHY not the plain clip: the corridor's bounds step where an edge stops
    being known (real COTA: the left bound 8.1 m before the line, 0 after it;
    Road Atlanta's short last row 5.95 -> 0 m); a lap 3 m left of centre
    clipped there jumps 3 m in one 2 m row, a kink lap_time refuses.
    PREVIOUSLY (first draft of 12/8) the line was clipped to slope-limited
    bounds (0.1 m per m): on COTA every lap came out kinked (18-29 deg),
    because real lines cross the corridor centre at up to 0.65 m per m and the
    envelope bent lines that were INSIDE the bounds. Fix: only the rows the
    plain clip moves are corrected.
    `spans`: the lap's revisit_spans (bridged first, see driven_line_edit)."""
    e = driven_line_edit(cor, n, spans)
    return e["n"], e["clipped_share"]


def _push_qp(cor: dict, nc0: np.ndarray, length_m: float) -> np.ndarray:
    """The smallest smooth correction that brings nc0 inside the bounds:
    min sum (D2 d)^2 + eps sum d^2 subject to lo <= nc0 + d <= hi, D2 the
    periodic second difference per row, eps = (row step / length_m)^4 (the
    correction decays over ~length_m away from the rows it must move)."""
    lo, hi = OL._row_bounds(cor)
    if np.all(nc0 >= lo - 1e-9) and np.all(nc0 <= hi + 1e-9):
        return nc0.copy()
    from scipy import sparse
    N = len(nc0)
    r = np.arange(N)
    D2 = sparse.csr_matrix((np.concatenate([np.ones(N), -2 * np.ones(N), np.ones(N)]),
                            (np.concatenate([r, r, r]), np.concatenate([(r - 1) % N, r, (r + 1) % N]))),
                           shape=(N, N))
    eps = (float(cor["row_step_m"]) / length_m) ** 4
    H = (D2.T @ D2 + eps * sparse.identity(N, format="csr")).tocsr()
    d = OL._box_qp(H, np.zeros(N), lo - nc0, hi - nc0, OL.clip_to_bounds(cor, nc0)[0] - nc0, max_iter=400)
    return nc0 + d


def _kink_rows(cor: dict, n) -> np.ndarray:
    """Rows turning more than optimal_line.KINK_PEN_DEG (15 deg; the refusal
    is at KINK_MAX_DEG, 25). WHY the penalty threshold: driven laps turn at
    most 12.0 deg per row (COTA L20) and the push of a lap 8 m outside 7.6;
    Road Atlanta 10/26 L7 / L12 (an off 30 m left, the pit entry) bridged at
    25 kept rows of 19.6 / 20.9 deg that slow the model car where the driver
    was not even on the track."""
    px, pz = tcor.world_at(cor, OL._rows_s(cor), np.asarray(n, float))
    return np.degrees(np.abs(OL._row_turns(px, pz))) > OL.KINK_PEN_DEG


def _runs(mask: np.ndarray) -> list:
    """[(i, j)] periodic runs of True rows (j exclusive, may exceed N)."""
    N = len(mask)
    if not mask.any():
        return []
    if mask.all():
        return [(0, N)]
    r0 = int(np.flatnonzero(~mask)[0])
    m = np.roll(mask, -r0)
    out, i = [], 0
    while i < N:
        if m[i]:
            j = i
            while j < N and m[j]:
                j += 1
            out.append(((i + r0) % N, (i + r0) % N + (j - i)))
            i = j
        else:
            i += 1
    return out


def driven_line_edit(cor: dict, n, spans: list | None = None) -> dict:
    """driven_line with what it changed (review fix round 1, 12/10/2026):
    {n (the final line), closed (bridged and closed, before the push),
     clipped_share, close_step_m (J at the start/finish), close_blend_m,
     push_max_m (the largest |final - closed| over all rows),
     push_inside_max_m (the same over rows the closed line already had inside
     the bounds: the spread of a nearby correction), repaired ([{kind, s0, s1,
     len_m}]: the spans bridged), repaired_m (their total length)}. The time
    effect of the push is edit_dT_s.
    Repair (12/12/2026): first the lap's revisit_spans (`spans`) are bridged
    +- REPAIR_MARGIN_M (one line per s); then, if the pushed line still turns
    more than optimal_line.KINK_PEN_DEG at a row (_kink_rows), the run of rows the closed
    line has outside the bounds around each kinked row (kind 'off': the lap
    left the corridor, e.g. the pit lane, where the projection is ill-posed
    and a push of tens of metres folds the line) or the kinked rows
    themselves (kind 'kink') are bridged, the margin doubling for up to
    REPAIR_ROUNDS rounds. A line still kinked after that is returned as is
    (lap_time refuses it, with its reason). WHY: check_kinks protects the
    optimiser from lines no car can drive; a measured lap was driven, so a
    kink in it is a measurement / projection artefact or a span off the
    track, never a reason to refuse the lap's whole comparison."""
    L = float(cor["length_m"])
    rows_s = OL._rows_s(cor)
    step = float(cor.get("row_step_m") or (L / max(len(rows_s), 1)))
    share = OL.clip_to_bounds(cor, n)[1]
    lo, hi = OL._row_bounds(cor)
    spans = [{"kind": sp["kind"], "s0": float(sp["s0"]), "s1": float(sp["s1"])} for sp in (spans or [])]
    n0 = bridge_spans(cor, n, spans)
    # reported: the rows replaced (the span and its margins)
    repaired = [dict(sp, s0=sp["s0"] - REPAIR_MARGIN_M, s1=sp["s1"] + REPAIR_MARGIN_M) for sp in spans]
    ci: dict = {}
    nc0 = close_line(cor, n0, info=ci)[0]
    nf = OL.clip_to_bounds(cor, _push_qp(cor, nc0, PUSH_LEN_M))[0]
    margin = REPAIR_MARGIN_M
    for _ in range(REPAIR_ROUNDS):
        kr = _kink_rows(cor, nf)
        if not kr.any():
            break
        out_b = (nc0 < lo - 1e-9) | (nc0 > hi + 1e-9)
        mask = np.zeros(len(nc0), bool)
        N = len(nc0)
        k = max(1, int(math.ceil(margin / step)))
        mg = k * step
        for i, j in _runs(out_b):
            idx = np.arange(i, j) % N
            if kr[idx].any() or kr[(i - 1) % N] or kr[j % N]:
                mask[idx] = True
                repaired.append({"kind": "off", "s0": float(rows_s[i % N]) - mg, "s1": float(rows_s[(j - 1) % N]) + mg})
        for i in np.flatnonzero(kr & ~mask):
            mask[i] = True
            repaired.append({"kind": "kink", "s0": float(rows_s[i]) - mg, "s1": float(rows_s[i]) + mg})
        grown = mask.copy()
        for sh in range(1, k + 1):
            grown |= np.roll(mask, sh) | np.roll(mask, -sh)
        nc0 = bridge_rows(nc0, grown)
        nf = OL.clip_to_bounds(cor, _push_qp(cor, nc0, PUSH_LEN_M))[0]
        margin *= 2.0
    inside = (nc0 >= lo - 1e-9) & (nc0 <= hi + 1e-9)
    mv = np.abs(nf - nc0)
    rep = _merge_spans(repaired, L)
    return {"n": nf, "closed": nc0, "clipped_share": share,
            "close_step_m": float(ci.get("step_m", 0.0)), "close_blend_m": float(ci.get("blend_m", 0.0)),
            "push_max_m": float(mv.max()) if len(mv) else 0.0,
            "push_inside_max_m": float(mv[inside].max()) if inside.any() else 0.0,
            "repaired": rep, "repaired_m": float(sum(r["len_m"] for r in rep))}


def _merge_spans(spans: list, L: float) -> list:
    """Spans (s0 <= s1, or s0 > s1 across the start/finish) merged where they
    overlap, each with len_m; kinds joined ('reversed+off', ...)."""
    segs = []
    for sp in spans:
        s0, s1 = float(sp["s0"]) % L, float(sp["s1"]) % L
        if s1 < s0:                                         # across the line
            segs += [(s0, L, sp["kind"]), (0.0, s1, sp["kind"])]
        else:
            segs.append((s0, s1, sp["kind"]))
    segs.sort()
    out = []
    for s0, s1, k in segs:
        if out and s0 <= out[-1][1] + 1e-6:
            a, b, ks = out[-1]
            out[-1] = (a, max(b, s1), ks if k in ks.split("+") else ks + "+" + k)
        else:
            out.append((s0, s1, k))
    return [{"kind": k, "s0": round(a, 1), "s1": round(b, 1), "len_m": round(b - a, 1)} for a, b, k in out]


def edit_dT_s(car, cor: dict, topo, edit: dict, T_final: float | None = None) -> float | None:
    """T_d on the corrected line minus T_d on the closure-only line (same
    model): the time the push inside the bounds adds or removes. 0 when the
    push moved nothing; None when the closure-only line cannot be scored
    (kinked at a bound step: the reason the push exists)."""
    if edit["push_max_m"] < 1e-6:
        return 0.0
    try:
        T_c = OL.lap_time(car, cor, topo, edit["closed"])
    except ValueError:
        return None
    T_f = OL.lap_time(car, cor, topo, edit["n"]) if T_final is None else T_final
    return float(T_f - T_c)


def _edit_row(car, cor, topo, edit: dict, T_final: float | None) -> dict:
    dT = edit_dT_s(car, cor, topo, edit, T_final)
    return {"close_step_m": round(edit["close_step_m"], 3), "close_blend_m": round(edit["close_blend_m"], 1),
            "push_max_m": round(edit["push_max_m"], 3), "push_inside_max_m": round(edit["push_inside_max_m"], 3),
            "dT_edit_s": None if dT is None else round(dT, 4),
            "repaired": list(edit.get("repaired") or []), "repaired_m": round(float(edit.get("repaired_m") or 0.0), 1)}

def _load_laps(path: Path):
    from .telemetry import load_telemetry_file
    with contextlib.redirect_stdout(io.StringIO()):
        return load_telemetry_file(path, grid_hz=tcor.CORRIDOR_GRID_HZ)


def _gps_time(path: Path) -> np.ndarray:
    import duckdb
    try:
        con = duckdb.connect(str(path), read_only=True)
        try:
            return np.array(con.execute('SELECT value FROM "GPS Time" ORDER BY rowid').fetchall(), float).ravel()
        finally:
            con.close()
    except Exception:
        return np.zeros(0)


def survey_token(path, survey: dict | None = None) -> str:
    """The survey-list entries that apply to `path` (its own and, for a kept
    lap, its original's; ideal_state._survey_entries), as a cache token ('' =
    none). `survey` None reads the saved list."""
    from .ideal_state import _survey_entries
    if survey is None:
        try:
            survey = tcor.load_survey()
        except Exception:
            survey = {}
    return _survey_entries(Path(path), survey)[1]


def file_laps(path, survey: dict | None = None) -> tuple[list, list]:
    """(all laps, qualifying laps) of a recording on the corridor grid; pit and
    survey laps are not qualifying. FileRefused for an unusable file.
    `survey` None reads the saved survey list."""
    from .ideal_state import _survey_entries, qualifying_laps
    path = Path(path)
    try:
        laps = _load_laps(path)
    except Exception as e:
        raise FileRefused(f"recording unreadable: {type(e).__name__}: {e}")
    if not laps or "Pos X" not in laps[0].channels:
        raise FileRefused("no Pos X / Pos Z (LMU export or recorder v1)")
    # WHY: the first v4 recordings stamped rows on a ~5 Hz clock
    # (line_validate.clock_quantised): their positions cannot be placed in time
    if lv.clock_quantised(_gps_time(path)):
        raise FileRefused("legacy 5 Hz clock (GPS Time mostly repeats): the line cannot be put together")
    skip = set(tt._read_pit_laps(path) or set())
    if survey is None:
        try:
            survey = tcor.load_survey()
        except Exception:
            survey = {}
    # PREVIOUSLY only the file's own entry: a kept lap ignored its original's
    # survey entry, which ideal_state's reduction (the car fit) applies.
    # Fix: the same entries as the reduction (review fix round 1, 12/10/2026).
    for _, sv in _survey_entries(path, survey)[0]:
        if sv is None:                               # every lap of the file is a survey lap
            return laps, []
        skip |= set(sv)
    return laps, qualifying_laps(laps, skip)


def _lap_len(laps: list) -> float | None:
    ls = [tt._lap_length_m(l) for l in laps]
    ls = [x for x in ls if x]
    return float(np.median(ls)) if ls else None


def _lap_model_times(car, cor, topo, lines: dict, edits: dict | None = None,
                     spans: dict | None = None) -> tuple[dict, dict, dict]:
    """({lap: model time on its clipped line}, {lap: clipped share}, {lap: reason});
    `edits` (a dict) receives {lap: _edit_row} (what driven_line changed);
    `spans`: {lap: revisit_spans} from lap_lines."""
    times, clipped, bad = {}, {}, {}
    for k, n in lines.items():
        ed = driven_line_edit(cor, n, (spans or {}).get(k))
        clipped[k] = ed["clipped_share"]
        try:
            times[k] = OL.lap_time(car, cor, topo, ed["n"])
        except ValueError as e:
            bad[k] = str(e)
        if edits is not None:
            edits[k] = _edit_row(car, cor, topo, ed, times.get(k))
    return times, clipped, bad


def _lst(a, nd=6) -> list:
    return [round(float(v), nd) for v in np.asarray(a, float)]


def file_envelopes(store, path) -> tuple:
    """(lateral envelope R11, yaw-acceleration envelope R12) of `path`'s fit
    group (the reductions ideal_store fits the car from); (None, None) when
    the store cannot give them."""
    fn = getattr(store, "group_reductions", None)
    if fn is None:
        return None, None
    try:
        reds = fn(path)
    except Exception:
        return None, None
    return GE.lateral_envelope(reds), GE.yaw_envelope(reds)


def file_envelope(store, path) -> dict | None:
    return file_envelopes(store, path)[0]


def yaw_binding_share(car, cor: dict, topo, n) -> float:
    """R12: share of the solved line's grid points whose binding is `yaw`."""
    if not getattr(car, "has_yaw_cap", False):
        return 0.0
    return float(np.mean(_solved(car, cor, topo, n)["binding"] == "yaw"))


def cap_binding_share(car, cor: dict, topo, n) -> float:
    """Share of the line's grid points where the R11 cap binds: the envelope
    is below the uncapped capacity of an axle AND the point uses at least
    CAP_BIND_FRAC of the capped lateral capacity (grip-limited there)."""
    if not isinstance(car, GE.CappedCar):
        return 0.0
    sl = _solved(car, cor, topo, n)
    ln, v = sl["ln"], sl["v"]
    gy = np.asarray(ln["ks"], float) * v * v / SV.G + np.asarray(ln["gy0"], float)
    gz = np.clip(np.asarray(ln["kv"], float) * v * v / SV.G + np.asarray(ln["gz0"], float), SV.GZ_MIN, SV.GZ_MAX)
    # gx 0: the load transfer of the longitudinal demand moves A_j by a few %
    z = np.zeros_like(v)
    Af, Ar = car.axles(v, z, gy, gz)                         # the tyres' own (uncapped)
    Lf, Lr = car.lateral_capacity(v, z, gy, gz)              # min(A_j, env(v))
    lat = np.minimum(Lf, Lr)
    bind = (lat < np.minimum(Af, Ar)) & (np.abs(gy) >= CAP_BIND_FRAC * lat)
    return float(np.mean(bind))


def run_file(path, store, log=print, *, layouts=None, profiles_dir=None, budget_s: float | None = None,
             workers: int | None = None, max_iter: int | None = None, round_min_gain_s: float | None = None,
             apex_probes: bool = True, source: str = "sessions", envelope: dict | None = None,
             yaw_env: dict | None = None, survey: dict | None = None) -> dict:
    """The optimal line of one recording (spec R2, R4), written to the cache
    and returned as the cache dict:
    {version, file, file_stamp, fingerprint, track, slug, layout_len_m,
     corridor, topography, public_key, n[], time_s, converged, deterministic,
     time_range_s, converged_times_s, converged_lines, start, via, starts,
     extra_starts, laps {lap: time_model_s}, laps_clipped_share,
     laps_refused, lap_times_s {lap: recorded}, best_lap, v_t1, budget_s,
     elapsed_s, stopped, built}.
    `budget_s` (None: optimal_line.default_budget_s, spec R9) is the file's
    whole budget: the R4 pass gets what is left, at least R4_MIN_BUDGET_S.
    FileRefused without a fit, a corridor or qualifying laps."""
    from .car_identity import identify_car
    t0 = _time.time()
    path = Path(path)
    car, info, why = _car(store, path)
    if car is None:
        raise FileRefused(f"no car fit: {why}")
    # R11: grip capped at what the car has shown, for the optimal line AND
    # every driven line (T_d, V-T1, R4 starts)
    # R12: and the speed limited where the line tightens faster than the car's
    # shown yaw acceleration (same wrapper, the same for every line)
    g_env, g_ya = (None, None) if (envelope is not None and yaw_env is not None) else file_envelopes(store, path)
    env = envelope if envelope is not None else g_env
    ya = yaw_env if yaw_env is not None else g_ya
    if env is not None or ya is not None:
        car = GE.CappedCar(car, env, ya)
    if env is None:
        log(f"[optimal-line] {path.name}: no lateral envelope (R11): grip NOT capped")
    if ya is None:
        log(f"[optimal-line] {path.name}: no yaw-acceleration envelope (R12): no yaw limit")
    laps, qual = file_laps(path, survey)
    if not qual:
        raise FileRefused("no qualifying lap")
    track = qual[0].track_name
    lap_len = _lap_len(qual)
    cor, cor_id, topo, topo_id = (layouts or default_layouts)(track, lap_len)
    if cor is None:
        raise FileRefused(f"no corridor for {track} ({lap_len} m): run BUILD_TRACK_REFERENCE.ps1 --corridor-only")
    cor_a, topo_a = OL._arrays(cor), OL._arrays(topo)
    sp: dict = {}
    lines = lap_lines(path, qual, cor, spans=sp)
    if not lines:
        raise FileRefused("no qualifying lap with positions")
    best = min((l for l in qual if int(l.lap_number) in lines), key=lambda l: l.lap_time_s)
    bk = int(best.lap_number)
    budget = OL.default_budget_s(cor) if budget_s is None else float(budget_s)
    kw = dict(log=log, workers=workers, max_iter=max_iter, round_min_gain_s=round_min_gain_s,
              apex_probes=apex_probes)
    log(f"[optimal-line] {path.name}: {len(qual)} qualifying laps, best L{bk} {best.lap_time_s:.3f} s, "
        f"budget {budget:.0f} s, fit {info.get('fingerprint')}")
    starts = {"A": OL.min_curvature(cor_a), "B": driven_line(cor_a, lines[bk], sp.get(bk))[0]}
    res = OL.optimise(car, cor_a, topo_a, starts, budget_s=budget, **kw)
    conv_t = {k: float(v) for k, v in res["converged_times_s"].items()}
    conv_n = {k: np.asarray(v, float) for k, v in res["converged_lines"].items()}
    n_opt, T_opt = np.asarray(res["n"], float), float(res["time_s"])
    meta = dict(converged=res["converged"], deterministic=res["deterministic"], start=res["start"],
                via=res["via"], stopped=dict(res["stopped"]), starts=dict(res["starts"]))

    # R4: every qualifying lap on its own clipped line; faster ones are extra starts
    edits: dict = {}
    times, clipped, bad = _lap_model_times(car, cor_a, topo_a, lines, edits, sp)
    # 12/12/2026: a lap with a bridged span is partly not the driven line: its
    # model time is kept (and said in laps_edit) but it is neither an R4
    # start nor checked by V-T1 (listed in v_t1.repaired)
    repaired = {k for k, e in edits.items() if e.get("repaired")}
    faster = sorted((T, k) for k, T in times.items() if T < T_opt and k != bk and k not in repaired)
    extra = [k for _, k in faster[:R4_EXTRA_MAX]]
    if extra:
        log(f"[optimal-line] R4: laps {extra} beat the line ({T_opt:.4f} s): extra starts")
        rest = max(budget - (_time.time() - t0), R4_MIN_BUDGET_S)
        st2 = {"P1": n_opt}
        st2.update({f"L{k}": driven_line(cor_a, lines[k], sp.get(k))[0] for k in extra})
        res2 = OL.optimise(car, cor_a, topo_a, st2, budget_s=rest, **kw)
        for k, v in res2["converged_times_s"].items():
            conv_t[f"r4:{k}"] = float(v)
            conv_n[f"r4:{k}"] = np.asarray(res2["converged_lines"][k], float)
        if float(res2["time_s"]) <= T_opt:
            n_opt, T_opt = np.asarray(res2["n"], float), float(res2["time_s"])
            meta.update(converged=res2["converged"], start="r4:" + res2["start"], via=res2["via"])
        meta["deterministic"] = meta["deterministic"] and res2["deterministic"]
        meta["stopped"].update({f"r4:{k}": v for k, v in res2["stopped"].items()})
        meta["starts"].update({f"r4:{k}": v for k, v in res2["starts"].items()})
    # the cached time is the public lap_time of the (clipped) result
    T_opt = OL.lap_time(car, cor_a, topo_a, n_opt)
    # V-T1 (R4): every qualifying lap is at least as slow as the line
    viol = {k: round(T_opt - T, 6) for k, T in times.items() if T < T_opt - 1e-6 and k not in repaired}
    if repaired:
        log(f"[optimal-line] laps {sorted(repaired)} bridged over spans (spin / off / projection): "
            f"not V-T1 checked, no R4 start")
    if viol:
        log(f"[optimal-line] V-T1 FAILED on laps {sorted(viol)} (by {viol} s): investigate")
    # PREVIOUSLY a lap lap_time refused (kinked line) was simply not compared,
    # so V-T1 read ok with every lap refused (first COTA run, 12/8/2026). Fix:
    # a refused lap is unchecked, and V-T1 is not ok while any lap is.
    if bad:
        log(f"[optimal-line] V-T1 unchecked on laps {sorted(bad)}: {bad}")
    # Task 9 review fix round 1: a range only over CONVERGED results that
    # include the headline line; an unconverged headline has none (a headline
    # outside its own range is never written)
    rng = None
    if meta["converged"] and conv_t:
        ts = list(conv_t.values()) + [T_opt]
        rng = [min(ts), max(ts)]
    cap_share = cap_binding_share(car, cor_a, topo_a, n_opt) if env is not None else None
    yaw_share = yaw_binding_share(car, cor_a, topo_a, n_opt) if ya is not None else None
    ident = identify_car(dict(qual[0].meta), qual[0].car_name)
    try:
        from .session_index import file_entry
        entry = file_entry(path, source)
    except Exception:
        entry = {}
    out = {
        "version": OL.OPTIMAL_LINE_VERSION, "file_version": FILE_VERSION, "file": path.name, "file_stamp": _file_stamp(path),
        "fingerprint": info.get("fingerprint"), "fit_confidence": info.get("confidence"),
        "track": track, "slug": entry.get("track_slug") or (cor_id or {}).get("slug"),
        "layout_len_m": lap_len, "corridor": cor_id, "topography": topo_id,
        "public_key": {"slug": entry.get("track_slug"), "layout_len_m": entry.get("layout_len_m"),
                       "car_model": ident.model, "car_class": ident.car_class,
                       "game_version": ident.game_version},
        "n": _lst(n_opt), "time_s": T_opt, "time_range_s": rng,
        "converged_times_s": conv_t, "converged_lines": {k: _lst(v) for k, v in conv_n.items()},
        **meta, "extra_starts": extra,
        "laps": {str(k): v for k, v in times.items()},
        "laps_clipped_share": {str(k): v for k, v in clipped.items()},
        # review fix round 1: what driven_line changed per lap and its time effect
        "laps_edit": {str(k): v for k, v in edits.items()},
        "laps_refused": {str(k): v for k, v in bad.items()},
        "survey": survey_token(path, survey),
        "lap_times_s": {str(int(l.lap_number)): float(l.lap_time_s) for l in qual},
        "best_lap": bk,
        "v_t1": {"ok": not viol and not bad, "violations": {str(k): v for k, v in viol.items()},
                 "unchecked": sorted(int(k) for k in bad), "repaired": sorted(int(k) for k in repaired)},
        "grip_envelope": env, "cap_binding_share": None if cap_share is None else round(cap_share, 4),
        "yaw_envelope": ya, "yaw_binding_share": None if yaw_share is None else round(yaw_share, 4),
        "budget_s": budget, "elapsed_s": round(_time.time() - t0, 1),
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    p = cache_path(_profiles_dir(profiles_dir), path.stem, info.get("fingerprint"))
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name("." + p.name + ".tmp")
    tmp.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    tmp.replace(p)
    log(f"[optimal-line] {path.name}: T_opt {T_opt:.4f} s ({'converged' if out['converged'] else 'NOT converged'}), "
        f"range {rng}, V-T1 {'ok' if not viol else 'FAILED'}, {out['elapsed_s']:.0f} s -> {p.name}")
    return out


# ── corner windows on the corridor ──────────────────────────────────────────

def corner_windows(track_name: str, layout_name: str, lap_len: float | None, cor: dict, topo, n_ref) -> list:
    """[(n, name, s0, s1)] in corridor s: the ideal lap's corner windows
    (ideal_lap._corner_windows: the track reference, else curvature runs split
    at the map's labels) found in game Lap Dist and scaled to the corridor's
    length. The curvature runs come from the line n_ref through the corridor
    (line_from_offsets: lap_dist and ks), NOT through ideal_lap's own line
    helpers (ideal_lap.py's line ignores gy0)."""
    from . import ideal_lap as IL
    L = float(cor["length_m"])
    ln = LG.line_from_offsets(cor, topo, np.asarray(n_ref, float))
    # WHY scale: corridor s is the game's Lap Dist retimed; its length is the
    # layout's median lap, within a few tenths of a % of this file's laps
    k = L / float(lap_len) if lap_len else 1.0
    lnd = {"lap_dist_mono": np.asarray(ln["lap_dist"]) / k, "ks": np.asarray(ln["ks"])}
    labels = IL.map_labels_for(track_name, layout_name, lap_len)
    wins, _src = IL._corner_windows(track_name, lap_len, lnd, lap_len or L, map_labels=labels)
    return [(int(n), str(name), float(s0) * k, float(s1) * k) for n, name, s0, s1 in wins]


# ── compare (§6, R3, R7, R8 D3) ──────────────────────────────────────────────

def _solved(car, cor, topo, n) -> dict:
    OL.check_kinks(cor, n)
    ln = LG.line_from_offsets(cor, topo, np.asarray(n, float))
    sol = SV.solve(car, ln, OL.MODE, clamp=False, tables=OL._ChunkedTables(car, fast=False))
    v = np.asarray(sol["v"], float)
    dt = 2.0 * float(ln["ds"]) / (v + np.roll(v, -1))       # segment i -> i + 1
    return {"ln": ln, "v": v, "dt": dt, "time": float(sol["time"]), "binding": np.asarray(sol["binding"])}


def _cyc(a, a0, L):
    return np.mod(np.asarray(a, float) - a0, L)


def _in_window(ld, s0, s1, L):
    s0, s1 = s0 % L, s1 % L
    return (ld >= s0) & (ld <= s1) if s1 >= s0 else (ld >= s0) | (ld <= s1)


def _points(sl: dict, s0: float, s1: float, L: float) -> dict | None:
    """The window's grid points of one solved line in path order, and its
    turn-in / apex / exit (§6: first / last point with |kappa_h| > 30 % of the
    window's peak; apex = the point of minimum speed)."""
    ld = np.asarray(sl["ln"]["lap_dist"], float)
    idx = np.flatnonzero(_in_window(ld, s0, s1, L))
    if len(idx) < 3:
        return None
    idx = idx[np.argsort(_cyc(ld[idx], s0 % L, L), kind="stable")]
    kh = np.abs(np.asarray(sl["ln"]["kappa_h"], float)[idx])
    on = np.flatnonzero(kh > TURN_IN_FRAC * kh.max()) if kh.max() > 0 else np.array([0, len(idx) - 1])
    ti, ex = idx[on[0]], idx[on[-1]]
    ap = idx[int(np.argmin(sl["v"][idx]))]
    n = np.asarray(sl["ln"]["n"], float)
    pt = lambda i: {"s": round(float(ld[i]), 2), "n": round(float(n[i]), 3)}   # noqa: E731
    sign = float(np.sign(np.sum(np.asarray(sl["ln"]["kappa_h"], float)[idx])))
    return {"idx": idx, "time": float(sl["dt"][idx].sum()), "vmin": float(sl["v"][idx].min()),
            "turn_in": pt(ti), "apex": pt(ap), "exit": pt(ex), "turn": "left" if sign > 0 else "right"}


def public_check(public_key: dict | None, lap_time_s: float | None, t_est_s: float | None,
                 sheet: dict | None = None) -> tuple:
    """(public, public_check) of spec R7: reference = the car's best for the
    patch, else the class reference; t_est below reference x PUBLIC_MARGIN ->
    'faster_than_public_best'. (None, None) without a sheet, a match or a
    reference. `sheet`: the sheet's data (None: the imported file)."""
    from . import public_laptimes as PL
    if not public_key or lap_time_s is None or t_est_s is None:
        return None, None
    m = PL.match(public_key.get("slug"), public_key.get("layout_len_m"), public_key.get("car_model") or "",
                 public_key.get("car_class") or "", public_key.get("game_version"), data=sheet)
    if not m:
        return None, None
    ref, kind = (m["car_best_s"], "car") if m.get("car_best_s") else (m.get("class_ref_s"), "class")
    if not ref:
        return None, None
    pct_d, pct_e = 100.0 * lap_time_s / ref, 100.0 * t_est_s / ref
    pub = {"reference_s": ref, "kind": kind, "tab": m.get("tab"), "car": m.get("car"),
           "patch": m.get("patch") if kind == "car" else m.get("class_ref_patch"),
           "patch_match": m.get("patch_match") if kind == "car" else None,
           "pct_driven": round(pct_d, 2), "pct_estimate": round(pct_e, 2),
           "band_driven": PL.band(pct_d), "band_estimate": PL.band(pct_e),
           "sheet_updated": m.get("sheet_updated")}
    return pub, ("faster_than_public_best" if t_est_s < ref * PUBLIC_MARGIN else "ok")


def compare(car, cor: dict, topo, cached: dict, lap_lat, corners: list, *, lap_time_s: float | None = None,
            public_key: dict | None = None, sheet: dict | None = None,
            fit_confidence: str | None = None, inputs: dict | None = None, keep_solve: bool = False,
            lap_spans: list | None = None) -> dict:
    """The analysed lap's line (lap_lat: n per corridor row, unclipped, from
    lap_lines) against the cached optimal line, under the same plain model
    (§6). `corners`: [(n, name, s0, s1)] in corridor s (corner_windows).
    `lap_time_s`: the lap's recorded time (R7's T_est); `public_key` (default
    cached['public_key']) and `sheet` (the public sheet's data; None = the
    imported file) for the public grounding.
    `inputs` (Task 8, design §7): {maps (ideal_inputs.InputMaps of the file,
    file_input_maps), car_class, you (you_inputs of the analysed lap, or
    None), refused (reproduce_refusals of the lap's /ideal-lap block, or
    None), reason (why there are no maps), you_reason / check_reason
    (compare_inputs' failures, appended to the block's note)}; None: no
    `inputs` in the result.

    Returns {driven {time_model_s}, optimal {time_model_s, line_gain_s,
    line_gain_range_s, within_uncertainty}, corners [...], clipped_share,
    edge_limited_share, converged, t_est_s, public, public_check, confidence,
    notes, inputs}; with `keep_solve` also `_opt_solve` (the optimal line's
    _solved result, so the caller need not solve it again)."""
    cor, topo = OL._arrays(cor), OL._arrays(topo)
    L = float(cor["length_m"])
    notes = []
    conf = "high" if fit_confidence is None else _cap("high", fit_confidence)
    # R11: the same capped car as the cached run, for both lines
    env, ya = cached.get("grip_envelope"), cached.get("yaw_envelope")
    if (env or ya) and not isinstance(car, GE.CappedCar):
        car = GE.CappedCar(car, env, ya)
    if not env:
        notes.append("grip not capped at the car's shown lateral envelope (no envelope)")
    if not ya:
        notes.append("no yaw-acceleration limit (no envelope)")
    ed = driven_line_edit(cor, lap_lat, lap_spans)
    n_d, clipped = ed["n"], ed["clipped_share"]
    n_o = OL.clip_to_bounds(cor, cached["n"])[0]
    you = _solved(car, cor, topo, n_d)
    # review fix round 1: what driven_line changed on this lap, and its time effect
    edit = _edit_row(car, cor, topo, ed, you["time"])
    # 12/12/2026: spans of the lap bridged (spin / reversing, off the track,
    # projection jumps): the comparison stands, said and at low confidence
    if edit["repaired"]:
        kinds = {"reversed": "you went back along the track (a spin or reversing)",
                 "jump": "your positions jump on the track map (off the track or in the pit lane)",
                 "off": "your lap leaves the track (pit lane or a big off)",
                 "kink": "your positions kink (a measurement glitch)"}
        why = sorted({kinds.get(k, k) for r in edit["repaired"] for k in r["kind"].split("+")})
        where = ", ".join(f"{r['s0']:.0f}-{r['s1']:.0f} m" for r in edit["repaired"])
        notes.append(f"your line is bridged over {edit['repaired_m']:.0f} m ({where} along the track) where "
                     f"{'; '.join(why)}: only one line per place can be compared, so the comparison there "
                     "is not your driving")
        conf = "low"
    if edit["dT_edit_s"] is not None and abs(edit["dT_edit_s"]) > EDIT_DT_MATERIAL_S:
        notes.append(f"the corrections to your line (closing the lap, pushing it inside the corridor) "
                     f"change its model time by {edit['dT_edit_s']:+.3f} s")
        conf = _cap(conf, "medium")
    opt = _solved(car, cor, topo, n_o)
    conv = {k: _solved(car, cor, topo, OL.clip_to_bounds(cor, v)[0])
            for k, v in (cached.get("converged_lines") or {}).items()}
    T_d, T_o = you["time"], opt["time"]
    gain = T_d - T_o
    rng = None
    # Task 9 review fix round 1: a range is only meaningful over CONVERGED
    # results that include the headline line (opt); an unconverged headline
    # has none, so the headline is never outside its own range
    if not cached.get("converged"):
        notes.append("the optimal line did not converge; no range")
    elif len(conv) >= 2:
        ts = [c["time"] for c in conv.values()] + [T_o]
        rng = [T_d - max(ts), T_d - min(ts)]
    else:
        notes.append("fewer than 2 starts converged: the line gain has no range")
    if clipped > CLIPPED_SHARE_MAX:
        notes.append("your lap leaves the corridor; the comparison uses it clipped")
        conf = "low"
    if gain < -1e-6:
        # a lap faster than the cached optimum under the same model: for a
        # qualifying lap V-T1 forbids it (run_file's R4), for any other lap
        # the optimiser missed a better line
        notes.append("your line is faster than the optimal line under the same model: the optimiser missed it")
        conf = "low"
    if not cached.get("converged"):
        notes.append("the optimal line did not converge (budget or cap): its time is an upper bound")
        conf = _cap(conf, "medium")
    within = bool(gain < GAIN_UNCERTAIN_S)
    if within:
        notes.append(f"line gain below {GAIN_UNCERTAIN_S} s: within the method's uncertainty")

    # edges: where the optimal line sits on a bound that is not measured
    # (src < 2: driven only / unknown) or unstable between files
    lo, hi = -np.asarray(cor["b_left"], float), np.asarray(cor["b_right"], float)
    on_l, on_r = n_o <= lo + EDGE_TOL_M, n_o >= hi - EDGE_TOL_M
    weak_l = (np.asarray(cor["src_left"]) < 2) | np.asarray(cor.get("unstable_left", [False] * len(lo)), bool)
    weak_r = (np.asarray(cor["src_right"]) < 2) | np.asarray(cor.get("unstable_right", [False] * len(lo)), bool)
    edge_rows = (on_l & weak_l) | (on_r & weak_r)
    extrap_rows = (n_o < -np.asarray(cor["driven_left"], float) - EXTRAP_TOL_M) | \
                  (n_o > np.asarray(cor["driven_right"], float) + EXTRAP_TOL_M)
    edge_share = float(np.mean(edge_rows))
    # R10: where the optimum sits on a bound limited to the driven width (src 4)
    lim_rows = ((on_l & (np.asarray(cor["src_left"]) == 4)) | (on_r & (np.asarray(cor["src_right"]) == 4)))
    lim_share = float(np.mean(lim_rows))
    if edge_share > EDGE_SHARE_MEDIUM:
        notes.append(f"{100 * edge_share:.0f} % of the optimal line sits on track edges that are unknown or "
                     "unstable: a survey lap there would firm it up")
        conf = _cap(conf, "medium")
    rows_s = OL._rows_s(cor)
    rep_rows = np.zeros(len(rows_s), bool)
    for r in edit["repaired"]:
        rep_rows |= _in_window(rows_s, r["s0"], r["s1"], L)

    out_c = []
    for (k, name, s0, s1) in corners:
        py, po = _points(you, s0, s1, L), _points(opt, s0, s1, L)
        if py is None or po is None:
            continue
        ct = [p["time"] for p in (_points(c, s0, s1, L) for c in conv.values()) if p is not None]
        # the same rule as the line's range: converged results incl. the headline
        ct = (ct + [po["time"]]) if (cached.get("converged") and len(ct) >= 2) else []
        cg = py["time"] - po["time"]
        spread = (max(ct) - min(ct)) if len(ct) >= 2 else None
        rmask = _in_window(rows_s, s0, s1, L)
        out_c.append({
            "n": k, "name": name, "s0": round(s0 % L, 1), "s1": round(s1 % L, 1), "turn": po["turn"],
            "gain_s": round(cg, 4),
            "gain_range_s": None if spread is None else [round(py["time"] - max(ct), 4), round(py["time"] - min(ct), 4)],
            "spread_s": None if spread is None else round(spread, 4),
            "within_uncertainty": None if spread is None else bool(cg < spread),
            "vmin_you_kmh": round(3.6 * py["vmin"], 2), "vmin_opt_kmh": round(3.6 * po["vmin"], 2),
            "turn_in": {"you": py["turn_in"], "opt": po["turn_in"]},
            "apex": {"you": py["apex"], "opt": po["apex"]},
            "exit": {"you": py["exit"], "opt": po["exit"]},
            "apex_shift_m": round(float((po["apex"]["s"] - py["apex"]["s"] + L / 2) % L - L / 2), 2),
            "edge_limited": bool(edge_rows[rmask].any()),
            "extrapolated": bool(extrap_rows[rmask].any()),
            "repaired": bool(rep_rows[rmask].any()),
        })

    # Task 8 (design §7): the file's input maps on the optimal line, from the
    # same solve as its time (opt), corner events next to yours. Every corner
    # window gets a row (the inputs' own rule), gain_s from the rows above.
    inp = None
    if inputs is not None:
        if inputs.get("maps") is None:
            from . import ideal_inputs as II
            inp = II._empty_block(inputs.get("reason") or "no input maps for this recording")
            inp["note"] = OL.OPT_INPUTS_NOTE
        else:
            gains = {r["n"]: r["gain_s"] for r in out_c}
            crn = [{"kind": "corner", "n": k, "name": name, "s0": s0, "s1": s1, "where": None,
                    "gain_s": gains.get(k)} for (k, name, s0, s1) in corners]
            inp = OL.inputs_on_optimal(car, opt["ln"], {"v": opt["v"], "binding": opt["binding"]},
                                       inputs["maps"], crn, L, inputs.get("car_class") or "",
                                       you=inputs.get("you"), refused=inputs.get("refused"))
        # compare_inputs' failures, said where they matter (never silent)
        note = inp.get("note") or ""
        if inputs.get("check_reason") and inputs.get("refused") is None:
            why = (" The maps were not checked against your lap here (your lap's ideal-lap check failed: "
                   f"{inputs['check_reason']}).")
            note = note.replace(OL.OPT_UNCHECKED_NOTE, why) if OL.OPT_UNCHECKED_NOTE in note else note + why
        if inputs.get("you_reason"):
            note += f" Your side is missing: your lap on the corridor failed ({inputs['you_reason']})."
        inp["note"] = note

    t_est = None if lap_time_s is None else float(lap_time_s) - gain
    if edit["repaired"] and t_est is not None:
        # the recorded time includes what happened on the bridged span (a spin
        # costs seconds the line gain knows nothing of): no estimate
        t_est = None
        notes.append("no estimate of your lap on the optimal line: your recorded time includes the bridged span")
    elif t_est is not None and (t_est <= 0 or float(lap_time_s) < T_EST_MIN_SHARE * T_d):
        # 12/12/2026 final review: a recorded time far below the driven line's
        # model time is not a whole lap (a recording that ends during it):
        # the difference is no lap time
        t_est = None
        notes.append(f"no estimate of your lap on the optimal line: its recorded time ({float(lap_time_s):.1f} s) "
                     f"is far below your line's model time ({T_d:.1f} s), so it is not a whole lap")
        conf = "low"
    pk = public_key if public_key is not None else cached.get("public_key")
    pub, check = public_check(pk, lap_time_s, t_est, sheet)
    if pub is None and edit["repaired"]:
        pass                                    # said above: no estimate to ground
    elif pub is None:
        notes.append("no public reference for this car and layout: the result is not grounded")
        conf = _cap(conf, "medium")
    elif check == "faster_than_public_best":
        notes.append("the optimal line beats the public best for this car: almost surely a model error")
        conf = "low"
    out = {
        "driven": {"time_model_s": round(T_d, 4)},
        "optimal": {"time_model_s": round(T_o, 4), "line_gain_s": round(gain, 4),
                    "line_gain_range_s": None if rng is None else [round(rng[0], 4), round(rng[1], 4)],
                    "within_uncertainty": within},
        "corners": out_c, "clipped_share": round(clipped, 4), "edge_limited_share": round(edge_share, 4),
        "driven_limited_share": round(lim_share, 4),
        "edit": edit,
        "cap_binding_share": None if not env else {
            "optimal": round(cap_binding_share(car, cor, topo, n_o), 4),
            "driven": round(cap_binding_share(car, cor, topo, n_d), 4)},
        "yaw_binding_share": None if not ya else {
            "optimal": round(float(np.mean(opt["binding"] == "yaw")), 4),
            "driven": round(float(np.mean(you["binding"] == "yaw")), 4)},
        "converged": bool(cached.get("converged")),
        "t_est_s": None if t_est is None else round(t_est, 3), "public": pub, "public_check": check,
        "confidence": conf, "notes": notes, "inputs": inp,
    }
    if keep_solve:
        out["_opt_solve"] = opt
    return out


# ── inputs on the optimal line: what compare's `inputs` needs (Task 8) ───────

def file_input_maps(path, store) -> dict:
    """compare's `inputs` without `you` / `refused`: {maps, car_class, reason}.
    The maps as the ideal lap fits them (ideal_lap.build_ideal_lap: the file's
    reduction, pooled over the group below ideal_inputs.MIN_FILE_LAPS
    qualifying laps, the same car key), so ideal_inputs' map cache is shared
    with /ideal-lap. Never raises: a failure is maps None with its reason."""
    from . import ideal_inputs as II
    path = Path(path)
    try:
        car, info, why = _car(store, path)
        if car is None:
            return {"maps": None, "car_class": "", "reason": why}
        red = store._reduction(path)
        group = []
        if len(list(getattr(red, "laps", None) or [])) < II.MIN_FILE_LAPS:
            group = getattr(store, "group_reductions", lambda p: [])(path)
        maps = II.fit_input_maps(red, group, car, car_key=(str(path), info.get("fingerprint")))
    except Exception as exc:
        return {"maps": None, "car_class": "", "reason": f"ideal inputs failed: {type(exc).__name__}: {exc}"}
    return {"maps": maps, "car_class": getattr(red, "car_class", "") or "", "reason": None}


def you_inputs(lap, cor: dict) -> dict | None:
    """Your lap's pedals and speed per sample on the corridor: {lap_dist
    (corridor s, from the 100 Hz positions as lap_lines places them), brk, thr
    (% pedal, 0.2 s smoothed like ideal_inputs.driven_on_line), v (m/s)}.
    `lap` from file_laps (retimed by lap_lines). None without positions."""
    from .ideal_state import smooth
    ch = lap.channels
    if "Pos X" not in ch or "Pos Z" not in ch or getattr(lap, "lap_dist_raw", None) is None:
        return None
    s, _ = tcor.project_on_corridor(cor, lap.lap_dist_raw, ch["Pos X"], ch["Pos Z"])
    t = np.asarray(lap.time_s, float)
    hz = 1.0 / float(np.median(np.diff(t))) if len(t) > 1 else tcor.CORRIDOR_GRID_HZ
    k = max(1, int(round(0.2 * hz)))                     # 0.2 s, as SMOOTH_N at 50 Hz

    def pedal(name):
        if name not in ch:
            return None
        a = np.nan_to_num(np.asarray(ch[name], float))
        if len(a) and np.nanmax(a) <= 1.5:              # 0-1 -> % (ideal_state.lap_raw)
            a = a * 100
        return smooth(a, k)

    v = np.nan_to_num(np.asarray(ch["Ground Speed"], float)) / 3.6 if "Ground Speed" in ch else None
    return {"lap_dist": np.asarray(s, float), "brk": pedal("Brake Pos"), "thr": pedal("Throttle Pos"),
            "v": None if v is None else smooth(v, k)}


NO_IDEAL_BLOCK = object()   # compare_inputs: the caller built the ideal lap and it has no inputs block


def compare_inputs(path, store, lap, cor: dict, *, ideal_inputs_block=None) -> dict:
    """compare's whole `inputs` argument for one lap: the file's maps
    (file_input_maps), your lap on the corridor (you_inputs) and the refusals
    of your lap's /ideal-lap inputs block (reproduce_refusals).
    `ideal_inputs_block`: that block when the caller has it; NO_IDEAL_BLOCK:
    the caller already built (or failed to build) the ideal lap and there is
    no block, so it is not built again; None: built here
    (ideal_lap.build_ideal_lap, cached there, its maps the same cache entry).
    WHY the ideal lap's check: whether a map reproduces your lap is decided
    once, on your line; an input it refuses there is not served on the
    optimal line either (the /ideal-lap block's own rule). Never raises:
    a failure of your side is you None with `you_reason`, of the ideal lap's
    check refused None with `check_reason` (compare puts both in the note)."""
    got = file_input_maps(path, store)
    got["you_reason"] = got["check_reason"] = None
    try:
        got["you"] = you_inputs(lap, cor)
    except Exception as exc:                # no "you" side; the optimal side stands alone
        got["you"] = None
        got["you_reason"] = f"{type(exc).__name__}: {exc}"
    blk = ideal_inputs_block
    if blk is NO_IDEAL_BLOCK:               # the caller built the ideal lap: no block there
        blk = None
    elif blk is None and got["maps"] is not None:
        try:
            from .ideal_lap import build_ideal_lap
            blk = build_ideal_lap(Path(path), int(lap.lap_number), store).get("inputs")
        except Exception as exc:
            blk = None
            got["check_reason"] = f"{type(exc).__name__}: {exc}"
    got["refused"] = reproduce_refusals(blk)
    return got


def reproduce_refusals(ideal_inputs_block: dict | None) -> dict | None:
    """{input: reason} of the inputs your lap's /ideal-lap block serves no
    ideal trace for (its reproduce.refused: no map, refused, or the map does
    not reproduce your lap); None when there is no such block to read."""
    rep = (ideal_inputs_block or {}).get("reproduce") if isinstance(ideal_inputs_block, dict) else None
    if not isinstance(rep, dict) or not isinstance(rep.get("refused"), dict):
        return None
    return dict(rep["refused"])
