"""The /optimal-line response (design 2026-12-04-optimal-line-design.md §8,
§11 R3 / R7 / R8 D3 / R10-R12; stage-2 design 2026-12-11 §6; plan Task 9).

The endpoint ONLY reads caches: the optimiser is the offline host tool
(backend/tools/OPTIMAL_LINE.ps1) and writes <profiles>/optimal_line/. A
missing or stale cache is `not_computed` with the command to run, never an
old line. Data problems are `insufficient_data` with the reason, never an
error. Whenever the corridor and the frame are known, the corridor is in the
payload (also without a car fit or a cache), so the UI can show where survey
laps are needed.

Coordinates are in the file's /trackmap frame: frame_fit maps the lap's world
Pos X/Z onto /trackmap's driven-line points (paired by game time); the
response is refused above FRAME_RMS_MAX_M.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import optimal_line as OL
from . import optimal_line_file as OF
from . import track_corridor as tcor
from .ideal_state import LRU

API_VERSION = 1
_CACHE = LRU(16)                   # responses; key: _cache_key
TOOL = r"backend\tools\OPTIMAL_LINE.ps1"


_UNSAFE = ('"', "`", "$", "\n", "\r")       # would break out of / expand in a PowerShell "..." string


def command_for(file_name: str, source: str = "sessions") -> str | None:
    """The host command that computes this recording's optimal line; None
    when the file name cannot be put in a PowerShell double-quoted argument
    as is (a `"`, backtick, `$` or line break)."""
    if any(c in file_name for c in _UNSAFE):
        return None
    if source == "sessions":
        return f'{TOOL} --file "{file_name}"'
    return f'{TOOL} --file "data\\reference_laps\\{file_name}"'


def _empty(status: str, reason: str | None, **kw) -> dict:
    out = {"status": status, "reason": reason, "command": None, "file": None, "lap_number": None,
           "lap_time_s": None, "track": None, "frame": None, "corridor": None, "line": None,
           "driven": None, "optimal": None, "corners": None, "inputs": None, "public": None,
           "public_check": None, "t_est_s": None, "t_est_ideal_s": None, "limits": None, "v_t1": None,
           "cache": None, "confidence": None, "notes": []}
    out.update(kw)
    return out


def _r(a, nd=2) -> list:
    return [round(float(v), nd) for v in np.asarray(a, float)]


def _apply(A, b, x, z):
    p = np.column_stack([np.asarray(x, float), np.asarray(z, float)]) @ np.asarray(A).T + np.asarray(b)
    return p[:, 0], p[:, 1]


# ── the frame ───────────────────────────────────────────────────────────────

def _world_at_trackmap_points(path: Path, lap_number, t) -> tuple[np.ndarray, np.ndarray] | str:
    """World Pos X/Z of the lap at /trackmap's driven-line times (game seconds
    from the lap's Lap row), or the reason they cannot be had."""
    import duckdb
    from .telemetry import session_time_axes
    con = duckdb.connect(str(path), read_only=True)
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if "Pos X" not in tables or "Pos Z" not in tables:
            return "no Pos X / Pos Z in this recording (LMU export or recorder v1): the line cannot be placed"
        t_fast, _ = session_time_axes(con)
        px = np.array(con.execute('SELECT value FROM "Pos X" ORDER BY rowid').fetchall(), float).ravel()
        pz = np.array(con.execute('SELECT value FROM "Pos Z" ORDER BY rowid').fetchall(), float).ravel()
        if t_fast is None or len(px) != len(t_fast) or len(pz) != len(t_fast):
            return "Pos X / Pos Z are not on the recording's 100 Hz clock: the frame cannot be fitted"
        ev = con.execute('SELECT ts, value FROM "Lap" ORDER BY ts').fetchall() if "Lap" in tables else []
    finally:
        con.close()
    starts = [float(ts) for ts, v in ev if lap_number is None or int(v) == int(lap_number)]
    if lap_number is not None and not starts:
        # review fix round 1: an unknown lap, said as such (not as a frame-fit RMS)
        return f"lap {lap_number} has no Lap row in this recording"
    t0 = starts[0] if starts else float(t_fast[0])
    tt_ = t0 + np.asarray(t, float)
    inside = (tt_ >= t_fast[0]) & (tt_ <= t_fast[-1])
    wx = np.where(inside, np.interp(tt_, t_fast, px), np.nan)
    wz = np.where(inside, np.interp(tt_, t_fast, pz), np.nan)
    return wx, wz


def fit_frame(path: Path, tm: dict) -> dict | str:
    """{A, b, rms_m, points, coordinate_system} of the file's /trackmap frame,
    or the reason it is refused."""
    dl = tm.get("driven_line") or {}
    x, z, t = dl.get("x") or [], dl.get("z") or [], dl.get("t") or []
    if not x or len(t) != len(x):
        return "the track map has no driven-line times for this lap: the frame cannot be fitted"
    got = _world_at_trackmap_points(path, tm.get("lap_number"), t)
    if isinstance(got, str):
        return got
    A, b, rms = OL.frame_fit(np.column_stack(got), np.column_stack([x, z]))
    if not math.isfinite(rms) or rms > OL.FRAME_RMS_MAX_M:
        return (f"the world positions do not map onto the track map (frame fit RMS "
                f"{rms:.2f} m > {OL.FRAME_RMS_MAX_M} m)")
    return {"A": [[round(float(v), 9) for v in row] for row in A], "b": [round(float(v), 4) for v in b],
            "rms_m": round(rms, 4), "points": int(np.isfinite(got[0]).sum()),
            "coordinate_system": tm.get("coordinate_system")}


# ── corridor ────────────────────────────────────────────────────────────────

def corridor_payload(cor: dict, frame: dict) -> dict:
    """Edges and usable bounds of the corridor in the /trackmap frame, one point
    per corridor row. The EDGE is the measured half-width (w) where known,
    else the old §3.3 bound (b_edge: the driven side); `*_known` = a measured
    edge (src >= 2, incl. 3 kerb and 4 limited to the driven width). The
    BOUND is what the optimiser may use (b, R10)."""
    A, b = frame["A"], frame["b"]
    N = int(cor["rows"])
    c = tcor._centres(cor)

    def dist(side):
        w = cor.get(f"w_{side}") or [None] * N
        be = cor.get(f"b_edge_{side}") or cor[f"b_{side}"]
        return np.array([float(wv) if wv is not None else float(bv) for wv, bv in zip(w, be)])

    out = {}
    for side, sg in (("left", -1.0), ("right", 1.0)):
        ex, ez = _apply(A, b, *tcor.world_at(cor, c, sg * dist(side)))
        bx, bz = _apply(A, b, *tcor.world_at(cor, c, sg * np.asarray(cor[f"b_{side}"], float)))
        out[side] = [[round(float(u), 2), round(float(v), 2)] for u, v in zip(ex, ez)]
        out[f"{side}_known"] = [int(s) >= 2 for s in cor[f"src_{side}"]]
        out[f"{side}_bound"] = [[round(float(u), 2), round(float(v), 2)] for u, v in zip(bx, bz)]
        out[f"{side}_src"] = [int(s) for s in cor[f"src_{side}"]]
    cx, cz = _apply(A, b, *tcor.world_at(cor, c, np.zeros(N)))
    out["centre"] = [[round(float(u), 2), round(float(v), 2)] for u, v in zip(cx, cz)]
    out["s"] = _r(c, 2)
    out["length_m"] = float(cor["length_m"])
    out["coverage"] = cor.get("coverage")
    out["built"] = cor.get("built")
    return out


# ── cache key ───────────────────────────────────────────────────────────────

def _stat(p) -> tuple | None:
    try:
        st = Path(p).stat()
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return None


def _track_name(path: Path) -> str:
    import duckdb
    try:
        con = duckdb.connect(str(path), read_only=True)
        try:
            return str(dict(con.execute("SELECT key, value FROM metadata").fetchall()).get("TrackName") or "")
        finally:
            con.close()
    except Exception:
        return ""


def _frame_fp(frame: dict) -> tuple:
    """The /trackmap frame, rounded (mm-level over a few km): a changed
    /trackmap projection is another response."""
    return (tuple(round(float(v), 6) for row in frame["A"] for v in row),
            tuple(round(float(v), 2) for v in frame["b"]))


def _cache_key(path: Path, lap_number, store, n_points: int, frame: dict | None = None) -> tuple:
    """Everything the response depends on that can change without a restart:
    the recording, the lap, the car fit (fingerprint: the group's laps), the
    cache file, the track's corridor / topography / survey files, the public
    lap-time sheet (a re-import changes public / public_check / confidence),
    the /trackmap frame and the versions."""
    from . import public_laptimes as PL
    from . import track_topography as tt
    got = store.car_for_lap(path, None)
    fp = got[1].get("fingerprint") if isinstance(got, tuple) else ("refused", getattr(got, "reason", None))
    cache_file = OF.cache_path(OF._profiles_dir(), path.stem, fp) if isinstance(got, tuple) else None
    slug = tt.slug_for_track(_track_name(path)) or ""
    refs = ()
    if slug:
        refs = (_stat(tcor.corridor_path(slug)), _stat(tt.topography_path(slug)))
    try:
        survey = _stat(tcor.survey_path())
    except Exception:
        survey = None
    try:
        public = _stat(PL.default_path())
    except Exception:
        public = None
    return (str(path), _stat(path), lap_number, str(fp), None if cache_file is None else _stat(cache_file),
            slug, refs, survey, public, None if frame is None else _frame_fp(frame), n_points,
            OL.OPTIMAL_LINE_VERSION, OF.FILE_VERSION, API_VERSION)


# ── the response ────────────────────────────────────────────────────────────

def build_optimal_line(path, lap_number: int | None, store, tm: dict | str, source: str = "sessions",
                       ideal_points: dict | None = None) -> dict:
    """The /optimal-line response. `tm`: the /trackmap response of this lap
    (its frame and driven-line points), or the reason it failed. Never raises
    for data reasons."""
    path = Path(path)
    if isinstance(tm, str):
        return _empty("insufficient_data", f"track map unavailable: {tm}", file=path.name, lap_number=lap_number)
    lap_number = tm.get("lap_number", lap_number)
    # 1. the frame (needs the positions), before the response cache: its
    # fingerprint is part of the key (review fix round 1)
    try:
        frame = fit_frame(path, tm)
    except Exception as exc:
        return _empty("insufficient_data", f"optimal line failed: {type(exc).__name__}: {exc}",
                      file=path.name, lap_number=lap_number)
    if isinstance(frame, str):
        return _empty("insufficient_data", frame, file=path.name, lap_number=lap_number)
    try:
        key = _cache_key(path, lap_number, store, len((tm.get("driven_line") or {}).get("x") or []), frame)
    except Exception:
        key = None
    if key is not None and key in _CACHE:
        return _CACHE[key]
    try:
        out = _build(path, lap_number, store, frame, source, ideal_points)
    except Exception as exc:                     # never a 500 (§8)
        return _empty("insufficient_data", f"optimal line failed: {type(exc).__name__}: {exc}",
                      file=path.name, lap_number=lap_number)
    if key is not None and not out.get("_nocache"):
        _CACHE[key] = out
    out.pop("_nocache", None)
    return out


def _build(path: Path, lap_number, store, frame: dict, source: str, ideal_points) -> dict:
    """The response past the frame (fit_frame's dict)."""
    base = dict(file=path.name, lap_number=lap_number)
    base["frame"] = frame
    # 2. the laps, the track and the corridor
    try:
        laps, qual = OF.file_laps(path)
    except OF.FileRefused as e:
        return _empty("insufficient_data", str(e), **base)
    lap = next((l for l in laps if lap_number is not None and int(l.lap_number) == int(lap_number)), None)
    if lap is None:
        return _empty("insufficient_data", f"lap {lap_number} not found in this recording", **base)
    if not getattr(lap, "is_complete", True):
        # as the ideal lap: the last lap of a recording that ends during it has
        # no lap time to compare (12/12/2026 final review: COTA L22, 12 s)
        return _empty("insufficient_data",
                      f"lap {lap.lap_number} is not a complete lap (the recording ends during it)", **base)
    base.update(lap_time_s=round(float(lap.lap_time_s), 3) if lap.lap_time_s else None, track=lap.track_name)
    lap_len = OF._lap_len(qual or [lap])
    cor, cor_id, topo, topo_id = OF.default_layouts(lap.track_name, lap_len)
    if cor is None:
        return _empty("insufficient_data", f"no corridor for {lap.track_name} ({lap_len and round(lap_len)} m): "
                      "run BUILD_TRACK_REFERENCE.ps1 --corridor-only", **base)
    base["corridor"] = corridor_payload(cor, frame)
    # 3. the car fit and the cache
    from .ideal_store import Refusal
    got = store.car_for_lap(path, None)
    if isinstance(got, Refusal):
        return _empty("insufficient_data", f"no car fit: {got.reason}", **base)
    car, info = got
    cached = OF.load_cached(path, store)
    if cached is None:
        cmd = command_for(path.name, source)
        why = ("the optimal line of this recording is not computed (or its cache is stale: "
               "the recording, car fit, corridor, topography or survey list changed)")
        if cmd is None:
            why += f"; the file name cannot be quoted safely for a command: run {TOOL} --file on it by hand"
        return _empty("not_computed", why, command=cmd, **base)
    base["cache"] = {"built": cached.get("built"), "elapsed_s": cached.get("elapsed_s"),
                     "budget_s": cached.get("budget_s"), "start": cached.get("start"),
                     "fingerprint": cached.get("fingerprint")}
    base["v_t1"] = cached.get("v_t1")
    # 4. the analysed lap on the corridor
    spans: dict = {}
    lines = OF.lap_lines(path, [lap], cor, spans=spans)
    if int(lap.lap_number) not in lines:
        return _empty("insufficient_data", f"lap {lap.lap_number} has no positions to place on the corridor",
                      **base)
    n_lap = lines[int(lap.lap_number)]
    lap_spans = spans.get(int(lap.lap_number)) or []
    from . import ideal_lap as IL
    layout_len = cached.get("layout_len_m") or lap_len
    # the corner windows from the lap's line with its revisited spans bridged
    # (12/12/2026: a spin's two passes zigzag n, and its curvature with it)
    corners = OF.corner_windows(lap.track_name, IL._layout_name(path), layout_len, cor, topo,
                                OF.bridge_spans(cor, n_lap, lap_spans))
    # 5. the ideal lap of the same lap (t_est_ideal_s, and its inputs check)
    notes_pre, ideal, nocache, ideal_err = [], None, False, None
    try:
        ideal = IL.build_ideal_lap(path, int(lap.lap_number), store, points=ideal_points, source=source)
    except Exception as exc:
        ideal_err = f"{type(exc).__name__}: {exc}"
        notes_pre.append(f"ideal lap unavailable ({ideal_err}): no t_est_ideal_s")
        nocache = True
    # review fix round 1: the ideal lap is built once (above); its block, or
    # the sentinel when it has none, so compare_inputs does not build it again
    blk = (ideal or {}).get("inputs") if isinstance(ideal, dict) else None
    inputs = OF.compare_inputs(path, store, lap, cor,
                               ideal_inputs_block=blk if blk is not None else OF.NO_IDEAL_BLOCK)
    if ideal_err and inputs.get("maps") is not None:
        inputs["check_reason"] = ideal_err       # as compare_inputs says a failed build
    if inputs.get("check_reason") or (inputs.get("maps") is None
                                      and str(inputs.get("reason") or "").startswith("ideal inputs failed")):
        nocache = True
    cmp = OF.compare(car, cor, topo, cached, n_lap, corners,
                     lap_time_s=float(lap.lap_time_s) if lap.lap_time_s else None,
                     fit_confidence=info.get("confidence"), inputs=inputs, keep_solve=True,
                     lap_spans=lap_spans)
    # 6. the optimal line itself: compare's solve (the same capped car, the
    # same clipped cached n), not solved a second time
    env, ya = cached.get("grip_envelope"), cached.get("yaw_envelope")
    sl = cmp.pop("_opt_solve")
    ln = sl["ln"]
    L = float(cor["length_m"])
    k = L / float(layout_len) if layout_len else 1.0
    lx, lz = _apply(frame["A"], frame["b"], ln["x"], ln["z"])
    t_line = np.concatenate([[0.0], np.cumsum(sl["dt"][:-1])])
    line = {"x": _r(lx), "z": _r(lz), "s": _r(ln["lap_dist"]), "lap_dist": _r(np.asarray(ln["lap_dist"]) / k),
            "n": _r(ln["n"], 3), "v_kmh": _r(3.6 * sl["v"]), "t": _r(t_line, 3),
            "binding": [str(b) for b in sl["binding"]]}
    gain = cmp["optimal"]["line_gain_s"]
    opt = dict(cmp["optimal"])
    opt.update(converged=bool(cached.get("converged")), deterministic=bool(cached.get("deterministic")),
               model=cached.get("model") or "stage1")
    t_est_ideal = None
    notes = notes_pre + list(cmp["notes"])
    if ideal and ideal.get("status") == "ok" and (ideal.get("ideal") or {}).get("time_s") is not None:
        t_est_ideal = round(float(ideal["ideal"]["time_s"]) - gain, 3)
        notes.append("t_est_ideal_s is an estimate: the ideal lap's gain and the line gain come from "
                     "different settings of the same model")
    elif ideal is not None and not notes_pre:
        notes.append(f"ideal lap unavailable ({ideal.get('reason')}): no t_est_ideal_s")
    limits = {"grip_envelope": bool(env), "yaw_envelope": bool(ya),
              "cap_binding_share": cmp.get("cap_binding_share"), "yaw_binding_share": cmp.get("yaw_binding_share"),
              "cache_cap_binding_share": cached.get("cap_binding_share"),
              "cache_yaw_binding_share": cached.get("yaw_binding_share"),
              "clipped_share": cmp.get("clipped_share"), "edge_limited_share": cmp.get("edge_limited_share"),
              "driven_limited_share": cmp.get("driven_limited_share"), "edit": cmp.get("edit")}
    out = _empty("ok", None, **base)
    out.update(line=line, lap_dist_scale=round(k, 6),
               driven=cmp["driven"], optimal=opt, corners=cmp["corners"], inputs=cmp["inputs"],
               public=cmp["public"], public_check=cmp["public_check"], t_est_s=cmp["t_est_s"],
               t_est_ideal_s=t_est_ideal, limits=limits, confidence=cmp["confidence"], notes=notes,
               _nocache=nocache)
    return out
