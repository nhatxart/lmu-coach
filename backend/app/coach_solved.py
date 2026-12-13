"""The solved laps for the LLM coach: the ideal lap and the optimal line, compacted.

`solved_laps_for` gathers the two the same way their endpoints do (it calls the
route functions in main.py, so the caches are shared): the ideal lap on the
driver's own line (computed when not cached, like /ideal-lap) and the optimal
line (cache only, like /optimal-line: the optimiser never runs here). Each part
may be missing; that is recorded with a status and a reason, never raised, and
each part is time-bounded.

PREVIOUSLY the two parts ran at the same time, and on a cold cache the optimal
line (optimal_line_api.build_optimal_line builds the ideal lap itself) built the
ideal lap a second time alongside the first and then timed out; each Analyze also
started its own threads, so repeated clicks stacked builds. Fix: one module-level
worker runs the ideal lap, then the optimal line (on the now warm cache), and a
(file, lap) already in flight is joined, not started again.

`summarise_solved` turns the two responses into a small dict for the prompt:
a local LLM has a limited context, so only the headline numbers, the corners
with material gain (merged by corner number, named with the coach's own corner
labels when a corner index is given) and the caveats go in. Numbers are rounded;
within-uncertainty, range-less and low-confidence items are marked, never
dropped silently when they are big.
"""
from __future__ import annotations

import concurrent.futures as cf
import logging
import threading
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

IDEAL_TIMEOUT_S = 90.0        # the ideal lap may be computed on a cold cache (~10 s typical)
OPTIMAL_TIMEOUT_S = 30.0      # cache read + /trackmap (~5 s typical), counted after the ideal lap
MAX_CORNERS = 6
MIN_GAIN_S = 0.03             # a corner part below this is not material
NOTABLE_UNCERTAIN_S = 0.15    # a within-uncertainty optimal-line gain this big is still shown, marked
LATERAL_MIN_M = 0.5           # line placement changes below this are "same"
ALONG_MIN_M = 3.0
ALONG_MAX_M = 40.0            # turn-in / exit moves beyond min(this, half the window) are not shown
BRAKE_MIN_M = 3.0
THROTTLE_MIN_S = 0.1
LABEL_MARGIN_M = 15.0         # a corner_index point this far outside a row's window still names it

CAVEATS = [
    "Ideal lap = YOUR line driven at the grip limit of a model of this car fitted from these recordings; "
    "where you were already at the limit it keeps your speed. Its gains are about braking, throttle and "
    "minimum speed, not line. Its per-corner range runs from a lower bound to the estimate.",
    "Optimal line = a quasi-steady point-mass model inside the measured track corridor: an estimate. Its "
    "per-corner gains compare the model on your line with the model on the optimal line, so they are about "
    "line placement.",
    "Items flagged uncertain (the range includes no gain), no_range (an unconverged optimal line: the gain "
    "is an upper bound) or low_confidence are possibilities to try, not firm advice.",
    "The optimal line's throttle is step-shaped in the model (throttle on = full throttle): it shows where "
    "full power becomes possible, not an instruction to stab the throttle.",
]


# ── gathering ──────────────────────────────────────────────────────────────

def _default_ideal(source: str, file: str, lap_number: int | None) -> dict:
    from . import main
    return main.get_ideal_lap(source, file, lap_number)


def _default_optimal(source: str, file: str, lap_number: int | None) -> dict:
    from . import main
    return main.get_optimal_line(source, file, lap_number)   # cache only (optimal_line_api)


# One worker for every Analyze: the ideal lap of a cold cache is CPU-heavy, and a
# second build of the same lap at the same time is pure waste.
_EXECUTOR = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="solved")
_INFLIGHT: dict = {}
_LOCK = threading.Lock()
# 12/12/2026 final review: at most this many laps queued or computing; a further
# lap reports "busy" rather than piling more cold builds on the one worker
MAX_INFLIGHT = 2


def _call(fn, source, file, lap_number) -> dict:
    res = fn(source, file, lap_number)
    return res if isinstance(res, dict) else {"status": "error", "reason": "no response"}


def _jobs(key, ideal_fn, optimal_fn, source, file, lap_number):
    """The (ideal, optimal) futures for key: the ones in flight, or two new ones;
    (None, False) when MAX_INFLIGHT other laps are in flight."""
    def done(_f, key=key):
        with _LOCK:
            p = _INFLIGHT.get(key)
            if p is not None and p[0].done() and p[1].done():
                del _INFLIGHT[key]

    with _LOCK:
        pair = _INFLIGHT.get(key)
        if pair is not None and not (pair[0].done() and pair[1].done()):
            if pair[1].cancelled():
                # an earlier call timed out on the ideal lap and dropped the
                # optimal job: queue it again behind the ideal lap in flight
                fo = _EXECUTOR.submit(_call, optimal_fn, source, file, lap_number)
                pair = (pair[0], fo)
                _INFLIGHT[key] = pair
            else:
                return pair, True
            new = False
        else:
            if len(_INFLIGHT) >= MAX_INFLIGHT:
                return None, False
            fi = _EXECUTOR.submit(_call, ideal_fn, source, file, lap_number)
            fo = _EXECUTOR.submit(_call, optimal_fn, source, file, lap_number)   # after fi: one worker
            pair = (fi, fo)
            _INFLIGHT[key] = pair
            new = True
    if new:
        pair[0].add_done_callback(done)
    pair[1].add_done_callback(done)
    return pair, not new


def _wait(fut, what, timeout, file, lap_number) -> dict:
    try:
        return fut.result(timeout=timeout)
    except cf.TimeoutError:
        log.warning("solved laps: %s for %s lap %s took over %.0f s, left out", what, file, lap_number, timeout)
        return {"status": "timeout", "reason": f"not ready within {timeout:.0f} s (still computing)"}
    except Exception as e:      # an HTTPException from the route, a data problem, a bug
        log.warning("solved laps: %s failed for %s lap %s: %s: %s", what, file, lap_number, type(e).__name__, e)
        return {"status": "error", "reason": f"{type(e).__name__}: {getattr(e, 'detail', e)}"}


def solved_laps_for(path: Path, source: str, lap_number: int | None, *,
                    ideal_fn: Callable | None = None, optimal_fn: Callable | None = None,
                    ideal_timeout_s: float = IDEAL_TIMEOUT_S,
                    optimal_timeout_s: float = OPTIMAL_TIMEOUT_S) -> dict:
    """{"ideal": response | {"status", "reason"}, "optimal": ...}; never raises.

    The ideal lap first, then the optimal line; the optimal line's timeout starts
    when the ideal lap is done. A timed-out part keeps computing on the worker
    (its result lands in the caches), and the next Analyze of the same lap joins it."""
    file = Path(path).name
    ideal_fn, optimal_fn = ideal_fn or _default_ideal, optimal_fn or _default_optimal
    key = (source, file, lap_number, ideal_fn, optimal_fn)
    pair, joined = _jobs(key, ideal_fn, optimal_fn, source, file, lap_number)
    if pair is None:
        log.warning("solved laps: %d laps already computing, %s lap %s left out", MAX_INFLIGHT, file, lap_number)
        busy = {"status": "busy", "reason": f"{MAX_INFLIGHT} other laps are still computing; try again shortly"}
        return {"ideal": dict(busy), "optimal": dict(busy)}
    fi, fo = pair
    if joined:
        log.info("solved laps: joining the build in flight for %s lap %s", file, lap_number)
    ideal = _wait(fi, "ideal lap", ideal_timeout_s, file, lap_number)
    if ideal.get("status") == "timeout":
        # the optimal line builds the same ideal lap: it cannot start before that one ends.
        # Its queued job is dropped (12/12/2026 final review); the ideal lap keeps
        # computing into its cache, and the next Analyze queues the optimal line again
        fo.cancel()
        optimal = {"status": "timeout", "reason": "waiting for the ideal lap, which is still computing"}
    else:
        optimal = _wait(fo, "optimal line", optimal_timeout_s, file, lap_number)
    return {"ideal": ideal, "optimal": optimal}


# ── summarising ────────────────────────────────────────────────────────────

def _r(v, nd=2):
    try:
        if v is None:
            return None
        return int(round(float(v))) if nd == 0 else round(float(v), nd)
    except (TypeError, ValueError):
        return None


def _rng(lo, hi, nd=2):
    lo, hi = _r(lo, nd), _r(hi, nd)
    if lo is None or hi is None:
        return None
    return [min(lo, hi), max(lo, hi)]


def _range_of(v):
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return _rng(v[0], v[1])
    return None


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _wrap(d: float, L: float | None) -> float:
    """A distance along the lap across start/finish: into [-L/2, L/2)."""
    if not L or L <= 0:
        return d
    return (d + L / 2) % L - L / 2


def _unavailable(part: dict | None, what: str) -> dict:
    part = part or {}
    status = part.get("status") or "missing"
    reason = part.get("reason")
    if not reason and status == "not_computed":
        reason = "not computed yet for this recording (the optimal line is computed offline)"
    return {"status": status, "reason": reason or f"no {what}"}


def _along(d, later="later", earlier="earlier", min_m=ALONG_MIN_M):
    if d is None or abs(d) < min_m:
        return None
    return f"{abs(d):.0f} m {later if d > 0 else earlier}"


def _lateral(turn, you, opt):
    if you.get("n") is None or opt.get("n") is None:
        return None
    d = float(opt["n"]) - float(you["n"])            # n + = right of travel
    wider = -d if turn == "right" else d             # outside of a right turn is the left
    if abs(wider) < LATERAL_MIN_M:
        return None
    return f"{abs(wider):.1f} m {'wider' if wider > 0 else 'tighter'}"


def _line_words(c: dict, L: float | None = None) -> str:
    """Turn-in, apex and exit of the optimal line against yours, in words.

    The apex move along the lap is the compare table's apex_shift_m. Turn-in and
    exit points can land on different bends of a long or multi-bend window (an
    "exit 125 m later" that is really the next bend), so a move along the lap
    longer than min(ALONG_MAX_M, half the window) is not shown for them."""
    window = abs(_num(c.get("s1")) - _num(c.get("s0")))
    max_along = min(ALONG_MAX_M, 0.5 * window) if window > 0 else ALONG_MAX_M
    parts = []
    for key, label in (("turn_in", "turn-in"), ("apex", "apex"), ("exit", "exit")):
        p = c.get(key) or {}
        you, opt = p.get("you") or {}, p.get("opt") or {}
        if not you or not opt:
            continue
        if key == "apex" and c.get("apex_shift_m") is not None:
            ds = _num(c.get("apex_shift_m"))
        else:
            ds = _wrap(_num(opt.get("s")) - _num(you.get("s")), L)
            if key != "apex" and abs(ds) > max_along:
                continue                              # another bend's point, not a move
        bits = [b for b in (_along(ds), _lateral(c.get("turn"), you, opt)) if b]
        if bits:
            parts.append(f"{label} {', '.join(bits)}")
    return "; ".join(parts) or "about the same line"


def _input_words(row: dict | None) -> str | None:
    """Optimal-line input events vs yours: brake point, throttle on, full throttle."""
    if not row:
        return None
    out = []
    bp = (row.get("brake_point_m") or {}).get("delta")
    if bp is not None and abs(bp) >= BRAKE_MIN_M:
        out.append(f"brake {abs(bp):.0f} m {'later' if bp > 0 else 'earlier'}")
    for key, label in (("throttle_on", "throttle on"), ("full_throttle", "full throttle")):
        ev = row.get(key) or {}
        dm, dsec = ev.get("delta_m"), ev.get("delta_s")
        if dm is None or dsec is None or (abs(dsec) < THROTTLE_MIN_S and abs(dm) < BRAKE_MIN_M):
            continue
        out.append(f"{label} {abs(dm):.0f} m ({abs(dsec):.1f} s) {'later' if dsec > 0 else 'earlier'}")
    return "; ".join(out) or None


def _key(n, name):
    return ("n", int(n)) if n is not None else ("name", (name or "").strip())


def _ideal_headline(il: dict) -> dict:
    ideal, fit = il.get("ideal") or {}, il.get("fit") or {}
    h = {
        "status": "ok",
        "lap_s": _r(il.get("lap_time_s"), 3),
        "ideal_s": _r(ideal.get("time_s"), 3),
        "gain_s": _r(ideal.get("gain_s")),
        "gain_range_s": _rng(ideal.get("gain_min_s"), ideal.get("gain_max_s")),
        "upper_bound_gain_s": _r((il.get("ceiling") or {}).get("gain_s")),
        "confidence": fit.get("confidence"),
    }
    notes = [n for n in (fit.get("notes") or []) if n]
    if notes:
        h["notes"] = notes[:3]
    if il.get("public_check") not in (None, "ok"):
        h["warning"] = f"public lap-time check: {il.get('public_check')} (treat the ideal time as doubtful)"
    inp = il.get("inputs") or {}
    if inp and inp.get("status") != "ok":
        h["inputs_unavailable"] = inp.get("reason") or inp.get("status")
    refused = (inp.get("reproduce") or {}).get("refused") or {}
    if refused:
        h["inputs_refused"] = sorted(refused)
    return h


def _optimal_headline(ol: dict) -> dict:
    o = ol.get("optimal") or {}
    h = {
        "status": "ok",
        "line_gain_s": _r(o.get("line_gain_s")),
        "line_gain_range_s": _range_of(o.get("line_gain_range_s")),
        "converged": o.get("converged"),
        "estimated_lap_s_on_optimal_line": _r(ol.get("t_est_s")),
        "confidence": ol.get("confidence"),
    }
    if o.get("within_uncertainty"):
        h["uncertain"] = True
    pub = ol.get("public") or {}
    if pub.get("pct_estimate") is not None:
        h["vs_public_best"] = {"pct_estimate": _r(pub.get("pct_estimate"), 1), "band": pub.get("band_estimate")}
    if ol.get("public_check") not in (None, "ok"):
        h["warning"] = f"public lap-time check: {ol.get('public_check')} (treat the estimate as doubtful)"
    # t_est_ideal_s is not passed on, so its note is not either; a note on
    # convergence is the one that changes how the gains read: it goes first
    notes = [str(n) for n in (ol.get("notes") or []) if n and not str(n).startswith("t_est_ideal_s")]
    notes.sort(key=lambda n: "converg" not in n.lower())
    if notes:
        h["notes"] = notes[:3]
    return h


def _corner_label(dist_m: float | None, s0: float | None, s1: float | None, corner_index) -> str | None:
    """The coach's own corner label (grip_report corner_index, [[m, name], ...]) for a row:
    the index point nearest dist_m among those inside the row's window (+- LABEL_MARGIN_M)."""
    if not corner_index or dist_m is None:
        return None
    lo = min(_num(s0), _num(s1)) - LABEL_MARGIN_M if s0 is not None and s1 is not None else dist_m - 50
    hi = max(_num(s0), _num(s1)) + LABEL_MARGIN_M if s0 is not None and s1 is not None else dist_m + 50
    pts = []
    for p in corner_index:
        try:
            m, name = float(p[0]), str(p[1])
        except (TypeError, ValueError, IndexError):
            continue
        if lo <= m <= hi and name:
            pts.append((abs(m - dist_m), name))
    return min(pts)[1] if pts else None


def summarise_solved(solved: dict | None, corner_index=None) -> dict:
    """A compact, LLM-friendly summary of solved_laps_for's result.

    corner_index: the grip report's [[lap dist m, label], ...]; when given, each
    corner row is named with that label (the map's short name kept as map_label)."""
    solved = solved or {}
    il, ol = solved.get("ideal") or {}, solved.get("optimal") or {}
    il_ok, ol_ok = il.get("status") == "ok", ol.get("status") == "ok"
    out: dict = {
        "ideal_lap": _ideal_headline(il) if il_ok else _unavailable(il, "ideal lap"),
        "optimal_line": _optimal_headline(ol) if ol_ok else _unavailable(ol, "optimal line"),
    }
    il_low = il_ok and out["ideal_lap"].get("confidence") == "low"
    ol_low = ol_ok and out["optimal_line"].get("confidence") == "low"
    # the optimal line's places are corridor s; lap distance = s / lap_dist_scale
    scale = _num(ol.get("lap_dist_scale")) or 1.0
    L = _num((ol.get("corridor") or {}).get("length_m")) or None

    merged: dict = {}

    def slot(n, name, s0=None, s1=None):
        k = _key(n, name)
        if k not in merged:
            merged[k] = {"corner": (name or "").strip() or (f"corner {n}" if n is not None else "?"), "n": n}
        if s0 is not None and s1 is not None and "at_m" not in merged[k]:
            merged[k]["at_m"] = [int(round(_num(s0))), int(round(_num(s1)))]
        return merged[k]

    if il_ok:
        inputs = {_key(r.get("n"), r.get("name")): r for r in ((il.get("inputs") or {}).get("corners") or [])}
        for c in il.get("corners") or []:
            if c.get("kind") != "corner":
                continue
            g = _num(c.get("gain_s"))
            if g < MIN_GAIN_S or (c.get("verdict") == "at_limit" and g < 2 * MIN_GAIN_S):
                continue
            part = {"gain_s": _r(g), "range_s": _rng(c.get("gain_min_s"), g), "where": c.get("where"),
                    "limited_by": c.get("binding"),
                    "min_speed_kmh": {"you": _r(c.get("vmin_ref_kmh"), 0), "ideal": _r(c.get("vmin_ideal_kmh"), 0)}}
            lines = (inputs.get(_key(c.get("n"), c.get("name"))) or {}).get("lines") or []
            if lines:
                part["change"] = lines[:3]
            flags = [f for f, on in (("extrapolated", c.get("extrapolated")), ("low_confidence", il_low)) if on]
            if flags:
                part["flags"] = flags
            slot(c.get("n"), c.get("name"), c.get("s0"), c.get("s1"))["ideal"] = part

    apex_ld: dict = {}
    if ol_ok:
        inputs = {_key(r.get("n"), r.get("name")): r for r in ((ol.get("inputs") or {}).get("corners") or [])}
        for c in ol.get("corners") or []:
            g = _num(c.get("gain_s"))
            rng = _range_of(c.get("gain_range_s"))
            unc = bool(c.get("within_uncertainty"))
            weak = unc or rng is None
            if g < MIN_GAIN_S or (weak and g < NOTABLE_UNCERTAIN_S):
                continue
            part = {"gain_s": _r(g), "range_s": rng, "line": _line_words(c, L),
                    "min_speed_kmh": {"you": _r(c.get("vmin_you_kmh"), 0), "optimal": _r(c.get("vmin_opt_kmh"), 0)}}
            iw = _input_words(inputs.get(_key(c.get("n"), c.get("name"))))
            if iw:
                part["inputs"] = iw
            flags = (["uncertain"] if unc else []) + (["no_range"] if rng is None else []) + \
                [f for f in ("edge_limited", "extrapolated", "repaired") if c.get(f)] + \
                (["low_confidence"] if ol_low else [])
            if flags:
                part["flags"] = flags
            s0 = c.get("s0") / scale if c.get("s0") is not None else None
            s1 = c.get("s1") / scale if c.get("s1") is not None else None
            k = _key(c.get("n"), c.get("name"))
            slot(c.get("n"), c.get("name"), s0, s1)["optimal_line"] = part
            you_apex = ((c.get("apex") or {}).get("you") or {}).get("s")
            if you_apex is not None:
                apex_ld[k] = _num(you_apex) / scale

    def rank(row):
        i = _num((row.get("ideal") or {}).get("gain_s"))
        o = row.get("optimal_line") or {}
        weak = {"uncertain", "no_range"} & set(o.get("flags") or [])
        return i + _num(o.get("gain_s")) * (0.5 if weak else 1.0)

    # the coach's label at the row's Lap Dist: your apex when the optimal line gives
    # it, else the middle of the window
    for k, row in merged.items():
        at = row.get("at_m")
        dist = apex_ld.get(k, (at[0] + at[1]) / 2 if at else None)
        label = _corner_label(dist, at[0] if at else None, at[1] if at else None, corner_index)
        if label and label != row["corner"]:
            row["map_label"], row["corner"] = row["corner"], label

    rows = sorted(merged.values(), key=rank, reverse=True)
    # a firm ideal-lap gain (time available on the driver's own line) is the most
    # actionable item and small in seconds: keep it ahead of uncertain line items
    firm = [r for r in rows if "ideal" in r][:MAX_CORNERS]
    keep = firm + [r for r in rows if r not in firm][:MAX_CORNERS - len(firm)]
    keep.sort(key=rank, reverse=True)
    out["corners"] = keep
    if len(rows) > len(keep):
        out["corners_left_out"] = len(rows) - len(keep)
    if not out["corners"] and (il_ok or ol_ok):
        out["corners_note"] = f"no corner with more than {MIN_GAIN_S} s of firm gain"
    out["caveats"] = CAVEATS if (il_ok or ol_ok) else []
    return _clean(out)


def _clean(v):
    """Drop None values (fewer tokens; an absent field reads as 'not given')."""
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items() if x is not None}
    if isinstance(v, list):
        return [_clean(x) for x in v]
    return v
