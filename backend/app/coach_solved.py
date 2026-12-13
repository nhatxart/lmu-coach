"""The solved laps for the LLM coach: the ideal lap and the optimal line, compacted.

`solved_laps_for` gathers the two the same way their endpoints do (it calls the
route functions in main.py, so the caches are shared): the ideal lap on the
driver's own line (computed when not cached, like /ideal-lap) and the optimal
line (cache only, like /optimal-line: the optimiser never runs here). Each part
may be missing; that is recorded with a status and a reason, never raised, and
each part is time-bounded.

`summarise_solved` turns the two responses into a small dict for the prompt:
a local LLM has a limited context, so only the headline numbers, the corners
with material gain (merged by corner number) and the caveats go in. Numbers are
rounded; within-uncertainty and low-confidence items are marked, never dropped
silently when they are big.
"""
from __future__ import annotations

import concurrent.futures as cf
import logging
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

IDEAL_TIMEOUT_S = 90.0        # the ideal lap may be computed on a cold cache (~10 s typical)
OPTIMAL_TIMEOUT_S = 30.0      # cache read + /trackmap (~5 s typical)
MAX_CORNERS = 6
MIN_GAIN_S = 0.03             # a corner part below this is not material
NOTABLE_UNCERTAIN_S = 0.15    # a within-uncertainty optimal-line gain this big is still shown, marked
LATERAL_MIN_M = 0.5           # line placement changes below this are "same"
ALONG_MIN_M = 3.0
BRAKE_MIN_M = 3.0
THROTTLE_MIN_S = 0.1

CAVEATS = [
    "Ideal lap = YOUR line driven at the grip limit of a model of this car fitted from these recordings; "
    "where you were already at the limit it keeps your speed. Its gains are about braking, throttle and "
    "minimum speed, not line.",
    "Optimal line = a quasi-steady point-mass model inside the measured track corridor: an estimate. Its "
    "per-corner gains compare the model on your line with the model on the optimal line, so they are about "
    "line placement.",
    "Items marked uncertain are within the model's uncertainty (the range includes no gain): possibilities "
    "to try, not firm advice.",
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


def solved_laps_for(path: Path, source: str, lap_number: int | None, *,
                    ideal_fn: Callable | None = None, optimal_fn: Callable | None = None,
                    ideal_timeout_s: float = IDEAL_TIMEOUT_S,
                    optimal_timeout_s: float = OPTIMAL_TIMEOUT_S) -> dict:
    """{"ideal": response | {"status", "reason"}, "optimal": ...}; never raises."""
    file = Path(path).name
    jobs = {"ideal": (ideal_fn or _default_ideal, ideal_timeout_s),
            "optimal": (optimal_fn or _default_optimal, optimal_timeout_s)}
    out: dict = {}
    ex = cf.ThreadPoolExecutor(max_workers=2, thread_name_prefix="solved")
    try:
        futs = {k: ex.submit(fn, source, file, lap_number) for k, (fn, _) in jobs.items()}
        for k, fut in futs.items():
            try:
                res = fut.result(timeout=jobs[k][1])
                out[k] = res if isinstance(res, dict) else {"status": "error", "reason": "no response"}
            except cf.TimeoutError:
                log.warning("solved laps: %s for %s lap %s took over %.0f s, left out", k, file, lap_number, jobs[k][1])
                out[k] = {"status": "timeout", "reason": f"not ready within {jobs[k][1]:.0f} s"}
            except Exception as e:      # an HTTPException from the route, a data problem, a bug
                log.warning("solved laps: %s failed for %s lap %s: %s: %s", k, file, lap_number, type(e).__name__, e)
                out[k] = {"status": "error", "reason": f"{type(e).__name__}: {getattr(e, 'detail', e)}"}
    finally:
        ex.shutdown(wait=False, cancel_futures=True)   # a timed-out job finishes in the background
    return out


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


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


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


def _line_words(c: dict) -> str:
    parts = []
    for key, label in (("turn_in", "turn-in"), ("apex", "apex"), ("exit", "exit")):
        p = c.get(key) or {}
        you, opt = p.get("you") or {}, p.get("opt") or {}
        if not you or not opt:
            continue
        bits = [b for b in (_along(_num(opt.get("s")) - _num(you.get("s"))), _lateral(c.get("turn"), you, opt)) if b]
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
    rng = o.get("line_gain_range_s") or [None, None]
    h = {
        "status": "ok",
        "line_gain_s": _r(o.get("line_gain_s")),
        "line_gain_range_s": _rng(rng[0], rng[1]) if len(rng) == 2 else None,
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
    # t_est_ideal_s is not passed on, so its note is not either
    notes = [n for n in (ol.get("notes") or []) if n and not str(n).startswith("t_est_ideal_s")]
    if notes:
        h["notes"] = notes[:3]
    return h


def summarise_solved(solved: dict | None) -> dict:
    """A compact, LLM-friendly summary of solved_laps_for's result."""
    solved = solved or {}
    il, ol = solved.get("ideal") or {}, solved.get("optimal") or {}
    il_ok, ol_ok = il.get("status") == "ok", ol.get("status") == "ok"
    out: dict = {
        "ideal_lap": _ideal_headline(il) if il_ok else _unavailable(il, "ideal lap"),
        "optimal_line": _optimal_headline(ol) if ol_ok else _unavailable(ol, "optimal line"),
    }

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
            if c.get("extrapolated"):
                part["flags"] = ["extrapolated"]
            slot(c.get("n"), c.get("name"), c.get("s0"), c.get("s1"))["ideal"] = part

    if ol_ok:
        inputs = {_key(r.get("n"), r.get("name")): r for r in ((ol.get("inputs") or {}).get("corners") or [])}
        for c in ol.get("corners") or []:
            g = _num(c.get("gain_s"))
            unc = bool(c.get("within_uncertainty"))
            if g < MIN_GAIN_S or (unc and g < NOTABLE_UNCERTAIN_S):
                continue
            rng = c.get("gain_range_s") or [None, None]
            part = {"gain_s": _r(g), "range_s": _rng(rng[0], rng[1]) if len(rng) == 2 else None,
                    "line": _line_words(c),
                    "min_speed_kmh": {"you": _r(c.get("vmin_you_kmh"), 0), "optimal": _r(c.get("vmin_opt_kmh"), 0)}}
            iw = _input_words(inputs.get(_key(c.get("n"), c.get("name"))))
            if iw:
                part["inputs"] = iw
            flags = [f for f in ("edge_limited", "extrapolated") if c.get(f)]
            if unc:
                flags.insert(0, "uncertain")
            if flags:
                part["flags"] = flags
            slot(c.get("n"), c.get("name"), c.get("s0"), c.get("s1"))["optimal_line"] = part

    def rank(row):
        i = _num((row.get("ideal") or {}).get("gain_s"))
        o = row.get("optimal_line") or {}
        og = _num(o.get("gain_s")) * (0.5 if "uncertain" in (o.get("flags") or []) else 1.0)
        return i + og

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
