"""
Ideal lap validation (design docs/superpowers/specs/2026-11-10-ideal-lap-design.md §9).

One PAIR = (fit set, test laps); the test laps are never in the fit.
  --holdout odd  : fit on the even qualifying laps of --sim (plus any other --fit
                   files), test on its odd laps.
  --holdout file : fit on the --fit files only, test on --sim (cross-session, or
                   cross-track when the tracks differ: V11, report only).
Default: odd when --sim is among --fit, else file. Test laps = the 3 fastest
qualifying laps of the test set (--laps).

Prints one line per test lap with the §9 metrics, then the pair's summary:
  V1  load model R2 per wheel (test file) and axle-mean lam bias in hard cornering
  GATE the pair's gate row (§15 V5, §15.x 3): main | low_confidence (still in the gate) |
      excluded_few_laps (any class with < 3 fit laps); the fit set's self-check (C3 gives `low` above sd 0.075)
  V2  level: 0.75 quantile of log(observed / predicted) on the held-out saturated samples (per
      axle, pooled; the calibration's own statistic, §15 V5), the median printed after it
  V3  spread: log sd of the same
  V4  V2 inside the fit's beta (per pair; the share over pairs is the summary's job)
  V5  plain model (unclamped) at level x 1.10: share of the lap > 2 km/h under driven, worst km/h
  V6  unclamped envelope time over the test laps (spread %), clamped reported; report only (§15 V5)
  V6b fit on the even / odd / all laps of the fit set, plain model (no clamp, no measured power) on
      the first test lap's line: spread % (report only; its limit comes from the first run, §15.x 4)
  V7  (file holdout) ideal time fitted without vs with the test file (%)
  V8  (no tyre forces) ideal time for drag d2 x 0.7 / x 1.3 (s)
  V9  gain for laps within 1 % of the file's best: 0..3 % of the lap, gain_min > 0
  V10 axle status, terms, knee (vs tyre v3), binding-code shares
  V12 run time of one lap's analysis (s)
  V13 clamped share, gain with / without the clamp, gain share in extrapolated corners
  V14 (file holdout) per-axle V2 on the test file's odd laps, without and with the trim
      taken from its even laps; setup_differs of the test file against the fit files
  V15 public lap times: driven %, ideal %, public_check (needs public_laptimes.json)

--inputs (ideal inputs, design 2026-11-24-ideal-inputs-1lite §7; --holdout odd): maps per FILE,
fitted on its even laps (held out) and on all laps (as the app); test laps = its odd laps.
  I1 brake map held out: gated on RMS <= 3.5 % pts; R2 (>= 0.93) reported, not gated (user D3)
  I2 throttle: gxa R2 >= 0.90, part RMS <= 10
  I3 steering (measured slips) held-out R2 >= 0.95 at the gate lag (the served map has its own lag)
  I4 reproduce your lap (§3.1) per test lap; steering is the served C5 reference (user D1:
     base map + the per-Lap-Dist residual of the file's OTHER laps, never the reproduced lap)
  I5 another lap (inp_p3 method): brake absolute, throttle delta, steering absolute (C5, the
     residual from the even (fit) laps only), RMS where
     the laps differ by > 2 km/h <= brake 3.5 (Hypercar) / 4.5 (other classes, user D2), throttle
     14, steering 10 (Hypercar) or 13 % of lock. The brake map is the app's fit, so it leaves out
     samples within +-SMOOTH_N // 2 of ABS (task 9); at the target lap's ABS points (the same
     margin mask) the brake error is one-sided (user D2, see _brake_error).
  Each gated row has a status pass | data_limited | fail (user D3): data_limited = it fails only
  by a refusal or data limit the app itself shows (see _map_rows); a measured number over its
  limit is fail, and so is a code exception ("<k> map failed:", "ideal inputs failed:"). The
  file's gate status is the worst; the UI gate counts only `fail`.
  E1 (user 12/4/2026): fewer than 3 fit laps (the even qualifying laps, MIN_FIT_LAPS) -> the
  file's gate status is `excluded` ("N fit laps (< 3)"); its rows are still printed and written.
  E2 (user 12/4/2026): KNOWN_EXCEPTIONS (file-name substring -> {rows, reason}) keep their real
  status; a listed fail whose every failing row/input is covered prints "KNOWN EXCEPTION:
  <reason>" and counts as known_exception, any uncovered failure keeps it fail.
--summary JSON... [--json OUT]: counts pass / data_limited / fail / excluded_laps /
  excluded_fit_laps (E1) / known_exception over --json outputs, the E1-excluded files that would
  fail, and the verdict (no fail outside the known exceptions); --json writes it as JSON.
  I6 spread of the ideal's brake point / throttle pick-up per corner (median <= 6 m / 0.15 s)
  I7 plausibility violations (0)   I8 run time added (<= 0.5 s)   I6-I8 report only.
  PROBE the even-lap maps in the probes' form (spec §1.1-§1.3). < 3 qualifying laps: excluded.

Read-only on the recordings. Reductions are cached in --cache (default
%TEMP%/ideal_lap_cache), never under data/.

    python -I backend/tools/ideal_lap_report.py --fit "COTA*Ferrari*10-27" --sim "COTA*Ferrari*10-30"
    python -I backend/tools/ideal_lap_report.py --fit Porsche_COTA --sim Porsche_COTA --holdout odd --json out.json
"""
from __future__ import annotations

import argparse
import contextlib
import fnmatch
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))

from app import ideal_car as C  # noqa: E402
from app import ideal_solver as SV  # noqa: E402
from app import ideal_store as ST  # noqa: E402
from app.ideal_lap import analyse_lap, public_block  # noqa: E402
from app.ideal_state import (GRID_HZ, FileReduction, lap_raw, lap_state, load_reduction,  # noqa: E402
                             qualifying_laps, setup_fingerprint, _ensure_wheel_channels)


def resolve(sessions: Path, spec: str) -> Path:
    """A file name, a glob, or a unique substring of one."""
    p = sessions / spec
    if p.exists():
        return p
    names = sorted(x.name for x in sessions.glob("*.duckdb"))
    hits = [n for n in names if fnmatch.fnmatch(n, spec)] or [n for n in names if spec in n]
    if len(hits) != 1:
        raise SystemExit(f"'{spec}' matches {len(hits)} files: {hits[:8]}")
    return sessions / hits[0]


def level_stats(car, axles, states) -> dict:
    """V2 / V3 per axle and pooled: log(|gy| / A_j) on base & saturated samples
    (the fit's own rules), as ideal_store.selfcheck."""
    out, pool = {}, []
    for j, (idx, name) in enumerate(((C.FRONT, "front"), (C.REAR, "rear"))):
        x = []
        for s in states:
            gxt = s.gx + s.grade + car.drag(s.v)
            ay = np.abs(s.gy)
            base = (np.abs(gxt) < 0.2) & (ay > 0.45 * np.percentile(ay, 99)) & (s.v > 15) & (np.abs(s.yawacc) < 0.4)
            ax = axles[j]
            if ax.saturation == "grip_fraction" and s.gf is not None:
                sat = s.gf[list(idx)].mean(0) < C.GF_SATURATED
            elif ax.knee_deg is not None and s.slip is not None:
                sl = s.slip[list(idx)].mean(0)
                sat = (sl >= ax.knee_deg) & (sl <= ax.knee_deg + C.KNEE_SPAN_DEG)
            else:
                continue
            m = base & sat
            x.append(np.log(ay[m] / car.axles(s.v, s.gx, s.gy, s.gz)[j][m]))
        x = np.concatenate(x) if x else np.zeros(0)
        out[name] = _stat(x)
        pool.append(x)
    out["all"] = _stat(np.concatenate(pool))
    return out


def _stat(x) -> dict:
    """V2 shift = the 0.75 quantile, the level's own statistic (design §15 V5;
    PREVIOUSLY the median, which a q 0.75 calibration puts ~0.67 sd below 0);
    the median is reported next to it."""
    if not len(x):
        return {"n": 0, "shift": None, "median": None, "sd": None}
    return {"n": int(len(x)), "shift": float(np.quantile(x, C.LEVEL_Q)), "median": float(np.median(x)),
            "sd": float(np.std(x))}


def lam_bias(lm, states) -> dict:
    """V1: axle-mean lam in hard cornering, modelled vs measured (relative)."""
    v, gx, gy, gz = (np.concatenate([getattr(s, k) for s in states]) for k in ("v", "gx", "gy", "gz"))
    L = np.concatenate([s.L(lm.source) for s in states], axis=1)
    meas, mod = L / lm.static[:, None], lm.lam(v, gx, gy, gz)
    hard = np.abs(gy) > 0.6 * np.percentile(np.abs(gy), 99)
    f = lambda a, ix: float(a[ix].mean(0)[hard].mean())               # noqa: E731
    return {"front": f(mod, [0, 1]) / f(meas, [0, 1]) - 1, "rear": f(mod, [2, 3]) / f(meas, [2, 3]) - 1}


def fit_info(g, n_laps: int, scope: str = "track", sc: dict | None = None) -> dict:
    """As the store: with the self-check `sc` (ST.selfcheck of the fit set) the
    C3 rule applies (sd > 0.075 -> low, beta >= 0.05)."""
    beta, conf, weak = ST.beta_and_confidence(scope, n_laps, g, sc)
    i = g.info
    return {"scope": scope, "n_laps": n_laps, "n_files": i["n_files"], "load_source": i["load_source"],
            "confidence": conf, "beta": beta, "notes": list(weak), "selfcheck": sc,
            "axles": i["axles"], "s_front": i["s_front"],
            "kappa_brake": i["kappa_brake"], "kappa_trac": i["kappa_trac"], "drag": i["drag"]}


def car_with(g, lm) -> C.CarModel:
    d = g.car_for(next(iter(g.load_models))).to_dict()
    d["load"] = lm.to_dict()
    return C.CarModel.from_dict(d)


def subset(red: FileReduction, laps) -> FileReduction:
    return FileReduction(**{**red.__dict__, "laps": list(laps)})


HF1 = "lmu-coach-recorder hf1"


def legacy_recorder(meta: dict) -> bool:
    """True for a recording made before the HF1 recorder (10/19/2026): its
    metadata RecordedBy is not 'lmu-coach-recorder hf1' (v4, v3, the first
    shared-memory recorder, or none at all). Kept files copy the original's
    metadata, so they count as what they were cut from."""
    return not str((meta or {}).get("RecordedBy") or "").startswith(HF1)


# The fewest fit laps a gated pair may have (user decision 11/23/2026, ideal-lap gate);
# the inputs gate uses the same rule (E1, user 12/4/2026).
MIN_FIT_LAPS = 3


def gate_row(car_class: str, n_fit: int, confidence: str, legacy: bool = False) -> dict:
    """Design §15 V5 with §15.x 3: the gate takes every pair (Hypercar and
    LMGT3) whose fit set has >= 3 qualifying laps. Low-confidence pairs
    (C3 or default terms) stay IN the gate (excluding them would make V3
    tautological) and are reported in their own row.
    BUG FIX (validation r2): the >= 3 rule was applied to LMGT3 only, so the
    1-2-lap Hypercar fits (Genesis Sarthe, Ferrari Road Atlanta, Valkyrie,
    Aston 2to1) were labelled main / low_confidence and counted in the gate.
    Fix: they are `excluded_few_laps`, whatever the class.
    Gate decision 11/23/2026 (design §16): a pair with any file from the old
    recorder (`legacy`, see legacy_recorder) is `excluded_legacy_recorder`; such
    files stay low confidence in the app (the C3 rule), they are not gated."""
    if legacy:
        return {"gated": False, "row": "excluded_legacy_recorder",
                "reason": "a file of the pair is from the old recorder (RecordedBy not hf1)"}
    gated = n_fit >= MIN_FIT_LAPS
    row = ("low_confidence" if confidence == "low" else "main") if gated else "excluded_few_laps"
    return {"gated": gated, "row": row,
            "reason": None if gated else f"{n_fit} fit laps (< {MIN_FIT_LAPS}, {car_class})"}


def v6b(fit_reds: list, car_class: str, lm, raw_line: dict) -> dict:
    """Design §15 V4 C2 / §15.x 4 (report only, no limit yet): the fit on the
    even / odd / all laps of the fit set, each car's plain model (no clamp, no
    measured power) on the first test lap's line; spread = (max - min) / mean."""
    out = {}
    for name, sl in (("even", slice(0, None, 2)), ("odd", slice(1, None, 2)), ("all", slice(None))):
        reds = [subset(r, sorted(r.laps, key=lambda s: s.lap_number)[sl]) for r in fit_reds]
        reds = [r for r in reds if r.laps]
        try:
            g = C.fit_group(reds, car_class)
        except (C.InsufficientData, ValueError, IndexError, np.linalg.LinAlgError) as e:
            out[name] = None
            out.setdefault("errors", {})[name] = str(e)
            continue
        out[name] = SV.solve(car_with(g, lm), raw_line, clamp=False)["time"]
    ts = [out[k] for k in ("even", "odd", "all") if out.get(k) is not None]
    out["spread_pct"] = 100 * (max(ts) - min(ts)) / float(np.mean(ts)) if len(ts) >= 2 else None
    return out


# ── --inputs: ideal inputs validation (design 2026-11-24-ideal-inputs-1lite §7) ──
# Inputs are per FILE, whatever --holdout says: maps fitted on the even qualifying
# laps of --sim are the held-out maps (I4-I7 run on its odd laps with them); maps
# fitted on all its laps are what the app serves (I1-I3 read their stored
# held-out scores, which are even -> odd too, and I8 times that fit).

# User decisions 12/3/2026 (gate): I1 is gated on RMS only, its R2 (0.93) is reported (D3);
# the I5 brake limit is 4.5 % pts for every class but Hypercar, 3.5 for Hypercar (D2). I1 and
# I4 brake stay 3.5 for every class. PREVIOUSLY I1 gated R2 and RMS, and I5 brake was 3.5 for all.
I_LIMITS = {"i1": {"r2": 0.93, "rms": 3.5}, "i2": {"r2": 0.90, "rms": 10.0}, "i3": {"r2": 0.95},
            "i5": {"brake_hypercar": 3.5, "brake_other": 4.5, "throttle": 14.0,
                   "steer_hypercar": 10.0, "steer_other": 13.0},
            "i6": {"brake_m": 6.0, "throttle_s": 0.15}, "i7": {"violations": 0}, "i8": {"s": 0.5}}
I_GATED = ["i1", "i2", "i3", "i4", "i5"]
DIFFER_MS = 2 / 3.6               # inp_p3: points where the two laps differ by > 2 km/h
CORNER_MATCH_M = 50.0             # I6: one corner on two laps = window starts within 50 m
I2_R2_SLACK = 0.001               # D3: I2 R2 below 0.90 by less than this, part RMS passing = data limit
THIN_HALF = "held-out half too thin to score (no score)"


def _i5_limits(car_class: str) -> dict:
    """I5 limits of a class (D2): brake and steering differ for Hypercar."""
    hc = car_class == "Hypercar"
    i5 = I_LIMITS["i5"]
    return {"brake": i5["brake_hypercar"] if hc else i5["brake_other"], "throttle": i5["throttle"],
            "steer": i5["steer_hypercar"] if hc else i5["steer_other"]}


def _status(passed: bool, limits: list) -> str:
    """D3: pass, else data_limited when every reason it fails is a data limit, else fail."""
    return "pass" if passed else ("data_limited" if limits else "fail")


def fit_maps(states: list, car):
    """(InputMaps, seconds) of the three fits on `states` (as fit_input_maps,
    without its scope rule and cache: the caller picks the laps)."""
    from app import ideal_inputs as II
    t0 = time.time()
    got, refused = {}, {}
    for k, fit in (("brake", lambda: II.fit_brake_map(states, car)),
                   ("throttle", lambda: II.fit_throttle_map(states, car)),
                   ("steer", lambda: II.fit_steer_map(states))):
        try:
            m = fit()
        except Exception as exc:                                      # report, never stop the run
            m = f"{k} map failed: {type(exc).__name__}: {exc}"
        got[k], refused[k] = (None, m) if isinstance(m, str) else (m, None)
    return II.InputMaps(got["brake"], got["throttle"], got["steer"],
                        {k: v for k, v in refused.items() if v}), time.time() - t0


def lap_inputs(res: dict, added_s: float, L: float | None = None) -> dict:
    """What the I-rows need of one analyse_lap(input_maps=...) result."""
    ln = res["_line"]
    if L is None:
        L = float(ln["s"][-1] + ln["ds"])
    return {"inputs": res.get("inputs"), "trace": res["trace"], "corners": res["corners"],
            "added_s": float(added_s), "L": float(L)}


def _has_steering(states) -> bool:
    return bool(states) and all(s.steer is not None and s.yaw is not None and s.alpha is not None for s in states)


def _steer_r2_from_reason(reason: str | None):
    """The held-out R2 a refused steering map names ("steering map R2 0.912 < 0.95")."""
    import re
    m = re.search(r"R2 (-?[0-9.]+) <", reason or "")
    return float(m.group(1)) if m else None


def _is_r2_refusal(reason: str | None) -> bool:
    """A steering refusal by the R2 gate ("steering map R2 0.912 < 0.95"), not by missing data."""
    return _steer_r2_from_reason(reason) is not None


def _is_error(reason: str | None) -> bool:
    """A code exception, not a refusal: "<k> map failed: <Exc>: ..." (fit_maps, ideal_inputs)
    or "ideal inputs failed: <Exc>: ..." (the inputs block). Second final review, Important 1:
    PREVIOUSLY any non-R2 reason was a data limit, so a crash read as data_limited. A crash is a
    bug: the row is fail and the reason is shown (`error` / `errors`)."""
    import re
    return bool(reason) and bool(re.match(r"(brake|throttle|steer) map failed:|ideal inputs failed:", reason))


def _map_rows(maps_app, has_steer: bool) -> dict:
    """I1-I3: the app maps' held-out scores (fit even laps, score odd ones)."""
    # D3 (user 12/3/2026): every row has `status` pass | data_limited | fail and `data_limits`
    # (the reasons). Data limits, exactly: a map refused with its reason string (the app shows
    # it); no score because the held-out half is too thin; I2 R2 below 0.90 by < I2_R2_SLACK with
    # the part RMS passing. A measured number over its limit is fail.
    b, t, s = maps_app.brake, maps_app.throttle, maps_app.steer
    i1 = {"threshold": I_LIMITS["i1"], "r2": None if b is None else b.r2, "rms": None if b is None else b.rms_pct,
          "reason": maps_app.refused.get("brake"), "gated_on": "rms"}
    # D3: gated on RMS only; R2 reported with whether it would pass (Imola 12/3: R2 0.928 with
    # RMS 3.20, a narrower spread of y, not a worse map). PREVIOUSLY R2 and RMS were gated.
    i1["r2_would_pass"] = bool(i1["r2"] is not None and i1["r2"] >= I_LIMITS["i1"]["r2"])
    i1["pass"] = bool(i1["rms"] is not None and i1["rms"] <= I_LIMITS["i1"]["rms"])
    lim1 = [] if i1["pass"] or i1["rms"] is not None or _is_error(i1["reason"]) else [i1["reason"] or "I1: " + THIN_HALF]
    i1["data_limits"], i1["status"] = lim1, _status(i1["pass"], lim1)

    i2 = {"threshold": I_LIMITS["i2"], "r2": None if t is None else t.r2,
          "rms_part": None if t is None else t.rms_pct_part, "reason": maps_app.refused.get("throttle")}
    i2["pass"] = bool(i2["r2"] is not None and i2["rms_part"] is not None and i2["r2"] >= I_LIMITS["i2"]["r2"]
                      and i2["rms_part"] <= I_LIMITS["i2"]["rms"])
    lim2 = []
    if not i2["pass"]:
        # PREVIOUSLY any missing number was a thin half, but score_throttle returns
        # (r2, None) when the half has a valid R2 and too few part-throttle samples: a
        # measured R2 of 0.70 was hidden as data_limited (review, fix round 2). Fix: a
        # missing part RMS is a data limit only with R2 passing or within the slack.
        if _is_error(i2["reason"]):
            lim2 = []                          # a code exception: fail (Important 1)
        elif i2["r2"] is None or (i2["rms_part"] is None
                                  and i2["r2"] >= I_LIMITS["i2"]["r2"] - I2_R2_SLACK):
            lim2 = [i2["reason"] or "I2: " + THIN_HALF]
        elif i2["rms_part"] is None:
            lim2 = []                          # a measured R2 under its limit: fail
        elif (i2["rms_part"] <= I_LIMITS["i2"]["rms"]
              and I_LIMITS["i2"]["r2"] - i2["r2"] < I2_R2_SLACK):
            # PREVIOUSLY "%.4f": R2 0.89996 printed "0.9000 below 0.9". Five digits and the gap.
            gap = I_LIMITS["i2"]["r2"] - i2["r2"]
            lim2 = [f"I2 R2 {i2['r2']:.5f} below {I_LIMITS['i2']['r2']} by {gap:.5f} (< {I2_R2_SLACK}) with part RMS "
                    f"{i2['rms_part']:.1f} passing"]
    i2["data_limits"], i2["status"] = lim2, _status(i2["pass"], lim2)

    r2 = s.r2_measured if s is not None else _steer_r2_from_reason(maps_app.refused.get("steer"))
    i3 = {"threshold": I_LIMITS["i3"], "applies": has_steer, "r2_measured": r2,
          "r2_us": None if s is None else s.r2_us, "reason": maps_app.refused.get("steer"),
          # task 9: r2_measured is scored at the gate lag, the served map at its own lag
          "gate_lag_s": None if s is None else s.gate_lag_s, "lag_s": None if s is None else s.lag_s}
    i3["pass"] = bool(has_steer and r2 is not None and r2 >= I_LIMITS["i3"]["r2"])
    # R32: maps_app is the SERVED (all-lap) map; its refusal by the R2 gate is a measured
    # number under the limit, so fail. Other refusals (a missing channel, no laps, a thin
    # half with no score) stay data limits. PREVIOUSLY every steering refusal was
    # data_limited, so I3 could never fail.
    lim3 = [] if i3["pass"] or not has_steer else (
        [i3["reason"]] if i3["reason"] and not _is_r2_refusal(i3["reason"]) and not _is_error(i3["reason"]) else
        ([] if i3["reason"] or r2 is not None else ["I3: " + THIN_HALF]))
    i3["data_limits"], i3["status"] = lim3, _status(i3["pass"], lim3)
    for r in (i1, i2, i3):                     # Important 1: the exception behind a fail, shown
        r["error"] = r["reason"] if r["status"] == "fail" and _is_error(r["reason"]) else None
    return {"i1": i1, "i2": i2, "i3": i3}


def _i4(laps: list, car_class: str, has_steer: bool) -> dict:
    """I4: "reproduce your lap" (§3.1) per test lap and input; a refused input
    (e.g. the throttle TC-zone gate) has no number and does not pass."""
    from app import ideal_inputs as II
    lim_s = II.LIMITS["steer_hypercar"] if car_class == "Hypercar" else II.LIMITS["steer_other"]
    out = {"threshold": {"brake": II.LIMITS["brake"], "throttle": II.LIMITS["throttle"], "steer": lim_s}}
    for k, key in (("brake", "brake_rms"), ("throttle", "throttle_rms"), ("steer", "steer_rms_pct_lock")):
        per = []
        for lp in laps:
            rep = (lp["inputs"] or {}).get("reproduce") or {}
            x = rep.get(key)
            passed = bool((rep.get("pass") or {}).get(k))
            per.append({"rms": x, "pass": passed,
                        "reason": None if passed else ((rep.get("refused") or {}).get(k)
                                                       or (lp["inputs"] or {}).get("reason"))})
        row = {"applies": has_steer if k == "steer" else True, "laps": per,
               "pass": bool(per) and all(p["pass"] for p in per)}
        if k == "throttle":
            row["excluded_share"] = [((lp["inputs"] or {}).get("reproduce") or {}).get("throttle_excluded_share")
                                     for lp in laps]
        # D3: a lap with no number but a reason is a refusal the app shows (data limit);
        # a lap with a number over the limit, or no number and no reason, is fail
        # R32: I4 runs on the served map, so a steering R2 refusal there is fail
        # Important 1: an exception ("... map failed:", "ideal inputs failed:") is fail, reason in `errors`
        bad = [p for p in per if not p["pass"]]
        lim = ([f"I4 {k}: {p['reason']}" for p in bad]
               if bad and all(p["rms"] is None and p["reason"] and not _is_r2_refusal(p["reason"])
                              and not _is_error(p["reason"]) for p in bad) else [])
        row["data_limits"], row["status"] = lim, _status(row["pass"], lim)
        row["errors"] = list(dict.fromkeys(p["reason"] for p in bad if _is_error(p["reason"])))
        out[k] = row
    out["pass"] = all(out[k]["pass"] for k in ("brake", "throttle")) and (out["steer"]["pass"] or not has_steer)
    _row_status(out, ("brake", "throttle", "steer") if has_steer else ("brake", "throttle"))
    return out


def _row_status(out: dict, keys) -> None:
    """I4 / I5 row status from its inputs `keys` (D3): fail if any input fails on a
    number, else data_limited if any is data-limited, else pass."""
    sts = [out[k]["status"] for k in keys]
    out["status"] = "fail" if "fail" in sts else ("data_limited" if "data_limited" in sts else "pass")
    out["data_limits"] = [x for k in keys for x in out[k]["data_limits"]]
    out["errors"] = list(dict.fromkeys(x for k in keys for x in (out[k].get("errors")
                                                                 or ([out[k]["error"]] if out[k].get("error") else []))))
    out["pass"] = out["status"] == "pass"


def _abs_points(a) -> np.ndarray:
    """D2: the ABS points of one lap, the module's margin mask (any ABS > 0 within
    +-ABS_MARGIN_N samples of the same lap, as the brake map's fit mask)."""
    from app import ideal_inputs as II
    return II._abs_near(a, II.ABS_MARGIN_N).astype(bool)


# D2 (user 12/3/2026), direction: at the tyre limit any pedal above the limit pedal gives the
# same decel, so where the lap playing the ideal had ABS, the map (decel -> pedal) reads the
# LIMIT pedal and cannot see how far past it you pressed: a map pedal BELOW your recorded one is
# no error there, a map pedal ABOVE it still counts (gate investigation finding 3: "an error
# counts only where the map's pedal is ABOVE yours"; the ABS-near bias was -3 to -6 pts).
# Physics: at an ABS point the decel is capped by the tyre, so the map (decel -> pedal) returns
# the pedal that capped decel implies, and your recorded pedal exceeds it: a lower prediction is
# forgiven, error = max(pred - rec, 0). (Ruling R31; the task brief had the sign backwards.)
def _brake_error(pred, rec, on_abs) -> tuple:
    """(error, one_sided mask): pred - rec, one-sided max(pred - rec, 0) at ABS points."""
    e = np.asarray(pred, float) - np.asarray(rec, float)
    on_abs = np.asarray(on_abs, bool)
    return np.where(on_abs, np.maximum(e, 0.0), e), on_abs


def _i5_input_status(k: str, r: dict, lims: dict, refused: dict, served_refused: dict | None = None) -> dict:
    """D3 status of one I5 input: pass on its limit; no score with the (even-lap) map
    refused = data_limited (the reason); a number over the limit (or no score
    unexplained) = fail. R32: a steering R2 refusal of the even-lap split is a data
    limit only while the SERVED (all-lap) map is not refused by its R2 gate too."""
    passed = bool(r["rms_differ"] is not None and r["rms_differ"] <= lims[k])
    lim = [] if passed or r["rms_differ"] is not None or not refused.get(k) else [f"I5 {k}: {refused[k]}"]
    if lim and k == "steer" and _is_r2_refusal(refused.get(k)) and _is_r2_refusal((served_refused or {}).get(k)):
        lim = []
    err = refused.get(k) if not passed and r["rms_differ"] is None and _is_error(refused.get(k)) else None
    if err:                                    # Important 1: a map that threw is a bug, fail
        lim = []
    return {"pass": passed, "data_limits": lim, "status": _status(passed, lim), "error": err}


def _rms(x) -> float | None:
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(x * x))) if len(x) else None


def _another_lap_arrays(car, maps, s) -> dict:
    """One test lap for I5 (inp_p3): pedals and steering 0.2 s smoothed and
    delayed by their map's lag (the input aligned to its response), the map's
    inverse at the lap's own state, and the Lap Dist axis."""
    from app import ideal_inputs as II
    from app.ideal_state import SMOOTH_N, smooth
    v = np.asarray(s.v, float)
    n = len(v)
    gxa = s.gx + s.grade
    gxt = gxa + car.drag(v)
    gy = np.asarray(s.gy, float)
    lag = lambda m: 0 if m is None else int(round(m.lag_s * GRID_HZ))   # noqa: E731
    d = {"v": v, "brk": smooth(s.brk, SMOOTH_N), "thr": II._shift(smooth(s.thr, SMOOTH_N), lag(maps.throttle))}
    d["steer"] = None if s.steer is None else II._shift(smooth(s.steer, SMOOTH_N), lag(maps.steer))
    brake, drive = II._modes(maps, car, v, gxt, gy)
    d["mode"] = np.where(brake, -1, np.where(drive, 1, 0)).astype(float)
    d["p_brk"] = (np.where(brake, np.clip(maps.brake.pedal(-gxt, v), 0, 100), 0.0) if maps.brake is not None else None)
    if maps.throttle is not None:
        tm = maps.throttle
        d["p_thr"] = np.where(drive, np.clip(tm.pedal(tm.fraction(gxa, v, gy, car.power(v, gy))), 0, 100), 0.0)
    else:
        d["p_thr"] = None
    d["abs_pts"] = _abs_points(s.abs).astype(float)                    # D2: one-sided brake points
    if s.ld is not None:
        ld = np.asarray(s.ld, float)[:n]
        ld = np.concatenate([ld, ld[-1] + np.cumsum(v[len(ld):]) / GRID_HZ]) if len(ld) < n else ld
    else:
        ld = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) / GRID_HZ)])
    d["ld"] = ld
    d["p_steer"] = None
    if maps.steer is not None and s.yaw is not None:
        # PREVIOUSLY the base map alone. Fix (user D1 = C5): + r(Lap Dist) as the
        # app serves it. `maps` here is the even-lap map, so its residual rows are
        # the fit laps' only; the test lap's own row is left out all the same.
        # The residual is looked up at the sample's OWN Lap Dist: the target is the
        # steering delayed by the lag against the state at t, as the rows were
        # binned. Without a recorded Lap Dist (the cumsum stand-in above) r = 0.
        d["p_steer"] = maps.steer.steer(s.yaw / np.maximum(v, 5.0), gy)
        if s.ld is not None:
            d["p_steer"] = d["p_steer"] + maps.steer.resid(ld, exclude_lap=s.lap_number)
    return d


def _i5_pair(A: dict, B: dict, lock) -> dict | None:
    """One ordered I5 pair: A = lap i (the reference), B = lap j (plays the ideal;
    its inputs are predicted). None when the laps share < 2 points of the 2 m grid;
    else {"diff": mask where the laps differ by > 2 km/h, k: (e, e0, one_sided or None)}
    for each input both laps carry."""
    grid = np.arange(max(A["ld"][0], B["ld"][0]) + 5, min(A["ld"][-1], B["ld"][-1]) - 5, 2.0)
    if len(grid) < 2:
        return None
    on = lambda d, a: np.interp(grid, d["ld"], a)             # noqa: E731
    out = {"diff": np.abs(on(B, B["v"]) - on(A, A["v"])) > DIFFER_MS}
    for k, inp, pk in (("brake", "brk", "p_brk"), ("throttle", "thr", "p_thr"), ("steer", "steer", "p_steer")):
        if A[pk] is None or B[pk] is None or A[inp] is None or B[inp] is None:
            continue
        if k == "steer" and not lock:
            continue
        ya, yb, pa, pb = on(A, A[inp]), on(B, B[inp]), on(A, A[pk]), on(B, B[pk])
        if k == "throttle":
            same = on(A, A["mode"]) == on(B, B["mode"])
            pred = np.clip(np.where(same, ya + (pb - pa), pb), 0, 100)
        else:
            pred = pb
        sc = 100.0 / lock if k == "steer" else 1.0
        e, e0, os_ = sc * (pred - yb), sc * (ya - yb), None
        if k == "brake":
            # D2: lap j (B) plays the ideal; at ITS ABS points (margin mask, taken on
            # the grid from the nearest sample) the error is one-sided. The "same as
            # your lap" context (e0) stays the plain signed error.
            e, os_ = _brake_error(pred, yb, on(B, B["abs_pts"]) >= 0.5)
        out[k] = (e, e0, os_)
    return out


def another_lap(car, maps, test_states: list, car_class: str, has_steer: bool,
                served_refused: dict | None = None) -> dict:
    """I5, ported from spikes/ideal-lap/inp_p3_delta.py: over all ordered pairs
    (i, j) of the test laps, predict lap j's inputs on the Lap Dist grid (2 m):
    brake ABSOLUTE (the map at j's state), throttle DELTA (lap i's pedal plus
    the map difference where both points are in the same mode, else absolute),
    steering ABSOLUTE in % of lock. RMS over the lap and where the two laps
    differ by > 2 km/h (the gated number); "same as your lap" for context."""
    lims = _i5_limits(car_class)
    L = [_another_lap_arrays(car, maps, s) for s in test_states]
    lock = maps.steer.lock_p995 if maps.steer is not None else None
    acc = {k: {"pred": [], "pred_d": [], "none": [], "none_d": []} for k in ("brake", "throttle", "steer")}
    one = {"all": [], "d": []}                         # D2: brake points scored one-sided
    pairs = 0
    for i in range(len(L)):
        for j in range(len(L)):
            if i == j:
                continue
            pr = _i5_pair(L[i], L[j], lock)
            if pr is None:
                continue
            pairs += 1
            diff = pr["diff"]
            for k in ("brake", "throttle", "steer"):
                if k not in pr:
                    continue
                e, e0, os_ = pr[k]
                if os_ is not None:
                    one["all"].append(os_)
                    one["d"].append(os_[diff])
                acc[k]["pred"].append(e)
                acc[k]["pred_d"].append(e[diff])
                acc[k]["none"].append(e0)
                acc[k]["none_d"].append(e0[diff])
    out = {"threshold": dict(lims), "pairs": pairs,
           "method": {"brake": "absolute, one-sided at ABS points (D2)", "throttle": "delta", "steer": "absolute"}}
    for k in ("brake", "throttle", "steer"):
        cat = lambda key: np.concatenate(acc[k][key]) if acc[k][key] else np.zeros(0)   # noqa: E731
        r = {"applies": has_steer if k == "steer" else True, "rms_lap": _rms(cat("pred")),
         "reason": None if pairs else "fewer than 2 test laps: no pair to score",
             "rms_differ": _rms(cat("pred_d")), "same_lap": _rms(cat("none")), "same_differ": _rms(cat("none_d"))}
        if k == "brake":                           # D2: the share of points scored one-sided
            share = lambda xs: float(np.concatenate(xs).mean()) if xs and sum(map(len, xs)) else None  # noqa: E731
            r["one_sided_share"], r["one_sided_share_differ"] = share(one["all"]), share(one["d"])
        r.update(_i5_input_status(k, r, lims, maps.refused or {}, served_refused))
        out[k] = r
    _row_status(out, ("brake", "throttle", "steer") if has_steer else ("brake", "throttle"))
    # Fewer than 2 test laps: no pair to score, so I5 is excluded (not gated), not failed
    out["excluded"] = None if pairs else "no pair: fewer than 2 test laps"
    return out


def _circ_spread(x: list, L: float) -> float | None:
    """max - min of lap positions, across the line when needed (relative to the first)."""
    if len(x) < 2:
        return None
    r = ((np.asarray(x, float) - x[0] + L / 2) % L) - L / 2
    return float(r.max() - r.min())


def _speed_at(trace: dict, x: float, L: float, key: str) -> float:
    """m/s of trace[key] (km/h) at lap position x (closed lap)."""
    ld = np.asarray(trace["lap_dist"], float) % L
    o = np.argsort(ld, kind="stable")
    return float(np.interp(x % L, ld[o], np.asarray(trace[key], float)[o], period=L)) / 3.6


def _i6(laps: list) -> dict:
    """I6: per corner, the spread (max - min) of the ideal's brake point (m) and
    throttle pick-up (s: metres at the ideal's speed there) over the test laps;
    the median over corners against 6 m / 0.15 s. Report only."""
    # Corners are matched across laps by their window start (within CORNER_MATCH_M),
    # not by `n`: PREVIOUSLY by n, but the windows are numbered per lap and a lap
    # that misses one window shifts every later n (Ferrari COTA 10-27: a 1204 m "spread").
    per, keys = {}, []
    for lp in laps:
        s0_of = {c["n"]: c["s0"] for c in lp["corners"] if c.get("kind") == "corner"}
        used = set()                       # one corner of a lap per key (close windows stay apart)
        for c in ((lp["inputs"] or {}).get("corners") or []):
            s0 = s0_of.get(c["n"])
            if s0 is None:
                continue
            key = next((k for k in keys if k not in used
                        and abs(((s0 - k + lp["L"] / 2) % lp["L"]) - lp["L"] / 2) <= CORNER_MATCH_M), None)
            if key is None:
                keys.append(s0)
                key = s0
            used.add(key)
            p = per.setdefault(key, {"brake": [], "thr": [], "v": [], "n": c["n"]})
            if (c.get("brake_point_m") or {}).get("ideal") is not None:
                p["brake"].append(c["brake_point_m"]["ideal"])
            x = (c.get("throttle_on") or {}).get("ideal_m")
            if x is not None:
                p["thr"].append(x)
                p["v"].append(_speed_at(lp["trace"], x, lp["L"], "v_kmh"))
    L = laps[0]["L"] if laps else 1.0
    rows, bs, ts = [], [], []
    for s0, p in sorted(per.items()):
        b = _circ_spread(p["brake"], L)
        tm = _circ_spread(p["thr"], L)
        t = None if tm is None else tm / max(float(np.median(p["v"])), 1.0)
        rows.append({"n": p["n"], "s0": s0, "brake_m": b, "throttle_s": t, "laps": [len(p["brake"]), len(p["thr"])],
                     "brake_at": p["brake"], "throttle_at": p["thr"]})
        bs += [] if b is None else [b]
        ts += [] if t is None else [t]
    out = {"threshold": I_LIMITS["i6"], "report_only": True, "corners": rows,
           "median_brake_m": float(np.median(bs)) if bs else None,
           "median_throttle_s": float(np.median(ts)) if ts else None}
    out["pass"] = bool((bs or ts) and (not bs or out["median_brake_m"] <= I_LIMITS["i6"]["brake_m"])
                       and (not ts or out["median_throttle_s"] <= I_LIMITS["i6"]["throttle_s"]))
    return out


def _i7(laps: list) -> dict:
    """I7 plausibility, per test lap: ideal brake above the map's cap; ideal
    throttle outside 0..100; the ideal brakes >= 4 m (the §4 resolution) before
    you in a corner where its entry is faster: a higher minimum speed than
    yours while it arrives no faster at its own brake point (braking earlier
    from no more speed to carry more speed through is not plausible). Report only."""
    from app.ideal_inputs import TH
    cap_n = thr_n = bp_n = earlier_n = missing_n = 0
    where = []
    for lp in laps:
        b = lp["inputs"] or {}
        tr = b.get("trace") or {}
        cap = ((b.get("maps") or {}).get("brake") or {}).get("cap")
        if tr.get("brk_ideal") is not None and cap is not None:
            cap_n += int((np.asarray(tr["brk_ideal"], float) > cap + 1e-6).sum())
        if tr.get("thr_ideal") is not None:
            t = np.asarray(tr["thr_ideal"], float)
            thr_n += int(((t < -1e-9) | (t > 100 + 1e-9)).sum())
        vmin = {c["n"]: c for c in lp["corners"] if c.get("kind") == "corner"}
        for c in (b.get("corners") or []):
            bp = c.get("brake_point_m") or {}
            if bp.get("delta") is None or bp["delta"] > -TH["brake_point_m"]:
                continue
            earlier_n += 1
            row = vmin.get(c["n"]) or {}
            # PREVIOUSLY a missing minimum speed read as 0 (review minor 3): a None on
            # either side made "faster" true or false by accident. Fix: skip and count it.
            if row.get("vmin_ideal_kmh") is None or row.get("vmin_ref_kmh") is None:
                missing_n += 1
                continue
            faster_min = row["vmin_ideal_kmh"] > row["vmin_ref_kmh"]
            x = bp["ideal"]
            no_faster_in = _speed_at(lp["trace"], x, lp["L"], "v_kmh") <= _speed_at(lp["trace"], x, lp["L"], "v_ref_kmh")
            if faster_min and no_faster_in:
                bp_n += 1
                where.append({"n": c["n"], "delta_m": bp["delta"]})
    out = {"threshold": I_LIMITS["i7"], "report_only": True, "brake_over_cap": cap_n, "throttle_out_of_range": thr_n,
           "brake_point_before_yours": bp_n, "where": where, "ideal_brakes_earlier_any": earlier_n,
           "skipped_no_min_speed": missing_n}
    out["violations"] = cap_n + thr_n + bp_n
    out["pass"] = out["violations"] == 0
    return out


def _i8(laps: list, fit_s: float) -> dict:
    """I8: time /ideal-lap adds: the map fit (once per file, then cached) plus
    the inputs block per lap; the first request pays both. Report only."""
    added = [lp["added_s"] for lp in laps]
    worst = fit_s + (max(added) if added else 0.0)
    return {"threshold": I_LIMITS["i8"], "report_only": True, "fit_s": fit_s, "block_s": added,
            "first_request_s": worst, "pass": bool(worst <= I_LIMITS["i8"]["s"])}


def inputs_rows(car, car_class: str, maps_fit, maps_app, test_states: list, laps: list, fit_s: float,
                steer_gated: bool = True, laps_heldout: list | None = None,
                n_fit_laps: int | None = None) -> dict:
    """The I1-I8 rows of one file (design 2026-11-24 §7). maps_fit: fitted on
    the even laps (held out: I5); maps_app: fitted on all laps (the app's: I1-I3
    read its held-out scores). laps: lap_inputs(...) of each test lap analysed
    with maps_app, as the app does it (I4 is §3.1's per-request check; I6-I8);
    laps_heldout: the same with maps_fit, I4 reported as `i4_heldout` (not gated).
    Every row has its threshold and a pass bool; `gate` = I1-I5.
    Steering rows apply when the laps carry steering, yaw and slips; they are
    gated only with steer_gated (§7: old-recorder files are gated on brake and
    throttle only, even where they recorded yaw and slips).
    n_fit_laps: the laps the held-out maps were fitted on (--holdout odd: the even
    qualifying laps); fewer than MIN_FIT_LAPS -> gate status `excluded` (E1)."""
    has_steer = _has_steering(test_states)
    out = _map_rows(maps_app, has_steer)
    out["i4"] = _i4(laps, car_class, has_steer)
    if laps_heldout:
        out["i4_heldout"] = _i4(laps_heldout, car_class, has_steer)
        out["i4_heldout"]["report_only"] = True
    out["i5"] = another_lap(car, maps_fit, test_states, car_class, has_steer, served_refused=maps_app.refused)
    out["i6"], out["i7"], out["i8"] = _i6(laps), _i7(laps), _i8(laps, fit_s)
    gate_steer = has_steer and steer_gated
    if not gate_steer:                    # the gate's view: brake and throttle only
        for k in ("i4", "i5"):
            _row_status(out[k], ("brake", "throttle"))
    out["gate"] = _gate(out, gate_steer, has_steer, n_fit_laps=n_fit_laps)
    return out


def _gate(out: dict, gate_steer: bool, has_steer: bool, n_fit_laps: int | None = None) -> dict:
    """The file's inputs gate over I1-I5 (D3): status pass | data_limited | fail.
    data_limited = every failing row fails only by data limits (listed per row); the
    UI gate counts only `fail`. `failed` = the rows with status fail (PREVIOUSLY every
    row that did not pass); `data_limited` = [{row, reasons}].
    E1 (user 12/4/2026): fewer than MIN_FIT_LAPS fit laps -> status `excluded` with
    `excluded_reason` "N fit laps (< 3)", the ideal-lap gate's rule. The rows are still
    evaluated and listed (report only); the file counts as neither pass, data_limited
    nor fail. n_fit_laps None (unknown) = as before."""
    skip = set() if gate_steer else {"i3"}
    if out["i5"].get("excluded"):
        skip.add("i5")
    rows = [k for k in I_GATED if k not in skip]
    failed = [k for k in rows if out[k]["status"] == "fail"]
    limited = [{"row": k, "reasons": out[k]["data_limits"]} for k in rows if out[k]["status"] == "data_limited"]
    # Important 1: the code exceptions behind failing rows, printed with the gate line
    errors = [{"row": k, "reasons": out[k].get("errors") or [out[k]["error"]]} for k in failed
              if out[k].get("errors") or out[k].get("error")]
    status = "fail" if failed else ("data_limited" if limited else "pass")
    few = n_fit_laps is not None and n_fit_laps < MIN_FIT_LAPS
    if few:
        status = "excluded"
    return {"gated": list(I_GATED), "has_steering": has_steer, "steer_gated": gate_steer,
            "not_gated": sorted(skip), "status": status, "pass": status == "pass",
            "counts_against_ui": status == "fail", "failed": failed, "data_limited": limited,
            "errors": errors, "n_fit_laps": n_fit_laps,
            "excluded_reason": f"{n_fit_laps} fit laps (< {MIN_FIT_LAPS})" if few else None}


# E2 (user 12/4/2026): files whose inputs-gate failure is explained and accepted by the
# user. File-name substring -> {"rows": {row: [inputs covered]}, "reason"}. Keys MUST include
# the recording timestamp, so one entry names one recording. A listed file keeps its real
# status and rows; the run summary counts its fail as known_exception only when EVERY failing
# row/input is in "rows" (second final review, Important 2: PREVIOUSLY a listed file was excused
# whatever failed); otherwise it is fail and the summary names the uncovered failure. The
# UI-gate verdict is "no fail outside this list". A listed file that passes is reported: the
# entry is no longer needed.
KNOWN_EXCEPTIONS = {
    "_15_LM-2026-10-29T03_48_22Z": {
        "rows": {"i4": ["steer"], "i5": ["steer"]},
        "reason": (
            "steering: both test laps contain a slide with countersteer (rear slip 16.5 deg, steering 182 % of "
            "lock); driving limit, kept as an honest fail (user 12/3/2026); the app hides the steering reference "
            "per lap when reproduce fails")},
}
_ROW_INPUT = {"i1": "brake", "i2": "throttle", "i3": "steer"}


def _known_entry(name: str | None) -> dict | None:
    return next((e for key, e in KNOWN_EXCEPTIONS.items() if name and key in name), None)


def known_exception(name: str | None) -> str | None:
    """The KNOWN_EXCEPTIONS reason of a file name, else None."""
    e = _known_entry(name)
    return e["reason"] if e else None


def gate_failures(inp: dict) -> list:
    """The failing (row, input) pairs of an --inputs block: I1-I3 their own input, I4/I5 each
    gated input with status fail ("?" where the JSON has no per-input detail)."""
    g = inp.get("gate") or {}
    if not g.get("failed"):
        return [("?", "?")]                   # no row detail: nothing proves coverage
    out = []
    for row in g["failed"]:
        if row in _ROW_INPUT:
            out.append((row, _ROW_INPUT[row]))
            continue
        keys = ("brake", "throttle", "steer") if g.get("steer_gated", True) else ("brake", "throttle")
        fl = [k for k in keys if ((inp.get(row) or {}).get(k) or {}).get("status") == "fail"]
        out += [(row, k) for k in fl] or [(row, "?")]
    return out


def _pair_error(inp: dict, row: str, k: str) -> str | None:
    """The code exception behind a failing (row, input), else None: I1-I3 the row's `error`,
    I4 the input's `errors`, I5 the input's `error`."""
    r = inp.get(row) or {}
    if row in _ROW_INPUT:
        return r.get("error")
    sub = r.get(k) or {}
    return (sub.get("errors") or [None])[0] or sub.get("error")


def uncovered_failures(name: str | None, inp: dict) -> list:
    """The failures of a listed file that its KNOWN_EXCEPTIONS entry does not cover, as "i1 brake".
    Ruling R37: an ERRORED (row, input) (a code exception) is never covered, whatever the entry
    lists: the entry accepts a measured driving limit, not a crash. PREVIOUSLY a crash in Daytona's
    i4/i5 steer counted as its known exception and the UI gate passed."""
    rows = (_known_entry(name) or {}).get("rows") or {}
    out = []
    for r, k in gate_failures(inp):
        err = _pair_error(inp, r, k)
        if err:
            out.append(f"{r} {k} (error: {err})")
        elif k not in rows.get(r, []):
            out.append(f"{r} {k}")
    return out


def known_exception_note(name: str | None, inp: dict) -> str | None:
    """The per-file line of a listed file: its reason when its failures are covered, the
    uncovered failures when not, a note when it passes."""
    why = known_exception(name)
    if why is None:
        return None
    status = (inp.get("gate") or {}).get("status")
    if status == "fail":
        un = uncovered_failures(name, inp)
        if un:
            return f"KNOWN EXCEPTION NOT COVERING: {', '.join(un)} (fail); entry: {why}"
        return f"KNOWN EXCEPTION: {why}"
    if status == "pass":
        return f"KNOWN EXCEPTION no longer needed (the file passes): {why}"
    return f"KNOWN EXCEPTION (status {status}): {why}"


def summarize_inputs(results: list) -> dict:
    """D3 run summary over the --json outputs of an --inputs run (None = no output):
    counts pass / data_limited / fail / excluded_laps (< 3 qualifying laps, not run) /
    excluded_fit_laps (E1) / known_exception (/ no_result); e1_would_fail = the E1-excluded
    files whose rows fail; UI-gate verdict = no fail outside KNOWN_EXCEPTIONS (E2)."""
    # Second final review, Important 3: PREVIOUSLY one "excluded" count mixed files not run with
    # E1-excluded ones, and a measured failure of an E1 file showed only in its own line.
    counts = {"pass": 0, "data_limited": 0, "fail": 0, "excluded_laps": 0, "excluded_fit_laps": 0,
              "known_exception": 0, "no_result": 0}
    known, not_needed, e1_fail, uncovered = [], [], [], []
    for r in results:
        inp = (r or {}).get("inputs")
        name = ((r or {}).get("pair") or {}).get("sim")
        if not inp:
            counts["no_result"] += 1
        elif inp.get("excluded") or "gate" not in inp:
            counts["excluded_laps"] += 1
        else:                                 # a JSON from before D3 has no status: its pass bool
            g = inp["gate"]
            st = g.get("status") or ("pass" if g.get("pass") else "fail")
            fit = (inp.get("n_laps") or {}).get("fit")
            # a JSON from before E1 has no `excluded` status: its fit-lap count decides
            if st == "excluded" or (fit is not None and fit < MIN_FIT_LAPS):
                counts["excluded_fit_laps"] += 1
                if g.get("failed"):
                    e1_fail.append({"file": name, "rows": list(g["failed"])})
                continue
            why = known_exception(name)
            if st == "fail" and why is not None:
                un = uncovered_failures(name, inp)
                if not un:
                    counts["known_exception"] += 1
                    known.append({"file": name, "reason": why})
                    continue
                uncovered.append({"file": name, "failures": un})
            counts[st] += 1
            if st == "pass" and why is not None:
                not_needed.append(name)
    # Fix round 2: a file without a result (a crash) leaves the verdict open, not PASS:
    # ui_gate_pass is None then (False whenever a file fails).
    nr = counts["no_result"]
    verdict = False if counts["fail"] else (None if nr else True)
    return {"counts": counts, "ui_gate_pass": verdict, "known_exceptions": known,
            "exceptions_not_covering": uncovered, "e1_would_fail": e1_fail,
            "exceptions_not_needed": not_needed,
            "provisional": f"PROVISIONAL: {nr} file(s) without a result" if nr else None}


def summary_line(s: dict) -> str:
    """The printed run summary of summarize_inputs."""
    c = s["counts"]
    known = s.get("known_exceptions") or []
    v = {True: "UI gate PASS (no fail" + (" outside the known exceptions)" if known else ")"),
         False: "UI gate FAIL", None: "UI gate open"}[s["ui_gate_pass"]]
    e1 = s.get("e1_would_fail") or []
    return (f"INPUTS SUMMARY pass {c['pass']} | data_limited {c['data_limited']} | fail {c['fail']} | "
            f"excluded_laps {c['excluded_laps']} (< 3 qualifying laps, not run) | "
            f"excluded_fit_laps {c['excluded_fit_laps']} (E1, < {MIN_FIT_LAPS} fit laps) | "
            f"known_exception {c.get('known_exception', 0)} | no result {c['no_result']} | {v}"
            + (" | known exceptions: " + ", ".join(k["file"] for k in known) if known else "")
            + "".join(f" | known exception not covered: {u['file']} fails {', '.join(u['failures'])}"
                      for u in s.get("exceptions_not_covering") or [])
            + (" | E1-excluded files that would fail: "
               + ", ".join(f"{e['file']} ({','.join(e['rows'])})" for e in e1) if e1 else "")
            + ("".join(f" | exception no longer needed: {n} passes" for n in s.get("exceptions_not_needed") or []))
            + (f" | {s['provisional']}" if s["provisional"] else ""))


def probe_block(maps_fit, even_states: list, odd_states: list, car) -> dict:
    """Step 3 of the plan: the even-lap maps against the probes (spec §1.1-§1.3),
    like with like: brake a, e1, e0 and its even -> odd R2; the throttle table;
    the MEASURED-slip steering a, b (the probes' form; the app serves the
    understeer-map form) at the lag that fits the even laps best (the gate lag),
    and the served form at ITS best lag (`steer_served`). The brake rows use the
    module's mask, so the ABS margin applies here too."""
    from app import ideal_inputs as II
    out = {}
    b = maps_fit.brake
    if b is not None:
        r2, rms = II.score_brake(b, odd_states, car, min_n=II.BRAKE_MIN_N // 2)
        out["brake"] = {"a": b.a, "e1": b.e1, "e0": b.e0, "r2_heldout": r2, "rms_pct": rms}
    t = maps_fit.throttle
    if t is not None:
        r2, rms = II.score_throttle(t, odd_states, car, min_n=II.THROTTLE_MIN_N // 2)
        out["throttle"] = {"table": t.table, "lag_s": t.lag_s, "r2_heldout": r2, "rms_part": rms}
    if _has_steering(even_states):
        # Two lags (task 9): `steer` = the measured-slip form at the GATE lag (the
        # probes' form, I3); `steer_served` = the US-map form at the SERVED lag
        # (the app's a, b, c0, us). PREVIOUSLY only the gate lag was reported.
        best, _ = II.steer_lag_search(even_states, "measured")
        if best is not None:
            co = best[2][0]
            out["steer"] = {"a": float(co[0]), "b": float(co[1]), "c0": float(co[2]),
                            "lag_s": best[1] / GRID_HZ, "r2_fit": best[0]}
        served, _ = II.steer_lag_search(even_states, "us")
        if served is not None:
            uco, cob = served[2][1], served[2][2]
            out["steer_served"] = {"a": float(cob[0]), "b": float(cob[1]), "c0": float(cob[2]),
                                   "us": [float(x) for x in uco], "lag_s": served[1] / GRID_HZ,
                                   "r2_fit": served[0]}
        # C5 (user D1): the even-lap map's per-Lap-Dist residual, summarised
        if maps_fit.steer is not None:
            out["steer_residual"] = maps_fit.steer.residual_summary()
        # inp_p2 itself fitted at a FIXED 0.10 s (5 samples): the like-with-like numbers,
        # with its held-out R2 (fit even, score odd) at that lag
        d = II._steer_arrays(even_states, 5)
        core = II._fit_steer_core(d, II.STEER_MIN_N // 2)
        if not isinstance(core, str):
            do = II._steer_arrays(odd_states, 5)
            out["steer_lag010"] = {"a": float(core[0][0]), "b": float(core[0][1]),
                                   "r2_heldout": II._heldout_r2(do["s"][do["m"]], (II._X_meas(do) @ core[0])[do["m"]], 1)}
    return out


def _fmt(x, f="%.2f"):
    return "-" if x is None else f % x


def print_inputs(out: dict) -> None:
    ok = lambda r: "pass" if r["pass"] else "FAIL"                     # noqa: E731
    i1, i2, i3, i4, i5, i6, i7, i8 = (out[f"i{k}"] for k in range(1, 9))
    print(f"  I1 brake RMS {_fmt(i1['rms'])} {ok(i1)} (R2 {_fmt(i1['r2'], '%.3f')}"
          f" {'>=' if i1.get('r2_would_pass') else '<'} 0.93, reported, not gated)"
          + (f" ({i1['reason']})" if i1["reason"] else "")
          + f" | I2 throttle R2 {_fmt(i2['r2'], '%.3f')} RMS part {_fmt(i2['rms_part'], '%.1f')} {ok(i2)}"
          + (f" ({i2['reason']})" if i2["reason"] else "")
          + f" | I3 steer R2 {_fmt(i3['r2_measured'], '%.3f')} "
          + (ok(i3) if i3["applies"] else "n/a") + (f" ({i3['reason']})" if i3["reason"] else "")
          + (f" lag gate {_fmt(i3.get('gate_lag_s'))} / served {_fmt(i3.get('lag_s'))} s"
             if i3.get("lag_s") is not None else ""))
    for k in ("brake", "throttle", "steer"):
        r = i4[k]
        print(f"  I4 {k:<8} " + ("n/a" if not r["applies"] else
                                 " ".join(_fmt(p["rms"], "%.1f") for p in r["laps"]) + f" (<= {i4['threshold'][k]}) {ok(r)}")
              + ("" if k != "throttle" else " excluded " + " ".join(_fmt(x, "%.2f") for x in r["excluded_share"]))
              + "".join(f" [{p['reason']}]" for p in r["laps"] if p["reason"] and r["applies"]))
    if "i4_heldout" in out:
        h = out["i4_heldout"]
        print("  I4 held-out maps (even laps; report only) " + " | ".join(
            f"{k} " + " ".join(_fmt(p["rms"], "%.1f") for p in h[k]["laps"]) for k in ("brake", "throttle", "steer")))
    if i5["excluded"]:
        print(f"  I5 another lap: excluded ({i5['excluded']}), not gated")
    else:
        print(f"  I5 another lap ({i5['pairs']} pairs) " + " | ".join(
            f"{k} {_fmt(i5[k]['rms_differ'], '%.1f')} (lap {_fmt(i5[k]['rms_lap'], '%.1f')}, same {_fmt(i5[k]['same_differ'], '%.1f')})"
            f" {ok(i5[k]) if i5[k]['applies'] else 'n/a'}" for k in ("brake", "throttle", "steer"))
              + f" | brake <= {i5['threshold']['brake']}, one-sided at ABS "
              + f"{_fmt(i5['brake'].get('one_sided_share_differ'), '%.2f')} of the differ points")
    print(f"  I6 median spread brake {_fmt(i6['median_brake_m'], '%.1f')} m throttle {_fmt(i6['median_throttle_s'])} s"
          f" {ok(i6)} | I7 violations {i7['violations']} (cap {i7['brake_over_cap']}, thr {i7['throttle_out_of_range']},"
          f" brake point {i7['brake_point_before_yours']} of {i7['ideal_brakes_earlier_any']} earlier) {ok(i7)}"
          f" | I8 fit {i8['fit_s']:.2f} s + block {_fmt(max(i8['block_s']) if i8['block_s'] else None)} s {ok(i8)}"
          " (I6-I8 report only)")
    g = out["gate"]
    word = {"pass": "PASS", "data_limited": "DATA_LIMITED", "fail": "FAIL " + ",".join(g["failed"]),
            "excluded": f"excluded: {g.get('excluded_reason')} (rows report only"
                        + (", would fail " + ",".join(g["failed"]) if g["failed"] else "") + ")"}[g["status"]]
    print(f"  INPUTS GATE {word}"
          f" (steering {'gated' if g['steer_gated'] else 'reported only' if g['has_steering'] else 'none'})"
          + "".join(f" [{d['row']}: {'; '.join(d['reasons'])}]" for d in g["data_limited"])
          + "".join(f" [{d['row']} ERROR: {'; '.join(d['reasons'])}]" for d in g.get("errors") or []))
    if out.get("known_exception"):
        print(f"  {out['known_exception']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions-dir", type=Path, default=REPO / "data" / "sessions")
    ap.add_argument("--fit", help="comma-separated files (name, glob or unique substring)")
    ap.add_argument("--sim", help="the test file")
    ap.add_argument("--summary", nargs="+", type=Path, metavar="JSON",
                    help="only print the --inputs run summary (D3) over these --json outputs (a missing file = no result)")
    ap.add_argument("--holdout", choices=("odd", "file"))
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--levels", action="store_true", help="print gain_min / gain / gain_max (default: gain only)")
    ap.add_argument("--no-v7", action="store_true", help="skip the second fit of V7")
    ap.add_argument("--no-v8", action="store_true", help="skip the drag sensitivity of V8")
    ap.add_argument("--cache", type=Path, default=Path(os.environ.get("TEMP", tempfile.gettempdir())) / "ideal_lap_cache")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--inputs", action="store_true",
                    help="ideal inputs rows I1-I8 (design 2026-11-24 §7); needs --holdout odd")
    a = ap.parse_args()
    if a.summary:
        res = [json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None for p in a.summary]
        s = summarize_inputs(res)
        print(summary_line(s))
        if a.json:                               # the JSON summary (counts, e1_would_fail, ...)
            a.json.write_text(json.dumps(s, indent=1), encoding="utf-8")
        return 0
    if not a.fit or not a.sim:
        ap.error("--fit and --sim are required (or --summary)")
    if not os.environ.get("TRACK_REFERENCE_DIR") and (REPO / "data" / "track_reference").exists():
        os.environ["TRACK_REFERENCE_DIR"] = str(REPO / "data" / "track_reference")

    sim = resolve(a.sessions_dir, a.sim)
    fits = [resolve(a.sessions_dir, s.strip()) for s in a.fit.split(",") if s.strip()]
    holdout = a.holdout or ("odd" if sim in fits else "file")
    t0 = time.time()
    reds = {p.name: load_reduction(p, a.cache) for p in set(fits) | {sim}}
    sim_red = reds[sim.name]
    q = sorted(sim_red.laps, key=lambda s: s.lap_number)
    if holdout == "odd":
        fit_reds = [subset(sim_red, q[0::2])] + [reds[p.name] for p in fits if p != sim]
        test_states = q[1::2]
    else:
        fit_reds = [reds[p.name] for p in fits if p != sim]
        test_states = q
    if a.inputs and len(q) < 3:                  # §7: reported as excluded, not run
        print(f"PAIR {sim.name[-40:-7]} | {sim_red.car_model} | INPUTS excluded: {len(q)} qualifying laps (< 3)")
        if a.json:
            a.json.write_text(json.dumps({"pair": {"sim": sim.name}, "inputs": {"excluded": f"{len(q)} qualifying laps (< 3)"}}))
        return 0
    if not fit_reds or not test_states:
        print("nothing to fit or nothing to test")
        return 1
    try:
        g = C.fit_group(fit_reds, sim_red.car_class)
    except C.InsufficientData as e:
        print(f"PAIR insufficient_data: {e}")
        return 0
    n_fit = sum(len(r.laps) for r in fit_reds)
    lm = g.load_models.get(sim.name) if holdout == "odd" else C.fit_load_model(q, sim_red.load_source)
    car = car_with(g, lm)
    sc = ST.selfcheck(fit_reds, sim_red.car_class)
    info = fit_info(g, n_fit, sc=sc)
    legacy = any(legacy_recorder(r.meta) for r in [*fit_reds, sim_red])
    gate = gate_row(sim_red.car_class, n_fit, info["confidence"], legacy=legacy)
    axles = [g.axle(0), g.axle(1)]
    cross_track = any(r.track != sim_red.track for r in fit_reds)
    print(f"PAIR {holdout}{' cross-track' if cross_track else ''} | fit {[r.file[-31:-7] for r in fit_reds]} "
          f"({n_fit} laps) | test {sim.name[-31:-7]} | {sim_red.car_model} ({sim_red.car_class}) | "
          f"beta {info['beta']:.2f} conf {info['confidence']} | load {time.time() - t0:.0f} s")
    print(f"  GATE {gate['row']}" + (f" ({gate['reason']})" if gate["reason"] else "")
          + " | selfcheck " + ("n/a" if sc is None else f"q75 {sc['shift']:+.3f} median {sc['median']:+.3f} "
                                                        f"sd {sc['sd']:.3f} (n {sc['n']})")
          + (f" | notes {info['notes']}" if info["notes"] else ""))
    v6b_out = None

    lv2 = level_stats(car, axles, test_states)                      # V2 / V3
    v1 = {"r2": [round(x, 3) for x in lm.r2], "bias": lam_bias(lm, test_states)}
    v14 = None
    if holdout == "file" and len(q) >= 2:
        trimmed, trims = C.axle_trim(car, axles, subset(sim_red, q[0::2]))
        fps = [setup_fingerprint(None, None, g.load_models.get(r.file), measured=r.setup or {}) for r in fit_reds]
        fp = setup_fingerprint(None, None, lm, measured=sim_red.setup or {})
        v14 = {"without": level_stats(car, axles, q[1::2]), "with": level_stats(trimmed, axles, q[1::2]),
               "trims": trims, "setup_differs": ST.setup_differs(fp, ST.group_median(fps))}
    g2 = None
    if holdout == "file" and not a.no_v7:
        g2 = C.fit_group(fit_reds + [sim_red], sim_red.car_class)

    # the test laps' raw arrays (the line needs them)
    _ensure_wheel_channels()
    from app.telemetry import load_telemetry_file
    from app import track_topography as tt
    from app.session_index import file_entry
    with contextlib.redirect_stdout(io.StringIO()):
        laps = load_telemetry_file(sim, grid_hz=GRID_HZ)
    keep = {s.lap_number for s in test_states}
    test_laps = sorted((l for l in qualifying_laps(laps) if l.lap_number in keep), key=lambda l: l.lap_time_s)[: a.laps]
    best = min(l.lap_time_s for l in qualifying_laps(laps))
    entry = file_entry(sim, "sessions")
    rows = []
    # --inputs: maps per FILE (even laps held out, all laps as the app); a file
    # with < 3 qualifying laps is reported as excluded, not run (§7)
    inputs_out = probe = None
    maps_fit = maps_app = None
    inputs_laps, inputs_heldout, fit_s = [], [], 0.0
    if a.inputs:
        if holdout != "odd":
            inputs_out = {"excluded": "--inputs needs --holdout odd (the maps are per file)"}
        elif len(q) < 3:
            inputs_out = {"excluded": f"{len(q)} qualifying laps (< 3)"}
        else:
            maps_fit, _ = fit_maps(q[0::2], car)
            maps_app, fit_s = fit_maps(q, car)
            probe = probe_block(maps_fit, q[0::2], q[1::2], car)
    for lap in test_laps:
        lap_len = tt._lap_length_m(lap)
        layout = None
        if "Pos Y" not in lap.channels:
            hit = tt.load_topography(lap.track_name, lap_len)
            layout = hit[1] if hit else None
        raw = lap_raw(lap, layout)
        t1 = time.time()
        res = analyse_lap(car, info, raw, lap.lap_time_s, track_name=lap.track_name, lap_len=lap_len)
        v12 = time.time() - t1
        ln, lv = res["_line"], res["_levels"]
        T = lap.lap_time_s
        if v6b_out is None:                                              # V6b: first test lap's line
            v6b_out = v6b(fit_reds, sim_red.car_class, lm, SV.line_of(raw))
        p110 = SV.solve(car.scaled(1.10), ln, clamp=False)                # V5
        under = ln["v"] - p110["v"]
        r = {"lap": int(lap.lap_number), "lap_time": T, "ideal": res["ideal"], "model_only": res["model_only"],
             "ceiling": res["ceiling"], "v1": v1, "v2": lv2, "v4_in_beta": (lv2["all"]["shift"] is not None
                                                                           and abs(lv2["all"]["shift"]) <= info["beta"]),
             "v5": {"share": float((under > 2 / 3.6).mean()), "worst_kmh": float(under.max() * 3.6)},
             "v6_unclamped": T - lv["gain_unclamped"], "v6_clamped": res["ideal"]["time_s"], "v12": v12,
             "v13": {"clamped_share": lv["clamped_share"], "gain": lv["gain"], "gain_unclamped": lv["gain_unclamped"],
                     "extrapolated_gain_s": res["diagnostics"]["extrapolated_gain_s"],
                     "terms": [x.terms for x in axles], "knee": [x.knee_deg for x in axles]},
             "v10": {"status": [x.status for x in axles], "knee_vs_v3": [x.knee_vs_v3 for x in axles],
                     "binding": res["diagnostics"]["binding_share"]},
             "within_1pct": T <= best * 1.01}
        r["v9_ok"] = (not r["within_1pct"]) or (0 <= lv["gain"] / T <= 0.03 and lv["gain_min"] > 0)
        if g2 is not None:                                               # V7
            car2 = car_with(g2, lm)
            r2 = analyse_lap(car2, fit_info(g2, n_fit + len(q)), raw, T, track_name=lap.track_name, lap_len=lap_len)
            r["v7_pct"] = 100 * (r2["ideal"]["time_s"] - res["ideal"]["time_s"]) / T
        if not sim_red.has_forces and not a.no_v8:                       # V8
            out = []
            for f in (0.7, 1.3):
                d = car.to_dict()
                d["d2"] = d["d2"] * f
                out.append(analyse_lap(C.CarModel.from_dict(d), info, raw, T, track_name=lap.track_name,
                                       lap_len=lap_len)["ideal"]["time_s"] - res["ideal"]["time_s"])
            r["v8_s"] = out
        pub, chk = public_block(sim_red.car_model, sim_red.car_class, entry.get("track_slug"),
                                entry.get("layout_len_m"), sim_red.game_version, T, res["ideal"]["time_s"],
                                res["ceiling"]["time_s"])
        r["v15"] = {"public": pub, "public_check": chk}
        if maps_fit is not None:                                         # --inputs: the same lap with the maps
            t2 = time.time()
            res_i = analyse_lap(car, info, raw, T, track_name=lap.track_name, lap_len=lap_len,
                                input_maps=maps_app, input_others=q, car_class=sim_red.car_class)
            inputs_laps.append(lap_inputs(res_i, max(0.0, time.time() - t2 - v12), L=lap_len or None))
            res_h = analyse_lap(car, info, raw, T, track_name=lap.track_name, lap_len=lap_len,
                                input_maps=maps_fit, input_others=q, car_class=sim_red.car_class)
            inputs_heldout.append(lap_inputs(res_h, 0.0, L=lap_len or None))
        rows.append(r)
        i = res["ideal"]
        gains = (f"{i['gain_min_s']:+.2f}/{i['gain_s']:+.2f}/{i['gain_max_s']:+.2f}" if a.levels else f"{i['gain_s']:+.2f}")
        print(f"  L{r['lap']:<3d} {T:8.3f} ideal {i['time_s']:8.3f} gain {gains} s | model_only {res['model_only']['time_s']:.2f} "
              f"| V5 {100 * r['v5']['share']:.1f}% {r['v5']['worst_kmh']:.0f}km/h | V9 {'ok' if r['v9_ok'] else 'FAIL'} "
              f"| V13 clamp {100 * lv['clamped_share']:.0f}% unclamped {lv['gain_unclamped']:+.2f} s extrap "
              f"{r['v13']['extrapolated_gain_s']:+.2f} s ceiling {res['ceiling']['time_s']:.2f}"
              + (f" | V7 {r['v7_pct']:+.2f}%" if "v7_pct" in r else "")
              + (f" | V8 {r['v8_s'][0]:+.2f}/{r['v8_s'][1]:+.2f} s" if "v8_s" in r else "")
              + (f" | V15 {pub['driven_pct']:.1f}%/{pub['ideal_pct']:.1f}% {chk}" if pub else " | V15 -")
              + f" | V12 {v12:.1f} s")
    if rows:
        un = [r["v6_unclamped"] for r in rows]
        cl = [r["v6_clamped"] for r in rows]
        mean_t = float(np.mean([r["lap_time"] for r in rows]))
        v6 = {"unclamped_pct": 100 * (max(un) - min(un)) / mean_t, "clamped_pct": 100 * (max(cl) - min(cl)) / mean_t}
    else:
        v6 = None
    # V2 = the 0.75 quantile (the shape tally.py parses: "<q75> sd <sd> (n N)"), median after it
    fmt = lambda d: ("n/a" if d["shift"] is None else                                      # noqa: E731
                     f"{d['shift']:+.3f} sd {d['sd']:.3f} (n {d['n']}) med {d['median']:+.3f}")
    b = v6b_out or {}
    v6b_txt = ("n/a" if b.get("spread_pct") is None else
               f"{b['spread_pct']:.2f}% (even/odd/all " + "/".join("-" if b.get(k) is None else f"{b[k]:.2f}"
                                                               for k in ("even", "odd", "all")) + " s)")
    print(f"  V1 R2 {v1['r2']} lam bias F {100 * v1['bias']['front']:+.1f}% R {100 * v1['bias']['rear']:+.1f}%"
          f" | V2/V3 F {fmt(lv2['front'])} R {fmt(lv2['rear'])} all {fmt(lv2['all'])}"
          f" | V4 in beta {rows[0]['v4_in_beta'] if rows else None}"
          + (f" | V6 unclamped {v6['unclamped_pct']:.2f}% clamped {v6['clamped_pct']:.2f}% (report only)" if v6 else "")
          + f" | V6b {v6b_txt} (report only, no limit yet)")
    ktf = info["kappa_trac"]                                           # §15.z2 guard
    print(f"  V10 status {[x.status for x in axles]} terms {[x.terms for x in axles]} knee {[x.knee_deg for x in axles]} "
          f"knee_vs_v3 {[x.knee_vs_v3 for x in axles]} binding {rows[0]['v10']['binding'] if rows else None}"
          f" | kt {ktf['value']:.3f} {ktf['status']} envelope_ratio "
          + ("n/a" if ktf.get("envelope_ratio") is None else f"{ktf['envelope_ratio']:.3f}"))
    if v14:
        print(f"  V14 setup_differs {v14['setup_differs']} | trims {[(t['trim'], t['t'] and round(t['t'], 3)) for t in v14['trims']]}"
              f" | V2 F without {fmt(v14['without']['front'])} with {fmt(v14['with']['front'])}"
              f" | R without {fmt(v14['without']['rear'])} with {fmt(v14['with']['rear'])}")
    if maps_fit is not None:
        inputs_out = inputs_rows(car, sim_red.car_class, maps_fit, maps_app, test_states, inputs_laps, fit_s,
                                 steer_gated=not legacy_recorder(sim_red.meta), laps_heldout=inputs_heldout,
                                 n_fit_laps=len(q[0::2]))                    # E1: the even laps
        inputs_out["known_exception"] = known_exception_note(sim.name, inputs_out)  # E2, scoped
        inputs_out["maps_app"] = {k: (None if getattr(maps_app, k) is None else getattr(maps_app, k).to_dict())
                                  for k in ("brake", "throttle", "steer")}
        inputs_out["refused_app"] = maps_app.refused
        inputs_out["n_laps"] = {"all": len(q), "fit": len(q[0::2]), "test": len(test_states),
                                "analysed": len(inputs_laps)}
        inputs_out["probe"] = probe
        print(f"  INPUTS laps {inputs_out['n_laps']} | recorded_by {sim_red.meta.get('RecordedBy')}")
        print("  PROBE " + json.dumps(C._jsonable(probe)))
        print_inputs(inputs_out)
    elif inputs_out is not None:
        print(f"  INPUTS excluded: {inputs_out['excluded']}")
    if a.json:
        a.json.write_text(json.dumps(C._jsonable({"pair": {"holdout": holdout, "cross_track": cross_track,
                                                            "fit": [r.file for r in fit_reds], "sim": sim.name,
                                                            "car_model": sim_red.car_model, "car_class": sim_red.car_class,
                                                            "beta": info["beta"], "confidence": info["confidence"], "kappa_trac": info["kappa_trac"],
                                                            "n_fit_laps": n_fit, "selfcheck": sc, "gate": gate,
                                                            "notes": info["notes"]},
                                                   "laps": rows, "v6": v6, "v6b": v6b_out, "v14": v14,
                                                   "inputs": inputs_out}), indent=1))
        print(f"  JSON: {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
