"""Stage-2 checks on a recording (spec 2026-12-11 §5 V-D1, §10 U1): the
identification, the envelopes, then per qualifying lap the tracking solve
(n fixed to the lap's projected line, minimise (v - v_rec)^2) and the
free-speed solve on that line. Host tool only (casadi); the backend never
imports this module.

V-D1 per lap (gate; never loosened):
- tracking feasible: every window's CasADi success flag, which is True for
  IPOPT's Solve_Succeeded AND for Solved_To_Acceptable_Level (tol 1e-4 instead
  of 1e-6); acceptable-level windows are counted and named separately;
- RMS yaw rate vs `Yaw Rate` <= 0.03 rad/s, RMS lateral g vs `G Force Lat`
  <= 0.10 g (V-G's limit); steering vs `Steering Pos` x steer gain reported (U5);
- each §3.4 limit binds on <= 2 % of the scored rows;
- free_on_line on the same line: model lap time <= the recorded lap. The lap
  time is STITCHED: each window enters at the recorded speed and only its
  central part is kept, so it is a sum of window times, not one solve.
Scored rows = V-G's: v > 20 m/s, not within the start/finish exclusion (the
larger of line_validate.WRAP_EXCLUDE_M and the closing blend), no slide
(rear slip > 10 deg, +-0.5 s). Recorded channels smoothed as V-G / the
reduction: G Force Lat 0.3 s, Yaw Rate 0.2 s, Steering Pos 0.2 s.
The line: the lap's 100 Hz positions projected on the corridor
(optimal_line_file.lap_lines), closed across the start/finish
(close_line; not pushed inside the bounds: tracking needs no bounds).
"""
from __future__ import annotations

import json
import time as _time
from pathlib import Path

import numpy as np

from . import car_identify as CI
from . import line_validate as lv
from . import optimal_line_file as OF
from . import optimal_line_ocp as OC
from . import slip_envelope as SE
from . import track_corridor as tcor

YAW_RMS_MAX = 0.03           # rad/s
LAT_RMS_MAX = 0.10           # g
BIND_MAX = 0.02              # share of scored rows
YAW_SMOOTH_S = 0.2
STEER_SMOOTH_S = 0.2


def tyre_peaks(car_model: str, profiles_dir) -> tuple[dict | None, dict | None]:
    """({front, rear} peak slip deg, {front, rear} 'observed' | 'rising_at_edge')
    from the car's grip profile (tyre model v3's tire_fit_cache). WHY read the
    JSON here: grip_profile.PROFILES_DIR is the container's /data path."""
    try:
        d = json.loads((Path(profiles_dir) / f"{car_model}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    c = d.get("tire_fit_cache") or {}
    pk, stt = {}, {}
    for ax in ("front", "rear"):
        fit = (c.get(ax) or {}).get("fit") or {}
        if fit.get("peak_slip_deg"):
            pk[ax] = float(fit["peak_slip_deg"])
            stt[ax] = "observed" if fit.get("peak_observed") else "rising_at_edge"
    return (pk or None), (stt or None)


def setup(path, store, profiles_dir, log=print) -> dict:
    """Everything the checks need for one recording."""
    t0 = _time.time()
    path = Path(path)
    CI.ensure_channels()
    car, info, why = OF._car(store, path)
    if car is None:
        raise OF.FileRefused(f"no car fit: {why}")
    laps, qual = OF.file_laps(path)
    if not qual:
        raise OF.FileRefused("no qualifying lap")
    params = CI.car_params(path, store, laps=qual)
    lat_env, ya_env = OF.file_envelopes(store, path)
    slip_env = SE.slip_envelopes(SE.group_samples(store, path, log=log))
    peaks, pstat = tyre_peaks(params["car_model"], profiles_dir)
    s2 = OC.stage2_car(car, params, lat_env=lat_env, ya_env=ya_env, slip_env=slip_env, peaks_deg=peaks,
                       peak_status=pstat)
    track = qual[0].track_name
    lap_len = OF._lap_len(qual)
    cor, cor_id, topo, topo_id = OF.default_layouts(track, lap_len)
    if cor is None:
        raise OF.FileRefused(f"no corridor for {track}")
    geo = OC.geometry(cor, topo)
    lines = OF.lap_lines(path, qual, cor)
    log(f"[stage2] {path.name}: setup {time_s(t0)}, {len(qual)} qualifying laps, {geo['M']} nodes")
    return {"path": path, "car": car, "info": info, "laps": laps, "qual": qual, "params": params,
            "lat_env": lat_env, "ya_env": ya_env, "slip_env": slip_env, "peaks": peaks, "peak_status": pstat,
            "s2": s2, "cor": cor, "topo": topo, "geo": geo, "lines": lines, "track": track, "lap_len": lap_len}


def time_s(t0) -> str:
    return f"{_time.time() - t0:.0f} s"


def _smooth_t(x, hz, sec):
    return lv.smooth(np.nan_to_num(np.asarray(x, float)), max(1, int(round(sec * hz))))


def recorded_on_nodes(lap, cor: dict, geo: dict, params: dict) -> dict:
    """The lap's recorded v, yaw rate (+ left), G Force Lat, road-wheel steer
    (Steering Pos x gain x sign) and slide flag on the nodes (by the
    positions' corridor s; the lap must already be retimed: lap_lines)."""
    from .ideal_solver import unwrap_lap_dist
    ch = lap.channels
    L = float(cor["length_m"])
    t = np.asarray(lap.time_s, float)
    hz = 1.0 / float(np.median(np.diff(t)))
    s, _ = tcor.project_on_corridor(cor, lap.lap_dist_raw, ch["Pos X"], ch["Pos Z"])
    ok = np.isfinite(s)
    su = unwrap_lap_dist(np.asarray(s, float)[ok], L)
    adv = np.concatenate([[True], np.diff(su) > 0])
    keep = adv & (su >= 0) & (su < L)
    sk = su[keep]

    def at(x):
        return np.interp(geo["lap_dist"], sk, np.asarray(x, float)[ok][keep], period=L)

    out = {"v": at(np.asarray(ch["Ground Speed"], float) / 3.6),
           "yaw": at(params["yaw_sign"] * _smooth_t(ch["Yaw Rate"], hz, YAW_SMOOTH_S)),
           "gy": at(_smooth_t(ch["G Force Lat"], hz, lv.GY_SMOOTH_S))}
    st = ch.get("Steering Pos")
    gain = params.get("steer_gain")
    out["steer"] = None if st is None or not gain else at(params["steer_sign"] * gain * _smooth_t(st, hz, STEER_SMOOTH_S))
    if "Local Vel X" in ch and "Local Vel Z" in ch:
        b = np.arctan2(np.asarray(ch["Local Vel X"], float), np.maximum(-np.asarray(ch["Local Vel Z"], float), 1e-3))
        out["beta"] = at(_smooth_t(b, hz, YAW_SMOOTH_S))
    rear = [ch[k] for k in ("Slip Angle RL", "Slip Angle RR") if k in ch]
    sl = lv.slide_mask(t, rear)
    out["slide"] = np.zeros(geo["M"], bool) if sl is None else at(sl.astype(float)) > 0.0
    return out


def smooth_like_recorded(x, dt, sec: float, periodic: bool = True) -> np.ndarray:
    """A model trace on the nodes smoothed with a `sec` box IN TIME (the node
    times from dt), as the recorded channel it is compared with.
    WHY: Yaw Rate is scored smoothed 0.2 s (ideal_state's State.yaw) and
    G Force Lat 0.3 s (V-G); the model's nodes are 2 m apart (0.04-0.1 s), so
    an unsmoothed model trace carries content the recorded one does not."""
    x = np.asarray(x, float)
    t = np.concatenate([[0.0], np.cumsum(np.asarray(dt, float))[:-1]])
    T = float(np.sum(dt))
    hz = 100.0
    tg = np.arange(0.0, T, 1 / hz)
    xg = np.interp(tg, t, x, period=T) if periodic else np.interp(tg, t, x)
    n = max(1, int(round(sec * hz)))
    if periodic:
        h = n // 2
        xs = np.convolve(np.pad(xg, (h, n - 1 - h), mode="wrap"), np.ones(n) / n, mode="valid")
    else:
        xs = lv.smooth(xg, n)
    return np.interp(t, tg, xs, period=T) if periodic else np.interp(t, tg, xs)


def scored_mask(geo: dict, rec: dict, wrap_m: float) -> np.ndarray:
    L, ld = geo["L"], geo["lap_dist"]
    d0 = np.minimum(ld, L - ld)
    return (rec["v"] > lv.VG_MIN_SPEED_MS) & (d0 > max(lv.WRAP_EXCLUDE_M, wrap_m)) & ~rec["slide"]


WIN_M = 600.0                # V-D1 windows (brief: ~500-800 m with overlap)
WIN_STEP_M = 500.0           # 100 m overlap: each window scores its central 500 m
WIN_MAX_ITER = 3000          # PREVIOUSLY 1500: RA L4 / L5 had one window each stop at the cap
# WHY a soft line (n within +-4 sigma of the measured line, penalised by
# ((n - line) / sigma)^2) and not the measured line exactly: with the CG held
# on the measured path, the body slip is left to the path-following zero
# dynamics, which the line's centimetre-scale curvature content excites; RA
# L11 12/12: the 2950-3550 m window (back straight, 250-264 km/h) and the
# 3400-4050 m window (T10a braking) did not converge in 3000 iterations even
# WITHOUT the §3.4 limits, and the yaw rate wandered (0.08-0.15 rad/s RMS).
# With sigma 5 cm every window converged with the limits on (55-874 it).
# The deviation actually used is reported per lap (n_dev_rms_m).
V1_N_SIGMA = 0.05
V1_SMOOTH = {"n": 100.0}


def _windows(geo: dict) -> list:
    """[(node idx of the window, node idx it scores)] over the lap: windows of
    WIN_M every WIN_STEP_M; each scores the nodes from 50 m after its start to
    50 m before its end, so the scored parts tile the lap once."""
    M, h = geo["M"], geo["ds"]
    nw = int(round(WIN_M / h))
    ns = int(round(WIN_STEP_M / h))
    pad = (nw - ns) // 2
    out = []
    starts = list(range(0, M, ns))
    for j, a in enumerate(starts):
        idx = (a - pad + np.arange(nw + 1)) % M
        b = starts[j + 1] if j + 1 < len(starts) else M
        out.append((idx, (np.arange(a, b)) % M))
    return out


def solve_windows(S: dict, line: dict, rec: dict, mode: str, init: dict | None = None,
                  n_sigma: float | None = None) -> dict:
    """V-D1 on overlapping windows (brief: allowed for long laps; the closed
    lap's periodic solve did not converge on RA, 12/12): each window starts at
    the recorded speed (state continuity from the recorded lap; the other
    entry states free) and its central part is kept. Returns the lap arrays
    assembled from the central parts, per-window statuses and the binding
    masks."""
    geo, s2 = S["geo"], S["s2"]
    M = geo["M"]
    keys = ("vx", "vy", "r", "d", "fx", "bf", "af", "ar", "ay", "sdot", "dt", "v", "uf", "ur", "rdot", "n_left", "xi")
    out = {k: np.full(M, np.nan) for k in keys}
    bind: dict = {}
    stats = []
    ini = init or OC.warm_start(geo, line["n"], rec["v"], s2, yaw=rec["yaw"], steer=rec["steer"])
    for idx, keep in _windows(geo):
        res = OC.solve(s2, geo, mode=mode, idx=idx, line=line, v_rec=rec["v"], init=ini,
                       entry={"vx": float(rec["v"][idx[0]])}, max_iter=WIN_MAX_ITER,
                       exit_reward_m=OC.EXIT_REWARD_M, n_sigma=V1_N_SIGMA if n_sigma is None else n_sigma,
                       smooth_w=V1_SMOOTH)
        pos = {int(k): i for i, k in enumerate(idx)}
        sel = np.array([pos[int(k)] for k in keep])
        for k in keys:
            out[k][keep] = res[k][sel]
        for k, m in res["bind_mask"].items():
            bind.setdefault(k, np.zeros(M, bool))[keep] = m[sel]
        stats.append({"s0": float(geo["lap_dist"][idx[0]]), "status": res["status"], "ok": res["ok"],
                      "iters": res["iters"], "secs": res["secs"]})
    out["bind_mask"] = bind
    out["windows"] = stats
    # `ok` is CasADi's success flag: it is also True for IPOPT's
    # Solved_To_Acceptable_Level (tol 1e-4 instead of 1e-6), so those windows
    # are counted separately (n_acceptable) and named in the report.
    out["ok"] = all(w["ok"] for w in stats)
    out["n_acceptable"] = sum(1 for w in stats if w["ok"] and w["status"] != "Solve_Succeeded")
    out["status"] = "ok" if out["ok"] else ",".join(sorted({w["status"] for w in stats if not w["ok"]}))
    out["iters"] = int(sum(w["iters"] for w in stats))
    out["secs"] = float(sum(w["secs"] for w in stats))
    out["time_s"] = float(np.nansum(out["dt"]))
    return out


def _path_kappa(geo: dict, line: dict) -> np.ndarray:
    """Horizontal curvature of a fixed line on the nodes (+ left): from its
    heading against the centre line psi = atan2(n', 1 - n kc)."""
    h, n, kc = geo["ds"], np.asarray(line["n"], float), geo["kc"]
    dn = (np.roll(n, -1) - np.roll(n, 1)) / (2 * h)
    psi = np.arctan2(dn, 1 - n * kc)
    dpsi = (np.roll(psi, -1) - np.roll(psi, 1)) / (2 * h)
    sig = (1 - n * kc) / np.cos(psi)
    return (dpsi + kc) / sig


def _node_rate(x, geo, v):
    """d x / dt on the closed node grid: central d/ds times the speed."""
    h = geo["ds"]
    x = np.asarray(x, float)
    return (np.roll(x, -1) - np.roll(x, 1)) / (2 * h) * np.asarray(v, float)


def yaw_diagnostics(geo: dict, line: dict, tr: dict, rec: dict, mask) -> dict:
    """Where the yaw-rate error of the tracking solve comes from (review
    round 1, 12/12/2026). All RMS over the scored rows, rad/s; `_s` = smoothed
    0.2 s in time like the recorded Yaw Rate, else on the raw nodes.
    - band_rms: v (kappa(model's n) - kappa(measured line)): what the soft
      5 cm band changes in the path's yaw (course) rate.
    - floor_line / floor_model: v kappa - recorded yaw on the measured line /
      on the MODEL's own n (the path-following floor on the path it drove).
    - model_kin: the model's r against v kappa(model n) - d(beta_model)/dt
      (the model's own kinematics; should be ~0: checks the decomposition).
    - rec_consistency: recorded yaw vs v_rec kappa(measured line) - d(beta)/dt,
      beta from Local Vel (r = course rate - beta rate, beta + left); and
      rec_consistency_plus with + d(beta)/dt (the other sign, for the record).
    - beta_rate: RMS of the recorded d(beta)/dt itself."""
    m = np.asarray(mask, bool)
    rms = lambda e: float(np.sqrt(np.mean(np.asarray(e)[m] ** 2))) if m.any() else None   # noqa: E731
    v = np.asarray(tr["v"], float)
    k_line = _path_kappa(geo, line)
    n_mod = np.where(np.isfinite(tr["n_left"]), tr["n_left"], line["n"])
    k_mod = _path_kappa(geo, {"n": n_mod})
    sm = lambda x, dt: smooth_like_recorded(x, dt, YAW_SMOOTH_S)   # noqa: E731
    dt_m = tr["dt"]
    out = {"band_rms": rms(v * (k_mod - k_line)), "band_rms_s": rms(sm(v * (k_mod - k_line), dt_m)),
           "floor_line": rms(v * k_line - rec["yaw"]), "floor_line_s": rms(sm(v * k_line, dt_m) - rec["yaw"]),
           "floor_model": rms(v * k_mod - rec["yaw"]), "floor_model_s": rms(sm(v * k_mod, dt_m) - rec["yaw"])}
    beta_m = np.arctan2(tr["vy"], tr["vx"])
    out["model_kin"] = rms(tr["r"] - (v * k_mod - _node_rate(beta_m, geo, v)))
    if rec.get("beta") is not None:
        vr = np.maximum(np.asarray(rec["v"], float), 1.0)
        dt_r = geo["ds"] / vr
        bd = _node_rate(rec["beta"], geo, vr)
        course = sm(vr * k_line, dt_r)
        out["rec_consistency"] = rms(rec["yaw"] - (course - bd))
        out["rec_consistency_plus"] = rms(rec["yaw"] - (course + bd))
        out["rec_course_only"] = rms(rec["yaw"] - course)
        out["beta_rate"] = rms(bd)
    return out


def yaw_consistency_100hz(lap, params: dict) -> dict | None:
    """The recording's own consistency at 100 Hz, without the corridor:
    Yaw Rate (+ left) vs the course rate from the world positions minus the
    body-slip rate (beta from Local Vel, + left), all smoothed 0.2 s. The
    position frame's handedness is measured (sign of course rate x Yaw Rate).
    Rows: v > VG_MIN_SPEED, no slide, 1 s off both ends. RMS rad/s."""
    ch = lap.channels
    if not all(k in ch for k in ("Pos X", "Pos Z", "Yaw Rate", "Local Vel X", "Local Vel Z")):
        return None
    t = np.asarray(lap.time_s, float)
    hz = 1.0 / float(np.median(np.diff(t)))
    X, Z = np.asarray(ch["Pos X"], float), np.asarray(ch["Pos Z"], float)
    vx, vy = CI.body_velocity(lap)
    v = np.hypot(vx, vy)
    k = max(1, int(round(YAW_SMOOTH_S * hz)))
    sm = lambda x: lv.smooth(np.nan_to_num(np.asarray(x, float)), k)   # noqa: E731
    chi = np.unwrap(np.arctan2(np.gradient(sm(Z), t), np.gradient(sm(X), t)))
    chid = sm(np.gradient(chi, t))
    beta = np.arctan2(vy, np.maximum(vx, 1e-3))
    bd = sm(np.gradient(sm(beta), t))
    yaw = params["yaw_sign"] * sm(ch["Yaw Rate"])
    rear = [ch[c] for c in ("Slip Angle RL", "Slip Angle RR") if c in ch]
    sl = lv.slide_mask(t, rear)
    m = (v > lv.VG_MIN_SPEED_MS) & ((t - t[0]) > 1.0) & ((t[-1] - t) > 1.0)
    if sl is not None:
        m &= ~sl
    if not m.any():
        return None
    hand = 1.0 if np.sum(chid[m] * yaw[m]) >= 0 else -1.0
    rms = lambda e: float(np.sqrt(np.mean(e[m] ** 2)))   # noqa: E731
    same = float(np.mean(np.r_[False, (np.diff(X) == 0) & (np.diff(Z) == 0)][m]))
    return {"hand": hand, "consistency": rms(yaw - (hand * chid - bd)), "consistency_plus": rms(yaw - (hand * chid + bd)),
            "course_only": rms(yaw - hand * chid), "beta_rate": rms(bd), "repeated_pos_share": same}


def vd1_lap(S: dict, lap, log=print, free: bool = True, n_sigma: float | None = None) -> dict:
    """V-D1 of one qualifying lap (module doc). free False: the tracking solve
    only (diagnostics; the free_not_slower check is then not evaluated).
    n_sigma: the soft line's sigma (default V1_N_SIGMA; 0 = the CG pinned on
    the measured line)."""
    geo, cor, s2 = S["geo"], S["cor"], S["s2"]
    k = int(lap.lap_number)
    n_rows = S["lines"].get(k)
    if n_rows is None:
        return {"lap": k, "error": "no positions"}
    info: dict = {}
    n_closed, blend = OF.close_line(cor, n_rows, info=info)
    line = OC.line_on_nodes(geo, cor, S["topo"], n_closed)
    rec = recorded_on_nodes(lap, cor, geo, S["params"])
    mask = scored_mask(geo, rec, blend)
    tr = solve_windows(S, line, rec, "track", n_sigma=n_sigma)
    rms = lambda e: float(np.sqrt(np.mean(np.asarray(e)[mask] ** 2))) if mask.any() else None   # noqa: E731
    r_s = smooth_like_recorded(tr["r"], tr["dt"], YAW_SMOOTH_S)
    ay_s = smooth_like_recorded(tr["ay"] / OC.G, tr["dt"], lv.GY_SMOOTH_S)
    d_s = smooth_like_recorded(tr["d"], tr["dt"], STEER_SMOOTH_S)
    row = {"lap": k, "lap_time_s": float(lap.lap_time_s), "track_status": tr["status"], "track_ok": tr["ok"],
           "track_iters": tr["iters"], "track_secs": round(tr["secs"], 1), "scored_share": float(mask.mean()),
           "v_rms": rms(tr["v"] - rec["v"]), "yaw_rms": rms(r_s - rec["yaw"]), "yaw_rms_raw": rms(tr["r"] - rec["yaw"]),
           "lat_rms": rms(ay_s - rec["gy"]), "lat_rms_raw": rms(tr["ay"] / OC.G - rec["gy"]),
           "lat_bias": float(np.mean((ay_s - rec["gy"])[mask])) if mask.any() else None,
           "steer_rms_rad": None if rec["steer"] is None else rms(d_s - rec["steer"]),
           # the floor of a path-following model: the line's own curvature x v
           "yaw_rms_path": rms(tr["v"] * _path_kappa(geo, line) - rec["yaw"]),
           "beta_rms_deg": None if rec.get("beta") is None else float(np.degrees(rms(np.arctan2(tr["vy"], tr["vx"]) - rec["beta"]))),
           "bind": OC.bind_shares(tr, mask), "close_step_m": float(info.get("step_m", 0.0)),
           "n_dev_rms_m": rms(tr["n_left"] - line["n"]),
           "beta_max_deg": float(np.degrees(np.abs(np.arctan2(tr["vy"], tr["vx"]))[mask].max())) if mask.any() else None,
           "alpha_f_max_deg": float(np.degrees(np.abs(tr["af"])[mask].max())) if mask.any() else None,
           "alpha_r_max_deg": float(np.degrees(np.abs(tr["ar"])[mask].max())) if mask.any() else None}
    if row["steer_rms_rad"] is not None and S["params"].get("steer_gain"):
        row["steer_rms_pos"] = row["steer_rms_rad"] / S["params"]["steer_gain"]
    row["n_sigma"] = V1_N_SIGMA if n_sigma is None else n_sigma
    row["track_acceptable"] = tr["n_acceptable"]
    row["yaw_diag"] = yaw_diagnostics(geo, line, tr, rec, mask)
    row["yaw_100hz"] = yaw_consistency_100hz(lap, S["params"])
    worst = max(row["bind"].values()) if row["bind"] else 0.0
    row["pass"] = {
        "feasible": bool(tr["ok"]),
        "yaw": row["yaw_rms"] is not None and row["yaw_rms"] <= YAW_RMS_MAX,
        "lat": row["lat_rms"] is not None and row["lat_rms"] <= LAT_RMS_MAX,
        "bind": worst <= BIND_MAX,
    }
    fr = None
    if free:
        # free speed on the same line, warm-started from the tracking solution.
        # Stitched per window: each window's central part, each entering at
        # the RECORDED speed (not the previous window's exit), so the lap time
        # is a sum of window times, not one continuous solve.
        ini2 = {kk: np.nan_to_num(tr[kk]) for kk in ("vx", "vy", "r", "d", "fx", "bf")}
        fr = solve_windows(S, line, rec, "free_on_line", init=ini2, n_sigma=n_sigma)
        row.update(free_status=fr["status"], free_ok=fr["ok"], free_iters=fr["iters"], free_secs=round(fr["secs"], 1),
                   free_time_s=fr["time_s"], free_bind=OC.bind_shares(fr), free_acceptable=fr["n_acceptable"])
        row["free_minus_lap_s"] = fr["time_s"] - float(lap.lap_time_s)
        row["pass"]["free_not_slower"] = bool(fr["ok"]) and row["free_minus_lap_s"] <= 0.0
    row["ok"] = bool(free) and all(row["pass"].values())     # no verdict without the free solve
    row["_track"], row["_free"], row["_rec"], row["_mask"] = tr, fr or {}, rec, mask
    return row


def fmt_yaw_diag(r: dict) -> str:
    """The yaw diagnostics line of a V-D1 row (yaw_diagnostics, yaw_consistency_100hz)."""
    d, h = r.get("yaw_diag") or {}, r.get("yaw_100hz")
    f = lambda x: "-" if x is None else f"{x:.4f}"   # noqa: E731
    s = (f"    yaw diag L{r['lap']} (sigma {r.get('n_sigma', V1_N_SIGMA):.3f} m): model yaw {f(r.get('yaw_rms'))} | "
         f"band v dkappa {f(d.get('band_rms'))} (smoothed {f(d.get('band_rms_s'))}) | floor on line {f(d.get('floor_line'))} "
         f"({f(d.get('floor_line_s'))}) | floor on model n {f(d.get('floor_model'))} ({f(d.get('floor_model_s'))}) | "
         f"model kin {f(d.get('model_kin'))} | rec: r vs v kappa - beta' {f(d.get('rec_consistency'))} "
         f"(+beta' {f(d.get('rec_consistency_plus'))}, course only {f(d.get('rec_course_only'))}, beta' {f(d.get('beta_rate'))})")
    if h:
        s += (f" | 100 Hz positions: {h['consistency']:.4f} (+beta' {h['consistency_plus']:.4f}, course only "
              f"{h['course_only']:.4f}, hand {h['hand']:+.0f}, repeated pos {100 * h['repeated_pos_share']:.0f} %)")
    return s


def stage1_line(S: dict, profiles_dir) -> dict | None:
    """The stage-1 optimum of the file from its optimal-line cache (the
    newest version on disk for this file): {n (rows), time_s, best_lap, path}."""
    import glob
    pat = str(Path(profiles_dir) / "optimal_line" / f"{glob.escape(S['path'].stem)}_*_v*.json")
    hits = sorted(glob.glob(pat), key=lambda p: int(Path(p).stem.rsplit("_v", 1)[-1]))
    if not hits:
        return None
    d = json.loads(Path(hits[-1]).read_text(encoding="utf-8"))
    return {"n": np.asarray(d["n"], float), "time_s": float(d["time_s"]), "best_lap": int(d["best_lap"]),
            "path": hits[-1], "laps": d.get("laps") or {}}


def _stage1_solved(S: dict, n_rows):
    from . import grip_envelope as GE
    car = S["car"]
    if S["lat_env"] is not None or S["ya_env"] is not None:
        car = GE.CappedCar(car, S["lat_env"], S["ya_env"])
    return OF._solved(car, S["cor"], S["topo"], np.asarray(n_rows, float))


def _win(ld, s0, s1, L):
    return OF._in_window(np.asarray(ld, float), s0, s1, L)


def corner_compare(S: dict, windows: list, profiles_dir, log=print) -> list:
    """Per window (name, s0, s1): the stage-2 free optimum in the corridor
    (R10 bounds, the file's car params and envelopes), stage 2 on the stage-1
    optimum line and on each qualifying lap's line, the stage-1 numbers of
    those lines, and the recorded laps: corner time, min speed, tightest 20 m
    radius. Stage-2 solves share the entry speed (the stage-1 optimum's speed
    at s0); the free optimum also starts at the stage-1 line's n and heading;
    every stage-2 window has the exit reward (EXIT_REWARD_M at the exit speed)."""
    geo, cor, s2, L = S["geo"], S["cor"], S["s2"], S["geo"]["L"]
    s1l = stage1_line(S, profiles_dir)
    if s1l is None:
        raise OF.FileRefused("no stage-1 optimal-line cache for this file (run --file first)")
    sol1 = _stage1_solved(S, s1l["n"])
    ln1 = sol1["ln"]
    line1 = OC.line_on_nodes(geo, cor, S["topo"], s1l["n"])
    v1 = np.interp(geo["lap_dist"], ln1["lap_dist"], sol1["v"], period=L)
    laps = {int(l.lap_number): l for l in S["qual"] if int(l.lap_number) in S["lines"]}
    out = []
    for name, s0, s1 in windows:
        idx = OC.window_idx(geo, s0, s1)
        ld = geo["lap_dist"][idx]
        row = {"name": name, "s0": s0, "s1": s1}
        # stage 1 on its optimum
        w1 = _win(ln1["lap_dist"], s0, s1, L)
        t1 = float(sol1["dt"][w1].sum())
        vex = float(v1[idx[-1]])
        row["s1_opt"] = {"time": t1, "vmin_kmh": float(sol1["v"][w1].min() * 3.6), "v_exit_kmh": vex * 3.6,
                         "J": t1 + OC.EXIT_REWARD_M / vex, "R20": OC.tightest_radius(cor, ld, line1["n"][idx])}
        ent_v = float(v1[idx[0]])
        ini1 = OC.warm_start(geo, line1["n"], v1, s2)
        # stage 2 free in the corridor
        fr = OC.solve(s2, geo, mode="free", idx=idx, init=ini1,
                      entry={"vx": ent_v, "n": line1["n"][idx[0]], "xi": ini1["xi"][idx[0]]})
        row["s2_free"] = _s2_metrics(cor, ld, fr)
        # stage 2 on the stage-1 line
        fo = OC.solve(s2, geo, mode="free_on_line", idx=idx, line=line1, init=ini1, entry={"vx": ent_v})
        row["s2_on_s1"] = _s2_metrics(cor, ld, fo)
        # the laps: recorded, stage 1 and stage 2 on their lines
        row["laps"] = {}
        for k, lap in laps.items():
            nclosed = OF.close_line(cor, S["lines"][k])[0]
            rec = recorded_on_nodes(lap, cor, geo, S["params"])
            t_rec = _recorded_window_time(lap, cor, s0, s1)
            linek = OC.line_on_nodes(geo, cor, S["topo"], nclosed)
            r = {"rec_time": t_rec, "rec_vmin_kmh": float(rec["v"][idx].min() * 3.6),
                 "R20": OC.tightest_radius(cor, ld, linek["n"][idx])}
            try:
                sk = _stage1_solved(S, OF.driven_line(cor, S["lines"][k])[0])
                wk = _win(sk["ln"]["lap_dist"], s0, s1, L)
                r["s1_time"] = float(sk["dt"][wk].sum())
            except ValueError as e:
                r["s1_time"] = None
                r["s1_error"] = str(e)
            inik = OC.warm_start(geo, linek["n"], rec["v"], s2)
            fk = OC.solve(s2, geo, mode="free_on_line", idx=idx, line=linek, init=inik, entry={"vx": ent_v})
            r["s2"] = _s2_metrics(cor, ld, fk)
            row["laps"][k] = r
        out.append(row)
        log(f"[stage2] {name}: done")
    return out


def _s2_metrics(cor, ld, res) -> dict:
    t = float(res["dt"][:-1].sum())
    return {"time": t, "vmin_kmh": float(res["v"].min() * 3.6), "v_exit_kmh": float(res["v"][-1] * 3.6),
            "J": t + OC.EXIT_REWARD_M / float(res["v"][-1]),
            "R20": OC.tightest_radius(cor, ld, res["n_left"]), "status": res["status"], "ok": res["ok"],
            "iters": res["iters"], "secs": round(res["secs"], 1),
            "beta_max_deg": float(np.degrees(np.abs(np.arctan2(res["vy"], res["vx"]))).max()),
            "alpha_max_deg": [float(np.degrees(np.abs(res["af"])).max()), float(np.degrees(np.abs(res["ar"])).max())],
            "bind": OC.bind_shares(res), "n_left": res["n_left"], "v": res["v"]}


def _recorded_window_time(lap, cor, s0, s1) -> float | None:
    """The lap's own time from corridor s0 to s1 (positions projected)."""
    from .ideal_solver import unwrap_lap_dist
    ch = lap.channels
    L = float(cor["length_m"])
    s, _ = tcor.project_on_corridor(cor, lap.lap_dist_raw, ch["Pos X"], ch["Pos Z"])
    t = np.asarray(lap.time_s, float)
    ok = np.isfinite(s)
    su = unwrap_lap_dist(np.asarray(s, float)[ok], L)
    tt = t[ok]
    adv = np.concatenate([[True], np.diff(su) > 0])
    keep = adv & (su >= 0) & (su < L)
    if keep.sum() < 10 or s1 <= s0:
        return None
    return float(np.interp(s1, su[keep], tt[keep]) - np.interp(s0, su[keep], tt[keep]))


def fmt_row(r: dict) -> str:
    if "error" in r:
        return f"  L{r['lap']}: {r['error']}"
    b = " ".join(f"{k} {100 * v:.1f}%" for k, v in r["bind"].items())
    p = r["pass"]
    tw = r.get("_track", {}).get("windows") or []
    fw = r.get("_free", {}).get("windows") or []
    bad = ([f"track@{w['s0']:.0f}:{w['status']}" for w in tw if not w["ok"]]
           + [f"free@{w['s0']:.0f}:{w['status']}" for w in fw if not w["ok"]])
    acc = ([f"track@{w['s0']:.0f}" for w in tw if w["ok"] and w["status"] != "Solve_Succeeded"]
           + [f"free@{w['s0']:.0f}" for w in fw if w["ok"] and w["status"] != "Solve_Succeeded"])
    wtxt = f" | windows not solved: {', '.join(bad)}" if bad else ""
    wtxt += f" | windows at acceptable level only: {', '.join(acc)}" if acc else ""
    flag = lambda x: "ok" if x else "FAIL"   # noqa: E731
    st = "-" if r.get("steer_rms_rad") is None else f"{r['steer_rms_rad']:.4f} rad ({r.get('steer_rms_pos', 0):.3f} pos)"
    ftxt = (f"free_on_line {r['free_time_s']:.3f} s ({r['free_minus_lap_s']:+.3f} vs lap, {r['free_status']}, "
            f"{r['free_secs']} s; windows stitched) {flag(p['free_not_slower'])}" if "free_time_s" in r
            else "free_on_line not run")
    return (f"  L{r['lap']:<3d} {r['lap_time_s']:.3f} s | track {r['track_status']} ({r['track_iters']} it, {r['track_secs']} s) "
            f"v_rms {r['v_rms']:.2f} m/s, n_dev {r['n_dev_rms_m']:.3f} m | yaw_rms {r['yaw_rms']:.4f} {flag(p['yaw'])} (raw {r['yaw_rms_raw']:.4f}, "
            f"path kappa v {r['yaw_rms_path']:.4f}) | lat_rms {r['lat_rms']:.4f} g (raw {r['lat_rms_raw']:.4f}, "
            f"bias {r['lat_bias']:+.3f}) {flag(p['lat'])} | beta_rms {r['beta_rms_deg'] if r['beta_rms_deg'] is None else round(r['beta_rms_deg'], 2)} deg | "
            f"steer_rms {st} | bind {b} {flag(p['bind'])} | {ftxt} | beta max {r['beta_max_deg']:.1f} alpha max "
            f"{r['alpha_f_max_deg']:.1f}/{r['alpha_r_max_deg']:.1f} deg | {'PASS' if r['ok'] else 'FAIL'}{wtxt}")


def _pct(x) -> str:
    return "-" if x is None else f"{100 * x:.1f} %"


def describe_setup(S: dict) -> list[str]:
    p = S["params"]
    src = p["source"]
    g = p.get("geometry_fit") or {}
    lines = [f"identification ({p['car_model']}, {p['car_class']}):",
             f"  a {p['a']:.3f} m [{src['a']}], b {p['b']:.3f} m [{src['b']}], L {p['wheelbase']:.3f} m, "
             f"steer gain {p['steer_gain'] if p['steer_gain'] is None else round(p['steer_gain'], 4)} rad/unit "
             f"[{src['steer_gain']}] (R2 front {g.get('r2_front', float('nan')):.4f}, rear {g.get('r2_rear', float('nan')):.4f}, "
             f"n {g.get('n')}), yaw sign {p['yaw_sign']:+.0f} [{src.get('yaw_sign')}], steer sign "
             f"{p['steer_sign']:+.0f} [{src.get('steer_sign')}] (agree with G Force Lat "
             f"{_pct((p.get('signs') or {}).get('yaw_agree'))} / {_pct((p.get('signs') or {}).get('steer_agree'))} "
             f"of turning rows)",
             f"  m {p['m']:.0f} kg [{src['m']}], h {p['h']:.2f} m [{src['h']}], Izz {p['izz']:.0f} kg m2 [{src['izz']}] "
             f"(Izz/m {p['izz_over_m']:.3f} m2), downforce [{src['downforce_k']}]",
             f"  tyre v3 peak slip {S['peaks']} {S['peak_status']}; MF C {S['s2'].C}; DMAX {S['s2'].dmax} rad/s (prior)"]
    if p.get("dynamics_fit"):
        lines.append(f"  dynamics fit: {p['dynamics_fit']}")
    for n_ in S["s2"].notes:
        lines.append(f"  note: {n_}")
    lines.append("envelopes (km/h:value):")
    for k in SE.KEYS:
        lines.append(f"  {k} (deg): {SE.describe(S['slip_env'].get(k))}")
    lines.append(f"  R11 lateral (g): {SE.describe(S['lat_env'])}")
    lines.append(f"  R12 yaw accel (rad/s^2): {SE.describe(S['ya_env'])}")
    return lines
