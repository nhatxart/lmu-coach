"""Car parameters for the stage-2 optimal line (design
docs/superpowers/specs/2026-12-11-optimal-line-stage2-design.md §3.1, user
decision U2), identified from a recording's own laps.

- identify_geometry(laps): CG to rear axle b, CG to front axle a and the
  steering gain (road-wheel rad per unit of Steering Pos) from the axles'
  lateral ground velocities (spike s1_identify.py):
      rear  axle lateral ground vel = c0 + c_vy vy + c_r r          -> b = |c_r / c_vy|
      front axle lateral ground vel = c0 + c_vy vy + c_r r + c_d steer v
                                                                    -> a = |c_r / c_vy|, gain = |c_d / c_vy|
  WHY normalised by c_vy: the wheel's ground velocity is in the tyre's frame
  and its scale against Local Vel is not exactly 1 (Porsche RA: c_vy 0.989);
  the ratio is the lever arm. Signs are not assumed (the fit has free signs).
- measure_signs(laps): yaw_sign / steer_sign, the conventions of Yaw Rate and
  Steering Pos against G Force Lat (+ left in a left turn), measured on their
  own (no geometry fit needed), so the model's r and delta (+ left) compare.
- identify_mass_inertia(laps, geom): m, Izz, h, downforce from the tyre
  forces (Hypercars; GT3 files mark them unpopulated -> None).
- car_params(path, store): per file, identified where possible, else the
  class priors of U2 (GT3 m 1330 kg, h 0.42 m, Izz = 0.67 m a b), each value
  with its `source`; wheelbase from static/car_models.json when the geometry
  cannot be identified.

No I/O in the identify_* functions: they read the laps given (objects with a
`channels` dict of equal-length arrays and `time_s`, as telemetry.LapTelemetry).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

G = 9.81
MIN_SPEED_MS = 25.0          # the spike's mask: v > 25 m/s (small slip-angle approximations hold)
MIN_SAMPLES = 500            # 5 s at 100 Hz
GEOM_R2_MIN = 0.95           # below this the kinematic fit is not trusted (spike: 0.994-0.998)
DYN_SMOOTH_S = 0.1           # the spike's yaw-accel smoothing for Izz
IZZ_RATIO_PRIOR = 0.67       # Izz / (m a b), measured on the Ferrari 499P (spike S1)
CLASS_PRIORS = {
    # U2 (12/12/2026, the user's decision in the stage-2 spec §10): GT3s, which
    # record no tyre forces
    "LMGT3": {"m": 1330.0, "h": 0.42},
    "GT3": {"m": 1330.0, "h": 0.42},
    # Ferrari 499P identified from its tyre forces in spike S1
    # (docs/superpowers/spikes/optimal-line-stage2/, 1113 kg, h 0.29-0.30 m).
    # Only reached when a Hypercar file lacks the forces.
    "Hypercar": {"m": 1100.0, "h": 0.30},
    # PREVIOUSLY an LMP2 prior (990 kg, 0.30 m) without a source: dropped
    # (review round 1); an LMP2 now gets the default with source
    # class_prior_default, visibly not its class's value.
}
CLASS_PRIOR_DEFAULT = {"m": 1330.0, "h": 0.42}
WHEELS = ("FL", "FR", "RL", "RR")
# the channels identification needs on top of telemetry's default list
EXTRA_CONTINUOUS = ("Local Vel X", "Local Vel Z", "Steering Pos", "Yaw Rate", "Yaw Accel")
EXTRA_WHEEL = ("Lateral Ground Vel", "Surface Type", "Slip Angle", "Tire Lateral Force",
               "Tire Longitudinal Force", "Tire Load")


def ensure_channels() -> None:
    """Make telemetry.load_telemetry_file read the channels identification and
    the slip envelopes need (as ideal_state._ensure_wheel_channels does)."""
    from . import telemetry
    for c in EXTRA_CONTINUOUS:
        if c not in telemetry.CONTINUOUS_CHANNELS:
            telemetry.CONTINUOUS_CHANNELS.append(c)
    for c in EXTRA_WHEEL:
        if c not in telemetry.WHEEL_CHANNELS:
            telemetry.WHEEL_CHANNELS.append(c)


def _hz(lap) -> float:
    t = np.asarray(lap.time_s, float)
    return 1.0 / float(np.median(np.diff(t))) if len(t) > 2 else 100.0


def _ch(lap, name):
    a = lap.channels.get(name)
    return None if a is None else np.asarray(a, float)


def _wheels(lap, name):
    ks = [f"{name} {w}" for w in WHEELS]
    if not all(k in lap.channels for k in ks):
        return None
    a = np.vstack([np.asarray(lap.channels[k], float) for k in ks])
    return a if np.nanmax(np.abs(np.nan_to_num(a))) > 1e-9 else None


def _smooth(a, n):
    if n <= 1:
        return np.asarray(a, float)
    h = n // 2
    return np.convolve(np.pad(np.asarray(a, float), (h, n - 1 - h), mode="edge"), np.ones(n) / n, mode="valid")


def body_velocity(lap):
    """(vx forward, vy left) from Local Vel (LMU local frame: +z rear, +x left;
    vehicle_dynamics.body_slip_from_local_vel_deg measured the x sign)."""
    lx, lz = _ch(lap, "Local Vel X"), _ch(lap, "Local Vel Z")
    if lx is None or lz is None:
        return None, None
    return -lz, lx


def _on_track(lap, n):
    su = _wheels(lap, "Surface Type")
    if su is None:
        return np.ones(n, bool)
    return np.all(np.nan_to_num(su[:, :n], nan=9) <= 1, axis=0)


def _lsq(y, X):
    A = np.column_stack(X)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    v = float(np.var(y))
    return coef, (1.0 - float(np.var(res)) / v) if v > 0 else 0.0


def identify_geometry(laps) -> dict | None:
    """{a, b, wheelbase, steer_gain, steer_sign, yaw_sign, r2_front, r2_rear, n}
    or None when the laps lack the channels, have too few fast samples or the
    fits are below GEOM_R2_MIN."""
    cols = {k: [] for k in ("vx", "vy", "r", "st", "lr", "lf", "gy")}
    for lap in laps:
        vx, vy = body_velocity(lap)
        r, st, gy = _ch(lap, "Yaw Rate"), _ch(lap, "Steering Pos"), _ch(lap, "G Force Lat")
        lat = _wheels(lap, "Lateral Ground Vel")
        if vx is None or r is None or st is None or lat is None or gy is None:
            continue
        n = min(len(vx), len(r), len(st), lat.shape[1], len(gy))
        spd = np.hypot(vx[:n], vy[:n])
        m = (spd > MIN_SPEED_MS) & _on_track(lap, n) & np.all(np.isfinite(lat[:, :n]), axis=0)
        m &= np.isfinite(r[:n]) & np.isfinite(st[:n]) & np.isfinite(gy[:n])
        cols["vx"].append(vx[:n][m]); cols["vy"].append(vy[:n][m]); cols["r"].append(r[:n][m])
        cols["st"].append(st[:n][m]); cols["gy"].append(gy[:n][m])
        cols["lr"].append(lat[2:4, :n][:, m].mean(axis=0)); cols["lf"].append(lat[0:2, :n][:, m].mean(axis=0))
    if not cols["vx"]:
        return None
    c = {k: np.concatenate(v) for k, v in cols.items()}
    n = len(c["vx"])
    if n < MIN_SAMPLES:
        return None
    one = np.ones(n)
    spd = np.hypot(c["vx"], c["vy"])
    kr, r2r = _lsq(c["lr"], [one, c["vy"], c["r"]])
    kf, r2f = _lsq(c["lf"], [one, c["vy"], c["r"], c["st"] * spd])
    if min(r2r, r2f) < GEOM_R2_MIN or abs(kr[1]) < 1e-6 or abs(kf[1]) < 1e-6:
        return {"ok": False, "r2_front": r2f, "r2_rear": r2r, "n": n}
    b, a = abs(kr[2] / kr[1]), abs(kf[2] / kf[1])
    gain = abs(kf[3] / kf[1])
    # conventions: measured on their own (measure_signs), else from the fit's rows
    sg = measure_signs(laps) or {}
    turning = np.abs(c["gy"]) > SIGN_GY_MIN
    yaw_sign = sg.get("yaw_sign") or (1.0 if np.sum(c["r"][turning] * c["gy"][turning]) >= 0 else -1.0)
    steer_sign = sg.get("steer_sign") or (1.0 if np.sum(c["st"][turning] * c["gy"][turning]) >= 0 else -1.0)
    return {"ok": True, "a": float(a), "b": float(b), "wheelbase": float(a + b), "steer_gain": float(gain),
            "steer_sign": steer_sign, "yaw_sign": yaw_sign, "r2_front": float(r2f), "r2_rear": float(r2r), "n": int(n)}


SIGN_GY_MIN = 0.3            # g: rows that are clearly turning
SIGN_AGREE_MIN = 0.8         # share of turning rows that must agree with the sign


def measure_signs(laps) -> dict | None:
    """{yaw_sign, steer_sign, yaw_agree, steer_agree, n}: the conventions of
    Yaw Rate and Steering Pos against G Force Lat (+ left = G Force Lat's sign
    in a left turn), on fast (> MIN_SPEED_MS by Local Vel, or Ground Speed),
    clearly turning (|gy| > SIGN_GY_MIN g) rows. Independent of the geometry
    fit: needs only Yaw Rate / Steering Pos and G Force Lat. A sign whose
    turning rows agree less than SIGN_AGREE_MIN is None (not measured)."""
    r_all, st_all, gy_all = [], [], []
    for lap in laps:
        gy = _ch(lap, "G Force Lat")
        if gy is None:
            continue
        vx, vy = body_velocity(lap)
        if vx is not None:
            spd = np.hypot(vx, vy)
        else:
            gs = _ch(lap, "Ground Speed")
            if gs is None:
                continue
            spd = gs / 3.6
        r, st = _ch(lap, "Yaw Rate"), _ch(lap, "Steering Pos")
        n = min(len(gy), len(spd), *(len(x) for x in (r, st) if x is not None))
        m = (spd[:n] > MIN_SPEED_MS) & (np.abs(np.nan_to_num(gy[:n])) > SIGN_GY_MIN)
        gy_all.append(gy[:n][m])
        r_all.append(None if r is None else r[:n][m])
        st_all.append(None if st is None else st[:n][m])
    if not gy_all:
        return None
    gy = np.concatenate(gy_all)
    if len(gy) < 50:
        return None
    out = {"n": int(len(gy))}
    for key, parts in (("yaw", r_all), ("steer", st_all)):
        if any(p is None for p in parts):
            out[f"{key}_sign"], out[f"{key}_agree"] = None, None
            continue
        x = np.concatenate(parts)
        ok = np.isfinite(x) & (np.abs(x) > 1e-6)
        same = float(np.mean(np.sign(x[ok]) == np.sign(gy[ok]))) if ok.any() else 0.5
        agree = max(same, 1.0 - same)
        out[f"{key}_agree"] = agree
        out[f"{key}_sign"] = (1.0 if same >= 0.5 else -1.0) if agree >= SIGN_AGREE_MIN else None
    return out


def identify_mass_inertia(laps, geom: dict | None, track_width: float | None = None) -> dict | None:
    """{m, izz, izz_ratio, h, h_lat, w0, downforce_k, r2_m, r2_izz, r2_h, n} from
    the tyre forces (Hypercars), or None when they are not recorded (GT3) or
    the geometry is unknown (Izz and h need a, b).
      m:   sum Fy = m * G Force Lat * g                     (spike R2 0.95)
      W0, k: sum Fz = W0 + k v^2                            (static weight, downforce)
      Izz: yaw accel (0.1 s) = (a Fyf - b Fyr + tf/2 dFxf + tr/2 dFxr) / Izz;
           Izz from each arm (a / coef_f, b / coef_r), averaged
      h:   (Fzf - Fzr) = c0 + c1 v^2 + c2 m ax, c2 = -2 h / L (longitudinal transfer);
           lateral (FzL - FzR) = c0 + (2 h / t) m ay as a cross-check when t is given."""
    if not geom or not geom.get("ok"):
        return None
    a, b = geom["a"], geom["b"]
    L = a + b
    cols = {k: [] for k in ("gy", "gx", "v", "ra", "fyf", "fyr", "dxf", "dxr", "fz", "fzfr", "fzlr")}
    for lap in laps:
        fy, fx, fz = _wheels(lap, "Tire Lateral Force"), _wheels(lap, "Tire Longitudinal Force"), _wheels(lap, "Tire Load")
        gy, gx, ra = _ch(lap, "G Force Lat"), _ch(lap, "G Force Long"), _ch(lap, "Yaw Accel")
        vx, vy = body_velocity(lap)
        if fy is None or fx is None or fz is None or gy is None or gx is None or ra is None or vx is None:
            continue
        n = min(fy.shape[1], len(gy), len(gx), len(ra), len(vx))
        k = max(1, int(round(DYN_SMOOTH_S * _hz(lap))))
        sm = lambda x: _smooth(np.nan_to_num(x[:n]), k)            # noqa: E731
        spd = np.hypot(vx[:n], vy[:n])
        m = (spd > MIN_SPEED_MS) & _on_track(lap, n)
        cols["gy"].append(gy[:n][m]); cols["gx"].append(gx[:n][m]); cols["v"].append(spd[m])
        cols["ra"].append(sm(ra)[m])
        cols["fyf"].append(sm(fy[0] + fy[1])[m]); cols["fyr"].append(sm(fy[2] + fy[3])[m])
        cols["dxf"].append(sm(fx[0] - fx[1])[m]); cols["dxr"].append(sm(fx[2] - fx[3])[m])
        cols["fz"].append(fz[:, :n].sum(axis=0)[m])
        cols["fzfr"].append((fz[0, :n] + fz[1, :n] - fz[2, :n] - fz[3, :n])[m])
        cols["fzlr"].append((fz[0, :n] + fz[2, :n] - fz[1, :n] - fz[3, :n])[m])
    if not cols["gy"]:
        return None
    c = {k: np.concatenate(v) for k, v in cols.items()}
    n = len(c["gy"])
    if n < MIN_SAMPLES:
        return None
    one = np.ones(n)
    fy_sum = c["fyf"] + c["fyr"]
    km, r2m = _lsq(fy_sum, [c["gy"] * G])
    mass = abs(float(km[0]))
    kd, _ = _lsq(c["fz"], [one, c["v"] ** 2])
    ki, r2i = _lsq(c["ra"], [c["fyf"], c["fyr"], c["dxf"], c["dxr"]])
    izz_f = a / abs(ki[0]) if abs(ki[0]) > 1e-12 else float("nan")
    izz_r = b / abs(ki[1]) if abs(ki[1]) > 1e-12 else float("nan")
    izz = float(np.nanmean([izz_f, izz_r]))
    kh, r2h = _lsq(c["fzfr"], [one, c["v"] ** 2, mass * c["gx"] * G])
    h = abs(float(kh[2])) * L / 2.0
    h_lat = None
    if track_width:
        kl, _ = _lsq(c["fzlr"], [one, mass * c["gy"] * G])
        h_lat = abs(float(kl[1])) * track_width / 2.0
    return {"m": mass, "izz": izz, "izz_front_arm": float(izz_f), "izz_rear_arm": float(izz_r),
            "izz_ratio": izz / (mass * a * b), "h": h, "h_lat": h_lat, "w0": float(kd[0]),
            "downforce_k": float(kd[1]), "r2_m": float(r2m), "r2_izz": float(r2i), "r2_h": float(r2h), "n": int(n)}


def class_prior(car_class: str | None) -> dict:
    return dict(CLASS_PRIORS.get(car_class or "", CLASS_PRIOR_DEFAULT))


def params_from(geom: dict | None, dyn: dict | None, car_class: str | None, dims: dict | None,
                s_front: float | None = None, signs: dict | None = None) -> dict:
    """The car parameters with a source per value (identified | measured |
    class_prior | class_prior_default | car_models | car_fit | assumed).
    signs: measure_signs(laps), used for yaw_sign / steer_sign whatever the
    geometry fit gave. WHY s_front as the a / b split of the wheelbase
    fallback: the ideal-lap CarModel's static front share is b / L by
    definition of a static weight split."""
    pr = class_prior(car_class)
    pr_src = "class_prior" if (car_class or "") in CLASS_PRIORS else "class_prior_default"
    out, src = {}, {}
    if geom and geom.get("ok"):
        for k in ("a", "b", "steer_gain", "steer_sign", "yaw_sign"):
            out[k], src[k] = geom[k], "identified"
    else:
        wb = float((dims or {}).get("wheelbase", 2.7))
        sf = 0.45 if s_front is None else float(s_front)
        out["a"], out["b"] = (1.0 - sf) * wb, sf * wb
        src["a"] = src["b"] = "car_models"
        out["steer_gain"], src["steer_gain"] = None, "unknown"
        out["steer_sign"], out["yaw_sign"] = 1.0, 1.0
        src["steer_sign"] = src["yaw_sign"] = "assumed"
    for k in ("yaw_sign", "steer_sign"):
        if signs and signs.get(k) is not None:
            out[k], src[k] = float(signs[k]), "measured"
    if dyn:
        out["m"], src["m"] = dyn["m"], "identified"
        out["h"], src["h"] = dyn["h"], "identified"
        out["izz"], src["izz"] = dyn["izz"], "identified"
        out["downforce_k"], src["downforce_k"] = dyn["downforce_k"], "identified"
    else:
        out["m"], src["m"] = pr["m"], pr_src
        out["h"], src["h"] = pr["h"], pr_src
        out["izz"], src["izz"] = IZZ_RATIO_PRIOR * pr["m"] * out["a"] * out["b"], pr_src
        out["downforce_k"], src["downforce_k"] = None, "car_fit"   # the CarModel's load model carries it
    out["wheelbase"] = out["a"] + out["b"]
    out["izz_over_m"] = out["izz"] / out["m"]
    out["source"] = src
    return out


def car_params(path, store, laps=None) -> dict:
    """Per file: identified where possible, else class priors (U2). `laps`:
    the file's qualifying laps already loaded with ensure_channels() (else
    loaded here through optimal_line_file.file_laps)."""
    from . import optimal_line_file as OF
    from .car_identity import identify_car
    from .track_limits import class_dims, load_car_models
    path = Path(path)
    if laps is None:
        ensure_channels()
        _, laps = OF.file_laps(path)
    if not laps:
        raise OF.FileRefused("no qualifying lap")
    ident = identify_car(dict(laps[0].meta), laps[0].car_name)
    _, dims, dsrc = class_dims(load_car_models(), ident.car_class)
    car, _info, _why = OF._car(store, path)
    geom = identify_geometry(laps)
    tw = 0.5 * (float(dims["track_front"]) + float(dims["track_rear"])) if dims else None
    dyn = identify_mass_inertia(laps, geom, tw)
    signs = measure_signs(laps)
    out = params_from(geom, dyn, ident.car_class, dims, None if car is None else car.s_front, signs=signs)
    out.update(car_class=ident.car_class, car_model=ident.model, geometry_fit=geom, dynamics_fit=dyn,
               dims_source=dsrc, signs=signs)
    return out
