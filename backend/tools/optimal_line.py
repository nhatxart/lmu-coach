"""
Optimal line tool (design docs/superpowers/specs/2026-12-04-optimal-line-design.md).

    python -I backend/tools/optimal_line.py --validate                 # every track with recordings
    python -I backend/tools/optimal_line.py --validate --track fuji    # one track (catalog slug)
    python -I backend/tools/optimal_line.py --file <recording>         # one file's optimal line -> cache
    python -I backend/tools/optimal_line.py --all [--track cota]       # every file with a fit and a corridor
    python -I backend/tools/optimal_line.py --report [--file <rec>]    # best lap vs the line, gate V-T5
    python -I backend/tools/optimal_line.py --stage2-check --file <rec> [--laps 1,2] [--track-only] [--n-sigma 0.01]   # stage 2: V-D1 (casadi)
    python -I backend/tools/optimal_line.py --stage2-corners --file <rec> [--windows n:s0:s1,...]  # stage 2 corners

--stage2-check / --stage2-corners (stage-2 spec 2026-12-11, U1): identification
(with sources), slip / body-slip / R11 / R12 envelopes, then V-D1 per
qualifying lap (tracking + free speed on the lap's line, 600 m windows), or
the stage-2 free optimum per corner window against the stage-1 cache and the
laps. Need casadi (OPTIMAL_LINE.ps1 adds it); nothing is cached.

--file / --all (spec §11 R2, R4, R9): one optimal line per recording with the
file's own car fit, starts A (minimum curvature) and B (its best qualifying
lap), then every qualifying lap as an extra start when it beats the line;
written to <grip_profiles>/optimal_line/<stem>_<fit>_v<N>.json. Each file
takes up to its budget, max(900 s, 162 s per km of layout) plus a short R4
pass: ~15 min for tracks up to 5.5 km, ~37 min on Le Mans. --all over ~60
recordings therefore takes a day or more; run it overnight (fresh caches
are skipped, so it can be stopped and restarted).
--report: per cached file the best qualifying lap's T_d, T_opt, line gain and
its range over the converged starts, T_est = lap time - gain, the public
reference (car best, else class), % and band, the share of the line on
unknown / unstable edges; V-T5 fails when any T_est is below reference x 0.995.

--validate runs the geometry gates on the recordings (opened read-only) against the built
data/track_reference/<slug>.corridor.json and .topography.json (BUILD_TRACK_REFERENCE.ps1):
  V-C1  each qualifying lap's positions rebuilt from the corridor as world_at(Lap Dist, lat):
        per track median RMS <= 0.5 m and p95 <= 1.5 m over the laps. The gate uses Lap Dist /
        Path Lateral retimed against the 100 Hz positions (track_corridor "Scoring timing");
        printed beside it: V-C1 with the game's own timing (not retimed; a steady lag stays in
        it) and the share of scoring updates whose window the retime shifted (capped count).
  V-G   each qualifying lap's own line through line_geometry, kinematic part
        ks v^2/g vs G Force Lat (0.3 s) and kv v^2/g vs G Force Vert (0.5 s) at v > 20 m/s:
        lateral RMS <= 0.10 g, |bias| <= 0.02 g, vertical RMS <= 0.10 g per lap.
        The line n is the lap's positions projected on the corridor (the gate); [PL ...] is
        the same lateral score with n = its Path Lateral (5 Hz), reported beside it.
        Left out: the 40 m either side of the start/finish line (the lap's line is not
        closed there; app/line_validate.WRAP_EXCLUDE_M) and slides (rear slip > 10 deg,
        shown as slide=<s>; G Force Lat is body-frame).
Files without Pos X / Path Lateral (LMU's own exports, recorder v1) are skipped with a reason.
"""
from __future__ import annotations

import argparse
import copy
import glob
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))

import numpy as np  # noqa: E402

from app import line_validate as lv  # noqa: E402
from app import track_corridor as tcor  # noqa: E402
from app import track_topography as tt  # noqa: E402
from app.ideal_state import qualifying_laps  # noqa: E402
from app.telemetry import load_telemetry_file  # noqa: E402
from app.track_catalog import CATALOG, find_entry  # noqa: E402


def recordings_by_slug(folder: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(folder, "*.duckdb"))):
        e = find_entry(os.path.basename(p).split("-")[0].replace("_", " "))
        if e:
            out[e["slug"]].append(p)
    return out


def _read_json(p: Path):
    import json
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _f(v, fmt="{:.3f}"):
    return "   -  " if v is None else fmt.format(v)


def _gps_time(path: Path):
    import duckdb
    try:
        con = duckdb.connect(str(path), read_only=True)
        try:
            return np.array(con.execute('SELECT value FROM "GPS Time" ORDER BY rowid').fetchall(),
                            float).ravel()
        finally:
            con.close()
    except Exception:                             # no table: not the legacy clock
        return np.zeros(0)


def validate_track(slug: str, files: list[Path], survey: dict) -> dict:
    cor_all = _read_json(tcor.corridor_path(slug))
    topo_all = _read_json(tt.topography_path(slug))
    if not cor_all:
        print(f"{slug}: no corridor file (run BUILD_TRACK_REFERENCE.ps1 --corridor-only)")
        return {"slug": slug, "vc1": None, "laps": []}
    vc1_rms, vc1_game, vc1_noshift, rows = [], [], [], []
    st: dict = {}                  # window shifts of the validate's own retime
    for f in files:
        try:
            laps = load_telemetry_file(f, grid_hz=tcor.CORRIDOR_GRID_HZ)
        except Exception as e:                    # one damaged file must not stop the track
            print(f"  {f.name}: skipped ({type(e).__name__}: {e})")
            continue
        if not laps or "Pos X" not in laps[0].channels or "Path Lateral" not in laps[0].channels:
            print(f"  {f.name}: skipped (no Pos X / Path Lateral: LMU export or recorder v1)")
            continue
        legacy = lv.clock_quantised(_gps_time(f))
        if legacy:
            print(f"  {f.name}: legacy 5 Hz clock (GPS Time mostly repeats): laps shown, not counted")
        pit = tt._read_pit_laps(f)
        sv = survey.get(f.name, set())
        skip = set(pit or set()) | (set() if sv is None else set(sv))
        qual = [] if sv is None and f.name in survey else qualifying_laps(laps, skip)
        try:
            upd = tcor.scoring_updates(f)
        except Exception as e:
            print(f"  {f.name}: scoring rows unreadable, Lap Dist not retimed ({type(e).__name__}: {e})")
            upd = None
        for lap in qual:
            length = tt._lap_length_m(lap)
            cor = tt.pick_layout(cor_all, length)
            if cor is None:
                print(f"  {f.name} L{lap.lap_number}: no corridor layout for {length:.0f} m")
                continue
            topo = tt.pick_layout(topo_all, length) if topo_all else None
            if topo is not None and not topo.get("has_heights"):
                topo = None               # paint only: flat (heights unknown)
            sign = int(cor["lateral_sign"]["value"])
            # V-C1 with the game's own timing (Lap Dist / Path Lateral as
            # loaded), BEFORE the retime: after it a steady lag is absorbed
            # and V-C1 measures mostly the cross-track error (review 12/6)
            rms_game = lv.vc1_lap_rms(cor, tcor.corridor_samples(lap, sign))
            # the scoring updates placed in their windows against the
            # corridor, as the corridor itself was built (track_corridor,
            # "Scoring timing"); clipped = share where the window bound it
            clipped = None
            rms_noshift = rms_game
            if upd is not None and (cor.get("timing") or {}).get("retimed"):
                d = tcor.update_lags(lap, upd, cor, sign)
                if d is not None:
                    # the same retime with the window shift off, on a copy
                    lap0 = copy.copy(lap)
                    lap0.channels = dict(lap.channels)
                    tcor.retime_lap(lap0, upd, d, 0.0, allow_shift=False)
                    rms_noshift = lv.vc1_lap_rms(cor, tcor.corridor_samples(lap0, sign))
                    clipped = tcor.retime_lap(lap, upd, d, 0.0,
                                              stats=None if legacy else st)
            sm = tcor.corridor_samples(lap, sign)
            rms = lv.vc1_lap_rms(cor, sm)
            if not legacy:
                vc1_rms.append(rms)
                vc1_game.append(rms_game)
                vc1_noshift.append(rms_noshift)
            ch = lap.channels
            gz = ch.get("G Force Vert")
            args = (cor, topo, lap.time_s, np.asarray(ch["Ground Speed"], float) / 3.6,
                    lap.lap_dist_raw, sign * np.asarray(ch["Path Lateral"], float),
                    ch.get("G Force Lat"), gz,
                    [ch[k] for k in ("Slip Angle RL", "Slip Angle RR") if k in ch] or None)
            # the gate: n from the positions; beside it n from Path Lateral
            # (line_validate module doc)
            r = lv.vg_lap(*args, xz=(ch["Pos X"], ch["Pos Z"]))
            pl = lv.vg_lap(*args)
            r.update(file=f.name, lap=int(lap.lap_number), vc1=rms, vc1_game=rms_game, heights=topo is not None, legacy=legacy,
                     clipped=clipped, pl_rms=pl["lat_rms"], pl_bias=pl["lat_bias"],
                     pl_ok=bool(pl.get("pass_lat")))
            rows.append(r)
    vc1 = lv.track_vc1(vc1_rms)
    vg = lv.track_vc1(vc1_game)
    vn = lv.track_vc1(vc1_noshift)
    sh = tcor.shift_summary(st)
    print(f"{slug}: V-C1 laps={vc1['laps']} median={_f(vc1['median'])} m p95={_f(vc1['p95'])} m  "
          f"{'PASS' if vc1['pass'] else 'FAIL'}")
    print(f"{slug}: V-C1 with the game's own timing (not retimed): median={_f(vg['median'])} m "
          f"p95={_f(vg['p95'])} m {'PASS' if vg['pass'] else 'FAIL'}; retime window shifted on "
          f"{100 * sh['shifted_share']:.1f} % of {st.get('updates', 0)} updates "
          f"(|shift| median {sh['shift_median_s']:.3f} s, max {sh['shift_max_s']:.3f} s, capped {sh['capped']}); "
          f"retimed without the shift: median={_f(vn['median'])} m p95={_f(vn['p95'])} m "
          f"{'PASS' if vn['pass'] else 'FAIL'}")
    for r in rows:
        print(f"  {r['file'][:70]:70s} L{r['lap']:<3d} vc1={_f(r['vc1'], '{:.2f}')} "
              f"(game {_f(r['vc1_game'], '{:.2f}')}) "
              f"lat_rms={_f(r['lat_rms'])} bias={_f(r['lat_bias'], '{:+.3f}')} "
              f"vert_rms={_f(r['vert_rms'])}{'' if r['heights'] else ' (flat: no heights)'} "
              f"[PL lat_rms={_f(r['pl_rms'])} bias={_f(r['pl_bias'], '{:+.3f}')}] "
              f"{'' if r['clipped'] is None else 'clip=%.0f%% ' % (100 * r['clipped'])}"
              f"{'slide=%.1fs ' % (r['slide_samples'] / 100.0) if r.get('slide_samples') else ''}"
              f"wrap={r.get('wrap_samples', 0) / 100.0:.1f}s "
              f"{'PASS' if r['ok'] else 'FAIL'}{' (legacy clock, not counted)' if r['legacy'] else ''}")
    nleg = sum(r["legacy"] for r in rows)
    rows = [r for r in rows if not r["legacy"]]
    npass = sum(r["ok"] for r in rows)
    print(f"{slug}: V-G {npass}/{len(rows)} laps pass  "
          f"(lat {sum(bool(r.get('pass_lat')) for r in rows)}/{len(rows)}, "
          f"vert {sum(r.get('pass_vert') is not False for r in rows)}/{len(rows)}; "
          f"with Path Lateral as n: lat {sum(r['pl_ok'] for r in rows)}/{len(rows)})"
          f"{f'; {nleg} legacy-clock laps not counted' if nleg else ''}", flush=True)
    return {"slug": slug, "vc1": vc1, "vc1_game": vg, "vc1_noshift": vn, "shift": sh, "laps": rows, "legacy": nleg}


def _store(a):
    # ideal_store.store_for, as the app (main._ideal_store): PREVIOUSLY
    # default_store, whose tyre-v3 peaks came from grip_profile.PROFILES_DIR
    # (C:\data\... on the host) instead of --profiles-dir, so the car-fit
    # fingerprint, and the cache name, differed from the app's (12/12/2026)
    from app.ideal_store import store_for
    return store_for(a.sessions, a.reference or None, a.profiles_dir)


def _files(a) -> list[Path]:
    if a.file:
        p = Path(a.file)
        if not p.exists():
            p = Path(a.sessions) / a.file
        return [p]
    return [Path(p) for p in sorted(glob.glob(os.path.join(a.sessions, "*.duckdb")))]


def run_files(a) -> int:
    """--file / --all: the optimal line of each recording into the cache."""
    from app import optimal_line_file as OF
    store = _store(a)
    files = _files(a)
    if a.track:
        files = [f for f in files if f in {Path(p) for p in recordings_by_slug(a.sessions).get(a.track, [])}]
    bad = 0
    for f in files:
        if not a.force and OF.load_cached(f, store, profiles_dir=a.profiles_dir) is not None:
            print(f"{f.name}: cached (fresh), skipped; --force to rerun")
            continue
        t0 = time.time()
        try:
            r = OF.run_file(f, store, log=print, budget_s=a.budget, workers=a.workers,
                            profiles_dir=a.profiles_dir)
        except OF.FileRefused as e:
            print(f"{f.name}: refused ({e})")
            continue
        if not r["v_t1"]["ok"]:
            bad += 1
        print(f"{f.name}: T_opt {r['time_s']:.3f} s, range {r['time_range_s']}, "
              f"{'converged' if r['converged'] else 'NOT converged'}, V-T1 {'ok' if r['v_t1']['ok'] else 'FAILED ' + str(r['v_t1']['violations'])}, "
              f"extra starts {r['extra_starts']}, {time.time() - t0:.0f} s", flush=True)
    return 1 if bad else 0


def report(a) -> int:
    """--report: per file with a fresh cache, the best qualifying lap against
    the optimal line (T_d, T_opt, line gain and range, T_est, the public
    reference, % and band, edge-limited share) and gate V-T5."""
    from app import ideal_lap as IL
    from app import optimal_line_file as OF
    store = _store(a)
    rows, v_t5 = [], []
    for f in _files(a):
        c = OF.load_cached(f, store, profiles_dir=a.profiles_dir)
        if c is None:
            if a.file:
                print(f"{f.name}: no fresh cache (run --file first)")
            continue
        car, info = store.car_for_lap(f, None)
        cor, _, topo, _ = OF.default_layouts(c["track"], c["layout_len_m"])
        bk = int(c["best_lap"])
        try:
            _, qual = OF.file_laps(f)
            lap = next(l for l in qual if int(l.lap_number) == bk)
            lines = OF.lap_lines(f, qual, cor)
            corners = OF.corner_windows(c["track"], IL._layout_name(f), c["layout_len_m"], cor, topo, lines[bk])
            inp = OF.compare_inputs(f, store, lap, cor) if getattr(a, "inputs", False) else None
            r = OF.compare(car, cor, topo, c, lines[bk], corners, lap_time_s=float(lap.lap_time_s),
                           fit_confidence=info.get("confidence"), inputs=inp)
        except Exception as e:                  # one file must not stop the report
            print(f"{f.name}: compare failed ({type(e).__name__}: {e})")
            continue
        o, p = r["optimal"], r["public"]
        rg = o["line_gain_range_s"]
        ref = "no public reference" if p is None else (
            f"ref {p['reference_s']:.3f} ({p['kind']}) T_est {p['pct_estimate']:.2f} % {p['band_estimate']}, "
            f"lap {p['pct_driven']:.2f} % {p['band_driven']}")
        if p is not None:
            v_t5.append((f.name, r["public_check"] != "faster_than_public_best"))
        print(f"{f.name}\n  L{bk} {lap.lap_time_s:.3f} s  T_d {r['driven']['time_model_s']:.3f}  "
              f"T_opt {o['time_model_s']:.3f}  gain {o['line_gain_s']:.3f} s "
              f"[{'-' if rg is None else '%.3f..%.3f' % tuple(rg)}]{' (within uncertainty)' if o['within_uncertainty'] else ''}  "
              f"T_est {r['t_est_s']:.3f}  {ref}\n  converged {c['converged']}  edge-limited "
              f"{100 * r['edge_limited_share']:.1f} %  driven-width-limited {100 * r['driven_limited_share']:.1f} %  "
              f"cap binds {'-' if not r.get('cap_binding_share') else '%.1f %% (yours %.1f %%)' % (100 * r['cap_binding_share']['optimal'], 100 * r['cap_binding_share']['driven'])}  "
              f"yaw binds {'-' if not r.get('yaw_binding_share') else '%.1f %% (yours %.1f %%)' % (100 * r['yaw_binding_share']['optimal'], 100 * r['yaw_binding_share']['driven'])}  clipped {100 * r['clipped_share']:.1f} %  confidence "
              f"{r['confidence']}  V-T1 {'ok' if c['v_t1']['ok'] else 'FAILED'}  run {c['elapsed_s']:.0f} s")
        e = r["edit"]
        dT = lambda x: "refused" if x is None else f"{x:+.4f} s"            # noqa: E731
        print(f"  driven-line edits (L{bk}): close step {e['close_step_m']:+.3f} m over {e['close_blend_m']:.0f} m, "
              f"push max {e['push_max_m']:.3f} m (on rows already inside {e['push_inside_max_m']:.3f} m), "
              f"dT_edit {dT(e['dT_edit_s'])}")
        le = c.get("laps_edit") or {}
        if le:
            known = [(k, v["dT_edit_s"]) for k, v in le.items() if v["dT_edit_s"] is not None]
            worst = max(known, key=lambda kv: abs(kv[1])) if known else None
            print(f"  all laps: max |dT_edit| {'-' if worst is None else '%.4f s (L%s)' % (abs(worst[1]), worst[0])}, "
                  f"max close step {max(abs(v['close_step_m']) for v in le.values()):.3f} m, "
                  f"max push {max(v['push_max_m'] for v in le.values()):.3f} m, "
                  f"refused {sum(v['dT_edit_s'] is None for v in le.values())}")
        env = c.get("grip_envelope")
        if env:
            print("  grip envelope (R11, p99.5 |G lat|, km/h:g): " + " ".join(
                f"{v:.0f}:{g:.2f}" for v, g in zip(env["v_kmh"], env["g"])))
        ya = c.get("yaw_envelope")
        if ya:
            print("  yaw-accel envelope (R12, p99.5 |Yaw Accel|, km/h:rad/s^2): " + " ".join(
                f"{v:.0f}:{g:.2f}" for v, g in zip(ya["v_kmh"], ya["g"])))
        top = sorted(r["corners"], key=lambda x: -x["gain_s"])[:3]
        print("  largest corner gains: " + ", ".join(
            f"{x['name']} {x['gain_s']:+.3f} s{' (within spread)' if x['within_uncertainty'] else ''}" for x in top))
        for n_ in r["notes"]:
            print(f"  note: {n_}")
        b = r.get("inputs")
        if b is not None:
            print(f"  inputs on the optimal line: {b['status']}{'' if not b['reason'] else ' (' + b['reason'] + ')'}, "
                  f"checked on your lap {bool((b.get('reproduce') or {}).get('checked'))}, "
                  f"places in {b.get('lap_dist_frame') or 'corridor'} s")
            fm = lambda d, k, nd=0: "-" if not d or d.get(k) is None else f"{d[k]:.{nd}f}"   # noqa: E731
            for cr in b.get("corners") or []:
                bp, ton, ft = cr.get("brake_point_m"), cr.get("throttle_on"), cr.get("full_throttle")
                print(f"    {cr['name']:<22} brake pt opt {fm(bp, 'ideal')} you {fm(bp, 'you')} m  "
                      f"thr on opt {fm(ton, 'ideal_m')} you {fm(ton, 'you_m')} m  "
                      f"full thr opt {fm(ft, 'ideal_m')} you {fm(ft, 'you_m')} m  "
                      f"gain {'-' if cr.get('gain_s') is None else '%+.3f s' % cr['gain_s']}")
        rows.append(r)
    ok = all(v for _, v in v_t5)
    print(f"\nV-T5 (no T_est below the public reference x 0.995): {'PASS' if ok else 'FAIL'} "
          f"({sum(v for _, v in v_t5)}/{len(v_t5)} files with a reference; {len(rows) - len(v_t5)} without)")
    for name, v in v_t5:
        if not v:
            print(f"  FAIL {name}")
    return 0 if ok else 1


def stage2_check(a) -> int:
    """--stage2-check (stage-2 spec 2026-12-11 §5 V-D1): identification with
    sources, envelopes, then V-D1 per qualifying lap. Needs casadi (the PS1
    wrapper adds --with casadi)."""
    from app import optimal_line_s2check as S2
    store = _store(a)
    bad = 0
    for f in _files(a):
        t0 = time.time()
        try:
            S = S2.setup(f, store, a.profiles_dir)
        except Exception as e:                       # one file must not stop the others
            print(f"{f.name}: refused ({type(e).__name__}: {e})")
            continue
        print(f"\n{f.name}")
        for line in S2.describe_setup(S):
            print("  " + line)
        want = {int(x) for x in a.laps.split(",")} if a.laps else None
        rows = []
        print("  V-D1 (yaw <= 0.03 rad/s, lat <= 0.10 g, each limit binds <= 2 %, free_on_line <= lap; steering reported):")
        if a.track_only:
            print("  --track-only: tracking solves and yaw diagnostics only (free_on_line not run, not a V-D1 verdict)")
        for lap in S["qual"]:
            if want and int(lap.lap_number) not in want:
                continue
            r = S2.vd1_lap(S, lap, free=not a.track_only, n_sigma=a.n_sigma)
            rows.append(r)
            print(S2.fmt_row(r), flush=True)
            print(S2.fmt_yaw_diag(r), flush=True)
        ok = [r for r in rows if r.get("ok")]
        acc = sum(r.get("track_acceptable", 0) + r.get("free_acceptable", 0) for r in rows if "error" not in r)
        print(f"  V-D1 {f.name[:60]}: {len(ok)}/{len(rows)} laps pass ({time.time() - t0:.0f} s); "
              f"{acc} window solve(s) only at IPOPT's acceptable level")
        bad += len(rows) - len(ok)
    return 1 if bad else 0


def stage2_corners(a) -> int:
    """--stage2-corners: per window the stage-2 free optimum vs the stage-1
    optimum (the file's cache) vs the laps: corner time, min speed, tightest
    20 m radius."""
    from app import optimal_line_s2check as S2
    store = _store(a)
    wins = []
    for w in a.windows.split(","):
        nm, s0, s1 = w.split(":")
        wins.append((nm, float(s0), float(s1)))
    for f in _files(a):
        S = S2.setup(f, store, a.profiles_dir)
        rows = S2.corner_compare(S, wins, a.profiles_dir)
        print(f"\n{f.name}: corner windows (stage-2 windows: same entry speed, exit reward {S2.OC.EXIT_REWARD_M:.0f} m)")
        for r in rows:
            print(f" {r['name']} s {r['s0']:.0f}-{r['s1']:.0f}")
            fm = lambda d: (f"time {d['time']:.3f} s  vmin {d['vmin_kmh']:.1f} km/h  R20 {d['R20']:.1f} m  "   # noqa: E731
                            f"v_exit {d['v_exit_kmh']:.1f}  J {d['J']:.3f}")
            o = r["s1_opt"]
            print(f"   stage-1 optimum (stage-1 model)   {fm(o)}")
            for key, lbl in (("s2_free", "stage-2 free optimum            "), ("s2_on_s1", "stage-2 on the stage-1 line     ")):
                d = r[key]
                print(f"   {lbl}  {fm(d)}  [{d['status']}, {d['iters']} it, {d['secs']} s, beta max {d['beta_max_deg']:.1f}, "
                      f"alpha max {d['alpha_max_deg'][0]:.1f}/{d['alpha_max_deg'][1]:.1f} deg, bind "
                      + " ".join(f"{k} {100 * v:.0f}%" for k, v in d["bind"].items() if v > 0) + "]")
            for k, lp in sorted(r["laps"].items()):
                s2d = lp["s2"]
                s1t = "-" if lp.get("s1_time") is None else f"{lp['s1_time']:.3f}"
                rt = "-" if lp["rec_time"] is None else f"{lp['rec_time']:.3f}"
                print(f"   L{k:<3d} recorded time {rt} s vmin {lp['rec_vmin_kmh']:.1f} R20 {lp['R20']:.1f} m | stage-1 on line {s1t} s"
                      f" | stage-2 on line {s2d['time']:.3f} s vmin {s2d['vmin_kmh']:.1f} [{s2d['status']}]")
            ok_laps = [lp for lp in r["laps"].values() if lp["s2"]["ok"]]
            if r["s2_free"]["status"] != "Solve_Succeeded":
                # the gain is measured against the free optimum: not certified when it is not solved
                print(f"   WARNING: stage-2 free optimum {r['s2_free']['status']}: the gain below is "
                      f"{'NOT certified' if not r['s2_free']['ok'] else 'from an acceptable-level solve'}")
            if ok_laps:
                best2 = min(lp["s2"]["time"] for lp in ok_laps)
                best1 = min(lp["s1_time"] for lp in r["laps"].values() if lp.get("s1_time") is not None)
                print(f"   gain over the best lap line: stage 2 {best2 - r['s2_free']['time']:+.3f} s, "
                      f"stage 1 {best1 - r['s1_opt']['time']:+.3f} s; laps R20 "
                      f"{min(lp['R20'] for lp in r['laps'].values()):.0f}-{max(lp['R20'] for lp in r['laps'].values()):.0f} m")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage2-corners", action="store_true", help="stage 2: free optimum per corner window vs the "
                    "stage-1 optimum and the laps (needs casadi and the file's stage-1 cache)")
    ap.add_argument("--windows", default="T5:650:1150,T6-7:1250:1750,T10:1800:2400",
                    help="with --stage2-corners: name:s0:s1,... in corridor s (default: Road Atlanta T5, T6-7, T10)")
    ap.add_argument("--stage2-check", action="store_true", help="stage 2: identification, envelopes, V-D1 "
                    "per qualifying lap (needs casadi; OPTIMAL_LINE.ps1 adds it)")
    ap.add_argument("--laps", help="with --stage2-check: only these lap numbers (comma separated)")
    ap.add_argument("--track-only", action="store_true", help="with --stage2-check: tracking solves and yaw "
                    "diagnostics only (no free_on_line; not a V-D1 verdict)")
    ap.add_argument("--n-sigma", type=float, help="with --stage2-check: the soft line's sigma in m (default 0.05; "
                    "0 = the CG pinned on the measured line)")
    ap.add_argument("--validate", action="store_true", help="V-C1 and V-G on the recordings")
    ap.add_argument("--file", help="one recording (name in --sessions or a path): its optimal line")
    ap.add_argument("--all", action="store_true", help="every recording with a car fit and a corridor "
                    "(fresh caches skipped). Expect hours: ~15 min per file up to 5.5 km, ~37 min on Le Mans")
    ap.add_argument("--report", action="store_true", help="best lap vs the optimal line per cached file, V-T5")
    ap.add_argument("--inputs", action="store_true", help="with --report: the inputs on the optimal line "
                    "(Task 8), corner events next to yours")
    ap.add_argument("--force", action="store_true", help="rerun even when the cache is fresh")
    ap.add_argument("--budget", type=float, help="seconds per file (default max(900, 162 per km), spec R9)")
    ap.add_argument("--workers", type=int, help="processes (default all cores but two, <= 14)")
    ap.add_argument("--track", help="catalog slug (e.g. fuji); default: every track with recordings")
    ap.add_argument("--sessions", default=str(REPO / "data" / "sessions"))
    # PREVIOUSLY the profiles folder was grip_profile.PROFILES_DIR ("/data/grip_profiles",
    # the container's mount): on the Windows host that is C:\data\grip_profiles, so the
    # caches landed outside the repo where the backend (GRIP_PROFILES_PATH, default
    # ./data/grip_profiles) never sees them. Fix: the repo's folder, as ingest_sessions.
    ap.add_argument("--profiles-dir", type=Path, default=REPO / "data" / "grip_profiles",
                    help="grip profiles folder (ideal_lap fits, optimal_line caches)")
    ap.add_argument("--reference", default=str(REPO / "data" / "reference_laps"),
                    help="kept laps folder, used once like the topography; \"\" = off")
    a = ap.parse_args()
    if a.stage2_check:
        return stage2_check(a)
    if a.stage2_corners:
        return stage2_corners(a)
    if a.file or a.all:
        rc = run_files(a)
        return report(a) or rc if a.report else rc
    if a.report:
        return report(a)
    if not a.validate:
        ap.print_help()
        return 1
    recs = recordings_by_slug(a.sessions)
    kept = recordings_by_slug(a.reference) if a.reference else {}
    slugs = [e["slug"] for e in CATALOG if (not a.track or e["slug"] == a.track)]
    if a.track and not slugs:
        print(f"unknown track '{a.track}'")
        return 1
    survey = tcor.load_survey()
    t0 = time.time()
    summary = []
    for slug in slugs:
        files = tt.topography_files(recs.get(slug, []), kept.get(slug, []))
        if not files:
            continue
        summary.append(validate_track(slug, [Path(f) for f in files], survey))
    print("\nsummary")
    for s in summary:
        v, laps = s["vc1"], s["laps"]
        if v is None:
            print(f"  {s['slug']:13s} no corridor")
            continue
        g = s["vc1_game"]
        print(f"  {s['slug']:13s} V-C1 {'PASS' if v['pass'] else 'FAIL'} (median {_f(v['median'], '{:.2f}')} "
              f"p95 {_f(v['p95'], '{:.2f}')} m, {v['laps']} laps)  V-G {sum(r['ok'] for r in laps)}/{len(laps)} pass"
              f"  (Path Lateral n: lat {sum(r['pl_ok'] for r in laps)}/{len(laps)})"
              f"{'  +%d legacy-clock laps not counted' % s['legacy'] if s.get('legacy') else ''}")
        print(f"  {'':13s} V-C1 game timing {'PASS' if g['pass'] else 'FAIL'} (median {_f(g['median'], '{:.2f}')} "
              f"p95 {_f(g['p95'], '{:.2f}')} m)  no shift {'PASS' if s['vc1_noshift']['pass'] else 'FAIL'} "
              f"(median {_f(s['vc1_noshift']['median'], '{:.2f}')} p95 {_f(s['vc1_noshift']['p95'], '{:.2f}')} m)  window shifted {100 * s['shift']['shifted_share']:.1f} % "
              f"(capped {s['shift']['capped']})")
    print(f"({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
