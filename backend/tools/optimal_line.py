"""
Optimal line tool (design docs/superpowers/specs/2026-12-04-optimal-line-design.md).

    python -I backend/tools/optimal_line.py --validate                 # every track with recordings
    python -I backend/tools/optimal_line.py --validate --track fuji    # one track (catalog slug)

--validate runs the geometry gates on the recordings (opened read-only) against the built
data/track_reference/<slug>.corridor.json and .topography.json (BUILD_TRACK_REFERENCE.ps1):
  V-C1  each qualifying lap's positions rebuilt from the corridor as world_at(Lap Dist, lat):
        per track median RMS <= 0.5 m and p95 <= 1.5 m over the laps.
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
    vc1_rms, rows = [], []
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
            # the scoring updates placed in their windows against the
            # corridor, as the corridor itself was built (track_corridor,
            # "Scoring timing"); clipped = share where the window bound it
            clipped = None
            if upd is not None and (cor.get("timing") or {}).get("retimed"):
                d = tcor.update_lags(lap, upd, cor, sign)
                if d is not None:
                    clipped = tcor.retime_lap(lap, upd, d, 0.0)
            sm = tcor.corridor_samples(lap, sign)
            rms = lv.vc1_lap_rms(cor, sm)
            if not legacy:
                vc1_rms.append(rms)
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
            r.update(file=f.name, lap=int(lap.lap_number), vc1=rms, heights=topo is not None, legacy=legacy,
                     clipped=clipped, pl_rms=pl["lat_rms"], pl_bias=pl["lat_bias"],
                     pl_ok=bool(pl.get("pass_lat")))
            rows.append(r)
    vc1 = lv.track_vc1(vc1_rms)
    print(f"{slug}: V-C1 laps={vc1['laps']} median={_f(vc1['median'])} m p95={_f(vc1['p95'])} m  "
          f"{'PASS' if vc1['pass'] else 'FAIL'}")
    for r in rows:
        print(f"  {r['file'][:70]:70s} L{r['lap']:<3d} vc1={_f(r['vc1'], '{:.2f}')} "
              f"lat_rms={_f(r['lat_rms'])} bias={_f(r['lat_bias'], '{:+.3f}')} "
              f"vert_rms={_f(r['vert_rms'])}{'' if r['heights'] else ' (flat: no heights)'} "
              f"[PL lat_rms={_f(r['pl_rms'])} bias={_f(r['pl_bias'], '{:+.3f}')}] "
              f"{'' if r['clipped'] is None else 'clip=%.0f%% ' % (100 * r['clipped'])}"
              f"{'slide=%.1fs ' % (r['slide_samples'] / 100.0) if r.get('slide_samples') else ''}"
              f"{'PASS' if r['ok'] else 'FAIL'}{' (legacy clock, not counted)' if r['legacy'] else ''}")
    nleg = sum(r["legacy"] for r in rows)
    rows = [r for r in rows if not r["legacy"]]
    npass = sum(r["ok"] for r in rows)
    print(f"{slug}: V-G {npass}/{len(rows)} laps pass  "
          f"(lat {sum(bool(r.get('pass_lat')) for r in rows)}/{len(rows)}, "
          f"vert {sum(r.get('pass_vert') is not False for r in rows)}/{len(rows)}; "
          f"with Path Lateral as n: lat {sum(r['pl_ok'] for r in rows)}/{len(rows)})"
          f"{f'; {nleg} legacy-clock laps not counted' if nleg else ''}", flush=True)
    return {"slug": slug, "vc1": vc1, "laps": rows, "legacy": nleg}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validate", action="store_true", help="V-C1 and V-G on the recordings")
    ap.add_argument("--track", help="catalog slug (e.g. fuji); default: every track with recordings")
    ap.add_argument("--sessions", default=str(REPO / "data" / "sessions"))
    ap.add_argument("--reference", default=str(REPO / "data" / "reference_laps"),
                    help="kept laps folder, used once like the topography; \"\" = off")
    a = ap.parse_args()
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
        print(f"  {s['slug']:13s} V-C1 {'PASS' if v['pass'] else 'FAIL'} (median {_f(v['median'], '{:.2f}')} "
              f"p95 {_f(v['p95'], '{:.2f}')} m, {v['laps']} laps)  V-G {sum(r['ok'] for r in laps)}/{len(laps)} pass"
              f"  (Path Lateral n: lat {sum(r['pl_ok'] for r in laps)}/{len(laps)})"
              f"{'  +%d legacy-clock laps not counted' % s['legacy'] if s.get('legacy') else ''}")
    print(f"({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
