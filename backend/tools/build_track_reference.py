"""
Build the track reference (corners, straights, names) for LMU tracks. No LLM involved.

    python -I backend/tools/build_track_reference.py                 # every catalog track, cache only
    python -I backend/tools/build_track_reference.py --track fuji    # one track (slug, see track_catalog.py)
    python -I backend/tools/build_track_reference.py --fetch         # download OpenStreetMap/Wikipedia first
                                                                     # for tracks not cached yet
    python -I backend/tools/build_track_reference.py --refetch       # download again even if cached
    python -I backend/tools/build_track_reference.py --details       # print every corner
    python -I backend/tools/build_track_reference.py --topography-only   # only height/banking/kerb grid
    python -I backend/tools/build_track_reference.py --no-topography     # no topography
    python -I backend/tools/build_track_reference.py --corridor-only     # only the track corridor
    python -I backend/tools/build_track_reference.py --no-corridor       # no corridor
    python -I backend/tools/build_track_reference.py --survey FILE.duckdb:2,3   # list survey laps, then build

When to run it: when LMU adds a track (add one entry to backend/app/track_catalog.py, record 10+
clean laps, then run with --fetch), or after recording more laps (the alignment improves).

What it does per track: reads the cached OSM data (downloads once with --fetch), builds the
closed loops, extracts corners on the true centerline, aligns them with your recorded laps
(sequence alignment, see backend/app/track_reference.py), adds LMU/track_db names, and writes
data/track_reference/<slug>.json. Outside services are only used by --fetch/--refetch;
the app itself never calls them. Recordings are opened read-only.

Topography (3D chase view): for every track with recordings it also writes
data/track_reference/<slug>.topography.json (ground height, banking, kerb/grass/gravel paint per
2 m of lap distance, per layout). Height needs recordings that carry pose channels (Pos Y,
orientation, Ride Height; recorder from 10/25/2026 on); older recordings give paint only.
--topography-only rebuilds just that file and leaves <slug>.json untouched.
Kept laps in --reference (default data/reference_laps, "" = off) feed the topography too, each
once: a kept lap whose original is still in --sessions is skipped (the original has it).

Corridor (optimal line): from the same files it also writes data/track_reference/<slug>.corridor.json
(centre path, track edges and usable width per 2 m, per layout; kerbs from the topography's paint)
and prints per layout:
    corridor: <slug> L=<m> both=<%> left_only=<%> right_only=<%> none=<%> unstable=<%> files=<n> survey=<n>
both/left_only/right_only/none = share of rows whose left/right edge was measured (Track Edge).
Survey laps: slow laps along the edges, listed in data/track_reference/survey_laps.json
(--survey FILE[:n,n], no laps = every lap; or by hand). They measure the edges and the topography
but are never used as driving: not in the corridor's driven extent, the ideal-lap car fits or
the input maps.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))

import numpy as np  # noqa: E402

from app import osm_source as osm_src  # noqa: E402
from app import track_corners as tc  # noqa: E402
from app import track_corridor as tcor  # noqa: E402
from app import track_reference as tr  # noqa: E402
from app import track_topography as tt  # noqa: E402
from app.track_catalog import CATALOG, find_entry  # noqa: E402
from app.track_centerline import loops_from_osm  # noqa: E402
from app.track_db import corner_index_for  # noqa: E402

SOURCES = REPO / "data" / "track_reference" / "sources"


def fetch(entry: dict, force: bool) -> dict | None:
    cached = osm_src.load_cached(SOURCES, entry["slug"])
    if cached and not force:
        if "circuits" not in cached:          # cache from before circuit relations were fetched
            try:
                lat, lon = cached["center"]
                cached["circuits"] = osm_src.fetch_circuits(lat, lon, cached.get("radius_m", osm_src.SEARCH_RADIUS_M))
                osm_src.save_cached(SOURCES, entry["slug"], cached)
            except osm_src.SourceError as e:
                print(f"   circuit relations not fetched: {e}")
        return cached
    try:
        lat, lon = entry.get("latlon") or osm_src.geocode(entry["query"])
        time.sleep(2)
        data = osm_src.fetch_osm(lat, lon, entry.get("radius_m", osm_src.SEARCH_RADIUS_M))
        time.sleep(2)
        data["wikipedia"] = osm_src.wikipedia_facts(entry["wiki"])
        data["query"] = entry["query"]
        osm_src.save_cached(SOURCES, entry["slug"], data)
        return data
    except osm_src.SourceError as e:
        print(f"   fetch failed: {e}")
        return cached


def recordings_by_slug(sessions: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(sessions, "*.duckdb"))):
        e = find_entry(os.path.basename(p).split("-")[0].replace("_", " "))
        if e:
            out[e["slug"]].append(p)
    return out


def build_one(entry: dict, files: list[str], do_fetch: bool, refetch: bool, details: bool) -> str:
    slug = entry["slug"]
    osm = fetch(entry, refetch) if (do_fetch or refetch or osm_src.load_cached(SOURCES, slug)) else None
    wiki = dict((osm or {}).get("wikipedia") or {})
    for k in ("turns", "length_m"):                       # official values the catalog supplies
        if not wiki.get(k) and entry.get(k):
            wiki[k] = entry[k]
    profs, used, kind = tc.gather_profiles(files, wiki.get("length_m"))
    if kind == "partial":
        profs = []                       # distances of unfinished laps do not start at the line
    rec_len = float(np.median([p["length_m"] for p in profs])) if profs else None
    det_all = None
    if profs:
        per_lap = [tc.detect_apexes(p) for p in profs]
        det_all = tc.consensus_corners(per_lap, [p["length_m"] for p in profs])
    db_points = tr.parse_track_db(corner_index_for(entry["registry"], "")) if entry.get("registry") else []
    sources = {"osm": "OpenStreetMap contributors (ODbL)" if osm else None, "wikipedia": wiki.get("title"),
               "lmu_track_db": bool(db_points), "recordings": [os.path.basename(f) for f in used]}

    loops, note = [], ""
    targets = [t for t in (wiki.get("length_m"), rec_len * 1.01 if rec_len else None) if t]
    if osm and targets:
        loops = loops_from_osm(osm, targets)[:4]
    if not loops:
        # no OpenStreetMap loop (or no OSM data): fall back to the recorded laps alone
        if det_all and len(profs) >= tr.MIN_LAPS_PROVISIONAL:
            layout = tr.build_recorded_layout(det_all, rec_len, len(profs), db_points, wiki)
            ref = {"schema": tr.SCHEMA, "slug": slug, "display_name": entry["registry"] or slug,
                   "built": __import__("datetime").date.today().isoformat(), "sources": sources,
                   "official": wiki, "layouts": [layout]}
            tr.save_reference(ref)
            return (f"{slug:12s} {layout['status']:11s} from recordings only (no OSM loop)  corners {len(layout['corners']):>2d} "
                    f"(official {wiki.get('turns', '?')})  laps {len(profs):>2d}"
                    + ("" if len(profs) >= tr.MIN_LAPS_VERIFIED else f"   needs {tr.MIN_LAPS_VERIFIED - len(profs)} more clean laps to verify")
                    + _details(layout, details))
        why = "no OpenStreetMap data (run with --fetch)" if not osm else (
            "no closed OSM loop of the right length" if targets else "no official length")
        return f"{slug:12s} nothing built: {why}, and fewer than {tr.MIN_LAPS_PROVISIONAL} clean recorded laps ({len(profs)})"

    per_layout = {}
    if det_all:
        for i, lp in enumerate(loops):
            if abs(lp.length_m - rec_len * 1.01) / lp.length_m < 0.05:
                per_layout[i] = (det_all, rec_len, len(profs))
    ref = tr.build_reference(slug, entry["registry"] or (osm or {}).get("query", slug), loops, per_layout, wiki,
                             db_points, sources)
    tr.save_reference(ref)
    best = max(ref["layouts"], key=lambda l: ({"verified": 2, "provisional": 1, "osm_only": 0}[l["status"]],
                                              -abs(l["length_m"] - (rec_len or l["length_m"]))))
    al = best.get("alignment") or {}
    return (f"{slug:12s} {best['status']:11s} layouts {len(ref['layouts'])}  corners {len(best['corners']):>2d} "
            f"(official {wiki.get('turns', '?')})  straights {len(best['straights'])}  laps {len(profs):>2d}"
            + (f"  matched {al['matched_pairs']}/{len(det_all)} det, pos err {al['median_position_error_m']} m, "
               f"scale {al['lap_scale']}" if al.get("matched_pairs") else "")
            + ("" if len(profs) >= tr.MIN_LAPS_VERIFIED else f"   needs {tr.MIN_LAPS_VERIFIED - len(profs)} more clean laps to verify")
            + _details(best, details))


def build_topography_for(entry: dict, files: list[str]) -> tuple[str, dict | None]:
    """Height / banking / kerb-paint grid of the track for the 3D chase view
    (app/track_topography.py), written next to the reference JSON.
    (report line, the built topography or None); the corridor takes its kerb
    paint from the latter."""
    slug = entry["slug"]
    topo = tt.build_topography([Path(f) for f in files], slug, entry["registry"] or slug)
    if topo is None:
        return f"topography: {slug} nothing built (no usable laps, heights or paint)", None
    tt.save_topography(topo)
    lays = topo["layouts"]
    best = max(lays, key=lambda l: l["coverage"])
    # out-/in-laps are left out of the fit (track_topography.build_topography)
    no_flag = sum(l["sources"].get("files_without_pit_flag", 0) for l in lays)
    return (f"topography: {slug} layouts={len(lays)} coverage={best['coverage']:.2f} "
            f"files={sum(l['sources']['files'] for l in lays)} "
            f"({sum(l['pose']['files_with_pose'] for l in lays)} with pose) "
            f"laps={sum(l['sources']['laps'] for l in lays)} "
            f"pit_laps_excluded={sum(l['sources'].get('pit_laps_excluded', 0) for l in lays)}"
            + (f" (no In Pits table in {no_flag} files: their laps all kept)" if no_flag else "")
            + ("" if any(l["has_heights"] for l in lays) else "  paint only (no pose recordings yet)")), topo


def parse_survey_arg(arg: str) -> tuple[str, list[int] | None]:
    """'<file>[:n,n]' -> (file name, lap numbers or None = every lap). A path
    is reduced to its name (the list holds names, like the session index).
    WHY rsplit and a digits-only tail: a Windows path has a ':' after the drive
    letter, which is not a lap list."""
    name = lambda s: re.split(r"[\\/]", s)[-1]                     # noqa: E731  (either separator)
    head, sep, tail = arg.rpartition(":")
    if sep and head and not (len(head) == 1 and tail.startswith(("\\", "/"))):
        try:
            laps = [int(x) for x in tail.split(",") if x.strip()]
        except ValueError:
            raise ValueError(f"--survey {arg!r}: laps must be numbers, e.g. file.duckdb:2,3") from None
        if not laps:
            raise ValueError(f"--survey {arg!r}: no lap after ':'")
        return name(head), laps
    return name(arg), None


def corridor_line(slug: str, lay: dict) -> str:
    """The coverage report of one corridor layout (spec §6 P0)."""
    cov = lay["coverage"]
    pct = lambda v: f"{100.0 * float(v):.1f}%"                       # noqa: E731
    unst = lay.get("unstable") or []
    src = lay.get("sources") or {}
    return (f"corridor: {slug} L={float(lay['length_m']):.0f} both={pct(cov['both'])} "
            f"left_only={pct(cov['left_only'])} right_only={pct(cov['right_only'])} "
            f"none={pct(cov['none'])} unstable={pct(sum(map(bool, unst)) / len(unst) if unst else 0)} "
            f"files={src.get('files', 0)} survey={src.get('survey_files', 0)}")


def build_corridor_for(entry: dict, files: list[str], survey: dict, topography: dict | None) -> str:
    """Track corridor per layout (app/track_corridor.py) from the same files as
    the topography; `topography` None reads <slug>.topography.json if present."""
    slug = entry["slug"]
    c = tcor.build_corridor([Path(f) for f in files], slug, entry["registry"] or slug, survey, topography)
    if c is None:
        return f"corridor: {slug} nothing built (no layout passed; see the lines above)"
    tcor.save_corridor(c)
    return "\n".join(corridor_line(slug, lay) for lay in c["layouts"])


def _details(layout: dict, details: bool) -> str:
    if not details:
        return ""
    lines = [""]
    for c in layout["corners"]:
        lm = c.get("lmu_apex_m")
        lines.append(f"      {c['order']:>2d} {c['display']:34s} {c['direction']:5s} {c['heading_deg']:>4d} deg R{c['radius_m']:>4d} "
                     f"lap {('%7.0f' % lm) if lm is not None else '      -'} m  {c['kind']}{'' if c.get('matched') else ' (unmatched)'}")
    for s in layout["straights"]:
        lines.append(f"      straight: {s['name']} {s['start_m']:.0f}-{s['end_m']:.0f} m")
    return "\n".join(lines)

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", help="catalog slug (e.g. fuji, cota, sarthe); default: all")
    ap.add_argument("--fetch", action="store_true", help="download OSM/Wikipedia for tracks not cached yet")
    ap.add_argument("--refetch", action="store_true", help="download again even if cached")
    ap.add_argument("--details", action="store_true")
    ap.add_argument("--topography-only", action="store_true",
                    help="only (re)build <slug>.topography.json from the recordings; skip OSM/corner "
                         "and corridor work")
    ap.add_argument("--no-topography", action="store_true", help="skip the topography build")
    ap.add_argument("--corridor-only", action="store_true",
                    help="only (re)build <slug>.corridor.json (kerbs from the saved topography); "
                         "skip OSM/corner and topography work")
    ap.add_argument("--no-corridor", action="store_true", help="skip the corridor build")
    ap.add_argument("--survey", action="append", default=[], metavar="FILE[:n,n]",
                    help="add a recording (every lap, or laps n,n) to data/track_reference/"
                         "survey_laps.json, then build; repeatable")
    ap.add_argument("--sessions", default=str(REPO / "data" / "sessions"))
    ap.add_argument("--reference", default=str(REPO / "data" / "reference_laps"),
                    help="the kept-laps folder (/data/reference_laps): its kept laps join the "
                         "topography input, once (not when the original is in --sessions); \"\" = off")
    a = ap.parse_args()
    if a.corridor_only and (a.topography_only or a.no_corridor):
        print("--corridor-only cannot be combined with --topography-only or --no-corridor")
        return 1
    for arg in a.survey:
        try:
            name, laps = parse_survey_arg(arg)
        except ValueError as ex:
            print(ex)
            return 1
        tcor.add_survey(name, laps)
        print(f"survey: {name} {'every lap' if laps is None else 'laps ' + ','.join(map(str, laps))} "
              f"added to {tcor.survey_path()}")
    survey = tcor.load_survey()
    recs = recordings_by_slug(a.sessions)
    # Kept laps (spec 4.3): a kept file's name starts with the same _safe(track)
    # as a recording, so recordings_by_slug groups it by track too. A missing
    # folder globs to nothing.
    kept = recordings_by_slug(a.reference) if a.reference else {}
    entries = [e for e in CATALOG if not a.track or e["slug"] == a.track]
    if not entries:
        print(f"unknown track '{a.track}'. Known: {', '.join(e['slug'] for e in CATALOG)}")
        return 1
    do_corners = not (a.topography_only or a.corridor_only)
    do_topo = not (a.no_topography or a.corridor_only)
    do_corridor = not (a.no_corridor or a.topography_only)
    for e in entries:
        if do_corners:
            try:
                print(build_one(e, recs.get(e["slug"], []), a.fetch, a.refetch, a.details), flush=True)
            except Exception as ex:                   # one bad track must not stop the rest
                print(f"{e['slug']:12s} FAILED: {type(ex).__name__}: {ex}", flush=True)
        # PREVIOUSLY only the sessions folder fed the topography, so a cleanout
        # of it lost the heights/paint its kept laps carry. Fix: kept laps join,
        # each once (tt.topography_files skips one whose original is here).
        # Corners (build_one) still read the sessions folder only.
        # The corridor (optimal line spec §3) reads the same file list.
        topo_files = (tt.topography_files(recs.get(e["slug"], []), kept.get(e["slug"], []))
                      if (do_topo or do_corridor) else [])
        if not topo_files:
            continue
        topo = None
        if do_topo:
            try:
                msg, topo = build_topography_for(e, topo_files)
                print(msg, flush=True)
            except Exception as ex:
                print(f"topography: {e['slug']} FAILED: {type(ex).__name__}: {ex}", flush=True)
        if do_corridor:
            # WHY pass the topography just built: its kerb paint sets the
            # corridor's kerb allowance (spec §3.3); None reads the saved file
            # (--corridor-only, --no-topography, or a topography that failed).
            try:
                print(build_corridor_for(e, topo_files, survey, topo), flush=True)
            except Exception as ex:
                print(f"corridor: {e['slug']} FAILED: {type(ex).__name__}: {ex}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
