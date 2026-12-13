# Track reference: corners, names and centre lines

Per circuit: where the corners are, what they are called and numbered, which corners form a
complex, and the named straights. Built offline from OpenStreetMap, Wikipedia and your recorded
laps; read-only at run time. No LLM is involved.

Code: [`osm_source.py`](../backend/app/osm_source.py) (download and cache),
[`track_catalog.py`](../backend/app/track_catalog.py) (the 18 LMU tracks),
[`track_centerline.py`](../backend/app/track_centerline.py) (closed loops and curvature),
[`track_corners.py`](../backend/app/track_corners.py) (corners from recorded laps),
[`track_reference.py`](../backend/app/track_reference.py) (alignment, names, run-time lookup),
[`track_db.py`](../backend/app/track_db.py) (the older hand registry, fallback).
Build tool: `backend\tools\BUILD_TRACK_REFERENCE.ps1` ([tools README](../backend/tools/README.md)).
Output: `data/track_reference/<slug>.json`, raw OSM cache in `data/track_reference/sources/`
(attribution in [`data/track_reference/README.md`](../data/track_reference/README.md)).
The same tool builds the topography ([chase view](chase-view-and-topography.md)) and the
optimal-line corridor ([optimal line](optimal-line.md#21-the-corridor-backendapptrack_corridorpy)).

---

## 1. What it does

- Gives every report, the map, the ideal-lap table and the coach the same corner labels:
  `"Name (3)"`, a complex as `"Name (3, 4, 5)"`, an unnumbered complex such as "The Esses", or
  `"Turn 7"` when only a number is known.
- Annotates coaching events (ABS, TC, understeer, slip peaks) with the corner they happened in
  (`corner`, `corner_end`, "between X and Y", a 60 m snap).

## 2. Method

### 2.1 Centre line from OpenStreetMap (`track_centerline.py`)

- One-time download of the circuit's ways and relations (Overpass, with mirror fallback, back-off
  and a local cache) and its Wikipedia infobox (official turn count).
- Ways are stitched into closed loops (bounded search: 40 s, 3,000,000 steps), resampled on a 1 m
  grid, curvature smoothed over 25 m.

### 2.2 Corners from recorded laps (`track_corners.py`)

From the track rather than one lap's lateral G: curvature = yaw rate / speed along lap distance
(1 m grid, 25 m smoothing, ignored below 10 m/s). A corner starts where the radius drops to
900 m or less (`KAPPA_ENTER`) and runs until it exceeds 2500 m (`KAPPA_EXIT`) or the direction
changes; apexes are curvature peaks with prominence 1/800 m, at least 45 m apart; a corner must
turn at least 16° (`MIN_HEADING_DEG`). A corner counts when it is seen in at least half of the laps
and in at least two (`MIN_LAP_FRACTION`, `MIN_LAPS_SEEN`). Constants were tuned against the
reference points of COTA and Barcelona and the Wikipedia turn counts.

Results (DevNotes 10/19/2026, official / detected): Barcelona 14 / 14 (precision 0.93, recall
0.93), Sebring 17 / 17, Road Atlanta 12 / 13, Fuji 16 / 12 (gentle kinks under 16° and split bends
such as T4/T5 merge), COTA 20 / 17 (2 laps only).

### 2.3 Alignment by sequence (`track_reference.py`)

The car's odometer drifts from the centre line (laps are about 1 % short; position error grows to
tens of metres), and LMU's GPS is synthetic, so real-world registration is impossible. Corners are
therefore matched **by order, direction and size**, with distance only breaking ties. The mirror
(yaw sign) and the start/finish line fall out of the fit. Names come from OSM, then the LMU /
`track_db` registry; complexes and numbers are inferred.

Status per layout: `verified` (at least 10 aligned clean laps, `MIN_LAPS_VERIFIED`),
`provisional` (3-9), `osm_only` (no usable laps; the coach ignores it). As built on 10/21/2026:
Fuji verified (40 laps, median position error 12 m), Road Atlanta verified (28 laps), Sebring,
Barcelona and Le Mans provisional, the rest `osm_only`. Le Mans has no closed OSM loop (public
roads), so it is built from recorded laps with the registry's names.

## 3. Decisions and why

- **Sequence alignment instead of coordinates** (above).
- **Fixed corners from the track, not from one lap's lateral G:** the same corner gets the same
  window across laps and cars. (`corner_features.py` for the coach still segments by lateral G;
  the ideal-lap rows use these windows by Lap Dist.)
- **Read-only at run time:** the backend mounts `data/track_reference` read-only; building needs
  network access once and is a deliberate tool run.

## 4. How it is tested

[`test_track_reference.py`](../backend/tests/test_track_reference.py),
[`test_track_corners.py`](../backend/tests/test_track_corners.py),
[`test_corners_and_ref_lap.py`](../backend/tests/test_corners_and_ref_lap.py) (event annotation,
the naming rule for tracks without an index). Detection results above come from
`DETECT_TRACK_CORNERS.ps1` runs on the real recordings.

## 5. Limits and open items

- Tracks without recordings stay `osm_only`; record 10+ clean laps and rerun the tool.
- Some tracks have no names in the registry (unnamed corners stay "Unnamed corner"); an override
  file per track is an idea, not built.
- The corner build does not yet read kept laps (the topography does), so after deleting
  originals a rebuild sees fewer laps (DevNotes 11/21/2026).
