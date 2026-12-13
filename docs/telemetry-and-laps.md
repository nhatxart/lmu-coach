# Telemetry loading, laps and the track map

How the backend reads a recording, cuts it into laps, builds one time axis per rate, cleans the
5 Hz scoring channels and places every recording of a track in one coordinate frame.

Code: [`backend/app/telemetry.py`](../backend/app/telemetry.py) (loading, laps, time axes,
dehold), [`backend/app/main.py`](../backend/app/main.py) (`/laps`, `/trackmap`, filters),
[`backend/app/session_index.py`](../backend/app/session_index.py) (`/sessions/index`),
[`backend/app/track_reference.py`](../backend/app/track_reference.py) (`projection_origin`),
[`backend/app/car_identity.py`](../backend/app/car_identity.py) (car model and class).
Design of the shared frame and lap flags:
[`2026-11-03-keep-laps-and-lap-comparison-design.md`](superpowers/specs/2026-11-03-keep-laps-and-lap-comparison-design.md) §5.

---

## 1. What it does

- Loads recorder files and LMU's own DuckDB exports through one path (`load_telemetry_file`).
  Native exports lack slip angles, yaw rate and tyre forces; features that need them say so.
- Lists laps with their official times and two flags, `complete` and `real` (`/laps`).
- Serves `/trackmap`: the lap's driven line in metres, per-point channels (inputs, speed, slip
  angles, body slip, ABS/TC, axle balance), track edges, corner labels, elevation and the 3D
  surface (see [chase view](chase-view-and-topography.md)).
- Serves `/sessions/index`: per file the track, slug, car model and class, layout length,
  coordinate system and laps; cached per file by mtime and size (first request on 54 files 4.0 s,
  cached 25-35 ms; DevNotes 11/6/2026). It feeds the Compare tab.

## 2. Method

### 2.1 Time axes

- **100 Hz time = `GPS Time`** (the game clock `mElapsedTime`). Real files run at about 96-100 Hz
  and skip ticks, so dt is never assumed to be 0.01 s.
- **10 Hz time = the recorder's 10 Hz gate replayed over `GPS Time`** (`session_time_axes`).
  PREVIOUSLY the backend mapped 10 Hz rows onto 100 Hz rows by index fraction. On the first
  in-game HF recording the game skipped about 18 s of ticks in lap 0, and the lap start came out
  16.7 s early on lap 1 (map and telemetry misaligned, body slip refused on every lap). The replay
  reproduces all 21,036 rows of that file exactly; after the fix lap starts sit within 0-14 m of
  the start/finish reference (DevNotes 10/14/2026). Files whose 10 Hz rows do not replay print a
  warning instead of drifting silently.
- **Full length first, slice last:** every channel is interpolated to the full session length
  and cut to the lap at the end. Position can be 10 Hz while channels are 100 Hz; mixing lengths
  once raised `IndexError` in the slip-ratio code.
- **Low-pass filter:** yaw rate and slip-angle signals get an 8 Hz, 2nd-order Butterworth,
  zero-phase (`filtfilt`) filter at their native 100 Hz **before** slicing. An FFT showed the real
  signal below 1 Hz and physics jitter above 3-5 Hz; filtering before the cut avoids edge
  artefacts at the lap boundaries.

### 2.2 The 5 Hz scoring hold

LMU updates `Lap Dist`, `Path Lateral` and `Track Edge` at 5 Hz; on the recorder's 10 Hz gate
each value is written about twice (49.8 % of the `Lap Dist` steps were 0 on one file). Used as
data, the repeats made the 3D surface climb in steps and put topography probes up to ~10 m from
the car.

Rule (`held_rows` / `dehold`): a run of equal values is a hold (all but its first row dropped, the
gap interpolated) when it is at most 2 rows long (`SCORING_HOLD_MAX_ROWS`) **or** the car is
moving (Ground Speed > 10 km/h anywhere in the run, `SCORING_MOVING_KMH`). Only a slow car's
longer run is kept, as a real stop. `Track Edge` carries `Path Lateral`'s sign, so `/trackmap`
deholds its magnitude. Measured on a Road Atlanta lap: recorded pitch vs rendered surface
correlation 0.79 → 0.996 (DevNotes 10/27/2026).

### 2.3 Laps

- Laps are cut at the `Lap` event timestamps against `GPS Time`.
- **Official times:** the `Lap Time` row (LMU's `mLastLapTime`, 1 ms) is matched by timestamp and
  used when it agrees with the clock difference within 50 ms (`OFFICIAL_LAP_TOLERANCE_S`).
  PREVIOUSLY each `Lap Time` event was keyed to the next lap (an off-by-one that printed
  "duration mismatch" warnings; fixed 10/14/2026).
- **`complete`:** the lap has a closing `Lap` event. The last lap of a file has none and is always
  partial.
- **`real`** (`real_lap_flags`): complete, under 600 s, and at least 85 % of the median of the
  complete laps. Shorter "laps" are the unfinished last lap or a mid-lap join. BUG FIX 10/18/2026:
  a 1.4-114 s partial lap used to be "fastest", and the tyre model's 115 % cutoff then rejected
  every real lap of the file. BEST and the auto-picked lap use real laps only.

### 2.4 Driven-line time (`driven_line.t`)

`/trackmap` sends the game-clock seconds of each point from the lap's start crossing (the `Lap`
row time), stepped on the position rows' own times; the time at the closing line is the official
lap time. PREVIOUSLY it counted from the lap's first 10 Hz row, a bias of up to 0.1 s in every
Compare delta (fixed 11/7/2026). See [compare](compare-and-keep-laps.md#2-method) for the finish
anchor.

## 3. Coordinates: one frame per track

- GPS is projected to metres around an origin: `x = (lon − c_lon)·R·cos(c_lat)`,
  `z = −(lat − c_lat)·R`, `R = 111 320 m/deg`. **Only latitude is negated** (a mirror). Negating
  both axes is a 180° rotation, which once made Road Atlanta run the wrong way.
- **The origin is fixed per track, not per file** (`track_reference.projection_origin`), so laps
  from different files line up. The recorder's pseudo-GPS lays every recording around one point
  (35.37 N, 138.92 E, `LMU_GPS_REF`), and each file's frame is shifted by where its recording
  began; `/trackmap` adds that origin back (`origin = Pos[0] − (GPS[0] − ref)`, Pos read at GPS row
  0's game time), so the line is in game world metres. Order of choice: `LMU_GPS_REF` when the
  file's GPS lies within 50 km of it (`GPS_FRAME_RADIUS_M`); else the track's real-world centre
  from the OSM cache; else the file's own bounding-box centre (Compare marks such ghosts
  approximate). `/trackmap` reports which in `coordinate_origin {kind: track|file|world}`.
- History, because each step was a real bug: per-file bounding-box centres put the same corner
  9.2 m apart between two Fuji files (11/6); real-world centres put Road Atlanta ~20,500 km from
  its origin, where three.js float32 positions are ~2 m apart and the chase-view track jittered
  (11/8); the per-file pseudo-GPS origin left two COTA files 14.5 m apart (11/10); a kept lap was
  drawn 5.1 m off its original until Pos was read at GPS row 0's time (11/21).
- Measured after the fix (Fuji, two files): line offset on the straights median 0.30 m / p90
  0.63 m same file, 0.70 / 0.98 m across files (DevNotes 11/6/2026).
- Heading for the chevron is `atan2(dz, dx)` in canvas angles, smoothed over ±0.2 s
  (`W_HEAD = max(2, round(0.2·pos_hz))`).

## 4. Car identity

`car_identity.identify_car` gives the car model, class and game version from the metadata and a
livery table (profiles are keyed by car model, not livery). VehicleClass "Hyper" is an alias of
Hypercar (11/5/2026).

## 5. How it is tested

| Test file | What it checks |
|---|---|
| [`test_time_alignment.py`](../backend/tests/test_time_alignment.py) | 10 Hz replay over skipped ticks; trackmap timing |
| [`test_recorder_file.py`](../backend/tests/test_recorder_file.py) | the recorder's real gate vs the backend's replay |
| [`test_lap_times.py`](../backend/tests/test_lap_times.py), [`test_lap_index.py`](../backend/tests/test_lap_index.py) | official times, `complete` / `real` flags |
| [`test_corners_and_ref_lap.py`](../backend/tests/test_corners_and_ref_lap.py) | reference lap ignores partial laps; corner annotation |
| [`test_session_index.py`](../backend/tests/test_session_index.py) | index entries and caching |
| [`test_trackmap_compare.py`](../backend/tests/test_trackmap_compare.py) | `coordinate_origin`, shared frame, recorder GPS origin, kept-lap frame |
| [`test_trackmap_real_file.py`](../backend/tests/test_trackmap_real_file.py) | real recordings when present (skips otherwise) |
| [`test_car_identity.py`](../backend/tests/test_car_identity.py) | model / class / alias |

Synthetic fixtures: [`synthetic_session.py`](../backend/tests/synthetic_session.py) and
[`synthetic_track.py`](../backend/tests/synthetic_track.py) write recorder files with known ground
truth.

## 6. Limits

- Lap Dist near the line lags (~0.1 s), holds and wraps; consumers unwrap it at both lap ends.
- Native LMU exports have no slip angles or yaw rate; the oldest v1 recorder files have no GPS
  tables (they fall back to `Pos X/Z`, `coordinate_origin.kind = world`) and some have no
  `metadata` table (not loadable).
