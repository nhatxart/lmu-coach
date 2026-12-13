# Chase view and track topography

The chase view replays the lap in 3D from behind the car, on the track's measured height,
banking and kerb / grass / gravel paint. The topography is built per track from recordings that
carry the car's pose; the same surface gives the ideal lap its grade and the optimal line its 3D
geometry.

![Chase view](screenshots/chase-view.png)

Code: [`vehicle_pose.py`](../backend/app/vehicle_pose.py) (orientation-matrix convention),
[`track_topography.py`](../backend/app/track_topography.py) (ground probes, per-track fit, paint,
camber2), [`trackmap_elevation.py`](../backend/app/trackmap_elevation.py) (the `/trackmap`
elevation block and 3D surface), [`track_limits.py`](../backend/app/track_limits.py) (wheels past
the white line), the chase view itself in the inline module script of
[`static/index.html`](../backend/app/static/index.html) (`window.Chase`), car dimensions in
[`static/car_models.json`](../backend/app/static/car_models.json), STL previews in
[`docs/car_models/`](car_models).
Designs: [`2026-10-25-chase-view-design.md`](superpowers/specs/2026-10-25-chase-view-design.md),
[`2026-10-26-chase-view-car-models-design.md`](superpowers/specs/2026-10-26-chase-view-car-models-design.md);
plans: [`2026-10-25-chase-view.md`](superpowers/plans/2026-10-25-chase-view.md),
[`2026-10-26-chase-view-car-models.md`](superpowers/plans/2026-10-26-chase-view-car-models.md).

---

## 1. What it does

- **Top-down / Chase** switch in the map toolbar (key `V`), remembered across visits. Same
  scrubber, play/pause, lap chips and HUD in both views. three.js and GSAP are vendored and loaded
  only when the chase view is first opened.
- Camera modes: a smoothed chase camera that follows the **direction of travel** (so oversteer
  shows as the car turning away from the camera's line) or one locked to the velocity.
- View options: Car (procedural model of the lap's class) or chevron, Track limits (a wheel
  turns red when its whole tyre is past the white line; the outline when all four are), Tyre slip
  arrows. Compare ghosts appear as see-through cars with their lines.
- An elevation note on the stage says where the heights come from: nothing for a built
  topography, "Elevation from this session only", or "Flat: no elevation recorded for this track
  yet".

## 2. Method

### 2.1 Pose and the orientation convention (`vehicle_pose.py`)

The recorder writes LMU's raw orientation matrix `mOri` row by row (`Ori R0X..R2Z`); its layout
is not documented. The backend detects it from data: on fast samples (> 15 m/s, at least 50) the
candidate forward axis must align with the velocity (≥ 0.95), up must point up (mean y ≥ 0.9),
left must be consistent (≥ 0.9). Otherwise it **refuses** rather than guesses. The build tool
prints what it detected per file.

### 2.2 Topography (`track_topography.py`)

- **Ground probes:** for every wheel, the contact point from pose + ride height (with body roll
  and pitch), plus a centre probe (weight 0.5) and other cars' positions (weight 0.3, minus a
  0.30 m allowance). Files are loaded at 50 Hz; samples under 8 m/s are skipped.
- **Per-track grid:** rows every 2 m of lap distance (`ROW_STEP_M`). Each row's plane (height,
  grade, bank) is fitted on rows r−2..r+2 with outliers over 0.15 m dropped (kerb strikes,
  airborne ticks), then smoothed (height 1.5 rows, bank 3 rows). A row needs enough spread across
  (0.5 m) and along to see a slope.
- **camber2** (12/2026, optional): a quadratic across the width when probes span at least 6 m,
  each outer third holds at least 10 % of the weight, and the quadratic cuts the weighted RMS
  residual by at least 20 %. Used by the optimal line's banking across the width.
- **Paint:** kerb / grass / dirt / gravel from `Surface Type` as cells 2 m along × 0.5 m across at
  their true lap distance and lateral offset (PREVIOUSLY re-sampled onto the coarse surface grid,
  so short kerbs vanished).
- **Laps in the pits are left out.** BUG FIX 10/27/2026: a COTA out-lap ran on the pit-exit road,
  2.35 m lower beside the track, while LMU reported Lap Dist / Path Lateral as if on track; the
  climb to T1 came out banked 20-28°. Any lap whose time overlaps an `In Pits` interval is now
  excluded: bank there +19.3..+27.8° → +0.9..+3.0° (recorded roll −0.5..−3.0°).
- Layouts are separated by lap length (3 % tolerance). The lateral sign of Path Lateral is
  measured per layout.

### 2.3 `/trackmap` elevation and the surface (`trackmap_elevation.py`)

Adds `driven_line.y`, pitch and roll, edge heights and a 3D surface ribbon (11 columns across)
plus the paint cells. A partial lap uses the layout its Lap Dist fits inside. A lap with `Pos Y`
but no built topography gets one built from its own file on the first request (cached).

### 2.4 Drawing

- The car and chevron **rest on the drawn surface**: every frame the surface height under the
  four tyre contacts gives height, pitch and roll (least-squares plane); contacts sit within 0.3 cm
  of the surface. The driven-line ribbon is placed on the surface + 3 cm (BUG FIX 11/8/2026: drawn
  at the recorded height it sank under the road on 23 % of a COTA lap).
- Camera: course smoothed over 0.35 s, height over 0.5 s, frame-rate independent; chase distance
  4-30 m (default 7.5 m); snaps on a jump of more than 2 % of the lap; animated top-down ↔ chase
  transition (instant with reduced motion).
- Tyre slip arrows turn by the recorded slip angle; the front road-wheel angle is estimated with a
  kinematic bicycle model (correlates with Steering Pos 0.95-1.00 per lap on Road Atlanta; laps
  under 0.6 stay unsteered).
- Track limits use LMU's Track Edge on the car's side, assumed symmetric: approximate.

## 3. Decisions and why

- **Detect the matrix layout from data and refuse when unsure** (undocumented field).
- **One topography per track, from all recordings:** older recordings without `Pos Y` render
  with the heights later recordings measured.
- **Camera follows the course, not the heading:** body slip stays visible.
- **Lazy-loaded, vendored three.js:** no network, no cost until the view is opened.

## 4. Current data

As of the 12/12/2026 rebuild: Barcelona, COTA, Daytona, Road Atlanta and Sarthe have real heights
and carry `camber2`; Fuji, Imola and Sebring are paint-only (no recording with `Pos Y` yet). That
rebuild moved COTA / Road Atlanta heights by up to 0.35 / 0.62 m, so the ideal-lap grade for
recordings without `Pos Y` changed on those tracks (DevNotes 12/12/2026).

## 5. How it is tested

- Backend: [`test_vehicle_pose.py`](../backend/tests/test_vehicle_pose.py),
  [`test_track_topography.py`](../backend/tests/test_track_topography.py),
  [`test_topography_build.py`](../backend/tests/test_topography_build.py),
  [`test_topography_camber.py`](../backend/tests/test_topography_camber.py),
  [`test_trackmap_elevation.py`](../backend/tests/test_trackmap_elevation.py),
  [`test_track_limits.py`](../backend/tests/test_track_limits.py),
  [`test_car_models.py`](../backend/tests/test_car_models.py).
- Synthetic ground truth: [`synthetic_track.py`](../backend/tests/synthetic_track.py) writes a
  hilly, banked ring as a recorder file (optional per-wheel slip with a known steer angle).
- Browser: [`tests/ui/test_chase_view.py`](../backend/tests/ui/test_chase_view.py) (Playwright,
  headless Chromium with SwiftShader WebGL): paint cells, transition, reduced motion, scrub snap,
  lap change, zoom, the paused camera stops requesting frames, the line rests on the surface
  (`Chase.ribbonProbe()`).
- Real data: recorded pitch vs rendered surface correlation 0.996 on a Road Atlanta lap after the
  scoring-hold fix; 0 of 2,644 ribbon vertices below the road on a COTA lap after the ribbon fix.

## 6. Limits

- Paint cells are 0.5 m across: a kerb can overhang the edge by up to 0.25 m.
- The ground plane under the track is flat at the lap's lowest point.
- Lap Dist seems to lag the position by ~0.1 s; not corrected (it cancels between probes and
  lookups).
- Ghost cars use your lap's surface, so a ghost far off your line gets the surface's extended
  plane.
