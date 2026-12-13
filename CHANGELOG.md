# Changelog

All notable changes to lmu-coach. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The project has no version tags, so
sections are dated milestones (dates are when the work landed), newest first. The full detail,
with every measurement, is in `DevNotes.md` and the git history; the method behind each feature
is in [`docs/`](docs/README.md).

## 2026-12-12 — Optimal line in the app, coach uses the solved laps

### Added
- **Coach: solved laps.** `/analyze` gives the LLM a compact summary of the ideal lap on the
  analysed lap's line and the cached optimal line, marked as model estimates with ranges and
  confidence; Coach tab toggle "Include ideal lap and optimal line" (on by default).
  ([coach](docs/coach.md#3-solved-laps-ideal-lap-and-optimal-line-in-the-prompt))
- **Optimal line in the Compare tab:** "Optimal line" button and card (gain with range, estimate vs
  public best, confidence, per-corner turn-in / apex / exit, minimum speeds, brake and throttle
  points), the optimal ghost on the map, traces and chase view, and the map's **Track edges**
  toggle.
- `GET /sessions/{source}/{file}/optimal-line`: reads the host tool's cache only; `not_computed`
  with the command to run.
- Inputs on the optimal line (brake, throttle, steering reference from the input maps).
- Optimal line **stage 2** as an offline research tool (single-track car with CasADi / IPOPT,
  car identification, slip-angle envelopes, `--stage2-check`, `--stage2-corners`). Not integrated:
  it fails V-D1 on yaw rate (a model limit).
- Write-up [`docs/optimal-line.md`](docs/optimal-line.md).
- Documentation set under [`docs/`](docs/README.md), this changelog, new screenshots.

### Fixed
- Optimal-line caches written by the host tool were never served: the tool and the app built the
  car fit from different grip-profile folders and got different fingerprints. One store
  construction for both.
- A time tie in the optimiser's result now goes to the converged run (COTA showed "not converged").
- V-D3 checked per corner; signs measured on their own; class priors sourced.
- Optimal line: a lap with a spin, a big off or a pit lane was refused whole ("line kinked"). The
  span is now bridged and the lap compared at low confidence, with no estimate and the corners over
  the span flagged `repaired` (the coach is told). 55/55 laps of the three cached files return ok
  (was 48). ([§6.13](docs/optimal-line.md#613-spins-offs-and-pit-lanes-bridged-not-refused-12122026))
- Optimal line: an incomplete lap (the recording ends during it) is refused as the ideal lap
  refuses it. It no longer gets a negative estimate (COTA L22: -8.2 s).
- Optimal-line card: a slow answer shows "Computing the comparison… 10-20 s" instead of "Loading".
- Coach solved laps: when the ideal lap times out, its queued optimal-line job is dropped, and at
  most 2 laps are queued at once (a third reports "busy").

### Changed
- Track topographies rebuilt: Barcelona and Sarthe gain real heights, COTA / Road Atlanta heights
  move by up to 0.35 / 0.62 m, all carry `camber2`.

## 2026-12-05 – 12-11 — Optimal line: corridor, optimiser, rules R9-R12

### Added
- **Track corridor** per layout from Path Lateral / Track Edge with scoring retime, kerb rule and
  survey laps (`BUILD_TRACK_REFERENCE.ps1 --corridor-only`, `--survey`).
- `camber2` (banking across the width) in the topography; 3D line geometry; solver offsets for
  banking.
- Geometry gates V-C1 / V-G (`OPTIMAL_LINE.ps1 --validate`): pass on all 8 tracks.
- **Minimum-time optimiser:** minimum-curvature start, adjoint gradient, B-spline controls, sector
  windows in worker processes, splice, apex probes, convergence rule, budget max(900 s, 162 s/km).
- Per-file run, cache, comparison with the driven lap and public grounding (`--file`, `--all`,
  `--report`).
- R10: corridor bound = min(edge, driven reach + 0.5 m) until surveyed. R11: lateral grip capped at
  the car's shown envelope. R12: yaw-acceleration limit at the car's shown envelope.

### Fixed
- Start/finish closure ramp that inflated Road Atlanta's gain; no-Surface-Type laps widening the
  corridor; curvature as heading change over arc length; the R11 cap shrinking the whole friction
  circle; driven lines pushed inside the bounds by a smooth QP.

## 2026-11-28 – 12-04 — Ideal inputs

### Added
- **Ideal inputs** (phase 1-lite): brake, throttle and steering maps per recording, the ideal
  pedals on your line, "reproduce your lap" checks, per-corner events and lines; the `inputs` block
  of `/ideal-lap`.
- Validation rows I1-I8 (`IDEAL_LAP_REPORT.ps1 --inputs`, `IDEAL_INPUTS_RUN_ALL.ps1`); user
  decisions D1-D3, E1-E2. Final gate: pass 13, data-limited 2, fail 0, one known exception.
- In the Compare tab: ideal throttle, brake and steering reference dashed on the traces, ABS ticks,
  TC band, corner input lines with hover markers, refusal notes.

### Changed
- Steering reference = base map + per-place residual of the file's other laps (C5,
  `INPUTS_VERSION` 3, then 4 for wording).

### Fixed
- Coast law, throttle lag fallback, ABS margin (short blips), two steering lags, brake point before
  the corner window.

### Security
- Literal user paths removed from tracked files (repo made public).

## 2026-11-27 — Public repository

### Added
- Project published on GitHub with README, screenshots and the GPL-3.0 license.

## 2026-11-24 – 11-26 — Ideal lap UI, recorder input channels

### Added
- **Ideal lap in the Compare tab:** "Ideal lap (this car, this line)", the ideal as a ghost, headline
  range, confidence, setup potential, per-corner table (time available, where, what limits, min
  speed, grip used, tyre load share).
- **Recorder:** brake pressure per wheel, rear brake bias and steering wheel range (new recordings).

### Changed
- Ideal-lap corner rows use the map's corner labels and say where in the corner the time is.

## 2026-11-09 – 11-23 — Ideal lap, keep laps

### Added
- **Ideal lap:** feasibility study, design, per-lap reductions, per-file load model, car fit,
  balanced and ceiling solver, envelope with the saturation clamp, fit groups and profile store,
  setup fingerprint and per-file axle trim, offline public lap times, the `/ideal-lap` endpoint and
  the validation tool. Validation round 1 (measured power, grip level at the 0.75 quantile, ceiling
  rooms, low confidence on a wide self-check spread). Gate decision: UI built, old-recorder files
  excluded from the gate.
- **Keep laps:** a lap cut into its own checked file, tyre context from the original, counted once;
  UI with Keep laps…, results, a "Kept laps" group and **Delete recording…** only after every kept
  lap passed its check.
- Compare: "Best other car, same class".

### Fixed
- Recorder pseudo-GPS frame is per file: the recording origin is added back so all files of a track
  share world metres (COTA files were 14.5 m apart).
- Kept files drawn 5.1 m off their original.

## 2026-11-04 – 11-08 — Compare tab, one frame per track

### Added
- **Compare tab:** up to 4 ghosts, live delta, ghost lines and markers, "Time vs ghost 1" overlay,
  six traces with synced zoom / pan / click-to-scrub, ghost cars in the chase view.
- `/sessions/index` (track, class, layout, laps per file); `complete` / `real` lap flags.
- Telemetry panel: size control, docked width handle, floating frame resizable from every edge.

### Fixed
- One projection origin per track, in the file's own GPS frame (corners 9.2 m apart between files;
  a jittering chase view from float32 at a far origin).
- Delta measured from the start crossing, finish anchored to the official lap-time difference;
  ghosts no longer dropped on the first lap change.
- BEST and the auto-picked lap skip partial laps; the driven line rests on the drawn surface.

## 2026-10-25 – 10-27 — Chase view and track topography

### Added
- **Chase view (3D):** three.js scene behind a Top-down / Chase switch, animated transition,
  smoothed or velocity-locked camera, car models per class, track limits, tyre slip arrows with
  kinematic front-wheel steer.
- **Recorder:** `Pos Y`, the orientation matrix and other cars' positions.
- **Track topography:** height, bank and kerb / grass / gravel paint per track
  (`BUILD_TRACK_REFERENCE.ps1`), `/trackmap` elevation and 3D surface.

### Fixed
- The 5 Hz scoring hold (Lap Dist / Path Lateral written twice) removed before use.
- Pit laps excluded from the topography (a pit-exit road read as 20-28° of bank at COTA).

## 2026-10-21 — Track reference, recorder polling

### Added
- **Track reference:** corners, complexes and names per circuit from OpenStreetMap, Wikipedia and
  recorded laps, without an LLM.

### Changed
- **Recorder follows the game's updates** (tick-sync, ~1 % CPU) at normal priority instead of busy
  polling at 1000 Hz; a save that lost more than 2 % of the updates prints a warning.

### Fixed
- Double-encoded characters in the LLM prompt.

## 2026-10-18 – 10-19 — Tyre model v3, coaching method, one recorder

### Added
- **Tyre model v3:** per-lap binned statistics, factorised Magic Formula (load factor only) with
  bootstrap confidence, class prior, profiles keyed by car model, wired into `/analyze` and the
  coach prompt; validation tools (MF experiment, class collapse, scorecard).
- **Coach:** the race-engineer coaching method (method, few-shot example), per-corner input
  features, trust and wording rules.
- Car identity (model, class, game version); corner names for the coach.
- Susp Force as the GT3 load source, with a pilot against Tire Load; tyre forces documented by
  class.

### Changed
- **One recorder:** the high-frequency recorder becomes `recorder.py`; the older v4 recorder is
  retired.

### Fixed
- The unfinished last lap no longer counts as the fastest lap.

## 2026-10-12 – 10-14 — From chat prototype to repository

### Added
- Repository with tests; high-frequency recorder (one sample per game tick, extra tyre channels,
  official 1 ms lap times); signed per-wheel slip angles; body slip from local velocities; tyre
  model v2 (all qualifying laps, steady-state samples, load-normalised grip).

### Fixed
- Time axes rebuilt from the recorder's own clock (map and telemetry misaligned after skipped game
  ticks); lap-time events keyed to the right lap.

## 2026-09 – early 2026-10 — First versions (chat prototype)

### Added
- Shared-memory recorder writing DuckDB in LMU's export layout; FastAPI backend; single-page UI
  with track map, playback, input HUD, lap chips.
- CSV + `COPY` saving, stop file and atomic writes; map mirroring fix; 8 Hz filter on yaw and slip;
  ground speed, ABS/TC, yaw and axle-balance graphs; grip utilisation, traction circle and the first
  tyre model; the local LLM coach; settings with config import/export and LLM auto-start; the
  visual redesign; the body-slip chevron.
