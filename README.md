# lmu-coach

**A local, AI-assisted telemetry coach for Le Mans Ultimate.** It records the game's telemetry,
shows each lap on a track map with playback and a 3D chase view, compares laps against ghosts,
solves an *ideal lap* for your car on your own line and an *optimal line* for your car on the
track, and has a large language model running on your own PC turn all of it into corner-by-corner
coaching.

Everything runs on your machine. There is no cloud service, no account, and your laps never leave
your PC.

![Compare tab: the optimal line on the Fuji map with the track edges, and the optimal-line card with the gain, its range, public grounding and the per-corner table](docs/screenshots/optimal-line.png)

> Status: personal project, under active development. It is built and tested by one driver on
> Windows 11, so expect rough edges. Not affiliated with Le Mans Ultimate, Studio 397 or
> Motorsport Games.

---

## Contents

- [Features](#features)
- [Screenshots](#screenshots)
- [Requirements](#requirements)
- [Installation](#installation)
- [How to use](#how-to-use)
- [Architecture](#architecture)
- [How it works (short)](#how-it-works-short)
- [Documentation](#documentation)
- [Development and tests](#development-and-tests)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)
- [License and credits](#license-and-credits)

---

## Features

**Recorder.** Reads LMU's shared memory and writes one DuckDB file per session in LMU's own export
layout (it also opens in the community
[telemetry visualizer](https://lamerman.github.io/telemetry-visualizer-for-lmu/)). Starts and stops
by itself, follows the game's ~100 Hz updates at about 1 % of one CPU core, stamps every row with
the game clock and uses LMU's official 1 ms lap times. Records what LMU's export lacks: per-wheel
slip angles, yaw rate, local velocities, suspension force, tyre temperatures, wear and pressures,
tyre forces where the game has them, the car's pose and other cars' positions, brake pressure,
brake bias and steering range. Crash-safe saving. → [docs/recorder.md](docs/recorder.md)

**Lap viewer.** Session list with official lap times; track map with corner names, track edges and
colour overlays; playback with a body-slip chevron; input HUD, traction circle and tyre-slip
gauges; a dockable, resizable telemetry panel. → [docs/ui.md](docs/ui.md)

**Chase view (3D).** The lap from behind the car on the track's measured height, banking and kerb /
grass / gravel paint, with a model of each car class, track limits and tyre slip arrows.
→ [docs/chase-view-and-topography.md](docs/chase-view-and-topography.md)

**Compare.** Up to 4 ghost laps of the same track, class and layout from any recording, with a live
delta, ghost lines on the map and in 3D, and six synced traces. All recordings of a track share one
coordinate frame. → [docs/compare-and-keep-laps.md](docs/compare-and-keep-laps.md)

**Ideal lap.** *How fast could this car go on the line I drove?* A physical car model fitted from
your recordings, solved on your own line, shown as a range with a confidence and a per-corner table
saying where the time is and what limits it. It refuses with a reason rather than guess.
→ [docs/ideal-lap.md](docs/ideal-lap.md)

**Ideal inputs.** The brake, throttle and steering reference that would drive the ideal lap, dashed
on your traces, with per-corner lines ("Brake point: you 591 m · ideal 598 m"). Shown only for
inputs whose maps reproduce your own laps. → [docs/ideal-inputs.md](docs/ideal-inputs.md)

**Optimal line.** *Which line is fastest for this car on this track, and where does mine differ?*
The minimum-time line inside the track corridor measured from your recordings, on the 3D track,
under the ideal lap's car model. Your lap and the optimal line are timed by the same model, so the
line gain is like for like; it is shown as a range and checked against public lap times. Per corner:
turn-in, apex and exit ("1.2 m wider"), minimum speeds, brake and throttle points. Computed offline
by `backend/tools/OPTIMAL_LINE.ps1`; the app reads the result. → [docs/optimal-line.md](docs/optimal-line.md)

**AI coach.** Analyze sends a compact report of the lap (grip use per axle, ABS/TC, lockups, wheel
slip, handling balance, tyre temperatures, per-corner input features) to a local LLM through any
OpenAI-compatible server. A written race-engineer method makes it name one root cause with your
own numbers, give one fix, a feel cue and a drill, and say what it could not confirm. With
**"Include ideal lap and optimal line"** on, the coach also receives a compact summary of the ideal
lap on your line and the cached optimal line for the analysed lap, marked as model estimates with
their ranges and confidence, so it can say where the time is and how much. Follow-up questions
continue the conversation. → [docs/coach.md](docs/coach.md)

**Tyre model and grip profiles.** A per-car Magic Formula tyre model with load sensitivity, built up
over every lap you analyse, with a bootstrap confidence; grip utilisation and cornering efficiency
flagged as bounds when the tyre's peak was never reached. → [docs/tyre-model-and-grip.md](docs/tyre-model-and-grip.md)

**Keep laps.** Cut single laps out of a long session into small, checked files; delete the original
deliberately once every kept lap has passed its check. → [docs/compare-and-keep-laps.md](docs/compare-and-keep-laps.md#3-keep-laps)

**Host agent and settings.** A localhost-only service lets the web UI start and stop the recorder
and start your LLM server on demand. Settings for the LLM, launcher and folders, with JSON
import/export. → [docs/recorder.md](docs/recorder.md#4-host-agent-recorder_controlpy-port-8420)

---

## Screenshots

| | |
|---|---|
| ![Lap viewer](docs/screenshots/overview.png) | ![Chase view](docs/screenshots/chase-view.png) |
| **Lap viewer.** Track map with corner names, playback, inputs, traction circle, tyre slip. | **Chase view.** The lap in 3D with kerbs, the body-slip chevron and tyre slip. |
| ![Ideal lap in the Compare tab](docs/screenshots/ideal-lap.png) | ![Ideal inputs on the traces](docs/screenshots/ideal-inputs.png) |
| **Ideal lap.** A ghost lap and the ideal lap with its range and confidence. | **Ideal inputs.** The ideal's throttle, brake and steering reference dashed on your traces (zoomed into one sector). |
| ![Track edges zoomed in](docs/screenshots/track-edges.png) | ![Optimal line at Road Atlanta](docs/screenshots/optimal-line-road-atlanta.png) |
| **Track edges.** The optimal-line corridor: solid where measured, dashed where unknown, dotted where limited to the width driven. | **Optimal line at Road Atlanta.** The whole lap with the optimal ghost and the corridor. |
| ![Compare traces](docs/screenshots/compare-traces.png) | ![Settings](docs/screenshots/settings.png) |
| **Compare traces.** The per-corner ideal-lap table, then delta, speed and throttle against the ghosts. | **Settings.** Host agent, LLM auto-start, recorder and folders. |

<details>
<summary>Example coach output (excerpt, BMW M4 LMGT3 at Fuji)</summary>

> **Dunlop Chicane exit → climb → T16 — throttle-on — est. 0.25 s**
>
> ▸ *What the data shows:* TC fires at 73–100 % across the chicane exit, the climb and T16; peak rear wheel slip is 0.122 vs 0.078 on the fronts; and the front–rear slip difference peaks at +6.16° (fronts slipping more) right between two of those TC zones.
>
> ▸ *What the tires are doing:* the rears are being asked for more than they have, so TC is chopping the power, and the fronts are past their best slip angle while you're still steering into the turn on power.
>
> ▸ *Fix:* finish more of the turn on the entry (brake release + engine braking + less steering), then on exit pour the throttle in one smooth application with a lower first %.
>
> ▸ *Feel cue:* the rears should light up and settle into a continuous hum, and the car should straighten itself under the throttle rather than you steering it straight.

</details>

---

## Requirements

| | |
|---|---|
| OS | **Windows 10/11.** The recorder reads LMU's shared memory, which is Windows-only. The backend runs in Docker. |
| Game | Le Mans Ultimate. The shared memory interface is built into the game; no plugin is needed. |
| Docker | Docker Desktop (runs the backend: Python 3.12, FastAPI). |
| Python | [uv](https://docs.astral.sh/uv/). It installs Python 3.13 and the recorder's dependencies for you. |
| LLM (optional, for the coach) | Any OpenAI-compatible server. Developed with llama.cpp `llama-server` and a 27B model at Q4 on a 24 GB GPU. Smaller models work but coach less well. |

The lap viewer, Compare, ideal lap and optimal line work without an LLM. Only the Coach tab needs
one.

## Installation

1. **Clone the repo**
   ```powershell
   git clone https://github.com/nhatxart/lmu-coach.git
   cd lmu-coach
   ```
2. **Choose where recordings go.** Copy the example env file and set the folder:
   ```powershell
   copy .env.example .env
   # edit .env:  LMU_TELEMETRY_PATH=./data/sessions   (the recorder's default output)
   ```
   Optional overrides in `.env`: `REFERENCE_LAPS_PATH` (kept laps), `GRIP_PROFILES_PATH`,
   `TRACK_REFERENCE_PATH`, `LLM_BASE_URL`, `LLM_MODEL`.
3. **Start the backend**
   ```powershell
   docker compose up -d --build
   ```
   Open **http://localhost:8080**. After pulling a new version run
   `docker compose down; docker compose up -d --build` so you don't keep an old container.
4. **(Optional) Host agent and LLM auto-start.** Copy the example config and fill in your launcher:
   ```powershell
   copy lmu-coach.config.example.json lmu-coach.config.json
   ```
   Set `llm.launcher_path` to a script that starts your server, and `llm.health_url` /
   `llm.backend_base_url` to its port (`127.0.0.1` from the PC, `host.docker.internal` from the
   container). Everything can also be set in the web UI's **Settings**.
5. **(Optional) Track reference.** Corner names, elevation and the track corridor for the circuits
   in your recordings:
   ```powershell
   backend\tools\BUILD_TRACK_REFERENCE.ps1
   ```

## How to use

1. **Record.** Start the recorder before or while you drive:
   ```powershell
   recorder\START_RECORDER.ps1            # standalone
   # or
   recorder\START_RECORDER_CONTROL.ps1    # host agent: Record tab + LLM auto-start in the web UI
   ```
   Run one of them, not both. Each session is saved when you go back to the garage or quit. Stop
   with Ctrl+C, or the Record tab's Stop button with the host agent. Useful options: `--probe 30`
   (measure caught updates and CPU, records nothing), `--poll-hz 1000` (fixed-rate polling),
   `--recover` (convert a leftover safety copy), `--output-dir <folder>`.
2. **Open a lap.** Pick a session on the left, then a lap chip at the bottom (the fastest complete
   lap is selected by default). Press play or drag the scrubber, switch **Top-down / Chase**, change
   the map overlay.
3. **Compare.** On the **Compare** tab add ghosts with the quick buttons or pick any file and lap.
   **Same time / Same distance** switches between the gap and line differences. Scroll on a trace to
   zoom all of them; click to move the playhead.
4. **Ideal lap.** On the **Compare** tab press **Ideal lap (this car, this line)**. The first request
   for a car and track can take up to ~15 s; then it is cached. Read the range, the confidence, the
   per-corner table and the dashed ideal inputs.
5. **Optimal line.** Compute it once per recording (minutes; overnight for many files):
   ```powershell
   backend\tools\OPTIMAL_LINE.ps1 --file "<recording>.duckdb"
   # or every recording: backend\tools\OPTIMAL_LINE.ps1 --all --report
   ```
   Then press **Optimal line** on the Compare tab, and tick **Track edges** on the map to see the
   corridor. Until it has been computed, the card shows the command to run.
6. **Coach.** On the **Coach** tab press **Analyze** (keep **Include ideal lap and optimal line**
   ticked to give the coach the solved laps). Ask follow-up questions in the same tab.
7. **Keep laps.** **Keep laps…** at the end of the lap bar saves selected laps as checked files;
   once all have passed, you can delete the long original.

---

## Architecture

```mermaid
flowchart LR
    LMU["Le Mans Ultimate"] -- shared memory --> REC["recorder.py<br/>(Windows, uv)"]
    REC -- writes --> DB[("data/sessions/*.duckdb")]
    AGENT["recorder_control.py<br/>host agent :8420"] -- starts / stops --> REC
    AGENT -- launches --> LLM["LLM server<br/>(OpenAI-compatible)"]
    DB -- mounted --> BE["FastAPI backend<br/>(Docker :8080)"]
    BE -- reads/writes --> GP[("grip profiles,<br/>ideal-lap fits")]
    TOOL["OPTIMAL_LINE.ps1<br/>(host, offline)"] -- writes cache --> GP
    TR[("track reference<br/>corners, topography, corridor")] -- read-only --> BE
    BE -- /v1/chat/completions --> LLM
    UI["Web UI<br/>index.html"] -- HTTP --> BE
    UI -- HTTP --> AGENT
```

| Component | Where | What it does |
|---|---|---|
| `recorder/recorder.py` | Windows host | Reads shared memory, buffers a session, writes DuckDB via CSV + `COPY`. |
| `recorder/recorder_control.py` | Windows host, :8420 | Host agent: recorder process and log stream, config, LLM health check and launch (a container cannot read shared memory or start host programs). |
| `backend/app/main.py` | Docker, :8080 | Endpoints: sessions, laps, `/trackmap`, `/ideal-lap`, `/optimal-line`, `/analyze` (+ follow-up), keep and delete. Schemas in [HANDOFF §2](docs/HANDOFF.md#2-architecture-and-data-flow). |
| `telemetry.py`, `session_index.py`, `lap_cut.py` | backend | Loading, laps, time axes; the session index; keep laps. |
| `grip_analysis.py`, `corner_features.py`, `vehicle_dynamics.py`, `coach.py`, `coach_solved.py` | backend | The coaching report, corner features, body slip and balance, the LLM prompt, the solved laps for the coach. |
| `tire_*.py`, `grip_profile.py` | backend | Tyre model v3 and per-car profiles. |
| `ideal_*.py`, `public_laptimes.py` | backend | Ideal lap and ideal inputs: reductions, car fit, solver, store, envelope, input maps; public lap times. |
| `track_corridor.py`, `line_geometry.py`, `line_validate.py`, `grip_envelope.py`, `optimal_line*.py` | backend + host tool | Optimal line: corridor, 3D line geometry, gates, envelopes, optimiser, cache, read-only endpoint. |
| `track_*.py`, `osm_source.py`, `vehicle_pose.py`, `trackmap_elevation.py` | backend | Corners and names, centre lines, topography, orientation convention, 3D surface. |
| `backend/app/static/index.html` | browser | The whole UI in one file: vanilla JS + canvas, three.js and GSAP vendored and lazy. No build step. |

Data: `data/sessions/` (recordings), `data/reference_laps/` (kept laps), `data/grip_profiles/`
(per-car JSON, ideal-lap fits, optimal-line caches), `data/track_reference/` (corners, topography,
corridors; built by the tool, read-only at run time).

---

## How it works (short)

One rule throughout: **say what was measured, what was estimated, and refuse rather than guess.**
Every model reports its confidence and has a defined way of saying "not enough data". Each line
below links to the full method.

- **Time base:** the game clock `mElapsedTime` (~100 Hz) is the master clock; lap times are LMU's
  official 1 ms times; the 10 Hz rows are replayed on the recorder's own gate; LMU's 5 Hz scoring
  repeats are removed. → [telemetry and laps](docs/telemetry-and-laps.md)
- **One frame per track:** every recording of a track is projected into the same world-metre frame,
  so laps from different days line up. → [telemetry and laps §3](docs/telemetry-and-laps.md#3-coordinates-one-frame-per-track)
- **Grip without tyre forces:** LMU publishes tyre forces for Hypercars only, so grip is load-normalised
  lateral G (validated at r 0.97 against the game's own mu on Hypercars) and utilisation is measured
  against each car's fitted tyre curve. → [tyre model](docs/tyre-model-and-grip.md)
- **Ideal lap:** a car model fitted on the axles' saturated samples, a quasi-steady speed solve on a
  2 m grid of your own line, an envelope with your driven speed, and a clamp that keeps your speed
  where your tyres were already at the limit. → [ideal lap](docs/ideal-lap.md)
- **Optimal line:** the minimum-time line in the measured corridor under the same car model, with
  the car's shown lateral-g and yaw-acceleration envelopes, never slower than any driven lap,
  grounded in public lap times. → [optimal line](docs/optimal-line.md)
- **Coaching:** the LLM gets a compact JSON report and a written method, never raw telemetry, and
  must support every stated diagnosis with a field it was given. → [coach](docs/coach.md)

## Documentation

| | |
|---|---|
| [docs/README.md](docs/README.md) | Index of all documentation, specs and plans |
| [Recorder and host agent](docs/recorder.md) | Shared memory, polling, channels, saving, Record tab, LLM launcher |
| [Telemetry and laps](docs/telemetry-and-laps.md) | Time axes, scoring hold, laps and flags, coordinates |
| [Track reference](docs/track-reference.md) | Corners, names, complexes, centre lines |
| [Chase view and topography](docs/chase-view-and-topography.md) | Pose, height, bank, camber2, paint, 3D |
| [Tyre model and grip](docs/tyre-model-and-grip.md) | Tyre model v3 and its scorecard, GU / CE, body slip, balance |
| [Ideal lap](docs/ideal-lap.md) | Car model, solver, envelope, validation gate |
| [Ideal inputs](docs/ideal-inputs.md) | Brake / throttle / steering maps, reproduce check, gate |
| [Optimal line](docs/optimal-line.md) | Corridor, optimiser, decisions, validation, stage 2 |
| [Compare and keep laps](docs/compare-and-keep-laps.md) | Ghosts, delta, finish anchor, kept files |
| [AI coach](docs/coach.md) | Prompting, coaching method, solved laps, follow-ups |
| [Web UI](docs/ui.md) | Layout, settings, design, browser tests |
| [Testing and validation](docs/testing.md) | Test suites, fixtures, validation runs and latest numbers |
| [HANDOFF.md](docs/HANDOFF.md) | Endpoint schemas, channels and units, DuckDB schema, file list |
| [CHANGELOG.md](CHANGELOG.md) | What changed, by date |
| [backend/tools/README.md](backend/tools/README.md) | Every command-line tool |
| [Design specs](docs/superpowers/specs) / [plans](docs/superpowers/plans) | The design and build plan of each feature |
| `DevNotes.md` | The dated development log with every measurement |

## Development and tests

```powershell
# backend tests (from the repo root; the backend's own deps live in Docker)
uv run --no-project --with pytest --with fastapi --with duckdb --with numpy `
    --with scipy --with httpx --with pydantic python -m pytest backend/tests -v
# the browser tests in backend/tests/ui also need: --with playwright --with uvicorn
# (and a Playwright Chromium); without them they skip cleanly
# recorder tests
cd recorder; uv run python -m unittest test_recorder
```

Latest full backend run (12/12/2026): 1103 passed, 20 skipped with the browser tests (Playwright +
Chromium); without them the 147 browser tests skip. What each suite covers, the synthetic
fixtures with known answers and the validation runs on real recordings are in
[docs/testing.md](docs/testing.md).

- Repo conventions for contributors and agents: [`CLAUDE.md`](CLAUDE.md).
- UI changes stay inside `backend/app/static/index.html`; no framework, no build.
- Log findings in `DevNotes.md` under a dated heading; user-facing changes in `CHANGELOG.md`.

## Known limitations

- **Windows only for recording.** The backend and UI run anywhere Docker runs.
- **LMU's own exports lack slip angles and yaw rate**, so body slip, the tyre model, the ideal lap
  and the optimal line need files from this recorder.
- **No tyre forces on GT3 cars:** GT3 grip is estimated from suspension force.
- **Tyre model:** some rear axles (Porsche, Ferrari, Cadillac) score weakly on held-out laps.
- **Optimal line:** a quasi-steady point-mass model; its gain is an estimate with a range, close to
  the public-time check on Road Atlanta (0.10 % margin). Track width is limited to what was driven
  until a survey lap is recorded. The dynamic stage-2 model is a research tool, not in the app.
- **Coaching** is only as good as the local model behind it.

## Roadmap

- A live HUD marker for the ideal pedal while scrubbing.
- Use the brake pressure, brake bias and steering-range channels so input maps carry across setups.
- Survey laps on more tracks, so the optimal line can use the full measured width.
- More laps per track for the track reference (COTA, Sebring, Barcelona, Le Mans).

## License and credits

[GPL-3.0](LICENSE).

- `recorder/pyLMUSharedMemory` is a vendored copy of the Python mapping of LMU's shared memory
  interface, based on S397's header and Tony Whitley's
  [pyRfactor2SharedMemory](https://github.com/TonyWhitley/pyRfactor2SharedMemory).
- [three.js](https://threejs.org/) (MIT) and [GSAP](https://gsap.com/) (standard no-charge license)
  are vendored in `backend/app/static/vendor/`.
- Fira Sans and Fira Code are bundled under the SIL Open Font License.
- Track data from OpenStreetMap contributors (ODbL) and Wikipedia; see
  [`data/track_reference/README.md`](data/track_reference/README.md).
- Public lap-time reference: Ohne Speed's LMU lap-time sheet (imported locally, not committed).
- The coaching method is inspired by the teaching approach of Suellio Almeida (Almeida Racing
  Academy). The coach does not claim to be him and does not quote his material.
- Le Mans Ultimate is a trademark of its owners. This project is not affiliated with them.
