# lmu-coach — Handoff (chat → Claude Code CLI)

Snapshot date: 2026-10-12. Last shipped zip in the chat: `lmu-coach-bodyslip-v1.zip`.
This repo snapshot already contains every change made in the chat (layered in order, see §9).

> **How to read this file (updated 12/12/2026).** This is the technical handover written when the
> project moved from a chat prototype to this repo. Sections 2 (architecture, endpoints), 4 (domain
> knowledge, channels, schema), 8 and 9 (files) have been kept up to date since. Sections 5, 6 and 7
> describe the state **at the handoff (10/12/2026)** and are kept as history: most of their open items
> were done later (tests exist, the lap-time keying was fixed on 10/14, the recorder was merged on
> 10/19). For the current documentation start at [`docs/README.md`](README.md); for what changed
> when, see [`CHANGELOG.md`](../CHANGELOG.md) and `DevNotes.md`.

---

## 1. Goal and what the app does

lmu-coach is a **local** Le Mans Ultimate (LMU) telemetry-coaching stack for one sim racer (Windows 11, Ryzen 9800X3D, RX 7900 XTX).

1. A **recorder** on the Windows host reads LMU shared memory at ~100 Hz and writes one `.duckdb` file per session, schema-compatible with LMU's own native export.
2. A **FastAPI backend** (Docker) reads those files and serves: a session/lap list, a trackmap + driven-line + per-sample channel payload, and an `/analyze` endpoint that builds a compact grip report and asks a local LLM (llama.cpp) for coaching text.
3. A **single-file vanilla JS/canvas web UI** (`backend/app/static/index.html`) shows the track map with a playback scrubber, driver-input HUD, traction circle, tyre gauges, telemetry graphs (ground speed, ABS/TC, yaw rate, axle balance, corner suspension), a Coach tab (LLM), a Record tab (start/stop recorder + live log) and a Settings bubble (config import/export).
4. Per-car JSON "grip profiles" accumulate across every analyzed lap and include a probabilistic tyre model (slip-angle peak / efficient range / confidence).

---

## 2. Architecture and data flow

```
 LMU (game) ──shared memory──▶ recorder.py ──writes──▶ data/sessions/*.duckdb
                                   ▲ spawned/stopped by                │ (bind-mounted :ro)
                                   │                                   ▼
 browser ──HTTP :8420──▶ recorder_control.py (host agent)     backend (Docker, FastAPI)
    │                      │  config file, LLM health+launch        │  :8080 on host → :8000 in container
    │                      └──▶ launches lmu-coach.ps1 ──▶ llama-server (native Windows, :8000 per user's compose)
    └──HTTP :8080──▶ backend ──HTTP──▶ http://host.docker.internal:<port>/v1  (OpenAI-compatible chat)
```

| Component | Where | Port | Notes |
|---|---|---|---|
| `recorder/recorder.py` | Windows host (uv venv) | – | pyLMUSharedMemory; writes DuckDB; stop via file `recorder/.stop_requested` |
| `recorder/recorder_control.py` | Windows host | **8420** (`LMU_COACH_AGENT_PORT`) | FastAPI: `/ping /status /start /stop /logs/stream(SSE) /config(GET,PUT) /paths/check(GET,POST) /llm/status /llm/ensure` |
| `backend/app/*` | Docker `lmu-coach-backend` | **8080→8000** | `/ /health /sessions /sessions/index /sessions/{source}/{file}/laps /sessions/{source}/{file}/trackmap?lap_number= /sessions/{source}/{file}/ideal-lap?lap_number= POST /sessions/sessions/{file}/keep POST /sessions/sessions/{file}/delete /analyze /analyze/followup` (`/sessions/index`, 11/2026: per file track, slug, car model/class, layout length, coordinate system and laps with complete/real flags, `kept_from`/`kept_lap`/`recorded_by`; cached per file by mtime+size; feeds the Compare tab. `ideal-lap` (11/2026, design `docs/superpowers/specs/2026-11-10-ideal-lap-design.md` §7): the ideal lap of the selected lap on its own line, `{status: ok|insufficient_data, reason, ideal {time_s, gain_s, gain_min_s, gain_max_s}, ceiling, fit {confidence, scope, beta, setup_differs, notes, axles}, trace {lap_dist, t, v_kmh}, corners [{name, kind, gain_s, gain_min_s, binding, u_front_ref, u_rear_ref, load_share}], note, public, inputs}`; a refusal is `insufficient_data` with its reason, never a number. Fits are kept in `<grip_profiles>/ideal_lap/`; first request per group up to ~15 s, then cached. `inputs` (11/2026, design `docs/superpowers/specs/2026-11-24-ideal-inputs-1lite-design.md` §5; null when the ideal lap is refused): the ideal pedals on your own line, `{status: ok|partial|insufficient_data, reason, maps {brake {a, e0, e1, r2, rms_pct, n, abs_share (null for an empty pedal bin), cap, scope}, throttle {table[10], coast[4], lag_s, r2, rms_pct_part, n_bins, scope}, steer {a, b, c0, us[2], lock_p995, lag_s, gate_lag_s, r2_measured, r2_us, n, scope, residual {bins, laps, rms (over all laps of the file (map-level), not the residual served to the analysed lap), note}} | null}, reproduce {brake_rms, throttle_rms, throttle_excluded_share, throttle_points_left, steer_rms_pct_lock, steer_residual {applied, applied_share (0..1: line points where the residual applied, a finite Lap Dist in a bin with >= 2 other laps; elsewhere r is 0), note}, pass {brake, throttle, steer}, refused {input: reason}}, trace {brk_ref, brk_ideal, thr_ref, thr_ideal, steer_ref, steer_ideal, mode_ideal, abs_ideal, tc_ideal} (at the driven-line points; an input whose map is missing or does not reproduce your lap has a null ideal trace; `abs_ideal` follows the brake and `tc_ideal` the throttle; `mode_ideal` has null where that mode's pedal is not kept, and is null as a whole when neither pedal is), corners [{n, name, where, gain_s, brake_point_m, brake_peak_pct, release_m, throttle_on, full_throttle, corner_throttle_pct, corrections, lines}] (one row per corner, never dropped: a window too short for events has them null and `lines` []), note}`; maps per file (scope `group` below 3 qualifying laps), same cache key + `INPUTS_VERSION`; any failure is the block's own `insufficient_data`, never the ideal lap's. In the Compare tab since 12/4/2026 (see §9 `index.html`). `optimal-line` (12/2026, `GET /sessions/{source}/{file}/optimal-line?lap_number=`, design `docs/superpowers/specs/2026-12-04-optimal-line-design.md` §8 + §11, write-up `docs/optimal-line.md`): reads the host-written cache only (`<grip_profiles>/optimal_line/<stem>_<fit>_v<N>.json`, computed by `backend\tools\OPTIMAL_LINE.ps1 --file`); `{status: ok|not_computed|insufficient_data, reason, command (not_computed: the tool command, null for unquotable names), frame, corridor {left, right, left_known, right_known, left_bound, right_bound, left_src, right_src, centre, s, length_m, coverage, built} (also without a fit or cache), line {x, z, s, lap_dist, n, v_kmh, t, binding}, driven {time_model_s}, optimal {time_model_s, line_gain_s, line_gain_range_s (null unless converged), within_uncertainty, converged, deterministic, model}, corners [{gain_s, gain_range_s, spread_s, within_uncertainty, turn_in/apex/exit {you, opt}, apex_shift_m, edge_limited, extrapolated, ...}], inputs, public, public_check, t_est_s, t_est_ideal_s, limits, v_t1, cache, confidence, notes}`; coordinates in the file's /trackmap frame (affine fit, refused above 0.5 m RMS); never a 500 (404 only for a missing file); response LRU keyed on file, cache, corridor, topography, survey and public-sheet stats, versions and the frame. `keep` (11/2026, `{laps}`): each lap of a recorder file into its own checked file in the kept-laps folder (`lap_cut.py`), the recording is never changed; `{ok, all_checked, results}`, 422 refusals, 409 read-only kept folder. `delete` (11/2026, `{confirm, kept_files}`): the only code that removes a recording, and only the one in the URL from `/data/sessions` (never `/data/reference_laps`); 400 bad name or `confirm` not exactly the name, 404 missing, 412 no kept laps / one missing, kept from another file or failing `lap_cut.check_kept` against it, 409 the OS refused the remove (in use)) |
| llama-server | native Windows | user's compose says **8000** (`OLLAMA_BASE_URL=http://host.docker.internal:8000/v1`); `lmu-coach.config*.json` defaults say **8001** — see §6 open question | model path is the GGUF path used as the OpenAI `model` string |
| Web UI | served by backend `/` | 8080 | no build step, one HTML file, Fira fonts bundled |

Mounts (docker-compose.yml): `${LMU_TELEMETRY_PATH}`→`/data/sessions` (source `sessions`), `${REFERENCE_LAPS_PATH:-./data/reference_laps}`→`/data/reference_laps` (source `reference_laps`, the kept-laps folder), `${GRIP_PROFILES_PATH:-./data/grip_profiles}`→`/data/grip_profiles` (rw), `${TRACK_REFERENCE_PATH:-./data/track_reference}`→`/data/track_reference:ro`. PREVIOUSLY sessions and reference_laps were `:ro`; since 11/2026 both are read-write: keep laps writes kept files to reference_laps, and the deliberate delete removes one confirmed recording from sessions. Recordings are never modified in place.
Env fallbacks: `LLM_BASE_URL`, `LLM_MODEL`, `LLM_TIMEOUT_S` (older names `OLLAMA_BASE_URL` / `OLLAMA_MODEL` are still read by `coach.py`; the user's own compose still uses those).
**The Settings panel sends the LLM URL/model/timeout with each request**, so compose env vars are fallbacks only.

Host-agent security (`GuardMiddleware`): Host header must be localhost/127.0.0.1; `Origin` must be in `host_agent.allowed_origins`; CORS only for those origins. Reason: a web page must not be able to launch programs on the host.

Config file: `lmu-coach.config.json` (path from env `LMU_COACH_CONFIG`, default `<recorder>/../lmu-coach.config.json`). Sections: `host_agent`, `llm` (auto_start, launcher_path, health_url, backend_base_url, model, timeouts, show_window), `recorder.output_dir`, `stack_paths`. Import/export from the Settings bubble; UI also caches in `localStorage['lmu-coach.config.v1']`.

Analyze flow: UI "Analyze" → (if auto_start) host agent `/llm/ensure` → polls `health_url`, runs the configured launcher (`llm.launcher_path`) if no server → UI POST `/analyze` `{file, source, lap_number, llm_*}` → `telemetry.load_telemetry_file` → `grip_analysis.build_grip_report` + `tire_model` + `vehicle_dynamics` summary → `grip_profile.update_profile_with_lap` → `coach.get_coaching_analysis` (system prompt + compact JSON, **not** raw telemetry) → text back.

---

## 3. Key design decisions and WHY

| Decision | Why / rejected alternative |
|---|---|
| **Host agent (`recorder_control.py`) instead of the backend launching things** | The Docker container cannot reach Windows shared memory or start host programs (it was confused for a while: "container vs container"). Rejected: running recorder/LLM from the backend. |
| **Stop recorder via a stop-file, not signals** | On Windows `Popen.terminate()` is a hard kill; signal handlers never run. Agent writes `.stop_requested`, recorder polls it each loop, saves, exits. Also deferred stop: agent waits for the save instead of force-killing after 10 s (that force-kill destroyed the write → 12 KB `.tmp`). |
| **CSV + `COPY` bulk load, not `executemany`/list params** | On the user's PC DuckDB inserts cost ≈0.36 ms/value; a session of 150k+ values took minutes (`--selftest` showed 50–240 s per channel). CSV `COPY` is orders faster. |
| **Write to `.<name>.duckdb.tmp`, atomic rename; plus `.spool` pickle safety copy; recover both at startup** | Ctrl+C / crash must not lose a session. Spool is deleted after a successful write. |
| **Keep recorder output schema-compatible with LMU native DuckDB** (tables `Lap`, `eventsList`, `channelsList`, `GPS Time`, …) | The community viewer https://lamerman.github.io/telemetry-visualizer-for-lmu/ failed with `Catalog Error: Table with name Lap does not exist!` / `eventsList does not exist`. Also lets backend treat native and recorder files uniformly. |
| **GPS Time = `telem.mElapsedTime`, not `scoringInfo.mCurrentET`** | `mCurrentET` refreshes ~5 Hz → lap times quantised to ~0.1 s. `mElapsedTime` is 100 Hz and is the same clock LMU's native export uses. |
| **One recorder (2026-10-19): the HF1 recorder took over `recorder.py`, `START_RECORDER.ps1` and `.stop_requested`** (user: "TEST_HF achieves most of what I want") | The v4 recorder and the experimental `recorder_hf.py` were two versions of one program. HF1 already did everything v4 did plus per-session auto-start/stop, so v4 was retired. The launch points and the stop-file protocol the host agent uses were kept. Standalone use still works; the web Record tab is optional. |
| **llama.cpp (llama-server) instead of Ollama** | User decision; runs natively on Windows on the 7900 XTX. Qwen3.6-27B UD-Q4_K_XL, moving to Qwen3.8-27B. Backend speaks plain OpenAI `/v1/chat/completions`. |
| **One self-contained `index.html`, vanilla JS + canvas, no framework/build** | Served from the FastAPI static dir, zero toolchain, easy to ship as a zip. Fonts are bundled (offline). |
| **Slip-angle-relative grip proxy, not Fx/Fy/F_available** | LMU exposes no tyre forces/loads/grip fraction (zero in recorder, absent in native). GU = lap's 95th-percentile \|slip angle\| ÷ learned peak slip angle (cap ≈1.5). 95th percentile because raw max was dominated by single-tick outliers (13 of 1680 samples >10° → everything pinned at the cap). |
| **Probabilistic, accumulating tyre model in the per-car profile JSON** | Peak seen in one lap is a hypothesis. Confidence = `1-exp(-n/4000)`, never 1.0. The LLM prompt is told the confidence. A lap is scored against the model *before* its own samples are folded in. |
| **Low-pass 8 Hz, 2nd-order Butterworth (filtfilt) on Yaw Rate and slip-angle delta, applied at native 100 Hz BEFORE slicing to the lap** | FFT of yaw/slip showed real signal <1 Hz with a thin tail >3–5 Hz (physics jitter). Filtering before slicing avoids edge artefacts at start/finish. |
| **Everything is interpolated to `full_len` first, sliced `[s_idx:e_idx+1]` last** | Position can be 10 Hz (3924 samples/405 s) while channels are 100 Hz (39239). Elementwise math across mismatched lengths caused `IndexError` in `_slip_ratio_col`. |
| **Mirroring fix = negate exactly ONE axis** | See §4. The earlier "negate both" was a 180° rotation, not a mirror. |
| **Dynamic chart ranges (min/max ±5 % margin) for all graphs except brake, throttle, steering** | Axle balance lives in negative values (rake) and a fixed range hid it. |
| **Body slip β is reconstructed (yaw integral − course), calibrated on straights; refuses rather than guesses** | Earlier approach (integrating lateral velocity from lateral G) was tried and was unusable (see `vehicle_dynamics.py` docstring). Detail in §4. Gate is median/fraction based, not std based, because a std gate wrongly rejected a lap containing a real spin. |
| **On-screen β exaggeration (×1/×3/×5/×10, default ×5, cap ±60°) with true value in label** | Real β is ~1–7°, invisible at true scale. |
| **Settings JSON + host agent owns config** | For distribution to other users; docker-compose lines can be generated from Settings > Stack paths. |
| Design system: Fira Sans + Fira Code, Lucide sprite, CSS tokens, WCAG AA, container queries | Full UI redesign requested ("retain all info/functions, only layout/visuals change"). See `DESIGN.md`. |

---

## 4. Domain knowledge (not obvious from code)

### 4.1 Shared memory / recorder quirks
- Library: `recorder/pyLMUSharedMemory/` (vendored). Player found by `mIsPlayer` in scoring; telemetry slot mapped by `mID`.
- **Actual poll rate ≈ 96.5 Hz**, not 100. Timestamps come from `mElapsedTime`, so dt is *not* 0.01; `compute_body_slip_deg` derives dt from the lap's real time span.
- `scoringInfo.mCurrentET` ≈ 5 Hz (don't use as master clock). Used only for the `ts` of `Lap`/`Lap Time` events.
- **CORRECTED 2026-10-12:** the next bullet is out of date. Tire Load / Lateral Force / Longitudinal Force / Grip Fraction are populated in the six recordings of 10/2–10/4 (Aston #007, Cadillac #12; load up to ~15–21 kN) and empty in every earlier file. Car class vs game update is not yet separated. See DevNotes 10/12/2026. **CORRECTED AGAIN 2026-10-18:** the zero-vs-populated split is by CLASS, not by date. Hypercars (Aston #007, Cadillac #12, Ferrari 499P, Genesis GMR-001) record real Tire Load / Lateral / Longitudinal Force / Grip Fraction; every LMGT3 (BMW M4, Porsche 911 GT3 R, Ford Mustang, and by team name the Lexus) is all zero, in every file. The Iron Lynx #61 (Mercedes GT3) files from 9/19 only looked populated: recorder v1 wrote zero tables without the unpopulated_by_lmu flag. LMP2/LMP3 not yet recorded. The cause is on the game side (the library maps the fields for all cars; TinyPedal and lmuFFB report the same); GT3 load comes from Susp Force instead. See DevNotes 10/18/2026.
- Zero-filled by LMU for every car tested (up to 9/30): **Tire Load, Tire Lateral Force, Tire Longitudinal Force, Grip Fraction**. Recorder detects all-zero wheel channels and marks `channelsList` unit `unpopulated_by_lmu` instead of faking data. Native LMU files simply don't have these tables.
- Recorder derives: `Slip Angle` per wheel = `atan(mLateralGroundVel/mLongitudinalGroundVel)` (**radians**, value1..4 = FL, FR, RL, RR); `Yaw Rate` = `mLocalRot.y` (rad/s).
- Freeze watchdog (`ConnectionState`): `mElapsedTime` stops for >2 s (`FREEZE_TIMEOUT_S`), garage entry, vehicle-slot change, or elapsed time going backwards → flush current session and start a new buffer. Sessions < 200 samples are discarded.
- Rates: 100 Hz position/speed/inputs/G/yaw/wheel/slip/susp/RPM; 10 Hz `Path Lateral`, `Track Edge`, `Lap Dist`, tyre thermals; event tables (`Gear`, `ABS`, `TC`, `In Pits`, `Lap`, `Lap Time`) on change/crossing.
- `recorder.py` default output: `<repo>/data/sessions` anchored to `__file__` (a relative path once wrote files somewhere unexpected).
- **Polling (2026-10-21):** default = `TickSync`: sleep to just before the next ~10 ms update, watch the player's `mElapsedTime` in the live shared memory (no copy), copy the 317 KiB block once per update. Measured on real drives (`--probe 30`): 100 updates/s, 6 skipped, 1 % of a core, wake-ups <= 1 ms late. Fixed 1000 Hz (`--poll-hz 1000`) catches 100/s but uses 96 % of a core (stutter). **The recorder must stay at NORMAL priority:** LMU runs at High, and a sleeping thread below it waits for a core (below-normal: 56 to 91 updates/s caught, up to 4.9 ms late wake-ups). `--low-priority` exists only to reproduce that. Every row is stamped with `mElapsedTime` and lap times come from `mLastLapTime` in every mode. A save that lost more than 2 % of the updates prints a WARNING; `metadata` has `PollMode` and `SkippedTicks`. `--probe N` prints CPU, skipped updates, loop-iteration time and wake-up lateness.

### 4.2 Channel meanings and units
| Channel (table) | Unit / meaning |
|---|---|
| `GPS Time` | session seconds, 100 Hz master clock (`mElapsedTime`) |
| `GPS Latitude/Longitude` (native and recorder v2+) | 10 Hz → backend uses `pos_hz=10`; files without GPS tables (recorder v1) fall back to `Pos X/Z` @100 Hz |
| `Ground Speed` | km/h (fallback: GPS Speed in m/s ×3.6) |
| `Yaw Rate` | rad/s (recorder only; **absent in native files**) |
| `Slip Angle` | rad per wheel (recorder only); backend converts to deg for display/tyre model |
| `Wheel Speed` | recorder: rad/s; native: ≈ m/s. Backend heuristic: `max>50` ⇒ rad/s, `R_TYRE=0.33 m`. Slip ratio = (ws−v)/v where v>2 m/s |
| `Susp Pos` | metres of deflection (load-transfer proxy); axle balance = front − rear mean; rake makes it negative |
| `G Force Lat / Long / Vert` | g. **Long is positive under braking**; the frontend negates it for display (traction-circle "brake" is up) |
| `TyresPressure` kPa, `TyresRubberTemp` °C (mean surface) | recorder tables named exactly this (older code used non-existent `Tire Pressure/Temp`) |
| `ABS`, `TC` | sparse (ts,value) step events, forward-filled onto the grid via `_event_active_col` |
| `Lap` | (ts, lap_number) at each crossing; `Lap Time` | (ts, duration of the lap that just ended) |
| `metadata` (key,value; has TrackName, car, setup JSON), `channelsList`, `eventsList` | needed for the external viewer |

### 4.3 Track map, GPS, mirroring
- Projection (`main.py ~l.365-383`): `pos_x = (lon−c_lon)·R·cos(c_lat)`, `pos_z = −(lat−c_lat)·R`, `R = 111 320 m/deg`. **Only latitude is negated.** History: user saw a left-turning map vs a right-turn in telemetry ("Road Atlanta is the other way"). The first "fix" negated both axes — verified identical curvature sign to negating neither (a 180° rotation). Single-axis flip reproduces Road Atlanta T1 as a right-hander.
- Projection origin (11/2026, lap comparison): `c_lat/c_lon` is a **fixed origin in the file's own GPS frame** (`track_reference.projection_origin`), so every recording of a track shares one frame (before, each file used its own GPS bounding-box centre and the same corner sat metres apart between files: 9.2 m on two Fuji files of 10/19). **LMU's GPS is not real-world:** it lays every track's world around one point near Fuji (all 25 GPS recordings of 8 tracks: centres within 35.356-35.374 N, 138.915-138.934 E), so the origin is `LMU_GPS_REF` = (35.37, 138.92) whenever the file's GPS lies within `GPS_FRAME_RADIUS_M` (50 km) of it; else the track's real-world `center` from `data/track_reference/sources/<slug>.json` (`track_origin`) if the file's GPS is within 50 km of that; else the file's bbox centre, as before. (11/6-11/8/2026 the real-world centre was used for every file: Road Atlanta came out ~20,500 km from its origin, and three.js float32 positions, ~2 m steps there, drew a jagged, jittering chase-view track.) `/trackmap` says which in `coordinate_origin` `{kind: track|file|world, lat, lon}` (`world` = recorder v1 files without GPS, game world metres). The Compare tab shares the frame only for two `track` origins at the same lat/lon (or both `world`); two `file` origins are shifted by their mean offset and marked approximate; `world` against GPS is refused. `/trackmap` also sends `lap_len_m`, `driven_line.lap_dist` (game Lap Dist per point) and `driven_line.t` (game-clock seconds from the lap's start crossing, the `Lap` row's time, stepped on the position rows' own times: the first point reads 0..0.1 s and the time at the closing line is the official lap time; before 11/7/2026 it counted from the lap's first 10 Hz row, a bias of up to 0.1 s per lap in the delta). The Compare tab anchors the finish: over your last 1 s (`ANCHOR_S`) the delta is blended into the official lap-time difference and equals it from the line on, because Lap Dist near the line lags, holds and wraps (one Fuji 10/19 file reads 4523-4539 m at the line lap to lap); skipped when a lap's `t` does not end at its lap time.
- `heading = atan2(dz, dx)` in **canvas** angles (0 = right, clockwise positive since canvas y is down). Smoothing half-window `W_HEAD = max(2, round(0.2·pos_hz))` (was fixed 6, which at 10 Hz was 1.2 s each side).
- Track edges come from LMU scoring (`Path Lateral`, `Track Edge`); corner labels from `track_db.py` matched by `Lap Dist`.
- Lap selection: auto-picks the fastest complete lap if `lap_number` omitted. Laps are cut by `Lap` event timestamps against `GPS Time`. Partial last lap shows (e.g. lap 4, 16 s).

### 4.4 Tyre model / grip math (`tire_model.py`, `grip_profile.py`)
**Tyre model v3 (2026-10-19; replaces the v2 histogram model described in older notes).**
- Data: each lap is reduced to per-axle binned statistics (`tire_bins.LapBins`: slip, load ratio, temperature, pressure, wear, camber cells; proxy mu = lat G / load ratio, plus the game's true mu where the car records tyre forces). Files are loaded at `tire_model.TIRE_GRID_HZ` = 50 Hz for the tyre steps; the coaching report stays at 20 Hz.
- Profile (`grip_profile.py`, `TIRE_MODEL_VERSION = 3`): keyed by car **model** (`car_identity.identify_car`, e.g. `BMW M4 LMGT3.json`), not livery. `tire_files["<file>"]` holds game version and track once per file and the per-lap `LapBins`; `tire_fit_cache` caches the fit (sha1 fingerprint of lap keys, measure, prior). v1/v2 profiles lose their tyre data on load (baselines kept) and are rebuilt by `backend/tools/ingest_sessions.py`.
- Fit (`tire_mf.py`, `tire_class.py`): factorised Magic Formula, only the load factor enabled (`ENABLED_FACTORS`; the others did not generalise on held-out data); bootstrap over laps gives `peak_slip_ci90` and a confidence based on the interval, not the sample count. Newest game version with ≥ 3 laps is the fit set. A class prior (`CLASS_PRIOR_WEIGHT` 0.3) is used only for cars with < 3 laps. No fit → `binned_v2_fallback` (confidence ≤ 0.3, no interval).
- Output per axle (`build_axle_tire_model`): all v2 keys (`peak`, `efficient_range`, `peak_observed`, `peak_grip`, `available_grip`, `max_observed_slip_deg`, `confidence`, `sample_count`, `grip_measure`, `tyre_temperature`) plus `model`, `peak_slip_ci90`, `peak_grip_ci90`, `factors`, `factor_effects`, `prior_used`, `version_note`, `coverage`. `efficient_range` is clipped to the slip angles the driver reached. `peak_status` is `observed` | `plateau_unconfirmed` (fitted peak inside the driven range, no fall-off: peak = the fit, GU not an upper bound) | `rising_at_edge` (peak = largest slip driven, a lower bound; GU is an upper bound). GU also works from the binned fallback peak, in which case CE uses the v2 envelope (`ce_method` `v2_envelope`). CE is the lap p90 mu divided by the state-aware peak mu (capped at the largest slip driven), so it is not comparable with v2-era CE values. The older-version prior branch in `_resolve_prior` is dormant by design (PRIOR_MAX_LAPS == MIN_VERSION_LAPS).
- **GU** = p95(|slip|)/fitted peak (≈1.5 cap). **CE** (front) = the lap's p90 mu ÷ the fitted peak mu at each sample's own load (`ce_method` "state_aware_mf", else "v2_envelope"). Both are `None` until a fit exists.
- Scorecard (DevNotes 10/19/2026): held-out R2 of the Magic Formula beats the slip-binned curve on every axle that could be scored; weak spots are Porsche rear, Ferrari rear (true mu) and Cadillac rear (peak at the 15° bound, never reached). Largest refit 4.4 s (Porsche, 2.3 MB profile).
- Traction circle in the UI plots `G Force Lat` vs `Long` with a moving dot and gradient tail.
- Assumptions to keep in mind: lat G / load ratio is a proxy for tyre mu (reads ~5-15 % high against the game's mu on Hypercars); GT3 cars have no Tire Load and use Susp Force; slip angle comes from ground-velocity ratio (noisy at low speed).

### 4.5 Body slip β (new this session; `vehicle_dynamics.compute_body_slip_deg`)
- β = ψ − course, ψ = ∫ yaw rate (trapezoid, real dt), course = unwrapped velocity heading from position.
- Sign and offset of ψ are unknown → try ±1, offset = circular mean of (course − sgn·ψ) on straights (|yaw|<0.03 rad/s, v>50 km/h); pick sign with the smaller median |residual|.
- **Refuses (returns `[]`)** if <40 straight samples, <100 fast samples, yaw std <1e-3, median |residual|>4°, or >25 % of fast samples >20°. β=0 below 25 km/h; 3-point moving average; output degrees, positive = body rotated clockwise on screen relative to velocity.
- Validation: real lap 2 — straights median |β| 0.14°, β follows turn direction; regression against recorded tyre slip angles R² 0.95 rear / 0.97 front; synthetic car with known β (±6°) RMS error 0.09°, max 0.21°, corr 1.0 in both mirrored-frame signs; refusal cases (no yaw, all-zero, noise, no straights) all return `[]`.
- Real laps (Road Atlanta recorder file): lap 0 max 3.9°, lap 1 max 175.8° (a real spin), lap 2 max 11.8°, lap 3 max 4.5°, lap 4 `[]`. Native files `[]`.
- Limits: it is an *estimate*; 10 Hz position limits accuracy at low speed/kinks.

### 4.6 DuckDB schema
Recorder file tables: `metadata`, `channelsList`, `eventsList`, `GPS Time`, `Pos X`, `Pos Z`, `Ground Speed`, `Yaw Rate`, `Slip Angle` (value1..4), `Wheel Speed`, `Susp Pos`, `G Force Lat/Long/Vert`, `Throttle Pos`, `Brake Pos`, `Steering Pos`, `Lap Dist`, `Path Lateral`, `Track Edge`, `TyresPressure`, `TyresRubberTemp`, `Gear`, `In Pits`, `ABS`, `TC`, `Lap` (ts,value), `Lap Time` (ts,value). Scalar tables are `(value)` per sample with frequency in `channelsList`; wheel tables `(value1..value4)` = FL, FR, RL, RR; event tables `(ts, value)`.
Known zeroed/unpopulated: Tire Load, Tire Lateral Force, Tire Longitudinal Force, Grip Fraction (see 4.1). Native files lack Slip Angle, Yaw Rate and those four.
Pose channels (recordings from 10/25/2026 on, for the chase view's track topography; older files and native files have none of them):
- `Pos Y` — `(value)`, world height in m, same rate/rows as `Pos X`/`Pos Z`. Never flagged unpopulated (0 is a real height).
- `Ori R0X` … `Ori R2Z` — nine scalar tables `(value)`, the raw `mOri` matrix row by row (`Ori R<k><X|Y|Z>` = row k), same rate as `Pos X`. The layout is not documented by the game: `vehicle_pose.py` detects the convention from data (forward axis vs. velocity on straights) and refuses rather than guesses; `BUILD_TRACK_REFERENCE` prints what it detected per file.
- `Other Cars` — `(ts, slot, pos_x, pos_y, pos_z, lap_dist, path_lateral, in_pits)`, one row per non-player car per 10 Hz gate tick (`ts` = the player's `mElapsedTime`); `channelsList` unit `pose_rows`. Unverified in game (may be empty outside race/AI sessions).
- `metadata` key `PoseChannels` = `"1"` marks files that carry the above.
Driver-input channels (recordings from 11/26/2026 on, for the coach's "ideal inputs" maps; older files and native files have none of them; verified by tests only, not yet in game):
- `Brake Pressure` — wheel table `(value1..value4)` FL, FR, RL, RR, 100 Hz (same rows as `Brake Pos`), raw `mBrakePressure`. channelsList unit `raw (0-1 now; LMU plans kPa)`: the game's struct says 0.0-1.0 today (driver input times brake balance) and true kPa in a future version, so check the unit/`GameVersion` before comparing files. All zero for a session -> `unpopulated_by_lmu`, table empty (the usual wheel rule).
- `Rear Brake Bias` (`mRearBrakeBias`, fraction on the rear), `Steering Wheel Range` (`mPhysicalSteeringWheelRange`) and `Visual Steering Wheel Range` (`mVisualSteeringWheelRange`, degrees, unit unverified) — on-change event tables `(ts, value)` in `eventsList` like `Gear`/`ABS`/`TC`: they change only when the driver adjusts them, so one row per change instead of 100 identical rows a second, with the exact time of a mid-lap bias change; Keep laps seeds the value at the kept window's start (`lap_cut._seed_event`). A session whose only value is 0 -> eventsList unit `unpopulated_by_lmu`, no rows. Backend: `telemetry.SETTING_EVENT_CHANNELS`, step-held onto the lap grid; an empty or missing table gives no channel (not a NaN column).
- `metadata` key `InputChannels` = `"1"` marks files that carry the above.
Derived per track (not in the session files): `data/track_reference/<slug>.topography.json` (rows every 2 m of lap distance, height + bank per row, kerb/grass/gravel paint), built by `BUILD_TRACK_REFERENCE.ps1` (`--topography-only` for just that).

---

## 5. State at the handoff (10/12/2026; historical)

> Kept as it was written. What is current: tests cover the backend (900+ tests) and the recorder;
> the β chevron, lap-time keying (10/14) and recorder merge (10/19) are done; see the per-area docs
> in [`docs/README.md`](README.md).

### Works (verified by the user or by tests in chat)
- Recorder v4 → full-session DuckDB; readable by backend and the external viewer; saving works after the CSV/COPY + stop-file fix (**user: "IT WORKS NOW!"**, after remembering to `docker compose down` between versions).
- Lap selector chips with lap times; trackmap orientation fixed; persistent chevron when paused; 8 Hz filter; dynamic ranges; Ground Speed and ABS/TC graphs; balance fix; HUD/fonts/floating dockable telemetry panel; zoom bar; grip utilization + traction circle + tyre model; Settings bubble with JSON import/export + LLM auto-start; full UI redesign (user: "This works!").
- Body slip + degree conversion + new chevron (backend verified through the real `/trackmap` endpoint on laps 0–4 and a native file; page renders with zero JS errors; screenshots viewed for ×5 and true scale).

### Tyre model v3 (branch `tyre-model-v3`, 2026-10-19)
- Implemented, covered by the backend suite and re-ingested into `data/grip_profiles` of the worktree (models: Valkyrie, Cadillac, Ferrari, Genesis, BMW, Porsche, Mustang, Lexus, Mercedes; old livery files moved to `data/grip_profiles/backups/`). Real `/analyze` smoke test on the Fuji WRT file with a stub LLM; **not tried in the browser or with the real local LLM**.
- To use it: merge, copy the re-ingested profiles over `data/grip_profiles`, `docker compose down; docker compose up -d --build`.
- Open: Cadillac rear / Ferrari rear / Porsche rear peaks and held-out R2 are weak (see DevNotes scorecard); the coach prompt for the new fields has not been judged against a real model answer.

### Half-done / not verified
- **Not user-tested yet:** `lmu-coach-bodyslip-v1` (β chevron, `slip_delta_deg`, `slip-gain` select). User must rebuild: `docker compose down; docker compose up -d --build`.
- jsdom/axe regression suites were **not** re-run after the chevron change (the old `ui_test.js` / `ui_test2.js` lived in `/tmp` and are gone). Previous axe result: 0 violations.
- Recorder auto-stop on leaving a session / auto-start on joining is implemented via `ConnectionState` + the Record tab, but was not re-verified in-game in this chat beyond saving working.
- Screenshots D (×10) and E (toolbar) from the earlier attempt were never viewed; ×10 was rendered in the later pass but not inspected.
- Unanswered older questions: Unsloth quants, and a Windows 11 + 7900 XTX ROCm install/migrate/remove-Ollama guide (user later said llama.cpp is "Tested", so low priority — ask before doing).

### Known bugs / quirks (exact symptoms)
1. **Lap Time event off-by-one in `telemetry._read_lap_time_events`** (cross-check only, cosmetic): backend log on the recorder file shows
   `[telemetry] WARNING: lap 0 duration mismatch — diffed=122.600s vs Lap Time event=0.000s (tolerance 0.25s). Possible out-of-order lap or mid-lap session reset.` then `lap 1 … diffed=98.200s vs Lap Time event=122.600s`, `lap 2 … diffed=84.000s vs … event=98.200s`, `lap 4 … diffed=16.400s vs … event=83.800s`. Each event holds the duration of the lap that *just ended* but is keyed to the *next* lap row. Displayed lap times (diffed) are correct (L0 2:02.600, L1 1:38.200, L2 1:24.000, L3 1:23.800, L4 0:16.400).
2. Body slip is `[]` for native LMU files, partial laps and laps whose straights/yaw don't calibrate — UI intentionally falls back to heading-only chevron (no white velocity line, no β label).
3. Config default port mismatch: `lmu-coach.config*.json` use `http://127.0.0.1:8001/health` / `…:8001/v1` but the user's compose points at `:8000`. Not a code bug; see §6.
4. Historical errors already fixed (don't regress): `NameError: os` after the atomic-write change; `IndexError` in `_slip_ratio_col` (3924 vs 39239); 12 KB `.tmp` with a `DeprecationWarning` flood after "Stop recording"; `"No complete laps in this file"` before lap handling was fixed.
5. No automated tests existed at handoff. Since 2026-10-12: `recorder/test_recorder.py` (unittest) and `backend/tests/` (pytest; run with the `uv run --no-project --with ...` command in `test_slip_angle.py`'s docstring). Everything older is still untested.

---

## 6. Next steps and open questions at the handoff (historical)

> Items 2 (test suite) and 3 (lap-time keying) are done. Current open work is listed per area in the
> docs under [`docs/`](README.md) and in `DevNotes.md`.

1. **Have the user rebuild and eyeball the β chevron** on real laps in-game data (esp. a lap with sustained oversteer). Tune `SD_THRESH=0.12°`, colour scale `/1.7°`, default gain ×5 if needed.
2. **Add a real test suite** (pytest for `compute_body_slip_deg` synthetic car + refusal cases, `_lowpass_filter`, projection/heading, lap slicing; Playwright/jsdom smoke test + axe for the UI). Synthetic-car recipe: 100 Hz, 55 m/s, left arc/right arc with β up to ±6°, 10 Hz position, test both yaw sign conventions.
3. Fix `_read_lap_time_events` keying (event i belongs to the lap *ending* at crossing i, i.e. lap number of the previous Lap row; first event may be 0.000).
4. Reconcile ports/defaults: pick one llama-server port (user's actual: 8000) and update `lmu-coach.config*.json`, `docker-compose.yml` fallback, and the launcher health URL together. **Ask the user which is canonical.**
5. In-game re-verification of recorder session exit/join auto-stop and the Record tab log stream.
6. Optional: persist β exaggeration per user config; pass `body_slip_deg` stats (e.g. per-corner peak β, rotation vs. apex) into the grip report for the LLM.
7. Native-file support for β is impossible without yaw rate (could approximate from lateral G/speed, but that approach was previously rejected as unusable — do not silently reintroduce).
8. Ask the user whether they still want the Unsloth answer / ROCm migration guide.

Open questions: canonical llama-server port; whether Qwen3.8 model path in `lmu-coach.config.json` is final; whether distribution to other users is imminent (affects packaging, `.env` handling, README).

---

## 7. User preferences and corrections

- Windows 11 + PowerShell; **PowerShell has no `&&`** (use `;`/separate lines). Uses `uv` for the recorder venv. Runs Docker Compose himself ("the user does their own docker compose rebuilds"). Reminder worth giving after backend changes: `docker compose down` then `up -d --build` (stale container once made a new version look broken).
- Wants **zipped deliverables of only changed files, laid out to unzip over the project**, with a short explanation of *what* changed and *where*. For small fixes they sometimes say "I can do it myself" — then just show where/how to edit.
- Wants honesty about verification: say what was tested vs assumed, and flag estimated vs measured quantities.
- Retain information/readouts/graphs/functions during visual redesigns; only layout/visuals change.
- Don't rewrite things that work: "The original implementation of recorder.py … worked just fine" — extend, don't replace.
- Corrections they made: the **"mobile + dockable frame" = telemetry panel (ground speed, yaw, balance, stats)**, while the **"50 % bigger" frame = brake/throttle/steering HUD**; fonts for readouts 20 % bigger; zoom +/- buttons were too far from the bar; chevron must persist when paused; map mirrored/Road Atlanta direction; lap times rounded to 0.1 s; OS/US readout was 100 % OS on a file where it shouldn't be (they asked where US/Neu/OS values come from — they come from the front-minus-rear mean slip-angle delta); "Just respond got it" for FYI messages (keep replies minimal when told).
- Likes step-by-step guides for infra work (Ollama→llama.cpp style).
- Commit trailers (when committing): `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>` and `Claude-Session: https://claude.ai/code/session_019PwkBbwnBPirt9qzDWznVm`.
- Style seen in code: heavily commented "BUG FIX / PREVIOUSLY … Fix:" blocks explaining *why*; keep that habit for non-obvious changes.

---

## 8. Odd-but-intentional things in the code

- `_lowpass_filter(..., sample_hz=100.0)` is hard-coded to 100 even though `full_len` may be 10 Hz: it runs on the **raw 100 Hz** arrays *before* interpolation/slicing. Don't "fix" it to `pos_hz`.
- `yaw_raw_full` (unfiltered) feeds `compute_body_slip_deg` (needs the integral); `yaw` (filtered, lap-sliced) is only used for straight detection.
- `W_HEAD` scales with `pos_hz` (≈0.2 s each side) so heading smoothing is time-based.
- Heading uses screen-Z (already negated) → canvas angles; don't negate again (double negation = rotation, not mirror).
- Frontend negates `G Force Long` for display; backend leaves it positive-under-braking.
- `0.12°` / `1.7°` thresholds for OS/US colour replaced `0.002 rad` / `0.03 rad` — same numbers in degrees (0.002 rad = 0.115°, 0.03 rad = 1.72°).
- Slip-gain exaggeration applies only to the **drawn** chevron; the label always shows the true β. Cap ±60° is only a drawing guard (lap 1's spin reaches ±176° in the data).
- GU uses the 95th percentile on purpose (not max). The 1.5 cap is for display sanity.
- Grip profile file names contain spaces/underscores from the car name (`Akkodis ASP Team 2026 _78_WEC.json`).
- `recorder.py` has `--selftest` and `_probe_methods()` that time DuckDB insert methods — kept so a slow-insert regression on the user's PC can be re-measured.
- `.stop_requested`, `.<name>.duckdb.tmp`, `.<name>.spool(.part)` are dotfiles in the output dir by design; they are recovered at startup, never shown in the UI list.
- Canvas drawing colours are literals in JS and must be kept in sync with CSS tokens in `:root` (see `DESIGN.md`).
- `lmu-coach.config.json` in the repo contains the user's real launcher path and the Qwen3.8 model path (not the example file).
- Backend filter/slice rule: *full-length first, slice last* — any new per-sample channel must be interpolated with `_interp_to_length(raw, full_len)` before `[s_idx:e_idx+1]`.

---

## 9. Files created / changed in the chat (one line each)

Backend (`backend/`)
- `app/main.py` — FastAPI app; `/trackmap` builds projection, heading, driven-line channels, filters, balance, slip ratio, ABS/TC, `slip_delta_deg`, `body_slip_deg`.
- `app/telemetry.py` — loads laps from DuckDB (recorder + native), lap boundaries, channel lists (fixed pressure/temp table names, added `Susp Pos`).
- `app/vehicle_dynamics.py` — slip/yaw summaries; new `compute_body_slip_deg`.
- `app/tire_model.py` — probabilistic per-axle slip-angle model, temp/pressure/load relationships, grip utilization + cornering efficiency.
- `app/grip_profile.py` — per-car JSON profile accumulation incl. tyre model.
- `app/grip_analysis.py` — ABS/TC events, wheel slip, combined G, understeer signatures, report builder.
- `app/coach.py` — LLM client (OpenAI-compatible; llama.cpp), system prompt, follow-up messages, `LLMError/LLMUnavailable`.
- `app/coach_solved.py` (12/12/2026) — the solved laps for the coach: `solved_laps_for` gathers the ideal lap on the analysed lap's line (computed if not cached, 90 s bound) and the cached optimal line (cache only, 30 s bound) through the same route functions as `/ideal-lap` and `/optimal-line`; `summarise_solved` turns them into a compact `solved_laps` block of the grip report (headline numbers, up to 6 corners with material gain, caveats; model estimates with ranges and confidence). `/analyze` takes `include_solved` (default true; the Coach tab's "Include ideal lap and optimal line").
- `app/track_db.py` — track/layout registry + corner reference points.
- `app/static/index.html` — whole UI (redesigned): map, HUD, traction circle, graphs, Coach/Record/Settings, lap chips, β chevron, slip-gain selector; since 10/25/2026 also the Top-down/Chase view switch and the chase view (inline `<script type="module">`, `window.Chase`); since 11/4/2026 the telemetry panel's Size row and docked/floating resizing (`window.PanelSize`, scale separate from size); since 11/6/2026 the Compare tab (`window.CMP`: up to 4 ghost laps of the same track, class, layout and coordinate system, from this or other files; live time delta, Same time / Same distance, ghost lines and markers on the map, "Time vs ghost 1" overlay, six overlaid traces over your lap distance with synced zoom, ghost cars and lines in the chase view); since 11/21/2026 Keep laps (`window.KEEP`): "Keep laps…" at the end of the lap bar (chips become toggles with `aria-pressed`; disabled with the reason in its title for LMU exports and kept files), a `<dialog id="keep-dlg">` naming each kept file, per-lap results, and only when `all_checked` a separate "Delete recording…" whose warning (Cancel is the default) sends `confirm` = the file name via "Delete permanently"; afterwards the kept lap opens. Session group "Reference laps" renamed "Kept laps" (tag "kept"); chips of laps kept from the open file show KEPT. Since 12/4/2026 the ideal inputs in the Compare tab (`idealInputsOnLine`, `inputNotes`, `inputHover`): the ideal's throttle / brake / steering reference dashed in `--ghost-ideal` on the Throttle / Brake / Steering graphs (steering labelled "reference"), ABS ticks and TC band, a note per input not shown, the corner input lines in the ideal table's detail rows with a hover / focus marker on the graphs; tests read `CMP._plotted(id).marks` / `.dash` and `CMP._idealInputs()`. No HUD marker yet.
- `app/session_index.py` (11/2026) — `/sessions/index`: one entry per file (metadata, lap tables and Lap Dist only; `layout_len_m` = median over complete laps of the largest raw Lap Dist), cached per file while mtime and size are unchanged.
- `app/ideal_lap.py`, `ideal_store.py`, `ideal_car.py`, `ideal_state.py`, `ideal_solver.py` (11/2026) - the ideal lap (design `docs/superpowers/specs/2026-11-10-ideal-lap-design.md`; gate decision §16): per-file reductions, fit groups (track scope, else car scope; a kept lap is not counted with its original), the car model (load model, axle grip, braking/traction, drag, measured power), the speed solve at the levels at least / expected / ceiling, the envelope with your driven lap, per-corner rows and the endpoint payload. UI: the Compare tab's "Ideal lap (this car, this line)" button and card (`CMP.addIdeal`, a special ghost outside the four slots, colour `--ghost-ideal`). Tools: `tools/ideal_lap_report.py` (validation report; old-recorder pairs `excluded_legacy_recorder`), `ingest_sessions.py --ideal-lap`. Tests: `tests/test_ideal_*.py`, `tests/ui/test_ideal_lap.py` (server with `UI_IDEAL_FAKE=1`: a fake store, the rest real).
- `app/ideal_inputs.py` (11/2026) - ideal driver inputs, phase 1-lite (design `docs/superpowers/specs/2026-11-24-ideal-inputs-1lite-design.md`): brake / throttle / steering maps fitted per recording (held-out scores even -> odd laps; since 12/3/2026 `INPUTS_VERSION` 2: coast = -drag(v) + c0 with c0 = min(0, median) over >= 5 coast samples, brake fit/score skip samples within 0.2 s of ABS, steering keeps two lags: `gate_lag_s` for I3 (measured-slip form, 0 s on the real files) and the served `lag_s` of the understeer map, 0.08-0.20 s; since 12/4/2026 `INPUTS_VERSION` 3, user decision D1 = C5: the served steering reference adds r(Lap Dist), the median per 2 m bin over the file's OTHER laps of the base map's residual (>= 2 laps per bin, 10 m smoothing, never the analysed lap's own row; same track and layout only; per-lap rows in the map cache, `maps.steer.residual` summary in the API); errata at the end of the design), the ideal pedals on the line (brake absolute, throttle by binding code + delta form, steering reference only), "reproduce your lap" (throttle TC-zone gate), per-corner events and lines, the `inputs` block of `/ideal-lap` (`ideal_lap.analyse_lap(input_maps=...)`). Tests: `tests/test_ideal_inputs_*.py` (T12-T14 on `synthetic_ideal.py`'s known maps), `tests/test_ideal_report_rows.py` (I-rows). Tools: `ideal_lap_report.py --inputs` (rows I1-I8, PROBE comparison) and `IDEAL_INPUTS_RUN_ALL.ps1` (the §7 file list, output in `%TEMP%\ideal_inputs_report.txt`).
- `app/track_corridor.py`, `line_geometry.py`, `line_validate.py`, `grip_envelope.py`, `optimal_line.py`, `optimal_line_file.py`, `optimal_line_api.py` (12/2026) - the optimal line (design `docs/superpowers/specs/2026-12-04-optimal-line-design.md`, §11 R1-R12; write-up `docs/optimal-line.md`): track corridor from Path Lateral / Track Edge with scoring retime, kerb rule and R10 driven width + 0.5 m (`data/track_reference/<slug>.corridor.json`, built by `BUILD_TRACK_REFERENCE.ps1 --corridor-only`; survey laps in `survey_laps.json` via `--survey`), 3D line geometry with bank offsets `gy0` / `gz0` added in `ideal_solver.py` (default 0: ideal lap unchanged), V-C1 / V-G scoring, R11 lateral and R12 yaw envelopes (`CappedCar`), the minimum-time optimiser (min-curvature start, adjoint gradient, B-spline controls, sectors, splice, apex probes, 2 ms rule, budget max(900, 162 s/km)), per-file run / cache / comparison / public grounding, and the read-only endpoint. `track_topography.py` gained the optional `camber2`. Stage 2 (offline research tool, not integrated: fails V-D1 and V-D3 per corner; the app serves stage 1): `car_identify.py`, `slip_envelope.py`, `optimal_line_ocp.py`, `optimal_line_s2check.py`, `OPTIMAL_LINE.ps1 --stage2-check` / `--stage2-corners` (design `2026-12-11-optimal-line-stage2-design.md`, findings `docs/superpowers/spikes/optimal-line-stage2/2026-12-12-vd1.md`). UI: the Compare tab's "Optimal line" button and card, `--ghost-optimal`, the map's "Track edges" toggle. Tool: `tools/optimal_line.py` + `OPTIMAL_LINE.ps1`. Tests: `tests/test_track_corridor.py`, `test_line_geometry.py`, `test_optimal_line*.py`, `tests/ui/test_optimal_line_ui.py`.
- `app/lap_cut.py` (11/2026) — Keep laps: cuts one lap (+3 s margins) of a recorder file into its own file in the kept-laps folder (64 KiB blocks, metadata `KeptFromFile`/`KeptLap`/`KeptLapTime`/`KeptAt`/`GateDue`/`KeptTyreContext`), `kept_name`, and `check_kept` (one complete lap, same lap time within 1 ms, same time axes), used by the keep and delete routes.
- `app/static/fonts/*` + `LICENSES.txt` — bundled Fira Sans/Code (OFL).
- `app/static/vendor/` (10/25/2026) — three.js 0.186.1 (`three/three.module.js`, `three/three.core.js`, `LICENSE`) and GSAP 3.15.0 (`gsap/gsap.min.js`, `LICENSE` notice), byte-exact from npm, loaded only when the chase view is opened. `.gitattributes` (root) keeps them `-text` so git does not rewrite their line endings.
- `app/vehicle_pose.py` (10/25/2026) — detects the `Ori R..` convention from data; pitch/roll and the body basis per sample.
- `app/track_topography.py` (10/25/2026) — ground probes (pose + ride height per wheel), per-track grid fit (height, bank, paint), lookup, build/save/load of `*.topography.json`.
- `app/trackmap_elevation.py` (10/25/2026) — the `/trackmap` elevation block: `driven_line.y/pitch_deg/roll_deg`, edge heights, the 3D `surface` ribbon, `elevation.source/note`.
- `tests/synthetic_track.py` (10/25/2026) — a hilly, banked synthetic ring written as a recorder file with known ground truth (used by the topography, `/trackmap` and UI tests).
- `tests/ui/` (10/25/2026) — Playwright browser tests of the chase view (`conftest.py` starts the backend on synthetic sessions, `serve_for_ui.py`, `test_chase_view.py`); skip cleanly without Playwright/Chromium. Since 11/21/2026 `test_keep.py` (Keep laps UI, Delete with warning) on the `keep_server` fixture: its own backend per test over WRITABLE tmp sessions/kept folders.
- `requirements.txt`, `Dockerfile` — python:3.12-slim, uvicorn on 8000.

Recorder (`recorder/`)
- `recorder.py` — THE recorder (HF1 format; merged from the old v4 `recorder.py` and `recorder_hf.py` on 2026-10-19). Records every session it finds by itself, saves on garage/quit/freeze and picks up the next one. follows the game's updates (tick-synced, ~100 Hz, ~1 % CPU; `--poll-hz N` polls at a fixed rate instead) with one sample per game tick, extra tyre-model channels, official lap times, full-session DuckDB via CSV+COPY, .tmp/.spool recovery (a leftover `.spool_hf` is still recovered), stop file `.stop_requested`, `--probe`, `--selftest`, `--recover`. Since 10/25/2026 also the pose channels `Pos Y`, `Ori R0X..R2Z` and `Other Cars` (§4.6).
- `recorder_control.py` — host agent (port 8420): recorder subprocess, SSE logs, config, path checks, LLM health/auto-start, GuardMiddleware.
- `START_RECORDER.ps1` — `uv sync; uv run recorder.py` (standalone launch; passes arguments through, e.g. `--probe 30`, `--poll-hz 1000`).
- `START_RECORDER_CONTROL.ps1` — launches the host agent.
- `test_recorder.py` - the recorder's tests (`cd recorder; uv run python -m unittest test_recorder`).
- `pyproject.toml`, `uv.lock`, `pyLMUSharedMemory/*` — deps and vendored shared-memory bindings (base upload; not edited by us).

Root
- `docker-compose.yml` — backend service, mounts, LLM env fallbacks.
- `.env` / `.env.example` — `LMU_TELEMETRY_PATH` etc.
- `lmu-coach.config.json` / `lmu-coach.config.example.json` — stack config (user's real vs template).
- `DESIGN.md` — design tokens/layout/accessibility reference for the redesign.
- `DevNotes.md` — user's own dev log (not ours; contains the 9/18–9/19 notes on zeroed tables and the viewer error).
- `data/grip_profiles/*.json` — accumulated profiles (Akkodis ASP #78, Proton #88).
- `data/track_reference/*.topography.json` (10/25/2026) — per-track topography for the chase view, built by `backend/tools/BUILD_TRACK_REFERENCE.ps1`; read-only at run time. As of the 12/12/2026 rebuild, Barcelona, COTA, Daytona, Road Atlanta and Sarthe have real heights (from recordings with `Pos Y`) and all files carry `camber2`; Fuji, Imola and Sebring are still paint-only (no recording with `Pos Y` yet). The rebuild moved Barcelona and Sarthe from paint-only to heights and shifted COTA / Road Atlanta heights by up to 0.35 / 0.62 m, so ideal-lap grade for recordings without `Pos Y` and the `/trackmap` 3D surface changed on those tracks.
- `data/track_reference/*.corridor.json` and `survey_laps.json` (12/2026) - per-track corridor and the survey-lap list for the optimal line; read-only at run time (`survey_laps.json` is `{"entries": []}` until a survey lap is listed). `data/track_reference/public_laptimes.json` (the imported public lap-time sheet) is third-party data and is not committed.
- `.gitattributes` (10/25/2026) — `backend/app/static/vendor/** -text`.
- `docs/HANDOFF.md` — this file.

Delivered zips in the chat (date order, layer with `unzip -o`): `lmu-coach-updated`, `recorder-fixed`, `backend-fixed`, `fixes-round3`, `lowpass-filter-fix`, `dynamic-range-fix`, `speed-abs-tc-graphs`, `balance-fix-and-ui-changes`, `tire-model-grip-utilization-traction-circle`, `recorder-overhaul`, `recorder-save-fix`, `-v2`, `-v3`, `recorder-py-v3.1`, `lmu-coach-settings-v1`, `lmu-coach-redesign-v1`, `lmu-coach-bodyslip-v1`. The repo snapshot delivered with this handoff already has all of them applied.

Test data used (not in repo): recorder file `Michelin_Raceway_Road_Atlanta-Akkodis_ASP_Team_2026__78_WEC-2026-09-26T06_11_13Z.duckdb` (laps 0–4; lap 1 contains a spin; lap 2 used for validation) and native LMU file `Michelin_Raceway_Road_Atlanta_P_2026-09-26T06_18_07Z.duckdb`.

---

## 10. Quick start for the new agent

```powershell
# repo root
copy .env.example .env        # set LMU_TELEMETRY_PATH to the recorder output dir or LMU's Telemetry folder
docker compose down; docker compose up -d --build   # UI at http://localhost:8080
cd recorder; .\START_RECORDER_CONTROL.ps1           # host agent on :8420 (Record tab, LLM auto-start)
# or standalone: .\START_RECORDER.ps1
```

Backend smoke test without Docker (Linux/macOS dev): `pip install fastapi duckdb numpy scipy httpx uvicorn pydantic`, then monkeypatch `app.main.OWN_SESSIONS_DIR` to a folder of `.duckdb` files and use `fastapi.testclient.TestClient` against `/sessions/sessions/<file>/trackmap?lap_number=2`.
