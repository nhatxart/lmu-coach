# Recorder and host agent

The recorder reads Le Mans Ultimate's shared memory on the Windows PC and writes one DuckDB file
per session. The host agent is a small local service that lets the web UI start and stop the
recorder and launch the local LLM server.

Code: [`recorder/recorder.py`](../recorder/recorder.py) (the recorder),
[`recorder/recorder_control.py`](../recorder/recorder_control.py) (the host agent),
[`recorder/pyLMUSharedMemory/`](../recorder/pyLMUSharedMemory) (vendored shared-memory mapping),
launchers [`START_RECORDER.ps1`](../recorder/START_RECORDER.ps1) and
[`START_RECORDER_CONTROL.ps1`](../recorder/START_RECORDER_CONTROL.ps1).
Tests: [`recorder/test_recorder.py`](../recorder/test_recorder.py) and, on the backend side,
[`backend/tests/test_recorder_file.py`](../backend/tests/test_recorder_file.py).
Plan of the high-frequency recorder:
[`2026-10-12-hf-recorder-and-tyre-gauge.md`](superpowers/plans/2026-10-12-hf-recorder-and-tyre-gauge.md).

---

## 1. What it does

- Finds the player's car in the scoring data (`mIsPlayer`) and its telemetry slot (`mID`).
- Records every session it sees on its own. A session ends when you go back to the garage, quit,
  the vehicle slot changes, the game clock runs backwards, or the clock stops for more than 2 s
  (`FREEZE_TIMEOUT_S`). It is then saved, and the recorder waits for the next one. Sessions with
  fewer than 200 samples (`MIN_SAMPLES`) are discarded.
- Writes the same table layout as LMU's own DuckDB telemetry export (`metadata`, `channelsList`,
  `eventsList`, `GPS Time`, one table per channel, event tables), so the files also open in the
  community [telemetry visualizer](https://lamerman.github.io/telemetry-visualizer-for-lmu/) and
  the backend reads both kinds the same way. The visualizer originally failed with
  `Table with name eventsList does not exist`; matching the export layout fixed that.
- Marks a channel LMU leaves at zero for the whole session as `unpopulated_by_lmu` in
  `channelsList` instead of writing fake data.

## 2. Method

### 2.1 Time base and polling

- **Every row is stamped with the game clock `mElapsedTime`** (about 100 Hz), the same clock
  LMU's own export uses. The scoring clock `mCurrentET` updates at about 5 Hz and would round lap
  times to 0.1 s, so it is never the master clock.
- **Lap times are LMU's official `mLastLapTime` (1 ms)**, accepted when it arrives within 3 s of
  the crossing (`OFFICIAL_LAP_WINDOW_S`) and agrees with the clock difference within 50 ms
  (`OFFICIAL_LAP_TOLERANCE_S`).
- **Default polling = tick-sync** (`TickSync`): sleep until just before the next ~10 ms game
  update (the period is learned from arrivals), then watch the player's `mElapsedTime` in the live
  shared memory every ~1 ms (one double, no copy) and copy the 317 KiB block only when the clock
  moved. If the clock does not move for 50 ms (pause, menu, loading) it polls anyway so the freeze
  and garage detection keep running.
- `--poll-hz N` polls at a fixed rate instead (`DEFAULT_POLL_HZ` 1000 when fixed). `--probe N`
  measures caught updates, skipped updates, CPU, loop time and wake-up lateness for N seconds
  without recording.
- **The recorder runs at normal priority.** LMU runs at High priority; a sleeping thread below it
  waits for a core when it wakes. `--low-priority` exists only to reproduce that loss.
- A save that missed more than 2 % of the game's updates (`SKIP_WARN_FRACTION`) prints a
  WARNING. `metadata` records `PollMode` and `SkippedTicks` (clock steps of 15 ms or more).

### 2.2 Channel rates

| Rate | Channels |
|---|---|
| 100 Hz, one row per game tick | position, speed, inputs, G forces, yaw rate, wheel speeds, slip angles, suspension, RPM, the extra tyre channels below, `Brake Pressure` |
| 10 Hz (`SCORING_DECIMATE`, a game-time gate of `SLOW_PERIOD_S` 0.1 s) | GPS, `Lap Dist`, `Path Lateral`, `Track Edge`, tyre thermals, the pose channels, `Other Cars` |
| On change | `Gear`, `ABS`, `TC`, `In Pits`, `Lap`, `Lap Time`, `Rear Brake Bias`, `Steering Wheel Range`, `Visual Steering Wheel Range` |

LMU updates `Lap Dist`, `Path Lateral` and `Track Edge` with its scoring data at 5 Hz; written on
the 10 Hz gate, each value appears about twice. The backend removes those repeats
([telemetry and laps](telemetry-and-laps.md#22-the-5-hz-scoring-hold)).

### 2.3 Channels LMU's own export lacks (the "HF1" format)

- Per-wheel **slip angle** = `atan(mLateralGroundVel / mLongitudinalGroundVel)` (radians,
  FL, FR, RL, RR), **yaw rate** = `mLocalRot.y` (rad/s), local velocities, suspension force,
  camber, toe, patch and ground velocities, tyre deflection, surface type, wear, carcass and
  three-zone tyre temperatures, downforce, ride heights.
- Tyre load, lateral and longitudinal force and Grip Fraction where the game provides them.
  **LMU fills these for Hypercars only**; every LMGT3 recorded has them at zero (a game-side
  limit, also reported by other tools). See [tyre model](tyre-model-and-grip.md#11-tyre-forces-by-class).
- **Pose** (recordings from 10/25/2026): `Pos Y`, the raw orientation matrix `Ori R0X..R2Z`, and
  `Other Cars` (other cars' positions, lap distance, pits flag). `metadata` `PoseChannels = "1"`.
- **Driver-input settings** (recordings from 11/26/2026): `Brake Pressure` per wheel (unit
  `raw (0-1 now; LMU plans kPa)`), and on-change `Rear Brake Bias`, `Steering Wheel Range`,
  `Visual Steering Wheel Range`. `metadata` `InputChannels = "1"`. Not yet checked in game.
- `metadata` holds track, car, vehicle class, game version, temperatures and the setup.
  `RecordedBy` = `lmu-coach-recorder hf1`; the backend recognises HF files by it.

The full channel table, units and schema are in [`HANDOFF.md` §4.2 and §4.6](HANDOFF.md#42-channel-meanings-and-units).

### 2.4 Saving

- Rows are buffered in memory for the session, then written as CSV and loaded with DuckDB's
  `COPY`. Row inserts were measured at about 0.36 ms per value on the development PC (minutes per
  session); `COPY` is orders of magnitude faster. `--selftest` re-measures it.
- The file is written as `.<name>.duckdb.tmp` and renamed at the end; a pickle **safety copy**
  (`.spool`) is kept while recording and recovered at the next start (`--recover` converts one by
  hand). A crash or Ctrl+C does not lose the session.
- Stopping uses a stop file (`recorder/.stop_requested`), checked every 0.1 s, not signals: on
  Windows `Popen.terminate()` is a hard kill and signal handlers never run. An early force-kill
  after 10 s destroyed a write; the host agent now waits for the save (`GRACEFUL_STOP_TIMEOUT_S`
  300 s).

### 2.5 The GPS frame

The recorder writes a pseudo-GPS: `GPS_REF + (position − first position of the session)` around
(35.37 N, 138.92 E). Every file's GPS frame is therefore shifted by where its recording began; the
backend adds that origin back ([telemetry and laps §3](telemetry-and-laps.md#3-coordinates-one-frame-per-track)).

## 3. Decisions and why

| Decision | Why |
|---|---|
| One recorder (10/19/2026): the high-frequency "HF1" recorder became `recorder.py`, the older v4 recorder was retired | HF1 already did everything v4 did plus one sample per tick, tyre channels and official lap times. Launchers and the stop-file protocol were kept. |
| Tick-sync at normal priority is the default | A/B on a real drive with `--probe 30`: tick-sync at below-normal priority caught 91 Hz with 286 skipped updates; at **normal** priority 100 Hz with 6 skipped and 1 % CPU; fixed 1000 Hz caught 100 Hz but used 96 % of a core, which made the game stutter. (DevNotes 10/21/2026.) |
| Stop file, not signals | See §2.4. |
| CSV + `COPY` | See §2.4. |
| Unpopulated channels flagged, not faked | A GT3 file with all-zero tyre-force tables once looked "populated" to a flag-only scan; checks look at the values now. |
| Settings channels as on-change events | They change only when the driver adjusts them: one row per change, with the exact time of a mid-lap bias change. |

## 4. Host agent (`recorder_control.py`, port 8420)

A FastAPI service on the PC. It exists because the backend runs in Docker, and a container can
neither read Windows shared memory nor start programs on the host.

- Endpoints: `/ping`, `/status`, `/start`, `/stop`, `/logs/stream` (server-sent events, last 500
  lines), `/config` (GET, PUT), `/paths/check`, `/llm/status`, `/llm/ensure`.
- **Record tab** in the web UI: start and stop the recorder, live log.
- **LLM auto-start:** when you press Analyze, the UI calls `/llm/ensure`; the agent polls the
  configured `health_url` and runs your launcher script (`llm.launcher_path`) if no server answers.
- **Config:** `lmu-coach.config.json` (path from `LMU_COACH_CONFIG`), sections `host_agent`,
  `llm`, `recorder`, `stack_paths`; template `lmu-coach.config.example.json`. The Settings panel
  imports and exports it.
- **Security (`GuardMiddleware`):** the Host header must be localhost / 127.0.0.1, the `Origin`
  must be in `host_agent.allowed_origins`, CORS only for those. A web page must not be able to
  launch programs on your PC.

Run one of `START_RECORDER.ps1` and `START_RECORDER_CONTROL.ps1`, not both: nothing stops two
recorders from each writing a file.

## 5. How it is tested

- `recorder/test_recorder.py` (unittest, `cd recorder; uv run python -m unittest test_recorder`):
  72 tests as of 11/26/2026. Tick-sync against a fake clock (few looks per tick, no missed tick,
  gives up when frozen, learns a 10.4 ms game, falls back without a live clock), the polling loop
  against a fake game, official lap times, spool recovery including legacy `.spool_hf`, the
  stop-file name pinned against `recorder_control.py`, the input channels (100 Hz wheel table,
  all-zero flag, change-only events, a pre-11/26 safety copy still converts).
- `--selftest` writes a synthetic 5-minute session (with pose channels and 60 other cars) and
  checks the write path.
- `backend/tests/test_recorder_file.py` runs the recorder's real 10 Hz gate over skipped, odd and
  paused ticks and requires the backend's replay to pick the same rows.
- Real-drive measurements are in DevNotes (10/21/2026 probe tables).

Lesson recorded in DevNotes: the first tick-sync tests passed on a fake clock while the mode lost
44 % of the ticks in the game. Polling changes need a `--probe` on a real drive.

## 6. Limits and open items

- Windows only (shared memory).
- Not checked in game: whether `Brake Pressure` is filled for every class and really 0-1, whether
  `Rear Brake Bias` follows a live change, the steering-range units, whether a garage start writes a
  real-looking 0 bias row; `Other Cars` may be empty outside race / AI sessions.
- No single-instance lock (two recorders can run at once).
- The host agent does not expose `--poll-hz`.
