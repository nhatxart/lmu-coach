# backend/tools

Command-line tools that run the backend's own code on your recordings. You don't need Docker or the LLM for any of them.
Each `.ps1` wrapper can be run from any folder. It calls `uv` with the backend's pinned `requirements.txt`, so there is no venv to manage.
The first run downloads the packages, and later runs use uv's cache.

| Tool | Writes? | What it's for |
|---|---|---|
| `INGEST_SESSIONS.ps1` | grip profiles (only with `--save`) | Folds many sessions into the per-car grip profiles at once |
| `VALIDATE_TIRE_MODEL.ps1` | nothing | Checks how accurate one car's tyre model is and prints a scorecard row |
| `LIST_LAPS.ps1` | nothing | Shows each file's laps as the backend sees them |
| `DETECT_TRACK_CORNERS.ps1` | corner maps (only with `--save`) | Finds each track's corners from curvature and compares them with the official turn count |
| `BUILD_TRACK_REFERENCE.ps1` | `data/track_reference/*.json`, `*.topography.json` | Builds each track's reference (corners, complexes, names) from OpenStreetMap + LMU names + your laps; `--fetch` downloads OSM once for a new track. Also builds the track's topography (height, banking, kerb/grass/gravel paint for the 3D chase view) from the recordings; `--topography-only` does just that, `--no-topography` skips it. Height needs recordings made with the recorder from 10/25/2026 on (pose channels); older ones give paint only. Kept laps in `--reference` (default `data/reference_laps`; `--reference=` turns it off) feed the topography too, once: a kept lap whose original is still in `--sessions` is skipped. Other files in that folder and the corner build are not affected. Also builds the optimal line's track corridor (`*.corridor.json`; `--corridor-only` does just that, `--no-corridor` skips it) and lists survey laps (`--survey FILE[:n,n]`, see OPTIMAL_LINE.ps1 below) |
| `CHECK_TIRE_FORCES.ps1` | nothing | Checks whether a recording has usable tyre-force channels |
| `COMPARE_LOAD_SOURCES.ps1` | nothing | Pilot: does Susp Force give the same grip numbers as the game's Tire Load? (needs a car that has both) |
| `MF_EXPERIMENT.ps1` | nothing | Tyre model v3 experiment: which state factors (load, temp, pressure, wear, camber) improve held-out prediction of the game's true mu? |
| `CLASS_COLLAPSE.ps1` | nothing | Tyre model v3 experiment: how much should a car lean on the pooled curve of the other cars of its class (works for LMGT3, which has no tyre forces)? |
| `IDEAL_LAP_REPORT.ps1` | nothing (JSON only with `--json`) | Validation of the ideal lap (V1-V15 per pair); with `--inputs` also the ideal inputs rows I1-I8 of the file |
| `IDEAL_INPUTS_RUN_ALL.ps1` | `%TEMP%\ideal_inputs_report.txt`, JSON per file | Runs `--inputs` on every file of the ideal-inputs validation list and saves the output |
| `OPTIMAL_LINE.ps1` | optimal-line caches in `data/grip_profiles/optimal_line/` (`--file` / `--all`) | The minimum-time line per recording and its comparison with your laps (`--file`, `--all` overnight, `--report` with the public-lap-time gate V-T5), the geometry gates (`--validate`) and the stage-2 checks. Corridor first: `BUILD_TRACK_REFERENCE.ps1 --corridor-only`; survey laps with `--survey FILE[:n,n]` |
| `EXPORT_CAR_MODELS.ps1` | `docs/car_models/*.stl` | Writes the chase view's GT3, Hypercar, LMP2 and LMP3 models as STL files (1:1 and 1:43, millimetres) to check in a 3D-printer slicer. Needs Node.js, not uv |

None of these tools ever modify `data/sessions/*.duckdb` or the kept laps in `data/reference_laps`. They open them read-only.

An empty value has to be written as `--reference-dir=` (or `--reference=`): Windows PowerShell 5.1 drops a bare `""` argument before Python sees it.

---

## INGEST_SESSIONS.ps1 — bulk grip-profile update

This makes the same profile update that pressing **Analyze** makes, without the LLM, for every matching file.

- **Tyre model:** every lap of every file goes in, including the unfinished last lap. Laps slower than 115 % of the file's fastest real lap are skipped (out-laps and in-laps). The profile remembers `<file>#<lap>`, so a re-run never adds a lap twice.
- **ABS / TC / slip baselines:** these take real laps only. A real lap is complete and at least 85 % of the file's median lap time. That rules out the unfinished last lap and a mid-lap join, which would skew peak G and slip. The baseline step has no dedup of its own, so finished files are recorded in `data/grip_profiles/.ingest_ledger.json` and skipped on the next run.

- **Kept laps:** the kept-laps folder (`--reference-dir`, default `data/reference_laps`) is read too, so cleaning out `data/sessions` after keeping laps loses nothing. A kept lap counts once. Its tyre data goes in under its original recording and lap number, so it is never added twice, with or without the original. Its baselines are skipped (`baselines: kept lap, skipped (...)`) while the original is in the sessions folder or in the ledger. Once the original is gone and was never ingested, the kept lap counts. `--reference-dir=` (empty) turns this off.

The tool picks files by the UTC stamp in the file name (`...-2026-10-18T04_57_04Z.duckdb`). A kept lap's name carries its original's stamp (`... L9 1m42.983-2026-10-19T23_18_37Z.duckdb`), so `--month`, `--since` and `--until` pick it with its original.

```powershell
cd backend\tools
.\INGEST_SESSIONS.ps1 --month 2026-10                       # dry run: shows what would change
.\INGEST_SESSIONS.ps1 --month 2026-10 --save                # write it
.\INGEST_SESSIONS.ps1 --since 2026-10-14 --until 2026-10-18 --save
.\INGEST_SESSIONS.ps1 --files "Fuji*" --save                # glob on the file name
.\INGEST_SESSIONS.ps1 --files "Fuji*" --tyre-only --save    # tyre model only, ledger untouched
.\INGEST_SESSIONS.ps1 --month 2026-10 --tyre-only --migrate --save   # also fold old livery-named profiles into the model profile
```

- It's a **dry run unless you pass `--save`**. Check the output first.
- **Relative folders:** the wrapper runs from the repo root, so a relative `--sessions-dir`, `--reference-dir` or `--profiles-dir` is read from there, not from the folder you are in. Give a full path when in doubt.
- **Backups:** `--save` first copies every profile and the ledger to `data/grip_profiles/backups/<timestamp>/`. To undo a run, copy that folder's files back.
- **Stop the backend first** (`docker compose down`). It reads and writes the same profile files. Restart it afterwards (`docker compose up -d --build`).
- **Profile key (tyre model v3):** profiles are named after the car **model** (`BMW M4 LMGT3.json`), found the same way `/analyze` finds it, so every livery of a model shares one file. A car without a profile gets a new one.
- **Tyre grid:** the tyre bins are built from files loaded at 50 Hz (`tire_model.TIRE_GRID_HZ`), exactly like `/analyze`. The ABS/TC baselines keep the 20 Hz coaching load.
- **`--migrate`:** folds the old livery-named profiles (`Team WRT 2026 _69_LP.json`) into their model profile. The ABS/TC/slip lists are concatenated (newest 200 kept) and `lap_count` is summed. Which model a livery belongs to comes from the metadata of the files in `--sessions-dir`. With `--save` the livery files are **moved** into the backup folder, never deleted. Run it once after upgrading to v3, together with `--tyre-only` if you do not want to touch the ledger.
- **`--label-only`:** does nothing since v3. The load source of each lap (`Tire Load`, `Susp Force`, `Susp Pos (calibrated...)` or `none`) is stored at ingest and shown to the LLM as `load_normalization`.
- **Old profiles:** a profile from tyre model v1 or v2 loses its tyre samples when loaded, because v3 stores per-lap bins instead of raw samples. This is by design. Its baselines are kept. Re-ingest the recordings to rebuild the tyre model.
- The profile summary at the end prints, per axle, the model used, peak slip, its 90 % interval, confidence and prior, and how long the fit took.

Typical output per file:

```
== Michelin Raceway Road Atlanta-Ferrari AF Corse 2026 _50_WEC-2026-10-18T04_57_04Z.duckdb
  car=Ferrari AF Corse 2026 #50:WEC (NEW profile) track=Michelin Raceway Road Atlanta
  baselines: +8 laps (not real laps: [8])
  tyre model: +laps [1, 2, 3, 4, 5, 7, 8] +samples/axle 1549
```

---

## VALIDATE_TIRE_MODEL.ps1 — how good is the tyre model?

This is read-only. It re-extracts the laps a car's tyre model was built from, then runs four tests:

| Test | Question | How to read it |
|---|---|---|
| **(a) ground truth** | Does our grip proxy (lat G ÷ load ratio) match the game's own grip, Σ\|Tire Lateral Force\| ÷ Σ Tire Load? | `r` near 1 and `curve-shape r` near 1 mean the proxy is right. The peak from the game's data should match the peak from the proxy. This only works for files that recorded tyre forces (so far the 10/2–10/4 Aston #007 and Cadillac #12 files). Otherwise it says "not testable". |
| **(b) held-out prediction** | Does a curve fitted on the other laps (or files) predict a new lap's grip from its slip angle? | It uses cornering samples only (slip > 1.5°). R² is the share of grip variation the slip angle explains, and RMSE is in grip units. Low R² means the curve is a good average but a poor sample-by-sample predictor. |
| **(c) bootstrap** | How much does the peak move if the laps are resampled? | It gives a 90 % interval for the peak and for the available grip. "peak observed in X %" near 0 means you've never driven past the peak, so the peak is only a lower bound. |
| **(d) CE vs lap time** | Do laps with higher cornering efficiency come out faster? | Spearman ρ per file. Negative means higher CE goes with a faster lap. A file needs ≥ 5 real laps. |

```powershell
cd backend\tools
.\VALIDATE_TIRE_MODEL.ps1 WRT                 # any unique part of the profile file name
.\VALIDATE_TIRE_MODEL.ps1 007_WEC --boot 100  # fewer bootstrap resamples = faster (default 200)
```

**(e) v3 model (50 Hz grid):** since tyre model v3 the validator also prints, from the profile's stored bins alone (no session files needed), the held-out R2 of the Magic Formula against the old slip-binned curve, per axle, on the proxy mu and, for cars that record tyre forces, on the game's true mu. It also prints the peak's 90 % interval, the confidence and the prior used, and the time of a full refit. Tests (a) to (d) keep the old 20 Hz grid so their rows stay comparable with earlier scorecards; the final output has one v2 row (20 Hz) and two v3 rows (50 Hz, front and rear). Profiles are named after the car model now, so use e.g. `BMW`, `Cadillac`, `Valkyrie`, `Ferrari`, `Genesis` or `Porsche`.

If the name matches several profiles (e.g. `Manthey`), the tool lists them. Use a longer piece, e.g. `_92_WEC`.
The last line is a markdown row. Paste it into the **Tyre model scorecard** table in `DevNotes.md` under a new dated heading, so accuracy can be compared over time. Run it after each ingest batch, or after any change to `tire_model.py`.

A WRT #69 run takes about 1–2 minutes, and most of that is (c) and (d). Both refit the model many times.

---

## LIST_LAPS.ps1 — laps per file

```powershell
.\LIST_LAPS.ps1                  # every file
.\LIST_LAPS.ps1 "*2026-10-18*"   # glob on the file name
```

```
Michelin Raceway Road Atlanta-Ferrari AF Corse 2026 _50_WEC-2026-10-18T04_57_04Z.duckdb
  Ferrari AF Corse 2026 #50:WEC | 9 laps | L0 2:01.463  L1 1:13.058 ... L7 1:12.885R  L8 0:14.080*
```

- `*` marks the unfinished last lap. It has no closing Lap event, so its time is wherever the recording stopped.
- `j` marks a lap shorter than 85 % of the file's median, usually a mid-lap join.
- `R` marks the reference lap: the fastest real lap. `/analyze` uses it by default, and the tyre model's 115 % cutoff is based on it.

---

## CHECK_TIRE_FORCES.ps1 — does this file have tyre forces?

```powershell
.\CHECK_TIRE_FORCES.ps1 "..\..\data\sessions\<file>.duckdb"
```

The output covers:
- The rate and row count of each force channel.
- Fy and Fz percentiles per wheel.
- The share of samples where a wheel's load is near 0 N (kerbs, wheel lift). The validator masks those.
- How well summed lateral force matches lateral G at different time lags. Lag 0 should be best, with r ≈ 0.9 or more.

A file that passes can serve as ground truth for test (a).

---

## COMPARE_LOAD_SOURCES.ps1 — can Susp Force replace Tire Load?

LMU writes zero Tire Load / Tire Lateral Force for the GT3 cars (BMW M4, Porsche, Mustang, ...), so their tyre model takes load from Susp Force (pushrod load). That substitute can only be tested on a car that has **both** channels plus the game's own lateral force. So far that means the 10/18 Hypercar files.

`powershell
.\COMPARE_LOAD_SOURCES.ps1 "*Genesis*" "*Ferrari AF Corse*"    # quote the globs
`

Per axle it prints the load correlation and the grip proxy against the game's mu for three load choices: none (raw lat G), Tire Load, and Susp Force. Use it again when you record an LMP2 or LMP3: if that class has both channels, you get a second check. A GT3 file is skipped because it has no true Tire Load.

---

## MF_EXPERIMENT.ps1 — which tyre-model factors earn their place?

Tyre model v3 fits a Magic Formula whose peak and stiffness are scaled by load, tyre temperature, pressure, wear and camber. This tool tests, on recordings that carry the game's own tyre forces (true mu), whether each factor makes the model predict **unseen** data better. It bins the laps like the profile ingest does, then leaves one file out (one lap out, for a car with a single file), fits on the rest and scores the held-out cornering cells (slip of 1.5 degrees or more) against the true mu.

```powershell
.\MF_EXPERIMENT.ps1 --sessions-dir C:\path\to\data\sessions --class Hypercar
.\MF_EXPERIMENT.ps1 --sessions-dir C:\path\to\data\sessions --files "*Valkyrie*"
```

It prints one table per car and axle: held-out R², the change from the previous factor, RMSE, and the factor status of the training fits (`fit` = fitted, `NI` = not identifiable, `AB` = at a bound). `NI` means the data could not test that factor; it is not the same as "fitted but no gain". It runs in seconds and needs recordings with Tire Load and Tire Lateral Force (Hypercars today).

---

## CLASS_COLLAPSE.ps1 - how much should a car borrow from its class?

Cars of one class (all LMGT3, all Hypercars) share tyre physics, so a car with few laps can lean on a Magic Formula pooled over the *other* cars of its class (the "class prior"). This tool measures how much leaning helps. The target is the **proxy mu** (lateral G / load), because LMGT3 cars record no tyre forces.

```powershell
.\CLASS_COLLAPSE.ps1 --sessions-dir C:\path\to\data\sessions --class LMGT3
.\CLASS_COLLAPSE.ps1 --sessions-dir C:\path\to\data\sessions --class Hypercar
```

Per axle and car it prints the car's own fitted peak slip and peak mu (at the class reference state, with the offset vs the class prior; `*` = the peak is beyond that car's data), then leave-one-lap-out held-out R2 for prior weights 0, 0.3, 1, 3 and 10. The prior for a car is always built from the other cars only. The line `BEST WEIGHT` is the weight with the highest mean R2 over the scored cars. A car with one lap cannot be scored (no training lap) and is shown as `n/a`; laps without a load channel (plain lateral G) cannot be pooled and are listed as left out.

**Read it with care:** the cars of a class were recorded on different tracks, so the track is mixed up with the car, and a lap held out from the same file as its training laps is an easy test for weight 0. Runs in about half a minute.

---

## IDEAL_LAP_REPORT.ps1 --inputs / IDEAL_INPUTS_RUN_ALL.ps1 - are the ideal inputs trustworthy?

The ideal inputs (the brake and throttle that would drive the ideal lap's speed; steering as a reference) come from maps fitted on one recording's laps. `--inputs` checks those maps on the file's own laps (design `docs/superpowers/specs/2026-11-24-ideal-inputs-1lite-design.md` section 7). It needs `--holdout odd`: the even qualifying laps are fitted, the odd ones tested.

```powershell
cd backend\tools
.\IDEAL_LAP_REPORT.ps1 --sessions-dir C:\path\to\data\sessions --fit 11-09T04_29_26 --sim 11-09T04_29_26 --holdout odd --inputs
.\IDEAL_INPUTS_RUN_ALL.ps1                                   # the whole list, output in %TEMP%\ideal_inputs_report.txt
.\IDEAL_INPUTS_RUN_ALL.ps1 -SessionsDir D:\lmu\sessions -Only Ferrari
```

- **I1-I3:** the held-out scores of the maps the app serves (brake RMS, gated, with R2 reported; throttle R2 and part-throttle RMS; steering R2 with the measured slip angles).
- **I4:** "reproduce your lap" on each test lap, per input, as the app checks it on every request. The same with the even-lap maps is printed below it (report only).
- **I5:** "another lap": predict one test lap's inputs from another's, over all pairs (brake and steering absolute, throttle as a difference), RMS where the two laps differ by more than 2 km/h. Brake limit 3.5 for Hypercar, 4.5 for other classes; at the other lap's ABS points a map pedal below yours is not counted (the share is printed).
- **I6-I8** (report only): spread of the ideal's brake point and throttle pick-up per corner over the test laps, plausibility violations, run time added to `/ideal-lap`.
- `INPUTS GATE` is I1-I5: PASS, DATA_LIMITED (fails only by a refusal or data limit the app shows, reasons listed) or FAIL. Steering is gated only for files from the HF1 recorder; older files are gated on brake and throttle. A code exception (a map fit or the inputs block that threw) is FAIL with its reason, never a data limit. A file whose held-out maps have fewer than 3 fit laps is excluded from the gate (E1; rows still printed). `IDEAL_INPUTS_RUN_ALL.ps1` ends with `INPUTS SUMMARY` (pass / data_limited / fail / excluded_laps / excluded_fit_laps / known_exception, plus the E1-excluded files that would fail); `--summary <jsons> --json <file>` also writes it as JSON. The UI gate passes with no FAIL outside `KNOWN_EXCEPTIONS` (E2): each entry names one recording and the rows/inputs it covers, and a listed file with any other failure, or with a code exception in a covered row, is FAIL.
- `PROBE` prints the even-lap maps in the form of the design's probes (section 1), to compare with its tables.
- A file with fewer than 3 qualifying laps is reported as excluded. A whole run takes about 5 minutes.

`IDEAL_INPUTS_RUN_ALL.ps1` reads `data\sessions` and `data\track_reference` of the main checkout. It finds that checkout with git at run time (the folder that holds the shared `.git`), so a run from a git worktree reads the real recordings. Pass `-SessionsDir` / `-TrackReferenceDir` to read other folders, or when the script is not in a git checkout. It writes the text report to `-Out` and one JSON per file to `-JsonDir`, both under `%TEMP%`. Every line the tool prints is kept in the report, warnings included. A file with fewer than 2 test (odd) laps has no pair for I5, so I5 is excluded there, not gated.

---

## OPTIMAL_LINE.ps1 - the optimal line per recording

The minimum-time line for a recording's car on the track's corridor, its comparison with your laps, and the geometry gates. Method, decisions and results: [`docs/optimal-line.md`](../../docs/optimal-line.md). The app's `/optimal-line` endpoint only reads what this tool writes. First build the track's topography and corridor (`BUILD_TRACK_REFERENCE.ps1 --topography-only`, then `--corridor-only`).

```powershell
cd backend\tools
.\OPTIMAL_LINE.ps1 --validate                    # V-C1 / V-G geometry gates, every track with recordings (~40 s)
.\OPTIMAL_LINE.ps1 --validate --track fuji       # one track (catalog slug)
.\OPTIMAL_LINE.ps1 --file "<recording>.duckdb"   # one recording's optimal line -> cache (~15 min; Le Mans ~37 min)
.\OPTIMAL_LINE.ps1 --file "<recording>.duckdb" --report --inputs   # run, then the report with corner inputs
.\OPTIMAL_LINE.ps1 --all --report                # every recording with a car fit and a corridor: overnight
.\OPTIMAL_LINE.ps1 --report                      # best lap vs the optimal line per cached file, gate V-T5
```

- `--file <recording>`: a name in `--sessions` (default `data\sessions`) or a path. One optimal line per file, with the file's own car fit. It writes `<profiles>\optimal_line\<stem>_<fit>_v<N>.json`. A fresh cache is skipped unless `--force`. When the app says `not_computed`, it shows this exact command.
- `--all`: every recording with a car fit and a corridor (`--track <slug>` limits it). Each file takes up to its budget plus a short extra pass: about 15 minutes per file up to 5.5 km and about 37 minutes on Le Mans, so about 60 recordings take a day or more. Run it overnight. Fresh caches are skipped, so it can be stopped and restarted.
- `--report`: per cached file, the best qualifying lap's model time T_d, the optimal T_opt, the line gain and its range over the converged starts, T_est = lap time - gain, the public reference (car best, else class), % and band, the R11 / R12 envelopes and binding shares, the driven-line edits, and the share of the line on unknown or unstable edges. V-T5 fails when any T_est is below the reference x 0.995. It needs `data\track_reference\public_laptimes.json` (`IMPORT_PUBLIC_LAPTIMES.ps1`); without it the results are marked not grounded.
- `--inputs` (with `--report`): the brake point, throttle on and full throttle per corner on the optimal line next to yours (places in corridor s).
- `--budget <s>`: seconds per file. The default is `max(900, 162 per km of layout)` (spec R9). A run the budget stops returns its best line with `converged: false` and no range.
- `--workers <n>`: worker processes. The default is all cores but two, at most 14.
- `--profiles-dir <dir>`: where the ideal-lap fits and the optimal-line caches go, and where the car's grip profile (its tyre-v3 peaks, part of the fit fingerprint) is read from. The default is the repo's `data\grip_profiles`, the folder Docker mounts as `GRIP_PROFILES_PATH`. The tool builds the ideal-lap store exactly as the app does (`ideal_store.store_for`: `--sessions`, then `--reference`, then `--profiles-dir`), so a cache it writes carries the app's fit fingerprint and is served. Before 12/12/2026 the peaks came from the container path instead, and the caches were never served: rerun those with `--force`.
- The tool defaults to the repo's `data\sessions` and `data\grip_profiles`. If your `.env` sets `LMU_TELEMETRY_PATH` / `GRIP_PROFILES_PATH` to other folders, pass `--sessions` / `--profiles-dir` to match, or the container never sees the cache.
- `--track <slug>`, `--sessions <dir>`, `--reference <dir>` (kept laps; `--reference=` off), `--force`.
- Stage 2 (offline research tool, not integrated: it fails V-D1, see `docs/optimal-line.md`; needs casadi, which the wrapper adds; nothing is cached): `--stage2-check --file <rec> [--laps 1,2]` runs the car identification, the slip / body-slip / R11 / R12 envelopes and V-D1 per qualifying lap, with a yaw diagnostics line per lap (soft-band effect, path floor on the model's own path, the recording's own Yaw Rate consistency). `--track-only` skips the free-speed solve (diagnostics, no V-D1 verdict); `--n-sigma 0.01` sets the soft line's sigma in m (default 0.05). `--stage2-corners --file <rec> [--windows T5:650:1150,...]` gives the stage-2 free optimum per corner window against the stage-1 cache and the laps.

Recordings are opened read-only. casadi is a host-tool dependency of stage 2 only. It is not in `backend\requirements.txt` and not in the Docker image.

### Survey laps (track width and banking across it)

Until a survey lap exists, the optimal line may use only the driven width + 0.5 m (spec R10). To survey a track:

1. Record with the current recorder (heights need the pose channels, recorder from 10/25/2026 on).
2. Drive one complete, slow, steady lap hugging the **left** edge: left wheels on the edge, on kerbs where a racing car would use them, never on grass, gravel or run-off. Then one lap hugging the **right** edge. No pit stop on these laps. Ideally record them in their own session; otherwise note the lap numbers.
3. Register the laps and rebuild that track's reference, check the geometry, then recompute its optimal lines:

```powershell
cd backend\tools
.\BUILD_TRACK_REFERENCE.ps1 --track road_atlanta --survey "<recording>.duckdb:3,4"   # no :n,n = every lap of the file
.\OPTIMAL_LINE.ps1 --validate --track road_atlanta
.\OPTIMAL_LINE.ps1 --all --track road_atlanta --report
```

`--survey` adds the entry to `data\track_reference\survey_laps.json` and then builds. You can also edit that file by hand and run `--topography-only`, then `--corridor-only`. Survey laps measure the edges, the reach and the banking across the width (`camber2`). They are never used as race laps: not in the car fits, the input maps, the driven extent or the grip envelopes. The survey list is part of the optimal-line cache identity, so the affected caches go stale by themselves.

---

## EXPORT_CAR_MODELS.ps1 - car models as STL

The chase view can draw a representative car instead of the chevron, so you can see where the four tyres are against the track edge. The models are built from `backend/app/static/car_models.js`, sized by `backend/app/static/car_models.json` (one entry per class: length, width, height, wheelbase, tracks, overhang, tyre size, ride height, wing, splitter, fin; the `notes` say where the numbers come from). This tool runs the same builder in Node and writes binary STL files you can open in any slicer:

```powershell
cd backend\tools
.\EXPORT_CAR_MODELS.ps1                    # into docs\car_models
.\EXPORT_CAR_MODELS.ps1 C:\temp\cars       # somewhere else
```

- One file per class and scale: `<class>_1to1_mm.stl` and `<class>_1to43_mm.stl` for LMGT3, Hypercar, LMP2 and LMP3. Units are millimetres, Z is up, the nose points along +X and the wheels stand on z = 0.
- It prints the triangle count and the bounding box of each file. At 1:1 the box is the JSON's length x width x height (the height includes the wing); at 1:43 it is the same divided by 43 (about 107 mm long for the GT3).
- The 1:43 files are previews, not print-tuned: the wing endplates, splitter and fin are well under 0.5 mm thick at that scale, so a 0.4 mm nozzle may drop or thicken them.
- Any class without an entry is drawn as the GT3 (the chase view says so).
- Edit the JSON, run the tool again and reload the slicer to compare.

---

## Running the Python directly

The wrappers only add the `uv` line, so you can also run the Python directly from the repo root:

```powershell
uv run --no-project --with-requirements backend\requirements.txt python -I backend\tools\validate_tire_model.py WRT
```

`ingest_sessions.py` and `validate_tire_model.py` take `--help`. `check_tire_forces.py` prints its usage when started without a file. `list_laps.py` takes one optional glob.
