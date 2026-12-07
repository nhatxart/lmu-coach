# Optimal line Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The minimum-time line for a fitted car inside the measured track corridor, compared with the driven line, with ideal inputs, served by an endpoint and drawn in the Compare tab.

**Architecture:** A per-layout corridor (`track_corridor.py`, built offline into `data/track_reference/<slug>.corridor.json`), a 3D line geometry that turns lateral offsets into the ideal-lap solver's line dict (`line_geometry.py`, plus `gy0`/`gz0` offsets in `ideal_solver.py`), an offline optimiser per recording (`optimal_line.py` + `backend/tools/optimal_line.py`) caching its result, and a read-only endpoint + UI.

**Tech Stack:** Python 3.12 (backend, Docker), numpy, scipy (`lsq_linear`, `L-BFGS-B`), DuckDB read-only, FastAPI, vanilla JS in `static/index.html`, pytest + Playwright.

**Spec:** `docs/superpowers/specs/2026-12-04-optimal-line-design.md` (read §11 "Builder-check resolutions": they override §3-§6 where they differ).

## Global Constraints

- PowerShell: chain with `;`, never `&&`.
- Tests: from the repo root, `uv run --no-project --with pytest --with fastapi --with duckdb --with numpy --with scipy --with httpx --with pydantic python -m pytest backend/tests -v` (UI tests add `--with playwright`, skip cleanly without Chromium).
- Never modify `.env`, `lmu-coach.config.json`, `data/sessions/*.duckdb` (read-only queries only).
- Every existing test must pass unchanged; ideal-lap results must not change (offsets default to 0).
- Corridor rows every 2 m of game Lap Dist (`ROW_STEP_M = 2.0`), periodic in the layout length.
- Constants pinned by the spec: `MIN_EDGE_SAMPLES = 5`, `EDGE_UNSTABLE_M = 0.5`, `KERB_ALLOW_M = 0.8`, camber2 only when the row's probes span >= 6 m of lat with probes in both outer thirds and the quadratic lowers the weighted residual by >= 20 %, clipped-share note above 2 % (rows clipped by > 0.1 m), at most 3 extra starts, budget <= 15 min per file.
- Validation limits (never widen; improve the method, report to the user if the data shows a hard limit): V-C1 median RMS <= 0.5 m, p95 <= 1.5 m per track; V-G lateral RMS <= 0.10 g, |bias| <= 0.02 g per lap at v > 20 m/s, vertical RMS <= 0.10 g; V-T1 T_opt <= T_d for every qualifying lap of the file.
- Comments: the repo's "PREVIOUSLY ... Fix:" habit for non-obvious choices.
- Commits: `git -c user.name=hoang -c user.email=<from git log> commit -F <msgfile>`; message file without BOM; final paragraph has both trailers adjacent: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` and `Claude-Session: https://claude.ai/code/session_019PwkBbwnBPirt9qzDWznVm`.
- Log findings in `DevNotes.md` under `### 12/4/2026` (or the current date), newest last.

## Review Focus

1. A recording without Pos X/Z, Path Lateral or Track Edge (native export, recorder v1): the corridor build skips it with a printed reason; the endpoint refuses with a reason, never a 500.
2. A layout with large one-sided stretches (Sebring: 24 % both sides): the optimiser stays inside `driven_side` there and the corners are flagged `edge_limited`.
3. The analysed lap is an out-lap / has an off: n_d is clipped, `clipped_share` reported, confidence `low` above 2 %.
4. Start/finish wrap: geometry, offsets and corner windows must be periodic (no kink or jump at s = 0).
5. A stale cache (recording changed, fit fingerprint changed, `OPTIMAL_LINE_VERSION` bumped): the endpoint answers `not_computed`, never an old line.

---

### Task 1: Corridor core (`track_corridor.py`)

**Files:**
- Create: `backend/app/track_corridor.py`
- Test: `backend/tests/test_track_corridor.py`

**Interfaces:**
- Consumes: `telemetry.load_telemetry_file`, `track_topography.detect_lateral_sign`, `_group_by_length`, `_lap_length_m`, `_read_pit_laps`, `MIN_LAP_S`, `MAX_LAP_S`; `ideal_state.qualifying_laps`.
- Produces:
  - `CORRIDOR_SCHEMA = 1`, `ROW_STEP_M = 2.0`
  - `corridor_samples(lap, lateral_sign: int) -> dict` with arrays `s, lat, x, z, rx, rz, te_abs, surf_left_ok, surf_right_ok` (moving samples only, Lap Dist advancing, like `lap_probes`).
  - `detect_normal_sign(samples: list[dict], length_m: float) -> tuple[int, float]` (sign for r = sign*(dz,-dx)/|.|, spread ratio; raise `CorridorRefused` when ratio < 2).
  - `build_layout_corridor(samples: list[dict], qualifying: list[bool], survey: list[bool], length_m: float, paint_layout: dict | None) -> dict` (spec §3.4 keys).
  - `build_corridor(files: list[Path], slug: str, display_name: str, survey: dict) -> dict | None` (`{"schema", "slug", "display_name", "built", "layouts": [...]}`).
  - `save_corridor(c: dict) -> Path`, `load_corridor(track_name: str, lap_length_m: float | None) -> dict | None` (layout dict, chosen like `pick_layout`).
  - `centre_at(layout, s) -> (x, z, hx, hz)` (centre and unit heading), `world_at(layout, s, n) -> (x, z)`, `bounds_at(layout, s) -> (b_left, b_right)` — all periodic.
  - `class CorridorRefused(Exception)`.

- [ ] **Step 1: Write failing tests** on `synthetic_track.write_hilly_session` (tmp_path):
  - `test_centre_recovered`: lap_offsets (0, 1.5, -1.5): `centre_at` within 0.20 m of `synthetic_track._centre(s)` at every row (RMS <= 0.10 m).
  - `test_edges_both_sides`: `w_left`, `w_right` = `TRACK_EDGE_M` +- 0.05 where `src` >= 2; coverage both >= 0.9.
  - `test_one_sided`: lap_offsets (1.5, 2.0): left `src` in {0, 1}, `b_left` = max driven left lat (0 here), right known.
  - `test_kerb_allow`: rows 600-640 m right side (kerb paint beyond 5.5): `b_right` = 6.0 + 0.8 there, 6.0 elsewhere (paint from a topography built from the same file).
  - `test_normal_sign_mirrored`: the same session with world x negated (write a helper that rewrites Pos X in a copy) gives the opposite `normal_sign` and the same widths.
  - `test_v_c1_reconstruct`: each lap's positions rebuilt as `world_at(s, lat)`: RMS <= 0.5 m.
  - `test_driven_side_ignores_offtrack`: a lap whose right wheels read grass (Surface Type 2) at lat 9 does not widen `b_right`.
- [ ] **Step 2: Run them, expect FAIL** (module missing).
- [ ] **Step 3: Implement.** Centre per row = median of `pos - lat*r` (spec §3.1); fill empty rows periodically, Gaussian sigma 2 rows, heading from the smoothed polyline (central differences, periodic). Positions at the 10 Hz scoring rows interpolated by time; Path Lateral / Track Edge de-held like `/trackmap` (`telemetry.held_rows` / `dehold`). Kerb rule: paint kind 5 within 2 m outside the edge on that side in the row or +-1 row. Unstable rows: per-file medians spread > 0.5 m -> smallest median.
- [ ] **Step 4: Run tests, expect PASS; run the whole backend suite.**
- [ ] **Step 5: Commit** `feat(corridor): per-layout track corridor from Path Lateral / Track Edge`.

### Task 2: Survey list, build tool, store exclusion, coverage report

**Files:**
- Modify: `backend/tools/build_track_reference.py`, `backend/tools/BUILD_TRACK_REFERENCE.ps1` (help text), `backend/app/ideal_state.py` (`qualifying_laps` caller side) or `backend/app/ideal_store.py` (exclusion), `backend/app/track_corridor.py`
- Create: `data/track_reference/survey_laps.json` (`{"entries": []}`)
- Test: `backend/tests/test_survey_laps.py`

**Interfaces:**
- Produces: `track_corridor.load_survey(path: Path | None = None) -> dict[str, set[int] | None]` (file name -> laps, None = all), `is_survey(file_name: str, lap_number: int, survey) -> bool`, `add_survey(file_name: str, laps: list[int] | None) -> None`.
- Tool flags: `--corridor-only`, `--no-corridor`, `--survey <file>[:n,n]` (adds to the list, then builds).

- [ ] **Step 1: Failing tests:** `test_survey_roundtrip` (add/load/is_survey, laps None = all); `test_survey_excluded_from_fit` (a store over a tmp sessions dir with a synthetic file listed as survey gives that file's laps no qualifying entry; reduction/fit path asserts it); `test_survey_used_for_edges_not_driven_side` (a survey lap at lat -5.5 fills the left edge `w_left` but not `driven_side`).
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.** Builder prints per layout: `corridor: <slug> L=<m> both=<%> left_only=<%> right_only=<%> none=<%> unstable=<%> files=<n> survey=<n>`; corridor builds by default alongside the topography (same file list).
- [ ] **Step 4: PASS; full suite.**
- [ ] **Step 5: Commit** `feat(corridor): survey laps list, BUILD_TRACK_REFERENCE --corridor-only/--survey`.

### Task 3: Banking across the width (`camber2`)

**Files:**
- Modify: `backend/app/track_topography.py` (`_plane`, `build_layout_topography`, `lookup_height`, `grade_bank`; new `cross_slope(layout, s, lat)`)
- Test: `backend/tests/test_topography_camber.py`

**Interfaces:**
- Produces: layout key `camber2[]` (optional; missing = 0), `lookup_height(layout, s, lat)` includes `camber2*lat^2`, `cross_slope(layout, s, lat) -> np.ndarray` = `bank + 2*camber2*lat`.

- [ ] **Step 1: Failing tests:** probes with y = 0.03*lat + 0.004*lat^2 over lat -7..7 recover camber2 0.004 +- 0.0005; probes over lat -2..2 only -> camber2 0; quadratic that improves the residual by < 20 % -> 0; an old layout dict without `camber2` reads 0 in `cross_slope`.
- [ ] **Step 2: FAIL.** - [ ] **Step 3: Implement** (gate per spec §3.6; smooth camber2 like bank). - [ ] **Step 4: PASS + existing topography / chase-view tests unchanged.**
- [ ] **Step 5: Commit** `feat(topography): optional camber2 (banking across the width)`.

### Task 4: Line geometry and solver offsets

**Files:**
- Create: `backend/app/line_geometry.py`
- Modify: `backend/app/ideal_solver.py` (every gy/gz formation: `_any_feasible`, `corner_limit`, `demand_tables`, `solve.accel/brake`, `axle_limit`, `usage_on_line`, and any other site found by grep `ks \* ` / `kv \* `)
- Test: `backend/tests/test_line_geometry.py`, `backend/tests/test_solver_offsets.py`

**Interfaces:**
- Produces: `line_from_offsets(cor: dict, topo: dict | None, n: np.ndarray, ds: float = 2.0) -> dict` with the solver keys `s, ks, kv, grade, gy0, gz0, ds` plus `lap_dist` (game s per grid point), `n`, `x`, `z`, `sigma_of_row` (arc length at each corridor row). `n` is per corridor row. Uniform 2 m arc-length grid (spec §4 [Opus]). No `v`, `thr`, `brk`, `p_off`, `v_clamp`.
- `ideal_solver` reads `ln.get("gy0")`, `ln.get("gz0")` (None = 0). `GY_SIGN`: the sign relation between geometric left-positive kappa_h and the solver's ks is fixed by the test below and stated in a constant.

- [ ] **Step 1: Failing tests:**
  - `test_circle_curvature`: a corridor built in memory from a circle of radius 100 m (helper `corridor_from_centreline(x, z, w_left, w_right)` in `line_geometry`) with n = +3 (right, outside of a left turn) -> |ks| = 1/103 +- 0.5 %.
  - `test_ks_sign_matches_recorded`: on the synthetic ring, `line_from_offsets` with a lap's own lat gives ks with the same sign and within 5 % RMS of `ideal_solver.line_of(lap_raw(lap))["ks"]` on the semicircles.
  - `test_bank_reduces_lateral_demand`: left turn, road rising to the right (synthetic second semicircle, bank 0.08): `gy0` opposes `ks*v^2/g` (|ks v^2/g + gy0| < |ks v^2/g|) and `gz0 > 0`... (normal load up: `f_n/g - 1 > 0` at speed), values = spec §4 formulas within 1e-6.
  - `test_wrap_continuous`: ks, grade, n continuous across s = 0 (no jump > 3x the median step).
  - `test_offsets_zero_identical`: `solve(car, ln)` equal bit-for-bit with `gy0 = gz0 = 0` vs absent (synthetic_ideal car and line).
  - `test_offset_raises_vc`: an opposing `gy0` = -0.05 raises `vc` at a constant-curvature line; assertion R5 (infeasible at 6 m/s but feasible above raises).
- [ ] **Step 2: FAIL.** - [ ] **Step 3: Implement** (spec §4 formulas; kappa_v and grade smoothed over ~25 m; topography `None` -> flat, gy0 = gz0 = 0). - [ ] **Step 4: PASS + whole suite (ideal-lap tests untouched).**
- [ ] **Step 5: Commit** `feat(line): 3D line geometry; solver lateral/normal offsets for banking`.

### Task 5: V-G and V-C1 on the real recordings (validation gate)

**Files:**
- Create: `backend/tools/optimal_line.py` (subcommands start here: `--validate`), `backend/tools/OPTIMAL_LINE.ps1` (same uv line as BUILD_TRACK_REFERENCE.ps1)
- Modify: `DevNotes.md`

- [ ] **Step 1:** Rebuild topography + corridor for every track with recordings (`BUILD_TRACK_REFERENCE.ps1 --topography-only` then `--corridor-only`); the files in `data/track_reference` change (commit them).
- [ ] **Step 2:** `OPTIMAL_LINE.ps1 --validate` prints per track: V-C1 (median / p95 RMS over qualifying laps) and per lap V-G (lateral RMS, bias, vertical RMS at v > 20 m/s), PASS/FAIL per limit.
- [ ] **Step 3:** Any FAIL: investigate the geometry (smoothing, timing alignment of 10 Hz lat to 100 Hz positions, centre path) and fix in Tasks 1/4's code with a test; never widen a limit. A hard data limit goes to the user.
- [ ] **Step 4:** Log the table in DevNotes; commit `chore(corridor): rebuilt track reference; V-C1 / V-G results`.

### Task 6: Optimiser

**Files:**
- Create: `backend/app/optimal_line.py`
- Test: `backend/tests/test_optimal_line.py`

**Interfaces:**
- Consumes: Task 1 corridor layout, Task 3 topography layout, Task 4 `line_from_offsets`, `ideal_solver.solve(car, ln, "balanced", clamp=False)`.
- Produces:
  - `OPTIMAL_LINE_VERSION = 1`
  - `min_curvature(cor, n0=None, iters: int = 4) -> np.ndarray`
  - `lap_time(car, cor, topo, n) -> float` (plain model, balanced, no clamp, no p_off)
  - `optimise(car, cor, topo, starts: dict[str, np.ndarray], budget_s: float = 900.0, log=print) -> dict` = `{n, time_s, start, history, starts: {name: time_s}}`
  - `clip_to_bounds(cor, n) -> tuple[np.ndarray, float]` (clipped n, clipped_share per R3)

- [ ] **Step 1: Failing tests** (in-memory corridors via `corridor_from_centreline`, `synthetic_ideal.true_car()`):
  - `test_min_curvature_circle_constant_width`: inside bounds, smooth, ks variance below the centreline's.
  - `test_never_slower_than_start`: `optimise(... starts={"B": n_d})["time_s"] <= lap_time(n_d) + 1e-6`.
  - `test_bounds_respected`: every n within `[-b_left, b_right]` (1e-6).
  - `test_late_apex_before_long_straight`: 90 deg corner (R 40 m, width 12 m) followed by a 600 m straight: the optimal apex (row of max inside offset) lies after the geometric corner midpoint by >= 5 m, and the exit uses the outside edge.
  - `test_banked_outside_goes_wider`: same corner with camber2 so the outside is banked 6 deg and the inside flat: apex offset at least 1 m further outside than the flat version.
  - `test_deterministic`: two runs equal.
- [ ] **Step 2: FAIL.**
- [ ] **Step 3: Implement** spec §5 + R4 (extra starts from laps that beat the line, max 3). Profile `solve` first; windowed finite-difference gradient (window covers the longest braking/acceleration run; ends held from the full solve; the accepted step re-checked with a full solve). Smoothness lambda chosen per spec (< 0.05 s on the driven line).
- [ ] **Step 4: PASS; time the synthetic run and report it.**
- [ ] **Step 5: Commit** `feat(optimal-line): minimum-curvature start and minimum-time optimiser`.

### Task 7: Per-file run, cache, comparison

**Files:**
- Modify: `backend/app/optimal_line.py`, `backend/tools/optimal_line.py`
- Test: `backend/tests/test_optimal_line_file.py`

**Interfaces:**
- Produces:
  - `cache_path(profiles_dir, file_stem, fingerprint) -> Path` (`<profiles>/optimal_line/<stem>_<fp>_v<VERSION>.json`)
  - `run_file(path: Path, store, log=print) -> dict` (fit via `store.car_for_lap(path, None)`, corridor + topography for the file's layout, starts A + B + R4, writes the cache; returns the cache dict: `{version, file, fingerprint, layout_len_m, n[], time_s, starts, laps: {lap: time_model_s}, built}`)
  - `load_cached(path: Path, store) -> dict | None` (None when missing or stale: file mtime/size, fingerprint, version)
  - `compare(car, cor, topo, cached: dict, lap_lat: np.ndarray, corners: list) -> dict` (spec §6 + R3: `driven {time_model_s}, optimal {time_model_s, line_gain_s}, corners[...], clipped_share, confidence, notes`)
  - Tool: `--file <rec>`, `--all`, `--report`.
- [ ] **Step 0 (spec R7, public grounding):** `compare` also returns `t_est_s = lap_time_s - line_gain_s`, `public` and `public_check` from `public_laptimes.match` (reference = car best, else class reference; `PUBLIC_MARGIN` 0.995; flag + confidence low, never clamp; no match -> `public = null`, note, confidence <= medium). `--report` prints lap time, line gain, T_est, reference, % and band per file and the gate V-T5 (no T_est below reference x 0.995). Tests: a fake sheet (tmp JSON passed to `public_laptimes.load`/`match`) where T_est beats the reference -> flag + low; no sheet -> null + note.
- [ ] **Step 1: Failing tests:** on a synthetic recording + `synthetic_ideal` store fake (as `tests/ui/test_ideal_lap.py` uses `UI_IDEAL_FAKE`): cache written, reloaded, stale after touching the file; V-T1 for every lap; per-corner rows have turn_in/apex/exit for both lines; an out-lap with lat beyond the bounds gives `clipped_share > 0.02` and confidence `low`.
- [ ] **Step 2: FAIL.** - [ ] **Step 3: Implement.** - [ ] **Step 4: PASS.**
- [ ] **Step 5:** Run `OPTIMAL_LINE.ps1 --all --report` on the real recordings; log T_d, T_opt, gain, run time, edge-limited share per file in DevNotes; any V-T1 failure is investigated, not tolerated.
- [ ] **Step 6: Commit** `feat(optimal-line): per-file run, cache, comparison with the driven line`.

### Task 8: Inputs on the optimal line

**Files:**
- Modify: `backend/app/optimal_line.py` (or `ideal_inputs.py` only where a `ref=None` path is missing)
- Test: `backend/tests/test_optimal_line_inputs.py`

**Interfaces:**
- Produces: `inputs_on_optimal(car, ln_opt: dict, sol: dict, maps, corners: list, L: float, car_class: str) -> dict` (same shape as `/ideal-lap`'s `inputs` block where it applies; `steer_residual.applied = false`, note "the steering residual is learned on your line and is off on the optimal line").
- [ ] **Step 1: Failing tests:** on `synthetic_ideal` maps: brake/throttle traces present, steer trace from ks, residual off, corner events present for every corner.
- [ ] **Step 2: FAIL.** - [ ] **Step 3: Implement** (maps get the kinematic gy `ks*v^2/g`, spec R1). - [ ] **Step 4: PASS.**
- [ ] **Step 5: Commit** `feat(optimal-line): ideal inputs on the optimal line`.

### Task 9: Endpoint

**Files:**
- Modify: `backend/app/main.py` (route next to `/ideal-lap`)
- Test: `backend/tests/test_optimal_line_api.py`

**Interfaces:**
- Produces: `GET /sessions/{source}/{file}/optimal-line?lap_number=` with the spec §8 payload; `status: not_computed` carries `command` (`backend\tools\OPTIMAL_LINE.ps1 --file "<name>"`). Frame: `optimal_line.frame_fit(world_xz, trackmap_xz) -> (A, b, rms)` 2D affine with reflection; refuse > 0.5 m RMS. Corridor-only payload (edges + coverage) even without a cache or car fit. Payload carries `public` and `public_check` (spec R7) and `t_est_s` / `t_est_ideal_s`.
- [ ] **Step 1: Failing tests:** synthetic file: corridor edges returned and align with `/trackmap`'s edges within 0.5 m; `not_computed` before the tool ran; `ok` after `run_file`; native-like file without Pos X -> `insufficient_data` with a reason; `frame_fit` recovers a known reflection+rotation.
- [ ] **Step 2: FAIL.** - [ ] **Step 3: Implement.** - [ ] **Step 4: PASS.**
- [ ] **Step 5: Commit** `feat(api): /optimal-line endpoint`.

### Task 10: UI (Compare tab)

**Files:**
- Modify: `backend/app/static/index.html`, `DESIGN.md` (token `--ghost-optimal`)
- Test: `backend/tests/ui/test_optimal_line_ui.py`

- [ ] **Step 1: Failing Playwright tests** (fake server pattern of `tests/ui/test_ideal_lap.py`): "Optimal line" button; corridor edges drawn (solid where known, dashed where not: assert via a test hook `CMP._optimal()`); optimal line + ghost; speed trace overlay; card with headline and per-corner table; `not_computed` shows the command text; the card shows the public reference, % and band, and a visible warning when `public_check` is `faster_than_public_best` or the result is not grounded; map "Track edges" toggle works without a fit.
- [ ] **Step 2: FAIL.** - [ ] **Step 3: Implement** (spec §9; canvas colours in sync with the CSS token). - [ ] **Step 4: PASS + all UI tests.**
- [ ] **Step 5: Commit** `feat(ui): optimal line in the Compare tab`.

### Task 11: Docs

**Files:** `docs/optimal-line.md` (NEW, user request 12/7/2026: a detailed write-up for GitHub, NOT the landing page/README: methodology (corridor from Path Lateral/Track Edge, retime, centre path, kerb rule, survey laps, camber2, 3D geometry and the specific-force formulas, the quasi-steady solver with banking offsets, min-curvature start, adjoint gradient, B-spline controls, starts/probes, convergence rule, public lap-time grounding), decisions with their measured reasons (R1-R8, D1-D3, every Ruling in the ledger), architecture and system design (modules, data files, offline tool vs endpoint, caches, Docker read-only mounts, data flow diagram in mermaid), validation results (V-C1, V-G, V-T tables with real numbers), the juicy details (5 Hz Path Lateral, scoring 13-35 ms ahead of positions, kinematic vs specific force, the curvature kink at the bounds, the late-apex investigation and the IPOPT cross-check, path dependence), limits and open work; linked from the README's docs list only), `docs/HANDOFF.md` (§2 endpoint table, §9 files), `CLAUDE.md` (layout line), `DevNotes.md` (follow-up "bank-corrected car fit", survey-lap instructions for the user), `backend/tools/README.md`.
- [ ] **Step 1:** Update; **Step 2:** commit `docs: optimal line`.
