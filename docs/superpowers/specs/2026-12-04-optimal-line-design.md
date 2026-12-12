# Optimal line: design (12/4/2026)

Status: design, building approved by the user ("build as much as we can now"). Decisions that are
mine (Opus 5.5) are marked **[Opus]**; the user can overturn any of them. Builds on the ideal lap
(`2026-11-10-ideal-lap-design.md`) and the ideal inputs (`2026-11-24-ideal-inputs-1lite-design.md`).

## 0. Intent

The ideal lap answers "how fast could this car go on YOUR line". This answers "which line is
fastest for this car on this track, and where does yours differ". The user's framing: line and
inputs are one problem; a corner may not want a geometric apex because banking, crests or the
following straight make it faster to carry speed elsewhere. So the line is NOT a geometric
(shortest / least-curvature) line: it is the minimum-time line under the ideal lap's car model,
on the 3D track (height, grade, banking, crests), inside the track's real edges. Inputs on that
line come from the existing input maps.

Coaching value: per corner, where the optimal line enters, apexes and exits against yours, the
minimum speed, and the time the line itself is worth.

## 1. Goals, non-goals, anti-goals

Goals
- G1 A track corridor per layout: centre path in world metres, left/right usable half-widths, and
  which parts of it are measured.
- G2 A 3D line geometry: any lateral offset n(s) becomes horizontal curvature, grade, vertical
  curvature and banking, in the form the ideal-lap solver uses.
- G3 The minimum-time line for a fitted car (ideal-lap `CarModel`) inside the corridor.
- G4 The comparison with the driven line under the SAME model and geometry: lap time, per-corner
  gain, entry / apex / exit positions.
- G5 The ideal inputs on the optimal line (brake, throttle, steering reference).
- G6 An endpoint and the Compare tab: corridor edges, optimal line, ghost, per-corner table.

Non-goals (v1)
- A dynamic optimal-control solve with yaw inertia (stage 2, only if stage 1 is shown to be too
  optimistic in fast direction changes).
- Kerb grip, bumps, tyre temperature along the line, traffic, fuel.
- The chase view (later).
- Combining the line gain into the ideal lap's headline time.

Anti-goals (a failure even if it runs)
- A line outside the known track: widths are measured or the line may not use them.
- The optimal line slower than the driven line under the same model and geometry (that is a bug).
- A confident number built on extrapolated widths or banking: say so per corner instead.

## 2. What the recordings say (measured 12/4/2026, all `data/sessions`, read-only)

`Track Edge` is a half-width of the track on the side the car is on, independent of where the
car sits (correlation |te| vs |pl| per 10 m bin ~0), steady within a bin (median p90-p10 spread
0.07 m) and the same between files (median 0.03-0.05 m). Coverage is the problem: per track, the
share of 10 m bins with BOTH sides measured is 72 % Fuji (15 files), 68 % Road Atlanta (12),
62 % Barcelona (7) and COTA (4), 35 % Le Mans (4), 36 % Imola, 30 % Daytona, 24 % Sebring (1 file
each). Width median 10-15 m. File-to-file p95 disagreement of 0.4-4.2 m and widths up to 26 m at
p95: local (pit merges, run-offs). 2-13 % of samples have the car centre past the edge, median
1.8 m past (kerbs, most likely), p90 14 m (pit lane, offs). `Other Cars` tables: present in 9
files, all empty.

The user will record SURVEY laps (one slow lap hugging each edge) per track, isolated in their
own sessions or at known times.

## 3. Corridor (`backend/app/track_corridor.py`)

Built by `backend/tools/BUILD_TRACK_REFERENCE.ps1` (new `--corridor-only` flag, like
`--topography-only`) into `data/track_reference/<slug>.corridor.json`; read-only at run time.
Same input files as the topography (`topography_files`), same lap filters (complete,
`MIN_LAP_S..MAX_LAP_S`, no pit laps), same layout grouping (`_group_by_length`), same lateral
sign (`detect_lateral_sign`; `lat = lateral_sign * Path Lateral`, + = right of travel). Survey
laps ARE used here.

Rows every 2 m of the game's Lap Dist s (`ROW_STEP_M`), periodic in the layout length.

3.1 Centre path. For every sample: world position (Pos X, Pos Z), the right-of-travel unit
normal r from the smoothed world velocity, and lat. Centre sample = pos - lat * r. The handedness
of "right" in the world x/z plane is not documented: **detect it from data** [Opus]: compute the
centre with r = (dz, -dx)/|.| and with its negative; the right one makes centre samples of laps
at different lat agree (smaller median within-row spread across laps). Refuse the layout if the
two spreads are within a factor 2 of each other. Row centre = median of its samples; rows
without samples filled periodically (like `_periodic_fill`), then smoothed along s (Gaussian,
sigma 2 rows) and the heading taken from the smoothed polyline.
Positions: Pos X / Pos Z are the game world in metres (every recorder file has them, 100 Hz);
Lap Dist and Path Lateral are 10 Hz scoring rows, interpolated in time (use telemetry's
dehold rules as /trackmap does). Native LMU exports have no Pos X/Z: not used.

3.2 Edges. Per row and side: `w` = median |Track Edge| of samples on that side, when there are
>= `MIN_EDGE_SAMPLES` = 5 from that row [Opus]; else unknown. Rows whose per-file medians spread
more than `EDGE_UNSTABLE_M` = 0.5 m [Opus] take the smallest file median and are flagged
unstable (pit merges, run-off changes).

3.3 Usable bound for the car centre. `b_side = max(w_side + allow_side, driven_side)` where
- `allow_side` = `KERB_ALLOW_M` = 0.8 m [Opus] (about half a car track: the inside wheels on the
  line, the outside wheels on the kerb) when the topography paint shows kerb (kind 5) on that
  side within 2 m outside the edge in that row or its neighbours; else 0 (grass, gravel, run-off:
  not usable). Tunable once survey data exists; the measured median excursion is 1.8 m.
- `driven_side` = the largest |lat| on that side reached by a QUALIFYING lap (ideal-lap rule:
  complete, not a pit lap, <= 1.05 x its file's best) in that row. This keeps every qualifying
  driven line inside the corridor, which the comparison (§6) needs.
- Unknown edge: `b_side = driven_side` (or 0 when never driven on that side) and the side is
  flagged `known = false`. The optimiser may use only what was driven there.

3.4 JSON per layout: `length_m, row_step_m, rows, x[], z[], heading[], w_left[], w_right[],
b_left[], b_right[], src_left[], src_right[]` (0 none, 1 driven only, 2 edge, 3 edge+kerb),
`unstable[]`, `lateral_sign`, `normal_sign {value, spread_ratio}`, `coverage {both, left_only,
right_only, none}`, `sources {files, laps, survey_files}`, `schema`, `built`.

3.5 Survey files. `data/track_reference/survey_laps.json` [Opus]:
`{"entries": [{"file": "<name>.duckdb", "laps": null | [n, ...]}]}` (null = every lap of the
file). Written by the build tool's `--survey <file>[:laps]` flag or by hand. Survey laps feed
the corridor and the topography; they are EXCLUDED from ideal-lap car fits, input maps and the
corridor's `driven_side` (they hug the edges slowly and say nothing about the race line).

3.6 Banking across the width. The topography fits one plane per 2 m row (`h + bank * lat`),
because racing laps only cover a few metres. The user's case (a corner whose outside is banked
more) needs banking that changes across the width. Extension [Opus]: an optional `camber2[]`
per row, `y = h + bank * lat + camber2 * lat^2`, fitted only where the row's probes span
>= 6 m of lat with probes in both outer thirds and the quadratic term lowers the weighted
residual by >= 20 %; else 0. Survey laps are what make it possible. Topography schema stays 1
(the new key is optional; old files read as 0). Local bank at a lateral position:
`bank(s, lat) = bank + 2 * camber2 * lat`.

## 4. Line geometry (`backend/app/line_geometry.py`)

A line is n(s) on the corridor rows (car centre, + = right), with `-b_left <= n <= b_right`.
- Path P(s) = C(s) + n(s) R(s); arc length sigma along P; horizontal curvature kappa_h (+ = left
  turn, the solver's ks sign convention: check it against `G Force Lat` on a driven lap).
- Height y(s) = topography `lookup_height(s, n)` (+ camber2); grade = dy/dsigma; vertical
  curvature kappa_v = d2y/dsigma2, smoothed like `line_of` (0.5 s at the driven speed
  ~ 25 m [Opus]).
- Bank angle phi = atan of the local cross slope at n, signed as the rise of the LEFT side
  (left turn on a road that rises to the right: phi < 0).
- Specific force the tyres must give (point mass, quasi-steady; g up):
    lateral (left axis):  f_y = v^2 kappa_h cos(phi) + (g + v^2 kappa_v) sin(phi)
    normal:               f_n = -v^2 kappa_h sin(phi) + (g + v^2 kappa_v) cos(phi)
  In the solver's units: gy = f_y / g, gz = f_n / g - 1 (its gz is the deviation from 1 g, clip
  `GZ_MIN..GZ_MAX`). Both are affine in v^2:
    gy = ks * v^2 / g + gy0,  ks = kappa_h cos(phi) + kappa_v sin(phi),  gy0 = sin(phi)
    gz = kv * v^2 / g + gz0,  kv = -kappa_h sin(phi) + kappa_v cos(phi), gz0 = cos(phi) - 1
- Solver change (`ideal_solver.py`): every place that forms gy from ks and gz from kv adds
  `ln.get("gy0")` / `ln.get("gz0")` (default 0). A driven line from `line_of` has none, so every
  existing result is unchanged (existing tests must pass untouched). `corner_limit`'s
  monotonicity argument still holds with offsets that are constant per point; check it.
- The ds of the solver grid becomes the path's own arc length per row (variable step): either
  resample P to a uniform sigma grid (2 m) [Opus, simpler] or pass per-step ds. The result is
  mapped back to Lap Dist for the UI.

Validation V-G (geometry, the gate for everything after it). For every qualifying lap of every
file of the track: n = that lap's 100 Hz positions projected onto the corridor (smoothed 0.1 s;
the Path Lateral form, 0.2 s, reported beside it: the 5 Hz signal loses the line's curvature,
see R6), its own speed; predicted gy and gz
vs the recorded `G Force Lat` / `G Force Vert` (smoothed 0.3 s / 0.5 s like `line_of`). Limits
[Opus]: lateral RMS <= 0.10 g and |bias| <= 0.02 g per lap at v > 20 m/s; vertical RMS <= 0.10 g;
and on the 10 % of rows with the largest |bank|, the lateral RMS with banking must be lower than
without. If a limit fails, improve the geometry (smoothing, sign, centre path) - do not widen it
(user rule).

## 5. Optimiser (`backend/app/optimal_line.py`)

Model: the ideal lap's `CarModel` of the car's fit group (`ideal_store.car_for_lap`), mode
`balanced`, the plain model (no saturation clamp: there is no measurement on a new line; no
measured-power offset `p_off`: it belongs to the driven speeds) [Opus]. The same settings are
used for the driven line in §6, so the comparison is fair.

5.1 Start A, minimum curvature: n minimising sum kappa_h^2 with kappa linearised in n (second
differences of P = C + nR), box bounds, periodic; `scipy.optimize.lsq_linear`, 3-5
re-linearisations. Pure geometry: the start, never the answer.

5.2 Start B, the driven line: n = lat of the file's best qualifying lap (clipped to the bounds).

5.3 Minimum time from each start: n parameterised by control points (periodic linear or cubic
interpolation onto the rows; spacing ~8 m in corners, up to ~30 m on straights [Opus]),
objective T(n) = the solver's lap time on the 3D geometry of n, plus a small smoothness penalty
lambda * sum (dkappa_h/dsigma)^2 (a stand-in for the missing yaw inertia; lambda chosen so it
changes T by < 0.05 s on the driven line [Opus]). Bounded quasi-Newton (`L-BFGS-B`). Gradient by
finite differences with a LOCAL re-solve: a control point only changes the geometry nearby, so
re-solve the speed profile on a window around it (long enough to hold the longest braking /
acceleration run, ~ +-500 m) with the speeds at the window ends held from the full solve; verify
the windowed time against a full solve at each accepted step. The builder may choose another
exact-enough gradient (analytic, adjoint) if faster.
Result: the better of the two starts. Because start B is the driven line and the method only
descends, T_opt <= T_driven(model) by construction; check it anyway (V-T1).

5.4 Budget: <= 15 min per (layout, car fit) on the user's PC (Ryzen 9800X3D), in an offline tool
`backend/tools/optimal_line.py` + `OPTIMAL_LINE.ps1` (`--file <recording> [--lap N]`; the fit
group and the track layout follow from the file). Profile the solver before optimising it.
Results cached in `<grip_profiles>/optimal_line/<slug>_<layout len>_<fit fingerprint>.json`.
The endpoint only reads the cache (§8).

## 6. Comparison with the driven line

For the analysed lap: its line n_d = its own lat through the SAME geometry and model ->
T_d(model); the optimal line -> T_opt. `line_gain_s = T_d - T_opt` (>= 0). Per corner (the ideal
lap's corner windows, `_corner_windows`): gain, min speed (yours under the model / optimal),
n at turn-in (first row of the window where |kappa_h| > 30 % of its peak), apex (row of min
speed of the optimal) and exit (last such row), for both lines, and the apex Lap Dist shift.
Per corner flags: `edge_limited` (the optimal sits on a bound that is `known = false` or
`unstable`), `extrapolated` (the optimal runs outside any driven lat in that row: topography and
grip there are extrapolated).

Headline: "On the optimal line this car is X s faster than on your line under the same model."
Not added to the ideal lap's time [Opus].

## 7. Inputs on the optimal line

`ideal_inputs.inputs_on_line` on the optimal line with the file's maps, the optimal speed and
`gxt`, `ref = None`: the steering residual r(Lap Dist) is learned on the driven line and is OFF
here (say so in the block's note). Feed the maps the geometric quantities they expect (ks = the
path curvature for steering; gy from §4 for understeer and the throttle map). Corner events
(brake point, throttle on, full throttle) for the optimal line next to yours.

## 8. Endpoint

`GET /sessions/{source}/{file}/optimal-line?lap_number=` ->
`{status: ok | not_computed | insufficient_data, reason, command,`
` corridor {left [[x,z]], right [[x,z]], left_known [], right_known [], coverage},`
` line {x [], z [], lap_dist [], n [], v_kmh [], t []},`
` driven {time_model_s}, optimal {time_model_s, line_gain_s},`
` corners [{n, name, gain_s, vmin_you_kmh, vmin_opt_kmh, turn_in {you, opt}, apex {you, opt},`
`   exit {you, opt}, apex_shift_m, edge_limited, extrapolated}],`
` inputs {...same shape as /ideal-lap inputs where it applies}, confidence, notes}`.
Coordinates in this file's `/trackmap` frame: fit a 2D affine map (reflection allowed: the
trackmap negates latitude) from the file's world Pos X/Z to its /trackmap positions over the
lap; refuse when the fit's RMS > 0.5 m. `not_computed` carries the tool command to run.

## 9. UI (`static/index.html`, Compare tab)

"Optimal line" button next to "Ideal lap": corridor edges on the map (solid where measured,
dashed where only driven or unknown), the optimal line in a new token `--ghost-optimal`, a ghost
car moving on its `t`, its speed on the Speed trace over your lap distance, and a card with the
headline and a per-corner table (gain, apex shift, turn-in / apex / exit offsets "1.2 m wider",
flags). Even without a car fit the corridor alone can be drawn (Map: "Track edges" toggle) so the
user can see where a survey lap is needed.

## 10. Phases and checks

| Phase | Builds | Gate |
|---|---|---|
| P0 | corridor + survey list + build flag + coverage report | V-C1: each qualifying lap's positions rebuilt as C(s) + lat R: median RMS <= 0.5 m, p95 <= 1.5 m per track. Tests on `tests/synthetic_track.py` (known width, one-sided coverage, normal sign). |
| P1 | camber2 in the topography, line geometry, solver offsets | V-G (§4). Existing ideal-lap tests unchanged. |
| P2 | min-curvature start, min-time optimiser, tool, cache | V-T1 T_opt <= T_d for every qualifying lap; V-T2 the line inside the bounds everywhere; V-T3 synthetic: hairpin before a long straight -> apex later than the geometric apex; a corner whose outside is banked (camber2) -> line wider than without banking; V-T4 deterministic (same input, same line); budget §5.4. |
| P3 | inputs on the optimal line | the inputs block's own tests on the synthetic maps; residual off. |
| P4 | endpoint + UI | API tests, Playwright test like `tests/ui/test_ideal_lap.py`. |

Real-data report after P2 (`OPTIMAL_LINE.ps1 --report`): per track and car, T_d, T_opt, gain,
corners with the largest gain, share of the line on unknown or unstable edges.

## 11. Builder-check resolutions (12/4/2026, all [Opus])

R1 Kinematic vs specific force. The recorded `G Force Lat/Vert` are KINEMATIC
(`recorder.py:801-803`, `mLocalAccel / 9.81`; gz ~ 0 on flat ground), and the car model was fitted
on them, so its grip already holds the help of the banking where the fit's samples were banked.
Measured banking (topography files of 12/4): COTA p50 1.4 deg, p90 1.9, max 4.5; Road Atlanta
p50 0.7, p90 1.8, max 4.5; the other tracks have no heights yet. sin(1.9 deg) = 0.033 g, ~2 % of
the grip. Decision:
- The optimiser uses the physically right tyre demand of §4 (`gy0`, `gz0`) with the car as
  fitted. Known bias: on banked rows the fitted grip is up to ~2-3 % high, which favours banked
  corners a little. Logged in DevNotes as follow-up "bank-corrected car fit" (refit on specific
  force = kinematic + the topography bank at the driven lat); NOT done in v1 because it changes
  every ideal-lap result.
- V-G compares the KINEMATIC part only: predicted `ks * v^2 / g` vs `G Force Lat`, `kv * v^2 / g`
  vs `G Force Vert`. The "banking lowers the RMS" check of §4 is dropped (cos(phi) ~ 1: it cannot
  show anything). Limits otherwise as §4.
- The inputs maps get the kinematic gy (`ks * v^2 / g`), the quantity they were fitted on.

R2 Which car. One optimal line PER FILE: `ideal_store.car_for_lap(path, None)` (the file's own
trimmed car). Cache key: `<file stem>_<fit fingerprint>_<OPTIMAL_LINE_VERSION>.json`. The tool
takes `--file <recording>` (no `--lap`); `--all` runs every file with a fit. The endpoint looks up
the analysed file's cache.

R3 `driven_side` and laps outside the corridor. `driven_side` = the largest |lat| on that side
among qualifying-lap samples whose two wheels on that side are on track surface (`Surface Type`
0 dry, 1 wet, 5 kerb, 6 special; not grass 2, dirt 3, gravel 4); files without Surface Type use
the row's p98. In §6 an analysed lap's n_d is clipped to the bounds; `clipped_share` (share of rows
clipped by > 0.1 m) is returned, and above 2 % the comparison carries the note "your lap leaves the
corridor; the comparison uses it clipped" and confidence `low`.

R4 V-T1 scope. Starts: A (minimum curvature) and B (the file's best qualifying lap). After the
descent, every qualifying lap of the file is solved on its own (clipped) line; any lap with
T_d < T_opt becomes an extra start (at most 3 more). V-T1 then holds for every qualifying lap of
the file; a remaining violation is a failure to investigate, not a tolerance to add.

R5 `corner_limit` with offsets: with constant per-point `gy0`, |gy| first falls then rises with v;
feasibility at the low end still holds while |gy0| < the grip, so the bisection stays valid. Add
an assertion (a point infeasible at 6 m/s while feasible above it is an error).

R6 V-G's n (12/6/2026, Task 5; replaces "n = that lap's own lat (smoothed 0.5 s)" of §4). n = the
lap's 100 Hz positions projected onto the corridor (`track_corridor.project_on_corridor`, smoothed
0.1 s); the same score with n = its Path Lateral (smoothed 0.2 s, one 5 Hz update period) is
reported beside it. Reason, measured: the 0.5 s smoothing alone cost 0.12-0.14 g lateral RMS
(COTA, Road Atlanta); the trajectory's own curvature vs G Force Lat scores 0.025-0.066 g and the
corridor with the projected n the same, while with Path Lateral as n COTA 32/39, Daytona 4/5 and
Road Atlanta 28/51 laps pass (0.100-0.127 g): the 5 Hz Path Lateral loses the line's curvature
between updates (retiming, cubic interpolation, median lags and a smoother centre path were
tried). Caveat: with projected n the corridor centre's own wiggles fold into n, so V-G does not
test the centre's smoothness by itself (2-3 rows more centre smoothing changed the Path Lateral
form by at most 3 %). Limits unchanged. Slides (mean |rear slip| > 10 deg, +-0.5 s) and files on
the first v4 recorder's 5 Hz clock are not scored and are counted.

R7 Grounding in the public lap times (user, 12/6/2026: "ground solves with Ohne's lap-time table
to not produce unrealistic results"). Uses the existing `public_laptimes.match(slug,
layout_len_m, car_model, car_class, game_version)` (Ohne Speed's sheet, imported offline by
`backend/tools/IMPORT_PUBLIC_LAPTIMES.ps1` into `data/track_reference/public_laptimes.json`; never
fetched at run time). Reference = the car's best for that patch (`car_best_s`), else the class
reference (`class_ref_s`).
- Absolute estimates: `T_est = lap_time_s - line_gain_s` (your lap on the optimal line) and, when
  the ideal lap is available for the same lap, `T_est_ideal = ideal.time_s - line_gain_s`
  (labelled an estimate: the two gains come from different settings of the same model).
- Check: an estimate below `reference x PUBLIC_MARGIN` (0.995, the ideal lap's value) ->
  `public_check = "faster_than_public_best"`, confidence `low`, and the note "the optimal line
  beats the public best for this car: almost surely a model error". Nothing is clamped or scaled
  silently; the numbers stay visible with the flag.
- The real-data report (`OPTIMAL_LINE.ps1 --report`) prints per file: lap time, line gain,
  T_est, the reference, % of it and the sheet's band. Gate V-T5: no file's T_est below the
  reference x 0.995. A violation is a method failure to investigate (user rule: improve the
  method, never widen the limit), not a tolerance.
- No sheet or no match: `public = null`, note "no public reference for this car and layout: the
  result is not grounded", confidence at most `medium`.
- The endpoint returns `public {reference_s, kind: car | class, patch, patch_match, band_driven,
  band_estimate, pct_estimate}` and `public_check`; the UI shows it on the card (§9).

R8 User decisions after Task 6 (12/6/2026):
- D1 Late apex / banking (V-T3a/b fail: best apex +0.75 m on a 90 deg corner, +3.4-4.3 m on a
  hairpin; banked outside leaves the apex unchanged): INVESTIGATE THE MODEL before going on. An
  independent cross-check (brute force / dynamic programming over lateral position on one
  corner with the same solver) decides whether it is the model, the optimiser, the geometry or
  the test's apex metric; the expected behaviour must be argued from the point-mass physics,
  not assumed.
- D2 Budget: KEEP 15 MIN per file and speed up the method until long tracks (Le Mans 13.6 km)
  converge in it; never loosen the 2 ms convergence rule.
- D3 Uncertainty: REPORT THE LINE GAIN AS A RANGE. The range is the spread of the converged
  results from the different starts (A, B, R4 extra starts; at least 2); per corner the same.
  Flag "within the method's uncertainty" (shown, not headlined): a lap gain < 0.3 s, and a
  corner gain smaller than that corner's own spread across the starts.

R9 User decisions after Task 6's five fix rounds (12/7/2026):
- D2 revised: the budget SCALES WITH TRACK LENGTH: `budget_s = max(900, 162 * layout_len_km)`
  (2.7 min per km; COTA 5.5 km -> 15 min, Le Mans 13.6 km -> ~37 min). The 2 ms convergence
  rule is unchanged. Measured at HEAD af8f50f: Le Mans start A converges in 1246 s.
- D1 resolved: V-T3a/b are REPLACED by the physics the investigation
  (`docs/superpowers/spikes/optimal-line/2026-12-06-apex-investigation.md`, independent
  collocation cross-check within 0.3 ms) showed a point-mass model implies:
  V-T3a: on the 90 deg R40 rectangle corner the `true_car()` apex lies at 45-52 deg of heading
  turned (middle of the inside contact), and a car with 3x braking, drive and power apexes
  >= 5 m late / >= 55 deg. V-T3b: an outside bank rising 0 -> 24 deg moves the apex >= 1 m wider
  and is faster; 0 -> 6 deg keeps the apex on the inside edge.

R10 User decision after Task 7 (12/10/2026): Road Atlanta failed V-T5 (T_est 98.31 % of the
public car best) because the optimal line used Track Edge width no lap in 11 recordings drove.
The usable bound becomes DRIVEN WIDTH + MARGIN until a survey confirms the edge:
  `b_side = min(edge_bound_side, reach_side + DRIVEN_MARGIN_M)` where `edge_bound_side` is the
  §3.3 bound (w + kerb allowance, or driven_side when the edge is unknown), `reach_side` = the
  largest |lat| on that side reached on track surface by a qualifying lap OR a survey lap (survey
  laps confirm width; they still do not count as race laps anywhere else), and
  `DRIVEN_MARGIN_M = 0.5` [Opus]. A row nobody reached on a side: `reach = 0` on that side.
  New per-side source code 4 = "limited to driven width" where the cap binds; the corridor JSON
  keeps `b_edge_left/right` (the old bound) for the write-up and the UI.

R11 User decision after the Road Atlanta investigation (12/10/2026): CAP GRIP AT WHAT THE CAR HAS
SHOWN. At T5 the optimum asked 2.43 g at 186 km/h while the car's recordings reached 1.85-2.29 g
at 160-200 km/h: the fitted grip is extrapolated on lines nobody drove. Rule [Opus details]:
- Envelope `env(v)` = the p99.5 of |G Force Lat| (kinematic, the quantity the car was fitted on,
  R1) per 10 km/h speed bin over the qualifying laps of the car's fit group (the same reductions
  `ideal_store` fits the car from; survey laps excluded), bins with < 200 samples merged into
  their neighbour, then made non-decreasing-then-smooth only where the data supports it (no
  invented rise); below the lowest / above the highest populated bin the end value is held.
- In the optimiser's model (optimal line AND the driven line T_d, so the comparison stays fair)
  each axle's lateral capacity is `min(A_j(v, ...), env(v))` (a wrapper car; the ideal lap is
  unchanged).
- Report per file: the envelope, the share of the optimal line where the cap binds, and the
  gain / T_est / V-T5 before and after. The cap is not a tolerance: V-T5 and every other limit
  are unchanged.

R12 User decision after R11 (12/10/2026): LIMIT HOW FAST THE LINE MAY TIGHTEN, AT WHAT THE CAR HAS
SHOWN. After R11 Road Atlanta still fails V-T5 (99.34 %, old car fit without the tyre-v3 peaks; corrected fit 12/12/2026: R12 passes at 99.60 %): the point mass spreads each turn
evenly (tightest radius 30-50 % larger than any lap: 110 vs 72-86 m at T6-7) because it has no
yaw dynamics. Rule [Opus details]:
- Envelope `ya_env(v)` = the p99.5 of |Yaw Accel| (rad/s^2, the recorded channel; `lap_raw`
  `yawacc`) per 10 km/h bin over the fit group's qualifying laps, built like R11's envelope
  (survey laps and collision samples excluded, sparse bins merged, ends held, no invented rise).
- On a line, the yaw acceleration the path asks for at speed v is approximated by
  `v^2 |dkappa_h/dsigma|` (the `kappa dv/dt` term is left out and stated as an approximation);
  `dkappa_h/dsigma` is taken over the same time scale as the recorded channel's smoothing
  (~0.2 s x v), so driven lines are not penalised for noise.
- In the solver this is one more speed limit per point: `v <= v_yaw` with
  `v_yaw^2 |dkappa/dsigma| = ya_env(v_yaw)` (bisection, like `corner_limit`), binding code
  `yaw`. Applied to the optimal line AND the driven line T_d (fair comparison); the ideal lap is
  unchanged.
- Gate before real runs: on every qualifying driven lap of the three files the yaw limit binds
  on <= 2 % of the rows (otherwise the kappa' scale is wrong: fix it, don't raise the
  percentile). Report per file the share where it binds on the optimum, and gain / T_est /
  V-T5 before and after.

## 12. Left to the builder
Exact smoothing constants within the stated intents, the control-point layout, the gradient
method, data structures, test fixtures. Any change to a limit in §4 / §10 goes back to the user.
