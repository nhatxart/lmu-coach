# Optimal line: how it works, why it is built this way, and what it found

This is the technical write-up of the optimal-line feature: the method, the decisions and
the measurements behind them, the architecture, the validation results, and the open problems.
The design specs are the formal source (`docs/superpowers/specs/2026-12-04-optimal-line-design.md`,
its §11 resolutions R1-R12, and `2026-12-11-optimal-line-stage2-design.md`). The dated log with
every run is in `DevNotes.md` (12/4-12/12/2026). The apex investigation is in
`docs/superpowers/spikes/optimal-line/2026-12-06-apex-investigation.md`. Every number below comes
from those documents or from the code. Where two sources disagree, the newer one is used and the
text says so.

## Contents

1. [Intent](#1-intent)
2. [Methodology](#2-methodology)
3. [Decisions and their measured reasons](#3-decisions-and-their-measured-reasons)
4. [Architecture and system design](#4-architecture-and-system-design)
5. [Validation results](#5-validation-results)
6. [The juicy details](#6-the-juicy-details) (incl. 6.12, the tool's tyre peaks; 6.13, bridged laps)
7. [Survey laps: how to record and register one](#7-survey-laps-how-to-record-and-register-one)
8. [Limits and open work](#8-limits-and-open-work)
9. [Stage 2: dynamic car model](#stage-2-dynamic-car-model)

---

## 1. Intent

The ideal lap answers "how fast could this car go on **your** line". The optimal line answers
"which line is fastest for this car on this track, and where does yours differ". Line and inputs
are one problem. A corner may not want a geometric apex, because banking, a crest or the following
straight can make it faster to carry speed somewhere else. So the optimal line is **not** a
geometric line (shortest path or least curvature). It is the **minimum-time** line under the ideal
lap's fitted car model, on the 3D track (height, grade, banking, crests), inside the track's real
edges. The inputs on that line come from the existing input maps.

What it gives a driver, per corner: where the optimal line turns in, apexes and exits compared
with theirs, the minimum speed on each line, and how much time the line itself is worth.

Anti-goals, each of which counts as a failure even if the code runs:
- A line outside the known track. A width is used only if it was measured or driven.
- An optimal line that is slower than the driven line under the same model and geometry. That
  would be a bug.
- A confident number built on extrapolated widths or banking. Such corners are flagged instead.

## 2. Methodology

The pipeline in one paragraph: recordings give a **corridor** (a centre path and usable
half-widths every 2 m). Any lateral offset n(s) in that corridor becomes a **3D line** with
curvature, grade, vertical curvature and banking. The ideal lap's **quasi-steady solver** turns
that line into a lap time. An **optimiser** moves n(s) to minimise the time, starting from several
lines, and the converged results give a range. The result is compared with the driven lap **under
the same model**, checked against **public lap times**, and served read-only to the UI.

### 2.1 The corridor (`backend/app/track_corridor.py`)

Built offline by `backend/tools/BUILD_TRACK_REFERENCE.ps1 --corridor-only` into
`data/track_reference/<slug>.corridor.json`. It uses the same input files, lap filters and layout
grouping as the topography. There is one row every 2 m (`ROW_STEP_M`) of the game's Lap Dist,
periodic in the layout length.

**What the recordings measure.** `Track Edge` is a half-width of the track on the side the car is
on. It does not depend on where the car sits: the correlation of |Track Edge| with |Path Lateral|
per 10 m bin is about 0. It is steady within a bin (median p90-p10 spread 0.07 m) and the same
between files (median 0.03-0.05 m). Coverage is the weak point. The share of 10 m bins with
**both** sides measured was 72 % Fuji (15 files), 68 % Road Atlanta (12), 62 % Barcelona (7) and
COTA (4), 35 % Le Mans (4), 36 % Imola, 30 % Daytona and 24 % Sebring (1 file each), measured
12/4/2026.

**Scoring retime.** Lap Dist and Path Lateral are scoring values. Each 5 Hz scoring update is
stamped on the 10 Hz gate up to 0.1 s after it happened, while Pos X/Z are 100 Hz. (The spec's §3.1
called them "10 Hz scoring rows". The newer DevNotes 12/6/2026 measurement says a 5 Hz value on a
10 Hz gate, and that is what this text uses.) Every update is placed inside its 10 Hz gate window
at the time the 100 Hz positions say. The window itself moves by the part of the **local median
lag** that falls outside it, but only for excursions over 5 ms (`WINDOW_SHIFT_MIN_S`), and the
shift is capped at **0.05 s** (`WINDOW_SHIFT_MAX_S`). The cap comes from the data: on clean laps
the scoring runs a steady **13-35 ms ahead** of the positions. Larger values came from disturbed
laps (0.06-0.5 s) and offs or spins, where Lap Dist and the positions disagree by seconds. Capped
updates are counted per layout (`timing.capped`).

**Centre path.** For every sample: the world position, the right-of-travel unit normal r from the
smoothed velocity, and lat = `lateral_sign * Path Lateral`. The centre sample is
`pos - lat * r`. The handedness of "right" in the world x/z plane is not documented, so it is
**detected from data**: the centre is computed with both signs of r, and the correct one makes
laps driven at different lat agree, which gives the smaller spread across laps. A layout is refused
if the two spreads are within a factor 2 (the synthetic ring gives a ratio of 3000). Each row's
centre is the median of its samples, with **one vote per lap and row** (§6.6 explains why).
Samples are slid along their travel direction to the row centre before the median, because
otherwise the median picks one of five samples 0.4 m apart (Task 1: along-track RMS 0.058 m before,
0.0017 m after). The path is then smoothed along s.

**Edges.** Per row and side, `w` = the median |Track Edge| when there are at least 5 samples
(`MIN_EDGE_SAMPLES`); otherwise the edge is unknown. Samples within 0.1 s of a Track Edge sign flip
are dropped, because interpolating between +w and -w passes through 0. A row whose per-file
medians spread by more than 0.5 m (`EDGE_UNSTABLE_M`) takes the smallest file median and is
flagged `unstable` (pit merges, run-off changes).

**Kerb rule.** `KERB_ALLOW_M` = 0.8 m, about half a car's track: the inside wheels on the line and
the outside wheels on the kerb. It applies on a side when the topography's paint shows kerb (kind
5) in that row or a neighbouring row, overlapping the band from 0.5 m inside the edge to 2 m
outside it. The 0.5 m inside is one paint cell: kerbs straddle the edge, and paint only exists
where a wheel touched (Task 1 ruling). Grass, gravel and run-off are not usable.

**Driven extent (R3).** `driven_side` is the largest |lat| on that side among qualifying-lap
samples whose two wheels on that side are on track surface (Surface Type 0 dry, 1 wet, 5 kerb,
6 special; not 2 grass, 3 dirt or 4 gravel). Files without Surface Type use the row's p98, capped
at the measured Track Edge (§6.7 explains why).

**Usable bound (R10, the current rule).**

```
edge_bound_side = max(w_side + kerb_allow_side, driven_side)    (spec §3.3; = driven_side if the edge is unknown)
b_side          = min(edge_bound_side, reach_side + DRIVEN_MARGIN_M)    DRIVEN_MARGIN_M = 0.5 m
```

`reach_side` is the largest on-track |lat| reached on that side by a qualifying lap **or a survey
lap**. Survey laps confirm width but do not count as race laps anywhere else. Rows where the cap
binds get source code 4 ("limited to driven width"). The old bound is kept in the JSON as
`b_edge_left/right` for the UI. Source codes per side: 0 none, 1 driven only, 2 edge, 3 edge + kerb,
4 limited to driven width. After the R10 rebuild the share of rows limited to the driven width
(left / right) was: Barcelona 59 / 44 %, COTA 35 / 66 %, Daytona 66 / 43 %, Fuji 67 / 44 %, Imola
44 / 55 %, Road Atlanta 60 / 60 %, Sarthe 61 / 47 %, Sebring 61 / 45 %. Where the cap binds, the
median cut is 1.1-3.1 m. No survey laps exist yet.

### 2.2 Survey laps and banking across the width (camber2)

Survey laps are slow laps along each edge, listed in `data/track_reference/survey_laps.json`
(`{"entries": [{"file": "<name>.duckdb", "laps": null | [n, ...]}]}`, where `null` means every
lap). They feed the corridor edges, R10's reach and the topography. They are **excluded** from the
ideal-lap car fits, the input maps, the corridor's `driven_side` and the R11/R12 envelopes, because
they hug the edges slowly and say nothing about the race line. Their entries are part of the
optimal-line cache identity (§4.4). How to drive one is in §7.

The topography fits one plane per 2 m row (`h + bank * lat`), because racing laps only cover a few
metres of width. For a corner whose outside is banked more, the topography has an optional
`camber2[]` per row:

```
y(s, lat)    = h + bank * lat + camber2 * lat^2
bank(s, lat) = bank + 2 * camber2 * lat
```

camber2 is fitted only where the row's probes span at least 6 m of lat, with at least 10 % of the
row's probe weight in each outer third, and where the quadratic term lowers the **weighted RMS**
residual by at least 20 %. Otherwise it is 0. (The ruling made both conditions strict. A literal
reading always passed and produced a spurious camber2 of 0.004 from stray probes.) Survey laps are
what make camber2 possible. The topography schema stays 1, and older files read camber2 as 0.

### 2.3 3D line geometry and the specific force (`backend/app/line_geometry.py`)

A line is n(s) on the corridor rows (the car's centre, + = right of travel) with
`-b_left <= n <= b_right`. The path is `P(s) = C(s) + n(s) R(s)`, and sigma is the arc length along
P. The line is resampled to a uniform grid of its **own** arc length. From it:

- **horizontal curvature kappa_h** (+ = left turn), computed as heading change over arc length
  (the turning angle at a point divided by the mean of its two segments), then a light Gaussian
  with sigma 3.5 m of path. 3.5 m matches the standard deviation of `line_of`'s 0.3 s box at about
  40 m/s, so the geometric curvature is as sharp as the recorded one and no smoother;
- **height y** from the topography at (s, n) including camber2; **grade** = dy/dsigma; **vertical
  curvature kappa_v** = d2y/dsigma2, smoothed over about 25 m (the 0.5 s smoothing of `line_of` at
  the speeds where vertical curvature matters);
- **bank angle phi**, the rise of the **left** side (a left turn on a road that rises to the right
  has phi < 0).

The specific force the tyres must give, for a point mass, quasi-steady, with g up:

```
lateral (left axis):  f_y =  v^2 kappa_h cos(phi) + (g + v^2 kappa_v) sin(phi)
normal:               f_n = -v^2 kappa_h sin(phi) + (g + v^2 kappa_v) cos(phi)
```

In the solver's units both are affine in v^2:

```
gy = ks v^2 / g + gy0,   ks = kappa_h cos(phi) + kappa_v sin(phi),    gy0 = sin(phi)
gz = kv v^2 / g + gz0,   kv = -kappa_h sin(phi) + kappa_v cos(phi),   gz0 = cos(phi) - 1
```

Here gz is the deviation from 1 g, so gz0 <= 0. The total normal term kv v^2/g + gz0 rises with
speed on a banked turn (Ruling 1). The only solver change (`ideal_solver.py`) is that wherever it
forms gy from ks and gz from kv, it adds `gy0` / `gz0` from the line, with a default of 0. A driven
line from `line_of` has neither, so the solver is unchanged for existing ideal laps and its tests
pass untouched; the rebuilt topography changes grade on tracks without Pos Y (12/12/2026: Barcelona
and Sarthe now have real heights instead of paint only, COTA and Road Atlanta heights moved and
gained camber2), so ideal-lap results for recordings without Pos Y on those tracks shift. `corner_limit`'s bisection stays valid with constant per-point offsets while |gy0| is
below the grip (R5), and an assertion checks it. The sign of ks was pinned against the recorded
`G Force Lat` on a synthetic ring (`GY_SIGN = 1`).

### 2.4 Kinematic vs specific force (R1)

The recorded `G Force Lat/Vert` are **kinematic** (`mLocalAccel / 9.81`; gz is about 0 on flat
ground), and the car model was fitted on them. So the fitted grip already contains whatever help
banking gave where the fit's samples were banked. Measured banking: COTA p50 1.4°, p90 1.9°, max
4.5°; Road Atlanta p50 0.7°, p90 1.8°, max 4.5°. sin(1.9°) = 0.033 g, about 2 % of the grip.
The decision:
- The optimiser uses the physically correct tyre demand (with gy0, gz0) and the car as fitted.
  Known bias: on banked rows the fitted grip is up to about 2-3 % high, which favours banked corners
  a little. The fix, "bank-corrected car fit" (refit on specific force = kinematic + the topography
  bank at the driven lat), is open work. It is not done because it changes every ideal-lap result.
- The geometry gate V-G compares only the **kinematic** part: `ks v^2/g` against G Force Lat and
  `kv v^2/g` against G Force Vert.
- The input maps get the kinematic gy (`ks v^2/g`), the quantity they were fitted on, never gy0.

### 2.5 The car and the solver

The car is the ideal lap's `CarModel` for the file's own trimmed fit (`ideal_store.car_for_lap(path,
None)`, R2: one optimal line per file), mode `balanced`, the **plain** model: no saturation clamp
(a new line has no measurement to clamp to) and no measured-power offset (that belongs to the
driven speeds). The same settings are used for the driven line, so the comparison is fair. Two
data-backed caps wrap the car for the optimal line **and** the driven line (`CappedCar`). The ideal
lap does not use them.

- **R11 lateral envelope** (`backend/app/grip_envelope.py`): `env(v)` = the p99.5 of |G Force Lat|
  per 10 km/h bin over the fit group's qualifying laps. Bins with fewer than 200 samples are merged
  into a neighbour, then a 3-point median is applied, so every output value is a measured value
  and the data never gets a rise it does not have. Values are linear between bins and the end value
  is held outside the populated range. Samples below 20 km/h are ignored, and contact spikes
  (> 4 g, ±0.5 s) are left out. The cap is **lateral only**: `|gy| <= min(A_f, A_r, env(v))` in
  `ideal_solver._lat_ok`. The tyres keep their own longitudinal room (§6.10 explains why).
- **R12 yaw-acceleration limit**: `ya_env(v)` = the p99.5 of |Yaw Accel| per 10 km/h, built the same
  way, with impact samples dropped on every axis. On a line, the yaw acceleration the path asks for
  at speed v is approximated by `v^2 |dkappa_h/dsigma|`. The `kappa dv/dt` term is left out, which
  is a stated approximation. kappa' is taken over ±0.1 s × v (at least one grid step), the time
  scale of the recorded channel's smoothing. This adds one speed limit per point, `v <= v_yaw`
  with `v_yaw^2 |kappa'| = ya_env(v_yaw)` (bisected), binding code `yaw`.

The solver is the ideal lap's quasi-steady speed solve on the line's 3D geometry: a corner limit
per point, forward acceleration and backward braking passes, power and drag. Every point's speed
is set by exactly one thing: its corner limit, a forward step from the point before, or a backward
step from the point after. The optimiser's gradient relies on that structure.

### 2.6 The optimiser (`backend/app/optimal_line.py`)

**Start A, minimum curvature.** n minimising sum kappa^2 over the rows, using the **exact**
three-point curvature of P = C + nR. Each Gauss-Newton step uses its exact tridiagonal Jacobian
(3-colour central differences), solves a box QP with a primal-dual active set (`_box_qp`), and
backtracks on the true sum. This is pure geometry: a start, never the answer. (The first draft
linearised kappa as a second difference at fixed row spacing. That curvature grows with the radius,
so on a circle the "minimum" was the inside edge. `scipy.lsq_linear` took 365 s on a 926-row test,
against under 1 s for the box QP.)

**Start B, the driven line.** The file's best qualifying lap, as its 100 Hz positions retimed and
projected onto the corridor (`project_on_corridor`), never raw Path Lateral (§6.1 explains why).
Laps are closed at the start/finish line by a smootherstep blend (`close_line`). If they leave the
corridor, the smallest smooth correction pushes them inside: a box QP on the second difference
with a 20 m decay (`PUSH_LEN_M`). Both edits are measured (§5.6).

**Parameterisation.** A periodic cubic B-spline with knots about 8 m apart in corners and up to
30 m on straights. The spacing is chosen from the start line's |curvature| after a 60 m
max-filter, because the line moves across the track before and after a corner, where the start
line is still straight. B-spline basis functions are >= 0, sum to 1 and are C2, so the line has no
curvature spikes at control points.

**Objective.** The solver's lap time on a fixed grid size (a change of grid size would be a small
jump in time that breaks line searches), plus three penalties:
- a smoothness penalty `lambda * sum (dkappa_h/dsigma)^2 dsigma`, calibrated to add 0.02 s on the
  calibration start (B, never A). The design limit is < 0.05 s; on COTA the penalty on the result
  was 0.0046 s;
- the **bound penalty**: the descent evaluates the spline UNCLIPPED, and the row bounds act as a
  stiff C1 exterior penalty (`OVERSHOOT_S_PER_M2` = 1000 s/m² per row past the bound pulled in by
  5 mm, `BOUND_MARGIN_M`). Candidates are scored clipped, and no row ends past its true bound
  (§6.3 explains why the earlier clipping failed);
- a **kink penalty** on row turning angles above 15° (100 s/rad² per row). A line turning more than
  25° at any row is refused outright (`check_kinks`; §6.4 explains why).

**Gradient: an adjoint through the solver's binding chain.** Because every point's speed has one
parent (its corner limit, the previous point, or the next point), the solved profile is a forest
whose roots are the corner-limit points. dT/dv is carried from the leaves to the roots in one
pass. The local derivatives (corner limit, drive or brake demand, power, drag, lateral and normal
demand against v) are central differences of vectorised point functions. The geometry's derivative
with respect to the control points uses grouped central differences of `line_from_offsets`:
controls whose rows, padded by 45 m, do not overlap are moved together. Cost: about one solve per
gradient, against about 300 windowed re-solves for finite differences on a real track. Checked
against central finite differences of the full objective: on the test rectangle -0.254 vs -0.251
and 0.0235 vs 0.0240. On COTA after 150 iterations the large components agree within 1 %
(1.1225 vs 1.1235). At binding switches it differs from FD by 35-75 %, but there FD itself changes
about 2x between step sizes.

**Descent.** L-BFGS-B, restarted after early stops, then **re-knotting rounds** (new knots on the
current best line, refit, descend again). Starts are squeezed affinely into the 5 mm margin and
fitted with knots refined where rows miss by more than 1 cm, for as long as the fit loses more
than 2 ms (up to 4 refinements). That fixed a case where the fit of A lost 0.31 s and the raw
start won unchanged (§6.5).

**Sectors and splice.** Sector boundaries are the top-speed points of straights of at least 250 m.
Each sector is solved on an open window that runs from 60 % back into the previous straight's
acceleration to 60 % into the next one's braking, with the rest of the lap held. Sectors from all
starts run in parallel worker processes, at most 250 L-BFGS iterations per sector and round.
Sectors over 3 km are split once at their longest flat-out run (Le Mans: 8 sectors, largest window
2419 → 1628 points). Full-lap rounds (capped at 300 iterations) are the convergence check. When the
converged starts disagree, the fastest sector of each is **spliced** into one line and
re-converged. On COTA that closed the A-B gap and gained 0.254 s on the best start.

**Apex probes.** Corners are found as peaks of the line's |curvature| above 1/250 m⁻¹, at least
60 m apart. For each corner whose apex sits on the inside edge, the apex is forced 4 m wider. The
forced line starts as a smooth cosine shift (a clipped start cost +1.2 s), is descended on the
probe corridor and then relaxed on the real one, with a cap of 400 iterations each. An improving
probe is spliced in over ±150 m and re-converged. (2 m and 4 m, wider and tighter, at every corner
was tried first: Le Mans ran 10 probes in 163 s with none faster, and COTA did not fit the budget
at all. One depth, apex-on-edge only, was kept because the 24° bank case needs 4 m: 36.123 s at
4 m vs 36.317 s at 2 m.)

**R4 extra starts.** After the descent every qualifying lap of the file is solved on its own
clipped line. Any lap faster than the result becomes an extra start, at most 3, so V-T1 holds for
every qualifying lap by construction. A remaining violation is investigated, never tolerated.

**Convergence rule: 2 ms.** Converged means a full-lap re-knotting round gains less than 2 ms
(`ROUND_MIN_GAIN_S`). An earlier draft used "0.05 % of the lap" (0.061 s on COTA). That rule was
picked so the run would fit the budget, which makes it a limit fitted to a budget, and it was
rejected. The 2 ms rule became affordable through a fast car view (`_FastCar`: demand-independent
load terms kept across feasibility calls; solve 0.265 → 0.150 s, bit-identical) and chunked demand
tables (Le Mans tables 0.852 s on the whole lap vs 0.146 s in chunks of 512 points, bit-identical).

**Budget.** `budget_s = max(900, 162 * layout_km)`, which is 2.7 min per km: COTA 5.5 km → 900 s,
Le Mans 13.62 km → 2207 s (R9). A run stopped by the budget or a cap returns its best line with
`converged: false`.

**Uncertainty: the line gain as a range (D3).** The landscape is multimodal (§6.8), so the gain is
reported as the spread of the **converged** results from the different starts (A, B, R4 extras,
at least 2), with the same spread per corner. A range is only reported when the headline line
converged, and it always includes the headline. A lap gain below 0.3 s, or a corner gain smaller
than that corner's own spread, is flagged "within the method's uncertainty" (shown, not
headlined).

### 2.7 Comparison with the driven lap, grounding and inputs

**Comparison (§6).** The analysed lap's line n_d goes through the same geometry and the same capped
model, giving T_d. `line_gain_s = T_d - T_opt` (>= 0). Per corner (the ideal lap's corner windows):
the gain with its range, the minimum speed on both lines, n at turn-in (first row where |kappa_h| >
30 % of the window's peak), at the apex (the optimum's minimum-speed row) and at exit, the apex Lap
Dist shift, and two flags: `edge_limited` (the optimum sits on an unknown or unstable bound) and
`extrapolated` (it runs more than 0.25 m outside any driven lat in that row). If more than 2 % of
the analysed lap's rows are clipped by more than 0.1 m, the comparison carries a note and
confidence `low` (R3).

**Public lap-time grounding (R7, gate V-T5).** The reference is Ohne Speed's public lap-time sheet,
imported offline by `IMPORT_PUBLIC_LAPTIMES.ps1` into `data/track_reference/public_laptimes.json`
and never fetched at run time. That file is third-party data and is not committed to this public
repo. The reference is the car's best for that game patch, else the class reference. Estimates:
`T_est = lap_time - line_gain` (your lap on the optimal line) and, when the ideal lap exists,
`T_est_ideal = ideal.time_s - line_gain` (labelled an estimate, because the two gains come from
different settings of the same model). If an estimate falls below `reference × 0.995`, the result
gets `public_check = "faster_than_public_best"`, confidence `low` and the note "almost surely a
model error". **Nothing is clamped or scaled.** With no sheet or no match there is no grounding,
and confidence is at most `medium`. Gate V-T5: no file's T_est below the reference × 0.995. A
violation is treated as a method failure, never widened into a tolerance.

**Inputs on the line (§7).** `inputs_on_optimal` runs the file's brake, throttle and steering maps
on the optimal line with the optimal speeds and the kinematic gy (R1). The steering residual r(Lap
Dist), which was learned on the driven line, is off, and the block says so. The optimal-line
throttle is **step-shaped**: it uses the absolute map with no delta form, because no lap was ever
driven on that line, so the throttle goes straight to flat after the minimum. The note says this is
not an instruction to stab the throttle. Real check, Fuji WRT BMW 10/14 L11: the optimal brake
points are mostly 2-11 m later than yours.

---

## 3. Decisions and their measured reasons

Each resolution in the spec (R1-R12), each user decision (D1-D3, U1-U5) and each controller
ruling, with the evidence behind it. "User" means the decision was the project owner's; the rest
were the builder's, open to overturn.

| # | Decision | Why (measured) |
|---|---|---|
| R1 | Optimiser uses specific force (gy0, gz0) with the car as fitted; V-G and the input maps use the kinematic part only | Recorded G is kinematic and the fit was made on it; banking is ~2 % of grip (COTA p90 1.9°); a bank-corrected refit would change every ideal-lap result, so it stays logged as follow-up |
| R2 | One optimal line per file, the file's own trimmed car; cache key `<stem>_<fit fingerprint>_v<version>` | The car fit is per file; the endpoint looks up the analysed file |
| R3 | `driven_side` only from wheels on track surface; clipped analysed laps over 2 % → low confidence | Off-track excursions (grass, gravel) would widen the corridor |
| R4 | Every qualifying lap faster than the result becomes an extra start (≤ 3) | Makes V-T1 hold for every lap by construction; a violation is a bug to investigate |
| R5 | `corner_limit` bisection kept with per-point offsets, plus an assertion | With constant gy0, \|gy\| first falls then rises with v; feasibility at the low end holds while \|gy0\| < grip |
| R6 / Ruling | V-G's n = the lap's 100 Hz positions projected on the corridor (0.1 s), Path Lateral form printed beside it | 5 Hz Path Lateral adds 0.06-0.08 g of curvature noise (RA 28/51 laps pass with it, 51/51 with positions); retiming, cubic/Akima/PCHIP, median lags and more centre smoothing (≤ 3 % effect) were tried and failed |
| Ruling | Slides (mean \|rear slip\| > 10°, ±0.5 s) and the first v4 recorder's 5 Hz-clock file are masked and counted, not scored | Body-frame G is not path-normal in a slide (one Sarthe spin scored 0.18 g even on its own trajectory); the old file's positions sit on the wrong times |
| Ruling | Retime window shift capped at 0.05 s, applied only above 5 ms | Steady scoring leads on clean laps are 13-35 ms; larger values come from offs (up to 18 s); below 5 ms the crossing anchor's own noise (−2.5 ms on the exact ring) moved every update |
| Ruling | Kerb paint counts from 0.5 m inside the edge | Paint cells are 0.5 m; kerbs straddle the edge |
| Ruling | camber2 conditions read strictly (≥ 10 % probe weight per outer third, weighted RMS) | The literal reading always passed and gave a spurious camber2 |
| R7 (user) | Ground every result in the public lap-time sheet; flag, never clamp | User: "ground solves with Ohne's lap-time table to not produce unrealistic results" |
| D1 (user) | Investigate the late-apex / banking test failures before going on, with an independent cross-check | V-T3a/b failed (apex +0.75 m at 90°, +3.4-4.3 m on a hairpin; banked outside left the apex unchanged); see §6.5 |
| D2 → R9 (user) | Budget first kept at 15 min ("speed the method up"), then revised to `max(900, 162 s/km)`; the 2 ms rule never loosened | Le Mans could not converge in 15 min after five fix rounds (start A needs 1246 s); the relative 0.05 % rule was rejected as a limit fitted to a budget |
| D3 (user) | Report the gain as a range over converged starts; flag < 0.3 s | Descent paths end 0.2-0.3 s apart (§6.8) |
| R9 (user) | V-T3a/b replaced by the physics the investigation proved | IPOPT collocation agrees with the optimiser within 0.3 ms; textbook point mass gives a near-symmetric apex unless drive and braking are both well above lateral grip |
| Ruling | Gain range only when the headline converged, and it always includes the headline | A range that does not contain the headline is not backed by data |
| R10 (user) | Bound = min(edge bound, driven/survey reach + 0.5 m) until a survey confirms the edge | Road Atlanta's line used Track Edge width no lap in 11 recordings drove (T_est 98.31 % of the car best) |
| Ruling | `DRIVEN_MARGIN_M` = 0.5 m | Small enough to stay on what was driven, covers lap-to-lap scatter; cost if wrong: the line is slightly too tight until surveyed |
| — (rejected) | Reach scoped to the car class or model | LMGT3-only reach: 99.63 %, Porsche-only 99.62 % (old car fit, §6.12), both passing V-T5 by only 0.12-0.13 %. Track width does not depend on the car, so this is a scope change, not a fix. The hook `reach_filter` exists, off by default |
| R11 (user) | Cap lateral grip at what the car has shown (p99.5 per 10 km/h) for both lines | At Road Atlanta T1 the optimum asked 2.43 g at 186 km/h; the car's recordings reached 1.85-2.29 g at 160-200 km/h |
| Ruling | p99.5, 10 km/h bins, ≥ 200 samples, ends held; lateral-only | Percentile and bins chosen before the runs; the full-circle cap was a bug (§6.10) |
| R12 (user) | Limit how fast the line may tighten at the car's shown yaw acceleration | After R11 the optimum's tightest radii were still 30-50 % larger than any lap's |
| Ruling | kappa' over ~0.2 s × v; kappa dv/dt omitted (stated approximation) | Same time scale as the recorded channel's smoothing, so driven lines are not penalised for noise; gate: binds ≤ 2 % of rows on every driven lap (measured max 0.22 %) |
| — (rejected) | Raising a percentile or a limit to make a gate pass | User rule: improve the method, never widen the limit. Applied to V-G, V-C1, V-T5 and the R12 gate |
| — (rejected) | Coarse-to-fine (30 m knots first) | Made lines slower (rectangle 37.35 → 39.28 s; COTA 125.75 → 127.93 s after 300 iterations) |
| — (rejected) | Threading the adjoint | Slower (0.227 vs 0.112 s, small arrays and the GIL) |
| — (rejected) | Weak-Wolfe L-BFGS for stalled sectors | No better per solve (0.1785 vs 0.1779 s); new knots on the stalled line do restart progress |
| U1-U5 (user, stage 2) | Build the identification + V-D1 first, then stop and report; class priors for GT3 mass/Izz/CG height; slip-angle and body-slip envelopes; stage-1 fallback, never mixed; steering RMS reported before any limit | See [Stage 2](#stage-2-dynamic-car-model) |
| Ruling (stage 2) | V-D1 holds the CG on a soft measured line (sigma 5 cm, ±20 cm band) and smooths model traces like the recorded channels; the gate itself is not loosened | With the CG pinned, windows did not converge even without limits and the yaw rate wandered (0.08-0.15 rad/s RMS); used deviation 2-17 mm RMS; smoothing changes the scores by ≤ 0.003 rad/s, 0.01 g. The band moves the path's yaw rate by 0.004-0.013 rad/s RMS (review round 1) and a 1 cm band does not lower the yaw error |
| Ruling (stage 2) | A slide episode (\|alpha\| or \|beta\| > 10°) that touches a contact window is dropped whole from the slip envelopes | Road Atlanta 10/27 L7: a hit then a 3.5 s spin read 24° of rear slip in the 85-115 km/h bins |
| Ruling (stage 2) | **Stage 2 not integrated**: the app keeps stage 1; stage 2 stays an offline research tool (`--stage2-check`, `--stage2-corners`) | V-D1 fails on every lap of three files (yaw 0.031-0.059 rad/s vs 0.03; Fuji front slip binds 4.5-10.5 %), and on Road Atlanta it increases the gain (T5 1.371 vs 1.050 s) with radii no tighter. V-D3 also fails per corner (corner 1 alone +0.79 %; lap and pair within 0.5 %). The recordings are self-consistent in yaw (0.005-0.023 rad/s), so the yaw failure is the model's. Cost if wrong: a better model shelved until its body-slip dynamics and the front tyre fit are done |

---

## 4. Architecture and system design

### 4.1 Modules

| Module | Role | I/O |
|---|---|---|
| `backend/app/track_corridor.py` | Corridor build (retime, centre, edges, kerb, R3, R10), survey list, `project_on_corridor`, `world_at` / `centre_at` / `bounds_at` lookups | Reads recordings at build time; JSON read-only at run time |
| `backend/app/track_topography.py` | Height / bank / paint per 2 m row, optional `camber2` | Same |
| `backend/app/line_geometry.py` | n(s) → 3D line: ks, kv, gy0, gz0, grade on the line's own arc length | None |
| `backend/app/ideal_solver.py` | The ideal lap's quasi-steady solver; adds `gy0` / `gz0`, the R11 `lat_cap`, the R12 `yaw` limit, an optional `ends=` (open windows) and a `tables=` hook | None |
| `backend/app/grip_envelope.py` | R11 lateral and R12 yaw envelopes, `CappedCar` | None |
| `backend/app/line_validate.py` | V-C1 / V-G scoring, slide mask, 5 Hz-clock detection | None |
| `backend/app/optimal_line.py` | Minimum-curvature start, objective, adjoint, B-spline descent, sectors, splice, probes, `inputs_on_optimal`, `frame_fit` | None (pure) |
| `backend/app/optimal_line_file.py` | Per recording: `run_file` (starts, R4, V-T1), cache read/write, `close_line`, `driven_line`, `compare`, public check | Reads recordings, writes the cache |
| `backend/app/optimal_line_api.py` | `GET /sessions/{source}/{file}/optimal-line`: reads the cache, fits the frame, builds the payload, response LRU | Read-only |
| `backend/tools/optimal_line.py` + `OPTIMAL_LINE.ps1` | Offline host tool: `--validate`, `--file`, `--all`, `--report`, stage-2 checks | Writes caches |
| `backend/app/static/index.html` | Compare tab: "Optimal line" button, corridor edges, ghost, card, per-corner table, "Track edges" map toggle | — |

### 4.2 Data files

| File | Written by | Read by | Committed |
|---|---|---|---|
| `data/track_reference/<slug>.corridor.json` | `BUILD_TRACK_REFERENCE.ps1 --corridor-only` | tool, endpoint, UI (corridor only) | yes |
| `data/track_reference/<slug>.topography.json` (now with optional `camber2`) | `BUILD_TRACK_REFERENCE.ps1 --topography-only` | geometry | yes |
| `data/track_reference/survey_laps.json` | `BUILD_TRACK_REFERENCE.ps1 --survey FILE[:n,n]`, or by hand | corridor, topography, fits (exclusion), cache identity | yes (empty until a survey is listed) |
| `data/track_reference/public_laptimes.json` | `IMPORT_PUBLIC_LAPTIMES.ps1` (goes online once) | grounding (R7) | **no** (third-party) |
| `<grip_profiles>/ideal_lap/*` | ideal-lap fits | car model | no (personal) |
| `<grip_profiles>/optimal_line/<stem>_<fit>_v<N>.json` | `OPTIMAL_LINE.ps1 --file/--all` | endpoint | no (personal) |

`<grip_profiles>` is `data/grip_profiles` in the repo on the host (the tool's `--profiles-dir`
default) and `/data/grip_profiles` in the container through the `GRIP_PROFILES_PATH` mount.
The tool defaults to the repo's `data/sessions` and `data/grip_profiles`. If your `.env` sets
`LMU_TELEMETRY_PATH` / `GRIP_PROFILES_PATH` to other folders, pass `--sessions` / `--profiles-dir`
to match, or the container never sees the cache.

### 4.3 Offline tool vs read-only endpoint

An optimal line costs up to about 15 minutes per file (about 37 on Le Mans; the real runs took
6-13 minutes) with up to 14 worker processes. A web
request cannot do that, so the work is split:

- **Host tool** (`OPTIMAL_LINE.ps1`): runs natively on Windows through `uv` with the backend's
  pinned requirements (plus `casadi` for stage 2 only, so casadi is not a Docker dependency). It
  opens recordings read-only and writes caches.
- **Endpoint** (Docker): only reads the cache. A missing or stale cache returns
  `status: not_computed` with the exact tool command to run (`command`, or null when the file name
  cannot be quoted safely in PowerShell). The corridor is returned even without a fit or a cache,
  so the UI can draw the track edges and show where a survey lap is needed. Reading the cache is
  not free: an uncached `/optimal-line` request loads the recording and runs several full-lap
  solves (the driven-lap comparison and inputs), a few seconds on first view; responses are cached.

The Docker mounts that matter: `data/track_reference` is mounted **read-only** (`:ro`), because the
app only reads corridors, topography, the survey list and the public sheet. `data/grip_profiles`
is read-write (the grip profiles are written by `/analyze`; the optimal-line caches arrive there
from the host).

### 4.4 Caches and their staleness keys

| Cache | Key / staleness | Notes |
|---|---|---|
| Optimal line per file | Recording mtime + size; fit fingerprint; `OPTIMAL_LINE_VERSION` (3) in the file name; `FILE_VERSION` (6); corridor identity (slug, length, built, rows); topography identity; R11 and R12 envelopes; survey entries (`survey_token`) | `stamp_matches` accepts an mtime truncated or rounded to µs, ms or s, because the Docker mount may report a coarser mtime; a change of ≥ 1 s or another size is stale. The mount's precision is assumed, not measured in a container |
| Endpoint response (in-memory LRU) | Recording stat, lap, fit fingerprint (or refusal), cache-file stat, corridor / topography / survey file stats, point count, `OPTIMAL_LINE_VERSION`, `FILE_VERSION`, `API_VERSION`, the public sheet's stat, the trackmap frame's fingerprint | Responses built after an ideal-lap or inputs failure are not cached |
| Ideal-lap fits | As before (the ideal lap's own key) | Shared with `/ideal-lap`; the endpoint passes /ideal-lap's points so the fit is built once |

Coordinates: the response is in the file's `/trackmap` frame. A 2D affine map (reflection allowed,
because the trackmap negates latitude) is fitted from the lap's world Pos X/Z to its /trackmap
positions, and the response is refused when the fit's RMS is above 0.5 m. On Fuji 10/14 it came out
as the identity with z flipped, RMS 0.00 m.

### 4.5 Data flow

```mermaid
flowchart LR
  subgraph Host["Host (Windows, offline)"]
    REC[("data/sessions/*.duckdb<br/>read-only")]
    SUR[survey_laps.json]
    BTR["BUILD_TRACK_REFERENCE.ps1<br/>--topography-only / --corridor-only / --survey"]
    PUB[IMPORT_PUBLIC_LAPTIMES.ps1]
    OLT["OPTIMAL_LINE.ps1<br/>--file / --all / --report / --validate"]
  end
  subgraph Ref["data/track_reference (Docker :ro)"]
    TOPO[slug.topography.json<br/>height, bank, camber2, paint]
    COR[slug.corridor.json<br/>centre, w, b, src, reach]
    PLT[public_laptimes.json<br/>not committed]
  end
  subgraph GP["data/grip_profiles (Docker rw)"]
    FIT[ideal_lap fits]
    CACHE[optimal_line/stem_fit_vN.json]
  end
  REC --> BTR
  SUR --> BTR
  BTR --> TOPO
  BTR --> COR
  PUB --> PLT
  REC --> OLT
  TOPO --> OLT
  COR --> OLT
  FIT --> OLT
  OLT -->|"geometry → solver → optimiser<br/>R11/R12 envelopes, starts, splice, probes"| CACHE
  subgraph Docker["Backend (Docker)"]
    API["GET /sessions/{source}/{file}/optimal-line"]
  end
  CACHE --> API
  COR --> API
  TOPO --> API
  PLT --> API
  FIT --> API
  API -->|"ok | not_computed + command | insufficient_data"| UI[Compare tab<br/>Optimal line card, ghost, track edges]
```

### 4.6 The UI

In the Compare tab, the "Optimal line" button sits next to "Ideal lap". The corridor edges are drawn
under every line: solid where measured (src 2/3), dashed amber where only driven or unknown (0/1),
and for src 4 the measured edge faint plus the usable bound dotted. The optimal line is a ghost in
`--ghost-optimal` that moves on its own model clock. Its speed appears on the Speed trace over your
lap distance, and it does not take one of the four ghost slots. The card shows the headline ("On
the optimal line this car is X s faster than on your line, under the same model"), the range or why
there is none, T_est, the public reference and band, confidence, notes, and a per-corner table
(gain with range, turn-in / apex / exit "1.2 m wider / tighter", apex "4 m later", flags, minimum
speeds, brake point / throttle on / full throttle). A negative lap gain is reported as a model or
optimiser problem, not as a coaching tip. A "Track edges" map toggle works on any response that has
a corridor.

---

## 5. Validation results

All gates are strict. A failing gate means the method gets improved; the limit is never widened.

### 5.1 V-C1 (corridor rebuild) and V-G (geometry), 12/6/2026, unchanged after the R10 rebuild

V-C1: each qualifying lap's positions rebuilt from the corridor as `world_at(Lap Dist, lat)`; per
track median RMS <= 0.5 m and p95 <= 1.5 m. V-G: each qualifying lap's line through
`line_geometry`, kinematic `ks v^2/g` against G Force Lat (0.3 s) and `kv v^2/g` against G Force
Vert (0.5 s) at v > 20 m/s; lateral RMS <= 0.10 g, |bias| <= 0.02 g, vertical RMS <= 0.10 g per lap.

| Track | V-C1 median / p95 (m), laps | V-G pass | lateral RMS (g) | vertical RMS (g) | Path Lateral as n: lateral RMS (g), pass |
|---|---|---|---|---|---|
| Sarthe | 0.05 / 0.07, 7 | 7/7 | 0.048-0.069 | 0.033-0.039 | 0.071-0.085, 7/7 |
| COTA | 0.13 / 0.26, 39 | 39/39 | 0.025-0.068 | 0.033-0.044 | 0.057-0.117, 32/39 |
| Fuji | 0.08 / 0.15, 43 | 43/43 | 0.017-0.025 | 0.071-0.075 (flat) | 0.039-0.065, 43/43 |
| Imola | 0.18 / 0.25, 11 | 11/11 | 0.025-0.034 | 0.069-0.073 (flat) | 0.052-0.067, 11/11 |
| Sebring | 0.04 / 0.04, 5 | 5/5 | 0.026-0.028 | 0.046-0.049 (flat) | 0.038-0.047, 5/5 |
| Barcelona | 0.08 / 0.11, 28 | 28/28 | 0.014-0.021 | 0.027-0.036 | 0.038-0.048, 28/28 |
| Daytona | 0.07 / 0.07, 5 | 5/5 | 0.053-0.056 (bias +0.010) | 0.053-0.055 | 0.073-0.105, 4/5 |
| Road Atlanta | 0.25 / 0.52, 51 (+2 legacy) | 51/51 (+2 legacy) | 0.026-0.070 | 0.043-0.061 | 0.067-0.127, 28/51 |

"(flat)" means the track has no heights yet (no pose recordings), so kv = 0 and the vertical score
only measures the recording's own G Force Vert noise. |bias| <= 0.004 g on every lap except Daytona
(+0.009 / +0.010). The V-C1 table above uses retimed scoring. With the game's own timing, V-C1
**fails on every track** (median 1.05-4.33 m), and the retime is what makes it pass (§6.2). The
switch to heading-change curvature (§6.4) left every V-G pass count identical. After the R10
rebuild (12/10), V-C1 still passes everywhere (median 0.04-0.25 m, p95 0.04-0.52 m), as does every
V-G lap.

### 5.2 V-T1 (never slower than a driven lap)

V-T1 holds on all 45 qualifying laps of the three real files (Road Atlanta 10, COTA 20, Fuji 15),
for every rule version. By construction (R4) and checked on every run.

### 5.3 V-T3 physics tests (replaced per R9)

On the 600/150 m rectangle with 90° R40 corners and 12 m width; the apex metric is the heading
turned at the middle of the inside contact (45° = symmetric):

| Test | Result | Gate |
|---|---|---|
| V-T3a, `true_car` | 46.9°, contact +1.0 m after the midpoint | 45-52° |
| V-T3a, strong car (traction, braking and power × 3) | 60.0°, +9.6 m | ≥ 55°, ≥ 5 m |
| V-T3b, outside bank rising 0 → 24° across 12 m | apex n −5.99 → −1.09 (4.9 m wider); the flat line on the banked track 36.7199 → 36.1065 s | ≥ 1 m wider, faster, ≤ 36.31 s |
| V-T3b, 0 → 6° | apex stays on the inside edge (n −5.983); each 4 m wider probe 0.23-0.44 s slower | stays inside |

### 5.4 Real files: V-T5 (public grounding), current rules (R10 + R11 + R12), corrected car fits (12/12/2026)

Model times are the capped point-mass model on the corridor. T_est = recorded best lap − line
gain. The reference is the car's public best (Porsche 911 GT3 R at Road Atlanta 78.278 s, patch
1.42 exact; COTA 125.226 s; BMW M4 LMGT3 at Fuji 99.553 s).

These are the first runs with the **corrected car fits**. Every earlier result from the host tool
used a car fit built without the tyre-v3 peaks (§6.12), so its fingerprint differed from the app's,
and the app never served those caches. The fits below are the ones the app uses (COTA a1149e79,
Fuji d795b820, Road Atlanta 302f83dd).

| File | Best lap | T_d (model) | T_opt | Line gain [range] | T_est | % of ref, band | V-T5 | Converged, run |
|---|---|---|---|---|---|---|---|---|
| Road Atlanta, Porsche 911 GT3 R, 10/26 | 82.094 s (L11) | 80.627 s | 76.497 s | 4.131 [2.748..4.131] | 77.963 s | 99.60 %, Alien | pass (0.10 % margin) | yes, 358 s |
| COTA, Porsche 911 GT3 R, 11/9 | 131.860 s (L9) | 128.237 s | 124.909 s | 3.328 [1.577..3.328] | 128.532 s | 102.64 %, Good | pass | yes (after the tie fix below), 605 s |
| Fuji, BMW M4 LMGT3, 10/14 | 102.880 s (L11) | 103.727 s | 101.696 s | 2.030 [1.248..2.030] | 100.849 s | 101.30 %, Competitive | pass | yes, 372 s |

V-T5 passes on all three files and V-T1 holds. Road Atlanta now passes, but only just: V-T5
allows a gain of at most 82.094 − 78.278 × 0.995 = 4.208 s on this lap, and the model's optimum
is 4.131 s, 0.077 s (0.10 %) under that limit. Confidence: high on all three. These are stage-1 results; stage 2 is not integrated (see
[Stage 2](#stage-2-dynamic-car-model)).

**COTA and the tie-break (fixed 12/12/2026).** The first two COTA runs with the corrected fit gave
the same 124.909 s line marked **not converged**, with no range and confidence medium, although
each solve ended at 588-590 s, inside the 900 s budget. Start A converged at 126.660 s and start B
at 125.038 s. The sector splice of the two gave 124.9088 s, and its re-convergence also converged,
on the same 124.9088 s. `optimise` picked its result by min(time, start order), so the tie went to
the raw splice candidate, which was added first and carries no run, and `converged` was set False.
`_pick_result` now prefers, on an equal time, the final line of a converged run; otherwise the
order is unchanged (regression test in `test_optimal_line.py`). The rerun gives the same line, now
from the converged splice run, with the range [1.577..3.328] s and confidence high. No cache
version was bumped: the line is unchanged, and only COTA's cache carried the wrong label, so COTA
was rerun with `--force`.

Largest corner gains: Road Atlanta The Esses +0.517 s, then two unnamed corners +0.477 and
+0.458 s; COTA T20 +0.418, T9 +0.404, T5 +0.339 s; Fuji T9/T10 A +0.322, T11/T12 +0.289, T13
+0.285 s (within its spread). Shares: the lateral cap binds on 5.2 % / 4.0 % / 1.3 % of the
optimum (RA / COTA / Fuji); the yaw limit binds on 0.0 % / 0.3 % / 0.0 %; the line sits on a
driven-width bound on 4.7 % / 0.3 % / 0.4 %.

**Old-fit results (history, car fit without the tyre-v3 peaks).** Until 12/12/2026 the review
reruns gave the numbers below. They are kept because the R10-R12 decisions were made on them:

| File (old fit) | T_opt | Line gain [range] | T_est % of ref | V-T5 |
|---|---|---|---|---|
| Road Atlanta 10/26 | 76.256 s | 4.372 [3.085..4.372] | 99.29 % (old fit) | FAIL |
| COTA 11/9 | 125.104 s | 3.132 [1.670..3.132] | 102.80 % | pass |
| Fuji 10/14 | 101.784 s | 1.943 [1.299..1.943] | 101.39 % | pass |

Road Atlanta's history through the rule changes (same file and lap). Every row up to R12 used the
old fit:

| Code state | Gain [range] | T_est % of car best | V-T5 |
|---|---|---|---|
| First run (old closure, old corridor), old fit | 9.224 [6.295..9.224] | 93.09 % | FAIL |
| Closure + no-Surface-Type fix (9ce3536), old fit | 5.136 [3.422..5.136] | 98.31 % | FAIL |
| R10 driven width + 0.5 m, old fit | 4.637 [3.759..4.637] | 98.95 % (old fit) | FAIL |
| (diagnostic) R10 with reach from LMGT3 laps only, old fit | 4.104 | 99.63 % | pass, not adopted |
| R11 lateral cap, old fit | 4.332 [2.874..4.332] | 99.34 % (old fit) | FAIL |
| R12 yaw limit, old fit | 4.372 [3.085..4.372] | 99.29 % (old fit) | FAIL |
| **R12, corrected fit (current)** | **4.131 [2.748..4.131]** | **99.60 %** | **pass** |

With the old fit, the R12 optimum was 0.164 s over the 4.208 s limit. With the corrected fit it is
0.077 s under. (An R11 run with a friction-circle cap gave 99.26 %, also with the old fit, but that
cap was wrong and the run is superseded; see §6.10.)

### 5.5 Runtimes

| Case | Result |
|---|---|
| COTA (5.5 km), synthetic `true_car`, starts A + centre line, defaults, 900 s (af8f50f) | A converged in 612 s, B in 841 s; splice re-convergence stopped by the budget |
| Le Mans (13.6 km), same | A converged in 1246 s (within the R9 budget of 2207 s); the centre-line B start was still descending at the 40-round cap (2190 s run) |
| Real files (R12, driven-line B start), old fit | Road Atlanta 783-803 s, COTA 724-775 s, Fuji 541-559 s, all converged |
| Real files (R12, corrected fit, idle machine, 12/12) | Road Atlanta 358 s, Fuji 372 s, COTA 605 s, all converged (COTA after the tie fix, §5.4) |
| One evaluation, Le Mans, one core | value 0.27 + adjoint 0.13 + gradient 0.12 = 0.52 s |
| One evaluation, COTA | 0.52 → 0.34 s with `_FastCar` |
| Corridor build | 3-21 s per track, all 8 about 1.5 min; `--validate` all tracks about 40 s |
| Endpoint (Fuji 10/14, in-process) | first call 8.8 s, repeat 1.2 s (the /trackmap call is not cached) |

`--all` over every recording: about 15 minutes per file up to 5.5 km and about 37 minutes on Le
Mans, so a day or more for about 60 recordings. Run it overnight. Fresh caches are skipped, so it
can be stopped and restarted.

### 5.6 Driven-line edits, measured

The closure at the start/finish and the push inside the bounds change the driven line, so their
time effect is measured (`dT_edit_s` = T_d(corrected) − T_d(closure only)). With the QP push, every
lap is at most 0.005 s, except two laps whose own positions left the corridor at the start/finish
(Road Atlanta L1 −0.288 s, 1.86 m outside; COTA L6 −0.242 s, 8.0 m outside). The earlier Gaussian
spread gave up to +2.42 s. The analysed best laps of all three files need no push.

---

## 6. The juicy details

### 6.1 Path Lateral is a 5 Hz signal, and it loses the line's curvature

The obvious lateral offset to use is the game's `Path Lateral`. But it updates at 5 Hz, and a racing
line's curvature lives between those updates. Scored as n in V-G, Path Lateral passes only 32/39
laps at COTA, 4/5 at Daytona and 28/51 at Road Atlanta (0.100-0.127 g lateral RMS), while the
trajectory's own curvature scores 0.025-0.066 g. Retiming, cubic / Akima / PCHIP interpolation
through the updates (worse), median lags per 5 s (same or worse) and 2-3 rows more centre smoothing
(−3 %) all failed. It is a data limit of that signal, not of the geometry. So every driven line
(V-G, start B, R4 starts, the analysed lap) uses the lap's **100 Hz positions projected onto the
corridor**. Before that, the 0.5 s smoothing on lat alone had cost 0.12-0.14 g of lateral RMS. The
caveat is that with projected n the corridor centre's own wiggles fold into n, so V-G no longer
tests the centre's smoothness on its own.

### 6.2 Scoring runs 13-35 ms ahead of the positions

With the game's own timing, V-C1 fails on **every** track (Sarthe 1.65 m, COTA 2.54 m, Imola 4.33 m
median), even Sebring with no update shifted. Each 5 Hz scoring value is stamped on the 10 Hz gate
0-0.1 s after it happened, which is 1-4 m along the track at speed. Placing each update in its
window where the 100 Hz positions put it fixes most of this. On some Road Atlanta files the scoring
also runs a steady **15-31 ms ahead** of the positions, which clipping to the window cannot fix
(−1.7 m along the track). So the window itself follows the local median lag, capped at 0.05 s. The
shift matters on Imola (0.51 → 0.18 m) and Road Atlanta (0.42 / 1.59 → 0.25 / 0.52 m). Large lags
are offs: |lag| up to 18 s, and 374 of Sarthe's 413 shifted updates were >= 1 s. Hence the cap and
the counter. The consequence is that V-C1's along-track part depends on the positions, and only its
cross-track part is independent.

### 6.3 The curvature kink at the bounds

The original optimiser clipped rows to their bounds. Moving the line toward the inside clips the
apex rows at the bound while their neighbours keep moving, which creates a curvature spike. The
quasi-steady solver follows curvature instantly: a 0.2 m Gaussian bump with sigma 6 m costs up to
+0.46 s. The objective therefore has a sharp V at the edge, with a backward slope of +3.7 against a
forward slope of −0.2. L-BFGS-B's line search fails in a V and reports "converged". On a 24° banked
outside, the optimiser kept the apex on the inside edge although a line at least 4 m wider was
0.22 s faster, and on 36° it was 0.54 s faster. The edge result was not even a local minimum. The
fix was to evaluate the spline unclipped with a stiff exterior penalty (1000 s/m², 5 mm margin), and
add apex probes that cross the remaining ridge. The 24° case now reaches 36.123 s with the apex
4.75 m wider.

### 6.4 The zigzag hairpin exploit and heading-change curvature

During the sector rework a COTA run reported 114.519 s, about 6 s better than anything else. The
line had folded two hairpins into **zigzags**: rows turning up to 155.7°, with 69 rows over 20°,
where clean lines turn at most 10.1°. The three-point (Menger) curvature 2 sin(θ)/chord saturates
at large row angles. On one 134° turn it saw 28°. The optimiser had found that cutting a hairpin
through a fold was "free". Two fixes followed. A guard (`check_kinks`) refuses any row turning more
than 25°, with a smooth penalty from 15°. And `line_geometry` now computes curvature as heading
change over arc length (turning angle divided by the mean of the two segments), which does not
saturate. V-G pass counts were identical before and after on all eight tracks. Mean lateral RMS
moved only at Sarthe, 0.0559 → 0.0557 g.

### 6.5 The late-apex investigation and the IPOPT cross-check

The first physics tests expected a late apex (>= 5 m after the midpoint) on a 90° corner and a wider
apex on a banked outside. Both failed: the optimum apexed +0.75 m on the 90° corner and +3.4-4.3 m on
a hairpin, and a 6° banked outside left the apex unchanged. The user ruled that the model had to be
investigated before going on, and that the expected behaviour had to be argued from point-mass
physics, not assumed.

- **Independent cross-check.** One corner was solved as a standard curvilinear minimum-time problem
  (states n, heading, v on a 2 m grid; control = path curvature) by direct collocation in
  CasADi/IPOPT, simultaneous, with no B-splines, knots or penalties. Every NLP line was spliced back
  and re-scored by the real solver. On the true car the two methods agree to **0.3 ms** of lap time
  (37.2452 vs 37.2455 s) with different-looking entries: the landscape is flat in the entry shape,
  and the apex is at 47-49° in both.
- **Physics.** The textbook point mass (constant mu, drive cap, brake cap) gives a late apex only
  when **both** longitudinal capacities are well above the lateral one. mu 1.5 with 3 g drive and
  5 g braking puts the apex at 68°; cutting drive alone makes the apex more symmetric, not later.
  The real car at the R40 exit has drive/lateral ≈ 0.37, which is the 46-48° row. So the model's
  near-symmetric apex **is** the point-mass answer, matching the racing rule "fast corner →
  geometric apex, slow corner with strong acceleration → late apex". A car with traction, braking
  and power × 3 apexes +10.6 m late at 61.4°, so the method does produce a late apex when the
  physics calls for one.
- **Banking.** Forcing the apex 1 m wider costs +107 ms flat, +40 ms on a 6° outside bank and +25 ms
  on 12°, and **gains** 81 ms on 24°. The break-even bank gradient is between 12° and 24° across
  12 m. Real banking (COTA p90 1.9°) is far below that, so staying inside is correct there.
- **Two real optimiser defects** came out of it: the kink at the bounds (§6.3), and fit loss. With
  weak traction (kt 0.5) the B-spline fit of start A cost +0.31 s, the descent stalled at 38.626 s,
  and the raw start (38.533 s) won unchanged although the NLP showed 0.027 s to gain on one corner.
  Both were fixed (unclipped penalty, refined knots, probes). kt 0.5 now reaches 38.4943 s.

What the quasi-steady point mass leaves out is yaw inertia and a finite steering rate: its line can
change curvature instantly, which makes long trail-braking spiral entries cheap. That is the
motivation for [stage 2](#stage-2-dynamic-car-model).

### 6.6 One vote per lap: the Sarthe knot

A Sarthe lap that went off at s ≈ 12.2 km sat on a few Lap Dist values while moving. It put 80+
samples into one row against about 40 from all other laps combined, which tied a knot in the centre
path: rows 0.4 m apart, curvature 2.4 1/m, and V-G predicting −274 g. The fix was one vote per lap
and row. Sarthe's V-C1 went from 0.22 to 0.05 m.

### 6.7 The closure ramp that inflated Road Atlanta's gain

The first Road Atlanta run gave a 9.224 s line gain and T_est at 93.09 % of the public best, which
was obviously wrong. Plotting cumulative time against distance split the error in two:
- **About 2 s from `close_line`.** An 80 m straight ramp in n at the start/finish cut the lap's real
  3.5 m S-bend out of T12 and kinked the line (0.013 1/m), so the model car slowed to 123 km/h at
  the line. Fixed with a smootherstep closure that keeps the lap's shape.
- **About 2 s from the corridor.** Three laps from older files without Surface Type ran 25-32 m left
  at T5, which the positions confirm was off the track. Their p98 made b_left 32 m, and the optimal
  line cut T5 at 225-237 km/h. Fixed by capping no-Surface-Type extents at the measured Track Edge.
  Only Road Atlanta's corridor changed (271 rows of b_left up to 24.6 m narrower).

What remained (98.31 %) was the line using Track Edge width that no lap in 11 recordings drove (T5
right: driven 3.3 m, edge 5.2 m), which led to R10.

### 6.8 Path dependence and multimodality

The minimum-time landscape is non-smooth (binding switches) and multimodal. Small last-bit
differences change the descent path, and the ends differ by about 0.2-0.3 s. On COTA, A and B
converged 1.31 s apart in fix round 3 and 0.314 s apart after the sector rework. A wall-clock stop
made two COTA runs differ by 0.32 s (125.066 vs 124.743 s), so a budget-stopped run is not
deterministic. A converged run is: reruns repeat bit for bit. That is why the gain is a range over
converged starts, and why small rule-to-rule changes (−0.26 to +0.04 s under R12) are not credited
to the rule.

### 6.9 The collision sample that broke the envelope

The first R11 envelope used every qualifying-lap sample. On Road Atlanta 10/27 lap 7 the car hit
something at 35-60 km/h, with |G lat| up to 13.6 g over 7 samples. The few samples below 60 km/h
were merged into the 60-80 km/h bin, where 0.5 % is just 3 samples, so the envelope read **12.65 g
at 77 km/h**. The cap was effectively off at the 84 km/h hairpin. Contact spikes (> 4 g, ±0.5 s) are
now left out: no LMU car's tyres give 4 g lateral, and the recorded envelopes peak around 2.1 g on
GT3. The yaw envelope drops impacts on every axis.

### 6.10 The full-circle cap that killed straight-line speed

The first R11 implementation capped each axle's whole friction circle at env(v). Where only
straights were recorded, env is 0.21-0.55 g above 245 km/h, so the drive and braking room vanished
there. On Fuji the capped car topped out at 240 km/h on the straight (recorded 263), and T_d came
out 104.858 s, 1.98 s **slower** than the recorded lap on the same line. The cap is now lateral only
(`|gy| <= min(A_f, A_r, env)`), and the Road Atlanta and COTA R11 numbers from the wrong cap were
superseded.

### 6.11 Road Atlanta: the optimum is the smoother line

(Measured with the old car fit, without the tyre-v3 peaks (§6.12). Kept as history; it was not
redone with the corrected fit, under which Road Atlanta passes V-T5.)

After R11 and R12, the optimum at Road Atlanta turns through the same angle over the same arc as the
laps (T6-7: +47.9° vs +46.9° over 162.8 vs 162.4 m) and stays within 0.6 m of a point some lap drove.
But its tightest 20 m radius is 30-50 % larger: T5 110 m vs 63-82 m, T6-7 110 vs 72-86, T10 49 vs
30-39, T12 67 vs 42-52. The yaw limit cannot bite, because the optimum is the **smoother** line. Its
yaw-acceleration demand uses at most 0.49-0.98 of the envelope per corner (p99 0.57), while the laps
use 0.32-0.87 (p99 0.49-0.63). At T5 / T7 / T10 / T12 both lines are limited by the model's front
axle (mu1 1.33 < rear 1.48), below the lateral envelope. Stitching the best of the 10 laps per
segment gives 79.806 s against the optimum's 76.295 s. What is left is the model itself (perfect
combined slip on the entry and exit of a faster corner, the front-axle grip as fitted) or a line
real drivers do not take. These recordings cannot tell which.

### 6.12 The tyre peaks from a folder that does not exist

For days every result from the offline tool came from a slightly different car than the app's. The
car fit's fingerprint includes the tyre-v3 peak slip per axle, which the knee cross-check uses. The
fingerprint names the fit, and the fit names the optimal-line cache. The store read those peaks
through `grip_profile.load_profile`, which uses `grip_profile.PROFILES_DIR = /data/grip_profiles`,
the container's mount. The tool passed `--profiles-dir` (the repo's `data\grip_profiles`) for the
store's own files only. On the Windows host `/data/grip_profiles` is `C:\data\grip_profiles`,
which exists but holds no car profile, so the lookup failed quietly. The tool fitted the car with no
peaks and got another hash (COTA 8e213e9e vs the app's a1149e79, Fuji 9698f520 vs d795b820). Nothing
failed: the tool wrote valid caches and reported on them, and the app said `not_computed` because
no cache carried its fingerprint. An earlier note had blamed that on the group's laps changing. It
was found only by computing the endpoint's fingerprint inside the Docker container and comparing it
with the host's. The fix is one construction for both,
`ideal_store.store_for(sessions, reference, profiles)`, which reads the peaks from the same
profiles folder, plus a regression test. With the corrected fit, Road Atlanta's gain fell from 4.372
to 4.131 s, and it passes V-T5 (§5.4).

### 6.13 Spins, offs and pit lanes: bridged, not refused (12/12/2026)

COTA 11/09 L12 was refused whole ("line kinked: a row turns 101.3 deg"). It spun near corridor s
2645 m, went back to 2614 m and drove through again, and both passes went into one interpolation, so
n zigzagged row by row. Seven laps of the three cached files were refused this way (spins, big offs,
pit lanes).

- `revisit_spans` finds the corridor s a lap passes twice: `reversed` (the car went back) or `jump`
  (one sample going back more than 2 m).
- Each span is bridged ±10 m with a cubic Hermite. After the lap is closed and pushed inside the
  bounds, any row that still turns more than `KINK_PEN_DEG` (15 deg) is bridged as well: as `off`
  (the run of rows outside the bounds around it) or as `kink` (the kinked rows themselves). This
  takes up to 4 rounds, and the margin doubles each round.
- A bridged lap is compared at low confidence, with a note that names the span and the reason. It
  gets no `t_est` (its recorded time includes the spin). Corners over the span are flagged
  `repaired`, and the coach is told about them. It is neither an R4 start nor V-T1 checked; such laps
  are listed in `v_t1.repaired`.
- No qualifying lap of the three files was bridged, so V-T1 on 45 qualifying laps stands. 55/55 laps
  of the three files now return ok (before: 48).

An incomplete lap (the last lap of a recording that ends during it, `is_complete` false) is refused
as the ideal lap refuses it: "lap N is not a complete lap (the recording ends during it)". COTA L22,
12.3 s, had shown a t_est of -8.2 s. As a second guard, `compare` gives no t_est when it would be
≤ 0 or the recorded time is below 0.8 × the driven line's model time.

---

## 7. Survey laps: how to record and register one

A survey lap measures the track's usable width and the banking across it, where race laps never go.
Until a survey exists, R10 limits the line to the driven width + 0.5 m, so the gain is probably
underestimated on wide tracks.

**Driving it (per track and layout):**
1. Use the current recorder (`recorder\START_RECORDER.ps1`). Heights and banking need the pose
   channels, which recordings since 10/25/2026 have.
2. Drive one **complete** lap slowly with the car hugging the **left** edge: left wheels on the edge
   line, using the kerb tops where a racing car would, never on grass, gravel or run-off. Keep a
   steady speed, so the scoring timing stays clean and the car does not slide.
3. Drive one complete lap hugging the **right** edge the same way.
4. Do not enter the pits on these laps. Ideally record them in their own session; otherwise note
   the lap numbers.

Only samples whose wheels on that side read track surface (dry, wet, kerb, special) count toward
the reach. Wheels on grass or gravel are ignored.

**Registering and rebuilding:**

```powershell
# list the survey laps (or omit :n,n for "every lap of the file"), then build that track
backend\tools\BUILD_TRACK_REFERENCE.ps1 --track road_atlanta --survey "<recording>.duckdb:3,4"
# or rebuild in two steps after editing data\track_reference\survey_laps.json by hand
backend\tools\BUILD_TRACK_REFERENCE.ps1 --track road_atlanta --topography-only
backend\tools\BUILD_TRACK_REFERENCE.ps1 --track road_atlanta --corridor-only
# check the geometry gates, then recompute the optimal lines of that track
backend\tools\OPTIMAL_LINE.ps1 --validate --track road_atlanta
backend\tools\OPTIMAL_LINE.ps1 --all --track road_atlanta --report
```

The corridor line printed by the build reports `survey=<n>`. Survey laps are left out of the car
fits, input maps and envelopes automatically, and the survey entries are part of the optimal-line
cache identity, so affected caches go stale and `--all` recomputes them. Where the edge is unknown
(src 0/1), a survey lap does not widen the bound beyond the driven-extent rule of §2.1. It widens a src-4 bound up to
the measured edge + kerb allowance.

---

## 8. Limits and open work

- **Road Atlanta passes V-T5 by only 0.10 %** (99.60 % of the public car best with the corrected
  car fit; the gain is 0.077 s under what the gate allows). It failed with the old fit (99.29 %, old
  fit; §6.12). A small change in the fit or the corridor could tip it back. The candidates for its
  large gain are unchanged: the model (no yaw transient, perfect combined slip, the fitted front
  grip), the corridor (the envelope of 11 files' widest points + 0.5 m, combined into one line no lap
  drove; the old-fit R10 split was about 3.54 s from combining this car's own laps' widest points,
  0.57 s from the margin and 0.52 s from hypercars' wider reach), or simply laps that are not
  optimal. Stage 2 did not cut it on the model side (old-fit comparison: the dynamic car takes radii
  no tighter than stage 1 and a larger gain, T5 1.371 vs 1.050 s; see
  [Stage 2](#stage-2-dynamic-car-model)).
- **Stage 2 is not integrated** (fails V-D1; an offline research tool). The yaw data-consistency
  check is done: the recordings are self-consistent, so the yaw failure is the model's body-slip
  dynamics. Open: that, a per-file front tyre curve (the BMW's front peak at Fuji is only a lower
  bound), then rerun V-D1 and the Road Atlanta corners. Many stage-2 windows (most on COTA's esses)
  stop at the 3000-iteration cap and are not certified; V-D3 fails per corner on corner 1 (+0.79 %).
- **Bank-corrected car fit** (R1 follow-up): refit the car on specific force (kinematic + the
  topography bank at the driven lat). On banked rows the fitted grip is up to about 2-3 % high now,
  which favours banked corners slightly. Not done because it changes every ideal-lap result.
- **Survey laps**: none recorded yet. On every track 35-67 % of the rows per side are limited to
  the driven width (§2.1). Fuji, Imola and Sebring also have no heights (no pose recordings).
- **Overnight `--all`**: only three files have current caches. `OPTIMAL_LINE.ps1 --all --report`
  over all recordings takes a day or more.
- **Reach scope**: `build_corridor(reach_filter=...)` exists for a class- or car-scoped reach, off
  by default, pending a decision.
- **Docker mtime precision** for the cache's file stamp is assumed (µs / ms / s truncation
  tolerated), not measured inside a real container.
- **Inputs**: the optimal-line throttle is step-shaped (absolute map); the input traces on the
  optimal line are computed but not drawn on the Compare traces yet.
- **Long tracks**: on Le Mans a start far from the answer (the centre line) may still end at its
  caps; a driven-line start was not measured there.
- **Model limits, documented rather than "fixed"**: near-symmetric apexes on GT3/Hypercar-like cars,
  time that is flat in the entry shape (two lines within 0.3 ms), and sensitivity to short curvature
  bumps. Apex and turn-in positions should be read with the D3 range.

---

## Stage 2: dynamic car model

Stage 1 is a quasi-steady point mass. Stage 2 (`docs/superpowers/specs/2026-12-11-optimal-line-stage2-design.md`)
replaces it with a **planar single-track (bicycle) car with quasi-static load transfer**, solved as
a full optimal-control problem along the corridor's centre-line arc: states n, heading relative to
the centre line, v_x, v_y, yaw rate r and road-wheel steer delta; controls steer rate, drive force
and brake force. Axle forces use Magic-Formula slip curves with friction-ellipse combined slip, on
the same axle grip the ideal lap fits, so stage 1, the ideal lap and stage 2 share one grip.
Banking, grade and crests enter as body-frame specific forces, as in stage 1 (R1). Solver: CasADi +
IPOPT with trapezoid direct collocation on the 2 m rows, periodic, warm-started from the stage-1
line. It runs in the host tool only, so casadi is not a Docker dependency.

Car parameters are identified from the recordings where possible (`car_identify.py`): axle
positions and steering gain from kinematics on every car; mass, yaw inertia, CG height and
downforce only on cars with tyre-force channels (Hypercars). GT3s take class priors (user decision
U2). New data-backed caps in the R11/R12 spirit limit slip angle and body slip to what the car has
shown (U3), because without them the solver used 15° of front slip the car never showed. If stage 2
fails on a file, the stage-1 line is served, flagged, and the two models are never mixed in one
comparison (U4). Gates: V-D1 (reproduce driven laps: yaw-rate RMS <= 0.03 rad/s, lateral RMS <=
0.10 g, steering RMS reported first, U5), V-D2 (each limit binds <= 2 % on driven laps), V-T1, V-T5,
V-D3 (cross-check against stage 1 on the synthetic rectangle) and V-D4 (physics tests). The spike
before the build found that on Road Atlanta T5 the dynamic car takes the same wide line as the point
mass (tightest radius 108 vs 112 m) and is 0.086 s faster on the corner, so dynamics alone may not
close the V-T5 gap. Per the user's decision U1, the identification and V-D1 are built first, then the
work stops for a report.

### Results (12/12/2026)

Findings: `docs/superpowers/spikes/optimal-line-stage2/2026-12-12-vd1.md`. Code: `car_identify.py`,
`slip_envelope.py`, `optimal_line_ocp.py`, `optimal_line_s2check.py`; tool `OPTIMAL_LINE.ps1
--stage2-check` / `--stage2-corners`.

**Identification.** All three checked files are GT3 (no tyre-force channels), so a, b and the
steering gain are identified from the axle lateral ground velocities and m / h / Izz are class
priors (1330 kg, 0.42 m, Izz = 0.67 m a b).

| File | a m | b m | L m | steer gain rad/unit | R² front / rear | Izz kg m² (prior) |
|---|---|---|---|---|---|---|
| Road Atlanta, Porsche 992, 10/26 | 1.342 | 1.084 | 2.426 | 0.323 | 0.995 / 0.998 | 1296 |
| COTA, Porsche 992, 11/9 | 1.369 | 1.084 | 2.452 | 0.329 | 0.996 / 0.998 | 1322 |
| Fuji, BMW M4, 10/14 | 1.486 | 1.419 | 2.905 | 0.338 | 0.999 / 1.000 | 1879 |

Yaw Rate and Steering Pos are both negative in a left turn on these files, measured on their own
against G Force Lat (`measure_signs`, no geometry fit: the sign agrees on 98.9 / 99.5 / 99.3 % of
turning rows for yaw and 96.2 / 98.6 / 97.6 % for steering, Road Atlanta / Fuji / COTA). Tyre v3 peak slip: Porsche 4.0 / 3.91° (front / rear, both observed); BMW 5.34° front
(`rising_at_edge`, only a lower bound) / 2.28° rear. Mass / Izz / h identification is tested on
synthetic force laps only.

**Envelopes (U3).** Built like R11 (p99.5 per 10 km/h on the fit group's qualifying laps). One fix:
a slide episode (|alpha| or |beta| > 10°) that touches a contact window is dropped whole (Road
Atlanta 10/27 L7: a hit then a 3.5 s spin read 24° of rear slip). Road Atlanta after the fix:
alpha_f 5.6-6.6°, alpha_r 3.0-5.8°, beta 2.6-4.4° below 215 km/h; 0.5-1.6° above 225 km/h.

**OCP and V-D3.** Fixes found while building it: `power(v, gy)` is net of drag (drive ≤ power +
drag); one signed longitudinal force plus a brake split (separate drive and brake forces stayed on
together); a second-difference penalty on r, v_y, delta and F_x against the trapezoid's odd-even
mode; corner drag is not applied, because the bicycle's Fy sin(alpha) is that loss. V-D3 on the
synthetic rectangle (Izz smaller, × 0.25 of the prior ratio, not → 0; DMAX 10; envelopes off): **lap
and pair within 0.5 %, corner 1 alone +0.79 % (FAIL per corner)**. Per corner window (150 m before
to 250 m after): corner 0 +0.48 %, corner 1 +0.79 %, corner 2 +0.30 %, corner 3 +0.42 %; lap
+0.055 %; corners 0+1 as one window +0.23 % (a separate, weaker check: corners 0 and 1 are 150 m
apart and their windows overlap). Apex heading 49.3 vs 46.9° (within 3°). The test asserts each
corner, with corner 1 as a strict xfail. With the real inertia the lap is slower (+4.8 ms). On
stage 1's own line stage 2 is 0.82 % slower (the cornering drag a point mass does not have).

**V-D1 (gate unchanged).** 600 m windows every 500 m (central 500 m scored, entry at the recorded
speed): track the recorded speed, then solve free speed on the same line. Two measured method
changes: the CG follows a soft measured line (sigma 5 cm, ±20 cm band; with the CG pinned, the
body slip followed the line's centimetre-scale curvature and windows did not converge; used
deviation 2-3 mm RMS on Road Atlanta, 8-17 mm on Fuji), and model traces are smoothed in time like
the recorded channels before scoring (raw numbers differ by ≤ 0.003 rad/s, 0.01 g). The free speed
on the lap's line is **stitched per window**: each window enters at the recorded speed and only its
central 500 m is kept, so the lap time is a sum of window times, not one continuous solve. A window
counts as solved on CasADi's success flag, which also accepts IPOPT's Solved_To_Acceptable_Level;
the review rerun of the tracking solves (12/12) found 0 acceptable-level tracking windows on all three
files; the free solves were not rerun, so their acceptable-level count is not known.

| File (laps) | Yaw RMS rad/s (limit 0.03) | Path floor v·kappa | Lat RMS g (limit 0.10) | Limits binding (gate 2 %) | Free speed on the lap's line | Steering RMS rad | Not certified (window at the 3000-iteration cap or failed) |
|---|---|---|---|---|---|---|---|
| Road Atlanta 10/26 (10) | 0.036-0.042, **FAIL all** | 0.031-0.046 | 0.036-0.042, ok | ≤ 1.7 %, ok | 1.55-3.20 s under the lap on the 9 laps whose free windows all solved (L5 not counted) | 0.016-0.022 | **L4 and L5 not certified**: tracking window at the cap (L4 @1950 m, L5 @3450 m); L5 also a free window at the cap |
| Fuji 10/14 (15) | 0.034-0.050, **FAIL all** | 0.024-0.040 | 0.06-0.08, ok | alpha_f 4.5-10.5 % on every lap, **FAIL**; others ≤ 1.5 % (R11 3.3 % on L8) | 6 of 15 laps 0.05-0.50 s slower than recorded (**FAIL**); 8 laps 0.07-2.58 s faster; L17 (−0.38 s) has a free window at the cap and is **not counted as faster** | 0.019-0.025 | Tracking window at the cap on L3, L5, L10, L11, L15 (two), L17; L17 also a free window at the cap |
| COTA 11/9 (20) | 0.031-0.059, **FAIL all** | 0.035-0.048 | 0.038-0.048 ok on 19/20; L6 0.166 **FAIL** (window unsolved) | ≤ 1.7 %, ok | 0.78-5.52 s under the lap, but only L1 and L14 have every window solved: the other 18 are not certified | 0.021-0.030 | 18 laps: 1-3 free windows at the cap (mostly the esses), one Restoration_Failed, one Infeasible; tracking windows unsolved on 8 laps |

**Yaw diagnostics (review round 1, 12/12, tracking solves rerun with `--track-only`).** Per lap,
RMS rad/s over the scored rows: the soft band's effect on the path's yaw rate v·(kappa(model's
n) − kappa(measured line)); the path floor v·kappa − Yaw Rate on the measured line and on the
**model's own** n; and the recording's own consistency, Yaw Rate against v·kappa(measured line) −
d(beta)/dt (beta from Local Vel, + left; the body heading is the course minus beta), on the
corridor nodes and at 100 Hz from the world positions (no corridor).

| File | Model yaw | Band effect (raw / 0.2 s smoothed) | Floor on measured line | Floor on model's n | Recording: r vs v·kappa − beta' (nodes / 100 Hz) | v·kappa alone (no beta') |
|---|---|---|---|---|---|---|
| Road Atlanta (10) | 0.036-0.042 | 0.0055-0.0081 / 0.0037-0.0058 | 0.031-0.046 | 0.032-0.046 | 0.011-0.014 / 0.008-0.010 | 0.034-0.048 |
| Fuji (15) | 0.034-0.050 | 0.0067-0.0133 / 0.0056-0.0113 | 0.024-0.040 | 0.027-0.042 | 0.009-0.013 / 0.005-0.008 | 0.023-0.040 |
| COTA (20) | 0.031-0.059 | 0.0055-0.0184 / 0.0036-0.0142 (≤ 0.0088 / 0.0066 without L6, L10, both unsolved) | 0.034-0.048 | 0.035-0.050 | 0.016-0.023 / 0.007-0.010 | 0.035-0.049 |

With + d(beta)/dt instead the recording misses by 0.04-0.11 rad/s, so the sign is measured, not
assumed. Tighter band (sigma 1 cm, ±4 cm): Fuji L9 0.0371 → 0.0363 (band effect 0.0071 → 0.0024),
Road Atlanta L1 0.0356 → 0.0376 (0.0061 → 0.0023); Fuji L2 and Road Atlanta L11 then stop at the cap
(3 and 2 windows). The model's own kinematics close to 0.004-0.009 rad/s on most laps (r against
v·kappa − beta'; COTA L1 0.019, L19-L20 0.010-0.013, the unsolved COTA L6 / L10 0.032-0.038).

**Road Atlanta corner optimum (the user's question, U1).** Stage-2 windows start at the stage-1
optimum's speed, reward 200 m at the exit speed, use the R10 corridor, the file's identified car
and its envelopes. Stage 1 is the file's cache (T_opt 76.256 s). R20 = tightest 20 m radius of the
line in the window.

| Window | Stage 2 free optimum | Stage 1 optimum | Laps (recorded, 10) | Gain over best lap's line, stage 2 / stage 1 |
|---|---|---|---|---|
| T5, 650-1150 m | 9.270 s, vmin 160.6 km/h, R20 102.1 m | 9.579 s, 149.5 km/h, 99.0 m | 10.85-11.46 s, 107-120 km/h, 59-76 m | 1.371 / 1.050 s |
| T6-7, 1250-1750 m | 9.105 s, 174.3 km/h, 113.5 m | 9.245 s, 163.4 km/h, 109.4 m | 10.38-10.75 s, 124-135 km/h, 71-82 m | 1.060 / 0.882 s |
| T10, 1800-2400 m | 14.096 s, 94.6 km/h, 46.5 m | 14.072 s, 94.3 km/h, 47.0 m | 15.26-15.85 s, 67-81 km/h, 30-38 m | 0.724 / 0.715 s |

Stage 2 does not tighten the radii toward the laps' and does not cut the gain: the gain grows at T5
and T6-7 and is equal at T10. The slip envelopes bind in the free optimum (T5 alpha_r 17 %, beta
11 %) and it still takes the wide line. This confirms the spike on the real file's car.

**Reading.**
- **The yaw failure is a model limit, not a data limit and not the soft band** (revised in review
  round 1; it was called a "model / data limit" before the diagnostics above). The recording is
  self-consistent: Yaw Rate = v·kappa(measured line) − beta' to 0.005-0.010 rad/s at 100 Hz and
  0.009-0.023 on the corridor nodes, below 0.03 (COTA's nodes reach 0.023 rad/s, a margin of
  ~0.007), so the gate is not blocked by the data. The
  line's v·kappa alone misses the recorded yaw by 0.023-0.049 rad/s: that gap is the body-slip rate
  beta', and the model's yaw sits on that floor (it does not reproduce LMU's beta'). The soft band
  moves the path's yaw rate by only raw 0.0055-0.0133 rad/s on solved laps (0.2 s smoothed
  0.0036-0.0113; COTA's two unsolved laps L6 / L10 up to 0.0184 / 0.0142), the floor on the model's own path is within 0.000-0.004 of the floor on the measured
  line, and a 1 cm band does not lower the yaw error. Izz ±50 % (0.0396-0.0399 on Road Atlanta L11)
  and MF peak slip × 0.7 / × 1.4 (0.0437 / 0.0412) do not move it either. Body-slip RMS model vs
  recorded: 0.5-0.8°. What is left is the model's body-slip dynamics (tyre transient / relaxation,
  load transfer, the identified geometry or the MF shape); a model that tracked LMU's beta' would
  meet 0.03 on these recordings.
- Lateral g and grip pass on Road Atlanta and Fuji; free speed on the driven lines is 1.6-3.2 s
  under the recorded lap on Road Atlanta, so the grip is not too low.
- Fuji's front slip binding comes from the BMW front tyre peak (5.34°) being only a lower bound
  (`rising_at_edge`): the MF front curve is too soft, so the model needs more front slip for the
  recorded force than the car showed.

Runtime: stage-2 window solves 1-7 s (free) / up to 50 s (fixed line); V-D1 about 100 s per Road
Atlanta lap, 130 s per Fuji lap.

### Decision: stage 2 is not integrated

Stage 2 fails its own validation gates (V-D1 yaw on every lap of every file, Fuji's front slip
binding and slower-than-recorded laps; V-D3 per corner on corner 1) and, where it was meant to help, it increases Road Atlanta's
gain instead of cutting it. So the app keeps stage 1, and the endpoint serves the stage-1 line. At
the decision Road Atlanta was flagged (V-T5 fail, confidence low, old fit); with the corrected
car fit (12/12/2026) it passes by 0.10 % (§5.4). Stage 2 stays an offline research tool,
`OPTIMAL_LINE.ps1 --stage2-check` / `--stage2-corners` (needs casadi, which the wrapper adds;
nothing is cached). Cost if this is wrong: a better model is shelved until the open work below is
done.

Open work before revisiting:
1. Done (review round 1): the yaw data-consistency check. The recordings are consistent to
   0.005-0.023 rad/s, so the yaw gate is reachable; the open item is the model's body-slip
   dynamics (see Reading).
2. A per-file front tyre curve (fit the MF front curve, or its C, from the data), starting with the
   BMW at Fuji, whose front peak is only a lower bound.
3. Then rerun V-D1 and the Road Atlanta corners and decide on integration (S2-c).
