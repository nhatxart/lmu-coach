# Apex investigation (optimal line, spec R8 D1) - 12/6/2026

Branch `optimal-line`, from HEAD 1acb8d4. Read-only on backend/app and backend/tests.
Scripts in this folder (`common.py` + `q*.py`), outputs in `out/`. Run from the repo root:
`uv run --no-project --with numpy --with scipy --with duckdb --with fastapi --with pydantic python -u docs/superpowers/spikes/optimal-line/<script>`

Status: DONE (Q1-Q5), see Q5 for the verdicts and proposed changes.

## Q1 Metric: where is the apex of the current optimum?

`q1_metric.py`, `q1b_shape.py`. Rectangle 600/150 m, R40, width 12, true_car, `optimise` from A
(current code: 37.2455 s, converged, 38 s). Positions relative to the corner's geometric midpoint
(centre-line s), corners 0..3 (1 and 3 lead onto the 600 m straight):

| corner | argmin n (test metric) | inside contact (n within 5 cm of the edge) | min speed at | peak curvature at |
|---|---|---|---|---|
| 0 | -0.4 | (n_min -5.92, no contact) | -9.6 | -11.9 (R 61.7) |
| 1 | +0.75 | -1.25 .. +2.75 (mid +0.75) | -1.6 | -6.2 (R 64.2) |
| 2 | -0.1 | -2.1 .. +1.9 | +2.0 | -2.7 (R 64.2) |
| 3 | +1.1 | (n_min -5.97, one row) | -8.6 | -10.9 (R 61.8) |

The reviewer's early-bias concern is real in principle (argmin = first row of the stretch) but
here the stretch is only 4 m long: its midpoint is +0.75 m, the same as argmin. By the spec's own
definition (Â§6: apex = row of MIN SPEED) the apex is at or BEFORE the midpoint (-9.6 .. +2.0 m).
Peak curvature is before the midpoint on every corner. **The metric does not explain V-T3a.**

Corner shape (`q1b_shape.py`, corner 1; two-arc lines spliced into the optimum; window time over
a-100 .. b+150 m; heading turned at the inside contact, 45 deg = symmetric):

| line | lap s | window s | contact | heading at contact | v min km/h (at) | brake on | throttle on | v at b+100 |
|---|---|---|---|---|---|---|---|---|
| optimum | 37.2455 | 7.6589 | +0.8 | 46.9 | 115.2 (-1.6) | -79.2 | +0.8 | 169.8 |
| min curvature A | 37.3523 | 7.7167 | +1.0 | 46.6 | 117.5 (+5.7) | -77.1 | +8.0 | 167.6 |
| two-arc 45 | 37.5598 | 7.8600 | +0.8 | 46.3 | 124.2 | -84.9 | +7.8 | 162.5 |
| two-arc 55 | 37.3938 | 7.8164 | +7.0 | 55.3 | 113.1 (-2.4) | -86.9 | 0.0 | 171.3 |
| two-arc 60 | 37.4909 | 7.9184 | +11.3 | 60.5 | 109.2 | -86.8 | -15.9 | 171.7 |

The optimum is a long double spiral: it leaves the outside edge at -79 m while braking (trail
braking, radius 513 -> 64 m), touches the inside -1..+3 m, and is back on the outside at +68 m.
It turns 47 deg before the contact: symmetric in heading. It beats the best textbook late apex
(two-arc 55) by 0.157 s on this one corner, almost all on the entry (brake 7.7 m later).

**Better apex metric:** the heading turned at the middle of the inside contact (45 deg =
symmetric on a 90 deg corner), plus the min-speed row (spec Â§6). Metres after the midpoint
depend on radius and width, and argmin n is noisy (corner 0 / 3 never touch the edge exactly).

## Q2 Independent cross-check: direct collocation (IPOPT)

`q2_curvi.py` (needs `--with casadi`): one corner (corner 1, from a-120 to b+400 m), standard
curvilinear minimum-time form (states n, xi, v on a 2 m grid of centre-line s, control = path
curvature), IPOPT with exact derivatives, SIMULTANEOUS (speeds are variables, no nested solve,
no B-splines, no knots, no smoothness penalty). Car: the solver's own `_feasible` edges at
gy = 0 (drive, brake) and its lateral capacity A(v), joined by a friction ellipse (the real
edges are within 1-6 % of an ellipse: `q3_caps.py`, e.g. traction at u 0.5 / 0.9: 0.856 / 0.463
of the u = 0 value vs ellipse 0.866 / 0.436), power and drag from the car, the solver's rule
(drive limit at the step's start, braking at its end). Every NLP line is spliced back into the
corridor and RE-SCORED by the real `optimal_line.lap_time`. (`q2_nlp.py` / `q2_ipopt.py`:
earlier Cartesian attempts, ill-conditioned, kept for the record; they supply the car tables.)

R40 rectangle (`out/q2_curvi_all.txt`; NLP from A, two-arc 55 and two-arc 60 all reach the
SAME optimum):

| car | optimiser lap | NLP line, real lap_time | NLP contact (heading) | optimiser contact (heading) |
|---|---|---|---|---|
| true_car | 37.2455 | 37.2452 | +0.6..+4.6 (48.8) | -1.25..+2.75 (46.9) |
| kt 0.5 | 38.5328 (= start A, see below) | **38.5056** | -1.4..+2.6 (45.7) | A (46.6) |
| kt 0.3 | 42.2560 (= A) | **42.1287** | -1.4..+2.6 (45.2) | A (46.6) |
| power 0.35 flat | 38.7243 | 38.6668 (from arc55) / 38.7683 (from A) | +0.6..+4.6 (48.6) | (47.2) |
| power 0.2 flat | 41.6342 | 41.8129 | -1.4..+2.6 (46.4) | (48.3) |
| kb 2.0 | 36.6537 | 36.8286 | +0.6..+4.6 (49.0) | (47.1) |
| kb 0.5 | 38.1644 | 38.2991 | +0.6..+4.6 (48.6) | (46.9) |

- On the true car the two methods agree to 0.3 ms of lap time with different-looking lines
  (NLP turns in at -63 m, optimiser at -79 m): the landscape is FLAT in the entry shape, and the
  apex is +2..3 m / 47-49 deg in both. **The optimiser finds the model's optimum here.**
- Where the NLP line re-scores slower than the optimiser (power 0.2, kb 2, kb 0.5: 0.13-0.18 s)
  it is the NLP's approximations (ellipse, its own discretisation, no 3.5 m curvature smoothing)
  that cost on the real solver; the APEX they find is the same within ~3 deg.
- **Optimiser defect (new):** with kt 0.5 and kt 0.3 `optimise()` returns start A UNCHANGED
  (`q2_kt.py`): the B-spline fit of A at 8 m knots costs +0.31 s (38.533 -> 38.844), the descent
  recovers only to 38.626 (L-BFGS "converged" by FACTR twice), so the raw start wins. The NLP shows
  0.027 s (kt 0.5) and 0.127 s (kt 0.3) to gain on corner 1 alone. Same mechanism as the task-6
  "fit loss" (I-1(4)), now on a car whose landscape is flatter.
- The real solver is very sensitive to short curvature bumps (a 0.2 m Gaussian bump, sigma 6 m,
  on A costs up to +0.46 s, `q2_kt.py`): quasi-steady speed follows curvature instantly, so a
  fit that wiggles the line by centimetres around the apex is expensive. That is why the fitted
  start is so much slower and why the landscape is kinked.

R15 corners (90 deg, same rectangle, `out/q3_r15.txt`): optimiser apex heading 45.3-49.4 deg,
NLP 43.5-45.3 deg, real-lap re-score of the NLP 0.05-0.23 s SLOWER than the optimiser (the
ellipse / discretisation matter more on a tight corner); kt 0.5 again: optimiser = A.

## Q3 Physics: what does the point mass predict?

`q2_curvi.py --simple=mu,amax,bmax`: the textbook point mass (constant mu friction ellipse,
drive cap amax, brake cap bmax, no drag, no power curve), same corner, same NLP. Heading at the
middle of the inside contact (45 = symmetric):

| mu, amax, bmax (g) | R40 | R15 |
|---|---|---|
| 1.5, 1.5, 1.5 | 48.5 | 45.0 |
| 1.5, 0.75, 1.5 | 48.3 | 44.7 |
| 1.5, 0.4, 1.5 | 46.0 | 43.7 |
| 1.5, 0.2, 1.5 | 45.5 | - |
| 1.5, 0.4, 3.0 / 5.0 | 46.1 / (failed) | - / 43.8 |
| 1.5, 3.0, 1.5 | 48.3 | 43.8 |
| 1.5, 1.5, 5.0 | 51.0 | 48.6 |
| 1.5, 3.0, 5.0 | **68.0** (contact -21..+21 m) | 52.1 |

- A late apex in the quasi-steady point mass needs BOTH longitudinal capacities well above the
  lateral one (the car changes speed faster than it can turn: "point and squirt"). Cutting the
  DRIVE alone moves the apex towards SYMMETRIC, not later: with little drive, exit speed is made
  by corner speed, so the line maximises the corner radius. This matches the racing rule "fast
  corner -> geometric apex, slow corner with strong acceleration -> late apex".
- true_car at the R40 exit (31-35 m/s): drive = min(traction 0.64-0.69, power 0.63-0.70) - drag
  ~0.6 g net, braking ~1.6 g, lateral 1.62-1.66 g (`q3_caps.py`): drive/lateral ~0.37, i.e. the
  "amax 0.4-0.75" rows: 46-48 deg. The model's +0.75 m / 47 deg apex IS the point-mass answer.
- The car sweep confirms the direction: kt 0.5/0.3 -> 45-46 deg (more symmetric), kb 2 -> 49 deg.
  The "power 0.35 still +0.75 m" suspicion is answered: lower power is expected to make the apex
  more symmetric, not later.
- What the quasi-steady point mass leaves out and real late apexes come from (not modelled):
  yaw inertia and finite steering rate (the QSS line changes curvature instantly, which is what
  makes the long trail-braking spiral entry cheap), and per-axle traction transients.
- Positive control (`q3_sweep.py strong`, `run_strong.ps1`, `out/q3_strong.txt`): true_car with
  kt, kb and the power curve x3 (longitudinal capacity well above the lateral one).
  `optimise()` from A: **apex contact +10.6 m after the midpoint, heading 61.4 deg**, min speed
  78.9 km/h at -9.8 m, 30.9500 s (0.92 s better than A). The NLP: heading 53.8 deg, contact
  +2.6..+8.6 m, but its line re-scores 0.76 s SLOWER on the real model (from the optimiser's
  line as start IPOPT failed). Both say "late"; the optimiser's line is the better one. So the
  model and the optimiser DO produce a >= 5 m late apex when the physics calls for it.

## Q4 Banking across the width

`q4_bank.py`, `q4b_bound.py`, `q4c_restart.py`, `q4d_local.py`, `q4e_grad.py` (outputs
`out/q4*.txt`). Corner 1 of the R40 rectangle, cross slope linear across the width from 0 at the
inside edge to X deg at the outside (the test's bank + camber2 form, 40 m ramps).

Signs (gy0 / gz0 in line_geometry vs the solver): correct. Flat-optimum line: into-turn bank
6 deg 37.2455 -> 37.0981 s (gy0 down to -0.057 g), off-camber 6 deg -> 37.4377 s (gy0 up to
+0.057); uniform 6 deg -> 36.7954. In the adjoint along "move the apex out", the bank terms are
there with the helping sign (out24: gy0 -0.17, kv -0.41 s per unit).

Exact marginal trade-off: `optimise()` with the INSIDE bound of corner 1 moved out by d (so the
best line whose apex is at least d m wide), converged, T(d) - T(0):

| outside bank | d 1 m | 2 m | 4 m | share of the flat cost the bank pays back at 1 m |
|---|---|---|---|---|
| flat | +107 ms | +182 | +390 | - |
| 6 deg (0.5 deg/m) | +40 | +82 | +216 | 63 % |
| 12 deg (1 deg/m) | +25 | +59 | +115 | 77 % |
| 24 deg (2 deg/m) | **-81** | **-130** | **-224** | > 100 % |
| 36 deg (3 deg/m) | **-107** | **-206** | **-541** | > 100 % |

- 6 deg and 12 deg: the inside apex IS the model's optimum (the straight path from it to the
  forced 4 m line rises monotonically: +4 ms at 2 % of the way). The reviewer's ~1/7 was too
  low (measured: the bank returns ~0.6-0.8 of the cost), but the conclusion holds. Analytic
  check: d(lateral capacity)/d(phi) ~ (1 + mu^2) ~ 3.5 g/rad on this car; moving the apex out
  1 m shortens the line radius ~2.4 m (3.6 %), so the bank gradient must be ~1 deg/m before it
  pays at the apex alone, more since only part of the arc moves: break-even between 12 and
  24 deg across 12 m. Real banking (COTA p90 1.9 deg, max 4.5) is far below this.
- **24 deg and 36 deg: OPTIMISER DEFECT.** The forced-wide lines are 0.22 / 0.54 s faster, yet
  `optimise()` from the flat optimum keeps the apex on the inside edge (n -5.99 / -5.96).
  Restarted with the full width from the d = 4 line it STAYS wide (36.3054 / 35.5375 s vs
  36.5299 / 36.0781 from the edge). The edge result is not even a local minimum: along the
  straight path to the wide line the time falls from the first step (-4 ms at 2 % (24 deg),
  -11 ms (36 deg)).
- Why the descent stops there (`q4e_grad.py`): the optimiser's gradient is RIGHT in that
  direction (g . dp = -0.216 vs one-sided FD -0.205 s per unit; 36 deg: -0.483 vs -0.513), but
  the objective has a sharp KINK at the edge: backward slope +3.7 vs forward -0.2 (central
  differences -1.95 .. -9.1 depending on the step). Moving the line towards the inside clips
  the apex rows at the bound while their neighbours keep moving, which makes a curvature spike
  (and the quasi-steady solver follows curvature instantly, q2_kt: a 0.2 m, sigma 6 m bump costs
  up to +0.46 s). L-BFGS-B's line search fails in such a V and the run reports "converged".
- Sweeper scenario: not repeated; the R40 corner with a 2-3 deg/m bank gradient already shows
  the line responding in the right direction once the optimiser gets there.

## Q5 Conclusions

| finding | cause | evidence |
|---|---|---|
| V-T3a: 90 deg R40, true_car, apex +0.75 m (gate >= 5 m) | **test scenario / expectation** (the quasi-steady point-mass answer IS near-symmetric here); metric minor | independent collocation optimum re-scores 37.2452 vs optimiser 37.2455 s, apex heading 48.8 vs 46.9 deg; textbook point mass 45.5-51 deg unless drive AND braking >> lateral (3 g / 5 g: 68 deg); strong true_car (x3): optimiser apex +10.6 m / 61 deg |
| hairpin R15 +3.4 / +4.3 m | genuine model property (slow corner, still drive/lateral ~0.5) | R15 rectangle: optimiser 45-49 deg, NLP 44-45 deg, textbook 44-45 deg |
| weak engine (power 0.35) still +0.75 m | physics: less drive -> MORE symmetric apex, not later | NLP power 0.2: 46.4 deg; textbook amax 0.2: 45.5 deg; kt 0.3: 45.2 deg |
| kt 0.5 / 0.3: optimiser returns start A unchanged (new) | **optimiser** (B-spline fit loss + L-BFGS on a kinked objective) | fit of A +0.31 s, descent stalls at 38.626 > 38.533; NLP gains 0.027 / 0.127 s on one corner |
| V-T3b: 6 deg outside bank, apex unchanged | **test scenario** (physics: stay inside at 0.5 deg/m) | forced 1 m wider costs +40 ms (flat +107); path to the wider line rises monotonically |
| banks 24 / 36 deg: apex stays inside although >= 4 m wider is 0.22 / 0.54 s faster (new) | **optimiser** (kink at the clipped bound; L-BFGS-B stops) | wide restart stays wide; g . dp -0.216 = one-sided FD -0.205, backward slope +3.7 |

Geometry (line_from_offsets) and solver signs: no defect found (banking signs, gy0/gz0/kv in the
adjoint, the collocation agreeing within 0.2-1.3 % on window times).

### Proposed changes (not made here)

Optimiser (`optimal_line.py`):
1. Row bounds as LINEAR constraints on the controls instead of clip + overshoot penalty:
   n = B p is linear, so lo <= B p <= hi is a polytope in p. Use a method that keeps the
   iterate feasible without clipping rows (e.g. an active-set / projected quasi-Newton on
   these linear constraints, or SLSQP/trust-constr on the corner's controls only), so there is
   no clip-made curvature spike and no V at the edge. Acceptance: from the flat optimum, the
   24 deg case reaches T <= 36.31 s with the apex >= 1 m wider (q4b numbers).
2. Escape step after "converged": probe a few structured directions per corner (apex wider /
   tighter by 1-2 m via the shrunk-bound continuation of q4b, i.e. optimise with the inside
   bound moved by d, then relax) and accept any that lowers T. These are natural R4 / D3 extra
   starts and give the D3 spread a physical meaning.
3. Fit loss: never descend from a start whose B-spline fit is > 2 ms slower than the raw start
   without refining knots there (kt 0.5: +0.31 s fit loss). Acceptance: kt 0.5 / kt 0.3 gain
   >= the NLP's 0.027 / 0.127 s on corner 1.

Tests (`test_optimal_line.py`), argued from the physics above:
4. Apex metric: the heading turned at the middle of the inside contact (45 deg = symmetric on a
   90 deg corner) and the spec Â§6 min-speed row; not argmin n.
5. V-T3a: replace "true_car apex >= 5 m" by (a) true_car R40: apex heading within 45-52 deg
   (the cross-checked point-mass answer) and (b) the strong car (kt, kb, power x3): apex
   >= 5 m after the midpoint / heading >= 55 deg (measured +10.6 m / 61.4 deg; passes today).
   Optionally (c) monotone: true_car's heading >= the kt 0.3 car's (48.8 vs 45.2 in the NLP).
6. V-T3b: bank 0 -> 24 deg across 12 m (2 deg/m): apex >= 1 m wider than flat (forced 4 m is
   0.224 s faster) - fails today (optimiser), passes after 1 or 2; plus 0 -> 6 deg: apex stays
   on the inside edge (+40 ms per metre wider) - passes today.
7. An offline cross-check tool (not a runtime dependency): the CasADi/IPOPT single-corner
   collocation of `q2_curvi.py`, for validating optimiser changes.

Genuine properties of the quasi-steady point-mass model (document, do not "fix" in tests):
- On a GT3/Hypercar-like car (drive at the exit ~0.4 of the lateral grip) the minimum-time apex
  is near-symmetric (45-50 deg); late apexes need longitudinal capacity well above lateral.
- Curvature can change instantly: long trail-braking spiral entries are cheap, and the time is
  flat in the entry shape (two different lines within 0.3 ms). Coaching should present the
  apex/turn-in of the optimal line with that uncertainty (D3).
- Short curvature bumps are expensive (no yaw transient), which makes the objective kinked.

Status: DONE (Q1-Q5). Commits: 3814765 (Q1-Q3), this one (Q4-Q5).
