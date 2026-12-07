# Apex investigation (optimal line, spec R8 D1) - 12/6/2026

Branch `optimal-line`, from HEAD 1acb8d4. Read-only on backend/app and backend/tests.
Scripts in this folder (`common.py` + `q*.py`), outputs in `out/`. Run from the repo root:
`uv run --no-project --with numpy --with scipy --with duckdb --with fastapi --with pydantic python -u docs/superpowers/spikes/optimal-line/<script>`

Status: IN PROGRESS (updated per question).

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
definition (§6: apex = row of MIN SPEED) the apex is at or BEFORE the midpoint (-9.6 .. +2.0 m).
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
symmetric on a 90 deg corner), plus the min-speed row (spec §6). Metres after the midpoint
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
