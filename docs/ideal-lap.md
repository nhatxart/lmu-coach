# Ideal lap

**"How fast could this car go on the line I drove?"** For a lap, the app fits a physical model of
the car from your recordings, solves the fastest speed profile on your own driven line, and shows
the time available as a range, per corner, with what limits the ideal there.

![Ideal lap in the Compare tab](screenshots/ideal-lap.png)

This page is the summary. The full design, with every decision, probe and validation round, is
[`docs/superpowers/specs/2026-11-10-ideal-lap-design.md`](superpowers/specs/2026-11-10-ideal-lap-design.md)
(strategy note:
[`2026-11-10-ideal-lap-strategy.md`](superpowers/specs/2026-11-10-ideal-lap-strategy.md);
feasibility study:
[`2026-11-09-theoretical-best-lap-feasibility.md`](superpowers/specs/2026-11-09-theoretical-best-lap-feasibility.md);
prototype scripts in [`superpowers/spikes/ideal-lap/`](superpowers/spikes/ideal-lap)).

Code: [`ideal_state.py`](../backend/app/ideal_state.py) (per-lap reductions),
[`ideal_car.py`](../backend/app/ideal_car.py) (car fit),
[`ideal_solver.py`](../backend/app/ideal_solver.py) (speed solver),
[`ideal_store.py`](../backend/app/ideal_store.py) (fit groups, cache, setup fingerprint),
[`ideal_lap.py`](../backend/app/ideal_lap.py) (envelope, corners, endpoint payload),
[`public_laptimes.py`](../backend/app/public_laptimes.py) (offline public lap-time sheet).
Endpoint: `GET /sessions/{source}/{file}/ideal-lap?lap_number=` (schema in
[`HANDOFF.md` §2](HANDOFF.md#2-architecture-and-data-flow)).
Tools: `IDEAL_LAP_REPORT.ps1` (validation), `ingest_sessions.py --ideal-lap`.

---

## 1. What you get

- Headline range: "At least −x s, expected −y s", the range to −z s, a confidence badge, and
  "Setup potential: up to −w s" (a separate ceiling).
- The ideal as a special ghost (map, traces, live delta, chase view).
- A per-corner table: time available (at least / expected), where in the corner (entry, mid,
  exit), what limits the ideal there (front grip, rear grip, brakes, traction, power, your limit,
  your lap), minimum speed you → ideal, grip used per axle, each tyre's load share. Corner names
  follow the map's labels.
- A refusal with its reason (`insufficient_data`) instead of a guessed number.
- The ideal brake / throttle / steering on your line: see [ideal inputs](ideal-inputs.md).

Example from the real recordings (DevNotes 11/24/2026): Porsche 963 at COTA, lap 2:11.860 →
ideal 2:10.668, at least −0.85 s, expected −1.19 s (range to −1.55), setup potential −2.22 s, high
confidence, 20 laps; cold request 9.8 s.

## 2. Method (design §4-§5)

Units: accelerations in g; `gxt = gx + grade + drag(v)` is the tyre's longitudinal demand. Files
are loaded at 50 Hz and fit signals smoothed 0.2 s.

- **Load model, per file:** `L_i = c0_i·(1 + a_i·v² + b_i·gx + c_i·gy + d_i·gz + e_i·|gy|)`,
  `lam_i = max(L_i/c0_i, 0.02)`, from Tire Load or Susp Force. Every grip fit uses the modelled
  `lam`, never the measured load (the solver can only know the modelled one).
- **Lateral capacity per axle:** `mu_j = mu1_j·max(1 − k_j·(lam − 1) − c_j·(v − 40)/40, 0.3)`,
  `A_j = ½·Σ mu_j(lam_i, v)·lam_i`, fitted on the axle's **saturated** samples: Grip Fraction < 0.3
  where the game records forces, else the slip-angle knee (where load-normalised lateral G first
  reaches 97 % of its plateau). `k`, `c` only where the saturated set spans speed and load;
  borrowed or default otherwise. The level is the **0.75 quantile** of observed / predicted
  (`LEVEL_Q`; the median read 3-4 % low under place noise, §15 V2). An axle with fewer than 250
  saturated samples is a `lower_bound`.
- **Braking** `|gxt| ≤ kb·(s_f·√(A_f² − gy²) + s_r·√(A_r² − gy²))`, **traction**
  `gxt ≤ kt·s_r·√(A_r² − gy²)`, **drag** from forces, a coast-down, or a class prior, **engine**
  from full-throttle acceleration per speed bin, plus a measured per-place offset where the
  reference lap was flat out (§15 V1).
- **Solver:** quasi-steady speed solve on a 2 m grid along your own driven line (path curvature
  `g·gy/v²`, vertical curvature, grade from `Pos Y` or the [topography](chase-view-and-topography.md)).
  Corner limit by bisection, then forward and backward passes; every grid point gets a binding code.
- **The ideal lap is an envelope:** `v_I(s) = max(v_model(s), v_driven(s))`. Where the traces
  cross they are in the same state, so the lap is made of pieces the model allows or you drove.
- **Saturation clamp:** where your own tyres were measured saturated, the limit is the speed you
  drove there (binding `measured`). The ideal therefore only finds time where you left grip unused.
- **Levels:** the solve at grip × (1 − β), × 1, × (1 + β) gives "at least", "expected" and the
  upper end; β is 0.02-0.05 by fit scope and data. The ceiling shares the lateral force so both
  axles reach the same usage (setup potential, not a lap this car can do).
- **Fit groups:** car model + track + layout (else car scope), the 40 most recent qualifying laps
  (within 1.05× the file's best), a per-file axle trim, and a setup fingerprint (`setup_differs`).
  A kept lap is not counted with its original.
- **Public grounding:** an ideal faster than the public best for the car × 0.995 is flagged low
  confidence ([R9](superpowers/specs/2026-11-10-ideal-lap-design.md#r9-public-lap-times-ohne-speeds-lmu-lap-time-sheet)).

## 3. Validation (design §9, §15, §16)

Checks, held-out always (the test laps are never in the fit), per pair (fit set, test laps):

| Check | What | Threshold |
|---|---|---|
| V1 | load model held-out R² per wheel | ≥ 0.93 |
| V2 | grip level on held-out saturated samples | ±0.02 odd/even, ±0.03 cross-session |
| V3 | spread (held-out log sd) | ≤ 0.075 |
| V5 | structure: plain model under the driven speed by > 2 km/h | ≤ 4 % of the lap |
| V6b / V7 | stability across laps / sessions | design §15 |
| V8-V15 | drag sensitivity, plausibility, axles, run time, setup trim, public sheet | mostly report-only |

**T6, the synthetic perfect driver:** a known car driven at its limit with realistic grip noise
must be recovered by the fit (seeds 2026 / 7 / 99 by default, nine seeds under `--runslow`).

**Gate decision (11/23/2026, design §16):** on the round-3 report, 28 pairs had at least 3 fit
laps: Hypercar n = 8 (V2 7 pass / 1 fail, V3 4 / 4, V5 7 / 1), LMGT3 n = 20 (V2 19, V3 19, V5 19 of
20 pass). The failures were the old v4-recorder Road Atlanta files (no height, yaw-acceleration or
pose channels; V3 0.085-0.165) and two borderline results. The UI was built; old-recorder files stay
at low confidence and are excluded from the gate (`excluded_legacy_recorder`).

Known limits (DevNotes 11/23/2026): BMW M Hybrid V8 Daytona odd/even V2 −0.024 (rear level ~2.4 %
low, inside its own range); BMW M4 Fuji 15→14 V5 5.2 % of one lap up to 5 km/h under the driven
speed in the model-only solve (the envelope takes the driven speed there).

## 4. How it is tested

- Backend: `backend/tests/test_ideal_*.py` (load model, axle fit, level quantile, power offset,
  clamp, envelope, traction envelope, solver and the fast solver, store, setup trim, corner rows,
  endpoint, perfect driver T6, report rows, review fixes), on
  [`synthetic_ideal.py`](../backend/tests/synthetic_ideal.py) (a known car on a known line).
- Browser: [`tests/ui/test_ideal_lap.py`](../backend/tests/ui/test_ideal_lap.py) (server with
  `UI_IDEAL_FAKE=1`: a fake store, the rest real).
- Real data: `backend\tools\IDEAL_LAP_REPORT.ps1` over the validation pairs (file list in design
  §9).

## 5. Limits

- The ideal keeps **your line**; the fastest line is the [optimal line](optimal-line.md).
- It finds time only where you left grip unused; where you were at the limit it keeps your speed.
- The cornering-power term is masked, not fixed, by the measured power offset (DevNotes
  11/22/2026).
- "Grip used" can read over 100 % where your peak use beat the model's level; the binding is then
  "Your limit".
- Old v4-recorder files: low confidence.
