# Tyre model v3, grip profiles and the grip report

How the app measures how close to the tyres' limit you drove, without tyre forces on most cars;
how it learns each car's tyre curve over many laps; and what else goes into the coaching report
(ABS/TC events, wheel slip, handling balance, body slip, per-corner input features).

Code: [`tire_bins.py`](../backend/app/tire_bins.py) (per-lap binned statistics),
[`tire_mf.py`](../backend/app/tire_mf.py) (factorised Magic Formula, bootstrap),
[`tire_class.py`](../backend/app/tire_class.py) (class prior),
[`tire_model.py`](../backend/app/tire_model.py) (samples, load ratio, axle model, GU / CE),
[`grip_profile.py`](../backend/app/grip_profile.py) (per-car profile JSON),
[`grip_analysis.py`](../backend/app/grip_analysis.py) (the report),
[`vehicle_dynamics.py`](../backend/app/vehicle_dynamics.py) (body slip, handling balance),
[`corner_features.py`](../backend/app/corner_features.py) (per-corner input features).
Design: [`2026-10-19-tyre-model-v3.md`](superpowers/specs/2026-10-19-tyre-model-v3.md); plan:
[`2026-10-19-tyre-model-v3.md`](superpowers/plans/2026-10-19-tyre-model-v3.md).
Tools: `INGEST_SESSIONS.ps1`, `VALIDATE_TIRE_MODEL.ps1`, `MF_EXPERIMENT.ps1`,
`CLASS_COLLAPSE.ps1`, `COMPARE_LOAD_SOURCES.ps1`, `CHECK_TIRE_FORCES.ps1`
([tools README](../backend/tools/README.md)).

---

## 1. Grip without tyre forces

### 1.1 Tyre forces by class

LMU publishes Tire Load, lateral / longitudinal force and Grip Fraction **for Hypercars only**
(Aston Martin Valkyrie, Cadillac, Ferrari 499P, Genesis, BMW M Hybrid V8). Every LMGT3 recorded
(BMW M4, Porsche 911 GT3 R, Mustang, Lexus) has them at zero in every file, on the same recorder
and session day. Other tools report the same; the cause is on the game side (DevNotes 10/18/2026).

### 1.2 The proxy: load-normalised lateral G

`mu ≈ |lat G| / load_ratio`, with `load_ratio` = axle load / the file's own low-speed straight-line
load (reference window 40-120 km/h, |G| < 0.1, at least 20 samples). Load source, first available:
Tire Load → Susp Force (pushrod force) → Susp Pos through a per-car deflection fit → none (raw
lateral G, `grip_measure: lateral_g`). Every lap records its load source.

Validated where the game's own mu (`Σ|Fy| / ΣFz`) exists (DevNotes 10/18/2026):
- the proxy tracks the game's mu at r 0.97 (Cadillac, Aston), curve shapes r 0.94-0.999, peak slip
  angles within one 0.4° bin except Cadillac front;
- Susp Force tracks Tire Load at r 0.97-0.98 but is 1.5-2.3× larger, so only its ratio is usable;
  on cornering samples the Susp Force proxy reaches r 0.74-0.88 with the game's mu against
  0.85-0.94 with Tire Load;
- the proxy reads 5-15 % high in absolute terms (with Tire Load too): compare laps and cars, not
  absolute mu.

### 1.3 Grip utilisation and cornering efficiency

- **GU** = the lap's 95th-percentile |slip angle| ÷ the fitted peak slip angle (display cap
  ~1.5). The 95th percentile, because single-tick spikes dominated the maximum (13 of 1,680 samples
  over 10° pinned everything at the cap).
- **CE** (front) = the lap's p90 mu ÷ the fitted peak mu at each sample's own load
  (`ce_method: state_aware_mf`, capped at the largest slip driven); without a fit, the binned
  envelope (`v2_envelope`). Not comparable with v2-era values.
- Both are `None` until a fit exists and are flagged as upper / lower bounds when the peak was not
  reached (`peak_status`, §2.3).

## 2. Tyre model v3

### 2.1 Data: per-lap binned statistics

Files are loaded at 50 Hz (`TIRE_GRID_HZ`). Steady-state samples only: |long G| < 0.25 g,
|yaw accel| < 1 rad/s², speed > 40 km/h; kerb samples excluded. Each lap is reduced per axle to
cells of slip (0.4°), load ratio (0.1), temperature vs optimum (5 °C), pressure (5 kPa), wear and
camber (`LapBins`), with per-cell state means. Every lap within 115 % of the file's reference lap
is folded in once (`"<file>#<lap>"` keys).

### 2.2 Fit: factorised Magic Formula

Per axle:

    mu = D · sin(C · atan(B·a − E·(B·a − atan(B·a))))        a = |slip angle| in degrees
    D  = D0 · (1 + kDL·(L − L0)) · T(td) · (1 + kDP·dp) · (1 − kDW·(w − w0)) · (1 + kDC·(c − c0))

`scipy.optimize.least_squares` with soft-L1 loss and count weights, on per-cell state means.
**Only the load factor is enabled** (`ENABLED_FACTORS = ("load",)`): in the held-out Hypercar
experiment against the game's true mu, load lifted R² by +0.16 to +0.42 (Valkyrie, Cadillac);
pressure never helped (−0.01 to −0.27), temperature was mixed and pinned at a bound, wear is
confounded with lap number, camber ~0 (DevNotes 10/19/2026). The other factors stay implemented
for later experiments. Gates: at least 300 samples and 8 slip bins over a 2.5° span.

- **Confidence** from a bootstrap over laps: the 90 % interval [lo, hi] of the peak slip gives
  `conf = (1 − exp(−n_laps/8)) · clip(1 − (hi − lo)/peak, 0, 1) · (penalty if the peak was not
  observed) · (share of resamples that fitted)`, lowered further when a factor sits at its bound,
  capped at 0.95, and at 0.3 for a single lap or a peak on the 15° grid bound. PREVIOUSLY
  `1 − exp(−n/4000)` counted samples and read 0.979 for a car whose peak was never observed.
- **Class prior** (`CLASS_PRIOR_WEIGHT` 0.3) only for cars with fewer than 3 laps
  (`PRIOR_MAX_LAPS`): the class-collapse experiment found weight 0 best overall for both classes.
- **Game version:** the newest version with at least 3 laps is the fit set.
- No fit → `binned_v2_fallback` (confidence ≤ 0.3, no interval). `/analyze` never fails because
  of the tyre model.

### 2.3 Peak status

- `observed`: the curve fell off past the peak.
- `plateau_unconfirmed`: the fitted peak is inside the driven range but no fall-off was seen; the
  peak is the fit and GU is not an upper bound.
- `rising_at_edge`: the fitted peak is at or past the largest slip driven; the peak is reported as
  that largest slip (a lower bound, shown as `≥`) and GU is an upper bound.

### 2.4 Profiles

One JSON per car **model** in `data/grip_profiles/` (e.g. `BMW M4 LMGT3.json`), not per livery:
per-lap bins per file, game version and track once per file, the cached fit (sha1 fingerprint of
lap keys, measure and prior), plus ABS/TC/slip baselines. 40-73 KB per lap. Refit time on the
development PC 0.5-4.4 s (largest profile, 38 laps); cached calls cost nothing. Rebuilt with
`INGEST_SESSIONS.ps1` (`--migrate` folds old livery files into model profiles).

## 3. Validation scorecard (DevNotes 10/19/2026, model v3, 50 Hz)

Held-out R² (Magic Formula / slip-binned v2 curve), cornering cells, leave-one-file-out
(leave-one-lap-out for single-file cars):

| Car | Axle | R² proxy mu | R² true mu | Peak slip ° [CI90], status | Confidence |
|---|---|---|---|---|---|
| BMW M4 (Fuji, 37 laps) | F | 0.87 / 0.45 | no forces | ~5.34 [4.9, 6.0] plateau | 0.47 |
| BMW M4 | R | 0.13 / −0.20 | no forces | 2.28 [2.2, 2.3] observed | 0.93 |
| Cadillac (14 laps) | F | 0.63 / 0.16 | 0.74 / 0.32 | 3.56 [3.2, 4.1] observed | 0.62 |
| Cadillac | R | 0.47 / −0.03 | 0.50 / 0.27 | ≥ 6.2, rising at edge | 0.16 |
| Valkyrie (14 laps) | F | 0.51 / 0.11 | 0.59 / 0.24 | 3.79 [3.5, 6.7] observed | 0.11 |
| Valkyrie | R | 0.20 / 0.00 | 0.23 / 0.07 | 2.79 [2.5, 3.6] observed | 0.49 |
| Ferrari 499P (7 laps) | F | 0.42 / −0.24 | 0.61 / −0.54 | ~3.98 [3.6, 4.5] plateau | 0.27 |
| Ferrari 499P | R | 0.19 / −0.34 | −0.23 / −0.35 | ≥ 3.80, rising at edge | 0.00 |
| Genesis (3 laps) | F | 0.80 / −0.41 | 0.85 / −0.14 | ~3.20 [3.1, 3.3] plateau | 0.18 |
| Porsche 911 GT3 R (31 laps) | F | 0.28 / 0.10 | no forces | 4.00 [3.9, 4.4] observed | 0.87 |
| Porsche 911 GT3 R | R | −0.51 / −1.85 | no forces | 3.91 [3.8, 4.3] observed | 0.86 |

The Magic Formula beats the binned curve on every axle that could be scored, by +0.12 to +1.34 R².
Weak: Porsche rear and Ferrari rear (true mu) still predict new data worse than the held-out mean;
Cadillac rear never reached its peak. Re-run: `backend\tools\VALIDATE_TIRE_MODEL.ps1 "<car>"`.

An earlier finding stands as a caveat: inside the cornering range, slip angle alone explains only
0-34 % of sample-to-sample grip (v2 scorecard, 10/18), so GU ("where on the curve") is defensible,
but reading the curve as "grip you would get at X°" is not, at the sample level.

## 4. The rest of the grip report

- **Events** (`grip_analysis.py`): ABS and TC events with duration and intensity, lockups and
  wheelspin (slip ratio `(ws − v)/v` above 2 m/s), combined G, understeer signatures, slip peaks,
  each annotated with its corner ([track reference](track-reference.md)).
- **Handling balance** (`vehicle_dynamics.py`): front-minus-rear slip angle **into the turn**
  (sign from yaw rate), cornering samples only (> 40 km/h, |yaw| > 0.05 rad/s, |lat G| > 0.3 g),
  neutral band ±0.25°. Shown as the US / Neu / OS bars and the chevron colour.
- **Body slip β:** `atan2(vx, −vz)` from the local velocities when recorded (agrees with the
  yaw-integral method at r 0.90-0.94, 0.3° RMS). Fallback: β = ∫yaw rate − course, sign and offset
  calibrated on straights (|yaw| < 0.03 rad/s, > 50 km/h); refuses with fewer than 40 straight or
  100 fast samples, a median residual over 4°, or more than 25 % of fast samples over 20°. On a
  synthetic car with known β (±6°) the error was 0.09° RMS. The on-screen chevron exaggerates β
  (×1/×3/×5/×10) while the label shows the true value.
- **Per-corner input features** (`corner_features.py`): min-speed point, rotation share before
  committed throttle, brake release vs turn-in, brake re-applications, downshift timing, throttle
  shape and lifts, TC on exit, countersteer, plus flags and habits repeated by corner type.
  Thresholds (e.g. brake on 5 %, throttle pick-up 10 %, under-rotated share 0.45) are engineering
  heuristics.

## 5. How it is tested

[`test_tire_bins.py`](../backend/tests/test_tire_bins.py),
[`test_tire_mf.py`](../backend/tests/test_tire_mf.py),
[`test_tire_class.py`](../backend/tests/test_tire_class.py),
[`test_tire_model.py`](../backend/tests/test_tire_model.py),
[`test_grip_profile_v3.py`](../backend/tests/test_grip_profile_v3.py),
[`test_analyze_v3.py`](../backend/tests/test_analyze_v3.py),
[`test_mf_experiment.py`](../backend/tests/test_mf_experiment.py),
[`test_ingest_tools.py`](../backend/tests/test_ingest_tools.py),
[`test_slip_angle.py`](../backend/tests/test_slip_angle.py),
[`test_synthetic_slip.py`](../backend/tests/test_synthetic_slip.py),
[`test_body_slip_local_vel.py`](../backend/tests/test_body_slip_local_vel.py),
[`test_handling_balance.py`](../backend/tests/test_handling_balance.py),
[`test_corner_features.py`](../backend/tests/test_corner_features.py).
Synthetic tyre data with known curves: [`synthetic_tyre.py`](../backend/tests/synthetic_tyre.py).
The held-out validation tools are listed at the top.

## 6. Limits

- GT3 grip rests on Susp Force, validated only on two Hypercars (Hypercar suspension differs).
- GT3 cars were recorded on different tracks, so track is confounded with car in the class prior.
- CE is per lap, not per corner.
- Thresholds in `corner_features.py` should be tuned per car.
