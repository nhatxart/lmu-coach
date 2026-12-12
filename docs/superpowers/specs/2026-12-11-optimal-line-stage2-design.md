# Optimal line, stage 2: a dynamic car model (design, 12/11/2026)

Status: design for the user's decision (design analyst, Opus 5.5). Decisions that are mine are
marked **[Opus]**; the user can overturn any of them. Builds on `2026-12-04-optimal-line-design.md`
(stage 1, §11 R1-R12). Spikes (read-only on `backend/` and `data/`):
`docs/superpowers/spikes/optimal-line-stage2/` (`s1_identify.py`, `s1b_slip_envelope.py`,
`s2_corner_ocp.py`; outputs in `out/`, not committed).

## 0. Why, and the headline finding of the spikes

Stage 1 (quasi-steady point mass on the corridor) fails V-T5 on Road Atlanta: T_est 99.29 % (old car fit without the tyre-v3 peaks; corrected fit 12/12/2026: 99.60 %, passes) of the
Porsche 992's public best 78.278 s (gate 99.5 %; the model's line gain is 0.164 s over what the gate
allows). The optimum turns through the same angle over the same arc as the driven laps but with
30-50 % larger tightest radii (T5 110 vs 63-82 m, T6-7 110 vs 72-86, T10 49 vs 30-39, T12 67 vs
42-52); neither the lateral-g envelope (R11) nor the yaw-acceleration envelope (R12) binds. User
decision (12/10/2026): build a car with yaw inertia and combined-slip tyres, solved as a full
optimal-control problem (OCP).

**Spike S2 says the dynamic model alone will probably NOT close the Road Atlanta gap** (§8):
on T5 a single-track car with yaw inertia, Magic-Formula axles, friction-ellipse combined slip,
load transfer and a steering-rate limit, held to the slip angles the car has shown, takes the SAME
wide line as the point mass (tightest 20 m radius 108 vs 112 m) and is 0.086 s FASTER on the
corner, not slower. Yaw inertia (x0.6..x1.5) and steering rate (0.2..1.0 rad/s) move the corner
time by <= 10 ms. At T10 the dynamic optimum's tightest radius is 43 m (stage 1 49 m, laps
30-39 m), so dynamics do tighten a slow corner a little. A car spike is not the real stage-2 model
(assumed GT3 mass/inertia/tyre curves), so this is evidence, not proof; but it means the user
should decide with this in hand (question U1). What stage 2 reliably adds is listed in §1.

## 1. What stage 2 is for (and is not)

Adds, beyond stage 1:
- Combined slip and per-axle force allocation solved together with the line (stage 1 assumes the
  steady split m v^2 kappa (b/L, a/L) with perfect combined slip per axle).
- Transients: yaw inertia, body slip, steering rate; the line can no longer change curvature
  instantly (stage 1's kink and short-bump sensitivity disappears: curvature is a state).
- Steering, throttle and brake on the line directly (stage 1 gets them from the input maps).
- A data-backed limit stage 1 cannot express: slip angles and body slip held inside what the car
  has shown (`alpha_env`, `beta_env`, §3.4), in the spirit of R11/R12.
- Simultaneous solve (speeds and line together): removes the stage-1 optimiser defects documented
  in the apex investigation (B-spline fit loss, L-BFGS stalls at clipped bounds).

Does not add: tyre temperature, kerb grip, bumps, aero balance changes with ride height, gear
shifts (power is a function of speed as now), 3D chassis roll/pitch dynamics.

## 2. Vehicle model **[Opus]**

**Planar single-track (bicycle) model with quasi-static load transfer**, spatial domain. Minimum
fidelity that can show the two effects the user named:
- yaw inertia forcing curvature peaks: needs states r (yaw rate) and v_y with Izz; a point mass
  with a yaw-acceleration cap (R12) was tried and did not bind;
- combined slip limiting entry and exit: needs per-axle Fx and Fy against the axle's load, so
  load transfer (longitudinal: per axle) must be in.

A double-track adds lateral transfer per axle (left/right wheels at different loads). The
ideal-lap CarModel already carries the lateral transfer's effect as an axle capacity
A_j(v, gx, gy, gz) (its load model has the |gy| term), so the bicycle model uses that capacity per
axle instead of resolving four wheels: same grip the stage-1 and ideal-lap fits produce, two
fewer force pairs. Double-track is phase S2-c only if V-D1 (§5) shows the bicycle can't reproduce
driven laps (e.g. understeer from lateral transfer at the front).

States (independent variable = centre-line arc s of the corridor, 2 m rows):
`n` (lateral offset, + = LEFT in the OCP; mapped to the corridor's + = right at the boundary),
`xi` (heading relative to the centre line), `v_x`, `v_y`, `r`, `delta` (road-wheel steer),
optional `Fx` as a state (pedal rate, phase S2-b).
Controls: `ddelta` (steer rate, bounded by `DMAX`), `Fd` (drive force >= 0, rear axle),
`Fb` (brake force <= 0, split by the file's brake bias `Rear Brake Bias` when recorded, else a
class prior).
Dynamics (with 1/sdot to go from time to s):
- sdot = (v_x cos xi - v_y sin xi) / (1 - n kappa_c)
- n' = v_x sin xi + v_y cos xi;  xi' = r - kappa_c sdot
- m v_x' = Fxf cos delta - Fyf sin delta + Fxr - F_drag + m v_y r + m g sin(theta) (grade)
- m v_y' = Fyf cos delta + Fxf sin delta + Fyr - m v_x r + m g_lat,bank
- Izz r' = a (Fyf cos delta + Fxf sin delta) - b Fyr
- delta' = ddelta
Axle forces: slip angles alpha_f = delta - atan((v_y + a r)/v_x), alpha_r = -atan((v_y - b r)/v_x);
Fy_j = D_j sin(C atan(B_j alpha_j)) * sqrt(1 - (Fx_j/D_j)^2) (friction ellipse); |Fx_j| <= D_j;
D_j = g m * A_j(v, gx, gy, gz)-consistent peak (see §3.2); power: Fd v <= m g P(v) (measured
engine curve, as CarModel.power).

Banking, grade and crests (§4 of the stage-1 spec, R1): the gravity components enter the force
balance as body-frame specific forces. Normal load per axle = static + downforce + longitudinal
transfer, multiplied by the vertical factor (1 + gz) with gz = kv v^2/g + gz0 (crest unloading,
compression); the lateral gravity component g sin(phi) enters m v_y'; grade enters m v_x'. The
geometry functions (kappa_c, phi(s, n), grade, kappa_v) are the stage-1 `line_geometry` /
topography lookups evaluated as smooth functions of (s, n) (cubic in s, quadratic in n from
`bank + camber2`), so IPOPT gets derivatives. Kinematic vs specific force (R1): the car's grip
fits stay as fitted; the known bias of R1 stays logged, unchanged.

## 3. Tyre / grip model and identification

### 3.1 What the recordings identify (spike S1, `s1_identify.py`)

| quantity | how | result | cars |
|---|---|---|---|
| CG to rear axle b | rear-axle Lateral Ground Vel = c_vy v_y + c_r r (R2 0.998) | Porsche 1.05 m (c_r 1.055 / c_vy 0.989 = 1.07); Ferrari 499P 1.44 m | every hf1 file with ground velocities |
| CG to front axle a | front-axle lateral ground vel = c_vy v_y + c_r r + c_d steer v (R2 0.994) | Porsche 1.29 (1.34 normalised); 499P 1.68 | same |
| wheelbase a + b | sum | Porsche 2.41 m (spec 2.507: -4 %); 499P 3.12 m (car_models Hypercar ~3.15) | same |
| steering gain | c_d (rad road wheel per unit Steering Pos) | Porsche 0.315, 499P 0.275 | same |
| mass m | sum Tire Lateral Force = m * G Lat * 9.81 (R2 0.95) | 499P 1113 kg | Hypercars only (forces populated) |
| Izz | 0.1 s smoothed Yaw Accel = (a Fyf - b Fyr + track terms)/Izz (R2 0.86) | 499P 1801 / 1796 kg m2 from the two arms; Izz/(m a b) = 0.67 | Hypercars only |
| CG height h | (FzL - FzR) vs m a_y and (Fzf - Fzr) vs m a_x | 499P 0.29-0.30 m (two independent transfers agree) | Hypercars only |
| downforce | sum Tire Load = W0 + k v^2 (R2 0.61) | 499P W0 11.8 kN, k 2.8 N/(m/s)^2 | Hypercars only |
| track widths | longitudinal ground velocity L-R vs r | FAILED (R2 0.02-0.07: wheel slip dominates) | use car_models.json |
| cornering stiffness | Fy/Fz vs small slip | FAILED (R2 ~0, noise at small slip) | use tyre model v3 peak slips |
| slip/beta envelope | `s1b_slip_envelope.py`, v > 25 m/s, on track | Porsche RA: |alpha_f| p99.5 6.1-6.5 deg, |alpha_r| 4.8, |beta| 4.1 | every hf1 file |

So: geometry (a, b, steer gain) is identified per car from kinematics alone, robustly, on GT3s
too. Mass, Izz, h, downforce are identified on Hypercars only; GT3s (no tyre forces) take class
priors scaled from what is identified: m from the class (GT3 ~1300-1350 kg with driver/fuel),
Izz = 0.67 m a b (the 499P ratio; typical cars 0.8-1.1, see sensitivity), h class prior 0.40-0.45 m.

### 3.2 Grip **[Opus]**

The peak force per axle comes from the ideal-lap CarModel (the fitted mu1/k/c per axle, the file's
load model, braking kb and traction kt, drag d0/d2, measured power) so stage 1, the ideal lap and
stage 2 share one grip: D_j(v, loads) = the CarModel's axle capacity A_j expressed as force
(m g A_j), evaluated at the OCP's own gx, gy, gz (smooth: A_j is a polynomial-like expression in
them; the load floor `max(.., 0.3)` replaced by a softplus). Braking and traction caps (kb, kt)
stay as the longitudinal limits per axle. The curve SHAPE per axle comes from tyre model v3:
B_j from the fitted peak slip angle (`peak_slip` per axle, `tan(pi/2C)/alpha_peak`, C = 1.5 unless
the v3 fit gives C), so the OCP knows how much slip a given force needs (that is what makes
yaw transients cost time). Where v3 says `rising_at_edge` the peak is a lower bound: then the
slip envelope (§3.4) is what limits, and a note says so.

Combined slip: friction ellipse per axle with the fitted kb/kt edges as the longitudinal semi-axes
(the apex investigation measured the real solver edges within 1-6 % of an ellipse,
`q3_caps.py`). MF combined-slip (Pacejka G-functions) needs longitudinal slip states and wheel
speeds; not identifiable without tyre forces on GT3s: not in v1 **[Opus]**.

### 3.3 Sensitivity of the lap time to the assumptions (S2, T5 window, Porsche spike car)

| assumption | range tried | corner time change | line change |
|---|---|---|---|
| Izz / (m a b) | 0.4 .. 1.0 | +-5 ms | none (R 108-109 m) |
| steering rate DMAX | 0.2 .. 1.0 rad/s | +9 ms | none |
| slip envelope on/off | alim 6 deg, blim 4 vs free | free is 0.105 s faster, slips to 15 deg front / 10 deg beta | radius unchanged |
| downforce | 3.0 vs 1.5 N/(m/s)^2 | dominant (seconds; first run) | - |
Mass, h and the MF peak slips were not swept (left to phase S2-a's sensitivity row, §5 V-D4).
Reading: on a fast corner, inertia and steering rate barely matter; the slip envelope and the
grip level matter. Without the slip envelope the OCP drives the car at slip angles the car never
showed (15 deg front): that cap is REQUIRED (§3.4).

### 3.4 Data-backed limits (R11/R12 spirit) **[Opus]**
- `alpha_env_j(v)`: p99.5 of |axle mean slip angle| per 10 km/h bin over the fit group's
  qualifying laps (survey and collision samples out, sparse bins merged, ends held, no invented
  rise; like `grip_envelope`). Constraint |alpha_j| <= alpha_env_j(v).
- `beta_env(v)`: same for |body slip| from Local Vel. Constraint |v_y| <= tan(beta_env) v_x.
- R11's lateral cap |a_y| <= env(v) stays (as a constraint on (Fyf + Fyr)/m).
- R12's yaw-acceleration cap becomes |r'| <= ya_env(v) on the true state derivative (exact, no
  kappa' approximation).
- Gate like R12's: on every qualifying driven lap, each limit binds on <= 2 % of the rows when the
  model follows that lap (V-D1); else the envelope construction is wrong (fix, don't raise the
  percentile).

## 4. Solver

- **CasADi + IPOPT**, direct collocation, trapezoid (the spikes; Hermite-Simpson only if V-D3 shows
  the trapezoid's error matters). CasADi 3.8.2 from PyPI via
  `uv run --no-project --with casadi` (wheel bundles IPOPT + MUMPS; Python 3.13 on the host, a
  cp312 wheel exists for the Docker image). The apex spike used the same.
- Mesh: the corridor's 2 m rows (Road Atlanta 3.9 km = ~1950 nodes x 7 states + 3 controls).
  Closed lap: periodic constraints on all states (x(L) = x(0)), no start speed fixed.
- Warm start: the stage-1 result (n, v; r = v kappa, v_y = 0, delta = L kappa + understeer from
  the input map, Fd/Fb from the stage-1 g's). S2 shows a warm start cuts IPOPT iterations 3-8x
  (e.g. 786 -> 310). Also a second start from the driven best lap (V-T1 needs it, R4).
- Runtime, measured per 500-600 m window, 2 m mesh: 0.5-10 s per IPOPT solve (52-1194
  iterations). A full lap is ~8x the nodes; with sparse MUMPS ~linear-ish scaling: estimate
  1-5 min per start on the 9800X3D [estimate, not measured]. Budget R9 max(900, 162 s/km)
  holds with room for 3-4 starts. Le Mans 13.6 km: either a full-lap solve (~7000 nodes) or
  overlapping 2 km windows with a final full-lap polish (phase S2-b measures).
- Determinism: IPOPT with fixed options, fixed start, single thread MUMPS is bit-repeatable on
  one machine (the stage-1 runs already are). Record the CasADi/IPOPT version in the cache key.
- Packaging **[Opus]**: host/offline tool only (`backend/tools/optimal_line.py --stage 2`), as
  stage 1; the backend endpoint only reads caches, so casadi is NOT a Docker runtime dependency.
  Add casadi to the tool's `uv run --with` line and to `requirements-tools` (or the PS1 wrapper).
- Failure modes and fallbacks: IPOPT not `Solve_Succeeded` (restoration failure, max iter),
  periodic mismatch, or V-T1 violated -> the file's result is the stage-1 line, with
  `model: "stage1"` and the stage-2 status/reason in notes. Never a partially converged stage-2
  line. S2 shows the point-mass collocation is the fragile one (Restoration_Failed in 4 of 6
  windows from a crude start); the dynamic model converged every time.

## 5. Validation gates (strict: never loosened; a fail = improve the method)

- **V-D1 reproduce driven laps** (the new first gate): the OCP with n fixed to a qualifying lap's
  projected n and its recorded speed profile as the target (tracking problem: minimise
  sum (v - v_rec)^2 under the dynamics and limits) must find a feasible solution; RMS of
  yaw rate vs `Yaw Rate` <= 0.03 rad/s, lateral g vs `G Force Lat` <= 0.10 g (the V-G limit),
  steering vs recorded `Steering Pos` x steer gain: report (no limit until measured, U3).
  Then the free-speed solve on that line: model lap time within the stage-1 V-T5 spirit (a
  driven line under stage 2 must not be slower than its recorded lap: else grip too low).
- **V-D2 limits bind <= 2 %** on driven laps (§3.4).
- **V-T1** T_opt <= T_d(stage-2 model) for every qualifying lap, the driven lines solved by the
  same OCP (n fixed, speed free).
- **V-T5** public grounding on Road Atlanta, COTA, Fuji (and every file in the report): unchanged
  rule, T_est = lap - (T_d - T_opt) under stage 2.
- **V-D3 cross-check vs stage 1** on the synthetic rectangle (`tests/synthetic_ideal.true_car`):
  with Izz -> 0, DMAX -> inf and slip envelopes off, stage 2 must reproduce stage 1's lap time
  within 0.5 % and the apex heading within 3 deg (the apex investigation's numbers); with real
  inertia it may only be slower.
- **V-D4 physics tests**: late apex grows with drive/brake capacity (V-T3a carried over); banked
  outside moves the apex wide (V-T3b carried over); a chicane gets slower as Izz grows (monotone);
  a sensitivity row per file for Izz, h, m, peak slip (+-30 %).
- Determinism and budget as stage 1 (V-T4, R9).

## 6. Integration with Tasks 7-10

- Stays from stage 1: corridor (R10), geometry and topography, envelopes (R11/R12 builders),
  public grounding (R7), corner windows, starts (A min-curvature only as a warm start for the
  point-mass stage-1 run; B the driven best lap), `compare`, `close_line` not needed (periodic OCP).
- Cache: same path and key scheme; add `model: "stage1" | "stage2"`, `OPTIMAL_LINE_VERSION` bump,
  CasADi/IPOPT versions, the identified/prior car parameters with their source (`identified` |
  `class_prior`), and the stage-2 status. The stage-1 result stays in the same file
  (`stage1 {...}`) so a fallback needs no rerun.
- `compare`: T_d and T_opt both under stage 2 when stage 2 converged, else both under stage 1
  (never mixed).
- Endpoint fields: unchanged shape; `optimal.model`, `car_params`, per-corner `beta_max_deg`,
  `alpha_max_deg`; `inputs`: stage 2 gives steer (road-wheel -> Steering Pos by the identified
  steer gain), throttle (Fd -> pedal via the throttle map) and brake (Fb -> pedal via the brake
  map) directly; the input-map block stays for the driven line and for the stage-1 fallback.
- UI: no change needed beyond showing the model and the extra corner columns.

## 7. Phases, effort, risks

| phase | builds | gate | effort |
|---|---|---|---|
| S2-a | identification module (a, b, steer gain all cars; m, Izz, h, downforce on Hypercars; class priors), slip/beta envelopes, sensitivity tool | S1 numbers reproduced in tests on synthetic data with known parameters; V-D2 envelopes | 2-3 days |
| S2-b | OCP module (`optimal_line_ocp.py`), warm start, periodic lap, windowing for long tracks, tool flag, cache | V-D1, V-D3, V-D4, runtime on RA/COTA/Fuji/Le Mans | 4-6 days |
| S2-c | compare/endpoint/inputs integration, fallback, reports; double-track only if V-D1 needs it | V-T1, V-T5 on three files, API tests | 2-3 days |

Main risks:
1. **Stage 2 may not fix Road Atlanta's V-T5** (S2: the dynamic car takes the same wide T5 line
   and is faster there). Then the remaining gap is the grip model or the corridor (the envelope
   of 11 files + 0.5 m, DevNotes 12/10 (b)) or simply laps that aren't optimal; see U1.
2. GT3s have no tyre forces: m, Izz, h are priors. S2 says the line is insensitive to Izz and
   steering rate on fast corners; the slip envelope and grip dominate.
3. Envelope-driven caps can encode the driver's habits (a driver who never slides makes
   alpha_env small). The same objection applies to R11/R12; accepted there by the user.
4. IPOPT robustness on full laps with kinked corridor bounds (R10 steps): smooth the bounds over
   2-3 rows inside the OCP (never widen).
5. Runtime on Le Mans unmeasured.

## 8. Spike S2 numbers (`s2_corner_ocp.py`, Road Atlanta corridor, flat, Porsche spike car)

Car: m 1350 kg, a/b 1.33/1.07 (identified), h 0.45, Izz 0.67 m a b = 1287 kg m2, mu 1.40/1.50
with load sensitivity 0.1, downforce 1.5 N/(m/s)^2 (45 % front), drag prior, 330 kW, MF peak
slip 5.0/4.5 deg; start speed = the laps' median at the window start; exit reward 200 m at the
exit speed. Corner time J in s; R = tightest 20 m radius.

| window | model | J | vmin km/h | R m | status |
|---|---|---|---|---|---|
| T5 650-1150 | point mass (stage-1 physics) | 12.983 | 171.5 | 111.8 | ok |
| T5 | bicycle, slip free | 12.791 | 165.7 | 108.5 | ok (alpha_f 15 deg, beta 9.8 deg) |
| T5 | bicycle, alim 6 / blim 4 | 12.897 | 165.3 | 107.9 | ok |
| T5 | + Izz x0.6 / x1.5 | 12.892 / 12.902 | 165.9 / 165.6 | 108.6 / 108.7 | ok |
| T5 | + DMAX 0.4 / 0.2 rad/s | 12.899 / 12.907 | 165.2 / 165.0 | 107.7 / 106.9 | ok |
| T6-7 1250-1750 | bicycle, alim 6 / blim 4 | 12.575 | 166.0 | 115.3 | ok |
| T6-7 | + Izz x1.5, DMAX 0.3 | 12.575 | 166.0 | 115.1 | ok |
| T10 1800-2400 | bicycle, alim 6 / blim 4 | 18.681 | 91.6 | 43.2 | ok |
| T10 | + Izz x1.5, DMAX 0.3 | 18.665 | 91.4 | 43.0 | ok |
| T6-7, T10 | point mass | - | - | - | IPOPT Restoration_Failed from every start tried (no valid comparison) |

Laps for reference (DevNotes 12/10): T5 63-82 m, T6-7 72-86 m, T10 30-39 m; stage-1 optimum 110,
110, 49 m. IPOPT time per solve 0.5-10 s.

## 9. Questions only the user can answer (each with a recommendation)

- **U1 Build stage 2 given S2?** S2 suggests yaw dynamics do not explain the laps' tighter radii
  on fast corners. Recommendation: build S2-a + the V-D1 part of S2-b first (about a week): it
  answers "does a dynamic model following your laps reproduce them, and does its optimum still
  beat the public best" on the real car before the integration work. If V-D1 passes and
  Road Atlanta still fails V-T5, the next suspect is the corridor envelope (combining the widest
  point of every file), not the car.
- **U2 GT3 priors.** Accept class priors for m / Izz / h on GT3s (no tyre forces), with the
  sensitivity row in the report? Recommendation: yes; S2 shows low sensitivity to Izz.
- **U3 Slip-angle and body-slip envelopes** (§3.4): a new data-backed cap like R11/R12.
  Recommendation: yes; without it the OCP uses 15 deg front slip the car never showed.
- **U4 Fallback.** When stage 2 fails on a file, serve stage 1 (flagged)? Recommendation: yes,
  never mix models within one comparison.
- **U5 Steering limit in V-D1**: should a steering-trace RMS limit be set after the first
  measurement? Recommendation: report first, decide the limit with numbers.

## 10. User decisions (12/12/2026)

- U1: build **S2-a + the V-D1 part of S2-b first** (identification, envelopes, the OCP in
  tracking mode on fixed driven lines, then the free-speed solve on those lines). Stop there and
  report: V-D1 numbers, and the stage-2 T5 / T6-7 / T10 optimum on Road Atlanta vs stage 1. The
  integration (S2-c) waits for the user.
- U2: class priors for GT3 m / Izz / h accepted, with the sensitivity row reported.
- U3: slip-angle and body-slip envelopes accepted (built like R11/R12).
- U4: stage-1 fallback, flagged, never mixed in one comparison.
- U5: steering-trace RMS reported in V-D1; a limit is set later with numbers.
