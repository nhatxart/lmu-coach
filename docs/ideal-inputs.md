# Ideal inputs

The brake, throttle and steering-reference traces that would drive the [ideal lap](ideal-lap.md)
on your own line, with per-corner lines such as "Brake point: you 591 m · ideal 598 m". Phase
"1-lite": maps fitted per recording, checked by reproducing your own laps before anything is shown.

![Ideal inputs dashed on the Throttle, Brake and Steering traces](screenshots/ideal-inputs.png)

Code: [`backend/app/ideal_inputs.py`](../backend/app/ideal_inputs.py) (the `inputs` block of
`/ideal-lap`); UI in [`static/index.html`](../backend/app/static/index.html) (`idealInputsOnLine`,
`inputNotes`, `inputHover`).
Design: [`2026-11-24-ideal-inputs-1lite-design.md`](superpowers/specs/2026-11-24-ideal-inputs-1lite-design.md)
(errata and user decisions D1-D3, E1-E2 at its end); plans:
[`2026-11-27-ideal-inputs-1lite.md`](superpowers/plans/2026-11-27-ideal-inputs-1lite.md),
[`2026-12-04-ideal-inputs-ui.md`](superpowers/plans/2026-12-04-ideal-inputs-ui.md).
Tools: `IDEAL_LAP_REPORT.ps1 --inputs`, `IDEAL_INPUTS_RUN_ALL.ps1`.

---

## 1. What you get

With the "Ideal lap" ghost on screen: the ideal's throttle and brake dashed on the Throttle and
Brake graphs, the steering reference dashed on the Steering graph (labelled "reference": what the
model steers on your line, not advice), ABS ticks under the brake trace and a TC band over the
throttle trace. Each corner's detail row lists up to two input lines; hovering one marks its events
on the graphs. An input whose map is refused or does not reproduce your lap is not drawn, with a
note saying why.

## 2. Method

Maps are fitted per recording on its qualifying laps (held-out: fit even laps, score odd).

- **Brake:** the pedal → deceleration map from straight-line braking (|gy| < 0.4 g); samples
  within ±`SMOOTH_N/2` of any ABS sample count as ABS (short blips included, ruling R29). At least
  200 braking samples.
- **Throttle:** a 10-bin pedal table between coast and the engine curve, with a lag search up to
  0.10 s. Coast = `−drag(v) + c0`, `c0 = min(0, median(gxa + drag(v)))` over at least 5 coast
  samples (PREVIOUSLY a 4-term fit over 200 samples, refused on most files because drivers barely
  coast, and above the engine curve on the Fuji straight). On the line the ideal throttle follows
  the binding code (100 % where power or traction binds) in a delta form around your own pedal.
- **Steering:** an understeer map (measured-slip form for the gate, `gate_lag_s`; the served map
  lags 0.08-0.20 s), plus the residual `r(Lap Dist)`: the median per 2 m bin over the file's
  **other** laps of steering − base map, at least 2 laps per bin, smoothed 10 m (user decision
  D1 = C5). The analysed lap never contributes its own row. Map R² must reach 0.95.
- **Reproduce your lap** (every request, cached): the maps must replay your lap within limits
  (brake 3.5 % pts, throttle 15, steering 10 % of lock on Hypercars / 13 on other classes;
  throttle scored outside TC zones). An input that fails is refused with its reason.
- **Per corner:** brake point (walked back before the corner window while the brake stays ≥ 5 %,
  ruling R30), brake peak, release, throttle on, full throttle, corner throttle, corrections; lines
  only when the difference passes a threshold (e.g. 4 m brake point, 0.10 s throttle).

`INPUTS_VERSION` 4 (12/4/2026); cached maps refit when it changes.

## 3. Validation (DevNotes 11/30-12/4/2026)

Rows I1-I3 = held-out scores of the served maps, I4 = reproduce on the three fastest odd laps,
I5 = "another lap" (maps from even laps replaying odd laps), I6-I8 report-only (spread of the
ideal's events, ordering violations, run time).

- First run (11/30): 2 of 22 files passed. Causes found and fixed without touching any limit: the
  coast floor, the throttle lag fallback, the ABS margin, two steering lags (12/3: 13 of 22).
- User decisions: D1 keep strict steering limits and improve the computation (C5 above); D2 score
  the brake one-sided at ABS points in I5, I5 brake limit 4.5 % pts for non-Hypercar classes;
  D3 a `data_limited` status for refusals and too-thin halves; E1 exclude files with fewer than 3
  fit laps; E2 one known exception (BMW M Hybrid V8 Daytona 10/29 steering: slides with
  countersteer on both test laps).
- **Final run (12/4/2026): pass 13, data_limited 2, fail 0, excluded (< 3 qualifying laps) 5,
  excluded (< 3 fit laps) 6, known exception 1 → UI gate PASS.**
- Synthetic check of C5: an offset on the straights the base map cannot carry, 17.4 % of lock with
  the base map, 4.9 % with C5.
- Steering unit check on real responses: gain 1.008 and 1.013 against `/trackmap`'s steering.

## 4. How it is tested

`backend/tests/test_ideal_inputs_*.py` (maps, line, state, residual, corners, endpoint; T12-T14 on
[`synthetic_ideal.py`](../backend/tests/synthetic_ideal.py)'s known maps),
[`test_ideal_report_rows.py`](../backend/tests/test_ideal_report_rows.py) (I-rows),
[`tests/ui/test_ideal_inputs_ui.py`](../backend/tests/ui/test_ideal_inputs_ui.py) (all three
inputs, throttle refused, null, insufficient data).

## 5. Limits

- The recorder's brake pressure, brake bias and steering-range channels are not used by the maps
  yet.
- The I6 spread of the ideal's brake point (1.3-10.0 m) and throttle pick-up (0.16-0.70 s) is over
  its report-only targets on several files.
- No live HUD marker for the ideal pedal yet.
