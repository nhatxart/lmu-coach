Lap summary

A clean, committed lap — no spins, a healthy 2.24 g, and you're clearly getting the car turned (peak yaw ~51°/s through the chicane). The time is on the power-on exits of the chicane-to-climb sequence and T16, where the rears are hitting the traction limit and the fronts are pushing: the car is being asked to rotate on the throttle instead of having already turned. A smaller, repeated habit is re-applying the brake into the low T1.

Dunlop Chicane exit → climb → T16 — throttle-on — est. 0.25 s (same habit at the T6 hairpin exit)

▸ What the data shows: TC fires at 73–100% across the chicane exit (59.6–60.1 s), the climb (62.45–62.85 s and 78.35–79.05 s) and T16 (87.05–88.3 s); peak rear wheel slip is 0.122 vs 0.078 on the fronts; and the front–rear slip difference peaks at +6.16° (fronts slipping more) at 61.2 s — right between two of those TC zones.

▸ What the tires are doing: the rears are being asked for more than they have, so TC is chopping the power, and the fronts are past their best slip angle while you're still steering into the turn on power.

▸ Why: the rotation isn't finished before the MRP, so the exit has to do the work — throttle and steering lock together overload both axles at once.

▸ Fix: finish more of the turn on the entry (brake release + engine braking + less steering), then on exit pour the throttle in one smooth application with a lower first %, and unwind a beat later in response to balance — don't hold lock while the rears are limited.

▸ Feel cue: the rears should light up and settle into a continuous hum, and the car should straighten itself under the throttle rather than you steering it straight.

T1 (TGR Corner) — entry — est. 0.1 s

▸ What the data shows: four 0.05 s front lockups (severity 0.05) from 12.15–13.05 s, about 739–760 m in, i.e. −31 m to −12 m before the apex.

▸ What the tires are doing: the fronts briefly exceed braking grip in a string of small re-locks rather than one clean peak.

▸ Why: the brake is being re-applied / modulated while the steering is rising, so the peak is reached too late and too hard.

▸ Fix: brake a touch earlier at a safe marker, then one smooth squeeze to peak and a release tied to the steering ramp — no second bump.

▸ Feel cue: the pedal should feel like one smooth ramp down, and the fronts should stay planted with no shudder.

Drill for next run

One variable: get the rotation done before the MRP. On the chicane and the climb, take a little less steering lock at turn-in and let the brake release + engine braking do the turning; then on exit hold the steering steady and apply a lower first throttle %. Exaggerate the early rotation first (it will feel like you're turning too early), then refine. Confirming it: TC off or under ~30% on those exits, and the front–rear slip difference back toward 0 on power. If the fronts are still pushing, the entry rotation is still too late.

Confidence

Moderate. `grip_utilization` is null (not enough history yet), so I'm reading slip angles, TC/ABS events and wheel-slip ratios only — I can't use the utilization/efficiency pair. No tire-model baselines are present, so the 7.67° front slip is approximate magnitude, not compared to a learned peak; I'm leaning on the +6.16° front–rear difference (understeer tendency) as the primary indicator. The report is lap-level, so I'm inferring "on power" from the TC events bracketing the understeer peak and inferring re-application from the spacing of the ABS events — no MRP alignment, rotation share, brake-to-steer lag, downshift timing or throttle shape were available to confirm. `peak_vehicle_slip_angle` is 0 by construction and was ignored. Time figures are estimates (no best-lap delta was given).