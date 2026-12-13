# lmu-coach documentation

Start with the project [README](../README.md) for what the app is and how to install it. The pages
below explain each part in depth: what it does, the method with the real formulas and constants,
the decisions and why, how it is tested, and its limits.

## Per area

| Area | Page |
|---|---|
| Recorder (shared memory, polling, channels, saving) and the host agent / Record tab | [recorder.md](recorder.md) |
| Telemetry loading, time axes, the 5 Hz scoring hold, laps, coordinates | [telemetry-and-laps.md](telemetry-and-laps.md) |
| Track reference: corners, names, complexes, centre lines | [track-reference.md](track-reference.md) |
| Chase view and track topography (pose, height, bank, camber2, paint, 3D) | [chase-view-and-topography.md](chase-view-and-topography.md) |
| Tyre model v3, grip profiles, GU / CE, body slip, handling balance, corner features | [tyre-model-and-grip.md](tyre-model-and-grip.md) |
| Ideal lap (this car, your line) | [ideal-lap.md](ideal-lap.md) |
| Ideal inputs (brake, throttle, steering reference on your line) | [ideal-inputs.md](ideal-inputs.md) |
| Optimal line (the fastest line for this car on this track) | [optimal-line.md](optimal-line.md) |
| Compare (ghost laps) and keep laps | [compare-and-keep-laps.md](compare-and-keep-laps.md) |
| AI coach (prompting, coaching method, solved laps, follow-ups, LLM settings) | [coach.md](coach.md) |
| Web UI (layout, settings, design, browser tests) | [ui.md](ui.md) |
| Testing and validation (suites, fixtures, latest numbers) | [testing.md](testing.md) |

## Reference

- [HANDOFF.md](HANDOFF.md): the technical handover. Endpoints and payload schemas (§2), channel
  meanings, units and the DuckDB schema (§4), odd-but-intentional code (§8), one line per file
  (§9).
- [`DESIGN.md`](../DESIGN.md): UI design tokens and accessibility rules.
- [`backend/tools/README.md`](../backend/tools/README.md): every command-line tool.
- [`CHANGELOG.md`](../CHANGELOG.md): what changed, by date.
- `DevNotes.md` (repo root): the dated development log with every measurement.
- [`data/track_reference/README.md`](../data/track_reference/README.md): track data sources and
  attribution.

## Design specs and plans

Each feature was designed before it was built; the specs hold the reasoning and the decisions,
the plans the build steps.

| Date | Spec | Plan |
|---|---|---|
| 10/12 | | [High-frequency recorder and tyre gauge](superpowers/plans/2026-10-12-hf-recorder-and-tyre-gauge.md) |
| 10/19 | [Tyre model v3](superpowers/specs/2026-10-19-tyre-model-v3.md) | [Tyre model v3](superpowers/plans/2026-10-19-tyre-model-v3.md) |
| 10/25 | [Chase view](superpowers/specs/2026-10-25-chase-view-design.md) | [Chase view](superpowers/plans/2026-10-25-chase-view.md) |
| 10/26 | [Chase view car models](superpowers/specs/2026-10-26-chase-view-car-models-design.md) | [Car models](superpowers/plans/2026-10-26-chase-view-car-models.md) |
| 11/03 | [Keep laps and lap comparison](superpowers/specs/2026-11-03-keep-laps-and-lap-comparison-design.md) | [Lap comparison](superpowers/plans/2026-11-04-lap-comparison.md), [Resizable panel](superpowers/plans/2026-11-04-resizable-telemetry-panel.md), [Keep laps](superpowers/plans/2026-11-08-keep-laps.md) |
| 11/09 | [Theoretical best lap: feasibility](superpowers/specs/2026-11-09-theoretical-best-lap-feasibility.md) | |
| 11/10 | [Ideal lap: design](superpowers/specs/2026-11-10-ideal-lap-design.md), [strategy](superpowers/specs/2026-11-10-ideal-lap-strategy.md) | |
| 11/24 | [Ideal inputs 1-lite](superpowers/specs/2026-11-24-ideal-inputs-1lite-design.md) | [Ideal inputs](superpowers/plans/2026-11-27-ideal-inputs-1lite.md), [Ideal inputs UI](superpowers/plans/2026-12-04-ideal-inputs-ui.md) |
| 12/04 | [Optimal line](superpowers/specs/2026-12-04-optimal-line-design.md) | [Optimal line](superpowers/plans/2026-12-04-optimal-line.md) |
| 12/11 | [Optimal line stage 2](superpowers/specs/2026-12-11-optimal-line-stage2-design.md) | |

Spikes (exploratory scripts and findings) live in [`superpowers/spikes/`](superpowers/spikes):
the ideal-lap prototype, the optimal-line apex investigation
([findings](superpowers/spikes/optimal-line/2026-12-06-apex-investigation.md)) and the stage-2
V-D1 findings ([findings](superpowers/spikes/optimal-line-stage2/2026-12-12-vd1.md)).

## Screenshots

All in [`screenshots/`](screenshots), 1600 × 960, captured from the running app on real
recordings: `overview.png`, `chase-view.png`, `compare-traces.png`, `ideal-lap.png`,
`ideal-inputs.png`, `optimal-line.png`, `optimal-line-road-atlanta.png`, `track-edges.png`,
`settings.png`.
