# Web UI

The whole UI is one file, [`backend/app/static/index.html`](../backend/app/static/index.html):
vanilla JavaScript and canvas, no framework, no build step. The chase view is its inline module
script; three.js and GSAP are vendored byte-exact from npm in
[`static/vendor/`](../backend/app/static/vendor) and loaded only when the chase view opens. Fira
Sans and Fira Code are bundled. Design tokens and accessibility rules: [`DESIGN.md`](../DESIGN.md).

![Lap viewer](screenshots/overview.png)

---

## 1. Layout

- **Sessions** (left): filterable list grouped by track; "Kept laps" group for kept files.
- **Map** (centre): track map from the driven line, corner labels, overlay (Throttle / Brake and
  other channels), slip-angle exaggeration, **Top-down / Chase** switch, **Track edges** toggle
  (the optimal-line corridor: solid where measured, dashed where unknown, dotted where limited to
  the width driven), zoom and pan, floating input HUD, traction circle and tyre-slip gauges.
- **Playback** (bottom): play / pause, scrubber, lap chips with official times and BEST (real laps
  only), **Keep laps…**.
- **Panel** (right), docked or floating, resizable, text size 50-200 %:
  - **Balance**: ground speed, ABS/TC, yaw rate, axle balance, corner suspension, statistics;
  - **Coach**: Analyze, "Include ideal lap and optimal line", answer and follow-ups
    ([coach](coach.md));
  - **Record**: start / stop the recorder, live log (needs the [host agent](recorder.md#4-host-agent-recorder_controlpy-port-8420));
  - **Compare**: ghosts, ideal lap, optimal line, traces ([compare](compare-and-keep-laps.md),
    [ideal lap](ideal-lap.md), [ideal inputs](ideal-inputs.md), [optimal line](optimal-line.md)).
    When the optimal-line answer takes longer than 2.5 s, its card says "Computing the comparison
    for Ln… 10-20 s" instead of "Loading", then shows the result or the reason it was refused.
- **Settings** (gear icon): host agent, LLM URL / model / timeouts, LLM auto-start launcher,
  recorder output, stack paths (generates the `docker-compose` path lines), JSON import / export.
  Cached in `localStorage['lmu-coach.config.v1']`.

![Settings](screenshots/settings.png)

![Track edges and the optimal line, zoomed in at Fuji](screenshots/track-edges.png)

## 2. Decisions

- **One self-contained file, no build:** served by FastAPI's static route, zero toolchain, works
  offline. Repo rule: UI changes stay in `index.html`.
- **Redesign keeps every readout:** the visual redesign (Fira fonts, design tokens, WCAG AA,
  container queries) changed layout and looks only.
- **Canvas colours are JS literals** kept in sync with the CSS tokens in `:root` (see `DESIGN.md`).
- Exaggerated drawing (β chevron ×5 by default, tyre slip) always shows the true value in its
  label.
- The panel's scale is separate from its size (PREVIOUSLY the floating panel's scale followed its
  width).

## 3. How it is tested

Playwright browser tests in [`backend/tests/ui/`](../backend/tests/ui): a real backend on
synthetic recordings ([`conftest.py`](../backend/tests/ui/conftest.py),
[`serve_for_ui.py`](../backend/tests/ui/serve_for_ui.py)), headless Chromium with SwiftShader
WebGL. Files: `test_chase_view.py`, `test_panel_size.py`, `test_compare.py`, `test_keep.py`,
`test_ideal_lap.py`, `test_ideal_inputs_ui.py`, `test_optimal_line_ui.py`. They skip cleanly
without Playwright or Chromium. Test hooks are exposed on `window` (`Chase.ribbonProbe()`,
`CMP._plotted(id)`, `CMP._idealInputs()`).

## 4. Limits

- At the panel's widest the map is 520 px and its floating readouts overlap.
- With many laps, "Keep laps…" sits at the far end of the scrolling lap bar.

