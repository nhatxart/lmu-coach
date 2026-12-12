# Ideal inputs in the UI: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Show the `inputs` block of `/ideal-lap` in the Compare tab: the ideal's brake / throttle (and the steering reference) on the existing traces, the per-corner input lines, and an honest note for every input that is not shown, after fixing the backend wording the final review held back for the UI.

**Architecture:** The ideal lap is already a cyan ghost (`idealGhost`, `--ghost-ideal`) whose `driven_line` feeds the six Compare traces. The ghost gains `throttle`, `brake` and `steering` from `inputs.trace` (`*_ideal`), so the existing `cmp-thr` / `cmp-brk` / `cmp-str` graphs draw them (dashed for the ideal). ABS ticks on the brake graph and TC bands on the throttle graph come from `abs_ideal` / `tc_ideal`. The corner table's full-width detail row carries the `lines`; refusals go in the card's note list. No new tab, no HUD marker (user Q5: later).

**Tech Stack:** `backend/app/static/index.html` (vanilla JS + canvas, no build), `backend/app/ideal_inputs.py`, pytest, Playwright UI tests (`backend/tests/ui/`, server with `UI_IDEAL_FAKE=1`).

**Spec:** `docs/superpowers/specs/2026-11-24-ideal-inputs-1lite-design.md` §6 (UI sketch), §4 (lines), §5 (API), and its errata / user-decision sections at the end. API shape: `docs/HANDOFF.md` §2 (`inputs`).

## Global Constraints

- UI changes stay inside `backend/app/static/index.html`; follow `DESIGN.md` (tokens, WCAG AA, the Fira fonts, canvas colours kept in sync with `:root`). Keep every existing readout and behaviour of the Compare tab and the ideal-lap card.
- Steering is a REFERENCE only, never advice (Q1): its trace is labelled "reference" and no steering line is invented. Traction-bound points show 100 % with a TC band (Q2). One pedal per point (Q4).
- Never show a number the API marks as refused: a `null` ideal trace is not drawn, and its reason is shown instead ("Ideal throttle not shown: <reason>"). Never show `NaN`/`undefined` text.
- The ideal's traces are dashed in `--ghost-ideal`; yours stay solid in `ME_COL`.
- `INPUTS_VERSION` bumps when the backend output changes (Task 1).
- Never write repo files with Windows PowerShell Set-Content/Out-File/Add-Content (they re-encode); edit tools or Python `encoding='utf-8', newline='\n'`. No literal user paths in repo files.
- Commits: `git -c user.name=hoang -c user.email=<author email from git log> commit -m "<subject>" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"`.
- Tests from the worktree root: `uv run --no-project --with pytest --with fastapi --with duckdb --with numpy --with scipy --with httpx --with pydantic python -m pytest <files> -q -p no:cacheprovider`; UI tests additionally `--with playwright --with uvicorn` (if Playwright's Chromium for that version is missing, install it with `uv run --no-project --with playwright python -m playwright install chromium`; UI tests must RUN, not skip).

## Review Focus

1. **An input refused on this lap** (e.g. throttle "fewer than 5 coast samples", steering "map does not reproduce your lap"): no dashed line for it, a note with the reason, the other inputs still drawn. Test in Task 2.
2. **`inputs` null or `insufficient_data`** (old response, refused ideal lap, an exception in the block): the ideal-lap card works exactly as before, plus one short note. Test in Task 2.
3. **The ideal ghost removed / your lap changed / cancel**: the dashed traces and markers disappear with the ghost (no stale overlay). Test in Task 2.
4. **Scale mismatch**: `inputs.trace` pedals are 0..100 % while `driven_line.throttle/brake` are 0..1; steering units must match `driven_line.steering` (verify against `steer_ref` on a real response) — a wrong scale draws a flat or clipped line. Test in Task 2.
5. **Narrow panel (docked ~300-360 px)**: the lines in the corner detail rows wrap, nothing scrolls sideways. Test in Task 2.

---

### Task 1: Backend wording and fields for the UI (held back by the final reviews)

**Files:** Modify `backend/app/ideal_inputs.py`; tests in `backend/tests/test_ideal_inputs_corners.py`, `test_ideal_inputs_maps.py`, `test_ideal_inputs_resid.py`, `test_ideal_inputs_endpoint.py` (whichever owns the code).

**Interfaces:** Produces the same `inputs` schema (HANDOFF §2) with: `INPUTS_VERSION = 4`; `maps.brake.abs_share` entries `null` for an empty pedal bin; `reproduce.steer_residual.applied_share` (0..1); corner rows never dropped.

- [ ] **Step 1: Write the failing tests**, one per item:
  1. Throttle clause: when `delta_s` is None or rounds to 0.0 while |Δm| ≥ 5 m, the text uses metres: `"Throttle {m:.0f} m {earlier|later}"`; never "0.0 s".
  2. The ideal never brakes in a corner where you do (ideal peak 0, yours > 5 %): the brake line reads exactly `"No braking needed here: carry the speed"` (no "less pressure" clause); when neither brakes, no brake line.
  3. `abs_share` bin with no samples → `None` (JSON `null`), not 0.0.
  4. A corner row whose window has fewer than 2 grid points is returned with `None` events and `lines: []` (keeps alignment by `n`), not dropped.
  5. `mode_ideal`, `abs_ideal` are `None` (whole array) when the brake ideal trace is null; `mode_ideal` / `tc_ideal` likewise follow the throttle (a mode is only shown for kept pedals: where throttle is refused, drive points read null).
  6. `steer_residual.applied_share` = share of line points with a finite Lap Dist where the residual was applied; `applied` stays a bool.
  7. `_resid_keys`: a group file with `track=None` never pools with another `track=None` file.
  8. `residual_summary().rms` docstring/HANDOFF says "over all laps of the file (map-level), not the residual served to the analysed lap".
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement; bump `INPUTS_VERSION` to 4** (cached maps / responses must refresh).
- [ ] **Step 4: Run the inputs tests and the ideal set** (`(Get-ChildItem backend/tests/test_ideal_*.py).FullName`): PASS.
- [ ] **Step 5: Commit** `Ideal inputs: UI wording (metres fallback, no braking needed), null ABS bins, kept corner rows, applied_share`.

### Task 2: The Compare tab shows the ideal inputs

**Files:** Modify `backend/app/static/index.html` (`idealGhost`, `plotTrace`, `drawTraces`, `renderIdeal`, CSS); `backend/tests/ui/serve_for_ui.py` (the fake ideal store must return an `inputs` block: one case with all three inputs, one with throttle refused, one with `inputs: null`); `backend/tests/ui/test_ideal_inputs_ui.py` (new); `DESIGN.md` only if a new token is added; `DevNotes.md` (dated entry); `docs/HANDOFF.md` §9 `index.html` line.

**Interfaces:** Consumes `res.inputs` (HANDOFF §2): `trace.{brk_ideal, thr_ideal, steer_ideal, abs_ideal, tc_ideal, brk_ref, thr_ref, steer_ref}` at your driven-line points (same length as `driven_line.lap_dist`), `maps.*.refused` via `reproduce.refused` / block `reason`, `corners[].{n, lines, gain_s}`, `status`, `note`. Exposes for tests (on `CMP`): `CMP._idealInputs()` → `{status, drawn: {brake, throttle, steer}, notes: [..]}`.

- [ ] **Step 1: Write the failing Playwright tests** (`test_ideal_inputs_ui.py`, fake store):
  - With all three inputs: after "Ideal lap", `CMP._plotted('cmp-thr')`, `('cmp-brk')`, `('cmp-str')` each contain an ideal series (dashed, `--ghost-ideal` colour) of the driven-line length; values on the 0..100 % scale of the graph (a fake 60 % pedal plots as 60, not 0.6 or 6000); the steering graph's ideal series is labelled "reference" (aria-label / legend text).
  - ABS ticks: the fake `abs_ideal` true run draws markers (`CMP._plotted('cmp-brk').marks.abs` count > 0); TC band likewise on throttle.
  - Throttle refused in the fake: no ideal throttle series; the card shows "Ideal throttle not shown: <reason>"; brake and steering still drawn.
  - `inputs: null`: the card renders exactly as before (existing `test_ideal_lap.py` stays green) plus no inputs note.
  - Corner lines: the detail row of a corner with `lines` shows them (≤ 2) in order; hovering or focusing a line highlights its event on the brake/throttle graph (both markers, you and ideal) — `CMP._plotted('cmp-brk').marks.event` set while hovered, cleared after.
  - Removing the ideal ghost, cancelling, or changing your lap removes every dashed series and marker.
  - At the panel's narrowest width the detail rows wrap (no horizontal scroll), as the existing width test does.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement:**
  - `idealGhost(res, me)`: when `res.inputs?.trace` exists, add `throttle = thr_ideal / 100`, `brake = brk_ideal / 100` and `steering = steer_ideal` (unit check against `driven_line.steering` vs `inputs.trace.steer_ref`; if `steer_ref` is in % of lock or another scale, convert so the ideal and yours share the graph's scale; document the check in a comment) — only for non-null traces; resample like `t`/`v` when lengths differ.
  - `plotTrace`: series option `dash` (canvas `setLineDash([5,4])`) and per-graph `marks` (ABS ticks: short vertical ticks at the bottom of the brake graph where `abs_ideal`; TC: a translucent band at the top of the throttle graph where `tc_ideal`; event markers for the hovered corner line). Record them in `st.plotted[id].marks` for tests.
  - `drawTraces`: the ideal ghost's series dashed; the steering graph's ideal series labelled "reference" (title/aria and a small legend text under the graph header).
  - `renderIdeal`: notes for refused inputs (`Ideal brake / throttle / steering not shown: <reason>`), for `status: insufficient_data` (`Ideal inputs not available: <reason>`), and `inputs.note` once; corner detail rows gain the lines (`<ul class="ideal-input-lines">`) with hover/focus handlers that set the event marker (positions from the row's `brake_point_m` / `throttle_on` you/ideal) and redraw.
  - CSS in the existing card style; colours from tokens.
- [ ] **Step 4: Run the new UI tests, `test_ideal_lap.py`, `test_compare.py`** (UI tests must run, not skip), and the backend ideal set: PASS.
- [ ] **Step 5: Docs** — DevNotes dated entry (what the UI shows, what it doesn't: HUD marker later), HANDOFF §9 `index.html` line. **Commit** `Compare tab: ideal inputs on the traces, corner input lines, refusal notes`.

---

## After the tasks (controller)
Full backend suite; a real-data screenshot check of the Compare tab with the ideal inputs (Playwright against a local server on the main checkout's recordings, read-only); final review; local fast-forward merge to master; `docker compose down; docker compose up -d --build` (user asked).
