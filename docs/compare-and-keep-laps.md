# Compare (ghost laps) and keep laps

The Compare tab overlays up to four ghost laps, the ideal lap and the optimal line on your lap.
Keep laps cuts single laps out of a long recording into small, checked files.

![Compare traces](screenshots/compare-traces.png)

Code: Compare and Keep UI in [`static/index.html`](../backend/app/static/index.html)
(`window.CMP`, `window.KEEP`), [`session_index.py`](../backend/app/session_index.py),
[`lap_cut.py`](../backend/app/lap_cut.py), routes in [`main.py`](../backend/app/main.py)
(`/sessions/index`, `POST .../keep`, `POST .../delete`).
Design: [`2026-11-03-keep-laps-and-lap-comparison-design.md`](superpowers/specs/2026-11-03-keep-laps-and-lap-comparison-design.md);
plans: [`2026-11-04-lap-comparison.md`](superpowers/plans/2026-11-04-lap-comparison.md),
[`2026-11-08-keep-laps.md`](superpowers/plans/2026-11-08-keep-laps.md),
[`2026-11-04-resizable-telemetry-panel.md`](superpowers/plans/2026-11-04-resizable-telemetry-panel.md).

---

## 1. What Compare does

- Up to 4 ghosts of the **same track, class, layout and coordinate system**, from this file or any
  other. Quick buttons: Best lap of this session, Best other file (same class), Best other car
  (same class; a different car model).
- Live time delta at the playhead, dashed ghost lines and markers on the map, a delta pill, the
  "Time vs ghost 1" overlay, and six traces over **your** lap distance (time delta, speed, throttle,
  brake, steering, line offset) with one zoom for all; click a trace to move the playhead.
- Ghost position **Same time** (shows the gap) or **Same distance** (shows line differences).
- Ghost cars (see-through, own class) and lines in the chase view.
- The [ideal lap](ideal-lap.md) and the [optimal line](optimal-line.md) are special ghosts outside
  the four slots. Nothing about a comparison is saved.

## 2. Method

- Ghosts are aligned on the game's lap distance, unwrapped at both lap ends (a ghost whose first
  point still read the previous lap once gave a +43 s delta). A ghost without lap distance is
  aligned on driven distance (approximate: a wider line is longer).
- Time per point is `driven_line.t` from the start crossing ([telemetry §2.4](telemetry-and-laps.md#24-driven-line-time-driven_linet)).
  **Finish anchor:** Lap Dist near the line lags, holds and wraps (one Fuji file reads
  4523-4539 m at the line lap to lap, ~0.24 s at speed), so over your last 1 s the delta blends into
  the official lap-time difference and equals it from the line on. Measured (Fuji, L9 vs L0-L3):
  −72.760 / −1.894 / −1.383 / −0.531 s at the finish against official differences −72.760 /
  −1.894 / −1.382 / −0.531 s (DevNotes 11/7/2026).
- All files of a track share one coordinate frame ([telemetry §3](telemetry-and-laps.md#3-coordinates-one-frame-per-track)).
- Refused with the reason, never hidden: another track, class or layout (game lap length more than
  1 % apart, else driven length more than 3 %), GPS against a file without GPS.
- The delta overlay scales to the 95th-percentile slope (one skipped tick otherwise greyed out most
  of a lap).

## 3. Keep laps

- **Keep laps…** on the lap bar turns the chips into toggles. Each selected lap is cut with 3 s
  margins (`MARGIN_S`) into its own file in the kept-laps folder, written with 64 KiB blocks, with
  metadata `KeptFromFile`, `KeptLap`, `KeptLapTime`, `KeptAt`, `GateDue` (anchors the 10 Hz gate)
  and `KeptTyreContext`; on-change settings are seeded at the window's start. **The recording is
  never changed.**
- `check_kept`: exactly one complete lap, the same official lap time within 1 ms, the same time
  axes as the original.
- **Delete recording…** appears only when every kept lap passed its check. The warning names the
  file; Cancel is the default; "Delete permanently" sends `confirm` = the exact file name. The
  backend refuses (412) if a kept lap is missing, kept from another file or fails the check, and
  only ever deletes the one file in the URL from the sessions folder.
- Kept files count once: the ideal-lap store, ingest and topography leave a kept file out while
  its original is present.

## 4. How it is tested

- Browser: [`tests/ui/test_compare.py`](../backend/tests/ui/test_compare.py) (29 tests incl. chase
  ghosts and the box fallback), [`tests/ui/test_keep.py`](../backend/tests/ui/test_keep.py) (Keep
  and Delete on writable temporary folders),
  [`tests/ui/test_panel_size.py`](../backend/tests/ui/test_panel_size.py) (the resizable panel).
- Backend: [`test_lap_cut.py`](../backend/tests/test_lap_cut.py),
  [`test_kept_readers.py`](../backend/tests/test_kept_readers.py),
  [`test_kept_tools.py`](../backend/tests/test_kept_tools.py),
  [`test_kept_tyre.py`](../backend/tests/test_kept_tyre.py),
  [`test_delete_original.py`](../backend/tests/test_delete_original.py),
  [`test_session_index.py`](../backend/tests/test_session_index.py),
  [`test_trackmap_compare.py`](../backend/tests/test_trackmap_compare.py).
- Real check (11/21/2026, on temporary copies): two laps kept in 3.4 s with the planned names,
  original deleted, the kept lap opened and Compare offered the other as "kept".

## 5. Limits

- Deltas and line offsets come from 10 Hz positions and the game's lap distance (tooltips say so).
- The 4 ghost colours are fixed by slot.
- Kept files need DuckDB ≥ 1.1 to read; the community viewer has not been checked with one.
- The ABS/TC baseline ledger has two documented edge cases around kept laps (DevNotes 11/21/2026).
