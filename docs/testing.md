# Testing and validation

Two kinds of evidence back the app: **automated tests** (synthetic data with known answers, plus
real recordings where present) and **validation runs** on the real recordings with fixed
thresholds, recorded in `DevNotes.md`. The rule throughout: a failed check is a finding, not a
reason to tune the threshold.

---

## 1. Automated tests

| Suite | Where | How to run |
|---|---|---|
| Backend (pytest) | [`backend/tests/`](../backend/tests) | see below |
| Browser (Playwright) | [`backend/tests/ui/`](../backend/tests/ui) | same command plus `--with playwright --with uvicorn` and a Playwright Chromium; skips cleanly without them |
| Recorder (unittest) | [`recorder/test_recorder.py`](../recorder/test_recorder.py) | `cd recorder; uv run python -m unittest test_recorder` |

```powershell
# from the repo root; the backend's own dependencies live in Docker
uv run --no-project --with pytest --with fastapi --with duckdb --with numpy `
    --with scipy --with httpx --with pydantic python -m pytest backend/tests -v
# first browser run: uv run --no-project --with playwright python -m playwright install chromium
```

Latest full backend run recorded: **937 passed, 27 skipped** (DevNotes 12/12/2026, after the
coach solved-laps work; the run before it, 923 passed / 27 skipped, took about 26 minutes, dominated
by the optimal-line optimiser tests). Recorder: 72 tests (11/26/2026).
Slow tests (e.g. the nine-seed perfect-driver test) run with `--runslow`.

### Synthetic fixtures (known ground truth)

| Fixture | Used for |
|---|---|
| [`synthetic_session.py`](../backend/tests/synthetic_session.py) | recorder-format sessions: laps, time axes, lap cutting |
| [`synthetic_track.py`](../backend/tests/synthetic_track.py) | a hilly, banked ring with GPS, pose, slip angles and a known steer angle: topography, `/trackmap`, chase view, corridor, UI tests |
| [`synthetic_tyre.py`](../backend/tests/synthetic_tyre.py) | tyre data from known curves: Magic Formula fit, bootstrap |
| [`synthetic_ideal.py`](../backend/tests/synthetic_ideal.py) | a known car on a known line, driven at its limit with grip noise: ideal-lap fit (T6), ideal-input maps (T12-T14), optimal-line physics tests |
| [`fixtures/public_laptimes/`](../backend/tests/fixtures/public_laptimes) | a small public lap-time sheet |

Real-file tests (`test_trackmap_real_file.py` and others) use `data/sessions` when present and
skip otherwise.

## 2. Validation runs on real recordings

| Area | Tool | Latest result | Details |
|---|---|---|---|
| Recorder polling | `START_RECORDER.ps1 --probe 30` | tick-sync at normal priority: 100 Hz caught, 6 skipped, 1 % CPU | [recorder](recorder.md#3-decisions-and-why) |
| Tyre model | `VALIDATE_TIRE_MODEL.ps1`, `MF_EXPERIMENT.ps1`, `CLASS_COLLAPSE.ps1` | MF beats the binned curve on every scorable axle (+0.12 to +1.34 R²) | [tyre model §3](tyre-model-and-grip.md#3-validation-scorecard-devnotes-10192026-model-v3-50-hz) |
| Ideal lap | `IDEAL_LAP_REPORT.ps1` | 28 gated pairs; failures only on old v4 files and two borderline results; UI built | [ideal lap §3](ideal-lap.md#3-validation-design-9-15-16) |
| Ideal inputs | `IDEAL_INPUTS_RUN_ALL.ps1` | pass 13, data-limited 2, fail 0, 1 known exception: gate PASS | [ideal inputs §3](ideal-inputs.md#3-validation-devnotes-1130-1242026) |
| Corridor / geometry | `OPTIMAL_LINE.ps1 --validate` | V-C1 and V-G pass on all 8 tracks | [optimal line §5.1](optimal-line.md#51-v-c1-corridor-rebuild-and-v-g-geometry-1262026-unchanged-after-the-r10-rebuild) |
| Optimal line | `OPTIMAL_LINE.ps1 --file … --report` | V-T1 ok and V-T5 pass on COTA, Fuji and Road Atlanta (corrected car fits) | [optimal line §5.4](optimal-line.md#54-real-files-v-t5-public-grounding-current-rules-r10--r11--r12-corrected-car-fits-12122026) |
| Optimal line stage 2 | `OPTIMAL_LINE.ps1 --stage2-check` | V-D1 fails on yaw rate (a model limit): not integrated | [optimal line, stage 2](optimal-line.md#stage-2-dynamic-car-model) |

All tools are described in [`backend/tools/README.md`](../backend/tools/README.md).
