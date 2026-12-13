# AI coach

**Analyze** turns the analysis of one lap into corner-by-corner coaching from a large language
model running on your own PC. The model never sees raw telemetry: it gets a compact JSON report
and a written coaching method.

Code: [`backend/app/coach.py`](../backend/app/coach.py) (LLM client, prompts, follow-ups),
[`backend/app/coach_solved.py`](../backend/app/coach_solved.py) (the solved laps),
[`backend/app/coach_skill/`](../backend/app/coach_skill) (the coaching method),
[`backend/app/grip_analysis.py`](../backend/app/grip_analysis.py) and
[`corner_features.py`](../backend/app/corner_features.py) (the report, see
[tyre model and grip](tyre-model-and-grip.md#4-the-rest-of-the-grip-report)), routes `/analyze` and
`/analyze/followup` in [`main.py`](../backend/app/main.py).

---

## 1. Flow

1. The UI (Coach tab) optionally asks the host agent to start the LLM server
   ([recorder and host agent §4](recorder.md#4-host-agent-recorder_controlpy-port-8420)).
2. `POST /analyze {file, source, lap_number, llm_*, include_solved}`. The backend loads the lap,
   builds the grip report (events, tyre model, GU / CE, handling balance, per-corner features,
   corner names), updates the car's grip profile, and adds the solved laps (§3) when asked.
3. `coach.get_coaching_analysis` sends: the system prompt, an optional few-shot pair, and the
   report as JSON (with `driver_name` stripped), plus the car's ABS/TC/slip baselines once at least
   5 laps have been analysed.
4. Follow-up questions (`/analyze/followup`) continue the same conversation with the same report.

Any OpenAI-compatible server works (`/v1/chat/completions`): llama.cpp's `llama-server`, LM
Studio, Ollama. The Settings panel sends URL, model and timeout with each request; the
environment variables `LLM_BASE_URL`, `LLM_MODEL`, `LLM_TIMEOUT_S` (default 300 s) are fallbacks.

## 2. The coaching method (`coach_skill/`)

A race-engineer persona built on a publicly taught driving philosophy (paraphrased, no
transcripts; see the [skill README](../backend/app/coach_skill/README.md)):
find the habit, go to the contact patch, name one root cause with this lap's own numbers, give one
fix, a feel cue and a drill, and say how confident it is and what data it lacked.

- At run time the system prompt is `method.md` (the compressed method) followed by the app's data
  notes in `coach.py`, which win where they differ. `references/` and `SKILL.md` are kept for
  reference.
- `example.md` is a worked few-shot pair (invented data, style only), on by default
  (`LLM_COACH_FEWSHOT=0` turns it off to save about 600 tokens).
- **Trust and wording rules** in the data notes: a diagnosis stated as fact must be supported by a
  field in the report, otherwise "likely" plus what to check next lap; no internal field names; no
  seconds per issue unless a reference delta or a solved-laps gain for that corner is in the data;
  define method terms; never invent corner names (use metres when the track has no names);
  aim for 350-500 words; a clean lap is called clean.

Why: the first real run (Fuji, 10/19/2026) stated diagnoses it could not see, invented per-corner
time costs and leaked field names. Per-corner input features and these rules were the fix.

## 3. Solved laps: ideal lap and optimal line in the prompt

With **"Include ideal lap and optimal line"** ticked on the Coach tab (default on;
`include_solved` in the request), the coach receives a compact summary of what this lap could have
been:

- the [ideal lap](ideal-lap.md) on your own line (computed if not cached, bounded to 90 s), and
- the cached [optimal line](optimal-line.md) for the analysed lap (cache only, bounded to 30 s;
  the optimiser never runs here).

`summarise_solved` keeps the headline numbers, up to 6 corners with material gain (≥ 0.03 s,
merged by corner number), the line and input differences (turn-in / apex / exit "wider" or
"tighter", brake point, throttle), and the caveats. **Both are marked as model estimates** with
their ranges and confidence; within-uncertainty, range-less (`no_range`), extrapolated,
edge-limited, `repaired` (the driver's line bridged over a spin or an off there) or low-confidence
items are flagged, never silently dropped when large. A missing part carries its status and reason
(`busy` when two other laps are still computing). Each corner row carries the coach's own
corner_index label at that lap distance; the map's short name is kept as `map_label` when it
differs.

The data notes tell the model: the ideal lap's gains are about braking, throttle and minimum speed
on your line; the optimal line's gains are about placement; quote gains with their range; treat
flagged items as possibilities to try, never firm advice; read the optimal line's step-shaped
throttle as where full power becomes possible, never as "stab the throttle"; use corner features
for **why** and solved laps for **where and how much**.

A failure in either part never stops the coaching: `/analyze` logs it and coaches without them.
Follow-up questions carry the same summary.

Measured on Fuji WRT 10/14 L11 (DevNotes 12/12/2026, after review fix round 1): the lap's summary
adds about 3.5 k characters (~870 tokens) to the user prompt, the system prompt about 2.0 k (~505
tokens) and the few-shot example about 0.6 k (~150 tokens); gathering takes about 10 s on a warm
cache.

## 4. How it is tested

- [`test_coach_prompt.py`](../backend/tests/test_coach_prompt.py): method + data notes in the
  system prompt, no double-encoded characters (14 had slipped into the prompt once), few-shot
  parsing and switch, message order for the first pass and follow-ups, tyre-model wording.
- [`test_coach_solved.py`](../backend/tests/test_coach_solved.py): headlines rounded with ranges
  and caveats, corners merged and capped, line and input wording, small or uncertain items dropped
  while notable ones are flagged, missing parts keep status and reason, the summary stays compact,
  never raises and is time-bounded, `/analyze` with the flag on, off, with both parts missing and
  with a failing solver.
- Coaching quality itself is judged by reading real answers; there is no automatic score.

## 5. Limits

- The coach is only as good as the local model. Development used a 27B model at Q4 on a 24 GB GPU;
  smaller models coach less well.
- The prompt with the few-shot pair is about 10k tokens; a model with a tight context needs the
  few-shot off.
- Corner features use lateral-G corner segmentation, not the track reference windows.
- The optimal line's per-corner gains (2.0 s in total on Fuji) dwarf the ideal lap's (0.16 s). The
  prompt says they answer different questions; whether the coach over-weights line advice is still
  being watched.
