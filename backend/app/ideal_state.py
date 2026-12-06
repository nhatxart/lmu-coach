"""Ideal lap (design 2026-11-10-ideal-lap-design.md): from a recording to the
smoothed per-lap state arrays the car fit (ideal_car) and the solver
(ideal_solver) work on. Ported from the spike's il_data.py / il_core.lap_state.

Conventions (measured, see 2026-11-10-ideal-lap-strategy.md):
- gx = kinematic longitudinal g, + = speeding up (= -G Force Long, which is
  kinematic: the hill does not appear in it).
- gy = lateral g as recorded; gz = path vertical g (crest -, compression +).
- grade = dh/ds from Pos Y; else the track topography at the lap's Lap Dist;
  else zero (`grade_source` says which).
- v in m/s; throttle and brake in percent; wheels FL, FR, RL, RR.
- Grip Fraction is LOW when the tyre is saturated.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
import io
import json
import contextlib
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np

G = 9.81
GRID_HZ = 50.0          # = tire_model.TIRE_GRID_HZ; files are loaded at this rate
SMOOTH_N = 10           # 0.2 s at 50 Hz: every signal used in a fit
GRADE_N = 25            # 0.5 s: height and speed before the grade is taken
QUALIFY_WITHIN = 1.05   # qualifying lap: lap time <= 1.05 x the file's best
MAX_GROUP_LAPS = 40     # per fit group, the most recent (cost)
REDUCTION_VERSION = 3                # 2: + measured setup (design §14 R6)
# 3: + steer, yaw, signed axle slip, Lap Dist (ideal inputs)
WHEELS = ("FL", "FR", "RL", "RR")

# Per-wheel arrays a State may carry (4 x n each, None when the file lacks them).
WHEEL_KEYS = ("load", "susp", "slip", "fx", "fy", "gf")
SCALAR_KEYS = ("v", "gx", "gy", "gz", "grade", "thr", "brk", "abs", "tc", "yawacc")


class LRU(OrderedDict):
    """A dict that keeps its `maxsize` most recently used entries (review
    minor 4: the reductions are ~8 MB each, and the response and store caches
    grew with every file and lap ever asked for)."""

    def __init__(self, maxsize: int):
        super().__init__()
        self.maxsize = int(maxsize)

    def __getitem__(self, key):
        value = super().__getitem__(key)
        self.move_to_end(key)
        return value

    def get(self, key, default=None):
        return self[key] if key in self else default

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.move_to_end(key)
        while len(self) > self.maxsize:
            self.popitem(last=False)


def smooth(a: np.ndarray, n: int) -> np.ndarray:
    """Moving average over n samples, edge-padded (a plain 'same' convolution
    ramps to 0 at the lap ends)."""
    a = np.asarray(a, dtype=float)
    if n <= 1:
        return a
    h = n // 2
    return np.convolve(np.pad(a, (h, n - 1 - h), mode="edge"), np.ones(n) / n, mode="valid")


@dataclass
class State:
    """One lap's smoothed state on the 50 Hz grid (see module docstring)."""
    lap_number: int
    lap_time_s: float
    v: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    gz: np.ndarray
    grade: np.ndarray
    thr: np.ndarray
    brk: np.ndarray
    abs: np.ndarray
    tc: np.ndarray
    yawacc: np.ndarray
    load: np.ndarray | None = None      # Tire Load (N), Hypercars
    susp: np.ndarray | None = None      # Susp Force (N), every recorder file
    slip: np.ndarray | None = None      # |slip angle| in degrees
    fx: np.ndarray | None = None        # Tire Longitudinal Force (N)
    fy: np.ndarray | None = None        # Tire Lateral Force (N)
    gf: np.ndarray | None = None        # Grip Fraction (LOW = saturated)
    # Ideal inputs (design 2026-11-24-ideal-inputs-1lite): None when the file lacks them.
    steer: np.ndarray | None = None     # Steering Pos, unsmoothed, the recorded unit
    yaw: np.ndarray | None = None       # Yaw Rate (rad/s), smoothed 0.2 s
    alpha: np.ndarray | None = None     # (2, n) signed mean slip angle front, rear (rad), 0.2 s
    ld: np.ndarray | None = None        # game Lap Dist, unwrapped (ideal_solver.unwrap_lap_dist)

    def L(self, source: str) -> np.ndarray:
        """The load source of the file's load model ('load' or 'susp')."""
        return getattr(self, source)

    def __len__(self) -> int:
        return len(self.v)


def _four(lap, name: str) -> np.ndarray | None:
    ks = [f"{name} {w}" for w in WHEELS]
    if not all(k in lap.channels for k in ks):
        return None
    a = np.vstack([np.nan_to_num(np.asarray(lap.channels[k], float)) for k in ks])
    return a if np.nanmax(np.abs(a)) > 1e-9 else None


def _one(lap, name: str, default: float | None = 0.0) -> np.ndarray | None:
    if name not in lap.channels:
        return None if default is None else np.full(len(lap.time_s), default)
    return np.nan_to_num(np.asarray(lap.channels[name], float))


def lap_raw(lap, topo_layout: dict | None = None) -> dict:
    """Unsmoothed per-lap arrays of a telemetry.LapTelemetry (il_data.load_file).
    `s` = distance integrated from Ground Speed (the solver's line coordinate).
    `topo_layout`: the track topography layout, used for the grade only when the
    lap has no Pos Y."""
    t = np.asarray(lap.time_s, float)
    v = _one(lap, "Ground Speed") / 3.6
    thr, brk = _one(lap, "Throttle Pos"), _one(lap, "Brake Pos")
    if len(thr) and np.nanmax(thr) <= 1.5:
        thr = thr * 100
    if len(brk) and np.nanmax(brk) <= 1.5:
        brk = brk * 100
    s = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))])
    d = dict(n=int(lap.lap_number), time=float(lap.lap_time_s), t=t, v=v, s=s,
             gx=-_one(lap, "G Force Long"), gy=_one(lap, "G Force Lat"), gz=_one(lap, "G Force Vert"),
             thr=thr, brk=brk, abs=_one(lap, "ABS"), tc=_one(lap, "TC"),
             steer=_one(lap, "Steering Pos", None),
             yaw=_one(lap, "Yaw Rate", None), yawacc=_one(lap, "Yaw Accel"),
             posy=_one(lap, "Pos Y", None), lapdist=getattr(lap, "lap_dist_raw", None),
             load=_four(lap, "Tire Load"), susp=_four(lap, "Susp Force"), fy=_four(lap, "Tire Lateral Force"),
             fx=_four(lap, "Tire Longitudinal Force"), gf=_four(lap, "Grip Fraction"),
             slip=_four(lap, "Slip Angle"))
    d["grade"], d["grade_source"] = raw_grade(d, topo_layout)
    return d


def raw_grade(raw: dict, topo_layout: dict | None = None) -> tuple[np.ndarray, str]:
    """(dh/ds, source). Pos Y of the lap, else the topography at Lap Dist, else 0."""
    posy = raw.get("posy")
    if posy is not None and np.nanmax(np.abs(posy - posy[0])) > 1e-6:
        g = np.gradient(smooth(posy, GRADE_N), 1 / GRID_HZ) / np.maximum(smooth(raw["v"], GRADE_N), 5)
        return np.clip(g, -0.3, 0.3), "pos_y"
    if topo_layout is not None and raw.get("lapdist") is not None:
        from .track_topography import grade_bank
        g, _ = grade_bank(topo_layout, np.asarray(raw["lapdist"], float))
        return np.clip(np.nan_to_num(g), -0.3, 0.3), "topography"
    return np.zeros(len(raw["v"])), "none"


def lap_state(raw: dict) -> State:
    """Smoothed state of one lap (il_core.lap_state). ABS/TC 0.1 s, the rest 0.2 s;
    throttle and brake are not smoothed (thresholds on them are about the pedal),
    nor is steering. The input channels (steer, yaw, lapdist) are read with
    .get(): raws built before them (tests, synthetic laps) have none."""
    from .ideal_solver import unwrap_lap_dist     # local: ideal_solver imports this module
    n = SMOOTH_N
    wheel = {}
    for k in WHEEL_KEYS:
        a = raw.get(k)
        wheel[k] = None if a is None else np.vstack([smooth(a[i], n) for i in range(4)])
    alpha = None
    if raw.get("slip") is not None:
        sl = np.asarray(raw["slip"], float)                     # signed, radians
        alpha = np.vstack([smooth((sl[0] + sl[1]) / 2, n), smooth((sl[2] + sl[3]) / 2, n)])
    if wheel["slip"] is not None:
        wheel["slip"] = np.degrees(np.abs(wheel["slip"]))       # recorder: radians
    steer, yaw, ld = raw.get("steer"), raw.get("yaw"), raw.get("lapdist")
    return State(lap_number=int(raw["n"]), lap_time_s=float(raw["time"]),
                 v=smooth(raw["v"], n), gx=smooth(raw["gx"], n), gy=smooth(raw["gy"], n),
                 gz=smooth(raw["gz"], n), grade=smooth(raw["grade"], n),
                 thr=np.asarray(raw["thr"], float), brk=np.asarray(raw["brk"], float),
                 abs=smooth(raw["abs"], 5), tc=smooth(raw["tc"], 5), yawacc=smooth(raw["yawacc"], n),
                 steer=None if steer is None else np.asarray(steer, float),
                 yaw=None if yaw is None else smooth(yaw, n),
                 alpha=alpha,
                 ld=None if ld is None else unwrap_lap_dist(ld),
                 **wheel)


def qualifying_laps(laps: list, pit_laps: set[int] | None = None,
                    within: float = QUALIFY_WITHIN) -> list:
    """Design §6.2: complete, real (telemetry.real_lap_flags, as the session
    index), not a pit lap, lap time <= 1.05 x the file's best real lap."""
    from .telemetry import real_lap_flags
    flags = real_lap_flags([l.lap_time_s for l in laps], [l.is_complete for l in laps])
    real = [l for l, f in zip(laps, flags) if f and int(l.lap_number) not in (pit_laps or set())]
    if not real:
        return []
    best = min(l.lap_time_s for l in real)
    return [l for l in real if l.lap_time_s <= best * within]


@dataclass
class FileReduction:
    """What the fit needs from one recording: its qualifying laps as States."""
    file: str
    mtime: float
    size: int
    meta: dict
    track: str
    car_model: str
    car_class: str
    game_version: str
    load_source: str | None          # 'load' | 'susp' | None (no load channel)
    grade_source: str
    laps: list[State] = field(default_factory=list)
    setup: dict | None = None        # measure_setup(): what the setup does (design §14 R6)

    @property
    def has_forces(self) -> bool:
        return bool(self.laps) and all(s.fx is not None and s.fy is not None and s.load is not None
                                       for s in self.laps)

    @property
    def has_grip_fraction(self) -> bool:
        return bool(self.laps) and all(s.gf is not None for s in self.laps)

    @property
    def has_slip(self) -> bool:
        return bool(self.laps) and all(s.slip is not None for s in self.laps)


def file_load_source(states: list[State]) -> str | None:
    """Tire Load when every lap has it, else Susp Force (design §4.1)."""
    if states and all(s.load is not None for s in states):
        return "load"
    if states and all(s.susp is not None for s in states):
        return "susp"
    return None


def reduce_laps(laps: list, path: Path, pit_laps: set[int] | None = None,
                topo_layout: dict | None = None, survey_laps: set[int] | None = None) -> FileReduction:
    """FileReduction from already loaded LapTelemetry (no I/O but stat).
    survey_laps (optimal line spec §3.5): lap numbers left out like pit laps;
    they hug the track edges slowly and say nothing about the car's grip."""
    from .car_identity import identify_car
    meta = dict(laps[0].meta) if laps else {}
    ident = identify_car(meta, laps[0].car_name if laps else "")
    skip = set(pit_laps or set()) | set(survey_laps or set())
    raws = [lap_raw(l, topo_layout) for l in qualifying_laps(laps, skip)]
    states = [lap_state(r) for r in raws]
    st = Path(path).stat()
    srcs = sorted({r["grade_source"] for r in raws})
    return FileReduction(file=Path(path).name, mtime=st.st_mtime, size=st.st_size, meta=meta,
                         track=meta.get("TrackName", ""), car_model=ident.model, car_class=ident.car_class,
                         game_version=ident.game_version, load_source=file_load_source(states),
                         grade_source=",".join(srcs) if srcs else "none", laps=states)


def _ensure_wheel_channels() -> None:
    """Design §6.1: the fit needs two wheel channels the rest of the app does not."""
    from . import telemetry
    for extra in ("Tire Longitudinal Force", "Grip Fraction"):
        if extra not in telemetry.WHEEL_CHANNELS:
            telemetry.WHEEL_CHANNELS.append(extra)


def _topography_stamp(path: Path) -> str:
    """'' for a recording with Pos Y (its grade is its own); else the mtime of
    its track's topography file, which gives its grade ('none' without one)."""
    import duckdb
    from . import track_topography as tt
    try:
        con = duckdb.connect(str(path), read_only=True)
        try:
            tables = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
            if "Pos Y" in tables:
                return ""
            md = dict(con.execute("SELECT key, value FROM metadata").fetchall())
        finally:
            con.close()
        slug = tt.slug_for_track(md.get("TrackName", ""))
        p = tt.topography_path(slug) if slug else None
        return f"topo {p.stat().st_mtime_ns}" if p is not None and p.exists() else "topo none"
    except Exception:
        return "topo ?"


def _cache_key(path: Path, survey_token: str = "") -> str:
    """name, mtime, size, REDUCTION_VERSION and, for files without Pos Y, the
    topography's mtime; plus the file's survey entries when it has any.
    PREVIOUSLY a rebuilt <slug>.topography.json did not refresh the grade of the
    files that take it from there (review minor 6).
    WHY the survey token: a reduction cached before a lap was listed as a
    survey lap would keep it in the fit. Empty for files not on the list, so
    their existing caches stay valid."""
    st = path.stat()
    key = f"{path.name}|{st.st_mtime}|{st.st_size}|{REDUCTION_VERSION}|{_topography_stamp(path)}"
    if survey_token:
        key += f"|survey {survey_token}"
    return hashlib.sha1(key.encode()).hexdigest()[:20]


def _kept_origin(path: Path) -> str | None:
    """KeptFromFile of a kept-lap file (lap_cut), else None."""
    import duckdb
    try:
        con = duckdb.connect(str(path), read_only=True)
        try:
            row = con.execute("SELECT value FROM metadata WHERE key = 'KeptFromFile'").fetchone()
        finally:
            con.close()
        return str(row[0]) if row and row[0] else None
    except Exception:
        return None


def _survey_entries(path: Path, survey: dict) -> tuple[list, str]:
    """[(file name, laps)] of the survey entries that apply to `path`: its own
    and, for a kept lap, its original's (the kept lap keeps its lap number),
    and their cache token ('' when none applies)."""
    if not survey:
        return [], ""
    names = [path.name]
    origin = _kept_origin(path)
    if origin and origin != path.name:
        names.append(origin)
    found = [(n, survey[n]) for n in names if n in survey]
    token = json.dumps([[n, None if v is None else sorted(int(x) for x in v)] for n, v in found])
    return found, (token if found else "")


def _save_npz(red: FileReduction, p: Path) -> None:
    import json
    arrays = {}
    for i, s in enumerate(red.laps):
        for f in fields(State):
            val = getattr(s, f.name)
            if isinstance(val, np.ndarray):
                arrays[f"{i}|{f.name}"] = val
    head = {k: getattr(red, k) for k in ("file", "mtime", "size", "meta", "track", "car_model", "car_class",
                                         "game_version", "load_source", "grade_source", "setup")}
    head["laps"] = [[s.lap_number, s.lap_time_s] for s in red.laps]
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, __head__=np.array(json.dumps(head)), **arrays)
    tmp.replace(p)


def _load_npz(p: Path) -> FileReduction:
    import json
    z = np.load(p, allow_pickle=False)
    head = json.loads(str(z["__head__"]))
    laps = []
    for i, (num, t) in enumerate(head.pop("laps")):
        kw = {f.name: (z[f"{i}|{f.name}"] if f"{i}|{f.name}" in z.files else None)
              for f in fields(State) if f.name not in ("lap_number", "lap_time_s")}
        laps.append(State(lap_number=num, lap_time_s=t, **kw))
    return FileReduction(laps=laps, **head)


RAD2DEG = 57.2958


def _table(con, name: str) -> np.ndarray | None:
    """All rows of a recorder table as floats (value or value1..value4), or None."""
    try:
        rows = np.asarray(con.execute(f'SELECT * FROM "{name}"').fetchall(), float)
    except Exception:
        return None
    if rows.ndim != 2 or len(rows) == 0:
        return None
    return rows[:, -4:] if rows.shape[1] >= 4 else rows[:, :1]


def _align(a: np.ndarray, n: int) -> np.ndarray:
    """Rows of another rate put on n rows by their position in the session."""
    if len(a) == n:
        return a
    x = np.linspace(0, 1, len(a))
    return np.column_stack([np.interp(np.linspace(0, 1, n), x, a[:, i]) for i in range(a.shape[1])])


def measure_setup(path: str | Path) -> dict:
    """Design §14 R6: the recordings carry no setup, so it is measured from what
    it does, per file (as fable_p7_setup.py):
      camber, toe per axle (deg; median |value| on straights: 30-60 m/s, |gx|,
        |gy| < 0.15), hot pressure per axle (kPa; first 20 % of the file
        skipped), ride height per axle (mm) at 30-45 m/s (`rh_mid`) and above
        60 m/s (`rh_fast`), compound (front/rear) and track temperature (metadata).
    A missing channel gives None for its item."""
    import duckdb
    out = {k: None for k in ("camber", "toe", "press", "rh_mid", "rh_fast", "compound", "track_temp")}
    con = duckdb.connect(str(path), read_only=True)
    try:
        gs, gy, gx = (_table(con, t) for t in ("Ground Speed", "G Force Lat", "G Force Long"))
        md = dict(con.execute("SELECT key, value FROM metadata").fetchall())
        if gs is not None and gy is not None and gx is not None:
            v = gs[:, 0] / 3.6
            gy, gx = _align(gy, len(v))[:, 0], _align(gx, len(v))[:, 0]
            st = (v > 30) & (v < 60) & (np.abs(gy) < 0.15) & (np.abs(gx) < 0.15)
            axle = lambda a, m: [float(np.median(a[m][:, idx].mean(1))) for idx in ([0, 1], [2, 3])]  # noqa: E731
            for name, key in (("Camber", "camber"), ("Toe", "toe")):
                a = _table(con, name)
                if a is not None and a.shape[1] == 4 and st.sum() > 50:
                    out[key] = axle(np.abs(_align(a, len(v))) * RAD2DEG, st)
            rh = _table(con, "Ride Height")
            if rh is not None and rh.shape[1] == 4:
                rh = _align(rh, len(v)) * 1000
                if (st & (v < 45)).sum() > 50:
                    out["rh_mid"] = axle(rh, st & (v < 45))
                fast = (v > 60) & (np.abs(gy) < 0.15) & (np.abs(gx) < 0.15)
                if fast.sum() > 100:
                    out["rh_fast"] = axle(rh, fast)
        pr = _table(con, "TyresPressure")
        if pr is not None and pr.shape[1] == 4:
            pr = pr[(pr > 50).all(1)]
            pr = pr[len(pr) // 5:]                     # skip the out-lap warm-up
            if len(pr):
                out["press"] = [float(np.median(pr[:, idx].mean(1))) for idx in ([0, 1], [2, 3])]
        if md.get("TyreCompoundFront") or md.get("TyreCompoundRear"):
            out["compound"] = f"{md.get('TyreCompoundFront', '?')}/{md.get('TyreCompoundRear', '?')}"
        try:
            out["track_temp"] = float(md["TrackTempC"]) if md.get("TrackTempC") not in (None, "") else None
        except ValueError:
            pass
    finally:
        con.close()
    return out


def setup_fingerprint(path, laps, load_model, measured: dict | None = None) -> dict:
    """Design §14 R6/R8: the file's setup fingerprint = measure_setup(path) (or
    `measured`, already taken) plus the shares of its load model (§4.1):
      aero_f = sum_front a_i c0_i / sum a_i c0_i,
      lltd_f = sum_front (|c_i| + |e_i|) c0_i / sum (...) (springs / ARB balance,
               in the load source's units), stat_f = static front share.
    `laps` is not needed (kept for the design's interface)."""
    fp = dict(measured if measured is not None else (measure_setup(path) if path is not None else {}))
    if load_model is not None:
        c0, coef = np.asarray(load_model.static, float), np.asarray(load_model.coef, float)
        aero = coef[:, 0] * c0
        lat = (np.abs(coef[:, 2]) + np.abs(coef[:, 4])) * c0
        share = lambda a: float(a[:2].sum() / a.sum()) if abs(a.sum()) > 1e-12 else None  # noqa: E731
        fp.update(aero_f=share(aero), lltd_f=share(lat), stat_f=share(c0))
    return fp


def load_reduction(path: str | Path, cache_dir: str | Path | None = None,
                   survey: dict | None = None) -> FileReduction:
    """Load a recording at 50 Hz and reduce it to its qualifying laps.
    With `cache_dir`, the reduction is kept as <sha>.npz keyed by file name,
    mtime, size and REDUCTION_VERSION (a first load takes minutes).
    survey: the survey list (track_corridor.load_survey); None reads the
    default data/track_reference/survey_laps.json. Its laps of this file are
    not qualifying laps (spec §3.5): every car fit and input map reads the
    reduction, so this is the one place that leaves them out."""
    path = Path(path)
    if survey is None:
        from .track_corridor import load_survey
        survey = load_survey()
    entries, token = _survey_entries(path, survey)
    cp = None
    if cache_dir is not None:
        cp = Path(cache_dir) / f"{_cache_key(path, token)}.npz"
        if cp.exists():
            return _load_npz(cp)
    _ensure_wheel_channels()
    from .telemetry import load_telemetry_file
    from . import track_topography as tt
    with contextlib.redirect_stdout(io.StringIO()):
        laps = load_telemetry_file(path, grid_hz=GRID_HZ)
    pit = tt._read_pit_laps(path)
    layout = None
    if laps and "Pos Y" not in laps[0].channels:
        # PREVIOUSLY laps[0] picked the layout, and the first lap is often a
        # partial out-lap whose Lap Dist span matches no layout. Fix: a complete
        # lap's length (design §13 R4).
        whole = [l for l in laps if l.is_complete] or laps
        got = tt.load_topography(whole[0].track_name, tt._lap_length_m(whole[0]))
        layout = got[1] if got else None
    from .track_corridor import is_survey
    sub = dict(entries)
    survey_laps = {int(l.lap_number) for l in laps if any(is_survey(n, l.lap_number, sub) for n in sub)}
    red = reduce_laps(laps, path, pit, layout, survey_laps)
    red.setup = measure_setup(path)
    if cp is not None:
        cp.parent.mkdir(parents=True, exist_ok=True)
        _save_npz(red, cp)
    return red
