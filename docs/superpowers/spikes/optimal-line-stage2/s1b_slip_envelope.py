"""S1b: the slip angles and body slip a car has shown (|alpha| per axle, |beta|), v > 25 m/s, on track.
Usage: uv run --no-project --with duckdb --with numpy python s1b_slip_envelope.py <file.duckdb> ..."""
import sys
import duckdb
import numpy as np

for f in sys.argv[1:]:
    c = duckdb.connect(f, read_only=True)
    q = lambda t, cols="value": np.asarray(c.execute(f'select {cols} from "{t}"').fetchall(), float)  # noqa: E731
    sl = np.degrees(np.abs(q("Slip Angle", "value1, value2, value3, value4")))
    v = q("Ground Speed")[:, 0] / 3.6
    vx, vy = -q("Local Vel Z")[:, 0], q("Local Vel X")[:, 0]
    su = q("Surface Type", "value1, value2, value3, value4")
    n = min(len(sl), len(v), len(vx), len(su))
    m = (v[:n] > 25) & np.all(su[:n] <= 1, axis=1)
    fr, re = sl[:n][m, :2].mean(1), sl[:n][m, 2:].mean(1)
    be = np.degrees(np.abs(np.arctan2(vy[:n], vx[:n])))[m]
    p = lambda x: "/".join(f"{y:.2f}" for y in np.percentile(x, [50, 99, 99.5, 99.9]))  # noqa: E731
    print(f"{f.split(chr(92))[-1][:70]}: |alpha_f| {p(fr)}  |alpha_r| {p(re)}  |beta| {p(be)}  (p50/p99/p99.5/p99.9 deg)")
