"""Browser smoke tests of index.html (chase view): a real backend in a
subprocess, on synthetic sessions, driven by headless Chromium.

Skips cleanly when Playwright, uvicorn or the Chromium build are missing, so
the plain backend command (no --with playwright) still passes.
"""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))        # synthetic_track / synthetic_session
sys.path.insert(0, str(HERE))               # serve_for_ui (file names)

from serve_for_ui import (CMP_A, CMP_B, CMP_HYPER, CMP_KEPT, CMP_LAYOUT, CMP_NOLD,  # noqa: E402
                          CMP_V1, CMP_WAVE, FUJI_A, FUJI_B, FUJI_OTHER, HILLY, KEEP_NATIVE, KEEP_ORIG,
                          LEGACY, LIMITS, PARTIAL, SLIP)
from serve_for_ui import (IDEAL_INP_NOTHR, IDEAL_INP_NULL, IDEAL_LOW, IDEAL_OK, IDEAL_REFUSED,  # noqa: E402
                          IDEAL_SLOW)

# SwiftShader: software WebGL, so the chase view renders without a GPU.
# Verified with Chromium 156 headless (Playwright 1.5x) on Windows 11.
CHROMIUM_ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _write_compare_files(sessions: Path, kept: Path | None, gps_ref=None) -> None:
    """The lap-comparison fixtures (serve_for_ui.CMP_*), all on the
    Synthetic Hill Ring. CMP_KEPT goes to the reference-laps folder.
    gps_ref (only with kept=None): where CMP_A / CMP_B's GPS sits."""
    from synthetic_track import write_hilly_session

    g = {"gps_ref": gps_ref} if gps_ref else {}
    write_hilly_session(sessions / CMP_A, vehicle_class="LMGT3", lap_offsets=(0.0, 1.0, -1.0), **g)
    write_hilly_session(sessions / CMP_B, vehicle_class="LMGT3", lap_offsets=(2.0, 2.0), speed_scale=0.97, **g)
    if kept is None:
        return
    write_hilly_session(kept / CMP_KEPT, vehicle_class="LMGT3", lap_offsets=(2.0, 2.0), speed_scale=0.97)
    write_hilly_session(sessions / CMP_HYPER, vehicle_class="Hypercar")
    write_hilly_session(sessions / CMP_LAYOUT, vehicle_class="LMGT3", lap_dist_scale=0.9)
    write_hilly_session(sessions / CMP_V1, vehicle_class="LMGT3", with_gps=False)
    # offered (its layout is unknown without Lap Dist), so slower than CMP_B
    # to keep "Best other file" on CMP_B / CMP_KEPT
    write_hilly_session(sessions / CMP_NOLD, vehicle_class="LMGT3", with_lap_dist=False, speed_scale=0.96)
    # slower than CMP_B, so it is never "Best other file"; its speed varies
    # along the lap, so the delta to it both rises and falls
    write_hilly_session(sessions / CMP_WAVE, vehicle_class="LMGT3", lap_offsets=(0.5, 0.5),
                        speed_scale=0.95, speed_wave=0.1)
    # a catalog track (see serve_for_ui.FUJI_A); its frame is sources/fuji.json
    write_hilly_session(sessions / FUJI_A, vehicle_class="LMGT3", lap_offsets=(0.0, 1.0, -1.0),
                        track_name="Fuji Speedway", cross_offset_ticks=-4)
    write_hilly_session(sessions / FUJI_B, vehicle_class="LMGT3", lap_offsets=(2.0, 2.0),
                        speed_scale=0.97, track_name="Fuji Speedway")
    # another car model of the same class, slower than FUJI_B: never "Best
    # other file", always "Best other car" from FUJI_A or FUJI_B
    write_hilly_session(sessions / FUJI_OTHER, vehicle_class="LMGT3", vehicle_model="Synthetic Car Two LMGT3",
                        lap_offsets=(1.0, 1.0), speed_scale=0.95, track_name="Fuji Speedway")


def _start(sessions: Path, ref: Path, kept: Path | None = None, env: dict | None = None):
    port = _free_port()
    args = [sys.executable, str(HERE / "serve_for_ui.py"), str(sessions), str(port), str(ref)]
    if kept is not None:
        args.append(str(kept))
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env={**os.environ, **env} if env else None)
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 60
    while True:
        try:
            with urllib.request.urlopen(base + "/health", timeout=1) as r:
                if r.status == 200:
                    break
        except OSError:
            pass
        if proc.poll() is not None or time.time() > deadline:
            out = proc.stdout.read().decode(errors="replace") if proc.poll() is not None else ""
            proc.kill()
            pytest.fail(f"backend did not start: {out[-2000:]}")
        time.sleep(0.3)
    return proc, base


def _stop(proc):
    proc.kill()
    proc.wait(timeout=10)


@pytest.fixture(scope="session")
def server(tmp_path_factory):
    pytest.importorskip("uvicorn")
    from synthetic_track import GPS_REF_LAT, GPS_REF_LON, write_hilly_session

    root = tmp_path_factory.mktemp("ui")
    sessions, ref, kept = root / "sessions", root / "ref", root / "kept"
    sessions.mkdir()
    ref.mkdir()        # no built topography, so the legacy file is flat
    kept.mkdir()
    # The generator's GPS reference as the track's fixed origin, so every
    # fixture file shares one frame like a catalog track (track_origin). A
    # centre alone builds no topography.
    (ref / "sources").mkdir()
    (ref / "sources" / "synthetic_hill_ring.json").write_text(
        json.dumps({"center": [GPS_REF_LAT, GPS_REF_LON]}), encoding="utf-8")
    # the catalog slug of "Fuji Speedway" (FUJI_A / FUJI_B), same centre
    (ref / "sources" / "fuji.json").write_text(
        json.dumps({"center": [GPS_REF_LAT, GPS_REF_LON]}), encoding="utf-8")
    write_hilly_session(sessions / HILLY, with_pose=True)
    write_hilly_session(sessions / LEGACY, with_pose=False)
    write_hilly_session(sessions / LIMITS, with_pose=True, track_edge_m=5.5)
    write_hilly_session(sessions / SLIP, with_pose=True, slip_angles=True)
    write_hilly_session(sessions / PARTIAL, with_pose=True, trailing_partial_m=300)
    _write_compare_files(sessions, kept)

    proc, base = _start(sessions, ref, kept)
    yield base
    _stop(proc)


@pytest.fixture(scope="session")
def server_no_origin(tmp_path_factory):
    """CMP_A and CMP_B with an EMPTY track reference dir and their GPS far
    from LMU's reference point (track_reference.LMU_GPS_REF): no origin in
    their GPS frame, so each file is projected around its own centre
    (coordinate_origin kind "file") and a comparison has no shared frame.
    (Near LMU's reference, every recording shares that frame.)"""
    pytest.importorskip("uvicorn")
    root = tmp_path_factory.mktemp("ui_no_origin")
    sessions, ref = root / "sessions", root / "ref"
    sessions.mkdir()
    ref.mkdir()
    _write_compare_files(sessions, None, gps_ref=(10.0, 20.0))
    proc, base = _start(sessions, ref)
    yield base
    _stop(proc)




@pytest.fixture(scope="session")
def ideal_server(tmp_path_factory):
    """The ideal-lap UI (test_ideal_lap.py): IDEAL_OK / IDEAL_LOW / IDEAL_REFUSED /
    IDEAL_SLOW (laps 0-2, slip angles, speed varying along the lap) and CMP_B
    (a second file for an ordinary ghost), served with UI_IDEAL_FAKE=1 (a fake
    ideal-lap store with a known car per file, serve_for_ui)."""
    pytest.importorskip("uvicorn")
    from synthetic_track import GPS_REF_LAT, GPS_REF_LON, write_hilly_session

    root = tmp_path_factory.mktemp("ui_ideal")
    sessions, ref = root / "sessions", root / "ref"
    (ref / "sources").mkdir(parents=True)
    sessions.mkdir()
    (ref / "sources" / "synthetic_hill_ring.json").write_text(
        json.dumps({"center": [GPS_REF_LAT, GPS_REF_LON]}), encoding="utf-8")
    for f in (IDEAL_OK, IDEAL_LOW, IDEAL_REFUSED, IDEAL_SLOW, IDEAL_INP_NOTHR, IDEAL_INP_NULL):
        # speed_scale 0.6: a realistic car (serve_for_ui) is faster than this
        # driver, so the ideal lap gains time (at 1.0 it gained nothing)
        write_hilly_session(sessions / f, vehicle_class="LMGT3", lap_offsets=(0.0, 1.0, -1.0),
                            slip_angles=True, speed_wave=0.15, speed_scale=0.6)
    write_hilly_session(sessions / CMP_B, vehicle_class="LMGT3", lap_offsets=(2.0, 2.0), speed_scale=0.58)
    proc, base = _start(sessions, ref, env={"UI_IDEAL_FAKE": "1"})
    yield base
    _stop(proc)


@pytest.fixture
def keep_server(tmp_path):
    """A backend of its own per test, on WRITABLE tmp folders (keeping laps
    writes into kept/, a delete removes a file from sessions/): KEEP_ORIG (a
    recorder file, laps 0-2) and KEEP_NATIVE (the same without RecordedBy, as
    an LMU export). Never the shared `server` folders, never the repo's data/."""
    pytest.importorskip("uvicorn")
    import duckdb
    from synthetic_track import GPS_REF_LAT, GPS_REF_LON, write_hilly_session

    sessions, ref, kept = tmp_path / "sessions", tmp_path / "ref", tmp_path / "kept"
    for d in (sessions, ref / "sources", kept):
        d.mkdir(parents=True)
    (ref / "sources" / "synthetic_hill_ring.json").write_text(
        json.dumps({"center": [GPS_REF_LAT, GPS_REF_LON]}), encoding="utf-8")
    write_hilly_session(sessions / KEEP_ORIG, vehicle_class="LMGT3")
    native = write_hilly_session(sessions / KEEP_NATIVE, vehicle_class="LMGT3")
    con = duckdb.connect(str(native))
    con.execute("DELETE FROM metadata WHERE key = 'RecordedBy'")
    con.close()
    proc, base = _start(sessions, ref, kept)

    class K:
        pass
    k = K()
    k.base, k.sessions, k.kept = base, sessions, kept

    def keep(laps):
        """POST /keep as the UI does (for tests that need a kept lap first)."""
        req = urllib.request.Request(
            f"{base}/sessions/sessions/{urllib.request.quote(KEEP_ORIG)}/keep",
            data=json.dumps({"laps": laps}).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())
    k.keep = keep
    yield k
    _stop(proc)


@pytest.fixture(scope="session")
def browser():
    sync_api = pytest.importorskip("playwright.sync_api")
    pw = sync_api.sync_playwright().start()
    try:
        b = pw.chromium.launch(args=CHROMIUM_ARGS)
    except Exception as e:          # Chromium not installed (playwright install chromium)
        pw.stop()
        pytest.skip(f"Chromium unavailable: {e}")
    yield b
    b.close()
    pw.stop()


@pytest.fixture
def page(browser):
    """A fresh context per test (clean localStorage); console errors and
    uncaught exceptions are collected in page.errors."""
    ctx = browser.new_context(viewport={"width": 1600, "height": 1000})
    p = ctx.new_page()
    p.errors = []

    def on_console(m):
        # The page probes the host agent (recorder_control, :8420), which
        # is not running here; that refused connection is expected.
        if m.type == "error" and ":8420" not in (m.location or {}).get("url", ""):
            p.errors.append(m.text)
    p.on("console", on_console)
    p.on("pageerror", lambda e: p.errors.append(str(e)))
    yield p
    ctx.close()


@pytest.fixture
def shot_dir():
    """UI_SHOT_DIR=<dir> keeps screenshots for a human to look at."""
    d = os.environ.get("UI_SHOT_DIR")
    return Path(d) if d else None
