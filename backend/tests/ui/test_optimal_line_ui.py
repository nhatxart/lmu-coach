"""Optimal line in the Compare tab (design 2026-12-04-optimal-line-design.md
§9, R7, R8 D3, R10; plan Task 10): the "Optimal line" button next to "Ideal
lap" draws the corridor edges (solid where measured, dashed where only
driven / unknown, the driven-width limit of R10 marked apart), the optimal
line and a ghost on its clock, its speed on the Speed trace, and a card with
the headline (a range, or "did not converge; no range"), the public
reference (% and band, with a visible warning when the estimate beats the
public best or is not grounded), the model, confidence, notes and a
per-corner table. not_computed shows the command; insufficient_data the
reason. The map's "Track edges" toggle works on a corridor-only payload.

The /optimal-line responses are FAKE (page.route), built from the real
/trackmap of CMP_A lap 1 on the shared `server` fixture: the endpoint itself
is covered by tests/test_optimal_line_api.py; here only the UI is tested.
"""

import copy
import json
import math
import urllib.request
from urllib.parse import quote

import pytest

pytest.importorskip("playwright.sync_api")

from serve_for_ui import CMP_A

LOADED = "() => S.mapData && document.getElementById('map-overlay').classList.contains('hidden')"
OPT_COL = "#E879F9"
HAS_OPT = "() => CMP.ghosts.some(g => g.optimal)"
CMD = 'backend\\tools\\OPTIMAL_LINE.ps1 --file "' + CMP_A + '"'
STEP_NOTE = ("Inputs on the optimal line: ... The throttle here is step-shaped (the absolute map, no delta form: "
             "there is no driven lap on this line), not an instruction to stab the throttle.")
_TM = {}


def _trackmap(base):
    if base not in _TM:
        url = f"{base}/sessions/sessions/{quote(CMP_A)}/trackmap?lap_number=1"
        with urllib.request.urlopen(url, timeout=60) as r:
            _TM[base] = json.loads(r.read())
    return _TM[base]


def _corridor(tm):
    """Edges 6 m either side of lap 1's line. Left: measured (src 2) on the
    first third, driven only (1) on the second, limited to the driven width
    (4, bound 4 m) on the last. Right: measured with kerb (3) everywhere."""
    dl = tm["driven_line"]
    n = len(dl["x"])
    idx = list(range(0, n, 2))
    L, R, LB, RB, C, ls, rs = [], [], [], [], [], [], []
    for k, i in enumerate(idx):
        h = dl["heading"][i]
        rx, rz = -math.sin(h), math.cos(h)          # right of travel (CMP attach)
        x, z = dl["x"][i], dl["z"][i]
        third = 3 * k // len(idx)
        src_l = (2, 1, 4)[third]
        L.append([round(x - 6 * rx, 2), round(z - 6 * rz, 2)])
        R.append([round(x + 6 * rx, 2), round(z + 6 * rz, 2)])
        bl = 4.0 if src_l == 4 else 6.0
        LB.append([round(x - bl * rx, 2), round(z - bl * rz, 2)])
        RB.append(R[-1])
        C.append([round(x, 2), round(z, 2)])
        ls.append(src_l)
        rs.append(3)
    m = len(idx)
    return {"left": L, "right": R, "left_bound": LB, "right_bound": RB, "centre": C,
            "left_known": [s >= 2 for s in ls], "right_known": [True] * m, "left_src": ls, "right_src": rs,
            "s": [round(float(dl["lap_dist"][i]), 2) for i in idx], "length_m": tm.get("lap_len_m") or 1200.0,
            "coverage": {"both": 0.67, "left_only": 0.0, "right_only": 0.33, "none": 0.0}, "built": "t0"}


def _line(tm):
    """The optimal line: lap 1's line moved up to 1.5 m sideways, 3 % quicker."""
    dl = tm["driven_line"]
    n = len(dl["x"])
    x, z, nn, v, t = [], [], [], [], []
    t0 = dl["t"][0]
    for i in range(n):
        h = dl["heading"][i]
        off = 1.5 * math.sin(2 * math.pi * i / n)
        x.append(round(dl["x"][i] - off * math.sin(h), 2))
        z.append(round(dl["z"][i] + off * math.cos(h), 2))
        nn.append(round(off, 3))
        v.append(round(float(dl["speed"][i]) * 1.03, 2))
        t.append(round((dl["t"][i] - t0) * 0.97 + i * 1e-4, 3))
    return {"x": x, "z": z, "s": list(dl["lap_dist"]), "lap_dist": [round(float(s), 2) for s in dl["lap_dist"]],
            "n": nn, "v_kmh": v, "t": t, "binding": ["front"] * n}


def _corner(n, name, s0, s1, turn, gain, spread, **kw):
    pt = lambda s, nn: {"s": s, "n": nn}  # noqa: E731
    row = {"n": n, "name": name, "s0": s0, "s1": s1, "turn": turn, "gain_s": gain,
           "gain_range_s": None if spread is None else [round(gain - spread / 2, 4), round(gain + spread / 2, 4)],
           "spread_s": spread, "within_uncertainty": None if spread is None else gain < spread,
           "vmin_you_kmh": 98.4, "vmin_opt_kmh": 103.1,
           "turn_in": {"you": pt(s0 + 10, -2.0), "opt": pt(s0 + 8, -3.2)},       # left turn: 1.2 m tighter
           "apex": {"you": pt((s0 + s1) / 2, 1.0), "opt": pt((s0 + s1) / 2 + 4, 1.0)},
           "exit": {"you": pt(s1 - 10, 2.0), "opt": pt(s1 - 12, 4.5)},          # 2.5 m wider
           "apex_shift_m": 4.0, "edge_limited": False, "extrapolated": False}
    row.update(kw)
    return row


def _inputs():
    pair = lambda a, b: {"you": a, "ideal": b, "delta": None if a is None or b is None else b - a}  # noqa: E731
    empty = {"brake_point_m": None, "brake_peak_pct": None, "release_m": None, "throttle_on": None,
             "full_throttle": None, "corner_throttle_pct": None, "corrections": None, "lines": []}
    r1 = dict(empty, n=1, name="T1", brake_point_m=pair(380.0, 392.0),
              throttle_on={"you_m": 470.0, "ideal_m": 462.0, "delta_m": -8.0, "delta_s": -0.2},
              full_throttle={"you_m": 520.0, "ideal_m": 505.0, "delta_m": -15.0, "delta_s": -0.3})
    r2 = dict(empty, n=2, name="T3")
    return {"status": "ok", "reason": None, "maps": None, "reproduce": {"checked": True, "refused": {}},
            "trace": None, "corners": [r1, r2], "car_class": "LMGT3", "lap_dist_frame": "corridor",
            "note": STEP_NOTE}


def payload(tm, kind="ok"):
    """A fake /optimal-line response of `kind` for CMP_A lap 1."""
    base = {"status": "ok", "reason": None, "command": None, "file": CMP_A, "lap_number": 1,
            "lap_time_s": 50.0, "track": "Synthetic Hill Ring", "frame": {"rms_m": 0.05},
            "corridor": _corridor(tm), "line": None, "driven": None, "optimal": None, "corners": None,
            "inputs": None, "public": None, "public_check": None, "t_est_s": None, "t_est_ideal_s": None,
            "limits": None, "v_t1": None, "cache": None, "confidence": None, "notes": []}
    if kind == "not_computed":
        return dict(base, status="not_computed", command=CMD,
                    reason="the optimal line of this recording is not computed (or its cache is stale)")
    if kind == "not_computed_nocmd":
        return dict(base, status="not_computed", command=None,
                    reason="the optimal line of this recording is not computed; the file name cannot be quoted")
    if kind == "insufficient":
        return dict(base, status="insufficient_data", corridor=None,
                    reason="no corridor for Synthetic Hill Ring (1200 m): run BUILD_TRACK_REFERENCE.ps1 --corridor-only")
    ok = dict(base, line=_line(tm), lap_dist_scale=1.0, driven={"time_model_s": 49.8},
              optimal={"time_model_s": 48.566, "line_gain_s": 1.234, "line_gain_range_s": [1.05, 1.4],
                       "within_uncertainty": False, "converged": True, "deterministic": True, "model": "stage2"},
              corners=[_corner(1, "T1", 400.0, 600.0, "left", 0.62, 0.08),
                       _corner(2, "T3", 1000.0, 1200.0, "left", 0.05, 0.11, edge_limited=True, extrapolated=True)],
              inputs=_inputs(), t_est_s=48.766, t_est_ideal_s=48.2,
              public={"reference_s": 47.9, "kind": "car", "tab": "t", "car": "Synthetic Car", "patch": "1.4",
                      "patch_match": True, "pct_driven": 104.38, "pct_estimate": 101.81,
                      "band_driven": "Midpack", "band_estimate": "Fast", "sheet_updated": None},
              public_check="ok", confidence="medium",
              notes=["t_est_ideal_s is an estimate: the ideal lap's gain and the line gain come from different "
                     "settings of the same model"])
    if kind == "ok":
        return ok
    if kind == "faster":
        o = copy.deepcopy(ok)
        o["public"].update(reference_s=49.5, pct_estimate=98.52, band_estimate="Alien")
        o["public_check"] = "faster_than_public_best"
        o["confidence"] = "low"
        o["notes"].append("the optimal line beats the public best for this car: almost surely a model error")
        return o
    if kind == "ungrounded":
        o = copy.deepcopy(ok)
        o["public"], o["public_check"] = None, None
        o["notes"].append("no public reference for this car and layout: the result is not grounded")
        return o
    if kind == "unconverged":
        o = copy.deepcopy(ok)
        o["optimal"].update(converged=False, line_gain_range_s=None)
        o["notes"].append("the optimal line did not converge; no range")
        return o
    if kind == "uncertain":
        o = copy.deepcopy(ok)
        o["optimal"].update(line_gain_s=0.12, line_gain_range_s=[0.05, 0.2], within_uncertainty=True)
        return o
    raise ValueError(kind)


def _serve(page, tm, kind):
    calls = []

    def handle(route):
        calls.append(route.request.url)
        route.fulfill(status=200, content_type="application/json", body=json.dumps(payload(tm, kind)))
    page.route("**/optimal-line?*", handle)
    return calls


def _open(page, base, compare=True):
    page.goto(base + "/")
    page.locator(f'.session-item[title="{CMP_A}"]').click()
    page.wait_for_function(f"() => S.file === {CMP_A!r} && ({LOADED})()")
    if page.evaluate("S.lap") != 1:
        page.locator('.lap-chip[data-lap="1"]').click()
        page.wait_for_function(f"() => S.lap === 1 && ({LOADED})()")
    if compare:
        page.locator("#tab-compare").click()
        page.wait_for_function("() => document.querySelectorAll('#cmp-file option').length > 0")


def _add(page):
    page.locator("#cmp-opt-btn").click()
    page.wait_for_function(HAS_OPT, timeout=30000)


def _txt(page, sel):
    return page.inner_text(sel).replace("−", "-")


def test_button_draws_corridor_line_ghost_and_speed(page, server):
    tm = _trackmap(server)
    _serve(page, tm, "ok")
    _open(page, server)
    btn = page.locator("#cmp-opt-btn")
    assert btn.is_visible() and btn.inner_text().strip() == "Optimal line"
    # next to the ideal lap's button
    assert page.evaluate("document.getElementById('cmp-opt-btn').parentElement === "
                         "document.getElementById('cmp-ideal-btn').parentElement")
    _add(page)
    page.evaluate("drawMap()")
    o = page.evaluate("CMP._optimal()")
    d = payload(tm, "ok")
    # corridor: left = 1/3 measured (solid), 1/3 driven only (dashed), 1/3
    # limited to the driven width (its own style); right all measured (kerb)
    e = o["edges"]
    m = len(d["corridor"]["left"])
    assert e["right"]["solid"] == m - 1 and e["right"]["dashed"] == 0 and e["right"]["limited"] == 0
    assert e["left"]["solid"] > 0.25 * m and e["left"]["dashed"] > 0.25 * m and e["left"]["limited"] > 0.25 * m
    assert e["left"]["solid"] + e["left"]["dashed"] + e["left"]["limited"] == m - 1
    assert o["corridor"] is True and o["line"] == len(d["line"]["x"])
    assert o["col"].upper() == OPT_COL
    # the ghost: the optimal line's own points and clock
    g = page.evaluate("(() => { const g = CMP.ghosts.find(g => g.optimal); return {col: g.col, n: g.L.n, "
                      "lapTime: g.lapTime, x0: g.L.x[5]}; })()")
    assert g["col"].upper() == OPT_COL and g["n"] == len(d["line"]["x"])
    assert g["x0"] == pytest.approx(d["line"]["x"][5])
    assert g["lapTime"] == pytest.approx(d["optimal"]["time_model_s"], abs=1e-3)
    # it moves with the playhead
    p1 = page.evaluate("(() => { setScrub(200); onScrub('200'); const p = CMP.ghostPose(CMP.ghosts.find(g => g.optimal)); return [p.x, p.z]; })()")
    p2 = page.evaluate("(() => { setScrub(600); onScrub('600'); const p = CMP.ghostPose(CMP.ghosts.find(g => g.optimal)); return [p.x, p.z]; })()")
    assert math.hypot(p1[0] - p2[0], p1[1] - p2[1]) > 50
    # the list names it, outside the four ghost slots
    row = page.locator('#cmp-list .cmp-row[data-optimal="1"]')
    assert row.count() == 1 and "Optimal" in row.inner_text()
    assert row.locator("button").get_attribute("aria-label") == "Remove the optimal line"
    # its speed on the Speed trace, over your lap distance
    page.evaluate("CMP.onPlayhead()")
    spd = page.evaluate("CMP._plotted('cmp-spd')")
    s = [x for x in spd["series"] if x["col"].upper() == OPT_COL]
    assert len(s) == 1 and s[0]["v"] == pytest.approx(d["line"]["v_kmh"], abs=0.01)
    assert s[0]["x"][0] == pytest.approx(d["line"]["lap_dist"][0], abs=1.0)
    assert page.errors == []


def test_card_headline_public_model_confidence_and_corners(page, server, shot_dir):
    tm = _trackmap(server)
    _serve(page, tm, "ok")
    _open(page, server)
    _add(page)
    head = _txt(page, "#opt-head")
    assert "On the optimal line this car is" in head and "1.23 s faster than on your line" in head
    assert "under the same model" in head
    card = _txt(page, "#cmp-optimal")
    assert "1.05" in card and "1.40" in card                       # the range
    # estimate vs the public reference: % and band
    pub = _txt(page, "#opt-public")
    assert "101.81 %" in pub and "Fast" in pub and "0:47.900" in pub and "public best for this car" in pub
    assert "104.38 %" in pub and "Midpack" in pub
    assert page.locator("#cmp-optimal .ideal-notes li.warn").count() == 0
    # the model and confidence
    assert "stage2" in _txt(page, "#opt-model")
    assert page.locator("#opt-conf").get_attribute("data-conf") == "medium"
    assert "different settings of the same model" in card
    # per corner
    rows = page.locator("#opt-table tbody tr[data-kind='corner']")
    assert rows.count() == 2
    r1 = rows.nth(0).inner_text().replace("−", "-") + page.locator("#opt-table tbody tr.ideal-detail").nth(0).inner_text()
    assert "T1" in r1 and "0.62" in r1 and "0.58" in r1 and "0.66" in r1     # gain and its range
    assert "1.2 m tighter" in r1 and "2.5 m wider" in r1 and "4 m later" in r1
    assert "98" in r1 and "103" in r1 and "km/h" in r1
    # T3: within the corner's spread, edge-limited, extrapolated: shown with flags
    r3 = rows.nth(1).inner_text() + page.locator("#opt-table tbody tr.ideal-detail").nth(1).inner_text()
    assert "within uncertainty" in r3.lower() and "edge" in r3.lower() and "extrapolated" in r3.lower()
    # inputs on the optimal line next to yours, with the block's note
    assert "Brake point" in r1 and "12 m later" in r1
    assert "Throttle on" in r1 and "8 m earlier" in r1 and "Full throttle" in r1
    assert "step-shaped" in _txt(page, "#opt-inputs-note")
    # the zoom button: the corner on every trace
    b = page.locator("#opt-table tbody tr[data-kind='corner'] button").first
    b.click()
    v = page.evaluate("CMP.view")
    assert v["s0"] <= 400 and v["s1"] >= 600 and v["s1"] - v["s0"] < 400
    page.evaluate("CMP.setView(0, 1e9)")
    page.wait_for_timeout(150)
    if shot_dir:
        page.locator("#cmp-optimal").screenshot(path=str(shot_dir / "optimal-card.png"))
        page.locator("#map-canvas").screenshot(path=str(shot_dir / "optimal-map.png"))
    assert page.errors == []


@pytest.mark.parametrize("width", ["min", "default", "max"])
def test_table_fits_the_docked_panel(page, server, width, shot_dir):
    tm = _trackmap(server)
    _serve(page, tm, "ok")
    page.set_viewport_size({"width": 1680, "height": 1050})
    _open(page, server)
    page.evaluate("PanelSize.reset()")
    if width == "min":
        page.evaluate("PanelSize.setWidth(0, false)")
    elif width == "max":
        page.evaluate("PanelSize.setWidth(5000, false)")
    _add(page)
    page.wait_for_timeout(200)
    m = page.evaluate("""(() => { const w = document.querySelector('#cmp-optimal .ideal-tbl-wrap'),
        t = document.getElementById('opt-table'), card = document.getElementById('cmp-optimal');
        const over = [...card.querySelectorAll('.opt-flag, td, th')].filter(e =>
            e.getBoundingClientRect().right > card.getBoundingClientRect().right + 1).length;
        return {ww: w.clientWidth, sw: w.scrollWidth, tw: t.getBoundingClientRect().width, over}; })()""")
    assert m["sw"] <= m["ww"] + 1 and m["tw"] <= m["ww"] + 1 and m["over"] == 0, m
    if shot_dir:
        page.screenshot(path=str(shot_dir / f"optimal-page-{width}.png"))
    assert page.errors == []


@pytest.mark.parametrize("kind,want", [
    ("faster", "beats the public best"),
    ("ungrounded", "not grounded"),
])
def test_public_warnings_are_visible(page, server, kind, want):
    tm = _trackmap(server)
    _serve(page, tm, kind)
    _open(page, server)
    _add(page)
    warn = page.locator("#cmp-optimal .ideal-notes li.warn")
    hits = [w for w in warn.all() if want in w.inner_text()]
    assert len(hits) == 1 and hits[0].is_visible()
    if kind == "faster":
        assert "98.52 %" in _txt(page, "#opt-public")
        assert page.locator("#opt-conf").get_attribute("data-conf") == "low"
    else:
        assert page.locator("#opt-public").count() == 0
    assert page.errors == []


def test_unconverged_has_no_range_and_uncertain_is_not_headlined(page, server):
    tm = _trackmap(server)
    _serve(page, tm, "unconverged")
    _open(page, server)
    _add(page)
    head = _txt(page, "#opt-head")
    assert "1.23 s faster" in head
    assert "did not converge; no range" in _txt(page, "#opt-range")
    # the server's note says the same: listed once
    assert sum("did not converge; no range" in li.inner_text()
               for li in page.locator("#cmp-optimal .ideal-notes li").all()) == 0
    page.unroute("**/optimal-line?*")
    _serve(page, tm, "uncertain")
    page.locator('#cmp-list .cmp-row[data-optimal="1"] button').click()
    _add(page)
    head = _txt(page, "#opt-head")
    assert "faster than on your line" not in head and "within the method's uncertainty" in head.lower()
    assert "0.12" in head
    assert page.errors == []


def test_not_computed_shows_the_command_and_the_corridor(page, server):
    tm = _trackmap(server)
    _serve(page, tm, "not_computed")
    _open(page, server)
    page.locator("#cmp-opt-btn").click()
    page.wait_for_function("() => CMP._optimal().state === 'not_computed'")
    code = page.locator("#opt-cmd")
    assert code.inner_text() == CMD
    assert page.evaluate(HAS_OPT) is False
    assert page.locator("#opt-head").count() == 0
    page.evaluate("drawMap()")
    o = page.evaluate("CMP._optimal()")
    assert o["corridor"] is True and o["line"] == 0
    # no file name we can quote: say what to do
    page.unroute("**/optimal-line?*")
    _serve(page, tm, "not_computed_nocmd")
    page.locator('.lap-chip[data-lap="0"]').click()
    page.wait_for_function(f"() => S.lap === 0 && ({LOADED})()")
    page.locator("#cmp-opt-btn").click()
    page.wait_for_function("() => CMP._optimal().state === 'not_computed'")
    assert page.locator("#opt-cmd").count() == 0
    assert "run the tool for this recording" in page.inner_text("#cmp-optimal")
    assert page.errors == []


def test_insufficient_data_shows_the_reason(page, server):
    tm = _trackmap(server)
    _serve(page, tm, "insufficient")
    _open(page, server)
    page.locator("#cmp-opt-btn").click()
    page.wait_for_function("() => CMP._optimal().state === 'insufficient_data'")
    msg = page.inner_text("#opt-msg")
    assert "run BUILD_TRACK_REFERENCE.ps1 --corridor-only" in msg
    assert page.evaluate(HAS_OPT) is False and not page.evaluate("CMP._optimal().corridor")
    assert page.errors == []


def test_track_edges_toggle_without_a_fit(page, server):
    """The map toggle on a corridor-only response (no car fit / not computed),
    from the Telemetry tab: the edges show where survey laps are needed."""
    tm = _trackmap(server)
    calls = _serve(page, tm, "not_computed")
    _open(page, server, compare=False)
    tog = page.locator("#map-edges")
    assert tog.is_visible() and not tog.is_checked()
    assert page.evaluate("CMP._optimal().corridor") is False
    tog.check()
    page.wait_for_function("() => CMP._optimal().corridor === true")
    assert len(calls) == 1
    e = page.evaluate("CMP._optimal().edges")
    assert e["left"]["dashed"] > 0 and e["left"]["solid"] > 0 and e["left"]["limited"] > 0
    msg = page.inner_text("#map-edges-msg")
    assert "67 %" in msg and "dashed" in msg.lower()
    tog.uncheck()
    page.wait_for_function("() => CMP._optimal().corridor === false")
    # back on: no second request for the same lap
    tog.check()
    page.wait_for_function("() => CMP._optimal().corridor === true")
    assert len(calls) == 1
    # another lap: fetched again for it
    page.locator('.lap-chip[data-lap="0"]').click()
    page.wait_for_function(f"() => S.lap === 0 && ({LOADED})()")
    page.wait_for_function("() => CMP._optimal().corridor === true")
    assert len(calls) == 2
    assert page.errors == []


def test_track_edges_toggle_says_why_there_is_no_corridor(page, server):
    tm = _trackmap(server)
    _serve(page, tm, "insufficient")
    _open(page, server, compare=False)
    page.locator("#map-edges").check()
    page.wait_for_function("() => document.getElementById('map-edges-msg').textContent.includes('corridor')")
    assert "no corridor" in page.inner_text("#map-edges-msg").lower()
    assert page.evaluate("CMP._optimal().corridor") is False
    assert page.errors == []


def test_lap_change_and_remove_drop_the_optimal_line(page, server):
    tm = _trackmap(server)
    _serve(page, tm, "ok")
    _open(page, server)
    _add(page)
    page.locator("#cmp-opt-btn").click()
    assert "already on screen" in page.inner_text("#cmp-status")
    page.locator('#cmp-list .cmp-row[data-optimal="1"] button').click()
    assert page.evaluate(HAS_OPT) is False and page.locator("#opt-table").count() == 0
    assert page.evaluate("CMP._optimal().corridor") is False
    _add(page)
    page.locator('.lap-chip[data-lap="2"]').click()
    page.wait_for_function(f"() => S.lap === 2 && ({LOADED})()")
    assert page.evaluate(HAS_OPT) is False and page.locator("#opt-table").count() == 0
    assert page.errors == []


def test_the_optimal_colour_is_the_token(page, server):
    _open(page, server)
    tok = page.evaluate("getComputedStyle(document.documentElement).getPropertyValue('--ghost-optimal').trim()")
    others = page.evaluate("['--ghost-1','--ghost-2','--ghost-3','--ghost-4','--ghost-ideal','--warn','--c-thr',"
                           "'--c-brk','--you'].map(v => getComputedStyle(document.documentElement)"
                           ".getPropertyValue(v).trim().toUpperCase())")
    assert tok.upper() == OPT_COL and tok.upper() not in others
    assert page.evaluate("CMP._optimal().col").upper() == OPT_COL
