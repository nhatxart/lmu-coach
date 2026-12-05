"""Ideal inputs in the Compare tab (plan 2026-12-04-ideal-inputs-ui Task 2; design
2026-11-24-ideal-inputs-1lite §6): the ideal's brake / throttle / steering
reference dashed on the existing traces in the ideal's colour, ABS ticks and a
TC band, the corner input lines in the table's detail rows with a hover marker,
and a note for every input that is not shown.

The server runs with UI_IDEAL_FAKE=1 (serve_for_ui.fake_inputs_block): a known
`inputs` block per file on top of the fake ideal lap."""

import pytest

pytest.importorskip("playwright.sync_api")

from serve_for_ui import (IDEAL_INP_NOTHR, IDEAL_INP_NULL, IDEAL_LOW, IDEAL_OK, IDEAL_SLOW, INP_BRAKE_PCT,
                          INP_LINE_T3, INP_LINES_T1, INP_LOW_REFUSAL, INP_NOTE, INP_T1_BRAKE, INP_T1_THR,
                          INP_THR_REFUSAL)

LOADED = "() => S.mapData && document.getElementById('map-overlay').classList.contains('hidden')"
IDEAL_COL = "#67E8F9"
HAS_IDEAL = "() => CMP.ghosts.some(g => g.ideal)"
PEDALS = ("cmp-thr", "cmp-brk", "cmp-str")


def _open(page, base, file, lap=1):
    page.goto(base + "/")
    page.locator(f'.session-item[title="{file}"]').click()
    page.wait_for_function(f"() => S.file === {file!r} && ({LOADED})()")
    if page.evaluate("S.lap") != lap:
        page.locator(f'.lap-chip[data-lap="{lap}"]').click()
        page.wait_for_function(f"() => S.lap === {lap} && ({LOADED})()")
    page.locator("#tab-compare").click()
    page.wait_for_function("() => document.querySelectorAll('#cmp-file option').length > 0")


def _add_ideal(page):
    page.locator("#cmp-ideal-btn").click()
    page.wait_for_function(HAS_IDEAL, timeout=60000)
    page.evaluate("CMP.onPlayhead()")


def _payload(page, file, lap=1):
    return page.evaluate("async ([f, l]) => (await fetch(`/sessions/sessions/${encodeURIComponent(f)}/ideal-lap"
                         "?lap_number=${l}`)).json()", [file, lap])


def _ideal_series(page, gid):
    p = page.evaluate(f"CMP._plotted('{gid}')")
    return [s for s in p["series"] if s["col"].upper() == IDEAL_COL and s.get("dash")]


def _marks(page, gid):
    return page.evaluate(f"CMP._plotted('{gid}').marks")


def _card(page):
    return page.inner_text("#cmp-ideal")


def test_all_three_inputs_are_dashed_on_the_graph_scale(page, ideal_server):
    _open(page, ideal_server, IDEAL_OK)
    _add_ideal(page)
    d = _payload(page, IDEAL_OK)
    tr = d["inputs"]["trace"]
    n = page.evaluate("S.mapData.driven_line.x.length")
    for gid in PEDALS:
        ideal = _ideal_series(page, gid)
        assert len(ideal) == 1, gid
        assert len(ideal[0]["v"]) == n, gid
    # pedals on the graph's 0..100 % scale: the fake 60 % brake plots as 60
    brk = _ideal_series(page, "cmp-brk")[0]["v"]
    assert max(brk) == pytest.approx(INP_BRAKE_PCT, abs=1e-6)
    assert brk == pytest.approx(tr["brk_ideal"], abs=1e-6)
    thr = _ideal_series(page, "cmp-thr")[0]["v"]
    assert thr == pytest.approx(tr["thr_ideal"], abs=1e-6) and max(thr) == pytest.approx(100, abs=1e-6)
    # steering in the recorded unit, like yours (steer_ref == your driven-line steering)
    st = _ideal_series(page, "cmp-str")[0]
    assert st["v"] == pytest.approx(tr["steer_ideal"], abs=1e-6)
    assert st["label"] == "reference"
    # yours stays solid in ME_COL, and the ordinary ideal speed is not dashed
    mine = [s for s in page.evaluate("CMP._plotted('cmp-brk')")["series"] if s["col"] == "#E8ECF6"]
    assert len(mine) == 1 and not mine[0].get("dash")
    assert not [s for s in page.evaluate("CMP._plotted('cmp-spd')")["series"] if s.get("dash")]
    # the steering graph says it is a reference, in its label and a legend
    assert "reference" in page.locator("#cmp-str").get_attribute("aria-label")
    leg = page.locator("#cmp-str-legend")
    assert leg.is_visible() and "reference" in leg.inner_text()
    info = page.evaluate("CMP._idealInputs()")
    assert info["status"] == "ok" and info["drawn"] == {"brake": True, "throttle": True, "steer": True}
    # the block's note once, no refusal note, no NaN / undefined text
    card = _card(page)
    assert card.count(INP_NOTE) == 1 and "not shown" not in card
    assert "NaN" not in card and "undefined" not in card
    assert page.errors == []


def test_abs_ticks_and_tc_band(page, ideal_server):
    _open(page, ideal_server, IDEAL_OK)
    _add_ideal(page)
    assert _marks(page, "cmp-brk")["abs"] > 0
    assert _marks(page, "cmp-thr")["tc"] > 0
    # no ABS on the throttle graph, no TC on the brake graph
    assert _marks(page, "cmp-thr")["abs"] == 0 and _marks(page, "cmp-brk")["tc"] == 0
    assert page.errors == []


def test_a_refused_throttle_is_a_note_not_a_line(page, ideal_server):
    _open(page, ideal_server, IDEAL_INP_NOTHR)
    _add_ideal(page)
    assert _ideal_series(page, "cmp-thr") == []
    assert len(_ideal_series(page, "cmp-brk")) == 1 and len(_ideal_series(page, "cmp-str")) == 1
    assert _marks(page, "cmp-thr")["tc"] == 0
    assert f"Ideal throttle not shown: {INP_THR_REFUSAL}" in _card(page)
    assert "Ideal brake not shown" not in _card(page) and "Ideal steering not shown" not in _card(page)
    info = page.evaluate("CMP._idealInputs()")
    assert info["drawn"] == {"brake": True, "throttle": False, "steer": True}
    assert page.errors == []


def test_inputs_null_leaves_the_card_as_before(page, ideal_server):
    _open(page, ideal_server, IDEAL_INP_NULL)
    _add_ideal(page)
    assert _payload(page, IDEAL_INP_NULL)["inputs"] is None
    for gid in PEDALS:
        assert _ideal_series(page, gid) == []
        m = _marks(page, gid)
        assert m["abs"] == 0 and m["tc"] == 0 and m["event"] is None
    card = _card(page)
    assert "Ideal inputs" not in card and "not shown" not in card and INP_NOTE not in card
    assert page.locator("#cmp-ideal .ideal-input-lines").count() == 0
    assert page.locator("#cmp-str-legend").is_hidden()
    assert page.evaluate("CMP._idealInputs()")["notes"] == []
    # the ideal lap itself is still there (table, speed ghost)
    assert page.locator("#ideal-table").count() == 1
    assert page.errors == []


def test_insufficient_inputs_say_why(page, ideal_server):
    _open(page, ideal_server, IDEAL_LOW)
    _add_ideal(page)
    card = _card(page)
    assert f"Ideal inputs not available: {INP_LOW_REFUSAL}" in card
    assert card.count(INP_NOTE) == 1
    for gid in PEDALS:
        assert _ideal_series(page, gid) == []
    assert page.errors == []


def test_corner_lines_and_the_hover_marker(page, ideal_server):
    _open(page, ideal_server, IDEAL_OK)
    _add_ideal(page)
    lists = page.locator("#ideal-table tr.ideal-detail")
    corners = page.locator("#ideal-table tbody tr[data-kind='corner']")
    assert corners.count() == 3 and lists.count() == 3
    t1 = lists.nth(0).locator("ul.ideal-input-lines li")
    assert [t1.nth(i).inner_text().strip() for i in range(t1.count())] == INP_LINES_T1
    # T2: a short window, no lines (and no "null" / "undefined" text)
    assert lists.nth(1).locator("ul.ideal-input-lines").count() == 0
    assert "null" not in lists.nth(1).inner_text() and "undefined" not in lists.nth(1).inner_text()
    t3 = lists.nth(2).locator("ul.ideal-input-lines li")
    assert t3.count() == 1 and t3.first.inner_text().strip() == INP_LINE_T3
    # hover the brake line: both markers (you, ideal) on the brake graph
    assert _marks(page, "cmp-brk")["event"] is None
    t1.nth(0).hover()
    page.wait_for_function("() => (CMP._plotted('cmp-brk').marks.event || []).length === 2")
    ev = _marks(page, "cmp-brk")["event"]
    assert sorted((e["who"], round(e["s"])) for e in ev) == [("ideal", INP_T1_BRAKE[1]), ("you", INP_T1_BRAKE[0])]
    page.mouse.move(2, 2)
    page.wait_for_function("() => CMP._plotted('cmp-brk').marks.event === null")
    # focus the throttle line (keyboard): the markers on the throttle graph
    t1.nth(1).focus()
    page.wait_for_function("() => (CMP._plotted('cmp-thr').marks.event || []).length === 2")
    ev = _marks(page, "cmp-thr")["event"]
    assert sorted((e["who"], round(e["s"])) for e in ev) == [("ideal", INP_T1_THR[1]), ("you", INP_T1_THR[0])]
    page.locator("#cmp-ideal-btn").focus()
    page.wait_for_function("() => CMP._plotted('cmp-thr').marks.event === null")
    # a line with only your brake point: one marker
    t3.first.hover()
    page.wait_for_function("() => (CMP._plotted('cmp-brk').marks.event || []).length === 1")
    assert _marks(page, "cmp-brk")["event"][0]["who"] == "you"
    assert page.errors == []


def _nothing_dashed(page):
    page.evaluate("CMP.onPlayhead()")
    for gid in PEDALS:
        p = page.evaluate(f"CMP._plotted('{gid}')")
        if p is None:
            continue
        assert not [s for s in p["series"] if s.get("dash")], gid
        m = p["marks"]
        assert m["abs"] == 0 and m["tc"] == 0 and m["event"] is None, gid
    assert page.evaluate("CMP._idealInputs()")["notes"] == []


def test_removing_the_ideal_removes_every_dashed_series(page, ideal_server):
    _open(page, ideal_server, IDEAL_OK)
    _add_ideal(page)
    page.locator("#ideal-table tr.ideal-detail ul.ideal-input-lines li").first.hover()
    page.wait_for_function("() => (CMP._plotted('cmp-brk').marks.event || []).length === 2")
    page.locator('#cmp-list .cmp-row[data-ideal="1"] button').click()
    assert page.evaluate(HAS_IDEAL) is False
    _nothing_dashed(page)
    # your lap changed
    _add_ideal(page)
    assert len(_ideal_series(page, "cmp-brk")) == 1
    page.locator('.lap-chip[data-lap="2"]').click()
    page.wait_for_function(f"() => S.lap === 2 && ({LOADED})()")
    page.wait_for_function(f"() => !({HAS_IDEAL})()")
    _nothing_dashed(page)
    assert page.errors == []


def test_cancel_leaves_nothing_dashed(page, ideal_server):
    _open(page, ideal_server, IDEAL_SLOW)
    page.locator("#cmp-ideal-btn").click()
    page.wait_for_function("() => document.getElementById('cmp-ideal-btn').getAttribute('aria-busy') === 'true'")
    page.locator("#ideal-cancel").click()
    page.evaluate("CMP.onPlayhead()")
    _nothing_dashed(page)
    assert page.errors == []


def test_lines_wrap_at_the_narrowest_panel(page, ideal_server, shot_dir):
    page.set_viewport_size({"width": 1680, "height": 1050})
    _open(page, ideal_server, IDEAL_OK)
    page.evaluate("PanelSize.reset()")
    page.evaluate("PanelSize.setWidth(0, false)")
    _add_ideal(page)
    page.wait_for_timeout(200)
    m = page.evaluate("""(() => { const w = document.querySelector('.ideal-tbl-wrap'),
        lis = [...document.querySelectorAll('#ideal-table .ideal-input-lines li')];
        return {ww: w.clientWidth, sw: w.scrollWidth, n: lis.length,
                over: lis.filter(l => l.scrollWidth > l.clientWidth + 1).length,
                right: Math.max(...lis.map(l => l.getBoundingClientRect().right)),
                wr: w.getBoundingClientRect().right}; })()""")
    assert m["n"] >= 3, m
    assert m["sw"] <= m["ww"] + 1 and m["over"] == 0 and m["right"] <= m["wr"] + 1, m
    if shot_dir:
        page.locator("#cmp-ideal").screenshot(path=str(shot_dir / "ideal-inputs-card-min.png"))
    assert page.errors == []
