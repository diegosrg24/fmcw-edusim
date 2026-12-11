"""A1a_view - scopes 1-3 in a REAL browser: headless Chromium (Playwright) on a private JupyterLab server (127.0.0.1, random port and token, stopped afterwards). The notebook builds the three
scope panels, the test clicks / selects / moves sliders in the RENDERED frontend and asserts on what the page shows: image bytes that change, readout text that equals the oracle, the
STALE flag that appears and clears, REFUSED text with the named parameter, typeset formulas, a clean console. Screenshots go to build_lab/A1a_view/screens/ for human-style review.
This file FAILS LOUDLY (never skips) when the stack (playwright, Chromium, JupyterLab) is missing. Real Colab and the Colab-provided ipywidgets 7.7.1 are NOT testable here (PENDING)."""
import html as _html
import re
import sys
import time
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab_browser_harness as BH  # noqa: E402  (a missing stack is a collection error, not a skip)
from test_lab_view_a_common import parse_eng, plain, rel  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402
from fmcwsim import lab_view_a as V  # noqa: E402
from fmcwsim import waveform as WF  # noqa: E402

pytestmark = pytest.mark.browser
SHOTS = HERE.parent / "build_lab" / "A1a_view" / "screens"
SETUP = r'''
import sys
sys.path.insert(0, r"@REPO@")
import ipywidgets as W
from IPython.display import display
from fmcwsim import lab_core as L, lab_ui as U, lab_view_a as V
ENV = U.guard_setup()
'''
BUILD = r'''
STORE = L.LabStore(L.default_state("scaled_educational"))
CTRL = U.LabController(STORE, debounce_s=0.25)
MODE = CTRL.make_control("mode")
PANELS = V.make_panels(CTRL, lazy=True, size_px=(860, 0))
TABS = V.scopes_tab(PANELS)
SLOW = W.Checkbox(value=False, description="slow debounce (test helper: 3 s quiet window, so that the STALE state can be observed in the page)", indent=False, layout=W.Layout(width="700px"))
U.tag(SLOW, "test:slow-debounce")
SLOW.observe(lambda ch: setattr(CTRL.debouncer, "delay_s", 3.0 if ch["new"] else 0.25), names="value")
ROOT = W.VBox([CTRL.message, MODE.box, SLOW, TABS], layout=W.Layout(width="1180px"))
CTRL.start()
'''
SHOW = r'''
U.show(ROOT, report=ENV)
'''


@pytest.fixture(scope="module")
def stack_info():
    return BH.check_stack()


@pytest.fixture(scope="module")
def session(stack_info, tmp_path_factory):
    d = tmp_path_factory.mktemp("nb_view_a")
    BH.write_notebook(d / "view_a.ipynb", [SETUP.replace("@REPO@", str(HERE.parent)), BUILD, SHOW], hide_inputs=True)
    srv = BH.JupyterLabServer(d)
    srv.start()
    try:
        with BH.LabBrowser(srv, shots_dir=SHOTS, viewport=(1400, 1250)) as b:
            b.open_notebook("view_a.ipynb")
            b.collapse_sidebars()
            b.run_all(timeout=300)
            b.wait_tag("view:B1", 120000)
            yield b
    finally:
        forced = srv.stop()
    assert forced == [], f"the server needed {len(forced)} forced kills: {forced}"
    assert srv.alive_pids() == [] and not BH.port_open(srv.port)


def badge(b, blk):
    return b.text(f"bar-{blk}-badge")


def wait_until(pred, timeout=30.0, what=""):
    """Poll a condition on the rendered page (the widget updates of one action reach the frontend as several messages)."""
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        try:
            last = pred()
            if last:
                return last
        except Exception as exc:                                                            # the DOM is mid-update
            last = repr(exc)
        time.sleep(0.1)
    raise AssertionError(f"timeout waiting for {what}: last {last!r}")


def _derived_html(b, blk):
    """The derived table the learner sees: rebuilt from the rendered rows (data-name -> value cell)."""
    rows = b.loc(f"view:{blk}:derived").locator("tr.lab-derived-row")
    out = {}
    for i in range(rows.count()):
        r = rows.nth(i)
        out[r.get_attribute("data-name")] = re.sub(r"\s+", " ", r.locator("td").nth(2).inner_text()).strip()
    return out


def pick_tab(b, title):
    b.page.locator(".lm-TabBar-tab, .p-TabBar-tab, .jupyter-widgets.widget-tab .p-TabBar-tab, .widget-tab .p-TabBar-tabLabel").filter(has_text=title).first.click()


def select_option(b, tag, startswith):
    """Select a dropdown item in the rendered page (by the start of its label) and wait until the DOM shows it selected; the widget list is re-labelled by the controller, so a retry follows a re-render."""
    for _ in range(4):
        sel = b.loc(tag).locator("select").first
        labels = sel.evaluate("el => Array.from(el.options).map(o => o.textContent)")
        idx = next(i for i, l in enumerate(labels) if l.strip().startswith(startswith))
        sel.select_option(index=idx)
        time.sleep(0.4)
        if b.loc(tag).locator("select").first.evaluate("el => el.options[el.selectedIndex].textContent").strip().startswith(startswith):
            return labels[idx]
    raise AssertionError(f"{tag}: could not select {startswith!r}")


# ---------------------------------------------------------------------------------------------------------------- first display
def test_the_notebook_runs_without_error_and_the_three_scopes_render(session):
    b = session
    assert b.cell_errors() == []
    for blk in ("B1", "B2", "B3"):
        b.wait_text(f"bar-{blk}-badge", lambda t: t.startswith("CURRENT"), 60, f"{blk} first computation")
    d = _derived_html(b, "B1")
    assert d["slope"] == "400 kHz/s" and d["f_min"] == "1 kHz" and d["unambiguous_range"] == "n/a"
    assert b.image_bytes("fig:b1.inst_frequency:image")[:8] == b"\x89PNG\r\n\x1a\n" and len(b.image_bytes("fig:b1.inst_frequency:image")) > 5000
    b.wait_text("view:b1.inst_frequency:status", lambda t: "CURRENT" in t, 20)
    for t in ("view:B1:banner",):
        assert "Equivalent baseband (complex envelope)" in b.text(t)
    b.screenshot("browser_01_scope1_top", full=False)
    b.screenshot("browser_01_scope1_figure", tag="view:b1.inst_frequency")
    assert len(b.console_errors()) == 0 and b.blocked == [], (b.console_errors(), b.blocked)


def test_the_derived_symbols_and_the_validity_table_are_typeset_without_error(session):
    b = session
    for blk, n in (("B1", 12), ("B2", 16), ("B3", 15)):
        b.page.wait_for_function("([cls, n]) => document.querySelector('.' + cls) && document.querySelector('.' + cls).querySelectorAll('mjx-container').length >= n", arg=[BH.tag_class(f"view:{blk}:derived"), n], timeout=60000)
        box = b.loc(f"view:{blk}:derived")
        assert box.locator("mjx-container").count() >= n
        assert box.locator("mjx-merror, [data-mjx-error], .MathJax_Error").count() == 0
        assert "$" not in b.text(f"view:{blk}:derived")                                     # no raw LaTeX left
        assert b.loc(f"view:{blk}:validity").locator("table.lab-validity").count() == 1
    b.scroll_to("view:B1:derived")
    b.screenshot("browser_02_derived_table_scope1", tag="view:B1:derived")


# ---------------------------------------------------------------------------------------------------------------- interaction: slider -> state -> stale -> recompute
def test_moving_the_bandwidth_slider_marks_the_figure_stale_then_redraws_with_the_new_numbers(session):
    b = session
    pid = "b1.inst_frequency"
    sha0 = b.stable_image_sha(f"fig:{pid}:image")
    d0 = _derived_html(b, "B1")
    b.scroll_to("ctl:generator.bandwidth_hz")
    b.slider_keys("ctl:generator.bandwidth_hz", "ArrowLeft", 10)                          # a real key press on the rendered handle
    wait_until(lambda: _derived_html(b, "B1")["slope"] != d0["slope"], 40, "the derived slope to follow the slider")
    b.wait_text(f"view:{pid}:status", lambda t: "CURRENT" in t, 30, "redrawn")
    b.wait_text("bar-B1-badge", lambda t: t.startswith("CURRENT"), 30, "B1 current")
    new = b.wait_image_change(f"fig:{pid}:image", sha0, 30)
    assert new != sha0
    d1 = _derived_html(b, "B1")
    assert d1["slope"] != d0["slope"]
    # the displayed slope is S = B / T_c of the slider value shown in its readout
    ro = b.slider_readout("ctl:generator.bandwidth_hz")
    B = float(re.search(r"[0-9.]+", ro).group(0)) * 1.0e3
    assert rel(parse_eng(d1["slope"], "Hz/s"), B / 0.01) < 6e-4, (ro, d1["slope"])
    b.screenshot("browser_03_after_slider", tag=f"view:{pid}")


def test_the_stale_flag_is_visible_in_the_page_between_the_edit_and_the_redraw(session):
    """A 3 s quiet window (a test-helper checkbox of the notebook) makes the STALE state observable: the figure carries the flag chip and the readout says so until the redraw."""
    b = session
    pid = "b1.inst_frequency"
    b.scroll_to("test:slow-debounce")
    b.set_checkbox("test:slow-debounce", True)
    time.sleep(0.5)
    sha0 = b.stable_image_sha(f"fig:{pid}:image")
    try:
        b.scroll_to("ctl:generator.bandwidth_hz")
        b.slider_keys("ctl:generator.bandwidth_hz", "ArrowRight", 3)
        b.wait_text(f"fig:{pid}:flag", lambda t: "STALE" in t, 2.9, "the STALE flag chip on the figure")
        assert "STALE" in b.text(f"view:{pid}:status") and "obsolete" in b.text(f"view:{pid}:status")
        assert "STALE" in b.text(f"fig:{pid}:readout")                                       # the readout says its values belong to obsolete data
        assert b.text("bar-B1-badge").startswith("STALE") and "OBSOLETE" in b.text("bar-B1-footer")
        b.wait_text("view:B1:info-flag", lambda x: "STALE" in x, 2.5, "the derived-quantity tables flagged too")      # and so do the derived-quantity tables
        b.screenshot("browser_03b_stale_flag", tag=f"view:{pid}")
        b.wait_text(f"fig:{pid}:flag", lambda t: t == "", 40, "the flag to clear after the debounce")
        b.wait_text(f"view:{pid}:status", lambda t: "CURRENT" in t, 30, "current again")
        b.wait_text("view:B1:info-flag", lambda x: x == "", 30, "the table flag to clear")
        assert "STALE" not in b.text(f"fig:{pid}:readout")
        assert b.wait_image_change(f"fig:{pid}:image", sha0, 30) != sha0
    finally:
        b.set_checkbox("test:slow-debounce", False)
        time.sleep(0.5)

def _hidden_items(b, block="B1") -> dict:
    """{path: reason} of the panel's list of hidden controls (lab_view_a: one '<li><code>path</code>: reason</li>' per control I1 hides in THIS panel). Read from the DOM (inner_html):
    the list sits in the collapsed 'Advanced parameters' accordion, whose content is in the DOM while collapsed."""
    markup = b.loc(f"view:{block}:hidden-controls").inner_html()
    return {_html.unescape(p): plain(w) for p, w in re.findall(r"<li><code>(.*?)</code>:\s*(.*?)</li>", markup)}


def _none_visible(b, tag) -> bool:
    """True when no element of the tag is visible (a slot the panel hides keeps its DOM, with display none)."""
    loc = b.page.locator("." + BH.tag_class(tag))
    return not any(loc.nth(i).is_visible() for i in range(loc.count()))


def _why(kind, path) -> str:
    """The registry's reason (lab_ui._is_active, the `when` of the field) for the generator kind: the ORACLE of the listed reason, independent of lab_view_a."""
    return plain(U._is_active(L.set_field(L.default_state("scaled_educational"), "generator.kind", kind), path)[1])


def test_a_waveform_family_button_and_the_disabled_controls_with_their_reason(session):
    """B2t (I1, B1c DECISIONS row 3): since I1 scope 1 HIDES an inactive control in its own slot (display none) and lists it with the registry's reason in `view:B1:hidden-controls`;
    the row widget stays DISABLED (lab_ui greys it). Both are asserted, before and after each family change (in-process premise: build_lab/B2t/verify/probe_view_a_sfcw.out.txt)."""
    b = session
    n, bw = "generator.sfcw_n_steps", "generator.bandwidth_hz"
    assert b.is_disabled(f"ctl:{n}")
    wait_until(lambda: _hidden_items(b).get(n) == _why("sawtooth", n), 30, "the SFCW step count listed as hidden with its reason")
    assert _none_visible(b, f"ctl:{n}") and bw not in _hidden_items(b) and b.loc(f"ctl:{bw}").is_visible()
    b.scroll_to("ctl:generator.kind")
    b.loc("ctl:generator.kind").locator("button", has_text="sfcw").click()
    wait_until(lambda: not b.is_disabled(f"ctl:{n}") and b.loc(f"ctl:{n}").is_visible(), 30, "the SFCW controls to be shown and enabled")
    wait_until(lambda: _derived_html(b, "B1")["slope"] == "n/a", 40, "the SFCW derived table")
    b.wait_text("bar-B1-badge", lambda t: t.startswith("CURRENT"), 30, "SFCW computed")
    assert not b.is_disabled(f"ctl:{n}") and b.is_disabled(f"ctl:{bw}")
    hid = _hidden_items(b)
    assert n not in hid and hid.get(bw) == _why("sfcw", bw) and _none_visible(b, f"ctl:{bw}"), hid
    d = _derived_html(b, "B1")
    assert d["slope"] == "n/a" and d["unambiguous_range"] != "n/a"
    b.screenshot("browser_04_sfcw_controls", tag="view:B1:controls")
    b.loc("ctl:generator.kind").locator("button", has_text="sawtooth").click()
    wait_until(lambda: b.is_disabled(f"ctl:{n}") and _hidden_items(b).get(n) == _why("sawtooth", n), 30, "the SFCW controls to be disabled and hidden again")
    wait_until(lambda: _derived_html(b, "B1")["slope"] != "n/a", 40, "the sawtooth derived table")
    b.wait_text("bar-B1-badge", lambda t: t.startswith("CURRENT"), 30, "sawtooth back")
    assert b.is_disabled(f"ctl:{n}") and _none_visible(b, f"ctl:{n}") and _derived_html(b, "B1")["slope"] != "n/a"
    assert bw not in _hidden_items(b) and b.loc(f"ctl:{bw}").is_visible()


# ---------------------------------------------------------------------------------------------------------------- zoom and the cursor readout against the oracle
def test_zoom_and_the_cursor_readout_show_the_vco_law_of_the_displayed_configuration(session):
    b = session
    pid = "b1.inst_frequency"
    t = f"fig:{pid}"
    b.scroll_to(f"{t}:image")
    w0 = b.text(f"{t}:window")
    b.click(f"{t}:zoom-in")
    b.wait_text(f"{t}:window", lambda x: x != w0, 10, "zoom")
    b.click(f"{t}:reset")
    b.wait_text(f"{t}:window", lambda x: x == w0, 10, "reset")
    st = L.default_state("scaled_educational")
    ro = b.slider_readout("ctl:generator.bandwidth_hz")
    Bw = float(re.search(r"[0-9.]+", ro).group(0)) * 1.0e3
    g = st.generator
    wv = WF.make_waveform(WF.ChirpConfig(g.f0_hz, Bw, g.chirp_s, g.idle_s, "sawtooth", g.k_v_hz_per_v, g.v0_v))
    b.slider_click(f"{t}:cursor", 0.3)
    txt = b.wait_text(f"{t}:readout", lambda s: "cursor at x =" in s and "sample" in s, 10, "readout")
    m = re.search(r"x = ([-0-9.e]+) (\w*)s \(sample (\d+)\)\s+(-?[0-9.]+) (\w*)Hz", txt)
    assert m, txt
    unit_x = {"": 1.0, "m": 1e-3, "µ": 1e-6, "n": 1e-9}[m.group(2)]
    x, val = float(m.group(1)) * unit_x, float(m.group(4)) * {"": 1.0, "k": 1e3, "M": 1e6, "G": 1e9, "m": 1e-3}[m.group(5)]
    assert rel(val, float(WF.inst_frequency(np.array([x]), wv.cfg)[0])) < 1.5e-3, (txt, val)                  # the readout is the VCO law at the sample it names (4 digits)
    b.screenshot("browser_05_cursor", tag=t)


# ---------------------------------------------------------------------------------------------------------------- scopes 2 and 3
def test_scope_2_pattern_and_the_power_budget_in_the_page(session):
    b = session
    pick_tab(b, "2 Transmission")
    b.wait_tag("view:B2", 30000)
    b.wait_text("bar-B2-badge", lambda t: t.startswith("CURRENT"), 30)
    b.scroll_to("ctl:tx.gain_db")
    b.slider_keys("ctl:tx.gain_db", "ArrowRight", 5)
    b.wait_text("bar-B2-badge", lambda t: t.startswith("STALE") or t.startswith("CURRENT"), 10)
    ro = b.slider_readout("ctl:tx.gain_db")
    G = float(re.search(r"-?[0-9.]+", ro).group(0))
    assert G > 13.0
    g = L.default_state("scaled_educational").tx
    p_t = g.a_in_v ** 2 / (2 * g.r_load_ohm) * 10 ** (G / 10)
    wait_until(lambda: rel(parse_eng(_derived_html(b, "B2")["p_t"], "W"), p_t) < 6e-4, 40, "the displayed transmit power to follow the gain slider")
    b.wait_text("bar-B2-badge", lambda t: t.startswith("CURRENT"), 30, "B2 recomputed")
    d = _derived_html(b, "B2")
    assert rel(parse_eng(d["p_t"], "W"), p_t) < 6e-4, (ro, d["p_t"])
    assert rel(parse_eng(d["eirp"], "W"), g.antenna_efficiency * 10 ** (g.antenna_directivity_dbi / 10) * p_t) < 6e-4
    b.screenshot("browser_06_scope2", tag="view:B2:derived")
    pick_tab(b, "Antenna pattern")
    b.wait_text("view:b2.pattern:status", lambda t: "CURRENT" in t, 30, "pattern drawn")
    b.screenshot("browser_06_scope2_pattern", tag="view:b2.pattern")
    assert len(b.console_errors()) == 0


def test_scope_3_refusal_is_shown_with_the_named_parameter_and_clears(session):
    b = session
    pick_tab(b, "3 Propagation")
    b.wait_tag("view:B3", 30000)
    b.wait_text("bar-B3-badge", lambda t: t.startswith("CURRENT"), 40)
    b.scroll_to("ctl:propagation.delay_model")
    lab = select_option(b, "ctl:propagation.delay_model", "first_order")
    assert "REFUSED" in lab                                                              # the option is labelled before it is chosen
    b.wait_text("bar-B3-badge", lambda t: t.startswith("REFUSED"), 30, "REFUSED badge")
    assert "delay_model" in b.text("bar-B3-badge")
    b.wait_text("view:b3.signals:reasons", lambda t: "delay_model" in t, 20, "named parameter")
    assert b.loc("fig:b3.signals:image").is_hidden() or b.loc("view:b3.signals:status").count() == 1
    b.wait_text("view:b3.signals:status", lambda t: "REFUSED" in t, 20)
    b.screenshot("browser_07_refused_delay_model", tag="view:B3:status")
    b.screenshot("browser_07_refused_plot", tag="view:b3.signals")
    select_option(b, "ctl:propagation.delay_model", "exact")
    b.wait_text("bar-B3-badge", lambda t: t.startswith("CURRENT"), 60, "B3 current again")
    b.wait_text("view:b3.signals:status", lambda t: "CURRENT" in t, 30)
    b.screenshot("browser_08_scope3_signals", tag="view:b3.signals")
    assert len(b.console_errors()) == 0 and b.blocked == []


def test_the_run_button_of_a_light_block_and_an_explanation_open_in_the_page(session):
    b = session
    b.click("bar-B3-run")
    b.wait_text("bar-B3-badge", lambda t: t.startswith("CURRENT"), 40)
    # the seven-item explanation of a plot opens on click and is typeset
    b.scroll_to("plot-text:b3.signals")
    b.loc("plot-text:b3.signals").locator(".p-Collapse-header, .lm-Collapse-header, .jupyter-widget-Collapse-header").first.click()
    txt = b.wait_text("plot-text:b3.signals", lambda t: "7. Valid and unsupported conclusions" in t, 20, "explanation open")
    for item in ("1. Scientific question", "2. Axes and units", "3. Amplitude / colour meaning", "4. Calculation method and assumptions", "5. Physical patterns and their interpretation",
                 "6. Numerical or physical artifacts", "7. Valid and unsupported conclusions"):
        assert item in txt
    b.screenshot("browser_09_plot_explanation", tag="plot-text:b3.signals")
    assert b.cell_errors() == [] and len(b.console_errors()) == 0


# ---------------------------------------------------------------------------------------------------------------- fix pass: the SNAPSHOT banner and the untruncated choice label
def test_the_snapshot_banner_and_the_full_label_of_a_choice_are_visible_in_the_page(session):
    b = session
    pick_tab(b, "1 Generation / VCO")
    b.wait_tag("view:B1", 30000)
    b.scroll_to("view:B1:banner")
    txt = b.wait_text("view:B1:banner", lambda t: "SNAPSHOT" in t, 30, "the snapshot banner")
    assert "NOT the band" in txt and "Fit the view window to the scene" in txt and "Equivalent baseband" in txt            # both banners: the representation and the snapshot
    b.screenshot("fix_snapshot_banner", tag="view:B1:banner")
    pick_tab(b, "3 Propagation")
    b.wait_tag("view:B3", 30000)
    b.scroll_to("ctl:propagation.delay_model")
    lab = select_option(b, "ctl:propagation.delay_model", "first_order")
    try:
        assert "REFUSED" in lab
        w_text, w_box = b.loc("ctl:propagation.delay_model").locator("select").first.evaluate(
            "el => { const s = getComputedStyle(el); const c = document.createElement('canvas').getContext('2d'); c.font = s.fontSize + ' ' + s.fontFamily; "
            "return [c.measureText(el.options[el.selectedIndex].textContent.trim()).width, el.clientWidth]; }")
        assert w_text + 24 <= w_box, (w_text, w_box)                                 # the selected label 'first_order  [REFUSED]' fits (it showed 'first_orde' at the old width)
        b.screenshot("fix_delay_model_dropdown", tag="ctl:propagation.delay_model")
    finally:
        select_option(b, "ctl:propagation.delay_model", "exact")
        b.wait_text("bar-B3-badge", lambda t: t.startswith("CURRENT"), 60, "B3 current again")
    assert b.cell_errors() == [] and len(b.console_errors()) == 0
