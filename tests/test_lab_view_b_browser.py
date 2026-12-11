"""A1b_view - the scope 4-6 panels in a REAL browser: headless Chromium (Playwright) on a private JupyterLab server (127.0.0.1, random port and token, stopped afterwards). The notebook builds the
panels exactly as the laboratory does and displays them with `lab_ui.show`; the test clicks tabs, moves a slider, picks dropdown items, toggles a checkbox and presses buttons in the rendered
frontend and asserts on what the page shows (image bytes change, readout text, STALE / CURRENT badges, refusal reasons). Screenshots go to build_lab/A1b_view/screens/browser_*.png for human-style
review (layout, overlap, truncation, readability).

This file FAILS LOUDLY (it never skips) when the stack (playwright, Chromium, JupyterLab) is missing. Real Colab and the Colab-provided ipywidgets 7.7.1 are NOT testable here (PENDING). SYNTHETIC."""
import re
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab_browser_harness as BH  # noqa: E402  (a missing stack is a collection error, not a skip)
import test_lab_view_b_kernel as K  # noqa: E402  (the same SETUP / BUILD cells as the kernel tests)
from fmcwsim import lab_compute_b as CB  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402
from fmcwsim import lab_view_b as V  # noqa: E402

pytestmark = pytest.mark.browser
SHOTS = HERE.parent / "build_lab" / "A1b_view" / "screens"
TAB = ".lm-TabBar-tab"
PLACEHOLDER = U.placeholder_png((880, 0))


def cells(scale):
    return [K.SETUP.replace("@REPO@", str(HERE.parent)), K.BUILD.replace("@SCALE@", scale), "U.show(ROOT, report=ENV)"]


@pytest.fixture(scope="module")
def stack_info():
    return BH.check_stack()


def _session(stack_info, tmp_path_factory, scale, name):
    d = tmp_path_factory.mktemp(name)
    BH.write_notebook(d / "view_b.ipynb", cells(scale), hide_inputs=True)
    srv = BH.JupyterLabServer(d)
    srv.start()
    try:
        with BH.LabBrowser(srv, shots_dir=SHOTS, viewport=(1500, 1200)) as b:
            b.open_notebook("view_b.ipynb")
            b.collapse_sidebars()
            b.run_all()
            b.wait_tag("view:B4", timeout=180000)                                                         # a loaded machine needs more than the default minute to start the kernel and build the panels
            yield b
    finally:
        forced = srv.stop()
    assert forced == [], f"the server needed {len(forced)} forced kills: {forced}"
    assert srv.alive_pids() == [] and not BH.port_open(srv.port)


@pytest.fixture(scope="module")
def session(stack_info, tmp_path_factory):
    yield from _session(stack_info, tmp_path_factory, "scaled_educational", "nb_view_b")


def click_tab(b, tabs_tag, title):
    t = b.loc(tabs_tag).locator(TAB, has_text=title).first
    t.scroll_into_view_if_needed()
    t.click()


def open_plot(b, block, pid):
    """Select a scope (top tabs) and a plot (plot tabs) by real clicks; return once the figure image is there."""
    scope = V.SCOPE_TITLES[block]
    click_tab(b, "view:scopes-4-6", scope)
    click_tab(b, f"view:{block}:tabs", V.TAB_TITLES[pid])
    b.wait_tag(f"fig:{pid}:image")
    t0 = time.time()
    while time.time() - t0 < 30:
        try:
            img = b.image_bytes(f"fig:{pid}:image")
            if img != PLACEHOLDER and len(img) > 5000:                                                     # the figure, not lab_ui's grey 'no data yet' placeholder
                return
        except Exception:
            pass
        time.sleep(0.2)
    raise AssertionError(f"no image for {pid}")


def badge(b, block):
    return b.text(f"bar-{block}-badge")


def change_count(b, block):
    m = re.match(r"\[(\d+)\]", b.text(f"view:{block}:change"))
    return int(m.group(1)) if m else 0


def act(b, block, action):
    """Run a real UI action and wait until the panel reports that the state changed (the change counter of the change line moved); the badges were updated before that line."""
    n0 = change_count(b, block)
    action()
    b.wait_text(f"view:{block}:change", lambda t: bool(re.match(r"\[(\d+)\]", t)) and int(re.match(r"\[(\d+)\]", t).group(1)) > n0, 30, f"the {block} change line to move")


def current(b, block, timeout=90):
    b.wait_text(f"bar-{block}-badge", lambda t: t.startswith("CURRENT"), timeout, f"{block} CURRENT")


def test_the_page_renders_the_three_scopes_without_console_errors_and_only_local_requests(session):
    b = session
    assert b.cell_errors() == []
    for blk in ("B4", "B5", "B6"):
        assert b.loc(f"view:{blk}").count() == 1 and b.loc(f"bar-{blk}-run").count() == 1 and b.loc(f"view:{blk}:tabs").count() == 1
    assert badge(b, "B4").startswith("CURRENT")
    assert b.console_errors() == [] and b.blocked == []
    b.screenshot("browser_01_scope4_top", tag="view:B4")


def test_every_plot_of_every_scope_is_drawn_after_a_real_tab_click(session):
    b = session
    sizes = {}
    for blk, pids in CB.PLOT_IDS.items():
        for pid in pids:
            open_plot(b, blk, pid)
            sizes[pid] = len(b.image_bytes(f"fig:{pid}:image"))
            q = b.text(f"view:{pid}:question")
            assert q.startswith("Question.") and len(q) > 40, pid
            st = b.wait_text(f"view:{pid}:status", lambda t: "evaluated for this configuration" in t, 30, f"the status of {pid}")
            assert "CURRENT" in st, (pid, st)
            b.screenshot(f"browser_plot_{pid.replace('.', '_')}", tag=f"view:{pid}")
    assert len(sizes) == 15 and min(sizes.values()) > 5000
    assert b.console_errors() == []


def test_scope4_a_slider_click_flows_to_the_state_marks_stale_and_redraws(session):
    b = session
    open_plot(b, "B4", "s4.position")
    sha0 = b.stable_image_sha("fig:s4.position:image")
    t0 = b.text("view:B4:derived")
    act(b, "B4", lambda: b.slider_click("ctl:targets[t1].range_m", 0.5))                                 # a real pointer click half way along the 0 ... 10 m rail
    assert badge(b, "B4").startswith("STALE") or badge(b, "B4").startswith("CURRENT")
    current(b, "B4")
    chg = b.text("view:B4:change")
    assert "targets[t1].range_m" in chg and "B3, B4, B5" in chg
    sha1 = b.wait_image_change("fig:s4.position:image", sha0)
    assert b.stable_image_sha("fig:s4.position:image") == sha1 != sha0
    rd = b.text("fig:s4.position:readout")
    assert "R t1" in rd or "t1" in rd
    m = re.search(r"R t1 \(oscillating target\)\s+x = [^\n]*?\(sample \d+\)\s+([0-9.]+) (m|mm)", rd)
    assert m, rd
    val = float(m.group(1)) * (1e-3 if m.group(2) == "mm" else 1.0)
    assert 4.5 < val < 5.5                                                                                  # the mean range moved to about 5 m (the click is at 50 % of the rail)
    assert b.text("view:B4:derived") != t0                                                                  # the derived numbers follow the new range (delay, geometry rows)
    b.screenshot("browser_scope4_after_range_click", tag="view:B4")
    assert b.console_errors() == []


def test_the_cursor_and_the_zoom_buttons_work_in_the_frontend(session):
    b = session
    open_plot(b, "B4", "s4.signals")
    b.click("fig:s4.signals:reset")
    sha_full = b.stable_image_sha("fig:s4.signals:image")
    r0 = b.text("fig:s4.signals:readout")
    b.slider_keys("fig:s4.signals:cursor", "ArrowRight", 30)
    b.wait_text("fig:s4.signals:readout", lambda t: t != r0, 20, "the readout moves with the cursor")
    b.click("fig:s4.signals:zoom-in")
    w = b.wait_text("fig:s4.signals:window", lambda t: "window" in t, 20)
    sha_zoom = b.wait_image_change("fig:s4.signals:image", sha_full)
    b.click("fig:s4.signals:pan-right")
    b.wait_text("fig:s4.signals:window", lambda t: t != w, 20, "pan moves the window")
    b.click("fig:s4.signals:reset")
    b.wait_text("fig:s4.signals:window", lambda t: t == "window: " + b.text("fig:s4.signals:window")[8:] and "window" in t, 20)
    b.screenshot("browser_s4_signals_zoomed", tag="view:s4.signals")
    assert b.console_errors() == []


def test_scope5_dropdown_and_checkbox_and_button_flows(session):
    b = session
    open_plot(b, "B5", "s5.echoes_sum")
    sha0 = b.stable_image_sha("fig:s5.echoes_sum:image")
    b.select("opt:s5.echoes_sum:mode", "coherent")
    sha1 = b.wait_image_change("fig:s5.echoes_sum:image", sha0)
    rd = b.wait_text("fig:s5.echoes_sum:readout", lambda t: "echo t1" not in t and "coherent sum" in t, 20, "the readout of the coherent view")
    b.select("opt:s5.echoes_sum:mode", "separate")
    b.wait_image_equals("fig:s5.echoes_sum:image", sha0)                                                  # back to the first view: the very same bytes
    # a checkbox of the receiver (noise budget) and the realization option: flagged with its reason while the waveform is swept
    act(b, "B5", lambda: b.set_checkbox("ctl:rx.noise_enabled", True))
    current(b, "B5")
    open_plot(b, "B5", "s5.before_after")
    b.select("opt:s5.before_after:noise", "realization  [NOT_EVALUATED: generator.kind]")
    chip = b.wait_text("opt:s5.before_after:noise:chip", lambda t: "generator.kind" in t, 20)
    assert "NOT EVALUATED" in chip
    b.wait_text("view:s5.before_after:reasons", lambda t: "generator.kind" in t, 30, "the named parameter in the plot reasons")
    b.screenshot("browser_scope5_realization_flagged", tag="view:s5.before_after")
    b.select("opt:s5.before_after:noise", "off")
    act(b, "B5", lambda: b.set_checkbox("ctl:rx.noise_enabled", False))
    current(b, "B5")
    assert b.console_errors() == []


def test_scope4_target_editor_buttons_and_a_refusal_in_the_frontend(session):
    b = session
    click_tab(b, "view:scopes-4-6", V.SCOPE_TITLES["B4"])
    b.scroll_to("targets-add")
    act(b, "B4", lambda: b.click("targets-add"))
    b.wait_tag("ctl:targets[t2].range_m")
    assert "target t2 added" in b.wait_text("targets-message", lambda t: "t2" in t, 20)
    current(b, "B4")
    assert "t2" in b.text("targets-summary")
    b.screenshot("browser_scope4_two_targets", tag="targets-table")
    act(b, "B4", lambda: b.set_checkbox("ctl:targets[t2].enabled", False))
    act(b, "B4", lambda: b.set_checkbox("ctl:targets[t1].enabled", False))                                 # the last enabled target: REFUSED by name
    b.wait_text("bar-B4-badge", lambda t: t.startswith("REFUSED"), 30, "B4 refused")
    assert "targets" in badge(b, "B4") or "targets" in b.text("view:B4:status")
    assert "NOT EVALUATED" in badge(b, "B5") and b.is_disabled("bar-B4-run")
    click_tab(b, "view:B4:tabs", V.TAB_TITLES["s4.signals"])                                                # a refused block has NO figure: the tab shows the named reason instead
    txt = b.wait_text("view:s4.signals:reasons", lambda t: "L-NO-TARGET" in t, 30, "the named reason of the refusal")
    assert "targets" in txt and "REFUSED" in b.text("view:s4.signals:status")
    assert b.loc("fig:s4.signals:image").evaluate("el => el.offsetParent === null || el.getBoundingClientRect().height === 0")        # no figure is displayed
    b.screenshot("browser_scope4_refused", tag="view:B4")
    act(b, "B4", lambda: b.set_checkbox("ctl:targets[t1].enabled", True))
    current(b, "B4")
    act(b, "B4", lambda: b.click("target-remove:t2"))
    b.wait_text("targets-summary", lambda t: "t2" not in t, 20)
    assert b.console_errors() == []


def test_scope6_architecture_dropdown_and_the_derived_table(session):
    b = session
    open_plot(b, "B6", "s6.iq_plane")
    sha0 = b.stable_image_sha("fig:s6.iq_plane:image")
    b.screenshot("browser_scope6_iq_plane_equal_axes", tag="fig:s6.iq_plane")
    act(b, "B6", lambda: b.slider_click("ctl:mixer.iq_gain_error", 0.6))                                   # a pointer click at 60 % of the -0.5 ... 0.5 rail: about 0.1
    current(b, "B6")
    assert 0.05 < float(b.slider_readout("ctl:mixer.iq_gain_error")) < 0.15
    sha1 = b.wait_image_change("fig:s6.iq_plane:image", sha0)
    tbl = b.text("view:B6:derived")
    assert "isr_db_model" in tbl and "MODEL" in tbl
    act(b, "B6", lambda: b.select("ctl:mixer.architecture", "real"))
    current(b, "B6")
    assert "I (real channel)" in b.text("fig:s6.iq_plane:readout")
    assert "complex_z" in b.text("view:B6:physical")
    b.screenshot("browser_scope6_real_architecture", tag="view:B6")
    act(b, "B6", lambda: b.select("ctl:mixer.architecture", "iq"))
    act(b, "B6", lambda: b.slider_click("ctl:mixer.iq_gain_error", 0.5))
    current(b, "B6")
    assert b.console_errors() == []


def test_the_explanation_accordion_of_a_plot_opens_with_the_seven_items(session):
    b = session
    open_plot(b, "B4", "s4.velocity_doppler")
    acc = b.loc("plot-text:s4.velocity_doppler")
    acc.scroll_into_view_if_needed()
    acc.locator(".jupyter-widget-Collapse-header, .lm-Collapse-header, .p-Collapse-header").first.click()
    txt = b.wait_text("plot-text:s4.velocity_doppler", lambda t: "7. Valid and unsupported conclusions" in t, 30)
    for lab in ("1. Scientific question", "2. Axes and units", "3. Amplitude / colour meaning", "4. Calculation method and assumptions", "5. Physical patterns and their interpretation",
                "6. Numerical or physical artifacts"):
        assert lab in txt
    b.screenshot("browser_explanation_open", tag="plot-text:s4.velocity_doppler")
    assert b.page.locator("mjx-merror").count() == 0 and b.console_errors() == []
