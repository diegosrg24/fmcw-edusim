"""A1c_view - the three scope panels in a REAL browser: headless Chromium (Playwright) on a private JupyterLab server (127.0.0.1, random port and token, stopped afterwards), one notebook
per scope (S7 IF filters, S8 ADC, S9 digital processing) built by the cells below from `lab_view_c.ScopeLab`. Real pointer / keyboard events act on the RENDERED widgets: tabs,
sliders, dropdowns, checkboxes, the Run buttons, the zoom / cursor controls, the collapsed explanation accordions (MathJax typeset); assertions read the rendered text and the bytes of the
rendered Image widgets and compare them with an INDEPENDENT run of the compute layer in this process. Screenshots for human-style review are saved under build_lab/A1c_view/screens/.

This file FAILS LOUDLY (it never skips) when the stack (playwright, Chromium, JupyterLab) is missing. Real Colab and the Colab-provided ipywidgets 7.7.1 are NOT testable here (PENDING)."""
import re
import sys
import time
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab_browser_harness as BH  # noqa: E402  (a missing stack is a collection error, never a skip)
import test_lab_view_c_common as H  # noqa: E402
from test_lab_view_c_common import K, L, U, V  # noqa: E402

pytestmark = pytest.mark.browser
SHOTS = HERE.parent / "build_lab" / "A1c_view" / "screens"
REPO = HERE.parent

SETUP = f'''
import sys
sys.path.insert(0, r"{REPO}")
from fmcwsim import lab_core as L, lab_compute_c as K, lab_ui as U, lab_view_c as V
ENV = U.guard_setup()
'''
SHORT = 'L.set_fields(L.preset_state("ref_sawtooth_iq_single_scaled_if"), [("record.n_samples", 5000)])'
FULL = 'L.preset_state("ref_sawtooth_iq_single_scaled_if")'


def build(scope, state_expr, run="True"):
    return f'''
LAB = V.ScopeLab("{scope}", state={state_expr}, debounce_s=0.4)
ROOT, CTRL, PANEL, STORE = LAB.root, LAB.ctrl, LAB.panel, LAB.store
_ = LAB.start(run={run})
'''


SHOW = "_ = U.show(ROOT, report=ENV)\n"
NOTEBOOKS = {"s7.ipynb": (SETUP, build("S7", SHORT), SHOW), "s8.ipynb": (SETUP, build("S8", SHORT), SHOW), "s9.ipynb": (SETUP, build("S9", FULL, run="False"), SHOW)}


@pytest.fixture(scope="module")
def stack_info():
    return BH.check_stack()


@pytest.fixture(scope="module")
def server(stack_info, tmp_path_factory):
    d = tmp_path_factory.mktemp("nb_view_c")
    for name, cells in NOTEBOOKS.items():
        BH.write_notebook(d / name, list(cells))
    srv = BH.JupyterLabServer(d)
    srv.start()
    try:
        yield srv
    finally:
        forced = srv.stop()
    assert forced == [], f"the server needed {len(forced)} forced kills: {forced}"
    assert srv.alive_pids() == [] and not BH.port_open(srv.port)


_OPEN = {"name": None, "errors": 0}


@pytest.fixture(scope="module")
def browser(server):
    """ONE headless Chromium for the module (Playwright's sync API allows one per process); the notebooks are opened one after the other in its single page."""
    b = BH.LabBrowser(server, shots_dir=SHOTS, viewport=(1500, 1250))
    b.__enter__()
    try:
        yield b
    finally:
        b.__exit__(None, None, None)
        _OPEN["name"] = None


def use_notebook(b, name, ready_tag):
    """Open, run and wait for the notebook `name` unless it is the one already open (the tests of one scope share its kernel and state, in file order)."""
    if _OPEN["name"] != name:
        b.open_notebook(name)
        b.collapse_sidebars()
        b.run_all()
        assert b.cell_errors() == []
        b.wait_tag(ready_tag)
        _OPEN["name"] = name
        _OPEN["errors"] = len(b.console_errors())              # errors of the page navigation / the previous kernel are not this notebook's
    return b


def no_new_errors(b):
    """No console error (and no page error) since the current notebook was opened."""
    new = b.console_errors()[_OPEN["errors"]:]
    assert new == [], new


def tab(b, title):
    """Click a tab of the scope's Tab widget by its title (a real pointer click on the rendered tab bar)."""
    loc = b.page.locator(".lm-TabBar-tab, .p-TabBar-tab", has_text=title)
    loc.first.click()


def select_containing(b, tag, text):
    """Pick the option of a rendered Dropdown whose label contains `text` (option labels may carry a '[STATUS]' suffix)."""
    sel = b.loc(tag).locator("select").first
    label = sel.evaluate("(el, t) => { const o = Array.from(el.options).find(o => o.text.replace(/\\u00a0/g, ' ').includes(t)); return o ? o.text : null; }", text)
    assert label is not None, f"no option containing {text!r} in {tag}"
    sel.select_option(label=label)


def expected_png(pid, state, options=None):
    """The PNG a fresh PlotView draws for the oracle's plot (the defaults of a panel: overlay none, cursor at the middle, the window hint of the plot)."""
    v = V.PlotView(name="expected_" + pid, block=K.SCOPE_BLOCK[K.PLOT_SCOPE[pid]], registry=U.TraceRegistry())
    v.set_plot(H.oracle_plot(pid, state, options), overlay=None)
    return v.png

def badge(b, blk):
    return b.text(f"bar-{blk}-badge")


def act_and_wait(b, blk, action, what="", timeout=90):
    """Do `action`, wait until the block's footer text changes (the change reached the page: a bare 'badge is CURRENT' could be read before it did) and then until the badge says CURRENT.
    (The footer of lab_ui names the LAST COMPUTED hash: after a return to an earlier configuration - a cache hit - it still says OBSOLETE while the badge is CURRENT; the badge decides.)"""
    prev = b.text(f"bar-{blk}-footer")
    action()
    b.wait_text(f"bar-{blk}-footer", lambda t: t != prev, timeout, what or f"{blk} change arrived")
    wait_current(b, blk, what, timeout=timeout)


def wait_disabled(b, tag, expected, timeout=20):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if b.is_disabled(tag) == expected:
            return
        time.sleep(0.1)
    raise AssertionError(f"{tag} did not become {'disabled' if expected else 'enabled'}")


def wait_current(b, blk, what="", timeout=60):
    b.wait_text(f"bar-{blk}-badge", lambda t: t.startswith("CURRENT"), timeout, what or f"{blk} CURRENT")


def expand(b, title):
    b.page.get_by_text(title, exact=False).first.click()


@pytest.fixture
def b7(browser):
    b = use_notebook(browser, "s7.ipynb", "bar-B7-badge")
    wait_current(b, "B7", "initial B7")
    return b


@pytest.fixture
def b8(browser):
    b = use_notebook(browser, "s8.ipynb", "bar-B8-badge")
    wait_current(b, "B8", "initial B8")
    return b


@pytest.fixture
def b9(browser):
    return use_notebook(browser, "s9.ipynb", "bar-B9-badge")


# ============================================================================================================ scope 7
def test_scope_7_renders_with_its_controls_tabs_and_no_console_error(b7):
    b = b7
    for t in ("ctl:if_chain.lpf_fc_hz", "ctl:if_chain.lpf_family", "ctl:if_chain.hpf_enabled", "ctl:record.fs_hz", "bar-B7-run", "scope:S7:tabs", "scope:S7:derived", "scope:S7:conditions",
              "fig:s7_response:image", "plot-text:s7_response", "scope:S7:top", "view:s7_spectrum_window"):
        assert b.loc(t).count() == 1, t
    assert badge(b, "B7").startswith("CURRENT") and "cost class: auto" in b.text("bar-B7-cost")
    assert len(b.image_bytes("fig:s7_response:image")) > 5000 and b.image_bytes("fig:s7_response:image")[:4] == b"\x89PNG"
    no_new_errors(b)
    assert b.blocked == []
    top = b.text("scope:S7:top")
    assert "Scientific question" in top and "Objective" in top
    b.screenshot("browser_s7_01_top", full=False)
    b.screenshot("browser_s7_01_response", tag="scope:S7:tabs")


def test_scope_7_every_primary_tab_shows_a_figure_whose_png_is_the_plotview_render(b7):
    b = b7
    st = H.short_saw()
    for pid, title in (("s7_response", "Response"), ("s7_waveform", "Waveform"), ("s7_spectrum", "Spectrum"), ("s7_beat", "Beat frequency"), ("s7_spectrogram", "Spectrogram"),
                       ("s7_iq", "I/Q plane"), ("s7_phase_delay", "Phase / delay"), ("s7_impulse_step", "Impulse / step")):
        tab(b, title)
        b.wait_tag(f"fig:{pid}:image")
        # the image the page shows is byte-identical to the render of an independent run of the same plot in a fresh PlotView (same data, window hint, options: the rendering is deterministic)
        ref = expected_png(pid, st)
        import hashlib
        b.wait_image_equals(f"fig:{pid}:image", hashlib.sha256(ref).hexdigest(), timeout=40)
        b.screenshot(f"browser_s7_02_{pid}", tag=f"plot:{pid}")
    no_new_errors(b)


def test_scope_7_a_shared_time_base_field_recomputes_the_scope_and_the_figure_is_the_new_one(b7):
    b = b7
    tab(b, "Spectrum")
    b.wait_tag("fig:s7_spectrum:flag")
    sha_cur = b.stable_image_sha("fig:s7_spectrum:image")
    act_and_wait(b, "B7", lambda: b.set_float_text("ctl:record.fs_hz", "6"), "B7 recomputed for f_s = 6 kHz")          # display unit kHz: 6 kHz
    st = L.set_fields(H.short_saw(), [("record.fs_hz", 6000.0)])
    b.wait_image_equals("fig:s7_spectrum:image", __import__("hashlib").sha256(expected_png("s7_spectrum", st)).hexdigest(), timeout=40)
    assert b.text("fig:s7_spectrum:flag") == "" and "STALE" not in b.text("fig:s7_spectrum:readout")
    d = H.oracle_derived("S7", st)
    b.wait_text("scope:S7:derived", lambda t: V.format_value(d["nyquist_hz"].value, "Hz") in t, 20, "Nyquist frequency of the new sampling rate")          # closed form: f_s / 2 = 3 kHz
    assert d["nyquist_hz"].value == 3000.0
    act_and_wait(b, "B7", lambda: b.set_float_text("ctl:record.fs_hz", "8"), "B7 back at 8 kHz")
    b.wait_image_equals("fig:s7_spectrum:image", __import__("hashlib").sha256(expected_png("s7_spectrum", H.short_saw())).hexdigest(), timeout=40)


def test_scope_7_dropdown_checkbox_refusal_and_disabled_controls_in_the_rendered_page(b7):
    b = b7
    tol0 = L.preset_state("ref_sawtooth_iq_single_scaled_if").if_chain.output_tolerance_v
    assert b.is_disabled("ctl:if_chain.hpf_fc_hz")                                       # inactive: the high-pass is off
    b.set_checkbox("ctl:if_chain.hpf_enabled", True)
    wait_disabled(b, "ctl:if_chain.hpf_fc_hz", False)
    # this reference chain with an AC-coupling high-pass: the engine refuses by name (the DERIVED output bound exceeds the declared tolerance): nothing is drawn as a result
    msg = b.wait_text("bar-B7-badge", lambda t: t.startswith("REFUSED") and "output_tolerance_v" in t, 90, "B7 REFUSED by the engine with the named parameter")
    tab(b, "Waveform")
    st_msg = b.wait_text("plot-status:s7_waveform", lambda t: "REFUSED" in t and "output_tolerance_v" in t, 20, "the figure is replaced by the reason")
    assert b.loc("fig:s7_waveform:image").is_visible() is False
    b.screenshot("browser_s7_04a_refused", tag="plot:s7_waveform")
    # raising the declared tolerance is the user's decision (a control of the block): the chain then runs and the bound is reported, never certified
    act_and_wait(b, "B7", lambda: b.set_float_text("ctl:if_chain.output_tolerance_v", "20"), "B7 with the high-pass and the raised tolerance")
    act_and_wait(b, "B7", lambda: select_containing(b, "ctl:if_chain.lpf_family", "bessel"), "B7 with a Bessel low-pass")
    tab(b, "Response")
    st = L.set_fields(H.short_saw(), [("if_chain.hpf_enabled", True), ("if_chain.output_tolerance_v", 20.0), ("if_chain.lpf_family", "bessel")])
    d = H.oracle_derived("S7", st)
    desc = d["chain_description"].value
    txt = b.wait_text("scope:S7:derived", lambda t: desc in t, 20, "derived table of the Bessel / high-pass chain")
    assert "bessel" in txt.lower() and desc in txt and d["dc_blocked"].value is True
    assert b.wait_image_equals("fig:s7_response:image", __import__("hashlib").sha256(expected_png("s7_response", st)).hexdigest(), timeout=40)
    act_and_wait(b, "B7", lambda: select_containing(b, "ctl:if_chain.lpf_family", "butterworth"), "back to a Butterworth low-pass")
    act_and_wait(b, "B7", lambda: b.set_checkbox("ctl:if_chain.hpf_enabled", False), "B7 without the high-pass")
    act_and_wait(b, "B7", lambda: b.set_float_text("ctl:if_chain.output_tolerance_v", f"{tol0:g}"), "B7 back at the reference tolerance")
    wait_disabled(b, "ctl:if_chain.hpf_fc_hz", True)
    b.screenshot("browser_s7_04_controls", tag="scope:S7:controls")


def test_scope_7_view_option_changes_the_figure_without_staling_the_block(b7):
    b = b7
    tab(b, "Spectrum")
    sha0 = b.stable_image_sha("fig:s7_spectrum:image")
    expand(b, "Display options")
    b.wait_tag("view:s7_spectrum_window")
    select_containing(b, "view:s7_spectrum_window", "rectangular")
    sha1 = b.wait_image_change("fig:s7_spectrum:image", sha0)
    assert sha1 != sha0 and badge(b, "B7").startswith("CURRENT") and "OBSOLETE" not in b.text("bar-B7-footer")
    select_containing(b, "view:s7_spectrum_window", "hann")
    b.wait_image_equals("fig:s7_spectrum:image", sha0)
    b.screenshot("browser_s7_05_view_settings", tag="scope:S7:view-settings")


def test_scope_7_zoom_and_cursor_inspection_on_a_rendered_figure(b7):
    b = b7
    tab(b, "Spectrum")
    b.wait_tag("fig:s7_spectrum:zoom-in")
    sha0 = b.stable_image_sha("fig:s7_spectrum:image")
    w0 = b.text("fig:s7_spectrum:window")
    b.click("fig:s7_spectrum:zoom-in")
    w1 = b.wait_text("fig:s7_spectrum:window", lambda t: t != w0, 10, "window after zoom")
    assert b.wait_image_change("fig:s7_spectrum:image", sha0) != sha0 and w1 != w0
    b.click("fig:s7_spectrum:reset")
    b.wait_text("fig:s7_spectrum:window", lambda t: t == w0, 10, "window after reset")
    b.slider_keys("fig:s7_spectrum:cursor", "ArrowRight", 30)
    txt = b.wait_text("fig:s7_spectrum:readout", lambda t: "cursor at x" in t and "sample" in t, 10, "cursor readout")
    st = H.short_saw()
    pl = H.oracle_plot("s7_spectrum", st)
    j = int(re.search(r"input.*?\(sample (\d+)\)", txt).group(1))
    s = pl.get("input")
    assert U.eng_format(float(s.y[j]), s.y_unit) in txt                                    # the readout is the oracle's sample value (nearest sample, full resolution)
    b.set_checkbox("fig:s7_spectrum:show:output", False)
    b.wait_text("fig:s7_spectrum:readout", lambda t: "output" not in t.replace("analytic", ""), 10, "output hidden")
    b.set_checkbox("fig:s7_spectrum:show:output", True)
    b.screenshot("browser_s7_06_cursor", tag="plot:s7_spectrum")


def test_scope_7_explanations_open_collapsed_and_typeset_equations(b7):
    b = b7
    b.scroll_to("scope:S7:theory")
    b.page.get_by_text("Theory of this scope", exact=False).first.click()                  # the sections are nested in ONE collapsed 'Theory' bar
    b.page.get_by_text("Equations", exact=True).first.click()
    t0 = time.time()
    while b.math_count("scope:S7:sections") == 0 and time.time() - t0 < 25:
        time.sleep(0.2)
    assert b.math_count("scope:S7:sections") >= 1, "the equation was not typeset by MathJax"
    b.screenshot("browser_s7_07_equations", tag="scope:S7")
    tab(b, "Response")
    b.scroll_to("plot-text:s7_response")
    b.page.get_by_text("About this plot", exact=False).first.click()
    txt = b.wait_text("plot-text:s7_response", lambda t: "7. Valid and unsupported conclusions" in t, 20, "plot explanation")
    for item in ("1. Scientific question", "2. Axes and units", "3. Amplitude / colour meaning", "4. Calculation method and assumptions", "5. Physical patterns and their interpretation",
                 "6. Numerical or physical artifacts"):
        assert item in txt, item
    b.screenshot("browser_s7_08_plot_text", tag="plot-text:s7_response")
    no_new_errors(b)


def test_scope_7_the_refusal_text_disappears_when_a_valid_value_is_entered_in_the_rendered_page(b7):
    """finding ui-A1c-F06 in the REAL frontend: the REFUSED chip of the control and the lab message line do not stay next to a CURRENT result."""
    b = b7
    order0 = L.preset_state("ref_sawtooth_iq_single_scaled_if").if_chain.lpf_order
    b.set_float_text("ctl:if_chain.lpf_order", "0")
    b.wait_text("row:if_chain.lpf_order", lambda t: "REFUSED" in t, 20, "the refused order is flagged on its control")
    b.wait_text("lab-message", lambda t: "REFUSED" in t and "lpf_order" in t, 20, "the refusal reaches the message line")
    assert badge(b, "B7").startswith("CURRENT")                                            # nothing was applied: the result is the previous, still current, one
    act_and_wait(b, "B7", lambda: b.set_float_text("ctl:if_chain.lpf_order", str(order0 + 1)), "B7 with a valid order")
    assert "REFUSED" not in b.text("row:if_chain.lpf_order") and "REFUSED" not in b.text("lab-message")
    b.screenshot("browser_s7_09_refusal_cleared", tag="row:if_chain.lpf_order")
    act_and_wait(b, "B7", lambda: b.set_float_text("ctl:if_chain.lpf_order", str(order0)), "B7 back at the reference order")
    no_new_errors(b)


def test_scope_7_cutoff_slider_marks_stale_then_recomputes_and_the_corner_is_the_one_shown(b7):
    """The slider is the LAST scope-7 interaction (its corner is not restored: the log slider has no text field). The key presses are not counted (the controller echoes the state to the
    slider and a quick sequence may lose steps); the assertions are about consistency: the rendered readout of the control, the corner the compute layer reports, the figure."""
    b = b7
    tab(b, "Spectrum")
    b.wait_tag("fig:s7_spectrum:image")
    sha0 = b.stable_image_sha("fig:s7_spectrum:image")
    assert b.slider_readout("ctl:if_chain.lpf_fc_hz").startswith("3")                 # 3 kHz of the scaled scene (display unit kHz)
    act_and_wait(b, "B7", lambda: b.slider_keys("ctl:if_chain.lpf_fc_hz", "ArrowLeft", 10), "B7 recomputed after the slider")
    fc_txt = b.slider_readout("ctl:if_chain.lpf_fc_hz")
    r_khz = float(re.search(r"[0-9.]+", fc_txt).group(0))
    assert 0.03 < r_khz < 3.0                                                         # the corner moved down
    sha1 = b.wait_image_change("fig:s7_spectrum:image", sha0)
    assert sha1 != sha0
    # the compute layer reports the corner of the slider (4 digits: the same rounding as the readout) and the chain is current for it
    txt = b.wait_text("scope:S7:derived", lambda t: f"{r_khz:g} kHz" in t, 20, "corner in the derived table")
    assert "OBSOLETE" not in b.text("bar-B7-footer") and "(current)" in b.text("bar-B7-footer")
    assert b.text("fig:s7_spectrum:flag") == ""
    b.screenshot("browser_s7_03_after_slider", tag="plot:s7_spectrum")
    act_and_wait(b, "B7", lambda: b.slider_keys("ctl:if_chain.lpf_fc_hz", "End"), "B7 with the corner at the end of the slider")          # 300 kHz, far above Nyquist
    b.wait_text("scope:S7:validity", lambda t: "S7-C6" in t, 20, "the corner above f_s / 2 violates S7-C6")
    assert re.search(r"S7-C6\s+analog corner not above f_s / 2 \(necessary, not sufficient\)\s+VIOLATED", b.text("scope:S7:conditions"))
    b.screenshot("browser_s7_04_validity_violated", tag="scope:S7:analysis")


# ============================================================================================================ scope 8
def test_scope_8_examples_derived_values_and_individual_iq_channels(b8):
    b = b8
    assert b.loc("adc-example-apply").count() == 1 and badge(b, "B8").startswith("CURRENT")
    tab(b, "Sampling")
    b.wait_tag("fig:s8_sampling:image")
    sha0 = b.stable_image_sha("fig:s8_sampling:image")
    select_containing(b, "adc-example", "1.1 V")
    b.click("adc-example-apply")
    b.wait_text("bar-B8-badge", lambda t: t.startswith("STALE") or t.startswith("CURRENT"), 10)
    wait_current(b, "B8", "B8 with the 1.1 V converter")
    st = H.short_saw(("adc.n_bits", 10), ("adc.v_ref_v", 1.1), ("adc.input_range", "unipolar"), ("adc.offset_v", 0.55))
    d = H.oracle_derived("S8", st)
    txt = b.wait_text("scope:S8:derived", lambda t: V.format_value(d["lsb_v"].value, "V") in t, 20, "LSB of the 1.1 V example")
    assert V.format_value(d["lsb_v"].value, "V") in txt and "1024" in txt                                      # closed form: 1.1 V / 2^10
    assert "applied" in b.text("adc-example-message")
    assert b.wait_image_change("fig:s8_sampling:image", sha0) != sha0
    # the I and Q channels are individual traces: each has its own visibility box
    sha_b = b.stable_image_sha("fig:s8_sampling:image")
    b.set_checkbox("fig:s8_sampling:show:analog Q", False)
    assert b.wait_image_change("fig:s8_sampling:image", sha_b) != sha_b
    b.set_checkbox("fig:s8_sampling:show:analog Q", True)
    b.screenshot("browser_s8_01_sampling", tag="plot:s8_sampling")
    for pid, title in (("s8_quantized", "Quantized"), ("s8_spectra", "Spectra"), ("s8_error", "Error"), ("s8_transfer", "Transfer curve")):
        tab(b, title)
        b.wait_tag(f"fig:{pid}:image")
        t0 = time.time()
        while len(b.image_bytes(f"fig:{pid}:image")) < 3000 and time.time() - t0 < 20:
            time.sleep(0.2)
        assert b.image_bytes(f"fig:{pid}:image")[:4] == b"\x89PNG"
        b.screenshot(f"browser_s8_02_{pid}", tag=f"plot:{pid}")
    b.screenshot("browser_s8_03_examples_and_controls", tag="scope:S8:controls")
    no_new_errors(b)


def test_scope_8_an_unchecked_bias_removes_the_bias_and_the_biased_example_is_judged_on_the_quantizer_input(b8):
    """A1c fix pass (ui-A1c-F01, sci-A1c-F1) in the REAL frontend: the 5 V example with its 2.5 V bias is inside the converter range (headroom > 0, S8-C2 SATISFIED, the quantization error
    plot is the rounding error), unchecking the box and applying again removes the bias (offset 0 V: S8-C2 VIOLATED), and the message follows the resulting state."""
    b = b8
    select_containing(b, "adc-example", "5 V reference")
    b.set_checkbox("adc-example-bias", True)
    time.sleep(0.5)                                                                           # the kernel receives the dropdown / checkbox change before the button message
    b.click("adc-example-apply")
    b.wait_text("adc-example-message", lambda t: "5 V reference" in t, 20, "the 5 V example is applied")
    wait_current(b, "B8", "B8 with the biased 5 V converter")
    st = H.short_saw(("adc.n_bits", 10), ("adc.v_ref_v", 5.0), ("adc.input_range", "unipolar"), ("adc.offset_v", 2.5))
    d = H.oracle_derived("S8", st)
    assert d["i_no_overload"].value is True and d["i_saturation_headroom_db"].value > 5.0
    b.wait_text("adc-example-message", lambda t: "DC offset" in t and "2.5" in t, 10, "message of the biased example")
    txt = b.wait_text("scope:S8:conditions", lambda t: re.search(r"S8-C2\s+no saturation\s+SATISFIED", t) is not None, 20, "S8-C2 satisfied with the bias")
    assert re.search(r"S8-C2\s+no saturation\s+SATISFIED", txt)
    tab(b, "Error")
    b.wait_tag("fig:s8_error:image")
    sha = b.stable_image_sha("fig:s8_error:image")
    b.screenshot("browser_s8_05_biased_example_error", tag="plot:s8_error")
    b.set_checkbox("adc-example-bias", False)                                                   # unchecked AFTER a biased apply
    b.click("adc-example-apply")
    wait_current(b, "B8", "B8 with the bias removed")
    b.wait_text("adc-example-message", lambda t: "offset 0 V" in t and "DC offset" not in t, 10, "message of the unbiased example")
    txt = b.wait_text("scope:S8:conditions", lambda t: re.search(r"S8-C2\s+no saturation\s+VIOLATED", t) is not None, 20, "S8-C2 violated without the bias")
    assert re.search(r"S8-C2\s+no saturation\s+VIOLATED", txt)
    assert b.wait_image_change("fig:s8_error:image", sha) != sha                              # the rounding-error figure of the clipped converter is another figure
    b.set_checkbox("adc-example-bias", True)
    no_new_errors(b)


def test_scope_8_validity_table_flags_a_clipping_converter(b8):
    b = b8
    b.set_float_text("ctl:adc.v_ref_v", "0.05")
    wait_current(b, "B8", "B8 with a 50 mV reference")
    txt = b.wait_text("scope:S8:validity", lambda t: "S8-C2" in t, 20, "hard condition violated")
    assert "hard" in txt and "S8-C2" in b.text("scope:S8:conditions")
    assert re.search(r"S8-C2\s+no saturation\s+VIOLATED", b.text("scope:S8:conditions"))
    b.screenshot("browser_s8_04_validity", tag="scope:S8:analysis")


# ============================================================================================================ scope 9
def test_scope_9_run_button_routes_unsupported_plots_and_the_cfar_run(b9):
    b = b9
    assert badge(b, "B9").startswith("NOT COMPUTED") and "cost class: run" in b.text("bar-B9-cost")
    b.wait_tag("plot-status:s9_matrix")
    assert "NOT COMPUTED" in b.text("plot-status:s9_matrix")
    current = b.loc("scope:S9:tabs").locator(".lm-TabBar-tab.lm-mod-current, .p-TabBar-tab.p-mod-current").first          # the panel opens on the range profile, not on the raw matrix
    assert "Range profile" in current.inner_text()
    b.screenshot("browser_s9_00_first_view", full=False)
    b.click("bar-B9-run")
    wait_current(b, "B9", "B9 after Run", timeout=120)
    st = H.preset(H.SAW)
    tab(b, "Matrix")
    b.wait_tag("fig:s9_matrix:image")
    t0 = time.time()
    while len(b.image_bytes("fig:s9_matrix:image")) < 5000 and time.time() - t0 < 20:         # the matrix tab is no longer the one drawn at Run time: it is rendered when selected
        time.sleep(0.2)
    assert len(b.image_bytes("fig:s9_matrix:image")) > 5000
    d = H.oracle_derived("S9", st)
    txt = b.wait_text("scope:S9:derived", lambda t: V.format_value(d["range_resolution_m"].value, "m") in t, 30, "derived table")
    for name in ("doppler_resolution_hz", "velocity_resolution_mps", "oscillation_frequency_hz", "simulated_oscillation_frequency_hz"):
        assert V.format_value(d[name].value, d[name].unit) in txt, name
    assert "SIMULATED TRUTH" in txt
    b.screenshot("browser_s9_01_matrix", tag="plot:s9_matrix")
    for pid, title in (("s9_range_profile", "Range profile"), ("s9_doppler", "Doppler"), ("s9_displacement", "Displacement"), ("s9_motion_spectrum", "Motion spectrum")):
        tab(b, title)
        b.wait_tag(f"fig:{pid}:image")
        t0 = time.time()
        while len(b.image_bytes(f"fig:{pid}:image")) < 3000 and time.time() - t0 < 20:
            time.sleep(0.2)
        assert b.image_bytes(f"fig:{pid}:image")[:4] == b"\x89PNG"
        b.screenshot(f"browser_s9_02_{pid}", tag=f"plot:{pid}")
    # a plot the route cannot produce has NO tab (review ped-recheck-F06): it is listed, with the reason, under the tabs
    assert b.page.locator(".lm-TabBar-tab, .p-TabBar-tab").filter(has_text="Range-Doppler").count() == 0
    msg = b.page.evaluate("(cls) => document.querySelector('.' + cls).textContent", BH.tag_class("scope:S9:not-offered"))
    assert "Range-Doppler" in msg and "does not produce this plot" in msg and "range_doppler" in msg and "CA-CFAR" in msg
    b.screenshot("browser_s9_03_not_applicable", tag="scope:S9:not-offered")
    # choose the range-Doppler route: the block is stale until Run; the map and the CFAR button appear
    select_containing(b, "ctl:dsp.route", "range_doppler")
    b.wait_text("bar-B9-badge", lambda t: t.startswith("STALE"), 10, "B9 stale after the route change")
    tab(b, "Matrix")
    b.wait_text("fig:s9_matrix:flag", lambda t: "STALE" in t, 10, "the obsolete matrix is flagged STALE (a 'run' block is not recomputed automatically)")
    b.click("bar-B9-run")
    wait_current(b, "B9", "B9 with range_doppler", timeout=120)
    tab(b, "Range-Doppler")
    b.wait_tag("fig:s9_rd_map:image")
    t0 = time.time()
    while len(b.image_bytes("fig:s9_rd_map:image")) < 3000 and time.time() - t0 < 20:
        time.sleep(0.2)
    assert b.image_bytes("fig:s9_rd_map:image")[:4] == b"\x89PNG"
    b.wait_image_equals("fig:s9_rd_map:image", __import__("hashlib").sha256(expected_png("s9_rd_map", H.with_route(H.SAW, "range_doppler"))).hexdigest(), timeout=40)
    b.screenshot("browser_s9_04_range_doppler", tag="plot:s9_rd_map")
    tab(b, "CA-CFAR")
    b.wait_tag("plot-run:s9_cfar")
    assert "NEEDS RUN" in b.text("plot-status:s9_cfar")
    b.click("plot-run:s9_cfar")
    b.wait_text("plot-status:s9_cfar", lambda t: "REFUSED" in t and "sum_rtol" in t, 60, "the engine refuses the default tolerance by name")
    b.screenshot("browser_s9_05_cfar_refused", tag="plot:s9_cfar")
    no_new_errors(b)


def test_scope_9_zero_padding_changes_the_grid_not_the_cell(b9):
    b = b9
    act_and_wait(b, "B9", lambda: select_containing(b, "ctl:dsp.route", "fmcw_displacement"), "B9 with the displacement route (a configuration computed before: the cache answers)", timeout=120)
    r0 = b.text("scope:S9:resolution")
    assert "Zero padding does not improve the physical resolution" in r0
    st = H.preset(H.SAW)
    d0 = H.oracle_derived("S9", st)
    assert V.format_value(d0["range_resolution_m"].value, "m") in r0 and V.format_value(d0["range_bin_spacing_m"].value, "m") in r0
    b.set_checkbox("ctl:dsp.n_fft:auto", False)
    b.set_float_text("ctl:dsp.n_fft", "4096")
    b.wait_text("bar-B9-badge", lambda t: t.startswith("STALE"), 20, "B9 stale after the FFT length change")
    b.click("bar-B9-run")
    wait_current(b, "B9", "B9 with N_FFT = 4096", timeout=120)
    st2 = L.set_fields(st, [("dsp.n_fft", 4096)])
    d2 = H.oracle_derived("S9", st2)
    r1 = b.wait_text("scope:S9:resolution", lambda t: V.format_value(d2["range_bin_spacing_m"].value, "m") in t, 30, "grid spacing after zero padding")
    assert V.format_value(d2["range_resolution_m"].value, "m") in r1 and d2["range_resolution_m"].value == d0["range_resolution_m"].value        # the cell is unchanged
    assert d2["range_bin_spacing_m"].value == pytest.approx(d0["range_bin_spacing_m"].value / 4, rel=1e-12)
    b.screenshot("browser_s9_06_zero_padding", tag="scope:S9:extras")
    no_new_errors(b)

