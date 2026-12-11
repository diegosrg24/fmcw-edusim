"""A0b - the lab UI in a REAL browser: headless Chromium (Playwright) on a private JupyterLab server (127.0.0.1, random port and token), the minimal NB-LAB-like demo notebook of
tests/lab_kernel_harness.py. One slider, one dropdown, one checkbox, one Run button, the stale indicator, zoom, the cursor readout, the target table and the HTMLMath panels are exercised
through real pointer / keyboard events in the RENDERED frontend; assertions read rendered text and Image bytes and compare the plotted law with a direct fmcwsim call.

This file FAILS LOUDLY (it never skips) when the stack (playwright, Chromium, JupyterLab) is missing. Real Colab and the Colab-provided ipywidgets 7.7.1 are NOT testable here (PENDING).
Screenshots for human-style review are saved under build_lab/A0b/screens/ (browser_*.png)."""
import re
import sys
import time
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab_browser_harness as BH  # noqa: E402  (importing playwright-dependent code at module level on purpose: a missing stack is a collection error, not a skip)
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import waveform as WF  # noqa: E402

pytestmark = pytest.mark.browser
SHOTS = HERE.parent / "build_lab" / "A0b" / "screens"


@pytest.fixture(scope="module")
def stack_info():
    return BH.check_stack()                                                     # raises AssertionError naming what is missing: a loud failure


@pytest.fixture(scope="module")
def session(stack_info, tmp_path_factory):
    d = tmp_path_factory.mktemp("nb_lab_demo")
    BH.make_demo_notebook(d)
    srv = BH.JupyterLabServer(d)
    srv.start()
    try:
        with BH.LabBrowser(srv, shots_dir=SHOTS, viewport=(1500, 1100)) as b:
            b.open_notebook("demo_lab.ipynb")
            b.collapse_sidebars()
            yield b
    finally:
        forced = srv.stop()
    assert forced == [], f"the server needed {len(forced)} forced kills: {forced}"
    assert srv.alive_pids() == [] and not BH.port_open(srv.port)


@pytest.fixture
def lab(session):
    """A freshly executed demo (every cell re-run, so each test starts from the default scene)."""
    session.run_all()
    assert session.cell_errors() == []
    session.wait_tag("bar-B1-badge")
    session.wait_text("bar-B1-badge", lambda t: t.startswith("CURRENT"), 30, "initial B1")
    session.wait_text("bar-B4-badge", lambda t: t.startswith("CURRENT"), 30, "initial B4")
    n_err = len(session.console_errors())
    yield session
    assert len(session.console_errors()) == n_err, session.console_errors()     # no new console error during the test


def f_inst(bw_hz, kind="sawtooth"):
    cfg = WF.ChirpConfig(2.1475e9, bw_hz, 20e-3, 0.0, kind, 101e6, 0.0)
    T = 2.0 * (20e-3 if kind == "sawtooth" else 40e-3)
    t = WF.time_axis(T, 4000.0 / T)
    return t, WF.inst_frequency(t, cfg)


def badge(b, blk):
    return b.text(f"bar-{blk}-badge")


# ---------------------------------------------------------------------------------------------------------------- rendering
def test_the_demo_renders_without_console_errors_and_only_local_requests(lab):
    b = lab
    for t in ("ctl:generator.bandwidth_hz", "ctl:generator.kind", "ctl:targets[t1].enabled", "bar-B2-run", "fig:b1:image", "fig:b1:cursor", "fig:b4:image", "targets-add",
              "reset-button", "scope:demo", "plot-text:demo.b1"):
        assert b.loc(t).count() == 1, t
    assert badge(b, "B2").startswith("NOT COMPUTED") and "cost class: run" in b.text("bar-B2-cost")
    assert b.console_errors() == [] and b.blocked == []
    assert len(b.image_bytes("fig:b1:image")) > 5000 and b.image_bytes("fig:b1:image")[:4] == b"\x89PNG"
    b.screenshot("browser_01_initial_top", full=False)
    b.screenshot("browser_01_b1_figure", tag="fig:b1")


def test_htmlmath_panels_render_equations_and_open_collapsed_accordions(lab):
    b = lab
    assert "Demo scope" in b.text("scope:demo:top") and b.math_count("scope:demo") >= 0
    b.scroll_to("scope:demo:sections")
    b.page.get_by_text("Equations", exact=True).first.click()
    t0 = time.time()
    while b.math_count("scope:demo:sections") == 0 and time.time() - t0 < 20:
        time.sleep(0.2)
    assert b.math_count("scope:demo:sections") >= 1, "the equation was not typeset by MathJax"
    b.screenshot("browser_02_equations", tag="scope:demo")
    b.scroll_to("plot-text:demo.b1")
    b.page.get_by_text("About this plot", exact=False).first.click()
    txt = b.wait_text("plot-text:demo.b1", lambda t: "7. Valid and unsupported conclusions" in t, 20, "plot explanation")
    for lab_ in ("1. Scientific question", "2. Axes and units", "3. Amplitude / colour meaning", "4. Calculation method and assumptions", "5. Physical patterns and their interpretation",
                 "6. Numerical or physical artifacts"):
        assert lab_ in txt, lab_
    b.screenshot("browser_02_plot_text", tag="plot-text:demo.b1")


# ---------------------------------------------------------------------------------------------------------------- slider: stale appears and clears, the plotted law changes
def test_slider_marks_stale_then_recomputes_and_the_plot_is_the_new_vco_law(lab):
    b = lab
    sha0 = b.stable_image_sha("fig:b1:image")
    assert b.slider_readout("ctl:generator.bandwidth_hz").startswith("505")
    b.slider_keys("ctl:generator.bandwidth_hz", "ArrowRight", 20)                   # 20 x 5 MHz
    b.wait_text("bar-B1-badge", lambda t: t.startswith("STALE") or t.startswith("CURRENT"), 10)
    b.wait_text("bar-B1-badge", lambda t: t.startswith("CURRENT"), 20, "B1 recomputed")
    assert b.slider_readout("ctl:generator.bandwidth_hz").startswith("605")
    sha1 = b.wait_image_change("fig:b1:image", sha0)
    assert sha1 != sha0
    t, f = f_inst(605e6)
    def shows_oracle(s):                                                            # the readout widget is updated right after the image: poll
        jj = int(re.search(r"sample (\d+)", s).group(1))
        return abs(float(re.search(r"([0-9.]+) GHz", s).group(1)) * 1e9 - f[jj]) <= 6e-4 * f[jj]
    txt = b.wait_text("fig:b1:readout", shows_oracle, 10, "readout equal to the oracle")      # the readout is the oracle's sample value (4 significant digits)
    j = int(re.search(r"sample (\d+)", txt).group(1))
    assert abs(j - 1999) <= 1 and "OBSOLETE" not in b.text("bar-B1-footer") and "(current)" in b.text("bar-B1-footer")
    st = L.set_field(L.default_state("lab_class_example"), "generator.bandwidth_hz", 6.05e8)
    assert f"hash {L.block_hash(st, 'B1')[:12]}" in b.text("bar-B1-footer")
    b.screenshot("browser_03_after_slider", tag="fig:b1")


def test_the_stale_indicator_is_visible_while_a_result_is_obsolete(lab):
    b = lab
    b.click("bar-B2-run")
    b.wait_text("bar-B2-badge", lambda t: t.startswith("CURRENT"), 30, "B2 run")
    sha_cur = b.stable_image_sha("fig:b2:image")
    b.slider_keys("ctl:generator.bandwidth_hz", "ArrowLeft", 10)
    b.wait_text("bar-B2-badge", lambda t: t.startswith("STALE"), 10, "B2 stale")
    assert "OBSOLETE" in b.text("bar-B2-footer")
    b.wait_text("fig:b2:flag", lambda t: "STALE" in t, 10, "stale flag chip")
    sha_stale = b.wait_image_change("fig:b2:image", sha_cur)                          # the figure is redrawn with the STALE watermark
    b.wait_text("fig:b2:readout", lambda t: "STALE" in t, 10, "stale readout")
    time.sleep(1.0)                                                                  # B2 is a 'run' block: it is NOT recomputed automatically
    assert badge(b, "B2").startswith("STALE") and b.image_sha("fig:b2:image") == sha_stale
    b.screenshot("browser_04_b2_stale", tag="fig:b2")
    b.click("bar-B2-run")
    b.wait_text("bar-B2-badge", lambda t: t.startswith("CURRENT"), 30, "B2 current again")
    b.wait_text("fig:b2:flag", lambda t: t == "", 10, "flag cleared")
    b.wait_text("fig:b2:readout", lambda t: "STALE" not in t, 10, "readout cleared")
    assert b.image_sha("fig:b2:image") not in (sha_cur, sha_stale)


# ---------------------------------------------------------------------------------------------------------------- dropdown, checkbox, refusals
def test_dropdown_changes_the_waveform_and_a_refused_choice_is_flagged(lab):
    b = lab
    sha0 = b.stable_image_sha("fig:b1:image")
    b.select("ctl:generator.kind", "triangle")
    b.wait_text("bar-B1-badge", lambda t: t.startswith("CURRENT"), 20, "triangle")
    sha_tri = b.wait_image_change("fig:b1:image", sha0)
    t, f = f_inst(505e6, "triangle")
    assert abs(float(t[-1]) - 0.08) < 1e-3                                           # two triangle periods of 2 x 20 ms
    b.select("ctl:generator.kind", "cw")                                             # refused at run by the demo block, with the named parameter
    b.wait_text("bar-B1-badge", lambda t: t.startswith("REFUSED"), 20, "REFUSED")
    assert "generator.kind" in badge(b, "B1") and "REFUSED" in b.text("lab-message")
    assert b.is_disabled("ctl:generator.bandwidth_hz") and b.is_disabled("ctl:generator.chirp_s")    # inactive for a CW generator
    sha_ref = b.wait_image_change("fig:b1:image", sha_tri)
    b.wait_text("fig:b1:flag", lambda t: "REFUSED" in t, 10, "refused flag chip")
    b.screenshot("browser_05_refused", tag="fig:b1")
    b.select("ctl:generator.kind", "sawtooth")
    b.wait_text("bar-B1-badge", lambda t: t.startswith("CURRENT"), 20, "back to sawtooth")
    assert not b.is_disabled("ctl:generator.bandwidth_hz")
    b.wait_image_equals("fig:b1:image", sha0)                                         # the same configuration draws the same bytes


def test_checkbox_disables_the_only_target_and_the_block_is_refused_with_the_project_status(lab):
    b = lab
    sha0 = b.stable_image_sha("fig:b4:image")
    b.set_checkbox("ctl:targets[t1].enabled", False)
    b.wait_text("bar-B4-badge", lambda t: t.startswith("REFUSED"), 15, "no target")
    assert "no enabled target" in b.text("bar-B4-note") and "REFUSED" in b.text("bar-B4-note")
    assert b.is_disabled("bar-B4-run")
    b.set_checkbox("ctl:targets[t1].enabled", True)
    b.wait_text("bar-B4-badge", lambda t: t.startswith("CURRENT"), 20, "B4 back")
    b.wait_image_equals("fig:b4:image", sha0)


# ---------------------------------------------------------------------------------------------------------------- Run button
def test_run_button_computes_the_expensive_block_and_the_footer_names_its_configuration(lab):
    b = lab
    assert badge(b, "B2").startswith("NOT COMPUTED") and not b.is_disabled("bar-B2-run")
    sha0 = b.image_sha("fig:b2:image") if b.loc("fig:b2:image").count() else ""
    b.click("bar-B2-run")
    b.wait_text("bar-B2-badge", lambda t: t.startswith("CURRENT"), 40, "B2 Run")
    st = L.default_state("lab_class_example")
    assert f"hash {L.block_hash(st, 'B2')[:12]} (current)" in b.text("bar-B2-footer")
    assert b.image_sha("fig:b2:image") != sha0
    w = WF.make_waveform(WF.ChirpConfig(2.1475e9, 505e6, 20e-3, 0.0, "sawtooth", 101e6, 0.0))
    from fmcwsim import wave_spectrum as WS
    sp = WS.signal_spectrum(w, 4.0 * 505e6, representation="baseband", n_samples=4096, window="hann")
    txt = b.text("fig:b2:readout")
    j = int(re.search(r"sample (\d+)", txt).group(1))
    db = float(re.search(r"(-?[0-9.]+) dB", txt).group(1))
    want = 20 * np.log10(sp.amplitude_spectrum_v[j])
    assert abs(db - want) <= 5.1e-4 * abs(want)                                        # the readout prints 4 significant digits
    b.screenshot("browser_06_b2_run", tag="fig:b2")


# ---------------------------------------------------------------------------------------------------------------- zoom and cursor
def test_zoom_pan_reset_change_the_image_and_the_window_text(lab):
    b = lab
    full = b.stable_image_sha("fig:b1:image")
    w0 = b.text("fig:b1:window")
    b.click("fig:b1:zoom-in")
    z1 = b.wait_image_change("fig:b1:image", full)
    w1 = b.text("fig:b1:window")
    assert w1 != w0 and "window:" in w1
    b.click("fig:b1:zoom-in")
    z2 = b.wait_image_change("fig:b1:image", z1)
    b.click("fig:b1:pan-right")
    z3 = b.wait_image_change("fig:b1:image", z2)
    assert b.text("fig:b1:window") != w1
    b.screenshot("browser_07_zoomed", tag="fig:b1")
    b.click("fig:b1:reset")
    b.wait_image_equals("fig:b1:image", full)                                          # reset restores the exact bytes
    assert b.text("fig:b1:window") == w0
    b.slider_keys("fig:b1:xrange", "ArrowRight", 100)                                  # the lower handle: 100 / 1000 of the extent
    b.wait_text("fig:b1:window", lambda t: t != w0, 10)
    assert b.image_sha("fig:b1:image") != full


def test_cursor_slider_moves_the_readout_to_the_nearest_sample_of_the_plotted_law(lab):
    b = lab
    t, f = f_inst(505e6)
    seen = []
    for frac in (0.25, 0.80):
        b.slider_click("fig:b1:cursor", frac)
        near = lambda s, frac=frac: abs(int(re.search(r"sample (\d+)", s).group(1)) - frac * (t.size - 1)) <= 0.02 * t.size
        txt = b.wait_text("fig:b1:readout", near, 10, f"cursor near {frac}")         # the click lands near the requested fraction of the window
        j = int(re.search(r"sample (\d+)", txt).group(1))
        val = float(re.search(r"([0-9.]+) GHz", txt).group(1)) * 1e9
        xs = re.search(r"x = ([0-9.]+) ms \(sample", txt)
        assert abs(val - f[j]) <= 6e-4 * f[j] and abs(float(xs.group(1)) * 1e-3 - t[j]) <= 6e-4 * t[j] + 1e-9   # value and x of the reported sample equal the oracle's
        seen.append(j)
    assert seen[0] < seen[1]
    b.screenshot("browser_08_cursor", tag="fig:b1")


# ---------------------------------------------------------------------------------------------------------------- target table
def test_target_table_in_the_frontend(lab):
    b = lab
    b.click("targets-add")
    b.wait_tag("target-row:t2", 10000)
    b.wait_text("bar-B4-badge", lambda t: t.startswith("CURRENT"), 20, "B4 with two targets")
    assert b.loc("ctl:targets[t2].range_m").count() == 1
    b.select("ctl:targets[t1].motion", "constant_velocity")
    time.sleep(0.5)
    assert b.loc("row:targets[t1].velocity_mps").is_visible() and not b.loc("row:targets[t1].osc_frequency_hz").is_visible()
    b.set_float_text("ctl:targets[t1].velocity_mps", "0.25")
    b.wait_text("bar-B4-badge", lambda t: t.startswith("CURRENT"), 20, "B4 after velocity")
    b.screenshot("browser_09_targets", tag="targets-table")
    b.click("targets-reference")
    time.sleep(0.8)
    assert b.loc("target-row:t2").count() == 0 and b.loc("row:targets[t1].osc_frequency_hz").is_visible() and not b.loc("row:targets[t1].velocity_mps").is_visible()
    assert b.text("targets-message").startswith("INFO") or "reference" in b.text("targets-message")
    b.wait_text("bar-B4-badge", lambda t: t.startswith("CURRENT"), 20, "B4 reference")


def test_float_text_edit_refusal_and_reset_in_the_frontend(lab):
    b = lab
    b.set_float_text("ctl:generator.chirp_s", "-5")                                   # out of bounds: refused with the field name, the state is untouched
    b.wait_text("lab-message", lambda t: "REFUSED" in t, 10, "refusal message")
    assert "chirp_s" in b.text("lab-message") and badge(b, "B1").startswith("CURRENT")
    sha20 = b.stable_image_sha("fig:b1:image")
    b.set_float_text("ctl:generator.chirp_s", "30")
    b.wait_image_change("fig:b1:image", sha20)                                        # the badge may still say CURRENT for the old value: wait for the new picture
    b.wait_text("bar-B1-badge", lambda t: t.startswith("CURRENT"), 20)
    sha30 = b.stable_image_sha("fig:b1:image")
    assert sha30 != sha20
    b.click("reset-button")
    b.wait_image_equals("fig:b1:image", sha20)                                        # a cache hit: the plot of the default configuration is redrawn, not left on the 30 ms one
    b.wait_text("bar-B1-badge", lambda t: t.startswith("CURRENT"), 20)
    assert b.loc("ctl:generator.chirp_s").locator("input").first.input_value() == "20"


def test_visual_review_screenshot_of_the_whole_page(lab):
    b = lab
    b.click("bar-B2-run")
    b.wait_text("bar-B2-badge", lambda t: t.startswith("CURRENT"), 40)
    p = b.screenshot("browser_10_full_page", full=True)
    assert p.exists() and p.stat().st_size > 20000


# ---------------------------------------------------------------------------------------------------------------- lifecycle
def test_server_start_and_stop_leave_no_process_behind(stack_info, tmp_path):
    srv = BH.JupyterLabServer(tmp_path)
    srv.start()
    port = srv.port
    assert BH.port_open(port) and srv.token and len(srv.token) >= 32
    assert srv._api("GET", "/api/status")["started"]
    forced = srv.stop()
    assert forced == [] and srv.alive_pids() == [] and not BH.port_open(port)
    assert srv.proc is None and srv.stop() == []                                      # stopping twice is harmless

