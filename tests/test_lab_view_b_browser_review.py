"""A1b_view -- review fix pass in a REAL browser (headless Chromium on a private JupyterLab server, 127.0.0.1, random port and token, stopped afterwards): the laboratory-class scene opens a
repeated-ramp I/Q plot on two ramp repetitions (not on a solid block of 6300 beat cycles), the Reset button shows the whole record, the dropdowns that stand for 'automatic' are not blank, the
labels show the unit once, the inert display options are disabled with their reason, and the refused pattern is named once. Screenshots: build_lab/A1b_view/screens/browser_rev_*.png.

FAILS LOUDLY (never skips) when the stack is missing. Real Colab and ipywidgets 7.7.1: NOT testable here (PENDING). SYNTHETIC."""
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab_browser_harness as BH  # noqa: E402
from test_lab_view_b_browser import PLACEHOLDER, _session, act, badge, click_tab, current, open_plot  # noqa: E402,F401
from fmcwsim import lab_view_b as V  # noqa: E402

pytestmark = pytest.mark.browser


@pytest.fixture(scope="module")
def stack_info():
    return BH.check_stack()


@pytest.fixture(scope="module")
def session(stack_info, tmp_path_factory):
    for b in _session(stack_info, tmp_path_factory, "lab_class_example", "nb_view_b_rev"):
        b.load_console_errors = list(b.console_errors())                                                         # see no_new_console_errors
        yield b


def no_new_console_errors(b):
    """No console error after the page was loaded. The load phase of a laboratory-class session shows, in about one load out of five, 'widget model not found' from the JupyterLab widget manager
    (a race between the creation messages of the many widgets and their first display; it also happens with the new code patched out: build_lab/A1b_view/scripts/dbg_flaky.py, and the scaled session never
    showed it): it is counted once at load and every error AFTER it fails the test."""
    errs = b.console_errors()
    assert len(errs) == len(b.load_console_errors), errs[len(b.load_console_errors):]                            # nothing new after the load phase
    assert all("widget model not found" in e for e in b.load_console_errors), b.load_console_errors                # and the load phase holds nothing but that one known race


def run_scope(b, block):
    """The laboratory-class scene is a cost class `run` scene: press the Run button of the block bar (a real click) and wait for CURRENT."""
    click_tab(b, "view:scopes-4-6", V.SCOPE_TITLES[block])
    if not badge(b, block).startswith("CURRENT"):
        b.click(f"bar-{block}-run")
        current(b, block, 300)


def window_of(b, pid):
    """(x0, x1) text of the figure's window label: 'window: 0 ... 40 ms'."""
    return re.sub(r"\s+", " ", b.text(f"fig:{pid}:window")).strip()


def test_the_lab_class_iq_plane_opens_on_two_ramp_repetitions_and_reset_shows_the_whole_record(session):
    b = session
    run_scope(b, "B6")
    open_plot(b, "B6", "s6.iq_plane")
    w = window_of(b, "s6.iq_plane")
    # The I/Q PLANE opens on about PLANE_OPEN_CYCLES beat cycles (VAL fix ped-VAL-06 of the compute layer, narrower than the two ramp repetitions of the time plots): the oracle is the compute layer
    # called directly with the same configuration (not a copy of its rule); the label shows the window end with lab_ui's engineering format (4 significant digits).
    from fmcwsim import lab_chain as CH, lab_compute_b as CB, lab_core as LC, lab_ui as UI
    st = LC.LabState.default("lab_class_example")
    x0, x1 = CB.plot_data("s6.iq_plane", st, CH.ChainRunner().run(st, "B6", explicit=True)).value("opening_window_s")
    expected = UI.eng_format(x1, "s")
    assert expected in w, (w, expected)
    assert x1 < 0.04, x1                                                                                   # narrower than the two ramp repetitions (2 x 20 ms) of the time plots
    b.screenshot("browser_rev_iq_plane_opening_window", tag="view:s6.iq_plane")
    sha_window = b.stable_image_sha("fig:s6.iq_plane:image")
    b.click("fig:s6.iq_plane:reset")
    b.wait_text("fig:s6.iq_plane:window", lambda t: "25" in t and expected not in t, 30, "the window label of the whole record")
    sha_full = b.wait_image_change("fig:s6.iq_plane:image", sha_window)
    assert sha_full != sha_window
    b.screenshot("browser_rev_iq_plane_whole_record", tag="view:s6.iq_plane")
    open_plot(b, "B6", "s6.iq_traces")
    assert "40 ms" in window_of(b, "s6.iq_traces")                                                          # the time plots keep the two ramp repetitions (2 x 20 ms)
    b.screenshot("browser_rev_iq_traces_opening_window", tag="view:s6.iq_traces")
    no_new_console_errors(b)


def test_the_target_dropdown_and_the_reference_scene_dropdown_show_their_automatic_label_and_the_options_are_disabled_with_a_reason(session):
    b = session
    run_scope(b, "B5")
    open_plot(b, "B5", "s5.echoes_sum")
    txt = b.text("opt:s5.echoes_sum:target")
    assert "(first enabled)" in txt, txt                                                                       # not a blank selection
    click_tab(b, "view:scopes-4-6", V.SCOPE_TITLES["B4"])
    assert "(select a reference scene)" in b.text("targets-ref-select")
    open_plot(b, "B5", "s5.before_after")
    assert b.is_disabled("opt:s5.before_after:noise_seed") and "inactive" in b.text("opt:s5.before_after:noise_seed:chip")
    assert not b.is_disabled("opt:s5.before_after:noise")
    b.screenshot("browser_rev_scope5_display_options", tag="view:s5.before_after")
    no_new_console_errors(b)


# L1 (2026-12-01): since B2a (c6cccc6) the receive pattern of scope 5 is an Advanced parameter: the open 'Essential parameters' group holds at most lab_ui.ESSENTIAL_MAX controls
# (lab_view_b.ESSENTIAL_CONTROLS['B5']) and every other control is in ONE 'Advanced parameters' accordion (`view:B5:advanced`), collapsed when the panel is built.
B5_FIRST_VIEW_JS = """([ess, adv]) => {
  const vis = e => !!(e.offsetWidth || e.offsetHeight || e.getClientRects().length);
  const shown = cls => Array.from(document.querySelectorAll('.' + cls)).filter(vis);
  const names = r => { const s = new Set(); for (const e of r.querySelectorAll('[class*="lab-tag-ctl_"]')) { if (!vis(e)) continue;
      for (const c of e.classList) if (c.startsWith('lab-tag-ctl_') && !c.endsWith('_auto')) s.add(c); } return Array.from(s); };
  const e = shown(ess)[0], a = shown(adv)[0];
  return {essential: e ? names(e) : null, n_adv_inputs: a ? Array.from(a.querySelectorAll('input, select')).filter(vis).length : -1,
          adv_title: a ? (a.querySelector('.lm-Collapse-header, .p-Collapse-header, .jupyter-widget-Collapse-header') || {innerText: ''}).innerText : null}; }"""


def open_b5_advanced(b):
    """Assert B2a's first-view contract of scope 5 in the page (essential group: 1 ... ESSENTIAL_MAX visible controls, all essential paths; the accordion collapsed: no visible
    input / select), then expand the accordion by a real click on its header and wait until its inputs are rendered."""
    from fmcwsim import lab_ui as U
    r = b.page.evaluate(B5_FIRST_VIEW_JS, [BH.tag_class("view:B5:essential"), BH.tag_class("view:B5:advanced")])
    allowed = {BH.tag_class("ctl:" + p) for p in V.ESSENTIAL_CONTROLS["B5"]}
    assert r["essential"] is not None and 1 <= len(r["essential"]) <= U.ESSENTIAL_MAX and set(r["essential"]) <= allowed, r
    assert r["n_adv_inputs"] == 0 and "Advanced parameters" in r["adv_title"], r
    acc = b.page.locator("." + BH.tag_class("view:B5:advanced") + ":visible").first
    acc.scroll_into_view_if_needed()
    acc.locator(".p-Collapse-header, .lm-Collapse-header, .jupyter-widget-Collapse-header").first.click()
    b.wait_text("view:B5:advanced", lambda _t: acc.locator("select:visible").count() > 0, 15, "scope 5's Advanced parameters to open")


def test_a_refused_receive_pattern_is_named_once_in_the_badge_and_the_reasons(session):
    b = session
    run_scope(b, "B5")
    open_b5_advanced(b)                                                                                       # L1: rx.pattern is under scope 5's Advanced parameters since B2a
    b.select("ctl:rx.pattern", "rectangular_aperture  [MODEL]")
    b.set_float_text("ctl:rx.pattern_width_m", "0.05")                                                        # the width field is in mm: 0.05 mm is far below one wavelength (0.125 m at 2.4 GHz): REFUSED by name
    # L1 (2026-12-01): the configuration is refused BEFORE any run: lab_core.validate names it (L-PATTERN-APERTURE, block B5, engine parameter width_m, source 'lab'; checked
    # in-process below with the same state), so the block is REFUSED at once and its Run button is DISABLED (a refused block cannot be run, the contract of every scope bar).
    # The old step 'press Run, the engine refuses' predates that validation rule; it was NOT REACHED in V4 (the select above failed first). The claim of this test is unchanged:
    # the refusal is named ONCE in the badge and in the plot reasons.
    from fmcwsim import lab_core as LC
    st_ref = LC.set_fields(LC.default_state("lab_class_example"), [("rx.pattern", "rectangular_aperture"), ("rx.pattern_width_m", 0.05e-3)])
    rep = LC.validate(st_ref)
    assert rep.blocks["B5"].status == "REFUSED" and [(f.id, f.parameter) for f in rep.findings if f.status == "REFUSED"] == [("L-PATTERN-APERTURE", "width_m")], rep.findings
    b.wait_text("bar-B5-badge", lambda t: t.startswith("REFUSED"), 120, "B5 REFUSED")
    assert b.is_disabled("bar-B5-run")
    # the badge is rewritten once more when the controller adds the tidied named parameter: wait for the named refusal, then assert on the settled text
    t = b.wait_text("bar-B5-badge", lambda s: s.startswith("REFUSED") and "rx.pattern_" in s, 30, "the named receive-pattern refusal on the badge")
    assert "rx.pattern_width_m" in t or "rx.pattern_height_m" in t or "rx.pattern_diameter_m" in t, t
    assert not re.search(r"(rx\.pattern_\w+): \1", t) and "width_m: width_m" not in t
    click_tab(b, "view:B5:tabs", V.TAB_TITLES["s5.echoes_sum"])
    reasons = b.wait_text("view:s5.echoes_sum:reasons", lambda s: "rx.pattern_" in s, 30, "the named refusal of the receive pattern")
    assert reasons.count("rx.pattern_") >= 1 and not re.search(r"(rx\.pattern_\w+): \1", reasons) and "(engine parameter" in reasons, reasons
    b.screenshot("browser_rev_scope5_refused_pattern", tag="view:B5")
    b.select("ctl:rx.pattern", "none")
    b.click("bar-B5-run")
    current(b, "B5", 300)
    no_new_console_errors(b)
