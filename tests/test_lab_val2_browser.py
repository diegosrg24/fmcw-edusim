"""VAL2 fix pass in a REAL browser: headless Chromium (Playwright) on a private JupyterLab server (127.0.0.1, random port and token, stopped afterwards).
sci-VAL2-01 in the rendered frontend: with a TX aperture pattern on, a click on the azimuth slider (a real pointer interaction in scope 3) makes the propagation block STALE at once (it stayed
CURRENT) and, once updated, its figure is a different picture. ui-VALF-06: the 'no effect until a pattern is selected' chip is on the azimuth control while no pattern is selected and absent once
one is (since I1 scope 2 also HIDES that control in its panel and lists it with the reason in its 'Advanced parameters' accordion; B1c updated the steps). ui-VALF-05: the TX aperture rail of scope 2 reaches the one-wavelength minimum of the scaled scene (the slider can be dragged to a legal aperture). Screenshots for human-style review:
build_lab/VAL2/screens/. FAILS LOUDLY (never skips) when the stack is missing; real Colab and ipywidgets 7.7.1: PENDING."""
import re
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab_browser_harness as BH  # noqa: E402  (a missing stack is a collection error, never a skip)

pytestmark = pytest.mark.browser
SHOTS = HERE.parent / "build_lab" / "VAL2" / "screens"
SETUP = r'''
import sys
sys.path.insert(0, r"@REPO@")
import ipywidgets as W
from fmcwsim import lab_core as L, lab_ui as U, lab_view_a as V
ENV = U.guard_setup()
'''
# L1 (2026-12-01): researcher decision G-02 (K1) refuses, on the scaled scene, a TX aperture pattern whose far-field distance exceeds the nearest target (L-PATTERN-FARFIELD);
# with t1 at its default 0.9 m EVERY aperture of the scope-2 rail is refused, so the claim of this file (an angle edit under a TX pattern makes B3 STALE in the page) needs a
# LEGAL configuration: the store of the test puts t1 beyond the far-field distance of the LARGEST aperture the scope-2 rail offers (whatever the rail click selects), computed with
# the one closed form lab_core.pattern_farfield_distance_m on the same state. A state the learner can also load (the scope-3 / 4 range rail only reaches 10 m: the slider widens to
# show it, never clamps). `far_field_range_m` is checked against an independent closed form in the test below.
BASE_STATE_FIELDS = [("record.n_samples", 3000)]


def far_field_range_m():
    """(R [m] for t1, d_max [m], R_ff [m]): the smallest whole metre with R - x_r >= R_ff(d_max), R_ff = max(2 d^2 / lambda(f_hi), 10 lambda(f_hi)) (lab_core), d_max = the top of
    the scope-2 rail of the TX aperture dimensions (lab_compute_a.controls, 12 wavelengths of the scene)."""
    import math
    from fmcwsim import lab_compute_a as CA
    from fmcwsim import lab_core as LC
    st = LC.set_fields(LC.default_state("scaled_educational"), BASE_STATE_FIELDS)
    specs = {s.path: s for s in CA.controls(CA.SCOPES[1], st)}
    d_max = max(specs[p].slider[1] * specs[p].scale for p in ("tx.pattern_width_m", "tx.pattern_height_m"))
    r_ff, _lam = LC.pattern_farfield_distance_m(st, d_max)
    t1 = st.targets.targets[0]
    return float(math.ceil(r_ff + t1.osc_amplitude_m)), d_max, r_ff


BUILD = r'''
STORE = L.LabStore(L.set_fields(L.default_state("scaled_educational"), [("record.n_samples", 3000), ("targets[t1].range_m", @T1_RANGE@)]))
CTRL = U.LabController(STORE, debounce_s=0.25)
PANELS = V.make_panels(CTRL, lazy=True, size_px=(860, 0))
TABS = V.scopes_tab(PANELS)
SLOW = W.Checkbox(value=False, description="slow debounce (test helper)", indent=False, layout=W.Layout(width="700px"))
U.tag(SLOW, "test:slow-debounce")
SLOW.observe(lambda ch: setattr(CTRL.debouncer, "delay_s", 3.0 if ch["new"] else 0.25), names="value")
ROOT = W.VBox([CTRL.message, SLOW, TABS], layout=W.Layout(width="1180px"))
CTRL.start()
'''
SHOW = "U.show(ROOT, report=ENV)\n"


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    BH.check_stack()
    d = tmp_path_factory.mktemp("nb_val2")
    BH.write_notebook(d / "val2.ipynb", [SETUP.replace("@REPO@", str(HERE.parent)), BUILD.replace("@T1_RANGE@", repr(far_field_range_m()[0])), SHOW], hide_inputs=True)
    srv = BH.JupyterLabServer(d)
    srv.start()
    try:
        with BH.LabBrowser(srv, shots_dir=SHOTS, viewport=(1400, 1250)) as b:
            b.open_notebook("val2.ipynb")
            b.collapse_sidebars()
            b.run_all(timeout=300)
            b.wait_tag("view:B1", 120000)
            yield b
    finally:
        forced = srv.stop()
    assert forced == [], f"the server needed {len(forced)} forced kills: {forced}"
    assert srv.alive_pids() == [] and not BH.port_open(srv.port)


def wait_until(pred, timeout=60.0, what=""):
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


def pick_tab(b, title):
    b.page.locator(".lm-TabBar-tab, .p-TabBar-tab, .jupyter-widgets.widget-tab .p-TabBar-tab, .widget-tab .p-TabBar-tabLabel").filter(has_text=title).first.click()


def visible(b, tag):
    return b.page.locator("." + BH.tag_class(tag) + ":visible").first


def vslider_click(b, tag, frac):
    """A real pointer click on the rail of the VISIBLE slider of a tag (a field shared by two scopes has two views; the harness helper takes the first, which can be in a hidden tab)."""
    time.sleep(0.4)
    base = visible(b, tag).locator(".noUi-base, .ui-slider, .widget-slider .slider-container").first
    base.scroll_into_view_if_needed()
    bb = base.bounding_box()
    assert bb is not None, f"slider {tag} has no bounding box"
    b.page.mouse.click(bb["x"] + frac * bb["width"], bb["y"] + bb["height"] / 2)


def plain(html: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()


def none_visible(b, tag):
    """True when no element of the tag is visible (a control a panel hides, or one in a hidden tab, is in the DOM but not shown)."""
    loc = b.page.locator("." + BH.tag_class(tag))
    return not any(loc.nth(i).is_visible() for i in range(loc.count()))


def open_fold(b, tag):
    """Expand the collapsed accordion tagged `tag` (a real click on its header) unless it is open: its controls are not rendered visible while it is collapsed. B1c: since I1 the
    aperture sizes, the target directions and the list of hidden controls of scope 2, and the target groups of scope 3, are in the collapsed 'Advanced parameters' accordion
    (`view:<B>:advanced`)."""
    acc = visible(b, tag)
    acc.scroll_into_view_if_needed()
    if acc.locator("input:visible, select:visible").count() == 0:
        acc.locator(".p-Collapse-header, .lm-Collapse-header, .jupyter-widget-Collapse-header").first.click()
        wait_until(lambda: acc.locator("input:visible, select:visible").count() > 0, 15, f"the accordion {tag} to open")


NO_EFFECT = "until tx.pattern or rx.pattern is selected"          # common to lab_ui.ANGLE_NOTE (the reason listed) and ANGLE_NOTE_SHORT (the chip)


def test_l1_the_store_of_this_file_is_legal_for_every_rail_aperture_and_the_old_0p9_m_scene_stays_refused_by_g02():
    """L1 (no browser): (1) `far_field_range_m` agrees with an INDEPENDENT closed form of the far-field distance (2 d^2 / lambda(f_hi) vs 10 lambda(f_hi), f_hi = f_max (c + v) / (c - v),
    v the peak speed 2 pi f_osc x_r of the oscillating t1); (2) with t1 at that range, a TX rectangular aperture at the bottom (one wavelength) and at the top (12 wavelengths) of the
    scope-2 rail is LEGAL: B2 and B3 are not refused and no L-PATTERN-FARFIELD finding is raised; (3) G-02 stays pinned: the old configuration of this file (t1 at its default 0.9 m)
    is REFUSED by name (L-PATTERN-FARFIELD in B2) at both ends of the rail (R_ff grows with d, so every rail aperture is refused)."""
    import math
    from fmcwsim import lab_core as LC
    r_t1, d_max, r_ff = far_field_range_m()
    st0 = LC.set_fields(LC.default_state("scaled_educational"), BASE_STATE_FIELDS)
    lam_p = LC.pattern_wavelength_m(st0)
    assert d_max == pytest.approx(12.0 * lam_p, rel=1e-12)                                   # the rail top: 12 wavelengths of the scene (lab_compute_a, ui-VALF-05)
    t1 = st0.targets.targets[0]
    assert (t1.id, t1.motion, t1.range_m) == ("t1", "oscillating", 0.9)
    c, f_max = st0.propagation.c_mps, st0.generator.f_max_hz
    v = 2.0 * math.pi * t1.osc_frequency_hz * t1.osc_amplitude_m
    lam_hi = c / (f_max * (c + v) / (c - v))
    assert r_ff == pytest.approx(max(2.0 * d_max ** 2 / lam_hi, 10.0 * lam_hi), rel=1e-12)  # float rounding only (identical arithmetic, written independently)
    assert r_t1 - t1.osc_amplitude_m >= r_ff and r_t1 - 1.0 - t1.osc_amplitude_m < r_ff      # the smallest whole metre beyond the far field (R_min = R - x_r, inclusive boundary)
    d_min = lam_p * (1.0 + 1.0e-6)                                                           # the bottom of the legal rail (one wavelength, as lab_compute_a sets it)

    def report(r, d):
        st = LC.set_fields(st0, [("targets[t1].range_m", r), ("tx.pattern", "rectangular_aperture"), ("tx.pattern_width_m", d), ("tx.pattern_height_m", d)])
        rep = LC.validate(st)
        return {b: rep.blocks[b].status for b in ("B2", "B3")}, [(f.id, f.block) for f in rep.findings if f.status == "REFUSED"]
    for d in (d_min, d_max):
        blocks, refused = report(r_t1, d)
        assert "REFUSED" not in blocks.values() and "NOT_EVALUATED" not in blocks.values() and refused == [], (d, blocks, refused)
        blocks, refused = report(0.9, d)                                                     # G-02: the old configuration of this file
        assert blocks["B2"] == "REFUSED" and ("L-PATTERN-FARFIELD", "B2") in refused, (d, blocks, refused)


def test_angle_edit_with_a_tx_pattern_makes_the_propagation_block_stale_in_the_page(session):
    b = session
    pick_tab(b, "2 Transmission")
    b.wait_tag("ctl:tx.pattern", 60000)
    # ui-VALF-06 under I1's presentation policy (B1c): while no pattern is selected the target azimuth has no effect; scope 2 HIDES its control in this panel and lists it, with
    # that reason, in the collapsed 'Advanced parameters' accordion; the shared row itself still carries the INFO chip (inside the hidden slot)
    open_fold(b, "view:B2:advanced")
    wait_until(lambda: "targets[t1].azimuth_deg" in visible(b, "view:B2:hidden-controls").inner_text()
               and NO_EFFECT in plain(visible(b, "view:B2:hidden-controls").inner_text()), 60, "the azimuth listed as hidden with its 'no effect until a pattern' reason")
    assert none_visible(b, "ctl:targets[t1].azimuth_deg")                                   # hidden, not greyed (scope 3 shows the angles only with a pattern)
    # the row's chip is there, so the check after the pattern below is not vacuous. The chip is a SIBLING of the slider in the row HBox (lab_ui.make_control: the ctl: tag is on
    # the widget, the row: tag on the HBox), so the ROW element is read; a hidden slot keeps its DOM, and every view of the shared row renders the same content
    assert "no effect until" in plain(b.loc("row:targets[t1].azimuth_deg").inner_html())
    b.screenshot("val2_01_no_pattern_chip", full=False)
    # select the TX rectangular pattern in the rendered toggle buttons (essential group), then a legal aperture through the slider rail (ui-VALF-05; the aperture sizes are
    # in the Advanced accordion opened above)
    b.page.locator("." + BH.tag_class("ctl:tx.pattern") + ":visible").first.get_by_role("button", name=re.compile("rectangular", re.I)).first.click()
    wait_until(lambda: visible(b, "ctl:tx.pattern_width_m").is_visible(), what="the aperture width control")
    vslider_click(b, "ctl:tx.pattern_width_m", 0.3)
    vslider_click(b, "ctl:tx.pattern_height_m", 0.3)
    wait_until(lambda: re.match(r"CURRENT", b.text("bar-B2-badge")) and re.match(r"CURRENT", b.text("bar-B3-badge")), 120, "B2 and B3 CURRENT with a legal TX aperture")
    assert "REFUSED" not in b.text("bar-B2-badge")
    wait_until(lambda: "no effect until" not in plain(b.loc("row:targets[t1].azimuth_deg").inner_html()), what="the chip gone once a pattern is selected")
    wait_until(lambda: visible(b, "ctl:targets[t1].azimuth_deg").is_visible()
               and "targets[t1].azimuth_deg" not in b.loc("view:B2:hidden-controls").inner_html(), 30, "the azimuth shown again and no longer listed as hidden")
    b.screenshot("val2_02_tx_pattern_on", full=False)
    # sci-VAL2-01: the angle slider, in scope 3 (with a pattern its target group shows the angles, inside the Advanced accordion), with a slow debounce so that the STALE
    # state can be observed
    pick_tab(b, "3 Propagation")
    open_fold(b, "view:B3:advanced")
    b.set_checkbox("test:slow-debounce", True)
    foot0 = b.text("bar-B3-footer")
    assert "hash" in foot0
    vslider_click(b, "ctl:targets[t1].azimuth_deg", 0.85)
    wait_until(lambda: b.text("bar-B3-badge").startswith("STALE"), 20, "B3 STALE right after the angle edit")
    b.screenshot("val2_03_b3_stale_after_angle", full=False)
    wait_until(lambda: b.text("bar-B3-badge").startswith("CURRENT"), 120, "B3 CURRENT after the automatic update")
    # the block was RECOMPUTED for a new configuration hash (before the fix its hash did not move and the old amplitudes stayed on screen as current)
    foot1 = b.text("bar-B3-footer")
    assert foot1 != foot0, "the hash B3 was last computed for did not change after the angle edit under a TX pattern"
    b.set_checkbox("test:slow-debounce", False)
    assert b.console_errors() == []


