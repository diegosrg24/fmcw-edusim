"""A2a - the WHOLE laboratory in a REAL browser: headless Chromium (Playwright) on a private JupyterLab server (127.0.0.1, random port and token, stopped afterwards). One notebook builds
the app (nine scopes, oscilloscope, experiments); the test opens every one of the eleven tabs, OPERATES every control class present in every scope (slider, text / integer field,
dropdown, toggle buttons, checkbox, log slider, plot tabs, zoom / cursor, Run / Update, explanation accordion) with real pointer / keyboard events and asserts on what the page then
shows: the status strip (the changed path, the configuration hash, the stale list), the badges, image bytes, readouts, the named parameter of a refusal; then the oscilloscope across
blocks with its unit checks, the experiments tab (save / load / snapshot / compare / export with the downloadable copy), isolated versus integrated, add / disable a target and the
0.2 Hz references. The console must show no error. Screenshots go to build_lab/A2a/screens/ for human-style review. This file FAILS LOUDLY (never skips) when the stack is missing.
Real Colab and the Colab-provided ipywidgets 7.7.1 are NOT testable here (PENDING). SYNTHETIC."""
import base64
import json
import re
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab_browser_harness as BH  # noqa: E402  (a missing stack is a collection error, not a skip)
from test_lab_app_common import SHOTS, plain, rel  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_session as S  # noqa: E402
from fmcwsim import lab_view_c as VC  # noqa: E402

pytestmark = pytest.mark.browser
SETUP = r'''
import sys
sys.path.insert(0, r"@REPO@")
from IPython.display import display
from fmcwsim import lab_core as L, lab_ui as U, lab_app as A
ENV = U.guard_setup()
'''
BUILD = r'''
APP = A.LabApp(debounce_s=0.25, size_px=(840, 0), export_dir=r"@EXPORT@")
APP.start()
'''
SHOW = r'''
APP.show()
'''
from fmcwsim import lab_app as A  # noqa: E402

TAB = dict(A.APP_TAB_TITLES)
FIRST_PLOT = {"B1": "b1.inst_frequency", "B2": "b2.signals", "B3": "b3.signals", "B4": "s4.geometry", "B5": "s5.echoes_sum", "B6": "s6.rf_lo", "B7": "s7_response", "B8": "s8_sampling",
              "B9": "s9_range_profile"}                  # lab_view_c.initial_plot: scope 9 opens on the range profile (chirp / SFCW) or the displacement (CW), not on the raw matrix


@pytest.fixture(scope="module")
def stack_info():
    return BH.check_stack()


@pytest.fixture(scope="module")
def env(stack_info, tmp_path_factory):
    d = tmp_path_factory.mktemp("nb_app")
    export = d / "exports"
    BH.write_notebook(d / "app.ipynb", [SETUP.replace("@REPO@", str(HERE.parent)), BUILD.replace("@EXPORT@", str(export)), SHOW], hide_inputs=True)
    srv = BH.JupyterLabServer(d)
    srv.start()
    try:
        with BH.LabBrowser(srv, shots_dir=SHOTS, viewport=(1440, 1300)) as b:
            b.open_notebook("app.ipynb")
            b.collapse_sidebars()
            for attempt in range(3):                                                                # the first Run-all can return before the kernel started the cells: run again, never silently
                b.run_all(timeout=400)
                try:
                    b.wait_tag("app:root", 120000)
                    break
                except Exception:
                    b.screenshot(f"app_00_no_root_attempt{attempt}", full=False)
                    assert b.cell_errors() == [], b.cell_errors()
            else:
                raise AssertionError("the application did not render in three attempts")
            yield b, export
    finally:
        forced = srv.stop()
    assert forced == [], f"the server needed {len(forced)} forced kills: {forced}"
    assert srv.alive_pids() == [] and not BH.port_open(srv.port)


# ---------------------------------------------------------------------------------------------------------------- helpers
def V(b, tag):
    """The VISIBLE element of a tag (a field two scopes show exists twice in the DOM; the hidden tab's copy must not be clicked)."""
    return b.page.locator("." + BH.tag_class(tag) + ":visible").first


def open_fold(b, tag):
    """Expand the collapsed accordion tagged `tag` (a real click on its header) unless it is open: its controls are not rendered visible while it is collapsed. B1c: the scopes 1-3
    'Advanced parameters' (`view:<B>:advanced`) and scope 1's display-only view window (`view:B1:view-window`), I1's one presentation policy."""
    acc = V(b, tag)
    acc.scroll_into_view_if_needed()
    if acc.locator("input:visible, select:visible").count() == 0:
        acc.locator(".p-Collapse-header, .lm-Collapse-header, .jupyter-widget-Collapse-header").first.click()
        wait_until(lambda: acc.locator("input:visible, select:visible").count() > 0, 15, f"the accordion {tag} to open")


def open_advanced(b, scope):
    """Expand the collapsed 'Advanced parameters' accordion of a scope of lab_view_c (S7-S9, tag `scope:<S>:advanced`)."""
    open_fold(b, f"scope:{scope}:advanced")


def none_visible(b, tag):
    """True when the tag exists nowhere visible (a control hidden behind a checkbox may be absent from the DOM or present and hidden)."""
    loc = b.page.locator("." + BH.tag_class(tag))
    return not any(loc.nth(i).is_visible() for i in range(loc.count()))


def vtext(b, tag):
    return re.sub(r"\s+", " ", V(b, tag).inner_text()).strip()


def wait_until(pred, timeout=40.0, what=""):
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        try:
            last = pred()
            if last:
                return last
        except Exception as exc:                                                            # the DOM is mid-update
            last = repr(exc)
        time.sleep(0.15)
    raise AssertionError(f"timeout waiting for {what}: last {last!r}")


def pick_tab(b, title):
    """Click the VISIBLE tab titled `title` (two scopes have a plot tab of the same name; the hidden one cannot be clicked)."""
    loc = b.page.locator(".lm-TabBar-tab, .p-TabBar-tab, .jupyter-widgets.widget-tab .p-TabBar-tab, .widget-tab .p-TabBar-tabLabel").filter(has_text=re.compile(r"^\s*" + re.escape(title) + r"\s*$"))
    for i in range(loc.count()):
        if loc.nth(i).is_visible():
            loc.nth(i).click()
            return
    raise AssertionError(f"no visible tab titled {title!r}")


def open_scope(b, key):
    pick_tab(b, TAB[key])
    if key in FIRST_PLOT:
        wait_until(lambda: V(b, f"bar-{key}-badge").is_visible(), 30, f"the {key} tab")


def badge(b, blk):
    return vtext(b, f"bar-{blk}-badge")


def wait_current(b, blk, timeout=90):
    wait_until(lambda: badge(b, blk).startswith("CURRENT"), timeout, f"{blk} CURRENT (badge {badge(b, blk)!r})")


def settle_chain(b, timeout=240.0):
    """Wait until no block is stale, not computed, or running. Blocks of cost class 'auto' update by themselves after the quiet window; blocks of class 'run' wait for the Run button:
    when the strip still shows stale blocks nothing is running for 8 s, the learner presses Run all (once)."""
    t0 = time.time()
    idle_since, pressed = None, False
    while time.time() - t0 < timeout:
        s = strip(b)
        done = "stale none" in s and "not computed none" in s and "running none" in s
        if done:
            return pressed
        if "running none" in s:
            idle_since = idle_since or time.time()
            if time.time() - idle_since > 8 and not pressed:
                V(b, "app:run-all").click()
                pressed = True
        else:
            idle_since = None
        time.sleep(0.3)
    raise AssertionError(f"the chain did not settle: {strip(b)!r}")


def strip(b):
    return vtext(b, "app:summary")


def config_hash(b):
    return V(b, "app:summary").locator("code[data-role=hash]").inner_text()


def last_change(b):
    return vtext(b, "app:change")


def fresh(b, scale="scaled_educational"):
    """Back to the default scene of `scale` (the learner presses Reset; the scale chooser first when the scale differs) and wait for the whole chain to be current: every test starts from
    the same configuration, whatever the previous test left (parameters of one scope change what the later scopes receive)."""
    want = S.config_hash(A.fitted_default_state(scale))[:12]
    if config_hash(b) == want and "stale none" in strip(b):
        return
    if f"scene scale {scale}" not in strip(b):
        select_option(b, "ctl:scale", scale)
        wait_until(lambda: f"scene scale {scale}" in strip(b), 30, f"the scale {scale}")
    V(b, "reset-button").click()
    wait_until(lambda: config_hash(b) == want, 30, "the default scene")
    settle_chain(b)


def stable_sha(b, tag, settle=0.6):
    prev = None
    for _ in range(40):
        cur = b.image_sha(tag)
        if cur == prev:
            return cur
        prev = cur
        time.sleep(settle)
    raise AssertionError(f"{tag} never settled")


def slider_keys(b, tag, key, n):
    h = V(b, tag).locator(".noUi-handle, .ui-slider-handle").first
    h.scroll_into_view_if_needed()
    h.focus()
    for _ in range(n):
        b.page.keyboard.press(key)


def set_text(b, tag, value):
    inp = V(b, tag).locator("input").first
    inp.scroll_into_view_if_needed()
    inp.fill(str(value))
    inp.press("Enter")


def input_value(b, tag):
    return V(b, tag).locator("input").first.input_value()


def set_checkbox(b, tag, on):
    cb = V(b, tag).locator("input[type=checkbox]").first
    cb.scroll_into_view_if_needed()
    cb.set_checked(on)


def toggle_click(b, tag, label):
    btn = V(b, tag).locator("button", has_text=label).first
    btn.scroll_into_view_if_needed()
    btn.click()


def select_option(b, tag, startswith):
    for _ in range(4):
        sel = V(b, tag).locator("select").first
        labels = [l.replace("\u00a0", " ") for l in sel.evaluate("el => Array.from(el.options).map(o => o.textContent)")]          # spaces of an option are rendered as non-breaking spaces
        idx = next(i for i, l in enumerate(labels) if l.strip().startswith(startswith))
        sel.select_option(index=idx)
        time.sleep(0.4)
        if V(b, tag).locator("select").first.evaluate("el => el.options[el.selectedIndex].textContent").replace("\u00a0", " ").strip().startswith(startswith):
            return labels[idx]
    raise AssertionError(f"{tag}: could not select {startswith!r}")


def operate(b, blk, path, cls, new=None, expect_current=True, hash_moves=True):
    """Operate the control `path` of class `cls` in the rendered page, then assert on the status strip: the changed path is named, the configuration hash moved, and (when the
    configuration is runnable) the scope returns to CURRENT. Returns the new configuration hash."""
    h0 = config_hash(b)
    tag = f"ctl:{path}"
    V(b, tag).scroll_into_view_if_needed()
    if cls == "slider":
        slider_keys(b, tag, "ArrowRight", 4)
    elif cls == "number":
        cur = float(input_value(b, tag))
        set_text(b, tag, new if new is not None else (cur + 1 if float(cur).is_integer() and "." not in input_value(b, tag) else f"{cur * 1.05:.6g}"))
    elif cls == "dropdown":
        select_option(b, tag, new)
    elif cls == "toggle":
        toggle_click(b, tag, new)
    elif cls == "checkbox":
        set_checkbox(b, tag, new)
    elif cls == "text":
        set_text(b, tag, new)
    else:
        raise AssertionError(cls)
    wait_until(lambda: f"changed: {path}" in last_change(b) or path in last_change(b), 30, f"the strip to name {path} (last change {last_change(b)!r})")
    if hash_moves:
        wait_until(lambda: config_hash(b) != h0, 30, f"the configuration hash to move after {path}")
    else:                                                                                       # a cosmetic field (a target name): no block is made obsolete, the hash does not move
        assert config_hash(b) == h0 and "none (display only)" in last_change(b)
    if expect_current:
        settle_chain(b)
        wait_current(b, blk)
    return config_hash(b)


# ---------------------------------------------------------------------------------------------------------------- first display
def test_the_notebook_runs_and_the_application_renders_with_eleven_tabs(env):
    b, _ = env
    assert b.cell_errors() == []
    n = b.page.locator(".lm-TabBar-tab, .p-TabBar-tab").filter(has_text=re.compile(r"^\s*(" + "|".join(re.escape(t) for t in A.APP_TAB_TITLES.values()) + r")\s*$"))
    assert n.count() == 11
    wait_until(lambda: "stale none" in strip(b) and "refused / blocked none" in strip(b), 120, "the first computation")
    s = strip(b)
    assert "mode integrated" in s and "scene scale scaled_educational" in s and "record 20090 samples at 8 kHz" in s
    for blk in ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9"):
        assert 'data-status="CURRENT"' in V(b, "app:block:" + blk).inner_html() or "CURRENT" in vtext(b, "app:block:" + blk)
    b.screenshot("app_01_first_display", full=False)
    assert b.console_errors() == [] and b.blocked == []


def test_every_one_of_the_nine_scope_tabs_opens_with_its_badge_its_controls_and_a_drawn_figure(env):
    b, _ = env
    for blk in L.BLOCKS:
        open_scope(b, blk)
        wait_current(b, blk, 120)
        assert V(b, f"bar-{blk}-run").is_visible() and V(b, f"bar-{blk}-footer").is_visible()
        pid = FIRST_PLOT[blk]
        if blk == "B7":                                                                       # the IF chain is off by default: the response is a labelled THEORY PREVIEW (VAL ped-VAL-01), drawn but never presented as a chain result
            wait_until(lambda: "THEORY PREVIEW" in vtext(b, "plot-status:s7_response") and "no current result" in vtext(b, "plot-status:s7_response"), 30, "the honest status of scope 7")
        wait_until(lambda: len(b.image_bytes(f"fig:{pid}:image")) > 4000, 60, f"the figure of {blk} to be painted (a hidden scope is drawn when shown)")
        png = b.image_bytes(f"fig:{pid}:image")
        assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 4000, (blk, len(png))
        b.screenshot(f"app_02_scope_{blk}", full=False)
    assert b.console_errors() == []


# ---------------------------------------------------------------------------------------------------------------- the controls of every scope
def test_scope_1_slider_toggle_text_integer_and_dropdown_controls(env):
    b, _ = env
    fresh(b)
    open_scope(b, "B1")
    sha0 = stable_sha(b, "fig:b1.inst_frequency:image")
    operate(b, "B1", "generator.bandwidth_hz", "slider")
    assert b.wait_image_change("fig:b1.inst_frequency:image", sha0, 40) != sha0
    open_fold(b, "view:B1:advanced")                                                           # I1: the VCO voltage V0 is an Advanced parameter of scope 1
    operate(b, "B1", "generator.v0_v", "number")
    open_fold(b, "view:B1:view-window")                                                        # I1: the view-window fields are scope 1's display-only accordion
    operate(b, "B1", "generator.spectrum_n_samples", "number", new=2048)
    operate(b, "B1", "generator.spectrum_window", "dropdown", new="rectangular")
    sha1 = stable_sha(b, "fig:b1.inst_frequency:image")
    operate(b, "B1", "generator.kind", "toggle", new="triangle")
    assert b.wait_image_change("fig:b1.inst_frequency:image", sha1, 40) != sha1
    wait_until(lambda: "generator.kind" in last_change(b), 10)
    operate(b, "B1", "generator.kind", "toggle", new="sawtooth")
    assert vtext(b, "bar-B1-run") == "Update"                                                  # an auto block: its button is an explicit Update
    V(b, "bar-B1-run").click()
    wait_current(b, "B1")
    b.screenshot("app_03_scope1_after_controls", full=False)
    assert b.console_errors() == []


def test_scope_2_slider_checkbox_text_and_a_refused_toggle_with_its_named_parameter(env):
    b, _ = env
    fresh(b)
    open_scope(b, "B2")
    sha0 = stable_sha(b, "fig:b2.signals:image")
    operate(b, "B2", "tx.gain_db", "slider")
    assert b.wait_image_change("fig:b2.signals:image", sha0, 40) != sha0
    open_fold(b, "view:B2:advanced")                                                           # I1: the reference impedance is an Advanced parameter of scope 2
    operate(b, "B2", "tx.r_load_ohm", "number")
    operate(b, "B2", "tx.chain_declared", "checkbox", new=False)
    operate(b, "B2", "tx.chain_declared", "checkbox", new=True)
    toggle_click(b, "ctl:tx.pattern", "rectangular_aperture")                                  # offered with its status, and the engine refuses it by name
    wait_until(lambda: any(s in badge(b, "B2") for s in ("REFUSED", "CURRENT", "NOT EVALUATED")), 40, "the pattern choice to be judged")
    txt = badge(b, "B2")
    assert txt.startswith("REFUSED") or txt.startswith("CURRENT"), txt
    if txt.startswith("REFUSED"):
        assert "pattern" in txt or "tx." in txt or "aperture" in txt
    toggle_click(b, "ctl:tx.pattern", "none")
    wait_current(b, "B2")
    b.screenshot("app_04_scope2", full=False)
    assert b.console_errors() == []


def test_scope_3_dropdown_refusal_slider_text_and_the_read_only_target_fields_linked_from_scope_4(env):
    """B1c: since C2a the target fields other than the distance (and, with a pattern, the angles) are scope 4's controls, shown READ-ONLY in scope 3's linked row (one authoritative
    value per field); since I1 the editable distance control of scope 3 and the linked rows are in its collapsed 'Advanced parameters' accordion (the essential group shows the
    distance read-only). The motion and the enabled flag are therefore operated in scope 4 and the scope-3 linked row must follow."""
    b, _ = env
    fresh(b)
    open_scope(b, "B3")
    sha0 = stable_sha(b, "fig:b3.signals:image")
    open_fold(b, "view:B3:advanced")
    operate(b, "B3", "targets[t1].range_m", "slider")
    assert b.wait_image_change("fig:b3.signals:image", sha0, 40) != sha0
    operate(b, "B3", "propagation.c_mps", "number")
    operate(b, "B3", "propagation.c_mps", "number", new=1000)
    lab = select_option(b, "ctl:propagation.delay_model", "first_order")
    assert "REFUSED" in lab                                                                    # labelled with its status before it is chosen
    wait_until(lambda: badge(b, "B3").startswith("REFUSED"), 40, "the refused badge")
    assert "delay_model" in badge(b, "B3") and "REFUSED" in vtext(b, "app:summary") or "B3" in strip(b)
    wait_until(lambda: "B3" in V(b, "app:summary").locator("[data-role=refused]").inner_text(), 20, "the strip to list B3 as refused")
    assert "B9" in V(b, "app:summary").locator("[data-role=refused]").inner_text()           # downstream blocks are blocked, not evaluated
    b.screenshot("app_05_scope3_refused", full=False)
    select_option(b, "ctl:propagation.delay_model", "exact")
    wait_current(b, "B3", 90)
    # the motion: scope 4's control; scope 3's linked row (read-only, inside its Advanced accordion) shows the new value
    open_scope(b, "B4")
    operate(b, "B4", "targets[t1].motion", "dropdown", new="constant_velocity")
    open_scope(b, "B3")
    open_fold(b, "view:B3:advanced")
    wait_until(lambda: "motion = constant_velocity" in vtext(b, "view:B3:linked:t1"), 30, "the scope-3 linked row to show the motion set in scope 4")
    assert none_visible(b, "ctl:targets[t1].motion")                                            # no second editable copy in scope 3
    open_scope(b, "B4")
    operate(b, "B4", "targets[t1].motion", "dropdown", new="oscillating")
    h_before = config_hash(b)
    set_checkbox(b, "ctl:targets[t1].enabled", False)                                           # no enabled target: scope 4 REFUSES the scene (named parameter), the later scopes are blocked
    wait_until(lambda: "no enabled target" in vtext(b, "app:block:B4") and "REFUSED" in vtext(b, "app:block:B4"), 60, "the refusal of a scene without target in the strip")
    wait_until(lambda: "B9" in V(b, "app:summary").locator("[data-role=refused]").inner_text(), 20, "the later blocks to be blocked")
    assert config_hash(b) != h_before and "upstream B4 is REFUSED" in vtext(b, "app:block:B9") or "NOT EVALUATED" in vtext(b, "app:block:B9")
    open_scope(b, "B3")
    open_fold(b, "view:B3:advanced")
    wait_until(lambda: "DISABLED" in vtext(b, "view:B3:linked:t1") and "motion = oscillating" in vtext(b, "view:B3:linked:t1"), 30, "the scope-3 linked row to say DISABLED")
    b.screenshot("app_05b_no_target", full=False)
    open_scope(b, "B4")
    set_checkbox(b, "ctl:targets[t1].enabled", True)
    wait_until(lambda: config_hash(b) == h_before, 30, "the original configuration hash to return")
    open_scope(b, "B3")
    wait_current(b, "B3", 90)
    wait_until(lambda: "stale none" in strip(b) and "refused / blocked none" in strip(b), 90, "the chain current again")
    assert b.console_errors() == []


def test_scope_4_the_target_editor_text_dropdown_checkbox_slider_add_and_remove(env):
    b, _ = env
    fresh(b)
    open_scope(b, "B4")
    wait_current(b, "B4")
    sha0 = stable_sha(b, "fig:s4.geometry:image")
    operate(b, "B4", "targets[t1].range_m", "slider")
    assert b.wait_image_change("fig:s4.geometry:image", sha0, 40) != sha0
    operate(b, "B4", "targets[t1].name", "text", new="my oscillating target", hash_moves=False)
    operate(b, "B4", "targets[t1].motion", "dropdown", new="static")
    operate(b, "B4", "targets[t1].motion", "dropdown", new="oscillating")
    h0 = config_hash(b)
    b.scroll_to("targets-add")
    V(b, "targets-add").click()
    wait_until(lambda: config_hash(b) != h0 and V(b, "target-row:t2").is_visible(), 40, "the second target row")
    wait_until(lambda: "stale" in strip(b), 20)
    wait_current(b, "B4", 90)
    wait_until(lambda: "B9" in V(b, "app:summary").locator("[data-role=stale]").inner_text() or "stale none" in strip(b), 60)
    open_scope(b, "B3")
    open_fold(b, "view:B3:advanced")                                                                                      # I1: the target groups of scope 3 are Advanced parameters
    wait_until(lambda: V(b, "ctl:targets[t2].range_m").is_visible(), 20, "the new target in scope 3")                    # the new target's rows exist in scope 3 too
    open_scope(b, "B4")
    b.screenshot("app_06_scope4_two_targets", full=False)
    V(b, "target-remove:t2").click()
    wait_until(lambda: not b.page.locator("." + BH.tag_class("target-row:t2")).count(), 40, "the second target to be removed")
    settle_chain(b)
    assert b.console_errors() == []


# L1 (2026-12-01): B2a (c6cccc6) gave scope 5 the ONE presentation policy: an open 'Essential parameters' group (at most lab_ui.ESSENTIAL_MAX controls at once, the paths of
# lab_view_b.ESSENTIAL_CONTROLS['B5']) and every other control under ONE collapsed 'Advanced parameters' accordion (`view:B5:advanced`); an inactive control is HIDDEN in scope 5's own
# slot and listed with its reason (`view:B5:hidden-controls`), never greyed. The first-view contract is read in the page (visible controls of the essential group, visible inputs of
# the accordion) before any control of the accordion is touched.
B5_FIRST_VIEW_JS = """([ess, adv]) => {
  const vis = e => !!(e.offsetWidth || e.offsetHeight || e.getClientRects().length);
  const shown = cls => Array.from(document.querySelectorAll('.' + cls)).filter(vis);
  const names = r => { const s = new Set(); for (const e of r.querySelectorAll('[class*="lab-tag-ctl_"]')) { if (!vis(e)) continue;
      for (const c of e.classList) if (c.startsWith('lab-tag-ctl_') && !c.endsWith('_auto')) s.add(c); } return Array.from(s); };
  const e = shown(ess)[0], a = shown(adv)[0];
  return {essential: e ? names(e) : null, n_adv_inputs: a ? Array.from(a.querySelectorAll('input, select')).filter(vis).length : -1,
          adv_title: a ? (a.querySelector('.lm-Collapse-header, .p-Collapse-header, .jupyter-widget-Collapse-header') || {innerText: ''}).innerText : null}; }"""


def assert_b5_first_view(b):
    """Scope 5 on screen, before its accordion is opened: the essential group shows 1 ... ESSENTIAL_MAX controls, all of them essential paths, and the 'Advanced parameters'
    accordion exists, is collapsed (no visible input / select) and says what it holds."""
    from fmcwsim import lab_ui as U
    from fmcwsim import lab_view_b as VB
    r = wait_until(lambda: (lambda x: x if x["essential"] else None)(b.page.evaluate(B5_FIRST_VIEW_JS, [BH.tag_class("view:B5:essential"), BH.tag_class("view:B5:advanced")])),
                   30, "scope 5's essential group on screen")
    allowed = {BH.tag_class("ctl:" + p) for p in VB.ESSENTIAL_CONTROLS["B5"]}
    assert 1 <= len(r["essential"]) <= U.ESSENTIAL_MAX and set(r["essential"]) <= allowed, r
    assert r["n_adv_inputs"] == 0 and "Advanced parameters" in r["adv_title"], r


def hidden_list_text(b, blk):
    """textContent of the list of the controls a scope hides with their reason (inside the accordion; read whether the accordion is open or not)."""
    return b.page.evaluate("(cls) => Array.from(document.querySelectorAll('.' + cls)).map(e => e.textContent).join(' ')", BH.tag_class(f"view:{blk}:hidden-controls"))


def test_scope_5_slider_number_dropdown_and_checkbox(env):
    b, _ = env
    fresh(b)
    open_scope(b, "B5")
    assert_b5_first_view(b)                                                                     # L1: B2a's contract (essential <= 8 open, Advanced collapsed by default)
    sha0 = stable_sha(b, "fig:s5.echoes_sum:image")
    operate(b, "B5", "rx.lna_gain_db", "slider")
    assert b.wait_image_change("fig:s5.echoes_sum:image", sha0, 40) != sha0
    open_fold(b, "view:B5:advanced")                                                            # L1: matching and the antenna law are Advanced parameters of scope 5 since B2a
    operate(b, "B5", "rx.matching_r_out_ohm", "number")
    operate(b, "B5", "rx.law", "dropdown", new="constant_gain")
    operate(b, "B5", "rx.noise_enabled", "checkbox", new=True)
    # a field that the noise budget needs is SHOWN and enabled by the checkbox
    wait_until(lambda: V(b, "ctl:rx.antenna_temperature_k").is_visible() and V(b, "ctl:rx.antenna_temperature_k").locator("[disabled], .mod-disabled, :disabled").count() == 0, 20,
               "the antenna temperature shown and enabled")
    operate(b, "B5", "rx.noise_enabled", "checkbox", new=False)
    # L1: since B2a scope 5 HIDES an inactive control in its own slot (as scopes 1-3 and 6-9 do) and lists it with the registry's reason; it is no longer greyed and visible
    wait_until(lambda: none_visible(b, "ctl:rx.antenna_temperature_k") and "rx.antenna_temperature_k" in hidden_list_text(b, "B5")
               and "noise_enabled" in hidden_list_text(b, "B5"), 20, "the antenna temperature hidden in scope 5 and listed with its reason")
    b.screenshot("app_07_scope5", full=False)
    assert b.console_errors() == []


def test_scope_6_dropdown_number_and_slider_and_the_iq_plane(env):
    b, _ = env
    fresh(b)
    open_scope(b, "B6")
    sha0 = stable_sha(b, "fig:s6.rf_lo:image")
    operate(b, "B6", "mixer.lo_amplitude_v", "number")
    assert b.wait_image_change("fig:s6.rf_lo:image", sha0, 40) != sha0
    operate(b, "B6", "mixer.iq_gain_error", "slider")
    operate(b, "B6", "mixer.model", "dropdown", new="conversion_gain")
    wait_until(lambda: V(b, "ctl:mixer.conversion_gain_db").locator("[disabled], .mod-disabled, :disabled").count() == 0, 20, "the conversion gain to be enabled by the model")
    operate(b, "B6", "mixer.model", "dropdown", new="multiplier")
    pick_tab(b, "I/Q plane")
    wait_until(lambda: "CURRENT" in vtext(b, "view:s6.iq_plane:status"), 40, "the I/Q plane")
    assert b.image_bytes("fig:s6.iq_plane:image")[:8] == b"\x89PNG\r\n\x1a\n"
    b.screenshot("app_08_scope6_iq_plane", tag="view:s6.iq_plane")
    pick_tab(b, "RF and LO")
    assert b.console_errors() == []


def test_scope_7_checkbox_enables_the_filter_then_log_slider_number_and_dropdown(env):
    b, _ = env
    fresh(b)
    open_scope(b, "B7")
    # VAL fix ped-VAL-01: with the IF chain off the 18 dependent controls are HIDDEN behind the one 'enabled' box (not shown disabled) and the analytic response is a labelled theory preview
    assert V(b, "ctl:if_chain.enabled").is_visible() and none_visible(b, "ctl:if_chain.lpf_fc_hz") and none_visible(b, "ctl:if_chain.output_tolerance_v")
    operate(b, "B7", "if_chain.enabled", "checkbox", new=True, expect_current=False)
    wait_until(lambda: V(b, "ctl:if_chain.lpf_fc_hz").is_visible() and V(b, "ctl:if_chain.lpf_fc_hz").locator("[disabled], .mod-disabled, :disabled").count() == 0, 30, "the filter controls to appear, enabled")
    wait_until(lambda: badge(b, "B7").startswith("STALE") and "cost class: run" in vtext(b, "bar-B7-cost") and vtext(b, "bar-B7-run") == "Run", 30, "the declared cost class run: the IF chain at this record waits for Run")
    V(b, "bar-B7-run").click()
    wait_current(b, "B7", 120)                                                                  # the scaled default carries the scaled IF reference values (3000 Hz, 5 V): the chain runs
    wait_until(lambda: "THEORY PREVIEW" not in vtext(b, "plot-status:s7_response"), 30, "the preview label to go once the chain has a result")
    operate(b, "B7", "if_chain.output_tolerance_v", "number", new=0.001, expect_current=False)           # the learner declares a tolerance the filter cannot meet
    wait_until(lambda: badge(b, "B7").startswith("STALE"), 30, "the new configuration to wait for Run")
    V(b, "bar-B7-run").click()
    wait_until(lambda: badge(b, "B7").startswith("REFUSED") and "output_tolerance_v" in badge(b, "B7"), 90, "the engine to refuse the filter chain by the named parameter (the numerical error bound 1.26 V exceeds 1 mV)")
    wait_until(lambda: "B7" in V(b, "app:summary").locator("[data-role=refused]").inner_text(), 20, "the strip to list B7 as refused")
    b.screenshot("app_09a_scope7_refused", full=False)
    operate(b, "B7", "if_chain.output_tolerance_v", "number", new=5, expect_current=False)                  # the learner raises the declared tolerance KNOWINGLY
    wait_until(lambda: not badge(b, "B7").startswith("REFUSED"), 30, "the refusal to leave (the configuration returns to one computed earlier: a cache hit is CURRENT at once, otherwise STALE until Run)")
    if badge(b, "B7").startswith("STALE"):
        V(b, "bar-B7-run").click()
    wait_current(b, "B7", 120)
    settle_chain(b)
    sha0 = stable_sha(b, "fig:s7_response:image")
    operate(b, "B7", "if_chain.lpf_fc_hz", "slider")                                            # the cut-off is a log slider
    assert b.wait_image_change("fig:s7_response:image", sha0, 60) != sha0
    operate(b, "B7", "if_chain.lpf_order", "number", new=4)
    operate(b, "B7", "if_chain.lpf_family", "dropdown", new="bessel")
    pick_tab(b, VC.TAB_TITLES["s7_waveform"])
    wait_until(lambda: "EVALUATED" in vtext(b, "plot-status:s7_waveform") and len(b.image_bytes("fig:s7_waveform:image")) > 4000, 60, "the IF waveform plot")
    b.screenshot("app_09_scope7_filter", full=False)
    operate(b, "B7", "if_chain.enabled", "checkbox", new=False)
    assert b.console_errors() == []


def test_scope_8_integer_number_dropdown_checkbox_and_the_shared_record_field(env):
    b, _ = env
    fresh(b)
    open_scope(b, "B8")
    pick_tab(b, VC.TAB_TITLES["s8_quantized"])
    wait_until(lambda: "EVALUATED" in vtext(b, "plot-status:s8_quantized"), 60, "the quantized plot")
    sha0 = stable_sha(b, "fig:s8_quantized:image")
    operate(b, "B8", "adc.n_bits", "number", new=8)
    assert b.wait_image_change("fig:s8_quantized:image", sha0, 60) != sha0                       # fewer bits: coarser levels in the drawn figure
    operate(b, "B8", "adc.v_ref_v", "number")
    operate(b, "B8", "adc.input_range", "dropdown", new="unipolar")
    operate(b, "B8", "adc.input_range", "dropdown", new="bipolar")
    assert none_visible(b, "ctl:adc.dither_subtractive")                                          # no dither: nothing to subtract, the control is not rendered (hidden, not greyed)
    open_advanced(b, "S8")                                                                       # the dither controls are 'Advanced parameters'
    operate(b, "B8", "adc.dither_amplitude_lsb", "number", new=0.5)
    wait_until(lambda: V(b, "ctl:adc.dither_subtractive").is_visible(), 20, "the dither polarity control to appear once a dither is set")
    operate(b, "B8", "adc.dither_subtractive", "checkbox", new=True)
    operate(b, "B8", "adc.dither_subtractive", "checkbox", new=False)
    operate(b, "B8", "adc.dither_amplitude_lsb", "number", new=0.0)
    wait_until(lambda: none_visible(b, "ctl:adc.dither_subtractive"), 20, "the dither polarity control to disappear with the dither")
    b.screenshot("app_10_scope8_adc", full=False)
    operate(b, "B8", "adc.n_bits", "number", new=12)
    assert b.console_errors() == []


def test_scope_9_dropdown_integer_checkbox_number_the_plot_tabs_and_the_estimate(env):
    b, _ = env
    fresh(b)
    open_scope(b, "B9")
    wait_current(b, "B9", 120)
    operate(b, "B9", "dsp.window", "dropdown", new="rectangular")
    operate(b, "B9", "dsp.window", "dropdown", new="hann")
    operate(b, "B9", "dsp.n_fft", "number", new=32768)
    operate(b, "B9", "dsp.taper_correction", "checkbox", new=False)
    operate(b, "B9", "dsp.taper_correction", "checkbox", new=True)
    operate(b, "B9", "dsp.declared_range_m", "number", new=0.9)
    for title, pid in (("Displacement", "s9_displacement"), ("Motion spectrum", "s9_motion_spectrum"), ("Range profile", "s9_range_profile")):
        pick_tab(b, title)
        wait_until(lambda: b.image_bytes(f"fig:{pid}:image")[:8] == b"\x89PNG\r\n\x1a\n", 60, pid)
    pick_tab(b, "Displacement")
    b.screenshot("app_11_scope9_displacement", full=False)
    assert b.console_errors() == []


def test_the_figure_controls_zoom_pan_cursor_reset_and_the_explanation_accordion_work_in_a_scope(env):
    b, _ = env
    fresh(b)
    open_scope(b, "B1")
    pid = "b1.inst_frequency"
    t = f"fig:{pid}"
    w0 = vtext(b, f"{t}:window")
    V(b, f"{t}:zoom-in").click()
    wait_until(lambda: vtext(b, f"{t}:window") != w0, 15, "zoom")
    w1 = vtext(b, f"{t}:window")
    V(b, f"{t}:pan-right").click()
    wait_until(lambda: vtext(b, f"{t}:window") != w1, 15, "pan")
    V(b, f"{t}:reset").click()
    wait_until(lambda: vtext(b, f"{t}:window") == w0, 15, "reset")
    cur = V(b, f"{t}:cursor")
    bb = cur.locator(".noUi-base, .ui-slider, .widget-slider .slider-container").first.bounding_box()
    b.page.mouse.click(bb["x"] + 0.4 * bb["width"], bb["y"] + bb["height"] / 2)
    wait_until(lambda: "cursor at x =" in vtext(b, f"{t}:readout") and "Hz" in vtext(b, f"{t}:readout"), 15, "the readout with units")
    V(b, f"plot-text:{pid}").locator(".p-Collapse-header, .lm-Collapse-header, .jupyter-widget-Collapse-header").first.click()
    wait_until(lambda: "7. Valid and unsupported conclusions" in vtext(b, f"plot-text:{pid}"), 20, "the seven-item explanation")
    assert b.console_errors() == []


# ---------------------------------------------------------------------------------------------------------------- global controls
def test_isolated_versus_integrated_in_the_page(env):
    b, _ = env
    fresh(b)
    open_scope(b, "B1")
    wait_until(lambda: "stale none" in strip(b), 60)
    toggle_click(b, "ctl:mode", "isolated")
    wait_until(lambda: "mode isolated" in strip(b) and "ISOLATED" in vtext(b, "app:mode-note"), 30, "isolated mode")
    h0 = config_hash(b)
    slider_keys(b, "ctl:generator.bandwidth_hz", "ArrowRight", 3)
    wait_until(lambda: config_hash(b) != h0, 30)
    lc = last_change(b)
    wait_until(lambda: "stale none" in strip(b), 90)
    inv = L.invalidated_blocks("generator.bandwidth_hz", "isolated")
    assert re.search(r"blocks made obsolete \(isolated\): " + re.escape(", ".join(inv)), last_change(b)), (last_change(b), inv)
    toggle_click(b, "ctl:mode", "integrated")
    wait_until(lambda: "mode integrated" in strip(b), 30)
    h1 = config_hash(b)
    slider_keys(b, "ctl:generator.bandwidth_hz", "ArrowLeft", 3)
    wait_until(lambda: config_hash(b) != h1, 30)
    wait_until(lambda: re.search(r"\(integrated\): " + re.escape(", ".join(L.BLOCKS)), last_change(b)), 30, "every block obsolete in integrated mode")
    wait_until(lambda: "stale none" in strip(b), 90)
    assert b.console_errors() == []


def test_the_stale_state_is_visible_in_the_status_strip_and_every_badge_between_the_edit_and_the_recomputation(env):
    """Twelve key presses are twelve edits; the recomputation of the whole chain (about 2 - 3 s, the kernel is busy meanwhile) starts after the last one: the page keeps showing STALE
    for every block until it ends."""
    b, _ = env
    fresh(b)
    open_scope(b, "B1")
    wait_until(lambda: "stale none" in strip(b), 60)
    slider_keys(b, "ctl:generator.bandwidth_hz", "ArrowRight", 12)
    wait_until(lambda: "stale B1, B2, B3, B4, B5, B6, B7, B8, B9" in strip(b), 20, "the STALE list of the strip", )
    assert badge(b, "B1").startswith("STALE") and "OBSOLETE" in vtext(b, "bar-B1-footer")
    wait_until(lambda: "stale none" in strip(b), 120, "the recomputation of the whole chain")
    assert last_change(b).count("B1") >= 1 and badge(b, "B1").startswith("CURRENT")
    assert b.console_errors() == []


def test_the_reference_buttons_load_and_run_the_0p2_hz_cw_case_and_the_sawtooth_case(env):
    b, _ = env
    V(b, "app:ref-cw").click()
    wait_until(lambda: "scene scale lab_class_example" in strip(b) and "record 1000 samples at 40 Hz" in strip(b), 60, "the CW reference scene")
    wait_until(lambda: "stale none" in strip(b) and "refused / blocked none" in strip(b), 120, "the CW reference to be computed")
    assert "0.2 Hz" in vtext(b, "app:ref-message") and "ref_cw_iq_single_lab_noif" in vtext(b, "app:ref-message")
    open_scope(b, "B9")
    wait_current(b, "B9", 120)
    # B1c: scope 3 shows the oscillation frequency READ-ONLY in the target's linked row (C2a; in its collapsed 'Advanced parameters' since I1), as the LabState value in SI;
    # the ONE control is scope 4's slider, whose unit C2b pinned to Hz (lab_view_b._UNIT_PIN): the researcher's 0.2 Hz reads 0.2 Hz (readout format .5g: the exact double 0.2)
    open_scope(b, "B3")
    open_fold(b, "view:B3:advanced")
    wait_until(lambda: "osc_frequency_hz = 0.2 Hz" in vtext(b, "view:B3:linked:t1"), 30, "the 0.2 Hz oscillation in the read-only linked row of scope 3")
    assert none_visible(b, "ctl:targets[t1].osc_frequency_hz")                                    # no editable copy in scope 3
    open_scope(b, "B4")
    wait_until(lambda: float(V(b, "ctl:targets[t1].osc_frequency_hz").locator(".widget-readout").first.inner_text()) == 0.2, 30, "the 0.2 Hz oscillation on scope 4's control")
    assert "Hz" in vtext(b, "row:targets[t1].osc_frequency_hz") and "mHz" not in vtext(b, "row:targets[t1].osc_frequency_hz")
    b.screenshot("app_12_reference_cw", full=False)
    V(b, "app:ref-sawtooth").click()
    wait_until(lambda: "record 50000 samples at 2 kHz" in strip(b), 60, "the sawtooth reference scene")
    wait_until(lambda: "stale none" in strip(b) and "not computed none" in strip(b), 240, "the sawtooth reference run (cost class run, a few seconds)")
    open_scope(b, "B1")
    wait_until(lambda: "Run all: " in vtext(b, "lab-message") or "stale none" in strip(b), 30)
    assert b.console_errors() == []


def test_reset_and_the_preset_selector_restore_the_scene(env):
    b, _ = env
    V(b, "reset-button").click()
    want = S.config_hash(A.fitted_default_state("lab_class_example"))[:12]                                     # the default scene of the CURRENT scale (the sawtooth reference of the previous test was lab class)
    wait_until(lambda: config_hash(b) == want and "scene scale lab_class_example" in strip(b), 30, "the reset to the default scene")
    select_option(b, "preset-dropdown", "ref_sawtooth_iq_single_scaled_noif")
    V(b, "preset-load").click()
    wait_until(lambda: "scene scale scaled_educational" in strip(b) and "record 20090 samples at 8 kHz" in strip(b), 60, "the scaled preset")
    wait_until(lambda: "stale none" in strip(b) and "not computed none" in strip(b), 120, "the preset to be computed")
    V(b, "reset-button").click()                                                                       # back to the default scene of the scaled scale for the tests that follow
    want = S.config_hash(A.fitted_default_state("scaled_educational"))[:12]
    wait_until(lambda: config_hash(b) == want, 30, "the reset to the scaled default scene")
    settle_chain(b)
    assert b.console_errors() == []


# ---------------------------------------------------------------------------------------------------------------- the oscilloscope tab
def osc_options(b):
    opts = V(b, "osc:trace").locator("select").first.evaluate("el => Array.from(el.options).map(o => [o.value, o.textContent])")
    return [(v, t.replace("\u00a0", " ")) for v, t in opts]                                           # the widget renders the spaces of an option as non-breaking spaces


def osc_add(b, key_prefix):
    sel = V(b, "osc:trace").locator("select").first
    opts = osc_options(b)
    idx = next((i for i, (v, t) in enumerate(opts) if t.strip().startswith(key_prefix)), None)
    assert idx is not None, f"no registered trace starting {key_prefix!r}: {[t for _, t in opts][:60]}"
    sel.select_option(index=idx)
    time.sleep(0.3)
    V(b, "osc:add").click()


def test_the_oscilloscope_overlays_signals_of_different_blocks_enforces_units_and_follows_a_change(env):
    b, _ = env
    fresh(b)
    open_scope(b, "B5")
    open_scope(b, "B8")
    pick_tab(b, "Oscilloscope")
    wait_until(lambda: V(b, "osc:trace").is_visible(), 20, "the oscilloscope tab")
    V(b, "osc:load-plots").click()
    wait_until(lambda: "scope plot(s) drawn" in vtext(b, "osc:message"), 120, "all plots registered")
    assert len(osc_options(b)) > 60
    osc_add(b, "B8 | s8_sampling | analog I")
    wait_until(lambda: "analog I" in vtext(b, "osc:channels"), 20, "the first channel")
    osc_add(b, "B5 | s5.echoes_sum | coherent sum")
    wait_until(lambda: "coherent sum" in vtext(b, "osc:channels"), 20, "the second channel (blocks 5 and 8, both volts over time)")
    sha_two = stable_sha(b, "fig:osc:image")
    osc_add(b, "B1 | b1.inst_frequency | f(t) commanded frequency")
    wait_until(lambda: "y_unit" in vtext(b, "osc:message") and "REFUSED" in vtext(b, "osc:message"), 20, "the unit refusal")
    assert "f(t) commanded frequency" not in vtext(b, "osc:channels")
    osc_add(b, "B8 | s8_spectra | ideal samples")
    wait_until(lambda: "x_unit" in vtext(b, "osc:message"), 20, "the domain refusal (frequency with time)")
    b.screenshot("app_13_oscilloscope_overlay", tag="osc:panel")
    toggle_click(b, "osc:mode", "stack")
    osc_add(b, "B1 | b1.inst_frequency | f(t) commanded frequency")
    wait_until(lambda: "f(t) commanded frequency" in vtext(b, "osc:channels") and "Hz" in vtext(b, "osc:channels"), 20, "the Hz trace in stack mode")
    wait_until(lambda: "stack of 3 traces" in vtext(b, "osc:caption"), 30, "the figure caption to say stack of 3 traces")
    sha_stack = stable_sha(b, "fig:osc:image")
    assert sha_stack != sha_two
    toggle_click(b, "osc:norm", "peak")
    wait_until(lambda: "normalised (peak)" in vtext(b, "osc:caption"), 30, "the caption to name the normalisation")
    toggle_click(b, "osc:mode", "overlay")
    wait_until(lambda: "overlay of 3 traces, normalised (peak)" in vtext(b, "osc:caption"), 30, "overlay with normalisation (units agree after the normalisation)")
    wait_until(lambda: "norm" in vtext(b, "osc:channels") and "[norm]" in vtext(b, "osc:channels"), 20, "the normalised unit in the channel table")
    b.screenshot("app_14_oscilloscope_normalised", tag="osc:panel")
    V(b, "fig:osc:zoom-in").click()
    V(b, "fig:osc:cursor").scroll_into_view_if_needed()
    bb = V(b, "fig:osc:cursor").locator(".noUi-base, .ui-slider, .widget-slider .slider-container").first.bounding_box()
    b.page.mouse.click(bb["x"] + 0.5 * bb["width"], bb["y"] + bb["height"] / 2)
    wait_until(lambda: "cursor at x" in vtext(b, "fig:osc:readout") and "analog I" in vtext(b, "fig:osc:readout"), 20, "the readout of every trace")
    h0 = config_hash(b)
    sha_before = stable_sha(b, "fig:osc:image")
    open_scope(b, "B1")
    slider_keys(b, "ctl:generator.bandwidth_hz", "ArrowRight", 4)
    wait_until(lambda: config_hash(b) != h0, 30)
    wait_until(lambda: "stale none" in strip(b), 120, "the chain recomputed")
    pick_tab(b, "Oscilloscope")
    wait_until(lambda: "STALE" not in vtext(b, "osc:channels") and 'data-status="CURRENT"' in V(b, "osc:channels").inner_html(), 60, "the selected traces current again")
    assert b.wait_image_change("fig:osc:image", sha_before, 60) != sha_before
    V(b, "osc:clear").click()
    wait_until(lambda: "no trace selected" in vtext(b, "osc:channels"), 20)
    assert b.console_errors() == []


def test_reset_opens_the_fitted_generator_window_and_the_oscilloscope_marks_the_scope_7_theory_preview(env):
    """Round 6 (after the VAL fix pass): the Reset button loads the SAME default scene the page opened with (generator view window fitted: a kHz-scale spectrum of whole repetitions, not a
    2 GHz snapshot), and the analytic IF responses of scope 7 (a THEORY PREVIEW while the IF chain has no result) are offered, drawn and named by the oscilloscope as previews."""
    b, _ = env
    fresh(b)
    V(b, "reset-button").click()                                                                   # a real Reset from whatever the earlier tests left
    wait_until(lambda: config_hash(b) == S.config_hash(A.fitted_default_state("scaled_educational"))[:12], 30, "the fitted default scene after Reset")
    settle_chain(b)
    open_scope(b, "B1")
    pick_tab(b, "Spectrum")
    wait_until(lambda: len(b.image_bytes("fig:b1.spectrum:image")) > 4000, 60, "the spectrum figure")
    win = wait_until(lambda: vtext(b, "fig:b1.spectrum:window") or None, 30, "the window label of the spectrum")
    assert "kHz" in win and "GHz" not in win, win
    b.screenshot("app_17_reset_fitted_spectrum", tag="view:b1.spectrum")
    pick_tab(b, "Oscilloscope")
    V(b, "osc:load-plots").click()
    wait_until(lambda: "scope plot(s) drawn" in vtext(b, "osc:message"), 120, "all plots registered")
    wait_until(lambda: any("B7 | s7_response | chain total" in t and "[theory preview]" in t for _, t in osc_options(b)), 20, "the chooser to name the preview")
    osc_add(b, "B7 | s7_response | chain total")
    wait_until(lambda: "chain total" in vtext(b, "osc:channels") and "THEORY PREVIEW" in vtext(b, "osc:channels"), 20, "the channel table to mark the preview")
    wait_until(lambda: "NOT the output of the chain" in vtext(b, "osc:notes"), 20, "the note under the figure")
    wait_until(lambda: len(b.image_bytes("fig:osc:image")) > 4000, 20, "the oscilloscope figure")
    b.screenshot("app_18_oscilloscope_theory_preview", tag="osc:panel")
    V(b, "osc:clear").click()
    wait_until(lambda: "no trace selected" in vtext(b, "osc:channels"), 20)
    assert b.console_errors() == []


# ---------------------------------------------------------------------------------------------------------------- the experiments tab
def test_the_experiments_tab_saves_loads_snapshots_compares_and_exports(env):
    b, export = env
    fresh(b)
    pick_tab(b, "Experiments")
    wait_until(lambda: V(b, "session:cfg-save").is_visible(), 20, "the experiments tab")
    h0 = config_hash(b)
    set_text(b, "session:cfg-name", "browser config")
    V(b, "session:cfg-save").click()
    p = export / "browser_config.labconfig.json"
    wait_until(lambda: p.is_file(), 30, "the configuration file")
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert doc["label"] == "SYNTHETIC" and doc["config_hash"][:12] == h0 and doc["certified"] is False
    wait_until(lambda: "saved" in vtext(b, "session:cfg-message"), 20)
    href = V(b, "session:cfg-link").locator("a.lab-download").first.get_attribute("href")
    assert base64.b64decode(href.split(",", 1)[1]) == p.read_bytes()                              # the downloadable copy in the page IS the file
    # snapshot A, change, snapshot B, compare
    set_text(b, "session:snap-name", "page A")
    V(b, "session:snap-take").click()
    wait_until(lambda: "snapshot" in vtext(b, "session:snap-message") and "page A" in vtext(b, "session:snap-list"), 60, "snapshot A")
    open_scope(b, "B2")
    slider_keys(b, "ctl:tx.gain_db", "ArrowRight", 6)
    wait_until(lambda: config_hash(b) != h0, 30)
    wait_until(lambda: "stale none" in strip(b), 120)
    pick_tab(b, "Experiments")
    set_text(b, "session:snap-name", "page B")
    V(b, "session:snap-take").click()
    wait_until(lambda: "page B" in vtext(b, "session:snap-list"), 60, "snapshot B")
    select_option(b, "session:snap-a", "page A")
    select_option(b, "session:snap-b", "page B")
    V(b, "session:snap-compare").click()
    wait_until(lambda: "tx.gain_db" in vtext(b, "session:cmp-summary"), 30, "the parameter diff")
    s = vtext(b, "session:cmp-summary")
    assert "parameter differences: 1" in s and "B2" in s
    sel = V(b, "session:cmp-trace").locator("select").first
    names = sel.evaluate("el => Array.from(el.options).map(o => o.value)")
    pick = next(n for n in names if n.startswith("B2.b2.") and "after TX" in n)
    sel.select_option(value=pick)
    wait_until(lambda: V(b, "fig:cmp:image").is_visible() and b.image_bytes("fig:cmp:image")[:8] == b"\x89PNG\r\n\x1a\n", 30, "the comparison figure")
    b.screenshot("app_15_comparison", tag="fig:cmp")
    # export the snapshot A with the downloadable copies
    select_option(b, "session:exp-select", "page A")
    set_checkbox(b, "session:exp-selected", False)
    V(b, "session:exp-run").click()
    wait_until(lambda: "exported" in vtext(b, "session:exp-message"), 120, "the export")
    files = sorted(export.glob("page_A.*"))
    assert {f.suffix for f in files} == {".npz", ".csv", ".json"}
    meta, tr, sc = L.load_npz(export / "page_A.npz")
    assert meta["label"] == "SYNTHETIC" and meta["certified"] is False and meta["name"] == "page A" and tr and sc
    # load the saved configuration back: the first hash returns
    set_text(b, "session:cfg-file", str(p))
    V(b, "session:cfg-load-file").click()
    wait_until(lambda: "hashes verified" in vtext(b, "session:cfg-message"), 60, "the load")
    wait_until(lambda: config_hash(b) == h0, 30, "the saved configuration hash to return")
    wait_until(lambda: "stale none" in strip(b), 120)
    # a tampered document is refused
    doc["state"]["blocks"]["generator"]["f0_hz"] = doc["state"]["blocks"]["generator"]["f0_hz"] * 1.01
    ta = V(b, "session:cfg-text").locator("textarea").first
    ta.fill(json.dumps(doc))
    V(b, "session:cfg-load-text").click()
    wait_until(lambda: "REFUSED" in vtext(b, "session:cfg-message") and "block_hashes" in vtext(b, "session:cfg-message"), 30, "the refusal of the tampered document")
    assert config_hash(b) == h0
    b.screenshot("app_16_experiments", tag="session:panel")
    assert b.console_errors() == []


def test_the_whole_session_left_no_console_error_and_the_page_never_reached_another_host(env):
    b, _ = env
    assert b.console_errors() == [] and b.blocked == []
    assert b.cell_errors() == []
