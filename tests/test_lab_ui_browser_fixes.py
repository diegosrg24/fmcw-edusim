"""A0b fix pass - the browser-side evidence of the fixes ui-A0b-F03 (the laboratory is displayed ONCE), F04 (an equation with '<' / '>' / '&' is typeset), F05 (a figure without
data is never a silent blank) and F10 (the locator counts here are NOT vacuous: they use `page.locator(...)` without `.first`, unlike `LabBrowser.loc`, whose count() is always 1).

Real headless Chromium (Playwright) on a private JupyterLab server (127.0.0.1, random port and token, stopped afterwards), the NB-LAB-like demo of tests/lab_kernel_harness.py. This file
FAILS LOUDLY (never skips) when the stack is missing. Real Colab / ipywidgets 7.7.1: NOT testable here (PENDING). Screenshots: build_lab/A0b/screens/fix_*.png."""
import re
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab_browser_harness as BH  # noqa: E402  (a missing stack is a collection error, not a skip)
import lab_kernel_harness as KH  # noqa: E402

pytestmark = pytest.mark.browser
SHOTS = HERE.parent / "build_lab" / "A0b" / "screens"

EQ_CELL = r'''
EQS = (U.Equation("lt", r"a<b \; \text{and} \; c>d", "angle brackets"),
       U.Equation("tag", r"B<f_s", "a '<' followed by a letter used to open an HTML tag"),
       U.Equation("amp", r"\begin{aligned} a &= b \\ c &\le d \end{aligned}", "an aligned environment"),
       U.Equation("ent", r"x \&amp y", "an escaped ampersand followed by letters that read like a character reference"))
EQT = U.ScopeText(scope_id="eqs", block="B1", title="Equation escape", objective="o", question="q", equations=EQS, derivations=(),
                  units=(U.UnitRow("B", "bandwidth", "Hz"),), assumptions=("a",), validity=("v",),
                  correspondence=(U.Correspondence("NB-A", "s", ("waveform.inst_frequency",)),), interpretation=("i",), limitations=("l",),
                  references=(U.Reference("A", "T", "S", "1", "p"),), plots=())
EQH = U.scope_header(EQT)
U.show(EQH, report=ENV)
'''


def count(b, tag: str) -> int:
    """The number of DOM nodes of a tagged widget (NOT `LabBrowser.loc(tag).count()`, which is `.first` and therefore always 1)."""
    return b.page.locator("." + BH.tag_class(tag)).count()


@pytest.fixture(scope="module")
def stack_info():
    return BH.check_stack()


@pytest.fixture(scope="module")
def session(stack_info, tmp_path_factory):
    d = tmp_path_factory.mktemp("nb_lab_fixes")
    BH.write_notebook(d / "fixes.ipynb", KH.demo_cells() + [EQ_CELL])
    srv = BH.JupyterLabServer(d)
    srv.start()
    try:
        with BH.LabBrowser(srv, shots_dir=SHOTS, viewport=(1500, 1100)) as b:
            b.open_notebook("fixes.ipynb")
            b.collapse_sidebars()
            b.run_all()
            assert b.cell_errors() == []
            b.wait_tag("bar-B1-badge")
            b.wait_text("bar-B1-badge", lambda t: t.startswith("CURRENT"), 30, "initial B1")
            yield b
    finally:
        forced = srv.stop()
    assert forced == [], f"the server needed {len(forced)} forced kills: {forced}"
    assert srv.alive_pids() == [] and not BH.port_open(srv.port)


def test_the_standard_show_cell_displays_every_widget_exactly_once(session):
    """ui-A0b-F03: `U.show(ROOT, report=ENV)` rendered two synchronised copies of every control, image and Run button (v05_browser B1: 2 images, 2 Run buttons)."""
    b = session
    for tag in ("fig:b1:image", "fig:b2:image", "fig:b4:image", "bar-B2-run", "bar-B1-badge", "ctl:generator.bandwidth_hz", "reset-button", "targets-add", "scope:demo"):
        assert count(b, tag) == 1, (tag, count(b, tag))
    assert count(b, "scope:eqs") == 1
    assert b.page.locator(".jp-OutputArea-child .widget-vbox").count() >= 2                       # the demo ROOT and the equation header: one output area each
    outputs = b.page.locator(".jp-Notebook .jp-Cell .jp-OutputArea-child").evaluate_all("els => els.filter(e => e.querySelector('.lab-tag-fig_b1_image')).length")
    assert outputs == 1, "the demo laboratory is present in more than one output of the notebook"
    # the vacuity of the old check, shown once: LabBrowser.loc() is `.first`
    assert b.loc("fig:b1:image").count() == 1
    b.screenshot("fix_01_single_copy", full=False)


def test_a_figure_without_data_is_not_a_broken_image_and_names_its_state(session):
    """ui-A0b-F05: before the first compute of a 'run' block the browser showed a broken-image icon and no chip (B2 is a run-class block in the demo)."""
    b = session
    b.scroll_to("fig:b2:image")
    assert "NOT COMPUTED" in b.text("fig:b2:flag")
    nat = b.loc("fig:b2:image").evaluate("root => { const el = root.tagName === 'IMG' ? root : root.querySelector('img'); return el ? [el.complete, el.naturalWidth, el.naturalHeight] : null; }")
    assert nat is not None and nat[0] is True and nat[1] == 900 and nat[2] == 300, nat                 # the placeholder PNG, decoded by the browser
    b.screenshot("fix_02_no_data_placeholder", tag="fig:b2")
    b.click("bar-B2-run")
    b.wait_text("bar-B2-badge", lambda t: t.startswith("CURRENT"), 60, "B2 computed")
    assert b.text("fig:b2:flag") == ""
    nat2 = b.loc("fig:b2:image").evaluate("root => { const el = root.tagName === 'IMG' ? root : root.querySelector('img'); return [el.complete, el.naturalWidth]; }")
    assert nat2[0] is True and nat2[1] == 900


def test_equations_with_angle_brackets_and_ampersands_are_typeset_not_swallowed(session):
    """ui-A0b-F04: Equation('lt', 'a<b ... c>d') was displayed as the literal text '$$ad$$' because '<b' opened an HTML tag."""
    b = session
    b.scroll_to("scope:eqs:sections")
    b.page.locator(".lab-tag-scope_eqs_sections").get_by_text("Equations", exact=True).first.click()
    display = lambda: b.page.locator(".lab-tag-scope_eqs_sections mjx-container[display='true']").count()      # $$ ... $$ equations only (the units table holds inline math)
    t0 = time.time()
    while display() < 4 and time.time() - t0 < 30:
        time.sleep(0.2)
    assert display() == 4, "every one of the 4 display equations must be typeset by MathJax"
    text = b.loc("scope:eqs:sections").evaluate("el => el.textContent")
    assert "$$" not in text, text[:300]                                                             # nothing was left un-typeset
    mml = b.loc("scope:eqs:sections").evaluate("el => Array.from(el.querySelectorAll('mjx-assistive-mml')).map(m => m.textContent)")
    joined = " ".join(mml)
    assert "<" in joined and ">" in joined and "&" in joined, joined                                # the characters reached MathJax, decoded
    assert "amp" in joined                                                                          # '\&amp y': the letters of the would-be entity reached MathJax as text
    for sym in ("a", "b", "c", "d", "f", "s", "x", "y"):
        assert sym in joined
    b.screenshot("fix_03_equations_with_brackets", tag="scope:eqs")


def test_no_console_errors_during_the_fix_checks(session):
    assert session.console_errors() == [] and session.blocked == []
