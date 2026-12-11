"""A1b_view - the laboratory-class scene of scopes 4-6 in a REAL browser (the expensive cost class: the learner must press Run; a change never recomputes it automatically). A separate file from
test_lab_view_b_browser.py because only one Playwright (sync API) session can live in a process. FAILS LOUDLY when the stack is missing. Real Colab / ipywidgets 7.7.1: NOT testable here (PENDING)."""
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab_browser_harness as BH  # noqa: E402
import test_lab_view_b_browser as BB  # noqa: E402  (helpers only)
from fmcwsim import lab_view_b as V  # noqa: E402

pytestmark = pytest.mark.browser


@pytest.fixture(scope="module")
def stack_info():
    return BH.check_stack()

@pytest.fixture(scope="module")
def lab_session(stack_info, tmp_path_factory):
    for b in BB._session(stack_info, tmp_path_factory, "lab_class_example", "nb_view_b_lab"):
        b.load_console_errors = list(b.console_errors())                                                           # see test_lab_view_b_browser_review.no_new_console_errors
        yield b


def test_the_laboratory_class_scene_waits_for_the_run_button_in_the_frontend(lab_session):
    b = lab_session
    assert BB.badge(b, "B4").startswith("NOT COMPUTED") and "cost class: run" in b.text("bar-B4-cost")
    BB.click_tab(b, "view:scopes-4-6", V.SCOPE_TITLES["B4"])
    BB.click_tab(b, "view:B4:tabs", V.TAB_TITLES["s4.signals"])
    b.wait_tag("view:s4.signals:reasons")
    txt = b.wait_text("view:s4.signals:reasons", lambda t: "press Run" in t, 20)
    assert "press Run" in b.text("view:B4:status")
    b.screenshot("browser_lab_class_not_computed", tag="view:B4")
    b.click("bar-B4-run")
    b.wait_text("bar-B4-badge", lambda t: t.startswith("CURRENT"), 120, "B4 current after Run")
    b.wait_tag("fig:s4.signals:image")
    assert len(b.image_bytes("fig:s4.signals:image")) > 5000
    b.screenshot("browser_lab_class_after_run", tag="view:B4")
    BB.act(b, "B4", lambda: b.slider_click("ctl:targets[t1].range_m", 0.3))
    b.wait_text("bar-B4-badge", lambda t: t.startswith("STALE"), 30, "B4 stale, not recomputed")
    time.sleep(1.0)
    assert BB.badge(b, "B4").startswith("STALE")                                                              # an expensive block is never recomputed by a change
    errs = b.console_errors()                                                                                  # no error after the load phase; the load phase of a lab-class session may show 'widget model not found' (a JupyterLab widget-manager race, about 1 load in 5, also without the fix-pass code)
    assert len(errs) == len(b.load_console_errors) and all("widget model not found" in e for e in b.load_console_errors), errs

