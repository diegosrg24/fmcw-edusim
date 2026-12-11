"""A1b_view -- fix pass round 2 in a REAL browser (headless Chromium on a private JupyterLab server, 127.0.0.1, random port and token, stopped afterwards):
* ped-fc-NEW1: the cursor of the I and Q plot read at a masked ramp restart says NaN in BOTH channels (it read 'Q 0 V' for an instant that is undefined);
* ui-A1b-F02: the scope shows the declared cost of an edit (callback and time to idle, compute AND drawing), and one real edit in the rendered frontend ends up current and inside the declared bound.
Screenshots: build_lab/A1b_view/screens/browser_fix2_*.png (read by eye).

FAILS LOUDLY (never skips) when the stack is missing. Real Colab and ipywidgets 7.7.1: NOT testable here (PENDING). SYNTHETIC."""
import re
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab_browser_harness as BH  # noqa: E402
from test_lab_view_b_browser import _session, act, badge, current, open_plot  # noqa: E402
from fmcwsim import lab_view_b as V  # noqa: E402

pytestmark = pytest.mark.browser


@pytest.fixture(scope="module")
def stack_info():
    return BH.check_stack()


@pytest.fixture(scope="module")
def session(stack_info, tmp_path_factory):
    yield from _session(stack_info, tmp_path_factory, "scaled_educational", "nb_view_b_fix2")


def test_the_cursor_at_a_masked_ramp_restart_reads_nan_in_i_and_in_q(session):
    b = session
    open_plot(b, "B6", "s6.iq_traces")
    b.slider_keys("fig:s6.iq_traces:cursor", "Home", 1)                                                       # the first sample of the record: the first ramp restart, a masked instant
    rd = b.wait_text("fig:s6.iq_traces:readout", lambda t: "NaN" in t, 20, "the readout at the masked instant")
    assert re.search(r"I[^\n]*NaN", rd), rd
    assert re.search(r"Q[^\n]*NaN", rd) and not re.search(r"Q\W+0\s*V", rd), rd                                  # never 'Q 0 V' for an undefined instant
    b.screenshot("browser_fix2_iq_traces_masked_instant", tag="view:s6.iq_traces")
    b.slider_keys("fig:s6.iq_traces:cursor", "ArrowRight", 3)                                                 # a few samples later: a measured sample, finite in both channels
    rd2 = b.wait_text("fig:s6.iq_traces:readout", lambda t: t != rd and "NaN" not in t, 20, "the readout at a measured sample")
    assert re.search(r"Q[^\n]*\d", rd2), rd2


def test_the_scope_declares_the_cost_of_an_edit_and_a_real_edit_stays_inside_it(session):
    b = session
    open_plot(b, "B6", "s6.iq_plane")
    st = b.text("view:B6:status")
    m = re.search(r"callback blocks ~([\d.]+) s; the figure is up to date in ~([\d.]+) s", st)
    assert m, st
    callback_s, idle_s = float(m.group(1)), float(m.group(2))
    assert "repaints of the visible figure" in st and "EMPIRICAL upper bound" in st and idle_s > callback_s
    t0 = time.time()
    act(b, "B6", lambda: b.slider_click("ctl:mixer.iq_gain_error", 0.6))
    current(b, "B6", 60)
    dt = time.time() - t0                                                                                     # wall time INCLUDING the browser: polling granularity and the Jupyter comm transport
    assert dt < idle_s + 5.0, (dt, idle_s)                                                                    # EMPIRICAL: the kernel bound plus a generous allowance (5 s) for the frontend transport and polling
    assert badge(b, "B6").startswith("CURRENT")
    b.screenshot("browser_fix2_scope6_cost_line", tag="view:B6:status")
