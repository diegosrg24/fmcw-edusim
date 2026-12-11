"""VAL fix pass in a REAL browser: headless Chromium (Playwright) on a private JupyterLab server (127.0.0.1, random port and token, stopped afterwards).
Scope 7 first view (ped-VAL-01): the 18 dependent controls are hidden behind the one 'enabled' box, the response is a labelled THEORY PREVIEW, ticking 'enabled' reveals the controls and the
chain runs on the scaled scene. Scope 1 first view (ped-VAL-02): the Spectrum tab opens on the fitted window (kHz-scale, whole repetitions), not on the 2 GHz snapshot. Screenshots for
human-style review: build_lab/VAL/fix/screens/. FAILS LOUDLY (never skips) when the stack is missing; real Colab and ipywidgets 7.7.1: PENDING."""
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab_browser_harness as BH  # noqa: E402  (a missing stack is a collection error, never a skip)

pytestmark = pytest.mark.browser
SHOTS = HERE.parent / "build_lab" / "VAL" / "fix" / "screens"
REPO = HERE.parent

SETUP = f'''
import sys
sys.path.insert(0, r"{REPO}")
from fmcwsim import lab_core as L, lab_ui as U, lab_view_c as V, lab_app as A
ENV = U.guard_setup()
'''
S7 = '''
LAB = V.ScopeLab("S7", state=L.set_field(L.default_state("scaled_educational"), "record.n_samples", 5000), debounce_s=0.4)
ROOT, CTRL, PANEL, STORE = LAB.root, LAB.ctrl, LAB.panel, LAB.store
_ = LAB.start(run=True)
'''
APP = '''
APP = A.LabApp(blocks=("B1", "B2", "B3"), export_dir="lab_exports_val", debounce_s=0.4)
APP.start()
ROOT = APP.widget
'''
SHOW = "_ = U.show(ROOT, report=ENV)\n"
DEPENDENT = ("lpf_family", "lpf_order", "lpf_fc_hz", "lpf_ripple_db", "gain_v", "hpf_enabled", "hpf_family", "hpf_order", "hpf_fc_hz", "initial_state", "period_s", "noise", "e_n_v_per_sqrt_hz",
             "oscillating_swept", "settling_policy", "settling_ratio", "output_tolerance_v", "input_error_bound_v")


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    BH.check_stack()
    d = tmp_path_factory.mktemp("nb_val")
    BH.write_notebook(d / "s7.ipynb", [SETUP, S7, SHOW])
    BH.write_notebook(d / "app.ipynb", [SETUP, APP, SHOW])
    srv = BH.JupyterLabServer(d)
    srv.start()
    try:
        yield srv
    finally:
        forced = srv.stop()
    assert forced == [] and srv.alive_pids() == [] and not BH.port_open(srv.port)


@pytest.fixture(scope="module")
def browser(server):
    b = BH.LabBrowser(server, shots_dir=SHOTS, viewport=(1500, 1250))
    b.__enter__()
    try:
        yield b
    finally:
        b.__exit__(None, None, None)


def test_scope7_first_view_and_enabling_the_chain(browser):
    b = browser
    b.open_notebook("s7.ipynb")
    b.collapse_sidebars()
    b.run_all()
    assert b.cell_errors() == []
    b.wait_tag("ctl:if_chain.enabled")
    assert b.loc("ctl:if_chain.enabled").is_visible()
    visible = [p for p in DEPENDENT if b.loc(f"ctl:if_chain.{p}").is_visible()]
    assert visible == [], f"controls still visible behind a disabled chain: {visible}"
    assert "Disabled or flagged controls" not in b.page.inner_text("body")
    b.wait_tag("fig:s7_response:image", 60000)
    tabs = b.text("scope:S7:tabs")
    assert "THEORY PREVIEW" in tabs
    b.screenshot("val_s7_01_first_view", full=False)
    b.screenshot("val_s7_01_controls", tag="scope:S7:controls")
    assert b.page.get_by_role("tab", name=re.compile("Waveform")).count() == 0                  # no empty 'not requested' tab (review ped-recheck-F06): the plots of the chain have no tab until it exists
    listed = b.page.evaluate("(cls) => document.querySelector('.' + cls).textContent", BH.tag_class("scope:S7:not-offered"))
    assert "Waveform" in listed and "tick 'enabled'" in listed and "Beat frequency" in listed       # ... and are listed, with the reason and the way out, under the tabs
    b.set_checkbox("ctl:if_chain.enabled", True)
    b.page.get_by_role("tab", name=re.compile("Waveform")).first.wait_for(state="visible", timeout=30000)      # the tabs of the chain appear with the choice that makes them producible
    for p in ("lpf_family", "lpf_order", "lpf_fc_hz", "output_tolerance_v"):
        b.loc(f"ctl:if_chain.{p}").wait_for(state="visible", timeout=20000)             # the widget messages of the click arrive asynchronously
    b.screenshot("val_s7_02_enabled_controls", tag="scope:S7:controls")
    b.wait_text("bar-B7-badge", lambda t: t.startswith("CURRENT"), timeout=180, what="B7 CURRENT after the automatic update")
    b.page.get_by_role("tab", name=re.compile("Waveform")).first.click()
    b.wait_tag("fig:s7_waveform:image", 60000)
    b.screenshot("val_s7_03_waveform_after_enable", tag="scope:S7:tabs")
    b.page.get_by_role("tab", name=re.compile("Response")).first.click()
    b.wait_text("scope:S7:tabs", lambda t: "THEORY PREVIEW" not in t, what="the preview chip gone once the chain has a result")
    assert b.console_errors() == []


def test_scope1_spectrum_opens_on_the_fitted_window(browser):
    b = browser
    b.open_notebook("app.ipynb")
    b.collapse_sidebars()
    b.run_all()
    assert b.cell_errors() == []
    b.wait_tag("fig:b1.inst_frequency:image", 120000)
    b.page.get_by_role("tab", name=re.compile("Spectrum")).first.click()
    b.wait_tag("fig:b1.spectrum:image", 60000)
    win = b.wait_text("fig:b1.spectrum:window", lambda t: "window" in t, what="the window label of the spectrum figure")
    b.screenshot("val_s1_01_spectrum_fitted", tag="view:b1.spectrum")
    # the fitted window (8 kHz, 196 samples: two whole repetitions) spans about 25 ms and a few kHz of spectrum; the unfitted one was a 2 GHz / 2 us snapshot
    assert "kHz" in win and "GHz" not in win, win
    assert b.console_errors() == []
