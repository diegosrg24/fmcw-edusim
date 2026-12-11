"""A2a FIX PASS - ui-A2a-R01 in a REAL browser with the DEFAULT output limits of the Jupyter server: ONE cell builds the whole laboratory (`LabApp(...)`, `start()`, `show()`) on a private
JupyterLab (127.0.0.1, random port and token, stopped afterwards) started WITHOUT any iopub_msg_rate_limit / iopub_data_rate_limit option (tests/lab_browser_harness.py), so the server
applies 1000 messages/s and 1 MB/s. The page must show the complete application: no 'IOPub message rate exceeded' text anywhere, the eleven tab titles, the mode note, the status strip with
the last-change line and one chip per block, the cost accordion title and the CURRENT badge of scope 1. Before the pacer (`lab_app.WidgetPacer`) the review measured the loss of tab
titles, the B1 chip, the mode note and the last-change line. The pacing measurements in a real kernel are in tests/test_lab_app_pace.py. This file FAILS LOUDLY (never skips) when the
stack is missing. Real Colab / ipywidgets 7.7.1: PENDING. SYNTHETIC."""
import re
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab_browser_harness as BH  # noqa: E402  (a missing stack is a collection error, not a skip)
from test_lab_app_common import SHOTS  # noqa: E402
from fmcwsim import lab_app as A  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402

pytestmark = pytest.mark.browser
SETUP = r'''
import sys
sys.path.insert(0, r"@REPO@")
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


def test_the_whole_laboratory_built_in_one_cell_reaches_the_page_complete_under_the_default_server_limits(tmp_path):
    BH.check_stack()
    export = tmp_path / "exports"
    BH.write_notebook(tmp_path / "rate.ipynb", [SETUP.replace("@REPO@", str(HERE.parent)), BUILD.replace("@EXPORT@", str(export)), SHOW], hide_inputs=True)
    srv = BH.JupyterLabServer(tmp_path)
    srv.start()
    try:
        assert "iopub" not in " ".join(srv.proc.args).lower()                                  # the DEFAULT limits: the harness passes no rate-limit option
        with BH.LabBrowser(srv, shots_dir=SHOTS, viewport=(1440, 1300)) as b:
            b.open_notebook("rate.ipynb")
            b.collapse_sidebars()
            for attempt in range(3):                                                           # the first Run-all can return before the kernel started the cells: run again, never silently
                b.run_all(timeout=600)
                try:
                    b.wait_tag("app:root", 120000)
                    break
                except Exception:
                    assert b.cell_errors() == [], b.cell_errors()
            else:
                raise AssertionError("the application did not render in three attempts")
            # the complete page: every tab title, the mode note, the strip with its last-change line and one chip per block, the cost accordion title
            titles = lambda: b.page.evaluate("() => Array.from(document.querySelectorAll('.jupyter-widgets .lm-TabBar-tabLabel, .jupyter-widgets .p-TabBar-tabLabel')).map(e => e.textContent.trim())")
            want = list(A.APP_TAB_TITLES.values())
            t0 = time.time()
            while time.time() - t0 < 60 and not all(w in titles() for w in want):
                time.sleep(0.3)
            b.screenshot("rate_default_limits_first_view", full=False)
            got = titles()
            assert all(w in got for w in want), (want, got)
            body = re.sub(r"\s+", " ", b.page.inner_text("body"))
            assert "IOPub message rate exceeded" not in body and "iopub_msg_rate_limit" not in body and "iopub_data_rate_limit" not in body
            assert b.cell_errors() == []
            mode_note = b.text("app:mode-note")
            assert mode_note.startswith("MODEL: INTEGRATED") and "every upstream block is yours" in mode_note
            strip = b.text("app:summary")
            assert "mode integrated" in strip and "scene scale scaled_educational" in strip and "configuration" in strip
            assert b.text("app:change") != ""
            for blk in L.BLOCKS:
                b.wait_tag(f"app:block:{blk}")
                assert b.text(f"app:block:{blk}").startswith(blk), blk
            assert b.page.locator("." + BH.tag_class("app:cost-acc")).first.inner_text().strip().startswith("Cost class of every block")
            badge = b.page.locator("." + BH.tag_class("bar-B1-badge") + ":visible").first
            t0 = time.time()
            while time.time() - t0 < 60 and not badge.inner_text().strip().startswith("CURRENT"):
                time.sleep(0.3)
            assert badge.inner_text().strip().startswith("CURRENT")
            assert b.console_errors() == [] and b.blocked == []
    finally:
        forced = srv.stop()
    assert forced == [] and srv.alive_pids() == [] and not BH.port_open(srv.port)
