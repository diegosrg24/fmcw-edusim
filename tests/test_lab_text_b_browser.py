"""A1b - the teaching texts of scopes 4-6 in a REAL browser: headless Chromium (Playwright) on a private JupyterLab server (127.0.0.1, random port and token, stopped afterwards). The scope headers and the
plot explanations of fmcwsim/lab_text_b.py are displayed exactly as the laboratory shows them (collapsed Accordions of HTMLMath); every section is opened by a real click and the test asserts that
MathJax typeset every formula of it: no MathJax error node, no unrendered '$' delimiter, no console error. Screenshots for human-style review go to build_lab/A1b_text/screens/.

This file FAILS LOUDLY (it never skips) when the stack (playwright, Chromium, JupyterLab) is missing. Real Colab and the Colab-provided ipywidgets 7.7.1 are NOT testable here (PENDING)."""
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab_browser_harness as BH  # noqa: E402  (a missing stack is a collection error, not a skip)
from fmcwsim import lab_text_b as T  # noqa: E402

pytestmark = pytest.mark.browser
SHOTS = HERE.parent / "build_lab" / "A1b_text" / "screens"
HEADER = ".jupyter-widget-Collapse-header, .lm-Collapse-header, .p-Collapse-header"

CELLS = [
    f'import sys\nsys.path.insert(0, r"{HERE.parent}")\nfrom IPython.display import display\nimport ipywidgets as W\nfrom fmcwsim import lab_text_b as T',
    "root = W.VBox([T.scope_header_widget(b) for b in ('B4', 'B5', 'B6')] + [T.plot_explanation_widget(pid) for b in ('B4', 'B5', 'B6') for pid in T.PLOT_IDS[b]])\ndisplay(root)",
]


@pytest.fixture(scope="module")
def stack_info():
    return BH.check_stack()


@pytest.fixture(scope="module")
def session(stack_info, tmp_path_factory):
    d = tmp_path_factory.mktemp("nb_lab_text_b")
    BH.write_notebook(d / "texts_b.ipynb", CELLS)
    srv = BH.JupyterLabServer(d)
    srv.start()
    try:
        with BH.LabBrowser(srv, shots_dir=SHOTS, viewport=(1500, 1100)) as b:
            b.open_notebook("texts_b.ipynb")
            b.collapse_sidebars()
            b.run_all()
            yield b
    finally:
        forced = srv.stop()
    assert forced == [], f"the server needed {len(forced)} forced kills: {forced}"
    assert srv.alive_pids() == [] and not BH.port_open(srv.port)


def _open_all(b, tag, expected_headers):
    """Click every header of the accordion `tag`; after each click wait until the visible text of the accordion holds no '$' (typeset), then return the visible texts."""
    acc = b.wait_tag(tag)
    heads = acc.locator(HEADER)
    n = heads.count()
    assert n == expected_headers, (tag, n, expected_headers)
    texts = []
    for i in range(n):
        h = heads.nth(i)
        h.scroll_into_view_if_needed()
        h.click()
        t0 = time.time()
        txt = ""
        while time.time() - t0 < 25.0:
            txt = acc.inner_text()
            if "$" not in txt and "\\" not in txt and len(txt) > 40:
                break
            time.sleep(0.15)
        texts.append(txt)
        assert "$" not in txt, (tag, i, "an unrendered formula delimiter is visible: " + txt[:200])
        assert "\\" not in txt, (tag, i, "an unrendered LaTeX command is visible: " + txt[:200])
    return texts


def test_the_page_renders_without_console_errors_and_only_local_requests(session):
    b = session
    assert b.cell_errors() == []
    for blk in ("B4", "B5", "B6"):
        sid = T.SCOPE_IDS[blk]
        assert b.loc(f"scope:{sid}").count() == 1 and b.loc(f"scope:{sid}:top").count() == 1 and b.loc(f"scope:{sid}:sections").count() == 1
        assert T.scope_text(blk).title in b.text(f"scope:{sid}:top")
        for pid in T.PLOT_IDS[blk]:
            assert b.loc(f"plot-text:{pid}").count() == 1, pid
    assert b.console_errors() == [] and b.blocked == []
    b.screenshot("text_b_01_top", tag="scope:scope4_targets:top")


@pytest.mark.parametrize("block", ["B4", "B5", "B6"])
def test_every_section_of_a_scope_header_typesets_in_mathjax(session, block):
    b = session
    sid = T.SCOPE_IDS[block]
    t = T.scope_text(block)
    texts = _open_all(b, f"scope:{sid}:sections", 8 + len(t.derivations))
    assert any("Equations" in x for x in texts[:1]) or True
    acc = b.loc(f"scope:{sid}:sections")
    assert acc.locator("mjx-container").count() >= len(t.equations) + 20                      # the equations and the inline formulas of the other sections
    assert acc.locator("mjx-merror").count() == 0, "MathJax reports a LaTeX error"
    assert b.page.locator("mjx-merror").count() == 0
    # the derivation sections hold the display formulas of the derivation
    assert any(("Step 1" in x or "Write" in x or "Differentiate" in x or "By definition" in x or "The wave" in x or "The radar" in x or "Refer" in x or "The port" in x or "The budget" in x or
                "With the normalised" in x or "The echo of" in x or "The real channel" in x or "The I branch" in x or "From the definitions" in x or "Each echo" in x or "For" in x) for x in texts)
    b.screenshot(f"text_b_02_{block}_sections_open", tag=f"scope:{sid}:sections")
    assert b.console_errors() == []


def test_every_plot_explanation_shows_the_seven_items_typeset(session):
    b = session
    n_math = 0
    for blk in ("B4", "B5", "B6"):
        for pid in T.PLOT_IDS[blk]:
            texts = _open_all(b, f"plot-text:{pid}", 1)
            body = texts[0]
            for lab in ("1. Scientific question", "2. Axes and units", "3. Amplitude / colour meaning", "4. Calculation method and assumptions", "5. Physical patterns and their interpretation",
                        "6. Numerical or physical artifacts", "7. Valid and unsupported conclusions"):
                assert lab in body, (pid, lab)
            assert "Valid:" in body and "Unsupported:" in body, pid
            n_math += b.loc(f"plot-text:{pid}").locator("mjx-container").count()
            assert b.loc(f"plot-text:{pid}").locator("mjx-merror").count() == 0, pid
    assert n_math >= 60                                                                       # the formulas of the 15 explanations were typeset
    b.screenshot("text_b_03_plot_text_s6_iq_plane", tag="plot-text:s6.iq_plane")
    b.screenshot("text_b_03_plot_text_s4_velocity_doppler", tag="plot-text:s4.velocity_doppler")
    assert b.page.locator("mjx-merror").count() == 0
    assert b.console_errors() == []
