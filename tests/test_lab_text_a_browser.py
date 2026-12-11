"""A1a_text - the pedagogical text of scopes 1-3 in a REAL browser: headless Chromium (Playwright) on a private JupyterLab server (127.0.0.1, random port and token, stopped afterwards).
Every equation, derivation, unit table and plot explanation is displayed as an ipywidgets HTMLMath (exactly the HTML that lab_ui.scope_section_html / plot_text_html produce) and
typeset by the frontend's MathJax: the number of typeset formulas must equal the number of formulas in the text (a formula that MathJax cannot parse is an error element or stays
as raw source), no formula may be an error, no raw LaTeX source may remain visible, the console must be free of errors. Screenshots under build_lab/A1a_text/screens/ are kept for
human-style review of layout and readability.

This file FAILS LOUDLY (it never skips) when the stack (playwright, Chromium, JupyterLab) is missing. Real Colab and the Colab-provided ipywidgets 7.7.1 are NOT testable here (PENDING)."""
import re
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab_browser_harness as BH  # noqa: E402  (a missing stack is a collection error, not a skip)
from fmcwsim import lab_text_a as T  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402

pytestmark = pytest.mark.browser
SHOTS = HERE.parent / "build_lab" / "A1a_text" / "screens"
SETUP = r'''
import sys
sys.path.insert(0, r"@REPO@")
import ipywidgets as W
from IPython.display import display
from fmcwsim import lab_text_a as T, lab_ui as U
ENV = U.guard_setup()
'''
SHOW = r'''
BOXES = {}
for sid, sc in T.SCOPE_TEXTS.items():
    secs = U.scope_section_html(sc)
    items = [W.HTMLMath(value="<h3>" + sc.title + "</h3>")]
    for title, body in secs.items():
        items.append(W.HTMLMath(value="<h4>" + title + "</h4>" + body))
    for d in sc.derivations:
        items.append(W.HTMLMath(value="<h4>Derivation: " + d.title + "</h4><div>" + U._text(d.body) + "</div>"))
    for p in sc.plots:
        items.append(W.HTMLMath(value=U.plot_text_html(p)))
    box = W.VBox(items, layout=W.Layout(width="1100px"))
    U.tag(box, "mathcheck:" + sid)
    BOXES[sid] = box
    display(box)
'''


def formula_count(scope) -> int:
    """The number of formulas in what the notebook displays: $$...$$ (equations) and $...$ (inline) pieces of every displayed string."""
    secs = U.scope_section_html(scope)
    texts = list(secs.values()) + [d.body for d in scope.derivations] + [U.plot_text_html(p) for p in scope.plots]
    n = 0
    for t in texts:
        if "$" in t:
            n += len(re.findall(r"\$\$.+?\$\$|(?<!\$)\$(?!\$).+?(?<!\$)\$(?!\$)", t, re.S))
    return n


@pytest.fixture(scope="module")
def stack_info():
    return BH.check_stack()


@pytest.fixture(scope="module")
def session(stack_info, tmp_path_factory):
    d = tmp_path_factory.mktemp("nb_text_a")
    BH.write_notebook(d / "text_a.ipynb", [SETUP.replace("@REPO@", str(HERE.parent)), SHOW])
    srv = BH.JupyterLabServer(d)
    srv.start()
    try:
        with BH.LabBrowser(srv, shots_dir=SHOTS, viewport=(1300, 1000)) as b:
            b.open_notebook("text_a.ipynb")
            b.collapse_sidebars()
            b.run_all(timeout=240)
            yield b
    finally:
        forced = srv.stop()
    assert forced == [], f"the server needed {len(forced)} forced kills: {forced}"
    assert srv.alive_pids() == [] and not BH.port_open(srv.port)


def _typeset(b, tag, expected, timeout=120.0):
    t0 = time.time()
    last = -1
    while time.time() - t0 < timeout:
        n = b.loc(tag).locator("mjx-container").count()
        if n == expected:
            time.sleep(1.0)                                              # a late re-typeset would change the count
            if b.loc(tag).locator("mjx-container").count() == expected:
                return n
        last = n
        time.sleep(0.5)
    raise AssertionError(f"{tag}: {last} typeset formulas after {timeout} s, expected {expected}")


@pytest.mark.parametrize("sid", T.SCOPE_IDS)
def test_every_formula_of_the_scope_is_typeset_without_error(session, sid):
    b = session
    assert b.cell_errors() == []
    tag = f"mathcheck:{sid}"
    b.wait_tag(tag, 60000)
    expected = formula_count(T.SCOPE_TEXTS[sid])
    assert expected >= 60
    n = _typeset(b, tag, expected)
    assert n == expected
    box = b.loc(tag)
    assert box.locator("mjx-merror, [data-mjx-error], .MathJax_Error").count() == 0, box.locator("mjx-merror, [data-mjx-error]").first.inner_text()
    txt = b.text(tag)
    assert "\\frac" not in txt and "\\tau" not in txt and "$$" not in txt and "\\begin" not in txt     # no raw LaTeX source left on the page
    for title in ("Equations", "Units and parameters", "Validity conditions", "Limitations", "References (paraphrase, source, pages)"):
        assert title in txt
    assert txt.count("7. Valid and unsupported conclusions") == 3                                          # the seven items of the three plots
    b.screenshot(f"text_a_{sid}_top", tag=tag)
    assert len(b.console_errors()) == 0 and b.blocked == [], (b.console_errors(), b.blocked)


def test_layout_review_screenshots_of_the_dense_parts(session):
    """Screenshots of the densest elements for the human-style review (read with an image viewer): the equations of scope 1, the units table of scope 2, a derivation of scope 3."""
    b = session
    for sid, idx, name in (("scope1_generation", 1, "equations"), ("scope2_tx", 2, "units"), ("scope3_propagation", 9, "derivation_retarded_time")):
        box = b.loc(f"mathcheck:{sid}")
        child = box.locator(".widget-htmlmath-content").nth(idx)
        child.scroll_into_view_if_needed()
        SHOTS.mkdir(parents=True, exist_ok=True)
        child.screenshot(path=str(SHOTS / f"text_a_{name}.png"))
        assert (SHOTS / f"text_a_{name}.png").stat().st_size > 5000
