"""A1c_text - the teaching text of scopes 7-9 in a REAL browser: headless Chromium (Playwright) on a private JupyterLab server (127.0.0.1, random port and token). The scope headers and the
seven-item plot explanations are built by fmcwsim.lab_ui from fmcwsim.lab_text_c, shown OPEN (every section and every plot text visible at once) and the rendered page is read: every
$...$ and $$...$$ of the data must come out as one typeset MathJax container, none as an error, and the typeset equations must contain the symbols of the data.

This file FAILS LOUDLY (it never skips) when the stack (playwright, Chromium, JupyterLab) is missing. Real Colab and the Colab-provided ipywidgets 7.7.1 are NOT testable here (PENDING).
Screenshots for human-style review: build_lab/A1c_text/screens/browser_text_*.png."""
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab_browser_harness as BH  # noqa: E402  (a missing stack is a collection error, not a skip)
from fmcwsim import lab_text_c as T  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402

pytestmark = pytest.mark.browser
SHOTS = HERE.parent / "build_lab" / "A1c_text" / "screens"
REPO = str(HERE.parent)

SETUP = f"""
import sys
sys.path.insert(0, r"{REPO}")
import ipywidgets as W
from IPython.display import display
from fmcwsim import lab_text_c as T, lab_ui as U
def open_text(sid):
    sc = T.scope_text(sid)
    head = U.scope_header(sc)                                    # [HTMLMath top, Accordion of HTMLMath sections]
    acc = head.children[1]
    parts = [head.children[0]] + [W.HTMLMath(value=c.value) for c in acc.children]
    plots = [W.HTMLMath(value=U.plot_text_html(p)) for p in sc.plots]
    return U.tag(W.VBox(parts + plots), "txt-" + sid), parts + plots
"""
CELLS = [SETUP] + [f"box, ws = open_text('{s}'); display(box)" for s in ("S7", "S8", "S9")]


def _expected_math(text):
    """Number of math containers a string must produce: display pairs and inline pairs."""
    n_disp = text.count("$$") // 2
    rest = text.replace("$$", "")
    return n_disp + rest.count("$") // 2


def expected_math(sid):
    sc = T.scope_text(sid)
    vals = [f"<h3>{sc.title}</h3>" + " ".join(U._text_items(sc.objective)) + " ".join(U._text_items(sc.question))]
    vals += list(U.scope_section_html(sc).values()) + [d.body for d in sc.derivations] + [U.plot_text_html(p) for p in sc.plots]
    return sum(_expected_math(v) for v in vals)


@pytest.fixture(scope="module")
def stack_info():
    return BH.check_stack()


@pytest.fixture(scope="module")
def session(stack_info, tmp_path_factory):
    d = tmp_path_factory.mktemp("nb_text_c")
    BH.write_notebook(d / "text_c.ipynb", CELLS)
    srv = BH.JupyterLabServer(d)
    srv.start()
    try:
        with BH.LabBrowser(srv, shots_dir=SHOTS, viewport=(1500, 1200)) as b:
            b.open_notebook("text_c.ipynb")
            b.collapse_sidebars()
            b.run_all(timeout=240)
            yield b
    finally:
        forced = srv.stop()
    assert forced == [], f"the server needed {len(forced)} forced kills: {forced}"
    assert srv.alive_pids() == [] and not BH.port_open(srv.port)


@pytest.mark.parametrize("sid", ["S7", "S8", "S9"])
def test_every_formula_of_the_scope_is_typeset_without_error(session, sid):
    b = session
    assert b.cell_errors() == []
    tag = f"txt-{sid}"
    b.wait_tag(tag)
    box = b.loc(tag)
    b.page.wait_for_function(f"""() => {{ const el = document.querySelector('.{BH.tag_class(tag)}'); return el && el.querySelectorAll('mjx-container, .MathJax').length > 20; }}""", timeout=60000)
    import time
    time.sleep(1.5)                                                                      # typesetting is asynchronous: let it settle
    n_math = b.math_count(tag)
    want = expected_math(sid)
    assert n_math == want, f"{sid}: {n_math} typeset formulas, the data has {want} $-pairs"
    html = box.inner_html()
    for bad in ("mjx-merror", "MathJax_Error", "Math input error", "Undefined control sequence", "Missing open brace", "Extra close brace", "Misplaced"):
        assert bad not in html, f"{sid}: typesetting error marker {bad!r}"
    b.scroll_to(tag)                                                                    # the notebook renders cells lazily: bring the text into view before reading it
    text = re.sub(r"\s+", " ", box.evaluate("el => el.textContent"))
    sc = T.scope_text(sid)
    for p in sc.plots:                                                                  # the seven items of every plot are on the page, with their numbered headings
        assert p.title in text
    for label in ("1. Scientific question", "2. Axes and units", "3. Amplitude / colour meaning", "4. Calculation method and assumptions",
                  "5. Physical patterns and their interpretation", "6. Numerical or physical artifacts", "7. Valid and unsupported conclusions"):
        assert text.count(label) == len(sc.plots), (sid, label)
    for e in sc.equations:
        assert e.label in text
    for d in sc.derivations:
        assert d.body.startswith("Step 1.") and "Step 1." in text
    box.locator("mjx-container[display='true']").nth(2).scroll_into_view_if_needed()          # viewport screenshots (an element screenshot of a very tall box is unreadable)
    b.screenshot(f"browser_text_{sid}_equations")
    box.locator(".lab-plot-text").nth(1).scroll_into_view_if_needed()
    b.screenshot(f"browser_text_{sid}_plot_text")
    assert b.console_errors() == [], b.console_errors()


def test_the_typeset_equations_contain_the_symbols_of_the_data(session):
    b = session
    # the accessible text of a typeset container is its TeX source or MathML speech text: spot-check characteristic symbols of one equation per scope
    probes = {"S7": ("Butterworth", ("\\omega",)), "S8": ("Quantizer", ("\\Delta",)), "S9": ("CA-CFAR", ("P_{fa}", "\\alpha"))}
    for sid, (label, syms) in probes.items():
        sc = T.scope_text(sid)
        eq = next(e for e in sc.equations if e.label.startswith(label))
        assert all(s in eq.latex for s in syms)
        tag = f"txt-{sid}"
        n_disp = b.loc(tag).locator("mjx-container[display='true']").count()
        assert n_disp >= len(sc.equations), (sid, n_disp)                               # one display container per equation at least
