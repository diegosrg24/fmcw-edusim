"""B1b (campaign C, item 4): the 'same few accordion headers before the first figure' contract of test_lab_app_round3 for scopes 7-9.

C2c added a collapsed accordion 'Acquisition, observation time, FFT grid, physical resolution, zero padding (five separate things)' to scope 9 BEFORE the figure (4 headers instead of the
contract's 3: Theory, Advanced parameters, Display options). The table is a derived-quantity table of the B9 result, so B1b moved its accordion into the 'Derived quantities' section
AFTER the figure (next to 'All derived quantities of this scope'); the acquisition EDITORS and the always-visible resolution line (zero padding never improves the resolution) stay where
they were. Oracle: an independent document-order walk of the real widget tree of a LabApp built in process (no kernel, no browser). SYNTHETIC."""
import sys
from pathlib import Path

import ipywidgets as W
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from test_lab_app_common import make_app  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402


def doc_order(w, collapsed=False):
    """Depth-first document order -> (widget, inside a collapsed accordion / an unselected tab page)."""
    yield w, collapsed
    if isinstance(w, (W.Accordion, W.Tab)):
        sel = getattr(w, "selected_index", None)
        for i, c in enumerate(w.children):
            yield from doc_order(c, collapsed or sel != i)
    else:
        for c in getattr(w, "children", ()) or ():
            yield from doc_order(c, collapsed)


def headers_before_first_figure(panel):
    out = []
    for w, coll in doc_order(panel.widget):
        if isinstance(w, W.Image) or (isinstance(w, W.Output) and not coll):
            break
        if not coll and isinstance(w, W.Accordion):
            out += [w.get_title(i) for i in range(len(w.children))]
    return out


@pytest.fixture(scope="module")
def app():
    return make_app()


@pytest.mark.parametrize("blk", ["B7", "B8", "B9"])
def test_scopes_7_to_9_show_theory_advanced_and_display_options_before_the_first_figure(app, blk):
    p = app.panels[blk]
    got = headers_before_first_figure(p)
    assert len(got) == 3, got                                                      # round-3 contract: 2 before the Essential / Advanced pass + the Advanced accordion
    assert got[0].startswith("Theory of this scope") and got[1].startswith("Advanced parameters (") and got[2].startswith("Display options")


def test_the_scope9_acquisition_table_is_kept_and_sits_under_derived_quantities_after_the_figure(app):
    p = app.panels["B9"]
    acc = p.acq_acc
    assert isinstance(acc, W.Accordion) and acc.selected_index is None and list(acc.children) == [p.acq_table_html]
    assert acc.get_title(0).startswith("Acquisition, observation time, FFT grid, physical resolution, zero padding")
    assert acc._lab_tag == "scope:S9:acquisition-table" and app.ctrl.widget_by_tag("scope:S9:acquisition-table") is acc
    kids = list(p.analysis_box.children)
    assert kids.index(acc) == kids.index(p.derived_acc) + 1                        # next to 'All derived quantities of this scope'
    top = list(p.widget.children)
    assert top.index(p.tabs) < top.index(p.analysis_box)                           # the analysis section follows the figure tabs
    assert not any(w is acc for w in U.walk(p.extra_box))                          # no longer before the figure
    # what stays before the figure: the resolution line (visible) and the acquisition editors
    assert any(w is p.resolution_html for w in U.walk(p.extra_box))
    assert all(any(w is box for w in U.walk(p.extra_box)) for (_w, _c, box) in p.acq_rows.values())
    for w, coll in doc_order(p.widget):
        if w is p.resolution_html:
            assert not coll                                                       # never inside a collapsed section
            break
    else:
        raise AssertionError("resolution line not found")
    editors = app.ctrl.widget_by_tag("scope:S9:acquisition-editors")
    assert editors is not None and "under <i>Derived quantities</i>, below the figure" in editors.children[0].value      # the editors say where the table went
