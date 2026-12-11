"""A2a FIX PASS, ROUND 4 - ui-A2a-N01: the y label of a dimensionless (normalised) trace was drawn as 'normalised ()'.

The reviewer's source scan found no 'normalised' ylabel in the laboratory; it missed `lab_oscilloscope.build_overlay_spec` (a parenthesised conditional) and the stack mode, whose
panels take `ylabel=l.label` while every normalised line has the unit '1' (lab_ui draws an empty unit as '()'). So the figure of the OSCILLOSCOPE (and of the snapshot comparison)
reached it. `lab_ui` is not an A2a file; `lab_oscilloscope.DimensionlessFigureView` draws the same figure and removes only the empty parentheses.

Oracles: the label strings the closed form gives (overlay: exactly 'normalised'; stack: the line labels; an unnormalised figure keeps its '[unit]'), read at SAVE time from the real
matplotlib Figure; and byte equality of the PNG with `lab_ui.render_png` whenever no label needed cleaning (the render is otherwise unchanged). SYNTHETIC."""
import io

import numpy as np
import pytest
from matplotlib.figure import Figure

from test_lab_app_common import make_app, SynthWorld
from test_lab_oscilloscope_panel import PanelWorld
from fmcwsim import lab_oscilloscope as O
from fmcwsim import lab_session as S
from fmcwsim import lab_ui as U


@pytest.fixture()
def pw():
    return PanelWorld()


@pytest.fixture()
def saved_ylabels(monkeypatch):
    """The y labels of every axes of every figure at the moment it is saved to PNG."""
    rec = []
    orig = Figure.savefig

    def savefig(self, *a, **k):
        rec.append([ax.get_ylabel() for ax in self.axes])
        return orig(self, *a, **k)
    monkeypatch.setattr(Figure, "savefig", savefig)
    return rec


def _add(pw, *keys):
    for k in keys:
        pw.pick(k)


def test_the_cleaner_removes_only_a_trailing_empty_parenthesis():
    fig = Figure()
    a1, a2, a3 = fig.subplots(3, 1)
    a1.set_ylabel("normalised ()")
    a2.set_ylabel("amplitude [mV]")
    a3.set_ylabel("()")                       # no leading label and no space: not the lab_ui pattern, kept as is
    assert O._clean_empty_unit_labels(fig) == 1
    assert [a.get_ylabel() for a in (a1, a2, a3)] == ["normalised", "amplitude [mV]", "()"]


def test_lab_ui_alone_draws_the_empty_parentheses_this_is_the_open_cause(pw, saved_ylabels):
    """Pins the OPEN cause in lab_ui.py:1839 (not an A2a file): the plain `render_png` of a normalised overlay. Skips, with a message, when lab_ui is fixed."""
    _add(pw, "fig.v1/v1", "fig.v2/v2")
    pw.panel.norm_tb.value = "peak"
    spec = pw.panel.view.spec
    saved_ylabels.clear()
    U.render_png(spec)
    if saved_ylabels[-1] == ["normalised"]:
        pytest.skip("lab_ui no longer draws '()' for a dimensionless unit: DimensionlessFigureView is a no-op now")
    assert saved_ylabels[-1] == ["normalised ()"]


def test_a_normalised_overlay_is_labelled_normalised_without_parentheses(pw, saved_ylabels):
    _add(pw, "fig.v1/v1", "fig.v2/v2")
    saved_ylabels.clear()
    pw.panel.norm_tb.value = "peak"
    assert isinstance(pw.panel.view, O.DimensionlessFigureView)
    assert saved_ylabels[-1] == ["normalised"]
    assert pw.panel.view.png[:8] == b"\x89PNG\r\n\x1a\n"
    pw.panel.norm_tb.value = "range"
    assert saved_ylabels[-1] == ["normalised"]


def test_a_normalised_stack_labels_each_panel_with_its_trace_only(pw, saved_ylabels):
    _add(pw, "fig.v1/v1", "fig.v2/v2")
    pw.panel.mode_tb.value = "stack"
    saved_ylabels.clear()
    pw.panel.norm_tb.value = "peak"
    assert saved_ylabels[-1] == ["v1", "v2"]


def test_a_single_normalised_trace_in_overlay_is_labelled_normalised_and_in_stack_by_its_name(pw, saved_ylabels):
    """overlay: `ylabel='normalised'` (build_overlay_spec); stack: `ylabel=line label` (closed form of the spec builder)."""
    _add(pw, "fig.v1/v1")
    saved_ylabels.clear()
    pw.panel.norm_tb.value = "peak"
    assert saved_ylabels[-1] == ["normalised"]
    pw.panel.mode_tb.value = "stack"
    assert saved_ylabels[-1] == ["v1"]


def test_an_unnormalised_figure_keeps_its_unit_and_the_png_is_the_one_lab_ui_draws(pw, saved_ylabels):
    """With nothing to clean the render is the parent's: same bytes as `lab_ui.render_png` of the same spec and window (Agg is deterministic)."""
    _add(pw, "fig.v1/v1")
    view = pw.panel.view
    x0, x1 = view.xlim()
    saved_ylabels.clear()
    ref = U.render_png(view.spec, xlim=(x0, x1), cursor_x=view.cursor_x, overlay=view.overlay, hidden=view.hidden, size_px=view.size_px)
    assert saved_ylabels[-1] == ["v1 [mV]"]              # peak 0.5 V = 500 mV: the engineering prefix of the data (closed form), the unit survives the cleaner
    assert view.png == ref
    assert view.window_label.value and "cursor at x" in view.readout_html.value


def test_a_hidden_figure_is_not_repainted_and_is_marked_pending(pw):
    _add(pw, "fig.v1/v1")
    view = pw.panel.view
    n = view.renders
    view.active = False
    pw.panel.norm_tb.value = "peak"                      # the spec changes while the tab is hidden
    assert view.renders == n and view._dirty is True
    view.activate(True) if hasattr(view, "activate") else setattr(view, "active", True)
    assert view.renders == n + 1 and view._dirty is False


def test_the_zoom_and_the_cursor_still_redraw_the_cleaned_figure(pw, saved_ylabels):
    _add(pw, "fig.v1/v1", "fig.v2/v2")
    pw.panel.norm_tb.value = "peak"
    saved_ylabels.clear()
    pw.panel.view.zoom(2.0)
    pw.panel.view.cursor.value = 100
    assert len(saved_ylabels) >= 2 and all(l == ["normalised"] for l in saved_ylabels)
    assert "cursor at x" in pw.panel.view.readout_html.value


def test_the_snapshot_comparison_figure_uses_the_same_view():
    app = make_app(start=False)
    assert isinstance(app.session_panel.cmp_view, O.DimensionlessFigureView)
