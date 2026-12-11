"""A2a - the OscilloscopePanel widgets (REAL ipywidgets objects, in-process, manual debouncer) on a synthetic registry: the trace chooser with its compatibility labels, Add / Remove /
Clear, the refusal chips with the named parameter and the revert of a refused mode / normalisation, the channel table with the status of every trace, the figure (PNG, zoom, the
nearest-sample readout against a brute-force search), the hidden-tab rule, the loader button, and that nothing here writes the laboratory state. SYNTHETIC."""
import re

import numpy as np
import pytest

from test_lab_app_common import SynthWorld, fake_spec, tr, plain
from fmcwsim import lab_core as L
from fmcwsim import lab_oscilloscope as O
from fmcwsim import lab_ui as U


class PanelWorld(SynthWorld):
    def __init__(self, loader=None):
        super().__init__()
        self.store = L.LabStore(self.state)
        self.ctrl = U.LabController(self.store, debounce_s=0.0, backend="manual", registry=self.registry)
        self.osc = O.Oscilloscope(self.registry, lambda: self.store.state, lambda b: self.block_status[b])
        self.panel = O.OscilloscopePanel(self.osc, self.ctrl, loader=loader)

    def settle(self):
        n = 0
        while not self.ctrl.debouncer.idle and n < 10:
            self.ctrl.debouncer.flush()
            n += 1

    def pick(self, key, view_as="as_displayed"):
        self.panel.block_dd.value = ""
        self.panel._rebuild_choices()
        self.panel.trace_dd.value = key
        self.panel.view_as.value = view_as
        self.panel.add_button.click()


@pytest.fixture()
def pw():
    return PanelWorld()


def tag(pw, name):
    return pw.ctrl.widget_by_tag(name)


def test_every_control_is_tagged_and_the_chooser_lists_all_registered_traces(pw):
    for t in ("osc:block", "osc:trace", "osc:view-as", "osc:add", "osc:remove", "osc:clear", "osc:selected", "osc:mode", "osc:norm", "osc:refresh", "osc:load-plots", "osc:message",
              "osc:channels", "osc:notes", "osc:count", "osc:panel", "fig:osc:image", "fig:osc:xrange", "fig:osc:cursor", "fig:osc:readout", "plot-text:osc.compare"):
        assert tag(pw, t) is not None, t
    keys = [k for _, k in pw.panel.trace_dd.options]
    assert len(keys) == 7 and "fig.v1/v1" in keys
    assert "7 registered trace(s)" in plain(pw.panel.count.value)
    assert {w.__class__.__name__ for w in U.walk(pw.panel.widget)} <= {"VBox", "HBox", "HTML", "HTMLMath", "Dropdown", "Button", "ToggleButtons", "Image", "IntRangeSlider", "IntSlider",
                                                                       "Accordion", "Checkbox"}


def test_the_block_filter_restricts_the_chooser(pw):
    pw.panel.block_dd.value = "B8"
    assert sorted(k for _, k in pw.panel.trace_dd.options) == ["fig.sp/sp", "fig.v2/v2"]
    pw.panel.block_dd.value = ""
    assert len(pw.panel.trace_dd.options) == 7


def test_add_draws_the_figure_and_lists_the_channel_with_its_status(pw):
    p = pw.panel
    assert p.view.spec is None
    pw.pick("fig.v1/v1")
    pw.pick("fig.v2/v2")
    assert pw.osc.selection == ("fig.v1/v1", "fig.v2/v2")
    assert p.view.spec is not None and p.view.png[:8] == b"\x89PNG\r\n\x1a\n" and p.view.png_sha256
    rows = re.findall(r'data-key="([^"]+)" data-status="(\w+)"', p.channels_html.value)
    assert rows == [("fig.v1/v1", "CURRENT"), ("fig.v2/v2", "CURRENT")]
    assert [k for _, k in p.selected_dd.options] == ["fig.v1/v1", "fig.v2/v2"]
    assert "2 selected" in plain(p.count.value)
    assert "nothing is resampled" in plain(p.notes_html.value)


def test_a_refused_add_shows_the_named_parameter_and_changes_nothing(pw):
    p = pw.panel
    pw.pick("fig.v1/v1")
    sha0 = p.view.png_sha256
    pw.pick("fig.sp/sp")
    assert p.last_refusal[0] == "x_unit" and "REFUSED" in plain(p.message.value) and "x_unit" in plain(p.message.value) and "same domain" in plain(p.message.value)
    assert pw.osc.selection == ("fig.v1/v1",) and p.view.png_sha256 == sha0
    pw.pick("fig.fr/fr")
    assert p.last_refusal[0] == "y_unit" and "stack" in plain(p.message.value)
    p.trace_dd.options = [("(no registered trace yet)", "")]
    assert p.add_current() is False and p.last_refusal[0] == "key"


def test_a_refused_mode_or_normalisation_reverts_the_toggle_and_keeps_the_figure(pw):
    p = pw.panel
    pw.pick("fig.v1/v1")
    p.mode_tb.value = "stack"
    pw.pick("fig.fr/fr")
    assert pw.osc.mode == "stack" and len(p.view.spec.panels) == 2
    p.mode_tb.value = "overlay"                                           # refused: V and Hz
    assert p.mode_tb.value == "stack" and pw.osc.mode == "stack" and p.last_refusal[0] == "y_unit"
    p.norm_tb.value = "peak"
    p.mode_tb.value = "overlay"                                           # now allowed
    assert pw.osc.mode == "overlay" and len(p.view.spec.panels) == 1 and all(l.y_unit() == "1" for l in p.view.spec.lines())
    p.norm_tb.value = "none"                                              # refused again: units differ
    assert p.norm_tb.value == "peak" and pw.osc.normalization == "peak"


def test_view_as_changes_what_is_added(pw):
    pw.pick("fig.iq/iq", "abs")
    assert pw.osc.channels()[0].transform == "abs"
    assert np.allclose(pw.panel.view.spec.lines()[0].values(), np.abs(pw.iq.y), rtol=1e-12)
    pw.pick("fig.v1/v1", "imag")
    assert pw.panel.last_refusal[0] == "transform"


def test_remove_and_clear(pw):
    p = pw.panel
    pw.pick("fig.v1/v1")
    pw.pick("fig.v2/v2")
    p.selected_dd.value = "fig.v1/v1"
    p.remove_button.click()
    assert pw.osc.selection == ("fig.v2/v2",) and [l.label for l in p.view.spec.lines()] == ["v2"]
    p.clear_button.click()
    assert pw.osc.selection == () and p.view.spec is None and "no trace selected" in plain(p.channels_html.value)
    assert [k for _, k in p.selected_dd.options] == [""]
    p.remove_button.click()                                               # nothing to remove: no exception
    assert pw.osc.selection == ()


def test_the_readout_is_the_nearest_sample_of_every_visible_trace_with_units(pw):
    p = pw.panel
    pw.pick("fig.v1/v1")
    pw.pick("fig.v2/v2")
    p.view.set_cursor(0.37)
    rows = p.readout()
    xc = p.view.cursor_x
    for r, src in zip(rows, (pw.v1, pw.v2)):
        j = int(np.argmin(np.abs(src.x - xc)))                            # brute force
        assert r.index == j and r.x == src.x[j] and r.value == pytest.approx(src.y[j], rel=1e-12) and r.y_unit == "V"
    txt = plain(p.view.readout_html.value)
    assert "cursor at x =" in txt and "v1" in txt and "v2" in txt and " V" in txt
    p.view.zoom(4.0)
    assert p.view.xlim()[1] - p.view.xlim()[0] == pytest.approx(0.25 * (pw.t[-1] - pw.t[0]), rel=1e-9)


def test_a_stale_figure_is_flagged_in_the_table_the_chip_and_the_watermark_after_the_debounce(pw):
    p = pw.panel
    pw.pick("fig.v1/v1")
    pw.pick("fig.v2/v2")
    pw.registry.set_stale("fig.v1", True)
    pw.settle()
    rows = re.findall(r'data-key="([^"]+)" data-status="(\w+)"', p.channels_html.value)
    assert rows == [("fig.v1/v1", "STALE"), ("fig.v2/v2", "CURRENT")]
    assert p.view.overlay == "STALE" and "STALE" in plain(p.message.value) and "v1" in plain(p.message.value)
    pw.registry.set_stale("fig.v1", False)
    pw.settle()
    assert p.view.overlay is None and plain(p.message.value) == ""


def test_a_configuration_change_flags_the_figure_at_once_through_the_block_status(pw):
    p = pw.panel
    pw.pick("fig.v1/v1")
    pw.block_status["B6"] = "STALE"
    pw.store.set("generator.bandwidth_hz", pw.store.state.generator.bandwidth_hz * 1.1)         # the store listener flags the figure without waiting for the debounce
    assert p.view.overlay == "STALE" and 'data-status="STALE"' in p.channels_html.value
    pw.block_status["B6"] = "CURRENT"
    pw.settle()
    assert p.view.overlay is None


def test_a_missing_trace_is_listed_and_the_rest_is_drawn(pw):
    p = pw.panel
    pw.pick("fig.v1/v1")
    pw.pick("fig.v2/v2")
    pw.registry.withdraw("fig.v1")
    pw.settle()
    assert 'data-status="MISSING"' in p.channels_html.value and "MISSING and not drawn" in plain(p.message.value)
    assert [l.label for l in p.view.spec.lines()] == ["v2"]


def test_a_hidden_panel_is_not_repainted_until_it_is_shown(pw):
    p = pw.panel
    pw.pick("fig.v1/v1")
    p.set_visible(False)
    n0 = p.view.renders
    pw.pick("fig.v2/v2")
    pw.registry.set_stale("fig.v1", True)
    pw.settle()
    assert p.view.renders == n0 and p._dirty                              # hidden: the model changed, no PNG was painted
    p.set_visible(True)
    assert p.view.renders > n0 and not p._dirty and p.view.overlay == "STALE"


def test_register_all_plots_calls_the_loader_and_refreshes_the_chooser():
    seen = []
    w = PanelWorld(loader=lambda blocks: seen.append(tuple(blocks)) or 3)
    assert w.panel.load_button.disabled is False
    w.panel.load_button.click()
    assert seen == [L.BLOCKS] and "3 scope plot(s) drawn" in plain(w.panel.message.value)
    assert PanelWorld().panel.load_button.disabled is True


def test_the_widget_actions_never_write_the_state_or_the_hashes(pw):
    st0, h0, cache0 = pw.store.state, L.block_hashes(pw.store.state), len(pw.store.cache.stale_blocks(pw.store.state))
    pw.pick("fig.v1/v1")
    pw.panel.mode_tb.value = "stack"
    pw.pick("fig.v2/v2")
    pw.panel.norm_tb.value = "peak"
    pw.panel.clear_button.click()
    assert pw.store.state is st0 and L.block_hashes(pw.store.state) == h0 and len(pw.store.cache.stale_blocks(pw.store.state)) == cache0
    assert not any(e[0] == "set" for e in pw.ctrl.events)


def test_the_seven_item_explanation_is_present():
    items = [lab for _, lab in U.PLOT_ITEMS]
    assert U.check_plot_text(O.OSC_PLOT_TEXT) == []
    html = U.plot_text_html(O.OSC_PLOT_TEXT)
    for lab in items:
        assert lab in html

