"""A1a_view - staleness, cost classes, Run and refusals of the scope panels of scopes 1-3 (in-process; REAL widgets, manual debouncer).
What is verified: an edit marks every obsolete figure STALE at once (synchronously, before any recomputation) and CURRENT only when its plot hash is the hash of the displayed configuration;
lightweight edits recompute after the debounce, exactly the blocks lab_core says became obsolete; an expensive block (cost class run) waits for its Run button while the figures say STALE;
the scope-3 plots are view evaluations (cost class auto) that follow edits without Run while the record-length B3 keeps its own status; the isolated mode leaves what is upstream untouched;
a refused combination shows the ENGINE's named parameter, no figure and no current badge (delay_model, clutter, phase_model, the transmit aperture bound), and is disabled / rejected with the reason.
Oracles are INDEPENDENT: lab_core's hashes computed in the test, direct compute-layer calls, counters of the controller's own event log, closed forms."""
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from test_lab_view_a_common import (CA, L, T, U, V, World, plain)  # noqa: E402


@pytest.fixture(scope="module")
def scaled():
    w = World("scaled_educational", lazy=False)
    yield w
    assert w.ctrl.debouncer.errors == [] and all(p.errors == [] for p in w.panels.values())


@pytest.fixture(scope="module")
def lab():
    w = World("lab_class_example", lazy=False)
    yield w
    assert w.ctrl.debouncer.errors == [] and all(p.errors == [] for p in w.panels.values())


def vis(w, b):
    """The plot panel whose tab is selected in scope b."""
    p = w.panels[b]
    return p.plots[p.visible_plot()]


def computes(w):
    return {b: w.ctrl.count("compute", b) for b in ("B1", "B2", "B3")}


# ---------------------------------------------------------------------------------------------------------------- immediate STALE, then CURRENT
def test_an_upstream_edit_marks_every_obsolete_figure_stale_at_once_and_the_debounce_makes_them_current(scaled):
    w = scaled
    w.reset()
    for p in w.panels.values():
        p.render_all()
    sha0 = w.pngs()
    row = w.panels["B1"].rows["generator.bandwidth_hz"]
    row.widget.value = row.widget.value * 0.5
    # BEFORE the debounce: nothing obsolete is current
    assert w.ctrl.debouncer.pending() != ()
    st = w.plot_status()
    assert set(st.values()) == {"STALE"}                                            # integrated chain: scopes 1, 2 and 3 all depend on the bandwidth
    assert set(w.status().values()) == {"STALE"}
    vp = vis(w, "B1")
    assert vp.view.overlay == "STALE" and "STALE" in plain(vp.status.value) and vp.pd.state_hash != CA.plot_hash(vp.pid, w.state)
    assert "STALE" in plain(w.ctrl.bars["B1"].badge.value) and "OBSOLETE" in plain(w.ctrl.bars["B1"].footer.value)
    assert "STALE" in plain(w.panels["B1"].info_flag.value) and "previous configuration" in plain(w.panels["B1"].info_flag.value)
    assert any(e.stale for e in w.ctrl.registry.entries() if e.plot_id == vp.pid)   # the oscilloscope feed is flagged too
    assert vp.view.png_sha256 != "" and vp.pd.series                                # the OLD data is still on screen, flagged
    w.settle()
    assert set(w.plot_status().values()) == {"CURRENT"} and set(w.status().values()) == {"CURRENT"}
    for p in w.panels.values():
        p.render_all()
    sha1 = w.pngs()
    same = {"b2.pattern", "b3.power_distance"}                                      # the pattern of an antenna without a declared pattern and the power density do not depend on the sweep
    assert all(sha1[k] != sha0[k] for k in sha0 if k not in same) and all(sha1[k] == sha0[k] for k in same)       # the others changed with the generator bandwidth; these two are bit for bit the same picture
    for p in w.panels.values():
        for pid, pp in p.plots.items():
            assert pp.pd.state_hash == CA.plot_hash(pid, w.state) and pp.view.overlay is None
    assert plain(w.panels["B1"].info_flag.value) == ""
    h = L.block_hash(w.state, "B1")
    assert f"hash {h[:12]} (current)" in plain(w.ctrl.bars["B1"].footer.value)
    w.reset()


def test_only_the_blocks_lab_core_calls_obsolete_are_recomputed_and_a_return_to_a_former_value_is_a_cache_hit(scaled):
    w = scaled
    w.reset()
    n0 = computes(w)
    ch_before = len(w.ctrl.events)
    w.store.set("targets[t1].reflection_mag", 0.5)                                             # C2a: the reflection factor is scope 4's control (a read-only linked row in scope 3): set the field itself
    w.settle()
    ev = [e for e in w.ctrl.events[ch_before:] if e[0] == "change"]
    assert ev and ev[0][2][0] == "B3" and "B1" not in ev[0][2] and "B2" not in ev[0][2]         # lab_core: a reflection factor makes B3 (and, integrated, what follows) obsolete
    n1 = computes(w)
    assert n1["B1"] == n0["B1"] and n1["B2"] == n0["B2"] and n1["B3"] == n0["B3"] + 1          # a reflection factor reaches B3 and what follows, not the generator / transmitter
    w.store.set("targets[t1].reflection_mag", 1.0)                                              # back to the first value: the results are cached
    w.settle()
    assert set(w.plot_status().values()) == {"CURRENT"}
    assert computes(w) == n1                                                                    # no recomputation of a configuration already computed
    w.reset()


def test_five_edits_inside_the_quiet_window_cause_one_recomputation_and_one_redraw(scaled):
    w = scaled
    w.reset()
    n0, r0 = computes(w), vis(w, "B1").view.renders
    row = w.panels["B1"].rows["generator.bandwidth_hz"]
    for v in (3.0, 3.2, 3.4, 3.6, 3.8):
        row.widget.value = v
    assert computes(w) == n0                                                                    # nothing computed yet: debounced
    w.settle()
    n1 = computes(w)
    assert all(n1[b] == n0[b] + 1 for b in ("B1", "B2", "B3"))                                  # ONE recomputation per obsolete block, not five
    assert w.state.generator.bandwidth_hz == 3800.0
    assert vis(w, "B1").view.renders - r0 <= 2                                                  # the STALE flag and the final figure
    w.reset()


def test_options_survive_a_configuration_change_and_a_hidden_tab_is_drawn_when_selected():
    w = World("scaled_educational", lazy=True)
    p = w.panels["B1"]
    p.set_option("b1.inst_frequency", "n_points", 300)
    w.settle()
    assert p.plots["b1.inst_frequency"].pd.options["n_points"] == 300
    p.select_plot("b1.spectrum")
    assert p.plots["b1.spectrum"].pd is not None and p.plots["b1.spectrum"].status_name == "CURRENT"
    p.rows["generator.f0_hz"].widget.value = p.rows["generator.f0_hz"].widget.value * 1.2
    assert p.plots["b1.spectrum"].status_name == "STALE" or p.plots["b1.spectrum"].view.overlay == "STALE"
    p.select_plot("b1.inst_frequency")                                                          # the hidden tab is drawn from the CURRENT data when selected
    w.settle()
    assert p.plots["b1.inst_frequency"].status_name == "CURRENT" and p.plots["b1.inst_frequency"].pd.options["n_points"] == 300
    assert len(p.plots["b1.inst_frequency"].pd.series[0].x) == 300
    w.reset()


def test_a_hidden_tab_is_flagged_stale_without_being_drawn_and_is_redrawn_when_selected():
    w = World("scaled_educational", lazy=True)
    p = w.panels["B1"]
    p.render_all()
    p.select_plot("b1.inst_frequency")
    hidden, shown = p.plots["b1.spectrum"], p.plots["b1.inst_frequency"]
    r_hidden, r_shown = hidden.view.renders, shown.view.renders
    row = p.rows["generator.f0_hz"]
    row.widget.value = row.widget.value * 1.2
    assert hidden.status_name == "STALE" and hidden.view.overlay == "STALE" and shown.status_name == "STALE"           # flagged at once ...
    assert hidden.view.renders == r_hidden and shown.view.renders == r_shown + 1                                     # ... but only the visible figure is drawn (a PNG costs about 0.1 s)
    w.settle()
    assert hidden.view.renders == r_hidden and hidden.status_name == "STALE" and shown.status_name == "CURRENT"
    p.select_plot("b1.spectrum")                                                                                      # selecting the tab draws it from the CURRENT data
    assert hidden.status_name == "CURRENT" and hidden.view.renders == r_hidden + 1 and hidden.pd.state_hash == CA.plot_hash("b1.spectrum", w.state)


# ---------------------------------------------------------------------------------------------------------------- isolated / integrated
def test_in_the_isolated_mode_an_upstream_edit_leaves_the_downstream_scopes_untouched():
    w = World("scaled_educational", lazy=False)
    for p in w.panels.values():
        p.render_all()
    w.store.set("mode", "isolated")
    w.settle()
    for p in w.panels.values():
        p.render_all()
    base = w.pngs()
    n0 = computes(w)
    assert all("ISOLATED" in plain(pp.note.value) for b in ("B2", "B3") for pp in w.panels[b].plots.values())    # the standard upstream is stated on every figure
    ch = w.store.set("generator.bandwidth_hz", 3000.0)
    assert ch.changed == ("B1",)                                                                # lab_core: isolated, a generator edit makes B1 obsolete only
    st = w.plot_status()
    assert {k: v for k, v in st.items() if k.startswith("b1.")} == {"b1.inst_frequency": "STALE", "b1.signal": "STALE", "b1.spectrum": "STALE"}
    assert {k: v for k, v in st.items() if not k.startswith("b1.")} == {k: "CURRENT" for k in st if not k.startswith("b1.")}      # B2 / B3 are studied on the CANONICAL upstream
    w.settle()
    for p in w.panels.values():
        p.render_all()
    after = w.pngs()
    assert all(after[k] == base[k] for k in base if not k.startswith("b1."))                    # the TX and propagation figures are bit for bit the same pictures
    assert all(after[k] != base[k] for k in base if k.startswith("b1."))
    n1 = computes(w)
    assert n1["B1"] == n0["B1"] + 1 and n1["B2"] == n0["B2"] and n1["B3"] == n0["B3"]
    # integrated: the same edit now reaches the downstream scopes
    w.store.set("mode", "integrated")
    w.settle()
    assert set(w.plot_status().values()) == {"CURRENT"}
    w.store.set("generator.bandwidth_hz", 3500.0)
    assert {k for k, v in w.plot_status().items() if v == "STALE"} == set(w.plot_status())
    w.settle()
    assert w.ctrl.debouncer.errors == []


def test_the_isolated_mode_is_studied_on_the_canonical_upstream_and_says_so():
    w = World("scaled_educational", lazy=True, mode="isolated")
    for b, p in w.panels.items():
        pd = p.plot_data(list(p.plots)[0])
        assert pd.mode == "isolated" and (b == "B1" or "canonical" in (pd.standard_upstream or "").lower() or "ISOLATED" in (pd.standard_upstream or ""))
    # a downstream block of an isolated study does not depend on a user edit of the generator: TX amplitude is the same before and after
    p2 = w.panels["B2"]
    before = p2.plot_data("b2.signals").series[0].y.copy()
    w.store.set("generator.f0_hz", 1300.0)
    w.settle()
    assert np.array_equal(p2.plot_data("b2.signals").series[0].y, before) and p2.plot_status("b2.signals") == "CURRENT"


# ---------------------------------------------------------------------------------------------------------------- cost class run
def test_an_expensive_generator_window_waits_for_its_run_button_and_the_figures_say_stale(lab):
    w = lab
    w.reset()
    for p in w.panels.values():
        p.render_all()
    assert w.ctrl.block_cost("B1")[0] == "auto"
    n0 = computes(w)
    w.panels["B1"].rows["generator.spectrum_n_samples"].widget.value = 1_300_000
    assert w.ctrl.block_cost("B1")[0] == "run" and w.ctrl.block_cost("B2")[0] == "run"        # the declared class follows the configuration (EMPIRICAL estimate > 0.75 s)
    assert "cost class: <b>run</b>" in w.ctrl.bars["B1"].cost.value and w.ctrl.bars["B1"].run_button.description == "Run"
    w.settle()
    assert computes(w) == n0                                                                  # NOT recomputed automatically
    assert w.ctrl.block_status("B1") == "STALE" and w.ctrl.block_status("B2") == "STALE"
    for pid in ("b1.inst_frequency", "b1.signal", "b1.spectrum", "b2.signals", "b2.spectra", "b2.pattern"):
        pp = w.panels["B1" if pid.startswith("b1") else "B2"].plots[pid]
        assert pp.status_name == "STALE" and (pp.view is None or pp.view.overlay in (None, "STALE"))
        assert pp.pd.stale or pp.pd.state_hash != CA.plot_hash(pid, w.state)
    p1 = w.panels["B1"]
    assert "press <b>Run</b>" in p1.status_html.value and plain(p1.status_html.value).startswith("STALE")
    assert p1.plots["b1.signal"].view.overlay == "STALE"                                      # the old figure is flagged, never shown as current
    p1.select_plot("b1.inst_frequency")
    ks = w.ctrl.bars["B1"].run_button
    ks.click()
    assert computes(w)["B1"] == n0["B1"] + 1 and w.ctrl.block_status("B1") == "CURRENT"
    assert {pid: p1.plots[pid].status_name for pid in p1.plots} == {pid: "CURRENT" for pid in p1.plots}
    assert w.ctrl.block_status("B2") == "STALE" and p1.errors == []
    pd = p1.plot_data("b1.inst_frequency")
    assert pd.is_current and pd.state_hash == CA.plot_hash("b1.inst_frequency", w.state)
    w.panels["B2"].run()                                                                       # the Run of the next scope
    assert w.ctrl.block_status("B2") == "CURRENT" and w.panels["B2"].plots["b2.spectra"].status_name == "CURRENT"
    w.panels["B1"].rows["generator.spectrum_n_samples"].widget.value = 4096                   # back to a light window: the automatic update returns
    w.settle()
    assert w.ctrl.block_cost("B1")[0] == "auto" and set(w.status().values()) <= {"CURRENT", "NOT_COMPUTED"}
    w.reset()


def test_the_record_length_propagation_block_has_its_own_run_while_the_scope_3_plots_need_none(lab):
    w = lab
    w.reset()
    p3 = w.panels["B3"]
    p3.render_all()
    assert w.ctrl.block_status("B3") == "NOT_COMPUTED" and w.ctrl.block_cost("B3")[0] == "run"
    assert "NOT COMPUTED" in plain(p3.status_html.value) and "press Run" in plain(p3.status_html.value)                  # the BLOCK needs Run ...
    assert {pid: pp.status_name for pid, pp in p3.plots.items()} == {pid: "CURRENT" for pid in p3.plots}     # view evaluation: cost class auto, current without Run
    assert all(pp.pd.source == "view_evaluation" and pp.pd.cost_class == "auto" for pp in p3.plots.values())
    assert "no Run needed" in plain(p3.plot_status_html.value) and "record-length block B3" in plain(p3.status_html.value)
    assert p3.derived()["tau_min"].status == "EVALUATED"                                         # the derived table does not wait for the Run either
    before = {pid: pp.pd.series[0].y.copy() for pid, pp in p3.plots.items()}
    w.ctrl.bars["B3"].run_button.click()
    assert w.ctrl.block_status("B3") == "CURRENT" and not w.ctrl.errors
    p3.render_all()
    assert {pid: pp.status_name for pid, pp in p3.plots.items()} == {pid: "CURRENT" for pid in p3.plots}
    after = {pid: pp.pd.series[0].y for pid, pp in p3.plots.items()}
    for pid in before:                                                                          # the two paths (view grid, record block) draw the same numbers
        assert np.array_equal(before[pid], after[pid], equal_nan=True), pid
    # an edit makes the record-length block obsolete (STALE) and does NOT compute it; the plots follow after the debounce
    n0 = w.ctrl.count("compute", "B3")
    p3.rows["targets[t1].range_m"].widget.value = 2.0
    assert w.ctrl.block_status("B3") == "STALE" and {pp.status_name for pp in p3.plots.values()} == {"STALE"}
    w.settle()
    assert w.ctrl.count("compute", "B3") == n0 and w.ctrl.block_status("B3") == "STALE"
    assert {pp.status_name for pp in p3.plots.values()} == {"CURRENT"}
    assert "STALE" in plain(p3.status_html.value) and "STALE" not in plain(p3.plot_status_html.value)
    assert p3.plots["b3.power_distance"].pd.derived is not None
    w.reset()


# ---------------------------------------------------------------------------------------------------------------- refusals
def _no_figure(pp):
    return pp.view is None or pp.view.spec is None


def test_a_refused_delay_model_names_its_parameter_on_the_control_the_plots_and_the_badge(scaled):
    w = scaled
    w.reset()
    for p in w.panels.values():
        p.render_all()
    row = w.panels["B3"].rows["propagation.delay_model"]
    labels = {v: lab for lab, v in row.widget.options}
    assert labels["exact"] == "exact" and "REFUSED" in labels["first_order"] and "REFUSED" in labels["stop_and_hop"]       # unsupported options are labelled before they are chosen
    row.widget.value = "first_order"
    w.settle()
    assert w.state.propagation.delay_model == "first_order"
    assert row.flag_status == "REFUSED" and "delay_model" in row.reason and "REFUSED" in plain(row.chip.value)
    p3 = w.panels["B3"]
    for pid, pp in p3.plots.items():
        assert pp.status_name == "REFUSED" and pp.pd.reasons[0].parameter == "delay_model" and "delay_model" in plain(pp.reasons.value)
        assert _no_figure(pp) and pp.view.widget.layout.display == "none"
    assert w.ctrl.block_status("B3") == "REFUSED" and "REFUSED" in plain(w.ctrl.bars["B3"].badge.value) and "delay_model" in plain(w.ctrl.bars["B3"].badge.value)
    assert not [e for e in w.ctrl.registry.entries() if e.plot_id.startswith("b3.")]            # no trace of a refused plot reaches the oscilloscope
    assert {k: v.value for k, v in p3.derived().items()}["tau_min"] is None and p3.derived()["tau_min"].status in ("REFUSED", "NOT_EVALUATED")
    assert V.table_values(p3.derived_widget.value)["tau_min"] == "n/a"
    # VAL fix sci-VAL-02: the delay model is read by the PROPAGATION block only. B2 (the transmitter) builds its scene with the exact model whatever the choice, so its plots stay CURRENT and
    # carry no refusal (before the fix the cold and the warm run disagreed about which block owned the refusal); no obsolete figure is current
    p2 = w.panels["B2"]
    assert {pp.status_name for pp in p2.plots.values()} == {"CURRENT"} and "delay_model" not in plain(p2.status_html.value) and w.ctrl.block_status("B2") == "CURRENT"
    assert w.panels["B1"].plots["b1.signal"].status_name in ("CURRENT", "STALE") and w.ctrl.block_status("B1") == "CURRENT"
    # recovery
    row.widget.value = "exact"
    w.settle()
    assert set(w.plot_status().values()) == {"CURRENT"} and not any(_no_figure(pp) for p in w.panels.values() for pp in p.plots.values() if p.visible_plot() == pp.pid)
    assert "REFUSED" not in plain(p2.status_html.value) and row.flag_status == ""
    w.reset()


def test_clutter_is_refused_by_name_and_does_not_touch_the_scopes_before_propagation(scaled):
    w = scaled
    w.reset()
    for p in w.panels.values():
        p.render_all()
    w.panels["B3"].rows["propagation.clutter"].widget.value = "requested"
    w.settle()
    for pp in w.panels["B3"].plots.values():
        assert pp.status_name == "REFUSED" and pp.pd.reasons[0].parameter == "clutter" and "clutter" in plain(pp.reasons.value) and "DEFERRED" in plain(pp.reasons.value)
    assert {pp.status_name for b in ("B1", "B2") for pp in w.panels[b].plots.values()} == {"CURRENT"}      # clutter does not exist before B3
    assert "clutter" in plain(w.ctrl.bars["B3"].badge.value) and w.ctrl.block_status("B3") == "REFUSED"
    assert "REFUSED" in plain(w.panels["B3"].status_html.value) and "clutter" in plain(w.panels["B3"].status_html.value)
    w.panels["B3"].rows["propagation.clutter"].widget.value = "none"
    w.settle()
    assert set(w.plot_status().values()) == {"CURRENT"}
    w.reset()


def test_the_reject_mode_rolls_back_a_refused_value_with_the_reason():
    w = World("scaled_educational", lazy=False, refusal_mode="reject")
    row = w.panels["B3"].rows["propagation.clutter"]
    row.widget.value = "requested"
    assert w.state.propagation.clutter == "none" and row.widget.value == "none"                # the state never held the refused value
    assert "clutter" in plain(w.ctrl.message.value) and any(e[0] == "rejected" for e in w.ctrl.events)
    assert set(w.plot_status().values()) == {"CURRENT"}


def test_a_phase_model_that_does_not_belong_to_the_waveform_is_refused_by_name(scaled):
    w = scaled
    w.reset()
    p1 = w.panels["B1"]
    p1.rows["generator.phase_model"].widget.value = "reset"
    w.settle()
    p1.rows["generator.kind"].widget.value = "cw"
    w.settle()
    assert w.state.generator.kind == "cw" and w.state.generator.phase_model == "reset"
    assert w.ctrl.block_status("B1") == "REFUSED"
    for pp in p1.plots.values():
        assert pp.status_name == "REFUSED" and pp.pd.reasons[0].parameter == "phase_model" and "phase_model" in plain(pp.reasons.value)
    assert "phase_model" in plain(w.ctrl.bars["B1"].badge.value)
    assert {pp.status_name for pp in w.panels["B3"].plots.values()} <= {"REFUSED", "NOT_EVALUATED"} and w.ctrl.block_status("B2") in ("NOT_EVALUATED", "CURRENT", "REFUSED")
    p1.rows["generator.phase_model"].widget.value = "vco"
    w.settle()
    assert set(w.plot_status().values()) == {"CURRENT"}
    w.reset()


def test_the_transmit_aperture_bound_refuses_run_and_plots_with_the_named_dimension_and_says_it_is_empirical(lab):
    w = lab
    w.reset()
    for p in w.panels.values():
        p.render_all()
    p2 = w.panels["B2"]
    p2.rows["tx.pattern"].widget.value = "rectangular_aperture"
    w.settle()
    assert w.ctrl.block_status("B2") == "CURRENT" and p2.plots["b2.pattern"].status_name == "CURRENT"      # 0.22 m is 1.6 wavelengths: inside the bound
    rw = p2.rows["tx.pattern_width_m"]
    assert rw.widget.max < rw.to_widget(10.0)                                                               # the slider range stops short of 10 m: the value comes through the state (a script, a preset)
    w.store.set("tx.pattern_width_m", 10.0)                                                                 # 10 m = 71.6 wavelengths: above the 25-wavelength bound (EMPIRICAL)
    assert rw.widget.value == rw.to_widget(10.0) and rw.widget.max >= rw.widget.value                       # the widget WIDENS, it never clamps a state value
    w.settle()
    assert w.ctrl.block_status("B2") == "REFUSED" and "width_m" in plain(w.ctrl.bars["B2"].badge.value)
    for pp in p2.plots.values():
        assert pp.status_name == "REFUSED" and pp.pd.reasons[0].parameter == "width_m" and "EMPIRICAL" in plain(pp.reasons.value) and _no_figure(pp)
    assert {pp.status_name for pp in w.panels["B3"].plots.values()} == {"NOT_EVALUATED"}
    assert w.panels["B2"].derived()["eirp"].value is None
    n0 = w.ctrl.count("compute", "B2")
    w.ctrl.bars["B2"].run_button.click()                                                                    # Run never computes the refused aperture either
    assert w.ctrl.block_status("B2") == "REFUSED" and "width_m" in w.ctrl.refused_runtime["B2"] and w.ctrl.count("compute", "B2") == n0
    rw.widget.value = rw.to_widget(0.22)
    w.settle()
    assert set(w.plot_status().values()) == {"CURRENT"} and w.ctrl.block_status("B2") == "CURRENT"
    w.reset()


def test_a_run_that_is_refused_replaces_the_stale_figures_by_the_named_reasons(lab):
    """No store change happens between the stale display and the refusal: only the block status moves (the status probe of the controller must switch the plots)."""
    w = lab
    w.reset(state=L.set_fields(L.default_state("lab_class_example"), [("tx.pattern", "rectangular_aperture")]))
    p2 = w.panels["B2"]
    for p in w.panels.values():
        p.render_all()
    w.store.set("generator.spectrum_n_samples", 1_300_000)                                  # cost class run for B1 and B2: nothing recomputes by itself
    w.store.set("tx.pattern_width_m", 10.0)                                                  # 71.6 wavelengths: above the EMPIRICAL aperture bound
    w.settle()
    assert w.ctrl.block_status("B2") == "STALE"
    assert {pp.status_name for pp in p2.plots.values()} == {"STALE"} and p2.plots["b2.pattern"].view.spec is not None      # the old figures, flagged
    w.ctrl.bars["B2"].run_button.click()                                                     # Run: the engine side refuses it
    assert w.ctrl.block_status("B2") == "REFUSED" and "width_m" in w.ctrl.refused_runtime["B2"]
    for pp in p2.plots.values():                                                              # no further store change, no debounce: the plots follow the block status at once
        assert pp.status_name == "REFUSED" and pp.pd.reasons[0].parameter == "width_m" and pp.view.spec is None, pp.pid
    assert w.ctrl.debouncer.pending() == ()
    w.store.set("tx.pattern_width_m", 0.22)
    w.store.set("generator.spectrum_n_samples", 4096)
    w.settle()
    w.reset()


def test_a_refusal_the_engine_makes_at_run_keeps_its_named_parameter_and_a_bare_message(scaled):
    """The branch no validated configuration reaches (the engine disagrees with lab_core.validate): checked on hand-built BlockOut objects of lab_chain."""
    from fmcwsim import lab_chain as C
    w = scaled
    w.reset()
    p3, st = w.panels["B3"], w.state
    why = [C.Reason("REFUSED", "delay_model", "the engine says no", "engine")]
    out = C._refused_out(st, "B3", "REFUSED", why, "auto", "f")
    exc = p3._refusal_of(out, w.runner, st)
    assert isinstance(exc, ValueError) and exc.parameter == "delay_model" and str(exc) == "the engine says no"          # bare: the controller adds 'parameter: '
    out2 = C._refused_out(st, "B3", "REFUSED", [], "auto", "f")
    assert p3._refusal_of(out2, w.runner, st).parameter == "B3"                                                          # no reason at all: the block names itself, nothing is invented
    up = C.ChainRunner()
    up.cache.put("B2", st, C._refused_out(st, "B2", "REFUSED", [C.Reason("REFUSED", "width_m", "upstream is refused", "engine")], "auto", "f"))
    ne = C._refused_out(st, "B3", "NOT_EVALUATED", [C.Reason("NOT_EVALUATED", None, "upstream", "lab_chain")], "auto", "f")
    exc = p3._refusal_of(ne, up, st)
    assert exc.parameter == "width_m" and "upstream B2 is REFUSED" in str(exc)                                            # the root cause first, with its named parameter


# ---------------------------------------------------------------------------------------------------------------- disabled controls with the reason
def test_a_control_that_does_not_belong_to_the_configuration_is_disabled_with_the_reason(scaled):
    w = scaled
    w.reset()
    p1, p2, p3 = (w.panels[b] for b in ("B1", "B2", "B3"))
    sfcw = ("generator.sfcw_n_steps", "generator.sfcw_step_hz", "generator.sfcw_t_step_s")
    chirp = ("generator.bandwidth_hz", "generator.chirp_s", "generator.k_v_hz_per_v", "generator.v0_v")
    for pth in sfcw:
        r = p1.rows[pth]
        assert r.widget.disabled and "inactive: needs kind in sfcw (now sawtooth)" in plain(r.chip.value) and "inactive" in r.reason
    assert not any(p1.rows[pth].widget.disabled for pth in chirp)
    p1.rows["generator.kind"].widget.value = "sfcw"
    w.settle()
    for pth in sfcw:
        assert not p1.rows[pth].widget.disabled
    for pth in chirp + ("generator.idle_s",):
        assert p1.rows[pth].widget.disabled and "needs kind in" in plain(p1.rows[pth].chip.value)
    assert w.state.generator.kind == "sfcw" and p1.derived()["slope"].status == "NOT_EVALUATED" and "SFCW" in p1.derived()["slope"].note
    assert V.table_values(p1.derived_widget.value)["slope"] == "n/a"                              # the slope of a stepped waveform does not exist: n/a, not zero
    p1.rows["generator.kind"].widget.value = "cw"
    w.settle()
    assert p1.derived()["range_resolution"].value is None and "CW" in p1.derived()["range_resolution"].note                       # a CW signal has no bandwidth: no resolution
    p1.rows["generator.kind"].widget.value = "sawtooth"
    w.settle()
    # transmit side
    assert p2.rows["tx.pattern_width_m"].widget.disabled and p2.rows["tx.pattern_diameter_m"].widget.disabled
    p2.rows["tx.pattern"].widget.value = "circular_aperture"
    w.settle()
    assert not p2.rows["tx.pattern_diameter_m"].widget.disabled and p2.rows["tx.pattern_width_m"].widget.disabled
    p2.rows["tx.chain_declared"].widget.value = False
    w.settle()
    assert all(p2.rows[x].widget.disabled for x in ("tx.gain_db", "tx.phase_rad", "tx.r_load_ohm", "tx.antenna_directivity_dbi", "tx.antenna_efficiency"))
    assert not p2.rows["tx.a_in_v"].widget.disabled                                              # A_in acts without a declared chain (EIRP = A^2 / 2R)
    # propagation side: velocity belongs to the constant-velocity motion only. C2a: motion and velocity are scope 4's controls; scope 3 shows them in its read-only linked row, which
    # lists only the fields active for the motion (the inactive one is absent, as a disabled control was greyed)
    linked = lambda: plain(p3.linked_html["t1"].value)
    assert "velocity_mps" not in linked() and "osc_frequency_hz" in linked()
    w.store.set("targets[t1].motion", "constant_velocity")
    w.settle()
    assert "velocity_mps" in linked() and "osc_frequency_hz" not in linked()
    w.reset()
