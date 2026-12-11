"""A2a - the comparative oscilloscope on the REAL nine scope panels (in-process, manual debouncer): traces registered by scopes 1, 2, 5, 6, 8, 9 are selected, overlaid or stacked
with the unit checks, followed through a parameter change (STALE at once, CURRENT after the recomputation, values equal to an INDEPENDENT run of the chain), pulled from a hidden
scope, handled in isolated mode and when the block is refused, and snapshotted. Selecting a trace never changes the laboratory. SYNTHETIC.
Oracles: an independent ChainRunner on the same LabState (arrays compared exactly: the chain is deterministic), the closed form of the VCO law (fmcwsim.waveform.inst_frequency),
brute-force nearest-sample search."""
import numpy as np
import pytest

from test_lab_app_common import make_app, oracle_run, reset_app, plain, rel
from fmcwsim import lab_core as L
from fmcwsim import lab_oscilloscope as O
from fmcwsim import lab_ui as U
from fmcwsim import waveform as WF


@pytest.fixture(scope="module")
def app():
    return make_app()


@pytest.fixture()
def a(app):
    reset_app(app)
    return app


def find(a, block, plot_id, label):
    for c in a.osc.available():
        if c.block == block and c.plot_id == plot_id and c.label == label:
            return c.key
    raise AssertionError(f"no registered trace {block}/{plot_id}/{label}: {[(c.block, c.plot_id, c.label) for c in a.osc.available()][:40]}")


def refusal(fn, *a_, **k):
    with pytest.raises(L.LabRefusal) as e:
        fn(*a_, **k)
    return e.value


# ---------------------------------------------------------------------------------------------------------------- feed
def test_traces_of_the_scopes_are_registered_with_block_plot_units_and_domains(a):
    av = a.osc.available()
    assert len(av) >= 40
    blocks = {c.block for c in av}
    assert {"B1", "B2", "B3", "B4", "B5", "B6", "B8", "B9"} <= blocks
    doms = {c.domain for c in av}
    assert {"time", "frequency", "distance / range", "plane", "voltage"} <= doms
    c = next(c for c in av if c.block == "B1" and c.label.startswith("f(t)"))
    assert (c.x_unit, c.y_unit, c.domain, c.status) == ("s", "Hz", "time", "CURRENT")
    assert all(c.status == "CURRENT" for c in av)


def test_register_all_plots_adds_the_hidden_tabs_of_scopes_1_to_6(a):
    n0 = len(a.osc.available())
    plots0 = {c.plot_id for c in a.osc.available()}
    n = a._load_all_plots(("B1", "B2", "B3", "B4", "B5", "B6"))
    plots1 = {c.plot_id for c in a.osc.available()}
    assert n >= 20 and len(plots1) > len(plots0) and len(a.osc.available()) > n0
    assert {"b1.signal", "b1.spectrum", "b2.spectra", "b3.power_distance", "s6.iq_traces"} <= plots1 and any(p.startswith("s5.before_after") for p in plots1)


# ---------------------------------------------------------------------------------------------------------------- overlay / stack / units across blocks
def test_overlay_of_a_scope_5_trace_and_a_scope_8_trace_in_volts_and_the_values_are_the_blocks(a):
    k5 = find(a, "B5", "s5.echoes_sum", "coherent sum")
    k8 = find(a, "B8", "s8_sampling", "analog I")
    a.osc.add(k5)
    a.osc.add(k8)
    spec, notes = a.osc.figure_spec()
    assert spec.x_unit == "s" and len(spec.panels) == 1
    l5, l8 = spec.lines()
    b5, b8 = a.ctrl.result("B5"), a.ctrl.result("B8")
    assert np.array_equal(l5.trace.x, b5.arrays["t_dense_s"]) and l5.trace.x_unit == "s"
    assert np.array_equal(l8.trace.y, b8.arrays["analog_i_v"]) and np.array_equal(l8.trace.x, b8.arrays["t_dense_s"]) and l8.y_unit() == l5.y_unit() == "V"
    assert any("different origins" in n for n in notes)


def test_a_trace_in_hertz_does_not_overlay_with_volts_but_stacks_and_normalises(a):
    kf = find(a, "B1", "b1.inst_frequency", "f(t) commanded frequency")
    k8 = find(a, "B8", "s8_sampling", "analog I")
    a.osc.add(k8)
    e = refusal(a.osc.add, kf)
    assert e.parameter == "y_unit" and "stack" in str(e) and "normalise" in str(e)
    assert a.osc.selection == (k8,)
    a.osc.set_mode("stack")
    a.osc.add(kf)
    spec, _ = a.osc.figure_spec()
    assert len(spec.panels) == 2 and spec.x_unit == "s" and [p.lines[0].y_unit() for p in spec.panels] == ["V", "Hz"]
    a.osc.set_normalization("peak")
    a.osc.set_mode("overlay")
    spec, _ = a.osc.figure_spec()
    assert len(spec.panels) == 1 and {l.y_unit() for l in spec.lines()} == {"1"}
    for ln in spec.lines():
        assert abs(float(np.max(np.abs(ln.values()))) - 1.0) < 1e-12


def test_time_and_frequency_traces_of_different_blocks_do_not_mix(a):
    kt = find(a, "B8", "s8_sampling", "analog I")
    kspec = find(a, "B8", "s8_spectra", "ideal samples (before quantization)")
    kr = find(a, "B9", "s9_range_profile", "mean over chirps")
    a.osc.add(kt)
    e = refusal(a.osc.add, kspec)
    assert e.parameter == "x_unit" and "[Hz]" in str(e) and "[s]" in str(e)
    assert refusal(a.osc.add, kr).parameter == "x_unit"
    a.osc.clear()
    a.osc.add(kspec)
    assert refusal(a.osc.add, kr).parameter == "x_unit"
    a.osc.clear()
    a.osc.add(kr)
    kr2 = find(a, "B9", "s9_range_profile", "selected chirp")
    a.osc.add(kr2)                                                          # range with range
    assert a.osc.channels()[0].domain == "distance / range" and {c.y_unit for c in a.osc.channels()} == {"V"}


def test_the_iq_plane_of_scope_6_has_equal_axes_and_mixes_only_with_planes(a):
    a._load_all_plots(("B6",))
    kp = next(c.key for c in a.osc.available() if c.plane and c.block == "B6")
    a.osc.add(kp)
    spec, _ = a.osc.figure_spec()
    assert spec.is_plane and spec.panels[0].equal_axis
    kt = find(a, "B8", "s8_sampling", "analog I")
    assert refusal(a.osc.add, kt).parameter == "plane"
    ax = U.build_figure(spec).axes[0]
    assert ax.get_aspect() in ("equal", 1.0) and abs((ax.get_xlim()[1] - ax.get_xlim()[0]) - (ax.get_ylim()[1] - ax.get_ylim()[0])) < 1e-9


def test_the_oscilloscope_readout_equals_the_vco_law_at_the_cursor(a):
    """The B1 trace read through the global oscilloscope is the generator law of the displayed configuration: the closed form of waveform.inst_frequency at the sample the readout names."""
    kf = find(a, "B1", "b1.inst_frequency", "f(t) commanded frequency")
    a.osc.add(kf)
    a.osc_panel.refresh()
    v = a.osc_panel.view
    v.set_cursor(0.31)
    row = a.osc_panel.readout()[0]
    g = a.store.state.generator
    wv = WF.make_waveform(WF.ChirpConfig(g.f0_hz, g.bandwidth_hz, g.chirp_s, g.idle_s, g.kind, g.k_v_hz_per_v, g.v0_v))
    want = float(WF.inst_frequency(np.array([row.x]), wv.cfg)[0])
    assert row.y_unit == "Hz" and rel(row.value, want) < 1e-9
    j = int(np.argmin(np.abs(v.spec.lines()[0].trace.x - v.cursor_x)))
    assert row.index == j


# ---------------------------------------------------------------------------------------------------------------- the chain changes under the oscilloscope
def test_a_change_in_block_1_flags_every_selected_trace_then_the_values_follow_the_independent_run(a):
    ks = {"B2": find(a, "B2", "b2.signals", "after TX (antenna terminals) I"), "B5": find(a, "B5", "s5.echoes_sum", "coherent sum"), "B8": find(a, "B8", "s8_sampling", "analog I")}
    for k in ks.values():
        a.osc.add(k)
    a.osc_panel.refresh()
    assert a.osc.overlay() is None and a.osc_panel.view.overlay is None
    before = {b: np.array(a.osc.entry(k).trace.y) for b, k in ks.items()}
    st0 = a.store.state
    a.store.set("generator.bandwidth_hz", st0.generator.bandwidth_hz * 1.25)
    assert [c.status for c in a.osc.channels()] == ["STALE", "STALE", "STALE"] and a.osc.overlay() == "STALE" and a.osc_panel.view.overlay == "STALE"       # at once, no debounce
    assert plain(a.osc_panel.message.value).count("STALE") >= 1 and a.osc_panel.channels_html.value.count('data-status="STALE"') == 3
    a.settle()
    assert [c.status for c in a.osc.channels()] == ["CURRENT"] * 3 and a.osc_panel.view.overlay is None and a.osc.overlay() is None
    ref = oracle_run(a.store.state)
    want = {"B2": ref["B2"].arrays["tx_after_signal_v"], "B8": ref["B8"].arrays["analog_i_v"]}
    now = {b: np.array(a.osc.entry(k).trace.y) for b, k in ks.items()}
    assert np.array_equal(now["B8"], want["B8"]) and not np.array_equal(now["B8"], before["B8"])               # the displayed trace IS the independent run's array
    assert np.array_equal(now["B2"], want["B2"]) and not np.array_equal(now["B2"], before["B2"])                     # the complex transmitted envelope of the independent run (the I trace draws its real part)
    assert not np.array_equal(now["B5"], before["B5"])


def test_a_trace_of_a_hidden_scope_is_pulled_so_that_it_is_not_left_stale(a):
    """Scope 1's 'Generated signal' tab is never opened: its figure is flagged STALE by a change, and the oscilloscope asks the scope to redraw that plot (the lazy hidden scope would not)."""
    a._load_all_plots(("B1",))
    k = find(a, "B1", "b1.signal", "generated signal") if any(c.plot_id == "b1.signal" and c.label == "generated signal" for c in a.osc.available()) else next(c.key for c in a.osc.available() if c.plot_id == "b1.signal")
    a.osc.add(k)
    a.store.set("generator.bandwidth_hz", a.store.state.generator.bandwidth_hz * 0.9)
    assert a.osc.channels()[0].status == "STALE"
    a.settle()
    assert a.osc.pull_log and a.osc.pull_log[-1][:2] == ("B1", "b1.signal") and a.osc.pull_log[-1][2] == "pulled"
    assert a.osc.channels()[0].status == "CURRENT"
    ref = oracle_run(a.store.state)
    y = a.osc.entry(k).trace.y
    assert y.shape == ref["B1"].arrays["window_signal_v"].shape and (np.array_equal(y, ref["B1"].arrays["window_signal_v"]) or np.allclose(np.real(y), np.real(ref["B1"].arrays["window_signal_v"]), rtol=0, atol=0))


def test_isolated_mode_leaves_downstream_traces_current_when_a_block_1_parameter_changes(a):
    a.store.set("mode", "isolated")
    a.settle()
    a.ctrl.run()
    a.settle()
    k1 = find(a, "B1", "b1.inst_frequency", "f(t) commanded frequency")
    k8 = find(a, "B8", "s8_sampling", "analog I")
    a.osc.set_mode("stack")
    a.osc.add(k1)
    a.osc.add(k8)
    y8 = np.array(a.osc.entry(k8).trace.y)
    a.store.set("generator.bandwidth_hz", a.store.state.generator.bandwidth_hz * 1.25)
    assert [c.status for c in a.osc.channels()] == ["STALE", "CURRENT"]        # only the block studied is made obsolete; the downstream scopes keep their canonical upstream
    a.settle()
    assert [c.status for c in a.osc.channels()] == ["CURRENT", "CURRENT"] and np.array_equal(np.array(a.osc.entry(k8).trace.y), y8)
    a.store.set("mode", "integrated")
    a.settle()


def test_a_refused_block_withdraws_its_traces_the_channel_is_missing_or_stale_never_current(a):
    k1 = find(a, "B1", "b1.inst_frequency", "f(t) commanded frequency")
    k6 = find(a, "B6", "s6.rf_lo", "RF coherent sum")
    a.osc.set_mode("stack")
    a.osc.add(k1)
    a.osc.add(k6)
    a.store.set("propagation.delay_model", "first_order")
    a.settle()
    st = {c.label: c.status for c in a.osc.channels()}
    assert st["f(t) commanded frequency"] == "CURRENT" and st["RF coherent sum"] in ("MISSING", "STALE")
    res = a.osc_panel.refresh()
    assert res["overlay"] == "STALE" or any(c.status == "MISSING" for c in res["channels"])
    assert not any(c.status == "CURRENT" for c in a.osc.channels() if c.block == "B6")
    a.store.set("propagation.delay_model", "exact")
    a.settle()
    assert [c.status for c in a.osc.channels()] == ["CURRENT", "CURRENT"]
    assert {"B8", "B9"} <= {c.block for c in a.osc.available()}          # scopes 7-9 withdrew their traces while the chain was refused and have republished them (the app repairs it)


def test_selecting_traces_never_changes_the_physical_scene_or_the_results(a):
    st0, h0 = a.store.state, L.block_hashes(a.store.state)
    n0 = len(a.all_events)
    before = {b: a.ctrl.result(b) for b in L.BLOCKS}
    for lab in ("f(t) commanded frequency",):
        a.osc.add(find(a, "B1", "b1.inst_frequency", lab))
    a.osc.set_mode("stack")
    a.osc.add(find(a, "B8", "s8_sampling", "analog I"))
    a.osc.set_normalization("range")
    a.osc_panel.refresh()
    a.settle()
    a.osc.clear()
    assert a.store.state is st0 and L.block_hashes(a.store.state) == h0
    assert not any(e[0] in ("set", "compute") for e in a.all_events[n0:])
    assert all(a.ctrl.result(b) is before[b] for b in L.BLOCKS)


def test_the_selection_survives_a_recomputation_and_a_reset(a):
    k = find(a, "B8", "s8_sampling", "analog I")
    a.osc.add(k)
    a.store.set("adc.n_bits", a.store.state.adc.n_bits - 2)
    a.settle()
    assert a.osc.selection == (k,) and a.osc.channels()[0].status == "CURRENT"
    a.reset()
    a.settle()
    assert a.osc.selection == (k,) and a.osc.channels()[0].status == "CURRENT"


def test_the_colour_of_a_trace_is_the_same_in_its_scope_and_in_the_oscilloscope(a):
    k = find(a, "B8", "s8_sampling", "analog I")
    a.osc.add(k)
    spec, _ = a.osc.figure_spec()
    assert spec.lines()[0].style()["color"] == U.color_for("analog I")
    scope_view = a.panels["B8"].slots["s8_sampling"].view
    assert "analog I" in scope_view.spec.labels() and U.color_for("analog I") == spec.lines()[0].style()["color"]


def test_the_oscilloscope_tab_draws_a_png_and_the_scope_tabs_are_not_repainted_meanwhile(a):
    k = find(a, "B8", "s8_sampling", "analog I")
    a.select_scope("osc")
    a.osc.add(k)
    a.osc_panel.refresh()
    assert a.osc_panel.view.png[:8] == b"\x89PNG\r\n\x1a\n" and a.osc_panel.view.active
    before = {id(v): v.renders for p in a.panels.values() for v in U.panel_figure_views(p)}
    a.store.set("adc.n_bits", a.store.state.adc.n_bits + 1)
    a.settle()
    after = {id(v): v.renders for p in a.panels.values() for v in U.panel_figure_views(p)}
    assert after == before                                                    # no scope figure was painted while the oscilloscope was on screen
    assert a.osc.channels()[0].status == "CURRENT" and a.osc_panel.view.overlay is None
