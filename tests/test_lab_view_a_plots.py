"""A1a_view - the plots of scopes 1-3 as the learner meets them (in-process; REAL widgets, manual debouncer): display options, scientific content read back from the figures, the experiments
of lab_text_a, the couplings lab_core does not list (finding G1), a control another panel took over, a changed target list, a changed scale, the view-window fit and the mode toggle.
Oracles are INDEPENDENT: closed forms (sinc^2 half-power width by scipy.optimize.brentq, S tau, -20 dB per decade of range), direct waveform / compute-layer calls on a fresh runner,
brute-force nearest-sample searches, lab_text_a's own experiment states."""
import dataclasses
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import optimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from test_lab_view_a_common import (BLOCK_OF, CA, C, L, T, U, V, World, plain)  # noqa: E402
from fmcwsim import waveform as WF  # noqa: E402

ALL_PLOTS = [pid for pids in CA.PLOT_IDS.values() for pid in pids]


def scope_of(pid):
    return BLOCK_OF[T.scope_text_of_plot(pid).scope_id]


def signature(pd):
    """What a plot draws: the arrays, the transforms, the series names and the panels (a change of the representation changes the transform, not the numbers)."""
    h = hashlib.sha256()
    for s in pd.series:
        h.update(s.name.encode() + s.transform.encode() + s.style.encode())
        h.update(np.ascontiguousarray(s.x).tobytes())
        h.update(np.ascontiguousarray(np.real(s.y)).tobytes())
        h.update(np.ascontiguousarray(np.imag(s.y)).tobytes())
    h.update(str(len(pd.panels)).encode() + pd.status.encode())
    return h.hexdigest()


@pytest.fixture(scope="module")
def labp():
    """lab-class scene with a rectangular transmit pattern (every option applies); lazy False so every figure exists."""
    st = L.set_fields(L.default_state("lab_class_example"), [("tx.pattern", "rectangular_aperture")])
    w = World(state=st, lazy=False)
    yield w
    assert w.ctrl.debouncer.errors == [] and all(p.errors == [] for p in w.panels.values())


@pytest.fixture(scope="module")
def scaled():
    w = World("scaled_educational", lazy=False)
    yield w
    assert w.ctrl.debouncer.errors == [] and all(p.errors == [] for p in w.panels.values())


# ---------------------------------------------------------------------------------------------------------------- display options
ALT = {
    ("b1.inst_frequency", "t_start_s"): 0.005, ("b1.inst_frequency", "t_stop_s"): 0.05, ("b1.inst_frequency", "n_points"): 400, ("b1.inst_frequency", "show_voltage"): False,
    ("b1.signal", "form"): "modulus_phase", ("b1.signal", "scale_by_a_in"): True, ("b1.signal", "n_cycles"): 5.0,
    ("b1.spectrum", "quantity"): "psd", ("b1.spectrum", "axis"): "rf_equivalent",
    ("b2.signals", "form"): "modulus_phase", ("b2.spectra", "quantity"): "psd", ("b2.spectra", "axis"): "rf_equivalent",
    ("b2.pattern", "quantity"): "gain_dbi", ("b2.pattern", "n_angles"): 181,
    ("b3.signals", "fs_hz"): 2.0e9, ("b3.signals", "n_samples"): 200, ("b3.signals", "t0_s"): 5.0e-8, ("b3.signals", "f_c_hz"): 2.0e9, ("b3.signals", "apply_amplitudes"): True,
    ("b3.signals", "carrier_phase"): False, ("b3.signals", "form"): "modulus_phase",
    ("b3.power_distance", "n_points"): 60, ("b3.power_distance", "r_min_m"): 0.5, ("b3.power_distance", "r_max_m"): 20.0, ("b3.power_distance", "pattern_toward_target"): False,
    ("b3.frequencies", "span"): "reset_zoom", ("b3.frequencies", "n_repetitions"): 2, ("b3.frequencies", "n_points"): 500, ("b3.frequencies", "absolute"): False,
    ("b3.frequencies", "decompose"): True}


def test_every_option_of_every_plot_is_a_widget_that_changes_the_plot_it_belongs_to(labp):
    w = labp
    w.reset(state=L.set_fields(L.default_state("lab_class_example"), [("tx.pattern", "rectangular_aperture")]))
    seen = set()
    for (pid, name), val in ALT.items():
        pp = w.panels[scope_of(pid)].plots[pid]
        row = pp.option_rows[name]
        assert w.ctrl.widget_by_tag(f"opt:{pid}:{name}") is row.widget
        before_sig, before_png = signature(pp.pd), pp.view.png_sha256
        pp.set_option(name, val)
        w.settle()
        assert pp.options[name] == val and pp.pd.options[name] == val and pp.status_name == "CURRENT", (pid, name, plain(pp.reasons.value))
        assert pp.pd.state_hash == CA.plot_hash(pid, w.state)                                   # an option never touches the configuration hash
        assert signature(pp.pd) != before_sig and pp.view.png_sha256 != before_png, (pid, name)   # the option moved the data and the picture
        # the figure shows exactly the compute layer's data for these options
        want = CA.plot_data(pid, w.state, w.panels[scope_of(pid)].display_results(), pp.options)
        assert signature(want) == signature(pp.pd)
        pp.reset_options()
        w.settle()
        assert signature(pp.pd) == before_sig and pp.view.png_sha256 == before_png               # the default restores the identical figure (deterministic)
        seen.add((pid, name))
    allopts = {(pid, o.name) for pid in ALL_PLOTS for o in CA.option_specs(pid)}
    unapplicable_here = {("b1.spectrum", "show_lines"), ("b1.spectrum", "show_model"), ("b3.frequencies", "t_start_s"), ("b3.frequencies", "t_span_s"), ("b3.frequencies", "n_periods")}
    assert allopts - seen == unapplicable_here                                                  # these five need another configuration (next tests)


def test_the_options_that_need_a_whole_repetition_or_the_custom_span_change_the_plot_there(scaled):
    w = scaled
    w.reset()
    p1, p3 = w.panels["B1"], w.panels["B3"]
    p1.fit_view()                                                                               # whole repetitions in the view window: the exact line spectrum exists
    w.settle()
    pp = p1.plots["b1.spectrum"]
    n_all = len(pp.pd.series)
    assert any("line" in s.name.lower() for s in pp.pd.series) and n_all >= 2
    pp.set_option("show_lines", False)
    w.settle()
    assert len(pp.pd.series) < n_all and not any("line" in s.name.lower() for s in pp.pd.series) and pp.status_name == "CURRENT"
    pp.set_option("show_lines", True)
    w.settle()
    assert len(pp.pd.series) == n_all
    pf = p3.plots["b3.frequencies"]
    s0 = signature(pf.pd)
    pf.set_option("span", "custom")
    pf.set_option("t_start_s", 0.002)
    pf.set_option("t_span_s", 0.004)
    w.settle()
    x = pf.pd.series[0].x
    assert pf.status_name == "CURRENT" and x[0] == pytest.approx(0.002, rel=1e-9) and x[-1] == pytest.approx(0.006, rel=1e-9) and signature(pf.pd) != s0
    pf.reset_options()
    pf.set_option("span", "mechanical")                                                         # whole periods of the slowest oscillating target (review ped-F6): the option n_periods applies only here
    pf.set_option("n_periods", 2.0)
    w.settle()
    f_m = w.state.targets.by_id("t1").osc_frequency_hz
    x = pf.pd.series[0].x
    assert pf.status_name == "CURRENT" and len(pf.pd.panels) == 1 and x[-1] - x[0] == pytest.approx(2.0 / f_m, rel=1e-9) and pf.pd.options["n_periods"] == 2.0
    pf.reset_options()
    p1.plots["b1.spectrum"].reset_options()
    w.reset()


def test_an_invalid_option_is_a_named_refusal_the_widget_reverts_and_nothing_is_clamped(scaled):
    w = scaled
    w.reset()
    pp = w.panels["B1"].plots["b1.inst_frequency"]
    pp.set_option("n_points", 100)
    w.settle()
    sig = signature(pp.pd)
    assert len(pp.pd.series[0].x) == 100
    pp.set_option("n_points", 3)                                                                # bound is 8
    row = pp.option_rows["n_points"]
    assert "options.n_points" in plain(row.chip.value) and "REFUSED" in plain(row.chip.value)
    assert pp.options["n_points"] == 100 and row.widget.value == 100                            # reverted to the last VALID value, never clamped to the bound 8
    assert any(e[0] == "option_rejected" and e[2] == "n_points" for e in w.ctrl.events) and "options.n_points" in plain(pp.reasons.value) or pp.message
    w.settle()
    assert signature(pp.pd) == sig and pp.status_name == "CURRENT"
    p3 = w.panels["B3"].plots["b3.frequencies"]
    p3.set_option("n_repetitions", 0)
    assert p3.options["n_repetitions"] == 3 and "options.n_repetitions" in plain(p3.option_rows["n_repetitions"].chip.value)
    with pytest.raises(L.LabRefusal) as e:
        pp.set_option("no_such_option", 1)
    assert e.value.parameter == "options.no_such_option"
    with pytest.raises(L.LabRefusal) as e:
        CA.resolve_options("b1.inst_frequency", {"n_points": 3})                                # the compute layer says the same
    assert e.value.parameter == "options.n_points"


def test_options_the_data_cannot_honour_make_a_refused_plot_naming_the_option_not_a_silent_fallback(scaled):
    w = scaled
    w.reset()
    pp = w.panels["B1"].plots["b1.inst_frequency"]
    pp.set_option("t_start_s", 0.01)
    pp.set_option("t_stop_s", 0.005)                                                            # stop before start
    w.settle()
    assert pp.status_name == "REFUSED" and pp.pd.reasons[0].parameter == "options.t_stop_s" and "options.t_stop_s" in plain(pp.reasons.value)
    assert pp.view.spec is None and pp.view.widget.layout.display == "none"
    assert not [e for e in w.ctrl.registry.entries() if e.plot_id == "b1.inst_frequency"]
    pp.set_option("t_stop_s", 0.02)
    w.settle()
    assert pp.status_name == "CURRENT" and pp.view.widget.layout.display == ""
    pp.reset_options()
    w.settle()
    b = w.panels["B1"].plots["b1.spectrum"]
    b.set_option("axis", "rf_equivalent")
    w.panels["B1"].rows["generator.spectrum_representation"].widget.value = "rf"                # rf has no equivalent axis (and the scaled window is far below an RF rate)
    w.settle()
    assert b.status_name == "REFUSED"
    w.reset()
    b.reset_options()
    w.settle()


# ---------------------------------------------------------------------------------------------------------------- scientific content read back from the figures
def test_the_pattern_figure_reads_zero_db_at_boresight_and_the_derived_half_power_width_is_the_sinc_squared_value(labp):
    w = labp
    w.reset(state=L.set_fields(L.default_state("lab_class_example"), [("tx.pattern", "rectangular_aperture")]))
    p2 = w.panels["B2"]
    pp = p2.plots["b2.pattern"]
    p2.select_plot("b2.pattern")
    v = pp.view
    v.set_cursor(0.5)                                                                           # the middle of the angle axis is boresight
    rows = {r.label: r for r in v.readout_rows()}
    az = next(r for k, r in rows.items() if "azimuth" in k.lower())
    assert abs(az.x) < 1.0e-9 + 0.5 * (v.xlim()[1] - v.xlim()[0]) / 360.0 and az.value == pytest.approx(0.0, abs=1e-9) and az.y_unit == "dB"
    lam = L.default_state("lab_class_example").propagation.c_mps / 2.1475e9
    a = w.state.tx.pattern_width_m
    u0 = optimize.brentq(lambda u: np.sin(np.pi * u) / (np.pi * u) - 2 ** -0.5, 0.3, 0.6)       # sinc(u) = 1/sqrt 2: the half-power point of F = sinc^2
    hpbw = 2.0 * np.arcsin(u0 * lam / a)
    d = p2.derived()
    assert d["hpbw_az"].value == pytest.approx(hpbw, rel=2.5e-5) and d["hpbw_az"].status == "MODEL"          # a modelled quantity (idealised uniform aperture); DERIVED: the 6-digit constant 0.442946 of the engine, 2.5e-6 + margin
    # the figure and the table agree: the two half-power points of the displayed cut are at +-hpbw/2
    ser = pp.pd.series[0]
    pos = ser.x >= 0
    ang, f = np.radians(ser.x[pos]), ser.values()[pos]                                          # the displayed dB values of the positive half of the cut
    k = int(np.argmax(f < 10 * np.log10(0.5)))                                                  # the first grid point below the half-power level
    half = np.interp(10 * np.log10(0.5), [f[k], f[k - 1]], [ang[k], ang[k - 1]])               # linear interpolation between the two grid points around it
    assert abs(half - hpbw / 2.0) < np.radians(0.2)                                              # 1 degree grid of the 361-angle cut: the interpolation error of sinc^2 is a few 1e-3 degree
    assert "hpbw_az" in V.table_values(p2.derived_widget.value) and V.table_values(p2.derived_widget.value)["hpbw_az"] != "n/a"
    # a target off boresight sits BELOW the curve at its true factor
    w.panels["B2"].rows["targets[t1].azimuth_deg"].widget.value = 10.0
    w.settle()
    tf = p2.derived()["t1.pattern_factor_tx"].value
    x = a * np.sin(np.radians(10.0)) / lam                                                      # direction cosine along the width: sin(azimuth) cos(elevation)
    assert tf == pytest.approx((np.sin(np.pi * x) / (np.pi * x)) ** 2, rel=1e-9) and 0.0 < tf < 1.0
    gt = p2.derived()["gain_t_dbi"].value
    assert p2.derived()["t1.gain_toward_dbi"].value == pytest.approx(gt + 10 * np.log10(tf), rel=1e-12)      # the gain toward the target is G_t + 10 log10 F, counted once
    w.reset(state=L.set_fields(L.default_state("lab_class_example"), [("tx.pattern", "rectangular_aperture")]))


def test_the_frequency_plot_reads_the_offset_minus_S_tau_in_the_project_sign(labp):
    w = labp
    w.reset(state=L.set_fields(L.default_state("lab_class_example"), [("targets[t1].motion", "static"), ("targets[t1].range_m", 3.0)]))
    p3 = w.panels["B3"]
    pp = p3.plots["b3.frequencies"]
    p3.select_plot("b3.frequencies")
    v = pp.view
    v.set_cursor(0.5)
    rows = {r.label: r for r in v.readout_rows()}
    off = next(r for k, r in rows.items() if "echo - f_TX" in k)
    g, c = w.state.generator, w.state.propagation.c_mps
    S = g.bandwidth_hz / g.chirp_s
    assert off.value == pytest.approx(-S * 2.0 * 3.0 / c, rel=1e-9) and off.y_unit == "Hz" and off.value < 0      # f_echo - f_TX = -S tau for a receding / static echo
    ftx = next(r for k, r in rows.items() if k == "f_TX(t)")
    wv = WF.make_waveform(WF.ChirpConfig(g.f0_hz, g.bandwidth_hz, g.chirp_s, 0.0, "sawtooth", g.k_v_hz_per_v, 0.0))
    j = int(np.argmin(np.abs(pp.pd.series_named("f_TX(t)").x - ftx.x)))
    assert ftx.value == pytest.approx(float(WF.inst_frequency(np.array([ftx.x]), wv.cfg)[0]), rel=1e-6)           # the plotted TX frequency is the VCO law
    assert j == ftx.index
    # a triangle's down ramp flips the sign of the offset (the project sign of -S tau with S < 0)
    w.panels["B1"].rows["generator.kind"].widget.value = "triangle"
    w.settle()
    ser = pp.pd.series_named([s.name for s in pp.pd.series if "echo - f_TX" in s.name][0])
    vals = ser.values()
    assert np.nanmin(vals) < 0 < np.nanmax(vals)
    w.reset(state=L.set_fields(L.default_state("lab_class_example"), [("tx.pattern", "rectangular_aperture")]))


def test_the_power_distance_figure_falls_by_20_db_per_decade_of_range_one_way_only(labp):
    w = labp
    w.reset(state=L.set_fields(L.default_state("lab_class_example"), [("tx.pattern", "rectangular_aperture")]))
    p3 = w.panels["B3"]
    pp = p3.plots["b3.power_distance"]
    p3.select_plot("b3.power_distance")
    pp.set_option("pattern_toward_target", False)
    w.settle()
    v = pp.view
    assert v.spec.x_log is True
    v.set_cursor(0.25)
    r1 = {r.label: r for r in v.readout_rows()}
    v.set_cursor(0.75)
    r2 = {r.label: r for r in v.readout_rows()}
    qt = next(k for k in r1 if k.startswith("Q_t"))
    qb = next(k for k in r1 if k.startswith("Q_b"))
    decades = np.log10(r2[qt].x / r1[qt].x)
    assert (r2[qt].value - r1[qt].value) == pytest.approx(-20.0 * decades, abs=1e-6)            # Q_t = EIRP / (4 pi R^2): one spreading step
    assert (r2[qb].value - r1[qb].value) == pytest.approx(-40.0 * decades, abs=1e-6)            # the echo has the TWO spreading steps (out and back), each counted once
    pp.reset_options()
    w.settle()


def test_the_instantaneous_frequency_figure_is_the_vco_law_at_the_cursor(scaled):
    w = scaled
    w.reset()
    p1 = w.panels["B1"]
    pp = p1.plots["b1.inst_frequency"]
    v = pp.view
    g = w.state.generator
    wv = WF.make_waveform(WF.ChirpConfig(g.f0_hz, g.bandwidth_hz, g.chirp_s, g.idle_s, "sawtooth", g.k_v_hz_per_v, g.v0_v))
    for frac in (0.1, 0.4, 0.8):
        v.set_cursor(frac)
        r = next(r for r in v.readout_rows() if r.label.startswith("f") and r.y_unit == "Hz")
        assert r.value == pytest.approx(float(WF.inst_frequency(np.array([r.x]), wv.cfg)[0]), rel=1e-9)
    # the control voltage panel: v = V_0 + (f - f_0) / K_v
    vs = [s for s in pp.pd.series if s.y_unit == "V"]
    assert vs and np.allclose(vs[0].y, g.v0_v + (pp.pd.series[0].y - g.f0_hz) / g.k_v_hz_per_v, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------------------------------------------- the experiments of lab_text_a
EXPERIMENTS = [(sid, e.key) for sid in T.SCOPE_IDS for e in T.EXPERIMENTS[sid]]


@pytest.fixture(scope="module")
def xworld():
    w = World("scaled_educational", lazy=False)
    yield w


@pytest.mark.parametrize("sid,key", EXPERIMENTS)
def test_every_documented_experiment_loads_and_shows_what_the_text_says(xworld, sid, key):
    w = xworld
    w.reset()
    p = w.panels[BLOCK_OF[sid]]
    exp = next(e for e in T.EXPERIMENTS[sid] if e.key == key)
    p.experiment_select.value = key
    assert exp.title in plain(p.experiment_text.value) and exp.expected[:30] in plain(p.experiment_text.value) and exp.observe[:30] in plain(p.experiment_text.value)
    ch = p.experiment_load.click()
    w.settle()
    want = dataclasses.replace(T.experiment_state(sid, key), mode=w.state.mode)
    assert w.state == want                                                                      # the experiment's configuration, the mode kept
    st = w.plot_status()
    if exp.expect_refused:
        assert exp.expect_refused in plain(p.plots[CA.PLOT_IDS[sid][0]].reasons.value) and p.plots[CA.PLOT_IDS[sid][0]].status_name == "REFUSED"
        assert f"parameter {exp.expect_refused}" in plain(p.experiment_text.value)
        assert p.plots[CA.PLOT_IDS[sid][0]].pd.reasons[0].parameter == exp.expect_refused
    else:
        assert {st[pid] for pid in CA.PLOT_IDS[sid]} == {"CURRENT"}, (key, st)
        assert "REFUSED" not in plain(p.experiment_text.value)
    assert w.ctrl.debouncer.errors == [] and not p.errors


def test_an_experiment_keeps_the_mode_of_the_user():
    w = World("scaled_educational", lazy=True, mode="isolated")
    p = w.panels["B1"]
    p.load_experiment("halve_bandwidth")
    w.settle()
    want = T.experiment_state("scope1_generation", "halve_bandwidth")
    assert want.mode == "integrated"                                                            # the experiment itself is stored integrated
    assert w.state.mode == "isolated" and dataclasses.replace(w.state, mode=want.mode) == want    # the experiment's configuration, with the user's mode
    assert p.plot_data("b1.inst_frequency").mode == "isolated"


def test_the_experiment_numbers_quoted_by_the_text_appear_in_the_derived_table(xworld):
    w = xworld
    w.reset(state=L.default_state("lab_class_example"))
    p1 = w.panels["B1"]
    assert V.table_values(p1.derived_widget.value)["slope"] == "25.25 GHz/s" and V.table_values(p1.derived_widget.value)["range_resolution"] == "296.8 mm"
    p1.load_experiment("halve_bandwidth")
    w.settle()
    t = V.table_values(p1.derived_widget.value)
    assert t["slope"] == "12.63 GHz/s" or t["slope"] == "12.62 GHz/s"                          # the text: 25.25 GHz/s falls to 12.63 GHz/s
    d = p1.derived()
    assert d["range_resolution"].value == pytest.approx(2 * 0.29682421584158414, rel=1e-12)     # and the nominal resolution doubles
    with pytest.raises(L.LabRefusal) as e:
        p1.load_experiment("no_such")
    assert e.value.parameter == "experiment"
    w.reset(state=L.default_state("scaled_educational"))


# ---------------------------------------------------------------------------------------------------------------- couplings lab_core does not list (finding G1)
def test_a_propagation_speed_change_recomputes_the_transmit_pattern_that_lab_core_calls_current(labp):
    w = labp
    w.reset(state=L.set_fields(L.default_state("lab_class_example"), [("tx.pattern", "rectangular_aperture")]))
    p2 = w.panels["B2"]
    d0 = p2.derived()["hpbw_az"].value
    before = w.ctrl.cache.get("B2", w.state)
    assert before is not None
    ch = w.store.set("propagation.c_mps", 2.0e8)
    assert "B2" in ch.changed                                                                    # VAL2 fix sci-VAL2-02: lab_core now lists the coupling (B2's pattern wavelength is c / f0), so the graph itself makes B2 obsolete ...
    assert w.ctrl.block_status("B2") == "STALE"                                                  # ... and the cache guard (lab_view_a.guard_cache, coupling_key) agrees: the block is STALE at once, never CURRENT
    assert p2.plots["b2.pattern"].status_name == "STALE"                                         # ... and so is the figure (its plot hash moved)
    n_comp = w.ctrl.count("compute", "B2")
    w.settle()
    assert p2.plots["b2.pattern"].status_name == "CURRENT" and w.ctrl.block_status("B2") == "CURRENT"
    assert w.ctrl.count("compute", "B2") == n_comp + 1                                           # the automatic update recomputed the block once (no obsolete entry was served)
    fresh = CA.plot_data("b2.pattern", w.state, None, None)                                      # an independent evaluation on a fresh runner
    assert signature(fresh) == signature(p2.plots["b2.pattern"].pd)
    d1 = p2.derived()["hpbw_az"].value
    lam0, lam1 = 299792458.0 / 2.1475e9, 2.0e8 / 2.1475e9
    assert d1 != d0 and d1 / d0 == pytest.approx(np.arcsin(0.442946 * lam1 / 0.22) / np.arcsin(0.442946 * lam0 / 0.22), rel=1e-4)    # the wavelength of the pattern is c / f_min
    assert w.ctrl.cache.get("B2", w.state).result is not before.result                          # the cached entry was replaced by the correct one
    w.reset(state=L.set_fields(L.default_state("lab_class_example"), [("tx.pattern", "rectangular_aperture")]))


# ---------------------------------------------------------------------------------------------------------------- shared controls, target list, scale
def test_a_control_another_panel_took_over_keeps_following_the_state_and_still_writes_it(scaled):
    w = scaled
    w.reset()
    p3 = w.panels["B3"]
    mine = p3.rows["targets[t1].range_m"]
    other = w.ctrl.make_control("targets[t1].range_m")                                           # what scope 4's target editor does: a second row for the same field
    assert w.ctrl.rows["targets[t1].range_m"] is other and other is not mine
    w.store.set("targets[t1].range_m", 1.2)                                                      # from anywhere (a preset, a script, the other widget)
    assert mine.widget.value == pytest.approx(mine.to_widget(1.2), rel=1e-12)                    # the orphaned widget follows
    mine.widget.value = mine.to_widget(0.6)
    assert w.state.targets.by_id("t1").range_m == pytest.approx(0.6)                             # and still writes the field
    w.settle()
    assert set(w.plot_status().values()) == {"CURRENT"}
    w.ctrl.rows["targets[t1].range_m"] = mine                                                    # leave the world as built
    w.reset()


def test_a_changed_target_list_changes_the_target_controls_the_derived_rows_and_the_curves(scaled):
    w = scaled
    w.reset()
    t2 = L.TargetSpec(id="t2", name="second", motion="static", range_m=1.5, reflection_mag=0.8, azimuth_deg=12.0)
    st = L.add_target(w.state, t2)
    w.store.replace(st)
    w.settle()
    p2, p3 = w.panels["B2"], w.panels["B3"]
    assert "targets[t2].range_m" in p3.rows and "targets[t2].azimuth_deg" in p2.rows and w.ctrl.rows["targets[t2].range_m"] is p3.rows["targets[t2].range_m"]
    assert set(p3.rows) == set(CA.control_paths("scope3_propagation", w.state)) and set(p2.rows) == set(CA.control_paths("scope2_tx", w.state))
    assert "t2.delay_s" in p3.derived() and "t2.pattern_factor_tx" in p2.derived()
    names = [s.name for s in p3.plots["b3.frequencies"].pd.series]
    assert any("t2" in n for n in names) and set(w.plot_status().values()) == {"CURRENT"}
    d = p3.derived()
    assert d["t2.delay_s"].value == pytest.approx(2.0 * 1.5 / 1000.0, rel=1e-9)                  # the second target: tau = 2 R / c at c = 1000 m/s
    p3.rows["targets[t2].range_m"].widget.value = p3.rows["targets[t2].range_m"].to_widget(2.5)
    w.settle()
    assert p3.derived()["t2.delay_s"].value == pytest.approx(2.0 * 2.5 / 1000.0, rel=1e-9)
    w.store.replace(L.remove_target(w.state, "t2"))
    w.settle()
    assert "targets[t2].range_m" not in p3.rows and "targets[t2].range_m" not in w.ctrl.rows and "t2.delay_s" not in p3.derived()
    assert set(w.plot_status().values()) == {"CURRENT"}
    w.reset()


def test_a_scale_change_rebuilds_the_controls_in_the_natural_units_of_the_scale():
    w = World("lab_class_example", lazy=True)
    p1 = w.panels["B1"]
    assert p1.rows["generator.f0_hz"].spec.display_unit == "GHz"
    w.store.replace(dataclasses.replace(L.default_state("scaled_educational"), mode=w.state.mode))
    w.settle()
    r = p1.rows["generator.f0_hz"]
    assert r.spec.display_unit == "kHz" and r.widget.value == pytest.approx(1.0, rel=1e-12) and w.ctrl.rows["generator.f0_hz"] is r
    assert V.table_values(p1.derived_widget.value)["f_min"] == "1 kHz"
    assert w.ctrl.block_status("B1") == "CURRENT" and p1.plots[p1.visible_plot()].status_name == "CURRENT"
    w.store.replace(dataclasses.replace(L.default_state("lab_class_example"), mode=w.state.mode))
    w.settle()
    assert p1.rows["generator.f0_hz"].spec.display_unit == "GHz" and V.table_values(p1.derived_widget.value)["f_min"] in ("2.147 GHz", "2.148 GHz")


# ---------------------------------------------------------------------------------------------------------------- the view-window fit and the mode toggle
def test_the_fit_button_applies_suggest_view_and_the_spectrum_shows_whole_repetitions(scaled):
    w = scaled
    w.reset()
    p1 = w.panels["B1"]
    want = CA.suggest_view(w.state)
    assert w.state.generator.spectrum_n_samples == 4096 and want["generator.spectrum_n_samples"] != 4096
    w.ctrl.widget_by_tag("view:B1:fit-view").click()
    w.settle()
    assert w.state.generator.spectrum_fs_hz == want["generator.spectrum_fs_hz"] and w.state.generator.spectrum_n_samples == want["generator.spectrum_n_samples"]
    assert "view window" in plain(p1.fit_message.value) and p1.derived()["view_cover"].value >= 1.0
    assert p1.plots["b1.spectrum"].status_name == "CURRENT"
    assert p1.rows["generator.spectrum_n_samples"].widget.value == want["generator.spectrum_n_samples"]
    with pytest.raises(L.LabRefusal):
        w.panels["B2"].fit_view()
    w.reset()


def test_the_mode_control_of_a_standalone_panel_switches_the_chain_mode():
    st = L.default_state("scaled_educational")
    store = L.LabStore(st)
    ctrl = U.LabController(store, debounce_s=0.0, backend="manual", registry=U.TraceRegistry())
    p = V.make_scope_panel("B2", ctrl, include_mode=True, lazy=True)
    assert "mode" in p.rows or ctrl.rows.get("mode") is not None
    ctrl.start()
    ctrl.debouncer.flush()
    ctrl.widget_by_tag("ctl:mode").value = "isolated"
    ctrl.debouncer.flush()
    assert store.state.mode == "isolated" and p.plot_data("b2.signals").mode == "isolated"
    assert p.plots["b2.signals"].status_name == "CURRENT"
    with pytest.raises(L.LabRefusal):
        p.select_plot("b1.spectrum")
