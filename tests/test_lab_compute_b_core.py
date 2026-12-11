"""A1b -- the containers, statuses, options, display helpers, dispatch and controls of fmcwsim/lab_compute_b.py (scopes 4-6), against INDEPENDENT oracles (brute-force numpy, direct lab_ui
calls, the lab_core registry). Tolerances are exact or stated. SYNTHETIC."""
import dataclasses
import inspect
import re
import subprocess
import sys

import numpy as np
import pytest

import test_lab_compute_b_common as K
from fmcwsim import lab_chain as C
from fmcwsim import lab_compute_b as B
from fmcwsim import lab_core as L
from fmcwsim import lab_text_b as TB
from fmcwsim import lab_ui as U

ALL_IDS = [p for b in B.PLOT_IDS for p in B.PLOT_IDS[b]]
BLOCK_IDS = [p for b in ("B4", "B5", "B6") for p in B.PLOT_IDS[b] if p != "s4.geometry"]            # the plots that need a block result (the geometry reads the lab state only)
PNG = b"\x89PNG\r\n\x1a\n"


# ============================================================================== registry and text layer
def test_plot_ids_titles_and_option_specs_match_the_text_layer():
    assert dict(B.PLOT_IDS) == {b: tuple(v) for b, v in TB.PLOT_IDS.items()}                  # the 15 ids of the teaching text, same order
    assert sorted(B.OPTION_SPECS) == sorted(ALL_IDS) and sorted(B._FUNCS) == sorted(ALL_IDS)
    for pid in ALL_IDS:
        assert B._TITLES[pid] == TB.plot_text(pid).title                                         # a plot has the title of its seven-item explanation
        assert B.PLOT_BLOCK[pid] == pid_block(pid)
        names = [o.name for o in B.option_specs(pid)]
        assert len(names) == len(set(names))
        assert B.check_options(pid) == B.default_options(pid)
    with pytest.raises(L.LabRefusal) as e:
        B.plot_data("s9.nothing", K.T.preset(K.CW), None)
    assert e.value.parameter == "plot_id"


def pid_block(pid):
    return {"s4": "B4", "s5": "B5", "s6": "B6"}[pid.split(".")[0]]


def test_the_module_uses_no_widget_and_no_numerical_engine_of_its_own():
    src = inspect.getsource(B)
    assert "ipywidgets" not in src and not re.search(r"\bW\.[A-Z]", src)                         # no widget class is referenced
    for forbidden in ("np.fft", "scipy", "np.convolve", "signal.lfilter", "np.random"):          # no transform, filter or random draw of its own: every one goes through fmcwsim
        assert forbidden not in src, forbidden


# ============================================================================== options
def test_options_are_validated_never_clamped_or_ignored():
    bad = [("s5.echoes_sum", {"mode": "nope"}, "options.mode"), ("s5.echoes_sum", {"zzz": 1}, "options.zzz"), ("s4.spectra", {"window": "kaiser"}, "options.window"),
           ("s4.spectra", {"n_fft": 0}, "options.n_fft"), ("s4.spectra", {"n_fft": 2.5}, "options.n_fft"), ("s4.signals", {"window_fs_hz": 0.0}, "options.window_fs_hz"),
           ("s4.signals", {"window_fs_hz": -5.0}, "options.window_fs_hz"), ("s4.signals", {"window_n_samples": 8}, "options.window_n_samples"),
           ("s4.geometry", {"excursion_magnification": 0.5}, "options.excursion_magnification"), ("s4.geometry", {"range_rings": 1}, "options.range_rings"),
           ("s5.echoes_sum", {"show_coherent": "yes"}, "options.show_coherent"), ("s5.echoes_sum", {"target": 3}, "options.target"), ("s4.spectra", {"scale": None}, "options.scale"),
           ("s6.iq_overlay", {"a": 1}, "options.a")]
    st = K.cw()
    for pid, opts, par in bad:
        with pytest.raises(L.LabRefusal) as e:
            B.plot_data(pid, st, None, opts)
        assert e.value.parameter == par, (pid, opts)
    with pytest.raises(L.LabRefusal) as e:
        B.plot_data("s4.geometry", st, None, [("range_rings", True)])
    assert e.value.parameter == "options"
    o = B.check_options("s4.spectra", {"n_fft": 2048.0, "window_fs_hz": 1.0e9})
    assert o["n_fft"] == 2048 and isinstance(o["n_fft"], int) and o["window_fs_hz"] == 1.0e9 and o["window"] == "hann"
    assert B.check_options("s4.spectra", {"n_fft": None})["n_fft"] is None                       # None is the declared AUTOMATIC value of an optional option
    with pytest.raises(L.LabRefusal):
        B.check_options("s4.spectra", {"window": None})                                          # a non-optional option does not take None


def test_every_option_choice_gives_a_plotdata_never_an_exception():
    for st in (K.cw(), K.scaled_saw(), K.scaled_tri_multi()):
        res = K.run6(st)
        for pid in ALL_IDS:
            for o in B.option_specs(pid):
                if o.kind == "choice":
                    for ch in o.choices:
                        pd = B.plot_data(pid, st, res, {o.name: ch})
                        assert pd.status in B.PLOT_STATUSES and pd.plot_id == pid and pd.options[o.name] == ch, (pid, o.name, ch)
                        if pd.status != "EVALUATED":
                            assert pd.reasons and not pd.has_data, (pid, o.name, ch, pd.status)
                elif o.kind == "bool":
                    for v in (True, False):
                        pd = B.plot_data(pid, st, res, {o.name: v})
                        assert pd.status in B.PLOT_STATUSES, (pid, o.name, v)


# ============================================================================== PlotData structure
def test_every_plot_is_a_typed_read_only_object_with_units_kinds_and_engine_calls():
    st = K.cw()
    res = K.run6(st)
    for pid in ALL_IDS:
        pd = B.plot_data(pid, st, res)
        assert isinstance(pd, B.PlotData) and pd.status == "EVALUATED" and pd.has_data and pd.label == "SYNTHETIC" and not pd.stale
        assert "SYNTHETIC" in pd.validity_note and "clutter" in pd.validity_note
        assert pd.engine_calls, pid
        assert pd.block == B.PLOT_BLOCK[pid] and pd.mode == "integrated" and pd.scale == "lab_class_example"
        with pytest.raises(dataclasses.FrozenInstanceError):
            pd.status = "X"
        for pn in pd.panels:
            assert isinstance(pn, B.PanelData) and pn.traces and pn.title
            assert pn.kind in ("xy", "plane") and (pn.equal_axis == (pn.kind == "plane"))
            for t in pn.traces:
                assert not t.x.flags.writeable and not t.y.flags.writeable
                assert t.x.shape == t.y.shape and t.x.ndim == 1 and t.x_unit and t.y_unit and t.kind in B.TRACE_KINDS
                assert np.all(np.isfinite(t.x))
                assert t.name and t.transform in U.TRANSFORMS
        for d in pd.derived.values():
            assert isinstance(d, C.Derived) and d.status in C.DERIVED_STATUSES and d.kind in C.KINDS and isinstance(d.unit, str)
        assert pd.figures() == tuple(sorted({p.figure for p in pd.panels}))
        assert pd.trace_names() == tuple(t.name for t in pd.traces())


def test_labels_are_quantity_names_without_unit_brackets():
    st = K.scaled_saw()
    res = K.run6(st)
    for pid in ALL_IDS:
        for pn in B.plot_data(pid, st, res).panels:
            for lab in (pn.xlabel, pn.ylabel):
                assert not re.search(r"\[(V|W|Hz|m|m/s|rad|dB|dBm|s|1)\]", lab), (pid, lab)   # lab_ui appends '[unit]' with the engineering prefix itself


def test_a_trace_validates_its_arrays_kind_and_transform():
    x = np.arange(4.0)
    with pytest.raises(L.LabRefusal):
        B.TraceData("a", x, np.arange(3.0), "s", "V")
    with pytest.raises(L.LabRefusal):
        B.TraceData("a", x, x, "s", "V", kind="magic")
    with pytest.raises(L.LabRefusal):
        B.TraceData("a", x, x, "s", "V", transform="sqrt")
    with pytest.raises(L.LabRefusal):
        B.TraceData("a", x, x, "s", "V", plane=True)                                            # a plane trace needs a complex y
    with pytest.raises(L.LabRefusal):
        B.PanelData("p", "y", (B.TraceData("a", x, x, "s", "V"), B.TraceData("b", x, x, "Hz", "V")))
    with pytest.raises(L.LabRefusal):
        B.PanelData("p", "y", (B.TraceData("a", x, x.astype(complex), "s", "V", plane=True),), kind="xy")
    t = B.TraceData("a", x, np.array([1, 2, 3, 4]), "s", "V")
    assert t.y.dtype == float and not t.y.flags.writeable
    z = B.TraceData("z", x, np.array([3 + 4j, 0, 1j, -2]), "s", "V", transform="abs")
    assert np.array_equal(z.values(), np.array([5.0, 0.0, 1.0, 2.0])) and z.y_display_unit() == "V"
    assert B.TraceData("z", x, z.y, "s", "V", transform="db20").y_display_unit() == "dB"


# ============================================================================== statuses: nothing obsolete or missing is shown as current
def test_missing_results_are_not_computed_but_the_geometry_is_live():
    st = K.cw()
    for pid in BLOCK_IDS:
        pd = B.plot_data(pid, st, None)
        assert pd.status == "NOT_COMPUTED" and not pd.has_data and pd.reasons
    g = B.plot_data("s4.geometry", st, None)
    assert g.status == "EVALUATED" and g.has_data                                               # the geometry reads the lab state only


def test_a_run_class_block_without_the_run_button_is_needs_run_and_draws_nothing():
    st = L.default_state()                                                                      # lab-class sawtooth, 50 000 samples: cost class 'run'
    assert L.cost_class("B6", st) == "run"
    res = C.ChainRunner().run(st, "B6")                                                         # explicit=False: no Run button
    for pid in BLOCK_IDS:
        pd = B.plot_data(pid, st, res)
        assert pd.status == "NEEDS_RUN" and not pd.has_data and pd.reasons and pd.cost_class == "run", pid
    assert B.plot_data("s4.geometry", st, res).status == "EVALUATED"


def test_a_result_of_an_obsolete_configuration_is_stale_never_current():
    st = K.cw()
    res = K.run6(st)
    st2 = L.set_field(st, "targets[t1].range_m", 2.0)
    assert L.block_hash(st2, "B4") != res["B4"].state_hash
    for pid in BLOCK_IDS:
        pd = B.plot_data(pid, st2, res)
        assert pd.status == "STALE" and pd.stale and not pd.evaluated and pd.has_data, pid
        assert any("STALE" in n and "OBSOLETE" in n for n in pd.notes)
    st3 = L.set_field(st, "adc.n_bits", 8)                                                      # a downstream block: the hash of B4 / B5 / B6 is unchanged
    for b in ("B4", "B5", "B6"):
        assert L.block_hash(st3, b) == res[b].state_hash
    assert all(B.plot_data(pid, st3, res).status == "EVALUATED" for pid in BLOCK_IDS)
    st4 = L.set_field(st, "rx.lna_gain_db", 25.0)                                               # B5 changes, B4 does not
    assert all(B.plot_data(pid, st4, res).status == "EVALUATED" for pid in B.PLOT_IDS["B4"])
    assert all(B.plot_data(pid, st4, res).status == "STALE" for pid in B.PLOT_IDS["B5"] + B.PLOT_IDS["B6"])


def test_no_enabled_target_is_refused_by_name_in_every_plot():
    st = L.set_field(K.cw(), "targets[t1].enabled", False)
    res = K.run6(st)
    for pid in ALL_IDS:
        pd = B.plot_data(pid, st, res)
        assert pd.status == "REFUSED" and not pd.has_data, pid
        assert pd.reasons[0].parameter == "targets" and "L-NO-TARGET" in pd.reasons[0].text, pid
    for f in (B.derived_quantities_s4, B.derived_quantities_s5, B.derived_quantities_s6):
        rows = f(st, res)
        assert rows["block_status"].status == "NOT_EVALUATED"


def test_an_engine_refusal_keeps_the_engines_named_parameter_and_names_the_root_cause_downstream():
    st = K.cw(("targets[t1].motion", "constant_velocity"), ("targets[t1].range_m", 0.2), ("targets[t1].velocity_mps", -1.0))      # R(t) < 0 inside the record
    res = K.run6(st)
    assert res["B3"].status == "REFUSED" and res["B4"].status == "NOT_EVALUATED"
    g = B.plot_data("s4.geometry", st, res)
    assert g.status == "REFUSED" and g.reasons[0].parameter == "t_s" and "negative" in g.reasons[0].text
    for pid in BLOCK_IDS:
        pd = B.plot_data(pid, st, res)
        assert pd.status == "NOT_EVALUATED" and not pd.has_data
        root = [r for r in pd.reasons if r.status == "REFUSED"]
        assert root and root[0].parameter == "t_s", pid                                          # the ROOT CAUSE (upstream B3, engine parameter 't_s') is named


def test_engine_refusals_of_a_view_are_reported_with_their_parameter():
    st = K.scaled_saw()
    res = K.run6(st)
    pd = B.plot_data("s4.signals", st, res, {"signal_view": "envelope_window", "window_fs_hz": 1000.0})       # fs <= 2 f_max: the E1 sampling guard
    assert pd.status == "REFUSED" and pd.reasons[0].parameter == "window_fs_hz" and "alias" in pd.reasons[0].text
    pd = B.plot_data("s4.signals", K.cw(), K.run6(K.cw()), {"signal_view": "rf_waveform"})
    assert pd.status == "NOT_EVALUATED" and pd.reasons[0].parameter == "signal_view" and "scaled" in pd.reasons[0].text
    pd = B.plot_data("s6.rf_lo", K.cw(), K.run6(K.cw()), {"signal_view": "rf_waveform"})
    assert pd.status == "NOT_EVALUATED" and pd.reasons[0].parameter == "signal_view"
    st2 = K.scaled_saw(("mixer.output", "difference"))
    pd = B.plot_data("s6.rf_lo", st2, K.run6(st2), {"signal_view": "rf_waveform", "window_fs_hz": 1000.0})
    assert pd.status == "REFUSED" and pd.reasons[0].parameter == "window_fs_hz"
    pd = B.plot_data("s5.before_after", K.cw(), K.run6(K.cw()), {"noise": "realization"})              # no budget declared
    assert pd.status == "NOT_EVALUATED" and pd.reasons[0].parameter == "rx.noise_enabled"
    pd = B.plot_data("s4.spectra", st, res, {"signal_view": "rf_waveform"})
    assert pd.status == "NOT_EVALUATED" and pd.reasons[0].parameter == "signal_view"
    with pytest.raises(L.LabRefusal) as e:                                                       # an invalid OPTION value is a LabRefusal naming it, not a PlotData
        B.plot_data("s5.echoes_sum", K.cw(), K.run6(K.cw()), {"mode": "single", "target": "t9"})
    assert e.value.parameter == "options.target"


def test_masked_instants_are_never_filled_silently():
    st = K.scaled_saw()                                                                         # a sawtooth: one masked instant per ramp
    res = K.run6(st)
    assert int(np.isnan(res["B6"].array("z_v")).sum()) > 0
    pd = B.plot_data("s6.spectra", st, res, {"masked": "refuse", "inputs": False})
    assert pd.status == "REFUSED" and pd.reasons[0].parameter == "masked_policy"
    for pol in ("segment", "placeholder_zero", "auto"):
        pd = B.plot_data("s6.spectra", st, res, {"masked": pol, "inputs": False})
        assert pd.status == "EVALUATED" and any("masked" in n for n in pd.notes), pol
    z = res["B6"].array("z_v")
    n_masked = int(np.isnan(z).sum())
    pd = B.plot_data("s6.spectra", st, res, {"masked": "segment", "inputs": False})
    spec = pd.trace("z = I + jQ")
    good = np.isfinite(z)
    edges = np.diff(np.concatenate(([0], good.view(np.int8), [0])))
    runs = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    n_longest = int(runs.max())
    assert n_longest < st.record.n_samples and int(runs.min()) < n_longest                      # the runs differ in length: the choice of the run matters
    assert pd.value("resolution_hz") == pytest.approx(st.record.fs_hz / n_longest, rel=1e-12)   # the LONGEST unmasked run is the one transformed (independent run-length count)
    assert pd.value("resolution_hz") > 1.0 / (st.record.n_samples / st.record.fs_hz)           # coarser than the whole record
    assert n_masked > 0 and spec.x.size == n_longest


def test_spectrum_of_masked_policies_on_a_crafted_record():
    n = np.concatenate((np.ones(20), [np.nan], np.ones(50), [np.nan, np.nan], np.ones(30)))      # runs of 20, 50 and 30 samples
    x = n * np.exp(2j * np.pi * 0.1 * np.arange(n.size))
    seg = B.spectrum_of(x, 100.0, window="rectangular", masked="segment")
    assert seg.n_used == 50 and seg.t_start_index == 21 and seg.n_masked == 3 and seg.policy == "segment" and "longest run of 50" in seg.note
    assert seg.resolution_hz == pytest.approx(100.0 / 50.0, rel=1e-14) and seg.freq_hz.size == 50
    assert seg.amplitude[int(np.argmax(seg.amplitude))] == pytest.approx(1.0, rel=1e-9)         # a complex tone of unit amplitude reads 1
    pz = B.spectrum_of(x, 100.0, window="rectangular", masked="placeholder_zero")
    assert pz.n_used == x.size and pz.n_masked == 3 and "0 placeholders" in pz.note
    with pytest.raises(B._Fail) as e:
        B.spectrum_of(x, 100.0, masked="refuse")
    assert e.value.parameter == "masked_policy" and e.value.status == "REFUSED"
    clean = B.spectrum_of(np.ones(16, dtype=complex), 10.0, window="hann", masked="refuse")      # no masked sample: every policy agrees and says nothing
    assert clean.policy == "none" and clean.n_masked == 0 and clean.note == ""
    with pytest.raises(B._Fail) as e:
        B.spectrum_of(np.concatenate((np.ones(5), [np.nan], np.ones(5))), 10.0, masked="segment")    # no run reaches the minimum window length of the engine
    assert e.value.parameter == "window" and e.value.status == "NOT_EVALUATED"
    with pytest.raises(B._Fail):
        B.spectrum_of(np.array([]), 10.0)


# ============================================================================== isolated mode
def test_isolated_mode_is_stated_and_independent_of_the_other_blocks():
    st = K.cw().with_mode("isolated")
    res = K.run6(st)
    for pid in BLOCK_IDS:
        pd = B.plot_data(pid, st, res)
        assert pd.status == "EVALUATED" and pd.mode == "isolated" and pd.standard_upstream, pid
        assert any(n.startswith("ISOLATED study") for n in pd.notes)
    st2 = L.set_field(st, "generator.f0_hz", 2.3e9)                                             # another block upstream: B5 / B6 are canonical upstream in isolated mode
    for pid in B.PLOT_IDS["B5"] + B.PLOT_IDS["B6"]:
        assert B.plot_data(pid, st2, res).status == "EVALUATED", pid
    st3 = K.cw(("generator.f0_hz", 2.3e9))
    res3 = K.run6(st3)
    st3b = L.set_field(st3, "generator.f0_hz", 2.4e9)
    assert all(B.plot_data(pid, st3b, res3).status == "STALE" for pid in B.PLOT_IDS["B5"])      # integrated: a generator change makes the receiver obsolete
    assert B.plot_data("s5.echoes_sum", st, res).options["mode"] == "separate"


# ============================================================================== display helpers
def test_decimation_keeps_the_extrema_and_never_alters_the_data():
    rng = np.random.default_rng(0)
    n = 100000
    x = np.arange(n, dtype=float)
    y = rng.standard_normal(n)
    y[12345], y[54321] = 40.0, -40.0
    xd, yd = B.decimate_minmax(x, y, 2000)
    assert xd.size <= 2000 and np.all(np.diff(xd) > 0)
    assert 40.0 in yd and -40.0 in yd                                                           # the global extremes survive
    assert np.array_equal(yd, y[xd.astype(int)])                                                # views of the full data: nothing is resampled
    edges = np.linspace(0, n, 1001).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):                                                     # every bucket keeps its own min and max
        m = (xd >= a) & (xd < b)
        assert yd[m].min() == y[a:b].min() and yd[m].max() == y[a:b].max()
    x2, y2 = B.decimate_minmax(x[:50], y[:50], 2000)
    assert x2 is not None and x2.size == 50 and np.array_equal(y2, y[:50])
    yn = y.copy()
    yn[:5000] = np.nan
    xn, yn2 = B.decimate_minmax(x, yn, 2000)
    assert np.isnan(yn2[0]) and np.nanmax(yn2) == 40.0
    z = np.exp(1j * 0.001 * x) * (1.0 + (x == 777) * 5.0)
    xz, zz = B.decimate_minmax(x, z, 400)
    assert 777.0 in xz                                                                          # complex: the extremum of |z| is kept
    with pytest.raises(L.LabRefusal):
        B.decimate_minmax(x, y, 2)
    with pytest.raises(L.LabRefusal):
        B.decimate_minmax(x, y[:-1], 100)


def test_decimate_plot_and_window_plot_work_on_copies():
    st = K.cw()
    pd = B.plot_data("s6.iq_traces", st, K.run6(st))
    dp = B.decimate_plot(pd, 100)
    assert all(t.x.size <= 100 for t in dp.traces()) and all(t.x.size == 1000 for t in pd.traces())
    assert any("decimation" in n for n in dp.notes) and not any("decimation" in n for n in pd.notes)
    wp = B.window_plot(pd, 5.0, 10.0)
    t0 = pd.traces()[0]
    m = (t0.x >= 5.0) & (t0.x <= 10.0)
    assert np.array_equal(wp.traces()[0].y, t0.y[m]) and wp.traces()[0].x.min() >= 5.0
    with pytest.raises(L.LabRefusal):
        B.window_plot(pd, 3.0, 3.0)


def test_a_plane_trace_is_decimated_by_a_uniform_stride_that_keeps_the_ends():
    n = 50000
    t = np.arange(n, dtype=float)
    z = np.exp(2j * np.pi * t / 700.0)
    pn = B.PanelData("p", "Q", (B.TraceData("z", t, z, "s", "V", plane=True),), xlabel="I", kind="plane", equal_axis=True)
    pd = dataclasses.replace(B.plot_data("s4.geometry", K.cw(), None), panels=(pn,))
    dp = B.decimate_plot(pd, 1000)
    d = dp.traces()[0]
    assert d.x.size <= 1001 and d.x[0] == 0.0 and d.x[-1] == n - 1.0 and np.all(np.diff(d.x) > 0)
    assert np.array_equal(d.y, z[d.x.astype(int)])                                               # views of the full data on a regular stride (no min / max joining of unrelated points)
    assert len(set(np.diff(d.x[:-1]))) == 1
    short = B.decimate_plot(pd, 100000)
    assert short.traces()[0].x.size == n and not any("decimation" in x for x in short.notes)


def test_cursor_readout_is_the_nearest_sample_and_agrees_with_lab_ui():
    st = K.cw()
    pd = B.plot_data("s4.position", st, K.run6(st))
    x0 = 7.3
    rows = B.cursor_readout(pd, x0)
    assert len(rows) == len(pd.traces())
    for r in rows:
        t = pd.trace(r.name)
        assert r.index == int(np.argmin(np.abs(t.x - x0))) and r.x == t.x[r.index]              # brute-force oracle
        assert r.value == t.values()[r.index] and r.x_unit == "s"
    spec = B.to_figure_specs(pd)[0]
    ui = U.readout(spec, x0)
    assert [(r.label, r.index) for r in ui] == [(r.name, r.index) for r in rows]
    assert all(a.value == b.value for a, b in zip(ui, rows))
    assert [r.name for r in B.cursor_readout(pd, x0, hidden={rows[0].name})] == [r.name for r in rows[1:]]
    z = B.plot_data("s6.iq_plane", st, K.run6(st))
    zr = [r for r in B.cursor_readout(z, 12.0) if r.name.startswith("z =")][0]
    assert isinstance(zr.value, complex) and zr.raw == z.trace(zr.name).y[zr.index]
    assert B.nearest_index(np.array([]), 1.0) == -1 and B.nearest_index(np.array([3.0, 1.0, 2.0]), 2.2) == 2


def test_figure_specs_render_every_plot_and_the_planes_have_equal_scales():
    st = K.scaled_tri_multi()
    res = K.run6(st)
    for pid in ALL_IDS:
        pd = B.plot_data(pid, st, res)
        specs = B.to_figure_specs(pd)
        assert len(specs) == len(pd.figures()) and all(isinstance(s, U.FigureSpec) for s in specs)
        for s in specs:
            assert U.render_png(s, size_px=(700, 0))[:8] == PNG, pid
    for pid in ("s6.iq_plane", "s4.geometry"):
        pd = B.plot_data(pid, st, res)
        assert all(p.equal_axis and p.kind == "plane" for p in pd.panels)
        spec = B.to_figure_specs(pd)[0]
        assert spec.is_plane and spec.panels[0].equal_axis
        fig = U.build_figure(spec)
        ax = fig.axes[0]
        assert ax.get_aspect() == 1.0
        assert np.ptp(ax.get_xlim()) == pytest.approx(np.ptp(ax.get_ylim()), rel=1e-12)           # equal spans: a circle is a circle
    two = B.plot_data("s6.spectra", st, res)
    assert two.figures() == (0, 1) and len(B.to_figure_specs(two)) == 2                         # outputs (baseband) and inputs (equivalent baseband) are two domains


# ============================================================================== dispatch and derived quantities
def test_all_plot_data_and_derived_quantities_cover_each_scope():
    st = K.cw()
    res = K.run6(st)
    for blk in ("B4", "B5", "B6"):
        d = B.all_plot_data(blk, st, res)
        assert tuple(d) == B.PLOT_IDS[blk] and all(p.status == "EVALUATED" for p in d.values())
        rows = B.derived_quantities(blk, st, res)
        assert rows["block_status"].value == "EVALUATED" and rows["block_status"].status == "EVALUATED"
        for r in rows.values():
            assert r.status in C.DERIVED_STATUSES and r.kind in C.KINDS
    d = B.all_plot_data("B5", st, res, {"s5.echoes_sum": {"mode": "coherent"}})
    assert d["s5.echoes_sum"].options["mode"] == "coherent" and d["s5.spectra"].options["noise"] == "off"
    with pytest.raises(L.LabRefusal):
        B.all_plot_data("B5", st, res, {"s6.iq_plane": {}})
    with pytest.raises(L.LabRefusal):
        B.all_plot_data("B7", st, res)
    with pytest.raises(L.LabRefusal):
        B.derived_quantities("B7", st, res)
    assert B.derived_quantities_s4(st, None)["block_status"].value == "NOT_COMPUTED"
    stale = L.set_field(st, "targets[t1].range_m", 2.0)
    assert B.derived_quantities_s4(stale, res)["block_status"].status == "NOT_EVALUATED"       # an obsolete result feeds no derived quantity


# ============================================================================== controls: every widget is a REAL parameter
def alt_value(spec, state):
    """A different valid value of a control (None when none is meaningful)."""
    cur = spec.default
    if spec.kind == "toggle":
        return not cur
    if spec.kind == "choice":
        return next(c for c in spec.choices if c != cur)
    if spec.kind == "text":
        return None
    if cur is None:
        return {"rx.matching_r_out_ohm": 200.0, "mixer.noise_additive_band_hz": 100.0, "mixer.sum_to_difference_ratio": 1.0, "rx.aperture_size_m": 0.3}[spec.path]
    if spec.kind == "int":
        return cur + 1
    new = cur * 1.1 if cur != 0.0 else 0.001
    if spec.hi is not None and new > spec.hi:
        new = cur * 0.9
    return new


@pytest.mark.parametrize("blk", ["B4", "B5", "B6"])
def test_every_control_is_a_real_registered_parameter(blk):
    for st in (K.cw(), K.scaled_tri_multi()):
        specs = B.controls(blk, st)
        assert specs and tuple(s.path for s in specs) == B.control_paths(blk, st) and len({s.path for s in specs}) == len(specs)
        reg = L.field_registry(st)
        for s in specs:
            assert isinstance(s, U.ControlSpec) and s.path in reg and s.tooltip and s.fmcw, s.path
            assert not s.display_only or s.path.endswith(".name")
            assert s.invalidates_integrated == L.invalidated_blocks(s.path, "integrated") and s.invalidates_isolated == L.invalidated_blocks(s.path, "isolated")
            assert s.block == reg[s.path].block
            active, why = U._is_active(st, s.path)
            new = alt_value(s, st)
            if new is None or s.display_only:
                continue
            new_state = L.set_field(st, s.path, new)
            changed = L.block_hash(new_state, s.block) != L.block_hash(st, s.block)
            if s.path.endswith((".azimuth_deg", ".elevation_deg")):
                # the angles enter the engine ONLY through an antenna pattern (lab_core hashes them only where a pattern is in use): with both patterns 'none' they move the geometry
                # plot (a live view of the lab state) and nothing else; with a pattern selected they change the block hash
                assert not changed
                g0, g1 = B.plot_data("s4.geometry", st, None), B.plot_data("s4.geometry", new_state, None)
                lab = B._label(st.targets.by_id(s.path[len("targets["):s.path.index("]")]))
                assert not np.array_equal(g0.trace(lab).y, g1.trace(lab).y), s.path
                patt = L.set_field(st, "tx.pattern", "circular_aperture")
                assert L.block_hash(L.set_field(patt, s.path, new), s.block) != L.block_hash(patt, s.block), s.path
                continue
            if active:
                assert changed, f"{s.path}: an ACTIVE control that changes no block hash is decorative"
                downstream = L.changed_blocks(st, new_state)
                assert downstream and downstream[0] == s.block or s.block in downstream
                assert set(downstream) <= set(s.invalidates_integrated) | {s.block}
            else:
                assert why and not changed, f"{s.path}: an inactive control must be disabled with a reason ({why})"


def test_scope_controls_belong_to_their_scope_and_follow_the_targets_of_the_state():
    st = K.scaled_tri_multi()
    assert len(B.controls_s4(st)) == 13 * len(st.targets.targets)
    assert all(s.block == "B4" for s in B.controls_s4(st))
    assert {s.block for s in B.controls_s5(st)} == {"B5", "B6"}                                  # the seed belongs to the mixer block (E4 realization)
    assert [s.path for s in B.controls_s5(st) if s.block == "B6"] == ["mixer.noise_seed"]
    assert all(s.block == "B6" for s in B.controls_s6(st))
    st1 = K.cw()
    assert {s.path.split("]")[0] for s in B.controls_s4(st1)} == {"targets[t1"}
    assert tuple(s.path for s in B.controls_s6(st1)) == B._S6_PATHS
    for s in B.controls_s4(st1):
        assert s.path.split(".")[-1] in B._TARGET_FIELDS
    osc = {s.path: s for s in B.controls_s4(st1)}
    s = osc["targets[t1].osc_amplitude_m"]
    assert s.display_unit == "mm" and s.scale == pytest.approx(1.0e-3) and s.unit == "m"       # millimetre control of a metre parameter
    with pytest.raises(L.LabRefusal):
        B.controls("B7")
    with pytest.raises(L.LabRefusal):
        B.control_paths("B1")
    assert [s.path for s in B.controls("B6")] == [s.path for s in B.controls_s6()]


def test_the_declared_cost_class_of_every_plot_follows_the_block_it_reads():
    st = K.cw()
    res = K.run6(st)
    for pid in ALL_IDS:
        pd = B.plot_data(pid, st, res)
        assert pd.cost_class == ("auto" if pid == "s4.geometry" else L.cost_class(B.PLOT_BLOCK[pid], st)), pid
    big = L.default_state()                                                                      # lab-class sawtooth, 50 000 samples: B3 ... B6 are 'run' blocks
    assert L.cost_class("B6", big) == "run"
    assert B.plot_data("s6.iq_traces", big, C.ChainRunner().run(big, "B6")).cost_class == "run"
    assert B.plot_data("s4.geometry", big, None).cost_class == "auto"


def test_the_controls_reach_the_plots_end_to_end():
    st = K.cw(*K.static(1.5, 1.0, 0.0))
    st2 = L.set_field(st, "targets[t1].range_m", 3.0)
    d1 = B.plot_data("s4.geometry", st, None).value("t1.delay_t0_s")
    d2 = B.plot_data("s4.geometry", st2, None).value("t1.delay_t0_s")
    assert d2 / d1 == pytest.approx(2.0, rel=1e-12)                                              # tau = 2R / c: twice the range, twice the delay
    a1 = np.nanmax(K.plot("s5.echoes_sum", st, mode="coherent").trace("coherent sum").y)
    st3 = L.set_field(st, "rx.lna_gain_db", st.rx.lna_gain_db + 6.0)
    a3 = np.nanmax(K.plot("s5.echoes_sum", st3, mode="coherent").trace("coherent sum").y)
    assert a3 / a1 == pytest.approx(10.0 ** (6.0 / 20.0), rel=1e-12)                             # +6 dB of LNA gain: x 1.995 in voltage
    m1 = K.plot("s6.iq_overlay", st).trace("|z|").y
    assert st.mixer.model == "conversion_gain"                                                   # the CW laboratory preset: g = sqrt(G_c R_IF / R_RF)
    st4 = L.set_field(st, "mixer.conversion_gain_db", st.mixer.conversion_gain_db + 6.0)
    m4 = K.plot("s6.iq_overlay", st4).trace("|z|").y
    assert np.max(np.abs(m4 / m1 - 10.0 ** (6.0 / 20.0))) < 1e-12                                # +6 dB of conversion gain: every IF voltage x 1.995
    p5a = K.plot("s5.echoes_sum", st3, mode="coherent")                                          # a mixer change leaves the receiver plot bit for bit unchanged
    p5b = K.plot("s5.echoes_sum", L.set_field(st3, "mixer.conversion_gain_db", 3.0), mode="coherent")
    assert np.array_equal(p5a.trace("coherent sum").y, p5b.trace("coherent sum").y)
