"""A1c compute layer (fmcwsim/lab_compute_c.py): containers, display helpers (decimation with extrema, zoom, cursor readout), view options, status gating (REFUSED / NOT_EVALUATED /
NOT_REQUESTED / NEEDS_RUN / STALE), the plot registry and its agreement with the text layer. Oracles: numpy, direct lab_chain / lab_core calls. SYNTHETIC.

Tolerances: every equality is exact / bitwise unless a derivation is written next to it."""
import dataclasses
import inspect
import math

import numpy as np
import pytest

from fmcwsim import lab_ui as U
from test_lab_compute_c_common import (C, CWI, K, L, LAB, SAW, SAWM, preset, route_scene, run_state, same, scene)


# ------------------------------------------------------------------------------------------------ module facts
def test_module_is_pure_python_without_widgets():
    src = inspect.getsource(K)
    assert "ipywidgets" not in src and "import ipywidgets" not in src
    assert "FloatSlider" not in src and "Output(" not in src
    assert not hasattr(K, "W")


def test_scopes_blocks_and_plot_ids_match_the_text_layer():
    from fmcwsim import lab_text_c as T
    assert K.SCOPES == ("S7", "S8", "S9")
    for sc in K.SCOPES:
        assert K.plot_ids(sc) == T.plot_ids(sc)                                      # same ids, same order as the pedagogical text
        assert K.plot_ids(sc, primary_only=True) == T.plot_ids(sc, primary_only=True)
        assert K.plot_ids(K.SCOPE_BLOCK[sc]) == K.plot_ids(sc)
    assert len(K.PLOT_IDS["S7"]) == 8 and len(K.PLOT_IDS["S8"]) == 5 and len(K.PLOT_IDS["S9"]) == 10
    assert len(K.PRIMARY_IDS["S9"]) == 9                                               # nine primary plots + the CA-CFAR detection view


def test_every_plot_has_a_function_a_title_and_a_declared_cost():
    for pid in K.PLOT_SCOPE:
        assert callable(K.plot_data) and pid in K._REGISTRY
        assert K.plot_cost(pid) in L.COST_CLASSES
        assert K._TITLES[pid]
    assert K.PLOT_COST["s9_cfar"] == "run" and sum(v == "run" for v in K.PLOT_COST.values()) == 1


def test_plot_cost_of_an_unknown_plot_is_refused():
    with pytest.raises(L.LabRefusal) as e:
        K.plot_cost("s0_nothing")
    assert e.value.parameter == "plot_id"


def test_unknown_plot_scope_and_argument_types_are_refused_by_name():
    st, run = scene(SAW)
    with pytest.raises(L.LabRefusal) as e:
        K.plot_data("s1_x", st, run)
    assert e.value.parameter == "plot_id"
    with pytest.raises(L.LabRefusal) as e:
        K.plot_data("s7_response", "not a state", run)
    assert e.value.parameter == "state"
    with pytest.raises(L.LabRefusal) as e:
        K.plot_data("s7_response", st, 42)
    assert e.value.parameter == "results"
    with pytest.raises(L.LabRefusal) as e:
        K.plot_ids("S3")
    assert e.value.parameter == "scope"
    with pytest.raises(L.LabRefusal) as e:
        K.derived_quantities("S4", st, run)
    assert e.value.parameter == "scope"
    with pytest.raises(L.LabRefusal) as e:
        K.controls("S1")
    assert e.value.parameter == "scope"


# ------------------------------------------------------------------------------------------------ Series / Image2D / Marker
def _series(**kw):
    d = dict(name="a", x=np.arange(5.0), y=np.arange(5.0) ** 2, x_unit="s", y_unit="V")
    d.update(kw)
    return K.Series(**d)


def test_series_validates_shape_role_kind_style_and_finite_x():
    s = _series()
    assert s.x.dtype == float and not s.x.flags.writeable and not s.y.flags.writeable
    for kw, par in ((dict(y=np.arange(4.0)), "series[a]"), (dict(role="oracle"), "series.role"), (dict(kind="wish"), "series.kind"), (dict(style="blob"), "series.style"),
                    (dict(x=np.array([0.0, np.nan, 2.0, 3.0, 4.0])), "series[a].x")):
        with pytest.raises(L.LabRefusal) as e:
            _series(**kw)
        assert e.value.parameter == par
    with pytest.raises(L.LabRefusal):
        _series(x=np.zeros((2, 2)), y=np.zeros((2, 2)))
    with pytest.raises(L.LabRefusal):
        _series(x2=np.arange(3.0))                                                    # a second axis has the shape of x


def test_series_shares_a_readonly_array_and_copies_a_writable_one():
    ro = np.arange(4.0)
    ro.setflags(write=False)
    assert _series(x=ro, y=ro).x is ro                                                # identity preserved: the plot shows the block's own array
    w = np.arange(4.0)
    s = _series(x=w, y=w)
    assert s.x is not w
    w[0] = 99.0
    assert s.x[0] == 0.0                                                              # a copy: later edits cannot change a plot


def test_series_trace_kinds_follow_the_role_and_names_are_exportable():
    s = _series(name="theory beat: t1 [Hz] | a__b", role="theory", kind="ground_truth")
    tr = s.trace("B7")
    assert tr.kind == "ground_truth" and tr.block == "B7" and tr.x_unit == "s" and tr.y_unit == "V"
    assert "__" not in tr.name and set(tr.name) <= L._NAME_CHARS and len(tr.name) <= 80
    assert _series(role="estimate", kind="estimate").trace().kind == "estimate"
    assert _series(role="signal", kind="realization").trace().kind == "realization"
    assert _series(role="truth", kind="ground_truth").trace().kind == "ground_truth"
    assert _series(role="truth", kind="ground_truth").is_truth and not _series().is_truth
    z = _series(y=np.arange(5.0) * (1 + 1j))
    assert z.is_complex and np.iscomplexobj(z.trace().y)


def test_series_nearest_matches_argmin_for_sorted_and_unsorted_axes():
    x = np.array([0.0, 1.0, 2.0, 4.0, 8.0])
    s = _series(x=x, y=x)
    for x0 in (-3.0, 0.4, 0.6, 1.5, 3.0, 6.1, 100.0):
        assert s.nearest(x0) == int(np.argmin(np.abs(x - x0)))
    xu = np.array([3.0, 1.0, 2.0])
    assert _series(x=xu, y=xu).nearest(1.4) == 1


def test_image2d_checks_shapes_masks_and_roles_and_db_is_20log10():
    z = np.array([[1.0, 10.0], [0.1, 100.0]])
    im = K.Image2D("m", z, np.array([0.0, 1.0]), np.array([5.0, 6.0]), "s", "m", "V", "amp")
    assert np.allclose(im.db(), 20.0 * np.log10(z), rtol=0, atol=1e-12)
    assert np.allclose(im.db(reference=10.0, floor_db=-10.0), np.maximum(20.0 * np.log10(z / 10.0), -10.0))
    assert im.at(0.9, 5.2)[:2] == (0, 1) and im.at(0.9, 5.2)[4] == 10.0
    assert np.allclose(K.Image2D("c", z * (1 + 1j), im.x, im.y, "s", "m", "V", "a").phase(), np.pi / 4)
    with pytest.raises(L.LabRefusal):
        K.Image2D("m", z, np.array([0.0, 1.0, 2.0]), im.y, "s", "m", "V", "amp")
    with pytest.raises(L.LabRefusal):
        K.Image2D("m", z, im.x, im.y, "s", "m", "V", "amp", mask=np.zeros((3, 3), dtype=bool))
    with pytest.raises(L.LabRefusal):
        K.Image2D("m", z, im.x, im.y, "s", "m", "V", "amp", role="wish")


def test_marker_and_panels_validate():
    assert K.Marker("p", [1.0, 2.0], [3.0, 4.0], "Hz", "V").x.shape == (2,)
    with pytest.raises(L.LabRefusal):
        K.Marker("p", [1.0], [3.0, 4.0], "Hz", "V")
    with pytest.raises(L.LabRefusal):
        K.Marker("p", [1.0], [3.0], "Hz", "V", role="oracle")


# ------------------------------------------------------------------------------------------------ decimation, zoom, readout
def test_decimation_keeps_the_extrema_the_ends_and_the_order():
    n = 200_000
    x = np.arange(n, dtype=float)
    y = np.sin(2 * np.pi * x / 1000.0)
    y[123_457] = 5.0                                                                  # a single-sample spike
    y[7_777] = -4.0
    xd, yd, idx = K.decimate_extrema(x, y, 2000)
    assert xd.size <= 2000 + 4 and idx[0] == 0 and idx[-1] == n - 1
    assert np.all(np.diff(idx) > 0) and np.array_equal(xd, x[idx]) and np.array_equal(yd, y[idx])
    assert yd.max() == 5.0 and yd.min() == -4.0                                        # the spikes survive: min / max per bucket
    # every bucket keeps its own extrema: the decimated max / min of any bucket equals the full-resolution one
    edges = np.linspace(0, n, 2000 // 2 - 1 + 1).astype(int)
    for a, b in list(zip(edges[:-1], edges[1:]))[:40]:
        sel = (idx >= a) & (idx < b)
        assert yd[sel].max() == y[a:b].max() and yd[sel].min() == y[a:b].min()


def test_decimation_returns_short_arrays_unchanged_and_handles_complex_and_nan():
    x = np.arange(100.0)
    y = np.cos(x)
    xd, yd, idx = K.decimate_extrema(x, y, 6000)
    assert xd is x and yd is y and np.array_equal(idx, np.arange(100))
    z = np.exp(1j * x / 7.0) * (1 + 0.5 * np.sin(x / 3))
    z = np.tile(z, 100)
    xz = np.arange(z.size, dtype=float)
    xd, zd, idx = K.decimate_extrema(xz, z, 500)
    assert np.iscomplexobj(zd) and np.abs(zd).max() == np.abs(z).max()
    yn = np.full(10_000, np.nan)
    yn[5000] = 1.0
    _, ynd, idn = K.decimate_extrema(np.arange(10_000.0), yn, 100)
    assert np.nanmax(ynd) == 1.0 and idn[0] == 0
    with pytest.raises(L.LabRefusal):
        K.decimate_extrema(x, y, 3)


def test_zoom_selects_the_window_and_maps_indices_to_the_full_arrays():
    st, run = scene(SAW)
    pd = K.plot_data("s7_waveform", st, run)
    t0, t1 = 0.5, 0.6
    z = K.zoom(pd, t0, t1, max_points=400)
    s = pd.get("input I")
    x, y, idx = z["input I"]
    assert np.all((x >= t0) & (x <= t1)) and np.array_equal(s.x[idx], x) and np.array_equal(s.y[idx], y, equal_nan=True)
    full = np.flatnonzero((s.x >= t0) & (s.x <= t1))
    assert np.nanmax(y) == np.nanmax(s.y[full]) and np.nanmin(y) == np.nanmin(s.y[full])        # extrema of the window are kept (NaN = masked samples)
    with pytest.raises(L.LabRefusal):
        K.zoom(pd, 1.0, 1.0)


def test_readout_is_the_nearest_sample_copy_with_units():
    st, run = scene(SAW)
    pd = K.plot_data("s7_waveform", st, run)
    x0 = 1.2345
    rows = K.readout(pd, x0)
    assert [r.name for r in rows] == [s.name for s in pd.series]
    for r, s in zip(rows, pd.series):
        k = int(np.argmin(np.abs(s.x - x0)))
        assert r.index == k and r.x == s.x[k] and (r.y == s.y[k] or (np.isnan(r.y) and np.isnan(s.y[k])))
        assert r.x_unit == "s" and r.y_unit == "V"
    assert [r.name for r in K.readout(pd, x0, hidden=("input I",))] == [s.name for s in pd.series if s.name != "input I"]


# ------------------------------------------------------------------------------------------------ view options
def test_view_options_defaults_and_every_bad_value_is_refused_by_name():
    o = K.ViewOptions()
    assert o.max_points == 6000 and o.s9_cfar_pfa == 1e-4 and o.s7_noise == "signal_only"
    bad = {"max_points": 2, "s7_noise": "loud", "s7_spectrum_window": "kaiser", "s7_spectrum_n_fft": 3, "s7_spectrum_normalization": "dbm", "s7_spectrum_source": "x",
           "s7_stft_segment": 1, "s7_stft_hop": 0, "s7_stft_window": "x", "s7_spectrogram_source": "x", "s7_response_f_min_hz": -1.0, "s7_response_f_max_hz": 0.0,
           "s7_response_points": 2, "s7_time_end_s": -1.0, "s7_time_points": 2, "s8_view_samples": 1, "s8_spectrum_window": "x", "s8_amplitude_v": 0.0, "s8_transfer_points": 3,
           "s9_chirp_index": -1, "s9_range_bin": -2, "s9_range_m": -1.0, "s9_doppler_n_fft": 2, "s9_cfar_n_train": 0, "s9_cfar_n_guard": -1, "s9_cfar_pfa": 1.5,
           "s9_cfar_edge": "x", "s9_cfar_sum_rtol": 0.0, "s9_map_dynamic_range_db": 0.0, "s9_stft_dynamic_range_db": -3.0}
    for name, v in bad.items():
        with pytest.raises(L.LabRefusal) as e:
            K.ViewOptions(**{name: v})
        assert e.value.parameter == f"options.{name}", name
    with pytest.raises(L.LabRefusal):
        K.ViewOptions(s9_cfar_n_train=True)
    with pytest.raises(L.LabRefusal):
        K.ViewOptions(s9_cfar_n_train=(1, 2, 3))
    assert K.ViewOptions(s9_cfar_n_train=[4, 6]).s9_cfar_n_train == (4, 6)


def test_view_options_from_mapping_replace_and_unknown_keys():
    assert K.ViewOptions.from_mapping(None) == K.ViewOptions()
    o = K.ViewOptions.from_mapping({"s9_cfar_pfa": 1e-3})
    assert o.s9_cfar_pfa == 1e-3 and K.ViewOptions.from_mapping(o) is o
    assert o.replace(max_points=100).max_points == 100 and o.replace(max_points=100).s9_cfar_pfa == 1e-3
    with pytest.raises(L.LabRefusal) as e:
        K.ViewOptions.from_mapping({"nonsense": 1})
    assert e.value.parameter == "options.nonsense"
    with pytest.raises(dataclasses.FrozenInstanceError):
        o.max_points = 5


def test_a_bad_option_in_plot_data_is_a_refusal_not_a_silent_default():
    st, run = scene(SAW)
    with pytest.raises(L.LabRefusal) as e:
        K.plot_data("s7_spectrum", st, run, {"s7_spectrum_window": "kaiser"})
    assert e.value.parameter == "options.s7_spectrum_window"


# ------------------------------------------------------------------------------------------------ status gating
THEORY = ("s7_response", "s7_phase_delay", "s7_impulse_step")           # VAL fix ped-VAL-01: functions of the IF-chain CONTROLS alone, drawn as a labelled preview without a chain result


def assert_preview(pd):
    """A theory preview: EVALUATED, flagged theory_preview, carrying the THEORY PREVIEW warning, drawn from the controls (series present)."""
    assert pd.status == "EVALUATED" and pd.theory_preview is True and pd.series
    assert any(w.startswith("THEORY PREVIEW") for w in pd.warnings)


def test_no_result_is_NOT_EVALUATED_and_draws_nothing():
    st = preset(SAW)
    for pid in K.PLOT_SCOPE:
        pd = K.plot_data(pid, st, None)
        if pid in THEORY:
            assert_preview(pd)                                                           # the analytic response of the designed filters needs no result
            continue
        assert pd.status in ("NOT_EVALUATED", "NOT_APPLICABLE") and not pd.series and not pd.images and pd.reason and pd.theory_preview is False
        assert pd.parameter is None or isinstance(pd.parameter, str)


def test_a_result_of_another_configuration_is_STALE_never_current():
    st, run = scene(SAW)
    other = L.set_field(st, "if_chain.lpf_fc_hz", 2500.0)
    for pid in K.PLOT_IDS["S7"]:
        pd = K.plot_data(pid, other, run)
        assert pd.status == "STALE" and not pd.series and "obsolete" in pd.reason, pid
    other8 = L.set_field(st, "adc.n_bits", 10)
    assert K.plot_data("s8_sampling", other8, run).status == "STALE"
    other9 = L.set_field(st, "dsp.window", "blackman")
    assert K.plot_data("s9_matrix", other9, run).status == "STALE"
    d = K.derived_quantities("S7", other, run)
    assert list(d) == ["scope_status"] and d["scope_status"].status == "NOT_EVALUATED" and d["scope_status"].value.startswith("STALE")
    assert K.scope_status("S7", other, run)[0] == "STALE" and K.scope_status("S7", st, run) == ("EVALUATED", "")


def test_a_cost_class_run_block_that_was_not_run_is_NEEDS_RUN():
    st = preset(LAB)                                                                    # the lab-class chain: the IF block has the declared cost class 'run'
    assert L.cost_class("B7", st) == "run"
    run = C.ChainRunner().run(st, "B9", explicit=False)
    assert run["B7"].status == "NEEDS_RUN"
    for pid in K.PLOT_IDS["S7"] + K.PLOT_IDS["S8"] + K.PLOT_IDS["S9"]:
        pd = K.plot_data(pid, st, run)
        if pid in THEORY:
            assert_preview(pd)
            continue
        assert pd.status in ("NEEDS_RUN", "NOT_EVALUATED", "NOT_APPLICABLE") and not pd.series and not pd.images, (pid, pd.status)
    assert K.plot_data("s7_waveform", st, run).status == "NEEDS_RUN"
    assert "NEEDS_RUN" in K.plot_data("s7_response", st, run).warnings[0]                  # the preview says WHY there is no chain result
    assert K.scope_status("S7", st, run)[0] == "NEEDS_RUN"


def test_no_if_chain_is_NOT_REQUESTED_for_every_scope_7_plot_and_the_adc_still_works():
    st, run = scene("ref_sawtooth_iq_single_scaled_noif")
    for pid in K.PLOT_IDS["S7"]:
        pd = K.plot_data(pid, st, run)
        if pid in THEORY:
            assert_preview(pd)
            assert "NOT_REQUESTED" in pd.warnings[0] and "no IF chain" in pd.warnings[0]
            continue
        assert pd.status == "NOT_REQUESTED" and "IF chain" in pd.reason and not pd.series and "tick 'enabled'" in pd.reason
    assert K.plot_data("s8_sampling", st, run).status == "EVALUATED"
    assert K.derived_quantities("S7", st, run)["scope_status"].value.startswith("NOT_REQUESTED")


def test_adc_disabled_is_NOT_REQUESTED_for_scopes_8_and_9():
    st, run = scene(SAW, ("adc.enabled", False), ("dsp.route", "none"))
    for pid in K.PLOT_IDS["S8"]:
        assert K.plot_data(pid, st, run).status == "NOT_REQUESTED"
    for pid in K.PLOT_IDS["S9"]:
        assert K.plot_data(pid, st, run).status in ("NOT_REQUESTED", "NOT_APPLICABLE")
    assert K.plot_data("s7_response", st, run).status == "EVALUATED"                  # the IF chain does not need the ADC


def test_an_engine_refusal_keeps_the_engines_named_parameter_and_downstream_is_NOT_EVALUATED():
    # an RC filter is first order only: the engine refuses the design by the named parameter 'order'; everything after the IF chain is NOT_EVALUATED
    st, run = scene(SAW, ("if_chain.lpf_family", "rc"), ("if_chain.lpf_order", 2))
    b7 = run["B7"]
    assert b7.status == "REFUSED"
    pd = K.plot_data("s7_response", st, run)
    assert pd.status == "REFUSED" and not pd.series and pd.parameter == b7.reasons[0].parameter == "order"
    assert pd.reason == b7.reasons[0].text and pd.reasons[0].status == "NOT_EVALUATED" or pd.reasons[0].text == b7.reasons[0].text
    assert K.plot_data("s8_sampling", st, run).status == "NOT_EVALUATED"
    assert K.plot_data("s9_matrix", st, run).status == "NOT_EVALUATED"
    d = K.derived_quantities("S7", st, run)
    assert d["scope_status"].status == "NOT_EVALUATED" and d["scope_status"].value.startswith("REFUSED") and K.scope_status("S7", st, run)[0] == "REFUSED"
    d8 = K.derived_quantities("S8", st, run)
    assert d8["scope_status"].value.startswith("NOT_EVALUATED")
    # jitter needs the dense analog grid: oversample 1 is refused by the engine (parameter adc.oversample)
    stj, runj = scene(SAW, ("adc.jitter_sigma_s", 1e-6), ("record.t0_s", 0.01))
    pj = K.plot_data("s7_waveform", stj, runj)
    assert pj.status == "REFUSED" and pj.parameter == "adc.oversample"


def test_plot_data_never_raises_for_an_unsupported_situation():
    st, run = scene(SAW)
    st2 = L.set_field(st, "dsp.route", "range_doppler")                                # a route the results were not computed for
    for pid in K.PLOT_IDS["S9"]:
        pd = K.plot_data(pid, st2, run, explicit=True)
        assert pd.status in K.PLOT_STATUSES and pd.status != "EVALUATED", pid                  # a different route: STALE when the plot exists for it, NOT_APPLICABLE otherwise


# ------------------------------------------------------------------------------------------------ PlotData structure
def test_plotdata_is_frozen_labelled_and_carries_the_conventions_and_the_state_hash():
    st, run = scene(SAW)
    pd = K.plot_data("s7_response", st, run)
    assert pd.label == "SYNTHETIC" and pd.status == "EVALUATED" and pd.evaluated and pd.scope_id == "S7" and pd.block == "B7"
    assert pd.state_hash == L.block_hash(st, "B7") and pd.mode == "integrated" and pd.scale == st.scale
    assert "SI base units" in pd.units_note and "SYNTHETIC" in pd.validity_note and "f_D = -2 v / lambda" in pd.conventions["signs"]
    assert pd.formulation == run["B7"].formulation and pd.cost_class == "auto" and pd.elapsed_s >= 0.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        pd.status = "x"
    for s in pd.series:
        assert not s.x.flags.writeable and not s.y.flags.writeable
    assert pd.get("chain total") is pd.series[0]
    with pytest.raises(L.LabRefusal):
        pd.get("no such series")
    assert "s7_response" in pd.summary()


def test_every_series_of_every_evaluated_plot_is_consistent_with_its_panels_and_x_unit():
    for name, route in ((SAW, None), (SAWM, "range_doppler"), (SAWM, "range_time"), (SAWM, "stft_ridge")):
        st, run = (scene(name) if route is None else route_scene(name, route))
        for sc in K.SCOPES:
            for pid in K.plot_ids(sc):
                pd = K.plot_data(pid, st, run, explicit=True)
                if not pd.evaluated:
                    assert not pd.series and not pd.images and not pd.markers and pd.reason, pid
                    continue
                for s in pd.series:
                    assert 0 <= s.panel < len(pd.panels) and (s.x_unit == pd.x_unit or s.style == "plane"), (pid, s.name)
                    assert s.x.shape == s.y.shape and s.role in K.ROLES and s.kind in K.KINDS
                for im in pd.images:
                    assert im.z.shape == (im.y.size, im.x.size)
                assert pd.series or pd.images
                assert all(isinstance(v, C.Derived) and v.status in C.DERIVED_STATUSES and v.kind in K.KINDS for v in pd.derived.values())
                assert pd.engine_calls


def test_truth_and_theory_series_are_separate_roles_and_flag_the_plot():
    st, run = route_scene(SAWM, "range_time")
    pd = K.plot_data("s9_position", st, run)
    assert pd.evaluated and pd.truth_after_estimates
    est, tr = pd.estimate_series(), pd.truth_series()
    assert est and tr and all(s.role == "estimate" for s in est) and all(s.role == "truth" and s.kind == "ground_truth" for s in tr)
    assert all(t.kind == "ground_truth" for t in pd.traces() if t.name.startswith("simulated"))
    assert not set(s.name for s in est) & set(s.name for s in tr)


def test_scalars_and_traces_feed_the_experiment_snapshot():
    st, run = scene(SAW)
    pd = K.plot_data("s8_error", st, run)
    exp = L.snapshot("exp", st, list(pd.traces()) + list(pd.scalars()))
    assert len(exp.traces) == len(pd.traces()) and len(exp.scalars) == len(pd.scalars()) > 0
    for sc in pd.scalars():
        assert math.isfinite(sc.value)


def test_every_series_plot_converts_to_a_lab_ui_figure_that_renders_to_a_png():
    n = 0
    for name, route in ((SAW, None), (SAWM, "range_doppler"), (SAWM, "range_time"), (SAWM, "stft_ridge")):
        st, run = (scene(name) if route is None else route_scene(name, route))
        for pid in K.PLOT_SCOPE:
            pd = K.plot_data(pid, st, run, {"s9_cfar_sum_rtol": 0.5}, explicit=True)
            if not pd.evaluated:
                with pytest.raises(L.LabRefusal):
                    K.to_figure_spec(pd)
                continue
            if not pd.series:
                with pytest.raises(L.LabRefusal):
                    K.to_figure_spec(pd)                                                # an image-only plot: the view renders the image itself
                continue
            spec = K.to_figure_spec(pd)
            assert spec.plot_id == pid and spec.x_unit == pd.x_unit or spec.is_plane
            png = U.render_png(spec)
            assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 2000
            n += 1
    assert n >= 25


def test_scope_plots_returns_one_plotdata_per_plot_id():
    st, run = scene(SAW)
    d = K.scope_plots("S8", st, run)
    assert tuple(d) == K.PLOT_IDS["S8"] and all(isinstance(v, K.PlotData) for v in d.values())
    assert tuple(K.scope_plots("S7", st, run, primary_only=True)) == K.PRIMARY_IDS["S7"]
