"""A1c compute layer: the control registry of the three scopes. EVERY widget is a REAL parameter: each control is bound to a LabState field (with unit, bounds, tooltip, the fmcwsim
parameter and the blocks it invalidates, all read from lab_core), every state field of the three blocks is reachable from its scope, every view-only setting is a ViewOptions field that says
which fmcwsim parameter it reaches and never invalidates a block, and a control that the current state makes inactive or refused is DISABLED with the reason. SYNTHETIC."""
import dataclasses
import math

import pytest

from fmcwsim import if_filter as eflt
from fmcwsim import lab_ui as U
from test_lab_compute_c_common import (C, CWI, K, L, SAW, SAWM, SAWR, preset, route_scene, run_state, scene, with_route)

pytestmark = pytest.mark.filterwarnings("ignore")

_BLOCK_CLASS = {"S7": ("if_chain", L.IFParams), "S8": ("adc", L.ADCParams), "S9": ("dsp", L.DSPParams)}


def test_every_control_is_a_controlspec_bound_to_an_existing_state_field():
    st = preset(SAW)
    for sc in K.SCOPES:
        specs = K.controls(sc, st)
        assert specs and all(isinstance(s, U.ControlSpec) for s in specs)
        paths = [s.path for s in specs]
        assert len(paths) == len(set(paths))                                            # no duplicate
        for s in specs:
            info = L.field_registry(st)[s.path]
            assert s.block in ("B7", "B8", "B9", "record") or s.block == info.block
            assert s.fmcw and s.tooltip and s.unit == info.unit and s.fmcw == info.fmcw       # the engine parameter, the tooltip and the unit come from lab_core, not from here
            assert s.default == L.get_field(st, s.path) and s.lo == info.lo and s.hi == info.hi and s.choices == info.choices
            assert s.invalidates("integrated") == L.invalidated_blocks(s.path, "integrated") and s.invalidates("isolated") == L.invalidated_blocks(s.path, "isolated")
            assert not s.meta and not s.display_only or s.display_only == info.display_only


def test_a_control_invalidates_its_own_block_and_what_is_downstream_in_integrated_mode():
    st = preset(SAW)
    for s in K.controls("S7", st):
        if s.path.startswith("if_chain."):
            inv = s.invalidates("integrated")
            assert "B7" in inv and "B8" in inv and "B9" in inv and "B6" not in inv, s.path
    for s in K.controls("S8", st):
        if s.path.startswith("adc."):
            inv = s.invalidates("integrated")
            assert "B8" in inv and "B9" in inv, s.path
            if s.path.split(".")[1] in L.TIMEBASE_ADC_FIELDS:                           # enabled / jitter / aperture change the dense time base shared by B3 ... B9
                assert "B3" in inv, s.path
            else:
                assert "B7" not in inv, s.path
    for s in K.controls("S9", st):
        if s.path.startswith("dsp."):
            assert s.invalidates("integrated") == ("B9",), s.path
    # the shared record changes everything from the propagation block on
    rec = [s for s in K.controls("S9", st) if s.path == "record.n_samples"][0]
    assert rec.invalidates("integrated")[0] == "B3" and "B9" in rec.invalidates("integrated")
    # in isolated mode only the block itself (and what is downstream) moves
    s = [x for x in K.controls("S7", st) if x.path == "if_chain.lpf_fc_hz"][0]
    assert s.invalidates("isolated") == ("B7",)                                         # an isolated block is studied on the canonical upstream: nothing downstream of it moves


def test_every_field_of_the_three_blocks_is_reachable_from_its_scope():
    st = preset(SAW)
    for sc, (attr, cls) in _BLOCK_CLASS.items():
        paths = {s.path for s in K.controls(sc, st)}
        fields = {f"{attr}.{f.name}" for f in dataclasses.fields(cls) if not f.metadata["display"]}
        assert fields <= paths, sorted(fields - paths)                                   # nothing of the block is hidden from the learner
    assert {"record.fs_hz", "record.n_samples", "record.oversample", "record.t0_s"} <= {s.path for sc in K.SCOPES for s in K.controls(sc, st)}


def test_scope_7_preserves_rc_butterworth_chebyshev_i_and_bessel_and_every_engine_family():
    st = preset(SAW)
    fam = [s for s in K.controls("S7", st) if s.path == "if_chain.lpf_family"][0]
    assert fam.kind == "choice" and set(fam.choices) == set(eflt.FAMILIES) and {"rc", "butterworth", "chebyshev1", "bessel"} <= set(fam.choices)
    order = [s for s in K.controls("S7", st) if s.path == "if_chain.lpf_order"][0]
    assert order.lo == 1 and order.hi == eflt.MAX_ORDER and order.kind == "int"
    assert {s.path for s in K.controls("S7", st)} >= {"if_chain.enabled", "if_chain.gain_v", "if_chain.hpf_enabled", "if_chain.hpf_family", "if_chain.hpf_order", "if_chain.hpf_fc_hz", "if_chain.lpf_fc_hz",
                                                      "if_chain.lpf_ripple_db"}
    hp = [s for s in K.controls("S7", st) if s.path == "if_chain.hpf_family"][0]
    assert set(hp.choices) == {"rc", "butterworth", "bessel"}                            # the family-specific parameters: ripple only for Chebyshev I (the `when` of the field)
    rip = [s for s in K.controls("S7", st) if s.path == "if_chain.lpf_ripple_db"][0]
    assert dict(rip.when)["lpf_family"] == ("chebyshev1",) if isinstance(rip.when, dict) else any("chebyshev1" in str(w) for w in rip.when)


def test_scope_8_controls_cover_the_brief_and_carry_the_10_bit_example_bounds():
    st = preset(SAW)
    paths = {s.path for s in K.controls("S8", st)}
    assert {"record.fs_hz", "record.n_samples", "adc.n_bits", "adc.v_ref_v", "adc.input_range", "adc.jitter_sigma_s", "adc.aperture_t_a_s", "adc.gain_error", "adc.offset_v",
            "adc.dither_amplitude_lsb", "adc.dither_subtractive", "adc.clock", "adc.analog_noise_sigma_v", "record.oversample"} <= paths
    nb = [s for s in K.controls("S8", st) if s.path == "adc.n_bits"][0]
    assert nb.lo == 1 and nb.hi == 30 and nb.lo <= 10 <= nb.hi
    vr = [s for s in K.controls("S8", st) if s.path == "adc.v_ref_v"][0]
    assert vr.lo_open and vr.lo == 0.0 and vr.lo < 1.1 < 5.0 <= vr.hi
    rng = [s for s in K.controls("S8", st) if s.path == "adc.input_range"][0]
    assert set(rng.choices) == {"bipolar", "unipolar"}
    # every example of the ADC (10 bit, 5 V and 1.1 V) is reachable by the controls: the example state sets only registered control paths
    for name in K.ADC_EXAMPLES:
        new = K.apply_adc_example(st, name)
        diff = [p for p in L.field_paths(st) if L.get_field(new, p) != L.get_field(st, p)]
        assert set(diff) <= paths, diff


def test_scope_9_controls_cover_the_brief():
    st = preset(SAW)
    paths = {s.path for s in K.controls("S9", st)}
    assert {"dsp.route", "dsp.window", "dsp.n_fft", "dsp.keep_start_s", "dsp.keep_stop_s", "dsp.declared_range_m", "dsp.stft_segment_length", "dsp.stft_hop", "dsp.f_bracket_lo_hz",
            "dsp.f_bracket_hi_hz", "dsp.dc", "dsp.taper_correction", "record.fs_hz", "record.n_samples", "dsp.sfcw_settle_s", "dsp.sfcw_max_range_m"} <= paths
    route = [s for s in K.controls("S9", st) if s.path == "dsp.route"][0]
    assert set(route.choices) == set(L.DSP_ROUTES) and "none" in route.choices
    win = [s for s in K.controls("S9", st) if s.path == "dsp.window"][0]
    assert set(win.choices) == {"rectangular", "hann", "hamming", "blackman"}
    fft = [s for s in K.controls("S9", st) if s.path == "dsp.n_fft"][0]
    assert fft.optional and fft.lo == 8


# ------------------------------------------------------------------------------------------------ view-only controls
def test_view_controls_are_exactly_the_view_options_each_with_the_fmcw_parameter_it_reaches():
    fields = {f.name for f in dataclasses.fields(K.ViewOptions)}
    seen = set()
    for sc in K.SCOPES:
        for s in K.view_controls(sc):
            name = s.path.removeprefix("view.")
            assert s.path.startswith("view.") and name in fields and s.meta and s.local and s.display_only, s.path
            assert s.invalidates("integrated") == () and s.invalidates("isolated") == ()                       # a view setting never makes a block obsolete
            assert s.fmcw and s.tooltip and s.label and s.block in ("B7", "B8", "B9")
            if s.kind == "choice":
                assert s.choices and s.default in s.choices
            seen.add(name)
            prefix = name.split("_")[0]
            assert prefix in ("max", "s7", "s8", "s9") and (prefix == "max" or prefix == sc.lower()), s.path          # a scope lists its own options and the shared display budget only
    assert seen == fields                                                               # every option has a control, every control an option
    assert {s.path for s in K.view_controls("S7")} >= {"view.s7_spectrum_window", "view.s7_stft_segment", "view.s7_noise"}
    assert {s.path for s in K.view_controls("S9")} >= {"view.s9_cfar_n_train", "view.s9_cfar_n_guard", "view.s9_cfar_pfa", "view.s9_range_bin", "view.max_points"}
    assert not any(s.path.startswith("view.s8_") for s in K.view_controls("S9")) and not any(s.path.startswith("view.s9_") for s in K.view_controls("S7"))


def test_view_control_defaults_are_the_view_option_defaults_and_options_roundtrip():
    d0 = K.ViewOptions()
    for sc in K.SCOPES:
        vals = {s.path.removeprefix("view."): s.default for s in K.view_controls(sc)}
        o = K.ViewOptions.from_mapping(vals)                                           # the defaults of the controls build the default options
        assert o == d0


def test_a_view_option_changes_the_plot_but_never_a_block_hash():
    st, run = scene(SAW)
    h0 = L.block_hashes(st)
    a = K.plot_data("s7_spectrum", st, run, {"s7_spectrum_window": "rectangular"})
    b = K.plot_data("s7_spectrum", st, run, {"s7_spectrum_window": "blackman"})
    assert a.state_hash == b.state_hash == h0["B7"] and not (a.series[0].y == b.series[0].y).all()
    assert L.block_hashes(st) == h0                                                     # the state (hence every cached result) is untouched by the view


# ------------------------------------------------------------------------------------------------ disabled controls
def test_inactive_fields_are_disabled_with_the_reason():
    st = preset(SAW)                                                                    # Butterworth, no high-pass, fmcw_displacement route, I/Q
    d7 = K.disabled_controls("S7", st)
    assert "inactive" in d7["if_chain.hpf_family"] and "hpf_enabled" in d7["if_chain.hpf_order"] and "chebyshev1" in d7["if_chain.lpf_ripple_db"] and "periodic" in d7["if_chain.period_s"]
    assert "if_chain.lpf_fc_hz" not in d7 and "if_chain.lpf_order" not in d7
    st2 = L.set_fields(st, [("if_chain.hpf_enabled", True), ("if_chain.lpf_family", "chebyshev1")])
    d7b = K.disabled_controls("S7", st2)
    assert "if_chain.hpf_family" not in d7b and "if_chain.lpf_ripple_db" not in d7b
    st3 = L.set_field(st, "if_chain.enabled", False)
    d7c = K.disabled_controls("S7", st3)
    assert "if_chain.lpf_fc_hz" in d7c and "enabled" in d7c["if_chain.lpf_fc_hz"]       # no chain: every parameter of it is inactive
    d9 = K.disabled_controls("S9", preset(CWI))
    assert "dsp.keep_start_s" in d9 and "dsp.stft_segment_length" in d9 and "dsp.window" not in d9
    d9s = K.disabled_controls("S9", with_route(SAW, "stft_ridge"))
    assert "dsp.keep_start_s" in d9s and "dsp.stft_segment_length" not in d9s and "dsp.stft_hop" not in d9s
    d8 = K.disabled_controls("S8", L.set_field(preset(SAW), "adc.enabled", False))
    assert "adc.n_bits" in d8 and "adc.v_ref_v" in d8


def test_controls_the_validation_refuses_are_disabled_with_the_engines_parameter():
    st = L.set_fields(preset(SAW), [("dsp.route", "range_doppler"), ("dsp.iq_imbalance_correction", "requested")])
    d = K.disabled_controls("S9", st)
    assert "dsp.iq_imbalance_correction" in d and "REFUSED" in d["dsp.iq_imbalance_correction"]
    st2 = L.set_fields(preset(SAW), [("dsp.keep_start_s", None), ("dsp.keep_stop_s", None)])
    d2 = K.disabled_controls("S9", st2)
    assert any(p in d2 for p in ("dsp.keep_start_s", "dsp.keep_stop_s")) and any("REFUSED" in v for v in d2.values())
    st3 = L.set_fields(preset(SAW), [("if_chain.lpf_family", "rc"), ("if_chain.lpf_order", 2)])
    d3 = K.disabled_controls("S7", st3)
    assert any("REFUSED" in v for v in d3.values())


def test_scope_arguments_accept_the_block_name_and_refuse_unknown_scopes():
    st = preset(SAW)
    assert K.controls("B7", st) == K.controls("S7", st) and K.view_controls("B9") == K.view_controls("S9")
    for fn in (K.controls, K.view_controls):
        with pytest.raises(L.LabRefusal):
            fn("S5")
    with pytest.raises(L.LabRefusal):
        K.disabled_controls("S5", st)
    with pytest.raises(L.LabRefusal):
        K.scope_status("S5", st, None)
