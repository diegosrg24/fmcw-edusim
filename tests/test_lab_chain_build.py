"""A0c -- LabState -> engine objects (fmcwsim/lab_chain.py builders). The builders are checked against (1) an INDEPENDENT construction of the engine objects written in
test_lab_chain_common (from the raw field values), (2) the 52 ext_reference scenarios through the preset states, (3) closed forms (E2 antenna factors, the SFCW plan, the grid).
SYNTHETIC."""
import math

import numpy as np
import pytest
from scipy import special

import test_lab_chain_common as T
from fmcwsim import ext_chain as ec
from fmcwsim import ext_reference as er
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L

PRESETS = L.reference_preset_names()
REL = 1.0e-12     # EMPIRICAL: the largest relative difference over the 52 presets is a few 1e-16 (polar round trip of Gamma, dB round trip of the gains: each a few ulp); 1e-12 is a margin of > 1e3


@pytest.mark.parametrize("name", ["ref_sawtooth_iq_single_scaled_if", "ref_triangle_real_multi_scaled_if", "ref_sfcw_iq_single_scaled_if", "ref_cw_iq_single_lab_if",
                                  "ref_sawtooth_real_single_lab_noif", "ref_sfcw_real_multi_lab_noif"])
def test_builders_equal_the_independent_construction(name):
    st = T.preset(name)
    scene, effs = C.build_scene(st, rx_factors=True)
    assert effs == ()
    assert T.walk(scene, T.d_scene(st)) == []
    assert T.walk(C.build_mixer_config(st, scene), T.d_mixer_config(st)) == []
    sc = C.build_scenario(st, "B8")
    d = T.d_scenario(st)
    assert T.walk(sc.if_spec, d.if_spec) == [] and T.walk(sc.adc, d.adc) == []
    assert (sc.fs_hz, sc.n_samples, sc.t0_s, sc.masked_policy) == (d.fs_hz, d.n_samples, d.t0_s, d.masked_policy)


@pytest.mark.parametrize("name", PRESETS)
def test_every_preset_builds_the_reference_scenario(name):
    r = er.by_name(name)
    sc = C.build_scenario(L.preset_state(name), "B9")
    assert T.walk(sc.mixer, r.scenario.mixer, "mixer", rtol=REL) == []                       # scene, receive chain, mixer, I/Q, delays: the reference objects field by field
    assert T.walk(sc.if_spec, r.scenario.if_spec, "if", rtol=REL) == [] and T.walk(sc.adc, r.scenario.adc, "adc", rtol=REL) == []
    assert (sc.fs_hz, sc.n_samples, sc.t0_s, sc.masked_policy) == (r.scenario.fs_hz, r.scenario.n_samples, r.scenario.t0_s, r.scenario.masked_policy)


def test_the_cw_laboratory_reference_has_no_transmit_chain():
    for name in [n for n in PRESETS if n.startswith("ref_cw_")]:
        st = L.preset_state(name)
        sc = C.build_scenario(st, "B9")
        assert st.tx.chain_declared is False and sc.mixer.scene.tx_config is None and sc.mixer.scene.antenna_config is None and sc.mixer.scene.phase_model is None
        assert sc.mixer.scene.A_in == er.by_name(name).scenario.mixer.scene.A_in == 1.0
    saw = C.build_scenario(L.preset_state(T.SCALED_SAW), "B9")
    assert saw.mixer.scene.tx_config is not None and saw.mixer.scene.phase_model == "vco"


def _step_close(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return abs(a - b) <= REL * max(abs(a), abs(b), 1e-300)
    if isinstance(a, tuple):
        return len(a) == len(b) and all(_step_close(x, y) for x, y in zip(a, b))
    return a == b


@pytest.mark.parametrize("name", PRESETS)
def test_dsp_steps_equal_the_reference_steps(name):
    r = er.by_name(name)
    st = L.preset_state(name)
    mine = C.build_dsp_steps(st)
    assert [(s.name, s.route) for s in mine] == [(s.name, s.route) for s in r.scenario.dsp]
    for a, b in zip(mine, r.scenario.dsp):
        pa, pb = dict(a.params), dict(b.params)
        assert set(pb) <= set(pa), (a.name, sorted(set(pb) - set(pa)))
        assert set(pa) - set(pb) <= {"window", "spectrum_window"}, (a.name, sorted(set(pa) - set(pb)))
        for k in pb:
            if k == "plan":
                pl, ql = pa[k], pb[k]
                for f in ("f0_hz", "df_hz", "n_steps", "t_step_s", "phase_convention", "c_mps", "min_samples_per_dwell"):
                    assert getattr(pl, f) == getattr(ql, f)
                assert pl.settle_s >= 2.0 * pl.max_range_m / pl.c_mps                   # the plan clears tau_max (the engine would refuse otherwise)
            else:
                assert _step_close(pa[k], pb[k]), (a.name, k, pa[k], pb[k])


def test_scenario_truncation_follows_the_block():
    st = T.preset(T.SCALED_SAW_IF)
    s = {b: C.build_scenario(st, b) for b in L.BLOCKS}
    assert all(s[b].if_spec is None for b in L.BLOCKS[:6]) and all(s[b].if_spec is not None for b in L.BLOCKS[6:])
    assert all(s[b].adc is None for b in L.BLOCKS[:7]) and all(s[b].adc is not None for b in L.BLOCKS[7:])
    assert all(s[b].dsp == () for b in L.BLOCKS[:8]) and len(s["B9"].dsp) == 1
    with pytest.raises(L.LabRefusal) as ei:
        C.build_scenario(st, "B10")
    assert ei.value.parameter == "upto"


def test_adc_disabled_has_no_adc_and_no_dsp_steps():
    st = T.setm(T.preset(T.SCALED_SAW), adc__enabled=False)
    sc = C.build_scenario(st, "B9")
    assert sc.adc is None and sc.dsp == ()


def test_dense_grid_is_the_engine_grid_bit_for_bit():
    st = T.setm(T.preset(T.SCALED_SAW), record__oversample=4, record__n_samples=1960)
    sc = C.build_scenario(st, "B8")
    M, t_dense, t_nom = ec._grid(sc, 0)
    td, tn = C.dense_grid(st.record)
    assert M == 4 and T.same(td, t_dense) and T.same(tn, t_nom)
    assert not td.flags.writeable and not tn.flags.writeable
    td1, tn1 = C.dense_grid(T.preset(T.SCALED_SAW).record)
    assert td1 is tn1                                          # M = 1, no guard: ONE array
    g = 7                                                      # the guard-extended grid of the jitter / aperture path
    st_g = T.setm(st, record__t0_s=0.1)
    _, tdg, tng = ec._grid(C.build_scenario(st_g, "B8"), g)
    td_g, tn_g = C.dense_grid(st_g.record, g)
    assert T.same(td_g, tdg) and T.same(tn_g, tng) and td_g.size == st.record.n_samples * 4 + 2 * g


def test_dense_record_above_the_bound_is_refused():
    st = T.setm(T.preset(T.SCALED_SAW), record__oversample=1024, record__n_samples=20090)
    assert st.record.n_samples * st.record.oversample > ec.MAX_DENSE
    with pytest.raises(ec.ExtChainRefusal) as ei:
        C.time_base(st)
    assert ei.value.parameter == "adc.oversample"
    ok = T.setm(st, adc__enabled=False, dsp__route="none")                                  # without an ADC the dense factor is 1: the record is fine
    assert C.time_base(ok).oversample == 1


def test_time_base_follows_the_dense_factor_and_the_guard_of_lab_core():
    st = T.setm(T.preset(T.SCALED_SAW), record__oversample=4, record__n_samples=1960)
    tb = C.time_base(st)
    assert (tb.oversample, tb.guard) == (4, 0) == (L.dense_factor(st), L.dense_guard_samples(st))
    assert np.array_equal(tb.nominal_index, 4 * np.arange(1960)) and T.same(tb.t_dense_s[tb.nominal_index], tb.t_nominal_s)
    off = T.setm(st, adc__enabled=False, dsp__route="none")
    assert C.time_base(off).oversample == 1 and C.time_base(off).t_dense_s.size == 1960
    jit = T.setp(st, [("adc.jitter_sigma_s", 1.0e-6), ("record.t0_s", 0.05)])
    tj = C.time_base(jit)
    assert tj.guard == L.dense_guard_samples(jit) > 0 and tj.t_dense_s.size == 1960 * 4 + 2 * tj.guard
    assert T.same(tj.t_dense_s[tj.nominal_index], tj.t_nominal_s) and tj.nominal_index[0] == tj.guard
    sc = C.build_scenario(jit, "B8")
    _, t_engine, tn_engine = ec._grid(sc, tj.guard)
    assert T.same(tj.t_dense_s, t_engine) and T.same(tj.t_nominal_s, tn_engine)
    early = T.setp(st, [("adc.jitter_sigma_s", 1.0e-6), ("record.t0_s", 0.0)])           # the guard samples would start before t = 0: refused by name (as ext_chain.run)
    with pytest.raises(ec.ExtChainRefusal) as ei:
        C.time_base(early)
    assert ei.value.parameter == "t0_s"


# ----------------------------------------------------------------------------- E2 antenna factors against closed forms
def _u(az_deg, el_deg):
    az, el = math.radians(az_deg), math.radians(el_deg)
    return math.cos(el) * math.sin(az), math.sin(el)          # (u_y, u_z) of the radar-frame unit vector (cos el cos az, cos el sin az, sin el)


def test_e2_factors_equal_the_closed_forms():
    st = T.preset(T.SCALED_SAW)
    st = T.setp(st, [("targets[t1].azimuth_deg", 3.0), ("targets[t1].elevation_deg", 1.5), ("tx.pattern", "rectangular_aperture"), ("tx.pattern_width_m", 1.5),
                     ("tx.pattern_height_m", 1.2), ("rx.pattern", "circular_aperture"), ("rx.pattern_diameter_m", 1.8), ("rx.pol_factor", 0.5)])
    lam = 1000.0 / 1000.0                                      # c / f0: lab_core.pattern_wavelength_m (f0 the LOWEST generator frequency)
    assert C.pattern_wavelength_m(st) == pytest.approx(lam, rel=1e-14)
    uy, uz = _u(3.0, 1.5)
    ft = float(np.sinc(1.5 * uy / lam) ** 2 * np.sinc(1.2 * uz / lam) ** 2)
    v = math.pi * 1.8 * math.hypot(uy, uz) / lam
    fr = (2.0 * special.j1(v) / v) ** 2
    g = st.targets.targets[0].reflection
    full, e_full = C.build_scene(st, rx_factors=True)
    tx_only, e_tx = C.build_scene(st, rx_factors=False)
    assert e_full[0].pattern_factor_tx == pytest.approx(ft, rel=1e-12) and e_full[0].pattern_factor_rx == pytest.approx(fr, rel=1e-12)
    assert abs(complex(full.targets[0].reflection) - g * math.sqrt(ft * fr * 0.5)) <= 1e-14 * abs(g)
    assert abs(complex(tx_only.targets[0].reflection) - g * math.sqrt(ft)) <= 1e-14 * abs(g)
    assert e_tx[0].polarization_loss_factor == 1.0 and e_tx[0].pattern_factor_rx == 1.0


def test_bare_gamma_when_no_e2_factor_is_active():
    st = T.preset(T.SCALED_SAW)
    assert not C.antenna_factors_active(st, rx_factors=True)
    assert C.antenna_factors_active(T.setm(st, rx__pol_factor=0.9), rx_factors=True) and not C.antenna_factors_active(T.setm(st, rx__pol_factor=0.9), rx_factors=False)
    assert C.antenna_factors_active(T.setm(st, tx__pattern="circular_aperture", tx__pattern_diameter_m=1.5), rx_factors=False)
    specs, effs = C.build_target_specs(st, rx_factors=True)
    assert effs == () and specs[0].reflection == st.targets.targets[0].reflection


def test_pattern_smaller_than_a_wavelength_is_refused_with_the_lab_field():
    st = T.setp(T.preset(T.SCALED_SAW), [("tx.pattern", "rectangular_aperture"), ("tx.pattern_width_m", 0.01)])
    with pytest.raises(L.LabRefusal) as ei:
        C.build_scene(st)
    assert ei.value.parameter == "tx.pattern_width_m" and ei.value.engine_parameter == "width_m"
    st = T.setp(T.preset(T.SCALED_SAW), [("rx.pattern", "circular_aperture"), ("rx.pattern_diameter_m", 0.01)])
    with pytest.raises(L.LabRefusal) as ei:
        C.build_scene(st, rx_factors=True)
    assert ei.value.parameter == "rx.pattern_diameter_m"


def test_target_behind_the_aperture_pattern_is_refused_by_name():
    st = T.setp(T.preset(T.SCALED_SAW), [("tx.pattern", "circular_aperture"), ("tx.pattern_diameter_m", 1.5), ("targets[t1].azimuth_deg", 120.0)])
    with pytest.raises(L.LabRefusal) as ei:
        C.build_scene(st)
    assert ei.value.parameter == "direction"


# ----------------------------------------------------------------------------- noise, receive chain, SFCW plan, misc
def test_noise_insertion_sets_aside_an_unrealized_budget_explicitly():
    st = T.preset("ref_cw_iq_single_lab_noif")
    st = T.setp(st, [("rx.noise_enabled", True), ("mixer.noise_mode", "envelope"), ("mixer.noise_additive_density_v2_hz", 1e-12), ("mixer.noise_additive_band_hz", 10.0)])
    ni = C.build_noise_insertion(st)
    assert ni.allow_unrealized_stage4_noise is True and ni.stage4_budget is False and ni.mode == "envelope" and ni.seed == st.mixer.noise_seed
    ni2 = C.build_noise_insertion(T.setp(st, [("mixer.noise_stage4_budget", True)]))
    assert ni2.allow_unrealized_stage4_noise is False and ni2.stage4_budget is True
    assert C.build_noise_insertion(T.setm(st, mixer__noise_mode="off")) is None


def test_stage4_noise_stages_match_the_receive_chain_by_name_and_order():
    st = T.setp(T.preset(T.SCALED_SAW), [("rx.noise_enabled", True), ("rx.matching_r_out_ohm", 200.0)])
    chain, nz = C.build_receive_chain(st), C.build_stage4_noise(st)
    assert [s.name for s in chain.stages] == [i.name for i in nz.stage_noise] == ["LNA", "cable", "1:4 transformer", "phase stage"]
    assert nz.stage_noise[0].kind == "active" and nz.stage_noise[0].noise_figure_db == st.rx.lna_noise_figure_db
    assert all(i.kind == "passive" and i.physical_temperature_k == C.T_PHYSICAL_PASSIVE_K for i in nz.stage_noise[1:])
    assert C.build_stage4_noise(T.setm(st, rx__noise_enabled=False)) is None


def test_sfcw_plan_is_the_declared_fields_and_the_generator_convention():
    st = T.preset("ref_sfcw_iq_single_lab_noif")
    pl = C.sfcw_plan_of(st)
    g, d = st.generator, st.dsp
    assert (pl.settle_s, pl.max_range_m, pl.c_mps) == (d.sfcw_settle_s, d.sfcw_max_range_m, st.propagation.c_mps)
    assert (pl.f0_hz, pl.df_hz, pl.n_steps, pl.t_step_s) == (g.f0_hz, g.sfcw_step_hz, g.sfcw_n_steps, g.sfcw_t_step_s) and pl.phase_convention == "coherent"
    assert (pl.rx_delay_s, pl.lo_delay_s) == (st.mixer.rx_delay_s, st.mixer.lo_delay_s)
    vco = C.sfcw_plan_of(T.setm(st, generator__phase_model="vco"))
    assert vco.phase_convention == "continuous"                                              # the generator 'vco' model is the continuous phase
    with pytest.raises(L.LabRefusal) as ei:
        C.sfcw_plan_of(T.setp(st, [("dsp.sfcw_settle_s", None)]))
    assert ei.value.parameter == "plan"
    assert "plan" not in C.build_dsp_steps(T.setp(st, [("dsp.route", "sfcw_profile"), ("dsp.sfcw_max_range_m", None)]))[0].params           # not declared: absent, the engine refuses it by name


def test_masked_policy_follows_the_waveform_family():
    st = T.preset(T.SCALED_SAW)
    assert C.masked_policy_of(st) == "placeholder_zero"
    assert C.masked_policy_of(T.setm(st, generator__kind="triangle")) == "placeholder_zero"
    assert C.masked_policy_of(T.preset("ref_sfcw_iq_single_scaled_noif")) == "refuse" and C.masked_policy_of(T.preset("ref_cw_iq_single_lab_noif")) == "refuse"


def test_dsp_hypotheses_come_from_the_generator_not_the_targets_and_nothing_is_invented():
    st = T.preset(T.SCALED_SAW)
    s = C.build_dsp_steps(st)[0].params
    g = st.generator
    assert s["slope_hz_per_s"] == pytest.approx(g.bandwidth_hz / g.chirp_s, rel=1e-14) and s["t_rep_s"] == pytest.approx(g.chirp_s + g.idle_s, rel=1e-14)
    assert (s["t_keep_start_s"], s["t_keep_stop_s"]) == (st.dsp.keep_start_s, st.dsp.keep_stop_s)
    # moving the target changes no declared hypothesis
    st2 = T.setp(st, [("targets[t1].range_m", 1.4), ("targets[t1].osc_amplitude_m", 0.01)])
    assert dict(C.build_dsp_steps(st2)[0].params) == dict(s)
    # no keep window declared: NOT invented (the engine refuses the missing parameter by name)
    p3 = C.build_dsp_steps(T.setp(st, [("dsp.keep_start_s", None), ("dsp.keep_stop_s", None)]))[0].params
    assert "t_keep_start_s" not in p3 and "t_keep_stop_s" not in p3 and "carrier_hz_at_window_centre" not in p3
    with pytest.raises(ec.ExtChainRefusal) as ei:
        ec.apply_dsp(object(), C.build_dsp_steps(T.setp(st, [("dsp.keep_start_s", None), ("dsp.keep_stop_s", None)]))[0])
    assert ei.value.parameter in ("source", "t_keep_start_s")
    # no bracket: no fit parameter (the spectrum only), never a bracket taken from the oscillation
    p4 = C.build_dsp_steps(T.setp(st, [("dsp.f_bracket_lo_hz", None), ("dsp.f_bracket_hi_hz", None)]))[0].params
    assert "fit_bracket_hz" not in p4 and "t_ref_s" not in p4
    # the carrier of the kept window is the generator's own frequency there (instrument knowledge), the wavelength of the other routes c divided by it
    w = T.d_waveform(st)
    k0, k1 = st.dsp.keep_start_s, st.dsp.keep_stop_s
    assert s["carrier_hz_at_window_centre"] == float(w.inst_frequency(np.array([0.5 * (k0 + k1)]))[0])
    rd = C.build_dsp_steps(T.setm(st, dsp__route="range_doppler", dsp__n_fft=256))[0].params
    assert rd["wavelength_m"] == st.propagation.c_mps / s["carrier_hz_at_window_centre"] and rd["n_fft_range"] == rd["n_fft_doppler"] == 256
    assert rd["quantization_step_v"] == 2.0 * st.adc.v_ref_v / 2 ** st.adc.n_bits
    stft = C.build_dsp_steps(T.setp(st, [("dsp.route", "stft_ridge"), ("dsp.stft_segment_length", 64), ("dsp.stft_hop", 16)]))[0].params
    assert (stft["segment_length"], stft["hop"]) == (64, 16)
    assert "segment_length" not in C.build_dsp_steps(T.setm(st, dsp__route="stft_ridge"))[0].params


def test_companion_steps_are_expanded():
    cwi = C.build_dsp_steps(T.preset("ref_cw_iq_single_lab_noif"))
    assert [(s.name, s.route) for s in cwi] == [("disp", "cw_displacement"), ("side", "cw_sidebands")]
    cwr = C.build_dsp_steps(T.preset("ref_cw_real_single_lab_noif"))
    assert [s.name for s in cwr] == ["side"]
    tri = C.build_dsp_steps(T.preset("ref_triangle_iq_single_scaled_noif"))
    assert [s.name for s in tri] == ["disp_up", "disp_down"]
    up, dn = tri[0].params, tri[1].params
    assert dn["slope_hz_per_s"] == -up["slope_hz_per_s"] and dn["ramp"] == "triangle_down"
    assert dn["t_keep_start_s"] == pytest.approx(up["t_keep_start_s"] + T.preset("ref_triangle_iq_single_scaled_noif").generator.chirp_s, rel=1e-12)
    assert C.build_dsp_steps(T.setm(T.preset(T.SCALED_SAW), dsp__route="none")) == ()


def test_real_record_beat_sign_follows_the_declaration():
    st = T.preset("ref_sawtooth_real_single_scaled_noif")
    assert C.build_dsp_steps(st)[0].params["beat_sign"] == -1                                # project convention -sign(S) for an up ramp
    wrong = C.build_dsp_steps(T.setm(st, dsp__beat_sign="reversed"))[0].params["beat_sign"]
    assert wrong == +1
    assert "beat_sign" not in C.build_dsp_steps(T.setm(st, dsp__beat_sign="none"))[0].params


def test_clutter_and_iq_correction_requests_travel_to_the_engine_to_be_refused():
    st = T.setm(T.preset(T.SCALED_SAW), dsp__route="range_doppler")
    assert "clutter" not in C.build_dsp_steps(st)[0].params
    p = C.build_dsp_steps(T.setp(st, [("propagation.clutter", "requested"), ("dsp.iq_imbalance_correction", "requested")]))[0].params
    assert p["clutter"] == "requested" and p["iq_imbalance_correction"] == "requested"
    with pytest.raises(ec.ExtChainRefusal) as ei:
        ec.apply_dsp(object(), ec.DSPStep("rd", "range_doppler", dict(p, slope_hz_per_s=1.0, wavelength_m=1.0, t_rep_s=1.0, t_keep_start_s=0.0, t_keep_stop_s=1.0)))
    assert ei.value.parameter in ("source", "clutter")


def test_engine_refusals_of_a_builder_carry_the_engine_parameter():
    st = T.setm(T.preset(T.SCALED_SAW), propagation__delay_model="stop_and_hop")
    with pytest.raises(L.LabRefusal) as ei:
        C.build_scene(st)
    assert ei.value.parameter == "delay_model" and ei.value.engine_class.endswith("Refusal") and ei.value.block == "B3"
