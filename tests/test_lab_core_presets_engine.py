"""A0a fix pass -- the presets of fmcwsim/lab_core.py equal the ENGINE OBJECTS they stand for, field by field (None / absent included), not only the reference's plain-data
description: ext_reference.Scenario (52 presets: tx_config / antenna_config / A_in / chain / mixer / IF spec / ADC / DSP step / record) and edusim.stage5_config (4 presets).
The oracle is the engine object itself, read attribute by attribute in this file (no lab_core helper). SYNTHETIC; no engine run."""
import math

import pytest

from fmcwsim import edusim
from fmcwsim import ext_reference as er
from fmcwsim import lab_core as L
from fmcwsim import motion_target as mt
from fmcwsim import waveform as wf

# the DSP step keys that carry each lab DSP field (written down here independently of lab_core.DSP_FIELD_ENGINE)
_STEP_KEYS = {"dc": "dc", "taper_correction": "taper_correction", "beat_sign": "beat_sign", "declared_range_m": "range_m", "keep_start_s": "t_keep_start_s",
              "keep_stop_s": "t_keep_stop_s", "n_fft": "n_fft", "window": "window", "iq_imbalance_correction": "iq_imbalance_correction"}


def _stage(chain, name_part):
    return next((s for s in chain.stages if name_part in s.name), None)


@pytest.mark.parametrize("name", er.names())
def test_reference_preset_equals_the_scenario_objects(name):
    sc = er.by_name(name).scenario
    m, scene = sc.mixer, sc.mixer.scene
    s = L.preset_state(name)
    # ---- B1: waveform, phase model, phase offset
    w, g = scene.waveform, s.generator
    if isinstance(w, wf.CWWaveform):
        assert g.kind == "cw" and g.f0_hz == w.f0
    elif isinstance(w, wf.SteppedFrequencyWaveform):
        assert (g.kind, g.f0_hz, g.sfcw_step_hz, g.sfcw_n_steps, g.sfcw_t_step_s) == ("sfcw", w.f0, w.df, w.N, w.T_step)
    else:
        c = w.cfg
        assert (g.kind, g.f0_hz, g.bandwidth_hz, g.chirp_s, g.idle_s, g.k_v_hz_per_v, g.v0_v) == (c.waveform, c.f0, c.B, c.Tc, c.T_idle, c.K_v, c.V0)
    assert g.phase_model == (scene.phase_model or "vco") and g.phi0_rad == scene.phi0
    # ---- B2: the transmit chain is ABSENT in the CW laboratory reference (tx_config = antenna_config = None, A_in = 1)
    assert s.tx.chain_declared == (scene.tx_config is not None) and (scene.tx_config is None) == (scene.antenna_config is None)
    if scene.tx_config is not None:
        t, a = scene.tx_config, scene.antenna_config
        assert (s.tx.gain_db, s.tx.phase_rad, s.tx.r_load_ohm) == (t.gain_db, t.phase_rad, t.R_load)
        assert (s.tx.antenna_directivity_dbi, s.tx.antenna_efficiency) == (a.directivity_dbi, a.efficiency)
    assert s.tx.a_in_v == scene.A_in
    assert s.tx.pattern == "none" and s.rx.pattern == "none" and s.rx.pol_factor == 1.0 and not sc.antenna_factors            # the reference carries no E2 factor
    # ---- B3
    assert (s.propagation.c_mps, s.propagation.delay_model, s.propagation.clutter) == (scene.c, scene.delay_model, "none")
    # ---- B4: every target, every field of its trajectory
    assert len(s.targets.targets) == len(scene.targets) and all(t.enabled for t in s.targets.targets)
    for lt, et in zip(s.targets.targets, scene.targets):
        tr = et.trajectory
        assert lt.rcs_m2 == et.rcs_ref_m2 and lt.reflection == pytest.approx(complex(et.reflection), abs=1e-14)
        if isinstance(tr, mt.StaticTrajectory):
            assert (lt.motion, lt.range_m) == ("static", tr.range_m)
        elif isinstance(tr, mt.ConstantVelocityTrajectory):
            assert (lt.motion, lt.range_m, lt.velocity_mps) == ("constant_velocity", tr.range_ref_m, tr.velocity_mps)
        else:
            assert (lt.motion, lt.range_m, lt.osc_amplitude_m, lt.osc_frequency_hz, lt.osc_phase_rad) == ("oscillating", tr.range_mean_m, tr.amplitude_m, tr.frequency_hz, tr.phase_rad)
        assert (lt.azimuth_deg, lt.elevation_deg) == (0.0, 0.0)
    # ---- B5: receive antenna (aperture None included), chain stage by stage, Stage 4 noise
    a = m.antenna
    assert s.rx.gain_dbi == pytest.approx(10.0 * math.log10(a.gain), abs=1e-12) and (s.rx.f_ref_hz, s.rx.law, s.rx.aperture_size_m) == (a.f_ref_hz, a.law, a.aperture_size_m)
    ch = m.chain
    assert s.rx.reference_impedance_ohm == ch.reference_impedance_ohm and len(ch.stages) in (3, 4)
    lna, cab, ph, tr_ = _stage(ch, "LNA"), _stage(ch, "cable"), _stage(ch, "phase"), _stage(ch, "transformer")
    assert s.rx.lna_gain_db == pytest.approx(lna.gain_db, abs=1e-12) and s.rx.cable_loss_db == pytest.approx(-cab.gain_db, abs=1e-12)
    assert s.rx.phase_stage_rad == ph.insertion_phase_rad
    assert (s.rx.matching_r_out_ohm is None) == (tr_ is None)
    if tr_ is not None:
        assert s.rx.matching_r_out_ohm == tr_.r_out_ohm
    assert s.rx.noise_enabled == (m.stage4_noise is not None)
    if m.stage4_noise is not None:
        assert (s.rx.noise_bandwidth_hz, s.rx.antenna_temperature_k) == (m.stage4_noise.noise_bandwidth_hz, m.stage4_noise.antenna_temperature_k)
    # ---- B6
    mx, x = s.mixer, m.mixer
    assert (mx.model, mx.if_impedance_ohm, mx.lo_phase_rad, mx.output) == (x.model, x.if_impedance_ohm, x.lo_phase_rad, m.output)
    if x.model == "multiplier":
        assert (mx.k_m_per_v, mx.lo_amplitude_v) == (x.k_m_per_v, x.lo_amplitude_v)
    else:
        assert (mx.conversion_gain_db, mx.sum_to_difference_ratio) == (x.conversion_gain_db, x.sum_to_difference_ratio)
    assert (mx.architecture == "iq") == (m.iq is not None)
    if m.iq is not None:
        assert (mx.iq_gain_error, mx.iq_phase_error_rad, mx.iq_dc_offset_i_v, mx.iq_dc_offset_q_v) == (m.iq.gain_error, m.iq.phase_error_rad, m.iq.dc_offset_i_v, m.iq.dc_offset_q_v)
    d = m.delays
    assert (mx.rx_delay_s, mx.lo_delay_s) == ((d.rx_delay_s, d.lo_delay_s) if d is not None else (0.0, 0.0))
    assert (mx.noise_mode != "off") == (m.noise is not None)
    if m.noise is not None:
        n = m.noise
        assert (mx.noise_mode, mx.noise_seed, mx.noise_additive_density_v2_hz, mx.noise_additive_band_hz, mx.noise_stage4_budget) == (n.mode, n.seed, n.additive_density_v2_hz,
                                                                                                                                       n.additive_band_hz, n.stage4_budget)
    # ---- B7: the IF spec, None <=> disabled, every field
    i = s.if_chain
    assert i.enabled == (sc.if_spec is not None)
    if sc.if_spec is not None:
        f = sc.if_spec
        assert (i.lpf_family, i.lpf_order, i.lpf_fc_hz, i.gain_v, i.e_n_v_per_sqrt_hz) == (f.chain.lpf.family, f.chain.lpf.order, f.chain.lpf.fc_hz, f.chain.gain_v, f.chain.e_n_v_per_sqrt_hz)
        assert (f.chain.hpf is not None) == i.hpf_enabled and not f.chain.post
        if f.chain.hpf is not None:
            assert (i.hpf_family, i.hpf_order, i.hpf_fc_hz) == (f.chain.hpf.family, f.chain.hpf.order, f.chain.hpf.fc_hz)
        assert (i.output_tolerance_v, i.initial_state, i.period_s, i.noise, i.settling_policy, i.settling_ratio, i.input_error_bound_v) == (
            f.output_tolerance_v, f.initial_state, f.period_s, f.noise, f.settling_policy, f.settling_ratio, f.input_error_bound_v)
        assert i.oscillating_swept == getattr(f, "oscillating_swept", "refuse")
    # ---- B8: the ADC (None <=> disabled), dense factor, no impairment
    ad = s.adc
    assert ad.enabled == (sc.adc is not None) and s.record.oversample == (sc.adc.oversample if sc.adc is not None else 1)
    if sc.adc is not None:
        a_ = sc.adc
        assert (ad.n_bits, ad.v_ref_v, ad.input_range, ad.clock, ad.analog_noise_sigma_v) == (a_.config.n_bits, a_.config.v_ref_v, a_.config.input_range, a_.clock, a_.analog_noise_sigma_v)
        assert a_.impairments_i is None and a_.impairments_q is None and not ad.impairments_active
    # ---- B9: the first planned step, every lab field against the step parameters (an absent key = the field default / None)
    assert (s.dsp.route == "none") == (not sc.dsp)
    if sc.dsp:
        st, p = sc.dsp[0], dict(sc.dsp[0].params)
        assert s.dsp.route == st.route
        dflt = L.DSPParams()
        for lab, key in _STEP_KEYS.items():
            if s.dsp.is_active(lab):
                want = p[key] if key in p else getattr(dflt, lab)
                if lab == "beat_sign" and key in p:
                    want = "project_convention" if p[key] == (-1 if (g.slope_hz_per_s > 0) else 1) else "reversed"
                assert getattr(s.dsp, lab) == want, (lab, getattr(s.dsp, lab), want)
        rw = p.get("record_window_s")
        assert (s.dsp.record_start_s, s.dsp.record_stop_s) == ((rw[0], rw[1]) if rw is not None else (None, None))
        br = p.get("fit_bracket_hz", p.get("f_bracket_hz"))
        if s.dsp.is_active("f_bracket_lo_hz"):
            assert (s.dsp.f_bracket_lo_hz, s.dsp.f_bracket_hi_hz) == ((br[0], br[1]) if br is not None else (None, None))
        if "plan" in p:
            assert (s.dsp.sfcw_settle_s, s.dsp.sfcw_max_range_m) == (p["plan"].settle_s, p["plan"].max_range_m)
        else:
            assert (s.dsp.sfcw_settle_s, s.dsp.sfcw_max_range_m) == (None, None)
    # ---- the time base
    assert (s.record.fs_hz, s.record.n_samples, s.record.t0_s) == (sc.fs_hz, sc.n_samples, sc.t0_s)


def test_the_cw_laboratory_reference_has_no_transmit_chain_and_the_engine_amplitude_follows():
    """The consequence of the missing switch (sci-A0a-R01): the engine EIRP of the CW reference is A_in^2 / (2 R) = 0.01 W; a preset that declared the default 13 dB / 20 dBi chain would
    be +32 dB. The lab preset says 'no chain' and the chain fields are INACTIVE (they do not enter any hash)."""
    from fmcwsim import ext_chain as ec
    import dataclasses
    for name in ("ref_cw_iq_single_lab_noif", "ref_cw_real_multi_lab_if"):
        sc = er.by_name(name).scenario
        s = L.preset_state(name)
        assert not s.tx.chain_declared and s.tx.a_in_v == 1.0
        assert not any(s.tx.is_active(f) for f in ("gain_db", "phase_rad", "r_load_ohm", "antenna_directivity_dbi", "antenna_efficiency"))
        for f, v in (("tx.gain_db", 30.0), ("tx.antenna_efficiency", 0.5), ("tx.phase_rad", 1.0), ("tx.r_load_ohm", 75.0), ("tx.antenna_directivity_dbi", 5.0)):
            assert L.block_hashes(L.set_field(s, f, v)) == L.block_hashes(s), f
        assert L.changed_blocks(s, L.set_field(s, "tx.chain_declared", True)) == tuple(f"B{k}" for k in range(2, 10))
        run = ec.run(dataclasses.replace(sc, n_samples=64, if_spec=None, adc=None, dsp=()), with_truth=False)
        assert run.eirp_w == pytest.approx(1.0 ** 2 / (2.0 * 50.0), rel=1e-12)                       # the engine's own number: no chain, A_in = 1 V on 50 ohm
    # the declared-chain presets: the same engine number is +gains
    sc2 = er.by_name("ref_sawtooth_iq_single_scaled_noif").scenario
    assert L.preset_state("ref_sawtooth_iq_single_scaled_noif").tx.chain_declared
    run2 = ec.run(dataclasses.replace(sc2, n_samples=98, if_spec=None, adc=None, dsp=()), with_truth=False)
    a_in = sc2.mixer.scene.A_in
    assert run2.eirp_w > a_in ** 2 / (2.0 * 50.0) * 10.0


@pytest.mark.parametrize("name", edusim.PRESET_NAMES)
def test_edusim_preset_equals_the_stage5_objects(name):
    p = edusim.preset(name)
    cfg = edusim.stage5_config(p.scene)
    s3 = cfg.stage4.stage3
    s = L.preset_state("edusim_" + name)
    assert (s.tx.chain_declared, s.tx.gain_db, s.tx.phase_rad, s.tx.r_load_ohm) == (True, s3.tx_config.gain_db, s3.tx_config.phase_rad, s3.tx_config.R_load)
    assert (s.tx.antenna_directivity_dbi, s.tx.antenna_efficiency, s.tx.a_in_v) == (s3.antenna_config.directivity_dbi, s3.antenna_config.efficiency, s3.A_in)
    a = cfg.stage4.antenna
    assert s.rx.gain_dbi == pytest.approx(10.0 * math.log10(a.gain), abs=1e-12) and (s.rx.f_ref_hz, s.rx.law, s.rx.aperture_size_m) == (a.f_ref_hz, a.law, a.aperture_size_m)
    ch = cfg.stage4.chain
    assert s.rx.reference_impedance_ohm == ch.reference_impedance_ohm
    assert s.rx.lna_gain_db == pytest.approx(_stage(ch, "LNA").gain_db) and s.rx.cable_loss_db == pytest.approx(-_stage(ch, "cable").gain_db)
    assert s.rx.phase_stage_rad == _stage(ch, "phase").insertion_phase_rad and s.rx.matching_r_out_ohm == _stage(ch, "transformer").r_out_ohm
    m = cfg.mixer
    assert (s.mixer.model, s.mixer.k_m_per_v, s.mixer.lo_amplitude_v, s.mixer.lo_phase_rad, s.mixer.if_impedance_ohm) == (m.model, m.k_m_per_v, m.lo_amplitude_v, m.lo_phase_rad, m.if_impedance_ohm)
    assert s.mixer.architecture == ("iq" if cfg.iq is not None else "real")
    assert (s.mixer.rx_delay_s, s.mixer.lo_delay_s) == (cfg.delays.rx_delay_s, cfg.delays.lo_delay_s)
    assert s.propagation.c_mps == s3.c and s.generator.f0_hz == p.scene.f0_hz
    if p.scene.waveform != "cw":
        w = s3.waveform
        assert (s.generator.kind, s.generator.bandwidth_hz, s.generator.chirp_s, s.generator.k_v_hz_per_v) == ("sawtooth", p.scene.bandwidth_hz, p.scene.chirp_s, p.scene.k_v_hz_per_v)
        assert s.generator.phase_model == s3.phase_model == "vco" and w.f_max == pytest.approx(s.generator.f_max_hz)
    else:
        assert s.generator.kind == "cw"

# ------------------------------------------------------------------------------------------------ the reader itself: scenarios whose values differ from every reference
def test_state_from_scenario_reads_every_transmit_and_receive_value_from_a_non_reference_scenario():
    """The 52 references share their TX / antenna constants, so a reader that hard-wired them would pass the preset tests: a scenario with OTHER values (and one without a chain)
    must come back exactly (this pins the reader, not the catalogue)."""
    import dataclasses
    from fmcwsim import antenna as an
    from fmcwsim import receiver as rx
    from fmcwsim import transmitter as txm
    base = er.by_name("ref_sawtooth_iq_single_scaled_if").scenario
    scene = dataclasses.replace(base.mixer.scene, tx_config=txm.TxConfig(gain_db=7.0, phase_rad=0.2, R_load=75.0), antenna_config=an.AntennaConfig(15.0, 0.6), A_in=0.55)
    ant = rx.ReceiveAntennaConfig(gain=4.0, f_ref_hz=1.5e3, law="constant_gain", aperture_size_m=2.5)
    mixer = dataclasses.replace(base.mixer, scene=scene, antenna=ant)
    ifs = dataclasses.replace(base.if_spec, settling_policy="refuse", settling_ratio=0.25, output_tolerance_v=3.0)
    sc = dataclasses.replace(base, mixer=mixer, if_spec=ifs)
    s = L._state_from_scenario(sc, "scaled_educational", "custom")
    assert (s.tx.chain_declared, s.tx.gain_db, s.tx.phase_rad, s.tx.r_load_ohm, s.tx.antenna_directivity_dbi, s.tx.antenna_efficiency, s.tx.a_in_v) == (True, 7.0, 0.2, 75.0, 15.0, 0.6, 0.55)
    assert s.rx.gain_dbi == pytest.approx(10.0 * math.log10(4.0)) and (s.rx.f_ref_hz, s.rx.law, s.rx.aperture_size_m) == (1.5e3, "constant_gain", 2.5)
    assert (s.if_chain.settling_policy, s.if_chain.settling_ratio, s.if_chain.output_tolerance_v) == ("refuse", 0.25, 3.0)
    bare = dataclasses.replace(base.mixer.scene, tx_config=None, antenna_config=None, A_in=0.8)
    s2 = L._state_from_scenario(dataclasses.replace(base, mixer=dataclasses.replace(base.mixer, scene=bare)), "scaled_educational", "bare")
    assert not s2.tx.chain_declared and s2.tx.a_in_v == 0.8
    half = dataclasses.replace(base.mixer.scene, tx_config=None)                       # only one of the two: not representable
    with pytest.raises(L.LabRefusal) as e:
        L._state_from_scenario(dataclasses.replace(base, mixer=dataclasses.replace(base.mixer, scene=half)), "scaled_educational", "half")
    assert e.value.parameter == "tx.chain_declared"
    # the declared DSP hypotheses of a step (bracket, keep window, record window, SFCW plan, STFT) come back field by field
    sf = er.by_name("ref_sfcw_iq_single_scaled_noif").scenario
    p = dict(sf.dsp[0].params, f_bracket_hz=(0.7, 1.9), record_window_s=(0.5, 2.5))
    s3 = L._state_from_scenario(dataclasses.replace(sf, dsp=(type(sf.dsp[0])("disp", "sfcw_displacement", p),)), "scaled_educational", "sfcw")
    assert (s3.dsp.f_bracket_lo_hz, s3.dsp.f_bracket_hi_hz, s3.dsp.record_start_s, s3.dsp.record_stop_s) == (0.7, 1.9, 0.5, 2.5)
    assert (s3.dsp.sfcw_settle_s, s3.dsp.sfcw_max_range_m) == (p["plan"].settle_s, p["plan"].max_range_m)
    st = type(sf.dsp[0])("r", "stft_ridge", dict(segment_length=96, hop=24))
    s4 = L._state_from_scenario(dataclasses.replace(base, dsp=(st,)), "scaled_educational", "stft")
    assert (s4.dsp.route, s4.dsp.stft_segment_length, s4.dsp.stft_hop) == ("stft_ridge", 96, 24)
