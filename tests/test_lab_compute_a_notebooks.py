"""A1a_compute -- agreement with the SCIENTIFIC NOTEBOOKS NB-A (generator), NB-B1 (transmitter / antenna) and NB-B2 (propagation): the laboratory scene is built with the very engine
objects and parameter sets those notebooks use (waveform.example_*, tx.Transmitter(TxConfig(13 dB, 0.7 rad, 50 ohm), A_in = 0.3 V), an.TransmitAntenna(20 dBi, 0.8),
radar_equation.RadarEquation, target.Echo, moving_target.MovingEcho) and the numbers the notebooks print / assert are reproduced from the compute layer. SYNTHETIC."""
import math

import numpy as np
import pytest

import test_lab_compute_a_common as K
from fmcwsim import antenna as an
from fmcwsim import lab_core as L
from fmcwsim import moving_target as mv
from fmcwsim import radar_equation as rq
from fmcwsim import target as tg
from fmcwsim import transmitter as tx
from fmcwsim import tx_chain as ch
from fmcwsim import waveform as wf

C0 = tg.C0


def sets(state, items):
    return L.set_fields(state, dict(items))


# ============================================================================== NB-A
def test_default_generators_are_the_notebook_examples():
    g = L.default_state("lab_class_example").generator
    cfg = wf.example_lab_like()
    assert (g.f0_hz, g.bandwidth_hz, g.chirp_s, g.idle_s, g.k_v_hz_per_v, g.v0_v) == (cfg.f0, cfg.B, cfg.Tc, cfg.T_idle, cfg.K_v, cfg.V0)
    sc = L.default_state("scaled_educational").generator
    cs = wf.example_scaled("sawtooth")
    assert (sc.f0_hz, sc.bandwidth_hz, sc.chirp_s, sc.idle_s, sc.k_v_hz_per_v, sc.v0_v) == (cs.f0, cs.B, cs.Tc, cs.T_idle, cs.K_v, cs.V0)
    for st, w in ((K.lab(), wf.make_waveform(cfg)), (K.scaled(), wf.make_waveform(cs))):
        p = K.pd("b1.inst_frequency", st)
        t = p.series[0].x
        assert np.array_equal(p.series[0].y, w.inst_frequency(t))                                       # the frequency of the notebook's waveform on the plotted grid, bit for bit
        assert np.array_equal(p.series_named("v(t) control voltage").y, w.control_voltage(t))
        assert p.derived["f_max"].value == w.f_max and p.derived["slope"].value == w.cfg.slope and p.derived["voltage_swing"].value == w.cfg.V_pp and p.derived["t_rep"].value == w.T_rep


def test_the_notebook_numbers_of_the_lab_like_chirp():
    d = K.A.derived_quantities("scope1_generation", K.lab())
    assert d["slope"].value / 1e9 == pytest.approx(25.25, abs=1e-12)                                     # NB-A: S = 25.25 GHz/s
    assert d["voltage_swing"].value == pytest.approx(5.0, rel=1e-12) and d["range_resolution"].value == pytest.approx(C0 / (2 * 505e6), rel=1e-12)
    assert d["t_rep"].value == 0.02 and d["f_max"].value == pytest.approx(2.6525e9, rel=1e-15)
    sc = K.A.derived_quantities("scope1_generation", K.scaled())
    assert sc["slope"].value == 400000.0 and sc["t_rep"].value == pytest.approx(0.01225, rel=1e-12)


@pytest.mark.parametrize("name,w,state", [("band-matched SFCW (NB-A 9d)", wf.example_sfcw_band_matched(), None), ("scaled SFCW", wf.example_sfcw_scaled(), None),
                                          ("triangle scaled", wf.make_waveform(wf.example_scaled("triangle")), None), ("CW lab-like", wf.example_cw_lab_like(), None)])
def test_notebook_waveform_examples_are_reproduced_by_the_lab_generator(name, w, state):
    if isinstance(w, wf.SteppedFrequencyWaveform):
        scaled = w.f0 < 1e6
        base = K.scaled() if scaled else K.lab()
        st = sets(base, {"generator.kind": "sfcw", "generator.f0_hz": w.f0, "generator.sfcw_step_hz": w.df, "generator.sfcw_n_steps": w.N, "generator.sfcw_t_step_s": w.T_step,
                         "generator.phase_model": "continuous"})
    elif isinstance(w, wf.CWWaveform):
        st = sets(K.lab(), {"generator.kind": "cw", "generator.f0_hz": w.f0})
    else:
        st = sets(K.scaled(), {"generator.kind": "triangle", "generator.idle_s": 0.0})
    p = K.pd("b1.inst_frequency", st)
    t = p.series[0].x
    assert np.array_equal(p.series[0].y, w.inst_frequency(t))
    d = K.A.derived_quantities("scope1_generation", st)
    c = st.propagation.c_mps
    assert d["f_min"].value == w.f_min and d["f_max"].value == w.f_max and d["wavelength"].value == pytest.approx(c / w.f_min, rel=1e-12)
    if isinstance(w, wf.SteppedFrequencyWaveform):
        assert d["range_resolution"].value == pytest.approx(c / (2.0 * w.synthetic_bandwidth), rel=1e-12)       # Richards: c / (2 beta), beta = N df
        assert d["unambiguous_range"].value == pytest.approx(c / (2.0 * w.df), rel=1e-12) and d["t_rep"].value == pytest.approx(w.T_rep, rel=1e-12)


def test_notebook_phase_and_signal_of_the_scaled_waveform():
    w = wf.make_waveform(wf.example_scaled("sawtooth"))
    st = K.scaled_rf()
    p = K.pd("b1.signal", st)
    t = p.series[0].x
    assert np.max(np.abs(p.series[0].y - np.cos(w.phase(t, model="vco", phi0=0.0)))) < 1e-9             # the engine's phase of the notebook waveform (DERIVED: |phi| <= 770 rad)
    ref = w.signal(t, 1.0, fs=20000.0, strict=True)
    assert np.max(np.abs(p.series[0].y - ref)) < 1e-9


# ============================================================================== NB-B1
def nb_b1_chain(A_in=0.3):
    cfg = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)                                          # EXAMPLE values of the notebook
    return cfg, ch.TransmitChain(wf.make_waveform(wf.example_lab_like()), cfg, an.AntennaConfig(directivity_dbi=20.0, efficiency=0.8), A_in)


def test_nb_b1_power_flow_and_eirp():
    cfg, chain = nb_b1_chain()
    Tq = tx.Transmitter(wf.make_waveform(wf.example_lab_like()), cfg, 0.3)
    dire = an.TransmitAntenna(Tq, an.AntennaConfig(directivity_dbi=20.0, efficiency=0.8))
    d = K.A.derived_quantities("scope2_tx", K.lab())
    assert d["p_in"].value == Tq.P_in and d["p_t"].value == dire.P_t and d["p_rad"].value == dire.P_rad and d["eirp"].value == dire.eirp and d["eirp_dbm"].value == pytest.approx(dire.eirp_dbm, rel=1e-14)         # dBm: the same number to the last ulp (two forms of 10 log10)
    assert d["p_in"].value == pytest.approx(0.9e-3, rel=1e-12) and d["p_t"].value * 1e3 == pytest.approx(17.957, abs=5e-4)       # the numbers the notebook prints
    assert d["p_rad"].value * 1e3 == pytest.approx(14.366, abs=5e-4) and d["p_loss"].value * 1e3 == pytest.approx(3.591, abs=5e-4) and d["eirp"].value == pytest.approx(1.4366, abs=5e-5)
    assert d["eirp_dbm"].value == pytest.approx(31.573, abs=5e-4) and d["p_rad"].value * 1e3 == pytest.approx(14.37, abs=5e-3)
    # the decibel sum of the notebook: P_in + G_PA + G_t = EIRP
    dbm = lambda w_: 10.0 * math.log10(w_ / 1e-3)
    assert dbm(Tq.P_in) + cfg.gain_db + dire.cfg.gain_dbi == pytest.approx(d["eirp_dbm"].value, abs=1e-9)
    b = chain.budget()
    assert d["a_out"].value == b.A_out and d["gain_t_dbi"].value == b.gain_t_dbi and d["u_max"].value == pytest.approx(b.eirp / (4 * math.pi), rel=1e-15)


def test_nb_b1_unit_transmitter_is_bit_identical_to_the_generator_and_the_signals_are_the_chain_signals():
    st = sets(K.scaled_rf(), {"tx.gain_db": 0.0, "tx.phase_rad": 0.0})
    p = K.pd("b2.signals", st)
    assert np.array_equal(p.series_named("before TX (amplifier input)").y, p.series_named("after TX (antenna terminals)").y)       # NB-B1: "0 dB, theta = 0: output bit-identical to the generator"
    g = wf.make_waveform(wf.example_scaled("sawtooth"))
    t = p.series[0].x
    unit = tx.Transmitter(g, tx.TxConfig(), st.tx.a_in_v)
    assert np.array_equal(p.series_named("after TX (antenna terminals)").y, unit.signal(t, fs=20000.0, strict=True))
    lab = K.lab()
    cfg, chain = nb_b1_chain()
    q = K.pd("b2.signals", lab)
    tt = q.series[0].x
    fc = tx.reference_frequency(wf.make_waveform(wf.example_lab_like()), "centre")                       # the notebook's reference carrier of the lab-like chirp
    assert fc == q.window["f_c_hz"]
    assert np.array_equal(q.series_named("after TX (antenna terminals) I").y, chain.complex_envelope(tt, fc, fs=2.0e9, strict=True))


def test_nb_b1_gain_phase_cascade_equivalence_is_what_the_plot_shows():
    st1, st2 = tx.TxConfig(gain_db=20.0, phase_rad=0.4), tx.TxConfig(gain_db=-6.5, phase_rad=-1.1)        # the notebook's driver stage and lossy stage
    eq = tx.TxConfig(gain_db=20.0 - 6.5, phase_rad=0.4 - 1.1)
    st = sets(K.lab(), {"tx.gain_db": eq.gain_db, "tx.phase_rad": eq.phase_rad})
    p = K.pd("b2.signals", st)
    g = wf.make_waveform(wf.example_lab_like())
    s_ref = st1.amplitude_gain * st2.amplitude_gain * 0.3
    assert float(np.max(np.abs(p.series_named("after TX (antenna terminals) I").y))) == pytest.approx(s_ref, rel=1e-9)                # amplitude g1 g2 A_in
    ratio = p.series_named("after TX (antenna terminals) I").y / p.series_named("before TX (amplifier input) I").y
    assert np.max(np.abs(np.angle(ratio) - (0.4 - 1.1))) < 1e-9                                                                        # phases add
    assert g.T_rep == 0.02


# ============================================================================== NB-B2
def nb_b2_chain():
    cfg = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
    return ch.TransmitChain(wf.make_waveform(wf.example_lab_like()), cfg, an.AntennaConfig(20.0, 0.8), A_in=0.3)


def target_state(r, gamma=1.0, sigma=1.0, base=None):
    return sets(base or K.lab(), {"targets[t1].motion": "static", "targets[t1].range_m": r, "targets[t1].reflection_mag": abs(gamma), "targets[t1].reflection_phase_rad": 0.0, "targets[t1].rcs_m2": sigma})


def test_nb_b2_power_densities_at_1_5_m_and_the_doubling_rule():
    chain = nb_b2_chain()
    r15, r30 = rq.RadarEquation(chain, tg.PointTarget(1.5), 1.0), rq.RadarEquation(chain, tg.PointTarget(3.0), 1.0)
    d15 = K.A.derived_quantities("scope3_propagation", target_state(1.5))
    d30 = K.A.derived_quantities("scope3_propagation", target_state(3.0))
    assert d15["q_t_first"].value == r15.power_density_at_target and d15["q_b_first"].value == r15.power_density_at_radar and d15["a_b_first"].value == r15.wave_amplitude_at_radar
    assert d15["q_t_first"].value == pytest.approx(5.081e-2, abs=5e-6) and d15["q_b_first"].value == pytest.approx(1.797e-3, abs=5e-7)       # the numbers the notebook asserts (A2, A10)
    assert d15["q_t_first"].value / d30["q_t_first"].value == pytest.approx(4.0, rel=1e-12) and d15["q_b_first"].value / d30["q_b_first"].value == pytest.approx(16.0, rel=1e-12)
    assert d15["q_b_first"].value / d15["q_t_first"].value == pytest.approx(1.0 / (4 * math.pi * 1.5 ** 2), rel=1e-12)             # Q_b / Q_t = sigma / (4 pi R^2): sigma recovered 1 m^2
    p = K.pd("b3.power_distance", target_state(1.5))
    r = p.arrays["sweep_range_m"]
    objs = [rq.RadarEquation(chain, tg.PointTarget(float(x)), 1.0) for x in r[::10]]                      # the notebook's sweep, point by point
    assert np.array_equal(p.arrays["power_density_target_w_m2"][0][::10], [o.power_density_at_target for o in objs])
    assert np.array_equal(p.arrays["power_density_radar_w_m2"][0][::10], [o.power_density_at_radar for o in objs])


def test_nb_b2_reflection_factor_and_cross_section_rules():
    chain = nb_b2_chain()
    for gam in (0.5, 0.5j):
        o = rq.RadarEquation(chain, tg.PointTarget(1.5, gam), 1.0)
        st = sets(K.lab(), {"targets[t1].motion": "static", "targets[t1].range_m": 1.5, "targets[t1].reflection_mag": abs(gam), "targets[t1].reflection_phase_rad": math.atan2(gam.imag, gam.real) if isinstance(gam, complex) else 0.0,
                            "targets[t1].rcs_m2": 1.0})
        d = K.A.derived_quantities("scope3_propagation", st)
        assert d["q_b_first"].value == o.power_density_at_radar and d["q_t_first"].value == o.power_density_at_target       # sigma = |Gamma|^2: the same Q_b for Gamma = 0.5 and 0.5j
    zero = K.A.derived_quantities("scope3_propagation", target_state(1.5, gamma=0.0))
    assert zero["q_b_first"].value == 0.0 and zero["q_t_first"].value == rq.RadarEquation(chain, tg.PointTarget(1.5, 0.0), 1.0).power_density_at_target       # Gamma = 0: no echo, Q_t unchanged
    assert zero["t1.spreading_loss_echo_db"].status == "NOT_EVALUATED"


def test_nb_b2_frequency_offsets_of_the_notebook_examples():
    # lab-like chirp at R = 1.5 m, mid-ramp: 252.67 Hz (the notebook's T6 check); the project sign is the opposite of the notebook's offset f_TX - f_echo
    Tl = tx.Transmitter(wf.make_waveform(wf.example_lab_like()), tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0), 0.3)
    e = tg.Echo(Tl, tg.PointTarget(1.5))
    off_nb = float(e.frequency_offset(0.01))
    st = target_state(1.5)
    d = K.A.derived_quantities("scope3_propagation", st, None, {"t_probe_s": 0.01})
    assert d["t1.echo_minus_tx_hz"].value == pytest.approx(-off_nb, abs=1e-5) and off_nb == pytest.approx(252.67, abs=5e-3)
    # scaled sawtooth mid-ramp at the notebook's R_ex (tau = 1 ms of c = 1000 m/s): S tau = 400 Hz; the triangle gives +400 on the up ramp and -400 on the down ramp
    sc = sets(K.scaled(), {"targets[t1].motion": "static", "targets[t1].range_m": 0.5})
    ds = K.A.derived_quantities("scope3_propagation", sc, None, {"t_probe_s": 0.005})
    assert ds["t1.echo_minus_tx_hz"].value == pytest.approx(-400.0, abs=1e-6)
    tri = sets(K.scaled(), {"generator.kind": "triangle", "generator.idle_s": 0.0, "targets[t1].motion": "static", "targets[t1].range_m": 0.5})
    up = K.A.derived_quantities("scope3_propagation", tri, None, {"t_probe_s": 0.005})["t1.echo_minus_tx_hz"].value
    dn = K.A.derived_quantities("scope3_propagation", tri, None, {"t_probe_s": 0.015})["t1.echo_minus_tx_hz"].value
    assert up == pytest.approx(-400.0, abs=1e-6) and dn == pytest.approx(400.0, abs=1e-6)
    # the phase lag of the CW echo grows by 2 pi per half wavelength (T5)
    cw = sets(K.preset("ref_cw_iq_single_lab_noif"), {"generator.f0_hz": wf.example_cw_lab_like().f0, "targets[t1].motion": "static", "targets[t1].reflection_phase_rad": 0.0, "targets[t1].range_m": 1.5})
    lam = C0 / wf.example_cw_lab_like().f0                                                              # the notebook's CW example: f0 = 2.1475 GHz
    cw2 = sets(cw, {"targets[t1].range_m": 1.5 + lam / 2.0})
    a = K.A.derived_quantities("scope3_propagation", cw, None, {"t_probe_s": 0.001})["t1.phase_lag_rad"].value
    b = K.A.derived_quantities("scope3_propagation", cw2, None, {"t_probe_s": 0.001})["t1.phase_lag_rad"].value
    assert b - a == pytest.approx(2.0 * math.pi, abs=1e-6)
    Tcw = tx.Transmitter(wf.example_cw_lab_like(), tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0), 0.3)
    assert float(tg.Echo(Tcw, tg.PointTarget(1.5)).phase_lag(1e-3)) == pytest.approx(a, abs=1e-8)        # the notebook's Echo.phase_lag at 1 ms; DERIVED: E3b solves the retarded time at t = 1 ms (ulp 2e-19 s): 2 pi f0 x 2e-19 s = 3e-9 rad


def test_nb_b2_receding_target_doppler_matches_the_moving_echo():
    Tcw = tx.Transmitter(wf.example_cw_lab_like(), tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0), 0.3)
    v = 0.5                                                                                                # the notebook's walking speed
    e_rec = mv.MovingEcho(Tcw, mv.MovingPointTarget(1.5, +v))
    e_app = mv.MovingEcho(Tcw, mv.MovingPointTarget(1.5, -v))
    base = sets(K.preset("ref_cw_iq_single_lab_noif"), {"generator.f0_hz": wf.example_cw_lab_like().f0, "targets[t1].motion": "constant_velocity", "targets[t1].range_m": 1.5, "targets[t1].velocity_mps": v, "targets[t1].reflection_phase_rad": 0.0})
    f0 = wf.example_cw_lab_like().f0
    d = K.A.derived_quantities("scope3_propagation", base, None, {"t_probe_s": 0.3})
    assert d["t1.doppler_hz"].value == pytest.approx(float(e_rec.doppler_shift(0.3)), rel=1e-12)           # the exact Doppler of the notebook's MovingEcho (receding: negative)
    assert d["t1.doppler_hz"].value < 0.0 and float(e_app.doppler_shift(0.3)) > 0.0
    assert abs(d["t1.doppler_hz"].value / mv.doppler_first_order(v, f0) - 1.0) < 2.0 * v / C0              # first order: relative error of the order of v / c
    assert d["t1.delay_s"].value == pytest.approx(float(e_rec.delay(0.3)), rel=1e-12)
    # the notebook's retarded-time delay of a straight trajectory: tau = 2 R(t) / (c + v)
    assert d["t1.delay_s"].value == pytest.approx(2.0 * (1.5 + v * 0.3) / (C0 + v), rel=1e-12)
