"""E3b -- (e) the produced Stage3Result goes through the accepted rx.port_quantities -> rc.receive_chain -> rn.rf_snr and
matches stage4.simulate for the static / constant-velocity configurations; the heterogeneous (oscillating) scene runs through
the same blocks and keeps every target row. SYNTHETIC.

Oracles: stage4.simulate of the ACCEPTED Stage 4 (composition identity, bitwise), the Stage 4.1 closed forms
(k = lambda sqrt(q_p G / (4 pi)), b = sum_i k_i a_i exp(-j L_i)) evaluated independently from the Stage 3 arrays, and E3a.
"""
import cmath
import dataclasses
import math
from fractions import Fraction as F

import numpy as np
import pytest
from test_ext_e3a_oracle_lib import osc_state

from fmcwsim import antenna as an
from fmcwsim import motion_scene as ms
from fmcwsim import motion_target as mt
from fmcwsim import receiver as rx
from fmcwsim import rx_chain as rc
from fmcwsim import rx_noise as rn
from fmcwsim import stage4 as s4
from fmcwsim import target as tg
from fmcwsim import transmitter as tx
from fmcwsim import waveform as wf

EPS = float(np.finfo(float).eps)
C0 = tg.C0
TXC = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
ANT = an.AntennaConfig(20.0, 0.8)
A_IN = 0.3
D_TX, D_RX = 0.60, 0.22                                              # ASSUMED aperture sizes [m]
SAW = wf.make_waveform(wf.example_lab_like())
SFCW = wf.example_sfcw_band_matched()
CW = wf.CWWaveform(2.4e9)
MS = mt.MotionTargetSpec
STATIC, CV, OSC = mt.StaticTrajectory, mt.ConstantVelocityTrajectory, mt.SinusoidalTrajectory
EX_CHAIN = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("LNA", 20.0), rc.RxStage.from_db("cable", -3.0),
                                         rc.RxStage("1:4 transformer", 1.0, r_out_ohm=200.0),
                                         rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))
NOISE = rn.NoiseConfig(noise_bandwidth_hz=600e6, antenna_temperature_k=290.0, passband_center_hz=2.4e9,
                       stage_noise=(rn.StageNoise.active_nf("LNA", 2.0), rn.StageNoise.passive("cable", 290.0),
                                    rn.StageNoise.passive("1:4 transformer", 290.0),
                                    rn.StageNoise.passive("phase stage", 290.0)))


def rx_ant(**kw):
    return rx.ReceiveAntennaConfig(gain=10.0, f_ref_hz=2.4e9, aperture_size_m=D_RX, **kw)


def cfg(w, targets, model=None, **kw):
    return ms.MotionSceneConfig(w, TXC, ANT, A_IN, tuple(targets), phase_model=model, **kw)


def same(a, b, path=""):
    """Deep equality of result objects: arrays (NaN positions equal), floats (NaN), dicts, dataclasses."""
    if isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.shape == b.shape and np.array_equal(a, b, equal_nan=True), path
    elif isinstance(a, float) and math.isnan(a):
        assert isinstance(b, float) and math.isnan(b), path
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            same(a[k], b[k], path + "." + str(k))
    elif dataclasses.is_dataclass(a) and not isinstance(a, type):
        for f in dataclasses.fields(a):
            if f.name in ("stage3", "port", "provenance"):
                continue
            same(getattr(a, f.name), getattr(b, f.name), path + "." + f.name)
    else:
        assert a == b, path


CV_SPECS = [MS(CV(8.0, 0.5), 1.0, 1.0), MS(STATIC(10.0), cmath.exp(0.3j) * 0.8, 1.0), MS(CV(9.0, -0.3, 0.2), 0.6, 2.0)]


# --------------------------------------------------------------------------- (e) composition identity vs stage4.simulate
@pytest.mark.parametrize("w,model", [(CW, None), (SAW, "vco"), (SFCW, "coherent")])
@pytest.mark.parametrize("noise", [None, NOISE])
def test_e_scene_through_the_accepted_blocks_equals_stage4_simulate(w, model, noise):
    c = cfg(w, CV_SPECS, model)
    t = np.array([0.0031, 0.0123, 0.0231]) if w is not SFCW else np.array([7.2e-4, 99 * 2e-4 + 1.3e-4])
    ant = rx_ant()
    ref = s4.simulate(s4.Stage4Config(stage3=c.stage3_config(), antenna=ant, chain=EX_CHAIN, noise=noise,
                                      tx_aperture_size_m=D_TX), t)
    scene = ms.simulate(c, t)
    got = ms.receive(scene, ant, EX_CHAIN, noise, tx_aperture_size_m=D_TX)
    # the three blocks field for field (the same functions on bitwise identical Stage 3 inputs)
    same(ref.port, got.port)
    same(ref.chain_result, got.chain_result)
    if noise is None:
        assert got.noise_result is None and ref.noise_result is None
    else:
        same(ref.noise_result, got.noise_result)
    # every Stage4Result field that can be built from the blocks
    p, cr, n = got.port, got.chain_result, got.noise_result
    built = dict(t_s=cr.t_s, echo_frequency_hz=p.echo_frequency_hz, incident_power_density_w_m2=p.incident_power_density_w_m2,
                 effective_aperture_m2=p.effective_aperture_m2, available_power_w=p.available_power_w,
                 delivered_power_w=p.delivered_power_w, coherent_available_power_w=p.coherent_available_power_w,
                 coherent_delivered_power_w=p.coherent_delivered_power_w, port_voltage_phasor_v=cr.port_voltage_phasor_v,
                 output_voltage_phasor_v=cr.output_voltage_phasor_v, output_power_w=cr.output_power_w,
                 output_voltage_error_bound_v=cr.output_voltage_error_bound_v,
                 reference_impedance_ohm=cr.reference_impedance_ohm, output_impedance_ohm=cr.output_impedance_ohm,
                 total_gain=cr.total_gain, total_gain_db=cr.total_gain_db,
                 total_insertion_phase_rad=cr.total_insertion_phase_rad, uncertain=cr.uncertain,
                 domain_defined_all=cr.domain_defined_all, out_of_domain_any=cr.out_of_domain_any)
    if n is not None:
        built.update(snr_rf_coherent=n.snr_rf_coherent, snr_rf_coherent_db=n.snr_rf_coherent_db,
                     snr_rf_coherent_error_bound=n.snr_rf_coherent_error_bound, snr_rf_target_db=n.snr_rf_target_db,
                     snr_rf_incoherent_sum=n.snr_rf_incoherent_sum, snr_defined=n.snr_defined,
                     signal_outside_band=n.signal_outside_band, band_evaluated=n.band_evaluated,
                     snr_out_of_domain=n.snr_out_of_domain)
    assert len(built) >= 20
    for k, v in built.items():
        same(getattr(ref, k), v, k)
    # the Stage 3 block inside the reference is the accepted one, field for field equal to ours
    for f in dataclasses.fields(ref.stage3):
        a, b = getattr(ref.stage3, f.name), getattr(scene.stage3, f.name)
        if isinstance(a, np.ndarray):
            assert np.array_equal(a, b, equal_nan=True), f.name
    assert np.all(np.isfinite(cr.output_voltage_error_bound_v[~cr.uncertain]))


def test_e_receive_arguments_are_checked():
    scene = ms.simulate(cfg(CW, CV_SPECS), np.array([0.0031]))
    with pytest.raises(TypeError):
        ms.receive(scene.stage3, rx_ant())
    with pytest.raises(TypeError):
        ms.receive(scene, "antenna")
    r = ms.receive(scene, rx_ant())                                          # default 50 ohm chain, no noise
    assert r.noise_result is None and r.chain_result.chain == rc.ReceiverChainConfig() and r.label == "SYNTHETIC"


# --------------------------------------------------------------------------- the heterogeneous scene through Stage 4
SPECS_H = [MS(CV(8.0, 0.5), 1.0, 1.0), MS(OSC(10.0, 0.02, 0.2, 0.4), 0.7 * cmath.exp(1j), 2.0),
           MS(STATIC(11.0), 0.4 * cmath.exp(-2j), 0.5), MS(OSC(9.0, 0.003, 0.2, 1.0, 0.5), 0.9, 1.0)]


@pytest.mark.parametrize("w,model", [(CW, None), (SAW, "vco")])
def test_e_heterogeneous_scene_keeps_every_row_through_port_chain_and_noise(w, model):
    c = cfg(w, SPECS_H, model)
    t = np.array([0.0031, 0.0123, 0.0231])
    scene = ms.simulate(c, t)
    ant = rx_ant()
    r = ms.receive(scene, ant, EX_CHAIN, NOISE, tx_aperture_size_m=D_TX)
    p, cr, n = r.port, r.chain_result, r.noise_result
    N = len(SPECS_H)
    for a in (p.echo_frequency_hz, p.incident_power_density_w_m2, p.available_power_w, p.delivered_power_w,
              cr.target_output_power_w, n.snr_rf_target_db):
        assert a.shape == (N,) + t.shape and np.all(np.isfinite(a))
    # port phasor = sum over ALL N rows (independent closed form of 4.1 from the Stage 3 arrays):
    # b = sum_i k_i a_i exp(-j L_i), k_i = (c / f_echo,i) sqrt(q_p G / (4 pi)), f_echo = f_tx - offset
    s = scene.stage3
    f_echo = s.tx_frequency_hz - s.frequency_offsets_hz
    k = (C0 / f_echo) * math.sqrt(1.0 * 10.0 / (4 * math.pi))
    b = sum(k[i] * s.amplitudes[i] * np.exp(-1j * s.phase_lags_rad[i]) for i in range(N))
    tol = (2 * N + 8) * 4 * EPS * np.sum(k * s.amplitudes, axis=0)           # (2N + 8) eps (4.1 record) with a factor 4 margin
    assert np.all(np.abs(p.available_phasor - b) <= tol + 1e-300)
    # dropping the oscillating rows would change the phasor by far more than that tolerance (the rows are in the sum)
    b_cv = sum(k[i] * s.amplitudes[i] * np.exp(-1j * s.phase_lags_rad[i]) for i in (0, 2))
    assert np.all(np.abs(p.available_phasor - b_cv) > 100 * tol)
    # port-level linearity: phasor of the scene = sum of the phasors of the single-target scenes (4.1 scales per target)
    singles = [ms.receive(ms.simulate(cfg(w, [sp], model), t, exclude_uncertain=False), ant,
                          tx_aperture_size_m=D_TX).port.available_phasor for sp in SPECS_H]
    assert np.all(np.abs(p.available_phasor - np.sum(singles, axis=0)) <= 2 * N * EPS * np.sum(k * s.amplitudes, axis=0) + tol)
    # output chain: v_out = sqrt(G R_out / R_ref) exp(-j theta) sqrt(R_ref) b_del (P = |v|^2 / (2 R)); power ratio total_gain
    np.testing.assert_allclose(cr.output_power_w, cr.total_gain * p.coherent_delivered_power_w, rtol=16 * EPS, atol=0)


def test_e_echo_frequency_of_the_oscillating_row_is_the_e3a_value():
    sp = MS(OSC(10.0, 0.02, 0.2, 0.4), 0.7)
    c = cfg(CW, [sp])
    t = np.linspace(0.0, 10.0, 21)
    r = ms.receive(ms.simulate(c, t), rx_ant())
    echo = mt.MotionEcho(tx.Transmitter(CW), sp)
    # f_echo = kappa f0 (E3a) vs f_tx - offset (Stage 4.1 definition): two roundings of a 2.4 GHz quantity: <= 4 eps f0
    np.testing.assert_allclose(r.port.echo_frequency_hz[0], echo.inst_frequency(t), rtol=0, atol=4 * EPS * 2.4e9)
    # Doppler sign: receding (v > 0) -> echo frequency below the transmitted one
    v = sp.trajectory.velocity(t)
    m = np.abs(v) > 1e-4
    assert np.all(np.sign(r.port.echo_frequency_hz[0][m] - 2.4e9) == -np.sign(v[m]))


def test_e_bounds_of_stage4_are_nan_exactly_when_the_scene_has_an_oscillating_target():
    t = np.array([0.0031, 0.0123])
    cv = ms.receive(ms.simulate(cfg(SAW, CV_SPECS, "vco"), t), rx_ant(), EX_CHAIN, NOISE, tx_aperture_size_m=D_TX)
    assert np.all(np.isfinite(cv.port.available_phasor_error_bound)) and np.all(np.isfinite(cv.noise_result.snr_rf_coherent_error_bound))
    osc = ms.receive(ms.simulate(cfg(SAW, SPECS_H, "vco"), t), rx_ant(), EX_CHAIN, NOISE, tx_aperture_size_m=D_TX)
    assert np.all(np.isnan(osc.scene.stage3.error_bound))
    for a in (osc.port.available_phasor_error_bound, osc.port.delivered_phasor_error_bound,
              osc.chain_result.output_voltage_error_bound_v, osc.noise_result.snr_rf_coherent_error_bound):
        assert np.all(np.isnan(a))
    assert osc.scene.error_bound_status.startswith("NOT_EVALUATED") and "NaN" in osc.scene.error_bound_status
    # the values themselves are finite: only the bound is withheld
    assert np.all(np.isfinite(osc.chain_result.output_voltage_phasor_v)) and np.all(np.isfinite(osc.noise_result.snr_rf_coherent))
    # echo-frequency error bound (E3-01): the accepted Stage 4.1 bound was derived for constant velocity only, so it is NOT_EVALUATED
    # (NaN) on the oscillating rows (1 and 3) and is the accepted value, bitwise, on the static / constant-velocity rows (0 and 2)
    assert osc.scene.oscillating_indices == (1, 3)
    dfe = osc.port.echo_frequency_error_hz
    assert dfe.shape == (4,) + t.shape and not dfe.flags.writeable
    assert np.all(np.isnan(dfe[[1, 3]])) and np.all(np.isfinite(dfe[[0, 2]]))
    raw = rx.port_quantities(osc.scene.stage3, rx_ant(), tx_aperture_size_m=D_TX).echo_frequency_error_hz
    assert np.all(np.isfinite(raw))                                          # the accepted routine itself returns finite numbers
    np.testing.assert_array_equal(dfe[[0, 2]], raw[[0, 2]])
    assert osc.echo_frequency_error_status.startswith("NOT_EVALUATED") and "oscillating rows" in osc.scope
    # the only change with respect to the accepted blocks is that field: everything else of the port is the accepted result
    np.testing.assert_array_equal(osc.port.echo_frequency_hz, rx.port_quantities(osc.scene.stage3, rx_ant(), tx_aperture_size_m=D_TX).echo_frequency_hz)
    # a scene without an oscillating target keeps the accepted bound on every row
    assert np.all(np.isfinite(cv.port.echo_frequency_error_hz)) and cv.echo_frequency_error_status.startswith("DERIVED")


def test_e_echo_frequency_error_bound_is_withheld_where_the_constant_velocity_derivation_fails():
    # E3-01. Scaled scene (c = 1000 m/s, CW f0 = 1000 Hz): beta_max = 2 pi 1.5 99 / 1000 = 0.933. Oracle: kappa f0 from the
    # 60-digit retarded-time root of the E3a oracle library (Illinois root, exact Fractions), independent of the module.
    c, f0 = 1000.0, 1000.0
    tr = OSC(100.0, 99.0, 1.5, 0.2)
    beta_max = tr.max_speed / c
    assert beta_max >= 0.9
    conf = ms.MotionSceneConfig(wf.CWWaveform(f0), None, None, 1.0, (MS(tr, 1.0, 1.0),), c=c)
    t = np.sort(np.random.default_rng(5).uniform(0.0, 5.0, 400))
    scene = ms.simulate(conf, t)
    ant = rx.ReceiveAntennaConfig(gain=10.0, f_ref_hz=f0)
    got = ms.receive(scene, ant)
    assert np.all(np.isnan(got.port.echo_frequency_error_hz)) and got.echo_frequency_error_status.startswith("NOT_EVALUATED")
    raw = rx.port_quantities(scene.stage3, ant).echo_frequency_error_hz[0]          # what the accepted routine would have reported
    assert np.all(np.isfinite(raw))
    err = np.array([abs(float(F(float(got.port.echo_frequency_hz[0, i])) - F(f0) * osc_state(100.0, 99.0, 1.5, 0.2, 0.0, float(ti), c)["kappa"]))
                    for i, ti in enumerate(t)])
    # EMPIRICAL (observation, not a tolerance): the accepted bound is VIOLATED here (observed worst ratio 63 over these 400 instants,
    # 0.18 at beta_max = 0.31); this is why it is withheld. The accepted-routine value is finite and tiny (~ 16 eps f_max).
    assert np.max(err / raw) > 1.0
    # the echo frequency itself is right to the DERIVED sensitivity: d kappa / d beta = -2/(1+beta)^2 and the error of beta_r
    # is <= ~24 eps beta_max (E3a), plus 2 roundings of f_tx - offset (4 eps f0): so the VALUE is trustworthy, only the bound is not
    assert np.max(err) <= f0 * (48 * EPS * beta_max * 2.0 / (1.0 - beta_max) ** 2 + 8 * EPS)


def test_e_domain_indicators_use_the_peak_speed_envelope_conservatively():
    # far-field indicator uses f_hi = f_max (c + v)/(c - v) with v = peak speed of the oscillation: >= the static threshold
    sp = MS(OSC(1.5, 0.3, 0.2, 0.4))
    c = cfg(CW, [sp])
    r = ms.receive(ms.simulate(c, np.array([0.7])), rx_ant(), tx_aperture_size_m=D_TX)
    thr = r.port.far_field_threshold_rx_m
    lam_hi = C0 / (2.4e9 * (C0 + sp.trajectory.max_speed) / (C0 - sp.trajectory.max_speed))
    assert thr[0] == pytest.approx(2 * D_RX ** 2 / lam_hi, rel=1e-12)
    assert r.port.far_field_rx is not None and r.port.domain_evaluated["far_field_rx"]
    # antenna memory window uses |v| = peak speed: evaluated and defined without error for the sawtooth
    c2 = cfg(SAW, [sp], "vco")
    r2 = ms.receive(ms.simulate(c2, np.array([0.0123])), rx_ant(memory_s=1e-9))
    assert r2.port.antenna_memory_flag.shape == (1, 1)
