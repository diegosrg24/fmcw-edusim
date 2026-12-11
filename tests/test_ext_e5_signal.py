"""E5 -- the deterministic (noise-free) signal path: limiting cases against the ACCEPTED Stage 5, the oscillating-target I/Q
beat phase, real channel = I channel and the sign (non-)observability, per-target separability, delays, superposition of
leakage / feedthrough, and the complete (sum + difference) output against a direct product. SYNTHETIC.

Oracles (all independent of fmcwsim/ext_mixer.py): stage5.simulate (constant-velocity limit, bitwise: the very same accepted
functions run on a bitwise identical Stage 3 result, E3b); scipy.optimize.brentq (retarded-time root c (t - t_r) = R(t_r),
independent of the E3a solver); scipy.fft (spectral sign); the accepted mixer_leakage entry points on a TARGET-FREE Stage 4
configuration (superposition); closed forms (delay rotation e^{-j 2 pi f0 D}, the product 2 g v_RF cos(phi + theta)).
Every tolerance is DERIVED in a comment or exactly zero.
"""
import cmath
import math

import numpy as np
import pytest
import scipy.fft
import scipy.optimize

import test_ext_e5_common as C
from fmcwsim import ext_mixer as em
from fmcwsim import iq as iqm
from fmcwsim import mixer as mx
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml
from fmcwsim import motion_scene as ms
from fmcwsim import motion_target as mt
from fmcwsim import stage3 as s3
from fmcwsim import stage4 as s4
from fmcwsim import stage5 as s5

EPS = C.EPS
LEAK = ml.LeakageConfig(
    paths=(ml.LeakagePath("tx_rx_coupling", 1.0e-3, 0.3, 1.0e-9), ml.LeakagePath("lo_self_mixing", 2.0e-3, 0.5, 2.0e-9)),
    feedthrough=(ml.FeedthroughPath("lo", 0.05, 0.2), ml.FeedthroughPath("rf", 0.02, 0.4)))
LEAK_NOFEED = ml.LeakageConfig(paths=LEAK.paths)
DEL = md.DelayConfig(2.0e-9, 1.0e-9)


def stage5_reference(sc, mixer, iq, delays, leakage, t, **kw):
    s4c = s4.Stage4Config(stage3=sc.stage3_config(), antenna=C.rx_ant(), chain=C.EX_CHAIN)
    return s5.simulate(s5.Stage5Config(s4c, mixer, iq, delays, leakage), t, **kw)


# ============================================================ constant-velocity limit == accepted stage5.simulate (bitwise)
CASES = [
    (C.CW, None, C.MIX_CG, None, md.DelayConfig(), ml.LeakageConfig()),
    (C.CW, None, C.MIX_MULT, None, DEL, LEAK),
    (C.CW, None, C.MIX_MULT, C.IQ_BAD, DEL, LEAK),
    (C.SAW, "vco", C.MIX_MULT, None, DEL, LEAK),
    (C.SAW, "vco", C.MIX_CG_TH, C.IQ_BAD, md.DelayConfig(0.0, 1.0e-9), LEAK_NOFEED),
    (C.SFCW, "coherent", C.MIX_MULT, C.IQ_BAD, DEL, LEAK),
]


@pytest.mark.parametrize("w,model,mixer,iq,delays,leak", CASES)
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("excl", [True, False])
def test_constant_velocity_scene_equals_stage5_simulate(w, model, mixer, iq, delays, leak, strict, excl):
    t = np.array([7.2e-4, 0.0031, 0.0123, 0.0231, 0.04, 99 * 2e-4 + 1.3e-4]) if w is not C.SFCW else \
        np.array([7.2e-4, 99 * 2e-4 + 1.3e-4, 0.0123])
    sc = C.scene(w, C.CV_SPECS, model)
    ref = stage5_reference(sc, mixer, iq, delays, leak, t, exclude_uncertain=excl, total_output_strict=strict)
    cfg = em.ExtendedMixerConfig(sc, C.rx_ant(), mixer, chain=C.EX_CHAIN, iq=iq, delays=delays, leakage=leak)
    got = em.simulate(cfg, t, exclude_uncertain=excl, total_output_strict=strict)
    assert C.eq(got.t_s, ref.t_s) and C.eq(got.rf_instant_s, ref.rf_instant_s) and C.eq(got.uncertain, ref.uncertain)
    if iq is None:
        for f in ("total_v", "total_error_bound_v", "difference_v", "difference_error_bound_v"):
            assert C.eq(getattr(got.signal, f), getattr(ref, f)), f
        assert C.eq(got.if_v, ref.difference_v) and got.i_v is None
        assert C.eq(got.doppler_frequency_hz, ref.signal.targets.doppler_frequency_hz)
        assert C.eq(got.target_difference_v, ref.signal.targets.target_difference_v)
    else:
        for f in ("i_total_v", "q_total_v", "i_total_error_bound_v", "q_total_error_bound_v", "complex_difference_v"):
            assert C.eq(getattr(got.signal, f), getattr(ref, f)), f
        assert C.eq(got.z_v, ref.complex_difference_v) and got.if_v is None
        assert C.eq(got.i_v, np.real(ref.complex_difference_v)) and C.eq(got.q_v, np.imag(ref.complex_difference_v))
        assert C.eq(got.doppler_frequency_hz, ref.signal.targets.i_branch.doppler_frequency_hz)
    assert C.eq(got.stage4.output_voltage_phasor_v, ref.stage4.output_voltage_phasor_v)
    assert got.bound_status.startswith("numerical bounds are the accepted") and got.oscillating_indices == ()
    assert np.all(np.isfinite(got.signal.difference_error_bound_v if iq is None else got.signal.i_difference_error_bound_v)[~got.uncertain])


def test_complete_output_of_the_cv_scene_equals_stage5_total():
    t = np.arange(64) * 5.0e-11                                                      # 20 GHz: resolves f_max + f_hi
    sc = C.scene(C.CW, C.CV_SPECS)
    for iq in (None, C.IQ_BAD):
        ref = stage5_reference(sc, C.MIX_MULT, iq, DEL, LEAK, t)
        got = em.simulate(em.ExtendedMixerConfig(sc, C.rx_ant(), C.MIX_MULT, chain=C.EX_CHAIN, iq=iq, delays=DEL, leakage=LEAK,
                                                 output="total"), t)
        assert got.total_output_evaluated and got.output == "total"
        if iq is None:
            assert C.eq(got.if_v, ref.total_v) and np.all(np.isfinite(got.if_v))
        else:
            assert C.eq(got.i_v, ref.i_total_v) and C.eq(got.q_v, ref.q_total_v) and np.all(np.isfinite(got.z_v))


# ============================================================ oscillating target: CW I/Q beat phase
def _retarded_range(traj, t, c):
    """R(t_r) with c (t - t_r) = R(t_r) by brentq (independent of the E3a solver); R(t) = R_m + x sin(2 pi f_m (t - t_ref) + phi)."""
    R = lambda x: traj.range_mean_m + traj.amplitude_m * math.sin(TWO * traj.frequency_hz * (x - traj.t_ref_s) + traj.phase_rad)
    out = np.empty(t.shape)
    for k, tk in enumerate(t):
        tr = scipy.optimize.brentq(lambda x: c * (tk - x) - R(x), tk - 1.0e-6, tk, xtol=1e-20, rtol=8.9e-16)
        out[k] = R(tr)
    return out


TWO = 2.0 * math.pi


@pytest.mark.parametrize("iq,mixer", [(C.IQ_IDEAL, C.MIX_CG_TH), (C.IQ_IDEAL, C.MIX_MULT)])
def test_oscillating_target_cw_beat_phase_over_several_periods(iq, mixer):
    case = mt.laboratory_oscillation_case(phase_rad=0.8, reflection=0.7 * cmath.exp(0.9j))
    t = C.lab_t(15.0, 0.025)                                                         # 3 periods (T = 5 s), 600 samples
    cfg = em.laboratory_extended_config(case, iq=iq, mixer=mixer, chain=C.EX_CHAIN)
    r = em.simulate(cfg, t)
    z = r.z_v
    lam = C.C0 / case.carrier_hz
    # inference conditions of the record (stated, checked here): resolution 1/T_obs = 1/15 Hz << f_m = 0.2 Hz would need
    # 1/T = 0.067 Hz < 0.2 Hz; phase increment per sample 4 pi |v|max T_s / lambda << pi
    assert 4 * math.pi * case.peak_velocity_mps * 0.025 / lam < 0.01 < math.pi and 0.025 < case.max_slow_time_period_s
    R_tr = _retarded_range(case.trajectory, t, case.c)
    c0 = cmath.phase(case.spec.reflection) - C.CHAIN_PHASE - mixer.lo_phase_rad          # argGamma - Theta - theta_LO
    pred = c0 - 4.0 * math.pi * R_tr / lam                                                 # arg z, independent computation
    dev = np.angle(z * np.exp(-1j * pred))
    bound = ms.simulate(cfg.scene, t).phase_lag_error_bound_rad[0]                    # DERIVED in E3b (finite for CW)
    assert np.all(np.isfinite(bound))
    # tol = E3b lag bound + rounding of the oracle phase (4 pi R / lambda ~ 150 rad: 8 eps |phase|) + 16 eps for exp/angle
    tol = bound + 8.0 * EPS * np.abs(pred) + 16.0 * EPS
    assert np.all(np.abs(dev) <= tol), (np.max(np.abs(dev)), np.max(tol))
    # the oracle is discriminating: reception-instant phase 4 pi R(t)/lambda differs by 4 pi v delta / lambda ~ 1e-9 rad
    R_rx = case.trajectory.range(t)
    alt = c0 - 4.0 * math.pi * R_rx / lam
    assert np.max(np.abs(np.angle(z * np.exp(-1j * alt)))) > 50.0 * np.max(tol)
    # modulation depth: the peak-to-peak of the unwrapped phase = 2 beta, beta = 4 pi x_r / lambda (closed form)
    ph = np.unwrap(np.angle(z))
    assert abs((ph.max() - ph.min()) - 2.0 * case.phase_excursion_rad) < 0.02 * case.phase_excursion_rad
    # sign convention: d(arg z)/dt = -4 pi v / lambda (receding -> negative beat frequency)
    v = case.trajectory.velocity(t)
    dph = np.gradient(ph, 0.025)
    ref = -4.0 * math.pi * v / lam
    assert np.corrcoef(dph, ref)[0, 1] > 0.999
    # amplitude: |z| = g |v~| from the accepted phasor (one source of truth): |z| / |coherent phasor| = g
    np.testing.assert_allclose(np.abs(z), r.voltage_conversion * np.abs(r.coherent_rf_phasor_v), rtol=16 * EPS, atol=0)
    # review F2: the PUBLIC trajectory fields are the argument and the modulus of z. Exact (same numpy operations on the same z) ...
    assert np.array_equal(r.z_v, r.i_v + 1j * r.q_v)
    assert np.array_equal(r.phase_rad, np.angle(r.z_v)) and np.array_equal(r.magnitude_v, np.abs(r.z_v))
    assert np.max(np.abs(r.magnitude_v - np.hypot(r.i_v, r.q_v))) <= 4.0 * EPS * np.max(r.magnitude_v)      # modulus: sqrt(I^2 + Q^2), not I + Q etc.
    assert np.all(r.phase_rad > -math.pi) and np.all(r.phase_rad <= math.pi)                                   # WRAPPED to (-pi, pi] (units map)
    # ... and tied to the independent brentq oracle THROUGH the field itself (wrapped difference, same tolerance as for z): a sign error (-arg z), a
    # swapped (Q, I) or a degrees/radians slip cannot pass, the oracle phase being ~150 rad of excursion over the record
    dev_field = np.angle(np.exp(1j * (r.phase_rad - pred)))
    assert np.all(np.abs(dev_field) <= tol), (np.max(np.abs(dev_field)), np.max(tol))
    assert np.max(np.abs(np.angle(np.exp(1j * (-r.phase_rad - pred))))) > 0.1
    np.testing.assert_allclose(r.magnitude_v, r.voltage_conversion * np.abs(r.coherent_rf_phasor_v), rtol=16 * EPS, atol=0)
    # the same channel with an I/Q imbalance is NOT the ideal one (the imbalance enters the computed channels)
    r2 = em.simulate(em.laboratory_extended_config(case, iq=C.IQ_BAD, mixer=mixer, chain=C.EX_CHAIN), t)
    assert np.max(np.abs(r2.z_v - z)) > 1e-3 * np.max(np.abs(z))


def test_oscillating_scene_with_other_targets_keeps_the_oscillation_phase_in_the_sum():
    # three-target scene: the coherent sum phase differs from the single-target oracle by the other lines, but each per-target
    # row of the I/Q representation carries its OWN oracle phase
    case = mt.laboratory_oscillation_case(phase_rad=0.8, reflection=0.7 * cmath.exp(0.9j))
    t = C.lab_t(15.0, 0.025)
    cfg = em.laboratory_extended_config(case, iq=C.IQ_IDEAL, mixer=C.MIX_CG_TH, chain=C.EX_CHAIN,
                                        extra_targets=(C.MS(C.STATIC(6.0), 0.5), C.MS(C.CV(9.0, 0.05), 0.4)))
    r = em.simulate(cfg, t)
    lam = C.C0 / case.carrier_hz
    pred = cmath.phase(case.spec.reflection) - C.CHAIN_PHASE - C.MIX_CG_TH.lo_phase_rad - 4.0 * math.pi * _retarded_range(
        case.trajectory, t, case.c) / lam
    row = r.target_complex_difference_v[0]
    bound = ms.simulate(cfg.scene, t).phase_lag_error_bound_rad[0]
    assert np.all(np.abs(np.angle(row * np.exp(-1j * pred))) <= bound + 8.0 * EPS * np.abs(pred) + 16.0 * EPS)
    assert np.max(np.abs(r.z_v - row)) > 1e-3 * np.max(np.abs(row))                   # the other two targets are in the sum


# ============================================================ real channel = I channel; sign (non-)observability
@pytest.mark.parametrize("extras", ["none", "delays_leak"])
def test_real_channel_is_the_i_channel_bitwise(extras):
    t = C.lab_t(3.0, 0.025)
    kw = {} if extras == "none" else dict(delays=DEL, leakage=LEAK_NOFEED)
    for mixer in (C.MIX_CG_TH, C.MIX_MULT):
        real = em.simulate(C.cfgx(C.CW, C.OSC_SPECS, mixer=mixer, **kw), t)
        for iq in (C.IQ_IDEAL, C.IQ_BAD):
            both = em.simulate(C.cfgx(C.CW, C.OSC_SPECS, mixer=mixer, iq=iq, **kw), t)
            assert C.eq(real.signal.difference_v, both.signal.i_difference_v)          # the I branch IS the real mixer
        ideal = em.simulate(C.cfgx(C.CW, C.OSC_SPECS, mixer=mixer, iq=C.IQ_IDEAL, **kw), t)
        if extras == "none":
            assert C.eq(real.if_v, ideal.i_v)                                            # no offsets: I channel == real channel
        else:
            # the accepted I/Q combination sums the J leakage rows with np.sum (pairwise), the real one sequentially:
            # |diff| <= 2 (J + 2) eps (|targets| + sum |leakage rows|)
            J = len(LEAK_NOFEED.paths)
            scale = np.abs(real.targets_difference_v) + np.sum(np.abs(real.leakage_difference_v), axis=0)
            assert np.all(np.abs(real.if_v - ideal.i_v) <= 2.0 * (J + 2) * EPS * scale)
        assert real.signal.targets.beat_sign_observable is False


def test_sign_of_the_beat_is_not_observable_in_the_real_channel_but_is_in_iq():
    # static target: z = |z| e^{jb}. Choose theta_LO' = theta + 2b so that z' = conj z: real channel unchanged, Q flips sign.
    spec = [C.MS(C.STATIC(10.0), 0.8 * cmath.exp(0.4j), 1.0)]
    t = C.lab_t(1.0, 0.1)
    a = em.simulate(C.cfgx(C.CW, spec, mixer=C.MIX_CG_TH, iq=C.IQ_IDEAL), t)
    b0 = float(np.angle(a.z_v[0]))
    th2 = C.MIX_CG_TH.lo_phase_rad + 2.0 * b0
    assert abs(th2) <= 2 * math.pi
    import dataclasses
    mix2 = dataclasses.replace(C.MIX_CG_TH, lo_phase_rad=th2)
    b = em.simulate(C.cfgx(C.CW, spec, mixer=mix2, iq=C.IQ_IDEAL), t)
    amp = float(np.abs(a.z_v[0]))
    tol = 32.0 * EPS * amp * (1.0 + abs(b0) + abs(th2))                                # rounding of angle / exp / products
    assert np.max(np.abs(b.z_v - np.conj(a.z_v))) <= tol
    assert np.max(np.abs(b.i_v - a.i_v)) <= tol and np.max(np.abs(b.q_v + a.q_v)) <= tol
    ra = em.simulate(C.cfgx(C.CW, spec, mixer=C.MIX_CG_TH), t)
    rb = em.simulate(C.cfgx(C.CW, spec, mixer=mix2), t)
    assert np.max(np.abs(ra.if_v - rb.if_v)) <= tol                                    # real channel: conj-symmetric, unobservable
    assert np.max(np.abs(a.q_v)) > 1e-3 * amp or abs(math.sin(b0)) < 1e-3


@pytest.mark.parametrize("v", [0.5, -0.5])
def test_receding_target_has_a_negative_beat_line_in_iq_and_a_sign_free_line_in_the_real_channel(v):
    fs, T = 1000.0, 1.0
    t = np.arange(int(fs * T)) / fs
    spec = [C.MS(C.CV(10.0, v), 1.0, 1.0)]
    lam = C.C0 / C.F0
    f_expect = -2.0 * v / lam                                                           # f_D = -2 v / lambda (first order)
    z = em.simulate(C.cfgx(C.CW, spec, mixer=C.MIX_CG_TH, iq=C.IQ_IDEAL), t).z_v
    x = em.simulate(C.cfgx(C.CW, spec, mixer=C.MIX_CG_TH), t).if_v
    win = np.hanning(t.size)
    Z = scipy.fft.fftshift(scipy.fft.fft(z * win))
    f = scipy.fft.fftshift(scipy.fft.fftfreq(t.size, 1.0 / fs))
    f_iq = f[np.argmax(np.abs(Z))]
    X = np.abs(scipy.fft.rfft((x - np.mean(x)) * win))
    f_re = scipy.fft.rfftfreq(t.size, 1.0 / fs)[np.argmax(X)]
    res = 1.0 / T                                                                       # DERIVED: frequency resolution 1 / T_obs
    assert abs(f_iq - f_expect) <= res and np.sign(f_iq) == np.sign(f_expect)
    assert abs(f_re - abs(f_expect)) <= res                                            # |f| only


# ============================================================ separability of the per-target contributions
def test_per_target_contributions_sum_to_the_coherent_output_real_and_iq():
    t = np.array([0.0031, 0.0123, 0.0231, 0.5, 1.7])
    for iq in (None, C.IQ_BAD):
        for leak in (ml.LeakageConfig(), LEAK_NOFEED):
            r = em.simulate(C.cfgx(C.CW, C.OSC_SPECS, mixer=C.MIX_CG_TH, iq=iq, leakage=leak), t)
            g = r.voltage_conversion
            ref = r.targets.zero_delay_reference if iq is None else r.targets.i_branch.zero_delay_reference
            rec = np.asarray(ref.reconstruction_tolerance_v)                                 # accepted 5.1 rounding tolerance
            if iq is None:
                rows = r.target_difference_v
                coherent = r.targets_difference_v
                tol = g * rec + 8.0 * EPS * np.sum(np.abs(rows), axis=0)
                assert np.all(np.abs(np.sum(rows, axis=0) - coherent) <= tol)
                assert rows.shape == (4, t.size)
                if leak.paths:
                    lk = np.sum(r.leakage_difference_v, axis=0)
                    tot = np.asarray(r.signal.difference_v)
                    assert np.all(np.abs(coherent + lk - tot) <= 8.0 * EPS * (np.abs(coherent) + np.sum(np.abs(r.leakage_difference_v), axis=0)))
            else:
                rows = r.target_complex_difference_v
                coh = r.targets.complex_difference_v - (C.IQ_BAD.dc_offset_i_v + 1j * C.IQ_BAD.dc_offset_q_v)
                a, b = r.targets.coefficient_a, r.targets.coefficient_b
                tol = (abs(a) + abs(b)) * g * rec + 16.0 * EPS * (np.sum(np.abs(rows), axis=0) + np.abs(coh))
                assert np.all(np.abs(np.sum(rows, axis=0) - coh) <= tol)
                assert C.eq(r.target_i_difference_v, rows.real) and C.eq(r.target_q_difference_v, rows.imag)
                z_expect = np.sum(rows, axis=0) + (np.sum(r.leakage_complex_difference_v, axis=0) if leak.paths else 0.0) \
                    + (C.IQ_BAD.dc_offset_i_v + 1j * C.IQ_BAD.dc_offset_q_v)
                assert np.all(np.abs(r.z_v - z_expect) <= tol + 16.0 * EPS * (np.abs(r.z_v) + np.abs(z_expect)) + 16.0 * EPS * (
                    np.sum(np.abs(r.leakage_complex_difference_v), axis=0) if leak.paths else 0.0))


@pytest.mark.parametrize("w,model", [(C.CW, None), (C.SAW, "vco")])
def test_a_per_target_row_equals_the_single_target_scene(w, model):
    t = np.array([0.0031, 0.0123, 0.0231])
    specs = C.OSC_SPECS if w is C.CW else C.CV_SPECS
    full = em.simulate(C.cfgx(w, specs, model, mixer=C.MIX_CG_TH), t, total_output_strict=False)
    g = full.voltage_conversion
    rec = np.asarray(full.targets.zero_delay_reference.reconstruction_tolerance_v)
    for i, sp in enumerate(specs):
        one = em.simulate(C.cfgx(w, [sp], model, mixer=C.MIX_CG_TH), t, total_output_strict=False)
        tol = g * rec + 8.0 * EPS * np.abs(full.target_difference_v[i])
        ok = ~full.uncertain
        assert np.all(np.abs(full.target_difference_v[i] - one.if_v)[ok] <= tol[ok]), i


# ============================================================ delays
def test_rx_and_lo_delay_rotate_the_difference_envelope_by_the_cw_hardware_phase():
    t = np.array([0.0031, 0.0123, 0.0231, 0.5, 1.7])
    d = md.DelayConfig(3.7e-9, 1.2e-9)
    D = d.rx_delay_s - d.lo_delay_s
    for specs in (C.OSC_SPECS, C.CV_SPECS):
        for iq in (C.IQ_IDEAL, C.IQ_BAD):
            c1 = C.cfgx(C.CW, specs, mixer=C.MIX_CG_TH, iq=iq, delays=d)
            r1 = em.simulate(c1, t)
            u = np.asarray(r1.rf_instant_s)
            c0 = C.cfgx(C.CW, specs, mixer=C.MIX_CG_TH, iq=iq)
            r0 = em.simulate(c0, u)                                                          # zero delay, at the antenna-port instants
            delta = TWO * C.F0 * D                                                           # psi_rx - psi_lo of a CW (exact: 2 pi f0 D)
            e_hw = np.asarray(r1.targets.i_branch.hardware_phase_error_bound_rad if iq is not None
                              else r1.targets.hardware_phase_error_bound_rad)
            # compare the desired component a z0 of the delayed result with the rotated zero-delay one
            z1 = np.asarray(r1.targets.desired_component_v)
            z0 = np.asarray(r0.targets.desired_component_v)
            tol = (e_hw + 16.0 * EPS * (abs(delta) + 1.0)) * np.abs(z0) + 16.0 * EPS * np.abs(z0)
            assert np.all(np.abs(z1 - z0 * np.exp(-1j * delta)) <= tol), np.max(np.abs(z1 - z0 * np.exp(-1j * delta)) / tol)
            # the reported hardware phase is Delta (not wrapped): |Delta_reported - Delta_oracle| <= e_hw + rounding of the oracle
            assert np.all(np.abs(np.asarray(r1.hardware_phase_rad) - delta) <= e_hw + 16.0 * EPS * abs(delta))
            # D_i = tau_i + tau_rx - tau_lo (accepted descriptor, passed through); tau_i at the antenna-port instants
            assert np.all(np.abs(r1.differential_delay_s - r1.stage4.stage3.delays_s - D) <= 4.0 * EPS * (np.abs(
                r1.differential_delay_s) + abs(D)))


def test_equal_receiver_and_lo_delays_translate_the_record_exactly():
    t = np.array([0.0031, 0.0123, 0.0231, 0.5, 1.7])
    d = md.DelayConfig(5.0e-9, 5.0e-9)
    for iq in (None, C.IQ_BAD):
        r1 = em.simulate(C.cfgx(C.CW, C.OSC_SPECS, mixer=C.MIX_CG_TH, iq=iq, delays=d), t)
        r0 = em.simulate(C.cfgx(C.CW, C.OSC_SPECS, mixer=C.MIX_CG_TH, iq=iq), r1.rf_instant_s)
        a, b = (r1.if_v, r0.if_v) if iq is None else (r1.z_v, r0.z_v)
        assert C.eq(a, b)                                                                # Delta = 0 exactly: bitwise translation
        assert np.all(np.asarray(r1.hardware_phase_rad) == 0.0)


def test_lo_delay_alone_rotates_by_plus_2pi_f0_tau():
    t = np.array([0.0031, 0.0123, 0.0231])
    tau = 2.5e-9
    r1 = em.simulate(C.cfgx(C.CW, C.OSC_SPECS, mixer=C.MIX_CG_TH, iq=C.IQ_IDEAL, delays=md.DelayConfig(0.0, tau)), t)
    r0 = em.simulate(C.cfgx(C.CW, C.OSC_SPECS, mixer=C.MIX_CG_TH, iq=C.IQ_IDEAL), t)
    delta = -TWO * C.F0 * tau                                                           # psi_rx - psi_lo = -2 pi f0 tau_lo
    e_hw = np.asarray(r1.targets.i_branch.hardware_phase_error_bound_rad)
    tol = (e_hw + 16.0 * EPS * (abs(delta) + 1.0) + 16.0 * EPS) * np.abs(r0.z_v)
    assert np.all(np.abs(r1.z_v - r0.z_v * np.exp(-1j * delta)) <= tol)


# ============================================================ superposition of leakage / feedthrough (accepted blocks)
def _target_free(sc, chain):
    s3c = s3.Stage3Config(sc.waveform, sc.tx_config, sc.antenna_config, sc.A_in, (), sc.delay_model, sc.phase_model, sc.phi0, sc.c)
    return s4.Stage4Config(stage3=s3c, antenna=C.rx_ant(), chain=chain)


@pytest.mark.parametrize("specs,w,model", [(C.OSC_SPECS, C.CW, None), (C.CV_SPECS, C.CW, None), (C.CV_SPECS, C.SAW, "vco")])
@pytest.mark.parametrize("iq", [None, C.IQ_BAD])
def test_leakage_and_feedthrough_superpose_on_the_targets(specs, w, model, iq):
    """total(targets + leakage) = total(targets) + total(target-free leakage) + [rf feedthrough of the targets]: the mixer is
    LINEAR in the RF voltage. The target-free part is the ACCEPTED mixer_leakage entry on a Stage 4 configuration without targets.
    Tolerance (DERIVED): both sides sum the SAME float terms (the leakage terms depend on delays / LO only) in different
    order: |full - recombined| <= 4 (J + F + 4) eps (|A| + |B| + |C| + |full|) (each sum of n terms has relative error
    <= (n - 1) eps of the sum of magnitudes; the recombination adds three more)."""
    t = np.array([0.0031, 0.0123, 0.0231, 0.5]) if w is C.CW else np.array([0.0031, 0.0123, 0.0231])
    mixer = C.MIX_MULT
    sc = C.scene(w, specs, model)
    kw = dict(total_output_strict=False)

    def run(leak, iq_cfg=iq):
        return em.simulate(em.ExtendedMixerConfig(sc, C.rx_ant(), mixer, chain=C.EX_CHAIN, iq=iq_cfg, delays=DEL, leakage=leak), t, **kw)

    full = run(LEAK)
    A = run(ml.LeakageConfig())
    rf_only = ml.LeakageConfig(feedthrough=(LEAK.feedthrough[1],))
    Cc = run(rf_only)
    tf = _target_free(sc, C.EX_CHAIN)
    iq_nooff = None if iq is None else iqm.IQConfig(iq.gain_error, iq.phase_error_rad)
    if iq is None:
        B = ml.mix_real_leakage(tf, t, mixer, DEL, LEAK, **kw)
    else:
        B = ml.mix_iq_leakage(tf, t, mixer, iq_nooff, DEL, LEAK, **kw)
    ok = ~np.asarray(full.uncertain)
    J, F = len(LEAK.paths), len(LEAK.feedthrough)
    fac = 4.0 * (J + F + 4) * EPS
    if iq is None:
        for name in ("total_v", "difference_v"):
            a, b, c_, f = (np.asarray(getattr(getattr(x, "signal", x), name)) for x in (A, B, Cc, full))
            comb = a + b + (c_ - a) if name == "total_v" else a + b
            tol = fac * (np.abs(a) + np.abs(b) + np.abs(c_) + np.abs(f))
            fin = ok & np.isfinite(f) & np.isfinite(comb)
            assert fin.any()
            assert np.all(np.abs(f - comb)[fin] <= tol[fin]), name
    else:
        for name in ("i_total_v", "q_total_v", "complex_difference_v"):
            a, b, c_, f = (np.asarray(getattr(x.signal if hasattr(x, "signal") else x, name)) for x in (A, B, Cc, full))
            comb = a + b + (c_ - a) if name.endswith("total_v") else a + b
            tol = fac * (np.abs(a) + np.abs(b) + np.abs(c_) + np.abs(f))
            fin = ok & np.isfinite(f) & np.isfinite(comb)
            assert fin.any()
            assert np.all(np.abs(f - comb)[fin] <= tol[fin]), name


def test_the_leakage_part_is_independent_of_the_target_scene():
    # the leakage difference terms (accepted per-path fields) are identical for any scene: only the targets change
    t = np.array([0.0031, 0.0123, 0.0231])
    kw = dict(total_output_strict=False)                                            # feedthrough is RF-scale: needs the sum guard off
    a = em.simulate(C.cfgx(C.CW, C.OSC_SPECS, mixer=C.MIX_MULT, delays=DEL, leakage=LEAK), t, **kw)
    b = em.simulate(C.cfgx(C.CW, C.CV_SPECS, mixer=C.MIX_MULT, delays=DEL, leakage=LEAK), t, **kw)
    assert C.eq(a.leakage_difference_v, b.leakage_difference_v) and a.leakage_names == b.leakage_names == ("leak0", "leak1")
    assert np.all(np.isfinite(a.feedthrough_v))
    assert C.eq(a.feedthrough_v[0], b.feedthrough_v[0]) and not C.eq(a.feedthrough_v[1], b.feedthrough_v[1])   # 'lo' vs 'rf' (targets)
    assert a.feedthrough_names == ("feed0", "feed1")


# ============================================================ the complete output: direct product oracle
def test_complete_output_equals_the_direct_product_of_the_rf_voltage_and_the_lo():
    """v_IF = 2 g v_RF(t) cos(phi_TX + theta) for rho = 1 (product identity, record 5.1): v_RF = Re{v~ e^{j phi}} with the
    accepted coherent phasor v~, phi = 2 pi f0 t + theta_TX (CW; the TX phase of the example transmitter), computed here
    independently. Tolerance DERIVED: each cos argument carries <= 4 eps (|arg| + 1) of rounding (arg ~ 50 rad), the amplitude
    2 g |v~|: |err| <= 2 g |v~| (2 * 4 eps (|phi| + |theta| + 2) + 8 eps)."""
    t = np.arange(64) * 5.0e-11
    th = C.MIX_CG_TH.lo_phase_rad
    for specs in (C.OSC_SPECS, C.CV_SPECS):
        r = em.simulate(C.cfgx(C.CW, specs, mixer=C.MIX_CG_TH, output="total"), t)
        assert r.total_output_evaluated
        phi = TWO * C.F0 * t + C.TXC.phase_rad
        v = r.coherent_rf_phasor_v
        v_rf = (v * np.exp(1j * phi)).real
        direct = 2.0 * r.voltage_conversion * v_rf * np.cos(phi + th)
        tol = 2.0 * r.voltage_conversion * np.abs(v) * (8.0 * EPS * (np.abs(phi) + abs(th) + 2.0) + 8.0 * EPS)
        assert np.all(np.abs(r.if_v - direct) <= tol), np.max(np.abs(r.if_v - direct) / tol)
        # and it is difference + sum of the accepted decomposition
        assert np.all(np.abs(r.if_v - (r.signal.difference_v + r.signal.sum_v)) <= 4 * EPS * (np.abs(r.signal.difference_v) + np.abs(
            r.signal.sum_v) + np.abs(r.if_v)))
        assert np.max(np.abs(r.signal.sum_v)) > 0.1 * np.max(np.abs(r.signal.difference_v))      # the sum term is really there
