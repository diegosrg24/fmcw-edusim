"""E5 -- E4 seeded noise realizations mixed to the IF through the accepted conversion. SYNTHETIC.

Oracles (independent of fmcwsim/ext_mixer.py): the ACCEPTED Stage 5.5 statistics (mixer_noise.mixer_noise_real / mixer_noise_iq
with the accepted Stage 4 bridge rf_noise_from_stage4) for the second-order statistics; closed forms from the accepted
Stage 4 outputs (E|I|^2 = g^2 R_M N_out); scipy.signal.hilbert / scipy.fft for the analytic signal and the periodograms;
scipy.stats (Student, gamma, normal) for the DERIVED statistical intervals; the product 2 g n cos(psi) with the phase
2 pi f0 t + phi_TX written independently.

TOLERANCES. Exact relations: rounding bounds written in each test. Statistics: the draws are Gaussian and their
second-order statistics are exact (E4 record D1-D5):
  * the mean over K independent seeds of a per-seed statistic is inside the Student interval of level alpha (alpha = 1e-6 per
    test: 1e-6 probability of a false alarm), no tuning;
  * the average of K x n_bins periodogram bins divided by the predicted PSD is the mean of M iid Exp(1) variables (each bin of
    the real IF channel is a complex Gaussian: a sum of two independent circular bins), i.e. Gamma(M) / M: exact quantiles;
  * the mean over K seeds of a sample of the channel is N(0, sigma^2 / K): normal quantile with a Bonferroni correction.
"""
import cmath
import dataclasses
import math

import numpy as np
import pytest
import scipy.fft
import scipy.signal
from scipy import stats

import test_ext_e5_common as C
from fmcwsim import ext_mixer as em
from fmcwsim import iq as iqm
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_noise as mn
from fmcwsim import rx_noise_time as rtn
from fmcwsim import waveform as wf

EPS = C.EPS
ALPHA = 1.0e-6
FS, N = 4000.0, 4096                      # envelope records: df = 0.977 Hz, 1 kHz band = 1024 bins
SPEC_OSC = [C.MS(C.OSC(10.0, 0.02, 0.2, 0.4), 0.7 * cmath.exp(1j), 2.0)]


# ------------------------------------------------------------------------------------------------ statistics helpers
def mean_ci(x, alpha=ALPHA):
    x = np.asarray(x, dtype=float)
    h = stats.t.ppf(1.0 - alpha / 2.0, x.size - 1) * x.std(ddof=1) / math.sqrt(x.size)
    return x.mean() - h, x.mean() + h


def inside(x, pred, alpha=ALPHA):
    lo, hi = mean_ci(x, alpha)
    return lo <= pred <= hi


def psd_onesided(x, fs):
    """One-sided periodogram density [V^2/Hz] at the bins 1 .. n/2 - 1 and the bin frequencies."""
    n = x.size
    X = scipy.fft.rfft(x)
    f = scipy.fft.rfftfreq(n, 1.0 / fs)
    return f[1:n // 2], 2.0 * np.abs(X[1:n // 2]) ** 2 / (fs * n)


def exp_ratio_ok(P, S, alpha=ALPHA):
    """mean of P/S over M bins is Gamma(M, 1)/M under H0 (each bin ~ S Exp(1)): True if inside the exact two-sided interval."""
    r = np.asarray(P, dtype=float) / np.asarray(S, dtype=float)
    M = r.size
    lo, hi = stats.gamma.ppf(alpha / 2.0, M) / M, stats.gamma.ppf(1.0 - alpha / 2.0, M) / M
    return lo <= r.mean() <= hi, r.mean(), (lo, hi)


def env_cfg(seed, *, w=C.CW, bw=1000.0, fc=C.F0, specs=SPEC_OSC, mixer=C.MIX_CG_TH, iq=None, delays=None, f_ref=None,
            declared=(), budget=True, **nkw):
    ni = em.NoiseInsertion("envelope", seed, stage4_budget=budget, declared=declared, f_ref_hz=f_ref, **nkw)
    return C.cfgx(w, specs, mixer=mixer, iq=iq, delays=delays, stage4_noise=C.noise_cfg(bw, fc=fc) if (budget or nkw.get(
        "allow_unrealized_stage4_noise")) else None, noise=ni)


def run_seeds(make, t, seeds, **kw):
    return [em.simulate(make(s), t, **kw) for s in seeds]


def stage4_prediction(r):
    """(g, R_M, sigma^2 = R_M N_out): variance of the receiver-output noise voltage from the accepted Stage 4 outputs."""
    return r.voltage_conversion, r.stage4.output_impedance_ohm, r.stage4.output_noise_power_w * r.stage4.output_impedance_ohm


# ================================================================================================ envelope mode
T_ENV = C.uniform_t(N, FS)
SEEDS = list(range(100, 148))                                                 # K = 48


@pytest.fixture(scope="module")
def runs_real():
    return run_seeds(lambda s: env_cfg(s), T_ENV, SEEDS)


def test_envelope_noise_variance_equals_g2_RM_Nout_and_stage55(runs_real):
    r0 = runs_real[0]
    g, R_M, sig2 = stage4_prediction(r0)
    pred = g * g * sig2                                                         # E[I^2] = g^2 R_M N_out (closed form)
    spec = mn.rf_noise_from_stage4(r0.stage4)                                   # the ACCEPTED Stage 4 bridge
    res = mn.mixer_noise_real(C.MIX_CG_TH, C.CW, R_M, mn.MixerNoiseConfig(rf_noise=spec), (), ((0.0, C.F0),))
    assert res.converted_evaluated and res.band_variance_v2[0] == pytest.approx(pred, rel=1e-12)
    assert r0.noise_expected_difference_variance_v2[0] == pytest.approx(pred, rel=1e-12)
    s = np.array([np.mean(r.if_noise_v ** 2) for r in runs_real])
    assert inside(s, pred), (mean_ci(s), pred)
    assert np.allclose(s, np.array([r.noise_sample_variance_v2[0] for r in runs_real]), rtol=1e-12)
    # mean of the envelope channel: the sample mean of one record is g Re{e^{jA} Z0}, Z0 the DC bin of the envelope, a circular
    # Gaussian of variance s0 df (E4 D1: bin weight = df): the mean over K seeds is N(0, g^2 s0 df / K) exactly
    m = np.mean([np.mean(r.if_noise_v) for r in runs_real])
    assert abs(m) <= stats.norm.isf(ALPHA / 2.0) * g * math.sqrt(spec.voltage_density_v2_hz * (FS / N) / len(runs_real))


def test_envelope_noise_psd_matches_stage55_and_is_exactly_band_limited(runs_real):
    r0 = runs_real[0]
    g, R_M, _ = stage4_prediction(r0)
    spec = mn.rf_noise_from_stage4(r0.stage4)
    P = np.array([psd_onesided(r.if_noise_v, FS)[1] for r in runs_real])
    f = psd_onesided(runs_real[0].if_noise_v, FS)[0]
    sel = (f >= 20.0) & (f <= 480.0)                                            # inside +-B/2 = 500 Hz, away from the edge
    S = mn.mixer_noise_real(C.MIX_CG_TH, C.CW, R_M, mn.MixerNoiseConfig(rf_noise=spec), f[sel]).psd_v2_hz
    assert np.allclose(S, 2.0 * g * g * spec.voltage_density_v2_hz, rtol=1e-12)    # two sidebands fold: 2 g^2 s0
    ok, ratio, ci = exp_ratio_ok(P[:, sel], S[None, :])
    assert ok, (ratio, ci)
    # exact band limitation: the out-of-band fraction of the variance is rounding only. DERIVED: the envelope phase argument is
    # formed WITHOUT absolute RF phases (|arg| <= Phi), so the relative rounding amplitude is <= 64 eps Phi
    out = f > 520.0
    Phi = 2.0 * math.pi * 1000.0 * T_ENV[-1] + 10.0
    frac = np.mean(np.sum(P[:, out], axis=1)) / np.mean(np.sum(P[:, sel | (f <= 520.0)], axis=1))
    assert frac <= (64.0 * EPS * Phi) ** 2


def test_envelope_noise_with_the_band_centre_off_the_lo_folds_correctly():
    seeds = list(range(200, 232))
    t = T_ENV
    runs = run_seeds(lambda s: env_cfg(s, fc=C.F0 + 300.0), t, seeds)                # band f0 - 200 .. f0 + 800
    r0 = runs[0]
    g, R_M, _ = stage4_prediction(r0)
    spec = mn.rf_noise_from_stage4(r0.stage4)
    assert (spec.f_low_hz, spec.f_high_hz) == pytest.approx((C.F0 - 200.0, C.F0 + 800.0))
    P = np.array([psd_onesided(r.if_noise_v, FS)[1] for r in runs])
    f = psd_onesided(runs[0].if_noise_v, FS)[0]
    sel = (f >= 20.0) & (f <= 780.0) & (np.abs(f - 200.0) > 10.0)
    S = mn.mixer_noise_real(C.MIX_CG_TH, C.CW, R_M, mn.MixerNoiseConfig(rf_noise=spec), f[sel]).psd_v2_hz
    s0 = spec.voltage_density_v2_hz
    assert set(np.round(S / (g * g * s0), 9)) == {1.0, 2.0}                       # lower + upper sideband below 200 Hz, upper only above
    ok, ratio, ci = exp_ratio_ok(P[:, sel], S[None, :])
    assert ok, (ratio, ci)


def test_envelope_law_closed_form_with_lo_delay_theta_and_phi_tx():
    """I = g Re{z e^{j(-phi_TX0 - theta + 2 pi f0 tau_lo)}} for f_ref = f0 (closed form written here from the TX phase of the
    CONFIG; z is the E4 realization kept in the result). Tolerance: g |z| (e_lo + 32 eps (|arg| + 1)) with the accepted
    fixed-delay bound e_lo (CW: 4 eps 2 pi f0 D + 2 pi f0 2 eps D + off0)."""
    tau = 1.1e-9
    th = C.MIX_CG_TH.lo_phase_rad
    for iq in (None, C.IQ_BAD):
        r = em.simulate(env_cfg(7, iq=iq, delays=md.DelayConfig(3.0e-9, tau)), T_ENV)
        z = r.noise_contributions[0].realization.samples_envelope_v
        g = r.voltage_conversion
        arg_i = -C.TXC.phase_rad - th + 2.0 * math.pi * C.F0 * tau
        e_lo = 4.0 * EPS * 2.0 * math.pi * C.F0 * tau + 2.0 * math.pi * C.F0 * 2.0 * EPS * tau + 4.0 * EPS * (0.0 + C.TXC.phase_rad)
        tol = g * np.abs(z) * (e_lo + 32.0 * EPS * (abs(arg_i) + 1.0))
        i_ref = g * np.real(z * np.exp(1j * arg_i))
        if iq is None:
            assert np.all(np.abs(r.if_noise_v - i_ref) <= tol)
        else:
            assert np.all(np.abs(r.i_noise_v - i_ref) <= tol)
            thq, k = r.q_lo_phase_rad, 1.0 + r.gain_error
            assert abs(thq - (th + math.pi / 2 + C.IQ_BAD.phase_error_rad)) <= 4 * EPS * 8                # accepted theta_Q
            arg_q = -C.TXC.phase_rad - thq + 2.0 * math.pi * C.F0 * tau
            q_ref = k * g * np.real(z * np.exp(1j * arg_q))
            assert np.all(np.abs(r.q_noise_v - q_ref) <= (1.0 + abs(k)) * tol)
            # the pair is the widely-linear image of the same envelope: z_IF = a z0 + b conj z0 (accepted a, b)
            a, b = iqm.iq_coefficients(C.IQ_BAD.gain_error, C.IQ_BAD.phase_error_rad)[:2]
            z0 = g * z * cmath.exp(1j * (-C.TXC.phase_rad - th + 2.0 * math.pi * C.F0 * tau))
            zz = r.i_noise_v + 1j * r.q_noise_v
            assert np.all(np.abs(zz - (a * z0 + b * np.conj(z0))) <= 8.0 * tol + 16.0 * EPS * np.abs(z0))


def test_envelope_iq_statistics_match_stage55_iq():
    seeds = list(range(300, 364))
    runs = run_seeds(lambda s: env_cfg(s, iq=C.IQ_BAD), T_ENV, seeds)
    r0 = runs[0]
    g, R_M, sig2 = stage4_prediction(r0)
    spec = mn.rf_noise_from_stage4(r0.stage4)
    res = mn.mixer_noise_iq(C.MIX_CG_TH, C.IQ_BAD, C.CW, R_M, mn.MixerNoiseConfig(rf_noise=spec), (), ((0.0, C.F0),))
    vI, vQ, cov = res.band_variance_i_v2[0], res.band_variance_q_v2[0], res.band_covariance_iq_v2[0]
    e = C.IQ_BAD.gain_error
    assert vI == pytest.approx(g * g * sig2, rel=1e-12) and vQ == pytest.approx((1 + e) ** 2 * g * g * sig2, rel=1e-12)
    assert cov == pytest.approx(-(1 + e) * math.sin(C.IQ_BAD.phase_error_rad) * g * g * sig2, rel=1e-12) and cov != 0.0
    assert np.allclose(r0.noise_expected_difference_variance_v2, [vI, vQ], rtol=1e-12)
    assert r0.noise_expected_iq_covariance_v2 == pytest.approx(cov, rel=1e-12)
    sI = np.array([np.mean(r.i_noise_v ** 2) for r in runs])
    sQ = np.array([np.mean(r.q_noise_v ** 2) for r in runs])
    sC = np.array([np.mean(r.i_noise_v * r.q_noise_v) for r in runs])
    assert inside(sI, vI) and inside(sQ, vQ) and inside(sC, cov), (mean_ci(sI), vI, mean_ci(sQ), vQ, mean_ci(sC), cov)
    rho = np.array([np.corrcoef(r.i_noise_v, r.q_noise_v)[0, 1] for r in runs])
    assert inside(rho, res.band_correlation_iq[0])
    # z = I + jQ noise statistics: S_z, C_z through the accepted a, b: E|z|^2 = 2 g^2 sig2 (|a|^2 + |b|^2)... band value of 5.5
    a, b = res.a, res.b
    ez2 = np.array([np.mean(np.abs(r.z_noise_v) ** 2) for r in runs])
    assert inside(ez2, vI + vQ)                                                   # E|z|^2 = Var(I) + Var(Q)
    assert vI + vQ == pytest.approx(2.0 * g * g * sig2 * (abs(a) ** 2 + abs(b) ** 2), rel=1e-12)


def test_noise_free_part_is_seed_independent_and_the_mean_over_seeds_recovers_it():
    t = C.uniform_t(1024, FS)
    seeds = list(range(400, 500))
    runs = run_seeds(lambda s: env_cfg(s, iq=C.IQ_BAD, specs=SPEC_OSC), t, seeds)
    r0 = runs[0]
    assert all(C.eq(r.z_signal_v, r0.z_signal_v) and C.eq(r.signal.complex_difference_v, r0.signal.complex_difference_v) for r in runs)
    # signal + noise is the float sum of the two parts, exactly
    assert all(C.eq(r.i_v, r.i_signal_v + r.i_noise_v) and C.eq(r.q_v, r.q_signal_v + r.q_noise_v) for r in runs)
    vI, vQ = r0.noise_expected_difference_variance_v2
    K = len(runs)
    zcrit = stats.norm.isf(ALPHA / (2.0 * 2.0 * t.size))                           # Bonferroni over 2 n samples (I and Q)
    mi = np.mean([r.i_v for r in runs], axis=0)
    mq = np.mean([r.q_v for r in runs], axis=0)
    assert np.all(np.abs(mi - r0.i_signal_v) <= zcrit * math.sqrt(vI / K))      # each sample of the noise is N(0, vI) exactly (E4 D1)
    assert np.all(np.abs(mq - r0.q_signal_v) <= zcrit * math.sqrt(vQ / K))
    # and the noise is not negligible against the tolerance (the test discriminates): the single-draw deviation is ~ sigma
    assert np.mean(np.abs(runs[0].i_v - r0.i_signal_v)) > 0.2 * math.sqrt(vI)
    assert math.sqrt(vI) < 0.05 * np.max(np.abs(r0.i_signal_v))                       # example SNR is high: the signal is visible


def test_same_seed_is_bitwise_reproducible_other_seed_differs_and_sources_use_independent_streams():
    t = C.uniform_t(1024, FS)
    a = em.simulate(env_cfg(11), t)
    b = em.simulate(env_cfg(11), t)
    c = em.simulate(env_cfg(12), t)
    assert C.eq(a.if_noise_v, b.if_noise_v) and not C.eq(a.if_noise_v, c.if_noise_v)
    assert a.noise_seed == 11 and a.noise_mode == "envelope"
    rn_ = a.noise_contributions[0].realization
    assert rn_.seed == 11 and rn_.stream == rtn.stream_key(rtn.PHYSICAL_STAGE4_THERMAL) and rn_.numpy_version == np.__version__
    # adding a declared (independent) source does not change the draw of the Stage 4 source (E4: stream per physical source)
    spec = mn.RFNoiseSpectrum(2.0e-21, C.F0 - 300.0, C.F0 + 300.0, 50.0)
    d = em.simulate(env_cfg(11, declared=(em.DeclaredRFNoise("blocker", "interferer_1", spec),)), t)
    assert [x.source_id for x in d.noise_contributions] == ["stage4_thermal@receiver_output", "blocker"]
    assert C.eq(d.noise_contributions[0].difference_i_v, a.noise_contributions[0].difference_i_v)
    assert not C.eq(d.noise_contributions[1].difference_i_v, d.noise_contributions[0].difference_i_v)
    assert C.eq(d.if_noise_v, d.noise_contributions[0].difference_i_v + d.noise_contributions[1].difference_i_v)


def test_realization_sits_at_the_documented_insertion_point_and_the_budget_is_counted_once():
    t = C.uniform_t(1024, FS)
    r = em.simulate(env_cfg(5), t)
    re_ = r.noise_contributions[0].realization
    b = r.stage4.matched_source_noise_budget
    assert re_.plane == "receiver_output" and re_.psd.impedance_ohm == r.stage4.output_impedance_ohm
    assert re_.psd.density_v2_hz == pytest.approx(b.output_noise_psd_w_hz * r.stage4.output_impedance_ohm, rel=1e-12)
    assert (re_.psd.f_low_hz, re_.psd.f_high_hz) == pytest.approx((C.F0 - 500.0, C.F0 + 500.0))
    assert len(r.noise_contributions) == 1 and r.noise_contributions[0].physical_source == rtn.PHYSICAL_STAGE4_THERMAL
    # two independent physical sources add their variances; the Stage 4 budget is realized ONCE
    seeds = list(range(600, 640))
    spec = mn.RFNoiseSpectrum(2.0e-21, C.F0 - 300.0, C.F0 + 300.0, 50.0)
    runs = run_seeds(lambda s: env_cfg(s, declared=(em.DeclaredRFNoise("blocker", "interferer_1", spec),)), C.uniform_t(N, FS), seeds)
    g, R_M, sig2 = stage4_prediction(runs[0])
    pred = g * g * (sig2 + spec.voltage_density_v2_hz * 600.0)
    s = np.array([np.mean(x.if_noise_v ** 2) for x in runs])
    assert inside(s, pred) and not inside(s, g * g * (2.0 * sig2 + spec.voltage_density_v2_hz * 600.0))
    assert runs[0].noise_expected_difference_variance_v2[0] == pytest.approx(pred, rel=1e-12)
    # N3 escape: the Stage 4 budget set aside on purpose -> only the declared source is realized
    only = [em.simulate(C.cfgx(C.CW, SPEC_OSC, mixer=C.MIX_CG_TH, stage4_noise=C.noise_cfg(1000.0), noise=em.NoiseInsertion(
        "envelope", s, declared=(em.DeclaredRFNoise("blocker", "interferer_1", spec),), allow_unrealized_stage4_noise=True)),
        C.uniform_t(N, FS)) for s in seeds[:16]]
    s2 = np.array([np.mean(x.if_noise_v ** 2) for x in only])
    assert inside(s2, g * g * spec.voltage_density_v2_hz * 600.0) and len(only[0].noise_contributions) == 1


# ================================================================================================ additive mixer noise
def test_additive_noise_matches_stage55_up_to_the_empty_dc_bin_and_the_requested_io_correlation():
    seeds = list(range(700, 764))
    eI, eQ, c, fadd = 4.0e-13, 1.0e-12, 0.5, 1000.0
    t = C.uniform_t(N, FS)
    df = FS / N
    mk = lambda s: C.cfgx(C.CW, SPEC_OSC, mixer=C.MIX_CG_TH, iq=C.IQ_BAD, noise=em.NoiseInsertion(
        "envelope", s, additive_density_v2_hz=eI, additive_density_q_v2_hz=eQ, additive_band_hz=fadd, additive_iq_correlation=c))
    runs = [em.simulate(mk(s), t) for s in seeds]
    r0 = runs[0]
    R_M = r0.stage4.output_impedance_ohm
    ncfg = mn.MixerNoiseConfig(additive_density_v2_hz=eI, additive_density_q_v2_hz=eQ, additive_band_hz=fadd, additive_iq_correlation=c)
    res = mn.mixer_noise_iq(C.MIX_CG_TH, C.IQ_BAD, C.CW, R_M, ncfg, (), ((0.0, fadd),))
    vI5, vQ5, cov5 = res.band_variance_i_v2[0], res.band_variance_q_v2[0], res.band_covariance_iq_v2[0]
    assert vI5 == pytest.approx(eI * fadd, rel=1e-12) and cov5 == pytest.approx(c * math.sqrt(eI * eQ) * fadd, rel=1e-12)
    # E4 realizes [df/2, f_add]: the DC bin is empty, a variance deficit e^2 df/2 (exact, aligned band edge here)
    vI, vQ, cov = eI * (fadd - df / 2), eQ * (fadd - df / 2), c * math.sqrt(eI * eQ) * (fadd - df / 2)
    assert (vI5 - vI) == pytest.approx(eI * df / 2, rel=1e-9)
    assert np.allclose(r0.noise_expected_difference_variance_v2, [vI5, vQ5], rtol=1e-12)           # the 5.5 value is reported
    # review F3: the ADDITIVE zero-lag I/Q covariance of the prediction field is the accepted 5.5 value c sqrt(eI eQ) f_add (additive-only scene)
    assert r0.noise_expected_iq_covariance_v2 == pytest.approx(cov5, rel=1e-12) and r0.noise_expected_iq_covariance_v2 > 0.0
    sI = np.array([np.mean(r.i_noise_v ** 2) for r in runs])
    sQ = np.array([np.mean(r.q_noise_v ** 2) for r in runs])
    sC = np.array([np.mean(r.i_noise_v * r.q_noise_v) for r in runs])
    assert inside(sI, vI) and inside(sQ, vQ) and inside(sC, cov), (mean_ci(sI), vI, mean_ci(sQ), vQ, mean_ci(sC), cov)
    rho = np.array([np.corrcoef(r.i_noise_v, r.q_noise_v)[0, 1] for r in runs])
    assert inside(rho, c)
    # unequal densities: the correlation construction Q = c sqrt(eQ/eI) X_I + sqrt(1 - c^2) X_Q' is what makes rho = c
    assert all(x.noise_contributions[0].kind == "additive_if" and x.noise_contributions[0].extra_realizations for x in runs[:2])
    # real mixer: one branch, density eI; ONE E4 real draw: its sample power is within 6 standard errors of the model (E4 D2)
    r1 = em.simulate(C.cfgx(C.CW, SPEC_OSC, mixer=C.MIX_CG_TH, noise=em.NoiseInsertion(
        "envelope", 1, additive_density_v2_hz=eI, additive_band_hz=fadd)), t)
    se = r1.noise_contributions[0].realization.sample_power_relative_se
    assert r1.if_noise_v.shape == t.shape and r1.i_noise_v is None
    assert abs(np.mean(r1.if_noise_v ** 2) / vI - 1.0) <= 6.0 * se


def test_expected_iq_prediction_of_rf_plus_additive_noise_is_the_sum_of_the_two_accepted_55_results():
    """Review F3. Independent physical sources (Stage 4 budget realized at RF and additive mixer noise) add in variance AND in zero-lag I/Q covariance:
    the prediction fields equal band_variance / band_covariance of the ACCEPTED mixer_noise_iq for each source, summed (never one of them alone; the
    covariance of the additive source, correlation c > 0, and of the RF source through the I/Q imbalance, < 0, have different signs here, so dropping
    either term changes the sum by more than the relative tolerance)."""
    eI, eQ, c, fadd = 4.0e-18, 1.0e-17, 0.5, 1000.0      # densities chosen so that the additive and the RF terms are of the same order (~ 1e-15 V^2)
    r0 = em.simulate(env_cfg(5, iq=C.IQ_BAD, additive_density_v2_hz=eI, additive_density_q_v2_hz=eQ, additive_band_hz=fadd,
                             additive_iq_correlation=c), T_ENV)
    R_M = r0.stage4.output_impedance_ohm
    rf = mn.mixer_noise_iq(C.MIX_CG_TH, C.IQ_BAD, C.CW, R_M, mn.MixerNoiseConfig(rf_noise=mn.rf_noise_from_stage4(r0.stage4)), (), ((0.0, C.F0),))
    ad = mn.mixer_noise_iq(C.MIX_CG_TH, C.IQ_BAD, C.CW, R_M, mn.MixerNoiseConfig(
        additive_density_v2_hz=eI, additive_density_q_v2_hz=eQ, additive_band_hz=fadd, additive_iq_correlation=c), (), ((0.0, fadd),))
    cov_rf, cov_ad = rf.band_covariance_iq_v2[0], ad.band_covariance_iq_v2[0]
    assert cov_rf < 0.0 < cov_ad                                                         # opposite signs: no accidental cancellation of a dropped term
    assert r0.noise_expected_iq_covariance_v2 == pytest.approx(cov_rf + cov_ad, rel=1e-12)
    assert np.allclose(r0.noise_expected_difference_variance_v2,
                       [rf.band_variance_i_v2[0] + ad.band_variance_i_v2[0], rf.band_variance_q_v2[0] + ad.band_variance_q_v2[0]], rtol=1e-12, atol=0.0)
    tot = r0.noise_expected_iq_covariance_v2                                             # each term is material: dropping either moves the sum by > 30 %
    assert abs(tot - cov_rf) > 0.3 * abs(tot) and abs(tot - cov_ad) > 0.3 * abs(tot)


def test_stage4_budget_and_additive_noise_are_independent_physical_sources():
    t = C.uniform_t(N, FS)
    seeds = list(range(800, 832))
    eI, fadd = 4.0e-13, 1000.0
    runs = [em.simulate(env_cfg(s, additive_density_v2_hz=eI, additive_band_hz=fadd), t) for s in seeds]
    g, R_M, sig2 = stage4_prediction(runs[0])
    pred = g * g * sig2 + eI * fadd
    s = np.array([np.mean(r.if_noise_v ** 2) for r in runs])
    assert inside(s, pred - eI * (FS / N) / 2) and len(runs[0].noise_contributions) == 2
    assert [x.kind for x in runs[0].noise_contributions] == ["rf_converted", "additive_if"]
    assert runs[0].noise_expected_difference_variance_v2[0] == pytest.approx(pred, rel=1e-12)


# ================================================================================================ RF-rate mode (scaled scene)
F1, FS1, N1 = 1.0e6, 8.0e6, 2 ** 15                           # f0 / df = 4096 (on the DFT grid); fs > 2 (f_hi + f0)
CW1 = wf.CWWaveform(F1)
T_RF = C.uniform_t(N1, FS1)


def rf_cfg(seed, *, iq=None, mixer=C.MIX_MULT, w=CW1, fc=F1, bw=4.0e4, f_ant=F1, model=None, output="difference", delays=None):
    sc = C.scene(w, [C.MS(C.STATIC(30.0), 1.0, 1.0)], model)
    return em.ExtendedMixerConfig(sc, C.rx_ant(f_ref=f_ant), mixer, chain=C.EX_CHAIN, stage4_noise=C.noise_cfg(bw, fc=fc),
                                  noise=em.NoiseInsertion("rf", seed, stage4_budget=True), iq=iq, output=output, delays=delays)


def lo_phase_independent(t, theta, tau=0.0):
    """phi_TX(t - tau) + theta of a CW, from the CONFIG alone: 2 pi f0 (t - tau) + theta_TX + theta."""
    return 2.0 * math.pi * F1 * (np.asarray(t) - tau) + C.TXC.phase_rad + theta


@pytest.mark.parametrize("iq", [None, C.IQ_BAD])
def test_rf_rate_difference_plus_sum_is_the_direct_product_2_g_n_cos_psi(iq):
    """For rho = 1: v = 2 g n(t) cos(psi(t)) (record 5.1 (2.3)-(2.6)); n is the E4 waveform kept in the result. Tolerance
    DERIVED: the analytic signal reproduces n to 4 eps log2(N) |n|_max, each cos argument carries 4 eps (|psi| + 1)."""
    r = em.simulate(rf_cfg(3, iq=iq, delays=md.DelayConfig(0.0, 3.0e-7), output="total"), T_RF)
    assert r.noise_sum_evaluated is True and r.output == "total"
    x = r.noise_contributions[0]
    n = x.realization.samples_v
    g = r.voltage_conversion
    psi = lo_phase_independent(T_RF, C.MIX_MULT.lo_phase_rad, 3.0e-7)
    tolf = 16.0 * EPS * g * np.max(np.abs(n)) * (np.max(np.abs(psi)) + 2.0 + math.log2(N1))
    ref_i = 2.0 * g * n * np.cos(psi)
    got_i = x.difference_i_v + x.sum_i_v
    assert np.max(np.abs(got_i - ref_i)) <= tolf
    assert C.eq(r.i_noise_v if iq is not None else r.if_noise_v, got_i)
    if iq is not None:
        thq = r.q_lo_phase_rad
        k = 1.0 + r.gain_error
        psiq = lo_phase_independent(T_RF, thq, 3.0e-7)
        ref_q = 2.0 * k * g * n * np.cos(psiq)
        assert np.max(np.abs(x.difference_q_v + x.sum_q_v - ref_q)) <= (1.0 + k) * tolf + tolf * 8
        assert C.eq(r.q_noise_v, x.difference_q_v + x.sum_q_v)
    # difference and sum parts are distinct, non-trivial and the sum is 2 f0 up (its spectrum is at 2 f0)
    f, Pd = psd_onesided(x.difference_i_v, FS1)
    _, Ps = psd_onesided(x.sum_i_v, FS1)
    assert f[np.argmax(Ps)] > 1.9e6 and f[np.argmax(Pd)] < 2.1e4
    assert np.sum(Pd[f > 2.1e4]) < 1e-18 * np.sum(Pd) and np.sum(Ps[f < 1.97e6]) < 1e-18 * np.sum(Ps)


def test_rf_rate_statistics_match_stage55_in_both_regions():
    seeds = list(range(900, 924))
    runs = run_seeds(lambda s: rf_cfg(s), T_RF, seeds)
    r0 = runs[0]
    g, R_M, sig2 = stage4_prediction(r0)
    spec = mn.rf_noise_from_stage4(r0.stage4)
    assert r0.noise_converted_evaluated is True and r0.noise_expected_status == "Stage 5.5 expected values"
    # band variances: difference region g^2 sigma^2, sum region rho^2 g^2 sigma^2 (rho = 1)
    sd = np.array([np.mean(x.noise_contributions[0].difference_i_v ** 2) for x in runs])
    ss = np.array([np.mean(x.noise_contributions[0].sum_i_v ** 2) for x in runs])
    assert inside(sd, g * g * sig2) and inside(ss, g * g * sig2)
    assert r0.noise_expected_difference_variance_v2[0] == pytest.approx(g * g * sig2, rel=1e-12)
    assert r0.noise_expected_sum_variance_v2[0] == pytest.approx(g * g * sig2, rel=1e-12)
    # spectral shape against the accepted 5.5 PSD (both regions), exact exponential bins
    for field, lo, hi in (("difference_i_v", 2.0e3, 1.8e4), ("sum_i_v", 1.0e6 + 0.98e6 + 2.0e3, 1.0e6 + 0.98e6 + 3.8e4 - 2.0e3)):
        P = np.array([psd_onesided(getattr(x.noise_contributions[0], field), FS1)[1] for x in runs])
        f = psd_onesided(getattr(runs[0].noise_contributions[0], field), FS1)[0]
        sel = (f >= lo) & (f <= hi)
        S = mn.mixer_noise_real(C.MIX_MULT, CW1, R_M, mn.MixerNoiseConfig(rf_noise=spec), f[sel]).psd_v2_hz
        assert np.all(S > 0.0)
        ok, ratio, ci = exp_ratio_ok(P[:, sel], S[None, :])
        assert ok, (field, ratio, ci)


def test_rf_rate_iq_statistics_match_stage55_iq_including_the_hilbert_pair_in_the_sum_region():
    seeds = list(range(1000, 1024))
    runs = run_seeds(lambda s: rf_cfg(s, iq=C.IQ_BAD), T_RF, seeds)
    r0 = runs[0]
    g, R_M, sig2 = stage4_prediction(r0)
    spec = mn.rf_noise_from_stage4(r0.stage4)
    ncfg = mn.MixerNoiseConfig(rf_noise=spec)
    rd = mn.mixer_noise_iq(C.MIX_MULT, C.IQ_BAD, CW1, R_M, ncfg, (), ((0.0, F1),))
    rs = mn.mixer_noise_iq(C.MIX_MULT, C.IQ_BAD, CW1, R_M, ncfg, (), ((F1, F1 + spec.f_high_hz),))
    for sel_name, res in (("difference", rd), ("sum", rs)):
        xI = np.array([np.mean(getattr(x.noise_contributions[0], f"{sel_name}_i_v") ** 2) for x in runs])
        xQ = np.array([np.mean(getattr(x.noise_contributions[0], f"{sel_name}_q_v") ** 2) for x in runs])
        xC = np.array([np.mean(getattr(x.noise_contributions[0], f"{sel_name}_i_v") * getattr(x.noise_contributions[0], f"{sel_name}_q_v"))
                       for x in runs])
        assert inside(xI, res.band_variance_i_v2[0]) and inside(xQ, res.band_variance_q_v2[0]), sel_name
        assert inside(xC, res.band_covariance_iq_v2[0]), (sel_name, mean_ci(xC), res.band_covariance_iq_v2[0])
    # zero-lag correlation of the band in both regions against the accepted 5.5 value (sum region: Hilbert pair, 5.5 record 10.1)
    for sel_name, res in (("difference", rd), ("sum", rs)):
        rho = np.array([np.corrcoef(getattr(x.noise_contributions[0], f"{sel_name}_i_v"),
                                    getattr(x.noise_contributions[0], f"{sel_name}_q_v"))[0, 1] for x in runs])
        if sel_name == "sum":
            # Hilbert pair (coherence 1): Q_sum = k Re{n_a e^{j psi_Q}} is a FIXED linear combination of I_sum and its Hilbert
            # transform, so the correlation is the deterministic value -sin(phi_e) in EVERY record (no sampling fluctuation, a
            # Student interval would collapse). Tolerance DERIVED: rounding of a ratio of sums of N terms <= 4 N eps
            assert np.max(np.abs(rho - res.band_correlation_iq[0])) <= 4.0 * N1 * EPS
            assert res.band_correlation_iq[0] == pytest.approx(-math.sin(C.IQ_BAD.phase_error_rad), rel=1e-12)
        else:
            assert inside(rho, res.band_correlation_iq[0]), (sel_name, mean_ci(rho), res.band_correlation_iq[0])
    assert np.allclose(r0.noise_expected_difference_variance_v2, [rd.band_variance_i_v2[0], rd.band_variance_q_v2[0]], rtol=1e-12)
    assert np.allclose(r0.noise_expected_sum_variance_v2, [rs.band_variance_i_v2[0], rs.band_variance_q_v2[0]], rtol=1e-12)


def test_envelope_path_equals_the_rf_path_on_the_same_waveform():
    """Same underlying noise, two implementations: the envelope law diff = g Re{z e^{j arg}} (z from the exact analytic signal of the
    RF record and f_ref = f0) against the RF-rate law diff = g Re{n_a e^{-j psi}}. Tolerance DERIVED: both carry the rounding of
    the phase 2 pi f0 t ~ 2.5e4 rad: 16 eps (|psi| + 8) g |n_a|max."""
    r = em.simulate(rf_cfg(21, iq=C.IQ_BAD, delays=md.DelayConfig(0.0, 3.0e-7)), T_RF)
    x = r.noise_contributions[0]
    n = x.realization.samples_v
    na = scipy.signal.hilbert(n)
    z = na * np.exp(-1j * 2.0 * math.pi * F1 * T_RF)
    scene = r.config.scene
    arg_i, arg_q = em._envelope_args(scene, T_RF, F1, 3.0e-7, C.MIX_MULT.lo_phase_rad, r.q_lo_phase_rad)
    g = r.voltage_conversion
    tol = 16.0 * EPS * (2.0 * math.pi * F1 * T_RF[-1] + 8.0) * g * np.max(np.abs(na))
    assert np.max(np.abs(em._mix_envelope(z, arg_i, g, 1.0) - x.difference_i_v)) <= tol
    assert np.max(np.abs(em._mix_envelope(z, arg_q, g, 1.0 + r.gain_error) - x.difference_q_v)) <= tol * 2.0


def test_sum_component_is_reported_not_evaluated_when_the_instants_do_not_resolve_it():
    fs, n = 3.2e6, 2 ** 14                                          # fs > 2 f_hi (E4) but < 2 (f_hi + f0): the sum would alias
    t = C.uniform_t(n, fs)
    r = em.simulate(rf_cfg(4), t)
    assert r.noise_sum_evaluated is False and r.noise_contributions[0].sum_i_v is None
    assert np.all(np.isnan(r.noise_expected_sum_variance_v2)) and "NOT evaluated" in r.noise_contributions[0].status
    # the difference component is still the exact one (f0 / df = 5120 on the grid)
    g = r.voltage_conversion
    psi = lo_phase_independent(t, C.MIX_MULT.lo_phase_rad)
    na = scipy.signal.hilbert(r.noise_contributions[0].realization.samples_v)
    ref = g * np.real(na * np.exp(-1j * psi))
    assert np.max(np.abs(r.if_noise_v - ref)) <= 16.0 * EPS * (np.max(np.abs(psi)) + 8.0) * g * np.max(np.abs(na))


def test_swept_lo_converted_noise_is_not_evaluated_by_55_but_realized_at_the_rf_rate():
    w = wf.make_waveform(wf.example_scaled("sawtooth"))               # f0 = 1 kHz, B = 4 kHz, Tc = 10 ms, idle 2.25 ms (EDUCATIONAL)
    fs, n, fc, bw = 4.0e4, 2 ** 14, 3000.0, 400.0
    t = C.uniform_t(n, fs)
    seeds = list(range(1100, 1124))
    mk = lambda s: em.ExtendedMixerConfig(
        C.scene(w, [C.MS(C.STATIC(30.0), 1.0, 1.0)], "vco"), C.rx_ant(f_ref=fc), C.MIX_MULT, chain=C.EX_CHAIN,
        stage4_noise=C.noise_cfg(bw, fc=fc), noise=em.NoiseInsertion("rf", s, stage4_budget=True))
    runs = [em.simulate(mk(s), t) for s in seeds]
    r0 = runs[0]
    assert r0.noise_converted_evaluated is False and "NOT_EVALUATED by Stage 5.5" in r0.noise_expected_status
    assert np.all(np.isnan(r0.noise_expected_difference_variance_v2)) and r0.noise_sum_evaluated is True
    # the accepted 5.5 refuses a swept LO by itself (reason recorded): this is NOT zero noise
    res = mn.mixer_noise_real(C.MIX_MULT, w, r0.stage4.output_impedance_ohm, mn.MixerNoiseConfig(rf_noise=mn.rf_noise_from_stage4(
        r0.stage4)), (), ((0.0, 1000.0),))
    assert not res.converted_evaluated and np.isnan(res.band_variance_v2[0])
    # independent expectation: E[v_k^2 | psi] = 4 g^2 sigma^2 cos^2(psi_k) exactly (sigma^2 = R_M N_out), psi from the accepted
    # generator of the configuration
    g, R_M, sig2 = stage4_prediction(r0)
    T = C.scene(w, [], "vco").build_chain().transmitter
    psi = np.asarray(T.phase(t, model="vco", phi0=0.0)) + C.MIX_MULT.lo_phase_rad
    pred = 4.0 * g * g * sig2 * np.mean(np.cos(psi) ** 2)
    assert abs(np.mean(np.cos(2.0 * psi))) < 0.5                                         # the LO is not a single tone (swept)
    tot = np.array([np.mean((x.noise_contributions[0].difference_i_v + x.noise_contributions[0].sum_i_v) ** 2) for x in runs])
    assert inside(tot, pred), (mean_ci(tot), pred)
    # difference + sum is the direct product also for the swept LO (deterministic identity)
    x = r0.noise_contributions[0]
    n_ = x.realization.samples_v
    assert np.max(np.abs(x.difference_i_v + x.sum_i_v - 2.0 * g * n_ * np.cos(psi))) <= 16.0 * EPS * (np.max(np.abs(psi)) + 8.0 + 14) * g * np.max(
        np.abs(n_)) * 4
    assert r0.noise_contributions[0].status.startswith("RF-rate realization mixed: difference and sum")


def test_rho_not_one_scales_only_the_sum_component_of_the_rf_rate_noise():
    mx_rho = dataclasses.replace(C.MIX_CG_TH, sum_to_difference_ratio=0.5)
    a = em.simulate(rf_cfg(31, mixer=C.MIX_CG_TH), T_RF).noise_contributions[0]
    b = em.simulate(rf_cfg(31, mixer=mx_rho), T_RF).noise_contributions[0]
    assert C.eq(a.difference_i_v, b.difference_i_v)
    assert np.max(np.abs(b.sum_i_v - 0.5 * a.sum_i_v)) <= 4.0 * EPS * np.max(np.abs(a.sum_i_v))
