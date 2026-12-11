"""Extension E8c: fmcwsim/dsp_motion.py - CW I/Q route (signed displacement, DC offset, unwrap), observation conditions. SYNTHETIC (EXAMPLE values).

The researcher's laboratory case enters as f_m = 0.2 Hz (period 5 s); the 2.4 GHz carrier (lambda = 0.1249 m), the 3 mm amplitude and the record lengths are EXAMPLES.
Oracles (tests/test_ext_e8c_common.py): analytic phase-modulated I/Q (numpy), mpmath Bessel functions, a finite-difference Fisher matrix, the accepted Stage 5 I/Q
mixer on a constant-velocity target, and the E3b motion scene (retarded-time echo of an oscillating target). Ground truth enters only AFTER the estimate.
Every tolerance is DERIVED (justification beside it) or labelled EMPIRICAL.
"""
import math

import numpy as np
import pytest

import test_ext_e8c_common as C
from fmcwsim import adc
from fmcwsim import adc_nonideal as NI
from fmcwsim import dsp_motion as M
from fmcwsim import dsp_record as R
from fmcwsim import dsp_tone as T
from fmcwsim import motion_scene as ms
from fmcwsim import motion_target as mt

EPS = C.EPS
LAM = C.LAM_LAB
FM, XR, PHI = 0.2, 3.0e-3, 0.7          # laboratory case: 0.2 Hz (researcher), 3 mm and 0.7 rad (EXAMPLES)
FS, NPER = 10.0, 6                      # 6 periods = 30 s, 300 samples at 10 Hz (50 samples per period)
N = int(round(NPER / FM * FS))


def lab_record(x_r=XR, phi=PHI, dc=0.0, sigma=None, seed=1, n=N, fs=FS, lam=LAM, amp=1.0, psi0=0.3):
    t = np.arange(n) / fs
    d = C.osc(t, x_r, FM, phi)
    z = C.iq_from_displacement(d, lam, amp=amp, psi0=psi0, dc=dc)
    if sigma:
        z = C.add_noise(z, sigma, np.random.default_rng(seed))
    return R.from_arrays(z, fs, 0.0), t, d


# ======================================================================================================= sign convention (Stage 5)
@pytest.mark.parametrize("v", [0.05, -0.05, 0.2])
def test_sign_and_scale_against_the_accepted_stage5_iq_mixer_on_a_constant_velocity_target(v):
    """z phase = -4 pi R / lambda: a receding target (v > 0) has a DEcreasing unwrapped phase and an INcreasing x_hat. Oracle: the exact reflection range of the Stage 3.3
    constant-velocity echo, R(t_r) = R0 + v t_r with t_r = (c t - R0) / (c + v) (E3a), whose slope is v c / (c + v). Budget (DERIVED): the CW phase is 2 pi f0 tau with
    cyc = f0 t up to f0 t_max = 2e4 cycles, so each Stage 5 phase carries ~ 4 eps 2 pi f0 t_max rad of rounding, x_hat = that x lambda / (4 pi); the LS slope of a
    bounded error e is below 3 max|e| / T_obs."""
    z, t = C.stage5_cw(v, n=400, fs=20.0)
    rec = R.from_arrays(z, 20.0, 0.0)
    res = M.displacement_from_cw_iq(rec, wavelength_m=1.0, dc="none")
    v_eff = v * C.C_S / (C.C_S + v)
    assert (res.phase_unwrapped_rad[-1] < res.phase_unwrapped_rad[0]) == (v > 0) and (res.displacement_m[-1] > res.displacement_m[0]) == (v > 0)
    line = v_eff * (t - t.mean())
    tol_x = 8.0 * EPS * C.TWO_PI * 1.0e3 * t[-1] * 1.0 / (4.0 * math.pi)
    assert np.max(np.abs(res.displacement_m - line)) <= tol_x
    slope = np.polyfit(t, res.displacement_m, 1)[0]
    assert abs(slope - v_eff) <= 3.0 * tol_x / (t[-1] - t[0])
    assert abs(np.mean(res.displacement_m)) <= 1e-15 * (1.0 + abs(v) * t[-1])               # the reference is the mean of the series: zero up to rounding
    assert res.route == "CW_IQ" and res.reference == "MEAN_OF_RECOVERED_SERIES" and res.wavelength_source == "DECLARED"


def test_sign_convention_on_an_analytic_ramp_independent_of_stage5():
    t = np.arange(50) / 10.0
    d = 0.01 * t                                              # receding at 1 cm/s
    z = np.exp(-1j * 4.0 * math.pi * d / LAM)                 # the project phase -4 pi R / lambda
    res = M.displacement_from_cw_iq(R.from_arrays(z, 10.0), wavelength_m=LAM, dc="none")
    assert np.max(np.abs(res.displacement_m - (d - d.mean()))) <= 8.0 * EPS * 50 * LAM
    zc = np.conj(z)                                           # the opposite sign convention would give the opposite displacement
    assert np.max(np.abs(M.displacement_from_cw_iq(R.from_arrays(zc, 10.0), wavelength_m=LAM, dc="none").displacement_m + (d - d.mean()))) <= 8.0 * EPS * 50 * LAM


def test_dc_offset_declared_calibrated_removes_a_stage5_iq_offset_to_rounding():
    """Stage 5.2 adds a static (I, Q) offset to the mixer output: removing it by the DECLARED calibrated value reproduces the offset-free x_hat (the circle fit cannot
    identify it from a 2-rad arc spiral of changing amplitude, so it is declared). Rounding: (z + D) - D differs from z by <= 2 eps (|z| + |D|) per component."""
    v = 0.05
    z0, t = C.stage5_cw(v, n=200, fs=20.0)
    g, k = 0.013, -0.021
                                                                # same scene, the offsets are added through the accepted IQConfig below
    from fmcwsim import iq as iqm
    from fmcwsim import stage3 as s3
    from fmcwsim import stage4 as s4
    cfg = s4.Stage4Config(stage3=s3.Stage3Config(C.CW_S, C.TXC, C.ANT, 0.3, (s3.TargetSpec(1.0, v),), c=C.C_S, delay_model="exact"), antenna=C.ANT_SA, chain=C.EX_CHAIN, noise=None)
    r4 = s4.simulate(cfg, t)
    zoff = np.asarray(iqm.mix_iq(r4, C.MULT, iqm.IQConfig(dc_offset_i_v=g, dc_offset_q_v=k), total_output_strict=True).complex_difference_v)
    assert np.max(np.abs(zoff - z0 - complex(g, k))) <= 8.0 * EPS * float(np.max(np.abs(zoff)))      # the offset is exactly additive
    ref = M.displacement_from_cw_iq(R.from_arrays(z0, 20.0), wavelength_m=1.0, dc="none")
    got = M.displacement_from_cw_iq(R.from_arrays(zoff, 20.0), wavelength_m=1.0, dc=complex(g, k))
    amin = float(np.min(np.abs(z0)))
    tol = 8.0 * EPS * (float(np.max(np.abs(zoff))) / amin) * z0.size * 1.0 / 4.0           # phase error per sample <= 2 eps (|z| + |D|) / |z|, accumulated over N steps; x lambda / (4 pi) <= /4
    assert np.max(np.abs(got.displacement_m - ref.displacement_m)) <= tol
    assert got.dc_mode == "DECLARED" and got.dc_offset == complex(g, k) and got.dc is None


# ===================================================================================================== noise-free lab case
def test_noise_free_lab_case_recovers_the_displacement_and_the_oscillation_parameters():
    rec, t, d = lab_record(dc=0.0)
    res = M.displacement_from_cw_iq(rec, wavelength_m=LAM, dc="none")
    # unwrap + arctan rounding (DERIVED): each phase carries <= 2 eps pi (arctan2 and the cumulative sum), N steps -> (N + 2) 2 eps pi, x lambda / (4 pi)
    tol_x = (N + 2) * 2.0 * EPS * math.pi * LAM / (4.0 * math.pi)
    assert np.max(np.abs(res.displacement_m - (d - d.mean()))) <= tol_x + 4.0 * EPS * XR
    fit = M.fit_oscillation(res, f_bracket_hz=(0.15, 0.28))
    h = FS / N / 4.0                                                  # dsp_tone grid step bin / 4
    tol_f = 4.0 * math.sqrt(EPS) * h                                  # Brent on a flat cost: resolution sqrt(eps) in the unit u = (f - f0) / h
    assert abs(fit.f_hz - FM) <= tol_f
    assert abs(fit.amplitude_m - XR) <= 1e-9 * XR                     # EMPIRICAL (observed ~ 3e-11 x_r): second order in the f mismatch (pi T_obs tol_f)^2 + rounding
    dphi = abs(float(np.angle(np.exp(1j * (fit.phase_rad - PHI)))))
    assert dphi <= math.pi * res.t_obs_s * tol_f + 1e-10              # a frequency error df rotates the phase referred to the first sample by <= pi T_obs df (the centre of the record is exact)
    res_bound = XR * math.pi * res.t_obs_s * tol_f                    # a frequency error df leaves a residual of at most x_r 2 pi df (T / 2) in amplitude
    assert fit.status == "EVALUATED" and fit.n_params == 4 and abs(fit.dc_m) <= res_bound and fit.residual_rms_m <= res_bound and fit.residual_peak_m <= 2.0 * res_bound
    assert fit.beta_rad == pytest.approx(4.0 * math.pi * XR / LAM, rel=1e-8)      # beta = 4 pi x_r / lambda (EXACT given the estimate)
    assert fit.peak_speed_mps == pytest.approx(C.TWO_PI * FM * XR, rel=1e-8)
    assert fit.peak_doppler_hz == pytest.approx(2.0 * C.TWO_PI * FM * XR / LAM, rel=1e-8)
    assert fit.conditions.periods_status == "ADEQUATE" and fit.periods == pytest.approx(6.0, rel=1e-9)


@pytest.mark.parametrize("t_ref", [0.0, 2.5, -7.0])
def test_the_phase_refers_to_t_ref_and_the_three_parameter_fit_works_for_an_integer_number_of_periods(t_ref):
    rec, t, d = lab_record()
    res = M.displacement_from_cw_iq(rec, wavelength_m=LAM, dc="none")
    fit = M.fit_oscillation(res, f_bracket_hz=(0.15, 0.28), t_ref_s=t_ref)
    phi_expected = PHI + C.TWO_PI * FM * t_ref                        # 2 pi f t + phi = 2 pi f (t - t_ref) + phi_ref  =>  phi_ref = phi + 2 pi f t_ref (generator t_ref = 0)
    tol = math.pi * res.t_obs_s * 4.0 * math.sqrt(EPS) * (FS / N / 4.0) + 1e-10 + C.TWO_PI * 1e-9 * abs(t_ref)
    assert abs(float(np.angle(np.exp(1j * (fit.phase_rad - phi_expected))))) <= tol
    fit3 = M.fit_oscillation(res, f_bracket_hz=(0.15, 0.28), n_params=3)   # whole periods: the mean of x_hat is exactly the model constant (0)
    assert fit3.n_params == 3 and fit3.dc_m is None and abs(fit3.amplitude_m - XR) <= 1e-9 * XR and abs(fit3.f_hz - FM) <= 4.0 * math.sqrt(EPS) * (FS / N / 4.0)


def test_three_parameter_fit_is_biased_for_a_non_integer_number_of_periods_and_the_four_parameter_fit_is_not():
    n = 275                                                           # 5.5 periods
    rec, t, d = lab_record(n=n)
    res = M.displacement_from_cw_iq(rec, wavelength_m=LAM, dc="none")
    f4 = M.fit_oscillation(res, f_bracket_hz=(0.15, 0.28), n_params=4)
    f3 = M.fit_oscillation(res, f_bracket_hz=(0.15, 0.28), n_params=3)
    assert abs(f4.amplitude_m - XR) <= 1e-9 * XR
    assert abs(f3.amplitude_m - XR) > 1e-4 * XR or abs(f3.f_hz - FM) > 1e-6                         # the mean removal leaves a constant the 3-parameter model cannot represent
    assert abs(f4.dc_m) > 1e-6                                        # x_hat has zero mean but the sinusoid does not over 5.5 periods: the constant is real and fitted


# ===================================================================================================== noisy records: CRB scale
def test_noisy_lab_record_errors_are_within_5_sigma_of_the_independent_fisher_crb_and_the_module_crb_equals_the_oracle():
    sigma_c = math.sqrt(1.0e-5)                                       # total complex variance 1e-5 V^2, A = 1 V: SNR = 1e5 (50 dB)
    rec, t, d = lab_record(sigma=sigma_c, seed=7)
    res = M.displacement_from_cw_iq(rec, wavelength_m=LAM, dc="none", noise_variance_v2=sigma_c ** 2)
    sig_x = LAM / (4.0 * math.pi) * math.sqrt(1.0 / (2.0 * (1.0 / sigma_c ** 2)))      # lambda / (4 pi) sqrt(1 / (2 SNR)) (independent re-derivation)
    assert res.noise_status == "EVALUATED" and res.displacement_noise_std_m == pytest.approx(sig_x, rel=0.01)     # the first-order model: exact Rician std 5e-6 lower at SNR 1e5
    fit = M.fit_oscillation(res, f_bracket_hz=(0.15, 0.28))
    inv = C.fisher_inv_fd(XR, sig_x ** 2, FS, N, FM, fit.theta0_rad, True)
    u = fit.uncertainty
    assert u.estimator_status == "EVALUATED"
    assert u.crb_std_f_hz == pytest.approx(math.sqrt(inv[2, 2]), rel=2e-3)        # finite-difference oracle (the CRB is evaluated at the estimate, not at the truth)
    assert u.crb_std_amplitude_m == pytest.approx(math.sqrt(inv[0, 0]), rel=2e-3)
    assert u.crb_std_phase_rad == pytest.approx(math.sqrt(inv[1, 1] + 0.0 + 0.0), rel=2e-3)    # t_ref = t0: no f-phi mixing
    # 5 sigma statistical tolerance of one seeded realization (P(|e| > 5 sigma) = 6e-7 per quantity); the NLS reaches the CRB above its threshold (N SNR_line >> 50)
    assert fit.crb.comparison_status == "EVALUATED"
    assert abs(fit.f_hz - FM) <= 5.0 * u.crb_std_f_hz
    assert abs(fit.amplitude_m - XR) <= 5.0 * u.crb_std_amplitude_m
    assert abs(float(np.angle(np.exp(1j * (fit.phase_rad - PHI))))) <= 5.0 * u.crb_std_phase_rad
    assert np.sqrt(np.mean((res.displacement_m - (d - d.mean())) ** 2)) == pytest.approx(sig_x, rel=0.2)   # 4 / sqrt(2 N) = 16 % statistical (4 sigma of the std of N white samples)


def test_monte_carlo_variances_of_f_amplitude_and_phase_match_the_crb_within_the_statistical_error():
    """M = 300 independent seeded realizations of the whole chain (noise -> x_hat -> NLS). The variance ratio to the CRB has standard error sqrt(2 / (M - 1)) = 8.2 %
    (Gaussian estimates, DERIVED in dsp_tone.mc_efficiency): the test accepts |ratio - 1| <= 4 standard errors. With dc declared 'none' (true: D = 0) and SNR = 40 dB
    the first-order phase-noise model is accurate to 0.6 / SNR = 6e-5 and the arctan + unwrap chain adds nothing."""
    m = 300
    sigma_c = math.sqrt(1.0e-4)                                       # SNR = 1e4 (40 dB)
    x_r = 20.0e-3                                                     # beta = 2.0: a clear sinusoid (the amplitude CRB does not depend on x_r)
    est = []
    for s in range(m):
        rec, t, d = lab_record(x_r=x_r, sigma=sigma_c, seed=1000 + s)
        res = M.displacement_from_cw_iq(rec, wavelength_m=LAM, dc="none")
        fit = M.fit_oscillation(res, f_bracket_hz=(0.15, 0.28), noise_std_m=LAM / (4.0 * math.pi) * math.sqrt(1.0 / (2.0 * 1.0e4)))
        est.append((fit.f_hz, fit.amplitude_m, float(np.angle(np.exp(1j * (fit.phase_rad - PHI))))))
    est = np.array(est)
    u = fit.uncertainty
    se = math.sqrt(2.0 / (m - 1))
    for col, crb in ((0, u.crb_std_f_hz), (1, u.crb_std_amplitude_m), (2, u.crb_std_phase_rad)):
        ratio = float(np.var(est[:, col], ddof=1)) / crb ** 2
        assert abs(ratio - 1.0) <= 4.0 * se, (col, ratio)
        bias = float(np.mean(est[:, col] - (FM, x_r, 0.0)[col]))
        assert abs(bias) <= 4.0 * crb / math.sqrt(m), (col, bias)     # bias within 4 standard errors of the mean


# ===================================================================================================== quantized records
def test_quantized_iq_records_displacement_error_is_delta_scaled_and_bounded():
    """8-bit ADC, V_ref = 1 V (Delta = 2/256), amplitude 0.8 V, no analog noise. Deterministic bound (DERIVED): each component error is <= Delta/2, so |e| <= Delta / sqrt(2) and
    the phase error of z + e is <= asin(|e| / |z|); the mean-removed x_hat error is <= 2 lambda / (4 pi) asin(Delta / (sqrt(2) A)). Statistical statement (MODEL): the error is
    white-like with variance 2 Delta^2/12 per sample, std lambda / (4 pi) Delta / (sqrt(12) A); checked EMPIRICALLY within a factor 1.3 (the error of a smooth phasor is not
    exactly white), and the Stage 7.3 information (analog noise sigma given) is used by the noise model."""
    cfg = adc.ADCConfig(8, 1.0)
    delta = cfg.step_v
    a = 0.8
    t = np.arange(N) / FS
    d = C.osc(t, 20.0e-3, FM, PHI)
    z = C.iq_from_displacement(d, LAM, amp=a, psi0=0.3)
    qi, qq = adc.quantize(z.real, cfg), adc.quantize(z.imag, cfg)
    rec = R.from_adc_output((qi, qq), FS, 0.0)
    res = M.displacement_from_cw_iq(rec, wavelength_m=LAM, dc="none")
    err = res.displacement_m - (d - d.mean())
    bound = 2.0 * LAM / (4.0 * math.pi) * math.asin(delta / (math.sqrt(2.0) * a))
    assert np.max(np.abs(err)) <= bound
    sig_model = LAM / (4.0 * math.pi) * delta / (math.sqrt(12.0) * a)
    assert 1.0 / 1.3 <= float(np.sqrt(np.mean(err ** 2))) / sig_model <= 1.3
    assert res.noise_status == "NOT_EVALUATED" and "unknown" in res.noise_reason and "7.3" in res.noise_reason     # no analog noise sigma: the Stage 7.3 variance is not valid
    res2 = M.displacement_from_cw_iq(rec, wavelength_m=LAM, dc="none", noise_variance_v2=2.0 * delta ** 2 / 12.0)
    assert res2.noise_status == "EVALUATED" and res2.displacement_noise_std_m == pytest.approx(sig_model, rel=0.02)
    fit = M.fit_oscillation(res2, f_bracket_hz=(0.15, 0.28))
    assert abs(fit.f_hz - FM) <= 5.0 * fit.uncertainty.crb_std_f_hz * 1.3 and abs(fit.amplitude_m - 20.0e-3) <= 5.0 * fit.uncertainty.crb_std_amplitude_m * 1.3   # EMPIRICAL factor 1.3 (see above)


def test_quantized_with_analog_noise_uses_the_stage7_variance_sigma2_plus_delta2_over_12_per_channel():
    cfg = adc.ADCConfig(8, 1.0)
    delta = cfg.step_v
    sig_a = 0.02                                                      # per-channel analog noise: ~2.6 Delta, inside the 7.3 validity domain
    t = np.arange(N) / FS
    d = C.osc(t, 20.0e-3, FM, PHI)
    z = C.iq_from_displacement(d, LAM, amp=0.8, psi0=0.3)
    rng = np.random.default_rng(5)
    zn = z + sig_a * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
    rec = R.from_adc_output((adc.quantize(zn.real, cfg), adc.quantize(zn.imag, cfg)), FS, 0.0, analog_noise_sigma_v=sig_a)
    nv = T.effective_noise_variance(rec)
    assert nv.status == "EVALUATED" and nv.variance_v2 == pytest.approx(2.0 * (sig_a ** 2 + delta ** 2 / 12.0), rel=1e-12)
    res = M.displacement_from_cw_iq(rec, wavelength_m=LAM, dc="none")
    assert res.noise_status == "EVALUATED" and "Stage 7.3" in res.noise_reason
    sig_model = LAM / (4.0 * math.pi) * math.sqrt(nv.variance_v2 / (2.0 * 0.8 ** 2))
    assert res.displacement_noise_std_m == pytest.approx(sig_model, rel=0.01)
    err = res.displacement_m - (d - d.mean())
    assert float(np.sqrt(np.mean(err ** 2))) == pytest.approx(sig_model, rel=0.2)                    # 4 sigma of the std of N = 300 white samples: 4 / sqrt(600) = 16 %
    assert not res.input_certified and any("certified" in w for w in res.warnings)                  # plain ADC output: Stage 7 flags UNKNOWN, never promoted


# ===================================================================================================== unwrap limits
def test_the_unwrap_step_condition_refuses_flags_and_cannot_see_a_true_step_above_pi():
    lam = LAM
    n = 40
    # (a) true step 0.97 pi per sample (inside the 10 % edge margin): refused by default, flagged on request
    d = np.arange(n) * (0.97 * math.pi * lam / (4.0 * math.pi))
    rec = R.from_arrays(np.exp(-1j * 4.0 * math.pi * d / lam), 1.0)
    with pytest.raises(M.MotionRefusal) as ei:
        M.displacement_from_cw_iq(rec, wavelength_m=lam, dc="none")
    assert ei.value.parameter == "step_margin"
    fl = M.displacement_from_cw_iq(rec, wavelength_m=lam, dc="none", on_ambiguous="flag")
    assert fl.ambiguity_status == "AMBIGUOUS_STEPS_FLAGGED" and fl.unwrap.status == "UNWRAPPED_WITH_AMBIGUOUS_STEPS"
    assert fl.step_margin_rad == pytest.approx(0.03 * math.pi, rel=1e-6) and fl.max_step_displacement_m == pytest.approx(0.97 * lam / 4.0, rel=1e-6)
    # (b) true step 1.2 pi: observed as -0.8 pi (margin 0.2 pi): NOT flagged and WRONG (a data-only impossibility); the declared speed bound is what catches it
    d2 = np.arange(n) * (1.2 * math.pi * lam / (4.0 * math.pi))
    rec2 = R.from_arrays(np.exp(-1j * 4.0 * math.pi * d2 / lam), 1.0)
    bad = M.displacement_from_cw_iq(rec2, wavelength_m=lam, dc="none")
    assert bad.ambiguity_status == "OBSERVED_STEPS_BELOW_LIMIT" and bad.step_margin_rad == pytest.approx(0.2 * math.pi, rel=1e-6)
    slope_true = 1.2 * math.pi * lam / (4.0 * math.pi)
    slope_hat = np.polyfit(np.arange(n), bad.displacement_m, 1)[0]
    assert slope_hat == pytest.approx(-0.2 * lam, rel=1e-6) and slope_true == pytest.approx(0.3 * lam, rel=1e-12)      # the alias: step 1.2 pi - 2 pi = -0.8 pi of d = +0.3 lambda is seen as -0.2 lambda
    vlim = M.displacement_from_cw_iq(rec, wavelength_m=lam, dc="none", on_ambiguous="flag").speed_limit_mps
    assert vlim == pytest.approx(lam / 4.0 / 1.0, rel=1e-12)
    with pytest.raises(M.MotionRefusal) as e2:
        M.displacement_from_cw_iq(rec2, wavelength_m=lam, dc="none", declared_max_speed_mps=1.2 * math.pi * lam / (4.0 * math.pi))
    assert e2.value.parameter == "declared_max_speed_mps"
    ok = M.displacement_from_cw_iq(rec, wavelength_m=lam, dc="none", on_ambiguous="flag", declared_max_speed_mps=0.5 * vlim)
    assert ok.unwrap.declared_speed_status == "SATISFIED"


def test_lab_case_unwrap_condition_and_speed_report():
    rec, t, d = lab_record()
    res = M.displacement_from_cw_iq(rec, wavelength_m=LAM, dc="none")
    v_peak = C.TWO_PI * FM * XR
    assert res.speed_limit_mps == pytest.approx(LAM / (4.0 * 0.1), rel=1e-12) and res.speed_ratio < 0.02
    assert res.peak_speed_estimate_mps <= v_peak * (1.0 + 1e-9) and res.peak_speed_estimate_mps >= 0.95 * v_peak        # the max of a finite-difference of 50 samples per period
    assert res.step_limit_displacement_m == LAM / 4.0 and res.absolute_ambiguity_m == LAM / 2.0
    assert res.max_step_displacement_m <= 2.0 * XR * math.sin(math.pi * FM / FS) * (1.0 + 1e-9)                       # EXACT bound of a sampled sinusoid step
    assert res.ambiguity_status == "OBSERVED_STEPS_BELOW_LIMIT" and res.step_margin_rad > 3.0
    assert "lambda / 4" in res.conditions and "periods" in res.conditions


# ===================================================================================================== DC offset
def test_dc_offset_identifiability_lab_case_small_arc_is_refused_declared_works_and_none_with_a_static_return_is_biased():
    dcv = 0.25 + 0.1j
    rec, t, d = lab_record(dc=dcv)
    with pytest.raises(M.MotionRefusal) as ei:                                         # arc = 2 beta = 0.6 rad < pi / 2
        M.displacement_from_cw_iq(rec, wavelength_m=LAM)
    assert ei.value.parameter == "dc" and "identif" in str(ei.value) and "dc='none'" in str(ei.value)
    tol = (N + 2) * 4.0 * EPS * (1.0 + abs(dcv)) * LAM / (4.0 * math.pi) * 10.0
    got = M.displacement_from_cw_iq(rec, wavelength_m=LAM, dc=dcv)
    assert np.max(np.abs(got.displacement_m - (d - d.mean()))) <= tol
    wrong = M.displacement_from_cw_iq(rec, wavelength_m=LAM, dc="none")            # HYPOTHESIS violated: the static return is left in
    assert wrong.dc_mode == "NONE" and any("dc='none'" in w for w in wrong.warnings)
    assert np.max(np.abs(wrong.displacement_m - (d - d.mean()))) > 20.0 * tol
    weak = M.displacement_from_cw_iq(rec, wavelength_m=LAM, strict_dc=False)
    assert weak.dc.status == "WEAKLY_IDENTIFIED" and weak.dc_mode == "FIT" and weak.dc.arc_coverage_rad < math.pi / 2
    assert math.isfinite(weak.dc_phase_error_model_rad)


def test_dc_offset_circle_fit_on_a_full_arc_identifies_the_offset_and_the_displacement():
    dcv = 0.3 + 0.1j
    rec, t, d = lab_record(x_r=20.0e-3, dc=dcv)                        # beta = 2.0: arc 4.0 rad
    res = M.displacement_from_cw_iq(rec, wavelength_m=LAM)
    assert res.dc.status == "IDENTIFIED" and res.dc_mode == "FIT"
    assert abs(res.dc_offset - dcv) <= 1e-9                           # noise-free exact circle: the Levenberg-Marquardt converges to ~1e-14 (EMPIRICAL margin)
    assert np.max(np.abs(res.displacement_m - (d - d.mean()))) <= 1e-9 * 20.0e-3
    assert res.dc.interpretation and "static" in res.dc.interpretation.lower()


def test_dc_fit_with_noise_propagates_a_model_phase_error_and_stays_within_it():
    dcv = 0.3 + 0.1j
    sigma_c = math.sqrt(1.0e-4)
    rec, t, d = lab_record(x_r=20.0e-3, dc=dcv, sigma=sigma_c, seed=3)
    res = M.displacement_from_cw_iq(rec, wavelength_m=LAM, noise_variance_v2=sigma_c ** 2)
    assert abs(res.dc_offset - dcv) <= 5.0 * math.hypot(res.dc.std_offset_re, res.dc.std_offset_im)        # MODEL covariance of the geometric fit (5 sigma)
    assert res.dc_phase_error_model_rad == pytest.approx(math.hypot(res.dc.std_offset_re, res.dc.std_offset_im) / res.dc.radius, rel=1e-12)
    fit = M.fit_oscillation(res, f_bracket_hz=(0.15, 0.28))
    assert abs(fit.amplitude_m - 20.0e-3) <= 12.0 * fit.uncertainty.crb_std_amplitude_m          # EMPIRICAL: the offset fit adds uncertainty beyond the CRB of the series (measured below 6)


# ===================================================================================================== applicability, refusals
def test_real_channel_cw_displacement_is_refused_and_points_to_the_amplitude_only_route():
    t = np.arange(N) / FS
    x = np.real(C.iq_from_displacement(C.osc(t, 20.0e-3, FM, PHI), LAM))
    for bad in (R.from_arrays(x, FS), ):
        with pytest.raises(M.MotionRefusal) as ei:
            M.displacement_from_cw_iq(bad, wavelength_m=LAM, dc="none")
        assert ei.value.parameter == "record" and "REAL" in str(ei.value) and "sideband_fit" in str(ei.value)
    assert M.applicability("cw_real").displacement == "REFUSED" and M.applicability("cw_iq").displacement == "SUPPORTED"
    assert M.applicability("sfcw").displacement == "NOT_EVALUATED" and "dsp_sfcw" in M.applicability("sfcw").reason
    assert M.applicability("fmcw_triangle").displacement == "SUPPORTED" and M.applicability("fmcw_sawtooth").displacement == "SUPPORTED"
    with pytest.raises(M.MotionRefusal):
        M.applicability("lidar")


@pytest.mark.parametrize("kw,param", [
    (dict(wavelength_m=0.0), "wavelength_m"), (dict(wavelength_m=float("nan")), "wavelength_m"), (dict(wavelength_m=True), "wavelength_m"),
    (dict(wavelength_m=LAM, dc="auto"), "dc"), (dict(wavelength_m=LAM, dc=True), "dc"), (dict(wavelength_m=LAM, dc="none", on_ambiguous="ignore"), "on_ambiguous"),
    (dict(wavelength_m=LAM, dc="none", min_margin_fraction=1.5), "min_margin_fraction"), (dict(wavelength_m=LAM, dc="none", noise_variance_v2=-1.0), "noise_variance_v2")])
def test_invalid_parameters_are_refused_with_a_named_parameter(kw, param):
    rec, t, d = lab_record()
    with pytest.raises(M.MotionRefusal) as ei:
        M.displacement_from_cw_iq(rec, **kw)
    assert ei.value.parameter == param


def test_wrong_types_and_ground_truth_objects_are_refused_by_name():
    t = np.arange(N) / FS
    case = mt.laboratory_oscillation_case()
    cfg = ms.laboratory_scene_config(case)
    gt = ms.ground_truth(cfg, t)
    for obj in (np.ones(N, dtype=complex), [1 + 1j] * 10, "record", None, gt, cfg, case, case.spec.trajectory):
        with pytest.raises(M.MotionRefusal) as ei:
            M.displacement_from_cw_iq(obj, wavelength_m=LAM, dc="none")
        assert ei.value.parameter == "record"
    for obj in (gt, case.spec.trajectory):
        with pytest.raises(M.MotionRefusal) as ei:
            M.fit_oscillation(obj)
        assert ei.value.parameter == "displacement" and "ground-truth" in str(ei.value)
    with pytest.raises(M.MotionRefusal):
        M.fit_oscillation(R.from_arrays(np.ones(20, dtype=complex), 1.0))                 # an I/Q record is not a displacement


# ===================================================================================================== E3b oscillating target
def test_e3b_laboratory_scene_displacement_matches_the_ground_truth_at_the_reflection_instants():
    """The accepted E3b scene (retarded-time echo of the oscillating lab target, CW 2.4 GHz). Its Stage 3 phasor is the ideal complex baseband (TX-referenced): the estimator
    sees only that complex record. Evaluation: the displacement at the REFLECTION instants t_r = t - tau / 2 (the echo carries R(t_r)); tolerance = the E3b phase-lag error
    bound (DERIVED there) + unwrap rounding (N + 2) 2 eps pi, x lambda / (4 pi)."""
    case = mt.laboratory_oscillation_case(amplitude_m=XR, phase_rad=PHI)
    cfg = ms.laboratory_scene_config(case)
    t = np.arange(N) / FS
    sc = ms.simulate(cfg, t)
    z = np.asarray(sc.stage3.phasor)
    assert np.all(np.isfinite(z))
    rec = R.from_arrays(z, FS, 0.0)
    res = M.displacement_from_cw_iq(rec, wavelength_m=case.wavelength_m, dc="none")
    gt = ms.ground_truth(cfg, t)                                       # evaluation side, AFTER the estimate
    tau = np.asarray(gt.delay_s)[0]
    d_r = np.asarray(case.spec.trajectory.displacement(t - tau / 2.0))
    bound = float(np.nanmax(sc.phase_lag_error_bound_rad))
    tol = case.wavelength_m / (4.0 * math.pi) * (2.0 * bound + (N + 2) * 2.0 * EPS * math.pi) + 4.0 * EPS * XR
    assert np.max(np.abs(res.displacement_m - (d_r - d_r.mean()))) <= tol
    # the comparison at the RECEPTION instants differs by the quasi-static delay: phase shift 2 pi f_m R / c, amplitude x_r times that
    cmp_ = M.compare_displacement(res, np.asarray(gt.displacement_m)[0])
    delay_phase = C.TWO_PI * FM * case.range_mean_m / C.C_LIGHT
    assert cmp_.max_abs_m <= XR * delay_phase * 1.05 + tol and cmp_.max_abs_m >= 0.5 * XR * delay_phase    # the estimator is not blind to the delay, it just is quasi-static
    fit = M.fit_oscillation(res, f_bracket_hz=(0.15, 0.28))
    tol_f = 4.0 * math.sqrt(EPS) * (FS / N / 4.0)
    assert abs(fit.f_hz - FM) <= tol_f and abs(fit.amplitude_m - XR) <= 1e-9 * XR
    assert abs(float(np.angle(np.exp(1j * (fit.phase_rad - (PHI - delay_phase)))))) <= math.pi * res.t_obs_s * tol_f + 2.0 * delay_phase * 1e-3 + 1e-9   # phi - 2 pi f R / c (DERIVED shift)


# ===================================================================================================== observation conditions
def test_observation_conditions_for_the_researchers_0p2_hz_case():
    oc = M.observation_conditions(30.0, 0.1, 0.2, wavelength_m=LAM, amplitude_m=XR)
    assert oc.periods == pytest.approx(6.0) and oc.periods_status == "ADEQUATE" and oc.period_s == pytest.approx(5.0)
    assert oc.frequency_resolution_hz == pytest.approx(1.0 / 30.0) and oc.t_obs_min_s == (pytest.approx(15.0), pytest.approx(25.0))
    assert oc.samples_per_period == pytest.approx(50.0) and oc.sampling_status == "OK" and oc.unwrap_status == "OK" and oc.fs_min_unwrap_hz is None
    brute = 0.0
    for off in np.linspace(0.0, 5.0, 2001):                                        # the sampled sinusoid step over every sampling phase (independent brute force)
        tt = off + np.array([0.0, 0.1])
        dd = XR * np.sin(C.TWO_PI * 0.2 * tt)
        brute = max(brute, abs(dd[1] - dd[0]) * 4.0 * math.pi / LAM)
    assert oc.max_phase_step_rad >= brute * (1.0 - 1e-9) and oc.max_phase_step_rad == pytest.approx(brute, rel=2e-3)
    assert M.observation_conditions(12.0, 0.1, 0.2).periods_status == "INSUFFICIENT" and M.observation_conditions(20.0, 0.1, 0.2).periods_status == "MARGINAL"
    assert M.observation_conditions(4.0, 0.1, 0.2).periods_status == "REFUSED" and M.observation_conditions(30.0, 2.5, 0.2).sampling_status == "ALIASED"
    big = M.observation_conditions(30.0, 0.6, 0.2, wavelength_m=LAM, amplitude_m=0.05)                 # beta = 5: needs f_s > pi f / asin(lambda / (8 x_r)) = 1.98 Hz; 1 / 0.6 s = 1.67 Hz
    assert big.fs_min_unwrap_hz == pytest.approx(math.pi * 0.2 / math.asin(LAM / (8.0 * 0.05)), rel=1e-12) and big.unwrap_status == "VIOLATED"
    assert M.observation_conditions(30.0, 0.1, 0.2, wavelength_m=LAM, amplitude_m=0.05).unwrap_status == "OK"
    with pytest.raises(M.MotionRefusal):
        M.observation_conditions(-1.0, 0.1, 0.2)


def test_short_observation_is_flagged_and_below_one_period_refused():
    rec, t, d = lab_record(n=int(round(2.4 / FM * FS)), x_r=20.0e-3)                  # 2.4 periods
    res = M.displacement_from_cw_iq(rec, wavelength_m=LAM, dc="none", noise_variance_v2=1e-8)
    fit = M.fit_oscillation(res, f_bracket_hz=(0.15, 0.28))
    assert fit.status == "INSUFFICIENT_OBSERVATION" and fit.conditions.periods_status == "INSUFFICIENT"
    assert fit.uncertainty.estimator_status == "NOT_EVALUATED" and math.isnan(fit.uncertainty.crb_std_f_hz)    # f T_obs < 3: the real-tone CRB is NOT_EVALUATED
    rec2, _, _ = lab_record(n=int(round(0.9 / FM * FS)), x_r=20.0e-3)
    res2 = M.displacement_from_cw_iq(rec2, wavelength_m=LAM, dc="none")
    with pytest.raises(M.MotionRefusal) as ei:
        M.fit_oscillation(res2, f_bracket_hz=(0.1, 0.4))
    assert ei.value.parameter == "observation_time"




def test_four_periods_are_marginal_but_fit_and_a_low_snr_record_has_no_noise_model():
    """4 periods (MARGINAL, f T_obs = 4 >= the CRB guard of 3 bins): the fit and the CRB-type values are produced and the warning says so. At SNR = 5 (< 10) the first-order phase-noise
    model does not hold: NOT_EVALUATED with the reason (never a number), and the unwrap threshold falls back to the policy."""
    n = int(round(4.0 / FM * FS))
    rec, t, d = lab_record(x_r=20.0e-3, n=n, sigma=math.sqrt(1.0e-4), seed=9)
    res = M.displacement_from_cw_iq(rec, wavelength_m=LAM, dc="none", noise_variance_v2=1.0e-4)
    fit = M.fit_oscillation(res, f_bracket_hz=(0.15, 0.28))
    assert fit.conditions.periods_status == "MARGINAL" and fit.status == "EVALUATED" and any("MARGINAL" in w for w in fit.warnings)
    assert fit.uncertainty.estimator_status == "EVALUATED" and fit.crb.comparison_status == "EVALUATED"
    assert abs(fit.f_hz - FM) <= 5.0 * fit.uncertainty.crb_std_f_hz and abs(fit.amplitude_m - 20.0e-3) <= 5.0 * fit.uncertainty.crb_std_amplitude_m
    rec2, t2, d2 = lab_record(x_r=20.0e-3, sigma=math.sqrt(0.2), seed=9)
    res2 = M.displacement_from_cw_iq(rec2, wavelength_m=LAM, dc="none", noise_variance_v2=0.2, on_ambiguous="flag")
    assert res2.noise_status == "NOT_EVALUATED" and "SNR" in res2.noise_reason and math.isnan(res2.displacement_noise_std_m) and res2.noise.status == "NOT_EVALUATED"
    assert any("NOT_EVALUATED" in w for w in res2.warnings) and res2.unwrap.noise.status == "NOT_EVALUATED"


def test_e7_nonideal_adc_pair_with_offset_and_dither_declared_or_fitted_offset_and_a_delta_scaled_bound():
    """E7 non-ideal ADC pair (a gain-offset path with offset 0.08 V on I and Q = a complex static component 0.08 + 0.08 j, TPDF dither 1 LSB, 10 bits): the (I, Q) ADCOutput pair of
    `convert_iq` is a plain SampledRecord input. Deterministic bound (DERIVED): per component |e| <= 0.5 Delta (rounding) + 1 Delta (TPDF dither), so |e| <= 1.5 sqrt(2) Delta, the
    phase error of the compensated sample is <= asin(|e| / (a - |e|)) and the mean-removed x_hat error <= 2 lambda / (4 pi) of that. The offset is the CALIBRATED value (declared) or the
    circle fit of a full arc (beta = 2.0): then |D_hat - D| <= 1.5 sqrt(2) Delta (EMPIRICAL: the fit averages the dither)."""
    cfgq = adc.ADCConfig(10, 1.0)
    delta = cfgq.step_v
    a = 0.5
    t = np.arange(N) / FS
    d = C.osc(t, 20.0e-3, FM, PHI)
    ai = lambda tt: a * np.cos(0.3 - 4.0 * math.pi * C.osc(np.asarray(tt), 20.0e-3, FM, PHI) / LAM)       # noqa: E731
    aq = lambda tt: a * np.sin(0.3 - 4.0 * math.pi * C.osc(np.asarray(tt), 20.0e-3, FM, PHI) / LAM)       # noqa: E731
    imp = NI.Impairments(gain_offset=NI.GainOffsetSpec(0.0, 0.08), dither=NI.DitherSpec("tpdf", 1.0, False, 7))
    out = NI.convert_iq(ai, aq, t, cfgq, impairments_i=imp)
    rec = R.from_adc_output(out.adc_pair, FS, 0.0)
    assert np.max(np.abs(out.i.error_v - out.i.error_v.mean())) <= 2.0 * delta                           # the realised quantizer + dither error stays inside 1.5 Delta + offset constant
    e_max = 1.5 * math.sqrt(2.0) * delta
    bound = 2.0 * LAM / (4.0 * math.pi) * math.asin(e_max / (a - e_max))
    known = M.displacement_from_cw_iq(rec, wavelength_m=LAM, dc=complex(0.08, 0.08))
    assert np.max(np.abs(known.displacement_m - (d - d.mean()))) <= bound
    fitted = M.displacement_from_cw_iq(rec, wavelength_m=LAM)
    assert fitted.dc.status == "IDENTIFIED" and abs(fitted.dc_offset - complex(0.08, 0.08)) <= e_max
    assert np.max(np.abs(fitted.displacement_m - (d - d.mean()))) <= 2.0 * bound
    assert not known.input_certified and any("certified" in w for w in known.warnings)
