"""E7 - conditional ENOB characterization (sine fit, SINAD, ENOB) of fmcwsim/adc_nonideal.py. SYNTHETIC.

ENOB here is a conditional characterization of SIMULATED impairments, never a hardware property. Independence: every oracle is derived
HERE: (1) for coherent sampling the three columns {cos, sin, 1} of the fit are exactly orthogonal, so the least-squares coefficients are direct
sums (no solver); (2) a brute-force phase average of the quantization error (own floor-based quantizer, 2^22 phases); (3) closed forms for
Gaussian-noise-limited and jitter-limited SINAD; (4) a Cramer-Rao bound from a numerically built Fisher matrix with hand-derived derivatives.

Derivations used below.
* Exact identity: ENOB_formula = (SINAD_dB - 10 log10 1.5) / (20 log10 2) = 1/2 log2(A^2 / (3 P)); ENOB_noise_equivalent = log2(FS / sqrt(12 P))
  = 1/2 log2((FS/2)^2 / (3 P)); hence ENOB_formula = ENOB_noise_equivalent + log2(A / (FS/2)) for ANY amplitude A (P = noise power).
* Jitter-limited SINAD of the FIT. x(t + delta) = A cos(theta + u), u = w delta ~ N(0, s^2): the part correlated with cos(theta) is A q cos(theta),
  q = E cos u = exp(-s^2/2); the remainder has power (A^2 / 2)(1 - q^2). A fit of a sine therefore sees signal power A^2 q^2 / 2 and noise
  power A^2 (1 - q^2) / 2: SINAD = q^2 / (1 - q^2) = 1 / (exp(s^2) - 1) ~ 1 / s^2 (first order, -20 log10 s dB).
* Gaussian-noise-limited SINAD: a Gaussian dither of std sigma_d (LSB) >= 1 makes the total error power sigma_d^2 Delta^2 + Delta^2 / 12 (Poisson tail
  <= (4 sigma_d^2 + 1/pi^2) exp(-2 pi^2 sigma_d^2) Delta^2: 1e-34 for sigma_d = 2).
* Non-subtractive TPDF dither of 1 LSB peak: total error power Delta^2 / 4 for every input (tests/test_ext_e7_dither.py).
Statistical tolerances: K = 5 standard errors; the relative standard error of a noise power from n samples is sqrt((kurtosis - 1) / n).
"""
import math

import numpy as np
import pytest

from fmcwsim import adc
from fmcwsim import adc_nonideal as nz
from fmcwsim import adc_noise            # only SINE_BOUND_COEF (Stage 7.3, in-project DERIVED bound) is used, as a cross-reference

K = 5.0
FS = 1000.0
C_DB = 20.0 * math.log10(2.0)
D1P5 = 10.0 * math.log10(1.5)


def coherent(n, target=97.0):
    f, m = nz.coherent_frequency(FS, n, target)
    return f, m


def tone_levels(a, f, phi=0.0, dc=0.0):
    return lambda t: dc + a * np.cos(2.0 * math.pi * f * np.asarray(t, float) + phi)


def orthogonal_projection_oracle(levels, t, f):
    """Coherent sampling (M not a multiple of n / 2): sum cos = sum sin = sum cos sin = 0, sum cos^2 = sum sin^2 = n/2, so the LS coefficients
    are direct sums. Returns (a, b, c, signal_power, noise_power with n - 3 degrees of freedom)."""
    n = levels.size
    w = 2 * math.pi * f
    cs, sn = np.cos(w * t), np.sin(w * t)
    a, b, c = 2.0 / n * np.sum(levels * cs), 2.0 / n * np.sum(levels * sn), levels.mean()
    res = levels - (a * cs + b * sn + c)
    return a, b, c, 0.5 * (a * a + b * b), float(np.sum(res ** 2) / (n - 3))


# ======================================================================================================= ideal quantizer
@pytest.mark.parametrize("nbits,n", [(8, 1 << 14), (12, 1 << 18)])   # n > 100 A / Delta: the Euler-Maclaurin bound below needs it (2^18 for 12 bits)
def test_ideal_quantizer_sine_fit_equals_closed_form_projection_and_enob_close_to_n(nbits, n):
    cfg = adc.ADCConfig(nbits, 1.0)
    d = cfg.step_v
    amp = 1.0 - d                                            # largest amplitude whose peak stays in the no-overload range
    f, m = coherent(n)
    res = nz.characterize_enob(cfg, fs_hz=FS, n=n, amplitude_v=amp, frequency_hz=f, phase_rad=0.4)
    out = res.output
    assert out.n_saturated == 0 and out.active == () and res.conditions["coherent"] is True
    t = np.arange(n) / FS
    # --- (1) the fit equals the closed-form orthogonal projection (float tolerance 1e-9 relative)
    a, b, c, ps, pn = orthogonal_projection_oracle(out.level_v, t, f)
    assert res.fit.signal_power_v2 == pytest.approx(ps, rel=1e-9) and res.fit.noise_power_v2 == pytest.approx(pn, rel=1e-8)
    assert res.fit.offset_v == pytest.approx(c, abs=1e-12) and res.fit.amplitude_v == pytest.approx(math.hypot(a, b), rel=1e-12)
    assert res.fit.phase_rad == pytest.approx(math.atan2(-b, a), abs=1e-12)
    assert res.sinad_db == pytest.approx(10 * math.log10(ps / pn), abs=1e-7)
    # --- (2) the finite-record noise power against the brute-force phase average P_inf, rigorous Euler-Maclaurin bound
    th = (np.arange(1 << 22) + 0.5) / (1 << 22) * 2 * math.pi
    x = amp * np.cos(th)
    p_inf = float(np.mean((np.floor(x / d + 0.5) * d - x) ** 2))
    h = 2 * math.pi / n
    n_kinks, j_max, f2 = 4 * amp / d + 4, 2 * d * amp, 2 * amp ** 2 + d * amp
    em = (h * h / 8.0) * (n_kinks * j_max + 2 * math.pi * f2) / (2 * math.pi)       # |P_n - P_inf| <= em (trapezoid, kinks + curvature)
    phase = 2 * math.pi * f * t
    e_k = out.level_v - amp * np.cos(phase + 0.4)                       # the TRUE error of the converter (truth known to the test only)
    p_n = float(np.mean(e_k ** 2))
    assert abs(p_n - p_inf) <= em                                       # DERIVED bound holds ...
    assert em < 0.02 * d * d / 12                                       # ... and is not vacuous (precondition on n)
    # the fit removes the fundamental / DC components of the error: exact algebra, since amp cos(w t + 0.4) + 0 lies in the fit space
    a_e, b_e, c_e = 2 / n * np.sum(e_k * np.cos(phase)), 2 / n * np.sum(e_k * np.sin(phase)), float(e_k.mean())
    pn_from_truth = (p_n - 0.5 * (a_e ** 2 + b_e ** 2) - c_e ** 2) * n / (n - 3)
    assert res.fit.noise_power_v2 == pytest.approx(pn_from_truth, rel=1e-6)
    # --- (3) ENOB ~ N: |P - Delta^2/12| / (Delta^2/12) <= SINE_BOUND_COEF sqrt(Delta / A) (Stage 7.3 bound on P_inf) + the finite-record em
    r = adc_noise.SINE_BOUND_COEF * math.sqrt(d / amp) + em / (d * d / 12)
    assert abs(p_inf / (d * d / 12) - 1.0) <= adc_noise.SINE_BOUND_COEF * math.sqrt(d / amp)
    assert abs(res.enob_noise_equivalent - nbits) <= 0.5 * abs(math.log2(1 - r)) + 0.5 * abs(math.log2(1 + r)) + 1e-9
    # --- (4) exact identity between the two ENOB forms and the formula
    assert res.enob == pytest.approx(res.enob_noise_equivalent + math.log2(res.fit.amplitude_v / (cfg.full_scale_v / 2)), abs=1e-12)
    assert res.enob == pytest.approx((res.sinad_db - 1.76) / 6.02, abs=0.002)        # the printed constants agree to the rounding
    assert abs(res.enob - (nbits + math.log2(amp))) < 0.1                            # near full scale: ENOB ~ N (ideal quantizer)
    assert res.fit.cycles == pytest.approx(f * (n - 1) / FS, abs=1e-9)          # cycles between the first and the last sample
    assert res.conditions["cycles"] == pytest.approx(m, abs=1e-9)


def test_enob_formula_understates_a_low_amplitude_input_noise_equivalent_does_not():
    """Same ideal 10-bit ADC, sine of A = FS/8: SINAD drops by 20 log10(4) = 12 dB, the full-scale-referred ENOB by 2 bits, the noise-equivalent
    ENOB stays ~N (the identity above), and a warning says so."""
    cfg = adc.ADCConfig(10, 1.0)
    n = 1 << 14
    f, _ = coherent(n)
    full = nz.characterize_enob(cfg, fs_hz=FS, n=n, amplitude_v=1.0 - cfg.step_v, frequency_hz=f)
    low = nz.characterize_enob(cfg, fs_hz=FS, n=n, amplitude_v=0.125, frequency_hz=f)
    assert full.sinad_db - low.sinad_db == pytest.approx(20 * math.log10((1 - cfg.step_v) / 0.125), abs=0.5)    # DERIVED: the two Stage 7.3 bounds (4.6 % at A = FS/8, 1.6 % at full scale) differ by <= 0.4 dB; + finite record
    assert abs(low.enob_noise_equivalent - full.enob_noise_equivalent) < 0.1
    assert full.enob - low.enob == pytest.approx(math.log2((1 - cfg.step_v) / 0.125), abs=0.1)
    assert any("understates" in w for w in low.warnings) and not any("understates" in w for w in full.warnings)
    assert low.conditions["amplitude_over_half_full_scale"] == pytest.approx(0.125)


# ====================================================================================== degraded converters with analytic SINAD
def test_gaussian_noise_limited_adc_has_analytic_sinad():
    """12-bit ADC with Gaussian dither of 2 LSB rms (a stand-in for ADC thermal noise): error power = (4 + 1/12) Delta^2 (Poisson tail 1e-34).
    SINAD = (A^2 / 2) / P exactly; the fit's noise estimate has relative SE sqrt(2 / (n - 3)) (Gaussian white noise, chi-square), the signal
    estimate A_hat^2 / 2 has bias 2 P / n (negligible). ENOB_ne = log2(FS / sqrt(12 P))."""
    cfg = adc.ADCConfig(12, 1.0)
    d = cfg.step_v
    n, a = 1 << 15, 0.9
    f, _ = coherent(n, 123.0)
    p = (4.0 + 1.0 / 12.0) * d * d
    expected_db = 10 * math.log10(a * a / 2 / p)
    for seed in (1, 2):
        r = nz.characterize_enob(cfg, nz.Impairments(dither=nz.DitherSpec("gaussian", 2.0, seed=seed)),
                                 fs_hz=FS, n=n, amplitude_v=a, frequency_hz=f)
        tol = K * math.sqrt(2.0 / (n - 3))
        assert abs(r.fit.noise_power_v2 / p - 1.0) < tol
        assert abs(r.sinad_db - expected_db) < abs(10 * math.log10(1 - tol)) + 0.01
        assert abs(r.enob_noise_equivalent - math.log2(cfg.full_scale_v / math.sqrt(12 * p))) < 0.5 * abs(math.log2(1 - tol)) + 1e-3
        assert r.conditions["active_impairments"] == ("dither",)


def test_tpdf_dither_costs_exactly_log2_sqrt3_bits_noise_equivalent():
    """Non-subtractive TPDF of 1 LSB peak: total error power Delta^2 / 4 for every input -> ENOB_ne = N - 1/2 log2 3 = N - 0.7925 (exact).
    The error is not Gaussian but bounded; the relative SE sqrt((kurtosis - 1) / n) with kurtosis <= 3 is used: sqrt(2 / n)."""
    cfg = adc.ADCConfig(12, 1.0)
    n = 1 << 15
    f, _ = coherent(n, 77.0)
    r = nz.characterize_enob(cfg, nz.Impairments(dither=nz.DitherSpec("tpdf", 1.0, seed=6)), fs_hz=FS, n=n,
                             amplitude_v=1.0 - cfg.step_v, frequency_hz=f)
    tol = K * math.sqrt(2.0 / n)
    assert abs(r.fit.noise_power_v2 / (cfg.step_v ** 2 / 4) - 1.0) < tol
    assert abs(r.enob_noise_equivalent - (12 - 0.5 * math.log2(3))) < 0.5 * abs(math.log2(1 - tol)) + 1e-3
    sub = nz.characterize_enob(cfg, nz.Impairments(dither=nz.DitherSpec("tpdf", 1.0, True, seed=6)), fs_hz=FS, n=n,
                               amplitude_v=1.0 - cfg.step_v, frequency_hz=f)
    # subtractive dither returns the error to the quantizer's uniform Delta^2 / 12 (independent of the input)
    assert abs(sub.fit.noise_power_v2 / (cfg.step_v ** 2 / 12) - 1.0) < tol
    assert sub.enob_noise_equivalent > r.enob_noise_equivalent + 0.7


@pytest.mark.parametrize("s", [0.05, 0.3])
def test_jitter_limited_sinad_of_the_fit_is_exactly_one_over_exp_s2_minus_one(s):
    """24-bit ADC (quantization negligible), Gaussian jitter sigma_t with s = 2 pi f sigma_t: SINAD_fit = 1 / (exp(s^2) - 1) (derived in the module
    docstring); first order -20 log10 s. The noise power has relative SE ~ sqrt((kappa - 1) / n) with kappa = 4.5 (small s: u^4 and sin^4 factors),
    giving 3.5 / n; for s = 0.3 the exact kurtosis is within 2 % of that (the (1 - q^2) correction), covered by the factor 1.1."""
    cfg = adc.ADCConfig(24, 1.0)
    n = 1 << 15
    f, _ = coherent(n, 150.0)
    sigma = s / (2 * math.pi * f)
    r = nz.characterize_enob(cfg, nz.Impairments(jitter=nz.JitterSpec("gaussian", sigma, seed=31)), fs_hz=FS, n=n, amplitude_v=0.8,
                             frequency_hz=f)
    expected = 1.0 / math.expm1(s * s)
    tol = 1.1 * K * math.sqrt(3.5 / n) + 2 * K * s / math.sqrt(n)
    assert abs(10 ** (r.sinad_db / 10) / expected - 1.0) < tol
    if s == 0.05:
        assert r.sinad_db == pytest.approx(-20 * math.log10(s), abs=0.1)         # first-order law within the 2nd-order + statistical error
    assert r.conditions["active_impairments"] == ("jitter",)
    assert r.conditions["impairment_records"]["jitter"]["sigma_s"] == sigma


def test_dc_offset_and_gain_error_do_not_change_the_jitter_limited_sinad_but_scale_the_noise():
    """Jitter error x(t + delta) - x(t) does not contain the DC level: an offset in the stimulus leaves the fit SINAD unchanged (float 1e-6 dB);
    a gain error scales signal AND noise by (1 + eps): SINAD unchanged, noise power x (1 + eps)^2, so ENOB_ne changes by -log2(1 + eps) exactly."""
    cfg = adc.ADCConfig(24, 2.0)
    n = 1 << 14
    f, _ = coherent(n, 111.0)
    sigma = 0.1 / (2 * math.pi * f)
    jit = nz.JitterSpec("gaussian", sigma, seed=4)
    base = nz.characterize_enob(cfg, nz.Impairments(jitter=jit), fs_hz=FS, n=n, amplitude_v=0.7, frequency_hz=f)
    off = nz.characterize_enob(cfg, nz.Impairments(jitter=jit), fs_hz=FS, n=n, amplitude_v=0.7, frequency_hz=f, dc_offset_v=0.3)
    assert off.sinad_db == pytest.approx(base.sinad_db, abs=1e-6)
    assert off.fit.offset_v == pytest.approx(0.3, abs=1e-3)
    eps = 0.25
    gain = nz.characterize_enob(cfg, nz.Impairments(jitter=jit, gain_offset=nz.GainOffsetSpec(eps, 0.0)), fs_hz=FS, n=n,
                                amplitude_v=0.7, frequency_hz=f)
    assert gain.sinad_db == pytest.approx(base.sinad_db, abs=1e-6)
    assert gain.fit.noise_power_v2 / base.fit.noise_power_v2 == pytest.approx((1 + eps) ** 2, rel=1e-6)
    assert gain.enob_noise_equivalent - base.enob_noise_equivalent == pytest.approx(-math.log2(1 + eps), abs=1e-6)
    assert gain.conditions["active_impairments"] == ("jitter", "gain_offset")


def test_saturation_collapses_the_sinad_and_is_reported():
    cfg = adc.ADCConfig(10, 1.0)
    n = 1 << 13
    f, _ = coherent(n)
    ok = nz.characterize_enob(cfg, fs_hz=FS, n=n, amplitude_v=0.95, frequency_hz=f)
    clip = nz.characterize_enob(cfg, fs_hz=FS, n=n, amplitude_v=1.2, frequency_hz=f)
    assert clip.output.n_saturated > 0 and clip.conditions["n_saturated"] == clip.output.n_saturated
    assert any("saturated" in w for w in clip.warnings)
    assert clip.sinad_db < ok.sinad_db - 10.0                # EMPIRICAL: 20 % overdrive costs > 10 dB (the clipped-peak error dominates)
    assert ok.output.n_saturated == 0


# ================================================================================================ fit estimators (4-parameter)
def test_four_parameter_fit_recovers_frequency_within_the_cramer_rao_bound():
    """White Gaussian noise (dither sigma_d = 3 LSB on a 12-bit ADC). CRB of omega from the Fisher matrix J^T J / sigma^2 with J the hand-derived
    Jacobian of s = a cos(w tau) + b sin(w tau) + c; the LS estimate of a Gaussian problem is efficient at this SNR, so |f_hat - f| <= K sigma_f.
    The 4-parameter SSE is not larger than the 3-parameter SSE at the true frequency (nested models)."""
    cfg = adc.ADCConfig(12, 1.0)
    d = cfg.step_v
    n, a, phi = 1 << 14, 0.8, 0.9
    f_true = 101.3731                                          # NON-coherent on purpose: the 4-parameter fit needs no coherence
    imp = nz.Impairments(dither=nz.DitherSpec("gaussian", 3.0, seed=12))
    r3 = nz.characterize_enob(cfg, imp, fs_hz=FS, n=n, amplitude_v=a, frequency_hz=f_true, phase_rad=phi, coherent=False)
    r4 = nz.characterize_enob(cfg, imp, fs_hz=FS, n=n, amplitude_v=a, frequency_hz=f_true, phase_rad=phi, coherent=False, n_parameters=4)
    sigma2 = (9.0 + 1.0 / 12.0) * d * d
    t = np.arange(n) / FS
    w = 2 * math.pi * f_true
    aa, bb = a * math.cos(phi), -a * math.sin(phi)           # a cos(w t + phi) = aa cos(w t) + bb sin(w t)
    jac = np.column_stack((np.cos(w * t), np.sin(w * t), np.ones(n), t * (-aa * np.sin(w * t) + bb * np.cos(w * t))))
    crb_w = np.linalg.inv(jac.T @ jac / sigma2)[3, 3]
    sigma_f = math.sqrt(crb_w) / (2 * math.pi)
    assert r4.fit.converged and r4.fit.n_parameters == 4 and r4.fit.iterations >= 1
    assert abs(r4.fit.frequency_hz - f_true) <= K * sigma_f
    assert sigma_f < 1e-3 * FS / n * 100                       # sanity: the bound is a small fraction of the bin width FS / n = 0.061 Hz
    assert np.sum(r4.fit.residual_v ** 2) <= np.sum(r3.fit.residual_v ** 2) * (1 + 1e-12)
    # SINAD of the two fits agree to the (n - 4) / (n - 3) factor and the tiny SSE reduction
    assert abs(r4.sinad_db - r3.sinad_db) < 0.01


def test_four_parameter_fit_uses_the_fft_initial_estimate_when_no_frequency_is_given():
    cfg = adc.ADCConfig(16, 1.0)
    n = 1 << 13
    f_true = 83.2917
    t = np.arange(n) / FS
    out = nz.convert(tone_levels(0.7, f_true, 0.2), t, cfg)
    fit = nz.fit_sine(out.level_v, out.t_s, n_parameters=4)
    assert fit.converged and abs(fit.frequency_hz - f_true) < 1e-5
    assert fit.amplitude_v == pytest.approx(0.7, abs=1e-4)
    assert fit.phase_rad == pytest.approx(0.2, abs=1e-4)


def test_three_parameter_fit_of_a_noiseless_tone_recovers_amplitude_phase_offset():
    n = 4096
    t = np.arange(n) / FS + 0.37
    x = 0.25 + 0.6 * np.cos(2 * math.pi * 60.5 * t + 0.8)
    fit = nz.fit_sine(x, t, frequency_hz=60.5)
    tau0 = t[0]
    # phase refers to tau = t - t[0]: phi_fit = 0.8 + 2 pi f t[0]
    expected_phi = math.atan2(math.sin(0.8 + 2 * math.pi * 60.5 * tau0), math.cos(0.8 + 2 * math.pi * 60.5 * tau0))
    assert fit.amplitude_v == pytest.approx(0.6, abs=1e-12) and fit.offset_v == pytest.approx(0.25, abs=1e-12)
    assert fit.phase_rad == pytest.approx(expected_phi, abs=1e-10)
    assert fit.residual_rms_v < 1e-12 and math.isfinite(fit.sinad_db) and fit.sinad_db > 200


# ====================================================================================================== helpers and refusals
@pytest.mark.parametrize("n", [64, 1000, 4096, 1 << 14, 9999])
@pytest.mark.parametrize("target", [3.0, 97.0, 301.7, 499.0])
def test_coherent_frequency_is_nearest_with_coprime_cycle_count(n, target):
    f, m = nz.coherent_frequency(FS, n, target)
    assert math.gcd(m, n) == 1 and 1 <= m < n / 2 and f == m * FS / n
    best = min((abs(mm * FS / n - target), mm) for mm in range(1, (n + 1) // 2) if math.gcd(mm, n) == 1 and mm < n / 2)
    assert abs(f - target) == pytest.approx(best[0], abs=1e-12)


def test_non_coherent_frequency_is_refused_and_the_remedy_is_named():
    cfg = adc.ADCConfig(8, 1.0)
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.characterize_enob(cfg, fs_hz=FS, n=4096, amplitude_v=0.9, frequency_hz=100.0)       # M = 409.6
    assert e.value.parameter == "frequency_hz" and "coherent" in str(e.value)
    with pytest.raises(nz.ADCNonidealRefusal) as e:                                           # M = 512 shares a factor with n
        nz.characterize_enob(cfg, fs_hz=FS, n=4096, amplitude_v=0.9, frequency_hz=125.0)
    assert e.value.parameter == "frequency_hz"
    ok = nz.characterize_enob(cfg, fs_hz=FS, n=4096, amplitude_v=0.9, frequency_hz=100.0, coherent=False)
    assert ok.conditions["coherent"] is False and any("non-coherent" in w for w in ok.warnings)


@pytest.mark.parametrize("kwargs,param", [
    (dict(fs_hz=-1.0, n=1024, amplitude_v=0.5, frequency_hz=50.0), "fs_hz"),
    (dict(fs_hz=1000.0, n=4, amplitude_v=0.5, frequency_hz=50.0), "n"),
    (dict(fs_hz=1000.0, n=1024, amplitude_v=0.0, frequency_hz=50.0), "amplitude_v"),
    (dict(fs_hz=1000.0, n=1024, amplitude_v=0.5, frequency_hz=600.0), "frequency_hz"),
    (dict(fs_hz=1000.0, n=1024, amplitude_v=0.5, frequency_hz=50.0, n_parameters=5), "n_parameters"),
])
def test_characterization_refusals(kwargs, param):
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.characterize_enob(adc.ADCConfig(8, 1.0), coherent=False, **kwargs)
    assert e.value.parameter == param


def test_fit_sine_refusals():
    t = np.arange(64) / FS
    x = np.cos(2 * math.pi * 50 * t)
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.fit_sine(x, t, n_parameters=3)                                  # 3-parameter fit needs the frequency
    assert e.value.parameter == "frequency_hz"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.fit_sine(x, t, frequency_hz=FS / 2)                             # sin column vanishes: rank deficient
    assert e.value.parameter == "frequency_hz"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.fit_sine(x[:5], t[:5], frequency_hz=50.0)
    assert e.value.parameter == "levels_v"
    tt = t.copy()
    tt[10] += 0.0004                                                       # non-uniform: the FFT initial estimate is refused
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.fit_sine(x, tt, n_parameters=4)
    assert e.value.parameter == "frequency_hz"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.fit_sine(x, t[:-1], frequency_hz=50.0)
    assert e.value.parameter == "levels_v"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.fit_sine(x, t, frequency_hz=50.0, n_parameters=2)
    assert e.value.parameter == "n_parameters"


def test_enob_helpers_closed_forms():
    assert nz.enob_from_sinad_db(10 * 20 * math.log10(2.0) + 10 * math.log10(1.5)) == pytest.approx(10.0, abs=1e-12)
    assert nz.enob_from_sinad_db(6.02 * 10 + 1.76) == pytest.approx(10.0, abs=2e-3)       # the printed rounded constants
    cfg = adc.ADCConfig(10, 1.0)
    # noise power of an ideal ADC Delta^2 / 12 -> ENOB_ne = N exactly
    assert nz.enob_noise_equivalent(cfg.step_v ** 2 / 12, cfg) == pytest.approx(10.0, abs=1e-12)
    with pytest.raises(nz.ADCNonidealRefusal):
        nz.enob_noise_equivalent(0.0, cfg)


def test_result_labels_scope_and_validity_text():
    cfg = adc.ADCConfig(8, 1.0)
    f, _ = coherent(1024)
    r = nz.characterize_enob(cfg, fs_hz=FS, n=1024, amplitude_v=0.9, frequency_hz=f)
    assert r.label == "SYNTHETIC" and r.fit.label == "SYNTHETIC" and r.output.label == "SYNTHETIC"
    assert "never a hardware property" in r.validity_note and "UNKNOWN" in r.validity_note
    assert "laboratory ADC UNKNOWN" in r.conditions["reference"]
    assert r.conditions["fit_parameters"] == 3 and "N=8" in r.conditions["adc"]
    assert nz.KINDS["enob"].startswith("estimate")

def test_four_parameter_fit_refusals_not_converged_and_outside_the_main_lobe(monkeypatch):
    """(a) A non-converged Gauss-Newton iteration is a refusal naming frequency_hz (never a silently wrong frequency): with the iteration budget cut to
    one step, a noise-free non-coherent tone started 0.3 bin off cannot meet the 1e-9 x resolution stop rule. (b) Started 2 % off (8 bins) the iteration
    'converges' to a spurious minimum (a sidelobe of the Dirichlet kernel, amplitude 0.03 V instead of 0.8 V): the guard refuses a fit more than 1 FFT bin from the spectral peak."""
    n = 4096
    t = np.arange(n) / FS
    f0 = 101.37
    x = 0.8 * np.cos(2 * math.pi * f0 * t + 0.3)
    bin_hz = FS / (n - 1)                                          # 1 / T_obs
    ok = nz.fit_sine(x, t, frequency_hz=f0 + 0.3 * bin_hz, n_parameters=4)
    assert ok.converged and ok.iterations > 1 and abs(ok.frequency_hz - f0) < 1e-9 and ok.amplitude_v == pytest.approx(0.8, abs=1e-9)
    assert ok.main_lobe_check.startswith("EVALUATED")
    assert nz.fit_sine(x, t, frequency_hz=f0, n_parameters=3).main_lobe_check.startswith("NOT_APPLICABLE")
    tn = t.copy(); tn[7] += 1e-4                                      # non-uniform grid: the check is NOT_EVALUATED, stated
    assert nz.fit_sine(0.8 * np.cos(2 * math.pi * f0 * tn + 0.3), tn, frequency_hz=f0 + 0.3 * bin_hz, n_parameters=4).main_lobe_check.startswith("NOT_EVALUATED")
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.fit_sine(x, t, frequency_hz=f0 * 1.02, n_parameters=4)
    assert e.value.parameter == "frequency_hz" and "FFT bin" in str(e.value)
    with monkeypatch.context() as m:
        m.setattr(nz, "SINE_FIT_MAX_ITERATIONS", 1)
        with pytest.raises(nz.ADCNonidealRefusal) as e:
            nz.fit_sine(x, t, frequency_hz=f0 + 0.3 * bin_hz, n_parameters=4)
    assert e.value.parameter == "frequency_hz" and "did not converge" in str(e.value)

def test_unipolar_adc_enob_close_to_n_with_a_dc_centred_stimulus():
    """Unipolar 10-bit ADC (FS = V_ref, half FS = V_ref / 2): sine centred at V_ref / 2 - Delta / 2 with amplitude V_ref / 2 - Delta stays inside the
    no-overload range. |ENOB_ne - N| <= 1/2 |log2(1 -+ r)| with r = SINE_BOUND_COEF sqrt(Delta / A) (Stage 7.3 bound, 2.3 %) + the finite-record term
    (<= 0.3 % at n = 2^16 > 100 A / Delta): < 0.05 bit."""
    cfg = adc.ADCConfig(10, 1.0, "unipolar")
    d = cfg.step_v
    n = 1 << 16
    f, _ = coherent(n, 131.0)
    amp = 0.5 - d
    r = nz.characterize_enob(cfg, fs_hz=FS, n=n, amplitude_v=amp, frequency_hz=f, dc_offset_v=0.5 - 0.5 * d)
    assert r.output.n_saturated == 0 and r.output.codes.min() >= 0 and r.output.codes.max() <= 1023
    rb = adc_noise.SINE_BOUND_COEF * math.sqrt(d / amp) + 0.003
    assert abs(r.enob_noise_equivalent - 10) <= 0.5 * abs(math.log2(1 - rb)) + 0.5 * abs(math.log2(1 + rb)) < 0.05
    assert r.conditions["amplitude_over_half_full_scale"] == pytest.approx(amp / 0.5)
    assert r.fit.offset_v == pytest.approx(0.5 - 0.5 * d, abs=d / 100)



