"""E7 - sampler non-idealities of fmcwsim/adc_nonideal.py: sampling-clock jitter and finite aperture. SYNTHETIC.

Independence: every oracle is derived HERE from closed forms (characteristic function of the Gaussian, the boxcar mean of a
tone, exact polynomial integration, scipy.integrate.quad); no oracle calls the module under test (the module's helper
functions are compared AGAINST these re-derivations, never used as the reference). Tolerances are DERIVED in the test or
labelled EMPIRICAL.

Jitter error model (re-derived). A tone x(t) = A cos(w t + phi) sampled at t + delta, u = w delta:
    e = x(t + delta) - x(t) = -2 A sin(u/2) sin(w t + phi + u/2)
    E_phase[e^2] = 2 A^2 sin^2(u/2) = A^2 (1 - cos u),       E_phase[e^4] = 6 A^4 sin^4(u/2)    (phase uniform)
For delta ~ N(0, sigma^2), s = w sigma: E cos u = exp(-s^2/2), E cos^2 u = (1 + exp(-2 s^2)) / 2 (characteristic function), hence
    P = E[e^2] = A^2 (1 - exp(-s^2/2)),   Var(e^2) = 6 A^4 E sin^4(u/2) - P^2   (E sin^4(u/2) = E (1 - cos u)^2 / 4).
The mean of n terms has relative standard deviation sqrt(Var(e^2) / n) / P (terms independent through delta_k; the equidistributed
deterministic phases are treated as uniform: the correction is O(1/n)). The small-s limit gives sqrt(3.5 / n).
"""
import math
from fractions import Fraction

import numpy as np
import pytest
from scipy import integrate

from fmcwsim import adc
from fmcwsim import adc_nonideal as nz

EPS = float(np.finfo(float).eps)
CFG24 = adc.ADCConfig(24, 1.0)          # Delta = 2^-23 V: quantization negligible against the jitter errors tested here
FS = 1000.0
K_SIGMA = 5.0                            # 5-sigma acceptance (two-sided ~ 6e-7 per check)


def tone(f, a=0.8, phi=0.3):
    return lambda t: a * np.cos(2.0 * math.pi * f * np.asarray(t, float) + phi)


def rel_sd_of_mean_error_power(s, n):
    """Relative std of the sample mean of e^2 over n independent terms (derivation in the module docstring)."""
    q = math.exp(-0.5 * s * s)
    mean = 1.0 - q                                                  # E[1 - cos u] with A = 1
    e_sin4 = (1.0 - 2.0 * q + 0.5 * (1.0 + math.exp(-2.0 * s * s))) / 4.0
    var = 6.0 * e_sin4 - mean ** 2
    return math.sqrt(var / n) / mean


# ================================================================================================== sampling jitter
@pytest.mark.parametrize("w_sigma", [0.02, 0.3, 1.0])
def test_gaussian_jitter_error_power_matches_exact_closed_form(w_sigma):
    """The sampler error power equals A^2 (1 - exp(-s^2/2)) for ANY s = w sigma (exact, Gaussian characteristic function), not
    only to first order. Tolerance: K_SIGMA x the derived relative standard deviation of the sample mean."""
    n, f, a = 1 << 15, 97.3, 0.8
    sigma = w_sigma / (2.0 * math.pi * f)
    t = np.arange(n) / FS
    out = nz.convert(tone(f, a), t, CFG24, nz.Impairments(jitter=nz.JitterSpec("gaussian", sigma, seed=11)))
    p = float(np.mean(out.sampling_error_v ** 2))
    # oracle 1: closed form; oracle 2: direct quadrature over the Gaussian density of E_phase[e^2] = A^2 (1 - cos u)
    exact = a * a * (1.0 - math.exp(-0.5 * w_sigma ** 2))
    quad = a * a * integrate.quad(lambda d: (1.0 - math.cos(2 * math.pi * f * d)) * math.exp(-0.5 * (d / sigma) ** 2)
                                  / (sigma * math.sqrt(2 * math.pi)), -12 * sigma, 12 * sigma, epsabs=1e-14, epsrel=1e-12)[0]
    assert quad == pytest.approx(exact, rel=1e-9)
    tol = K_SIGMA * rel_sd_of_mean_error_power(w_sigma, n)
    assert abs(p / exact - 1.0) < tol, (p / exact, tol)
    assert nz.jitter_error_power_gaussian_v2(a, f, sigma) == pytest.approx(exact, rel=1e-12)


def test_jitter_limited_snr_first_order_formula():
    """SNR = (A^2/2) / P = -20 log10(2 pi f sigma_t) for 2 pi f sigma_t << 1 (first order). Here s = 0.01: the second-order
    correction of 1 - exp(-s^2/2) is s^2/4 = 2.5e-5 relative (negligible); statistical tolerance as above, in dB."""
    n, f, a = 1 << 16, 97.3, 0.8
    s = 0.01
    sigma = s / (2.0 * math.pi * f)
    t = np.arange(n) / FS
    out = nz.convert(tone(f, a), t, CFG24, nz.Impairments(jitter=nz.JitterSpec("gaussian", sigma, seed=5)))
    snr_db = 10.0 * math.log10((a * a / 2.0) / float(np.mean(out.sampling_error_v ** 2)))
    formula = -20.0 * math.log10(2.0 * math.pi * f * sigma)
    tol = K_SIGMA * rel_sd_of_mean_error_power(s, n)
    assert abs(snr_db - formula) < abs(10.0 * math.log10(1.0 - tol)) + 2.5e-5 * 4.35
    assert nz.jitter_snr_db_first_order(f, sigma) == pytest.approx(formula, abs=1e-12)
    # the same through the whole converter at 24 bits: total error = jitter + Delta^2/12 (negligible, independent)
    tot = 10.0 * math.log10((a * a / 2.0) / float(np.mean(out.error_v ** 2)))
    assert abs(tot - formula) < abs(10.0 * math.log10(1.0 - tol)) + 0.01


def test_first_order_error_model_per_sample_taylor_bound():
    """Per sample, e_k = delta_k x'(t_k) + R with |R| <= delta_k^2 max|x''| / 2 = delta_k^2 A w^2 / 2 (Taylor, rigorous). The
    float evaluation of x(t + delta) - x(t) adds <= 8 eps A."""
    n, f, a, phi = 4096, 150.0, 0.8, 0.3
    w = 2 * math.pi * f
    delta = np.random.default_rng(3).normal(0.0, 2.0e-5, n)
    t = np.arange(n) / FS
    out = nz.convert(tone(f, a, phi), t, CFG24, nz.Impairments(jitter=nz.JitterSpec("deterministic", delta_s=delta)))
    xprime = -a * w * np.sin(w * t + phi)
    resid = np.abs(out.sampling_error_v - delta * xprime)
    assert np.all(resid <= 0.5 * delta ** 2 * a * w * w + fslack(a, f, t))
    assert np.max(resid) > 0.0          # the model is first order: the bound is not vacuous only if it is nearly attained


def test_deterministic_jitter_evaluates_analog_signal_at_perturbed_instants_exactly():
    n, f = 512, 111.0
    t = np.arange(n) / FS
    delta = 1e-4 * np.sin(2 * math.pi * 0.013 * np.arange(n))
    sig = tone(f)
    out = nz.convert(sig, t, CFG24, nz.Impairments(jitter=nz.JitterSpec("deterministic", delta_s=delta)))
    assert np.array_equal(out.t_nominal_s, t)
    assert np.array_equal(out.t_actual_s, t + delta)
    assert np.array_equal(out.delta_s, delta)
    assert np.array_equal(out.v_sampler_v, sig(t + delta))          # the analog signal is evaluated at t_k'
    assert np.array_equal(out.x_v, sig(t))                          # the reference is the IDEAL sample at t_k
    assert np.array_equal(out.t_s, t)                               # the ADCOutput carries the NOMINAL grid
    assert out.active == ("jitter",)
    assert out.records["jitter"]["rms_realized_s"] == pytest.approx(float(np.sqrt(np.mean(delta ** 2))), rel=1e-12)


def test_gaussian_jitter_statistics_seed_and_whiteness():
    """delta_k ~ N(0, sigma^2) white. Derived tolerances (K_SIGMA): mean SE = sigma / sqrt(n); the sample std has relative SE
    1 / sqrt(2 n); the lag-1 autocorrelation of a white sequence has SE ~ 1 / sqrt(n); the excess kurtosis has SE sqrt(24 / n)."""
    n, sigma = 1 << 16, 3e-5
    t = np.arange(n) / FS
    spec = nz.JitterSpec("gaussian", sigma, seed=2024)
    d = nz.convert(tone(50.0), t, CFG24, nz.Impairments(jitter=spec)).delta_s
    assert abs(d.mean()) < K_SIGMA * sigma / math.sqrt(n)
    assert abs(d.std() / sigma - 1.0) < K_SIGMA / math.sqrt(2 * n)
    r1 = float(np.dot(d[:-1] - d.mean(), d[1:] - d.mean()) / np.dot(d - d.mean(), d - d.mean()))
    assert abs(r1) < K_SIGMA / math.sqrt(n)
    k = float(np.mean((d - d.mean()) ** 4) / d.var() ** 2 - 3.0)
    assert abs(k) < K_SIGMA * math.sqrt(24.0 / n)
    again = nz.convert(tone(50.0), t, CFG24, nz.Impairments(jitter=nz.JitterSpec("gaussian", sigma, seed=2024))).delta_s
    other = nz.convert(tone(50.0), t, CFG24, nz.Impairments(jitter=nz.JitterSpec("gaussian", sigma, seed=2025))).delta_s
    assert np.array_equal(d, again) and not np.array_equal(d, other)
    scaled = nz.convert(tone(50.0), t, CFG24, nz.Impairments(jitter=nz.JitterSpec("gaussian", sigma / 4, seed=2024))).delta_s
    assert np.allclose(scaled, d / 4, rtol=0, atol=1e-18)           # same seed, scaled sigma: the draw scales exactly


def test_jitter_error_vanishes_for_dc_and_grows_with_frequency():
    """x' = 0 for a DC input: no jitter error (exact). For a tone the first-order error power scales as f^2: doubling f
    quadruples it (small s; the same delta realization, so the ratio is deterministic to the second-order correction)."""
    n = 1 << 14
    t = np.arange(n) / FS
    imp = nz.Impairments(jitter=nz.JitterSpec("gaussian", 1e-5, seed=9))
    dc = nz.convert(lambda tt: np.full_like(tt, 0.4), t, CFG24, imp)
    assert np.array_equal(dc.v_sampler_v, dc.x_v)
    p1 = np.mean(nz.convert(tone(40.0), t, CFG24, imp).sampling_error_v ** 2)
    p2 = np.mean(nz.convert(tone(80.0), t, CFG24, imp).sampling_error_v ** 2)
    # s = 2 pi 80 1e-5 = 5e-3: per-sample bound of the Taylor remainder relative to the first-order term is s/ (2) ~ 2.5e-3 x few
    assert p2 / p1 == pytest.approx(4.0, rel=0.05)    # EMPIRICAL 5 % (the two tones weight the same delta_k by different phases)


def test_jitter_without_callable_is_refused_not_interpolated():
    t = np.arange(64) / FS
    x = tone(50.0)(t)
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.convert(x, t, CFG24, nz.Impairments(jitter=nz.JitterSpec("gaussian", 1e-5, seed=1)))
    assert e.value.parameter == "analog"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.convert(x, t, CFG24, nz.Impairments(aperture=nz.ApertureSpec(1e-4)))
    assert e.value.parameter == "analog"


def test_nonmonotone_jittered_instants_are_warned():
    t = np.arange(64) / FS
    delta = np.zeros(64)
    delta[10] = 3.0 / FS                                 # sample 10 is taken after sample 12
    out = nz.convert(tone(50.0), t, CFG24, nz.Impairments(jitter=nz.JitterSpec("deterministic", delta_s=delta)))
    assert any("not strictly increasing" in w for w in out.warnings)


# =============================================================================================== finite aperture
def sinc_gain(f, ta):
    x = math.pi * f * ta
    return 1.0 if x == 0 else math.sin(x) / x


def fslack(a, f, t):
    """Float slack (DERIVED): cos(theta) is evaluated at a rounded argument, |theta| <= 2 pi f max|t| + 2, so each evaluation is off by
    <= eps |theta| A (argument rounding) + eps A; the positive-weight average and the reference cos each carry it: 8 eps A (|theta| + 1)."""
    return 8.0 * EPS * a * (2.0 * math.pi * f * float(np.max(np.abs(t))) + 3.0)


def tone_bound(a, f, ta, m):
    """2 A sum_{k>=m} (pi f T_a)^(2k) / (2k)!  re-derived: the m-node Gauss-Legendre rule (positive weights, sum 1) is exact for
    degree <= 2m - 1; each omitted Taylor term of the mean is bounded by arg^(2k)/(2k)! for the rule and for the exact mean."""
    arg = math.pi * f * ta
    return 2.0 * a * float(sum(Fraction(arg) ** (2 * k) / math.factorial(2 * k) for k in range(m, m + 80)))


@pytest.mark.parametrize("f_ta", [0.05, 0.5, 1.0, 2.3])
def test_aperture_sinc_attenuation_of_a_tone_centered(f_ta):
    """mean of A cos(2 pi f t + phi) over [t - T/2, t + T/2] = A sin(pi f T) / (pi f T) cos(2 pi f t + phi) (exact). f T = 1 is a
    null. The Gauss-Legendre error is bounded by the DERIVED tone bound (+ 8 eps A float accumulation)."""
    f, a, phi, m = 100.0, 0.8, 0.3, 32
    ta = f_ta / f
    t = np.arange(256) / FS
    out = nz.convert(tone(f, a, phi), t, CFG24, nz.Impairments(aperture=nz.ApertureSpec(ta, "centered", m)))
    expected = a * sinc_gain(f, ta) * np.cos(2 * math.pi * f * t + phi)
    err = float(np.max(np.abs(out.v_sampler_v - expected)))
    assert err <= tone_bound(a, f, ta, m) + fslack(a, f, t)
    assert nz.aperture_gain(f, ta) == pytest.approx(sinc_gain(f, ta), abs=1e-15)
    if f_ta == 1.0:
        assert float(np.max(np.abs(out.v_sampler_v))) < fslack(a, f, t)      # the aperture null: nothing passes


def test_aperture_error_bound_is_valid_and_not_vacuous_for_few_nodes():
    """m = 4 nodes at f T = 0.5: the actual error is positive, below the derived bound; the convergence ESTIMATE |mean_4 - mean_8|
    differs from the true m = 4 error by at most the bound of the m = 8 rule (triangle inequality, DERIVED)."""
    f, a, phi, ta = 100.0, 0.8, 0.3, 0.5 / 100.0
    t = np.arange(256) / FS
    out = nz.convert(tone(f, a, phi), t, CFG24, nz.Impairments(aperture=nz.ApertureSpec(ta, "centered", 4)))
    expected = a * sinc_gain(f, ta) * np.cos(2 * math.pi * f * t + phi)
    err = float(np.max(np.abs(out.v_sampler_v - expected)))
    assert 0.0 < err <= tone_bound(a, f, ta, 4)
    assert nz.aperture_tone_error_bound(a, f, ta, 4) == pytest.approx(tone_bound(a, f, ta, 4), rel=1e-12)
    assert abs(out.aperture_convergence_v - err) <= tone_bound(a, f, ta, 8) + fslack(a, f, t)
    assert out.aperture_status.startswith("EVALUATED")


def test_aperture_trailing_is_the_centered_window_delayed_by_half_the_width():
    """Trailing [t - T, t] = centred window at t - T/2: value = A sinc cos(2 pi f (t - T/2) + phi) (exact)."""
    f, a, phi, ta, m = 120.0, 0.7, -0.4, 2.5e-3, 32
    t = np.arange(256) / FS + 0.01
    out = nz.convert(tone(f, a, phi), t, CFG24, nz.Impairments(aperture=nz.ApertureSpec(ta, "trailing", m)))
    expected = a * sinc_gain(f, ta) * np.cos(2 * math.pi * f * (t - 0.5 * ta) + phi)
    assert float(np.max(np.abs(out.v_sampler_v - expected))) <= tone_bound(a, f, ta, m) + fslack(a, f, t)
    cen = nz.convert(tone(f, a, phi), t - 0.5 * ta, CFG24, nz.Impairments(aperture=nz.ApertureSpec(ta, "centered", m)))
    assert np.allclose(out.v_sampler_v, cen.v_sampler_v, rtol=0, atol=fslack(a, f, t))


@pytest.mark.parametrize("position", ["centered", "trailing"])
def test_aperture_is_exact_for_polynomials_up_to_degree_2m_minus_1(position):
    """A Gauss-Legendre rule with m nodes integrates degree <= 2m - 1 exactly: a degree-5 polynomial with m = 3 nodes. The oracle
    integrates the polynomial exactly with numpy.polynomial (antiderivative); tolerance = float rounding, 64 eps of the scale."""
    from numpy.polynomial import polynomial as P
    coef = np.array([0.3, -1.2, 2.0, 0.7, -0.5, 0.9])
    ta, m = 0.4, 3
    t = np.linspace(0.0, 1.0, 41)
    out = nz.convert(lambda tt: P.polyval(tt, coef), t, CFG24, nz.Impairments(aperture=nz.ApertureSpec(ta, position, m)))
    anti = P.polyint(coef)
    lo = t - 0.5 * ta if position == "centered" else t - ta
    hi = t + 0.5 * ta if position == "centered" else t
    expected = (P.polyval(hi, anti) - P.polyval(lo, anti)) / ta
    assert np.allclose(out.v_sampler_v, expected, rtol=0, atol=64 * EPS * 5.0)


def test_aperture_numeric_integration_of_a_general_signal_against_quad():
    """A non-polynomial, non-tone signal against scipy.integrate.quad per sample. EMPIRICAL tolerance 1e-9 (V), supported by the
    module's own convergence estimate being below it (Gauss-Legendre converges geometrically for this analytic signal)."""
    def sig(t):
        t = np.asarray(t, float)
        return np.exp(-(((t - 0.5) / 0.08) ** 2)) + 0.3 * np.sin(40.0 * t * t)
    ta = 0.05
    t = np.linspace(0.3, 0.7, 25)
    out = nz.convert(sig, t, CFG24, nz.Impairments(aperture=nz.ApertureSpec(ta, "centered", 48)))
    ref = np.array([integrate.quad(lambda s: float(sig(s)), c - ta / 2, c + ta / 2, epsabs=1e-13, epsrel=1e-13, limit=200)[0] / ta
                    for c in t])
    assert float(np.max(np.abs(out.v_sampler_v - ref))) < 1e-9
    assert out.aperture_convergence_v < 1e-9


def test_aperture_zero_width_is_the_ideal_sampler_bit_for_bit():
    t = np.arange(300) / FS
    a = nz.convert(tone(77.0), t, CFG24, nz.Impairments(aperture=nz.ApertureSpec(0.0, "trailing", 5)))
    b = nz.convert(tone(77.0), t, CFG24)
    assert a.active == () and np.array_equal(a.codes, b.codes) and np.array_equal(a.error_v, b.error_v)
    assert np.isnan(a.aperture_convergence_v)


def test_aperture_with_jitter_centres_the_window_on_the_perturbed_instant():
    f, a, phi, ta, m = 90.0, 0.8, 0.2, 3e-3, 32
    t = np.arange(200) / FS
    delta = np.random.default_rng(1).normal(0, 5e-5, 200)
    out = nz.convert(tone(f, a, phi), t, CFG24, nz.Impairments(jitter=nz.JitterSpec("deterministic", delta_s=delta),
                                                               aperture=nz.ApertureSpec(ta, "centered", m)))
    expected = a * sinc_gain(f, ta) * np.cos(2 * math.pi * f * (t + delta) + phi)
    assert float(np.max(np.abs(out.v_sampler_v - expected))) <= tone_bound(a, f, ta, m) + fslack(a, f, t)
    assert out.active == ("jitter", "aperture")


def test_aperture_evaluation_bound_is_refused_by_name():
    t = np.arange(1 << 20) / FS
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.convert(tone(50.0), t, CFG24, nz.Impairments(aperture=nz.ApertureSpec(1e-4, "centered", 64)))
    assert e.value.parameter == "aperture.n_nodes"


@pytest.mark.parametrize("kwargs,param", [
    (dict(kind="gaussian", sigma_s=0.0, seed=1), "jitter.sigma_s"),
    (dict(kind="gaussian", sigma_s=1e-5), "jitter.seed"),
    (dict(kind="gaussian", sigma_s=1e-5, seed=True), "jitter.seed"),
    (dict(kind="gaussian", sigma_s=1e-5, seed=1, delta_s=[0.0]), "jitter.delta_s"),
    (dict(kind="none", sigma_s=1e-5), "jitter.kind"),
    (dict(kind="none", seed=3), "jitter.kind"),
    (dict(kind="deterministic"), "jitter.delta_s"),
    (dict(kind="deterministic", delta_s=[0.0, np.nan]), "jitter.delta_s"),
    (dict(kind="deterministic", delta_s=[0.0], sigma_s=1e-5), "jitter.kind"),
    (dict(kind="wobble"), "jitter.kind"),
    (dict(kind="gaussian", sigma_s=-1.0, seed=1), "jitter.sigma_s"),
    (dict(kind="gaussian", sigma_s=float("inf"), seed=1), "jitter.sigma_s"),
])
def test_jitter_spec_refusals_name_the_parameter(kwargs, param):
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.JitterSpec(**kwargs)
    assert e.value.parameter == param


def test_deterministic_jitter_length_mismatch_is_refused():
    t = np.arange(10) / FS
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.convert(tone(50.0), t, CFG24, nz.Impairments(jitter=nz.JitterSpec("deterministic", delta_s=np.zeros(9))))
    assert e.value.parameter == "jitter.delta_s"


@pytest.mark.parametrize("kwargs,param", [
    (dict(t_a_s=-1e-3), "aperture.t_a_s"), (dict(t_a_s=float("nan")), "aperture.t_a_s"),
    (dict(t_a_s=1e-3, position="leading"), "aperture.position"), (dict(t_a_s=1e-3, n_nodes=1), "aperture.n_nodes"),
    (dict(t_a_s=1e-3, n_nodes=5000), "aperture.n_nodes"), (dict(t_a_s=1e-3, n_nodes=True), "aperture.n_nodes")])
def test_aperture_spec_refusals_name_the_parameter(kwargs, param):
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.ApertureSpec(**kwargs)
    assert e.value.parameter == param


def test_nonfinite_analog_values_are_refused_not_replaced():
    t = np.arange(32) / FS
    def bad(tt):
        x = tone(50.0)(tt)
        x[5] = np.nan
        return x
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.convert(bad, t, CFG24)
    assert e.value.parameter == "analog"


