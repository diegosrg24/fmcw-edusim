"""Stage 7.3 (fmcwsim/adc_noise.py): quantization noise versus analog noise. Independent oracles. SYNTHETIC.

Oracles are written here and never call the function they check:
* exact rationals (fractions.Fraction, decimal.Decimal with 60 digits) for sigma^2 + Delta^2/12 and 10 log10(1 + alpha^2/12);
* scipy.integrate.quad of the Gaussian density over each quantizer cell (levels k Delta, the 7.1 convention) for the exact
  error moments, the overload probability and the clipping powers (no Fourier series is used by the oracle);
* the 7.1 quantizer fmcwsim.adc.quantize on Monte Carlo draws and on equispaced sine phases;
* Stage 6 seeded realizations (if_noise_paths.observable_if) with statistical checks whose tolerances are derived from the
  sample size.

Statistical rules (written in advance, seeds never changed after the first run): every Monte Carlo hypothesis is one
member of a family of M_TESTS = 40 tested with a Bonferroni z at family-wise alpha 1e-3, z_crit = norm.isf(alpha/(2 M)) ~ 4.2.
Samples are spaced 80 us (>= 36 time constants of the 100 kHz 2-pole Butterworth chain: correlation < 1e-15), so the retained
samples are independent to double precision; the lag-1 diagnostic is also asserted.
"""
import math
from decimal import Decimal, getcontext
from fractions import Fraction
from functools import lru_cache

import numpy as np
import pytest
from scipy import integrate, signal, stats
from scipy.special import j0

from fmcwsim import adc, adc_noise as AN
from fmcwsim import if_cascade as IC
from fmcwsim import if_filter as F
from fmcwsim import if_noise_paths as NP

getcontext().prec = 60
M_TESTS = 40
ALPHA_FW = 1.0e-3
Z_CRIT = float(stats.norm.isf(ALPHA_FW / (2.0 * M_TESTS)))
N_SAMPLES = 40000
SPACING_S = 80e-6
SEEDS = {"a1": 730101, "a2": 730102, "a4": 730103, "fail0": 730104, "fail3": 730105, "sine": 730106,
         "unipolar": 730107, "overload": 730108, "repro": 730109, "rest": 730110, "mc": 731000, "rep": 732000}


# ------------------------------------------------------------------------------------------------ helpers / oracles
@lru_cache(maxsize=None)
def _chain():
    chain = IC.IFChain(lpf=F.design("butterworth", 2, 100e3), gain_v=1.0, e_n_v_per_sqrt_hz=1e-8)
    return chain, NP.amplifier_source(chain)


@lru_cache(maxsize=None)
def _sigma():
    chain, src = _chain()
    return math.sqrt(NP.white_output_variance(chain, (src,)).variance_v2)


def _obs(seed, det, n=N_SAMPLES, start="stationary"):
    chain, src = _chain()
    t = np.arange(n) * SPACING_S
    d = det(t) if callable(det) else np.full(n, float(det))
    return NP.observable_if(chain, t, d, sources=(src,), seed=seed, deterministic_provenance="synthetic test level",
                            start=start)


def _cfg(alpha, n_bits=12, rng="bipolar"):
    return AN.config_for_alpha(_sigma(), alpha, n_bits, rng)


def _quad_moments(mu, sigma, delta):
    """E e, E e^2, E[e n], E[e x] with e = k Delta - x on cell k, by quad per cell (independent of the series)."""
    pdf = lambda x: stats.norm.pdf(x, mu, sigma)
    k0 = int(math.floor((mu - 14 * sigma) / delta)) - 1
    k1 = int(math.ceil((mu + 14 * sigma) / delta)) + 1
    e1 = e2 = en = 0.0
    for k in range(k0, k1 + 1):
        lo, hi = (k - 0.5) * delta, (k + 0.5) * delta
        kw = dict(epsabs=1e-15, epsrel=1e-13, limit=200)
        e1 += integrate.quad(lambda x: (k * delta - x) * pdf(x), lo, hi, **kw)[0]
        e2 += integrate.quad(lambda x: (k * delta - x) ** 2 * pdf(x), lo, hi, **kw)[0]
        en += integrate.quad(lambda x: (k * delta - x) * (x - mu) * pdf(x), lo, hi, **kw)[0]
    return e1, e2, en


def _z(meas, ref, se):
    return abs(meas - ref) / se


# --------------------------------------------------------------------------------------- DERIVED algebra (exact)
@pytest.mark.parametrize("al", [Fraction(1, 8), Fraction(1, 2), Fraction(1), Fraction(2), Fraction(7, 3), Fraction(10),
                                Fraction(1000)])
def test_noise_increase_exact_against_rationals(al):
    """10 log10(1 + alpha^2/12): argument evaluated EXACTLY in rationals, log10 in 60-digit decimal. Derived tolerance: the
    float path (alpha*alpha/12, log1p, product with 10/ln10) has at most ~4 roundings, 4 eps relative."""
    ref = 10 * (Decimal(1) + Decimal(al.numerator) ** 2 / (12 * Decimal(al.denominator) ** 2)).log10()
    got = AN.noise_increase_db(float(al))
    assert abs(Decimal(got) - ref) <= Decimal(4 * 2.0 ** -52) * abs(ref)


def test_noise_increase_limits_and_landmarks():
    assert AN.noise_increase_db(0.0) == 0.0
    a = 1e-4                                        # small alpha: 10/ln10 * a^2/12 (1 - a^2/24 ...)
    assert AN.noise_increase_db(a) == pytest.approx((10 / math.log(10)) * a * a / 12, rel=1e-8, abs=0.0)
    a = 1e6                                         # large alpha: 20 log10(alpha / sqrt 12)
    assert AN.noise_increase_db(a) == pytest.approx(20 * math.log10(a / math.sqrt(12)), rel=1e-12, abs=0.0)
    assert AN.noise_increase_db(math.sqrt(12)) == pytest.approx(10 * math.log10(2), rel=1e-14, abs=0.0)   # power doubles
    assert AN.noise_increase_db(1.0) == pytest.approx(0.34762, abs=1e-5)                          # sigma = Delta
    for db in (0.01, 0.1, 1.0, 3.0, 10.0):
        al = AN.alpha_for_noise_increase_db(db)
        assert AN.noise_increase_db(al) == pytest.approx(db, rel=1e-13, abs=0.0)
        ref = Decimal(12) * (Decimal(10) ** (Decimal(str(db)) / 10) - 1)
        assert al == pytest.approx(float(ref.sqrt()), rel=1e-13, abs=0.0)


def test_total_power_exact_rational():
    """sigma^2 + Delta^2/12 with V_ref = 1 (Delta = 2^(1-N) exact) and a dyadic sigma: exact in Fractions up to the one
    rounding of the sum and of Delta^2/12 (2 eps relative)."""
    c = adc.ADCConfig(8, 1.0)
    s = 2.0 ** -9
    ref = Fraction(s) ** 2 + Fraction(c.step_v) ** 2 / 12
    assert abs(Fraction(AN.total_noise_power_v2(s, c)) - ref) <= Fraction(4 * 2.0 ** -52) * ref
    assert AN.alpha_ratio(s, c) == c.step_v / s == 4.0
    assert AN.quantization_power_v2(c) == adc.uniform_noise_power_v2(c)


def test_in_band_increase_exact_and_refusals():
    c = adc.ADCConfig(8, 1.0)
    d = Fraction(c.step_v)
    pq = d * d / 12 * Fraction(250, 1000)                 # band 250 Hz of f_s/2 = 1000 Hz
    pa = Fraction(1, 2 ** 20)
    ref = 10 * (1 + Decimal(pq.numerator) / Decimal(pq.denominator) / (Decimal(pa.numerator) / Decimal(pa.denominator))).log10()
    got = AN.in_band_noise_increase_db(c, 2000.0, 250.0, float(pa))
    assert abs(Decimal(got) - ref) <= Decimal(8 * 2.0 ** -52) * abs(ref)
    assert AN.quantization_psd_v2_per_hz(c, 2000.0) == pytest.approx(float(d * d / 12) / 1000.0, rel=1e-15, abs=0.0)
    with pytest.raises(ValueError, match="band_hz"):
        AN.in_band_noise_increase_db(c, 2000.0, 1000.5, 1e-6)
    with pytest.raises(ValueError, match="fs_hz"):
        AN.in_band_noise_increase_db(c, 0.0, 1.0, 1e-6)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.inf, math.nan, True, "1", None])
def test_refusals_name_the_parameter(bad):
    c = adc.ADCConfig(8, 1.0)
    with pytest.raises(ValueError, match="sigma_v"):
        AN.alpha_ratio(bad, c)
    with pytest.raises(ValueError, match="sigma_v"):
        AN.gaussian_sqnr_model(bad, c)
    with pytest.raises(ValueError, match="amplitude_v"):
        AN.sine_sqnr_model(bad, c)


def test_refusals_misc():
    c = adc.ADCConfig(8, 1.0)
    with pytest.raises(ValueError, match="config"):
        AN.noise_model(0.1, "x")
    with pytest.raises(ValueError, match="sigma_v"):
        AN.noise_model(-1.0, c)
    with pytest.raises(ValueError, match="rel_tol"):
        AN.noise_model(0.1, c, rel_tol=1.0)
    with pytest.raises(ValueError, match="mean_v"):
        AN.noise_model(0.1, c, mean_v=[1.0, math.nan])
    with pytest.raises(ValueError, match="mean_v"):
        AN.noise_model(0.1, c, mean_v=[1j])
    with pytest.raises(ValueError, match="alpha"):
        AN.noise_increase_db(-1.0)
    with pytest.raises(ValueError, match="kind"):
        AN.sqnr_sweep("triangle", [1.0], c)
    with pytest.raises(ValueError, match="n_terms"):
        AN.sine_quantization_power_series_v2(0.5, c, n_terms=0)
    with pytest.raises(ValueError, match="sigma_v"):          # alpha above the series bound: refused, not evaluated
        AN.gaussian_error_moments(0.0, c.step_v / (AN.ALPHA_SERIES_MAX * 1.01), c)


def test_literature_status_is_stated_honestly():
    """Literature status of Richards (B.27)-(B.32), updated 2026-11-27 (build_stage7/lit/LITERATURE_STATUS.md).

    History: this test used to require NEEDS_VISUAL_VERIFICATION (and 'not' on every line mentioning 'confirmed') because
    the equations (raster images on PDF pp. 847-849) had not been read. They have since been READ VISUALLY: (B.27)-(B.31)
    and Fig. B.6 are CONFIRMED; (B.32) is confirmed AS PRINTED but its dB form has an internal 9.54 dB sign discrepancy
    (printed -4.77 vs +4.77 on its own preceding line; erratum or PDF-copy artefact UNKNOWN) and is NOT adopted. The test
    now pins that exact status: the stale wording must be gone, the discrepancy and the decision not to adopt the printed
    constant must stay stated, and nothing may claim (B.32) as unconditionally confirmed. Strictness is not reduced."""
    st = AN.EQUATION_STATUS["Richards_B27_B32"]
    assert "NEEDS_VISUAL_VERIFICATION" not in st and "NEEDS_VISUAL_VERIFICATION" not in AN.VALIDITY_NOTE
    assert "(B.27)-(B.31)" in st and "CONFIRMED" in st and "(B.32)" in st
    assert "9.54 dB" in st and "NOT adopted" in st and "UNKNOWN" in st and "DERIVED" in st
    src = open(AN.__file__, encoding="utf-8").read()
    assert "NEEDS_VISUAL_VERIFICATION" not in src                      # no stale status anywhere in the module text
    assert "9.54 dB" in AN.__doc__ and "-4.77" in AN.__doc__ and "UNKNOWN" in AN.__doc__
    for line in src.lower().splitlines():
        if "b.32" in line and "confirmed" in line:
            assert "as printed" in line or "printed" in line, line     # (B.32) is never stated as plainly confirmed
    m = AN.noise_model(1.0, adc.ADCConfig(8, 1.0))
    assert m.equation_status is AN.EQUATION_STATUS and set(m.hypotheses) == {"H1", "H2", "H3", "H4", "H5"}
    assert m.label == "SYNTHETIC" and "(B.27)-(B.31)" in m.validity_note and "not adopted" in m.validity_note


# --------------------------------------------------------------------- exact Gaussian moments vs independent quadrature
@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.0, 4.0, 10.0])
@pytest.mark.parametrize("mu_cells", [0.0, 0.13, 0.5, 3.37])
def test_exact_moments_vs_quadrature(alpha, mu_cells):
    """The Fourier-series moments equal the per-cell quadrature of the density. Tolerance: quad is requested to 1e-13
    relative per cell, ~50 cells, and the series is truncated below 1e-20: 1e-9 Delta^2 (EMPIRICAL margin, DERIVED floor
    ~1e-12 Delta^2) is far above both and far below the smallest deviation tested (alpha = 4 gives 1e-2)."""
    c = adc.ADCConfig(10, 1.0)
    d = c.step_v
    s = d / alpha
    mu = mu_cells * d
    m = AN.gaussian_error_moments(mu, s, c)
    e1, e2, en = _quad_moments(mu, s, d)
    assert m.mean_error_v == pytest.approx(e1, abs=1e-9 * d)
    assert m.error_power_v2 == pytest.approx(e2, abs=1e-9 * d * d)
    assert m.error_noise_covariance_v2 == pytest.approx(en, abs=1e-9 * d * d)
    assert m.output_error_power_v2 == pytest.approx(s * s + e2 + 2 * en, abs=1e-9 * d * d)
    assert m.error_variance_v2 == pytest.approx(e2 - e1 * e1, abs=1e-9 * d * d)
    # periodicity in mu: a shift by k Delta changes nothing (the quantizer commutes with the shift)
    m2 = AN.gaussian_error_moments(mu + 5 * d, s, c)
    assert m2.error_power_v2 == pytest.approx(m.error_power_v2, abs=1e-12 * d * d)


def test_exact_moments_pool_over_levels():
    """Pooled moments are the sample means of the per-level moments (law of total expectation), checked on 3 levels."""
    c = adc.ADCConfig(10, 1.0)
    d = c.step_v
    s = d / 2
    mus = np.array([0.0, 0.21 * d, 0.5 * d])
    per = [AN.gaussian_error_moments(m, s, c) for m in mus]
    p = AN.gaussian_error_moments(mus, s, c)
    assert p.n_levels == 3
    assert p.error_power_v2 == pytest.approx(np.mean([q.error_power_v2 for q in per]), rel=1e-13, abs=0.0)
    assert p.mean_error_v == pytest.approx(np.mean([q.mean_error_v for q in per]), rel=1e-12, abs=0.0)
    assert p.error_noise_covariance_v2 == pytest.approx(np.mean([q.error_noise_covariance_v2 for q in per]), rel=1e-12, abs=0.0)
    # pooled output power E[(y - mu)^2] is the mean of the conditional ones
    assert p.output_error_power_v2 == pytest.approx(np.mean([q.output_error_power_v2 for q in per]), rel=1e-13, abs=0.0)


def test_sigma_ge_delta_error_is_the_uniform_model():
    """For sigma >= Delta every series correction is O(exp(-2 pi^2)) = 2.7e-9: variance = Delta^2/12, corr = 0."""
    c = adc.ADCConfig(10, 1.0)
    d = c.step_v
    for mu in (0.0, 0.3 * d, 0.5 * d):
        m = AN.gaussian_error_moments(mu, d, c)
        bound = 2 * (12 / math.pi ** 2) * math.exp(-2 * math.pi ** 2) * 1.01
        assert abs(m.error_variance_v2 - d * d / 12) <= bound * d * d / 12
        assert abs(m.error_input_correlation) <= 1e-6
        # total power: (alpha^2/pi^2 + 4) g_1 / (1 + alpha^2/12) at alpha = 1, leading term (g_2 = 1e-35 negligible)
        assert abs(m.output_error_power_v2 / (d * d + d * d / 12) - 1) <= (1 / math.pi ** 2 + 4) * math.exp(-2 * math.pi ** 2) / (1 + 1 / 12) * 1.01


# ---------------------------------------------------------------------------------------------- deviation bound / status
@pytest.mark.parametrize("alpha", [1.5, 2.0, 3.0, 5.0, 8.0, 20.0])
def test_deviation_bound_bounds_the_exact_deviation(alpha):
    """The worst-case bound is an absolute-value sum of the series terms, so for every level mu the exact deviation (from
    the quadrature oracle) is below it; relative slack 1e-9 covers the quadrature accuracy."""
    c = adc.ADCConfig(10, 1.0)
    d = c.step_v
    s = d / alpha
    b = AN.model_deviation_bound(alpha)
    worst = [0.0, 0.0, 0.0]
    for mu in np.linspace(0.0, 0.5, 11) * d:
        e1, e2, en = _quad_moments(mu, s, d)
        tot = (s * s + e2 + 2 * en - (s * s + d * d / 12)) / (s * s + d * d / 12)
        ep = (e2 - d * d / 12) / (d * d / 12)
        ev = (e2 - e1 * e1 - d * d / 12) / (d * d / 12)
        for i, v in enumerate((tot, ep, ev)):
            worst[i] = max(worst[i], abs(v))
    assert worst[0] <= b.total_power_rel * (1 + 1e-9) + 1e-12
    assert worst[1] <= b.error_power_rel * (1 + 1e-9) + 1e-12
    assert worst[2] <= b.error_variance_rel * (1 + 1e-9) + 1e-12
    if 2.0 <= alpha <= 8.0:                        # the first term dominates: the bound is not vacuous (>= half of it)
        assert worst[0] >= 0.5 * b.total_power_rel


def test_deviation_bound_monotone_and_large_alpha():
    al = np.geomspace(0.5, 20, 40)                  # the worst-case total deviation grows as sigma falls (alpha up)
    tot = [AN.model_deviation_bound(a).total_power_rel for a in al]
    assert all(y >= x for x, y in zip(tot, tot[1:]))
    assert AN.model_deviation_bound(1.0).total_power_rel < 1e-7           # sigma = Delta: model exact to 1e-7
    assert AN.model_deviation_bound(100.0).total_power_rel > 0.3          # sigma = Delta/100: model fails
    assert math.isinf(AN.model_deviation_bound(AN.ALPHA_SERIES_MAX * 2).total_power_rel)


def test_status_valid_out_of_validity_not_evaluated():
    c = adc.ADCConfig(12, 1.0)
    d = c.step_v
    v = AN.noise_model(d, c)                              # sigma = Delta
    assert v.status == AN.VALID and v.noise_increase_db == pytest.approx(AN.noise_increase_db(1.0), rel=1e-15, abs=0.0)
    assert v.total_power_v2 == pytest.approx(d * d + d * d / 12, rel=1e-15, abs=0.0) and v.alpha == 1.0
    assert v.require_valid() is v
    assert AN.noise_model(d / 2, c).status == AN.VALID                      # alpha = 2: 2.2% worst case < 5%
    o = AN.noise_model(d / 20, c)                                           # sigma << Delta
    assert o.status == AN.OUT_OF_VALIDITY and "sigma_v" in o.reason and o.deviation.total_power_rel > 0.5
    assert o.total_power_v2 == pytest.approx((d / 20) ** 2 + d * d / 12, rel=1e-14, abs=0.0)   # value returned, but not a claim
    with pytest.raises(ValueError, match="OUT_OF_VALIDITY"):
        o.require_valid()
    z = AN.noise_model(0.0, c)
    assert z.status == AN.NOT_EVALUATED and "sigma_v" in z.reason and math.isnan(z.noise_increase_db)
    ov = AN.noise_model(d, c, mean_v=c.no_overload_range_v[1])             # mean at the upper limit: P_sat = 1/2
    assert ov.status == AN.NOT_EVALUATED and "mean_v" in ov.reason and ov.overload_probability == pytest.approx(0.5, abs=1e-9)
    # the status follows rel_tol, with the threshold between alpha 2 and 3 for 5%
    assert AN.noise_model(d / 3, c).status == AN.OUT_OF_VALIDITY
    assert AN.noise_model(d / 3, c, rel_tol=0.5).status == AN.VALID
    assert set(m.status for m in (v, o, z, ov)) <= set(AN.STATUSES)


def test_overload_probability_general_asymmetric_limits():
    """P = Phi((L - mu)/s) + 1 - Phi((U - mu)/s) with the ACTUAL 7.1 limits, against quad of the density (independent)."""
    for rng in ("bipolar", "unipolar"):
        c = adc.ADCConfig(4, 1.0, rng)
        lo, hi = c.no_overload_range_v
        for mu, s in [(0.0, 0.4), (0.5, 0.3), (hi, 0.2), (lo + 0.05, 0.1), (0.9, 1.0)]:
            pdf = lambda x: stats.norm.pdf(x, mu, s)
            ref = integrate.quad(pdf, -np.inf, lo)[0] + integrate.quad(pdf, hi, np.inf)[0]
            got = AN.gaussian_overload_probability(mu, s, c)
            assert got == pytest.approx(ref, rel=1e-8, abs=1e-14)
    c = adc.ADCConfig(4, 1.0)                       # the centred erfc special case is NOT the answer for the asymmetric range
    centred = math.erfc(1.0 / (0.4 * math.sqrt(2)))
    assert abs(AN.gaussian_overload_probability(0.0, 0.4, c) - centred) > 1e-3
    # array of levels: mean probability
    mus = np.array([0.0, 0.5, 0.9])
    assert AN.gaussian_overload_probability(mus, 0.3, c) == pytest.approx(
        np.mean([AN.gaussian_overload_probability(m, 0.3, c) for m in mus]), rel=1e-13, abs=0.0)


# ------------------------------------------------------------------------------------------------------- SQNR models
def _quad_sine_clip(a, off, c):
    """Time fraction and mean-square clipping error of off + a sin(t) by quad over t with the 7.1 clipping levels."""
    lo, hi = c.no_overload_range_v
    cl, cu = c.code_min * c.step_v, c.code_max * c.step_v

    def err2(t):
        x = off + a * math.sin(t)
        if x >= hi:
            return (cu - x) ** 2
        if x < lo:
            return (cl - x) ** 2
        return 0.0

    def ind(t):
        x = off + a * math.sin(t)
        return 1.0 if (x >= hi or x < lo) else 0.0

    pts = []
    for lim in (hi, lo):
        r = (lim - off) / a
        if -1 < r < 1:
            t1 = math.asin(r)
            pts += [t1, math.pi - t1 if t1 >= 0 else math.pi - t1, 2 * math.pi + t1]
    pts = sorted(set(p % (2 * math.pi) for p in pts) | {0.0})
    pts.append(2 * math.pi)
    p = integrate.quad(err2, 0, 2 * math.pi, points=pts[1:-1] or None, limit=400, epsabs=1e-15, epsrel=1e-12)[0]
    f = integrate.quad(ind, 0, 2 * math.pi, points=pts[1:-1] or None, limit=400)[0]
    return f / (2 * math.pi), p / (2 * math.pi)


@pytest.mark.parametrize("rng,off,a", [("bipolar", 0.0, 1.3), ("bipolar", 0.0, 3.0), ("bipolar", 0.2, 1.1),
                                       ("unipolar", 0.5, 0.45), ("unipolar", 0.5, 0.9), ("bipolar", 0.0, 0.7)])
def test_sine_clipping_closed_form_vs_quadrature(rng, off, a):
    c = adc.ADCConfig(5, 1.0, rng)
    m = AN.sine_sqnr_model(a, c, offset_v=off)
    f, p = _quad_sine_clip(a, off, c)
    assert m.saturated_fraction == pytest.approx(f, abs=1e-9)
    assert m.clipping_power_v2 == pytest.approx(p, rel=1e-7, abs=1e-12)
    assert m.error_power_v2 == pytest.approx((1 - f) * c.step_v ** 2 / 12 + p, rel=1e-7, abs=0.0)
    assert m.signal_power_v2 == a * a / 2 + off * off


def test_sine_sqnr_no_overload_equals_71_formula_exact():
    c = adc.ADCConfig(12, 1.0)
    for a in (0.01, 0.1, 0.5, 0.99):
        m = AN.sine_sqnr_model(a, c)
        assert m.regime == "no_overload" and m.saturated_fraction == 0.0 and m.clipping_power_v2 == 0.0
        assert m.sqnr_db == pytest.approx(adc.sine_sqnr_db(a, c), rel=1e-13, abs=0.0)
        assert m.no_overload_sqnr_db == pytest.approx(m.sqnr_db, rel=1e-13, abs=0.0)
    # +20 dB per decade of amplitude, exact in the model
    s1, s2 = AN.sine_sqnr_model(0.01, c).sqnr_db, AN.sine_sqnr_model(0.1, c).sqnr_db
    assert s2 - s1 == pytest.approx(20.0, abs=1e-10)


def test_sine_sqnr_saturation_region_shape():
    """Below the range the SQNR grows 6.02 dB/bit-of-amplitude; past the no-overload limit it collapses (clipping error)."""
    c = adc.ADCConfig(10, 1.0)
    lim = c.no_overload_range_v[1]
    ok = AN.sine_sqnr_model(0.98 * lim, c).sqnr_db
    over = [AN.sine_sqnr_model(r * lim, c).sqnr_db for r in (1.02, 1.1, 1.5, 3.0)]
    assert all(o < ok for o in over)
    assert over[0] > over[1] > over[2] > over[3]                     # monotone collapse with overdrive
    assert AN.sine_sqnr_model(3.0 * lim, c).saturated_fraction > 0.6
    sw = AN.sqnr_sweep("sine", [0.1, 0.5, 2.0], c)
    assert [m.regime for m in sw] == ["no_overload", "no_overload", "overload"]


@pytest.mark.parametrize("a_over_d", [20.0, 126.0, 300.0])
def test_sine_no_overload_vs_quantizer_and_series(a_over_d):
    """Equispaced-phase mean-square error of adc.quantize against (i) the refined series and (ii) the Delta^2/12 model.
    (i) tolerance: series truncation bound Delta^2/(pi^2 M) (rigorous, |J0| <= 1) + 1e-9 Delta^2 midpoint-rule allowance
    (e^2 is continuous across decision levels; EMPIRICAL). (ii) the relative gap is below 0.5192 sqrt(Delta/A) (the model
    bound; its |J0(z)| <= sqrt(2/(pi z)) inequality is EMPIRICAL: max ratio 0.9999999998 on a 4e6-point grid up to 2e4)."""
    c = adc.ADCConfig(8, 1.0)
    d = c.step_v
    a = a_over_d * d
    th = (np.arange(2 ** 21) + 0.5) / 2 ** 21 * 2 * np.pi
    o = adc.quantize(a * np.sin(th), c)
    assert o.n_saturated == 0 if a_over_d < 127 else True
    meas = float(np.mean(o.error_v ** 2))
    if a_over_d < 127:
        val, trunc = AN.sine_quantization_power_series_v2(a, c)
        assert abs(meas - val) <= trunc + 1e-9 * d * d
        assert abs(meas / (d * d / 12) - 1) <= AN.SINE_BOUND_COEF * math.sqrt(d / a)
        m = AN.sine_sqnr_model(a, c)
        assert abs(meas / m.error_power_v2 - 1) <= m.deviation_bound_rel
    z = np.linspace(0.05, 3000, 600001)
    assert np.max(np.abs(j0(z)) / np.sqrt(2 / (np.pi * z))) <= 1.0


def test_sine_series_with_offset_and_overload_refusal():
    c = adc.ADCConfig(8, 1.0, "unipolar")
    d = c.step_v
    a, off = 30.3 * d, 0.5
    th = (np.arange(2 ** 21) + 0.5) / 2 ** 21 * 2 * np.pi
    o = adc.quantize(off + a * np.sin(th), c)
    assert o.n_saturated == 0
    val, trunc = AN.sine_quantization_power_series_v2(a, c, offset_v=off)
    assert abs(float(np.mean(o.error_v ** 2)) - val) <= trunc + 1e-9 * d * d
    with pytest.raises(ValueError, match="amplitude_v"):
        AN.sine_quantization_power_series_v2(2.0, c, offset_v=off)


@pytest.mark.parametrize("a_over_lim", [1.02, 1.3, 2.0])
def test_sine_overload_vs_quantizer(a_over_lim):
    """Overload: the clipping part is exact, the quantization part is MODEL. EMPIRICAL tolerance (the model bound is not
    proven for the truncated arcsine): the relative gap of the total is below coef sqrt(Delta/A) times the quantization
    share (the only modelled part) plus 1e-4 for the phase grid."""
    c = adc.ADCConfig(8, 1.0)
    lim = c.no_overload_range_v[1]
    a = a_over_lim * lim
    th = (np.arange(2 ** 21) + 0.5) / 2 ** 21 * 2 * np.pi
    o = adc.quantize(a * np.sin(th), c)
    m = AN.sine_sqnr_model(a, c)
    assert m.regime == "overload" and not m.bound_rigorous and o.n_saturated > 0
    assert o.n_saturated / o.x_v.size == pytest.approx(m.saturated_fraction, abs=2e-6)
    share = m.quantization_power_v2 / m.error_power_v2
    assert abs(float(np.mean(o.error_v ** 2)) / m.error_power_v2 - 1) <= m.deviation_bound_rel * share + 1e-4
    assert adc.measured_sqnr_db(o) == pytest.approx(m.sqnr_db, abs=0.2 * 10 / math.log(10) * (m.deviation_bound_rel * share + 1e-4) / 0.2)


def test_sine_bound_coefficient_is_the_derived_constant():
    """coef = (12/pi^2) zeta(5/2) / pi with zeta(5/2) = 1.341487257250917 (tabulated constant, typed here)."""
    assert AN.SINE_BOUND_COEF == pytest.approx(12 / math.pi ** 2 * 1.341487257250917 / math.pi, rel=1e-12, abs=0.0)
    assert AN.SINE_BOUND_COEF == pytest.approx(0.51918, abs=2e-5)
    assert AN.DEFAULT_REL_TOL == 0.05 and AN.DEFAULT_P_SAT_MAX == 1e-6 and AN.MIN_SAMPLES == 100


def test_sine_validity_status():
    c = adc.ADCConfig(12, 1.0)
    d = c.step_v
    big = AN.sine_sqnr_model(0.9, c)
    assert big.status == AN.VALID and big.deviation_bound_rel == pytest.approx(AN.SINE_BOUND_COEF * math.sqrt(d / 0.9), rel=1e-14, abs=0.0)
    small = AN.sine_sqnr_model(5 * d, c)
    assert small.status == AN.OUT_OF_VALIDITY and "amplitude_v" in small.reason
    edge = (AN.SINE_BOUND_COEF / AN.DEFAULT_REL_TOL) ** 2 * d                       # A at the 5 % bound
    assert AN.sine_sqnr_model(edge * 1.001, c).status == AN.VALID
    assert AN.sine_sqnr_model(edge * 0.999, c).status == AN.OUT_OF_VALIDITY


def _quad_gauss_clip(mu, s, c):
    lo, hi = c.no_overload_range_v
    cl, cu = c.code_min * c.step_v, c.code_max * c.step_v
    pdf = lambda x: stats.norm.pdf(x, mu, s)
    up = integrate.quad(lambda x: (cu - x) ** 2 * pdf(x), hi, np.inf, epsabs=1e-16, epsrel=1e-12)[0]
    lw = integrate.quad(lambda x: (cl - x) ** 2 * pdf(x), -np.inf, lo, epsabs=1e-16, epsrel=1e-12)[0]
    pr = integrate.quad(pdf, -np.inf, lo)[0] + integrate.quad(pdf, hi, np.inf)[0]
    return pr, up + lw


@pytest.mark.parametrize("rng,mu,s", [("bipolar", 0.0, 0.25), ("bipolar", 0.1, 0.6), ("bipolar", 0.0, 1.5),
                                      ("unipolar", 0.5, 0.2), ("unipolar", 0.3, 0.5)])
def test_gaussian_clipping_closed_form_vs_quadrature(rng, mu, s):
    c = adc.ADCConfig(6, 1.0, rng)
    m = AN.gaussian_sqnr_model(s, c, mean_v=mu)
    pr, pc = _quad_gauss_clip(mu, s, c)
    assert m.saturated_fraction == pytest.approx(pr, rel=1e-8, abs=1e-15)
    assert m.clipping_power_v2 == pytest.approx(pc, rel=1e-6, abs=1e-14)
    assert m.signal_power_v2 == pytest.approx(s * s + mu * mu, rel=1e-15, abs=0.0)
    assert m.error_power_v2 == pytest.approx((1 - pr) * c.step_v ** 2 / 12 + pc, rel=1e-6, abs=0.0)


@pytest.mark.parametrize("sig_over_vref,mean", [(0.1, 0.1), (0.3, 0.0), (0.6, -0.2)])
def test_gaussian_sqnr_vs_monte_carlo(sig_over_vref, mean):
    """Total error power of adc.quantize on 2e6 Gaussian draws vs the model. Tolerance: z_crit * sample SE of mean e^2
    (derived: iid draws) + the model bound times the quantization share (alpha >= 10 here: bound < 1e-9, i.e. only the
    SE and the overload-region quantization share matter)."""
    c = adc.ADCConfig(8, 1.0)
    rng = np.random.default_rng(SEEDS["mc"] + int(100 * sig_over_vref))
    s = sig_over_vref
    x = mean + rng.normal(0.0, s, 2_000_000)
    o = adc.quantize(x, c)
    m = AN.gaussian_sqnr_model(s, c, mean_v=mean)
    e2 = o.error_v ** 2
    se = float(np.std(e2, ddof=1) / math.sqrt(e2.size))
    assert abs(float(np.mean(e2)) - m.error_power_v2) <= Z_CRIT * se + m.deviation_bound_rel * m.quantization_power_v2
    assert m.status == AN.VALID


def test_gaussian_sqnr_loading_has_interior_maximum_and_failure_regime():
    c = adc.ADCConfig(10, 1.0)
    d = c.step_v
    sw = AN.sqnr_sweep("gaussian", [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 3.0], c)
    db = [m.sqnr_db for m in sw]
    k = int(np.argmax(db))
    assert 0 < k < len(db) - 1 and db[0] < db[k] > db[-1]
    assert sw[0].regime == "no_overload" and sw[-1].regime == "overload"
    # in the no-overload regime SQNR = 20 log10(sigma) + const (power ratio sigma^2 / (Delta^2/12))
    assert db[1] - db[0] == pytest.approx(20 * math.log10(5), abs=1e-9)
    tiny = AN.gaussian_sqnr_model(0.2 * d, c)
    assert tiny.status == AN.OUT_OF_VALIDITY and "sigma_v" in tiny.reason
    assert AN.gaussian_sqnr_model(d, c).status == AN.VALID


# ----------------------------------------------------------------------------- seeded Stage 6 realizations (quantized)
def test_realization_noise_matches_declared_sigma():
    """Sanity of the Stage 6 input: sample variance of n draws within z_crit * sigma^2 sqrt(2/(n-1)) of the stationary
    variance (Gaussian iid samples: Var(s^2) = 2 sigma^4/(n-1))."""
    o = _obs(SEEDS["a1"], 0.0)
    n = o.noise_v.size
    assert abs(np.var(o.noise_v, ddof=1) / o.noise_variance_v2 - 1) <= Z_CRIT * math.sqrt(2 / (n - 1))
    assert math.sqrt(o.noise_variance_v2) == pytest.approx(_sigma(), rel=1e-15, abs=0.0)


@pytest.mark.parametrize("key,alpha,mu_cells", [("a1", 1.0, 0.37), ("a2", 2.0, 0.21), ("a1", 1.0, 0.0)])
def test_realization_sigma_ge_delta_matches_uniform_model(key, alpha, mu_cells):
    """sigma >= Delta/2: error variance ~ Delta^2/12, corr(e, x) ~ 0, noise increase ~ 10 log10(1 + alpha^2/12).
    Tolerances (derived): for an error with the uniform law Var(e^2) = Delta^4/180, so the SE of the sample variance is
    Delta^2/sqrt(180 n) (n = 40000: 0.45 % relative); SE(corr) = 1/sqrt(n) under the null; the model gap is the exact
    series deviation (reported and checked below) bounded rigorously by model_deviation_bound. Each check allows
    z_crit * SE + that gap."""
    c = _cfg(alpha)
    d = c.step_v
    o = _obs(SEEDS[key] + int(10 * mu_cells), mu_cells * d)
    st = AN.measure_realization(o, c)
    n = st.n_used
    assert n == N_SAMPLES and st.n_saturated == 0 and st.iid_check == "PASS"
    assert st.alpha == pytest.approx(alpha, rel=1e-12, abs=0.0)
    b = AN.model_deviation_bound(alpha)
    # (1) variance and power of e, vs the uniform model (rigorous bound) and vs the exact series (SE only)
    se_theory = d * d / math.sqrt(180 * n)
    assert abs(st.error_variance_v2 - d * d / 12) <= Z_CRIT * se_theory + b.error_variance_rel * d * d / 12
    assert abs(st.error_power_v2 - d * d / 12) <= Z_CRIT * se_theory + b.error_power_rel * d * d / 12
    assert _z(st.error_variance_v2, st.exact.error_variance_v2, se_theory) <= Z_CRIT
    # (2) correlation of the error with the input x = mu + n
    assert abs(st.error_input_correlation) <= Z_CRIT / math.sqrt(n) + abs(st.exact.error_input_correlation) + 1e-12
    # e is a deterministic function of x, so the textbook 1/sqrt(n) is not the SE of corr(e, x) (review m1): the data-based
    # influence-function SE of the module (validated by replicates in test_correlation_se_*) is used for both correlations.
    se_ex = st.se["error_input_correlation"]
    assert _z(st.error_input_correlation, st.exact.error_input_correlation, se_ex) <= Z_CRIT
    # corr(e, n) against its EXACT covariance-based value (series E[e n] / sqrt(Var e sigma^2)), not against 0 + a slack:
    cen = st.exact.error_noise_covariance_v2 / (math.sqrt(st.exact.error_variance_v2) * st.sigma_expected_v)
    assert _z(st.error_noise_correlation, cen, st.se["error_noise_correlation"]) <= Z_CRIT
    # (3) noise increase, delta-method SE reported by the module, vs the model and vs the exact series
    inc_model = AN.noise_increase_db(alpha)
    assert abs(st.noise_increase_db_measured - inc_model) <= Z_CRIT * st.se["noise_increase_db"] + \
        (10 / math.log(10)) * b.total_power_rel / (1 - b.total_power_rel)
    inc_exact = 10 * math.log10(st.exact.output_error_power_v2 / st.sigma_expected_v ** 2)
    assert _z(st.noise_increase_db_vs_expected, inc_exact, st.se["noise_increase_db"] + 1e-300) <= Z_CRIT
    # (4) the module's own standard errors agree with the theory in the uniform regime (EMPIRICAL 10 %: they are sample
    # estimates of a fourth-moment functional with ~1.5 % relative scatter at n = 40000)
    assert st.se["error_variance_v2"] == pytest.approx(se_theory, rel=0.10, abs=0.0)
    # corr(e, x) here: e (uniform, kurtosis 1.8) and x (Gaussian, kurtosis 3) are independent to 1e-8, so the influence-function
    # SE equals 1/sqrt(n); its sample estimate std(psi)/sqrt(n) has relative scatter (1/2) sqrt((1.8 * 3 - 1)/n) = 1.7 % at
    # n = 40000 (DERIVED: relative SE of a standard deviation, psi = z_e z_x), accepted within Z_CRIT of it:
    assert st.se["error_input_correlation"] == pytest.approx(1 / math.sqrt(n), rel=Z_CRIT * 0.5 * math.sqrt((1.8 * 3 - 1) / n),
                                                             abs=0.0)
    assert st.model.status == AN.VALID and st.model.require_valid()
    assert st.measured_sqnr_db == pytest.approx(adc.measured_sqnr_db(st.adc_output), rel=1e-14, abs=0.0)


def test_realization_sigma_below_delta_model_fails_as_validity_limit():
    """alpha = 20 (sigma = Delta/20), constant level mu = 0: the noise (max |n| ~ 4.5 sigma = 0.23 Delta < Delta/2) never
    crosses a decision level, so the quantizer output is exactly 0: output error power E[(y - mu)^2] = 0 while the model
    claims sigma^2 + Delta^2/12 (+15.4 dB); error = -noise (corr = -1); Var(e) = sigma^2 = Delta^2/(12 * 33.3)."""
    c = _cfg(20.0)
    d = c.step_v
    o = _obs(SEEDS["fail0"], 0.0)
    st = AN.measure_realization(o, c)
    assert float(np.max(np.abs(o.noise_v))) < d / 2                 # premise of the derivation (checked, not assumed)
    assert st.output_error_power_v2 == 0.0 and st.noise_increase_db_measured == -math.inf
    assert st.error_noise_correlation == pytest.approx(-1.0, abs=1e-12)
    assert st.error_input_correlation == pytest.approx(-1.0, abs=1e-12)
    assert st.error_variance_v2 == pytest.approx(np.var(o.noise_v, ddof=1), rel=1e-12, abs=0.0)
    assert st.error_variance_v2 < 0.05 * d * d / 12                 # sigma^2/(Delta^2/12) = 12/400 = 0.03
    assert st.model.status == AN.OUT_OF_VALIDITY and st.model.noise_increase_db > 15.0
    assert st.exact.output_error_power_v2 < 1e-12 * d * d            # the exact series reproduces the zero (Q = 0 a.s.)
    assert abs(st.exact.error_variance_v2 - d * d / 400) <= 1e-6 * d * d / 400 * 10
    with pytest.raises(ValueError, match="OUT_OF_VALIDITY"):
        st.model.require_valid()


def test_realization_constant_offset_level_model_fails():
    """alpha = 20, mu = 0.3 Delta: y - mu is the constant bias -0.3 Delta (no crossing: the nearest decision level is
    0.2 Delta = 4 sigma away; ~2.7e-5 per sample): output power ~ 0.09 Delta^2 against the exact series, bias = 0.3 Delta."""
    c = _cfg(20.0)
    d = c.step_v
    o = _obs(SEEDS["fail3"], 0.3 * d)
    st = AN.measure_realization(o, c)
    n = st.n_used
    ex = st.exact
    # y - mu = -0.3 Delta without crossing (the noise does not enter the output error power): 0.09 Delta^2 up to the
    # crossing probability 2.7e-5 per sample times (Delta/2)^2/0.09 Delta^2 ~ 3 -> < 1e-4 relative
    assert ex.output_error_power_v2 == pytest.approx(0.09 * d * d, rel=2e-3, abs=0.0)
    se_pow = float(np.std((st.adc_output.level_v - o.deterministic_v) ** 2, ddof=1) / math.sqrt(n)) + 1e-30
    assert abs(st.output_error_power_v2 - ex.output_error_power_v2) <= Z_CRIT * se_pow + 1e-3 * d * d * 0.09
    assert st.error_mean_v == pytest.approx(-0.3 * d, abs=0.01 * d)
    assert st.model.status == AN.OUT_OF_VALIDITY
    model_pow = st.model.total_power_v2
    assert abs(st.output_error_power_v2 - model_pow) > 0.0 and st.error_variance_v2 < 0.05 * d * d / 12


def test_realization_slow_sine_deterministic_pooled_levels():
    """Slow deterministic sine (A = 60 Delta, incommensurate with the 12.5 kHz sampling) plus the noise of alpha = 2:
    pooled exact moments over the actual deterministic samples vs measurement (z test); model within its bound."""
    c = _cfg(2.0)
    d = c.step_v
    f0 = 137.31
    o = _obs(SEEDS["sine"], lambda t: 60 * d * np.sin(2 * math.pi * f0 * t))
    st = AN.measure_realization(o, c)
    n = st.n_used
    se_pow = st.se["error_power_v2"]                                  # conservative: includes the spread over levels
    assert _z(st.error_power_v2, st.exact.error_power_v2, se_pow) <= Z_CRIT
    assert _z(st.error_input_correlation, st.exact.error_input_correlation, 1 / math.sqrt(n)) <= Z_CRIT
    assert abs(st.error_input_correlation) <= Z_CRIT / math.sqrt(n) + abs(st.exact.error_input_correlation)
    cen = st.exact.error_noise_covariance_v2 / (math.sqrt(st.exact.error_variance_v2) * st.sigma_expected_v)
    assert _z(st.error_noise_correlation, cen, 1 / math.sqrt(n)) <= Z_CRIT              # corr(e, n), not corr(e, x)
    assert abs(st.error_noise_correlation - st.error_input_correlation) > 0.002
    b = AN.model_deviation_bound(2.0)
    rel_se = st.se["noise_increase_db"] * math.log(10) / 10        # relative SE of P_out / sigma^2 (delta method)
    assert abs(st.output_error_power_v2 / (st.sigma_expected_v ** 2 + d * d / 12) - 1) <= Z_CRIT * rel_se + b.total_power_rel
    assert st.model.status == AN.VALID


def test_realization_unipolar_with_dc():
    c = _cfg(1.5, rng="unipolar")
    d = c.step_v
    o = _obs(SEEDS["unipolar"], 0.5 * c.full_scale_v + 0.41 * d)
    st = AN.measure_realization(o, c)
    assert st.n_saturated == 0 and st.model.status == AN.VALID
    n = st.n_used
    b = AN.model_deviation_bound(1.5)
    assert abs(st.error_variance_v2 - d * d / 12) <= Z_CRIT * d * d / math.sqrt(180 * n) + b.error_variance_rel * d * d / 12
    assert abs(st.error_input_correlation) <= Z_CRIT / math.sqrt(n) + abs(st.exact.error_input_correlation)


def test_realization_overload_not_evaluated_but_measured():
    c = _cfg(1.0)
    d = c.step_v
    hi = c.no_overload_range_v[1]
    o = _obs(SEEDS["overload"], hi - 0.5 * d)             # level 0.5 Delta below the top limit: ~Phi(-0.5) of samples clip
    st = AN.measure_realization(o, c)
    assert st.n_saturated > 0.2 * st.n_used
    assert st.model.status == AN.NOT_EVALUATED and "mean_v" in st.model.reason and st.exact is None
    p = AN.gaussian_overload_probability(hi - 0.5 * d, _sigma(), c)
    n = st.n_used
    assert abs(st.n_saturated / n - p) <= Z_CRIT * math.sqrt(p * (1 - p) / n)        # binomial SE (derived)
    # the clipping effect is measured, not hidden: the infinite-range exact reference (no overload) misses it by >> SE
    ref = AN.gaussian_error_moments(hi - 0.5 * d, _sigma(), c).output_error_power_v2
    se = float(np.std((st.adc_output.level_v - o.deterministic_v) ** 2, ddof=1) / math.sqrt(n))
    assert abs(st.output_error_power_v2 - ref) > 10 * se


def test_realization_reproducible_and_rest_start_warm_up():
    c = _cfg(2.0)
    a = AN.measure_realization(_obs(SEEDS["repro"], 0.1 * c.step_v), c)
    b = AN.measure_realization(_obs(SEEDS["repro"], 0.1 * c.step_v), c)
    assert (a.error_variance_v2, a.error_input_correlation, a.output_error_power_v2) == \
           (b.error_variance_v2, b.error_input_correlation, b.output_error_power_v2)
    assert np.array_equal(a.adc_output.codes, b.adc_output.codes) and a.seed == SEEDS["repro"]
    other = AN.measure_realization(_obs(SEEDS["repro"] + 1, 0.1 * c.step_v), c)
    assert other.error_variance_v2 != a.error_variance_v2
    r = _obs(SEEDS["rest"], 0.1 * c.step_v, start="rest")
    sr = AN.measure_realization(r, c)
    assert sr.n_excluded_warm_up == int(np.count_nonzero(r.noise_warm_up)) > 0
    assert sr.n_used == N_SAMPLES - sr.n_excluded_warm_up
    keep = AN.measure_realization(r, c, exclude_warm_up=False)
    assert keep.n_used == N_SAMPLES and keep.n_excluded_warm_up == 0
    s3 = AN.measure_realization(r, c, stride=3)
    assert s3.n_used == math.ceil(sr.n_used / 3) and s3.stride == 3


def test_standard_error_replicates_agree_with_theory():
    """Independent check of the estimator: R = 60 independent seeds (n = 4000, alpha = 1, level 0.21 Delta). The empirical
    std of the error-variance estimate across replicas must agree with the theoretical SE Delta^2/sqrt(180 n): (R-1)s^2/SE^2
    ~ chi2(R-1) (Gaussian-like estimator, n large), accepted inside its central 99.9 % interval. The mean of the module's
    reported SEs is within EMPIRICAL 5 % of the theoretical value."""
    c = _cfg(1.0)
    d = c.step_v
    n, R = 4000, 60
    est, ses, incs, inc_ses = [], [], [], []
    for i in range(R):
        st = AN.measure_realization(_obs(SEEDS["rep"] + i, 0.21 * d, n=n), c)
        est.append(st.error_variance_v2)
        ses.append(st.se["error_variance_v2"])
        incs.append(st.noise_increase_db_measured)
        inc_ses.append(st.se["noise_increase_db"])
    se_th = d * d / math.sqrt(180 * n)
    q = (R - 1) * np.var(est, ddof=1) / se_th ** 2
    assert stats.chi2.ppf(0.0005, R - 1) <= q <= stats.chi2.ppf(0.9995, R - 1)
    assert abs(np.mean(est) - d * d / 12) <= Z_CRIT * se_th / math.sqrt(R) + 1e-8 * d * d     # unbiased (model exact here)
    assert np.mean(ses) == pytest.approx(se_th, rel=0.05, abs=0.0)
    # delta-method SE of the paired noise-increase estimate: same chi-square rule against the mean reported SE (the reported
    # SE scatters by a few percent, well inside the chi-square interval [0.5, 1.6] of q/(R-1))
    q2 = (R - 1) * np.var(incs, ddof=1) / np.mean(inc_ses) ** 2
    assert stats.chi2.ppf(0.0005, R - 1) <= q2 <= stats.chi2.ppf(0.9995, R - 1)


def test_iid_diagnostic_flags_correlated_samples():
    """Spacing 1 us (< the 1.6 us time constant scale): lag-1 correlation of the noise ~ 0.8, beyond IID_Z/sqrt(n)."""
    c = _cfg(2.0)
    chain, src = _chain()
    t = np.arange(3000) * 1e-6
    o = NP.observable_if(chain, t, np.zeros(3000), sources=(src,), seed=SEEDS["a2"], deterministic_provenance="x",
                         start="stationary")
    st = AN.measure_realization(o, c)
    assert st.lag1_noise_autocorrelation > 0.5 and st.iid_check == "SUSPECT"
    st2 = AN.measure_realization(o, c, stride=20)
    assert abs(st2.lag1_noise_autocorrelation) < 0.5 and st2.stride == 20


def test_measure_realization_refusals():
    c = _cfg(2.0)
    o = _obs(1, 0.0, n=1000)
    with pytest.raises(ValueError, match="ObservableIF"):
        AN.measure_realization(np.zeros(1000), c)
    with pytest.raises(ValueError, match="config"):
        AN.measure_realization(o, None)
    with pytest.raises(ValueError, match="stride"):
        AN.measure_realization(o, c, stride=0)
    with pytest.raises(ValueError, match="stride"):
        AN.measure_realization(o, c, stride=True)
    with pytest.raises(ValueError, match="retained"):
        AN.measure_realization(o, c, stride=50)
    chain, src = _chain()
    t = np.arange(1000) * SPACING_S
    det = np.zeros(1000)
    det[5] = np.nan
    om = NP.observable_if(chain, t, det, sources=(src,), seed=3, deterministic_provenance="masked test",
                          start="stationary")
    with pytest.raises(ValueError, match="masked"):
        AN.measure_realization(om, c)


def test_config_for_alpha_helper():
    for rng in ("bipolar", "unipolar"):
        c = AN.config_for_alpha(1.2345e-6, 3.0, 12, rng)
        assert c.step_v / 1.2345e-6 == pytest.approx(3.0, rel=1e-14, abs=0.0) and c.input_range == rng
    with pytest.raises(ValueError, match="alpha"):
        AN.config_for_alpha(1e-6, 0.0, 12)
    with pytest.raises(ValueError, match="input_range"):
        AN.config_for_alpha(1e-6, 1.0, 12, "x")

def test_pooled_moments_vs_quadrature_with_spread_levels():
    """Pooled corr(e, x) over several levels, from per-level quadrature moments with E[e x | mu] = mu E e + E[e n]:
    includes the mu-weighted term that vanishes for a single level."""
    c = adc.ADCConfig(10, 1.0)
    d = c.step_v
    s = d / 2
    mus = np.array([0.0, 0.3 * d, 7.2 * d, -20.4 * d, 33.5 * d])
    q = [_quad_moments(m, s, d) for m in mus]
    e1 = np.array([x[0] for x in q]); e2 = np.array([x[1] for x in q]); en = np.array([x[2] for x in q])
    mean_e, pow_e = e1.mean(), e2.mean()
    var_e = pow_e - mean_e ** 2
    cov = np.mean(mus * e1 + en) - mean_e * mus.mean()
    corr = cov / math.sqrt(var_e * (np.var(mus) + s * s))
    m = AN.gaussian_error_moments(mus, s, c)
    assert m.error_variance_v2 == pytest.approx(var_e, abs=1e-9 * d * d)
    assert m.error_input_covariance_v2 == pytest.approx(cov, abs=1e-9 * d * d)
    assert m.error_input_correlation == pytest.approx(corr, abs=1e-9)
    assert abs(np.mean(mus * e1)) > 1e-3 * d * d                 # the mu-weighted term is not negligible here


@pytest.mark.parametrize("alpha", [1.0, 2.0, 4.0, 10.0])
def test_deviation_bound_formulas_by_direct_summation(alpha):
    """Re-sum the three bound expressions independently: g_k = exp(-2 pi^2 k^2/alpha^2), 400 terms (g < 1e-300 beyond)."""
    k = np.arange(1, 401, dtype=float)
    g = np.exp(-2 * math.pi ** 2 * k * k / alpha ** 2)
    s2, s0, s1 = np.sum(g / k ** 2), np.sum(g), np.sum(g / k)
    b = AN.model_deviation_bound(alpha)
    assert b.error_power_rel == pytest.approx(12 / math.pi ** 2 * s2, rel=1e-12, abs=0.0)
    assert b.error_variance_rel == pytest.approx(12 / math.pi ** 2 * (s2 + s1 * s1), rel=1e-12, abs=0.0)
    assert b.total_power_rel == pytest.approx((alpha ** 2 / math.pi ** 2 * s2 + 4 * s0) / (1 + alpha ** 2 / 12), rel=1e-12, abs=0.0)


def test_gaussian_sqnr_status_uses_the_error_power_bound():
    c = adc.ADCConfig(12, 1.0)
    d = c.step_v
    m = AN.gaussian_sqnr_model(d / 2, c, rel_tol=0.015)       # error-power bound 0.0087 < 0.015 < total-power bound 0.0217
    assert m.status == AN.VALID and m.deviation_bound_rel == pytest.approx(AN.model_deviation_bound(2.0).error_power_rel, rel=1e-14, abs=0.0)
    assert AN.noise_model(d / 2, c, rel_tol=0.015).status == AN.OUT_OF_VALIDITY


def test_exact_reference_withheld_when_samples_saturate_even_if_probability_allowed():
    c = _cfg(1.0)
    d = c.step_v
    o = _obs(SEEDS["overload"], c.no_overload_range_v[1] - 0.5 * d)
    st = AN.measure_realization(o, c, p_sat_max=1.0)           # model no longer NOT_EVALUATED, realization still saturates
    assert st.n_saturated > 0 and st.exact is None


# =========================================================================================== round-2 review additions
# Second Monte Carlo family (new hypotheses, each tested once): M2_TESTS = 30 at family-wise alpha 1e-3 (the first family above
# is unchanged). Block-based standard errors use 20 blocks (Student t, 19 dof, same Bonferroni level).
M2_TESTS = 30
Z2 = float(stats.norm.isf(ALPHA_FW / (2.0 * M2_TESTS)))
T2 = float(stats.t.isf(ALPHA_FW / (2.0 * M2_TESTS), 19))
SEEDS2 = {"se": 740001, "pair": 740002, "w": 740100, "sinecoh": 740200}


# ------------------------------------------------------------------ m1: SE of corr(e, x) (influence function, review m1)
def _iid_error_input(alpha, mu_cells, n, reps, seed):
    c = adc.ADCConfig(12, 2048.0)                   # Delta = 1
    rng = np.random.default_rng(seed)
    x = mu_cells + rng.normal(0.0, 1.0 / alpha, (reps, n))
    o = adc.quantize(x.ravel(), c)
    return o.error_v.reshape(reps, n), o.x_v.reshape(reps, n)


@pytest.mark.parametrize("alpha,mu_cells", [(2.0, 0.0), (3.0, 0.0), (4.0, 0.0), (6.0, 0.0), (4.0, 0.25)])
def test_correlation_se_replicates_deterministic_dependence(alpha, mu_cells):
    """e = Q(x) - x is a deterministic function of x: the textbook (1 - rho^2)/sqrt(n) is 5 % (alpha 2) to 89 % (alpha 6) too
    small (review m1). The influence-function SE of the module is checked against the replicate std of the estimator
    (R = 1000 independent blocks of n = 4000 iid Gaussian draws). Tolerance: the empirical std over R replicates has relative
    SE 1/sqrt(2 (R - 1)) = 2.2 % (Gaussian-like estimator), accepted within Z2 of it (9.3 %; observed <= 2.3 %: the finite-n
    bias of the plug-in SE is far below the band). The old formula is outside this band for every case except alpha = 2."""
    R, n = 1000, 4000
    e, x = _iid_error_input(alpha, mu_cells, n, R, SEEDS2["se"] + int(10 * alpha) + int(100 * mu_cells))
    rhos = np.array([np.corrcoef(e[i], x[i])[0, 1] for i in range(R)])
    ses = np.array([AN.correlation_standard_error(e[i], x[i]) for i in range(R)])
    tol = Z2 / math.sqrt(2.0 * (R - 1))
    assert np.mean(ses) == pytest.approx(np.std(rhos, ddof=1), rel=tol, abs=0.0)
    old = np.mean((1.0 - rhos ** 2) / math.sqrt(n))
    if alpha >= 3.0 or mu_cells == 0.25:               # the textbook formula is wrong here by more than the tolerance
        assert abs(old / np.std(rhos, ddof=1) - 1.0) > tol


def test_correlation_se_matches_textbook_for_bivariate_normal_and_refusals():
    """For a bivariate normal pair the delta-method SE equals the textbook (1 - rho^2)/sqrt(n): the new estimator is the correct
    generalization. Replicate check: R = 1000, n = 2000, rho = 0.6, tolerance as above."""
    R, n, rho = 1000, 2000, 0.6
    rng = np.random.default_rng(SEEDS2["pair"])
    u = rng.normal(size=(R, n))
    v = rho * u + math.sqrt(1 - rho ** 2) * rng.normal(size=(R, n))
    ses = np.array([AN.correlation_standard_error(u[i], v[i]) for i in range(R)])
    rhos = np.array([np.corrcoef(u[i], v[i])[0, 1] for i in range(R)])
    tol = Z2 / math.sqrt(2.0 * (R - 1))
    assert np.mean(ses) == pytest.approx((1 - rho ** 2) / math.sqrt(n), rel=tol, abs=0.0)
    assert np.mean(ses) == pytest.approx(np.std(rhos, ddof=1), rel=tol, abs=0.0)
    assert math.isnan(AN.correlation_standard_error(np.ones(10), np.arange(10.0)))
    assert math.isnan(AN.correlation_standard_error([1.0, 2.0], [1.0, 2.0]))
    with pytest.raises(ValueError, match="length"):
        AN.correlation_standard_error([1.0, 2.0, 3.0], [1.0, 2.0])
    assert AN.correlation_standard_error(u[0], u[0]) <= 1e-15           # perfectly dependent pair: psi = 0 up to roundoff (rho = 1)


def test_realization_se_entries_are_the_influence_function_se():
    c = _cfg(2.0)
    d = c.step_v
    # a varying deterministic level (slow sine, 60 Delta) so that x = s + n is NOT n plus a constant: corr(e, x) and corr(e, n)
    # then have different influence functions and the two entries cannot be confused
    o = _obs(SEEDS["a2"] + 50, lambda t: 60 * d * np.sin(2 * math.pi * 137.31 * t))
    st = AN.measure_realization(o, c)
    e, x = st.adc_output.error_v, st.adc_output.x_v
    se_x, se_n = AN.correlation_standard_error(e, x), AN.correlation_standard_error(e, o.noise_v)
    assert abs(se_x / se_n - 1) > 1e-3
    assert st.se["error_input_correlation"] == pytest.approx(se_x, rel=1e-12, abs=0.0)
    assert st.se["error_noise_correlation"] == pytest.approx(se_n, rel=1e-12, abs=0.0)
    assert st.se["error_input_correlation"] != pytest.approx((1 - st.error_input_correlation ** 2) / math.sqrt(st.n_used),
                                                             rel=1e-6, abs=0.0)


# ---------------------------------------------------------- m5: diagnostics and flags that the first round did not pin
def test_iid_lag1_is_the_lag1_of_the_retained_noise():
    """lag1_noise_autocorrelation = corr(n[i], n[i+1]) of the RETAINED samples (after warm-up exclusion and stride): compared
    with np.corrcoef on the raw noise; lag-2 would differ (0.58 vs 0.86 at 1 us spacing, analytic 2-pole Butterworth)."""
    c = _cfg(2.0)
    chain, src = _chain()
    t = np.arange(3000) * 1e-6
    o = NP.observable_if(chain, t, np.zeros(3000), sources=(src,), seed=SEEDS["a2"], deterministic_provenance="x",
                         start="stationary")
    for stride in (1, 3):
        st = AN.measure_realization(o, c, stride=stride)
        nz = o.noise_v[::stride]
        assert st.lag1_noise_autocorrelation == pytest.approx(np.corrcoef(nz[:-1], nz[1:])[0, 1], rel=1e-12, abs=0.0)
    lag2 = np.corrcoef(o.noise_v[:-2], o.noise_v[2:])[0, 1]
    assert abs(AN.measure_realization(o, c).lag1_noise_autocorrelation - lag2) > 0.1
    # stride 5 us: nearly white; the retained-sample lag-1 is far from the lag-1 of the unstrided record
    assert abs(AN.measure_realization(o, c, stride=5).lag1_noise_autocorrelation) < 0.2


def test_noise_increase_vs_expected_uses_the_declared_sigma():
    """noise_increase_db_vs_expected = 10 log10(mean((y - s)^2) / sigma_declared^2), the paired measured value uses the sample
    noise power; they differ by 10 log10(sigma^2 / mean(n^2)) (the sample noise power is not the declared one)."""
    c = _cfg(1.0)
    o = _obs(SEEDS["a1"] + 7, 0.37 * c.step_v)
    st = AN.measure_realization(o, c)
    pout = float(np.mean((st.adc_output.level_v - o.deterministic_v) ** 2))
    sig2 = st.sigma_expected_v ** 2
    pn = float(np.mean(o.noise_v ** 2))
    assert st.noise_increase_db_vs_expected == pytest.approx(10 * math.log10(pout / sig2), rel=1e-12, abs=0.0)
    assert st.noise_increase_db_measured == pytest.approx(10 * math.log10(pout / pn), rel=1e-12, abs=0.0)
    assert abs(pn / sig2 - 1) > 1e-4                       # the two noise powers genuinely differ (so the check can fail)
    assert st.noise_increase_db_vs_expected - st.noise_increase_db_measured == \
        pytest.approx(10 * math.log10(pn / sig2), rel=1e-9, abs=0.0)


def test_gaussian_regime_flag_threshold_is_the_default_psat():
    """regime 'overload' iff the overload probability exceeds DEFAULT_P_SAT_MAX = 1e-6 (not 0.5): bracket the threshold with
    sigma such that P = 2 Q(U/sigma) (centred level, symmetric limits +-(c_max + 1/2) Delta up to the 1-LSB asymmetry handled
    by the module) is 1e-4 (overload) and 1e-8 (no overload); independent probability by scipy.stats.norm."""
    c = adc.ADCConfig(10, 1.0)
    lo, hi = c.no_overload_range_v
    for p_target, regime, rigorous in ((1e-4, "overload", False), (1e-8, "no_overload", True)):
        z = float(stats.norm.isf(p_target / 2.0))
        s = hi / z
        p = float(stats.norm.sf(hi / s) + stats.norm.cdf(lo / s))
        m = AN.gaussian_sqnr_model(s, c)
        assert m.saturated_fraction == pytest.approx(p, rel=1e-6, abs=0.0)
        assert (p > AN.DEFAULT_P_SAT_MAX) == (regime == "overload")
        assert m.regime == regime and m.bound_rigorous is rigorous


# ---------------------------------------------------------------- m3: the validity thresholds (documents vs code)
def _own_bounds(alpha, nterms=600):
    k = np.arange(1, nterms + 1, dtype=float)
    g = np.exp(-2 * math.pi ** 2 * k * k / alpha ** 2)
    s2, s0, s1 = np.sum(g / k ** 2), np.sum(g), np.sum(g / k)
    ep = 12 / math.pi ** 2 * s2
    return {"total_power_rel": (alpha ** 2 / math.pi ** 2 * s2 + 4 * s0) / (1 + alpha ** 2 / 12), "error_power_rel": ep,
            "error_variance_rel": ep + 12 / math.pi ** 2 * s1 * s1}


def test_validity_thresholds_are_the_documented_numbers():
    """Roots of the independent re-summed bounds at 5 %: noise_model alpha = 2.178 (sigma = 0.459 Delta), gaussian_sqnr_model
    alpha = 2.487 (0.402 Delta). (The first documents said 2.3 / 0.45: review m3.) Root-finding tolerance 1e-9."""
    from scipy.optimize import brentq
    a_tot = brentq(lambda a: _own_bounds(a)["total_power_rel"] - 0.05, 1.5, 4.0, xtol=1e-12)
    a_var = brentq(lambda a: _own_bounds(a)["error_variance_rel"] - 0.05, 1.5, 4.0, xtol=1e-12)
    a_pow = brentq(lambda a: _own_bounds(a)["error_power_rel"] - 0.05, 1.5, 4.0, xtol=1e-12)
    assert a_tot == pytest.approx(2.1777, abs=5e-5) and a_pow == pytest.approx(2.4871, abs=5e-5)
    assert AN.validity_alpha_threshold(0.05, "total_power_rel") == pytest.approx(a_tot, rel=1e-9, abs=0.0)
    assert AN.validity_alpha_threshold(0.05, "error_variance_rel") == pytest.approx(a_var, rel=1e-9, abs=0.0)
    assert AN.validity_alpha_threshold(0.05, "error_power_rel") == pytest.approx(a_pow, rel=1e-9, abs=0.0)
    assert AN.validity_alpha_threshold(0.05) == pytest.approx(min(a_tot, a_var), rel=1e-9, abs=0.0)
    c = adc.ADCConfig(12, 1.0)
    d = c.step_v
    assert AN.noise_model(d / (a_tot * 0.999), c).status == AN.VALID           # just below the threshold (sigma just above)
    assert AN.noise_model(d / (a_tot * 1.001), c).status == AN.OUT_OF_VALIDITY
    assert AN.noise_model(d / 2.3, c).status == AN.OUT_OF_VALIDITY             # alpha = 2.3 (the old document value): bound 7.5 %
    assert AN.model_deviation_bound(2.3).total_power_rel == pytest.approx(_own_bounds(2.3)["total_power_rel"], rel=1e-12, abs=0.0)
    assert 0.07 < AN.model_deviation_bound(2.3).total_power_rel < 0.08
    assert AN.gaussian_sqnr_model(d / (a_pow * 0.999), c).status == AN.VALID
    assert AN.gaussian_sqnr_model(d / (a_pow * 1.001), c).status == AN.OUT_OF_VALIDITY
    assert AN.validity_alpha_threshold(0.05, "total_power_rel") < a_pow         # noise_model is stricter than the SQNR model
    assert AN.validity_alpha_threshold(0.01) < AN.validity_alpha_threshold(0.05) < AN.validity_alpha_threshold(0.2)
    with pytest.raises(ValueError, match="quantity"):
        AN.validity_alpha_threshold(0.05, "nope")
    with pytest.raises(ValueError, match="rel_tol"):
        AN.validity_alpha_threshold(1.5)
    for needle in ("2.178", "0.459"):
        assert needle in AN.__doc__
    assert "2.487" in AN.gaussian_sqnr_model.__doc__ and "0.402" in AN.gaussian_sqnr_model.__doc__
    assert ">~ 0.45 Delta at 5%" not in AN.gaussian_sqnr_model.__doc__


# -------------------------------------------------------- m2 (round 1 naming): the sine model's equidistributed-phase hypothesis
def test_sine_model_hypothesis_is_stated_and_coherent_sampling_breaks_it():
    """VALID (bound 1.6 %) does not cover coherent sampling: A = 1000.37 Delta sampled at f_s/4, phase 0, takes the values
    0, +A, 0, -A; the nearest levels are 0 and +-1000 Delta, so e = 0 on half the samples and e = -+0.37 Delta on the other
    half: mean e^2 = 0.37^2 Delta^2 / 2 (DERIVED, exact), i.e. 12 * 0.37^2 / 2 = 0.8214 of the model Delta^2/12, outside the
    stated bound; the reason and the hypothesis field say that the status does not check this."""
    c = adc.ADCConfig(12, 1.0)
    d = c.step_v
    a = 1000.37 * d
    m = AN.sine_sqnr_model(a, c)
    assert m.status == AN.VALID and m.deviation_bound_rel < 0.02
    assert m.input_hypothesis == AN.SINE_HYPOTHESIS and "equidistributed" in AN.SINE_HYPOTHESIS
    assert "incommensurate" in m.reason and "NOT checked" in m.reason
    assert "incommensurate" in AN.sine_sqnr_model(5 * d, c).reason and AN.sine_sqnr_model(5 * d, c).status == AN.OUT_OF_VALIDITY
    n = 4096
    x = a * np.sin(2 * np.pi * np.arange(n) / 4)
    x[np.abs(x) < 1e-9 * d] = 0.0                    # sin(pi) rounding noise: exactly 0 at the zero crossings
    o = adc.quantize(x, c)
    ratio = float(np.mean(o.error_v ** 2)) / m.error_power_v2
    assert ratio == pytest.approx(12 * 0.37 ** 2 / 2, rel=1e-9, abs=0.0)
    assert abs(ratio - 1) > 10 * m.deviation_bound_rel
    # incommensurate sampling (golden-ratio phase step): the same amplitude IS inside the stated bound
    th = 2 * np.pi * np.mod(np.arange(2 ** 18) * 0.6180339887498949, 1.0)
    o2 = adc.quantize(a * np.sin(th), c)
    assert abs(float(np.mean(o2.error_v ** 2)) / m.error_power_v2 - 1) <= m.deviation_bound_rel
    assert AN.gaussian_sqnr_model(d, c).input_hypothesis == AN.GAUSSIAN_HYPOTHESIS


# --------------------------------------------------------------- M2: whiteness of the quantization error (hypothesis H5)
def test_h5_is_a_declared_spectral_hypothesis():
    assert "H5" in AN.HYPOTHESES and "SPECTRAL" in AN.HYPOTHESES["H5"] and "white" in AN.HYPOTHESES["H5"]
    assert "H5" in AN.__doc__ and "quantization_whiteness" in AN.__doc__
    assert "H5" in AN.VALIDITY_NOTE
    assert "NO VALIDITY CLAIM" in AN.in_band_noise_increase_db.__doc__ and "NO VALIDITY CLAIM" in AN.quantization_psd_v2_per_hz.__doc__
    c = adc.ADCConfig(8, 1.0)
    assert "H5" in AN.noise_model(c.step_v, c).hypotheses


@pytest.mark.parametrize("alpha,rho,mu", [(1.0, 0.993, 0.3), (1.0, 0.9995, 0.3), (2.0, 0.9, 0.21), (3.0, 0.5, 0.0),
                                           (4.0, 0.99, 0.37), (1.0, -0.4, 0.1)])
def test_error_lag_series_vs_monte_carlo(alpha, rho, mu):
    """Exact lag covariance (double series) against adc.quantize on 1.5e6 iid jointly Gaussian pairs. Tolerance: Z2 times the
    sample SE of the mean of the centred product (e1 - E e)(e2 - E e), E e from the single-sample series (derived: iid pairs)."""
    c = adc.ADCConfig(12, 2048.0)                    # Delta = 1
    d = c.step_v
    s = d / alpha
    n = 1_500_000
    rng = np.random.default_rng(SEEDS2["pair"] + int(100 * alpha) + int(1000 * abs(rho)))
    z1 = rng.normal(size=n)
    z2 = rho * z1 + math.sqrt(1 - rho ** 2) * rng.normal(size=n)
    e1 = adc.quantize(mu * d + s * z1, c).error_v
    e2 = adc.quantize(mu * d + s * z2, c).error_v
    lag = AN.gaussian_error_lag_correlation(mu * d, s, c, rho)
    m1 = AN.gaussian_error_moments(mu * d, s, c).mean_error_v
    prod = (e1 - m1) * (e2 - m1)
    assert abs(float(np.mean(prod)) - lag.error_covariance_v2) <= Z2 * float(np.std(prod, ddof=1) / math.sqrt(n))
    assert lag.error_variance_v2 == AN.gaussian_error_moments(mu * d, s, c).error_variance_v2
    assert lag.error_correlation == lag.error_covariance_v2 / lag.error_variance_v2 and lag.label == "SYNTHETIC"


def test_error_lag_series_identities_and_refusals():
    c = adc.ADCConfig(10, 1.0)
    d = c.step_v
    s = d / 2
    # independent samples, one level: error covariance exactly 0 (the series factorizes); antisymmetry rho -> -rho at mu = 0
    assert abs(AN.gaussian_error_lag_correlation(0.3 * d, s, c, 0.0).error_covariance_v2) <= 1e-14 * d * d
    p = AN.gaussian_error_lag_correlation(0.0, s, c, 0.7).error_covariance_v2
    q = AN.gaussian_error_lag_correlation(0.0, s, c, -0.7).error_covariance_v2
    assert abs(p) > 1e-4 * d * d and q == pytest.approx(-p, rel=1e-12, abs=0.0)        # e(-x) = -e(x) at mu = 0: Cov odd in rho
    # several levels, independent samples: the covariance is the spread over the levels of E[e | mu] (quadrature oracle)
    mus = np.array([0.0, 0.21 * d, 0.5 * d, 0.37 * d])
    e1 = np.array([_quad_moments(m, s, d)[0] for m in mus])
    pooled = AN.gaussian_error_lag_correlation(mus, s, c, 0.0)
    assert pooled.error_covariance_v2 == pytest.approx(np.mean(e1 ** 2) - np.mean(e1) ** 2, abs=1e-9 * d * d)
    assert pooled.n_levels == 4
    # monotone in |rho| and bounded by 1
    r = [AN.gaussian_error_lag_correlation(0.3 * d, d, c, x).error_correlation for x in (0.0, 0.5, 0.9, 0.99, 0.999)]
    assert all(b >= a - 1e-12 for a, b in zip(r, r[1:])) and r[-1] < 1.0 and r[-1] > 0.3
    # first-harmonic estimate (6/pi^2) exp(-4 pi^2 (1 - rho)/alpha^2) is the right order at alpha = 1 (within 15 %)
    for rho in (0.97, 0.99, 0.995):
        est = 6 / math.pi ** 2 * math.exp(-4 * math.pi ** 2 * (1 - rho))
        assert est == pytest.approx(AN.gaussian_error_lag_correlation(0.3 * d, d, c, rho).error_correlation, rel=0.15, abs=0.0)
    with pytest.raises(ValueError, match="analog_correlation"):
        AN.gaussian_error_lag_correlation(0.0, s, c, 1.0)                       # fully correlated: series refused
    for bad in (1.5, -1.5, 3.0):
        with pytest.raises(ValueError, match=r"analog_correlation must be in \[-1, 1\]"):
            AN.gaussian_error_lag_correlation(0.0, s, c, bad)
    with pytest.raises(ValueError, match="mean_v"):
        AN.gaussian_error_lag_correlation(np.zeros(AN.LAG_MAX_LEVELS + 1), s, c, 0.5)
    with pytest.raises(ValueError, match="sigma_v"):
        AN.gaussian_error_lag_correlation(0.0, d / (AN.ALPHA_SERIES_MAX * 1.01), c, 0.5)
    with pytest.raises(ValueError, match="sigma_v"):
        AN.gaussian_error_lag_correlation(0.0, 0.0, c, 0.5)


def test_whiteness_status_and_in_band_model():
    c = adc.ADCConfig(12, 1.0)
    d = c.step_v
    s = d                                            # alpha = 1
    w0 = AN.quantization_whiteness(s, c, 0.02, mean_v=0.3 * d)
    assert w0.status == AN.VALID and abs(w0.error_lag1_correlation) <= w0.white_tol and w0.hypothesis == "H5"
    assert w0.require_valid() is w0
    w1 = AN.quantization_whiteness(s, c, 0.993, mean_v=0.3 * d)
    assert w1.status == AN.OUT_OF_VALIDITY and w1.error_lag1_correlation > 0.4 and "analog_lag1_correlation" in w1.reason
    with pytest.raises(ValueError, match="OUT_OF_VALIDITY"):
        w1.require_valid()
    assert AN.quantization_whiteness(s, c, 0.993, mean_v=0.3 * d, white_tol=0.9).status == AN.VALID     # follows white_tol
    neg = AN.quantization_whiteness(s, c, -0.993, mean_v=0.0)                  # anti-correlated samples are not white either
    assert neg.status == AN.OUT_OF_VALIDITY and neg.error_lag1_correlation < -0.4
    u = AN.quantization_whiteness(s, c, None)
    assert u.status == AN.NOT_EVALUATED and "analog_lag1_correlation" in u.reason and math.isnan(u.error_lag1_correlation)
    assert AN.quantization_whiteness(0.0, c, 0.5).status == AN.NOT_EVALUATED
    far = AN.quantization_whiteness(s, c, 1.0 - 1e-12)
    assert far.status == AN.NOT_EVALUATED and "analog_lag1_correlation" in far.reason
    with pytest.raises(ValueError, match="analog_lag1_correlation"):
        AN.quantization_whiteness(s, c, 1.2)
    with pytest.raises(ValueError, match="white_tol"):
        AN.quantization_whiteness(s, c, 0.5, white_tol=0.0)
    # the whiteness status is monotone in the analog correlation: crossing white_tol between 0.9 and 0.99 at alpha = 1
    st = [AN.quantization_whiteness(s, c, r, mean_v=0.3 * d).status for r in (0.0, 0.5, 0.9, 0.97, 0.99, 0.999)]
    assert st[:3] == [AN.VALID] * 3 and st[-2:] == [AN.OUT_OF_VALIDITY] * 2
    # combined in-band model: values equal the legacy white functions; status follows both sub-statuses
    legacy_db = AN.in_band_noise_increase_db(c, 2000.0, 250.0, 1e-6)
    ok = AN.in_band_noise_model(c, 2000.0, 250.0, 1e-6, sigma_v=s, analog_lag1_correlation=0.0, mean_v=0.3 * d)
    assert ok.status == AN.VALID and ok.increase_db == legacy_db and ok.psd_v2_per_hz == AN.quantization_psd_v2_per_hz(c, 2000.0)
    assert ok.quantization_band_power_v2 == pytest.approx(AN.quantization_power_v2(c) * 250.0 / 1000.0, rel=1e-14, abs=0.0)
    assert ok.require_valid() is ok and ok.noise.status == AN.VALID and ok.whiteness.status == AN.VALID
    bad = AN.in_band_noise_model(c, 2000.0, 250.0, 1e-6, sigma_v=s, analog_lag1_correlation=0.993, mean_v=0.3 * d)
    assert bad.status == AN.OUT_OF_VALIDITY and bad.increase_db == legacy_db and "whiteness H5: OUT_OF_VALIDITY" in bad.reason
    with pytest.raises(ValueError, match="OUT_OF_VALIDITY"):
        bad.require_valid()
    unk = AN.in_band_noise_model(c, 2000.0, 250.0, 1e-6, sigma_v=s)               # correlation not supplied: never assumed white
    assert unk.status == AN.NOT_EVALUATED and "analog_lag1_correlation" in unk.reason
    small = AN.in_band_noise_model(c, 2000.0, 250.0, 1e-6, sigma_v=d / 20, analog_lag1_correlation=0.0)   # total power fails too
    assert small.status == AN.OUT_OF_VALIDITY and small.noise.status == AN.OUT_OF_VALIDITY
    assert AN.in_band_noise_model(c, 2000.0, 250.0, 1e-6, sigma_v=0.0, analog_lag1_correlation=0.0).status == AN.NOT_EVALUATED
    with pytest.raises(ValueError, match="band_hz"):
        AN.in_band_noise_model(c, 2000.0, 1500.0, 1e-6, sigma_v=s, analog_lag1_correlation=0.0)


def _rho_butter2(tau, f3db=100e3):
    """Analytic autocorrelation of white noise through a 2-pole Butterworth low-pass: exp(-a t)(cos a t + sin a |t|),
    a = 2 pi f3db / sqrt 2 (poles at a(-1 +- j); verified against the measured lag-1 values below)."""
    a = 2 * math.pi * f3db / math.sqrt(2)
    return math.exp(-a * tau) * (math.cos(a * tau) + math.sin(a * tau))


def _blocks_mean_se(vals):
    v = np.asarray(vals, dtype=float)
    return float(np.mean(v)), float(np.std(v, ddof=1) / math.sqrt(v.size))


def _lag1_blocks(x, nb=20):
    b = np.asarray(x)[: (len(x) // nb) * nb].reshape(nb, -1)
    return [float(np.corrcoef(r[:-1], r[1:])[0, 1]) for r in b]


def _predicted_lowband_ratio(mu, sigma, cfg, spacing):
    """Low-frequency PSD of the error over the white value: (Var e + 2 sum_k Cov_k) / (Delta^2/12), Cov_k from the exact lag
    series with the analytic analog correlation rho(k T) (lags until the covariance is below 1e-6 Var e)."""
    var = AN.gaussian_error_lag_correlation(mu, sigma, cfg, _rho_butter2(spacing)).error_variance_v2
    tot, k = var, 1
    while k < 500:
        ck = AN.gaussian_error_lag_correlation(mu, sigma, cfg, _rho_butter2(k * spacing)).error_covariance_v2
        tot += 2 * ck
        if abs(ck) < 1e-6 * var and k > 3:
            break
        k += 1
    return tot / (cfg.step_v ** 2 / 12)


def _welch_lowband_ratio(e, spacing):
    f, P = signal.welch(e - np.mean(e), fs=1.0 / spacing, nperseg=4096, window="hann")
    sel = (f > 0) & (f <= 0.02 * f[-1])
    return float(np.mean(P[sel]) / (2.0 * np.var(e) * spacing))


@pytest.mark.parametrize("spacing_us", [5.0, 0.2, 0.05])
def test_whiteness_of_quantization_error_stage6_chain_at_three_spacings(spacing_us):
    """Stage 6 chain (2-pole Butterworth 100 kHz), alpha = 1 (the total-power model is VALID), level 0.3 Delta, n = 200000.
    Review M2: the error is white at 5 us (analog lag-1 0.02) and NOT white at 0.2 us (0.993) and 0.05 us (0.9995).
    (a) measured analog lag-1 vs the analytic Butterworth value; (b) measured error lag-1 vs the exact double series
    (20 blocks, Student t); (c) Welch low-band (< 2 % of Nyquist) PSD over the white value vs the lag-sum prediction, EMPIRICAL
    10 % (Welch relative SE ~ 2 % for ~100 effective segments x ~20 bins, plus the 2-4 % low-band bias of the per-segment
    detrend seen at the white spacing); (d) the white model underestimates the in-band quantization power exactly where the
    status says OUT_OF_VALIDITY; (e) the module's measured diagnostic agrees."""
    spacing = spacing_us * 1e-6
    c = _cfg(1.0)
    d = c.step_v
    sigma = _sigma()
    mu = 0.3 * d
    n = 200000
    chain, src = _chain()
    t = np.arange(n) * spacing
    o = NP.observable_if(chain, t, np.full(n, mu), sources=(src,), seed=SEEDS2["w"] + int(spacing_us * 100),
                         deterministic_provenance="synthetic test level", start="stationary")
    st = AN.measure_realization(o, c)
    rho_a = _rho_butter2(spacing)
    m_n, se_n = _blocks_mean_se(_lag1_blocks(o.noise_v))
    assert abs(m_n - rho_a) <= T2 * se_n + 1e-12                                    # (a)
    pred = AN.gaussian_error_lag_correlation(mu, sigma, c, rho_a)
    e = st.adc_output.error_v
    m_e, se_e = _blocks_mean_se(_lag1_blocks(e))
    assert abs(m_e - pred.error_correlation) <= T2 * se_e + 1e-12                   # (b)
    ratio = _welch_lowband_ratio(e, spacing)
    expect = _predicted_lowband_ratio(mu, sigma, c, spacing)
    assert ratio == pytest.approx(expect, rel=0.10, abs=0.0)                         # (c)
    wh = AN.quantization_whiteness(sigma, c, rho_a, mean_v=mu)
    white = spacing_us >= 1.0
    assert (wh.status == AN.VALID) == white
    assert (st.error_whiteness_check == "PASS") == white and st.error_lag1_autocorrelation == pytest.approx(
        np.corrcoef(e[:-1], e[1:])[0, 1], rel=1e-12, abs=1e-15)                      # (e)
    model_total = AN.noise_model(sigma, c, mean_v=mu)
    assert model_total.status == AN.VALID                                            # total power is fine in every case
    if white:
        assert 0.85 <= ratio <= 1.15
    else:
        assert ratio > 2.0                                                           # (d) the white claim is wrong by > 2x
        im = AN.in_band_noise_model(c, 1.0 / spacing, 0.02 * 0.5 / spacing, sigma ** 2 * 0.02, sigma_v=sigma,
                                    analog_lag1_correlation=rho_a, mean_v=mu)
        assert im.status == AN.OUT_OF_VALIDITY and im.noise.status == AN.VALID and im.whiteness.status == AN.OUT_OF_VALIDITY
    # total power is unaffected by whiteness: output error power = sigma^2 + Delta^2/12 within its (correlated-sample) SE
    # via blocks of the paired per-sample power
    blocks = ((st.adc_output.level_v - o.deterministic_v) ** 2)[: (n // 20) * 20].reshape(20, -1).mean(axis=1)
    mb, sb = _blocks_mean_se(blocks)
    assert abs(mb - (sigma ** 2 + d * d / 12)) <= T2 * sb + AN.model_deviation_bound(1.0).total_power_rel * mb


