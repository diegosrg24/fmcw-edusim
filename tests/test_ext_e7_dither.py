"""E7 - dither of fmcwsim/adc_nonideal.py. SYNTHETIC.

Oracle (derived here, independent of the module): the CONDITIONAL moments of the total error e = Q(v + d) - v (non-subtractive) or
e_s = Q(v + d) - d - v (subtractive) given the input v, for a dither d with density p, computed EXACTLY by summation over the quantizer
cells (in LSB, Delta = 1, rounding half up):
    non-subtractive:  E[e^m | v] = sum_k (k - v)^m [F(k + 1/2 - v) - F(k - 1/2 - v)]        (F the dither CDF)
    subtractive:      E[e_s^m | v] = sum_k integral_{k-1/2-v}^{k+1/2-v} p(u) (k - v - u)^m du
Theory (DERIVED in the test docstrings, by the characteristic function of the dither at multiples of 2 pi / Delta, i.e. Poisson summation):
    RPDF of width 1 LSB (a = 1/2), non-subtractive:  E[e | v] = 0 for every v; E[e^2 | v] = f (1 - f) with f = frac(v) (v dependent).
    TPDF of 1 LSB peak (a = 1), non-subtractive:     E[e | v] = 0 and E[e^2 | v] = 1/4 for every v; E[e^3 | v] depends on v.
    RPDF (width integer), subtractive:                e_s is uniform on [-1/2, 1/2) for every v: E[e_s^m] = (1/2)^m / (m + 1) (m even), 0 (m odd).
The Monte-Carlo comparisons use K = 5 standard errors with the standard errors taken from the EXACT conditional moments.
"""
import math

import numpy as np
import pytest
from scipy import integrate

from fmcwsim import adc
from fmcwsim import adc_nonideal as nz

CFG = adc.ADCConfig(8, 1.0)           # Delta = 2^-7 V (power of two)
D = CFG.step_v
K = 5.0


# ------------------------------------------------------------------------------------------------ exact oracle (LSB)
def dither_models(kind, a):
    """(pdf, cdf, support, kinks) of the dither in LSB."""
    if kind == "rpdf":
        return (lambda u: 0.5 / a, lambda x: min(1.0, max(0.0, (x + a) / (2 * a))), (-a, a), ())
    if kind == "tpdf":
        def cdf(x):
            if x <= -a:
                return 0.0
            if x >= a:
                return 1.0
            return (x + a) ** 2 / (2 * a * a) if x <= 0 else 1.0 - (a - x) ** 2 / (2 * a * a)
        return (lambda u: max(0.0, a - abs(u)) / (a * a), cdf, (-a, a), (0.0,))
    s = a
    return (lambda u: math.exp(-0.5 * (u / s) ** 2) / (s * math.sqrt(2 * math.pi)),
            lambda x: 0.5 * (1.0 + math.erf(x / (s * math.sqrt(2.0)))), (-12 * s, 12 * s), ())


def moments_nonsub(v, kind, a, orders):
    _, cdf, (lo, hi), _ = dither_models(kind, a)
    out = {m: 0.0 for m in orders}
    for k in range(math.floor(v + lo) - 2, math.ceil(v + hi) + 3):
        p = cdf(k + 0.5 - v) - cdf(k - 0.5 - v)
        for m in orders:
            out[m] += (k - v) ** m * p
    return out


def moments_sub(v, kind, a, orders):
    pdf, _, (lo, hi), kinks = dither_models(kind, a)
    out = {m: 0.0 for m in orders}
    for k in range(math.floor(v + lo) - 1, math.ceil(v + hi) + 2):
        c0, c1 = max(k - 0.5 - v, lo), min(k + 0.5 - v, hi)
        if c1 <= c0:
            continue
        pts = [p for p in kinks if c0 < p < c1] or None
        for m in orders:
            out[m] += integrate.quad(lambda u: pdf(u) * (k - v - u) ** m, c0, c1, points=pts, epsabs=1e-14, epsrel=1e-13)[0]
    return out


VGRID = [0.0, 0.1, 0.25, 0.4, 0.5, 0.75, 0.9, 3.3]


# ------------------------------------------------------------------------------------------------ moment properties
def test_rpdf_nonsubtractive_first_moment_signal_independent_second_is_not():
    """RPDF width 1 LSB (a = 1/2): E[e|v] = 0 for every v; E[e^2|v] = f (1 - f) (closed form, f = frac v): v dependent."""
    vars_ = []
    for v in VGRID:
        m = moments_nonsub(v, "rpdf", 0.5, (1, 2))
        f = v - math.floor(v)
        assert abs(m[1]) < 1e-12
        assert m[2] == pytest.approx(f * (1 - f), abs=1e-12)
        vars_.append(m[2])
    assert max(vars_) - min(vars_) > 0.2                      # noise modulation: 0 at f = 0, 1/4 at f = 1/2


def test_tpdf_one_lsb_peak_nonsubtractive_first_two_moments_signal_independent():
    """TPDF of 1 LSB peak: E[e|v] = 0 and E[e^2|v] = 1/4 for EVERY v (zeros of order 2 of the characteristic function sinc^2 at the
    non-zero multiples of 2 pi / Delta); the third moment is NOT constant (order-2 zeros cover moments 1 and 2 only)."""
    third = []
    for v in VGRID + [0.05, 0.33, 0.6180339887]:
        m = moments_nonsub(v, "tpdf", 1.0, (1, 2, 3))
        assert abs(m[1]) < 1e-12 and m[2] == pytest.approx(0.25, abs=1e-12)
        third.append(m[3])
    assert max(third) - min(third) > 1e-2


def test_tpdf_two_lsb_peak_is_also_signal_independent_up_to_order_two():
    """Sum of two RPDFs of width 2 LSB (a = 2): the characteristic function sinc^2(2 .) still has double zeros at the non-zero multiples
    of 2 pi / Delta, so E[e|v] = 0 and E[e^2|v] = 1/12 + a^2/6 = 1/12 + 4/6 (quantization + dither power, independent errors)."""
    for v in VGRID:
        m = moments_nonsub(v, "tpdf", 2.0, (1, 2))
        assert abs(m[1]) < 1e-12 and m[2] == pytest.approx(1.0 / 12.0 + 4.0 / 6.0, abs=1e-12)


@pytest.mark.parametrize("kind,a", [("rpdf", 0.5), ("rpdf", 1.0), ("tpdf", 1.0), ("tpdf", 2.0)])
def test_subtractive_dither_error_is_uniform_whatever_the_signal(kind, a):
    """Subtractive dither whose characteristic function vanishes at the non-zero multiples of 2 pi / Delta (RPDF with integer width, TPDF
    with integer a): the error Q(v + d) - (v + d) is uniform on [-1/2, 1/2) and independent of v: E[e^m] = (1/2)^m / (m + 1), m even."""
    for v in VGRID[:6]:
        m = moments_sub(v, kind, a, (1, 2, 3, 4, 6))
        for order, val in m.items():
            exact = 0.0 if order % 2 else 0.5 ** order / (order + 1)
            assert val == pytest.approx(exact, abs=2e-12), (kind, a, v, order)


def test_gaussian_dither_nonsubtractive_is_approximately_signal_independent_poisson_tail():
    """Gaussian dither sigma (LSB), e = u + eps(v + u), eps = round(w) - w = sum_k (-1)^k sin(2 pi k w) / (pi k). Poisson summation / Stein's
    lemma (E[u g(u)] = sigma^2 E[g'(u)]) give, to first order in q = exp(-2 pi^2 sigma^2):
        E[e | v]   = O(q / pi)                                 (|.| <= q / pi)
        E[e^2 | v] = sigma^2 + 1/12 + 2 E[u eps] + (E[eps^2] - 1/12),  2 E[u eps] -> -4 sigma^2 q cos(2 pi v) (first harmonic, k = 1),
                     E[eps^2] - 1/12 -> -(q / pi^2) cos(2 pi v) from the adjacent-harmonic pairs (the signs are those of the
    first harmonic; only the magnitudes enter the bound) so |E[e^2 | v] - sigma^2 - 1/12| <= (4 sigma^2 + 1/pi^2) q (second harmonics ~ q^4 neglected),
    attained at v = 0 (the exact numbers of this test confirm the derivation to 0.2 %)."""
    sig = 1.0
    q = math.exp(-2 * math.pi ** 2 * sig ** 2)
    bound = (4 * sig ** 2 + 1 / math.pi ** 2) * q
    for v in VGRID:
        m = moments_nonsub(v, "gaussian", sig, (1, 2))
        assert abs(m[1]) <= q / math.pi * (1 + 1e-6) + 1e-13
        assert abs(m[2] - (sig ** 2 + 1.0 / 12.0)) <= bound * (1 + 1e-6) + 1e-13
    m0 = moments_nonsub(0.0, "gaussian", sig, (2,))[2]
    assert abs(m0 - (sig ** 2 + 1.0 / 12.0)) == pytest.approx(bound, rel=2e-3)
    m = moments_nonsub(0.5, "gaussian", 0.3, (1, 2))               # small sigma: clearly v dependent
    assert abs(m[2] - (0.09 + 1.0 / 12.0)) > 1e-3

# ------------------------------------------------------------------------------------------- through the converter (MC)
def run_dc(v_lsb, spec, n=1 << 17):
    v = (32 + v_lsb) * D                                  # a mid-range DC level of the quantizer, in volts
    out = nz.convert(np.full(n, v), np.arange(n) / 1e3, CFG, nz.Impairments(dither=spec))
    assert out.n_saturated == 0
    return out, v / D


@pytest.mark.parametrize("v_lsb", [0.0, 0.25, 0.5, 0.8])
@pytest.mark.parametrize("kind,a,sub", [("rpdf", 0.5, False), ("tpdf", 1.0, False), ("gaussian", 1.0, False),
                                        ("rpdf", 0.5, True), ("tpdf", 1.0, True)])
def test_monte_carlo_conditional_moments_match_the_exact_oracle(kind, a, sub, v_lsb):
    """Sample mean and variance of the converter's total error against the exact conditional moments; tolerances K standard errors:
    SE(mean) = sd / sqrt(n); SE(var) = sqrt((E e^4 - var^2) / n) (central moments from the oracle itself, first moment ~ 0)."""
    n = 1 << 17
    out, vl = run_dc(v_lsb, nz.DitherSpec(kind, a, subtractive=sub, seed=17 + int(100 * v_lsb)), n)
    e = out.error_v / D                                       # total error in LSB (level - ideal sample)
    orders = (1, 2, 4)
    mo = (moments_sub if sub else moments_nonsub)(vl, kind, a, orders)
    mean_o, var_o = mo[1], mo[2] - mo[1] ** 2
    m4 = mo[4]
    se_mean = math.sqrt(max(var_o, 0.0) / n)
    se_var = math.sqrt(max(m4 - var_o ** 2, 0.0) / n)
    assert abs(e.mean() - mean_o) <= K * se_mean + 1e-12
    # var_hat = mean(e^2) - mean_hat^2: the second term adds at most (K se_mean)^2 (the mean check just above)
    assert abs(e.var() - var_o) <= K * se_var + (K * se_mean) ** 2 + 1e-12


def test_tpdf_removes_the_noise_modulation_that_rpdf_leaves():
    """At the same DC level the RPDF error variance swings from 0 (f = 0) to 1/4 (f = 1/2) while TPDF stays at 1/4 (EXACT oracle values,
    Monte-Carlo within K SE of them): the module's TPDF and RPDF generators reproduce the stated property."""
    n = 1 << 17
    for v_lsb, rp, tp in ((0.0, 0.0, 0.25), (0.5, 0.25, 0.25)):
        e_r = run_dc(v_lsb, nz.DitherSpec("rpdf", 0.5, seed=3), n)[0].error_v / D
        e_t = run_dc(v_lsb, nz.DitherSpec("tpdf", 1.0, seed=4), n)[0].error_v / D
        assert e_r.var() == pytest.approx(rp, abs=K * math.sqrt(0.2 / n) + 1e-12)
        assert e_t.var() == pytest.approx(tp, abs=K * math.sqrt(0.3 / n))


def test_subtractive_level_is_code_minus_dither_and_nonsubtractive_level_is_code():
    n = 4096
    sub = nz.convert(np.full(n, 0.3), np.arange(n) / 1e3, CFG, nz.Impairments(dither=nz.DitherSpec("tpdf", 1.0, True, seed=2)))
    non = nz.convert(np.full(n, 0.3), np.arange(n) / 1e3, CFG, nz.Impairments(dither=nz.DitherSpec("tpdf", 1.0, False, seed=2)))
    assert np.array_equal(sub.codes, non.codes) and np.array_equal(sub.dither_v, non.dither_v)
    assert np.array_equal(non.level_v, non.codes.astype(float) * D)
    assert np.array_equal(sub.level_v, sub.codes.astype(float) * D - sub.dither_v)
    assert np.array_equal(sub.v_input_v, 0.3 + sub.dither_v)


# --------------------------------------------------------------------------------------------- dither generators
@pytest.mark.parametrize("kind,a,kurt", [("rpdf", 0.5, 9 / 5), ("rpdf", 1.7, 9 / 5), ("tpdf", 1.0, 12 / 5), ("tpdf", 0.6, 12 / 5),
                                         ("gaussian", 0.8, 3.0)])
def test_dither_generator_distribution(kind, a, kurt):
    """Variance (LSB^2): RPDF on [-a, a] -> a^2 / 3; TPDF (two uniforms of width a, triangular on [-a, a]) -> a^2 / 6; Gaussian -> a^2.
    Relative SE of the sample variance sqrt((kurtosis - 1) / n) (kurtosis 9/5, 12/5, 3 of the uniform, triangular, Gaussian).
    Support: |d| <= a LSB exactly (RPDF, TPDF). Zero mean within K SE; no correlation with a signal or with itself (white)."""
    n = 1 << 17
    spec = nz.DitherSpec(kind, a, seed=8)
    d = spec.generate(n, 1.0)
    var = {"rpdf": a * a / 3.0, "tpdf": a * a / 6.0, "gaussian": a * a}[kind]
    assert abs(d.var() / var - 1.0) < K * math.sqrt((kurt - 1.0) / n)
    assert abs(d.mean()) < K * math.sqrt(var / n)
    if kind != "gaussian":
        assert np.max(np.abs(d)) <= a
    r1 = float(np.dot(d[:-1], d[1:]) / np.dot(d, d))
    assert abs(r1) < K / math.sqrt(n)
    s = np.sin(2 * math.pi * 0.0137 * np.arange(n))
    assert abs(float(np.dot(s, d) / math.sqrt(np.dot(s, s) * np.dot(d, d)))) < K / math.sqrt(n)
    step = 0.003
    assert np.array_equal(spec.generate(n, step), d * step)         # volts = LSB * Delta, same draw
    assert not np.array_equal(nz.DitherSpec(kind, a, seed=9).generate(n, 1.0), d)
    assert np.array_equal(nz.DitherSpec(kind, a, seed=8).generate(n, 1.0), d)


def test_dither_off_is_bit_for_bit_the_ideal_converter():
    n = 2000
    t = np.arange(n) / 1e3
    sig = lambda tt: 0.9 * np.cos(2 * math.pi * 13.7 * tt)
    a = nz.convert(sig, t, CFG, nz.Impairments(dither=nz.DitherSpec()))
    b = adc.quantize(sig(t), CFG, t_s=t)
    assert a.active == () and a.dither_v is None
    assert np.array_equal(a.codes, b.codes) and np.array_equal(a.error_v, b.error_v)


def test_dither_decorrelates_the_error_from_a_slow_signal():
    """A slow ramp-like sine quantized without dither has an error strongly correlated with the signal (sawtooth); TPDF 1 LSB dither
    removes the dependence of the error MEAN on the signal: the binned mean error is within K SE of 0 in every bin (derived SE per bin
    sqrt(1/4 / n_bin)), while without dither some bins have |mean| of order 0.1-0.25 LSB."""
    n = 1 << 17
    t = np.arange(n) / 1e3
    sig = lambda tt: 0.6 * np.sin(2 * math.pi * 0.0023 * tt)      # ~0.3 cycles over the record: slow
    def binned(spec):
        out = nz.convert(sig, t, CFG, nz.Impairments(dither=spec))
        e = out.error_v / D
        frac = (out.x_v / D) % 1.0
        edges = np.linspace(0, 1, 11)
        idx = np.digitize(frac, edges[1:-1])
        return np.array([e[idx == b].mean() for b in range(10)]), np.array([np.sum(idx == b) for b in range(10)])
    m0, _ = binned(nz.DitherSpec())
    mt, cnt = binned(nz.DitherSpec("tpdf", 1.0, seed=1))
    assert np.max(np.abs(m0)) > 0.1
    assert np.all(np.abs(mt) < K * np.sqrt(0.25 / cnt))


@pytest.mark.parametrize("kwargs,param", [
    (dict(kind="rpdf", amplitude_lsb=0.5), "dither.seed"), (dict(kind="rpdf", amplitude_lsb=0.0, seed=1), "dither.amplitude_lsb"),
    (dict(kind="none", amplitude_lsb=0.5), "dither.kind"), (dict(kind="none", subtractive=True), "dither.kind"),
    (dict(kind="blue", amplitude_lsb=1.0, seed=1), "dither.kind"), (dict(kind="tpdf", amplitude_lsb=-1.0, seed=1), "dither.amplitude_lsb"),
    (dict(kind="tpdf", amplitude_lsb=1.0, seed=1.5), "dither.seed"), (dict(kind="tpdf", amplitude_lsb=1.0, seed=1, subtractive="yes"),
                                                                    "dither.subtractive")])
def test_dither_spec_refusals_name_the_parameter(kwargs, param):
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.DitherSpec(**kwargs)
    assert e.value.parameter == param


# ------------------------------------------------------------------------------- model helper vs the exact oracle
@pytest.mark.parametrize("kind,a,sub", [("tpdf", 1.0, False), ("tpdf", 2.0, False), ("tpdf", 1.0, True), ("rpdf", 0.5, True),
                                        ("rpdf", 1.0, True)])
def test_dither_total_error_power_helper_equals_oracle_second_moment_at_every_v(kind, a, sub):
    """The helper's total error power (V^2) equals E[e^2 | v] * Delta^2 for every v of the grid (so it is signal independent)."""
    val = nz.dither_total_error_power_v2(kind, a, sub, CFG)
    for v in VGRID:
        m = (moments_sub if sub else moments_nonsub)(v, kind, a, (2,))
        assert val == pytest.approx(m[2] * D * D, rel=1e-9)


@pytest.mark.parametrize("kind,a,sub", [("gaussian", 1.0, False), ("gaussian", 1.0, True), ("rpdf", 0.5, False),
                                        ("tpdf", 1.5, False), ("rpdf", 0.7, True),
                                        ("rpdf", 1e-13, True), ("rpdf", 4e-13, True), ("tpdf", 1e-13, True), ("tpdf", 1e-13, False)])
def test_dither_total_error_power_is_refused_where_not_exact(kind, a, sub):
    """E7-R4: the zero of the characteristic function at 1 / Delta needs an integer width >= 1 LSB; a vanishing width (2a < 1) is refused (before
    the guard round(2a) >= 1 a = 1e-13 was accepted as Delta^2 / 12)."""
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.dither_total_error_power_v2(kind, a, sub, CFG)
    assert e.value.parameter == "dither"


def test_vanishing_subtractive_dither_error_power_is_signal_dependent_so_the_closed_form_must_not_apply():
    """E7-R4 oracle: for a -> 0 the subtractive error Q(v + d) - d - v tends to Q(v) - v, whose square is (v - round(v))^2 (LSB): 0.09 at v = 0.3 and 0 at
    v = 0, not the constant 1/12 = 0.0833: the signal-independent closed form is wrong in that limit (exact rational arithmetic)."""
    from fractions import Fraction
    for v, want in ((Fraction(3, 10), Fraction(9, 100)), (Fraction(0), Fraction(0))):
        q = math.floor(v + Fraction(1, 2))
        assert (q - v) ** 2 == want and want != Fraction(1, 12)


