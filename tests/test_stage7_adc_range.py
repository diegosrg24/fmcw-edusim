"""Stage 7.4 - full scale and dynamic range (fmcwsim/adc_range.py). Independent mathematical tests. SYNTHETIC.

Oracles are written here and never call the function under test: exact rationals (fractions.Fraction) for margins,
limits, V_ref and the 1.5 * 4^N dynamic range; mpmath (arbitrary precision NUMERICAL QUADRATURE of the Gaussian density,
tanh-sinh) for the clipping probability, cross-checked by scipy.integrate.quad; the 7.1 quantizer itself (adc.quantize)
for the onset of saturation (V_ref = 1 V is a power of two, so every decision level is an exact binary float);
a seeded Monte Carlo (binomial standard error) against the quantizer's saturation flag; scipy's ndtr for the per-sample
Stage 6 probability. All voltages are EXAMPLES; nothing here is a hardware claim.
"""
import math
import re
from fractions import Fraction

import mpmath as mp
import numpy as np
import pytest
from scipy import integrate, special

from fmcwsim import adc, adc_range as ar

EPS = float(np.finfo(float).eps)
mp.mp.dps = 40


def F(x):
    return Fraction(x)


# ------------------------------------------------------------------------------------------- independent oracles
def mp_upper_tail(a, mu, s):
    """int_a^inf N(x; mu, s^2) dx by tanh-sinh quadrature of the density (mpmath), breakpoints scaled to the local
    width of the integrand so that far tails are resolved."""
    a, mu, s = mp.mpf(a), mp.mpf(mu), mp.mpf(s)
    pdf = lambda x: mp.exp(-(x - mu) ** 2 / (2 * s ** 2)) / (s * mp.sqrt(2 * mp.pi))
    if a == mp.inf:
        return mp.mpf(0)
    if a == -mp.inf:
        return mp.mpf(1)
    z = (a - mu) / s
    if z > 0:
        # pdf(a + u) = pdf(a) * exp(-(a - mu) u / s^2 - u^2 / (2 s^2)): the O(1) factor is integrated numerically,
        # the scalar pdf(a) exactly, so that far tails keep full relative accuracy
        w = s / (1 + z)
        g = lambda u: mp.exp(-(a - mu) * u / s ** 2 - u ** 2 / (2 * s ** 2))
        return pdf(a) * mp.quad(g, [w * k for k in (0, 1, 4, 16, 64, 256)] + [mp.inf])
    else:
        pts = sorted({a, mu - 8 * s, mu, mu + 8 * s})
        pts = [p for p in pts if p >= a] + [mp.inf]
    return mp.quad(pdf, pts)


def mp_prob(mu, sigma, lo, hi):
    """P(x < lo) + P(x >= hi) by quadrature; lower tail by reflection x -> -x."""
    lo_t = mp_upper_tail(-lo if lo != -math.inf else mp.inf, -mu, sigma)
    hi_t = mp_upper_tail(hi if hi != math.inf else mp.inf, mu, sigma)
    return lo_t, hi_t


def scipy_prob(mu, sigma, lo, hi):
    pdf = lambda x: math.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))
    a = integrate.quad(pdf, -math.inf, lo, epsabs=0, epsrel=1e-12, points=None)[0] if lo > -math.inf else 0.0
    b = integrate.quad(pdf, hi, math.inf, epsabs=0, epsrel=1e-12)[0] if hi < math.inf else 0.0
    return a, b


def rel_tol(*z):
    """DERIVED relative tolerance of erfc(z) evaluated at z = (d / sigma) / sqrt2 formed by two roundings and one
    sqrt2 constant (relative error <= 3 eps of z, for the double inputs taken EXACTLY by the oracle): the log-derivative
    of erfc is -2 z (1 + O(1/z^2)) so the relative error of a tail is <= 2 z * 3 eps z = 6 eps z^2; take 16 eps z^2
    (2.7x margin for the erfc evaluation itself, <= 2 eps relative) + 16 eps."""
    return 16 * EPS * max(1.0, max(abs(v) for v in z)) ** 2 + 16 * EPS


# =========================================================================================== resolution
@pytest.mark.parametrize("n", [1, 4, 8, 16, 30])
@pytest.mark.parametrize("rng", ["bipolar", "unipolar"])
def test_voltage_resolution_is_fs_over_2n_exact(n, rng):
    """Delta = FS / 2^N exactly (power-of-two scaling): compared with the exact rational."""
    c = adc.ADCConfig(n, 2.5, rng)
    fs = Fraction(5, 1) if rng == "bipolar" else Fraction(5, 2)
    assert F(ar.voltage_resolution_v(c)) == fs / 2 ** n


def test_min_bits_for_step_exact_and_refusal():
    """Smallest N with FS/2^N <= target, by exact rational search; unreachable target refused naming the parameter."""
    for rng, fs in (("bipolar", Fraction(2)), ("unipolar", Fraction(1))):
        for tgt in (0.5, 0.25, 0.2, 1e-3, 3.0e-5):
            want = next(n for n in range(1, 31) if fs / 2 ** n <= F(tgt))
            assert ar.min_bits_for_step(tgt, 1.0, rng) == want
            # N - 1 does not meet it (minimality), N meets it
            if want > 1:
                assert fs / 2 ** (want - 1) > F(tgt)
    with pytest.raises(ValueError, match="target_step_v"):
        ar.min_bits_for_step(1e-12, 1.0)
    with pytest.raises(ValueError, match="target_step_v"):
        ar.min_bits_for_step(-1.0, 1.0)


# =========================================================================================== onset of saturation
@pytest.mark.parametrize("rng", ["bipolar", "unipolar"])
@pytest.mark.parametrize("n", [1, 3, 8])
def test_onset_of_saturation_equals_71_no_overload_range(n, rng):
    """At the exact edges of adc.no_overload_range_v (V_ref = 1: exact doubles), the 7.1 quantizer: v = L is NOT
    saturated (ties up), nextafter(L, -inf) IS; v = U IS saturated (ties up), nextafter(U, -inf) is NOT. The 7.4
    margin is exactly 0 at both edges and its no_overload flag agrees with the quantizer's saturation flag."""
    c = adc.ADCConfig(n, 1.0, rng)
    lo, hi = c.no_overload_range_v
    below = lambda v: float(np.nextafter(v, -np.inf))
    probes = [lo, below(lo), below(hi), hi, 0.5 * (lo + hi)]
    out = adc.quantize(np.array(probes), c)
    assert list(out.saturated) == [False, True, False, True, False]
    for v, sat in zip(probes, out.saturated):
        m = ar.saturation_margin(c, v, v)
        assert m.no_overload_nominal == (not sat)
    assert ar.saturation_margin(c, hi, hi).upper_margin_v == 0.0
    assert ar.saturation_margin(c, lo, lo).lower_margin_v == 0.0
    assert ar.saturation_margin(c, lo, lo).no_overload_nominal and not ar.saturation_margin(c, hi, hi).no_overload_nominal
    # exact limits: (c_min - 1/2) Delta and (c_max + 1/2) Delta
    d = F(c.step_v)
    assert F(lo) == (c.code_min - Fraction(1, 2)) * d and F(hi) == (c.code_max + Fraction(1, 2)) * d


@pytest.mark.parametrize("rng", ["bipolar", "unipolar"])
def test_sine_onset_amplitude_with_offset(rng):
    """sine_onset_amplitude_v = min(U - off, off - L); a sine whose peak equals the onset amplitude saturates on the
    upper side (v >= U) or not on the lower side (v = L), and a sine 1 ulp smaller never saturates."""
    c = adc.ADCConfig(6, 1.0, rng)
    lo, hi = c.no_overload_range_v
    ph = np.linspace(0.0, 2 * np.pi, 2001)
    for off in (0.0, 0.25 * hi, 0.5 * (lo + hi), 0.9 * hi):
        a = ar.sine_onset_amplitude_v(c, off)
        assert a == float(min(F(hi) - F(off), F(off) - F(lo)))       # one correctly rounded subtraction: EXACT
        assert a > 0.0
        # slightly smaller amplitude: never saturates (4 eps: the addition off + A sin rounds by <= eps/2 of a value < 2)
        assert not adc.quantize(off + a * (1.0 - 4 * EPS) * np.sin(ph), c).saturated.any()
        # slightly larger amplitude: saturates (the peak sample off + A(1 + 1e-6) is beyond U or below L)
        assert adc.quantize(np.array([off + a * (1 + 1e-6), off - a * (1 + 1e-6)]), c).saturated.any()
    assert ar.sine_onset_amplitude_v(c, hi) <= 0.0 and ar.sine_onset_amplitude_v(c, 2 * hi) < 0.0   # offset already outside
    # centred, bipolar: onset amplitude is U = V_ref - Delta/2 exactly; the sine peak +U saturates, -U does not
    if rng == "bipolar":
        a = ar.no_overload_sine_amplitude_v(c)
        assert F(a) == F(1) - F(c.step_v) / 2 and ar.nominal_centre_v(c) == 0.0
        assert list(adc.quantize(np.array([a, -a]), c).saturated) == [True, False]
        assert not adc.quantize(np.array([np.nextafter(a, 0.0), -a]), c).saturated.any()
    else:
        assert ar.nominal_centre_v(c) == 0.5


# =========================================================================================== margins and headroom
def test_margin_exact_against_rationals_and_headroom_against_mpmath():
    """margin = U - max and min - L are single correctly rounded subtractions of doubles: equal to the exact rational
    difference rounded to double (EXACT). Headroom 20 log10(U / max) against mpmath at 40 digits (abs 1e-12 dB: one
    division + log10 + product, relative error < 4 eps of a value < 200 dB)."""
    rng = np.random.default_rng(7)
    for n, vr, r in ((8, 1.0, "bipolar"), (12, 2.5, "bipolar"), (10, 3.3, "unipolar"), (3, 1.0, "bipolar")):
        c = adc.ADCConfig(n, vr, r)
        lo, hi = c.no_overload_range_v
        for _ in range(25):
            mx_ = float(rng.uniform(0.05, 1.1) * hi)
            mn_ = float(-rng.uniform(0.0, 1.1) * abs(lo)) if r == "bipolar" else float(rng.uniform(lo, 0.5 * hi))
            mn_, mx_ = min(mn_, mx_), max(mn_, mx_)
            m = ar.saturation_margin(c, mx_, mn_)
            assert m.upper_margin_v == float(F(hi) - F(mx_)) and m.lower_margin_v == float(F(mn_) - F(lo))
            assert m.margin_v == min(m.upper_margin_v, m.lower_margin_v)
            assert m.limiting_side == ("upper" if m.upper_margin_v <= m.lower_margin_v else "lower")
            ups = 20 * mp.log10(mp.mpf(hi) / mp.mpf(mx_)) if mx_ > 0 else mp.inf
            dns = 20 * mp.log10(mp.mpf(lo) / mp.mpf(mn_)) if mn_ < 0 else mp.inf
            want = min(ups, dns)
            assert abs(m.headroom_db - float(want)) <= 1e-12
            assert m.no_overload_nominal == (mn_ >= lo and mx_ < hi)


def test_headroom_signs_and_far_side():
    """Headroom is 0 dB when the extreme sits on a limit, negative dB under overload, +inf for an extreme on the far
    side of zero (no amplitude on that side). 20 log10(2) = 6.0206 dB for an extreme at half the limit."""
    c = adc.ADCConfig(8, 1.0)
    lo, hi = c.no_overload_range_v
    assert ar.saturation_margin(c, hi, -0.0).headroom_db == pytest.approx(0.0, abs=1e-12)
    assert ar.saturation_margin(c, 0.5 * hi, 0.0).headroom_db == pytest.approx(20 * math.log10(2.0), abs=1e-12)
    assert ar.saturation_margin(c, 2 * hi, 0.0).headroom_db == pytest.approx(-20 * math.log10(2.0), abs=1e-12)
    assert ar.saturation_margin(c, -0.1, -0.5).headroom_db == pytest.approx(20 * math.log10(lo / -0.5), abs=1e-12)
    assert ar.saturation_margin(c, 0.0, 0.0).headroom_db == math.inf


def test_deviation_bound_not_evaluated_is_named_and_bounded_when_given():
    """Without a Stage 6 deviation bound the bounded fields are NaN / None and the status names deviation_bound_v.
    With a bound b: margins of [min - b, max + b]; the guaranteed flag agrees with the 7.1 quantizer applied to the
    two widened extremes; b = 0 reproduces the nominal margins exactly."""
    c = adc.ADCConfig(8, 1.0)
    lo, hi = c.no_overload_range_v
    m0 = ar.saturation_margin(c, 0.5, -0.4)
    assert "NOT_EVALUATED: deviation_bound_v" in m0.deviation_status
    assert math.isnan(m0.margin_bounded_v) and math.isnan(m0.headroom_bounded_db) and m0.no_overload_guaranteed is None
    mz = ar.saturation_margin(c, 0.5, -0.4, 0.0)
    assert mz.margin_bounded_v == mz.margin_v and mz.headroom_bounded_db == mz.headroom_db
    assert mz.no_overload_guaranteed is True
    b = 0.25
    m = ar.saturation_margin(c, 0.5, -0.4, b)
    tol = 4 * EPS   # two roundings of operands of magnitude <= 1.2
    assert abs(m.upper_margin_bounded_v - float(F(hi) - F(0.5) - F(b))) <= tol
    assert abs(m.lower_margin_bounded_v - float(F(-0.4) - F(b) - F(lo))) <= tol
    assert m.margin_bounded_v == min(m.upper_margin_bounded_v, m.lower_margin_bounded_v)
    assert m.no_overload_guaranteed is True       # 0.75 < 0.996 and -0.65 >= -1.0039
    for b, expect in ((0.49, True), (0.5, False), (0.62, False)):
        m = ar.saturation_margin(c, 0.5, -0.4, b)
        sat = adc.quantize(np.array([0.5 + b, -0.4 - b]), c).saturated.any()
        assert m.no_overload_guaranteed == (not sat) == expect
    with pytest.raises(ValueError, match="deviation_bound_v"):
        ar.saturation_margin(c, 0.5, -0.4, -1.0)
    with pytest.raises(ValueError, match="deviation_bound_v"):
        ar.saturation_margin(c, 0.5, -0.4, math.nan)
    with pytest.raises(ValueError, match="min_v"):
        ar.saturation_margin(c, -1.0, 1.0)
    with pytest.raises(ValueError, match="config"):
        ar.saturation_margin("x", 0.1, 0.0)


# =========================================================================================== required V_ref
@pytest.mark.parametrize("rng", ["bipolar", "unipolar"])
@pytest.mark.parametrize("n", [4, 8, 12])
def test_required_vref_closed_form_and_quantizer_boundary(n, rng):
    """Exact rational oracle. Limits scale linearly: bipolar U = V_ref (1 - 2^-N), L = -V_ref (1 + 2^-N); unipolar
    U = V_ref (1 - 2^-(N+1)), L = -V_ref 2^-(N+1) (derived here from (c +- 1/2) Delta). required = max((max + b) / u1,
    (min - b) / l1). Behavioural check with the 7.1 quantizer: 1 + 1e-9 times required does not saturate the widened
    extremes, 1 - 1e-9 times required does."""
    u1 = 1 - Fraction(1, 2 ** n) if rng == "bipolar" else 1 - Fraction(1, 2 ** (n + 1))
    l1 = -(1 + Fraction(1, 2 ** n)) if rng == "bipolar" else -Fraction(1, 2 ** (n + 1))
    for mx_, mn_, b in ((0.7, -0.5, 0.0), (0.3, -0.9, 0.05), (0.7, -0.1, 0.1)):
        if rng == "unipolar" and mn_ < -1e-3:
            mn_ = -1e-4
        r = ar.required_v_ref(n, rng, mx_, mn_, b if b else None)
        want = max(F(mx_ + 0.0) + F(b), 0) / u1 if True else 0
        want = max((F(mx_) + F(b)) / u1, (F(mn_) - F(b)) / l1)
        assert abs(F(r.required_v_ref_v) - want) <= want * 4 * F(EPS)
        assert r.limiting_side == ("upper" if (F(mx_) + F(b)) / u1 >= (F(mn_) - F(b)) / l1 else "lower")
        hi_e, lo_e = mx_ + b, mn_ - b
        for scale, sat_expected in ((1 + 1e-9, False), (1 - 1e-9, True)):
            cfg = adc.ADCConfig(n, r.required_v_ref_v * scale, rng)
            sat = adc.quantize(np.array([hi_e, lo_e]), cfg).saturated.any()
            assert bool(sat) == sat_expected
        # recommended = required * 10^(h/20), strictly inside
        r2 = ar.required_v_ref(n, rng, mx_, mn_, b if b else None, headroom_db=3.0)
        assert r2.recommended_v_ref_v == pytest.approx(r.required_v_ref_v * 10 ** (3 / 20), rel=1e-14)
        cfg2 = adc.ADCConfig(n, r2.recommended_v_ref_v, rng)
        assert not adc.quantize(np.array([hi_e, lo_e]), cfg2).saturated.any()
        mm = ar.saturation_margin(cfg2, mx_, mn_, b)
        assert mm.no_overload_guaranteed is True and mm.headroom_bounded_db >= 3.0 - 1e-9
        assert r2.step_v_at_recommended == cfg2.step_v


def test_required_vref_refusals():
    with pytest.raises(ValueError, match="headroom_db"):
        ar.required_v_ref(8, "bipolar", 0.5, -0.5, headroom_db=-1.0)
    with pytest.raises(ValueError, match="max_v"):
        ar.required_v_ref(8, "bipolar", 0.0, 0.0)           # nothing to scale to
    with pytest.raises(ValueError, match="n_bits"):
        ar.required_v_ref(0, "bipolar", 0.5, -0.5)
    with pytest.raises(ValueError, match="input_range"):
        ar.required_v_ref(8, "diff", 0.5, -0.5)
    with pytest.raises(ValueError, match="min_v"):
        ar.required_v_ref(8, "bipolar", -0.5, 0.5)


# =========================================================================================== dynamic range
@pytest.mark.parametrize("n", [1, 2, 8, 12, 16, 24])
@pytest.mark.parametrize("rng", ["bipolar", "unipolar"])
def test_dynamic_range_vs_quantization_exact(n, rng):
    """Full-scale sine P_s = (FS/2)^2 / 2, floor Delta^2/12: ratio = 1.5 * 4^N EXACTLY (rational), in dB by mpmath
    (abs 1e-12 dB: value <= 150 dB, relative error of the double chain < 6 eps). Also equal to the 7.1 formula."""
    c = adc.ADCConfig(n, 1.7, rng)
    r = ar.dynamic_range(c)
    ps, pq = (F(c.full_scale_v) / 2) ** 2 / 2, F(c.step_v) ** 2 / 12
    assert ps / pq == Fraction(3, 2) * 4 ** n
    assert F(r.full_scale_sine_power_v2) == ps or abs(F(r.full_scale_sine_power_v2) - ps) <= ps * 2 * F(EPS)
    want = float(10 * mp.log10(mp.mpf(3) / 2 * mp.mpf(4) ** n))
    assert abs(r.vs_quantization_db - want) <= 1e-12
    assert abs(r.vs_quantization_db - adc.full_scale_sine_sqnr_db(n)) <= 1e-12
    assert abs(want - (6.02059991327962 * n + 1.76091259055681)) <= 1e-9       # the 6.02 N + 1.76 dB rule (digits re-derived)
    assert r.analog_status.startswith("NOT_EVALUATED: analog_variance_v2")
    assert math.isnan(r.vs_analog_db) and math.isnan(r.vs_total_db)


def test_dynamic_range_vs_analog_noise_and_total():
    c = adc.ADCConfig(10, 1.0)
    sig2 = 3.0e-6
    r = ar.dynamic_range(c, sig2)
    ps, pq = 0.5, float(F(c.step_v) ** 2 / 12)
    assert abs(r.vs_analog_db - float(10 * mp.log10(mp.mpf(ps) / mp.mpf(sig2)))) <= 1e-12
    assert abs(r.vs_total_db - float(10 * mp.log10(mp.mpf(ps) / (mp.mpf(sig2) + mp.mpf(pq))))) <= 1e-12
    assert r.vs_total_db < r.vs_analog_db and r.vs_total_db < r.vs_quantization_db
    assert r.analog_status == "evaluated"
    for bad in (0.0, -1.0, math.inf, "a"):
        with pytest.raises(ValueError, match="analog_variance_v2"):
            ar.dynamic_range(c, bad)


@pytest.mark.parametrize("rng", ["bipolar", "unipolar"])
def test_no_overload_dynamic_range_is_below_nominal_and_exact(rng):
    """The largest non-saturating sine (7.1 range) is smaller than FS/2 by Delta/2: amplitude and dB checked
    against rationals / mpmath and against the quantizer (one ulp below never saturates; at the amplitude the
    positive peak does)."""
    c = adc.ADCConfig(6, 1.0, rng)
    r = ar.dynamic_range(c)
    d = F(c.step_v)
    fs2 = F(c.full_scale_v) / 2
    assert F(r.no_overload_amplitude_v) == fs2 - d / 2
    assert r.no_overload_vs_quantization_db < r.vs_quantization_db
    want = float(10 * mp.log10(mp.mpf(float(fs2 - d / 2)) ** 2 / 2 / (mp.mpf(float(d)) ** 2 / 12)))
    assert abs(r.no_overload_vs_quantization_db - want) <= 1e-12
    a, cen = r.no_overload_amplitude_v, ar.nominal_centre_v(c)
    assert adc.quantize(np.array([cen + a]), c).saturated[0]
    ph = np.linspace(0, 2 * np.pi, 4001)
    assert not adc.quantize(cen + a * (1.0 - 4 * EPS) * np.sin(ph), c).saturated.any()   # 4 eps: addition rounding <= eps/2 of a value <= 1


def test_stage6_analog_variance_not_evaluated_without_noise():
    from fmcwsim import stage6 as S6
    r = _resp_run(noisy=False)
    assert ar.stage6_analog_variance_v2(r) is None
    with pytest.raises(ValueError, match="noise"):
        ar.clipping_probability_stage6(adc.ADCConfig(8, 1.0), r)
    with pytest.raises(ValueError, match="Stage6Result"):
        ar.stage6_analog_variance_v2("x")
    assert S6 is not None


# =========================================================================================== Gaussian clipping probability
CASES = [  # (mu, sigma, lo, hi): centred, offset, asymmetric ADC-like limits, far tails, one-sided, mu outside the range
    (0.0, 1.0, -1.0, 1.0), (0.3, 1.0, -1.0, 1.0), (0.0, 0.3, -1.00390625, 0.99609375), (0.2, 0.05, -1.00390625, 0.99609375),
    (-0.4, 0.1, -1.0625, 0.9375), (0.0, 1.0, -6.0, 6.0), (1.5, 0.2, -3.0, 2.0), (0.0, 1.0, -9.0, 9.0), (2.0, 0.5, -20.0, 5.0),
    (0.0, 1.0, -math.inf, 3.0), (0.0, 1.0, -3.0, math.inf), (0.0, 1.0, -math.inf, math.inf),
    (2.0, 0.5, -1.0, 1.0),          # mu above U: P close to 1
    (5.0, 0.5, -1.0, 1.0),          # mu far outside: P == 1 to double precision
    (0.0, 1e-3, -1.0, 1.0), (0.37, 12.0, -0.5, 0.25), (0.0, 1.0, -26.0, 26.0),
]


@pytest.mark.parametrize("mu,sg,lo,hi", CASES)
def test_general_expression_vs_independent_quadrature(mu, sg, lo, hi):
    """P = Phi((L-mu)/s) + 1 - Phi((U-mu)/s) against mpmath tanh-sinh quadrature of the Gaussian density (40 digits;
    the double inputs are taken exactly), tail by tail. Tolerance: rel_tol (derived above) per tail, plus 4 eps absolute
    for the sum; the quadrature itself is cross-checked by mpmath's own erfc (1e-25) and by scipy.integrate.quad."""
    r = ar.clipping_probability(mu, sg, lo, hi)
    lo_t, hi_t = mp_prob(mu, sg, lo, hi)
    z_lo = (mu - lo) / sg / math.sqrt(2) if lo != -math.inf else 0.0
    z_hi = (hi - mu) / sg / math.sqrt(2) if hi != math.inf else 0.0
    # self-check of the quadrature oracle (independent of the module): it reproduces mpmath's erfc to 1e-25 relative
    if lo != -math.inf:
        assert abs(lo_t - mp.erfc(mp.mpf(mu - lo) / (mp.mpf(sg) * mp.sqrt(2))) / 2) <= 1e-25 * max(lo_t, mp.mpf(1e-300)) \
            or abs(lo_t - mp.erfc((mp.mpf(mu) - mp.mpf(lo)) / (mp.mpf(sg) * mp.sqrt(2))) / 2) <= 1e-25 * lo_t
    for got, want, z in ((r.lower_tail, lo_t, z_lo), (r.upper_tail, hi_t, z_hi)):
        if want == 0:
            assert got == 0.0
        elif want > mp.mpf("1e-300"):
            assert abs(mp.mpf(got) - want) <= want * rel_tol(z) + mp.mpf("1e-320")
    total = lo_t + hi_t
    if total > mp.mpf("1e-300"):
        assert abs(mp.mpf(r.probability) - total) <= total * rel_tol(z_lo, z_hi) + 4 * EPS * 0
    # log10 P: finite and accurate also where P underflows; abs error <= 6 eps z^2 / ln10 + 1e-14 (z-rounding)
    if total > 0:
        want_log = float(mp.log10(total))
        zz = max(abs(z_lo), abs(z_hi))
        assert abs(r.log10_probability - want_log) <= 6 * EPS * zz ** 2 / math.log(10) + 1e-13 + 8 * EPS * abs(want_log)
    # scipy quadrature (second independent oracle) on the moderate cases
    if max(abs(z_lo), abs(z_hi)) <= 8 and min(z_lo, z_hi) > -8:
        a, b = scipy_prob(mu, sg, lo, hi)
        assert abs(r.probability - (a + b)) <= 1e-9 * (a + b) + 1e-14


def test_far_tail_underflow_and_log_form():
    """P underflows a double (z = 40 / sqrt 2 = 28.3: erfc ~ 1e-350) yet log10 P stays finite and equals
    log10 of the mpmath value; no tail is formed as 1 - Phi, so nothing cancels to a spurious 0 or 1e-16 at z = 9."""
    r = ar.clipping_probability(0.0, 1.0, -40.0, 40.0)
    assert r.probability == 0.0
    want = float(mp.log10(2 * mp.erfc(mp.mpf(40) / mp.sqrt(2)) / 2))
    assert abs(r.log10_probability - want) <= 1e-9 * abs(want)
    # z = 9 sigma: naive 1 - Phi(9) is off by ~ 1e-16 absolute (i.e. wrong in relative terms); the closed form is accurate
    naive = 1.0 - float(special.ndtr(9.0))
    true = float(mp.erfc(mp.mpf(9) / mp.sqrt(2)) / 2)
    ours = ar.clipping_probability(0.0, 1.0, -math.inf, 9.0).upper_tail
    assert abs(ours - true) <= 1e-13 * true
    assert abs(naive - true) > 1e-3 * true        # documents why the erfc form is used
    # a tail that is NOT negligible next to a negligible one is not lost: asymmetric, mu = 0
    r2 = ar.clipping_probability(0.0, 1.0, -1.0, 40.0)
    assert r2.probability == pytest.approx(float(special.erfc(1 / math.sqrt(2))) / 2, rel=1e-14)
    assert r2.upper_tail == 0.0 and r2.log10_probability == pytest.approx(math.log10(r2.probability), abs=1e-12)


def test_probability_bounds_and_symmetry_and_monotonicity():
    """0 <= P <= 1; P(mu, L, U) = P(-mu, -U, -L) except at the half-open edge (ties have probability 0 for sigma > 0,
    so exact); P grows with sigma for a centred range and with |mu|."""
    for mu, sg, lo, hi in CASES:
        r = ar.clipping_probability(mu, sg, lo, hi)
        m = ar.clipping_probability(-mu, sg, -hi, -lo)
        assert 0.0 <= r.probability <= 1.0
        assert abs(r.probability - m.probability) <= 1e-13 * max(r.probability, 1e-300)
    ps = [ar.clipping_probability(0.0, s, -1.0, 1.0).probability for s in (0.1, 0.2, 0.4, 0.8, 1.6)]
    assert all(a < b for a, b in zip(ps, ps[1:]))
    pm = [ar.clipping_probability(m, 0.3, -1.0, 1.0).probability for m in (0.0, 0.3, 0.6, 0.9, 1.2)]
    assert all(a < b for a, b in zip(pm, pm[1:]))


def test_degenerate_sigma_zero_is_point_mass_with_quantizer_semantics():
    """sigma = 0: P = 1 if mu < L or mu >= U else 0 (half-open, ties up: mu = L inside, mu = U saturated) - the 7.1
    saturation flag. log10 P = 0 or -inf. The limit sigma -> 0+ at mu == U is 1/2 (documented discontinuity); sigma
    denormal never gives NaN."""
    c = adc.ADCConfig(5, 1.0)
    lo, hi = c.no_overload_range_v
    below = lambda v: float(np.nextafter(v, -np.inf))
    above = lambda v: float(np.nextafter(v, np.inf))
    for mu in (lo, below(lo), above(lo), 0.0, below(hi), hi, above(hi), 3.0, -3.0):
        r = ar.adc_clipping_probability(c, mu, 0.0)
        sat = bool(adc.quantize(np.array([mu]), c).saturated[0])
        assert r.degenerate and r.probability == float(sat)
        assert r.log10_probability == (0.0 if sat else -math.inf)
        assert r.lower_tail + r.upper_tail == r.probability
    assert ar.clipping_probability(hi, 1e-300, lo, hi).upper_tail == 0.5          # sigma > 0 limit differs by design
    assert ar.clipping_probability(hi, 5e-324, lo, hi).probability == pytest.approx(0.5, abs=0.0)
    for s in (5e-324, 1e-300, 1e-200):
        r = ar.clipping_probability(0.0, s, lo, hi)
        assert r.probability == 0.0 and not math.isnan(r.log10_probability) and r.log10_probability == -math.inf
        r = ar.clipping_probability(5.0, s, lo, hi)
        assert r.probability == 1.0 and r.log10_probability == 0.0


def test_argument_refusals():
    for bad in (-1e-3, math.nan, math.inf, True, "1", None):
        with pytest.raises(ValueError, match="sigma_v"):
            ar.clipping_probability(0.0, bad, -1.0, 1.0)
    for bad in (math.nan, math.inf, "0"):
        with pytest.raises(ValueError, match="mu_v"):
            ar.clipping_probability(bad, 1.0, -1.0, 1.0)
    for lo, hi in ((1.0, -1.0), (1.0, 1.0), (math.nan, 1.0), (-1.0, math.nan), (math.inf, math.inf)):
        with pytest.raises(ValueError, match="lower_v < upper_v"):
            ar.clipping_probability(0.0, 1.0, lo, hi)
    with pytest.raises(ValueError, match="config"):
        ar.adc_clipping_probability(object(), 0.0, 1.0)


# ---- the centred symmetric special case: tested, and never silently applied
def test_centred_symmetric_special_case_equals_general_and_closed_form():
    """For mu = 0 and L = -U = -V: P(|x| > V) = erfc(V / (sigma sqrt 2)) (mpmath erfc, 40 digits) and equals the
    GENERAL expression; log10 accurate in far tails."""
    for v, s in ((1.0, 1.0), (2.0, 0.7), (0.5, 0.1), (3.0, 3.0), (5.0, 0.5)):
        sp = ar.centred_symmetric_clipping_probability(s, lower_v=-v, upper_v=v)
        gen = ar.clipping_probability(0.0, s, -v, v)
        want = mp.erfc(mp.mpf(v) / (mp.mpf(s) * mp.sqrt(2)))
        z = v / s / math.sqrt(2)
        assert sp.formula == "centred_symmetric" and gen.formula == "general"
        assert abs(mp.mpf(sp.probability) - want) <= want * rel_tol(z)
        assert abs(sp.probability - gen.probability) <= gen.probability * rel_tol(z)
        assert abs(sp.log10_probability - float(mp.log10(want))) <= 1e-12 + 6 * EPS * z * z
        assert sp.lower_tail == sp.upper_tail == sp.probability / 2
    assert ar.centred_symmetric_clipping_probability(1.0, lower_v=-60.0, upper_v=60.0).log10_probability == pytest.approx(
        float(mp.log10(mp.erfc(mp.mpf(60) / mp.sqrt(2)))), rel=1e-9)
    assert ar.centred_symmetric_clipping_probability(0.0, lower_v=-1.0, upper_v=1.0).probability == 0.0


def test_centred_special_case_refuses_offset_and_asymmetric_limits():
    """The special case REFUSES a non-zero mean and non-symmetric limits, naming the parameter - including the exact
    7.1 limits of any ADCConfig, which are never symmetric."""
    with pytest.raises(ValueError, match="mu_v"):
        ar.centred_symmetric_clipping_probability(1.0, mu_v=1e-12, lower_v=-1.0, upper_v=1.0)
    with pytest.raises(ValueError, match="lower_v"):
        ar.centred_symmetric_clipping_probability(1.0, lower_v=-1.0, upper_v=1.0 + 1e-12)
    for n in (2, 8):
        for rng in ("bipolar", "unipolar"):
            lo, hi = adc.ADCConfig(n, 1.0, rng).no_overload_range_v
            assert lo != -hi
            with pytest.raises(ValueError, match="lower_v"):
                ar.centred_symmetric_clipping_probability(0.3, lower_v=lo, upper_v=hi)
    with pytest.raises(ValueError, match="upper_v"):
        ar.centred_symmetric_clipping_probability(1.0, lower_v=-math.inf, upper_v=math.inf)


@pytest.mark.parametrize("n,rng", [(3, "bipolar"), (4, "bipolar"), (3, "unipolar"), (8, "bipolar")])
def test_adc_probability_uses_the_actual_asymmetric_limits_not_the_centred_formula(n, rng):
    """adc_clipping_probability = general expression with config.no_overload_range_v, checked against the quadrature
    oracle with the ACTUAL limits, with zero mean AND with offsets. The centred formulas erfc(V_ref/(s sqrt2)) and
    erfc(U/(s sqrt2)) differ from the true value by far more than the tolerance (the test would catch either)."""
    c = adc.ADCConfig(n, 1.0, rng)
    lo, hi = c.no_overload_range_v
    for sg in (0.2, 0.5, 1.0):
        for mu in (0.0, 0.15, -0.3):
            r = ar.adc_clipping_probability(c, mu, sg)
            lt, ut = mp_prob(mu, sg, lo, hi)
            want = lt + ut
            z = max(abs(mu - lo), abs(hi - mu)) / sg / math.sqrt(2)
            assert abs(mp.mpf(r.probability) - want) <= want * rel_tol(z)
            assert (r.lower_v, r.upper_v) == (lo, hi) and r.formula == "general"
            wrong1 = float(special.erfc(c.v_ref_v / (sg * math.sqrt(2))))
            wrong2 = float(special.erfc(hi / (sg * math.sqrt(2))))
            if mu == 0.0 and n <= 4:
                assert abs(wrong1 - float(want)) > 1e-3 * float(want)
                assert abs(wrong2 - float(want)) > 1e-3 * float(want)
            if mu != 0.0:
                assert abs(wrong2 - float(want)) > 1e-3 * float(want)


def test_offset_moves_probability_towards_the_near_limit():
    """Sign check with a nonzero offset: a positive mean raises the upper-tail share and lowers the lower one;
    the totals agree with the reflected problem."""
    c = adc.ADCConfig(4, 1.0)
    p0 = ar.adc_clipping_probability(c, 0.0, 0.4)
    pp = ar.adc_clipping_probability(c, 0.3, 0.4)
    pn = ar.adc_clipping_probability(c, -0.3, 0.4)
    assert pp.upper_tail > p0.upper_tail > pn.upper_tail and pp.lower_tail < p0.lower_tail < pn.lower_tail
    assert p0.lower_tail < p0.upper_tail                       # |L| = U + Delta: the lower limit is farther: LESS lower mass
    # (L = -V_ref - Delta/2 is farther from 0 than U = V_ref - Delta/2: the lower tail is the SMALLER one)


def test_monte_carlo_saturation_fraction_vs_quantizer_flag():
    """Seeded Gaussian draws (seed fixed, never re-seeded to pass) through adc.quantize: the fraction of saturated
    samples equals P within 5 binomial standard errors sqrt(P (1-P) / n) (P to double precision from the module;
    5 sigma two-sided = 5.7e-7 false-alarm per case, 4 cases)."""
    rng = np.random.default_rng(20261127)
    n = 400_000
    for nb, rg, mu, sg in ((3, "bipolar", 0.0, 0.5), (3, "bipolar", 0.25, 0.4), (4, "unipolar", 0.5, 0.2), (6, "bipolar", -0.2, 0.3)):
        c = adc.ADCConfig(nb, 1.0, rg)
        x = mu + sg * rng.standard_normal(n)
        frac = adc.quantize(x, c).saturated.mean()
        p = ar.adc_clipping_probability(c, mu, sg).probability
        assert 0.0 < p < 1.0
        assert abs(frac - p) <= 5 * math.sqrt(p * (1 - p) / n)


# =========================================================================================== Stage 6 interface
def _resp_run(noisy=True):
    from fmcwsim import if_cascade as CAS, if_filter as FL, stage6 as S6
    t = np.arange(4000) * 2.0 ** -9
    chain = CAS.IFChain(lpf=FL.design("butterworth", 4, 1.0), e_n_v_per_sqrt_hz=0.2 if noisy else 0.0)
    return S6.simulate(S6.Stage6Config(chain=chain, respiration=S6.RespirationInput(0.8, 0.125, 0.02, 0.25, 0.6, 0.1)), t)


def test_stage6_respiration_peak_margin_deviation_not_evaluated():
    """Peak = max / min of output_v (numpy, independent); the respiration equivalent-input route provides no deviation
    bound against v_IF: NOT_EVALUATED naming deviation_bound_v; margin consistent with the quantizer's saturation."""
    r = _resp_run(noisy=False)
    y = np.asarray(r.output_v)
    pk = ar.stage6_peak(r)
    assert (pk.max_v, pk.min_v, pk.peak_abs_v, pk.n_samples, pk.n_excluded) == (y.max(), y.min(), np.abs(y).max(), y.size, 0)
    assert pk.deviation_bound_v is None and pk.deviation_status.startswith("NOT_EVALUATED: deviation_bound_v")
    for vref in (1.0, 0.7, 0.85):
        c = adc.ADCConfig(8, vref)
        m = ar.saturation_margin_stage6(c, r)
        assert m.no_overload_nominal == (not adc.quantize(y, c).saturated.any())
        assert math.isnan(m.margin_bounded_v) and m.no_overload_guaranteed is None
        assert m.n_samples == y.size


def test_stage6_62a_route_provides_a_deviation_bound():
    """Stationary CW scene (route 6.2a): deviation bound = max of the finite total_deviation_bound_v over the used
    samples (numpy); bounded margins use it; masked samples are excluded and counted."""
    r = _cw_run()
    from fmcwsim import stage6 as S6
    assert r.route["deterministic"] == S6.ROUTE_62A
    y = np.asarray(r.output_v)
    fin = np.isfinite(y)
    tdb = np.asarray(r.deterministic.total_deviation_bound_v, dtype=float)
    pk = ar.stage6_peak(r)
    if np.all(np.isfinite(tdb[fin])):
        assert pk.deviation_bound_v == np.max(tdb[fin]) and pk.deviation_status.startswith("evaluated")
        c = adc.ADCConfig(10, 1.0)
        m = ar.saturation_margin_from_peak(c, pk)
        lo, hi = c.no_overload_range_v
        assert abs(m.upper_margin_bounded_v - (hi - (y[fin].max() + pk.deviation_bound_v))) <= 4 * EPS * hi
        assert m.no_overload_guaranteed is bool(y[fin].max() + pk.deviation_bound_v < hi
                                                and y[fin].min() - pk.deviation_bound_v >= lo)
        for vref in (12.0, 24.0):       # peak 9.03 V, bound 9.40 V: nominal fits V_ref = 12, the widened extreme needs ~18.5
            mm = ar.saturation_margin_from_peak(adc.ADCConfig(10, vref), pk)
            assert mm.no_overload_nominal is True
            assert mm.no_overload_guaranteed is (vref == 24.0)
            assert mm.no_overload_nominal == (not adc.quantize(y[fin], adc.ADCConfig(10, vref)).saturated.any())
    else:
        assert pk.deviation_bound_v is None and pk.deviation_status.startswith("NOT_EVALUATED: deviation_bound_v")
    assert pk.max_v == y[fin].max() and pk.n_excluded == int((~fin).sum())


def test_stage6_peak_refusals_and_samples_peak():
    from fmcwsim import stage6 as S6
    with pytest.raises(ValueError, match="Stage6Result"):
        ar.stage6_peak(object())
    r = _resp_run(noisy=False)
    import dataclasses
    with pytest.raises(ValueError, match="output_v"):
        ar.stage6_peak(dataclasses.replace(r, output_v=None))
    with pytest.raises(ValueError, match="no finite sample"):
        ar.stage6_peak(dataclasses.replace(r, output_v=np.full(r.t_s.shape, np.nan)))
    sp = ar.samples_peak([0.5, -2.0, np.nan, 1.0])
    assert (sp.max_v, sp.min_v, sp.peak_abs_v, sp.n_samples, sp.n_excluded) == (1.0, -2.0, 2.0, 3, 1)
    assert sp.deviation_status.startswith("NOT_EVALUATED: deviation_bound_v")
    with pytest.raises(ValueError, match="no finite sample"):
        ar.samples_peak([np.nan])
    assert S6 is not None


def test_stage6_clipping_probability_per_sample_vs_ndtr():
    """Per-sample P_i = Phi((L - y_i)/s) + 1 - Phi((U - y_i)/s) with sigma^2 = result.noise.total_variance_v2,
    against scipy.special.ndtr evaluated independently (abs 4 eps: ndtr is accurate to ~1 eps absolute; the one
    subtraction 1 - Phi adds <= eps); expected fraction = mean (linearity of expectation)."""
    r = _resp_run(noisy=True)
    c = adc.ADCConfig(4, 0.75)
    s = math.sqrt(float(r.noise.total_variance_v2))
    res = ar.clipping_probability_stage6(c, r)
    y = np.asarray(r.output_v)
    lo, hi = c.no_overload_range_v
    want = special.ndtr((lo - y) / s) + 1.0 - special.ndtr((hi - y) / s)
    assert res.sigma_v == s and res.n_samples == y.size
    assert np.max(np.abs(res.probabilities - want)) <= 4 * EPS
    assert res.expected_fraction == pytest.approx(want.mean(), abs=4 * EPS)
    assert res.max_probability == res.probabilities.max()
    assert 0.0 < res.expected_fraction < 1.0
    # a wide range makes it negligible, a narrow one near-certain (monotone in V_ref)
    wide = ar.clipping_probability_stage6(adc.ADCConfig(4, 4.0), r).expected_fraction
    narrow = ar.clipping_probability_stage6(adc.ADCConfig(4, 0.05), r).expected_fraction
    assert wide < res.expected_fraction < narrow


# =========================================================================================== aliasing statement
def test_nyquist_statement_states_guarantees_and_limits():
    ok = ar.nyquist_statement(1000.0, 500.0)           # f_s = 2 f_b,max exactly: boundary is allowed
    assert ok["fs_ge_2_fb_max"] is True
    assert "not folded" in ok["guaranteed"]
    for word in ("noise", "leakage", "out-of-band", "I/Q image"):
        assert word in ok["not_guaranteed"]
    bad = ar.nyquist_statement(999.999, 500.0)
    assert bad["fs_ge_2_fb_max"] is False and bad["guaranteed"].startswith("nothing")
    for a, b in ((0.0, 1.0), (1.0, -1.0), (math.nan, 1.0)):
        with pytest.raises(ValueError):
            ar.nyquist_statement(a, b)


# =========================================================================================== labels
def test_labels_and_conventions():
    c = adc.ADCConfig(8, 1.0)
    assert ar.LABEL == "SYNTHETIC"
    m = ar.saturation_margin(c, 0.1, -0.1)
    d = ar.dynamic_range(c)
    p = ar.adc_clipping_probability(c, 0.0, 0.5)
    for o in (m, d, p):
        assert o.label == "SYNTHETIC"
    assert "EXAMPLE" in ar.VALIDITY_NOTE and "MODEL" in ar.VALIDITY_NOTE
    assert "uniform" in d.hypotheses and "independent" in d.hypotheses
    assert "EXAMPLE" in ar.required_v_ref(8, "bipolar", 0.5, -0.5).note


# ------------------------------------------------------------------------------------------- 6.2a CW scene helper
def _cw_run():
    from fmcwsim import antenna as an, mixer as mx, mixer_delay as md, mixer_leakage as ml, receiver as rx
    from fmcwsim import rx_chain as rc, stage3 as s3, stage4 as s4, stage5 as s5, stage6 as S6, transmitter as tx
    from fmcwsim import waveform as wf, if_cascade as CAS, if_filter as FL
    txc = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
    ant = an.AntennaConfig(20.0, 0.8)
    chain = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("LNA", 20.0), rc.RxStage.from_db("cable", -3.0),
                                          rc.RxStage("1:4 transformer", 1.0, r_out_ohm=200.0),
                                          rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))
    ant_sa = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_aperture")
    mult = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5)
    w = wf.example_cw_scaled()
    c4 = s4.Stage4Config(stage3=s3.Stage3Config(w, txc, ant, 0.3, (s3.TargetSpec(0.8, 0.0),), c=1000.0,
                                                delay_model="exact"), antenna=ant_sa, chain=chain, noise=None)
    c5 = s5.Stage5Config(c4, mult, None, md.DelayConfig(0.25e-3, 0.1e-3), ml.LeakageConfig())
    t = 3.0 * 2.0 ** -24 + 2.0 ** -17 * np.arange(1500)
    return S6.simulate(S6.Stage6Config(chain=CAS.IFChain(lpf=FL.design("butterworth", 4, 1500.0)), stage5=c5), t)



# =========================================================================================================================
# Review-resolution tests (F1 - F8 of the independent review of 7.4). Oracles as above: exact rationals, mpmath, the 7.1
# quantizer, scipy ndtr. Every tolerance is derived in place or labelled EMPIRICAL.
# =========================================================================================================================
def mp_headroom_db(mx_, mn_, lo, hi):
    """(headroom_db, side) by mpmath at 40 digits (inputs taken exactly): the minimum over both sides of
    20 log10(limit / extreme), +inf for an extreme on the far side of zero."""
    ups = 20 * mp.log10(mp.mpf(hi) / mp.mpf(mx_)) if mx_ > 0 else mp.inf
    dns = 20 * mp.log10(mp.mpf(lo) / mp.mpf(mn_)) if mn_ < 0 else mp.inf
    if ups == mp.inf and dns == mp.inf:
        return mp.inf, "none"
    return (ups, "upper") if ups <= dns else (dns, "lower")


# ------------------------------------------------------------------------------------------------- F1 headroom side
def test_f1_headroom_side_can_differ_from_limiting_side_reviewer_example():
    """N = 1, V_ref = 1 V bipolar: Delta = 1 V, codes {-1, 0}, [L, U) = [-3/2, 1/2) V EXACTLY (rationals). Extremes
    max 0.4 V, min -1.3 V: absolute margins U - max = 0.1 V < max - L... = 0.2 V -> limiting_side 'upper'; RATIOS 0.5/0.4 =
    1.25 (1.9382 dB) vs 1.5/1.3 = 1.1538 (1.2430 dB) -> headroom is attained on the LOWER side. headroom_db is the minimum
    over both sides and headroom_side says which; both fields are checked against mpmath (abs 1e-12 dB: one division +
    log10 + product, relative error < 4 eps of a value < 200 dB)."""
    c = adc.ADCConfig(1, 1.0)
    assert (F(c.no_overload_range_v[0]), F(c.no_overload_range_v[1])) == (Fraction(-3, 2), Fraction(1, 2))
    m = ar.saturation_margin(c, 0.4, -1.3)
    assert m.limiting_side == "upper" and m.headroom_side == "lower"
    up_db, dn_db = float(20 * mp.log10(mp.mpf(0.5) / mp.mpf(0.4))), float(20 * mp.log10(mp.mpf(1.5) / mp.mpf(1.3)))
    assert abs(up_db - 1.9382) < 5e-5 and abs(dn_db - 1.2430) < 5e-5            # the figures of the review
    assert abs(m.headroom_db - dn_db) <= 1e-12 and m.headroom_db < up_db
    assert m.headroom_db == min(up_db, dn_db) or abs(m.headroom_db - min(up_db, dn_db)) <= 1e-12


def test_f1_headroom_and_side_against_mpmath_over_random_extremes():
    """headroom_db == min over both sides and headroom_side == the side attaining it, over random extremes (both far-side
    cases included); the sample must contain cases where headroom_side != limiting_side (otherwise the test would not
    discriminate), and cases of both sides."""
    rng = np.random.default_rng(20261127)
    seen_diff = 0
    sides = set()
    for n, vr, r in ((1, 1.0, "bipolar"), (2, 1.0, "bipolar"), (3, 1.0, "bipolar"), (8, 1.0, "bipolar"), (4, 2.0, "unipolar")):
        c = adc.ADCConfig(n, vr, r)
        lo, hi = c.no_overload_range_v
        for _ in range(60):
            mx_ = float(rng.uniform(-0.2, 1.2) * hi)
            mn_ = float(rng.uniform(-1.2, 0.2) * abs(lo))
            mn_, mx_ = min(mn_, mx_), max(mn_, mx_)
            m = ar.saturation_margin(c, mx_, mn_)
            want, side = mp_headroom_db(mx_, mn_, lo, hi)
            assert m.headroom_side == side
            if want == mp.inf:
                assert m.headroom_db == math.inf
            else:
                assert abs(m.headroom_db - float(want)) <= 1e-12
            sides.add(side)
            seen_diff += int(side != "none" and side != m.limiting_side)
    assert seen_diff >= 5 and {"upper", "lower"} <= sides


def test_f1_headroom_side_far_side_and_none():
    c = adc.ADCConfig(8, 1.0)
    lo, hi = c.no_overload_range_v
    assert ar.saturation_margin(c, 0.5 * hi, 0.0).headroom_side == "upper"       # no negative extreme: lower side +inf
    assert ar.saturation_margin(c, -0.1, -0.5).headroom_side == "lower"          # no positive extreme: upper side +inf
    m0 = ar.saturation_margin(c, 0.0, 0.0)
    assert m0.headroom_side == "none" and m0.headroom_db == math.inf
    # tie: equal ratios -> 'upper' (documented tie rule); extremes (hi / 2, lo / 2) have the same ratio 2 on both sides
    assert ar.saturation_margin(c, 0.5 * hi, 0.5 * lo).headroom_side == "upper"


def test_f1_bounded_headroom_with_positive_bound_and_side():
    """headroom_bounded_db with b > 0 = the headroom of the widened extremes (max + b, min - b), against mpmath (1e-12
    dB; the module forms max + b by ONE rounding of relative size eps/2, i.e. <= 1e-15 dB); side likewise; a widened
    extreme that crosses zero loses its side (+inf). Without a bound: NaN and side NOT_EVALUATED."""
    rng = np.random.default_rng(11)
    for n, vr, r in ((1, 1.0, "bipolar"), (3, 1.0, "bipolar"), (8, 1.0, "bipolar"), (6, 3.0, "unipolar")):
        c = adc.ADCConfig(n, vr, r)
        lo, hi = c.no_overload_range_v
        for _ in range(40):
            mx_ = float(rng.uniform(-0.3, 1.0) * hi)
            mn_ = float(rng.uniform(-1.0, 0.3) * abs(lo))
            mn_, mx_ = min(mn_, mx_), max(mn_, mx_)
            b = float(rng.uniform(1e-3, 0.4))
            m = ar.saturation_margin(c, mx_, mn_, b)
            want, side = mp_headroom_db(mx_ + b, mn_ - b, lo, hi)
            assert m.headroom_bounded_side == side
            if want == mp.inf:
                assert m.headroom_bounded_db == math.inf
            else:
                assert abs(m.headroom_bounded_db - float(want)) <= 1e-12
            # the bounded headroom is never larger than the nominal one (the widened extremes are larger in magnitude)
            assert m.headroom_bounded_db <= m.headroom_db + 1e-12
    c = adc.ADCConfig(8, 1.0)
    m = ar.saturation_margin(c, 0.5, -0.4, 0.2)      # widened (0.7, -0.6): 20 log10(U/0.7) and 20 log10(|L|/0.6)
    lo, hi = c.no_overload_range_v
    assert abs(m.headroom_bounded_db - min(float(20 * mp.log10(mp.mpf(hi) / mp.mpf(0.7))),
                                           float(20 * mp.log10(mp.mpf(lo) / mp.mpf(-0.6))))) <= 1e-12
    assert m.headroom_bounded_db < m.headroom_db and m.headroom_bounded_side == "upper" and m.headroom_side == "upper"
    m = ar.saturation_margin(c, 0.5, -0.4)
    assert math.isnan(m.headroom_bounded_db) and m.headroom_bounded_side == "NOT_EVALUATED"


# ------------------------------------------------------------------------------------------------- F5 coverage
@pytest.mark.parametrize("rng_kind,n,mx_,mn_,b_tie_lo,b_tie_up", [
    ("bipolar", 3, 0.5, -1.0, 0.125, None),       # Delta = 1/4: L = -9/8, U = 7/8; min - b = -1.125 = L exactly
    ("bipolar", 3, 0.75, -0.5, None, 0.125),      # max + b = 0.875 = U exactly
    ("unipolar", 3, 0.5, 0.0, 0.0625, None),      # Delta = 1/8: L = -1/16, U = 15/16; min - b = -0.0625 = L exactly
    ("unipolar", 3, 0.875, 0.5, None, 0.0625),    # max + b = 0.9375 = U exactly
])
def test_f5_guaranteed_flag_ties_agree_with_quantizer(rng_kind, n, mx_, mn_, b_tie_lo, b_tie_up):
    """no_overload_guaranteed uses the 7.1 half-open convention on the WIDENED extremes: min - b == L is NOT saturated
    (True), max + b == U IS saturated (False); all quantities are exact binary floats (V_ref = 1 V), so the flag must equal
    the 7.1 quantizer's verdict on the two widened extremes at the tie and just beyond it (b * (1 + 1e-9))."""
    c = adc.ADCConfig(n, 1.0, rng_kind)
    lo, hi = c.no_overload_range_v
    b = b_tie_lo if b_tie_lo is not None else b_tie_up
    m = ar.saturation_margin(c, mx_, mn_, b)
    sat = bool(adc.quantize(np.array([mx_ + b, mn_ - b]), c).saturated.any())
    if b_tie_lo is not None:
        assert m.lower_margin_bounded_v == 0.0 and m.upper_margin_bounded_v > 0.0
        assert m.no_overload_guaranteed is True and not sat                  # lower tie: INSIDE
    else:
        assert m.upper_margin_bounded_v == 0.0 and m.lower_margin_bounded_v > 0.0
        assert m.no_overload_guaranteed is False and sat                     # upper tie: SATURATED
    b2 = b * (1.0 + 1e-9)
    m2 = ar.saturation_margin(c, mx_, mn_, b2)
    assert m2.no_overload_guaranteed is False
    assert bool(adc.quantize(np.array([mx_ + b2, mn_ - b2]), c).saturated.any()) is True
    b3 = b * (1.0 - 1e-9)
    assert ar.saturation_margin(c, mx_, mn_, b3).no_overload_guaranteed is True
    assert bool(adc.quantize(np.array([mx_ + b3, mn_ - b3]), c).saturated.any()) is False


def test_f5_deviation_status_passthrough_and_counts():
    """A caller-supplied deviation_status replaces the default text with and without a bound; n_samples / n_excluded are
    carried (integers); from_peak forwards the Stage6Peak status and counts unchanged."""
    c = adc.ADCConfig(8, 1.0)
    d0 = ar.saturation_margin(c, 0.5, -0.4)
    d1 = ar.saturation_margin(c, 0.5, -0.4, 0.1)
    assert d0.deviation_status != d1.deviation_status
    for b in (None, 0.1):
        m = ar.saturation_margin(c, 0.5, -0.4, b, deviation_status="custom status", n_samples=7, n_excluded=2)
        assert m.deviation_status == "custom status" and (m.n_samples, m.n_excluded) == (7, 2)
    sp = ar.samples_peak([0.5, -2.0, np.nan, 1.0, np.inf])
    m = ar.saturation_margin_from_peak(c, sp)
    assert m.deviation_status == sp.deviation_status == "NOT_EVALUATED: deviation_bound_v (plain samples carry none)"
    assert (m.n_samples, m.n_excluded) == (sp.n_samples, sp.n_excluded) == (3, 2)
    assert (m.max_v, m.min_v) == (1.0, -2.0) and math.isnan(m.deviation_bound_v)


def test_f5_min_bits_for_step_at_the_largest_resolution():
    """N = 30 (MAX_BITS): V_ref = 1 V bipolar has Delta_30 = 2 / 2^30 = 2^-29 EXACTLY. A target equal to it returns 30
    (the criterion is <=), one ulp smaller is not reachable and is refused naming target_step_v; N = 1 for target = Delta_1;
    a target between Delta_N and Delta_(N-1) returns N."""
    d30 = 2.0 ** -29
    assert ar.min_bits_for_step(d30, 1.0) == 30
    assert ar.min_bits_for_step(float(np.nextafter(d30, 1.0)), 1.0) == 30
    with pytest.raises(ValueError, match="target_step_v"):
        ar.min_bits_for_step(float(np.nextafter(d30, 0.0)), 1.0)
    assert ar.min_bits_for_step(2.0 ** -30, 1.0, "unipolar") == 30        # unipolar FS = 1: Delta_30 = 2^-30
    assert ar.min_bits_for_step(1.0, 1.0) == 1 and ar.min_bits_for_step(1.0, 1.0, "unipolar") == 1
    for nn in (2, 9, 17, 29):
        dn, dn1 = 2.0 ** (1 - nn), 2.0 ** (2 - nn)          # Delta_N and Delta_(N-1), bipolar V_ref = 1
        assert ar.min_bits_for_step(0.5 * (dn + dn1), 1.0) == nn


# ------------------------------------------------------------------------------------------------- Stage 6 6.2b route
def _scene5(w, targets):
    """The Stage 5 scene of the 6.2a / 6.2b tests (EXAMPLE values), built here from the public modules."""
    from fmcwsim import antenna as an, mixer as mx, mixer_delay as md, mixer_leakage as ml, receiver as rx
    from fmcwsim import rx_chain as rc, stage3 as s3, stage4 as s4, stage5 as s5, transmitter as tx
    txc = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
    ant = an.AntennaConfig(20.0, 0.8)
    chain = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("LNA", 20.0), rc.RxStage.from_db("cable", -3.0),
                                          rc.RxStage("1:4 transformer", 1.0, r_out_ohm=200.0),
                                          rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))
    ant_sa = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_aperture")
    mult = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5)
    c4 = s4.Stage4Config(stage3=s3.Stage3Config(w, txc, ant, 0.3, tuple(s3.TargetSpec(R, v) for R, v in targets),
                                                c=1000.0, delay_model="exact"), antenna=ant_sa, chain=chain, noise=None)
    return s5.Stage5Config(c4, mult, None, md.DelayConfig(0.25e-3, 0.1e-3), ml.LeakageConfig())


_RUN62B = {}


def _run62b(e_n=0.0):
    """Route 6.2b (moving target on a sawtooth, 4th-order Butterworth 1.5 kHz): 3000 samples of which 1675 are finite
    (the u / s transition regions are masked); total_deviation_bound_v is finite everywhere. Optional chain noise e_n."""
    if e_n not in _RUN62B:
        from fmcwsim import if_cascade as CAS, if_filter as FL, stage6 as S6, waveform as wf
        w = wf.make_waveform(wf.example_scaled("sawtooth"))
        t = 3.0 * 2.0 ** -24 + 2.0 ** -17 * np.arange(3000)
        chain = CAS.IFChain(lpf=FL.design("butterworth", 4, 1500.0), e_n_v_per_sqrt_hz=e_n)
        _RUN62B[e_n] = S6.simulate(S6.Stage6Config(chain=chain, stage5=_scene5(w, ((0.8, 0.3),))), t)
    return _RUN62B[e_n]


def test_f5_stage6_62b_route_bound_and_masked_samples():
    """Route 6.2b with MASKED samples: the peak is taken over the finite samples only; n_excluded counts the masked ones;
    the deviation bound is the max of total_deviation_bound_v over the USED samples (numpy, independent), strictly smaller
    than its max over all samples here (precondition asserted: otherwise the mask would not matter); the bounded margins
    follow; the status names the route and 'evaluated'. A non-finite bound on a masked sample is irrelevant, on a used
    sample (or a shape mismatch) it gives NOT_EVALUATED naming deviation_bound_v."""
    import dataclasses
    from fmcwsim import stage6 as S6
    r = _run62b()
    assert r.route["deterministic"] == S6.ROUTE_62B
    y = np.asarray(r.output_v)
    fin = np.isfinite(y)
    tdb = np.asarray(r.deterministic.total_deviation_bound_v, dtype=float)
    assert 0 < fin.sum() < y.size and np.all(np.isfinite(tdb)) and tdb[fin].max() < tdb.max()      # preconditions
    pk = ar.stage6_peak(r)
    assert (pk.max_v, pk.min_v, pk.peak_abs_v) == (y[fin].max(), y[fin].min(), np.abs(y[fin]).max())
    assert (pk.n_samples, pk.n_excluded) == (int(fin.sum()), int((~fin).sum())) and pk.n_excluded > 0
    assert pk.deviation_bound_v == tdb[fin].max() and pk.deviation_bound_v < tdb.max()
    assert pk.deviation_status.startswith("evaluated") and S6.ROUTE_62B in pk.deviation_status and pk.route == S6.ROUTE_62B
    b = pk.deviation_bound_v
    c = adc.ADCConfig(10, 1.0)
    lo, hi = c.no_overload_range_v
    m = ar.saturation_margin_from_peak(c, pk)
    assert (m.n_samples, m.n_excluded, m.deviation_status) == (pk.n_samples, pk.n_excluded, pk.deviation_status)
    assert m.deviation_bound_v == b
    assert abs(m.upper_margin_bounded_v - float(F(hi) - F(pk.max_v) - F(b))) <= 4 * EPS * hi
    assert abs(m.lower_margin_bounded_v - float(F(pk.min_v) - F(b) - F(lo))) <= 4 * EPS * abs(lo)
    assert m.no_overload_guaranteed is False                      # peak 9.4 V and bound ~ 25 V against V_ref = 1 V
    big = ar.saturation_margin_from_peak(adc.ADCConfig(10, 64.0), pk)       # |L| ~ 64 V > 9.4 + b: guaranteed
    assert big.no_overload_guaranteed is True and big.headroom_bounded_side in ("upper", "lower")
    # the deviation bound with non-finite entries
    nan_masked = np.where(fin, tdb, np.nan)
    r_a = dataclasses.replace(r, deterministic=dataclasses.replace(r.deterministic, total_deviation_bound_v=nan_masked))
    pa = ar.stage6_peak(r_a)
    assert pa.deviation_bound_v == tdb[fin].max() and pa.deviation_status.startswith("evaluated")     # NaN only where masked
    i_used = int(np.flatnonzero(fin)[3])
    nan_used = tdb.copy()
    nan_used[i_used] = np.nan
    r_b = dataclasses.replace(r, deterministic=dataclasses.replace(r.deterministic, total_deviation_bound_v=nan_used))
    pb = ar.stage6_peak(r_b)
    assert pb.deviation_bound_v is None and pb.deviation_status.startswith("NOT_EVALUATED: deviation_bound_v")
    mb = ar.saturation_margin_from_peak(c, pb)
    assert math.isnan(mb.margin_bounded_v) and mb.no_overload_guaranteed is None and mb.headroom_bounded_side == "NOT_EVALUATED"
    r_c = dataclasses.replace(r, deterministic=dataclasses.replace(r.deterministic, total_deviation_bound_v=tdb[:-1]))
    pc = ar.stage6_peak(r_c)
    assert pc.deviation_bound_v is None and pc.deviation_status.startswith("NOT_EVALUATED: deviation_bound_v")
    for p_ in (pa, pb, pc):
        assert (p_.max_v, p_.min_v, p_.n_samples, p_.n_excluded) == (pk.max_v, pk.min_v, pk.n_samples, pk.n_excluded)


def test_f5_stage6_clipping_probability_with_masked_samples():
    """6.2b output with masked samples and chain noise: the per-sample probabilities cover the FINITE samples only (size,
    n_samples), equal Phi((L - y)/s) + 1 - Phi((U - y)/s) (scipy ndtr, independent; abs 4 eps as in the respiration test),
    expected fraction = their mean, max = their max, sigma = sqrt(result.noise.total_variance_v2)."""
    r = _run62b(e_n=0.02)
    y = np.asarray(r.output_v)
    fin = np.isfinite(y)
    assert 0 < fin.sum() < y.size
    c = adc.ADCConfig(8, 6.0)
    s = math.sqrt(float(r.noise.total_variance_v2))
    assert 0.1 < s < 10.0
    res = ar.clipping_probability_stage6(c, r)
    lo, hi = c.no_overload_range_v
    want = special.ndtr((lo - y[fin]) / s) + 1.0 - special.ndtr((hi - y[fin]) / s)
    assert res.probabilities.shape == want.shape and res.n_samples == int(fin.sum()) < y.size
    assert res.sigma_v == s and np.all(np.isfinite(res.probabilities))
    assert np.max(np.abs(res.probabilities - want)) <= 4 * EPS
    assert res.expected_fraction == pytest.approx(want.mean(), abs=4 * EPS) and res.max_probability == res.probabilities.max()
    assert 0.0 < res.expected_fraction < 1.0
    pk = ar.stage6_peak(r)
    assert pk.n_samples == res.n_samples
    with pytest.raises(ValueError, match="config"):
        ar.clipping_probability_stage6("x", r)


# ------------------------------------------------------------------------------------------------- F2 required_v_ref
def test_f2_required_v_ref_headroom_overflow_is_a_named_value_error():
    """10^(headroom_db / 20) overflows a double above ~6170 dB: ValueError naming headroom_db, never OverflowError; a
    finite factor whose V_ref leaves the 7.1 numeric domain, and a huge extreme, are ValueErrors naming the inputs; a
    large but representable headroom is exact arithmetic."""
    for h in (1e6, 6200.0, 1e308):          # the message states the offending VALUE as 'headroom_db = <h>'
        with pytest.raises(ValueError, match=r"headroom_db = " + re.escape(repr(h))):
            ar.required_v_ref(8, "bipolar", 1.0, -1.0, 0.0, h)
    with pytest.raises(ValueError, match="headroom_db"):
        ar.required_v_ref(8, "bipolar", 1.0, -1.0, 0.0, 6000.0)      # finite factor 1e300, V_ref outside the 7.1 domain
    with pytest.raises(ValueError, match="max_v"):
        ar.required_v_ref(8, "bipolar", 1e300, -1.0)                   # required V_ref itself outside the numeric domain
    with pytest.raises(ValueError, match="headroom_db"):
        ar.required_v_ref(8, "bipolar", 1.0, -1.0, 0.0, math.inf)
    r = ar.required_v_ref(8, "bipolar", 1.0, -1.0, 0.0, 200.0)
    assert r.recommended_v_ref_v == pytest.approx(r.required_v_ref_v * 1e10, rel=1e-14)


# ------------------------------------------------------------------------------------------------- F3 min_bits
@pytest.mark.parametrize("args,name", [((0.1, -1.0), "v_ref_v"), ((0.1, math.nan), "v_ref_v"), ((0.1, "x"), "v_ref_v"),
                                       ((0.1, 0.0), "v_ref_v"), ((0.1, None), "v_ref_v"), ((0.1, True), "v_ref_v"),
                                       ((0.1, 1e308), "v_ref_v"), ((0.1, 1.0, "diff"), "input_range"),
                                       ((0.1, 1.0, None), "input_range"), ((0.1, 1.0, ["bipolar"]), "input_range"),
                                       ((math.nan, 1.0), "target_step_v"), ((0.0, 1.0), "target_step_v"),
                                       ((1e-12, 1.0), "target_step_v")])
def test_f3_min_bits_refusal_names_the_right_parameter(args, name):
    """v_ref_v and input_range are validated once before the search: an invalid one is named (and the message does NOT
    claim that target_step_v is unreachable); an unreachable target names target_step_v."""
    with pytest.raises(ValueError) as e:
        ar.min_bits_for_step(*args)
    msg = str(e.value)
    assert name in msg
    if name != "target_step_v":
        assert "target_step_v" not in msg and "not reachable" not in msg
    if name == "v_ref_v" and args[1] != 1e308:      # an invalid V_ref is refused as such, not as a numeric-domain problem
        assert "finite real number > 0" in msg


# ------------------------------------------------------------------------------------------------- F4 limits types
def test_f4_limits_type_checks_and_infinity():
    """Limits are real numbers or +-inf: bool, str, Fraction, None, arrays and ints too large for a double are refused
    with a ValueError naming lower_v / upper_v (never TypeError / OverflowError); int, float, numpy scalars and +-inf are
    accepted and give the same result as the float value."""
    for bad in (False, True, "-1", "x", Fraction(-1), None, np.array(-1.0), [-1.0], 10 ** 400):
        with pytest.raises(ValueError, match="lower_v"):
            ar.clipping_probability(0.0, 1.0, bad, 1.0)
        with pytest.raises(ValueError, match="upper_v"):
            ar.clipping_probability(0.0, 1.0, -1.0, bad)
        with pytest.raises(ValueError, match="lower_v"):
            ar.centred_symmetric_clipping_probability(1.0, lower_v=bad, upper_v=1.0)
        with pytest.raises(ValueError, match="upper_v"):
            ar.centred_symmetric_clipping_probability(1.0, lower_v=-1.0, upper_v=bad)
    ref = ar.clipping_probability(0.0, 1.0, -1.0, 2.0)
    for lo, hi in ((-1, 2), (np.float32(-1.0), np.float64(2.0)), (np.int64(-1), np.int32(2))):
        got = ar.clipping_probability(0.0, 1.0, lo, hi)
        assert got.probability == ref.probability and (got.lower_v, got.upper_v) == (-1.0, 2.0)
    assert ar.clipping_probability(0.0, 1.0, -math.inf, math.inf).probability == 0.0
    assert ar.clipping_probability(0.0, 1.0, -np.inf, np.float32(np.inf)).probability == 0.0
    for bad in (10 ** 400, Fraction(1, 2), None):
        with pytest.raises(ValueError, match="mu_v"):
            ar.clipping_probability(bad, 1.0, -1.0, 1.0)
        with pytest.raises(ValueError, match="sigma_v"):
            ar.clipping_probability(0.0, bad, -1.0, 1.0)


# ------------------------------------------------------------------------------------------------- F6 float limits
def test_f6_nominal_flag_vs_quantizer_near_limits_for_non_power_of_two_vref():
    """The 7.1 limits are the nearest doubles of (c +- 1/2) Delta; 7.1 decides saturation per sample on q = fl(x / Delta).
    DERIVED bound on a disagreement: with L_f = (c - 1/2) Delta (1 + d1), |d1| <= u (one rounding of the product, u =
    eps / 2), and q = (x / Delta)(1 + d2), |d2| <= u, the verdicts (x >= U_f) and (q >= c_max + 1/2) can differ only if
    |x - U| <= (|d1| + |d2|) |U| (1 + O(u)) <= eps |U|; the test allows 2 eps |limit| (factor 2 margin). Scan: x within +-8
    ulp of both limits for 8 N x 6 V_ref x 2 ranges. Power-of-two V_ref (exact limits and exact q): NO disagreement.
    The reviewer's example ADCConfig(8, 3.3) at nextafter(L, -inf) is reproduced (documented limitation, not a defect of
    the 7.1 verdict)."""
    n_dis = 0
    for n in (1, 2, 3, 4, 8, 10, 12, 16):
        for vr in (1.0, 0.5, 2.0, 1.8, 2.5, 3.3, 0.7, 1.0 / 3.0):
            for rg in ("bipolar", "unipolar"):
                c = adc.ADCConfig(n, vr, rg)
                pow2 = math.frexp(vr)[0] == 0.5
                for lim in c.no_overload_range_v:
                    xs = [lim]
                    for _ in range(8):
                        xs.insert(0, float(np.nextafter(xs[0], -np.inf)))
                        xs.append(float(np.nextafter(xs[-1], np.inf)))
                    sat = adc.quantize(np.array(xs), c).saturated
                    for x, s in zip(xs, sat):
                        flag = ar.saturation_margin(c, x, x).no_overload_nominal
                        if bool(s) == flag:                       # the margin flag is "not saturated": disagreement
                            n_dis += 1
                            assert not pow2, (n, vr, rg, x)
                            assert abs(x - lim) <= 2.0 * EPS * abs(lim), (n, vr, rg, x, lim)
    assert n_dis > 0                                      # the scan does exhibit the documented sliver
    c = adc.ADCConfig(8, 3.3)
    v = float(np.nextafter(c.no_overload_range_v[0], -np.inf))
    assert not bool(adc.quantize(np.array([v]), c).saturated[0])
    assert ar.saturation_margin(c, v, v).no_overload_nominal is False
    assert "ulp" in ar.SaturationMargin.__doc__ and "power of two" in ar.SaturationMargin.__doc__


# ------------------------------------------------------------------------------------------------- F7 labels
def test_f7_every_result_carries_label_validity_note_units_kinds():
    """Stage6Peak (from stage6_peak and samples_peak), Stage6Clipping, VRefRecommendation and the nyquist_statement mapping
    carry label = SYNTHETIC and a validity note; Stage6Peak / Stage6Clipping carry units and kinds for their numeric
    fields."""
    r = _run62b(e_n=0.02)
    pk = ar.stage6_peak(r)
    sp = ar.samples_peak([0.1, -0.2])
    cl = ar.clipping_probability_stage6(adc.ADCConfig(8, 6.0), r)
    vr = ar.required_v_ref(8, "bipolar", 0.5, -0.5)
    ny = ar.nyquist_statement(1000.0, 400.0)
    for o in (pk, sp, cl, vr):
        assert o.label == "SYNTHETIC" and "SYNTHETIC" in o.validity_note and "EXAMPLE" in o.validity_note
    assert ny["label"] == "SYNTHETIC" and "SYNTHETIC" in ny["validity_note"] and "EXAMPLE" in ny["validity_note"]
    assert "Hz" in ny["units"] and ny["kind"]
    for o, keys in ((pk, ("max_v", "min_v", "peak_abs_v", "deviation_bound_v", "n_samples", "n_excluded")),
                    (sp, ("max_v", "min_v", "peak_abs_v")), (cl, ("sigma_v", "expected_fraction", "max_probability", "n_samples"))):
        for k in keys:
            assert k in o.units and k in o.kinds, k
    assert pk.units["max_v"] == "V" and cl.units["sigma_v"] == "V" and pk.units["n_samples"] == "1 (count)"
    assert "bound" in pk.kinds["deviation_bound_v"] and "model" in cl.kinds["expected_fraction"]
    c = adc.ADCConfig(8, 1.0)
    m = ar.saturation_margin(c, 0.1, -0.1)
    assert "headroom_side" in m.__dataclass_fields__ and "headroom_bounded_side" in m.__dataclass_fields__


# ------------------------------------------------------------------------------------------------- F8 dynamic range
def test_f8_dynamic_range_edge_variances_and_numpy_nan():
    """(a) a variance so small that P_s / sigma^2 overflows a double is REFUSED naming analog_variance_v2 (no +inf dB
    result); the boundary is where P_s / sigma^2 = 0.5 / sigma^2 crosses DBL_MAX: 1e-308 (ratio 5e307) is accepted, 1e-309
    (5e308 -> inf) refused. (b) NaN as numpy floating (float32 / float64) is NOT_EVALUATED like Python NaN, not a
    ValueError; a finite numpy float32 variance is evaluated like its float value."""
    c = adc.ADCConfig(10, 1.0)                             # P_s = (FS/2)^2 / 2 = 0.5 V^2
    for tiny in (1e-320, 5e-324, 1e-309):
        with pytest.raises(ValueError, match="analog_variance_v2"):
            ar.dynamic_range(c, tiny)
    ok = ar.dynamic_range(c, 1e-308)
    assert ok.analog_status == "evaluated" and math.isfinite(ok.vs_analog_db)
    assert abs(ok.vs_analog_db - float(10 * mp.log10(mp.mpf(0.5) / mp.mpf(1e-308)))) <= 1e-9
    for nanv in (math.nan, np.float64("nan"), np.float32("nan"), np.float16("nan")):
        d = ar.dynamic_range(c, nanv)
        assert d.analog_status.startswith("NOT_EVALUATED: analog_variance_v2")
        assert math.isnan(d.vs_analog_db) and math.isnan(d.vs_total_db)
    v32 = np.float32(3.0e-6)
    d32 = ar.dynamic_range(c, v32)
    assert d32.analog_status == "evaluated" and d32.analog_variance_v2 == float(v32)
    assert d32.vs_analog_db == ar.dynamic_range(c, float(v32)).vs_analog_db
    for bad in (np.float32("inf"), np.float64("-inf"), np.float32(0.0), np.float32(-1.0), True):
        with pytest.raises(ValueError, match="analog_variance_v2"):
            ar.dynamic_range(c, bad)
