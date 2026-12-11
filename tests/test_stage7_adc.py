"""Stage 7.1 - ideal ADC quantizer (fmcwsim/adc.py). Independent mathematical tests. SYNTHETIC.

Oracles are written here from the stated conventions (mid-tread rounding c = floor(v/Delta + 1/2), clipping to the
code range, v_q = c Delta, Richards App. B.2.2 code ranges), from exact enumerations and from closed forms derived
in the test docstrings; no oracle calls the function it checks. V_ref = 1 V (power of two) is used wherever a
decision level must be hit exactly: then every (c + 1/2) Delta is an exact binary float.
"""
import math
from fractions import Fraction

import numpy as np
import pytest

from fmcwsim import adc, if_aaf

EPS = float(np.finfo(float).eps)


# ------------------------------------------------------------------------------------------------ configuration
@pytest.mark.parametrize("n", [1, 2, 8, 12, 16, 24, 30])
def test_step_and_code_ranges_bipolar_and_unipolar(n):
    """Delta = FS / 2^N; bipolar FS = 2 V_ref, two's complement [-2^(N-1), 2^(N-1)-1] (Richards B.2.2, PDF p. 847);
    unipolar FS = V_ref, [0, 2^N - 1]. Exact (power-of-two scaling)."""
    b = adc.ADCConfig(n, 2.5, "bipolar")
    u = adc.ADCConfig(n, 2.5, "unipolar")
    assert b.full_scale_v == 5.0 and u.full_scale_v == 2.5
    assert Fraction(b.step_v) == Fraction(5.0) / 2 ** n
    assert Fraction(u.step_v) == Fraction(2.5) / 2 ** n
    assert (b.code_min, b.code_max) == (-2 ** (n - 1), 2 ** (n - 1) - 1)
    assert (u.code_min, u.code_max) == (0, 2 ** n - 1)
    assert b.code_max - b.code_min + 1 == 2 ** n == u.code_max - u.code_min + 1
    assert b.coding == "twos_complement" and u.coding == "straight_binary"
    lo, hi = b.no_overload_range_v
    assert lo == -2.5 - b.step_v / 2 and hi == 2.5 - b.step_v / 2


@pytest.mark.parametrize("bad", [0, 31, -1, 2.0, True, "8", None])
def test_invalid_bits_refused(bad):
    with pytest.raises(ValueError, match="n_bits"):
        adc.ADCConfig(bad, 1.0)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.inf, math.nan, True, "1", None])
def test_invalid_reference_refused(bad):
    with pytest.raises(ValueError, match="v_ref_v"):
        adc.ADCConfig(8, bad)


def test_invalid_range_and_inputs_refused():
    with pytest.raises(ValueError, match="input_range"):
        adc.ADCConfig(8, 1.0, "differential")
    c = adc.ADCConfig(8, 1.0)
    for bad in ([], [0.1, math.nan], [math.inf], np.array([1 + 1j]), np.array([True])):
        with pytest.raises(ValueError):
            adc.quantize(bad, c)
    with pytest.raises(ValueError, match="t_s"):
        adc.quantize([0.1, 0.2], c, t_s=[0.0])
    with pytest.raises(ValueError, match="ADCConfig"):
        adc.quantize([0.1], (8, 1.0))


# ------------------------------------------------------------------------------------------------- quantization
@pytest.mark.parametrize("rng_name", ["bipolar", "unipolar"])
@pytest.mark.parametrize("n", [1, 3, 8])
def test_every_code_and_every_decision_level_exhaustive(rng_name, n):
    """Exhaustive over all 2^N codes (V_ref = 1 V, exact decision levels): v = c Delta -> code c, error 0; v just
    below (c + 1/2) Delta -> c; v = (c + 1/2) Delta (tie) -> c + 1 (ties round up), clipped at c_max; v just above
    (c - 1/2) Delta... i.e. the code interval is [(c - 1/2) Delta, (c + 1/2) Delta)."""
    c = adc.ADCConfig(n, 1.0, rng_name)
    d = c.step_v
    codes = np.arange(c.code_min, c.code_max + 1)
    centres = codes * d
    o = adc.quantize(centres, c)
    assert np.array_equal(o.codes, codes) and np.all(o.error_v == 0.0) and not o.saturated.any()
    ties = (codes + 0.5) * d
    below = np.nextafter(ties, -np.inf)
    assert np.array_equal(adc.quantize(below, c).codes, codes)
    ot = adc.quantize(ties, c)
    assert np.array_equal(ot.codes, np.minimum(codes + 1, c.code_max))
    assert np.array_equal(ot.saturated, codes == c.code_max)          # the top tie is the overload edge
    lower_edges = (codes - 0.5) * d
    ol = adc.quantize(lower_edges, c)
    assert np.array_equal(ol.codes, codes) and not ol.saturated.any()
    assert np.array_equal(adc.quantize(np.nextafter(lower_edges, -np.inf), c).codes,
                          np.maximum(codes - 1, c.code_min))


def test_reference_example_values_bipolar_3_bits():
    """Hand table, N = 3, V_ref = 1 V: Delta = 0.25 V, codes -4..3, levels -1.00 ... +0.75 V."""
    c = adc.ADCConfig(3, 1.0)
    x = [-2.0, -1.125, -1.1249, -0.6, -0.125, -0.1, 0.0, 0.124, 0.125, 0.6, 0.874, 0.875, 3.0]
    want = [-4, -4, -4, -2, 0, 0, 0, 0, 1, 2, 3, 3, 3]
    sat = [True, False, False, False, False, False, False, False, False, False, False, True, True]
    o = adc.quantize(x, c)
    assert o.codes.tolist() == want
    assert o.saturated.tolist() == sat and o.n_saturated == 3
    assert o.level_v.tolist() == [k * 0.25 for k in want]
    assert np.array_equal(o.error_v, o.level_v - np.asarray(x))


@pytest.mark.parametrize("rng_name", ["bipolar", "unipolar"])
def test_error_bound_monotonicity_and_idempotence(rng_name):
    """Inside the no-overload range |e| <= Delta/2 (exact to the rounding of v/Delta). Margin: the computed error
    c*Delta - v carries the rounding of q = v/Delta (relative eps/2, up to eps/2 |v| in volts after scaling back) plus
    the roundings of c*Delta and of the subtraction (each <= eps/2 of an operand of size <= |v| + Delta); the excess
    over Delta/2 is therefore below ~2 eps (|v| + Delta); the test allows 4 eps (|v| + Delta/2), a two-fold margin;
    codes are non-decreasing in v; quantizing the levels
    returns the same codes with zero error. V_ref = 3.3 V is deliberately NOT a power of two."""
    c = adc.ADCConfig(10, 3.3, rng_name)
    d = c.step_v
    lo, hi = c.no_overload_range_v
    rng = np.random.default_rng(71)
    x = np.sort(rng.uniform(lo - 5 * d, hi + 5 * d, 200_000))
    o = adc.quantize(x, c)
    ok = ~o.saturated
    assert np.all(np.abs(o.error_v[ok]) <= d / 2 * (1 + 4 * EPS) + 4 * EPS * np.abs(x[ok]))
    assert np.all(np.diff(o.codes) >= 0)
    assert o.codes.min() == c.code_min and o.codes.max() == c.code_max
    again = adc.quantize(o.level_v, c)
    assert np.array_equal(again.codes, o.codes) and np.all(again.error_v == 0.0)
    # saturation flag = outside the no-overload range (away from the two edges by more than 1e-9 Delta)
    far = (np.abs(x - lo) > 1e-9 * d) & (np.abs(x - hi) > 1e-9 * d)
    assert np.array_equal(o.saturated[far], ((x < lo) | (x >= hi))[far])


def test_saturation_clips_to_the_extreme_codes_and_error_grows():
    """Over-range inputs give the extreme codes; their error equals level - v exactly and exceeds Delta/2."""
    c = adc.ADCConfig(8, 1.0)
    x = np.array([-7.0, -1.5, 1.0, 1.2, 9.0])
    o = adc.quantize(x, c)
    assert o.codes.tolist() == [-128, -128, 127, 127, 127]
    assert o.saturated.all()
    assert np.all(np.abs(o.error_v) > c.step_v / 2)
    assert o.error_v.tolist() == (np.array([-1.0, -1.0, 127 / 128, 127 / 128, 127 / 128]) - x).tolist()


# ------------------------------------------------------------------------------------------- noise power, SQNR
@pytest.mark.parametrize("m", [1, 2, 7, 64, 1000])
def test_dense_ramp_error_power_is_the_exact_discrete_uniform_value(m):
    """EXACT check of the Delta^2/12 model on a deterministic ramp (V_ref = 1 V). Inside every code interval the ramp
    has m points at offsets u_j = ((j + 1/2)/m - 1/2) Delta, j = 0..m-1 (symmetric, never on a tie), so the error is
    -u_j for every code and mean(e^2) = Delta^2 (1 - 1/m^2) / 12 exactly (sum of ((2j+1-m)/2m)^2 over j equals
    (m^2 - 1)/(12 m)). Tolerance: the only error is binary rounding of ~m 2^N terms of size Delta^2: 64 eps
    relative."""
    c = adc.ADCConfig(8, 1.0)
    d = c.step_v
    codes = np.arange(c.code_min, c.code_max + 1)
    u = ((np.arange(m) + 0.5) / m - 0.5) * d
    x = (codes[:, None] * d + u[None, :]).ravel()
    o = adc.quantize(x, c)
    assert not o.saturated.any()
    want = d * d * (1.0 - 1.0 / m ** 2) / 12.0
    assert abs(float(np.mean(o.error_v ** 2)) - want) <= 64 * EPS * d * d
    assert adc.uniform_noise_power_v2(c) == d * d / 12.0


@pytest.mark.parametrize("n", [1, 8, 16, 30])
def test_full_scale_sine_sqnr_formula(n):
    """DERIVED: SQNR = (A^2/2)/(Delta^2/12) with A = 2^(N-1) Delta = 1.5 * 4^N; in dB 6.0206 N + 1.7609 (the roadmap's
    6.02 N + 1.76). Checked against exact rational arithmetic (10 log10 of the exact rational) and against
    sine_sqnr_db at A = FS/2."""
    want = 10 * math.log10(Fraction(3, 2) * 4 ** n)
    assert abs(adc.full_scale_sine_sqnr_db(n) - want) <= 1e-12 * want + 1e-12
    assert abs(adc.full_scale_sine_sqnr_db(n) - (6.0206 * n + 1.7609)) <= 1e-4 * n + 1e-4
    c = adc.ADCConfig(n, 1.0)
    assert abs(adc.sine_sqnr_db(1.0, c) - adc.full_scale_sine_sqnr_db(n)) <= 1e-12 * want + 1e-12


@pytest.mark.parametrize("n", [10, 12, 14, 16])
def test_sine_sqnr_measured_against_uniform_model_high_resolution(n):
    """MODEL APPROXIMATION check (uniform-error model, Richards B.2.2 'commonly assumed'): a non-saturating sine of
    amplitude A = V_ref - Delta/2 (just inside the no-overload range), frequency f0 = 1000 (sqrt 5 - 1)/2 Hz
    (irrational ratio to f_s = 48 kHz), 2^16 ideal samples from Stage 6 if_aaf.ideal_sample. Tolerance 0.1 dB is
    EMPIRICAL, not derived: measured deviations at commit time were -0.066 (N=10), -0.034, -0.009, -0.007 dB. The
    deviation is a fixed BIAS of the uniform-error model, not finite-record noise: the independent verification
    computed the exact infinite-record error power of this sine (exact - model = -0.070, -0.035, -0.018, -0.009 dB
    for N = 10 ... 16; the finite record adds < 0.01 dB). The margin is small at N = 10 (worst of 40 random
    frequencies / phases: -0.076 dB)."""
    c = adc.ADCConfig(n, 1.0)
    a = 1.0 - c.step_v / 2 * (1 + 1e-7)
    f0 = 1000.0 * (math.sqrt(5.0) - 1.0) / 2.0
    s = if_aaf.ideal_sample(lambda t: a * np.sin(2 * np.pi * f0 * t + 0.3), 48_000.0, 1 << 16)
    o = adc.quantize_sequence(s, c)
    assert o.n_saturated == 0
    assert abs(adc.measured_sqnr_db(o) - adc.sine_sqnr_db(a, c)) <= 0.1


def test_uniform_model_fails_at_low_resolution_and_for_a_constant_input():
    """VALIDITY LIMITS of the model (stated in adc.VALIDITY_NOTE): at N = 4 the same sine deviates from the model by
    more than 0.3 dB (measured -0.54 dB at commit time); a constant input has a constant error, not Delta^2/12 (a DC
    input on a level has e = 0, SQNR = +inf)."""
    c = adc.ADCConfig(4, 1.0)
    a = 1.0 - c.step_v / 2 * (1 + 1e-7)
    f0 = 1000.0 * (math.sqrt(5.0) - 1.0) / 2.0
    s = if_aaf.ideal_sample(lambda t: a * np.sin(2 * np.pi * f0 * t + 0.3), 48_000.0, 1 << 16)
    o = adc.quantize_sequence(s, c)
    assert abs(adc.measured_sqnr_db(o) - adc.sine_sqnr_db(a, c)) > 0.3
    dc = adc.quantize(np.full(1000, 3 * adc.ADCConfig(8, 1.0).step_v), adc.ADCConfig(8, 1.0))
    assert adc.measured_sqnr_db(dc) == math.inf


# ----------------------------------------------------------------------------------------- Stage 6 reuse
def test_quantize_sequence_reuses_the_stage6_sampler_unchanged():
    """The Stage 6 ideal sampler output is quantized sample by sample: same instants, codes equal to the direct
    quantization of the same values; an out-of-band tone aliased by the sampler is quantized exactly like the
    in-band tone at its alias frequency (folding happens before the quantizer; 6.5 demonstration part (a))."""
    c = adc.ADCConfig(12, 1.0)
    s = if_aaf.ideal_sample(lambda t: 0.7 * np.cos(2 * np.pi * 1500.0 * t), 4000.0, 400)
    o = adc.quantize_sequence(s, c)
    assert o.t_s is not None and np.array_equal(o.t_s, s.t_s)
    assert np.array_equal(o.codes, adc.quantize(s.x, c).codes)
    alias = if_aaf.alias_frequency(2500.0, 4000.0)
    s_hi = if_aaf.ideal_sample(lambda t: 0.7 * np.cos(2 * np.pi * 2500.0 * t), 4000.0, 400)
    s_al = if_aaf.ideal_sample(lambda t: 0.7 * np.cos(2 * np.pi * float(alias.alias_hz) * t), 4000.0, 400)
    q_hi, q_al = adc.quantize_sequence(s_hi, c), adc.quantize_sequence(s_al, c)
    # the two sample sets agree to rounding (~1e-13 V), far below Delta/2 = 2.4e-4 V; no sample here lies that close to
    # a decision level, so the codes are identical (asserted)
    assert np.max(np.abs(s_hi.x - s_al.x)) < 1e-9
    assert np.count_nonzero(q_hi.codes != q_al.codes) == 0
    with pytest.raises(ValueError, match="SampledSequence"):
        adc.quantize_sequence(np.zeros(3), c)


def test_quantize_stage6_output_refuses_other_objects():
    c = adc.ADCConfig(8, 1.0)
    with pytest.raises(ValueError, match="Stage6Result"):
        adc.quantize_stage6_output(np.zeros(4), c)


def test_outputs_are_read_only_and_labelled():
    c = adc.ADCConfig(8, 1.0)
    o = adc.quantize(np.linspace(-1, 1, 11), c, t_s=np.arange(11) / 10.0)
    for a in (o.x_v, o.codes, o.level_v, o.error_v, o.saturated, o.t_s):
        assert not a.flags.writeable
    assert o.codes.dtype == np.int64
    assert o.label == "SYNTHETIC" and "UNKNOWN" in o.scope and "MODEL" in o.validity_note


@pytest.mark.parametrize("v_ref, n", [(5e-324, 30), (1e-300, 8), (1e308, 8), (math.ldexp(1.0, -1000), 30)])
def test_degenerate_reference_outside_the_numeric_domain_refused(v_ref, n):
    """Verification F-01: a V_ref whose full scale overflows or whose step is below the smallest normal double would
    give NaN / zero levels, a zero Delta^2/12 or codes outside int64 without a flag; it is refused (numeric domain
    step >= 1e-150 V, full scale <= 1e150 V). A small step inside the domain is accepted."""
    with pytest.raises(ValueError, match="numeric domain"):
        adc.ADCConfig(n, v_ref)
    ok = adc.ADCConfig(8, 1e-140)
    assert ok.step_v >= adc.STEP_MIN_V and adc.uniform_noise_power_v2(ok) > float(np.finfo(float).tiny)
    assert math.isfinite(adc.sine_sqnr_db(1e-140, ok))


def test_huge_inputs_saturate_without_numpy_warnings():
    """Verification F-05: +-1e308 at N = 30 saturates to the extreme codes with no floating-point warning."""
    import warnings
    c = adc.ADCConfig(30, 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        o = adc.quantize([-1e308, 1e308, -np.finfo(float).max], c)
    assert o.codes.tolist() == [c.code_min, c.code_max, c.code_min] and o.saturated.all()
