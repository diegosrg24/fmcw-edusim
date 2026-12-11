"""E7 - static impairments of fmcwsim/adc_nonideal.py: gain / offset error, saturation with gain error, and the static transfer
curve (DNL / INL, missing codes). SYNTHETIC.

Independence: exact rational arithmetic (fractions.Fraction), bisect on Python lists, numpy.polyfit / numpy.linalg.pinv and
closed-form constructions written HERE. No oracle calls the function it checks. Tolerances are DERIVED or labelled EMPIRICAL.

Definitions used by the oracles (DERIVED from the stated conventions, not copied from a standard):
  T_k = (c_min + k - 1/2) Delta ideal transitions, k = 1 ... M, M = 2^N - 1; DNL_k = (T_{k+1} - T_k) / LSB - 1;
  INL_k = (T_k - line_k) / LSB. Because DNL_k + 1 = (T_{k+1} - T_k) / LSB and INL_{k+1} - INL_k = (T_{k+1} - T_k - slope) / LSB, the identity
  INL_{k+1} - INL_k = DNL_k holds when LSB = slope of the line (endpoint / best fit) or LSB = Delta with the ideal line (absolute).
"""
import bisect
import math
from fractions import Fraction

import numpy as np
import pytest

from fmcwsim import adc
from fmcwsim import adc_nonideal as nz

EPS = float(np.finfo(float).eps)


# ============================================================================================== gain / offset error
def frac_codes(v, cfg):
    """Exact reference of the ideal quantizer for rational v: c = floor(v/Delta + 1/2), clipped; saturation flag."""
    d = Fraction(cfg.step_v)
    raw = math.floor(v / d + Fraction(1, 2))
    return max(cfg.code_min, min(cfg.code_max, raw)), (raw < cfg.code_min or raw > cfg.code_max)


def test_gain_offset_applied_before_the_quantizer_exact_rational_oracle():
    """v' = (1 + eps) v + o with eps = 1/4, o = 1/8 and dyadic stimulus values: every operation is exact in binary floating point, so
    the quantizer input, the codes and the saturation flags must equal the exact rational reference."""
    cfg = adc.ADCConfig(8, 1.0)
    xs = [Fraction(i, 512) for i in range(-768, 769)]
    t = np.arange(len(xs)) / 1000.0
    arr = np.array([float(x) for x in xs])
    out = nz.convert(arr, t, cfg, nz.Impairments(gain_offset=nz.GainOffsetSpec(0.25, 0.125)))
    vref = [x * Fraction(5, 4) + Fraction(1, 8) for x in xs]
    assert np.array_equal(out.v_input_v, np.array([float(v) for v in vref]))
    ref = [frac_codes(v, cfg) for v in vref]
    assert np.array_equal(out.codes, np.array([c for c, _ in ref]))
    assert np.array_equal(out.saturated, np.array([s for _, s in ref]))
    assert np.array_equal(out.x_v, arr)                                  # the reference stays the ideal sample
    assert out.active == ("gain_offset",)


@pytest.mark.parametrize("eps,off", [(0.25, 0.125), (-0.25, 0.0), (0.0, -0.375), (0.5, 0.0)])
def test_saturation_with_gain_error_first_saturated_stimulus(eps, off):
    """With gain error the no-overload edge moves in stimulus: the first saturated stimulus on the positive side is the smallest
    x with (1 + eps) x + o >= (c_max + 1/2) Delta (and the last on the negative side x < ((c_min - 1/2) Delta - o) / (1 + eps)).
    Exact rationals; the saturated sample's level is the end code c_max Delta = V_ref - Delta (clipping)."""
    cfg = adc.ADCConfig(8, 1.0)
    d = Fraction(cfg.step_v)
    xs = [Fraction(i, 1024) for i in range(-2048, 2049)]
    arr = np.array([float(x) for x in xs])
    out = nz.convert(arr, np.arange(arr.size) / 1000.0, cfg,
                     nz.Impairments(gain_offset=nz.GainOffsetSpec(eps, off)))
    g, o = 1 + Fraction(eps), Fraction(off)
    hi_x = (Fraction(cfg.code_max) + Fraction(1, 2)) * d - o
    lo_x = (Fraction(cfg.code_min) - Fraction(1, 2)) * d - o
    exp_hi = np.array([g * x >= hi_x for x in xs])
    exp_lo = np.array([g * x < lo_x for x in xs])
    assert np.array_equal(out.saturated, exp_hi | exp_lo)
    if exp_hi.any():
        assert out.level_v[exp_hi].max() == cfg.code_max * cfg.step_v == 1.0 - cfg.step_v
        assert np.all(out.quantizer_error_v[exp_hi] < -0.5 * cfg.step_v + 1e-15)    # clipped from above: far below the quantizer input
    if exp_lo.any():
        assert out.level_v[exp_lo].min() == cfg.code_min * cfg.step_v and np.all(out.quantizer_error_v[exp_lo] > 0.5 * cfg.step_v - 1e-15)
    assert out.n_saturated == int((exp_hi | exp_lo).sum())
    assert (out.n_saturated > 0) == bool((exp_hi | exp_lo).any())


def test_positive_gain_error_saturates_a_full_scale_sine_negative_does_not():
    cfg = adc.ADCConfig(10, 1.0)
    t = np.arange(2000) / 1000.0
    sig = lambda tt: 0.99 * np.cos(2 * math.pi * 7.1 * tt)
    assert nz.convert(sig, t, cfg).n_saturated == 0
    assert nz.convert(sig, t, cfg, nz.Impairments(gain_offset=nz.GainOffsetSpec(0.05, 0.0))).n_saturated > 0
    assert nz.convert(sig, t, cfg, nz.Impairments(gain_offset=nz.GainOffsetSpec(-0.05, 0.0))).n_saturated == 0
    w = nz.convert(sig, t, cfg, nz.Impairments(gain_offset=nz.GainOffsetSpec(0.05, 0.0))).warnings
    assert any("saturated" in s for s in w)


def ramp_bounds(x, delta):
    """Worst-case estimation error of OLS (slope, intercept) from |level - v'| <= Delta/2: both estimators are linear in the errors, so
    |error| <= (Delta/2) * the L1 norm of the corresponding row of the pseudo-inverse of [x, 1] (numpy.linalg.pinv, independent)."""
    pinv = np.linalg.pinv(np.column_stack((x, np.ones_like(x))))
    return 0.5 * delta * np.abs(pinv[0]).sum(), 0.5 * delta * np.abs(pinv[1]).sum()


def test_offset_and_gain_recoverable_from_a_known_dc_ramp_within_the_derived_bound():
    cfg = adc.ADCConfig(12, 1.0)
    x = np.linspace(-0.8, 0.8, 801)
    eps, off = 0.013, 0.004
    out = nz.convert(x, np.arange(x.size) / 1000.0, cfg, nz.Impairments(gain_offset=nz.GainOffsetSpec(eps, off)))
    assert out.n_saturated == 0
    fit = nz.fit_gain_offset(x, out.level_v, saturated=out.saturated, bound_config=cfg, path_active=out.active)
    assert fit.bound_status.startswith("EVALUATED")
    bg, bo = ramp_bounds(x, cfg.step_v)
    assert abs(fit.gain_error_hat - eps) <= bg and abs(fit.offset_v_hat - off) <= bo
    assert fit.gain_error_bound == pytest.approx(bg, rel=1e-9) and fit.offset_bound_v == pytest.approx(bo, rel=1e-9)
    assert bg < cfg.step_v and bo < cfg.step_v          # sanity: the worst case is of the order of one LSB, not vacuous
    assert fit.n_excluded == 0 and fit.n_used == x.size


def test_ramp_fit_excludes_flagged_saturated_samples_and_counts_them():
    cfg = adc.ADCConfig(10, 1.0)
    x = np.linspace(-1.3, 1.3, 1301)
    eps, off = 0.02, -0.01
    out = nz.convert(x, np.arange(x.size) / 1000.0, cfg, nz.Impairments(gain_offset=nz.GainOffsetSpec(eps, off)))
    assert out.n_saturated > 100
    fit = nz.fit_gain_offset(x, out.level_v, saturated=out.saturated, bound_config=cfg, path_active=out.active)
    keep = ~out.saturated
    bg, bo = ramp_bounds(x[keep], cfg.step_v)
    assert fit.n_excluded == out.n_saturated and fit.n_used == int(keep.sum())
    assert abs(fit.gain_error_hat - eps) <= bg and abs(fit.offset_v_hat - off) <= bo
    # negative control: using the clipped samples as if valid biases the gain far beyond the derived bound
    naive = nz.fit_gain_offset(x, out.level_v)
    assert abs(naive.gain_error_hat - eps) > 20 * bg
    assert math.isnan(naive.gain_error_bound)               # no config given -> NOT_EVALUATED, never invented


def test_recovery_bound_is_not_evaluated_outside_its_derivation_domain():
    """E7-R3. The DERIVED worst case |e_i| <= Delta/2 holds only for an ideal static quantizer without dither / jitter / aperture. A random-DNL transfer
    curve moves a level by more than Delta/2 from v' (checked here against the bound, which the estimate then EXCEEDS), and a dither makes
    |level - v'| up to (a + 1/2) Delta: in both cases the bound must be NaN with the reason in bound_status, never a number."""
    cfg = adc.ADCConfig(10, 1.0)
    x = np.linspace(-0.8, 0.8, 501)
    t = np.arange(x.size) / 1000.0
    eps = 0.02
    gain = nz.GainOffsetSpec(eps, 0.0)
    bg, _ = ramp_bounds(x, cfg.step_v)
    # (a) ideal path: bound evaluated and respected (control)
    ideal = nz.convert(x, t, cfg, nz.Impairments(gain_offset=gain))
    f0 = nz.fit_gain_offset(x, ideal.level_v, bound_config=cfg, path_active=ideal.active)
    assert f0.bound_status.startswith("EVALUATED") and f0.gain_error_bound == pytest.approx(bg, rel=1e-9)
    # (b) every impairment outside the domain -> NaN + named reason; the estimate can exceed the number that would have been returned
    cases = {"transfer": nz.Impairments(gain_offset=gain, transfer=nz.transfer_random_dnl(cfg, 0.5, seed=3)),
             "dither": nz.Impairments(gain_offset=gain, dither=nz.DitherSpec("gaussian", 2.0, seed=4)),
             "aperture": nz.Impairments(gain_offset=gain, aperture=nz.ApertureSpec(1e-4))}
    exceeded = []
    for name, imp in cases.items():
        src = (lambda tt: np.interp(tt, t, x)) if name == "aperture" else x
        out = nz.convert(src, t, cfg, imp)
        f = nz.fit_gain_offset(x, out.level_v, saturated=out.saturated, bound_config=cfg, path_active=out.active)
        assert math.isnan(f.gain_error_bound) and math.isnan(f.offset_bound_v), name
        assert f.bound_status.startswith("NOT_EVALUATED") and name in f.bound_status
        exceeded.append(abs(f.gain_error_hat - eps) > bg)
    assert any(exceeded)          # at least one case shows the derived number would have been violated (the refusal is not vacuous)
    # (c) no path information -> NOT_EVALUATED even with bound_config (the caller must state the path)
    f = nz.fit_gain_offset(x, ideal.level_v, bound_config=cfg)
    assert math.isnan(f.gain_error_bound) and "path_active" in f.bound_status
    f = nz.fit_gain_offset(x, ideal.level_v)
    assert math.isnan(f.gain_error_bound) and f.bound_status.startswith("NOT_EVALUATED")
    # (d) a plain path (no impairment at all) is inside the domain; a malformed path_active is refused by name
    f = nz.fit_gain_offset(x, ideal.level_v, bound_config=cfg, path_active=())
    assert f.bound_status.startswith("EVALUATED")
    for bad in ("gain_offset", 3, [1]):
        with pytest.raises(nz.ADCNonidealRefusal) as e:
            nz.fit_gain_offset(x, ideal.level_v, bound_config=cfg, path_active=bad)
        assert e.value.parameter == "path_active"


def test_calibration_conventions_offset_gain_both():
    """v' = (1 + eps) v + o, level = Q(v') within Delta/2 (no saturation). offset-corrected = level - o -> (1 + eps) v + e;
    gain-corrected = level / (1 + eps) -> v + o / (1 + eps) + e / (1 + eps); both -> v + e / (1 + eps), |e| <= Delta / 2."""
    cfg = adc.ADCConfig(10, 1.0)
    x = np.linspace(-0.7, 0.7, 500)
    eps, off = 0.07, 0.03
    out = nz.convert(x, np.arange(x.size) / 1000.0, cfg, nz.Impairments(gain_offset=nz.GainOffsetSpec(eps, off)))
    half = 0.5 * cfg.step_v
    slack = 8 * EPS
    both = nz.correct_gain_offset(out.level_v, eps, off)
    assert np.all(np.abs(both - x) <= half / (1 + eps) + slack)
    o_only = nz.correct_gain_offset(out.level_v, eps, off, gain=False)
    assert np.all(np.abs(o_only - (1 + eps) * x) <= half + slack)
    g_only = nz.correct_gain_offset(out.level_v, eps, off, offset=False)
    assert np.all(np.abs(g_only - (x + off / (1 + eps))) <= half / (1 + eps) + slack)
    assert np.array_equal(nz.correct_gain_offset(out.level_v, eps, off, offset=False, gain=False), out.level_v)


def test_pure_offset_code_of_zero_input_is_round_of_offset_over_lsb():
    cfg = adc.ADCConfig(8, 1.0)
    d = cfg.step_v
    for k in (-5, 0, 3, 17):
        out = nz.convert(np.zeros(4), np.arange(4) / 10.0, cfg, nz.Impairments(gain_offset=nz.GainOffsetSpec(0.0, k * d)))
        assert np.all(out.codes == k)
    # half an LSB rounds UP (ties up, as the ideal quantizer)
    out = nz.convert(np.zeros(2), np.arange(2) / 10.0, cfg, nz.Impairments(gain_offset=nz.GainOffsetSpec(0.0, 2.5 * d)))
    assert np.all(out.codes == 3)


@pytest.mark.parametrize("kwargs,param", [(dict(gain_error=-1.0), "gain_offset.gain_error"),
                                          (dict(gain_error=-2.0), "gain_offset.gain_error"),
                                          (dict(gain_error=float("nan")), "gain_offset.gain_error"),
                                          (dict(offset_v=float("inf")), "gain_offset.offset_v"),
                                          (dict(gain_error=True), "gain_offset.gain_error")])
def test_gain_offset_refusals(kwargs, param):
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.GainOffsetSpec(**kwargs)
    assert e.value.parameter == param


def test_fit_gain_offset_refusals():
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.fit_gain_offset(np.ones(10), np.ones(10))                # constant stimulus: slope undefined
    assert e.value.parameter == "stimulus_v"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.fit_gain_offset(np.arange(10.0), np.arange(10.0), saturated=np.zeros(9, bool))
    assert e.value.parameter == "saturated"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.correct_gain_offset(np.ones(3), -1.5, 0.0)
    assert e.value.parameter == "gain_error"


# ================================================================================================== transfer curve
def bisect_codes(table, v, cmin):
    tl = [float(t) for t in table]
    return np.array([cmin + bisect.bisect_right(tl, float(x)) for x in v])


@pytest.mark.parametrize("rng_kind", ["bipolar", "unipolar"])
def test_ideal_table_reduces_to_the_ideal_quantizer_bit_for_bit(rng_kind):
    """DNL = INL = 0 table == adc.quantize, with V_ref a power of two (every decision level is an exact binary float). Includes exact
    ties (v = (c - 1/2) Delta rounds UP), the values one ulp below them, and over / under range inputs."""
    cfg = adc.ADCConfig(6, 2.0, rng_kind)
    d = cfg.step_v
    ties = (np.arange(cfg.code_min - 3, cfg.code_max + 4) - 0.5) * d
    rng = np.random.default_rng(0)
    v = np.concatenate((ties, np.nextafter(ties, -np.inf), np.nextafter(ties, np.inf), rng.uniform(-3.0, 3.0, 5000)))
    out = nz.convert(v, np.arange(v.size) / 1e3, cfg, nz.Impairments(transfer=nz.ideal_transfer(cfg)))
    ref = adc.quantize(v, cfg)
    assert np.array_equal(out.codes, ref.codes) and np.array_equal(out.saturated, ref.saturated)
    assert np.array_equal(out.level_v, ref.level_v) and np.array_equal(out.error_v, ref.error_v)
    lin = nz.static_linearity(nz.ideal_transfer(cfg))
    for arr in (lin.dnl_absolute_lsb, lin.inl_absolute_lsb, lin.dnl_endpoint_lsb, lin.inl_endpoint_lsb, lin.dnl_bestfit_lsb,
                lin.inl_bestfit_lsb):
        assert np.all(arr == 0.0)
    assert lin.lsb_endpoint_v == d and lin.lsb_bestfit_v == pytest.approx(d, rel=1e-15) and lin.missing_codes.size == 0


def test_ideal_table_with_non_dyadic_vref_differs_from_adc_quantize_only_at_ulp_ties():
    """V_ref = 1.3: (c - 1/2) * Delta and x / Delta round differently in the last bit, so a value within a few ulp of a decision level may
    fall on either side; every other value is identical. (Documented in the module: the ideal PATH calls adc.quantize.)"""
    cfg = adc.ADCConfig(8, 1.3)
    rng = np.random.default_rng(1)
    v = rng.uniform(-1.5, 1.5, 200000)
    ref = adc.quantize(v, cfg)
    out = nz.convert(v, np.arange(v.size) / 1e3, cfg, nz.Impairments(transfer=nz.ideal_transfer(cfg)))
    bad = out.codes != ref.codes
    q = v / cfg.step_v
    dist = np.abs(q - np.floor(q) - 0.5)
    assert np.all(dist[bad] < 1e-12)                # only ulp-level ties may differ (EMPIRICAL scale of 8 eps relative)
    assert bad.mean() < 1e-4


@pytest.mark.parametrize("rng_kind", ["bipolar", "unipolar"])
def test_perturbed_table_quantization_equals_an_independent_bisect_reference(rng_kind):
    cfg = adc.ADCConfig(6, 1.0, rng_kind)
    curve = nz.transfer_random_dnl(cfg, 0.15, seed=7)
    tab = curve.transitions_v
    rng = np.random.default_rng(2)
    lo, hi = cfg.no_overload_range_v
    v = np.concatenate((rng.uniform(lo - 0.2, hi + 0.2, 4000), tab, np.nextafter(tab, -np.inf), np.nextafter(tab, np.inf)))
    out = nz.convert(v, np.arange(v.size) / 1e3, cfg, nz.Impairments(transfer=curve))
    assert np.array_equal(out.codes, bisect_codes(tab, v, cfg.code_min))
    # at a transition the code goes UP (ties up); one ulp below it is still the lower code (strictly increasing table)
    assert np.all(np.diff(tab) > 0)
    k = np.arange(1, tab.size + 1)
    assert np.array_equal(bisect_codes(tab, tab, cfg.code_min), cfg.code_min + k)
    assert np.array_equal(bisect_codes(tab, np.nextafter(tab, -np.inf), cfg.code_min), cfg.code_min + k - 1)
    assert np.array_equal(out.level_v, out.codes.astype(float) * cfg.step_v)      # level = code * nominal Delta
    # saturation follows the NOMINAL range, independent of the table
    assert np.array_equal(out.saturated, (v < lo) | (v >= hi))
    assert out.active == ("transfer",)


def test_measured_transition_levels_of_a_fine_ramp_match_the_table():
    """A ramp of step h through the converter reveals each transition: the first sample with code >= c_min + k lies in [T_k, T_k + h)."""
    cfg = adc.ADCConfig(6, 1.0)
    curve = nz.transfer_random_dnl(cfg, 0.2, seed=3)
    lo, hi = cfg.no_overload_range_v
    h = cfg.step_v / 64.0
    ramp = np.arange(lo, hi, h)
    out = nz.convert(ramp, np.arange(ramp.size) / 1e3, cfg, nz.Impairments(transfer=curve))
    for k, tk in enumerate(curve.transitions_v, start=1):
        i = int(np.argmax(out.codes >= cfg.code_min + k))
        assert tk <= ramp[i] < tk + h + 8 * EPS and (i == 0 or ramp[i - 1] < tk)


def test_missing_code_has_zero_width_dnl_minus_one_and_never_appears():
    cfg = adc.ADCConfig(6, 1.0)
    m = cfg.code_max - cfg.code_min
    dnl = np.zeros(m - 1)
    dnl[[9, 30]] = -1.0                               # widths of codes c_min + 10 and c_min + 31 are zero
    curve = nz.transfer_from_dnl(cfg, dnl)
    t = curve.transitions_v
    assert t[10] == t[9] and t[31] == t[30]                       # exactly equal transitions (width Delta * (1 + (-1)) = 0)
    lin = nz.static_linearity(curve)
    assert list(lin.missing_codes) == [cfg.code_min + 10, cfg.code_min + 31]
    assert lin.dnl_absolute_lsb[9] == -1.0 and lin.dnl_absolute_lsb[30] == -1.0
    lo, hi = cfg.no_overload_range_v
    ramp = np.linspace(lo, hi, 200001, endpoint=False)
    out = nz.convert(ramp, np.arange(ramp.size) / 1e6, cfg, nz.Impairments(transfer=curve))
    seen = set(np.unique(out.codes).tolist())
    all_codes = set(range(cfg.code_min, cfg.code_max + 1))
    assert all_codes - seen == {cfg.code_min + 10, cfg.code_min + 31}
    assert out.records["transfer"]["n_missing_codes"] == 2


def test_linearity_matches_independent_direct_formulas_and_identities():
    """Random DNL table: arrays equal their direct re-derivation (numpy.polyfit for the best fit); the identities of the module docstring
    hold in each definition; the optimality of the best fit; the offset-gain relation between the definitions."""
    cfg = adc.ADCConfig(7, 1.0)
    curve = nz.transfer_random_dnl(cfg, 0.12, seed=21)
    t = np.array(curve.transitions_v)
    m = t.size
    k = np.arange(m)
    d = cfg.step_v
    ideal = (cfg.code_min + (k + 1) - 0.5) * d
    lin = nz.static_linearity(curve)
    dnl_abs = np.diff(t) / d - 1
    inl_abs = (t - ideal) / d
    b_e = (t[-1] - t[0]) / (m - 1)
    inl_e = (t - (t[0] + k * b_e)) / b_e
    slope, icpt = np.polyfit(k, t, 1)
    inl_f = (t - (icpt + slope * k)) / slope
    assert np.allclose(lin.dnl_absolute_lsb, dnl_abs, rtol=0, atol=1e-12)
    assert np.allclose(lin.inl_absolute_lsb, inl_abs, rtol=0, atol=1e-12)
    assert np.allclose(lin.inl_endpoint_lsb, inl_e, rtol=0, atol=1e-12) and lin.lsb_endpoint_v == pytest.approx(b_e, rel=1e-14)
    assert np.allclose(lin.dnl_endpoint_lsb, np.diff(t) / b_e - 1, rtol=0, atol=1e-12)
    assert np.allclose(lin.inl_bestfit_lsb, inl_f, rtol=0, atol=1e-9)           # polyfit conditioning ~1e-10 here
    assert lin.lsb_bestfit_v == pytest.approx(slope, rel=1e-12) and lin.intercept_bestfit_v == pytest.approx(icpt, abs=1e-10)
    assert np.allclose(lin.dnl_bestfit_lsb, np.diff(t) / slope - 1, rtol=0, atol=1e-9)
    # identities: the sum of DNL equals the INL end value (differences), per definition
    for inl, dnl in ((lin.inl_absolute_lsb, lin.dnl_absolute_lsb), (lin.inl_endpoint_lsb, lin.dnl_endpoint_lsb),
                     (lin.inl_bestfit_lsb, lin.dnl_bestfit_lsb)):
        assert np.allclose(np.diff(inl), dnl, rtol=0, atol=1e-11)
        assert dnl.sum() == pytest.approx(inl[-1] - inl[0], abs=1e-10)
    assert abs(lin.inl_endpoint_lsb[0]) < 1e-12 and abs(lin.inl_endpoint_lsb[-1]) < 1e-12 and abs(lin.dnl_endpoint_lsb.sum()) < 1e-10
    # best fit: residuals orthogonal to {1, k} (normal equations) and minimal RMS among lines (in volts)
    res_v = lin.inl_bestfit_lsb * lin.lsb_bestfit_v
    assert abs(res_v.sum()) < 1e-10 * d and abs(np.dot(k, res_v)) < 1e-8 * d * m
    rms_fit = np.sqrt(np.mean(res_v ** 2))
    rms_end = np.sqrt(np.mean((lin.inl_endpoint_lsb * lin.lsb_endpoint_v) ** 2))
    rms_abs = np.sqrt(np.mean((lin.inl_absolute_lsb * d) ** 2))
    assert rms_fit <= rms_end + 1e-15 and rms_fit <= rms_abs + 1e-15
    # the absolute INL and the endpoint INL (both in volts) differ by an affine function of k (gain and offset of the line)
    diff_v = lin.inl_absolute_lsb * d - lin.inl_endpoint_lsb * lin.lsb_endpoint_v
    a1, a0 = np.polyfit(k, diff_v, 1)
    assert np.max(np.abs(diff_v - (a1 * k + a0))) < 1e-9 * d


def test_pure_gain_and_offset_curve_has_zero_endpoint_and_bestfit_inl():
    """T_k = (1 + g) T_k^ideal + o: INL_endpoint = INL_bestfit = 0, DNL_endpoint = DNL_bestfit = 0, DNL_absolute = g,
    INL_absolute_k = (g T_k^ideal + o) / Delta (closed forms, linear in k); gain error of the lines = g."""
    cfg = adc.ADCConfig(6, 1.0)
    g, o = 0.015, 0.003
    ideal = np.array(nz.ideal_transitions_v(cfg))
    curve = nz.transfer_from_transitions(cfg, (1 + g) * ideal + o)
    lin = nz.static_linearity(curve)
    assert np.max(np.abs(lin.inl_endpoint_lsb)) < 1e-9 and np.max(np.abs(lin.inl_bestfit_lsb)) < 1e-9
    assert np.max(np.abs(lin.dnl_endpoint_lsb)) < 1e-9 and np.max(np.abs(lin.dnl_bestfit_lsb)) < 1e-9
    assert np.allclose(lin.dnl_absolute_lsb, g, rtol=0, atol=1e-11)
    assert np.allclose(lin.inl_absolute_lsb, (g * ideal + o) / cfg.step_v, rtol=0, atol=1e-11)
    assert lin.gain_error_endpoint == pytest.approx(g, abs=1e-12) and lin.gain_error_bestfit == pytest.approx(g, abs=1e-12)
    assert lin.offset_endpoint_lsb == pytest.approx((g * ideal[0] + o) / cfg.step_v, abs=1e-11)


def test_parabolic_bow_endpoint_versus_best_fit_peak_inl():
    """INL_absolute = h * 4 x (1 - x) with x = k / (M - 1) (a bow with zero ends and peak h at mid-scale). Endpoint INL equals it (peak h).
    The least-squares line of a symmetric parabola is the mean level, so INL_bestfit = INL_abs - mean, peak max(|mean|, h - mean) which is
    < h for this bow (about 2h/3). Independent direct sums here; the transfer is built with transfer_from_inl."""
    cfg = adc.ADCConfig(7, 1.0)
    m = cfg.code_max - cfg.code_min
    h = 0.4
    x = np.arange(m) / (m - 1)
    bow = h * 4 * x * (1 - x)
    lin = nz.static_linearity(nz.transfer_from_inl(cfg, bow))
    assert np.allclose(lin.inl_absolute_lsb, bow, rtol=0, atol=1e-12)
    assert np.allclose(lin.inl_endpoint_lsb * lin.lsb_endpoint_v / cfg.step_v, bow, atol=1e-11)   # same up to the (unity) LSB ratio
    mean = bow.mean()
    assert lin.inl_bestfit_lsb.max() * lin.lsb_bestfit_v / cfg.step_v == pytest.approx(bow.max() - mean, abs=1e-6)
    assert mean == pytest.approx(2 * h / 3, rel=0.02)                    # discrete mean of 4 x (1 - x): 2/3 + O(1/M)
    assert float(np.max(np.abs(lin.inl_bestfit_lsb))) < float(np.max(np.abs(lin.inl_endpoint_lsb)))
    assert lin.peak_inl_endpoint_lsb == pytest.approx(h, rel=1e-3)


def test_random_dnl_statistics_inl_random_walk_and_seeding():
    """DNL_k ~ N(0, sigma^2) i.i.d.: sample std within K SE, SE = sigma / sqrt(2 (M - 1)) (derived); the absolute INL is the cumulative sum
    of the DNL (exact), with variance k sigma^2 (random walk): the end value within K sigma sqrt(M)."""
    cfg = adc.ADCConfig(12, 1.0)
    sigma = 0.05
    cur = nz.transfer_random_dnl(cfg, sigma, seed=99)
    lin = nz.static_linearity(cur)
    m = cur.n_transitions
    assert cur.notes["n_clipped"] == 0 and cur.notes["seed"] == 99
    assert abs(lin.dnl_absolute_lsb.std() / sigma - 1.0) < 5.0 / math.sqrt(2 * (m - 1))
    assert abs(lin.dnl_absolute_lsb.mean()) < 5.0 * sigma / math.sqrt(m - 1)
    assert np.allclose(lin.inl_absolute_lsb, np.concatenate(([0.0], np.cumsum(lin.dnl_absolute_lsb))), atol=1e-9)
    assert abs(lin.inl_absolute_lsb[-1]) < 5.0 * sigma * math.sqrt(m - 1)
    again = nz.transfer_random_dnl(cfg, sigma, seed=99)
    assert np.array_equal(cur.transitions_v, again.transitions_v)
    assert not np.array_equal(cur.transitions_v, nz.transfer_random_dnl(cfg, sigma, seed=100).transitions_v)


def test_random_dnl_clipping_at_minus_one_is_counted_as_missing_codes():
    cfg = adc.ADCConfig(8, 1.0)
    cur = nz.transfer_random_dnl(cfg, 0.8, seed=5)                # sigma 0.8 LSB: P(DNL < -1) = Q(1.25) ~ 0.1
    lin = nz.static_linearity(cur)
    assert cur.notes["n_clipped"] > 0
    assert lin.missing_codes.size == cur.notes["n_clipped"]


def test_transfer_refusals_name_the_parameter():
    cfg = adc.ADCConfig(6, 1.0)
    ideal = np.array(nz.ideal_transitions_v(cfg))
    bad = ideal.copy()
    bad[10], bad[11] = bad[11], bad[10]
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.transfer_from_transitions(cfg, bad)
    assert e.value.parameter == "transitions_v" and "non-monotonic" in str(e.value)
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.transfer_from_transitions(cfg, ideal[:-1])
    assert e.value.parameter == "transitions_v"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.transfer_from_dnl(cfg, np.full(cfg.code_max - cfg.code_min - 1, -1.2))
    assert e.value.parameter == "dnl_lsb"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.transfer_from_inl(cfg, -2.0 * np.arange(ideal.size))                  # INL slope -2 LSB per code: T decreases
    assert e.value.parameter == "transitions_v"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.transfer_random_dnl(cfg, 0.1, seed=None)
    assert e.value.parameter == "seed"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.ideal_transfer(adc.ADCConfig(24, 1.0))
    assert e.value.parameter == "config.n_bits"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.static_linearity(nz.ideal_transfer(adc.ADCConfig(1, 1.0)))
    assert e.value.parameter == "config.n_bits"
    other = adc.ADCConfig(6, 2.0)
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.convert(np.zeros(3), np.arange(3) / 1e3, cfg, nz.Impairments(transfer=nz.ideal_transfer(other)))
    assert e.value.parameter == "impairments.transfer"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.Impairments(transfer="ideal")
    assert e.value.parameter == "impairments.transfer"


def test_unipolar_and_bipolar_ideal_transitions_closed_form():
    for rng_kind, cmin in (("bipolar", -32), ("unipolar", 0)):
        cfg = adc.ADCConfig(6, 1.0, rng_kind)
        t = nz.ideal_transitions_v(cfg)
        assert t.size == 63 and cfg.code_min == cmin
        d = Fraction(cfg.step_v)
        assert all(Fraction(float(t[k - 1])) == (cmin + k - Fraction(1, 2)) * d for k in range(1, 64))
        assert not t.flags.writeable

