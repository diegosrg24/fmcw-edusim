"""Stage 7 - ADC conversion, increment 7.4: full scale, saturation margin, dynamic range, Gaussian clipping. SYNTHETIC.

Builds ONLY on fmcwsim.adc (7.1, frozen: ADCConfig, no_overload_range_v, quantize) and on Stage 6 outputs
(stage6.Stage6Result) read, never modified. Authorization: Stage 7 plan docs/reviews/7.0_stage7_plan.md, increment 7.4.
No hardware claim: every V_ref, N and range is an EXAMPLE; the laboratory ADC is UNKNOWN. Not in scope: jitter, aperture,
DNL / INL, offset, gain error, dither, ENOB, FFT / estimation / detection (Stage 8).

CONTENT.
* Voltage resolution: Delta = FS / 2^N (7.1), `voltage_resolution_v`, `min_bits_for_step`.
* Saturation margin / headroom from the Stage 6 DETERMINISTIC output samples (max, min over the finite samples), against
  the ACTUAL asymmetric no-overload range [L, U) = [(c_min - 1/2) Delta, (c_max + 1/2) Delta) of 7.1 (half-open, ties up:
  a sample equal to L is NOT saturated, a sample equal to U IS saturated). A deviation bound is added only where Stage 6
  provides one (routes 6.2a / 6.2b: deterministic.total_deviation_bound_v, finite part); otherwise the bounded fields are
  NaN with status "NOT_EVALUATED: deviation_bound_v ..." (the parameter is named). The peak is that of the SAMPLES
  handed over (including warm-up samples; masked / non-finite samples are excluded and counted); the continuous-time
  extremum between samples is NOT bounded here. The headroom (a ratio in dB) is the minimum over both sides and
  carries its own `headroom_side`, which can differ from `limiting_side` (the smaller margin in volts). EXACTNESS
  LIMIT: the limits are exact doubles only for V_ref a power of two (e.g. 1 V); otherwise they are the nearest doubles
  (7.1 F-04) and the nominal flag can disagree with adc.quantize within ~1 ulp of a limit (see SaturationMargin).
* Required / recommended V_ref for a given peak (EXAMPLE arithmetic; the limits scale linearly with V_ref).
* Dynamic range (MODEL): full-scale sine power (FS/2)^2 / 2 over the uniform quantization-error power Delta^2 / 12
  (= 1.5 * 4^N, 7.1), over the Stage 6 analog noise variance where it is provided (else NOT_EVALUATED, named), and over
  their sum under the additive-independence hypothesis. MODEL hypotheses: quantization error uniform on [-Delta/2, Delta/2],
  white, independent of the signal and of the analog noise; they FAIL for sigma << Delta, constant / commensurate inputs
  and under saturation (the 7.3 increment treats the validity limits). The full-scale sine of the formula slightly
  exceeds the no-overload range (bipolar: top Delta/2 saturates); `no_overload_sine_amplitude_v` and the matching
  dynamic range state the exact figure.
* Gaussian clipping probability, CLOSED FORM, GENERAL expression
      P = Phi((L - mu)/sigma) + 1 - Phi((U - mu)/sigma),   with the actual L, U of the quantizer,
  evaluated as 0.5 erfc((mu - L)/(sigma sqrt 2)) + 0.5 erfc((U - mu)/(sigma sqrt 2)) (both tails directly: no 1 - Phi
  cancellation, no underflow of a tail by subtraction); log10 P through scipy.special.erfcx (finite where P underflows
  a double). sigma = 0 (point mass at mu) is DEFINED with the quantizer semantics: P = 1 if mu < L or mu >= U else 0
  (discontinuous; the limit sigma -> 0+ at mu == U would give 1/2). The centred symmetric P(|x| > V) = erfc(V/(sigma
  sqrt 2)) is a SPECIAL CASE valid only for mu = 0 and L = -U: `centred_symmetric_clipping_probability` REFUSES any
  other case (naming mu_v / lower_v) and `clipping_probability` / `adc_clipping_probability` never call it. The 7.1
  limits are never symmetric (|L| - U = Delta for the bipolar range; unipolar L = -Delta/2), so the special case never
  describes an ADCConfig. Model hypothesis of every Gaussian statement: the input to the quantizer is a Gaussian random
  variable with the stated mean and standard deviation (Stage 6 white-source noise is Gaussian: PROJECT ASSUMPTION of
  6.4a / 6.4b; 1/f, phase noise and leakage-path noise are excluded there).
* Aliasing statement `nyquist_statement`: f_s >= 2 f_b,max alone guarantees only the DETERMINISTIC beat components at
  |f| <= f_b,max do not fold; it does not guarantee that noise, leakage, feedthrough, sum-frequency or other
  out-of-band content, or I/Q images are alias-free. Sampling does not change the variance of the samples (noise folded
  into the band is still in the samples), so the variances used here are those of the continuous process.

LITERATURE STATUS (docstring text only; build_stage7/lit/LITERATURE_STATUS.md; paraphrase and page numbers, no text copied).
Richards, 2nd ed., App. B.2.2, PDF pp. 848-849: (B.28) dynamic range of a two's-complement quantizer as a ratio of
representable magnitudes (2^(b-1), i.e. 6.02 b - 6.02 dB), (B.29) full scale equated to k sigma_s of a Gaussian input, (B.30)
the resulting input SNR and (B.31) the bit rule are CONFIRMED visually. They use 2^(b-1) Delta as full scale while the 7.1 module's
exact largest code is (2^(b-1) - 1) Delta (a one-LSB difference, stated here, not hidden). (B.32) is confirmed as printed but its
dB form has an unresolved 9.54 dB internal sign discrepancy (erratum or PDF-copy artefact UNKNOWN) and is NOT used. The closed-form
Gaussian saturation probability above is DERIVED here (not in Richards). Dynamic range in (B.28) is not an SFDR or ENOB measure.
Jankiraman PDF p. 218 (qualitative: the ADC range must cover the signal-strength variation) is CONFIRMED prose only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from scipy import special

from . import adc as _adc

LABEL = "SYNTHETIC"
NOT_EVALUATED = "NOT_EVALUATED"
SCOPE = ("full scale and dynamic range of the ideal quantizer (Stage 7.4): saturation margin / headroom from the Stage 6 "
         "deterministic output, required V_ref (EXAMPLE arithmetic), voltage resolution, MODEL dynamic range, closed-form "
         "Gaussian clipping probability with the actual asymmetric limits; no hardware claim, laboratory ADC UNKNOWN")
VALIDITY_NOTE = ("SYNTHETIC. Margins and headroom are exact arithmetic on the supplied samples against the 7.1 limits "
                 "(not a bound on the continuous-time signal between samples). Dynamic ranges are MODEL predictions "
                 "(uniform, signal-independent, white quantization error; additive independence from analog noise). "
                 "The Gaussian clipping probability is exact for a Gaussian input with the stated mean and sigma and "
                 "says nothing about non-Gaussian or non-stationary noise. No physical ADC is claimed; V_ref, N and f_s "
                 "are EXAMPLES.")
UNITS = MappingProxyType({"margin_v": "V", "headroom_db": "dB (20 log10 of an amplitude ratio)", "step_v": "V",
                          "limits_v": "V", "probability": "1 (dimensionless, in [0, 1])", "log10_probability": "1",
                          "dynamic_range_db": "dB (10 log10 of a power ratio)", "power_v2": "V^2", "v_ref_v": "V",
                          "max_v": "V", "min_v": "V", "peak_abs_v": "V", "deviation_bound_v": "V", "sigma_v": "V",
                          "expected_fraction": "1 (dimensionless, in [0, 1])",
                          "max_probability": "1 (dimensionless, in [0, 1])", "n_samples": "1 (count)",
                          "n_excluded": "1 (count)"})
KINDS = MappingProxyType({"margin_v": "deterministic_value (on the supplied samples)",
                          "margin_bounded_v": "bound (only with a Stage 6 deviation bound)",
                          "probability": "model_prediction (Gaussian input hypothesis; closed form)",
                          "dynamic_range_db": "model_prediction", "required_v_ref_v": "parameter (EXAMPLE arithmetic)",
                          "step_v": "deterministic_value",
                          "max_v": "deterministic_value (extreme of the supplied samples)",
                          "min_v": "deterministic_value (extreme of the supplied samples)",
                          "peak_abs_v": "deterministic_value (extreme of the supplied samples)",
                          "deviation_bound_v": "bound (Stage 6 total_deviation_bound_v, routes 6.2a / 6.2b only)",
                          "sigma_v": "model_input (square root of the Stage 6 time-averaged noise variance)",
                          "expected_fraction": "model_prediction (Gaussian input hypothesis; mean of per-sample P)",
                          "max_probability": "model_prediction (Gaussian input hypothesis)",
                          "n_samples": "deterministic_value (count of finite samples used)",
                          "n_excluded": "deterministic_value (count of masked / non-finite samples excluded)"})
SQRT2 = math.sqrt(2.0)
LN10 = math.log(10.0)


# ------------------------------------------------------------------------------------------------- validation
def _cfg(config):
    if not isinstance(config, _adc.ADCConfig):
        raise ValueError("config must be an adc.ADCConfig")
    return config


def _real(x, name, what):
    """float(x) of a real number (bool, str, Fraction, None, ... are refused; an int too large for a double is refused
    by name instead of raising OverflowError)."""
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be {what}, got {x!r}")
    try:
        return float(x)
    except OverflowError:
        raise ValueError(f"{name} must be {what}, got {x!r} (too large for a double)") from None


def _finite(x, name):
    v = _real(x, name, "a finite real number")
    if not math.isfinite(v):
        raise ValueError(f"{name} must be a finite real number, got {x!r}")
    return v


def _nonneg(x, name):
    v = _finite(x, name)
    if v < 0.0:
        raise ValueError(f"{name} must be >= 0, got {x!r}")
    return v


# ------------------------------------------------------------------------------------------------- resolution
def voltage_resolution_v(config) -> float:
    """Voltage resolution = 1 LSB, Delta = FS / 2^N (V), straight from 7.1 (EXAMPLE configuration, no hardware claim)."""
    return _cfg(config).step_v


def min_bits_for_step(target_step_v, v_ref_v, input_range="bipolar") -> int:
    """Smallest N in [1, MAX_BITS] with Delta = FS / 2^N <= target_step_v (EXAMPLE arithmetic). If even MAX_BITS does
    not reach the target the request is REFUSED naming target_step_v (no silent clamp)."""
    tgt = _finite(target_step_v, "target_step_v")
    if tgt <= 0.0:
        raise ValueError("target_step_v must be > 0")
    vref = _adc._pos(v_ref_v, "v_ref_v")                        # v_ref_v / input_range are validated ONCE, here, so a
    if not isinstance(input_range, str) or input_range not in _adc.RANGES:   # refusal below can only be about the target
        raise ValueError(f"input_range must be one of {_adc.RANGES}, got {input_range!r}")
    any_valid = False
    for n in range(1, _adc.MAX_BITS + 1):
        try:
            d = _adc.ADCConfig(n, vref, input_range).step_v
        except ValueError:                  # v_ref_v is valid; this N only leaves the numeric domain of 7.1
            continue
        any_valid = True
        if d <= tgt:
            return n
    if not any_valid:
        raise ValueError(f"v_ref_v = {v_ref_v!r} gives a full scale or step outside the numeric domain of 7.1 for "
                         f"every N in [1, {_adc.MAX_BITS}]")
    raise ValueError(f"target_step_v = {target_step_v!r} V is not reachable with v_ref_v = {v_ref_v!r} and at most "
                     f"{_adc.MAX_BITS} bits (or lies outside the numeric domain of 7.1)")


# ------------------------------------------------------------------------------------------------- saturation margin
@dataclass(frozen=True)
class SaturationMargin:
    """Margin of the deterministic extremes against the no-overload range [lower_limit_v, upper_limit_v) of 7.1.
    upper_margin_v = U - max_v, lower_margin_v = min_v - L, margin_v = the smaller (limiting_side: the side of the
    smaller ABSOLUTE margin in volts); no_overload_nominal: L <= min and max < U (a sample equal to U is saturated,
    equal to L is not). headroom_db is the MINIMUM over BOTH sides of 20 log10(limit / extreme) (a ratio; +inf for an
    extreme on the far side of 0; negative = overload) and headroom_side names the side that attains it ('upper',
    'lower', or 'none' when both are +inf). headroom_side can differ from limiting_side: the margin is an absolute
    distance in volts, the headroom a RATIO, and the 7.1 limits are asymmetric (|L| > U for bipolar), so the side
    nearest in volts need not be the side nearest as a ratio (e.g. N = 1, V_ref = 1 V, max 0.4 V, min -1.3 V:
    limiting_side 'upper', headroom_side 'lower'). Bounded fields (headroom_bounded_side likewise) use the extremes
    widened by deviation_bound_v (max + b, min - b); NaN / None with deviation_status 'NOT_EVALUATED:
    deviation_bound_v ...' where Stage 6 provides no bound.
    LIMITATION (float limits; verification F-06): the flags and margins compare the supplied floats with the doubles
    L and U, which equal (c_min - 1/2) Delta, (c_max + 1/2) Delta EXACTLY only when V_ref is a power of two (e.g. 1 V:
    the tests at the exact edges). For another V_ref the limits are the nearest doubles (7.1 F-04) and 7.1 decides the
    saturation per sample on the codes q = fl(x / Delta): the nominal flag can then disagree with
    adc.quantize(...).saturated only for an extreme within 1 eps |limit| (~1 ulp) of a limit (e.g. ADCConfig(8, 3.3)
    at nextafter(L, -inf): not saturated by quantize, no_overload_nominal False). Away from that sliver they agree.
    SYNTHETIC."""
    max_v: float
    min_v: float
    lower_limit_v: float
    upper_limit_v: float
    upper_margin_v: float
    lower_margin_v: float
    margin_v: float
    limiting_side: str
    no_overload_nominal: bool
    headroom_db: float
    headroom_side: str
    deviation_bound_v: float
    deviation_status: str
    upper_margin_bounded_v: float
    lower_margin_bounded_v: float
    margin_bounded_v: float
    headroom_bounded_db: float
    headroom_bounded_side: str
    no_overload_guaranteed: object
    n_samples: int = 0
    n_excluded: int = 0
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE


def _headroom(vmax, vmin, lo, hi):
    """(headroom_db, side): the minimum over both sides of 20 log10(limit / extreme) and the side attaining it
    ('upper' on a tie, 'none' when both sides are +inf)."""
    up = math.inf if vmax <= 0.0 else 20.0 * math.log10(hi / vmax)
    dn = math.inf if vmin >= 0.0 else 20.0 * math.log10(lo / vmin)
    if math.isinf(up) and math.isinf(dn):
        return math.inf, "none"
    return (up, "upper") if up <= dn else (dn, "lower")


def saturation_margin(config, max_v, min_v, deviation_bound_v=None, *, n_samples=0, n_excluded=0,
                      deviation_status=None) -> SaturationMargin:
    """Saturation margin and headroom of the extremes [min_v, max_v] (V) against the actual 7.1 range of config.
    deviation_bound_v: a CERTIFIED bound b >= 0 on |true - supplied| (Stage 6 total_deviation_bound_v) or None, in
    which case the bounded fields are NOT_EVALUATED (named parameter deviation_bound_v)."""
    c = _cfg(config)
    mx_, mn_ = _finite(max_v, "max_v"), _finite(min_v, "min_v")
    if mn_ > mx_:
        raise ValueError("min_v must be <= max_v")
    lo, hi = c.no_overload_range_v
    up, dn = hi - mx_, mn_ - lo
    side = "upper" if up <= dn else "lower"
    nom = bool(dn >= 0.0 and up > 0.0)
    if deviation_bound_v is None:
        b = math.nan
        status = deviation_status or ("NOT_EVALUATED: deviation_bound_v (no deviation bound supplied; only the nominal "
                                      "margin on the given samples is evaluated)")
        ub = lb = mb = hb = math.nan
        hbs = "NOT_EVALUATED"
        guar = None
    else:
        b = _nonneg(deviation_bound_v, "deviation_bound_v")
        status = deviation_status or "evaluated (certified deviation bound supplied)"
        ub, lb = hi - (mx_ + b), (mn_ - b) - lo
        mb = min(ub, lb)
        hb, hbs = _headroom(mx_ + b, mn_ - b, lo, hi)
        guar = bool(lb >= 0.0 and ub > 0.0)
    hn, hns = _headroom(mx_, mn_, lo, hi)
    return SaturationMargin(max_v=mx_, min_v=mn_, lower_limit_v=lo, upper_limit_v=hi, upper_margin_v=up,
                            lower_margin_v=dn, margin_v=min(up, dn), limiting_side=side, no_overload_nominal=nom,
                            headroom_db=hn, headroom_side=hns, deviation_bound_v=b, deviation_status=status,
                            upper_margin_bounded_v=ub, lower_margin_bounded_v=lb, margin_bounded_v=mb,
                            headroom_bounded_db=hb, headroom_bounded_side=hbs, no_overload_guaranteed=guar,
                            n_samples=int(n_samples), n_excluded=int(n_excluded))


@dataclass(frozen=True)
class Stage6Peak:
    """Extremes of the Stage 6 deterministic real output_v over its finite samples, and the deviation bound where the
    route provides one (max of the finite total_deviation_bound_v over the same samples). SYNTHETIC."""
    max_v: float
    min_v: float
    peak_abs_v: float
    n_samples: int
    n_excluded: int
    deviation_bound_v: object
    deviation_status: str
    route: str
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    label: str = LABEL
    validity_note: str = VALIDITY_NOTE


def stage6_peak(result) -> Stage6Peak:
    """Peak of a stage6.Stage6Result real output. I/Q results (output_v None) are REFUSED naming output_v: take the
    extremes of deterministic.i / .q with `samples_peak`. The deviation bound exists for routes 6.2a / 6.2b
    (deterministic.total_deviation_bound_v, finite over every used sample, else NOT_EVALUATED); the 6.3 routes and the
    respiration equivalent input give no bound relative to the full v_IF here: NOT_EVALUATED, deviation_bound_v."""
    from . import stage6 as _s6
    if not isinstance(result, _s6.Stage6Result):
        raise ValueError("result must be a stage6.Stage6Result")
    if result.output_v is None:
        raise ValueError("output_v is None (I/Q route): the real peak of a channel is not defined; use samples_peak on "
                         "deterministic.i / deterministic.q")
    y = np.asarray(result.output_v, dtype=float)
    fin = np.isfinite(y)
    if not fin.any():
        raise ValueError("output_v has no finite sample (all masked): no peak")
    rt = str(result.route["deterministic"])
    bound, status = None, f"NOT_EVALUATED: deviation_bound_v (route '{rt}' provides no deviation bound relative to v_IF)"
    if rt in (_s6.ROUTE_62A, _s6.ROUTE_62B):
        tdb = np.asarray(result.deterministic.total_deviation_bound_v, dtype=float)
        if tdb.shape == y.shape and np.all(np.isfinite(tdb[fin])):
            bound = float(np.max(tdb[fin]))
            status = f"evaluated (route '{rt}': max finite total_deviation_bound_v over the used samples)"
        else:
            status = (f"NOT_EVALUATED: deviation_bound_v (route '{rt}' reports a non-finite or mismatched "
                      "total_deviation_bound_v on the used samples)")
    return Stage6Peak(float(y[fin].max()), float(y[fin].min()), float(np.abs(y[fin]).max()), int(fin.sum()),
                      int((~fin).sum()), bound, status, rt)


def samples_peak(x_v) -> Stage6Peak:
    """Extremes of any real sample array (e.g. one I or Q channel), no deviation bound (NOT_EVALUATED)."""
    x = np.asarray(x_v, dtype=float)
    fin = np.isfinite(x)
    if not fin.any():
        raise ValueError("x_v has no finite sample")
    return Stage6Peak(float(x[fin].max()), float(x[fin].min()), float(np.abs(x[fin]).max()), int(fin.sum()),
                      int((~fin).sum()), None, "NOT_EVALUATED: deviation_bound_v (plain samples carry none)", "samples")


def saturation_margin_from_peak(config, peak: Stage6Peak) -> SaturationMargin:
    """saturation_margin from a Stage6Peak (extremes, counts, deviation bound and its status)."""
    return saturation_margin(config, peak.max_v, peak.min_v, peak.deviation_bound_v, n_samples=peak.n_samples,
                             n_excluded=peak.n_excluded, deviation_status=peak.deviation_status)


def saturation_margin_stage6(config, result) -> SaturationMargin:
    """Saturation margin of a Stage 6 real output against the quantizer `config` (see stage6_peak)."""
    return saturation_margin_from_peak(config, stage6_peak(result))


def sine_onset_amplitude_v(config, offset_v=0.0) -> float:
    """Amplitude A (V, peak) at which a sine A sin(.) + offset_v first reaches the no-overload limits of 7.1:
    min(U - offset_v, offset_v - L). For A >= this value the sine peak is saturated (upper: v >= U saturates; the
    lower limit L itself is still inside), A < it never saturates. Equals the 7.1 no-overload range edge. A value
    <= 0 means the offset itself lies on or outside the range (already saturated at A = 0 for offset >= U)."""
    lo, hi = _cfg(config).no_overload_range_v
    off = _finite(offset_v, "offset_v")
    return min(hi - off, off - lo)


def nominal_centre_v(config) -> float:
    """Centre of the nominal range used by the 7.1 full-scale sine: 0 (bipolar), V_ref / 2 (unipolar)."""
    c = _cfg(config)
    return 0.0 if c.input_range == "bipolar" else 0.5 * c.v_ref_v


def no_overload_sine_amplitude_v(config) -> float:
    """Largest sine amplitude about nominal_centre_v that does not saturate (supremum): sine_onset_amplitude_v."""
    return sine_onset_amplitude_v(config, nominal_centre_v(config))


# ------------------------------------------------------------------------------------------------- required V_ref
@dataclass(frozen=True)
class VRefRecommendation:
    """required_v_ref_v: infimum of V_ref (V) for which the (widened) extremes lie in [L, U) (EXAMPLE arithmetic; at
    exactly this value the upper side is on the saturation boundary and saturates, ties up). recommended_v_ref_v =
    required * 10^(headroom_db / 20). SYNTHETIC; no hardware claim."""
    n_bits: int
    input_range: str
    max_v: float
    min_v: float
    deviation_bound_v: float
    headroom_db: float
    required_v_ref_v: float
    recommended_v_ref_v: float
    limiting_side: str
    step_v_at_recommended: float
    note: str = ("EXAMPLE arithmetic: V_ref is a design parameter chosen here, not a statement about any laboratory ADC; "
                 "at headroom_db = 0 the upper limit coincides with the saturating extreme")
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    label: str = LABEL
    validity_note: str = VALIDITY_NOTE


def required_v_ref(n_bits, input_range, max_v, min_v, deviation_bound_v=None, headroom_db=0.0) -> VRefRecommendation:
    """Minimum V_ref such that [min_v - b, max_v + b] lies inside the 7.1 range [L, U) of an N-bit quantizer, and the
    recommended V_ref with an extra headroom_db >= 0. The limits are linear in V_ref (L = l1 V_ref, U = u1 V_ref with
    (l1, u1) the limits at V_ref = 1), so V_ref >= (max + b) / u1 and V_ref >= (min - b) / l1. A signal with no
    non-zero extreme (max + b <= 0 and min - b >= 0) is REFUSED naming max_v / min_v. deviation_bound_v None means 0
    (nominal samples only)."""
    n = _adc._bits(n_bits)
    mx_, mn_ = _finite(max_v, "max_v"), _finite(min_v, "min_v")
    if mn_ > mx_:
        raise ValueError("min_v must be <= max_v")
    b = 0.0 if deviation_bound_v is None else _nonneg(deviation_bound_v, "deviation_bound_v")
    h = _nonneg(headroom_db, "headroom_db")
    l1, u1 = _adc.ADCConfig(n, 1.0, input_range).no_overload_range_v
    hi_e, lo_e = mx_ + b, mn_ - b
    need_u = hi_e / u1 if hi_e > 0.0 else 0.0
    need_l = lo_e / l1 if lo_e < 0.0 else 0.0
    req = max(need_u, need_l)
    if not req > 0.0:
        raise ValueError("max_v / min_v: the widened extremes have no positive upper extreme and no negative lower "
                         "extreme (nothing to scale V_ref to)")
    try:
        rec = req * 10.0 ** (h / 20.0)
    except OverflowError:       # 10^(h/20) leaves the double range for h above ~6170 dB
        raise ValueError(f"headroom_db = {headroom_db!r} dB is too large: the factor 10^(headroom_db / 20) overflows a "
                         "double") from None
    side = "upper" if need_u >= need_l else "lower"
    try:
        step = _adc.ADCConfig(n, rec, input_range).step_v
    except ValueError as exc:   # a V_ref outside the 7.1 numeric domain (or inf): name what the caller chose
        raise ValueError(f"headroom_db / max_v / min_v / deviation_bound_v: the required V_ref = {req!r} V or the "
                         f"recommended V_ref = {rec!r} V (headroom_db = {headroom_db!r} dB) is outside the numeric "
                         f"domain of 7.1: {exc}") from None
    return VRefRecommendation(n, input_range, mx_, mn_, b, h, req, rec, side, step)


# ------------------------------------------------------------------------------------------------- dynamic range
@dataclass(frozen=True)
class DynamicRange:
    """MODEL dynamic ranges (dB = 10 log10 of power ratios). full_scale_sine_power_v2 = (FS/2)^2 / 2;
    quantization_floor_v2 = Delta^2 / 12 (uniform error); vs_quantization_db = 1.5 4^N in dB (= adc
    full_scale_sine_sqnr_db). vs_analog_db: over sigma^2 of the analog noise; vs_total_db: over sigma^2 + Delta^2/12
    (additive independence); both NaN with status NOT_EVALUATED where no analog variance is given.
    no_overload_* use the largest non-saturating sine amplitude (exact figure). SYNTHETIC; MODEL; no ADC claim."""
    n_bits: int
    input_range: str
    full_scale_v: float
    step_v: float
    full_scale_sine_power_v2: float
    quantization_floor_v2: float
    vs_quantization_db: float
    no_overload_amplitude_v: float
    no_overload_vs_quantization_db: float
    analog_variance_v2: float
    analog_status: str
    vs_analog_db: float
    vs_total_db: float
    hypotheses: str = ("quantization error uniform on [-Delta/2, Delta/2], white, independent of the signal and of the "
                       "analog noise; sine spans many LSB; fails for sigma << Delta, constant / commensurate inputs and "
                       "under saturation")
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    label: str = LABEL
    validity_note: str = VALIDITY_NOTE


def dynamic_range(config, analog_variance_v2=None) -> DynamicRange:
    """MODEL dynamic range of config (see DynamicRange). analog_variance_v2: Stage 6 analog noise variance sigma^2 (V^2)
    at the quantizer input (e.g. result.noise.total_variance_v2) or None / NaN (Python float or numpy floating) ->
    NOT_EVALUATED, named analog_variance_v2; sigma^2 = 0 is REFUSED (infinite ratio is not a result) and so is a variance
    so small that the power ratio P_s / sigma^2 overflows a double (e.g. 1e-320: +inf dB is not a result either)."""
    c = _cfg(config)
    d = c.step_v
    amp = c.full_scale_v / 2.0
    ps = amp * amp / 2.0
    pq = d * d / 12.0
    a_no = no_overload_sine_amplitude_v(c)
    if analog_variance_v2 is None or (isinstance(analog_variance_v2, (float, np.floating))
                                      and math.isnan(float(analog_variance_v2))):
        sig2, st, va, vt = math.nan, f"{NOT_EVALUATED}: analog_variance_v2 (no analog noise variance provided)", math.nan, math.nan
    else:
        sig2 = _finite(analog_variance_v2, "analog_variance_v2")
        if sig2 <= 0.0:
            raise ValueError("analog_variance_v2 must be > 0")
        if not math.isfinite(ps / sig2):
            raise ValueError(f"analog_variance_v2 = {analog_variance_v2!r} V^2 is too small: the power ratio "
                             f"P_s / sigma^2 is not a finite number")
        st = "evaluated"
        va = 10.0 * math.log10(ps / sig2)
        vt = 10.0 * math.log10(ps / (sig2 + pq))
    return DynamicRange(c.n_bits, c.input_range, c.full_scale_v, d, ps, pq, 10.0 * math.log10(ps / pq), a_no,
                        10.0 * math.log10((a_no * a_no / 2.0) / pq), sig2, st, va, vt)


def stage6_analog_variance_v2(result):
    """sigma^2 (V^2) of the Stage 6 noise at the chain output (result.noise.total_variance_v2, time-averaged steady
    state) or None when no noise block was evaluated / the total is NOT EVALUATED (NaN)."""
    from . import stage6 as _s6
    if not isinstance(result, _s6.Stage6Result):
        raise ValueError("result must be a stage6.Stage6Result")
    nz = result.noise
    if nz is None:
        return None
    v = float(nz.total_variance_v2)
    return v if math.isfinite(v) else None


# ------------------------------------------------------------------------------------------------- Gaussian clipping
@dataclass(frozen=True)
class ClippingProbability:
    """P(x < L) + P(x >= U) for x ~ N(mu, sigma^2). lower_tail / upper_tail separately; log10_probability finite where
    probability underflows; formula 'general' or 'centred_symmetric'; degenerate True for sigma = 0. SYNTHETIC; MODEL
    (Gaussian input hypothesis)."""
    probability: float
    lower_tail: float
    upper_tail: float
    log10_probability: float
    mu_v: float
    sigma_v: float
    lower_v: float
    upper_v: float
    formula: str
    degenerate: bool
    units: MappingProxyType = UNITS
    label: str = LABEL
    validity_note: str = VALIDITY_NOTE


def _log_half_erfc(z):
    """ln(0.5 erfc(z)) for real or +-inf z without overflow of exp(z^2): erfcx for z > 0, erfc otherwise."""
    z = np.asarray(z, dtype=float)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        pos = np.log(0.5) + np.log(special.erfcx(np.where(z > 0, z, 0.0))) - np.where(z > 0, z, 0.0) ** 2
        neg = np.log(0.5 * special.erfc(np.where(z > 0, 0.0, z)))
        pos = np.where(np.isposinf(z), -np.inf, pos)
    return np.where(z > 0, pos, neg)


def _limits(lower_v, upper_v):
    """(L, U) as floats: real numbers (int / float / numpy; NOT bool, str, Fraction, None), +-inf allowed, NaN refused,
    L < U. Every refusal names lower_v / upper_v."""
    lo = _real(lower_v, "lower_v", "a real number or +-inf (lower_v < upper_v required)")
    hi = _real(upper_v, "upper_v", "a real number or +-inf (lower_v < upper_v required)")
    if math.isnan(lo) or math.isnan(hi) or not lo < hi:
        raise ValueError(f"lower_v < upper_v required (either may be +-inf), got {lower_v!r}, {upper_v!r}")
    return lo, hi


def clipping_probability(mu_v, sigma_v, lower_v, upper_v) -> ClippingProbability:
    """GENERAL closed form P = Phi((L - mu)/sigma) + 1 - Phi((U - mu)/sigma) for x ~ N(mu, sigma^2), saturating when
    x < L or x >= U (the quantizer's half-open range; the ties have probability 0 for sigma > 0). Evaluated as
    0.5 erfc((mu - L)/(sigma sqrt 2)) + 0.5 erfc((U - mu)/(sigma sqrt 2)) (each tail directly). sigma = 0 is the point
    mass at mu: P = 1 if mu < L or mu >= U else 0. mu, sigma finite (sigma >= 0); L < U, either may be infinite."""
    mu = _finite(mu_v, "mu_v")
    sg = _nonneg(sigma_v, "sigma_v")
    lo, hi = _limits(lower_v, upper_v)
    if sg == 0.0:
        lt, ut = float(mu < lo), float(mu >= hi)
        p = lt + ut
        return ClippingProbability(p, lt, ut, 0.0 if p > 0 else -math.inf, mu, sg, lo, hi, "general", True)
    with np.errstate(over="ignore", invalid="ignore"):
        zl = (mu - lo) / sg / SQRT2
        zu = (hi - mu) / sg / SQRT2
    lt = float(0.5 * special.erfc(zl))
    ut = float(0.5 * special.erfc(zu))
    p = min(1.0, lt + ut)
    lg = float(np.logaddexp(_log_half_erfc(zl), _log_half_erfc(zu))) / LN10
    return ClippingProbability(p, lt, ut, min(0.0, lg), mu, sg, lo, hi, "general", False)


def adc_clipping_probability(config, mu_v, sigma_v) -> ClippingProbability:
    """Gaussian clipping probability of the 7.1 quantizer: the GENERAL expression with the ACTUAL limits
    config.no_overload_range_v (asymmetric, half-open), any mean mu_v (offset allowed). Never the centred special case."""
    lo, hi = _cfg(config).no_overload_range_v
    return clipping_probability(mu_v, sigma_v, lo, hi)


def centred_symmetric_clipping_probability(sigma_v, *, mu_v=0.0, lower_v, upper_v) -> ClippingProbability:
    """SPECIAL CASE P(|x| > V) = erfc(V / (sigma sqrt 2)) with V = upper_v. Valid ONLY for zero mean and a symmetric
    range: REFUSED (ValueError naming mu_v / lower_v) when mu_v != 0 or lower_v != -upper_v. An ADCConfig range is
    never symmetric (see module docstring); use adc_clipping_probability. sigma = 0 gives 0 (|0| > V never)."""
    if _finite(mu_v, "mu_v") != 0.0:
        raise ValueError("mu_v != 0: the centred symmetric expression applies only to zero-mean noise; use "
                         "clipping_probability (general Phi((L-mu)/sigma) + 1 - Phi((U-mu)/sigma))")
    sg = _nonneg(sigma_v, "sigma_v")
    lo, hi = _limits(lower_v, upper_v)
    if lo != -hi:
        raise ValueError("lower_v != -upper_v: the centred symmetric expression applies only to a symmetric range; use "
                         "clipping_probability with the actual limits")
    if not (math.isfinite(hi) and hi > 0.0):
        raise ValueError("upper_v must be a finite value > 0 for the centred symmetric expression")
    if sg == 0.0:
        return ClippingProbability(0.0, 0.0, 0.0, -math.inf, 0.0, 0.0, lo, hi, "centred_symmetric", True)
    z = hi / sg / SQRT2
    p = float(special.erfc(z))
    lg = float(_log_half_erfc(z)) / LN10 + math.log10(2.0)
    return ClippingProbability(p, p / 2.0, p / 2.0, min(0.0, lg), 0.0, sg, lo, hi, "centred_symmetric", False)


@dataclass(frozen=True)
class Stage6Clipping:
    """Per-sample Gaussian clipping probability of a Stage 6 real output with the Stage 6 noise sigma: mean_v = the
    deterministic samples, sigma_v = sqrt(time-averaged output variance). expected_fraction = mean of the per-sample
    probabilities (exact by linearity of expectation; Gaussian hypothesis); max_probability over the samples."""
    probabilities: np.ndarray
    expected_fraction: float
    max_probability: float
    sigma_v: float
    n_samples: int
    note: str
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    label: str = LABEL
    validity_note: str = VALIDITY_NOTE


def clipping_probability_stage6(config, result) -> Stage6Clipping:
    """Per-sample Gaussian clipping probability of result.output_v (finite samples) against the 7.1 limits of config,
    with sigma^2 = result.noise.total_variance_v2 (NOT_EVALUATED -> REFUSED naming noise). Hypotheses: additive Gaussian,
    zero-mean noise at the chain output, stationary variance (time-averaged steady state, 6.4a), independent of the
    deterministic part."""
    sig2 = stage6_analog_variance_v2(result)
    if sig2 is None:
        raise ValueError("noise: the Stage 6 result has no evaluated analog noise variance (NOT_EVALUATED); the Gaussian "
                         "clipping probability needs sigma")
    stage6_peak(result)         # refuses an I/Q result (output_v None) and an all-masked output by name
    y = np.asarray(result.output_v, dtype=float)
    y = y[np.isfinite(y)]
    sg = math.sqrt(sig2)
    lo, hi = _cfg(config).no_overload_range_v
    p = np.array([clipping_probability(float(m), sg, lo, hi).probability for m in y])
    return Stage6Clipping(p, float(p.mean()), float(p.max()), sg, int(y.size),
                          "Gaussian zero-mean additive noise, stationary sigma (6.4a time average), MODEL")


# ------------------------------------------------------------------------------------------------- aliasing statement
def nyquist_statement(fs_hz, fb_max_hz) -> MappingProxyType:
    """What f_s >= 2 f_b,max does and does not guarantee (fs_hz, fb_max_hz in Hz, finite > 0)."""
    fs, fb = _finite(fs_hz, "fs_hz"), _finite(fb_max_hz, "fb_max_hz")
    if fs <= 0.0 or fb <= 0.0:
        raise ValueError("fs_hz and fb_max_hz must be > 0")
    ok = fs >= 2.0 * fb
    return MappingProxyType({
        "fs_ge_2_fb_max": bool(ok),
        "guaranteed": ("deterministic beat components at |f| <= f_b,max are not folded" if ok else
                       "nothing: f_s < 2 f_b,max, the deterministic beat components above f_s/2 fold"),
        "not_guaranteed": ("noise (white or coloured above f_s/2), LO / RF feedthrough, leakage and sum-frequency "
                           "content, transition beats, any other out-of-band component, and I/Q image components are NOT "
                           "shown alias-free by this condition; use the Stage 6 alias table / noise fold fraction"),
        "variance_note": "sampling does not change the variance of the samples: folded noise remains in sigma^2",
        "label": LABEL,
        "units": "fs_hz, fb_max_hz in Hz",
        "kind": "deterministic_value (the inequality) + qualitative statement; no hardware claim",
        "validity_note": ("SYNTHETIC. A statement about the sampling condition f_s >= 2 f_b,max only; f_s and f_b,max "
                          "are EXAMPLES and the laboratory ADC is UNKNOWN."),
    })
