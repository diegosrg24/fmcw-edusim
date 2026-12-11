"""Stage 7 - ADC conversion, increment 7.1: ideal uniform quantizer (voltage -> code -> level). SYNTHETIC.

Authorization: researcher brief "Begin Stage 7: ADC", 2026-11-26 (docs/DECISIONS.md). Roadmap: docs/ROADMAP.md
Stage 7 (sampling and aliasing against the Stage 6 output; quantization, SQNR ~ 6.02 N + 1.76 dB for a full-scale
sine, resolution; voltage reference and full scale, input range, quantization noise). This increment is the IDEAL
quantizer only; sampling is reused unchanged from Stage 6 (if_aaf.ideal_sample, ideal instantaneous sampler) and
from any Stage 6 output already evaluated at the sample instants.

SOURCE. Richards, Fundamentals of Radar Signal Processing, 2nd ed., Appendix B.2.2 "Quantization", PDF pp. 846-847
(text read 2026-11-26): the quantized value is the step size Delta times the binary number output by the quantizer;
two's complement encoding represents -2^(b-1) Delta ... (2^(b-1) - 1) Delta; with rounding the error lies in
+- Delta/2 and is commonly MODELLED as uniform, uncorrelated from sample to sample and independent of the signal.
LITERATURE STATUS (updated 2026-11-27; docstring text only, see build_stage7/lit/LITERATURE_STATUS.md). The equations of
PDF pp. 847-849 are raster images absent from the text layer; they were READ VISUALLY afterwards. sigma_q^2 = Delta^2/12
(p. 847, unnumbered), (B.27), Fig. B.6, (B.28), (B.29), (B.30) and (B.31) are CONFIRMED visually (paraphrase only here).
(B.32) is confirmed AS PRINTED but its dB form carries an internal sign discrepancy: the printed constant is -4.77 while the
ratio on the line before it gives +4.77 (a 9.54 dB difference); whether this is an erratum of the book or an artefact of
this PDF copy is UNKNOWN; the code never uses the printed constant, only the derived +4.77 form.
Delta^2/12 below is DERIVED here (variance of a uniform variable on [-Delta/2, Delta/2]); the
full-scale-sine SQNR 10 log10(1.5 * 4^N) = 6.0206 N + 1.7609 dB is DERIVED from it with P_s = A^2/2, A = 2^(N-1)
Delta. Both are MODEL predictions (uniform-error assumption), never measured ADC performance.

CONVENTIONS (binding for Stage 7).
* Units: volts (V) for inputs, levels, errors and V_ref; V^2 for powers; dB = 10 log10 of a power ratio.
* Input range "bipolar": full scale FS = 2 V_ref, nominal range [-V_ref, +V_ref); codes are two's complement
  integers c in [-2^(N-1), 2^(N-1) - 1] (Richards B.2.2). "unipolar": FS = V_ref, range [0, V_ref); straight binary
  codes c in [0, 2^N - 1]. Step (1 LSB) Delta = FS / 2^N in both.
* Quantization: MID-TREAD rounding, c = floor(v / Delta + 1/2) (ties round UP toward +inf), then saturation
  (clipping) to [c_min, c_max]. Reconstructed level v_q = c * Delta (Richards: value = Delta times the code).
  Quantization error e = v_q - v.
* No-overload range: [ (c_min - 1/2) Delta, (c_max + 1/2) Delta ). Inside it |e| <= Delta/2 EXACTLY (to rounding of
  v / Delta). Outside it the sample is SATURATED (flagged per sample) and |e| > Delta/2 in general. For the bipolar
  range this is [-V_ref - Delta/2, V_ref - Delta/2): the most positive level is V_ref - Delta.
* Numerical discretization: q = v / Delta is one floating-point division; the rounding is then done exactly
  (c = floor(q) + [q - floor(q) >= 1/2], no rounding of q + 1/2). With V_ref a power of two q is exact and every
  decision level (c + 1/2) Delta is honoured to the last bit; otherwise an input within ~1 ulp of a decision level
  may fall on either side.

WHAT IT IS NOT. No sampling-clock jitter, aperture, DNL / INL, offset or gain error, dither, ENOB, thermal ADC
noise, digital filtering or decimation (later Stage 7 increments or not planned); no FFT or estimation (Stage 8);
no laboratory ADC (its V_ref, N, range and coding are UNKNOWN; every value here is an EXAMPLE). The Stage 6 analog
anti-alias model (if_aaf) is reused, never re-implemented: aliasing happens at the sampler, before this quantizer.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import if_aaf as _aaf

LABEL = "SYNTHETIC"
MAX_BITS = 30          # codes and 2^N stay exact in int64 / float64; a modelling bound, not a hardware statement
RANGES = ("bipolar", "unipolar")
STEP_MIN_V = 1e-150        # Delta^2 / 12 stays a normal double (numeric domain, not hardware)
FULL_SCALE_MAX_V = 1e150   # A^2 / 2 of a full-scale sine stays finite (numeric domain, not hardware)
CODINGS = MappingProxyType({"bipolar": "twos_complement", "unipolar": "straight_binary"})
SCOPE = ("ideal uniform quantizer (Stage 7.1): mid-tread rounding, saturation, two's complement (bipolar) or "
         "straight binary (unipolar) codes; no jitter, aperture, DNL/INL or ADC noise; laboratory ADC UNKNOWN")
VALIDITY_NOTE = ("SYNTHETIC. Ideal quantizer: |e| <= Delta/2 inside the no-overload range is EXACT (to rounding of "
                 "v/Delta); the uniform-error power Delta^2/12 and the full-scale-sine SQNR 6.02 N + 1.76 dB are "
                 "MODEL predictions (uniform, signal-independent error; Richards App. B.2.2 'commonly assumed'), "
                 "accurate only when the input spans many LSB and is not synchronised with the sampling; they fail "
                 "for constant, very small or periodic-commensurate inputs and under saturation. No physical ADC "
                 "performance is claimed; every V_ref, N and range is an EXAMPLE.")
UNITS = MappingProxyType({"x_v": "V", "level_v": "V", "error_v": "V", "codes": "1 (integer code)",
                          "step_v": "V", "v_ref_v": "V", "full_scale_v": "V", "noise_power_v2": "V^2",
                          "sqnr_db": "dB (10 log10 of a power ratio)", "t_s": "s"})
KINDS = MappingProxyType({"codes": "deterministic_value", "level_v": "deterministic_value",
                          "error_v": "deterministic_value", "saturated": "deterministic_value",
                          "uniform_noise_power_v2": "model_prediction", "full_scale_sine_sqnr_db": "model_prediction",
                          "measured_sqnr_db": "estimate (finite record, SYNTHETIC input)"})
CONVENTIONS = MappingProxyType({
    "quantization": "mid-tread rounding c = floor(v/Delta + 1/2), ties up; then clip to [c_min, c_max]",
    "level": "v_q = c * Delta",
    "error": "e = v_q - v",
    "bipolar": "FS = 2 V_ref, codes two's complement [-2^(N-1), 2^(N-1) - 1]",
    "unipolar": "FS = V_ref, codes straight binary [0, 2^N - 1]",
    "step": "Delta = FS / 2^N (1 LSB)",
    "no_overload_range": "[(c_min - 1/2) Delta, (c_max + 1/2) Delta)",
})


def _bits(n_bits):
    if isinstance(n_bits, bool) or not isinstance(n_bits, (int, np.integer)) or not 1 <= int(n_bits) <= MAX_BITS:
        raise ValueError(f"n_bits must be an integer in [1, {MAX_BITS}], got {n_bits!r}")
    return int(n_bits)


def _pos(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number > 0, got {x!r}")
    v = float(x)
    if not (math.isfinite(v) and v > 0.0):
        raise ValueError(f"{name} must be a finite real number > 0, got {x!r}")
    return v


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class ADCConfig:
    """Ideal quantizer parameters (EXAMPLE values only). n_bits N in [1, 30]; v_ref_v > 0 (V); input_range
    'bipolar' (FS = 2 V_ref, two's complement) or 'unipolar' (FS = V_ref, straight binary)."""
    n_bits: int
    v_ref_v: float
    input_range: str = "bipolar"

    def __post_init__(self):
        object.__setattr__(self, "n_bits", _bits(self.n_bits))
        object.__setattr__(self, "v_ref_v", _pos(self.v_ref_v, "v_ref_v"))
        if self.input_range not in RANGES:
            raise ValueError(f"input_range must be one of {RANGES}, got {self.input_range!r}")
        # verification F-01: a full scale that overflows, or a step whose square (the Delta^2/12 power) underflows,
        # would give NaN / zero levels, a zero noise power or codes outside int64 silently: such a V_ref is outside
        # the modelled numeric domain [STEP_MIN_V, FULL_SCALE_MAX_V] (numerical bound, not a hardware statement)
        if not (self.full_scale_v <= FULL_SCALE_MAX_V and self.step_v >= STEP_MIN_V):
            raise ValueError(f"v_ref_v = {self.v_ref_v!r} with n_bits = {self.n_bits} gives a full scale or step "
                             f"outside the numeric domain of the normal double range (full scale <= "
                             f"{FULL_SCALE_MAX_V:g} V, step >= {STEP_MIN_V:g} V)")

    @property
    def full_scale_v(self) -> float:
        return 2.0 * self.v_ref_v if self.input_range == "bipolar" else self.v_ref_v

    @property
    def step_v(self) -> float:
        """1 LSB, Delta = FS / 2^N (exact power-of-two scaling of FS)."""
        return math.ldexp(self.full_scale_v, -self.n_bits)

    @property
    def code_min(self) -> int:
        return -(1 << (self.n_bits - 1)) if self.input_range == "bipolar" else 0

    @property
    def code_max(self) -> int:
        return (1 << (self.n_bits - 1)) - 1 if self.input_range == "bipolar" else (1 << self.n_bits) - 1

    @property
    def coding(self) -> str:
        return CODINGS[self.input_range]

    @property
    def no_overload_range_v(self) -> tuple:
        """[(c_min - 1/2) Delta, (c_max + 1/2) Delta): inside it |e| <= Delta/2 (half-open, ties round up). The two
        limits are the nearest doubles of the exact values when V_ref is not a power of two (verification F-04); the
        per-sample saturation flag is decided on the codes, not on these floats."""
        d = self.step_v
        return ((self.code_min - 0.5) * d, (self.code_max + 0.5) * d)


@dataclass(frozen=True)
class ADCOutput:
    """Ideal quantizer output for real input samples x_v (V). codes (int64), level_v = codes * Delta, error_v =
    level_v - x_v, saturated (bool per sample: outside the no-overload range), t_s (s) when the input carried sample
    instants (else None). SYNTHETIC."""
    config: ADCConfig
    x_v: np.ndarray
    codes: np.ndarray
    level_v: np.ndarray
    error_v: np.ndarray
    saturated: np.ndarray
    t_s: object = None
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE

    @property
    def n_saturated(self) -> int:
        return int(np.count_nonzero(self.saturated))


def _as_config(config):
    if not isinstance(config, ADCConfig):
        raise ValueError("config must be an adc.ADCConfig")
    return config


def quantize(x_v, config: ADCConfig, t_s=None) -> ADCOutput:
    """Ideal mid-tread quantization with saturation of real, finite input samples x_v (V, any shape). t_s: optional
    sample instants (s) of the same shape, carried through unchanged. Complex input is refused (an I/Q pair is two
    real channels: quantize i and q separately). SYNTHETIC."""
    c = _as_config(config)
    x = np.asarray(x_v)
    if np.iscomplexobj(x) or x.dtype == bool or not np.issubdtype(x.dtype, np.number):
        raise ValueError("x_v must be real numeric samples (V); quantize the I and Q channels separately")
    x = np.asarray(x, dtype=float)
    if x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("x_v must be a non-empty array of finite samples (V)")
    t = None
    if t_s is not None:
        t = np.asarray(t_s, dtype=float)
        if t.shape != x.shape or not np.all(np.isfinite(t)):
            raise ValueError("t_s must be finite and of the same shape as x_v")
        t = _ro(t)
    d = c.step_v
    with np.errstate(over="ignore", invalid="ignore"):   # F-05: huge inputs saturate; codes are clipped below
        q = x / d                               # exact when V_ref is a power of two (Delta = 2^k)
        fl = np.floor(q)
        raw = fl + ((q - fl) >= 0.5)            # floor(q + 1/2) without the rounding of the addition q + 1/2
    lo, hi = float(c.code_min), float(c.code_max)
    sat = (raw < lo) | (raw > hi)
    codes = np.clip(raw, lo, hi).astype(np.int64)
    level = codes.astype(float) * d
    return ADCOutput(c, _ro(x), _ro(codes), _ro(level), _ro(level - x), _ro(sat), t)


def quantize_sequence(seq, config: ADCConfig) -> ADCOutput:
    """Quantize the ideal samples of a Stage 6 if_aaf.SampledSequence (if_aaf.ideal_sample), keeping its sample
    instants. The sampler, its aliasing and the analog anti-alias chain before it are Stage 6 (unchanged)."""
    if not isinstance(seq, _aaf.SampledSequence):
        raise ValueError("seq must be an if_aaf.SampledSequence (Stage 6 ideal sampler output)")
    return quantize(seq.x, config, t_s=seq.t_s)


def quantize_stage6_output(result, config: ADCConfig) -> ADCOutput:
    """Quantize the real-channel output_v of a stage6.Stage6Result, read at its own time grid t_s (the caller chooses
    t_s as the sample instants, e.g. t0 + k / f_s: evaluating the Stage 6 output there IS the ideal sampler). I/Q
    results (output_v None) are refused: quantize deterministic.i and .q separately with quantize()."""
    from . import stage6 as _s6
    if not isinstance(result, _s6.Stage6Result):
        raise ValueError("result must be a stage6.Stage6Result")
    if result.output_v is None:
        raise ValueError("this Stage 6 result has no real output_v (I/Q route): quantize the i and q channels "
                         "separately with adc.quantize")
    return quantize(result.output_v, config, t_s=result.t_s)


def uniform_noise_power_v2(config: ADCConfig) -> float:
    """MODEL prediction of the quantization-error power Delta^2 / 12 (V^2): variance of a uniform error on
    [-Delta/2, Delta/2] (DERIVED; uniform-error assumption of Richards App. B.2.2). Not valid under saturation."""
    d = _as_config(config).step_v
    return d * d / 12.0


def full_scale_sine_sqnr_db(n_bits) -> float:
    """MODEL prediction of the SQNR of a full-scale sine, A = FS/2 = 2^(N-1) Delta, P_s = A^2/2, P_q = Delta^2/12:
    SQNR = 1.5 * 4^N, i.e. 10 log10(1.5) + 20 N log10(2) = 1.7609 + 6.0206 N dB (DERIVED). The bipolar quantizer
    saturates the top Delta/2 of such a sine (most positive level V_ref - Delta): the prediction ignores it."""
    n = _bits(n_bits)
    return 10.0 * math.log10(1.5) + 20.0 * n * math.log10(2.0)


def sine_sqnr_db(amplitude_v, config: ADCConfig) -> float:
    """MODEL prediction of the SQNR of a sine of amplitude A (V, peak) under the uniform-error model:
    10 log10((A^2/2) / (Delta^2/12)) (DERIVED). Valid only when the sine stays inside the no-overload range and spans
    many LSB."""
    a = _pos(amplitude_v, "amplitude_v")
    return 10.0 * math.log10((a * a / 2.0) / uniform_noise_power_v2(config))


def measured_sqnr_db(out: ADCOutput) -> float:
    """ESTIMATE (finite SYNTHETIC record): 10 log10(mean(x^2) / mean(e^2)) over all samples of an ADCOutput. The input
    power includes any DC; a record with zero error returns +inf."""
    if not isinstance(out, ADCOutput):
        raise ValueError("out must be an adc.ADCOutput")
    ps = float(np.mean(out.x_v ** 2))
    pe = float(np.mean(out.error_v ** 2))
    if ps <= 0.0:
        raise ValueError("the input record has zero power")
    return math.inf if pe == 0.0 else 10.0 * math.log10(ps / pe)
