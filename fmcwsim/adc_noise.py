"""Stage 7 - ADC conversion, increment 7.3: quantization noise versus analog noise. SYNTHETIC.

Plan: docs/reviews/7.0_stage7_plan.md (row 7.3). Builds on increment 7.1 (fmcwsim/adc.py, imported, never edited) and
on the Stage 6 noise realizations (fmcwsim/if_noise_paths.py, ObservableIF). Implementation record:
build_stage7/7.3/IMPLEMENTATION_NOTES.md.

WHAT IT DOES.
* MODEL (hypotheses H1-H4 below): total noise power sigma^2 + Delta^2/12 at the quantizer output; alpha = Delta/sigma;
  noise increase 10 log10(1 + alpha^2 / 12) dB (DERIVED, exact algebra: 10 log10((sigma^2 + Delta^2/12)/sigma^2)).
* VALIDITY, never silent: every model result carries a status VALID / OUT_OF_VALIDITY / NOT_EVALUATED and a reason.
  The failure of the model for sigma << Delta is QUANTIFIED, not just flagged: for a Gaussian analog noise of standard
  deviation sigma added to a deterministic level mu and an infinite-range mid-tread quantizer, the exact error moments
  follow from the Fourier series of the sawtooth e = Q(x) - x (DERIVED here; no literature citation):
      r(x) = x - Q(x) = (Delta/pi) sum_{k>=1} (-1)^(k+1) sin(k a x) / k,  a = 2 pi / Delta,
      r^2 = Delta^2/12 + (Delta^2/pi^2) sum_{m>=1} (-1)^m cos(m a x) / m^2,
      E cos(m a x) = exp(-m^2 a^2 sigma^2 / 2) cos(m a mu) = g_m cos(m a mu),  g_m = exp(-2 pi^2 m^2 / alpha^2),
      E r = (Delta/pi) sum (-1)^(k+1) g_k sin(k a mu) / k,
      E r^2 = Delta^2/12 + (Delta^2/pi^2) sum (-1)^m g_m cos(m a mu) / m^2,
      E[(x - mu) r] = 2 sigma^2 sum (-1)^(k+1) g_k cos(k a mu)            (Gaussian integration by parts),
      E[(y - mu)^2] = sigma^2 + E r^2 - 2 E[(x - mu) r]   for the output y = Q(x) = x - r.
  The corrections are O(g_1) = O(exp(-2 pi^2 sigma^2 / Delta^2)): below 1e-8 for sigma >= Delta/1.0 and of order one for
  sigma << Delta (the error is then a deterministic function of the constant level and of the noise; its correlation with
  the noise tends to -1 only ASYMPTOTICALLY as sigma -> 0, once the level is many sigma from the nearest decision level:
  for mu = 0.3 Delta the exact corr(e, n) is +0.14 at alpha = 4, -0.07 at 8, -0.57 at 12 and -0.99 at 20, so a small
  sigma/Delta alone does not imply -1, and at alpha = 4 it is even positive; the model failure there is the dependence of
  the output noise power on mu, not a fixed correlation value).
  Worst-case-over-mu bounds are returned by `model_deviation_bound`; the validity status compares them with `rel_tol`.
* Conditional SQNR MODELS for a sine (amplitude A, optional DC) and a Gaussian input, no-overload AND saturation region:
  quantization power Delta^2/12 on the non-saturated fraction plus the clipping error power in closed form
  (deterministic from the stated waveform / distribution and the 7.1 no-overload limits [L, U) and clip levels
  c_min Delta, c_max Delta; general asymmetric limits, never the centred special case).
* Quantization of seeded Stage 6 realizations (`if_noise_paths.ObservableIF`) with the EXISTING `fmcwsim.adc.quantize`:
  `measure_realization` returns the measured error variance, error/input correlation, output error power and noise
  increase with sample-based standard errors, the lag-1 independence diagnostic, the model result and (when available) the
  exact Gaussian-series reference above.

HYPOTHESES of the model sigma^2 + Delta^2/12 (stated, never assumed silently).
  H1 the quantization error is uniform on [-Delta/2, Delta/2] with variance Delta^2/12 (needs the input to span many
     LSB on the scale of the noise: sigma not << Delta);
  H2 the error is uncorrelated with the analog noise and with the signal, and uncorrelated from sample to sample;
  H3 no overload (the input stays inside the 7.1 no-overload range [(c_min - 1/2) Delta, (c_max + 1/2) Delta));
  H4 the analog noise is Gaussian (PROJECT ASSUMPTION of Stage 6) with the declared sigma, independent of the signal.
  H5 (spectral statements ONLY: `in_band_noise_increase_db`, `quantization_psd_v2_per_hz`, `in_band_noise_model`) the
     quantization error is WHITE (flat PSD over [0, f_s/2]); it is not needed by the total-power model, which is a variance.
H1 and H2 together are what fails for sigma << Delta; the status uses the rigorous worst-case-over-mu bound (Gaussian,
infinite range) against the tolerance `rel_tol` (a POLICY value, default 0.05; the deviation itself is DERIVED). Thresholds
(5 %): `noise_model` alpha = 2.178 (sigma = 0.459 Delta); `gaussian_sqnr_model` alpha = 2.487 (sigma = 0.402 Delta); see
`validity_alpha_threshold`.

WHITENESS (H5) AND ITS FAILURE REGIME. For a jointly Gaussian pair of input samples (same level mu, variance sigma^2,
correlation rho) the same Fourier series gives the exact error covariance (DERIVED here, `gaussian_error_lag_correlation`):
      E[r1 r2] = sum_{j,k>=1} b_j b_k (1/2) [cos(a (j-k) mu) exp(-A (j^2 + k^2 - 2 j k rho)/2)
                                           - cos(a (j+k) mu) exp(-A (j^2 + k^2 + 2 j k rho)/2)],
      b_k = (Delta/pi)(-1)^(k+1)/k,  A = a^2 sigma^2 = 4 pi^2 / alpha^2,  Cov(e1, e2) = E[r1 r2] - (E r)^2.
Leading-order estimate (first harmonic): error correlation ~ (6/pi^2) exp(-4 pi^2 (1 - rho)/alpha^2). It is within 15 % of
the exact series only up to rho ~ 0.99 (at alpha = 1, mu = 0.3 Delta; EMPIRICAL, checked in NB-C3 F3.5); beyond that it
UNDERESTIMATES the exact value (22 % low at rho = 0.998, 30 % low at rho = 0.9995, because higher harmonics matter as
rho -> 1), so near rho = 1 use the exact series, not the rule. (An earlier text said "within 15 % for rho >= 0.97":
that over-stated the range.) So the error is
(nearly) white as long as 1 - rho >~ alpha^2/(4 pi^2), i.e. the analog noise decorrelates between samples (spacing >~ the
noise correlation time, ~ 1/(2 B_noise) for a flat band B_noise); it is NOT white for oversampled correlated noise: the
total power sigma^2 + Delta^2/12 stays correct, the low-frequency quantization PSD becomes 1 + 2 sum_k corr_e(k) times the
white value (Stage 6 chain, alpha = 1, measured and predicted: 1.0 at analog lag-1 correlation 0.02 and 0.855, 2.6 at
0.993, 10 at 0.9995).
`quantization_whiteness` evaluates this from the analog lag-1 correlation and returns VALID / OUT_OF_VALIDITY /
NOT_EVALUATED (correlation not supplied); `in_band_noise_model` combines it with the total-power status.
Without that check the white-PSD functions return the MODEL value with no claim of validity.

LITERATURE STATUS (updated 2026-11-27 from build_stage7/lit/LITERATURE_STATUS.md; docstring text only). Richards, 2nd ed.,
App. B.2.2 (PDF pp. 846-847, text layer) states the common uniform-error model of the quantization error. Its equations
(raster images on PDF pp. 847-849) were READ VISUALLY: sigma_q^2 = Delta^2/12 (unnumbered), (B.27) (noise power ratio
1 + alpha^2/12 for Delta = alpha sigma_n) and Fig. B.6, and (B.28)-(B.31) are CONFIRMED (paraphrase only; they are model
statements with the hypotheses H1-H4 above). (B.32) is confirmed AS PRINTED, but its printed dB form (constant -4.77)
disagrees by 9.54 dB with the ratio on the line before it (which gives +4.77): whether that is an erratum or an artefact
of the PDF copy is UNKNOWN; the printed constant is NOT adopted here (the derived +4.77 form is used where needed).
Every formula of this module is nevertheless DERIVED here from the Fourier series above; the book is cited only for the
model statement, (B.27) and Fig. B.6 as the agreeing special case alpha = Delta/sigma, never as a proof.

ALIASING. Quantization is applied to samples already taken by the Stage 6 ideal sampler. f_s >= 2 f_b,max alone guarantees
only that the deterministic beat tones are not aliased. It does NOT guarantee that the analog noise (filtered by a
non-ideal anti-alias chain), leakage or out-of-band content, I/Q images, or the harmonics of the quantization error are
alias-free: the total variances used here include every folded component by construction (sampling a stationary process
preserves its variance), while the model's white quantization PSD is spread over the Nyquist band [0, f_s/2] only; see
`in_band_noise_increase_db`. Aliasing bookkeeping (alias table, folded-noise fraction) belongs to increment 7.2.

WHAT IT IS NOT. No jitter, aperture, DNL/INL, offset, gain error, dither, ENOB, thermal ADC noise (not in Stage 7 without
separate authorization); no FFT, estimation or detection (Stage 8); no laboratory ADC (V_ref, N, f_s are EXAMPLES; the
laboratory ADC is UNKNOWN). Every output is SYNTHETIC: model consistency, not measured converter performance.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from scipy.special import erfc, zeta

from . import adc as _adc
from . import if_noise_paths as _np

LABEL = "SYNTHETIC"
VALID = "VALID"
OUT_OF_VALIDITY = "OUT_OF_VALIDITY"
NOT_EVALUATED = "NOT_EVALUATED"
STATUSES = (VALID, OUT_OF_VALIDITY, NOT_EVALUATED)
DEFAULT_REL_TOL = 0.05          # POLICY: relative model deviation tolerated by the validity status (0.05 ~ 0.21 dB)
DEFAULT_P_SAT_MAX = 1.0e-6      # POLICY: overload probability above which the no-overload model is NOT_EVALUATED
ALPHA_SERIES_MAX = 2000.0       # numeric bound of the Fourier-series evaluation (alpha = Delta/sigma); not physical
SERIES_TAIL = 1.0e-20           # series truncated where g_k = exp(-2 pi^2 k^2 / alpha^2) < SERIES_TAIL
SINE_SERIES_TERMS = 4000        # terms of the sine error-power series; truncation bound 12/(pi^2) * 1/M (rigorous, |J0|<=1)
IID_Z = 4.0                     # |lag-1 autocorrelation| > IID_Z / sqrt(n) marks the independence diagnostic SUSPECT
MIN_SAMPLES = 100               # fewer samples are refused: the standard errors would be meaningless
DEFAULT_WHITE_TOL = 0.05        # POLICY: |error lag-1 correlation| tolerated by the whiteness status (low-band PSD ~ 1 +- 2 tol)
LAG_MAX_TERMS = 1500            # numeric bound of the lag-correlation double series (N x N matrices); not physical
LAG_MAX_LEVELS = 256            # most deterministic levels pooled by the lag-correlation series (cost N^2 per level)
LAG_TAIL = 1.0e-14              # double series truncated where exp(-A (1 - |rho|) N^2 / 2) < LAG_TAIL
SINE_BOUND_COEF = (12.0 / math.pi ** 2) * float(zeta(2.5)) / math.pi   # 0.5192: rel. deviation <= coef * sqrt(Delta / A)
_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)

HYPOTHESES = MappingProxyType({
    "H1": "quantization error uniform on [-Delta/2, Delta/2], variance Delta^2/12 (sigma not << Delta)",
    "H2": "error uncorrelated with the analog noise, with the signal, and from sample to sample",
    "H3": "no overload: input inside the 7.1 no-overload range [(c_min - 1/2) Delta, (c_max + 1/2) Delta)",
    "H4": "analog noise Gaussian with the declared sigma (PROJECT ASSUMPTION of Stage 6), independent of the signal",
    "H5": "SPECTRAL claims only (in-band / PSD functions): quantization error white over [0, f_s/2]; fails for oversampled "
          "correlated analog noise (1 - rho < ~alpha^2/(4 pi^2)); not needed by the total-power model",
})
SINE_HYPOTHESIS = ("S1 (sine SQNR model): the sampled phases are equidistributed in [0, 2 pi) (incommensurate f_tone/f_s, "
                   "many periods, uniform phase). Coherent sampling (f_s/4, f_s/8, FFT-bin-centred tones) breaks it: the "
                   "error power then depends on the phase and the 'VALID' bound does not apply")
GAUSSIAN_HYPOTHESIS = ("G1 (Gaussian SQNR model): ensemble expectation over x ~ N(mean, sigma^2) with a fixed mean level; the "
                       "time average equals it only for an ergodic input spanning the stated law (a constant level with "
                       "small sigma is the H1/H2 failure regime)")
EQUATION_STATUS = MappingProxyType({
    "Richards_B2_2_text": "PDF pp. 846-847 (text layer): uniform, uncorrelated, signal-independent error is the common "
                          "model; used only as the statement of the model",
    "Richards_B27_B32": "(B.27)-(B.31) and Fig. B.6 CONFIRMED visually (PDF pp. 847-849); (B.32) confirmed AS PRINTED with an "
                        "internal 9.54 dB sign discrepancy (printed -4.77 vs its own preceding line +4.77; erratum or "
                        "PDF-copy artefact UNKNOWN; printed constant NOT adopted); every formula of this module is "
                        "DERIVED here",
})
UNITS = MappingProxyType({
    "sigma_v": "V (rms of the analog noise at the quantizer input)", "step_v": "V", "alpha": "1 (Delta / sigma)",
    "power_v2": "V^2", "noise_increase_db": "dB (10 log10 of a power ratio)", "sqnr_db": "dB",
    "correlation": "1", "error_v": "V", "psd_v2_per_hz": "V^2/Hz (one-sided)", "fs_hz": "Hz", "band_hz": "Hz",
    "probability": "1",
})
KINDS = MappingProxyType({
    "total_power_v2": "model_prediction", "noise_increase_db": "model_prediction (DERIVED, exact algebra)",
    "exact_*": "expected_value (Gaussian series, infinite range, DERIVED)",
    "deviation_bound": "bound (rigorous for the stated Gaussian infinite-range case; EMPIRICAL inequality for the sine)",
    "measured_*": "estimate (one finite SYNTHETIC realization; standard error assumes independent samples)",
    "sqnr_model": "model_prediction (conditional on the stated input; clipping part exact, quantization part MODEL)",
})
CONVENTIONS = MappingProxyType({
    "error": "e = Q(x) - x (7.1 convention); r = -e is the sawtooth of the series",
    "noise_increase": "10 log10(P_out / sigma^2) with P_out = E[(y - s)^2], y the quantizer output level, s the "
                      "deterministic (signal) part: the output error power relative to the true signal",
    "alpha": "Delta / sigma",
    "validity": "VALID / OUT_OF_VALIDITY / NOT_EVALUATED, with a reason naming the parameter",
    "overload": "P(x < L) + P(x >= U) with the 7.1 limits L, U (general asymmetric expression, never the centred "
                "erfc(V / (sigma sqrt 2)) special case)",
    "sqnr": "signal power (mean square, DC included, as adc.measured_sqnr_db) over total error power E[e^2]",
})
SCOPE = ("quantization noise versus analog noise (Stage 7.3): MODEL sigma^2 + Delta^2/12 with explicit validity, exact "
         "Gaussian-series reference, conditional SQNR models, seeded Stage 6 realizations quantized with the 7.1 "
         "quantizer; no jitter, aperture, DNL/INL, offset, gain error, dither, ENOB; laboratory ADC UNKNOWN")
VALIDITY_NOTE = ("SYNTHETIC. Delta^2/12 and the independent-additive quantization noise are MODEL claims (H1-H4): they "
                 "hold when the analog noise spans several LSB (sigma >~ 0.5 Delta for 5% total-power accuracy) and fail "
                 "for sigma << Delta, constant or commensurate inputs and under overload. The white-PSD statements (H5) "
                 "additionally need decorrelated analog samples (see quantization_whiteness). "
                 "f_s >= 2 f_b,max alone does not "
                 "make noise, leakage, out-of-band content, I/Q images or error harmonics alias-free. No hardware "
                 "performance is claimed; V_ref, N and f_s are EXAMPLES. Richards (B.27)-(B.31): "
                 "confirmed visually; (B.32): confirmed as printed with an unresolved sign discrepancy, not adopted.")


# --------------------------------------------------------------------------------------------------- validation helpers
def _pos(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number > 0, got {x!r}")
    v = float(x)
    if not (math.isfinite(v) and v > 0.0):
        raise ValueError(f"{name} must be a finite real number > 0, got {x!r}")
    return v


def _nonneg(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number >= 0, got {x!r}")
    v = float(x)
    if not (math.isfinite(v) and v >= 0.0):
        raise ValueError(f"{name} must be a finite real number >= 0, got {x!r}")
    return v


def _real(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be a finite real number, got {x!r}")
    return v


def _frac(x, name, upper):
    v = _pos(x, name)
    if not v < upper:
        raise ValueError(f"{name} must be in (0, {upper}), got {x!r}")
    return v


def _config(config):
    if not isinstance(config, _adc.ADCConfig):
        raise ValueError("config must be an adc.ADCConfig")
    return config


def _means(mean_v, name="mean_v"):
    m = np.asarray(mean_v)
    if np.iscomplexobj(m) or m.dtype == bool or not np.issubdtype(m.dtype, np.number):
        raise ValueError(f"{name} must be real numeric (V)")
    m = np.atleast_1d(np.asarray(m, dtype=float)).ravel()
    if m.size == 0 or not np.all(np.isfinite(m)):
        raise ValueError(f"{name} must be a non-empty array of finite values (V)")
    return m


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _ndtr_upper(z):
    return 0.5 * erfc(np.asarray(z, dtype=float) / _SQRT2)       # P(Z >= z)


def _ndtr_lower(z):
    return 0.5 * erfc(-np.asarray(z, dtype=float) / _SQRT2)      # P(Z < z)


def _pdf(z):
    return np.exp(-0.5 * np.asarray(z, dtype=float) ** 2) / _SQRT2PI


def _db(ratio):
    if ratio <= 0.0:
        return -math.inf
    return 10.0 * math.log10(ratio)


# ------------------------------------------------------------------------------------------------------ exact algebra
def alpha_ratio(sigma_v, config) -> float:
    """alpha = Delta / sigma (1). sigma_v: rms of the analog noise at the quantizer input (V), must be > 0."""
    return _config(config).step_v / _pos(sigma_v, "sigma_v")


def quantization_power_v2(config) -> float:
    """MODEL Delta^2 / 12 (V^2), H1; identical to adc.uniform_noise_power_v2."""
    return _adc.uniform_noise_power_v2(_config(config))


def total_noise_power_v2(sigma_v, config) -> float:
    """MODEL total noise power sigma^2 + Delta^2/12 (V^2) under H1-H4 (no validity check: use `noise_model`)."""
    s = _pos(sigma_v, "sigma_v")
    return s * s + quantization_power_v2(config)


def noise_increase_db(alpha) -> float:
    """Noise increase 10 log10(1 + alpha^2 / 12) dB, alpha = Delta / sigma (DERIVED, exact algebra: the ratio of the
    model total power to the analog power). log1p keeps the small-alpha limit accurate. alpha >= 0."""
    a = _nonneg(alpha, "alpha")
    return (10.0 / math.log(10.0)) * math.log1p(a * a / 12.0)


def alpha_for_noise_increase_db(increase_db) -> float:
    """Inverse of `noise_increase_db`: alpha = sqrt(12 (10^(dB/10) - 1)), dB >= 0."""
    d = _nonneg(increase_db, "increase_db")
    return math.sqrt(12.0 * math.expm1(d * math.log(10.0) / 10.0))


def in_band_noise_increase_db(config, fs_hz, band_hz, analog_band_power_v2) -> float:
    """MODEL increase (dB) of the noise power in a band [0, band_hz] when the quantization noise is white over the Nyquist
    band [0, f_s/2] (extra hypothesis H5: white and independent of the analog noise): in-band quantization power
    (Delta^2/12) * band_hz / (f_s/2) against the analog in-band power analog_band_power_v2 (V^2, caller-supplied). The
    total-power increase 10 log10(1 + alpha^2/12) is the whole-band value. band_hz > f_s/2 is refused (the white-over-
    Nyquist hypothesis does not describe it).
    NO VALIDITY CLAIM: H5 (white error) holds only for decorrelated analog samples; for oversampled correlated noise the
    true low-band quantization power is larger (2.6x to 10x measured on the Stage 6 chain at alpha = 1). Use
    `in_band_noise_model` (analog lag-1 correlation supplied -> status) when a claim is needed."""
    fs = _pos(fs_hz, "fs_hz")
    band = _pos(band_hz, "band_hz")
    if band > fs / 2.0:
        raise ValueError(f"band_hz = {band!r} exceeds f_s/2 = {fs / 2.0!r}: outside the Nyquist band the white "
                         "quantization-noise hypothesis does not apply (aliasing; see increment 7.2)")
    pa = _pos(analog_band_power_v2, "analog_band_power_v2")
    pq = quantization_power_v2(config) * band / (fs / 2.0)
    return 10.0 * math.log10(1.0 + pq / pa)


def quantization_psd_v2_per_hz(config, fs_hz) -> float:
    """MODEL one-sided PSD (V^2/Hz) of the quantization noise, white over [0, f_s/2] (H5): (Delta^2/12) / (f_s/2).
    NO VALIDITY CLAIM (H5 needs decorrelated analog samples; see `quantization_whiteness` / `in_band_noise_model`)."""
    return quantization_power_v2(config) / (_pos(fs_hz, "fs_hz") / 2.0)


# ---------------------------------------------------------------------------------------------- Gaussian series (exact)
def _n_terms(alpha):
    # g_k = exp(-2 pi^2 k^2 / alpha^2) < SERIES_TAIL  <=>  k > alpha * sqrt(-ln(SERIES_TAIL) / (2 pi^2))
    return max(1, int(math.ceil(alpha * math.sqrt(-math.log(SERIES_TAIL) / (2.0 * math.pi ** 2)))) + 1)


def _check_alpha_series(alpha, what):
    if not alpha <= ALPHA_SERIES_MAX:
        raise ValueError(f"{what}: alpha = Delta/sigma = {alpha:.6g} exceeds the series bound {ALPHA_SERIES_MAX:g} "
                         "(sigma_v far below the step: the model is out of validity; not evaluated)")


@dataclass(frozen=True)
class DeviationBound:
    """Rigorous worst-case-over-mu relative deviations of the model for a Gaussian input and an infinite-range mid-tread
    quantizer (DERIVED; absolute-value sums of the series terms, truncation < 1e-19). total_power_rel: |E[(y - mu)^2] -
    (sigma^2 + Delta^2/12)| / (sigma^2 + Delta^2/12); error_power_rel: |E e^2 - Delta^2/12| / (Delta^2/12);
    error_variance_rel: |Var e - Delta^2/12| / (Delta^2/12). inf for alpha above ALPHA_SERIES_MAX. SYNTHETIC."""
    alpha: float
    total_power_rel: float
    error_power_rel: float
    error_variance_rel: float
    n_terms: int
    label: str = LABEL


def model_deviation_bound(alpha) -> DeviationBound:
    """Worst-case (over the deterministic level mu) relative deviation of H1/H2 for a Gaussian input, as a function of
    alpha = Delta/sigma only. Terms: sum_m g_m / m^2, sum_k g_k, sum_k g_k / k with g_m = exp(-2 pi^2 m^2 / alpha^2)."""
    a = _pos(alpha, "alpha")
    if a > ALPHA_SERIES_MAX:
        return DeviationBound(a, math.inf, math.inf, math.inf, 0)
    n = _n_terms(a)
    k = np.arange(1, n + 1, dtype=float)
    g = np.exp(-2.0 * math.pi ** 2 * k ** 2 / (a * a))
    s2 = float(np.sum(g / k ** 2))
    s0 = float(np.sum(g))
    s1 = float(np.sum(g / k))
    total = ((a * a / math.pi ** 2) * s2 + 4.0 * s0) / (1.0 + a * a / 12.0)
    ep = (12.0 / math.pi ** 2) * s2
    ev = ep + (12.0 / math.pi ** 2) * s1 * s1
    return DeviationBound(a, total, ep, ev, n)


_THRESHOLD_QUANTITIES = ("noise_model", "total_power_rel", "error_power_rel", "error_variance_rel")


def validity_alpha_threshold(rel_tol=DEFAULT_REL_TOL, quantity="noise_model") -> float:
    """Smallest alpha = Delta/sigma at which the worst-case relative deviation `quantity` exceeds rel_tol (so the model is
    VALID for alpha below it). quantity: 'noise_model' (the max of total_power_rel and error_variance_rel used by
    `noise_model`; 2.178 at 5 %, sigma = 0.459 Delta), 'error_power_rel' (used by `gaussian_sqnr_model`; 2.487 at 5 %,
    sigma = 0.402 Delta), 'total_power_rel', 'error_variance_rel'. First crossing on a geometric grid refined by bisection
    (DERIVED from `model_deviation_bound`); inf if never exceeded below ALPHA_SERIES_MAX."""
    tol = _frac(rel_tol, "rel_tol", 1.0)
    if quantity not in _THRESHOLD_QUANTITIES:
        raise ValueError(f"quantity must be one of {_THRESHOLD_QUANTITIES}, got {quantity!r}")

    def dev(al):
        b = model_deviation_bound(al)
        if quantity == "noise_model":
            return max(b.total_power_rel, b.error_variance_rel)
        return getattr(b, quantity)

    grid = np.geomspace(0.05, ALPHA_SERIES_MAX, 600)
    over = [dev(float(al)) > tol for al in grid]
    if not any(over):
        return math.inf
    i = over.index(True)
    if i == 0:
        return float(grid[0])
    lo, hi = float(grid[i - 1]), float(grid[i])
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if dev(mid) > tol:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class ErrorMoments:
    """Exact (DERIVED Fourier series) moments of the quantization error e = Q(x) - x for x = mu + n, n ~ N(0, sigma^2),
    infinite-range mid-tread quantizer, POOLED over the deterministic levels mean_v (one level = scalar). mean_error_v
    E e; error_power_v2 E e^2; error_variance_v2 Var e; error_input_covariance_v2 Cov(e, x); error_input_correlation
    corr(e, x) (x includes the pooled spread of mu); error_noise_covariance_v2 E[e n]; output_error_power_v2
    E[(y - mu)^2] = sigma^2 + E e^2 + 2 E[e n]; model_* are the H1-H4 values for comparison. Kind expected_value."""
    config: object
    sigma_v: float
    alpha: float
    n_levels: int
    n_terms: int
    mean_error_v: float
    error_power_v2: float
    error_variance_v2: float
    error_input_covariance_v2: float
    error_input_correlation: float
    error_noise_covariance_v2: float
    output_error_power_v2: float
    model_error_power_v2: float
    model_output_error_power_v2: float
    label: str = LABEL
    kind: str = "expected_value"


def _conditional_moments(mu, sigma, delta, n_terms):
    """Per level mu: E r, E r^2, E[(x - mu) r] with r = x - Q(x) (arrays over mu)."""
    a = 2.0 * math.pi / delta
    mur = np.mod(mu, delta)                  # all series are Delta-periodic in mu
    alpha = delta / sigma
    m1 = np.zeros_like(mur)
    m2x = np.zeros_like(mur)
    cxr = np.zeros_like(mur)
    for k in range(1, n_terms + 1):
        g = math.exp(-2.0 * math.pi ** 2 * k * k / (alpha * alpha))
        ph = k * a * mur
        sgn = 1.0 if k % 2 == 1 else -1.0    # (-1)^(k+1)
        m1 += (delta / (math.pi * k)) * sgn * g * np.sin(ph)
        m2x += (delta * delta / (math.pi ** 2 * k * k)) * (-sgn) * g * np.cos(ph)
        cxr += 2.0 * sigma * sigma * sgn * g * np.cos(ph)
    return m1, delta * delta / 12.0 + m2x, cxr


def gaussian_error_moments(mean_v, sigma_v, config) -> ErrorMoments:
    """Exact Gaussian-input moments of the quantization error (see module docstring), pooled over mean_v (scalar or array
    of the deterministic levels, V). Infinite-range quantizer: valid only without overload (H3); the caller checks
    `gaussian_overload_probability`. alpha = Delta/sigma > ALPHA_SERIES_MAX is refused."""
    c = _config(config)
    s = _pos(sigma_v, "sigma_v")
    mu = _means(mean_v)
    d = c.step_v
    alpha = d / s
    _check_alpha_series(alpha, "gaussian_error_moments")
    nt = _n_terms(alpha)
    m1, m2, cxr = _conditional_moments(mu, s, d, nt)
    e_mean = float(np.mean(-m1))
    e_pow = float(np.mean(m2))
    e_var = e_pow - e_mean ** 2
    ex = float(np.mean(-mu * m1 - cxr))               # E[e x] = mu E e + E[e (x - mu)], E[e (x - mu)] = -cxr
    cov_ex = ex - e_mean * float(np.mean(mu))
    var_x = float(np.var(mu)) + s * s
    corr = cov_ex / math.sqrt(e_var * var_x) if e_var > 0.0 else math.nan
    cov_en = float(np.mean(-cxr))                      # E[e n]
    p_out = s * s + e_pow + 2.0 * cov_en
    return ErrorMoments(config=c, sigma_v=s, alpha=alpha, n_levels=int(mu.size), n_terms=nt, mean_error_v=e_mean,
                        error_power_v2=e_pow, error_variance_v2=e_var, error_input_covariance_v2=cov_ex,
                        error_input_correlation=corr, error_noise_covariance_v2=cov_en, output_error_power_v2=p_out,
                        model_error_power_v2=d * d / 12.0, model_output_error_power_v2=s * s + d * d / 12.0)


def gaussian_overload_probability(mean_v, sigma_v, config) -> float:
    """P(x outside the 7.1 no-overload range [L, U)) for x ~ N(mean, sigma^2): P = Phi((L - mu)/sigma) + 1 - Phi((U - mu)/
    sigma) with the actual limits L, U of `config` (asymmetric for two's complement / unipolar; erfc form, no cancellation).
    mean_v: scalar or array of levels (V); an array gives the mean probability over the levels."""
    c = _config(config)
    s = _pos(sigma_v, "sigma_v")
    mu = _means(mean_v)
    lo, hi = c.no_overload_range_v
    p = _ndtr_lower((lo - mu) / s) + _ndtr_upper((hi - mu) / s)
    return float(np.mean(p))


# --------------------------------------------------------------------------------------------------- the model result
@dataclass(frozen=True)
class QuantNoiseModel:
    """MODEL total noise power sigma^2 + Delta^2/12 with its validity. status in STATUSES, reason names the parameter.
    The model values are returned even when status is OUT_OF_VALIDITY (for plotting the failure) but are NOT a claim then;
    use `require_valid()`. deviation: the rigorous worst-case bound (None when NOT_EVALUATED for sigma_v = 0)."""
    sigma_v: float
    step_v: float
    alpha: float
    analog_power_v2: float
    quantization_power_v2: float
    total_power_v2: float
    noise_increase_db: float
    status: str
    reason: str
    overload_probability: float
    rel_tol: float
    deviation: object
    hypotheses: MappingProxyType = HYPOTHESES
    equation_status: MappingProxyType = EQUATION_STATUS
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE

    def require_valid(self):
        if self.status != VALID:
            raise ValueError(f"quantization-noise model is {self.status}: {self.reason}")
        return self


def noise_model(sigma_v, config, *, mean_v=0.0, rel_tol=DEFAULT_REL_TOL, p_sat_max=DEFAULT_P_SAT_MAX) -> QuantNoiseModel:
    """Model total noise power and noise increase with explicit validity.
    sigma_v >= 0 (V): rms analog noise at the quantizer input; sigma_v = 0 -> NOT_EVALUATED (alpha = inf).
    mean_v: deterministic level(s) of the input (V, scalar or array), used only for the overload check (H3).
    VALID: overload probability <= p_sat_max AND the rigorous worst-case deviation (total power and error variance)
    <= rel_tol. OUT_OF_VALIDITY: deviation above rel_tol (sigma << Delta). NOT_EVALUATED: sigma_v = 0, or overload
    probability above p_sat_max (the no-overload model does not apply; see gaussian_sqnr_model for the clipped case)."""
    c = _config(config)
    s = _nonneg(sigma_v, "sigma_v")
    tol = _frac(rel_tol, "rel_tol", 1.0)
    psat_max = _nonneg(p_sat_max, "p_sat_max")
    mu = _means(mean_v)
    d = c.step_v
    pq = quantization_power_v2(c)
    if s == 0.0:
        return QuantNoiseModel(0.0, d, math.inf, 0.0, pq, math.nan, math.nan, NOT_EVALUATED,
                               "sigma_v = 0: alpha = Delta/sigma is infinite and the noise increase is undefined; the "
                               "input is deterministic and the uniform-error model makes no claim",
                               math.nan, tol, None)
    alpha = d / s
    dev = model_deviation_bound(alpha)
    psat = gaussian_overload_probability(mu, s, c)
    base = (s, d, alpha, s * s, pq, s * s + pq, noise_increase_db(alpha))
    if psat > psat_max:
        return QuantNoiseModel(*base, NOT_EVALUATED,
                               f"overload probability {psat:.3g} > p_sat_max = {psat_max:g} for mean_v and sigma_v: "
                               "hypothesis H3 (no overload) fails; the clipped case is covered by gaussian_sqnr_model",
                               psat, tol, dev)
    worst = max(dev.total_power_rel, dev.error_variance_rel)
    if worst > tol:
        return QuantNoiseModel(*base, OUT_OF_VALIDITY,
                               f"sigma_v too small relative to the step: alpha = Delta/sigma = {alpha:.4g}, worst-case "
                               f"model deviation {worst:.3g} > rel_tol = {tol:g} (H1/H2 fail: the error is a function of "
                               "the input level, not independent noise)", psat, tol, dev)
    return QuantNoiseModel(*base, VALID,
                           f"alpha = {alpha:.4g}, worst-case model deviation {worst:.3g} <= rel_tol = {tol:g}, "
                           f"overload probability {psat:.3g} <= {psat_max:g}", psat, tol, dev)


# --------------------------------------------------------------------------- whiteness of the error (H5), lag correlation
@dataclass(frozen=True)
class ErrorLagCorrelation:
    """Exact (DERIVED double Fourier series, module docstring) covariance and correlation of the quantization errors e1, e2 of
    two samples x_i = mu + n_i whose Gaussian noises have variance sigma^2 and correlation analog_correlation, infinite-range
    mid-tread quantizer, POOLED over the levels mean_v (both samples at the same level). error_covariance_v2 = E[e1 e2] -
    (E e)^2 (pooling adds the spread of E[e | mu] over the levels); error_correlation = covariance / error_variance_v2
    (the pooled variance of `gaussian_error_moments`). Kind expected_value. SYNTHETIC."""
    sigma_v: float
    alpha: float
    analog_correlation: float
    n_levels: int
    n_terms: int
    error_covariance_v2: float
    error_variance_v2: float
    error_correlation: float
    label: str = LABEL
    kind: str = "expected_value"


def _lag_terms(alpha, rho):
    A = 4.0 * math.pi ** 2 / (alpha * alpha)
    gap = A * (1.0 - abs(rho))
    if gap <= 0.0:
        return None
    # exp(-A (1 - |rho|) N^2 / 2) < LAG_TAIL  (j^2 + k^2 - 2 j k rho >= (1 - |rho|)(j^2 + k^2) bounds every term)
    n = int(math.ceil(math.sqrt(2.0 * -math.log(LAG_TAIL) / gap))) + 1
    return max(n, 2)


def gaussian_error_lag_correlation(mean_v, sigma_v, config, analog_correlation) -> ErrorLagCorrelation:
    """Exact error covariance / correlation between two samples whose analog Gaussian noises have correlation
    `analog_correlation` in [-1, 1] (module docstring: DERIVED double series; validated by Monte Carlo of adc.quantize).
    mean_v: level(s) (V) shared by both samples (a slowly varying deterministic signal); at most LAG_MAX_LEVELS levels.
    Refused (ValueError naming the parameter): alpha above ALPHA_SERIES_MAX, |analog_correlation| so close to 1 that the series
    needs more than LAG_MAX_TERMS terms, more than LAG_MAX_LEVELS levels. Infinite-range quantizer: no overload (H3)."""
    c = _config(config)
    s = _pos(sigma_v, "sigma_v")
    mu = _means(mean_v)
    rho = _real(analog_correlation, "analog_correlation")
    if abs(rho) > 1.0:
        raise ValueError(f"analog_correlation must be in [-1, 1], got {analog_correlation!r}")
    if mu.size > LAG_MAX_LEVELS:
        raise ValueError(f"mean_v has {mu.size} levels (> {LAG_MAX_LEVELS}): pass a representative subset of the levels")
    d = c.step_v
    alpha = d / s
    _check_alpha_series(alpha, "gaussian_error_lag_correlation")
    n = _lag_terms(alpha, rho)
    if n is None or n > LAG_MAX_TERMS:
        raise ValueError(f"analog_correlation = {analog_correlation!r} is too close to +-1 for alpha = {alpha:.4g}: the series "
                         f"needs more than {LAG_MAX_TERMS} terms (not evaluated; the noise is essentially fully correlated)")
    a = 2.0 * math.pi / d
    A = a * a * s * s
    k = np.arange(1, n + 1, dtype=float)
    b = (d / math.pi) * np.where(k % 2 == 1, 1.0, -1.0) / k
    jj, kk = np.meshgrid(k, k, indexing="ij")
    wm = 0.5 * np.outer(b, b) * np.exp(-A * (jj ** 2 + kk ** 2 - 2.0 * jj * kk * rho) / 2.0)
    wp = 0.5 * np.outer(b, b) * np.exp(-A * (jj ** 2 + kk ** 2 + 2.0 * jj * kk * rho) / 2.0)
    ph = np.mod(mu, d)[None, :] * a * k[:, None]                # (n, levels): a k mu
    cc, ss = np.cos(ph), np.sin(ph)
    # cos(a (j-k) mu) = c_j c_k + s_j s_k ;  cos(a (j+k) mu) = c_j c_k - s_j s_k
    e_rr = (np.sum(cc * (wm @ cc) + ss * (wm @ ss), axis=0) - np.sum(cc * (wp @ cc) - ss * (wp @ ss), axis=0))
    e_r = (b * np.exp(-A * k * k / 2.0)) @ ss
    cov = float(np.mean(e_rr) - float(np.mean(e_r)) ** 2)
    var_e = gaussian_error_moments(mu, s, c).error_variance_v2
    return ErrorLagCorrelation(s, alpha, rho, int(mu.size), n, cov, var_e, cov / var_e if var_e > 0.0 else math.nan)


@dataclass(frozen=True)
class WhitenessCheck:
    """Validity of the white-quantization-noise hypothesis H5 for a stated analog lag-1 correlation. status in STATUSES:
    VALID if |error lag-1 correlation| <= white_tol (the exact series value, DERIVED; white_tol is a POLICY value), so the
    low-band PSD is within ~2 white_tol of the white value (lag-1 contribution; higher lags are smaller and not bounded
    here: EMPIRICAL); OUT_OF_VALIDITY above; NOT_EVALUATED when the correlation is not supplied, sigma_v = 0, or the series is
    refused. error_lag1_correlation is nan when not evaluated. SYNTHETIC."""
    sigma_v: float
    alpha: float
    analog_lag1_correlation: object
    error_lag1_correlation: float
    white_tol: float
    status: str
    reason: str
    hypothesis: str = "H5"
    kind: str = "model_prediction (DERIVED series, Gaussian, infinite range; lag-1 only)"
    label: str = LABEL

    def require_valid(self):
        if self.status != VALID:
            raise ValueError(f"white-quantization-noise hypothesis (H5) is {self.status}: {self.reason}")
        return self


def quantization_whiteness(sigma_v, config, analog_lag1_correlation, *, mean_v=0.0,
                           white_tol=DEFAULT_WHITE_TOL) -> WhitenessCheck:
    """Status of H5 (white quantization error) from the lag-1 correlation of the ANALOG noise at the quantizer input
    (analog_lag1_correlation: dimensionless, None = unknown -> NOT_EVALUATED). Rule: exact error lag-1 correlation
    (`gaussian_error_lag_correlation`, pooled over mean_v) against white_tol. Total power (H1-H4) is judged separately by
    `noise_model`; whiteness is a different, spectral hypothesis. Samples are the retained samples (a stride changes the
    spacing and so the correlation)."""
    c = _config(config)
    s = _nonneg(sigma_v, "sigma_v")
    tol = _frac(white_tol, "white_tol", 1.0)
    d = c.step_v
    nan = math.nan
    if analog_lag1_correlation is None:
        return WhitenessCheck(s, d / s if s > 0.0 else math.inf, None, nan, tol, NOT_EVALUATED,
                              "analog_lag1_correlation not supplied: the whiteness of the quantization error (H5) is not "
                              "verified; pass the lag-1 correlation of the analog noise at the quantizer input")
    rho = _real(analog_lag1_correlation, "analog_lag1_correlation")
    if abs(rho) > 1.0:
        raise ValueError(f"analog_lag1_correlation must be in [-1, 1], got {analog_lag1_correlation!r}")
    if s == 0.0:
        return WhitenessCheck(0.0, math.inf, rho, nan, tol, NOT_EVALUATED,
                              "sigma_v = 0: alpha is infinite and the error is a deterministic function of the input")
    alpha = d / s
    try:
        lag = gaussian_error_lag_correlation(mean_v, s, c, rho)
    except ValueError as exc:
        return WhitenessCheck(s, alpha, rho, nan, tol, NOT_EVALUATED,
                              f"analog_lag1_correlation / sigma_v / mean_v: error lag correlation not evaluated ({exc})")
    r1 = lag.error_correlation
    if not math.isfinite(r1):
        return WhitenessCheck(s, alpha, rho, nan, tol, NOT_EVALUATED, "error variance is zero: correlation undefined")
    if abs(r1) <= tol:
        return WhitenessCheck(s, alpha, rho, r1, tol, VALID,
                              f"alpha = {alpha:.4g}, analog lag-1 correlation {rho:.4g}: error lag-1 correlation "
                              f"{r1:.3g}, |.| <= white_tol = {tol:g}")
    return WhitenessCheck(s, alpha, rho, r1, tol, OUT_OF_VALIDITY,
                          f"analog_lag1_correlation = {rho:.6g} too high for alpha = {alpha:.4g}: error lag-1 correlation "
                          f"{r1:.3g} > white_tol = {tol:g} (the quantization noise is not white: its low-frequency PSD "
                          "exceeds the white value; total power sigma^2 + Delta^2/12 is unaffected)")


@dataclass(frozen=True)
class InBandNoiseModel:
    """In-band noise increase and PSD of the quantization noise under H5, with the combined validity. status: NOT_EVALUATED if
    either the total-power model (`noise_model`) or the whiteness check is NOT_EVALUATED (including an unknown analog
    correlation); else OUT_OF_VALIDITY if either is; else VALID. The values are returned in every case (a plotting aid, not
    a claim unless VALID). SYNTHETIC."""
    band_hz: float
    fs_hz: float
    analog_band_power_v2: float
    quantization_band_power_v2: float
    increase_db: float
    psd_v2_per_hz: float
    status: str
    reason: str
    noise: QuantNoiseModel
    whiteness: WhitenessCheck
    label: str = LABEL

    def require_valid(self):
        if self.status != VALID:
            raise ValueError(f"in-band quantization-noise model is {self.status}: {self.reason}")
        return self


def in_band_noise_model(config, fs_hz, band_hz, analog_band_power_v2, *, sigma_v, analog_lag1_correlation=None, mean_v=0.0,
                        rel_tol=DEFAULT_REL_TOL, p_sat_max=DEFAULT_P_SAT_MAX, white_tol=DEFAULT_WHITE_TOL) -> InBandNoiseModel:
    """`in_band_noise_increase_db` + `quantization_psd_v2_per_hz` with an explicit status. sigma_v: rms analog noise at the
    quantizer input (V, total band; sigma_v = 0 -> NOT_EVALUATED); analog_lag1_correlation: lag-1 correlation of that noise at
    the sample spacing 1/f_s (None -> NOT_EVALUATED, never assumed white)."""
    c = _config(config)
    inc = in_band_noise_increase_db(c, fs_hz, band_hz, analog_band_power_v2)         # validates fs_hz, band_hz, power
    fs = float(fs_hz)
    pq = quantization_power_v2(c) * float(band_hz) / (fs / 2.0)
    psd = quantization_psd_v2_per_hz(c, fs)
    nm = noise_model(sigma_v, c, mean_v=mean_v, rel_tol=rel_tol, p_sat_max=p_sat_max)
    wh = quantization_whiteness(sigma_v, c, analog_lag1_correlation, mean_v=mean_v, white_tol=white_tol)
    if NOT_EVALUATED in (nm.status, wh.status):
        status = NOT_EVALUATED
    elif OUT_OF_VALIDITY in (nm.status, wh.status):
        status = OUT_OF_VALIDITY
    else:
        status = VALID
    reason = f"total power: {nm.status} ({nm.reason}); whiteness H5: {wh.status} ({wh.reason})"
    return InBandNoiseModel(float(band_hz), fs, float(analog_band_power_v2), pq, inc, psd, status, reason, nm, wh)


# ------------------------------------------------------------------------------------------------------ SQNR models
@dataclass(frozen=True)
class SQNRModel:
    """Conditional SQNR model for a stated input. signal_power_v2 = mean square (DC included); quantization_power_v2 =
    (Delta^2/12) * (1 - saturated_fraction); clipping_power_v2 = exact mean-square clipping error of the stated waveform /
    distribution; error_power_v2 = their sum; sqnr_db = 10 log10(signal / error). saturated_fraction: time fraction (sine) or
    probability (Gaussian) outside the no-overload range. regime 'no_overload' | 'overload'. status/reason as in
    QuantNoiseModel; deviation_bound_rel: relative bound of the quantization-power model (rigorous for the Gaussian
    infinite-range case without overload; EMPIRICAL |J0(z)| <= sqrt(2/(pi z)) inequality for the sine; NOT proven under
    overload, flagged by bound_rigorous). input_hypothesis: the hypothesis on the INPUT under which status and bound hold
    (sine: SINE_HYPOTHESIS, equidistributed phases / incommensurate sampling; Gaussian: GAUSSIAN_HYPOTHESIS); the status
    does NOT check it. SYNTHETIC."""
    input_kind: str
    level_v: float
    offset_v: float
    step_v: float
    signal_power_v2: float
    quantization_power_v2: float
    clipping_power_v2: float
    error_power_v2: float
    sqnr_db: float
    saturated_fraction: float
    regime: str
    status: str
    reason: str
    deviation_bound_rel: float
    bound_rigorous: bool
    rel_tol: float
    no_overload_sqnr_db: float
    input_hypothesis: str = ""
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE


def _sine_limits(c):
    lo, hi = c.no_overload_range_v
    return lo, hi, c.code_min * c.step_v, c.code_max * c.step_v


def _sine_clip(a, off, c):
    """(saturated time fraction, clipping error power V^2) of x = off + a sin(theta), theta uniform, closed form."""
    lo, hi, cl, cu = _sine_limits(c)

    def f(th, cc):                      # antiderivative of (cc - a sin th)^2
        return cc * cc * th + 2.0 * cc * a * math.cos(th) + a * a * (th / 2.0 - math.sin(2.0 * th) / 4.0)

    frac = 0.0
    power = 0.0
    ru = (hi - off) / a                  # upper clip where sin(th) >= ru
    if ru < 1.0:
        t1 = math.asin(max(ru, -1.0))
        frac += (math.pi - 2.0 * t1) / (2.0 * math.pi)
        power += f(math.pi - t1, cu - off) - f(t1, cu - off)
    rl = (lo - off) / a                  # lower clip where sin(th) < rl
    if rl > -1.0:
        p1 = math.asin(min(rl, 1.0))
        frac += (math.pi + 2.0 * p1) / (2.0 * math.pi)
        power += f(2.0 * math.pi + p1, cl - off) - f(math.pi - p1, cl - off)
    return min(frac, 1.0), power / (2.0 * math.pi)


def sine_sqnr_model(amplitude_v, config, *, offset_v=0.0, rel_tol=DEFAULT_REL_TOL) -> SQNRModel:
    """Conditional SQNR model of x = offset + A sin(theta) (theta uniform: incommensurate sampling), including overload:
    P_err = (1 - f_sat) Delta^2/12 + P_clip, P_sig = A^2/2 + offset^2 (DC included, as adc.measured_sqnr_db). Status:
    VALID when the bound 0.5192 sqrt(Delta/A) <= rel_tol (A >~ 108 Delta at 5%); OUT_OF_VALIDITY below (the sine spans too
    few LSB for H1/H2); `bound_rigorous` is False under overload and rests on an EMPIRICAL Bessel inequality.
    HYPOTHESIS S1 (NOT checked by the status): the sampled phases are equidistributed (incommensurate f_tone/f_s, many
    periods, uniform phase; SINE_HYPOTHESIS). Coherent sampling (f_s/4, f_s/8, FFT-bin-centred tones) breaks it and the
    measured quantization power can differ from the model by dB even when the status is VALID (A = 1000.37 Delta at f_s/4:
    0.82 of the model at phase 0, DERIVED in the tests); the reason string says so."""
    c = _config(config)
    a = _pos(amplitude_v, "amplitude_v")
    off = _real(offset_v, "offset_v")
    tol = _frac(rel_tol, "rel_tol", 1.0)
    d = c.step_v
    frac, pclip = _sine_clip(a, off, c)
    pq = (1.0 - frac) * d * d / 12.0
    perr = pq + pclip
    psig = a * a / 2.0 + off * off
    bound = SINE_BOUND_COEF * math.sqrt(d / a)
    over = frac > 0.0
    s1 = ("hypothesis S1 NOT checked: valid only for equidistributed sampled phases (incommensurate f_tone/f_s, uniform "
          "phase); coherent sampling (f_s/4, f_s/8, FFT-bin-centred tones) breaks it")
    if bound <= tol:
        st, why = VALID, (f"A/Delta = {a / d:.4g}: relative deviation bound {bound:.3g} <= rel_tol = {tol:g}; {s1}"
                          + ("; overload: clipping part exact, quantization part MODEL (bound not proven under overload)"
                             if over else ""))
    else:
        st, why = OUT_OF_VALIDITY, (f"amplitude_v spans too few LSB: A/Delta = {a / d:.4g}, bound {bound:.3g} > rel_tol "
                                    f"= {tol:g} (uniform-error model H1/H2 not accurate); {s1}")
    return SQNRModel("sine", a, off, d, psig, pq, pclip, perr, _db(psig / perr) if perr > 0 else math.inf, frac,
                     "overload" if over else "no_overload", st, why, bound, not over, tol,
                     _db(psig / (d * d / 12.0)), SINE_HYPOTHESIS)


def _gauss_clip(mu, s, c):
    """(saturated probability, clipping error power V^2) of x ~ N(mu, s^2), closed form (erfc / pdf)."""
    lo, hi, cl, cu = _sine_limits(c)
    zu = (hi - mu) / s
    zl = (lo - mu) / s
    qu = float(_ndtr_upper(zu))
    pl = float(_ndtr_lower(zl))
    du = cu - mu
    dl = cl - mu
    pu_ = float(_pdf(zu))
    pl_ = float(_pdf(zl))
    up = du * du * qu - 2.0 * du * s * pu_ + s * s * (zu * pu_ + qu)
    lw = dl * dl * pl + 2.0 * dl * s * pl_ + s * s * (pl - zl * pl_)
    return qu + pl, up + lw


def gaussian_sqnr_model(sigma_v, config, *, mean_v=0.0, rel_tol=DEFAULT_REL_TOL) -> SQNRModel:
    """Conditional SQNR model of a Gaussian input x ~ N(mean, sigma^2), including overload (clipping error power in closed
    form, asymmetric 7.1 limits): P_err = (1 - P_sat) Delta^2/12 + P_clip; P_sig = sigma^2 + mean^2. Status VALID when the
    rigorous (no-overload, infinite-range) bound (12/pi^2) sum g_m/m^2 <= rel_tol, i.e. alpha <= 2.487, sigma >~ 0.402
    Delta at 5% (`validity_alpha_threshold(0.05, 'error_power_rel')`; `noise_model` is stricter: alpha <= 2.178, sigma >~
    0.459 Delta, because it also bounds the total power). Hypothesis G1 (GAUSSIAN_HYPOTHESIS) is not checked."""
    c = _config(config)
    s = _pos(sigma_v, "sigma_v")
    mu = _real(mean_v, "mean_v")
    tol = _frac(rel_tol, "rel_tol", 1.0)
    d = c.step_v
    psat, pclip = _gauss_clip(mu, s, c)
    pq = (1.0 - psat) * d * d / 12.0
    perr = pq + pclip
    psig = s * s + mu * mu
    alpha = d / s
    bound = model_deviation_bound(alpha).error_power_rel
    over = psat > DEFAULT_P_SAT_MAX
    if bound <= tol:
        st, why = VALID, (f"alpha = {alpha:.4g}: worst-case deviation of the error power {bound:.3g} <= rel_tol = {tol:g}"
                          + ("; overload: clipping part exact, quantization part MODEL (bound not proven under overload)"
                             if over else ""))
    else:
        st, why = OUT_OF_VALIDITY, (f"sigma_v too small relative to the step: alpha = {alpha:.4g}, deviation bound "
                                    f"{bound:.3g} > rel_tol = {tol:g} (H1/H2 fail)")
    return SQNRModel("gaussian", s, mu, d, psig, pq, pclip, perr, _db(psig / perr) if perr > 0 else math.inf, psat,
                     "overload" if over else "no_overload", st, why, bound, not over, tol, _db(psig / (d * d / 12.0)),
                     GAUSSIAN_HYPOTHESIS)


def sqnr_sweep(kind, levels_v, config, **kw):
    """Tuple of SQNRModel over `levels_v` (amplitudes for kind 'sine', sigmas for 'gaussian'): SQNR versus input level,
    including the saturation region. kw: offset_v / mean_v and rel_tol as the single-level functions."""
    f = {"sine": sine_sqnr_model, "gaussian": gaussian_sqnr_model}.get(kind)
    if f is None:
        raise ValueError(f"kind must be 'sine' or 'gaussian', got {kind!r}")
    lv = _means(levels_v, "levels_v")
    return tuple(f(float(v), config, **kw) for v in lv)


def sine_quantization_power_series_v2(amplitude_v, config, *, offset_v=0.0, n_terms=SINE_SERIES_TERMS):
    """Refined (no-overload) mean-square quantization error of x = offset + A sin(theta), theta uniform (DERIVED):
    Delta^2/12 + (Delta^2/pi^2) sum_{m<=M} (-1)^m J0(m a A) cos(m a offset) / m^2, a = 2 pi / Delta. Returns (value V^2,
    rigorous truncation bound (Delta^2/pi^2)/M... = Delta^2/(pi^2 M) since |J0|, |cos| <= 1). Refused under overload."""
    from scipy.special import j0
    c = _config(config)
    a_ = _pos(amplitude_v, "amplitude_v")
    off = _real(offset_v, "offset_v")
    if isinstance(n_terms, bool) or not isinstance(n_terms, (int, np.integer)) or n_terms < 1:
        raise ValueError(f"n_terms must be an integer >= 1, got {n_terms!r}")
    d = c.step_v
    frac, _ = _sine_clip(a_, off, c)
    if frac > 0.0:
        raise ValueError("amplitude_v / offset_v: the waveform overloads the quantizer; the series assumes no overload")
    m = np.arange(1, int(n_terms) + 1, dtype=float)
    z = 2.0 * math.pi / d
    ph = np.mod(m * z * off, 2.0 * math.pi)
    s = np.sum(((-1.0) ** m) * j0(m * z * a_) * np.cos(ph) / m ** 2)
    return d * d / 12.0 + (d * d / math.pi ** 2) * float(s), d * d / (math.pi ** 2 * int(n_terms))


# ------------------------------------------------------------------------------------------- seeded Stage 6 realizations
@dataclass(frozen=True, eq=False)
class RealizationStats:
    """Statistics of ONE seeded Stage 6 realization quantized with the 7.1 quantizer (kind estimate; SYNTHETIC).
    error_* use e = level - observable; output_error_power_v2 = mean((level - deterministic)^2);
    noise_increase_db_measured = 10 log10(output_error_power / mean(noise^2)) (paired samples, -inf if the output error is
    zero); noise_increase_db_vs_expected uses the declared sigma^2 instead. se: sample-based standard errors that ASSUME
    independent samples (diagnostic lag1_noise_autocorrelation / iid_check; subsample with `stride`); the two correlation
    entries use the data-based influence-function (delta-method) SE of `correlation_standard_error`, valid because it does
    not assume e independent of x (e is a deterministic function of x). model: QuantNoiseModel
    for the declared sigma; exact: pooled Gaussian-series reference (None under overload or alpha > ALPHA_SERIES_MAX).
    error_lag1_autocorrelation / error_whiteness_check: measured whiteness diagnostic of the error (H5): PASS if
    |lag-1| <= IID_Z/sqrt(n), SUSPECT above, NOT_EVALUATED if the error is constant; it detects the oversampled-correlated-noise
    failure (a lag-1-only diagnostic, like iid_check). Use `quantization_whiteness` for the exact prediction."""
    config: object
    seed: int
    n_total: int
    n_used: int
    stride: int
    n_excluded_warm_up: int
    n_saturated: int
    sigma_expected_v: float
    alpha: float
    error_mean_v: float
    error_variance_v2: float
    error_power_v2: float
    error_input_correlation: float
    error_noise_correlation: float
    noise_power_measured_v2: float
    output_error_power_v2: float
    noise_increase_db_measured: float
    noise_increase_db_vs_expected: float
    measured_sqnr_db: float
    se: MappingProxyType
    lag1_noise_autocorrelation: float
    iid_check: str
    model: QuantNoiseModel
    exact: object
    adc_output: object
    error_lag1_autocorrelation: float = math.nan
    error_whiteness_check: str = "NOT_EVALUATED"
    kinds: MappingProxyType = MappingProxyType({"all_measured_fields": "estimate (one realization, SYNTHETIC)",
                                               "model": "model_prediction", "exact": "expected_value"})
    units: MappingProxyType = UNITS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE


def _corr(u, v):
    su, sv = float(np.std(u)), float(np.std(v))
    if su == 0.0 or sv == 0.0:
        return math.nan
    return float(np.mean((u - np.mean(u)) * (v - np.mean(v))) / (su * sv))


def correlation_standard_error(u, v) -> float:
    """Data-based standard error of the sample correlation of u and v from the influence function (delta method; DERIVED):
    rho_hat = m_uv / sqrt(m_uu m_vv) has the influence function psi = z_u z_v - (rho/2)(z_u^2 + z_v^2) in standardized values,
    so SE = std(psi, ddof=1)/sqrt(n). Needs independent PAIRS (u_i, v_i) only: it does NOT assume u and v independent, which
    the textbook (1 - rho^2)/sqrt(n) does and which fails when v is a deterministic function of u (the quantization error
    against its input: 5 % to 89 % too small for alpha 2..6). nan if either series is constant or n < 3."""
    u = np.asarray(u, dtype=float).ravel()
    v = np.asarray(v, dtype=float).ravel()
    if u.size != v.size:
        raise ValueError("u and v must have the same length")
    n = u.size
    if n < 3:
        return math.nan
    su, sv = float(np.std(u)), float(np.std(v))
    if su == 0.0 or sv == 0.0:
        return math.nan
    zu = (u - np.mean(u)) / su
    zv = (v - np.mean(v)) / sv
    r = float(np.mean(zu * zv))
    psi = zu * zv - 0.5 * r * (zu * zu + zv * zv)
    return float(np.std(psi, ddof=1) / math.sqrt(n))


def measure_realization(obs, config, *, stride=1, exclude_warm_up=True, rel_tol=DEFAULT_REL_TOL,
                        p_sat_max=DEFAULT_P_SAT_MAX) -> RealizationStats:
    """Quantize `obs.observable_v` (an if_noise_paths.ObservableIF: deterministic + filtered noise, seeded) with
    adc.quantize and measure the error statistics. exclude_warm_up drops the samples flagged in obs.noise_warm_up (a
    'rest' start is not yet stationary); stride keeps every stride-th remaining sample (use a stride at which the noise is
    decorrelated; the independence of the retained samples is only DIAGNOSED here, never assumed). Masked (NaN)
    observables, fewer than MIN_SAMPLES retained samples, or a non-ObservableIF are refused."""
    c = _config(config)
    if not isinstance(obs, _np.ObservableIF):
        raise ValueError("obs must be an if_noise_paths.ObservableIF")
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or int(stride) < 1:
        raise ValueError(f"stride must be an integer >= 1, got {stride!r}")
    stride = int(stride)
    if np.any(obs.masked):
        raise ValueError("obs has masked (non-finite deterministic) samples: refuse; mask them before quantizing")
    keep = ~np.asarray(obs.noise_warm_up, dtype=bool) if exclude_warm_up else np.ones(obs.t_s.size, dtype=bool)
    idx = np.flatnonzero(keep)[::stride]
    if idx.size < MIN_SAMPLES:
        raise ValueError(f"only {idx.size} samples retained (< {MIN_SAMPLES}): lower stride or lengthen the record")
    n_excl = int(obs.t_s.size - np.count_nonzero(keep))
    out = _adc.quantize(obs.observable_v[idx], c, t_s=obs.t_s[idx])
    x, e, y = out.x_v, out.error_v, out.level_v
    s = obs.deterministic_v[idx]
    nz = obs.noise_v[idx]
    n = int(idx.size)
    sigma = math.sqrt(float(obs.noise_variance_v2))
    e2 = e * e
    v_e = float(np.var(e, ddof=1))
    ec = e - np.mean(e)
    m4 = float(np.mean(ec ** 4))
    rho = _corr(e, x)
    u = (y - s) ** 2
    v = nz * nz
    p_out = float(np.mean(u))
    p_noise = float(np.mean(v))
    ratio = p_out / p_noise
    se_ratio = float(np.std(u - ratio * v, ddof=1) / (math.sqrt(n) * p_noise))
    inc = _db(ratio)
    se_inc = (10.0 / math.log(10.0)) * se_ratio / ratio if ratio > 0.0 else math.nan
    lag1 = _corr(nz[:-1], nz[1:])
    iid = "PASS" if abs(lag1) <= IID_Z / math.sqrt(n) else "SUSPECT"
    lag1_e = _corr(e[:-1], e[1:])
    white = "NOT_EVALUATED" if not math.isfinite(lag1_e) else ("PASS" if abs(lag1_e) <= IID_Z / math.sqrt(n) else "SUSPECT")
    se = MappingProxyType({
        "error_power_v2": float(np.std(e2, ddof=1) / math.sqrt(n)),
        "error_variance_v2": math.sqrt(max(m4 - v_e * v_e, 0.0) / n),
        "error_input_correlation": correlation_standard_error(e, x),
        "error_noise_correlation": correlation_standard_error(e, nz),
        "noise_increase_db": se_inc})
    model = noise_model(sigma, c, mean_v=s, rel_tol=rel_tol, p_sat_max=p_sat_max)
    exact = None
    if out.n_saturated == 0 and c.step_v / sigma <= ALPHA_SERIES_MAX and model.overload_probability <= p_sat_max:
        exact = gaussian_error_moments(s, sigma, c)
    return RealizationStats(
        config=c, seed=obs.seed, n_total=int(obs.t_s.size), n_used=n, stride=stride, n_excluded_warm_up=n_excl,
        n_saturated=out.n_saturated, sigma_expected_v=sigma, alpha=c.step_v / sigma, error_mean_v=float(np.mean(e)),
        error_variance_v2=v_e, error_power_v2=float(np.mean(e2)), error_input_correlation=rho,
        error_noise_correlation=_corr(e, nz), noise_power_measured_v2=p_noise, output_error_power_v2=p_out,
        noise_increase_db_measured=inc, noise_increase_db_vs_expected=_db(p_out / (sigma * sigma)),
        measured_sqnr_db=_adc.measured_sqnr_db(out), se=se, lag1_noise_autocorrelation=lag1, iid_check=iid,
        model=model, exact=exact, adc_output=out, error_lag1_autocorrelation=lag1_e, error_whiteness_check=white)


def config_for_alpha(sigma_v, alpha, n_bits, input_range="bipolar") -> _adc.ADCConfig:
    """ADCConfig (EXAMPLE) whose step is exactly Delta = alpha * sigma (up to the rounding of the power-of-two scaling):
    V_ref = alpha sigma 2^(N-1) (bipolar, FS = 2 V_ref) or alpha sigma 2^N (unipolar). A helper to place a Stage 6 noise of
    standard deviation sigma_v at a chosen Delta/sigma; the full scale it implies must be checked against the signal."""
    s = _pos(sigma_v, "sigma_v")
    al = _pos(alpha, "alpha")
    nb = _adc._bits(n_bits)
    if input_range not in _adc.RANGES:
        raise ValueError(f"input_range must be one of {_adc.RANGES}, got {input_range!r}")
    vref = al * s * (2.0 ** (nb - 1) if input_range == "bipolar" else 2.0 ** nb)
    return _adc.ADCConfig(nb, vref, input_range)
