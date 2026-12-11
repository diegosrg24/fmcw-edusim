"""Stage 8 - DSP, increment 8.2: frequency estimation on SIMPLE signals, TIME DOMAIN ONLY. SYNTHETIC.

Plan: docs/ROADMAP.md, Stage 8, item 8.2. Record: build_stage8/8.1_8.2/IMPLEMENTATION_NOTES.md. Input: a
`dsp_record.SampledRecord` (the DFT is item 8.3 and is NOT used here as an estimator).

ESTIMATORS (both single-tone; a claim of several tones is REFUSED, `Stage8Refusal.parameter == 'n_tones'`).
  (a) `zero_crossing_frequency`: zero-crossing period estimate of a REAL record with linear interpolation of every crossing.
      The crossings (both directions) alternate; the first and last of an ODD number m' of crossings are of the same type,
      so f_hat = ((m' - 1) / 2) / (t_last - t_first) (exact count of whole periods). MODEL approximation: one tone, level
      known (`reference`), no spurious crossings (noise small against the tone); numerical discretization: the secant
      crossing of a sine differs from the true one by at most `interpolation_bias_bound_s` (DERIVED for a noise-free sine,
      leading order 0.0160 (w Ts)^3 / w, evaluated here numerically from the exact secant formula).
  (b) `fit_tone`: non-linear least squares. At a given f the linear least squares for (a, b[, c]) of
      x[n] = a cos(2 pi f n T) + b sin(2 pi f n T) [+ c] is solved exactly; the profile cost is minimised over f by a coarse
      1-D grid search (step = bin / grid_oversampling, direct sums, no FFT, no peak interpolation) followed by a bounded Brent
      refinement. For an I/Q record z[n] = alpha exp(j 2 pi f n T) + w (complex alpha) the same procedure is exact:
      cost = |sum z[n] exp(-j 2 pi f n T)|^2 / N.
  Domain / aliasing (always reported): a REAL record defines the frequency only in [0, f_s/2] (the alias of f + m f_s and of
  -f + m f_s); an I/Q record in (-f_s/2, f_s/2]. `alias_ambiguity = True` and `alias_period_hz = f_s` are returned in both
  cases: the record cannot distinguish f from f + m f_s. The sign convention is that of z[n] = exp(+j 2 pi f n T)
  (f > 0 is a counter-clockwise rotation); which sign a Stage 5 beat has is DETERMINED BY EVALUATING Stage 5, not assumed here.

CRAMER-RAO BOUND (CRB) - definitions, units, hypotheses (DERIVED here; numerically verified against the exact Fisher matrix).
  Sampling interval T = 1 / f_s (s). Samples n = 0 ... N-1 at t = n T. Observation duration T_obs = N T (s). f in Hz.
  REAL tone:     x[n] = A cos(2 pi f n T + phi) + w[n];       w white, real, Gaussian, variance sigma^2 (V^2) per sample, KNOWN;
  COMPLEX tone:  z[n] = A exp(j(2 pi f n T + phi)) + w[n];    w circular complex Gaussian, E|w|^2 = sigma_c^2 (sigma_c^2 / 2 per
                 component), KNOWN; for an I/Q pair of two independent real channels sigma_c^2 = sigma_I^2 + sigma_Q^2.
  UNKNOWN deterministic parameters: A (> 0, V), phi (rad), f (Hz) (A and phi are nuisance parameters; f is estimated; with
  `fit_dc` of the real fit a fourth unknown, a DC level c, is added to the real model).
  Bound (unbiased estimators): var(f_hat) >= [I(theta)^-1]_ff, I = Fisher information matrix of (A, phi, f), Hz^2.
    complex, EXACT:           CRB = 6 sigma_c^2 / ((2 pi)^2 A^2 T^2 N (N^2 - 1))
    real, ASYMPTOTIC closed form (f well away from 0 and f_s/2): CRB = 24 sigma^2 / ((2 pi)^2 A^2 T^2 N (N^2 - 1))
  (T^2 N (N^2 - 1) = T_obs^2 (N^2 - 1) / N). The real closed form neglects the interaction with the mirror line at -f. Deviation
  from the exact Fisher inverse (worst case over phi, EMPIRICAL, N = 16 ... 1024): near an edge ~ 0.24 / m^2 with m = distance to
  the edge in bins (f T_obs): 29 % at 1 bin, 6 % at 2 bins, 0.9 % at 5 bins; in the interior f / f_s in [0.1, 0.4] <= 5 / N (4.8 / N
  observed: 7 % at N = 64, 1.6 % at N = 256, < 1 % only for N >= 512; the value depends on phi and on 2 f N T mod 1). This module
  therefore uses the EXACT numerical Fisher inverse (`crb_frequency_exact`) as the CRB of the comparison and reports the closed
  form with its deviation (`closed_form_valid` when within `rel_tol`).
  The CRB is a lower bound for UNBIASED estimators only. The NLS estimator reaches it only ABOVE ITS THRESHOLD: below it,
  outliers (a wrong peak of the cost) dominate and the variance is far above the CRB. The threshold is stated in terms of the
  processing SNR N * SNR_line of ONE spectral line (SNR_line = A^2 / (4 sigma^2) for the line at +f of a real tone, A^2 / sigma_c^2
  for a complex tone: the signal-bin to noise-bin power ratio of a DFT is N * SNR_line): `NLS_THRESHOLD_NSNR`
  (EMPIRICAL, measured by Monte Carlo in the tests; not taken from a source). Below it, or within `GUARD_BINS` bins of 0 /
  f_s/2 for a real record, the comparison is NOT_EVALUATED with the reason. Source status (library, read-only; build_stage8/lit/LITERATURE_STATUS.md, paraphrase and
  page numbers only): Richards (2nd ed.), Sec. 7.2.2 "CRLB for Sinusoid Parameters", PDF pp. 573-575 treats the uniformly sampled
  COMPLEX sinusoid in complex WGN with A, phi and f all unknown; its equations (7.57)-(7.64) were read visually by the literature
  task (CONFIRMED there; the exact complex formula above reproduces (7.63) against the numerical Fisher inverse, the large-N form is
  its (7.64)); this module's own prose check here covers the text layer only (N^3 law, resolution 1 / (N T_s)). The REAL-tone
  formula and the finite-N exact Fisher inverse for a real tone are NOT in the library (DERIVED here, numerically verified in
  tests/test_stage8_tone.py; UNVERIFIED as a source claim); Rife & Boorstyn (1974) appears only as a reference entry (PDF p. 636),
  its content was NOT consulted. The derivation (Fisher information of a Gaussian signal in white noise) stands as DERIVED.
  Noise variance of a quantized record: sigma^2 + Delta^2 / 12 per channel ONLY when the Stage 7.3 validity status carried by
  the record is VALID (`effective_noise_variance`); otherwise NOT_EVALUATED.

STATISTICAL COMPARISON (`mc_efficiency`): M independent estimates give the sample variance s^2; for (nearly) Gaussian
estimates var(s^2) = 2 sigma^4 / (M - 1), so the standard error of s^2 / CRB is ratio * sqrt(2 / (M - 1)) (DERIVED). The
sample kurtosis-based standard error is reported as well. Bias and its standard error std / sqrt(M) are reported.

NO certified accuracy bound is produced: the uncertainty statements are MODEL (CRB) values with the hypotheses above.
`input_certified` of the record is carried by every result. SYNTHETIC; no hardware claim.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from scipy.optimize import minimize_scalar

from . import dsp_record as _rec
from .dsp_record import SampledRecord, Stage8Refusal

LABEL = "SYNTHETIC"
GUARD_BINS = 3.0                  # real records: |f| and |f_s/2 - f| must exceed GUARD_BINS / T_obs for the comparison (see docstring)
NLS_THRESHOLD_NSNR = 50.0         # EMPIRICAL (conservative): N * SNR_line (linear, ~17 dB) above which the NLS variance follows the CRB
CONSISTENCY_TOL = 0.1             # POLICY: relative spread of the whole-period intervals above which the zero-crossing estimate is SUSPECT
MAX_GLOBAL_OPS = 2.0e8            # numerical bound of the global grid search (grid points x N); beyond it give `f_bracket_hz`
_CHUNK_ELEMENTS = 4_000_000
CIRCULARITY_TOL = 0.05            # DERIVED + POLICY: I/Q channel variances must satisfy |vI - vQ| / (vI + vQ) <= 0.05. With asymmetry
#                                   a = (vI - vQ)/(vI + vQ), the true non-circular Fisher CRB / circular value ~ 1 - a^2 (finite-difference
#                                   Fisher check: a = 0.6 -> 0.632, a = 0.8 -> 0.354), so a = 0.05 changes the CRB by ~ 0.25 %
DEFAULT_REL_TOL = 0.05            # POLICY: relative deviation tolerated for the closed-form CRB
NOISE_STATUSES = ("EVALUATED", "NOT_EVALUATED")

HYPOTHESES = MappingProxyType({
    "signal": "single deterministic tone (A, phi, f unknown); several tones REFUSED",
    "noise": "white, Gaussian, zero mean, variance KNOWN (real: sigma^2; complex circular: sigma_c^2 = sigma_I^2 + sigma_Q^2)",
    "quantization": "sigma^2 + Delta^2/12 per channel only when the Stage 7.3 validity status is VALID, else NOT_EVALUATED",
    "crb": "lower bound for UNBIASED estimators; exact numerical Fisher inverse (complex: closed form is exact; real: closed form "
           "asymptotic)",
    "nls": "attains the CRB only above its threshold processing SNR (EMPIRICAL) and away from 0 and f_s/2 (real record)",
    "uncertainty": "MODEL (CRB-type) values and exact bin spacing only; NO certified accuracy bound",
})
UNITS = MappingProxyType({"f_hz": "Hz", "fs_hz": "Hz", "crb_hz2": "Hz^2", "amplitude_v": "V", "noise_variance_v2": "V^2",
                          "phase_rad": "rad (cos phase at n = 0, the first sample)", "t_obs_s": "s", "bin_spacing_hz": "Hz"})


# ------------------------------------------------------------------------------------------------------- result types
@dataclass(frozen=True)
class ToneEstimate:
    """A single-tone frequency estimate. domain: 'real: [0, f_s/2]' or 'iq: (-f_s/2, f_s/2]'. alias_ambiguity (always True:
    f and f + m f_s are indistinguishable) with alias_period_hz = f_s. amplitude_v / phase_rad / dc_v / residual_rms_v are
    NLS outputs (None for the zero-crossing estimator; the phase is that of cos(2 pi f n T + phi) at n = 0 for a real record
    and of exp(j(2 pi f n T + phi)) for I/Q). status EVALUATED or SUSPECT (see warnings). details: method-specific values.
    input_certified / input_status: those of the record, never promoted. SYNTHETIC."""
    method: str
    f_hz: float
    fs_hz: float
    domain: str
    alias_ambiguity: bool
    alias_period_hz: float
    is_iq: bool
    n: int
    t_obs_s: float
    bin_spacing_hz: float
    amplitude_v: object
    phase_rad: object
    dc_v: object
    residual_rms_v: object
    status: str
    warnings: tuple
    details: MappingProxyType
    input_certified: bool
    input_status: object
    hypotheses: MappingProxyType = HYPOTHESES
    units: MappingProxyType = UNITS
    label: str = LABEL


@dataclass(frozen=True)
class NoiseVariance:
    """Total noise variance of the record for the CRB (V^2; complex: sigma_c^2). status EVALUATED / NOT_EVALUATED (reason).
    source states how it was obtained (declared by the caller, or sigma^2 + Delta^2/12 per channel under 7.3 VALID)."""
    status: str
    variance_v2: float
    source: str
    reason: str


@dataclass(frozen=True)
class CRBResult:
    """Frequency CRB for the record's tone (see the module docstring for the model, units and hypotheses). status: CRB
    EVALUATED or NOT_EVALUATED (reason; values NaN). crb_hz2 = exact numerical Fisher inverse; crb_closed_hz2 = closed form with
    its relative deviation and `closed_form_valid` (|deviation| <= rel_tol). comparison_status: whether an estimator's
    variance may be compared with it (EVALUATED only for status EVALUATED and N * SNR_line >= NLS_THRESHOLD_NSNR). f_bins =
    f T_obs. SYNTHETIC; MODEL values."""
    status: str
    reason: str
    comparison_status: str
    comparison_reason: str
    kind: str
    f_hz: float
    fs_hz: float
    n: int
    t_obs_s: float
    amplitude_v: float
    noise_variance_v2: float
    noise_source: str
    crb_hz2: float
    crb_std_hz: float
    crb_closed_hz2: float
    closed_form_deviation: float
    closed_form_valid: bool
    rel_tol: float
    snr_line: float
    n_snr: float
    threshold_n_snr: float
    f_bins: float
    guard_bins: float
    input_certified: bool
    input_status: object
    hypotheses: MappingProxyType = HYPOTHESES
    units: MappingProxyType = UNITS
    label: str = LABEL


@dataclass(frozen=True)
class MCResult:
    """Monte Carlo comparison of M frequency estimates with a CRB. variance_ratio = s^2 / CRB, se_ratio = ratio sqrt(2/(M-1))
    (Gaussian), se_ratio_kurtosis (sample-kurtosis based), bias_hz with se_bias_hz = s / sqrt(M). status NOT_EVALUATED when the
    CRB comparison is NOT_EVALUATED (the numbers are still reported, labelled)."""
    status: str
    reason: str
    m: int
    mean_hz: float
    bias_hz: object
    se_bias_hz: float
    variance_hz2: float
    crb_hz2: float
    variance_ratio: float
    se_ratio: float
    se_ratio_kurtosis: float
    label: str = LABEL


# ----------------------------------------------------------------------------------------------------------- helpers
def _check_record(record):
    if not isinstance(record, SampledRecord):
        raise Stage8Refusal("record", "must be a dsp_record.SampledRecord")
    return record


def _check_tones(n_tones):
    if isinstance(n_tones, bool) or not isinstance(n_tones, (int, np.integer)) or int(n_tones) != 1:
        raise Stage8Refusal("n_tones", f"only a single tone is supported (n_tones = 1), got {n_tones!r}: several tones need a "
                            "multi-tone model (not in 8.2)")


def _domain(record):
    return "iq: (-f_s/2, f_s/2]" if record.is_iq else "real: [0, f_s/2]"


def interpolation_bias_bound_s(f_hz, fs_hz) -> float:
    """Largest error (s) of the linearly interpolated zero crossing of a NOISE-FREE sine A sin(2 pi f (t - t*)) sampled at
    f_s, over the position of the crossing between two samples. Exact secant formula: with u1 = -a theta, u2 = (1 - a)
    theta, theta = 2 pi f / f_s, a in (0, 1): u_c = (u1 sin u2 - u2 sin u1) / (sin u2 - sin u1), error = |u_c| / (2 pi f).
    Leading order for small theta: 0.0160 theta^3 / (2 pi f) (maximum of a (1 - a) (1 - 2a) / 6 is 1 / (36 sqrt 3))."""
    f = float(f_hz)
    fs = float(fs_hz)
    if not (math.isfinite(f) and math.isfinite(fs) and fs > 0.0 and 0.0 < f < 0.5 * fs):
        raise Stage8Refusal("f_hz", f"need 0 < f < f_s/2, got f = {f_hz!r}, f_s = {fs_hz!r}")
    th = 2.0 * math.pi * f / fs
    a = np.linspace(1e-6, 1.0 - 1e-6, 20001)
    u1, u2 = -a * th, (1.0 - a) * th
    den = np.sin(u2) - np.sin(u1)
    uc = (u1 * np.sin(u2) - u2 * np.sin(u1)) / den
    return float(np.max(np.abs(uc))) / (2.0 * math.pi * f)


# ----------------------------------------------------------------------------------------------- (a) zero crossings
def zero_crossing_frequency(record, *, reference="zero", n_tones=1) -> ToneEstimate:
    """Zero-crossing period estimate of a REAL record (linear interpolation of each crossing). `reference`: 'zero' (level 0 V),
    'mean' (the record mean, an explicit choice) or a finite number (V). Refuses an I/Q record ('record'), several tones
    ('n_tones'), a bad reference ('reference') and fewer than three crossings ('record': less than one whole period observed).
    status SUSPECT when the whole-period intervals scatter by more than CONSISTENCY_TOL (spurious crossings from noise, a second
    component, or a tone near f_s/2). The estimate lies in [0, f_s/2]; alias_ambiguity = True."""
    rec = _check_record(record)
    _check_tones(n_tones)
    if rec.is_iq:
        raise Stage8Refusal("record", "zero-crossing frequency is defined for a real record; an I/Q record has no sign "
                            "changes to count (use fit_tone)")
    x = np.asarray(rec.samples, dtype=float)
    if isinstance(reference, str):
        if reference == "zero":
            level = 0.0
        elif reference == "mean":
            level = float(np.mean(x))
        else:
            raise Stage8Refusal("reference", f"must be 'zero', 'mean' or a finite number, got {reference!r}")
    elif isinstance(reference, bool) or not isinstance(reference, (int, float, np.integer, np.floating)) or not math.isfinite(
            float(reference)):
        raise Stage8Refusal("reference", f"must be 'zero', 'mean' or a finite number, got {reference!r}")
    else:
        level = float(reference)
    y = x - level
    pos = y >= 0.0
    k = np.flatnonzero(pos[:-1] != pos[1:])
    if k.size < 3:
        raise Stage8Refusal("record", f"{k.size} crossing(s) found: at least 3 (one whole period) are needed; lengthen the record "
                            "or check the reference level")
    t = rec.t_s
    frac = (0.0 - y[k]) / (y[k + 1] - y[k])
    tc = t[k] + (t[k + 1] - t[k]) * frac
    m = int(k.size) if k.size % 2 == 1 else int(k.size) - 1
    tc = tc[:m]
    periods = (m - 1) // 2
    span = float(tc[-1] - tc[0])
    f_hat = periods / span
    whole = tc[2:] - tc[:-2]
    pmean = float(np.mean(whole))
    spread = float(np.max(np.abs(whole - pmean)) / pmean)
    warns, status = [], "EVALUATED"
    if spread > CONSISTENCY_TOL:
        status = "SUSPECT"
        warns.append(f"whole-period intervals scatter by {spread:.3g} > {CONSISTENCY_TOL}: spurious crossings (noise), several "
                     "components or a tone close to f_s/2; the single-tone hypothesis is doubtful")
    bound = math.nan
    if 0.0 < f_hat < 0.5 * rec.fs:
        bound = interpolation_bias_bound_s(f_hat, rec.fs)
    if f_hat >= 0.25 * rec.fs:
        warns.append(f"f_hat = {f_hat:.6g} Hz is above f_s/4: fewer than 4 samples per period; the interpolation bias bound "
                     "grows as (f/f_s)^3 and aliasing is likely (alias_ambiguity)")
    if not rec.input_certified:
        warns.append(_rec.NOT_CERTIFIED_NOTE)
    det = {"n_crossings": int(k.size), "n_crossings_used": m, "n_periods": periods, "reference_level_v": level,
           "period_s": span / periods, "crossing_times_s": _rec._ro(tc), "interval_spread": spread,
           "interpolation_bias_bound_s": bound,
           "frequency_error_bound_hz_noise_free": (2.0 * bound * f_hat / span if math.isfinite(bound) else math.nan),
           "hypotheses": "one tone; level known; noise small (no spurious crossings); error bound is for a NOISE-FREE sine",
           "resolution_hz": rec.bin_spacing}
    return ToneEstimate("zero_crossing", float(f_hat), rec.fs, _domain(rec), True, rec.fs, False, rec.N, rec.T_obs,
                        rec.bin_spacing, None, None, None, None, status, tuple(warns), MappingProxyType(det),
                        rec.input_certified, rec.input_status)


# ----------------------------------------------------------------------------------------------- (b) NLS tone fit
def _energy_real(x, f, T, fit_dc):
    """Explained power x^T P x of the LS fit of [cos, sin(, 1)] at the frequencies f (1-D), direct sums."""
    n = np.arange(x.size, dtype=float)
    out = np.empty(f.size)
    p = 3 if fit_dc else 2
    step = max(1, _CHUNK_ELEMENTS // x.size)
    for i in range(0, f.size, step):
        fi = f[i:i + step]
        arg = (2.0 * math.pi * T) * fi[:, None] * n[None, :]
        c, s = np.cos(arg), np.sin(arg)
        g = np.empty((fi.size, p, p))
        r = np.empty((fi.size, p))
        g[:, 0, 0] = np.einsum("ij,ij->i", c, c)
        g[:, 1, 1] = np.einsum("ij,ij->i", s, s)
        g[:, 0, 1] = g[:, 1, 0] = np.einsum("ij,ij->i", c, s)
        r[:, 0] = c @ x
        r[:, 1] = s @ x
        if fit_dc:
            g[:, 0, 2] = g[:, 2, 0] = c.sum(axis=1)
            g[:, 1, 2] = g[:, 2, 1] = s.sum(axis=1)
            g[:, 2, 2] = x.size
            r[:, 2] = x.sum()
        out[i:i + fi.size] = np.einsum("ij,ij->i", r, np.linalg.solve(g, r[:, :, None])[:, :, 0])
    return out


def _energy_complex(z, f, T):
    """|sum z[n] exp(-j 2 pi f n T)|^2 / N at the frequencies f (direct sums; the LS explained power of a complex tone)."""
    n = np.arange(z.size, dtype=float)
    out = np.empty(f.size)
    step = max(1, _CHUNK_ELEMENTS // z.size)
    for i in range(0, f.size, step):
        fi = f[i:i + step]
        arg = (2.0 * math.pi * T) * fi[:, None] * n[None, :]
        v = np.exp(-1j * arg) @ z
        out[i:i + fi.size] = (v.real ** 2 + v.imag ** 2) / z.size
    return out


def fit_tone(record, *, f_bracket_hz=None, n_tones=1, fit_dc=False, grid_oversampling=4.0) -> ToneEstimate:
    """Non-linear least-squares single-tone fit (real: a cos + b sin [+ c]; I/Q: complex amplitude). Coarse 1-D grid of step
    bin / grid_oversampling over the whole domain (real (0, f_s/2), I/Q (-f_s/2, f_s/2]) or over `f_bracket_hz = (lo, hi)`,
    then a bounded Brent refinement inside +-1 step. Refusals (`Stage8Refusal.parameter`): 'n_tones', 'fit_dc' (I/Q), 'record'
    (N < 4, or N < 5 with fit_dc), 'grid_oversampling', 'f_bracket_hz' (outside the domain, or a global search above
    MAX_GLOBAL_OPS grid points x N). The estimate is the alias in the domain (alias_ambiguity = True). A real estimate within
    GUARD_BINS of 0 or f_s/2 is flagged (`edge`), and NOT_EVALUATED against the CRB. details: n_grid, step_hz, refine_iterations,
    explained_fraction (explained power / sum of squares), sigma_hat_v (residual RMS corrected for the fitted parameters)."""
    rec = _check_record(record)
    _check_tones(n_tones)
    if not isinstance(fit_dc, bool):
        raise Stage8Refusal("fit_dc", f"must be a bool, got {fit_dc!r}")
    if isinstance(grid_oversampling, bool) or not isinstance(grid_oversampling, (int, float, np.integer, np.floating)) or not (
            math.isfinite(float(grid_oversampling)) and float(grid_oversampling) >= 1.0):
        raise Stage8Refusal("grid_oversampling", f"must be a finite number >= 1, got {grid_oversampling!r}")
    if rec.is_iq and fit_dc:
        raise Stage8Refusal("fit_dc", "a DC offset of an I/Q record is an I/Q offset (not in 8.1-8.11: no imbalance / offset "
                            "correction); not fitted")
    p_lin = 3 if fit_dc else 2
    if rec.N < p_lin + 2:
        raise Stage8Refusal("record", f"N = {rec.N}: the fit has {p_lin + 1} unknowns, need N >= {p_lin + 2}")
    fs, n, T = rec.fs, rec.N, 1.0 / rec.fs
    h = rec.bin_spacing / float(grid_oversampling)
    iq = rec.is_iq
    lo_dom, hi_dom = (-0.5 * fs, 0.5 * fs) if iq else (0.0, 0.5 * fs)
    if f_bracket_hz is None:
        lo, hi = (lo_dom + h, hi_dom) if iq else (h, hi_dom - h)
        glob = True
    else:
        try:
            lo, hi = (float(f_bracket_hz[0]), float(f_bracket_hz[1]))
        except (TypeError, ValueError, IndexError):
            raise Stage8Refusal("f_bracket_hz", f"must be a pair (lo, hi) in Hz, got {f_bracket_hz!r}") from None
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi and lo >= lo_dom and hi <= hi_dom):
            raise Stage8Refusal("f_bracket_hz", f"need lo < hi inside the domain [{lo_dom}, {hi_dom}] Hz, got ({lo!r}, {hi!r})")
        if not iq:
            lo, hi = max(lo, h), min(hi, hi_dom - h)
            if not lo < hi:
                raise Stage8Refusal("f_bracket_hz", "the bracket lies on an edge (0 or f_s/2) where the real fit is singular")
        glob = False
    n_grid = int(math.floor((hi - lo) / h)) + 1
    if n_grid * n > MAX_GLOBAL_OPS:
        raise Stage8Refusal("f_bracket_hz", f"the grid search needs {n_grid} x {n} = {n_grid * n:.3g} > {MAX_GLOBAL_OPS:.3g} "
                            "terms: give f_bracket_hz (a bracket around the tone) or a shorter record")
    fgrid = lo + h * np.arange(n_grid)
    x = np.asarray(rec.samples)
    energy = (lambda f: _energy_complex(x, f, T)) if iq else (lambda f: _energy_real(x, f, T, fit_dc))
    eg = energy(fgrid)
    j = int(np.argmax(eg))
    f0 = float(fgrid[j])
    # refinement in the unit u = (f - f0) / h (so that Brent's relative tolerance acts on a O(1) variable)
    a_u, b_u = (-1.0, 1.0) if iq else (max(-1.0, (1e-3 * h - f0) / h), min(1.0, (hi_dom - 1e-3 * h - f0) / h))
    res = minimize_scalar(lambda u: -float(energy(np.array([f0 + u * h]))[0]), bounds=(a_u, b_u), method="bounded",
                          options={"xatol": 1e-13, "maxiter": 500})
    f_hat = f0 + float(res.x) * h
    if iq:
        # principal value in (-f_s/2, f_s/2]; a maximum located AT +-f_s/2 within the numerical resolution (1e-6 bin) is reported
        # as +f_s/2 (the closed end of the interval), never as -f_s/2
        f_hat = ((f_hat + 0.5 * fs) % fs) - 0.5 * fs
        if f_hat <= -0.5 * fs + 1e-6 * rec.bin_spacing:
            f_hat = min(f_hat + fs, 0.5 * fs)
    # LS amplitudes at f_hat
    ns = np.arange(n, dtype=float)
    arg = 2.0 * math.pi * f_hat * T * ns
    if iq:
        alpha = complex(np.sum(x * np.exp(-1j * arg)) / n)
        amp, phase, dc = abs(alpha), math.atan2(alpha.imag, alpha.real), None
        resid = x - alpha * np.exp(1j * arg)
        rms = math.sqrt(float(np.mean(np.abs(resid) ** 2)))
        sig = math.sqrt(2.0 * float(np.sum(np.abs(resid) ** 2)) / max(2 * n - 3, 1))   # sigma_c: 2 x per-component variance
        expl = float(np.sum(np.abs(alpha) ** 2 * n) / np.sum(np.abs(x) ** 2)) if np.any(x) else math.nan
    else:
        cols = [np.cos(arg), np.sin(arg)] + ([np.ones(n)] if fit_dc else [])
        H = np.stack(cols, axis=1)
        coef, *_ = np.linalg.lstsq(H, x, rcond=None)
        resid = x - H @ coef
        amp, phase = float(math.hypot(coef[0], coef[1])), float(math.atan2(-coef[1], coef[0]))
        dc = float(coef[2]) if fit_dc else None
        rms = math.sqrt(float(np.mean(resid ** 2)))
        sig = math.sqrt(float(np.sum(resid ** 2)) / max(n - (p_lin + 1), 1))
        expl = float(1.0 - np.sum(resid ** 2) / np.sum(x ** 2)) if np.any(x) else math.nan
    warns, status = [], "EVALUATED"
    edge = False
    if not iq:
        gbins = GUARD_BINS * rec.bin_spacing
        edge = bool(f_hat < gbins or (0.5 * fs - f_hat) < gbins)
        if edge:
            warns.append(f"real estimate {f_hat:.6g} Hz within {GUARD_BINS} bins ({gbins:.6g} Hz) of 0 or f_s/2: the mirror line at "
                         "-f biases the fit and the CRB comparison is NOT_EVALUATED")
    if not rec.input_certified:
        warns.append(_rec.NOT_CERTIFIED_NOTE)
    if not res.success:
        status = "SUSPECT"
        warns.append("the bounded Brent refinement did not report convergence")
    if glob and (j == 0 or j == n_grid - 1):
        warns.append("the coarse maximum lies at the end of the searched domain: the tone may lie at an edge (or the record is "
                     "not a single tone)")
    det = {"n_grid": n_grid, "step_hz": h, "coarse_f_hz": f0, "global_search": glob, "refine_converged": bool(res.success),
           "refine_iterations": int(res.nit), "explained_fraction": expl, "sigma_hat_v": sig, "edge": edge,
           "bin_spacing_hz": rec.bin_spacing, "resolution_hz": rec.bin_spacing, "fit_dc": fit_dc,
           "hypotheses": "one tone; the search is over the LS cost, not a spectrum; the estimate is an alias in the domain"}
    return ToneEstimate("nls", float(f_hat), fs, _domain(rec), True, fs, iq, n, rec.T_obs, rec.bin_spacing, float(amp),
                        float(phase), dc, float(rms), status, tuple(warns), MappingProxyType(det), rec.input_certified,
                        rec.input_status)


# ------------------------------------------------------------------------------------------------------------ CRB
def _pos(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)) or not (
            math.isfinite(float(x)) and float(x) > 0.0):
        raise Stage8Refusal(name, f"must be a finite number > 0, got {x!r}")
    return float(x)


def _nint(n):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 3:
        raise Stage8Refusal("n", f"must be an integer >= 3, got {n!r}")
    return int(n)


def crb_frequency_complex(amplitude_v, noise_variance_v2, fs_hz, n) -> float:
    """EXACT CRB (Hz^2) of the frequency of z[n] = A exp(j(2 pi f n T + phi)) + w[n], T = 1/f_s, N = n samples, w circular
    complex Gaussian with E|w|^2 = noise_variance_v2 (sigma_c^2): 6 sigma_c^2 / ((2 pi)^2 A^2 T^2 N (N^2 - 1))."""
    a, v, fs, n = _pos(amplitude_v, "amplitude_v"), _pos(noise_variance_v2, "noise_variance_v2"), _pos(fs_hz, "fs_hz"), _nint(n)
    T = 1.0 / fs
    return 6.0 * v / ((2.0 * math.pi) ** 2 * a * a * T * T * n * (n * n - 1.0))


def crb_frequency_real_closed(amplitude_v, noise_variance_v2, fs_hz, n) -> float:
    """ASYMPTOTIC closed-form CRB (Hz^2) of the frequency of x[n] = A cos(2 pi f n T + phi) + w[n] (w white real Gaussian,
    variance noise_variance_v2 = sigma^2 per sample): 24 sigma^2 / ((2 pi)^2 A^2 T^2 N (N^2 - 1)); valid for f well away from 0
    and f_s/2 (deviation from the exact Fisher inverse: see crb_frequency_exact)."""
    return 4.0 * crb_frequency_complex(amplitude_v, noise_variance_v2, fs_hz, n)


def crb_frequency_exact(kind, amplitude_v, noise_variance_v2, fs_hz, n, f_hz, phi_rad=0.0, fit_dc=False) -> float:
    """Exact numerical CRB (Hz^2): the (f, f) element of the inverse of the Fisher information matrix of (A, phi, f
    [, c]) built by finite sums over n = 0 ... N-1 (real: dmu/dA = cos psi, dmu/dphi = -A sin psi, dmu/df = -2 pi n T A sin
    psi, psi = 2 pi f n T + phi; I = sum g g^T / sigma^2; complex: the same with real and imaginary parts, noise variance
    sigma_c^2 / 2 per component). kind 'real' or 'complex'. Singular (refused, 'f_hz') at f = 0 or f_s/2 for a real tone."""
    if kind not in ("real", "complex"):
        raise Stage8Refusal("kind", f"must be 'real' or 'complex', got {kind!r}")
    a, v, fs, n = _pos(amplitude_v, "amplitude_v"), _pos(noise_variance_v2, "noise_variance_v2"), _pos(fs_hz, "fs_hz"), _nint(n)
    f, phi = float(f_hz), float(phi_rad)
    if not (math.isfinite(f) and math.isfinite(phi)):
        raise Stage8Refusal("f_hz", "f_hz and phi_rad must be finite")
    T = 1.0 / fs
    nn = np.arange(n, dtype=float)
    psi = 2.0 * math.pi * f * T * nn + phi
    if kind == "real":
        if not 0.0 < f < 0.5 * fs:
            raise Stage8Refusal("f_hz", f"a real tone needs 0 < f < f_s/2 (the Fisher matrix is singular at the edges), got {f!r}")
        g = [np.cos(psi), -a * np.sin(psi), -a * np.sin(psi) * (2.0 * math.pi * T * nn)]
        if fit_dc:
            g.append(np.ones(n))
        G = np.vstack(g)
        info = G @ G.T / v
        return float(np.linalg.inv(info)[2, 2])
    if fit_dc:
        raise Stage8Refusal("fit_dc", "not supported for a complex tone")
    # complex: mu = A e^{j psi}; d/dA = e^{j psi}; d/dphi = j A e^{j psi}; d/df = j A 2 pi n T e^{j psi}; per-component var v/2
    d = [np.exp(1j * psi), 1j * a * np.exp(1j * psi), 1j * a * (2.0 * math.pi * T * nn) * np.exp(1j * psi)]
    D = np.vstack(d)
    info = np.real(D @ D.conj().T) / (0.5 * v)
    return float(np.linalg.inv(info)[2, 2])


def effective_noise_variance(record, *, declared_total_variance_v2=None) -> NoiseVariance:
    """Noise variance of the record for the CRB. EITHER the caller DECLARES the total variance at the samples
    (`declared_total_variance_v2`, V^2; the caller owns that hypothesis, e.g. float arrays with known added noise), OR the
    record's Stage 7.3 information is used: sigma^2 + Delta^2 / 12 per channel ONLY when the 7.3 validity status is VALID
    (I/Q: sigma_c^2 = sum over I and Q). I/Q additionally needs the CIRCULAR-noise hypothesis of the CRB: the I and Q channel
    variances must agree within CIRCULARITY_TOL (relative asymmetry), else NOT_EVALUATED 'non-circular noise' (the circular
    value would not be a bound; a `declared_total_variance_v2` is the caller's own hypothesis and is not checked). Anything
    else is NOT_EVALUATED with the reason (never a silent fallback)."""
    rec = _check_record(record)
    st = rec.input_status
    if declared_total_variance_v2 is not None:
        v = _pos(declared_total_variance_v2, "declared_total_variance_v2")
        return NoiseVariance("EVALUATED", v, "declared by the caller (total variance at the samples; hypothesis of the caller)", "")
    if st.validity_7_3 != "VALID" or st.analog_noise_sigma_v is None:
        return NoiseVariance("NOT_EVALUATED", math.nan, "Stage 7.3", f"7.3 validity is {st.validity_7_3} ({st.validity_7_3_reason}): "
                             "the variance sigma^2 + Delta^2/12 is not a valid noise model here")
    per = {c: float(st.analog_noise_sigma_v[c]) ** 2 + rec.delta_v[c] ** 2 / 12.0 for c in rec.channels}
    tot = 0.0
    for c in rec.channels:
        tot += per[c]
    if rec.is_iq:
        vi, vq = per["i"], per["q"]
        asym = abs(vi - vq) / (vi + vq)
        if asym > CIRCULARITY_TOL:
            return NoiseVariance("NOT_EVALUATED", math.nan, "Stage 7.3",
                                 f"non-circular noise: sigma_I^2 + Delta_I^2/12 = {vi:.6g} V^2 differs from sigma_Q^2 + Delta_Q^2/12 = "
                                 f"{vq:.6g} V^2 (asymmetry {asym:.3g} > {CIRCULARITY_TOL}); the CRB hypothesis is CIRCULAR noise, and "
                                 "for unequal channel variances the true Fisher bound is lower than the circular value by about the "
                                 "factor 1 - asymmetry^2, so the circular value is not a bound for this record")
    return NoiseVariance("EVALUATED", tot, "sigma^2 + Delta^2/12 per channel (Stage 7.3 validity VALID"
                         + ("; I/Q channel variances equal within the circularity tolerance)" if rec.is_iq else ")"), "")


def tone_crb(record, f_hz, amplitude_v, noise, *, phi_rad=0.0, fit_dc=False, rel_tol=DEFAULT_REL_TOL) -> CRBResult:
    """CRB of the frequency of the tone in `record` (see the module docstring), at the stated f (Hz), amplitude A (V; real:
    peak amplitude of the cosine, I/Q: |alpha|) and phase, with `noise` a NoiseVariance. NOT_EVALUATED (never an exception, the
    reason is given) when the noise is NOT_EVALUATED or a real tone is within GUARD_BINS of 0 / f_s/2; the comparison with an
    estimator additionally needs N * SNR_line >= NLS_THRESHOLD_NSNR."""
    rec = _check_record(record)
    if not isinstance(noise, NoiseVariance):
        raise Stage8Refusal("noise", "must be a NoiseVariance (see effective_noise_variance)")
    f = float(f_hz)
    a = _pos(amplitude_v, "amplitude_v")
    if isinstance(rel_tol, bool) or not (isinstance(rel_tol, (int, float)) and 0.0 < rel_tol < 1.0):
        raise Stage8Refusal("rel_tol", f"must be in (0, 1), got {rel_tol!r}")
    kind = "complex" if rec.is_iq else "real"
    fb = abs(f) * rec.T_obs if kind == "complex" else f * rec.T_obs
    base = dict(kind=kind, f_hz=f, fs_hz=rec.fs, n=rec.N, t_obs_s=rec.T_obs, amplitude_v=a, noise_variance_v2=noise.variance_v2,
                noise_source=noise.source, rel_tol=float(rel_tol), threshold_n_snr=NLS_THRESHOLD_NSNR, f_bins=float(fb),
                guard_bins=GUARD_BINS if kind == "real" else 0.0, input_certified=rec.input_certified,
                input_status=rec.input_status)
    nan = math.nan

    def na(reason, snr=nan, nsnr=nan):
        return CRBResult("NOT_EVALUATED", reason, "NOT_EVALUATED", reason, crb_hz2=nan, crb_std_hz=nan, crb_closed_hz2=nan,
                         closed_form_deviation=nan, closed_form_valid=False, snr_line=snr, n_snr=nsnr, **base)

    if noise.status != "EVALUATED":
        return na("noise variance NOT_EVALUATED: " + noise.reason)
    var = noise.variance_v2
    snr = (a * a / (4.0 * var)) if kind == "real" else (a * a / var)      # SNR_line
    nsnr = rec.N * snr
    if kind == "real":
        edge = (rec.fs / 2.0 - f) * rec.T_obs
        if not (0.0 < f < 0.5 * rec.fs):
            return na(f"f = {f!r} Hz outside (0, f_s/2) for a real record", snr, nsnr)
        if min(fb, edge) < GUARD_BINS:
            return na(f"real tone within {GUARD_BINS} bins of 0 or f_s/2 (f T_obs = {fb:.3g}, (f_s/2 - f) T_obs = {edge:.3g}): "
                      "the mirror line makes the closed form invalid, the exact Fisher inverse nearly singular and the NLS "
                      "estimate biased", snr, nsnr)
        exact = crb_frequency_exact("real", a, var, rec.fs, rec.N, f, phi_rad, fit_dc)
        closed = crb_frequency_real_closed(a, var, rec.fs, rec.N)
    else:
        exact = crb_frequency_complex(a, var, rec.fs, rec.N)
        closed = exact
    dev = closed / exact - 1.0
    cmp_status, cmp_reason = "EVALUATED", ""
    if nsnr < NLS_THRESHOLD_NSNR:
        cmp_status = "NOT_EVALUATED"
        cmp_reason = (f"below the NLS threshold: N * SNR_line = {nsnr:.3g} < {NLS_THRESHOLD_NSNR} (EMPIRICAL); outliers make "
                      "the estimator variance exceed the CRB")
    return CRBResult("EVALUATED", "", cmp_status, cmp_reason, crb_hz2=exact, crb_std_hz=math.sqrt(exact), crb_closed_hz2=closed,
                     closed_form_deviation=dev, closed_form_valid=bool(abs(dev) <= rel_tol), snr_line=snr, n_snr=nsnr, **base)


def mc_efficiency(estimates_hz, crb: CRBResult, true_f_hz=None) -> MCResult:
    """Compare M independent frequency estimates with a CRBResult: variance ratio s^2 / CRB with the standard error
    ratio * sqrt(2 / (M - 1)) (Gaussian) and the kurtosis-based one; bias against `true_f_hz` (when given) with std / sqrt(M).
    status NOT_EVALUATED when crb.comparison_status is NOT_EVALUATED (the numbers that can be computed are still returned)."""
    if not isinstance(crb, CRBResult):
        raise Stage8Refusal("crb", "must be a CRBResult")
    e = np.asarray(estimates_hz, dtype=float)
    if e.ndim != 1 or e.size < 10 or not np.all(np.isfinite(e)):
        raise Stage8Refusal("estimates_hz", "need >= 10 finite estimates in a 1-D array")
    m = int(e.size)
    s2 = float(np.var(e, ddof=1))
    mean = float(np.mean(e))
    d = e - mean
    m4 = float(np.mean(d ** 4))
    se_k = math.sqrt(max(m4 - (m - 3.0) / (m - 1.0) * s2 * s2, 0.0) / m)
    status, reason = ("EVALUATED", "") if crb.comparison_status == "EVALUATED" else ("NOT_EVALUATED", crb.comparison_reason or crb.reason)
    ratio = s2 / crb.crb_hz2 if math.isfinite(crb.crb_hz2) else math.nan
    return MCResult(status, reason, m, mean, None if true_f_hz is None else mean - float(true_f_hz), math.sqrt(s2 / m), s2,
                    crb.crb_hz2, ratio, ratio * math.sqrt(2.0 / (m - 1.0)) if math.isfinite(ratio) else math.nan,
                    se_k / crb.crb_hz2 if math.isfinite(crb.crb_hz2) else math.nan)
