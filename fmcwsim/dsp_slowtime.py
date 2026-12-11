"""Stage 8 - DSP, increments 8.7 (repeated chirps, slow-time phase) and 8.8 (Doppler). SYNTHETIC / educational.

Plan: docs/ROADMAP.md, Stage 8, items 8.7 and 8.8. Record: build_stage8/8.7_8.8/IMPLEMENTATION_NOTES.md.
Imports: dsp_record, dsp_spectrum, dsp_window, dsp_radar (the single source of the signed radar conventions), plus stage6 /
stage7 only to read a `stage7.Stage7Result`. Nothing here estimates ranges, detects targets or touches Stages 1-7.

SIGNED CONVENTIONS (from dsp_radar; verified against the Stage 5 output by tests/test_stage8_radar.py AND again here).
    v = dR/dt, v > 0 RECEDING.  f_D = f_echo - f_TX = -2 v / lambda (first order; exact -(2 v/(c+v)) f(t_tx)), so f_D > 0 for an
    APPROACHING target.  The complex range-bin value changes by  2 pi f_D T_rep = -4 pi v T_rep / lambda  rad per chirp
    (stop-and-hop slow-time model).  The line of z = I + jQ sits at +f_b (IQ_LINE_SIGN = +1, measured on Stage 5).
    A REAL channel cannot observe the sign of f_b: its positive-frequency line is z when f_b > 0 and conj(z) when f_b < 0, and
    conj(z) reverses the slow-time phase slope.  For a real record the sign of f_b MUST therefore be declared as a hypothesis
    (`beat_sign`, e.g. -1 for an up-ramp whose beat 2 S R / c exceeds |f_D|); without it the signed Doppler is REFUSED.

8.7 REPEATED CHIRPS.  `build_slow_time_matrix` turns a long record (a `dsp_record.SampledRecord`, or directly a
`stage7.Stage7Result`, whose repeated-chirp records legitimately contain masked boundary instants) into the M x K fast-time x
slow-time matrix under an EXPLICIT policy:
  * repetition m starts at t_anchor + m T_rep (default t_anchor = 0, the Stage 5 convention); f_s T_rep must be an integer within a
    DERIVED tolerance (8 eps f_s T_rep: the product of two rounded decimals differs from its intended integer by at most ~1.5 eps
    relative) else Stage8SlowTimeRefusal(parameter='fs*T_rep'); the anchor must sit on the sample grid ('t_anchor_s');
  * within every repetition the samples with local time in [t_keep_start_s, t_keep_stop_s) are kept (K = j_hi - j_lo samples, the
    same for every chirp because f_s T_rep is an integer); everything before (turnaround / echo-from-the-previous-chirp
    transition, which the caller sizes with the maximum delay 2 R_max / c) and after (ramp end, idle) is EXCLUDED and counted
    in `exclusions`; repetitions not completely inside the record are dropped and counted; Stage 6 warm-up samples: chirps
    whose kept window touches a flagged sample are dropped and counted (`exclude_warm_up=True`, they must form a prefix), or kept
    and the result is decertified; a MASKED Stage 7 sample inside a kept window is REFUSED ('masked'), never filled, never
    interpolated, never silently skipped.
  * per-chirp range FFT (`range_profiles`: window, amplitude normalisation divide by sum(w), zero padding optional), the complex
    value of one range bin versus the chirp index (`slow_time_series`; the DEFAULT bin is the strongest one OUTSIDE the DC / Nyquist guard of
    M + 1 bins of the window main lobe, I/Q and real alike, and a stronger line inside the guard or a selected bin inside it is REPORTED in
    `guard_flags` / `warnings`: fix R-01, a DC offset can exceed the tone), the per-chirp phase increment (`slow_time_phase`:
    'pulse_pair' = angle(sum z[m+1] conj z[m]), always in (-pi, pi], or 'unwrapped_slope' = least-squares slope of an EXPLICITLY
    unwrapped phase whose number of 2 pi jumps is REPORTED), and the range-migration indicator.
  * AMBIGUITY, no silent unwrap: a slow-time phase increment is known modulo 2 pi. |increment| >= pi (v_max = lambda / (4 T_rep),
    f_D = +-1/(2 T_rep)) is Doppler-AMBIGUOUS: `classify_increment`, `expected_phase_increment` and the optional declared velocity
    bound say so; a measured wrapped value within 10 % of +-pi is flagged `near_limit` (POLICY); aliases are listed, none preferred.

  * WAVELENGTH LIMIT (model approximation, reported never hidden): the Doppler of a chirp radar is -2 v f(t_tx) / c with the
    INSTANTANEOUS transmit frequency f(t_tx) = f(x) - S tau, which varies along the kept window (f0 ... f0 + B). A range-bin value
    is a window-weighted combination of the columns, so its slow-time slope corresponds to an EFFECTIVE carrier somewhere inside
    that span. Every velocity of this module uses the `wavelength_m` the CALLER declares (no automatic choice): with the centre
    carrier f0 + B/2 the relative error can reach (B/2)/(f0 + B/2) (10.5 % lab-like, 67 % for the educational scaled scene; 4 % was
    measured in tests for the scaled scene). The signs and the phase increment itself are exact; only the v scale carries this.

8.8 DOPPLER.  `doppler_spectrum`: windowed DFT of the slow-time series, f_D axis (Hz) and v axis (m/s, v = -lambda f_D/2),
resolution cell 1/(M T_rep) (zero padding NEVER changes it, only the grid spacing 1/(n_fft T_rep)), Doppler Nyquist
+-1/(2 T_rep), amplitude normalisation sum(w) (a bin-centred tone of amplitude A reads A). `estimate_doppler`: the maximum of
|DTFT_w| refined by a root of its derivative (exact for a noise-free tone and any window, because |W| of a positive window peaks
at 0; for the RECTANGULAR window it is the maximum-likelihood / nonlinear-least-squares estimator). `doppler_crb`: the
single-tone frequency CRB with the shared definitions below. `two_target_doppler_threshold`: the separation at which two equal
Doppler lines give two maxima, versus the window ENBW. `cw_doppler`: Doppler straight from a CW IF record, no slow time.

CRAMER-RAO BOUND (shared text, DERIVED here, verified against the exact numerical Fisher matrix in the tests). Slow-time
samples y[m] = A exp(j(2 pi f_D m T_rep + phi)) + w[m], m = 0 ... M-1: sampling interval T = T_rep (s), observation duration
M T_rep (s), f_D in Hz, w circular complex Gaussian white, E|w|^2 = sigma_c^2 (V^2) KNOWN, independent from chirp to chirp.
UNKNOWN deterministic parameters (A, phi, f_D); A and phi are nuisance parameters. Bound (unbiased estimators):
  var(f_D) >= [I^-1]_ff = 6 sigma_c^2 / ((2 pi)^2 A^2 T_rep^2 M (M^2 - 1))   Hz^2  (EXACT for the complex tone; equals Richards
  Eq. 7.63 CONFIRMED visually by the literature task, PDF pp. 573-575), var(v) >= (lambda/2)^2 var(f_D) (exact linear map).
Here A is the range-bin amplitude after the sum(w) normalisation and sigma_c^2 the NORMALISED noise variance of the range bin:
for white complex fast-time noise of variance s^2 per sample, sigma_c^2 = s^2 sum(w^2) / sum(w)^2 (DERIVED, exact; `range_bin_
noise_variance`). Hypotheses (all required): one constant-velocity point target in the range bin, amplitude constant over the
chirps, no range migration, no clutter, noise white / Gaussian / circular / independent between chirps with KNOWN variance, the
estimator unbiased. The CRB is NOT attained below the threshold N SNR_line (N = M, SNR_line = A^2 / sigma_c^2) -
`NLS_THRESHOLD_NSNR` = 50, EMPIRICAL (taken from dsp_tone, re-measured in the tests) - nor with a tapered window (the estimator
is then not the ML estimator), nor within `GUARD_BINS_DOPPLER` bins of +-1/(2 T_rep) (estimates wrap): the comparison is then
NOT_EVALUATED with the reason. Stage 8 produces NO certified accuracy bound; its uncertainty statements are (a) exact
resolution / bin spacing and (b) these MODEL values.

INPUT STATUS. Every result carries the Stage 7 flags of the record (Nyquist status, analog bound, bound_over_half_lsb,
n_saturated, n_masked, n_warm_up, 7.3 validity) and `input_certified` (False whenever one of them is violated or UNKNOWN;
plain arrays are never certified). Nothing is promoted.

KINDS. EXACT relation: layout / index algebra, DFT definition and normalisation, phase increment 2 pi f_D T_rep given the
model, resolution 1/(M T_rep), range-bin noise variance, the closed-form CRB. MODEL approximation: stop-and-hop (no range change
inside a chirp), first-order f_D, white Gaussian noise, single target per bin, v/c << 1. NUMERICAL discretization: FFT / DTFT
rounding ~ eps log2 N, root finding of the DTFT peak (tolerance in the code), second-difference criterion of the two-target
threshold (h = 0.01 bin, error ~1e-4 bin). EDUCATIONAL simplification: point targets, constant velocity, equal-amplitude
two-target study, no I/Q imbalance correction (not in the ROADMAP list: the I/Q record is used as given), no clutter.

LITERATURE (read-only; nothing copied; build_stage8/lit/LITERATURE_STATUS.md). Richards, 2nd ed.: Sec. 5.3.1 slow-time model
y[m] = A exp(j 2 pi F_D m T), Rayleigh 1/(M T), PDF pp. 369-373 (CONFIRMED visually there; Richards takes v > 0 closing, this
project v > 0 receding, the sign of F_D is the same); Sec. 3.1.3 blind Doppler F_Db = PRF, PDF pp. 188-189 (CONFIRMED); Sec. 5.3.6
fine Doppler estimation PDF pp. 381-389 (parabolic interpolation is NOT used here: the DTFT-peak root is exact); Sec. 7.2.2 CRLB
of a sinusoid PDF pp. 573-575 (CONFIRMED). Everything else is DERIVED in-project.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np
from scipy.optimize import brentq

from . import dsp_radar as _dr
from . import dsp_record as _rec
from . import dsp_spectrum as _sp
from . import dsp_window as _win
from . import stage6 as _s6
from . import stage7 as _s7

LABEL = "SYNTHETIC"
SCOPE = ("Stage 8.7 repeated-chirp slow-time phase and Stage 8.8 Doppler of the sampled IF record: slow-time matrix, range FFT "
         "per chirp, range-bin phase, Doppler spectrum / estimate / CRB / two-target threshold, CW Doppler; no I/Q imbalance "
         "correction, no clutter, no detection, no certified accuracy bound")
FS_TREP_TOL_EPS = 8.0              # |f_s T_rep - round| <= 8 eps f_s T_rep (DERIVED: product of two rounded decimals, ~1.5 eps)
ANCHOR_TOL_EPS = 16.0              # anchor on the sample grid: |a - round(a)| <= 16 eps (|t_anchor| + |t0| + T_rep) f_s (DERIVED)
KEEP_TOL_EPS = 16.0                # keep-window edges: |t f_s - round| <= 16 eps max(t f_s, 1)  (DERIVED: one product, ~2 eps)
MIN_FAST_SAMPLES = 2
MIN_CHIRPS = 2
EDGE_FRACTION = 0.1                # POLICY: |increment| > pi (1 - 0.1) is flagged near the ambiguity limit
GUARD_BINS_DOPPLER = 3.0           # POLICY: estimates within 3 Doppler bins of +-1/(2 T_rep) wrap: comparison NOT_EVALUATED
CRB_EDGE_SIGMAS = 6.0              # DERIVED: P(|N(0,1)| > 6) = 2e-9: the wrap probability is negligible beyond 6 sigma_CRB
NLS_THRESHOLD_NSNR = 50.0          # EMPIRICAL (dsp_tone); re-measured in tests/test_stage8_slowtime.py
GUARD_BINS_REAL = 3.0              # real CW record: |f| and f_s/2 - |f| must exceed 3 bins (mirror line) for the comparison
DEFAULT_PAD = 16                   # coarse zero-padding factor of the DTFT peak search (the refinement is a root, not the grid)
CURVATURE_H_BINS = 0.01            # second-difference step of the two-target midpoint criterion (bins)
THRESHOLD_SCAN_LO, THRESHOLD_SCAN_HI, THRESHOLD_SCAN_STEP = 0.3, 3.0, 0.02   # first-sign-change scan of the two-target threshold
HYPOTHESES = MappingProxyType({
    "model": "stop-and-hop slow time: one constant-velocity point target in the range bin, no range migration, no clutter",
    "noise": "complex Gaussian circular white, independent between chirps, variance KNOWN (declared by the caller)",
    "crb": "lower bound for UNBIASED estimators; NOT attained below N*SNR_line = 50 (EMPIRICAL), with a tapered window, or "
           "near +-1/(2 T_rep); exact complex closed form",
    "sign": "real channel: the sign of f_b is a declared hypothesis (beat_sign); I/Q: measured (IQ_LINE_SIGN = +1)",
    "ambiguity": "phase increment known modulo 2 pi; |inc| >= pi (|v| >= lambda/(4 T_rep)) is Doppler-ambiguous",
    "uncertainty": "exact resolution / bin spacing and MODEL (CRB) values only; NO certified accuracy bound",
})
UNITS = MappingProxyType({"t_rep_s": "s", "fs_hz": "Hz", "doppler_hz": "Hz", "velocity_mps": "m/s", "phase_rad": "rad",
                          "crb_hz2": "Hz^2", "amplitude": "same unit as the record samples (V)", "noise_variance_v2": "V^2",
                          "resolution_hz": "Hz (1 / (M T_rep))", "range_m": "m", "bins": "bins of 1/(M T_rep)"})
KINDS = MappingProxyType({
    "layout": "EXACT (integer index algebra)", "range_fft": "EXACT normalisation; NUMERICAL rounding",
    "phase_increment": "EXACT relation given the model; MODEL (stop-and-hop)",
    "doppler_spectrum": "EXACT normalisation; resolution 1/(M T_rep) exact", "estimate_doppler": "NUMERICAL (root of d|DTFT|/df)",
    "crb": "MODEL (exact numerical Fisher inverse; closed form exact for the complex tone)",
    "two_target": "NUMERICAL (second-difference midpoint criterion); depends on the relative phase",
    "range_migration": "MODEL indicator (declared threshold ratio > 1)",
})
CONVENTIONS = MappingProxyType({
    "increment": "2 pi f_D T_rep = -4 pi v T_rep / lambda per chirp; v > 0 receding gives a negative increment",
    "repetition": "chirp m starts at t_anchor + m T_rep; kept local samples j_lo <= j < j_hi (local time j / f_s)",
    "doppler_axis": "ascending two-sided, -1/(2 T_rep) < f_D <= +1/(2 T_rep) (shifted DFT order)",
    "velocity_axis": "v = -lambda f_D / 2 (dsp_radar.velocity_from_doppler); the v axis is descending when f_D ascends",
})


class Stage8SlowTimeRefusal(ValueError):
    """A case Stage 8.7 / 8.8 does not support or an invalid parameter. `parameter` names the offending parameter."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


_EPS = float(np.finfo(float).eps)
_TWO_PI = 2.0 * math.pi


# ------------------------------------------------------------------------------------------------ input validation
def _num(x, name, *, positive=False, nonneg=False):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise Stage8SlowTimeRefusal(name, f"must be a finite real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise Stage8SlowTimeRefusal(name, f"must be finite, got {x!r}")
    if positive and not v > 0.0:
        raise Stage8SlowTimeRefusal(name, f"must be > 0, got {x!r}")
    if nonneg and v < 0.0:
        raise Stage8SlowTimeRefusal(name, f"must be >= 0, got {x!r}")
    return v


def _count(x, name, minimum):
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or int(x) < minimum:
        raise Stage8SlowTimeRefusal(name, f"must be an integer >= {minimum}, got {x!r}")
    return int(x)


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


PI_TOL_EPS = 8.0                   # |inc| >= pi (1 - 8 eps) counts as >= pi: an increment -4 pi v T / lambda is a product of 4 rounded
                                   # numbers (<= 4 roundings, 8 eps margin), so v = v_max gives pi (1 - O(eps)), not pi (DERIVED)


def _ge_pi(x) -> bool:
    return abs(float(x)) >= math.pi * (1.0 - PI_TOL_EPS * _EPS)


def _round_tol(x, mult):
    """(nearest integer, True if |x - nearest| <= mult eps max(|x|, 1))."""
    r = float(np.rint(x))
    return int(r), abs(x - r) <= mult * _EPS * max(abs(x), 1.0)


def _ceil_tol(x, mult=KEEP_TOL_EPS):
    r, ok = _round_tol(x, mult)
    return r if ok else int(math.ceil(x))


def _is_rect(w) -> bool:
    return bool(np.all(w == w[0]))


def _resolve_window(window, n, parameter="window"):
    """(array of length n, name). None -> rectangular; a name of dsp_window.WINDOW_NAMES -> its periodic form; an ndarray of
    length n is used as given ('custom'). Anything else is refused."""
    if window is None:
        return np.ones(n), "rectangular"
    if isinstance(window, str):
        if window not in _win.WINDOW_NAMES:
            raise Stage8SlowTimeRefusal(parameter, f"unknown window {window!r}; use one of {_win.WINDOW_NAMES}, an ndarray or None")
        if window == "rectangular":
            return np.ones(n), "rectangular"
        try:
            return _win.make_window(window, n), window
        except ValueError as exc:
            raise Stage8SlowTimeRefusal(parameter, f"window {window!r} of length {n}: {exc}") from exc
    w = np.asarray(window)
    if w.ndim != 1 or w.size != n or np.iscomplexobj(w) or w.dtype == bool or not np.issubdtype(w.dtype, np.number):
        raise Stage8SlowTimeRefusal(parameter, f"an ndarray window must be real, 1-D of length {n}, got shape {w.shape}")
    w = np.asarray(w, dtype=float)
    if not (np.all(np.isfinite(w)) and float(np.sum(w)) > 0.0 and float(np.sum(w * w)) > 0.0):
        raise Stage8SlowTimeRefusal(parameter, "window must be finite with sum(w) > 0")
    return w, "custom"


# ------------------------------------------------------------------------------------------------------ result types
@dataclass(frozen=True)
class SlowTimeExclusions:
    """What was kept and what was excluded, nothing hidden. Per repetition: `samples_per_rep` = f_s T_rep samples, local
    indices [keep_start_index, keep_stop_index) are kept, `n_excluded_before_per_rep` precede them (turnaround / transition)
    and `n_excluded_after_per_rep` follow (ramp end / idle). Chirps: `n_chirps` kept; repetitions overlapping the record but
    not complete inside it are dropped (`n_chirps_dropped_edge_*`); chirps dropped because their kept window touches a Stage 6
    warm-up sample (`n_chirps_dropped_warm_up`). Samples: `n_samples_record` of the source, `n_samples_kept` in the matrix,
    `n_samples_excluded` (inside the kept chirps' repetitions, before / after the window), `n_samples_outside` (everything else:
    edge repetitions and dropped chirps). Masked: `n_masked_stage7` of the source (all of them lie outside the kept windows,
    otherwise the builder refuses), `masked_local_indices` = sorted distinct local indices j of the masked samples inside the
    kept repetitions (diagnostic). `warm_up_known` False = the Stage 6 block gave no flag (UNKNOWN)."""
    samples_per_rep: int
    keep_start_index: int
    keep_stop_index: int
    n_excluded_before_per_rep: int
    n_excluded_after_per_rep: int
    n_chirps: int
    first_repetition: int
    n_chirps_dropped_edge_before: int
    n_chirps_dropped_edge_after: int
    n_chirps_dropped_warm_up: int
    n_samples_record: int
    n_samples_kept: int
    n_samples_excluded: int
    n_samples_outside: int
    n_masked_stage7: int
    masked_local_indices: tuple
    warm_up_known: bool
    policy: str


@dataclass(frozen=True, eq=False)
class SlowTimeMatrix:
    """The M x K fast-time x slow-time matrix (complex128 for an I/Q record, float64 for a real channel; levels in V), the
    sampling frequency, T_rep, the duration of the kept fast-time window t_fast_s = K / f_s, the time of the first kept sample of
    every chirp (`t_first_sample_s`, bit-identical to the Stage 7 grid) and the absolute repetition indices. exclusions /
    input_status / input_certified / warnings / provenance as described in the module docstring. SYNTHETIC; read-only arrays."""
    data: np.ndarray
    fs_hz: float
    t_rep_s: float
    n_chirps: int
    n_fast: int
    t_fast_s: float
    t_first_sample_s: np.ndarray
    repetition_index: np.ndarray
    is_iq: bool
    channels: tuple
    exclusions: SlowTimeExclusions
    input_status: object
    warnings: tuple
    provenance: MappingProxyType
    label: str = LABEL

    @property
    def input_certified(self) -> bool:
        return self.input_status.input_certified


@dataclass(frozen=True, eq=False)
class RangeProfiles:
    """Per-chirp range spectra. values[m, k]: complex AMPLITUDE spectrum of chirp m (|X_w| / sum(w); one-sided doubled for a
    real channel: a bin-centred tone of amplitude A reads A), freq_hz[k] the beat-frequency axis (ascending; I/Q two-sided,
    real one-sided), range_m[k] the stationary-target range axis (I/Q: R = -c f_b / (2 S) signed; real: R = c |f_b| / (2|S|));
    None when the slope was not given (NOT_EVALUATED). resolution_hz = f_s / K = 1/t_fast (the resolution cell),
    grid_spacing_hz = f_s / n_fft (NOT a resolution), range_resolution_m = c / (2 |S| t_fast) (a SPACING). Window data:
    window_name, sum_w, enbw_bins. The range axis of a MOVING target is apparent (range-Doppler coupling). guard_bins (fix R-01): the
    null-to-null half width of the window main lobe in analysis bins of f_s/K (M + 1 for a named window, M = highest cosine harmonic; a custom
    window: first local minimum of |W|, EMPIRICAL; NaN when it cannot be measured): bins closer than guard_bins to DC or to the Nyquist frequency
    are excluded from the DEFAULT selection (same guard as dsp_range)."""
    values: np.ndarray
    freq_hz: np.ndarray
    range_m: object
    range_status: str
    onesided: bool
    is_iq: bool
    fs_hz: float
    n_chirps: int
    n_fast: int
    n_fft: int
    t_fast_s: float
    t_rep_s: float
    resolution_hz: float
    grid_spacing_hz: float
    range_resolution_m: object
    window_name: str
    sum_w: float
    enbw_bins: float
    slope_hz_per_s: object
    input_status: object
    warnings: tuple
    label: str = LABEL
    guard_bins: float = math.nan

    @property
    def input_certified(self) -> bool:
        return self.input_status.input_certified


@dataclass(frozen=True, eq=False)
class SlowTimeSeries:
    """The complex value of one range bin versus the chirp index (values[m], m = 0 ... M-1, uniform sampling interval T_rep).
    bin_index / bin_freq_hz / bin_range_m locate the bin (range None without a slope); selection says how it was chosen;
    conjugated = True when a real record's line was conjugated because of the declared beat_sign (-1); beat_sign is None for
    I/Q. input_status / input_certified as the matrix (a series from a plain array is never certified). `guard_flags` (fix R-01): tokens
    'SELECTED_IN_GUARD' (the selected bin lies within the main-lobe half-width of DC or of the Nyquist frequency: indistinguishable from a DC
    offset / its leakage / aliasing) and 'STRONGER_LINE_IN_GUARD' (the mean magnitude of a bin inside the guard exceeds the selected bin's: a DC
    offset, leakage or a near-DC target that the selection does not use); both also appear in `warnings`."""
    values: np.ndarray
    t_rep_s: float
    n_chirps: int
    bin_index: object
    bin_freq_hz: object
    bin_range_m: object
    selection: str
    is_iq: bool
    beat_sign: object
    conjugated: bool
    input_status: object
    warnings: tuple
    label: str = LABEL
    guard_flags: tuple = ()

    @property
    def input_certified(self) -> bool:
        return self.input_status.input_certified


@dataclass(frozen=True)
class ExpectedIncrement:
    """Per-chirp phase increment predicted for a velocity (EXACT given the model): value_rad = -4 pi v T_rep / lambda
    (NOT wrapped), wrapped_rad in (-pi, pi], ambiguous = |value| >= pi, v_max = lambda / (4 T_rep), aliases = velocities that
    produce the same wrapped increment (v + k lambda / (2 T_rep), k = -2 ... 2). No alias is preferred."""
    velocity_mps: float
    value_rad: float
    wrapped_rad: float
    ambiguous: bool
    status: str
    v_max_mps: float
    ambiguity_interval_mps: float
    aliases_mps: tuple
    label: str = LABEL


@dataclass(frozen=True)
class PhaseIncrement:
    """Measured per-chirp phase increment of a slow-time series. method 'pulse_pair' (increment = angle(sum z[m+1] conj z[m]),
    in (-pi, pi]) or 'unwrapped_slope' (least-squares slope of the explicitly unwrapped phase; n_unwrap_jumps = number of 2 pi
    corrections REPORTED, fit_residual_rms_rad = rms of the phase about the line). doppler_hz = increment / (2 pi T_rep),
    velocity_mps (None without a wavelength) = -lambda increment / (4 pi T_rep). The value is known only modulo 2 pi:
    `ambiguous` = |increment| >= pi, `near_limit` = |increment| > pi (1 - EDGE_FRACTION); `ambiguity_status`:
    AMBIGUOUS (declared |v| bound >= v_max, or |increment| >= pi), NEAR_LIMIT, UNAMBIGUOUS_UNDER_DECLARED_BOUND (a declared bound
    < v_max) or UNKNOWN_BOUND (nothing declared: the measurement alone cannot tell). aliases_mps lists the velocities with the
    same wrapped increment (None without a wavelength)."""
    method: str
    increment_rad: float
    doppler_hz: float
    velocity_mps: object
    t_rep_s: float
    n_chirps: int
    n_unwrap_jumps: int
    fit_residual_rms_rad: object
    ambiguous: bool
    near_limit: bool
    ambiguity_status: str
    v_max_mps: object
    ambiguity_interval_mps: object
    aliases_mps: object
    input_certified: bool
    input_status: object
    warnings: tuple
    label: str = LABEL


@dataclass(frozen=True)
class RangeMigration:
    """Range-migration indicator: distance_m = |v| M T_rep, cell_m = the range-bin SPACING c / (2 |S| t_fast), ratio =
    distance / cell. DECLARED convention (educational): ratio > 1 -> MIGRATES: the target leaves its range cell during the
    coherent interval and the slow-time model of this module no longer holds for the bin; otherwise WITHIN_CELL. The cell is a
    spacing, not a -3 dB width."""
    velocity_mps: float
    distance_m: float
    cell_m: float
    ratio: float
    status: str
    note: str
    label: str = LABEL


@dataclass(frozen=True, eq=False)
class DopplerSpectrum:
    """Windowed DFT of the slow-time series. freq_hz (ascending, -1/(2 T_rep) < f <= +1/(2 T_rep)), amplitude = |X_w| / sum(w),
    complex_values, velocity_mps (v = -lambda f / 2, None without a wavelength; descending when freq ascends). resolution_hz =
    1 / (M T_rep) (the resolution cell, independent of n_fft), grid_spacing_hz = 1 / (n_fft T_rep) (NOT a resolution),
    nyquist_hz = 1 / (2 T_rep), v_max_mps = lambda / (4 T_rep). window_name / sum_w / enbw_bins; spectrum = the underlying
    dsp_spectrum.Spectrum."""
    freq_hz: np.ndarray
    amplitude: np.ndarray
    complex_values: np.ndarray
    velocity_mps: object
    n_chirps: int
    n_fft: int
    t_rep_s: float
    t_obs_s: float
    resolution_hz: float
    grid_spacing_hz: float
    nyquist_hz: float
    v_max_mps: object
    window_name: str
    sum_w: float
    enbw_bins: float
    spectrum: object
    input_status: object
    warnings: tuple
    label: str = LABEL

    @property
    def input_certified(self) -> bool:
        return self.input_status.input_certified


@dataclass(frozen=True)
class DopplerEstimate:
    """Doppler estimate of a slow-time series: f_hz (wrapped into (-1/(2 T_rep), 1/(2 T_rep)]), velocity_mps (None without a
    wavelength), amplitude_v = |DTFT_w(f_hat)| / sum(w), coarse_freq_hz / coarse_bin (padded-grid peak), resolution_hz,
    nyquist_hz, window_name / enbw_bins, `ml_estimator` (True only for the rectangular window: then the estimator is the
    ML / NLS estimator and can attain the CRB), near_nyquist (within GUARD_BINS_DOPPLER bins of +-1/(2 T_rep): the estimate may
    have wrapped), refinement ('root' or 'COARSE_ONLY' when no sign change was found: then f_hat is the grid value),
    ambiguity fields as in PhaseIncrement. status EVALUATED / NEAR_NYQUIST / COARSE_ONLY."""
    f_hz: float
    velocity_mps: object
    amplitude_v: float
    coarse_freq_hz: float
    coarse_bin: int
    resolution_hz: float
    nyquist_hz: float
    n_chirps: int
    t_rep_s: float
    window_name: str
    enbw_bins: float
    ml_estimator: bool
    near_nyquist: bool
    refinement: str
    status: str
    v_max_mps: object
    ambiguity_interval_mps: object
    ambiguity_status: str
    aliases_mps: object
    input_certified: bool
    input_status: object
    warnings: tuple
    label: str = LABEL


@dataclass(frozen=True)
class DopplerCRB:
    """Frequency CRB of the slow-time tone (see the module docstring): status EVALUATED / NOT_EVALUATED (reason; values NaN),
    crb_hz2 = exact numerical Fisher inverse (Hz^2), crb_closed_hz2 = 6 sigma_c^2 / ((2 pi)^2 A^2 T_rep^2 M (M^2 - 1)) and its
    relative deviation, crb_std_hz, crb_velocity_var_mps2 / crb_velocity_std_mps (None without a wavelength), snr_line =
    A^2 / sigma_c^2, n_snr = M snr_line, f_bins = f_D M T_rep, edge_distance_bins = distance to +-1/(2 T_rep) in bins.
    comparison_status EVALUATED only if n_snr >= NLS_THRESHOLD_NSNR, the tone is farther than GUARD_BINS_DOPPLER bins AND
    CRB_EDGE_SIGMAS sigma_CRB from +-1/(2 T_rep); otherwise NOT_EVALUATED with the reason. MODEL values."""
    status: str
    reason: str
    comparison_status: str
    comparison_reason: str
    crb_hz2: float
    crb_closed_hz2: float
    closed_form_deviation: float
    crb_std_hz: float
    crb_velocity_var_mps2: object
    crb_velocity_std_mps: object
    amplitude_v: float
    noise_variance_v2: float
    n_chirps: int
    t_rep_s: float
    t_obs_s: float
    doppler_hz: float
    f_bins: float
    edge_distance_bins: float
    snr_line: float
    n_snr: float
    threshold_n_snr: float
    guard_bins: float
    hypotheses: MappingProxyType = HYPOTHESES
    units: MappingProxyType = UNITS
    label: str = LABEL


@dataclass(frozen=True)
class TwoTargetThreshold:
    """Separation (bins of 1/(M T_rep)) at which two EQUAL-amplitude Doppler lines first show two maxima: the midpoint becomes
    a local minimum of the windowed spectrum (second-difference criterion, DERIVED: for equal amplitudes |S|^2 is even and the
    midpoint is a minimum iff f''(0) > 0). Depends on the relative phase (phase_rad at the record centre) and on the window:
    in phase (0) is the hardest case. threshold_bins None with status NO_THRESHOLD when the midpoint is a minimum at every
    separation (e.g. opposite phase). threshold_hz = threshold_bins / (M T_rep) when t_rep_s is given. enbw_bins of the window.
    A threshold of 'two maxima' is NOT a resolution guarantee: positions of the maxima are biased near it."""
    window_name: str
    n_chirps: int
    phase_rad: float
    enbw_bins: float
    threshold_bins: object
    threshold_hz: object
    ratio_to_rayleigh: object
    status: str
    criterion: str
    label: str = LABEL


@dataclass(frozen=True)
class CWDopplerEstimate:
    """Doppler straight from a CW IF record (no slow time). I/Q: signed f_hz and velocity (v = -lambda f / 2). Real channel:
    f_hz = |f_D| >= 0 only, sign_observable False, velocity_mps None (speed_mps = lambda |f| / 2), because a real channel
    observes |f_D|. resolution_hz = f_s / N (1/T_obs), amplitude_v as for DopplerEstimate; near_edge (real: within
    GUARD_BINS_REAL bins of 0 or f_s/2 where the mirror line biases the estimate; I/Q: within GUARD_BINS_DOPPLER bins of +-f_s/2)."""
    f_hz: float
    velocity_mps: object
    speed_mps: object
    sign_observable: bool
    amplitude_v: float
    resolution_hz: float
    fs_hz: float
    n: int
    t_obs_s: float
    window_name: str
    ml_estimator: bool
    near_edge: bool
    refinement: str
    status: str
    is_iq: bool
    input_certified: bool
    input_status: object
    warnings: tuple
    label: str = LABEL


# --------------------------------------------------------------------------------------------- Stage 7 source helpers
def _warm_flags(result, name):
    """Stage 6 warm-up flags of one channel (None when the block has no flag); same lookup as dsp_record.from_stage7."""
    det = result.stage6.deterministic
    route = result.provenance["stage6_route"]["deterministic"]
    if name == "real":
        blk = det.filtered if route in (_s6.ROUTE_62B, _s6.ROUTE_62B_RESP) else det
    else:
        blk = getattr(det, name)
    w = getattr(blk, "warm_up", None)
    return None if w is None else np.asarray(w, dtype=bool)


def _status_reasons(nyq, at_boundary, nyq_reason, over, nsat, nwarm):
    why = []
    if nyq != "SATISFIED":
        why.append(f"Nyquist status {nyq}: {nyq_reason}")
    elif at_boundary:
        why.append("Nyquist SATISFIED only AT THE BOUNDARY (f_s == 2 f_b,max): amplitude of a tone at f_s/2 is phase dependent")
    if not math.isfinite(over):
        why.append("bound_over_half_lsb UNKNOWN (the Stage 6 certified bound is absent / undefined)")
    elif over > 1.0:
        why.append(f"bound_over_half_lsb = {over:.6g} > 1: the certified Stage 6 bound exceeds Delta/2, individual codes are "
                   "not certified")
    if nsat:
        why.append(f"{nsat} saturated sample(s) in the matrix")
    if nwarm:
        why.append(f"{nwarm} Stage 6 warm-up sample(s) (chain at rest) included in the matrix")
    return tuple(why)


def _array_status(source):
    why = (f"{source}: plain data, the Stage 7 flags (Nyquist, certified bound) are UNKNOWN",)
    return _rec.InputStatus(source, "NOT_EVALUATED", None, "plain data: no Stage 7 f_b,max", math.nan, math.nan, 0, None, None,
                            None, None, "NOT_EVALUATED", "plain data: no ADC / noise information", None, why)


def _source_arrays(source):
    """(samples, valid, t_s, fs, t0, warm_any or None, channels, status_factory, n_masked7, provenance). Samples at masked instants
    are placeholders (never used: a masked sample inside a kept window is refused)."""
    if isinstance(source, _rec.SampledRecord):
        n_warm = source.input_status.n_warm_up
        warm = None
        if n_warm is not None:
            warm = np.zeros(source.N, dtype=bool)
            warm[:int(n_warm)] = True
        prov = {"source": "dsp_record.SampledRecord", "record_source": source.input_status.source,
                "values": "EXAMPLES; no hardware claim"}
        return (np.asarray(source.samples), np.ones(source.N, dtype=bool), np.asarray(source.t_s), float(source.fs),
                float(source.t_s[0]), warm, source.channels, None, 0, prov)
    if isinstance(source, _s7.Stage7Result):
        g = source.grid
        fs = float(g.fs_hz)
        n7 = int(g.n)
        t7 = np.asarray(g.t_s, dtype=float)
        if t7.shape != (n7,) or not np.array_equal(t7, _rec.uniform_grid(g.t0_s, fs, n7)):
            raise Stage8SlowTimeRefusal("grid", "the Stage 7 grid is not t0 + k/f_s bit for bit (non-uniform or altered)")
        chs = {c.name: c for c in source.channels}
        names = tuple(c.name for c in source.channels)
        if len(names) == 2 and not np.array_equal(chs["i"].valid, chs["q"].valid):
            raise Stage8SlowTimeRefusal("iq_valid", "mixed I/Q validity: the I and Q channels are valid at different samples")
        valid = np.asarray(source.pair_valid, dtype=bool)
        lev = {c: np.asarray(chs[c].level_v, dtype=float) for c in names}
        x = lev["real"] if names == ("real",) else lev["i"] + 1j * lev["q"]
        warm = {c: _warm_flags(source, c) for c in names}
        warm_any = None
        if all(w is not None and w.shape == (n7,) for w in warm.values()):
            warm_any = np.zeros(n7, dtype=bool)
            for w in warm.values():
                warm_any |= (w & valid)
        prov = {"source": "stage7.Stage7Result", "route": source.route, "stage7_instant_grid": source.provenance.get("instant_grid"),
                "stage7_fingerprint": source.provenance.get("source_fingerprint_sha256"), "values": "EXAMPLES; no hardware claim",
                "iq_representation": ("z = level_i + 1j*level_q" if names != ("real",) else "real channel")}
        return x, valid, t7, fs, float(g.t0_s), warm_any, names, source, int(n7 - np.count_nonzero(valid)), prov
    raise Stage8SlowTimeRefusal("source", "must be a dsp_record.SampledRecord or a stage7.Stage7Result")


def _stage7_status(result, kept_sat, nwarm_kept, nwarm_known):
    bound = max((c.analog_error_bound_max_v for c in result.channels), default=math.nan)
    if any(math.isnan(c.analog_error_bound_max_v) for c in result.channels):
        bound = math.nan
    over = max((c.bound_over_half_lsb for c in result.channels), default=math.nan)
    if any(math.isnan(c.bound_over_half_lsb) for c in result.channels):
        over = math.nan
    nq = result.nyquist
    at_b = bool(nq.at_boundary) if nq.at_boundary is not None else None
    nsat7 = int(sum(c.n_saturated for c in result.channels))
    nmask7 = int(len(result.grid.t_s) - np.count_nonzero(result.pair_valid))
    nw7 = None if any(c.n_warm_up is None for c in result.channels) else int(max(c.n_warm_up for c in result.channels))
    nwarm = int(nwarm_kept) if nwarm_known else None
    why = _status_reasons(nq.status, at_b, nq.reason, over, kept_sat, nwarm)
    fbc, fbr = _rec.declared_fb_max_check(result)          # VAL678-F1: a DECLARED f_b,max is certified only when verified
    if fbr:
        why += (fbr,)
    return _rec.InputStatus("stage7", nq.status, at_b, nq.reason, bound, over, int(kept_sat), nsat7, nmask7, nwarm, nw7,
                            "NOT_EVALUATED", "the slow-time builder does not evaluate the Stage 7.3 noise validity: declare "
                            "the noise variance explicitly (doppler_crb)", None, why, _rec.LABEL, str(nq.fb_max_source), fbc)


# ------------------------------------------------------------------------------------------------- 8.7 slow-time matrix
def build_slow_time_matrix(source, *, t_rep_s, t_keep_start_s, t_keep_stop_s, t_anchor_s=0.0,
                           exclude_warm_up: bool = True, tau_max_s=None) -> SlowTimeMatrix:
    """Fast-time x slow-time matrix from a long record under the repeated-chirp policy of the module docstring.
    source: dsp_record.SampledRecord (contiguous valid run) or stage7.Stage7Result (masked boundary instants allowed outside the
    kept windows). t_rep_s: repetition period T_rep; t_keep_start_s <= local time < t_keep_stop_s: the kept fast-time window of
    every repetition (size it with the maximum delay 2 R_max / c at the start and the ramp length at the end); t_anchor_s: start
    time of repetition 0 (default 0); the local time 0 of a repetition is the START of its ramp (Stage 1 convention: the anchor is the ramp
    start). tau_max_s (fix R-06, optional): the largest total differential delay of the targets of interest (2 R_max / c + tau_rx - tau_lo,
    DECLARED, as dsp_range); the beat of a stationary target is a pure tone only where t and t - tau lie on the same linear segment,
    i.e. from local time tau_max, so a kept window that starts earlier (first kept sample j_lo / f_s < tau_max) holds Stage 5 TRANSITION
    samples (the echo of the previous segment) and is REFUSED ('t_keep_start_s'). Without tau_max_s this module cannot know the transition and
    says so in `warnings` ("transition samples NOT checked"): the caller sizes the window. Refusals (Stage8SlowTimeRefusal.parameter): source,
    t_rep_s, t_keep_start_s (also: starts before tau_max_s), t_keep_stop_s, tau_max_s, fs*T_rep (non-integer), t_anchor_s (off the sample
    grid), masked (a masked sample inside a kept window), grid, iq_valid, warm_up (flagged chirps are not a prefix), n_chirps (fewer than 2
    complete chirps), exclude_warm_up (not a bool)."""
    t_rep = _num(t_rep_s, "t_rep_s", positive=True)
    tau_max = None if tau_max_s is None else _num(tau_max_s, "tau_max_s", nonneg=True)
    if tau_max is not None and not tau_max < t_rep:
        raise Stage8SlowTimeRefusal("tau_max_s", f"tau_max = {tau_max!r} s >= T_rep = {t_rep!r} s: the beat is never stationary")
    ks = _num(t_keep_start_s, "t_keep_start_s", nonneg=True)
    ke = _num(t_keep_stop_s, "t_keep_stop_s", positive=True)
    anchor = _num(t_anchor_s, "t_anchor_s")
    if not isinstance(exclude_warm_up, (bool, np.bool_)):
        raise Stage8SlowTimeRefusal("exclude_warm_up", "must be a bool")
    x, valid, t_s, fs, t0, warm, channels, s7res, n_masked7, prov = _source_arrays(source)
    n = int(x.size)
    ms_f = fs * t_rep
    ms, ok = _round_tol(ms_f, FS_TREP_TOL_EPS)
    if not ok or ms < 2:
        raise Stage8SlowTimeRefusal("fs*T_rep", f"f_s T_rep = {ms_f!r} is not an integer >= 2 within {FS_TREP_TOL_EPS} eps "
                                    f"({FS_TREP_TOL_EPS * _EPS * ms_f:.3g}): the sample grid would slide against the chirps "
                                    "(repetitions with floor / ceil samples); choose f_s and T_rep with an integer ratio")
    a_f = (anchor - t0) * fs
    a = int(np.rint(a_f))
    if abs(a_f - a) > ANCHOR_TOL_EPS * _EPS * (abs(anchor) + abs(t0) + t_rep) * fs + ANCHOR_TOL_EPS * _EPS:
        raise Stage8SlowTimeRefusal("t_anchor_s", f"the anchor is {a_f!r} samples after the first sample: not on the sample grid")
    if not 0.0 <= ks < ke <= t_rep * (1.0 + 4.0 * _EPS):
        raise Stage8SlowTimeRefusal("t_keep_stop_s", f"need 0 <= t_keep_start_s < t_keep_stop_s <= T_rep, got [{ks!r}, {ke!r}) "
                                    f"with T_rep = {t_rep!r}")
    j_lo, j_hi = _ceil_tol(ks * fs), min(_ceil_tol(ke * fs), ms)
    k_fast = j_hi - j_lo
    if tau_max is not None and j_lo < _ceil_tol(tau_max * fs):
        raise Stage8SlowTimeRefusal("t_keep_start_s", f"the first kept sample (local time {j_lo / fs!r} s) precedes tau_max = {tau_max!r} s: the kept "
                                    "window contains Stage 5 transition samples (the echo of the previous segment, a different beat); start it at "
                                    "or after tau_max_s")
    if k_fast < MIN_FAST_SAMPLES:
        raise Stage8SlowTimeRefusal("t_keep_stop_s", f"the kept window holds {k_fast} sample(s) (< {MIN_FAST_SAMPLES})")
    # repetitions m (absolute index, repetition 0 starts at sample index a): complete iff 0 <= a + m ms + j_lo and a + m ms + j_hi <= n
    m_lo = -((a + j_lo) // ms)
    m_hi = (n - a - j_hi) // ms
    m_ov_lo = -((a - 1) // ms) - 1          # smallest m with a + (m+1) ms >= 1 (the repetition overlaps the record)
    m_ov_hi = (n - 1 - a) // ms             # largest m with a + m ms <= n - 1
    drop_before = max(0, m_lo - m_ov_lo)
    drop_after = max(0, m_ov_hi - m_hi)
    if m_hi - m_lo + 1 < 1:
        raise Stage8SlowTimeRefusal("n_chirps", "no complete chirp inside the record")
    # warm-up chirps: flagged chirps must form a prefix of the complete ones
    n_warm_drop = 0
    nwarm_known = warm is not None
    if exclude_warm_up and nwarm_known:
        flagged = []
        for m in range(m_lo, m_hi + 1):
            s = a + m * ms + j_lo
            flagged.append(bool(np.any(warm[s:s + k_fast])))
        if any(flagged):
            nf = int(np.argmin(flagged)) if not all(flagged) else len(flagged)
            if any(flagged[nf:]):
                raise Stage8SlowTimeRefusal("warm_up", "the chirps touching Stage 6 warm-up samples are not a prefix of the "
                                            "record: a uniform slow-time grid cannot be kept (flags are never filled)")
            n_warm_drop = nf
            m_lo += nf
    n_chirps = m_hi - m_lo + 1
    if n_chirps < MIN_CHIRPS:
        raise Stage8SlowTimeRefusal("n_chirps", f"{n_chirps} complete chirp(s) remain (< {MIN_CHIRPS}) after the edge / warm-up "
                                    "exclusions")
    ms_idx = np.arange(m_lo, m_hi + 1, dtype=np.int64)
    starts = a + ms_idx * ms + j_lo
    idx = starts[:, None] + np.arange(k_fast, dtype=np.int64)[None, :]
    bad = ~valid[idx]
    if np.any(bad):
        rows, cols = np.nonzero(bad)
        raise Stage8SlowTimeRefusal("masked", f"{int(bad.sum())} masked sample(s) inside the kept windows (first: chirp "
                                    f"{int(ms_idx[rows[0]])}, local index {j_lo + int(cols[0])}); masked samples are never "
                                    "filled or interpolated: move t_keep_start_s / t_keep_stop_s clear of them")
    data = x[idx]
    if not np.all(np.isfinite(data)):
        raise Stage8SlowTimeRefusal("masked", "non-finite samples inside the kept windows")
    n_w_kept = int(np.count_nonzero(warm[idx])) if nwarm_known else 0
    # bookkeeping
    lo_c = max(a + m_lo * ms, 0)                       # the kept chirps' repetitions, clipped to the record
    hi_c = min(a + (m_hi + 1) * ms, n)
    n_in_reps = hi_c - lo_c
    n_kept = int(n_chirps * k_fast)
    n_excl = int(n_in_reps - n_kept)
    masked_all = np.flatnonzero(~valid)
    loc = sorted({int((i - a) % ms) for i in masked_all if lo_c <= i < hi_c})
    if s7res is not None:
        kept_sat = 0
        sats = [np.asarray(c.saturated, dtype=bool) for c in s7res.channels]
        anysat = np.logical_or.reduce(sats)
        kept_sat = int(np.count_nonzero(anysat[idx]))
        status = _stage7_status(s7res, kept_sat, n_w_kept, nwarm_known)
    else:
        # the record's own flags are carried; only the warm-up entry is re-stated for the samples that are in the matrix
        status = source.input_status
        if nwarm_known:
            kept_reasons = tuple(r for r in status.reasons_not_certified if "warm-up" not in r)
            if n_w_kept:
                kept_reasons += (f"{n_w_kept} Stage 6 warm-up sample(s) (chain at rest) included in the matrix",)
            status = replace(status, n_warm_up=int(n_w_kept), reasons_not_certified=kept_reasons)
    warns = []
    if tau_max is None:
        warns.append("tau_max_s not declared: transition samples (the echo of the previous segment, local time < 2 R_max / c) are NOT checked by "
                     "this module; the kept window [t_keep_start_s, t_keep_stop_s) is the caller's responsibility")
    if not nwarm_known:
        warns.append("n_warm_up UNKNOWN: the Stage 6 block gives no warm-up flag; no chirp was excluded for warm-up")
    if n_warm_drop:
        warns.append(f"{n_warm_drop} leading chirp(s) dropped: their kept window touches a Stage 6 warm-up sample")
    if n_w_kept:
        warns.append(f"{n_w_kept} warm-up sample(s) kept in the matrix (exclude_warm_up=False): input_certified = False")
    if drop_before or drop_after:
        warns.append(f"{drop_before + drop_after} repetition(s) overlapping the record are not complete inside it and were "
                     "dropped")
    excl = SlowTimeExclusions(
        ms, j_lo, j_hi, j_lo, ms - j_hi, n_chirps, int(m_lo), int(drop_before), int(drop_after), int(n_warm_drop), n,
        n_kept, n_excl, int(n - n_in_reps), int(n_masked7), tuple(loc), bool(nwarm_known),
        "kept = local samples [j_lo, j_hi) of every complete repetition; everything else excluded and counted; masked samples "
        "inside a kept window are refused; nothing is filled, interpolated or unwrapped")
    prov = dict(prov)
    prov.update({"t_rep_s": t_rep, "t_keep_s": (ks, ke), "t_anchor_s": anchor, "convention": CONVENTIONS["repetition"],
                 "tau_max_s": tau_max})
    iq = bool(np.iscomplexobj(data))
    return SlowTimeMatrix(_ro(data), fs, t_rep, int(n_chirps), int(k_fast), k_fast / fs, _ro(t_s[starts]), _ro(ms_idx), iq,
                          tuple(channels), excl, status, tuple(warns), MappingProxyType(prov))


# ------------------------------------------------------------------------------------------------ range FFT per chirp
def range_profiles(matrix, window=None, *, n_fft=None, slope_hz_per_s=None, c_mps=_dr.C0) -> RangeProfiles:
    """Per-chirp range spectra of a SlowTimeMatrix: window ('rectangular', 'hann', 'hamming', 'blackman', an ndarray of length K
    or None = rectangular) applied to every chirp BEFORE zero padding (n_fft >= K, else refused), amplitude normalisation
    divide by sum(w) (dsp_spectrum.amplitude_spectrum; real channel: one-sided, doubled). slope_hz_per_s: the SIGNED sweep slope
    S (S > 0 up-ramp): range axis R = -c f_b / (2 S) (I/Q) or c |f_b| / (2 |S|) (real); None -> range axis NOT_EVALUATED."""
    if not isinstance(matrix, SlowTimeMatrix):
        raise Stage8SlowTimeRefusal("matrix", "must be a SlowTimeMatrix")
    k = matrix.n_fast
    if n_fft is not None:
        n_fft = _count(n_fft, "n_fft", 1)
        if n_fft < k:
            raise Stage8SlowTimeRefusal("n_fft", f"n_fft = {n_fft} < K = {k}: truncation is refused (zero padding needs n_fft >= K)")
    w, wname = _resolve_window(window, k)
    slope = None if slope_hz_per_s is None else _num(slope_hz_per_s, "slope_hz_per_s")
    if slope is not None and slope == 0.0:
        raise Stage8SlowTimeRefusal("slope_hz_per_s", "must be non-zero")
    c = _num(c_mps, "c_mps", positive=True)
    rows, spec0 = [], None
    for m in range(matrix.n_chirps):
        sp = _sp.amplitude_spectrum(matrix.data[m], matrix.fs_hz, w, n_fft=n_fft)
        rows.append(sp.complex_values)
        spec0 = sp if spec0 is None else spec0
    vals = np.vstack(rows)
    f = np.asarray(spec0.freq_hz)
    onesided = bool(spec0.onesided)
    if slope is None:
        rng, rstat, rres = None, "NOT_EVALUATED: sweep slope not given", None
    else:
        rng = (_dr.range_from_beat_magnitude(np.abs(f), slope, c) if not matrix.is_iq else _dr.range_from_beat_signed(f, slope, c))
        rstat = ("EVALUATED: stationary-target range axis (apparent range for a moving target)")
        rres = float(_dr.range_resolution(slope, matrix.t_fast_s, c))
    return RangeProfiles(_ro(vals), _ro(f), None if rng is None else _ro(np.asarray(rng, dtype=float)), rstat, onesided,
                         matrix.is_iq, matrix.fs_hz, matrix.n_chirps, k, int(spec0.n_fft), matrix.t_fast_s, matrix.t_rep_s,
                         matrix.fs_hz / k, float(spec0.grid_spacing_hz), rres, wname, float(spec0.sum_w), float(spec0.enbw_bins),
                         slope, matrix.input_status, matrix.warnings, guard_bins=_guard_bins_of(wname, w))


def _guard_bins_of(wname, w) -> float:
    """Null-to-null half width of the main lobe in analysis bins: M + 1 for a named window (M = highest cosine harmonic: the same guard as
    dsp_range._guard_bins); a custom window: the first local minimum of |W| (EMPIRICAL, dsp_window.mainlobe_edge_bins) rounded up; NaN when
    it cannot be measured (the guard is then NOT_EVALUATED and only the DC and Nyquist bins are excluded)."""
    if wname in _win.WINDOW_NAMES:
        return float(len(_win.cosine_series(wname)))
    try:
        return float(math.ceil(_win.mainlobe_edge_bins(w, 16) - 1e-12))
    except ValueError:
        return math.nan


def _guard_keep_mask(profiles):
    """Boolean mask of the range bins OUTSIDE the DC / Nyquist guard: |f| >= guard_bins f_s/K and |f| <= f_s/2 - guard_bins f_s/K (tolerance
    1e-6 bin). I/Q (two-sided) and real (one-sided) alike. NaN guard: only bin 0 and the last bin of a one-sided spectrum are excluded."""
    nb = profiles.values.shape[1]
    g = profiles.guard_bins
    if not math.isfinite(g):
        keep = np.ones(nb, dtype=bool)
        if profiles.onesided:
            keep[0] = keep[-1] = False
        return keep
    af = np.abs(np.asarray(profiles.freq_hz, dtype=float))
    ghz = g * profiles.resolution_hz
    tol = 1e-6 * profiles.resolution_hz
    return (af >= ghz - tol) & (af <= 0.5 * profiles.fs_hz - ghz + tol)


def peak_range_bin(profiles) -> int:
    """Index of the largest mean magnitude (incoherent average over the chirps) among the bins OUTSIDE the DC / Nyquist guard (fix R-01):
    bins closer to DC or to f_s/2 than the null-to-null half width of the window main lobe (`profiles.guard_bins` analysis bins; I/Q and
    real alike) are excluded, because a DC offset (Stage 5 gamma / kappa) or its window leakage can be stronger than the tone and would
    silently give a Doppler of ~0. A line that is stronger inside the guard is REPORTED by `slow_time_series` (`guard_flags`), never ignored
    silently. Ties: the first. Refused when the guard leaves no bin or all remaining bins are zero."""
    if not isinstance(profiles, RangeProfiles):
        raise Stage8SlowTimeRefusal("profiles", "must be a RangeProfiles")
    mag = np.mean(np.abs(profiles.values), axis=0).astype(float)
    keep = _guard_keep_mask(profiles)
    if not np.any(keep):
        raise Stage8SlowTimeRefusal("profiles", f"the DC / Nyquist guard ({profiles.guard_bins!r} bins) leaves no range bin: pass bin_index / "
                                    "freq_hz / range_m explicitly")
    mag[~keep] = -np.inf
    if float(np.max(mag)) <= 0.0:
        raise Stage8SlowTimeRefusal("profiles", "all range bins outside the DC / Nyquist guard are zero: no peak")
    return int(np.argmax(mag))


def slow_time_series(profiles, *, bin_index=None, freq_hz=None, range_m=None, beat_sign=None) -> SlowTimeSeries:
    """The complex value of one range bin versus the chirp index. Select the bin by exactly one of bin_index, freq_hz (nearest
    bin of the beat axis) or range_m (nearest bin of the range axis); none -> the peak of the mean magnitude (reported).
    beat_sign: REQUIRED (+1 or -1) for a REAL record, forbidden for I/Q. It is the declared sign of the complex beat f_b whose
    positive-frequency line the real spectrum shows: -1 conjugates the line (an up-ramp S > 0 with 2 S R / c > |f_D| has
    f_b < 0); +1 uses it as it is. A wrong hypothesis reverses the sign of the Doppler: it is a HYPOTHESIS, not a measurement.
    DEFAULT selection (fix R-01): the strongest mean magnitude OUTSIDE the DC / Nyquist guard (`peak_range_bin`). Whatever the selection mode,
    `guard_flags` / `warnings` report a selected bin inside the guard (SELECTED_IN_GUARD) and a stronger line inside it (STRONGER_LINE_IN_GUARD)."""
    if not isinstance(profiles, RangeProfiles):
        raise Stage8SlowTimeRefusal("profiles", "must be a RangeProfiles")
    given = [v is not None for v in (bin_index, freq_hz, range_m)]
    if sum(given) > 1:
        raise Stage8SlowTimeRefusal("bin_index", "give at most one of bin_index, freq_hz, range_m")
    nb = profiles.values.shape[1]
    if bin_index is not None:
        k = _count(bin_index, "bin_index", 0)
        if k >= nb:
            raise Stage8SlowTimeRefusal("bin_index", f"{k} outside 0 ... {nb - 1}")
        sel = "explicit bin_index"
    elif freq_hz is not None:
        k = int(np.argmin(np.abs(profiles.freq_hz - _num(freq_hz, "freq_hz"))))
        sel = "nearest bin to freq_hz"
    elif range_m is not None:
        if profiles.range_m is None:
            raise Stage8SlowTimeRefusal("range_m", "the range axis is NOT_EVALUATED (no sweep slope was given)")
        k = int(np.argmin(np.abs(profiles.range_m - _num(range_m, "range_m"))))
        sel = "nearest bin to range_m"
    else:
        k = peak_range_bin(profiles)
        sel = "peak of the mean magnitude over the chirps outside the DC / Nyquist guard (peak_range_bin)"
    if profiles.is_iq:
        if beat_sign is not None:
            raise Stage8SlowTimeRefusal("beat_sign", "an I/Q record observes the sign of f_b: beat_sign would be ignored")
        conj, bs = False, None
    else:
        if isinstance(beat_sign, bool) or beat_sign not in (1, -1):
            raise Stage8SlowTimeRefusal("beat_sign", "a REAL record cannot observe the sign of f_b: declare beat_sign = +1 or -1 "
                                        "(hypothesis); without it the signed Doppler is refused")
        if profiles.onesided and k in (0, nb - 1):
            raise Stage8SlowTimeRefusal("bin_index", "the DC and Nyquist bins of a real record have no usable line")
        conj, bs = beat_sign == -1, int(beat_sign)
    v = profiles.values[:, k]
    if conj:
        v = np.conj(v)
    if not float(np.max(np.abs(v))) > 0.0:
        raise Stage8SlowTimeRefusal("bin_index", "the selected range bin is zero in every chirp (phase undefined)")
    rng = None if profiles.range_m is None else float(profiles.range_m[k])
    warns = list(profiles.warnings)
    if not profiles.is_iq:
        warns.append(f"real record: signed Doppler rests on the declared beat_sign = {bs:+d}")
    # fix R-01: DC / Nyquist guard report (any selection mode)
    gflags = []
    keep = _guard_keep_mask(profiles)
    mag = np.mean(np.abs(profiles.values), axis=0).astype(float)
    ghz = profiles.guard_bins * profiles.resolution_hz
    gtxt = (f"{profiles.guard_bins:g} bins = {ghz:.6g} Hz" if math.isfinite(profiles.guard_bins) else "NOT_EVALUATED (bins 0 / Nyquist only)")
    if not keep[k]:
        gflags.append("SELECTED_IN_GUARD")
        warns.append(f"the selected bin ({float(profiles.freq_hz[k]):.6g} Hz) lies within the main-lobe half-width of DC or of the Nyquist frequency "
                     f"(guard {gtxt}): it cannot be separated from a DC offset, its window leakage or aliasing; its Doppler is NOT reliable")
    out = np.flatnonzero(~keep)
    if out.size and float(np.max(mag[out])) > float(mag[k]):
        j = int(out[int(np.argmax(mag[out]))])
        gflags.append("STRONGER_LINE_IN_GUARD")
        warns.append(f"a stronger line lies inside the DC / Nyquist guard (bin {j}, {float(profiles.freq_hz[j]):.6g} Hz, "
                     f"{20.0 * math.log10(float(mag[j]) / float(mag[k])):.1f} dB above the selected bin; guard {gtxt}): a DC offset, leakage or a "
                     "near-DC target; it is not used by the default selection and not analysed")
    return SlowTimeSeries(_ro(np.asarray(v, dtype=complex)), profiles.t_rep_s, profiles.n_chirps, k, float(profiles.freq_hz[k]),
                          rng, sel, profiles.is_iq, bs, bool(conj), profiles.input_status, tuple(warns), guard_flags=tuple(gflags))


def slow_time_series_from_array(values, t_rep_s, *, source="plain array") -> SlowTimeSeries:
    """A slow-time series from a plain complex array (uniform interval T_rep). Never certified (Stage 7 flags UNKNOWN)."""
    t_rep = _num(t_rep_s, "t_rep_s", positive=True)
    a = np.asarray(values)
    if a.ndim != 1 or a.size < MIN_CHIRPS or a.dtype == bool or not np.issubdtype(a.dtype, np.number):
        raise Stage8SlowTimeRefusal("values", f"must be a numeric 1-D array of at least {MIN_CHIRPS} chirps")
    a = np.asarray(a, dtype=complex)
    if not np.all(np.isfinite(a)):
        raise Stage8SlowTimeRefusal("values", "non-finite slow-time values")
    return SlowTimeSeries(_ro(a), t_rep, int(a.size), None, None, None, str(source), True, None, False, _array_status(str(source)),
                          ())


def _check_series(series):
    if not isinstance(series, SlowTimeSeries):
        raise Stage8SlowTimeRefusal("series", "must be a SlowTimeSeries")
    return series


def classify_increment(increment_rad) -> str:
    """'AMBIGUOUS' if |increment| >= pi (the slow-time phase cannot be told from its 2 pi alias), else 'UNAMBIGUOUS'. For an
    UNWRAPPED / predicted increment (EXACT rule); a measured wrapped value is in (-pi, pi] by construction."""
    inc = _num(increment_rad, "increment_rad")
    return "AMBIGUOUS" if _ge_pi(inc) else "UNAMBIGUOUS"


def expected_phase_increment(velocity_mps, t_rep_s, wavelength_m, k_max=2) -> ExpectedIncrement:
    """Predicted per-chirp increment -4 pi v T_rep / lambda (dsp_radar.slow_time_phase_increment), its wrapped value, the
    ambiguity classification (|value| >= pi), v_max = lambda / (4 T_rep) and the alias list."""
    try:
        v = _num(velocity_mps, "velocity_mps")
        t_rep = _num(t_rep_s, "t_rep_s", positive=True)
        lam = _num(wavelength_m, "wavelength_m", positive=True)
        val = float(_dr.slow_time_phase_increment(v, t_rep, lam))
        al = tuple(float(x) for x in _dr.velocity_aliases(v, t_rep, lam, k_max=k_max))
        return ExpectedIncrement(v, val, float(_dr.wrap_phase(val)), _ge_pi(val),
                                 "AMBIGUOUS" if _ge_pi(val) else "UNAMBIGUOUS",
                                 float(_dr.doppler_nyquist_velocity(lam, t_rep)), lam / (2.0 * t_rep), al)
    except _dr.Stage8Refusal as exc:
        raise Stage8SlowTimeRefusal(exc.parameter, str(exc)) from exc


def _ambiguity(inc, t_rep, wavelength_m, v_declared_max_mps, near):
    if wavelength_m is None:
        v_max = interval = None
    else:
        lam = _num(wavelength_m, "wavelength_m", positive=True)
        v_max, interval = float(_dr.doppler_nyquist_velocity(lam, t_rep)), lam / (2.0 * t_rep)
    if v_declared_max_mps is not None:
        vd = _num(v_declared_max_mps, "v_declared_max_mps", positive=True)
        if v_max is None:
            raise Stage8SlowTimeRefusal("wavelength_m", "needed to compare a declared velocity bound with v_max")
        status = "AMBIGUOUS" if (vd >= v_max or _ge_pi(inc)) else "UNAMBIGUOUS_UNDER_DECLARED_BOUND"
        if status != "AMBIGUOUS" and near:
            status = "NEAR_LIMIT"
    elif _ge_pi(inc):
        status = "AMBIGUOUS"
    elif near:
        status = "NEAR_LIMIT"
    else:
        status = "UNKNOWN_BOUND"
    return v_max, interval, status


def slow_time_phase(series, *, method="pulse_pair", wavelength_m=None, v_declared_max_mps=None) -> PhaseIncrement:
    """Per-chirp phase increment of the series (see PhaseIncrement). 'pulse_pair': angle(sum_m z[m+1] conj z[m]) in (-pi, pi]
    (no unwrapping at all); 'unwrapped_slope': the phase steps are wrapped to (-pi, pi], accumulated (EXPLICIT unwrap, the
    number of 2 pi corrections is reported) and the least-squares slope against the chirp index is returned. wavelength_m
    enables velocity and aliases; v_declared_max_mps (declared bound of |v|) enables the AMBIGUOUS / UNAMBIGUOUS_UNDER_DECLARED_
    BOUND classification (|v| bound >= v_max -> ambiguous)."""
    s = _check_series(series)
    z = np.asarray(s.values, dtype=complex)
    if method not in ("pulse_pair", "unwrapped_slope"):
        raise Stage8SlowTimeRefusal("method", "must be 'pulse_pair' or 'unwrapped_slope'")
    if not np.all(np.abs(z) > 0.0) and method == "unwrapped_slope":
        raise Stage8SlowTimeRefusal("values", "a zero slow-time value has no phase (unwrapped_slope refused)")
    jumps, resid = 0, None
    if method == "pulse_pair":
        acc = np.sum(z[1:] * np.conj(z[:-1]))
        if not abs(acc) > 0.0:
            raise Stage8SlowTimeRefusal("values", "the lag-1 correlation of the series is zero: phase increment undefined")
        inc = float(np.angle(acc))
    else:
        ph = np.angle(z)
        raw = np.diff(ph)
        d = np.asarray(_dr.wrap_phase(raw), dtype=float)
        jumps = int(np.count_nonzero(np.abs(raw - d) > math.pi))
        phu = ph[0] + np.concatenate([[0.0], np.cumsum(d)])
        mm = np.arange(z.size, dtype=float)
        mc = mm - mm.mean()
        inc = float(np.sum(mc * (phu - phu.mean())) / np.sum(mc * mc))
        resid = float(np.sqrt(np.mean((phu - phu.mean() - inc * mc) ** 2)))
    near = abs(inc) > math.pi * (1.0 - EDGE_FRACTION)
    v_max, interval, status = _ambiguity(inc, s.t_rep_s, wavelength_m, v_declared_max_mps, near)
    fd = inc / (_TWO_PI * s.t_rep_s)
    if wavelength_m is None:
        vel, aliases = None, None
    else:
        lam = float(wavelength_m)
        vel = float(_dr.velocity_from_phase_increment(inc, s.t_rep_s, lam))
        aliases = tuple(float(x) for x in _dr.velocity_aliases(vel, s.t_rep_s, lam, k_max=2))
    warns = list(s.warnings)
    if jumps:
        warns.append(f"{jumps} 2 pi phase step correction(s) applied by the explicit unwrap (reported, never silent)")
    return PhaseIncrement(method, inc, fd, vel, s.t_rep_s, s.n_chirps, jumps, resid, bool(_ge_pi(inc)), bool(near), status,
                          v_max, interval, aliases, s.input_certified, s.input_status, tuple(warns))


def range_migration(velocity_mps, matrix, slope_hz_per_s, c_mps=_dr.C0) -> RangeMigration:
    """Range-migration indicator |v| M T_rep / cell with cell = c / (2 |S| t_fast) (see RangeMigration)."""
    if not isinstance(matrix, SlowTimeMatrix):
        raise Stage8SlowTimeRefusal("matrix", "must be a SlowTimeMatrix")
    try:
        v = _num(velocity_mps, "velocity_mps")
        slope = _num(slope_hz_per_s, "slope_hz_per_s")
        if slope == 0.0:
            raise Stage8SlowTimeRefusal("slope_hz_per_s", "must be non-zero")
        cell = float(_dr.range_resolution(slope, matrix.t_fast_s, _num(c_mps, "c_mps", positive=True)))
        dist = float(_dr.range_migration_m(v, matrix.n_chirps, matrix.t_rep_s))
        ratio = float(_dr.range_migration_ratio(v, matrix.n_chirps, matrix.t_rep_s, cell))
    except _dr.Stage8Refusal as exc:
        raise Stage8SlowTimeRefusal(exc.parameter, str(exc)) from exc
    mig = ratio > 1.0
    return RangeMigration(v, dist, cell, ratio, "MIGRATES" if mig else "WITHIN_CELL",
                          "ratio > 1: the target leaves its range cell during the M-chirp interval; the stop-and-hop slow-time "
                          "model no longer holds for the bin (DECLARED educational convention)" if mig else
                          "ratio <= 1: the displacement stays inside one range-bin spacing (a spacing, not a -3 dB width)")


# ------------------------------------------------------------------------------------------------------ 8.8 Doppler
def _nu(window, n):
    return _resolve_window(window, n)


def doppler_spectrum(series, window=None, *, n_fft=None, wavelength_m=None) -> DopplerSpectrum:
    """Windowed DFT of the slow-time series (see DopplerSpectrum). window: None / name / ndarray of length M; n_fft >= M (zero
    padding after the window; n_fft < M refused). wavelength_m enables the velocity axis v = -lambda f_D / 2 and v_max."""
    s = _check_series(series)
    m = s.n_chirps
    if n_fft is not None:
        n_fft = _count(n_fft, "n_fft", 1)
        if n_fft < m:
            raise Stage8SlowTimeRefusal("n_fft", f"n_fft = {n_fft} < M = {m}: truncation is refused")
    w, wname = _nu(window, m)
    lam = None if wavelength_m is None else _num(wavelength_m, "wavelength_m", positive=True)
    fs = 1.0 / s.t_rep_s
    sp = _sp.amplitude_spectrum(s.values, fs, w, n_fft=n_fft, onesided=False, shifted=True)
    f = np.asarray(sp.freq_hz)
    vel = None if lam is None else _ro(np.asarray(_dr.velocity_from_doppler(f, lam), dtype=float))
    return DopplerSpectrum(_ro(f), _ro(np.abs(sp.complex_values)), _ro(sp.complex_values), vel, m, int(sp.n_fft), s.t_rep_s,
                           m * s.t_rep_s, 1.0 / (m * s.t_rep_s), float(sp.grid_spacing_hz), 0.5 / s.t_rep_s,
                           None if lam is None else float(_dr.doppler_nyquist_velocity(lam, s.t_rep_s)), wname, float(sp.sum_w),
                           float(sp.enbw_bins), sp, s.input_status, s.warnings)


def doppler_resolution_hz(n_chirps, t_rep_s) -> float:
    """1 / (M T_rep) (Hz): the Doppler resolution cell (EXACT; independent of any zero padding)."""
    return 1.0 / (_count(n_chirps, "n_chirps", 1) * _num(t_rep_s, "t_rep_s", positive=True))


def _dtft_peak(z, w, fs, *, pad=DEFAULT_PAD, onesided=False):
    """(f_hat, amplitude, coarse f, coarse bin, refinement). Maximum of |D(f)|, D(f) = sum z w exp(-j 2 pi f n / fs): coarse grid
    on a zero-padded FFT, then the root of d|D|^2/df = 2 Re(conj(D) D') bracketed by the neighbouring grid points (brentq).
    onesided (real record): the search is restricted to 0 <= f <= fs/2."""
    n = z.size
    zw = z * w
    nfft = int(pad) * n
    spec = np.abs(np.fft.fft(zw, nfft))
    if onesided:
        spec[nfft // 2 + 1:] = -1.0
    k = int(np.argmax(spec))
    step = fs / nfft
    fc = k * step if k <= nfft // 2 else (k - nfft) * step
    nn = np.arange(n, dtype=float)

    def parts(f):
        e = np.exp(-1j * _TWO_PI * f * nn / fs)
        d0 = np.sum(zw * e)
        d1 = np.sum(zw * e * (-1j * _TWO_PI * nn / fs))
        return d0, d1

    def g(f):
        d0, d1 = parts(f)
        return float(np.real(np.conj(d0) * d1))

    lo, hi = fc - step, fc + step
    glo, ghi = g(lo), g(hi)
    if glo > 0.0 >= ghi or glo >= 0.0 > ghi:
        fh = brentq(g, lo, hi, xtol=1e-14 * fs, rtol=4 * _EPS, maxiter=200)
        ref = "root"
    else:
        fh, ref = fc, "COARSE_ONLY"
    d0, _ = parts(fh)
    amp = float(abs(d0) / np.sum(w))
    return fh, amp, fc, k, ref


def _wrap_freq(f, fs):
    h = 0.5 * fs
    w = ((f + h) % fs) - h
    return h if w == -h else float(w)


def estimate_doppler(series, window=None, *, wavelength_m=None, v_declared_max_mps=None,
                     edge_guard_bins=GUARD_BINS_DOPPLER) -> DopplerEstimate:
    """Doppler estimate (f_D, v, amplitude) of a slow-time series: maximum of |DTFT_w| refined by a root (module docstring).
    window None / name / ndarray. Near +-1/(2 T_rep) (within edge_guard_bins) the estimate may have wrapped: status NEAR_NYQUIST.
    The velocity is known modulo lambda / (2 T_rep): ambiguity_status and aliases (needs wavelength_m)."""
    s = _check_series(series)
    m = s.n_chirps
    w, wname = _nu(window, m)
    guard = _num(edge_guard_bins, "edge_guard_bins", nonneg=True)
    z = np.asarray(s.values, dtype=complex)
    if not float(np.max(np.abs(z))) > 0.0:
        raise Stage8SlowTimeRefusal("values", "the slow-time series is zero: no Doppler line")
    fs = 1.0 / s.t_rep_s
    fh, amp, fc, kc, ref = _dtft_peak(z, w, fs)
    fh = _wrap_freq(fh, fs)
    fc = _wrap_freq(fc, fs)
    res = 1.0 / (m * s.t_rep_s)
    edge_bins = (0.5 * fs - abs(fh)) / res
    near = bool(edge_bins < guard)
    inc = _TWO_PI * fh * s.t_rep_s
    near_lim = abs(inc) > math.pi * (1.0 - EDGE_FRACTION)
    v_max, interval, astat = _ambiguity(inc, s.t_rep_s, wavelength_m, v_declared_max_mps, near_lim)
    if wavelength_m is None:
        vel, aliases = None, None
    else:
        lam = float(wavelength_m)
        vel = float(_dr.velocity_from_doppler(fh, lam))
        aliases = tuple(float(x) for x in _dr.velocity_aliases(vel, s.t_rep_s, lam, k_max=2))
    status = "NEAR_NYQUIST" if near else ("COARSE_ONLY" if ref == "COARSE_ONLY" else "EVALUATED")
    warns = list(s.warnings)
    if near:
        warns.append("the tone lies within the edge guard of +-1/(2 T_rep): the estimate may have wrapped (aliasing)")
    if ref == "COARSE_ONLY":
        warns.append("no sign change of d|D|/df inside the bracket: the padded-grid value is returned (COARSE_ONLY)")
    return DopplerEstimate(float(fh), vel, amp, float(fc), int(kc), res, 0.5 * fs, m, s.t_rep_s, wname,
                           float(m * np.sum(w * w) / np.sum(w) ** 2), bool(_is_rect(w)), near, ref, status, v_max, interval,
                           astat, aliases, s.input_certified, s.input_status, tuple(warns))


# ---------------------------------------------------------------------------------------------------------------- CRB
def range_bin_noise_variance(noise_variance_v2, window, n_fast) -> float:
    """sigma_c^2 of the NORMALISED range-bin value (divide by sum(w)) for white complex fast-time noise of variance s^2 per
    sample (E|n|^2): sigma_c^2 = s^2 sum(w^2) / sum(w)^2 = s^2 ENBW / K (EXACT; independent between chirps for independent
    noise). window None / name / ndarray of length K (n_fast = K)."""
    s2 = _num(noise_variance_v2, "noise_variance_v2", positive=True)
    k = _count(n_fast, "n_fast", 1)
    w, _ = _resolve_window(window, k)
    return float(s2 * np.sum(w * w) / np.sum(w) ** 2)


def crb_doppler_closed(amplitude_v, noise_variance_v2, t_rep_s, n_chirps) -> float:
    """6 sigma_c^2 / ((2 pi)^2 A^2 T_rep^2 M (M^2 - 1)) (Hz^2): EXACT CRB of the frequency of A exp(j(2 pi f m T_rep + phi)) in
    circular complex white noise of variance sigma_c^2 (module docstring; Richards 7.63). M >= 3."""
    a = _num(amplitude_v, "amplitude_v", positive=True)
    v = _num(noise_variance_v2, "noise_variance_v2", positive=True)
    t = _num(t_rep_s, "t_rep_s", positive=True)
    m = _count(n_chirps, "n_chirps", 3)
    return 6.0 * v / (_TWO_PI ** 2 * a * a * t * t * m * (m * m - 1.0))


def crb_doppler_exact(amplitude_v, noise_variance_v2, t_rep_s, n_chirps, doppler_hz=0.0, phi_rad=0.0) -> float:
    """(f, f) element of the inverse of the exact Fisher matrix of (A, phi, f) (Hz^2): real and imaginary parts stacked, mean
    mu[m] = A exp(j psi_m), psi_m = 2 pi f m T_rep + phi, noise variance sigma_c^2 / 2 per component; I = sum Re(dmu^H dmu) /
    (sigma_c^2 / 2). Equals the closed form (checked in the tests)."""
    a = _num(amplitude_v, "amplitude_v", positive=True)
    v = _num(noise_variance_v2, "noise_variance_v2", positive=True)
    t = _num(t_rep_s, "t_rep_s", positive=True)
    m = _count(n_chirps, "n_chirps", 3)
    f = _num(doppler_hz, "doppler_hz")
    phi = _num(phi_rad, "phi_rad")
    mm = np.arange(m, dtype=float)
    psi = _TWO_PI * f * t * mm + phi
    e = np.exp(1j * psi)
    d = np.vstack([e, 1j * a * e, 1j * a * (_TWO_PI * t * mm) * e])
    info = np.real(d @ d.conj().T) / (0.5 * v)
    return float(np.linalg.inv(info)[2, 2])


def doppler_crb(amplitude_v, noise_variance_v2, t_rep_s, n_chirps, *, doppler_hz=0.0, phi_rad=0.0, wavelength_m=None,
                guard_bins=GUARD_BINS_DOPPLER, threshold_n_snr=NLS_THRESHOLD_NSNR) -> DopplerCRB:
    """Frequency CRB of the slow-time tone and the status of a comparison with an estimator (see DopplerCRB). amplitude_v: A of
    the normalised range-bin tone; noise_variance_v2: sigma_c^2 of the normalised range bin (`range_bin_noise_variance`);
    doppler_hz: the true f_D (only to test the edge condition; the complex CRB itself does not depend on it)."""
    a = _num(amplitude_v, "amplitude_v", positive=True)
    v = _num(noise_variance_v2, "noise_variance_v2", positive=True)
    t = _num(t_rep_s, "t_rep_s", positive=True)
    m = _count(n_chirps, "n_chirps", 3)
    f = _num(doppler_hz, "doppler_hz")
    gb = _num(guard_bins, "guard_bins", nonneg=True)
    thr = _num(threshold_n_snr, "threshold_n_snr", positive=True)
    lam = None if wavelength_m is None else _num(wavelength_m, "wavelength_m", positive=True)
    exact = crb_doppler_exact(a, v, t, m, f, phi_rad)
    closed = crb_doppler_closed(a, v, t, m)
    std = math.sqrt(exact)
    snr = a * a / v
    nsnr = m * snr
    res = 1.0 / (m * t)
    edge_bins = (0.5 / t - abs(f)) / res
    reasons = []
    if edge_bins < 0.0:
        reasons.append(f"|f_D| = {abs(f):.6g} Hz exceeds the Doppler Nyquist 1/(2 T_rep) = {0.5 / t:.6g} Hz: aliased")
    elif edge_bins < gb:
        reasons.append(f"the tone is {edge_bins:.3g} bins from +-1/(2 T_rep) (< {gb:g} bins): estimates wrap")
    elif (0.5 / t - abs(f)) < CRB_EDGE_SIGMAS * std:
        reasons.append(f"the tone is within {CRB_EDGE_SIGMAS:g} sigma_CRB of +-1/(2 T_rep): estimates wrap")
    if nsnr < thr:
        reasons.append(f"below the NLS threshold: M * SNR_line = {nsnr:.3g} < {thr:g} (EMPIRICAL); outliers make the estimator "
                       "variance exceed the CRB")
    cmp_status = "NOT_EVALUATED" if reasons else "EVALUATED"
    vvar = None if lam is None else (0.5 * lam) ** 2 * exact
    return DopplerCRB("EVALUATED", "", cmp_status, "; ".join(reasons), exact, closed, closed / exact - 1.0, std, vvar,
                      None if vvar is None else math.sqrt(vvar), a, v, m, t, m * t, f, f * m * t, edge_bins, snr, nsnr, thr, gb)


# ---------------------------------------------------------------------------------------------- two-target threshold
def _two_line_response(x, delta, phase, w):
    """Centre-referenced two-line response S(x) = W(x + delta/2) + exp(j phase) W(x - delta/2) of two EQUAL lines at
    +-delta/2 around the midpoint (dsp_spectrum.two_tone_spectrum: rect closed form or direct window sum)."""
    return _sp.two_tone_spectrum(np.asarray(x, dtype=float), delta, phase, w.size, 1.0, None if _is_rect(w) else w)


def _curvature(delta, phase, w, h=CURVATURE_H_BINS):
    s = np.abs(_two_line_response(np.array([-h, 0.0, h]), delta, phase, w)) ** 2
    return float(s[0] + s[2] - 2.0 * s[1])


def two_target_doppler_threshold(window, n_chirps, *, phase_rad=0.0, amp_ratio=1.0, t_rep_s=None) -> TwoTargetThreshold:
    """Smallest separation (bins of 1/(M T_rep)) at which two EQUAL-amplitude Doppler lines show two maxima for the window and
    the relative phase (see TwoTargetThreshold). Refuses amp_ratio != 1 ('amp_ratio': the midpoint criterion is only valid for
    equal amplitudes). The FIRST sign change of the midpoint curvature in [0.3, 3.0] bins (scan step 0.02, then brentq) is
    returned; the root is isolated by a 0.02-bin step (two roots closer than that would be missed: none exists for the
    supported windows, checked in the tests). For the rectangular window and phase 0 the large-M limit is 1.3252
    (root of the second derivative of sinc), 33 % above the Rayleigh interval."""
    m = _count(n_chirps, "n_chirps", 8)
    phi = _num(phase_rad, "phase_rad")
    if _num(amp_ratio, "amp_ratio", positive=True) != 1.0:
        raise Stage8SlowTimeRefusal("amp_ratio", "NOT_EVALUATED: the midpoint criterion needs equal amplitudes (unequal lines shift "
                                    "the minimum off the midpoint)")
    w, wname = _resolve_window(window, m)
    enbw = float(m * np.sum(w * w) / np.sum(w) ** 2)
    crit = ("midpoint becomes a local minimum of |S|^2 (second difference at h = 0.01 bin changes sign), equal amplitudes, "
            f"relative phase {phi:.4g} rad at the record centre")
    grid = np.arange(THRESHOLD_SCAN_LO, THRESHOLD_SCAN_HI + 0.5 * THRESHOLD_SCAN_STEP, THRESHOLD_SCAN_STEP)
    if _curvature(float(grid[0]), phi, w) > 0.0:
        return TwoTargetThreshold(wname, m, phi, enbw, None, None, None, "NO_THRESHOLD", crit +
                                  ": the midpoint is already a minimum at 0.3 bin (e.g. opposite phase): two lobes at ANY "
                                  "separation, which is not resolution (positions biased)")
    lo, hi = float(grid[0]), None
    for d in grid[1:]:                                   # FIRST sign change (later ones belong to the sidelobe region)
        if _curvature(float(d), phi, w) > 0.0:
            hi = float(d)
            break
        lo = float(d)
    if hi is None:
        return TwoTargetThreshold(wname, m, phi, enbw, None, None, None, "NOT_EVALUATED",
                                  crit + f": no sign change in [{THRESHOLD_SCAN_LO}, {THRESHOLD_SCAN_HI}] bins")
    root = float(brentq(lambda d: _curvature(d, phi, w), lo, hi, xtol=1e-9, rtol=4 * _EPS, maxiter=200))
    thz = None if t_rep_s is None else root / (m * _num(t_rep_s, "t_rep_s", positive=True))
    return TwoTargetThreshold(wname, m, phi, enbw, root, thz, root, "EVALUATED", crit)


def two_target_threshold_table(n_chirps, names=_win.WINDOW_NAMES, phases=(0.0, 0.5 * math.pi), t_rep_s=None) -> tuple:
    """TwoTargetThreshold for every window name and every relative phase (rows ordered by window, then phase)."""
    return tuple(two_target_doppler_threshold(nm, n_chirps, phase_rad=ph, t_rep_s=t_rep_s) for nm in names for ph in phases)


# ----------------------------------------------------------------------------------------------------- CW Doppler
def cw_doppler(record, window=None, *, wavelength_m=None, edge_guard_bins=None) -> CWDopplerEstimate:
    """Doppler directly from a CW IF record (a dsp_record.SampledRecord; no slow time). I/Q record: signed f_D (the DTFT-peak
    estimator of estimate_doppler with f_s of the record), v = -lambda f_D / 2. Real record: |f_D| only (sign_observable False,
    velocity None; speed = lambda |f_D| / 2), peak searched in [0, f_s/2]; within GUARD_BINS_REAL bins of 0 or f_s/2 the
    mirror line biases the estimate (near_edge, status NEAR_EDGE). The DC level of a real record is NOT removed (a DC offset leaks
    into the peak search near 0: remove it before, or use a window)."""
    if not isinstance(record, _rec.SampledRecord):
        raise Stage8SlowTimeRefusal("record", "must be a dsp_record.SampledRecord")
    n = record.N
    if n < _win.MIN_WINDOW_LENGTH:
        raise Stage8SlowTimeRefusal("record", f"N = {n} < {_win.MIN_WINDOW_LENGTH}")
    w, wname = _resolve_window(window, n)
    lam = None if wavelength_m is None else _num(wavelength_m, "wavelength_m", positive=True)
    z = np.asarray(record.samples)
    iq = bool(record.is_iq)
    guard = (GUARD_BINS_DOPPLER if iq else GUARD_BINS_REAL) if edge_guard_bins is None else _num(edge_guard_bins, "edge_guard_bins",
                                                                                                  nonneg=True)
    if not float(np.max(np.abs(z))) > 0.0:
        raise Stage8SlowTimeRefusal("record", "the record is zero: no Doppler line")
    fh, amp, fc, kc, ref = _dtft_peak(np.asarray(z, dtype=complex), w, record.fs, onesided=not iq)
    res = record.fs / n
    if iq:
        fh = _wrap_freq(fh, record.fs)
        edge = (0.5 * record.fs - abs(fh)) / res
    else:
        fh = abs(float(fh))
        edge = min(fh, 0.5 * record.fs - fh) / res
    near = bool(edge < guard)
    warns = list(record.warnings)
    if not iq:
        warns.append("real record: only |f_D| is observable; the sign (approaching / receding) is NOT_EVALUATED")
    if near:
        warns.append("the line is within the edge guard (mirror / wrap): the estimate may be biased")
    status = "NEAR_EDGE" if near else ("COARSE_ONLY" if ref == "COARSE_ONLY" else "EVALUATED")
    if ref == "COARSE_ONLY":
        warns.append("no sign change of d|D|/df inside the bracket: the padded-grid value is returned (COARSE_ONLY)")
    vel = None if (lam is None or not iq) else float(_dr.velocity_from_doppler(fh, lam))
    spd = None if lam is None else abs(0.5 * lam * fh)
    return CWDopplerEstimate(float(fh), vel, spd, bool(iq), amp, res, record.fs, n, record.T_obs, wname, bool(_is_rect(w)), near, ref,
                             status, iq, record.input_certified, record.input_status, tuple(warns))
