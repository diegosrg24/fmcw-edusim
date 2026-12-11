"""Extension E8a - TIME-FREQUENCY analysis of a digitalized record (STFT / spectrogram, ridge tracking, per-segment tone fit, theory-vs-
estimate comparison, range-time map, range-bin phase series). SYNTHETIC / educational.

Record: build_ext/E8a/IMPLEMENTATION_NOTES.md. Imports (read-only): dsp_record, dsp_spectrum, dsp_window, dsp_radar, dsp_slowtime and
dsp_tone (the NLS tone fit and the CRB of a segment), plus the sibling dsp_phase. Nothing here touches Stages 1-7.

CRITICAL ESTIMATOR RULE. Every estimator here (`track_ridge`, `fit_segments`, `range_time_map`, `range_peak_track`,
`range_bin_phase_series`) consumes ONLY a digitalized `dsp_record.SampledRecord` / `stage7.Stage7Result` and never a true range,
velocity, displacement or beat. The THEORETICAL beat enters only `compare_beat`, as a SEPARATE argument, AFTER the estimate exists
(evaluation only; the estimate object is not modified and a test shows it is unchanged by the theory).

(1) STFT / SPECTROGRAM (`stft`, `spectrogram`). Segments of L = segment_length samples start at k * hop (k = 0 ... n_seg - 1,
n_seg = (N - L) // hop + 1): COMPLETE segments only; no padding of the record edges, no silent drop: the samples beyond the last segment
are counted (`uncovered_tail_samples`). The window (a name of dsp_window, an ndarray of length L, or None = rectangular) multiplies
the segment BEFORE the optional zero padding to n_fft >= L (n_fft < L is refused). Each segment spectrum is `dsp_spectrum.
amplitude_spectrum` / `periodogram` with that window (one-sided real / two-sided I/Q, ascending frequency axis): amplitude =
|DFT(x w)| / sum(w) (a bin-centred real tone of peak amplitude A reads A, one-sided doubled), PSD = |DFT(x w)|^2 / (f_s sum(w^2))
(V^2/Hz; sum over the two-sided bins times f_s / n_fft = sum|x w|^2 / sum(w^2) exactly, per segment). TIME AXIS = segment centres:
t_k = t_0 + (k hop + c_w) / f_s with c_w the SYMMETRY centre of the window in sample units ((L - 1)/2 for a sample-symmetric window or the
rectangular one, L/2 for the periodic (DFT-even) Hann / Blackman of dsp_window, whose w[0] = 0 lies outside the symmetric set); a window that is
not symmetric in that sense (the periodic Hamming has w[0] = 0.08) gets the FIRST-ORDER MOMENT CENTRE (`window_centre_index`; error O(q^2)).
This is the instant to which the peak of the spectrum of a linear chirp belongs EXACTLY for the symmetric cases (DERIVED: with the segment
centred at c_w the windowed chirp is an even function of the local index times a pure tone, so |X(f)| is even about f(t_c)).
OVERLAP / COLA: the overlap-add sum of the window over the hops, p[r] = sum_k w[r + k hop], is constant iff the window is COLA for that hop
(`cola_sum`: sum(w)/hop); the same for w^2 (`cola_energy`: sum(w^2)/hop) which is the condition under which the segment energies add up to
the record energy times a constant: sum_k sum_n |x[n + k hop] w[n]|^2 = (sum(w^2)/hop) sum_m |x[m]|^2 over the samples covered by a full set of
overlapping segments (EXACT; the edge samples are covered by fewer segments). RESOLUTION TRADE-OFF (exact definitions): frequency cell
1/T_seg = f_s / L (zero padding never changes it), time spacing of the estimates = hop / f_s, segment duration T_seg = L / f_s; the cell
satisfies delta_f T_seg = 1: a finer frequency cell needs a longer segment and a coarser time resolution, and vice versa. No reassignment.

(2) TIME-VARYING BEAT FREQUENCY. `track_ridge`: per segment the strongest line of the spectrogram row outside the DC / Nyquist guard of
the window main lobe (the same policy as dsp_slowtime, fix R-01) and an optional band, interpolated by 'parabolic' (3-point parabola of the
log magnitude on the padded grid; DERIVED here, same formula family as dsp_range, Richards 5.96-5.97 CONFIRMED in build_stage8/lit),
'dtft_root' (the root of d|DTFT_w|/df inside +-1 grid step of the coarse peak: the exact stationary point of the windowed spectrum; the same
construction as dsp_slowtime._dtft_peak with a band-restricted bracket) or 'grid' (no interpolation). `fit_segments`: dsp_tone.fit_tone (NLS,
no window) on every segment inside a bracket (a declared bracket, the ridge +- bracket_bins, or the whole domain), with the per-segment
CRB-TYPE value from dsp_tone.tone_crb. QUASI-STATIONARITY (the validity condition of an instantaneous frequency read from a segment): the
frequency change within a segment must be small against the resolution 1/T_seg: q = |df/dt| T_seg^2 << 1 (the ratio of the change over the
segment, |df/dt| T_seg, to the cell 1/T_seg). q is REPORTED per segment: from a DECLARED chirp rate (`chirp_rate_hz_per_s`, a hypothesis) or
from the local slope of the ESTIMATED ridge (np.gradient over the valid segments, an estimate computed from the digitalized data only).
Segments with q > max_quasi_stationarity are marked NOT_QUASI_STATIONARY (value kept, flagged); their CRB-type comparison is NOT_EVALUATED. The
CRB-type value of a segment is a MODEL (constant-frequency tone of amplitude A in white Gaussian noise of KNOWN variance, N * SNR_line >=
dsp_tone.NLS_THRESHOLD_NSNR, quasi-stationary); the amplitude is the plug-in estimate; NOT_EVALUATED with the reason where a hypothesis
fails. No certified accuracy bound is produced (Stage 8 policy).
  Linear chirp, exact result (DERIVED, tested): for a window symmetric about c_w the stationary point of |DTFT_w| lies at f(t_c); it is the
MAXIMUM while Re[conj(sum w e^{j theta_m}) sum w m^2 e^{j theta_m}] > 0 (theta_m = pi mu m^2 / f_s^2, m centred index): the ridge reads the
instantaneous frequency at the segment centre with no deterministic bias; a tapered window broadens the line and a fast chirp (q of order
1) splits it (Fresnel ripple): then the maximum is not the centre frequency.

(3) RANGE-TIME MAP (`range_time_map`) of a repeated-chirp record: `dsp_slowtime.build_slow_time_matrix` + `range_profiles` (the Stage 8
conventions of dsp_radar, signed range R = -c f_b / (2 S) for I/Q, R = c |f_b| / (2 |S|) for a real channel) and the chirps stacked against
slow time. Axes: range [m] ASCENDING, time [s] = the centre of the kept fast-time window of each chirp (t_first_sample + c_w / f_s; the
instant to which the beat reading belongs), chirp start time and repetition index also given. Magnitude and (WRAPPED) phase of the complex
profile values are available (`magnitude`, `phase`; explicit unwrapping is dsp_phase). The map carries the input_status flags of the record
(never promoted), the exclusions / warnings of the matrix, the guard bins and the range-bin spacing. A MOVING target shows the APPARENT
range R - c f_D / (2 S) (range-Doppler coupling, constant for a constant velocity) and migrates by v T_rep per chirp (range migration
indicator: dsp_slowtime.range_migration). `range_peak_track` follows the strongest bin outside the DC guard per chirp (same refinements).
(4) `range_bin_phase_series`: the complex value of ONE range bin versus slow time (dsp_slowtime.slow_time_series: DC / Nyquist guard flags,
beat_sign declared for a real record), its magnitude, wrapped phase and absolute time axis; `unwrap` calls dsp_phase.unwrap_phase.

KINDS. exact relation: segment / time / frequency axis algebra, DFT normalisations (dsp_spectrum), COLA sums, the symmetry-centre property,
resolution cell; model approximation: quasi-stationary instantaneous frequency, CRB-type values, stop-and-hop range-time model of
dsp_slowtime; numerical discretization: FFT rounding ~ eps log2 L, parabolic bias (deterministic, window dependent), root finding of the
DTFT peak (tolerance in the code), NLS grid + Brent; educational simplification: one tone per segment, ideal I/Q, no clutter. Everything is
SYNTHETIC; sampling rates, windows and scenes are EXAMPLES; no hardware claim.

LITERATURE (read-only; nothing copied). Richards 2nd ed. 5.96-5.97 (parabolic interpolation of |Y|, PDF p. 383) and 5.3.1-5.3.2 (DTFT /
DFT, window before zero padding, PDF pp. 369-376) are CONFIRMED in build_stage8/lit/LITERATURE_STATUS.md; the short-time Fourier transform
conventions (segment centres, COLA) are DERIVED here and cross-checked against scipy.signal.ShortTimeFFT / check_COLA (an independent
implementation, not a source claim); the instantaneous-frequency validity condition and the symmetry-centre property are DERIVED.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from scipy.optimize import brentq

from . import dsp_phase as _ph
from . import dsp_radar as _dr
from . import dsp_record as _rec
from . import dsp_slowtime as _st
from . import dsp_spectrum as _sp
from . import dsp_tone as _tone
from . import dsp_window as _win

__all__ = ["TimeFrequencyRefusal", "OverlapAdd", "STFTResult", "RidgeResult", "SegmentFitResult", "BeatComparison", "RangeTimeMap",
           "RangePeakTrack", "RangeBinPhaseSeries", "window_centre_index", "overlap_add", "stft", "spectrogram", "quasi_stationarity_ratio",
           "track_ridge", "fit_segments", "compare_beat", "range_time_map", "range_peak_track", "range_bin_phase_series"]

LABEL = "SYNTHETIC"
SCOPE = ("E8a time-frequency analysis of a digitalized record: STFT / spectrogram, ridge tracking, per-segment NLS tone fit with CRB-type "
         "MODEL values, theory-vs-estimate comparison (evaluation only), range-time map, range-bin phase series; no clutter, no detection, "
         "no certified accuracy bound")
_EPS = float(np.finfo(float).eps)
_TWO_PI = 2.0 * math.pi
MIN_SEGMENT = 4
QS_MAX = 0.5                      # POLICY: q = |df/dt| T_seg^2 above 0.5 is NOT_QUASI_STATIONARY (see IMPLEMENTATION_NOTES for the measurement)
DEFAULT_PAD = 4                   # n_fft default = DEFAULT_PAD * L (coarse grid of the ridge search; the refinement is not grid limited)
RIDGE_METHODS = ("dtft_root", "parabolic", "grid")
SCALINGS = ("amplitude", "psd")
UNITS = MappingProxyType({"time_s": "s", "freq_hz": "Hz", "amplitude": "same unit as the record samples (V)", "psd": "V^2/Hz",
                          "range_m": "m", "phase_rad": "rad", "resolution_hz": "Hz (f_s / L)", "hop_s": "s",
                          "quasi_stationarity": "1 (|df/dt| T_seg^2)", "crb_std_hz": "Hz", "slope_hz_per_s": "Hz/s"})
KINDS = MappingProxyType({
    "stft": "EXACT axes / normalisation (dsp_spectrum per segment); NUMERICAL rounding eps log2 L",
    "cola": "EXACT sums over the hops (constant within the derived rounding tolerance)",
    "ridge": "ESTIMATE; 'dtft_root' exact stationary point (NUMERICAL tolerance), 'parabolic' deterministic bias",
    "segment_fit": "ESTIMATE (NLS, dsp_tone.fit_tone); crb_std_hz is a MODEL value with hypotheses",
    "quasi_stationarity": "MODEL validity indicator q = |df/dt| T_seg^2 (rate declared or estimated from the ridge)",
    "compare_beat": "EVALUATION against a separately supplied theory; never an estimator input",
    "range_time_map": "EXACT Stage 8 range axis; MODEL stop-and-hop slow time; apparent range for a moving target",
})
CONVENTIONS = MappingProxyType({
    "segments": "segment k = samples [k hop, k hop + L); complete segments only; no edge padding; n_seg = (N - L) // hop + 1",
    "time": "t_k = t_0 + (k hop + c_w) / f_s, c_w = window symmetry centre ((L-1)/2 sample-symmetric / rectangular, L/2 periodic)",
    "frequency": "ascending; one-sided 0 ... f_s/2 for a real record, two-sided -f_s/2 < f <= f_s/2 for I/Q (the line of z at +f_b)",
    "amplitude": "|DFT(x w)| / sum(w) (one-sided doubled); a bin-centred tone of amplitude A reads A (dsp_spectrum)",
    "psd": "|DFT(x w)|^2 / (f_s sum(w^2)) V^2/Hz (dsp_spectrum.periodogram)",
    "range": "R = -c f_b / (2 S) (I/Q, signed) or c |f_b| / (2 |S|) (real); the map axis is ascending; moving targets read R_apparent",
    "slow_time": "chirp m at t_anchor + m T_rep; the map time is the centre of the kept window; the phase of a range bin changes by "
                 "-4 pi v T_rep / lambda per chirp (v > 0 receding)",
})
HYPOTHESES = MappingProxyType({
    "quasi_stationary": "frequency change within a segment << 1/T_seg: q = |df/dt| T_seg^2 <= max_quasi_stationarity",
    "one_tone": "one tone per segment (a second line is not modelled)",
    "crb": "constant-frequency tone of amplitude A in white Gaussian noise of KNOWN variance; N * SNR_line >= dsp_tone.NLS_THRESHOLD_NSNR; "
           "unbiased estimators; the plug-in amplitude is the fitted one; NOT a certified bound",
    "range_time": "stop-and-hop: the range is frozen inside a chirp; point target; no clutter; the DC / Nyquist guard of the window applies",
})


class TimeFrequencyRefusal(ValueError):
    """A case dsp_tf does not support or an invalid parameter. `parameter` names the offending parameter."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _int(v, name, minimum):
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < minimum:
        raise TimeFrequencyRefusal(name, f"must be an integer >= {minimum}, got {v!r}")
    return int(v)


def _num(x, name, *, positive=False, nonneg=False):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TimeFrequencyRefusal(name, f"must be a finite real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise TimeFrequencyRefusal(name, f"must be finite, got {x!r}")
    if positive and not v > 0.0:
        raise TimeFrequencyRefusal(name, f"must be > 0, got {x!r}")
    if nonneg and v < 0.0:
        raise TimeFrequencyRefusal(name, f"must be >= 0, got {x!r}")
    return v


def _convert(exc, parameter=None):
    return TimeFrequencyRefusal(parameter or getattr(exc, "parameter", "input"), str(exc))


# ---------------------------------------------------------------------------------------------------------------- windows
def _resolve_window(window, n):
    """(window array of length n, name). None / 'rectangular' -> ones; a dsp_window name -> its periodic form; an ndarray of length n is
    used as given ('custom'). Anything else is refused."""
    if window is None:
        return np.ones(n), "rectangular"
    if isinstance(window, str):
        if window == "rectangular":
            return np.ones(n), "rectangular"
        if window not in _win.WINDOW_NAMES:
            raise TimeFrequencyRefusal("window", f"unknown window {window!r}; use one of {_win.WINDOW_NAMES}, an ndarray or None")
        try:
            return _win.make_window(window, n), window
        except ValueError as exc:
            raise TimeFrequencyRefusal("window", f"window {window!r} of length {n}: {exc}") from exc
    w = np.asarray(window)
    if w.ndim != 1 or w.size != n or np.iscomplexobj(w) or w.dtype == bool or not np.issubdtype(w.dtype, np.number):
        raise TimeFrequencyRefusal("window", f"an ndarray window must be real, 1-D of length {n}, got shape {w.shape}")
    w = np.asarray(w, dtype=float)
    if not (np.all(np.isfinite(w)) and float(np.sum(w)) > 0.0 and float(np.sum(w * w)) > 0.0):
        raise TimeFrequencyRefusal("window", "window must be finite with sum(w) > 0")
    return w, "custom"


def window_centre_index(w):
    """(c_w, kind): the instant, in sample units from the segment start, to which the spectral peak of a linear chirp belongs.
      * (L - 1)/2 when w[n] = w[L-1-n] (rectangular, sample-symmetric windows): EXACT (evenness argument, module docstring);
      * L/2 when w[0] = 0 and w[n] = w[L-n] for n = 1 ... L-1 (the periodic / DFT-even Hann and Blackman of dsp_window): EXACT, because the
        sample n = 0 carries no weight and the remaining weights are symmetric about L/2;
      * otherwise (e.g. the periodic Hamming, w[0] = 0.08, or any asymmetric window) the FIRST-ORDER MOMENT CENTRE
        c = (S0 S3 - S1 S2) / (2 (S0 S2 - S1^2)), S_k = sum_n w[n] n^k (DERIVED: for a chirp of small rate the peak of |DTFT_w|^2 minimises
        sum_nm w_n w_m (n - m)^2 (Delta - mu (n + m)/2)^2, whence Delta = mu c). It equals the symmetry centre for a symmetric window; for an
        asymmetric one the remaining error of the instantaneous-frequency reading is O(q^2) (q = |df/dt| T_seg^2), not zero.
    Symmetry tolerance 64 eps max|w|."""
    w = np.asarray(w, dtype=float)
    n = w.size
    tol = 64.0 * _EPS * float(np.max(np.abs(w)))
    if np.all(np.abs(w - w[::-1]) <= tol):
        return (n - 1) / 2.0, "sample-symmetric: centre (L-1)/2 (exact)"
    if n >= 3 and abs(w[0]) <= tol and np.all(np.abs(w[1:] - w[1:][::-1]) <= tol):
        return n / 2.0, "periodic (DFT-even, w[0] = 0): centre L/2 (exact)"
    idx = np.arange(n, dtype=float) - (n - 1) / 2.0          # centred index: the moments are conditioned, c is shifted back
    s0, s1, s2, s3 = (float(np.sum(w * idx ** k)) for k in range(4))
    den = 2.0 * (s0 * s2 - s1 * s1)
    if not den > 0.0:
        raise TimeFrequencyRefusal("window", "the window has no usable moment centre (degenerate second moment)")
    return (n - 1) / 2.0 + (s0 * s3 - s1 * s2) / den, "asymmetric window: first-order moment centre (error O(q^2))"


@dataclass(frozen=True)
class OverlapAdd:
    """Overlap-add sums of a window over a hop. p_sum[r] = sum_k w[r + k hop], p_energy[r] = sum_k w[r + k hop]^2 for r = 0 ... hop - 1 (the
    steady-state sum at a sample m is p[m mod hop]). cola_sum / cola_energy: constant within tol = 4 (L/hop + 1) eps max(p) (derived: a sum
    of ceil(L/hop) terms, rounding eps each). sum_value = sum(w)/hop and energy_value = sum(w^2)/hop when constant (EXACT: the mean over r of p),
    else NaN. deviation = (max - min) / mean."""
    hop: int
    length: int
    p_sum: np.ndarray
    p_energy: np.ndarray
    cola_sum: bool
    cola_energy: bool
    sum_value: float
    energy_value: float
    sum_deviation: float
    energy_deviation: float


def overlap_add(window, hop) -> OverlapAdd:
    """COLA analysis of `window` (ndarray) for `hop` samples (see `OverlapAdd`). EXACT sums."""
    w = np.asarray(window, dtype=float)
    if w.ndim != 1 or w.size < 2:
        raise TimeFrequencyRefusal("window", "must be a 1-D array of at least 2 samples")
    h = _int(hop, "hop", 1)
    if h > w.size:
        raise TimeFrequencyRefusal("hop", f"hop = {h} > L = {w.size}: the segments would leave gaps")
    p1 = np.array([float(np.sum(w[r::h])) for r in range(h)])
    p2 = np.array([float(np.sum(w[r::h] ** 2)) for r in range(h)])
    k = w.size / h + 1.0

    def const(p):
        tol = 4.0 * k * _EPS * float(np.max(np.abs(p)))
        mean = float(np.mean(p))
        dev = float((np.max(p) - np.min(p)) / mean) if mean != 0.0 else math.inf
        return bool(np.max(p) - np.min(p) <= tol), dev, mean

    c1, d1, m1 = const(p1)
    c2, d2, m2 = const(p2)
    return OverlapAdd(h, int(w.size), _ro(p1), _ro(p2), c1, c2, m1 if c1 else math.nan, m2 if c2 else math.nan, d1, d2)


# ------------------------------------------------------------------------------------------------------------------ STFT
@dataclass(frozen=True, eq=False)
class STFTResult:
    """Short-time Fourier transform / spectrogram of a record. values[k, f]: amplitude |DFT(x w)|/sum(w) (scaling 'amplitude') or PSD (V^2/Hz,
    'psd'); complex_values (amplitude only, else None). freq_hz ascending (one-sided real / two-sided I/Q); time_s = segment centres;
    start_index / start_time_s: first sample of each segment. segment_length L, hop, n_fft, n_segments; fs_hz; window (array), window_name,
    window_centre_samples c_w and its kind, sum_w, sum_w2, enbw_bins; resolution_hz = f_s / L (cell, NOT the padded grid spacing),
    grid_spacing_hz = f_s / n_fft, segment_s = L / f_s, hop_s, overlap_fraction = 1 - hop / L; cola (OverlapAdd), uncovered_tail_samples
    (samples after the last segment), input_status / input_certified carried, normalization_note. SYNTHETIC; read-only arrays."""
    values: np.ndarray
    complex_values: object
    freq_hz: np.ndarray
    time_s: np.ndarray
    start_index: np.ndarray
    start_time_s: np.ndarray
    scaling: str
    onesided: bool
    is_iq: bool
    fs_hz: float
    n_samples: int
    segment_length: int
    hop: int
    n_fft: int
    n_segments: int
    window: np.ndarray
    window_name: str
    window_centre_samples: float
    window_centre_kind: str
    sum_w: float
    sum_w2: float
    enbw_bins: float
    resolution_hz: float
    grid_spacing_hz: float
    segment_s: float
    hop_s: float
    overlap_fraction: float
    cola: OverlapAdd
    uncovered_tail_samples: int
    input_status: object
    input_certified: bool
    warnings: tuple
    normalization_note: str
    validity_note: str
    label: str = LABEL
    scope: str = SCOPE
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS


def _check_record(record):
    if not isinstance(record, _rec.SampledRecord):
        raise TimeFrequencyRefusal("record", "must be a dsp_record.SampledRecord (plain arrays: dsp_record.from_arrays)")
    return record


def _segment_grid(n, length, hop):
    if length > n:
        raise TimeFrequencyRefusal("segment_length", f"L = {length} > N = {n}: no complete segment")
    if hop > length:
        raise TimeFrequencyRefusal("hop", f"hop = {hop} > L = {length}: samples between segments would be skipped (refused, never silent)")
    n_seg = (n - length) // hop + 1
    return n_seg, np.arange(n_seg, dtype=np.int64) * hop


def stft(record, *, segment_length, hop, window="hann", n_fft=None, scaling="amplitude", onesided=None) -> STFTResult:
    """STFT / spectrogram (see the module docstring, section 1). scaling 'amplitude' (default) or 'psd'. onesided None: real -> True,
    I/Q -> False (a one-sided I/Q request is refused). Window name / ndarray / None (rectangular). n_fft >= L (zero padding AFTER the
    window; default L). Segment spectra are computed by dsp_spectrum, so the amplitude / PSD normalisations are those of Stage 8.3. Refusals
    (`.parameter`): record, segment_length (< 4, > N), hop (< 1, > L), window, n_fft, scaling, onesided."""
    rec = _check_record(record)
    length = _int(segment_length, "segment_length", MIN_SEGMENT)
    hop = _int(hop, "hop", 1)
    if scaling not in SCALINGS:
        raise TimeFrequencyRefusal("scaling", f"must be one of {SCALINGS}, got {scaling!r}")
    n_seg, starts = _segment_grid(rec.N, length, hop)
    w, wname = _resolve_window(window, length)
    cw, ckind = window_centre_index(w)
    oa = overlap_add(w, hop)
    x = np.asarray(rec.samples)
    rows, cplx, freq = [], [], None
    try:
        for s0 in starts:
            seg = x[s0:s0 + length]
            if scaling == "amplitude":
                sp = _sp.amplitude_spectrum(seg, rec.fs, w, n_fft=n_fft, onesided=onesided, shifted=True)
                cplx.append(sp.complex_values)
                rows.append(sp.values)
            else:
                sp = _sp.periodogram(seg, rec.fs, w, n_fft=n_fft, onesided=onesided, shifted=True)
                rows.append(sp.values)
            freq = sp.freq_hz
    except _sp.Stage8SpectrumRefusal as exc:
        raise _convert(exc) from exc
    meta = sp
    vals = np.vstack(rows)
    tstart = np.asarray(rec.t_s)[starts]
    time_s = tstart + cw / rec.fs
    warns = list(rec.warnings)
    if not rec.input_certified:
        warns.append(_rec.NOT_CERTIFIED_NOTE)
    tail = int(rec.N - ((n_seg - 1) * hop + length))
    if tail:
        warns.append(f"{tail} sample(s) after the last complete segment are not covered (reported, never padded)")
    if not oa.cola_sum:
        warns.append("the window is not COLA for this hop (sum of the overlapped windows is not constant): the amplitude of a stationary "
                     "tone is unaffected per segment, but overlap-add reconstruction would be modulated")
    note = ("per-segment normalisation of dsp_spectrum: amplitude |DFT(x w)|/sum(w), PSD |DFT(x w)|^2/(f_s sum(w^2)); "
            + (f"COLA for w^2 (energy): the segment energies add up to {oa.energy_value:.9g} x the record energy over the fully covered "
               "samples" if oa.cola_energy else "the window^2 is NOT COLA for this hop: the segment energies do not add up uniformly"))
    return STFTResult(_ro(vals), _ro(np.vstack(cplx)) if scaling == "amplitude" else None, _ro(freq), _ro(time_s), _ro(starts),
                      _ro(tstart), scaling, bool(meta.onesided), bool(rec.is_iq), float(rec.fs), int(rec.N), length, hop,
                      int(meta.n_fft), int(n_seg), _ro(w), wname, float(cw), ckind, float(meta.sum_w), float(meta.sum_w2),
                      float(meta.enbw_bins), float(rec.fs / length), float(meta.grid_spacing_hz), length / rec.fs, hop / rec.fs,
                      1.0 - hop / length, oa, tail, rec.input_status, rec.input_certified, tuple(warns), note,
                      "frequency cell f_s / L and time spacing hop / f_s are exact definitions (cell x T_seg = 1); the time of a spectral "
                      "estimate is the window symmetry centre; no reassignment")


def spectrogram(record, *, segment_length, hop, window="hann", n_fft=None, onesided=None) -> STFTResult:
    """The PSD spectrogram: `stft(..., scaling='psd')` (V^2/Hz per segment, dsp_spectrum.periodogram normalisation)."""
    return stft(record, segment_length=segment_length, hop=hop, window=window, n_fft=n_fft, scaling="psd", onesided=onesided)


def quasi_stationarity_ratio(rate_hz_per_s, segment_s) -> float:
    """q = |df/dt| T_seg^2 (EXACT definition): the change of frequency over a segment, |df/dt| T_seg, in units of the cell 1/T_seg."""
    return abs(_num(rate_hz_per_s, "rate_hz_per_s")) * _num(segment_s, "segment_s", positive=True) ** 2


def _qs_from_ridge(time_s, freq_hz, segment_s, declared_rate):
    """q per segment: from the declared chirp rate, or the local slope of the ridge (np.gradient over the finite entries)."""
    n = time_s.size
    if declared_rate is not None:
        r = abs(_num(declared_rate, "chirp_rate_hz_per_s"))
        return np.full(n, r * segment_s ** 2), "declared chirp rate"
    q = np.full(n, math.nan)
    ok = np.isfinite(freq_hz)
    if np.count_nonzero(ok) >= 2:
        g = np.gradient(freq_hz[ok], time_s[ok])
        q[ok] = np.abs(g) * segment_s ** 2
    return q, "local slope of the estimated ridge (np.gradient over the valid segments)"


# ------------------------------------------------------------------------------------------------------------ peak refine
def _dtft_terms(zw, f, fs):
    n = np.arange(zw.size, dtype=float)
    e = np.exp(-1j * _TWO_PI * f * n / fs)
    return np.sum(zw * e), np.sum(zw * e * (-1j * _TWO_PI * n / fs))


def _refine_dtft(zw, fs, f0, step):
    """Root of g(f) = Re(conj(D) D') (the derivative of |D|^2 / 2) inside [f0 - step, f0 + step] of the windowed DTFT D(f) = sum zw e^{-j 2 pi f n / fs}
    (brentq). Returns (f_hat, 'root') or (f0, 'COARSE_ONLY') without a sign change. NUMERICAL (xtol 1e-14 fs)."""
    def g(f):
        d0, d1 = _dtft_terms(zw, f, fs)
        return float(np.real(np.conj(d0) * d1))

    lo, hi = f0 - step, f0 + step
    glo, ghi = g(lo), g(hi)
    if glo > 0.0 >= ghi or glo >= 0.0 > ghi:
        return brentq(g, lo, hi, xtol=1e-14 * fs, rtol=4 * _EPS, maxiter=200), "root"
    return f0, "COARSE_ONLY"


PARABOLA_FLOOR = 1e-6          # POLICY: a neighbour below 1e-6 of the centre is at the FFT rounding floor (~1e-15): the log parabola is meaningless


def _parabolic_log(a, b, c):
    """p [grid steps] of the 3-point parabola of the log magnitudes (a, b, c) around the central b; NaN when degenerate (a neighbour below
    PARABOLA_FLOOR x b, i.e. at the rounding floor of an exactly bin-centred tone with a window of zero sidelobes there; not a concave peak)."""
    if not (b > 0.0 and a > PARABOLA_FLOOR * b and c > PARABOLA_FLOOR * b):
        return math.nan
    la, lb, lc = math.log(a), math.log(b), math.log(c)
    den = la - 2.0 * lb + lc
    if not den < 0.0:
        return math.nan
    return 0.5 * (la - lc) / den


# ----------------------------------------------------------------------------------------------------------------- ridge
@dataclass(frozen=True, eq=False)
class RidgeResult:
    """Ridge of the spectrogram: one frequency per segment. freq_hz (NaN where no line), amplitude_v (|DTFT_w(f_hat)|/sum(w), real: doubled),
    time_s (segment centres), coarse_freq_hz / coarse_bin (padded-grid maximum), status per segment: EVALUATED, COARSE_ONLY (no interpolation
    possible), NOT_QUASI_STATIONARY (q above the limit: value kept, flagged), QS_UNKNOWN (q not evaluable), NO_LINE (all-zero search band).
    quasi_stationarity (q per segment) and quasi_stationarity_source; method; window; band_hz and guard_bins actually applied; resolution_hz =
    f_s / L; segment parameters; input flags. MODEL / validity statements in `validity_note`."""
    freq_hz: np.ndarray
    amplitude_v: np.ndarray
    time_s: np.ndarray
    coarse_freq_hz: np.ndarray
    coarse_bin: np.ndarray
    status: np.ndarray
    quasi_stationarity: np.ndarray
    quasi_stationarity_source: str
    max_quasi_stationarity: float
    method: str
    window_name: str
    window_centre_samples: float
    band_hz: object
    guard_bins: float
    guard_hz: float
    segment_length: int
    hop: int
    n_fft: int
    n_segments: int
    fs_hz: float
    is_iq: bool
    resolution_hz: float
    segment_s: float
    input_status: object
    input_certified: bool
    warnings: tuple
    validity_note: str
    label: str = LABEL
    scope: str = SCOPE
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    hypotheses: MappingProxyType = HYPOTHESES


def _guard_bins(wname, w):
    return float(_st._guard_bins_of(wname, w))


def _search_mask(freq, fs, res, onesided, guard_bins, band_hz, dc_guard):
    keep = np.ones(freq.size, dtype=bool)
    ghz = 0.0
    if dc_guard:
        gb = guard_bins if math.isfinite(guard_bins) else 1.0
        ghz = gb * res
        tol = 1e-6 * res
        keep &= (np.abs(freq) >= ghz - tol) & (np.abs(freq) <= 0.5 * fs - ghz + tol)
    if band_hz is not None:
        keep &= (freq >= band_hz[0]) & (freq <= band_hz[1])
    return keep, ghz


def _band(band_hz, fs, iq, name="band_hz"):
    if band_hz is None:
        return None
    try:
        lo, hi = float(band_hz[0]), float(band_hz[1])
    except (TypeError, ValueError, IndexError):
        raise TimeFrequencyRefusal(name, f"must be a pair (lo, hi) in Hz, got {band_hz!r}") from None
    lo_dom = -0.5 * fs if iq else 0.0
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi and lo >= lo_dom and hi <= 0.5 * fs):
        raise TimeFrequencyRefusal(name, f"need lo < hi inside [{lo_dom}, {0.5 * fs}] Hz, got ({lo!r}, {hi!r})")
    return (lo, hi)


def track_ridge(record, *, segment_length, hop, window="hann", n_fft=None, method="dtft_root", band_hz=None, dc_guard=True,
                chirp_rate_hz_per_s=None, max_quasi_stationarity=QS_MAX) -> RidgeResult:
    """Ridge tracking on the spectrogram of `record` (see the module docstring, section 2). The strongest line of each segment outside the
    DC / Nyquist guard (`dc_guard`, the null-to-null half width of the window main lobe: a DC offset would otherwise win; compensate it with
    dsp_phase first) and inside `band_hz` (optional (lo, hi), Hz) is interpolated by method 'dtft_root' (default), 'parabolic' or 'grid'.
    n_fft defaults to 4 L. A line in a REAL record carries its image at -f (the estimate is biased near 0 and f_s/2: the guard keeps it away).
    Never reads a truth object; the declared `chirp_rate_hz_per_s` is a hypothesis used only for q."""
    if method not in RIDGE_METHODS:
        raise TimeFrequencyRefusal("method", f"must be one of {RIDGE_METHODS}, got {method!r}")
    qmax = _num(max_quasi_stationarity, "max_quasi_stationarity", positive=True)
    rec = _check_record(record)
    length = _int(segment_length, "segment_length", MIN_SEGMENT)
    nfft = DEFAULT_PAD * length if n_fft is None else n_fft
    S = stft(rec, segment_length=length, hop=hop, window=window, n_fft=nfft, scaling="amplitude")
    band = _band(band_hz, rec.fs, rec.is_iq)
    res = S.resolution_hz
    gb = _guard_bins(S.window_name, S.window)
    keep, ghz = _search_mask(S.freq_hz, rec.fs, res, S.onesided, gb, band, bool(dc_guard))
    if not np.any(keep):
        raise TimeFrequencyRefusal("band_hz", "the DC / Nyquist guard and the band leave no frequency bin to search")
    step = rec.fs / S.n_fft
    freq = np.full(S.n_segments, math.nan)
    amp = np.full(S.n_segments, math.nan)
    kc = np.full(S.n_segments, -1, dtype=np.int64)
    fc = np.full(S.n_segments, math.nan)
    status = np.full(S.n_segments, "EVALUATED", dtype="<U22")
    x = np.asarray(rec.samples)
    w = S.window
    sw = S.sum_w
    kidx = np.flatnonzero(keep)
    for k in range(S.n_segments):
        mag = S.values[k]
        sub = mag[kidx]
        if not float(np.max(sub)) > 0.0:
            status[k] = "NO_LINE"
            continue
        j = int(kidx[int(np.argmax(sub))])
        kc[k], fc[k] = j, S.freq_hz[j]
        seg = x[S.start_index[k]:S.start_index[k] + length]
        zw = seg * w
        if method == "grid":
            fh, ref = S.freq_hz[j], "grid"
        elif method == "parabolic":
            if 0 < j < S.freq_hz.size - 1:
                p = _parabolic_log(mag[j - 1], mag[j], mag[j + 1])
            else:
                p = math.nan
            if math.isfinite(p):
                fh, ref = S.freq_hz[j] + p * step, "parabolic"
            else:
                fh, ref = S.freq_hz[j], "COARSE_ONLY"
        else:
            fh, ref = _refine_dtft(zw, rec.fs, float(S.freq_hz[j]), step)
        if ref == "COARSE_ONLY":
            status[k] = "COARSE_ONLY"
        freq[k] = fh
        d0, _ = _dtft_terms(zw, fh, rec.fs)
        amp[k] = abs(d0) / sw * (1.0 if S.is_iq else 2.0)
    q, qsrc = _qs_from_ridge(S.time_s, freq, S.segment_s, chirp_rate_hz_per_s)
    for k in range(S.n_segments):
        if status[k] in ("NO_LINE",):
            continue
        # the status carries the FIRST failing condition: NO_LINE, COARSE_ONLY, NOT_QUASI_STATIONARY, QS_UNKNOWN
        if not math.isfinite(q[k]):
            status[k] = "QS_UNKNOWN" if status[k] == "EVALUATED" else status[k]
        elif q[k] > qmax and status[k] == "EVALUATED":
            status[k] = "NOT_QUASI_STATIONARY"
    warns = list(S.warnings)
    if np.any(status == "NOT_QUASI_STATIONARY"):
        warns.append(f"{int(np.count_nonzero(status == 'NOT_QUASI_STATIONARY'))} segment(s) have q = |df/dt| T_seg^2 > {qmax:g}: the "
                     "frequency changes by more than a fraction of the cell inside the segment (value kept, flagged)")
    if np.any(status == "QS_UNKNOWN"):
        warns.append("quasi-stationarity not evaluable (fewer than 2 valid segments and no declared chirp rate)")
    if not S.is_iq:
        warns.append("real record: the image line at -f biases the estimate near 0 and f_s/2 (the DC / Nyquist guard keeps the search away)")
    return RidgeResult(_ro(freq), _ro(amp), _ro(S.time_s), _ro(fc), _ro(kc), _ro(status), _ro(q), qsrc, qmax, method, S.window_name,
                       S.window_centre_samples, band, float(gb) if dc_guard else 0.0, ghz, length, S.hop, S.n_fft, S.n_segments, rec.fs,
                       S.is_iq, res, S.segment_s, rec.input_status, rec.input_certified, tuple(warns),
                       "instantaneous frequency read at the window symmetry centre; valid while the frequency change inside a segment is "
                       "small against 1/T_seg (q); the amplitude is the coherent-gain-normalised DTFT magnitude at the estimate")


# ------------------------------------------------------------------------------------------------------ per-segment NLS fit
@dataclass(frozen=True, eq=False)
class SegmentFitResult:
    """Per-segment NLS tone fit (dsp_tone.fit_tone, no window): freq_hz, amplitude_v, phase_rad (phase at the first sample of the segment),
    residual_rms_v, time_s (segment centres (L-1)/2: the unwindowed fit is symmetric about it), status (EVALUATED, SUSPECT, EDGE, NO_BRACKET,
    NOT_QUASI_STATIONARY, QS_UNKNOWN), crb_std_hz (MODEL, NaN where NOT_EVALUATED), crb_status and crb_reason per segment, quasi_stationarity,
    noise (dsp_tone.NoiseVariance used), bracket_lo_hz / bracket_hi_hz per segment, segment / record parameters, input flags."""
    freq_hz: np.ndarray
    amplitude_v: np.ndarray
    phase_rad: np.ndarray
    residual_rms_v: np.ndarray
    time_s: np.ndarray
    status: np.ndarray
    crb_std_hz: np.ndarray
    crb_status: np.ndarray
    crb_reason: np.ndarray
    quasi_stationarity: np.ndarray
    quasi_stationarity_source: str
    max_quasi_stationarity: float
    noise: object
    bracket_lo_hz: np.ndarray
    bracket_hi_hz: np.ndarray
    segment_length: int
    hop: int
    n_segments: int
    fs_hz: float
    is_iq: bool
    resolution_hz: float
    segment_s: float
    input_status: object
    input_certified: bool
    warnings: tuple
    validity_note: str
    label: str = LABEL
    scope: str = SCOPE
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    hypotheses: MappingProxyType = HYPOTHESES


def fit_segments(record, *, segment_length, hop, f_bracket_hz=None, ridge=None, bracket_bins=2.0, noise_variance_v2=None,
                 chirp_rate_hz_per_s=None, max_quasi_stationarity=QS_MAX, fit_dc=False) -> SegmentFitResult:
    """NLS single-tone fit of every complete segment (dsp_tone.fit_tone) with the CRB-type MODEL value of dsp_tone.tone_crb. The search
    bracket of segment k is `f_bracket_hz` (one pair for all), or ridge.freq_hz[k] +- bracket_bins x f_s / L (a `RidgeResult` of the SAME
    segment grid; NaN ridge entries give NO_BRACKET, never a silent global search), or, with neither, the whole domain (dsp_tone refuses it when
    the grid search exceeds its cost bound). noise_variance_v2: the DECLARED total variance at the samples (V^2; I/Q: sigma_I^2 + sigma_Q^2);
    without it the record's Stage 7.3 information is used when VALID (dsp_tone.effective_noise_variance), else the CRB is NOT_EVALUATED with the
    reason. The CRB comparison is EVALUATED only where dsp_tone's hypotheses hold (N SNR_line >= 50, away from 0 and f_s/2 for a real record)
    AND the segment is quasi-stationary. Never reads a truth object."""
    rec = _check_record(record)
    length = _int(segment_length, "segment_length", MIN_SEGMENT)
    hop = _int(hop, "hop", 1)
    qmax = _num(max_quasi_stationarity, "max_quasi_stationarity", positive=True)
    nb = _num(bracket_bins, "bracket_bins", positive=True)
    n_seg, starts = _segment_grid(rec.N, length, hop)
    fs = rec.fs
    res = fs / length
    lo_dom, hi_dom = (-0.5 * fs, 0.5 * fs) if rec.is_iq else (0.0, 0.5 * fs)
    if ridge is not None:
        if not isinstance(ridge, RidgeResult):
            raise TimeFrequencyRefusal("ridge", "must be a RidgeResult")
        if (ridge.segment_length, ridge.hop, ridge.n_segments, ridge.fs_hz) != (length, hop, n_seg, fs):
            raise TimeFrequencyRefusal("ridge", "the ridge was computed on a different segment grid / sampling rate")
        if f_bracket_hz is not None:
            raise TimeFrequencyRefusal("f_bracket_hz", "give either f_bracket_hz or ridge, not both")
    common = None
    if f_bracket_hz is not None:
        common = _band(f_bracket_hz, fs, rec.is_iq, "f_bracket_hz")
    # noise model of the CRB (MODEL)
    if noise_variance_v2 is not None:
        noise = _tone.effective_noise_variance(rec, declared_total_variance_v2=_num(noise_variance_v2, "noise_variance_v2", positive=True))
    else:
        noise = _tone.effective_noise_variance(rec)
    x = np.asarray(rec.samples)
    t_all = np.asarray(rec.t_s)
    nan = math.nan
    f_hat = np.full(n_seg, nan)
    a_hat = np.full(n_seg, nan)
    ph_hat = np.full(n_seg, nan)
    rms = np.full(n_seg, nan)
    status = np.full(n_seg, "EVALUATED", dtype="<U22")
    crb_std = np.full(n_seg, nan)
    crb_stat = np.full(n_seg, "NOT_EVALUATED", dtype="<U14")
    crb_why = np.full(n_seg, "", dtype=object)
    blo = np.full(n_seg, nan)
    bhi = np.full(n_seg, nan)
    crb_obj = [None] * n_seg
    for k, s0 in enumerate(starts):
        if ridge is not None:
            fr = float(ridge.freq_hz[k])
            if not math.isfinite(fr):
                status[k] = "NO_BRACKET"
                crb_why[k] = "no ridge frequency to bracket the fit"
                continue
            lo, hi = max(fr - nb * res, lo_dom), min(fr + nb * res, hi_dom)
        elif common is not None:
            lo, hi = common
        else:
            lo, hi = None, None
        blo[k], bhi[k] = (nan, nan) if lo is None else (lo, hi)
        seg_rec = _rec.from_arrays(x[s0:s0 + length], fs, float(t_all[s0]))
        try:
            est = _tone.fit_tone(seg_rec, f_bracket_hz=None if lo is None else (lo, hi), fit_dc=fit_dc)
        except _rec.Stage8Refusal as exc:
            raise TimeFrequencyRefusal(exc.parameter, str(exc)) from exc
        f_hat[k], a_hat[k], ph_hat[k], rms[k] = est.f_hz, est.amplitude_v, est.phase_rad, est.residual_rms_v
        if est.status != "EVALUATED":
            status[k] = est.status
        if est.details.get("edge", False):
            status[k] = "EDGE"
        crb_obj[k] = (seg_rec, est)
    time_s = np.asarray(t_all[starts]) + (length - 1) / (2.0 * fs)
    q, qsrc = _qs_from_ridge(time_s, f_hat, length / fs, chirp_rate_hz_per_s)
    for k in range(n_seg):
        if status[k] == "NO_BRACKET":
            continue
        if not math.isfinite(q[k]):
            if status[k] == "EVALUATED":
                status[k] = "QS_UNKNOWN"
        elif q[k] > qmax and status[k] == "EVALUATED":
            status[k] = "NOT_QUASI_STATIONARY"
        seg_rec, est = crb_obj[k]
        crb = _tone.tone_crb(seg_rec, est.f_hz, est.amplitude_v, noise, phi_rad=est.phase_rad, fit_dc=fit_dc and not rec.is_iq)
        if crb.status != "EVALUATED":
            crb_why[k] = crb.reason
        elif crb.comparison_status != "EVALUATED":
            crb_why[k] = crb.comparison_reason
            crb_std[k] = crb.crb_std_hz
        elif status[k] in ("NOT_QUASI_STATIONARY", "QS_UNKNOWN", "EDGE", "SUSPECT"):
            crb_why[k] = f"segment status {status[k]}: the constant-frequency tone hypothesis of the CRB is not established"
            crb_std[k] = crb.crb_std_hz
        else:
            crb_stat[k] = "EVALUATED"
            crb_std[k] = crb.crb_std_hz
    warns = list(rec.warnings)
    if noise.status != "EVALUATED":
        warns.append("CRB-type values NOT_EVALUATED: " + noise.reason)
    if not rec.input_certified:
        warns.append(_rec.NOT_CERTIFIED_NOTE)
    if np.any(status == "NOT_QUASI_STATIONARY"):
        warns.append(f"{int(np.count_nonzero(status == 'NOT_QUASI_STATIONARY'))} segment(s) have q > {qmax:g} (NOT_QUASI_STATIONARY)")
    return SegmentFitResult(_ro(f_hat), _ro(a_hat), _ro(ph_hat), _ro(rms), _ro(time_s), _ro(status), _ro(crb_std), _ro(crb_stat),
                            _ro(crb_why), _ro(q), qsrc, qmax, noise, _ro(blo), _ro(bhi), length, hop, n_seg, fs, rec.is_iq, res,
                            length / fs, rec.input_status, rec.input_certified, tuple(warns),
                            "the NLS estimate of a segment is the frequency at its centre for a quasi-stationary segment; crb_std_hz "
                            "is a MODEL value (plug-in amplitude) and is a bound for unbiased estimators of a CONSTANT frequency")


# ------------------------------------------------------------------------------------------------------------ comparison
@dataclass(frozen=True, eq=False)
class BeatComparison:
    """Evaluation of an estimated beat track against a SEPARATELY supplied theoretical beat (never an estimator input). time_s, estimate_hz,
    theory_hz (at the estimate times), error_hz = estimate - theory (NaN where the estimate is NaN), used (bool: scored segments = status in
    `scored_statuses`), n_used / n_excluded and excluded_by_status (counts), rms_hz, max_abs_hz, mean_hz (bias) over the used segments (NaN
    when none), rms_bins / max_abs_bins (in cells f_s / L), z_crb (error / crb_std where the CRB-type value is EVALUATED; None for a ridge),
    z_crb_mean_square (about 1 for an efficient estimator above threshold, MODEL), theory_interpolated (True when the theory was given on
    its own time grid and linearly interpolated; the interpolation error is not bounded here), theory_source."""
    time_s: np.ndarray
    estimate_hz: np.ndarray
    theory_hz: np.ndarray
    error_hz: np.ndarray
    used: np.ndarray
    n_used: int
    n_excluded: int
    excluded_by_status: MappingProxyType
    scored_statuses: tuple
    rms_hz: float
    max_abs_hz: float
    mean_hz: float
    rms_bins: float
    max_abs_bins: float
    z_crb: object
    z_crb_mean_square: float
    theory_interpolated: bool
    theory_source: str
    resolution_hz: float
    note: str
    label: str = LABEL
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS


def compare_beat(estimate, theoretical_beat, *, theory_time_s=None, scored_statuses=("EVALUATED",)) -> BeatComparison:
    """Compare `estimate` (a RidgeResult or SegmentFitResult) with the THEORETICAL beat, given SEPARATELY: a callable t -> f [Hz] (exact
    evaluation at the segment times), an array of one value per segment (evaluated by the caller at `estimate.time_s`), or, with
    `theory_time_s`, a theory curve on its own grid (linear interpolation, REPORTED; extrapolation outside the theory range is REFUSED). Only
    segments whose status is in `scored_statuses` (default EVALUATED) enter the statistics; the others are counted by status. EVALUATION ONLY:
    the estimate is not modified and nothing is fed back."""
    if not isinstance(estimate, (RidgeResult, SegmentFitResult)):
        raise TimeFrequencyRefusal("estimate", "must be a RidgeResult or SegmentFitResult")
    t = np.asarray(estimate.time_s, dtype=float)
    est = np.asarray(estimate.freq_hz, dtype=float)
    interp, src = False, "array at the estimate times"
    if callable(theoretical_beat):
        th = np.asarray(theoretical_beat(t), dtype=float)
        src = "callable evaluated at the estimate times"
    else:
        th = np.asarray(theoretical_beat, dtype=float)
        if theory_time_s is not None:
            tt = np.asarray(theory_time_s, dtype=float)
            if tt.ndim != 1 or tt.shape != th.shape or tt.size < 2 or not np.all(np.diff(tt) > 0.0):
                raise TimeFrequencyRefusal("theory_time_s", "must be a strictly increasing 1-D array of the theory's length (>= 2)")
            if t[0] < tt[0] or t[-1] > tt[-1]:
                raise TimeFrequencyRefusal("theory_time_s", "the estimate times lie outside the theory time range: extrapolation refused")
            th = np.interp(t, tt, th)
            interp, src = True, "theory curve linearly interpolated at the estimate times"
    if th.shape != t.shape or not np.all(np.isfinite(th)):
        raise TimeFrequencyRefusal("theoretical_beat", f"must be finite and give one value per segment ({t.size}), got shape {th.shape}")
    stat = np.asarray(estimate.status)
    scored = tuple(scored_statuses)
    used = np.isin(stat, scored) & np.isfinite(est)
    err = est - th
    n_used = int(np.count_nonzero(used))
    exc = {}
    for s in np.unique(stat[~used]):
        exc[str(s)] = int(np.count_nonzero((stat == s) & ~used))
    nan = math.nan
    if n_used:
        e = err[used]
        rms, mx, mean = float(math.sqrt(np.mean(e * e))), float(np.max(np.abs(e))), float(np.mean(e))
    else:
        rms = mx = mean = nan
    res = float(estimate.resolution_hz)
    z, zms = None, nan
    if isinstance(estimate, SegmentFitResult):
        okc = used & (np.asarray(estimate.crb_status) == "EVALUATED") & (np.asarray(estimate.crb_std_hz) > 0.0)
        zz = np.full(t.size, nan)
        zz[okc] = err[okc] / np.asarray(estimate.crb_std_hz)[okc]
        z = _ro(zz)
        zms = float(np.mean(zz[okc] ** 2)) if np.any(okc) else nan
    return BeatComparison(_ro(t), _ro(est), _ro(th), _ro(err), _ro(used), n_used, int(t.size - n_used), MappingProxyType(exc), scored, rms,
                          mx, mean, rms / res if n_used else nan, mx / res if n_used else nan, z, zms, interp, src, res,
                          "EVALUATION ONLY: the theoretical beat was supplied separately and the estimator never received it")


# ------------------------------------------------------------------------------------------------------- range-time map
@dataclass(frozen=True, eq=False)
class RangeTimeMap:
    """Per-chirp range profiles stacked against slow time. values[m, i] complex amplitude profile (|X_w|/sum(w)) of chirp m at range bin i,
    range_m ascending (I/Q: signed R = -c f_b/(2S), R < 0 bins are marked in `range_valid`; real: R = c |f_b|/(2|S|)), freq_hz the beat
    frequency of each bin, time_s the CENTRE of the kept fast-time window of each chirp (t_first_sample + c_w / f_s), chirp_start_s = t_anchor +
    m T_rep, repetition_index, native_index (map bin -> bin of `profiles`), slope_hz_per_s, range_resolution_m (spacing c / (2 |S| t_fast)),
    guard_bins / guard_hz (DC / Nyquist guard of the window main lobe), onesided, is_iq, window_name, t_rep_s, n_chirps, n_bins, profiles and
    matrix (the dsp_slowtime objects it was built from), input_status / input_certified / warnings / exclusions carried. `magnitude` and
    `phase` (WRAPPED, (-pi, pi]) are read-only arrays; `magnitude_db(ref)` too."""
    values: np.ndarray
    range_m: np.ndarray
    freq_hz: np.ndarray
    range_valid: np.ndarray
    time_s: np.ndarray
    chirp_start_s: np.ndarray
    repetition_index: np.ndarray
    native_index: np.ndarray
    slope_hz_per_s: float
    range_resolution_m: float
    guard_bins: float
    guard_hz: float
    onesided: bool
    is_iq: bool
    window_name: str
    window: np.ndarray
    window_centre_samples: float
    t_rep_s: float
    n_chirps: int
    n_bins: int
    fs_hz: float
    c_mps: float
    profiles: object
    matrix: object
    input_status: object
    input_certified: bool
    exclusions: object
    warnings: tuple
    validity_note: str
    label: str = LABEL
    scope: str = SCOPE
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    hypotheses: MappingProxyType = HYPOTHESES

    @property
    def magnitude(self) -> np.ndarray:
        return _ro(np.abs(self.values))

    @property
    def phase(self) -> np.ndarray:
        """Wrapped phase angle(values) in (-pi, pi] (the phase of an empty bin is meaningless; explicit unwrapping: dsp_phase)."""
        return _ro(np.asarray(_dr.wrap_phase(np.angle(self.values)), dtype=float))

    def magnitude_db(self, ref=1.0) -> np.ndarray:
        r = _num(ref, "ref", positive=True)
        with np.errstate(divide="ignore"):
            return _ro(20.0 * np.log10(np.abs(self.values) / r))


def range_time_map(source, *, t_rep_s, t_keep_start_s, t_keep_stop_s, slope_hz_per_s, window="hann", n_fft=None, t_anchor_s=0.0,
                   tau_max_s=None, exclude_warm_up=True, c_mps=_dr.C0) -> RangeTimeMap:
    """Range-time map of a repeated-chirp record (see the module docstring, section 3): dsp_slowtime.build_slow_time_matrix (the explicit
    keep / exclusion / masked-sample / warm-up policy and its refusals, mapped to `.parameter` unchanged) + dsp_slowtime.range_profiles with
    the declared signed sweep slope S (S > 0 up ramp). `source`: a dsp_record.SampledRecord or a stage7.Stage7Result. Refusals of dsp_slowtime
    are re-raised as TimeFrequencyRefusal with the same parameter."""
    slope = _num(slope_hz_per_s, "slope_hz_per_s")
    if slope == 0.0:
        raise TimeFrequencyRefusal("slope_hz_per_s", "must be non-zero")
    c = _num(c_mps, "c_mps", positive=True)
    try:
        mat = _st.build_slow_time_matrix(source, t_rep_s=t_rep_s, t_keep_start_s=t_keep_start_s, t_keep_stop_s=t_keep_stop_s,
                                         t_anchor_s=t_anchor_s, exclude_warm_up=exclude_warm_up, tau_max_s=tau_max_s)
        prof = _st.range_profiles(mat, window, n_fft=n_fft, slope_hz_per_s=slope, c_mps=c)
    except (_st.Stage8SlowTimeRefusal, _rec.Stage8Refusal) as exc:
        raise _convert(exc) from exc
    w, wname = _resolve_window(window, mat.n_fast)
    cw, _ = window_centre_index(w)
    rng = np.asarray(prof.range_m, dtype=float)
    order = np.arange(rng.size)
    if rng[0] > rng[-1]:
        order = order[::-1]
    vals = np.asarray(prof.values)[:, order]
    f = np.asarray(prof.freq_hz)[order]
    r = rng[order]
    tcent = np.asarray(mat.t_first_sample_s, dtype=float) + cw / mat.fs_hz
    anchor = float(t_anchor_s)
    cstart = anchor + np.asarray(mat.repetition_index, dtype=float) * mat.t_rep_s
    ghz = prof.guard_bins * prof.resolution_hz if math.isfinite(prof.guard_bins) else math.nan
    warns = list(mat.warnings)
    return RangeTimeMap(_ro(vals), _ro(r), _ro(f), _ro(r >= 0.0), _ro(tcent), _ro(cstart), _ro(mat.repetition_index), _ro(order),
                        float(slope), float(prof.range_resolution_m), float(prof.guard_bins), float(ghz), bool(prof.onesided),
                        bool(mat.is_iq), prof.window_name, _ro(w), float(cw), float(mat.t_rep_s), int(mat.n_chirps), int(r.size),
                        float(mat.fs_hz), c, prof, mat, mat.input_status, mat.input_certified, mat.exclusions, tuple(warns),
                        "stop-and-hop slow time; a moving target shows the apparent range R - c f_D/(2 S) (coupling) and migrates by "
                        "v T_rep per chirp; the map time is the centre of the kept window")


@dataclass(frozen=True, eq=False)
class RangePeakTrack:
    """Strongest line per chirp outside the DC / Nyquist guard (and the optional range band), refined by `method`: range_m (the stationary
    formula of dsp_radar on the refined beat: APPARENT range for a moving target), beat_hz, amplitude_v, time_s, status per chirp (EVALUATED,
    COARSE_ONLY, NO_LINE), coarse_bin (map index), method, input flags. ESTIMATE; `resolution_m` = the range-bin spacing."""
    range_m: np.ndarray
    beat_hz: np.ndarray
    amplitude_v: np.ndarray
    time_s: np.ndarray
    status: np.ndarray
    coarse_bin: np.ndarray
    method: str
    resolution_m: float
    input_status: object
    input_certified: bool
    warnings: tuple
    validity_note: str
    label: str = LABEL
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS


def range_peak_track(rtmap, *, method="dtft_root", r_band_m=None) -> RangePeakTrack:
    """Peak range per chirp of a `RangeTimeMap` (ESTIMATE; consumes only the map, i.e. the digitalized record). Search outside the DC / Nyquist guard
    of the window main lobe (a DC offset or a near-DC line would otherwise win) and inside `r_band_m` = (lo, hi) m when given. method 'dtft_root'
    (default, exact stationary point of the windowed spectrum), 'parabolic' (log magnitude) or 'grid'. Range from the beat by dsp_radar
    (signed for I/Q, magnitude for a real record)."""
    if not isinstance(rtmap, RangeTimeMap):
        raise TimeFrequencyRefusal("rtmap", "must be a RangeTimeMap")
    if method not in RIDGE_METHODS:
        raise TimeFrequencyRefusal("method", f"must be one of {RIDGE_METHODS}, got {method!r}")
    fs = rtmap.fs_hz
    k_fast = rtmap.matrix.n_fast
    nfft = rtmap.profiles.n_fft
    step = fs / nfft
    f = np.asarray(rtmap.freq_hz)
    res_hz = rtmap.profiles.resolution_hz
    keep, _ = _search_mask(f, fs, res_hz, rtmap.onesided, rtmap.guard_bins, None, True)
    if r_band_m is not None:
        try:
            lo, hi = float(r_band_m[0]), float(r_band_m[1])
        except (TypeError, ValueError, IndexError):
            raise TimeFrequencyRefusal("r_band_m", f"must be a pair (lo, hi) in m, got {r_band_m!r}") from None
        if not lo < hi:
            raise TimeFrequencyRefusal("r_band_m", "need lo < hi")
        keep &= (rtmap.range_m >= lo) & (rtmap.range_m <= hi)
    if not np.any(keep):
        raise TimeFrequencyRefusal("r_band_m", "the DC / Nyquist guard and the band leave no range bin to search")
    kidx = np.flatnonzero(keep)
    mag = np.abs(rtmap.values)
    beat = np.full(rtmap.n_chirps, math.nan)
    amp = np.full(rtmap.n_chirps, math.nan)
    kc = np.full(rtmap.n_chirps, -1, dtype=np.int64)
    status = np.full(rtmap.n_chirps, "EVALUATED", dtype="<U12")
    data = np.asarray(rtmap.matrix.data)
    w = np.asarray(rtmap.window)
    sw = float(np.sum(w))
    for m in range(rtmap.n_chirps):
        sub = mag[m, kidx]
        if not float(np.max(sub)) > 0.0:
            status[m] = "NO_LINE"
            continue
        j = int(kidx[int(np.argmax(sub))])
        kc[m] = j
        zw = data[m] * w
        if method == "grid":
            fh, ref = float(f[j]), "grid"
        elif method == "parabolic":
            p = _parabolic_log(mag[m, j - 1], mag[m, j], mag[m, j + 1]) if 0 < j < f.size - 1 else math.nan
            fh, ref = (float(f[j] + p * step), "ok") if math.isfinite(p) else (float(f[j]), "COARSE_ONLY")
        else:
            fh, ref = _refine_dtft(zw, fs, float(f[j]), step)
        if ref == "COARSE_ONLY":
            status[m] = "COARSE_ONLY"
        beat[m] = fh
        d0, _ = _dtft_terms(zw, fh, fs)
        amp[m] = abs(d0) / sw * (1.0 if rtmap.is_iq else 2.0)
    ok = np.isfinite(beat)
    rng = np.full(rtmap.n_chirps, math.nan)
    if np.any(ok):
        rng[ok] = (_dr.range_from_beat_signed(beat[ok], rtmap.slope_hz_per_s, rtmap.c_mps) if rtmap.is_iq
                   else _dr.range_from_beat_magnitude(np.abs(beat[ok]), rtmap.slope_hz_per_s, rtmap.c_mps))
    warns = list(rtmap.warnings)
    if not rtmap.is_iq:
        warns.append("real record: range from |f_b| (the sign of the beat is not observable); the image line biases peaks near DC / Nyquist")
    return RangePeakTrack(_ro(rng), _ro(beat), _ro(amp), _ro(rtmap.time_s), _ro(status), _ro(kc), method, rtmap.range_resolution_m,
                          rtmap.input_status, rtmap.input_certified, tuple(warns),
                          "apparent range of the strongest line (stationary formula); a moving target reads R - c f_D / (2 S)")


# -------------------------------------------------------------------------------------------- range-bin phase-time series
@dataclass(frozen=True, eq=False)
class RangeBinPhaseSeries:
    """Complex value of one range bin versus slow time. series (dsp_slowtime.SlowTimeSeries: values, guard_flags, warnings, conjugation for a
    real record), values, magnitude, phase_wrapped (dsp_phase.arctan_phase: low-magnitude flag included), time_s (the map time axis: chirp
    window centres), map_bin_index / bin_freq_hz / bin_range_m, selection text, t_rep_s, input flags. `unwrap(**kw)` = dsp_phase.unwrap_phase of
    the series (explicit, reported); the phase of a receding target DEcreases (-4 pi R / lambda)."""
    series: object
    values: np.ndarray
    magnitude: np.ndarray
    phase_wrapped: object
    time_s: np.ndarray
    map_bin_index: int
    bin_freq_hz: float
    bin_range_m: float
    selection: str
    t_rep_s: float
    input_status: object
    input_certified: bool
    warnings: tuple
    guard_flags: tuple
    validity_note: str
    label: str = LABEL
    units: MappingProxyType = UNITS

    def unwrap(self, **kwargs):
        """dsp_phase.unwrap_phase of the series (keyword arguments are passed through; the unwrap hypothesis |step| < pi per chirp applies)."""
        return _ph.unwrap_phase(self.series, **kwargs)


def range_bin_phase_series(rtmap, *, bin_index=None, range_m=None, beat_sign=None) -> RangeBinPhaseSeries:
    """The complex range-bin series of a `RangeTimeMap`. Select by `bin_index` (index into the MAP, range ascending) or `range_m` (nearest
    bin); none -> the strongest mean magnitude outside the DC / Nyquist guard (dsp_slowtime.peak_range_bin, reported). beat_sign: required
    (+1 / -1) for a REAL record, forbidden for I/Q (dsp_slowtime rule). The guard flags of dsp_slowtime (SELECTED_IN_GUARD /
    STRONGER_LINE_IN_GUARD) are carried. Consumes only the digitalized map."""
    if not isinstance(rtmap, RangeTimeMap):
        raise TimeFrequencyRefusal("rtmap", "must be a RangeTimeMap")
    if bin_index is not None and range_m is not None:
        raise TimeFrequencyRefusal("bin_index", "give at most one of bin_index, range_m")
    native = None
    if bin_index is not None:
        k = _int(bin_index, "bin_index", 0)
        if k >= rtmap.n_bins:
            raise TimeFrequencyRefusal("bin_index", f"{k} outside 0 ... {rtmap.n_bins - 1}")
        native = int(rtmap.native_index[k])
    elif range_m is not None:
        r = _num(range_m, "range_m")
        native = int(rtmap.native_index[int(np.argmin(np.abs(rtmap.range_m - r)))])
    try:
        s = _st.slow_time_series(rtmap.profiles, bin_index=native, beat_sign=beat_sign)
    except _st.Stage8SlowTimeRefusal as exc:
        raise _convert(exc) from exc
    mi = int(np.flatnonzero(rtmap.native_index == s.bin_index)[0])
    ph = _ph.arctan_phase(s)
    return RangeBinPhaseSeries(s, _ro(s.values), _ro(np.abs(s.values)), ph, _ro(rtmap.time_s), mi, float(s.bin_freq_hz),
                               float(rtmap.range_m[mi]), s.selection, s.t_rep_s, s.input_status, s.input_certified, s.warnings,
                               s.guard_flags, "the phase of the bin changes by -4 pi v T_rep / lambda per chirp for a range-migration-free "
                               "target; a DC offset or a static return in the bin is a constant (see dsp_phase.estimate_dc_offset)")
