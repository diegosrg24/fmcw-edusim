"""Stage 8 - increments 8.3 (DFT / FFT, spectra) and 8.4 (resolution and leakage). SYNTHETIC / educational.

Consumes plain arrays (the quantized levels or the complex I/Q of Stage 7 are passed by the caller; a Stage 7
`input_status` mapping may be carried through, see certify_input_status). Windows are plain ndarrays passed by the
caller (no cross-import with dsp_window).

CONVENTIONS (binding for Stage 8).
* Uniform time grid t_k = t0 + k / f_s; record duration T_obs = N / f_s; RESOLUTION CELL (DFT bin spacing of an
  unpadded record) 1 / T_obs = f_s / N. The grid spacing of a padded DFT is f_s / n_fft <= f_s / N and is NOT a
  resolution: ZERO PADDING NEVER IMPROVES RESOLUTION, it samples the same DTFT more densely (EXACT relation, tested).
* DFT: X[k] = sum_{n=0}^{N-1} x[n] exp(-j 2 pi k n / n_fft), n_fft >= N (zero padding at the END of the record; n_fft < N
  is REFUSED, never a silent truncation). A window of length N must be applied to the record BEFORE padding.
* Frequency axes: f_k = k f_s / n_fft. Two-sided: numpy fft order k = 0 .. ceil(n/2)-1, -floor(n/2) .. -1 (for even n
  the Nyquist bin is labelled -f_s/2) or `shifted` (ascending: -floor(n/2) .. ceil(n/2)-1). One-sided (real input only):
  k = 0 .. floor(n_fft/2) (includes +f_s/2 for even n_fft).
* AMPLITUDE spectrum = |X_w[k]| / sum(w) with X_w the DFT of x*w; one-sided doubles bins 1 .. floor((n_fft-1)/2)
  (everything except DC and, for even n_fft, Nyquist). A bin-centred real tone of peak amplitude A reads A (any window:
  coherent-gain normalisation); a bin-centred complex tone of amplitude A reads A in the two-sided spectrum.
* PSD (V^2/Hz for a signal in V) = |X_w[k]|^2 / (f_s sum(w^2)); one-sided doubles the same bins. The integral of the
  two-sided PSD over frequency (sum * f_s / n_fft) equals sum|x w|^2 / sum(w^2) EXACTLY (Parseval, any n_fft): the mean
  power of the record. `periodogram` is this PSD (a modified periodogram when a window is given).
* Complex data (z = level_i + 1j level_q) only two-sided; a one-sided request for complex input is refused.

KINDS (each docstring says which applies).
* EXACT relation: DFT definition and Parseval, Dirichlet kernel, periodicity, scalloping closed form.
* NUMERICAL discretization: FFT rounding ~ eps log2 N (checked against the O(N^2) dft_direct to that order), dtft_direct
  evaluation ~ eps N, grid-limited two-tone scans (step 1/256 bin, parabolic refinement).
* MODEL (statistical, only inside the stated hypotheses): the periodogram of white Gaussian noise has an exponential
  distribution per bin (mean = PSD level, variance = level^2); the 7.1 quantization-noise floor Delta^2/12 is a uniform,
  white, signal-independent error MODEL (Richards App. B.2.2 'commonly assumed'; see adc.py) valid only for an input that
  spans many LSB, is not synchronised with the sampling and does not saturate. It FAILS for constant, tiny or commensurate
  periodic inputs and under saturation; quantization_noise_psd_model states it, never certifies it.
* EDUCATIONAL SIMPLIFICATION: the two-tone study uses equal-amplitude (or given-ratio) complex tones in no noise.

TWO-TONE SEPARABILITY (8.4). Two complex tones at +-delta/2 around a midpoint (delta in bins of 1/T_obs), rectangular
window, relative phase phi taken at the RECORD CENTRE (n = (N-1)/2): with the real centred Dirichlet kernel
K(y) = sin(pi y) / sin(pi y / N), |S(x)|^2 = K1^2 + a^2 K2^2 + 2 a cos(phi) K1 K2, K1 = K(x + delta/2), K2 = K(x - delta/2).
For equal amplitudes |S|^2 is EVEN in x and depends on phi only through c = cos(phi). The midpoint is a local MINIMUM of
|S|^2 (two maxima exist) iff (1 + c) K K'' + (1 - c) K'^2 > 0 at y = delta/2 (second derivative of |S|^2 at x = 0,
DERIVED in-project: f''(0) = 4 [(1 + c) K K'' + (1 - c) K'^2]). Consequences: in phase (c = 1) two maxima need K''(delta/2) > 0,
i.e. delta > 1.3252 bins (N -> inf, root of the second derivative of sinc), 33 % ABOVE the Rayleigh interval 1 bin;
phi = 60 deg: 1.0644 bins; quadrature (c = 0, (K^2)'' > 0): 0.8296 bins, 17 % BELOW Rayleigh; phi = 120 deg: 0.5667 bins;
opposite phase (c = -1) has S(0) = 0 for every delta > 0, i.e. two lobes at ANY separation, but their positions are
biased (about +-0.66 bins at small delta), so two lobes do not mean two resolved tones. (Thresholds evaluated here
by root finding of the criterion in the sinc limit, N -> inf; finite N shifts them by O(1/N^2).) The Rayleigh interval 1/T_obs is a REFERENCE, NOT an exact separation criterion: the separation at which two peaks
appear depends on the relative phase (and on the amplitude ratio and the window). The phase at the record START changes
with delta: phi_centre = phi_start + pi delta (N-1)/N.

Public API stable once tested: Stage8SpectrumRefusal, certify_input_status, dft_direct, fft, frequency_axis_twosided,
frequency_axis_onesided, amplitude_spectrum, periodogram, Spectrum, bin_spacing_hz, observation_time_s,
dtft_direct, dirichlet_kernel, rect_tone_dtft, scalloping_loss_rect_db, two_tone_spectrum, two_tone_analysis,
TwoToneResult, quantization_noise_psd_model.

LITERATURE (read-only; nothing copied). Richards 2nd ed. PDF pp. 374-375 (text read): DFT = DTFT samples at k f_s/N; the
rectangular worst-case straddle loss is sinc(1/2) = 2/pi = -3.92 dB; the window is applied before zero padding. Other
statements here are DERIVED in-project.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

LABEL = "SYNTHETIC"
SCOPE = ("Stage 8.3-8.4 DFT / FFT, amplitude spectrum, PSD, periodogram, resolution and leakage of the sampled IF record; "
         "no I/Q imbalance correction, no estimation, no detection")
DIRECT_DFT_MAX_N = 1 << 13        # numerical-domain bound of the O(N^2) reference, not a physical statement
MAX_N_FFT = 1 << 26               # memory bound, not a physical statement
_CHUNK = 1 << 21
GRID_STEP_BINS = 1.0 / 256.0
UNITS = MappingProxyType({"freq_hz": "Hz", "amplitude": "same unit as the input samples (V)", "psd": "V^2/Hz",
                          "bin_spacing_hz": "Hz", "resolution_hz": "Hz (1 / T_obs)", "t_obs_s": "s",
                          "offset_bins": "bins of 1 / T_obs"})
KINDS = MappingProxyType({
    "dft": "EXACT definition; fft = NUMERICAL (eps log2 N) agreement",
    "amplitude": "EXACT normalisation (coherent gain)",
    "psd": "EXACT normalisation (Parseval-consistent); white-noise statistics are a MODEL",
    "dirichlet_kernel": "EXACT closed form",
    "two_tone": "NUMERICAL (grid-limited scan of an exact closed form)",
    "quantization_noise_psd_model": "MODEL (uniform, white, signal-independent error)",
})


class Stage8SpectrumRefusal(ValueError):
    """A spectral request Stage 8.3-8.4 does not support or an invalid parameter. `parameter` names the offending one."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


# ----------------------------------------------------------------------------------------------- input validation
def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _real_scalar(v, name, *, positive=False):
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise Stage8SpectrumRefusal(name, f"must be a finite real number, got {v!r}")
    v = float(v)
    if not math.isfinite(v):
        raise Stage8SpectrumRefusal(name, f"must be finite, got {v!r}")
    if positive and not v > 0.0:
        raise Stage8SpectrumRefusal(name, f"must be > 0, got {v!r}")
    return v


def _sequence(x, name="x"):
    """Finite non-empty 1-D numeric array (real or complex). Masked arrays are refused: masked samples are never
    filled, interpolated or dropped silently."""
    if np.ma.isMaskedArray(x):
        raise Stage8SpectrumRefusal(name, "a masked array is refused (masked samples are never filled or interpolated)")
    a = np.asarray(x)
    if a.dtype == bool or not np.issubdtype(a.dtype, np.number):
        raise Stage8SpectrumRefusal(name, "must be a numeric array")
    if a.ndim != 1 or a.size == 0:
        raise Stage8SpectrumRefusal(name, "must be a non-empty 1-D array")
    a = np.asarray(a, dtype=complex if np.iscomplexobj(a) else float)
    if not np.all(np.isfinite(a)):
        raise Stage8SpectrumRefusal(name, "must be finite (NaN / inf refused, never replaced)")
    return a


def _count(v, name, minimum):
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
        raise Stage8SpectrumRefusal(name, f"must be an integer, got {v!r}")
    if int(v) < minimum:
        raise Stage8SpectrumRefusal(name, f"must be >= {minimum}, got {int(v)}")
    return int(v)


def _n_fft(n_fft, n):
    if n_fft is None:
        return n
    if isinstance(n_fft, bool) or not isinstance(n_fft, (int, np.integer)):
        raise Stage8SpectrumRefusal("n_fft", f"must be an integer, got {n_fft!r}")
    m = int(n_fft)
    if m < n:
        raise Stage8SpectrumRefusal("n_fft", f"n_fft = {m} < N = {n}: truncation is refused (zero padding needs n_fft >= N)")
    if m > MAX_N_FFT:
        raise Stage8SpectrumRefusal("n_fft", f"n_fft = {m} exceeds the memory bound {MAX_N_FFT}")
    return m


def _window(window, n):
    if window is None:
        return np.ones(n)
    if np.ma.isMaskedArray(window):
        raise Stage8SpectrumRefusal("window", "a masked array is refused")
    w = np.asarray(window)
    if np.iscomplexobj(w) or w.dtype == bool or not np.issubdtype(w.dtype, np.number):
        raise Stage8SpectrumRefusal("window", "must be a real numeric ndarray")
    w = np.asarray(w, dtype=float)
    if w.ndim != 1 or w.size != n:
        raise Stage8SpectrumRefusal("window", f"must be 1-D of the record length N = {n}, got shape {w.shape} "
                                    "(apply the window BEFORE zero padding; a longer window is refused)")
    if not np.all(np.isfinite(w)):
        raise Stage8SpectrumRefusal("window", "must be finite")
    if not (float(np.sum(w)) > 0.0 and float(np.sum(w * w)) > 0.0):
        raise Stage8SpectrumRefusal("window", "sum(w) and sum(w^2) must be > 0")
    return w


def certify_input_status(input_status):
    """(certified, reasons): whether a Stage 7 input_status justifies input_certified = True. Conservative: True only if
    nyquist status is 'SATISFIED', bound_over_half_lsb is finite and <= 1, n_saturated == 0, n_masked == 0 where given, and
    an explicit 'input_certified' entry (if present) is not False. A missing / None status or a missing key is UNKNOWN ->
    False. input_status is a mapping or an object with these attributes (keys: nyquist_status or nyquist,
    bound_over_half_lsb, n_saturated, n_masked, n_warm_up, nyquist_at_boundary, input_certified): n_warm_up missing / None
    / > 0 and nyquist_at_boundary True also decertify, as in dsp_record.SampledRecord.input_certified. Stage 8 produces NO certified accuracy bound; this flag
    only says whether Stage 7's own flags are clean."""
    if input_status is None:
        return False, ("UNKNOWN: no Stage 7 input_status supplied",)

    def get(*keys):
        for k in keys:
            if isinstance(input_status, dict) or hasattr(input_status, "get"):
                try:
                    if k in input_status:
                        return input_status[k]
                except TypeError:
                    pass
            if hasattr(input_status, k):
                return getattr(input_status, k)
        return None

    reasons = []
    nyq = get("nyquist_status", "nyquist")
    nyq = getattr(nyq, "status", nyq)
    if nyq != "SATISFIED":
        reasons.append(f"Nyquist status is {nyq!r}, not 'SATISFIED'" if nyq is not None else "Nyquist status UNKNOWN")
    b = get("bound_over_half_lsb")
    try:
        bf = float(b)
    except (TypeError, ValueError):
        bf = math.nan
    if not (math.isfinite(bf) and bf <= 1.0):
        reasons.append(f"bound_over_half_lsb = {b!r} is not finite and <= 1 (UNKNOWN or exceeds Delta/2)")
    ns = get("n_saturated")
    if ns is None:
        reasons.append("n_saturated UNKNOWN")
    elif ns != 0:
        reasons.append(f"n_saturated = {ns!r} > 0")
    nm = get("n_masked")
    if nm is not None and nm != 0:
        reasons.append(f"n_masked = {nm!r} > 0")
    # n_warm_up and nyquist_at_boundary: the same criteria as dsp_record.SampledRecord.input_certified (finding C2). Here a MISSING
    # key (e.g. a hand-made mapping) is UNKNOWN for n_warm_up, whereas the explicit value None is UNKNOWN as well: both decertify.
    nw = get("n_warm_up")
    if nw is None:
        reasons.append("n_warm_up UNKNOWN")
    elif nw != 0:
        reasons.append(f"n_warm_up = {nw!r} > 0")
    if get("nyquist_at_boundary") is True:
        reasons.append("Nyquist SATISFIED only AT THE BOUNDARY (f_s == 2 f_b,max)")
    fbc = get("fb_max_check")        # VAL678-F1: a DECLARED f_b,max that is contradicted / not verified decertifies (missing key: no entry)
    if fbc in ("CONTRADICTED", "NOT_VERIFIED"):
        reasons.append(f"f_b,max DECLARED by the caller and {fbc} against the Stage 5 configuration")
    ic = get("input_certified")
    if ic is not None and ic is not True:
        reasons.append("Stage 7 input_certified entry is not True")
    return (not reasons), tuple(reasons)


# --------------------------------------------------------------------------------------------------- 8.3 DFT / FFT
def dft_direct(x, n_fft=None, *, max_n: int = DIRECT_DFT_MAX_N) -> np.ndarray:
    """Reference O(N n_fft) DFT from the definition X[k] = sum_n x[n] exp(-j 2 pi k n / n_fft) (EXACT definition,
    zero-padded to n_fft >= N). Twiddles exp(-j 2 pi j / n_fft) are tabulated once with the integer residue (k n) mod n_fft
    reduced to (-n_fft/2, n_fft/2] before the single float division, so no large angle is ever formed; accuracy ~ eps
    log2 N. Refused above max_n (cost bound)."""
    a = _sequence(x)
    m = _n_fft(n_fft, a.size)
    if m > max_n:
        raise Stage8SpectrumRefusal("max_n", f"n_fft = {m} exceeds the direct-DFT bound max_n = {max_n}")
    j = np.arange(m, dtype=np.int64)
    jj = np.where(2 * j > m, j - m, j)
    tw = np.exp(-2j * math.pi * (jj.astype(float) / m))
    nn = np.arange(a.size, dtype=np.int64)
    out = np.empty(m, dtype=complex)
    rows = max(1, _CHUNK // a.size)
    for k0 in range(0, m, rows):
        k = np.arange(k0, min(m, k0 + rows), dtype=np.int64)
        idx = (k[:, None] * nn[None, :]) % m
        out[k0:k0 + k.size] = np.sum(tw[idx] * a[None, :], axis=1)
    return out


def fft(x, n_fft=None) -> np.ndarray:
    """FFT wrapper (numpy.fft.fft) with the project's validation: finite 1-D input, zero padding at the end to
    n_fft >= N, n_fft < N REFUSED. NUMERICAL: agrees with dft_direct to O(eps log2 N) times the norm."""
    a = _sequence(x)
    m = _n_fft(n_fft, a.size)
    return np.fft.fft(a, m)


def frequency_axis_twosided(n_fft: int, fs_hz: float, shifted: bool = False) -> np.ndarray:
    """f_k = k f_s / n_fft in Hz. fft order (default): k = 0 .. ceil(n/2)-1 then -floor(n/2) .. -1; shifted=True: ascending
    k = -floor(n/2) .. ceil(n/2)-1 (the order of numpy.fft.fftshift). For even n the Nyquist bin is labelled -f_s/2."""
    m = _count(n_fft, "n_fft", 1)
    fs = _real_scalar(fs_hz, "fs_hz", positive=True)
    if not isinstance(shifted, (bool, np.bool_)):
        raise Stage8SpectrumRefusal("shifted", "must be a bool")
    if shifted:
        k = np.arange(-(m // 2), (m + 1) // 2, dtype=np.int64)
    else:
        k = np.concatenate([np.arange(0, (m + 1) // 2, dtype=np.int64), np.arange(-(m // 2), 0, dtype=np.int64)])
    return k * fs / m


def frequency_axis_onesided(n_fft: int, fs_hz: float) -> np.ndarray:
    """f_k = k f_s / n_fft, k = 0 .. floor(n_fft / 2) (Hz); includes +f_s/2 for even n_fft."""
    m = _count(n_fft, "n_fft", 1)
    fs = _real_scalar(fs_hz, "fs_hz", positive=True)
    return np.arange(0, m // 2 + 1, dtype=np.int64) * fs / m


def bin_spacing_hz(fs_hz: float, n: int) -> float:
    """RESOLUTION CELL 1 / T_obs = f_s / N (Hz) of an N-sample record. Independent of any zero padding."""
    fs = _real_scalar(fs_hz, "fs_hz", positive=True)
    m = _count(n, "n", 1)
    return fs / m


def observation_time_s(fs_hz: float, n: int) -> float:
    """T_obs = N / f_s (s)."""
    fs = _real_scalar(fs_hz, "fs_hz", positive=True)
    m = _count(n, "n", 1)
    return m / fs


@dataclass(frozen=True)
class Spectrum:
    """A scaled spectrum with its axes and provenance. values: amplitude (same unit as x) or PSD (V^2/Hz). complex_values
    (amplitude kind only) are the scaled, doubled-if-one-sided DFT coefficients. resolution_hz = f_s / N = 1/T_obs;
    grid_spacing_hz = f_s / n_fft (not a resolution). enbw_bins of the window (bins of f_s/N). input_certified is False
    unless certify_input_status says the supplied Stage 7 flags are clean (Stage 8 certifies NO accuracy bound).
    SYNTHETIC."""
    kind: str
    freq_hz: np.ndarray
    values: np.ndarray
    complex_values: object
    fs_hz: float
    n_samples: int
    n_fft: int
    onesided: bool
    shifted: bool
    sum_w: float
    sum_w2: float
    enbw_bins: float
    resolution_hz: float
    grid_spacing_hz: float
    t_obs_s: float
    unit: str
    input_status: object
    input_certified: bool
    input_certification_reasons: tuple
    label: str = LABEL
    scope: str = SCOPE
    kinds: MappingProxyType = KINDS
    units: MappingProxyType = UNITS


def _spectrum(kind, x, fs_hz, window, n_fft, onesided, shifted, input_status):
    a = _sequence(x)
    fs = _real_scalar(fs_hz, "fs_hz", positive=True)
    n = a.size
    m = _n_fft(n_fft, n)
    w = _window(window, n)
    is_complex = np.iscomplexobj(a)
    if onesided is None:
        onesided = not is_complex
    if not isinstance(onesided, (bool, np.bool_)):
        raise Stage8SpectrumRefusal("onesided", "must be a bool or None")
    onesided = bool(onesided)
    if onesided and is_complex:
        raise Stage8SpectrumRefusal("onesided", "a one-sided spectrum of complex (I/Q) data is refused: the spectrum is "
                                    "not Hermitian; request onesided=False")
    if not isinstance(shifted, (bool, np.bool_)):
        raise Stage8SpectrumRefusal("shifted", "must be a bool")
    sum_w, sum_w2 = float(np.sum(w)), float(np.sum(w * w))
    spec = np.fft.fft(a * w, m)
    if kind == "amplitude":
        scaled = spec / sum_w
    else:
        scaled = np.abs(spec) ** 2 / (fs * sum_w2)
    if onesided:
        scaled = scaled[: m // 2 + 1].copy()
        scaled[1:(m - 1) // 2 + 1] *= 2.0
        freq = frequency_axis_onesided(m, fs)
        sh = False
    else:
        freq = frequency_axis_twosided(m, fs, shifted=shifted)
        if shifted:
            scaled = np.fft.fftshift(scaled)
        sh = bool(shifted)
    ok, reasons = certify_input_status(input_status)
    if kind == "amplitude":
        cv, vals, unit = _ro(scaled), _ro(np.abs(scaled)), "input unit (peak amplitude)"
    else:
        cv, vals, unit = None, _ro(np.real(scaled)), "input unit^2 / Hz"
    return Spectrum(kind=kind, freq_hz=_ro(freq), values=vals, complex_values=cv, fs_hz=fs, n_samples=n, n_fft=m,
                    onesided=onesided, shifted=sh, sum_w=sum_w, sum_w2=sum_w2, enbw_bins=n * sum_w2 / sum_w ** 2,
                    resolution_hz=fs / n, grid_spacing_hz=fs / m, t_obs_s=n / fs, unit=unit,
                    input_status=input_status, input_certified=ok, input_certification_reasons=reasons)


def amplitude_spectrum(x, fs_hz, window=None, *, n_fft=None, onesided=None, shifted: bool = True,
                       input_status=None) -> Spectrum:
    """One-sided (real x, default) or two-sided (complex x, default; ascending order when shifted) amplitude spectrum
    |FFT(x w, n_fft)| / sum(w), doubled except DC / Nyquist when one-sided: a bin-centred real tone of peak amplitude A reads A.
    window: ndarray of length N or None (rectangular). EXACT normalisation; leakage of off-bin tones is Section 8.4."""
    return _spectrum("amplitude", x, fs_hz, window, n_fft, onesided, shifted, input_status)


def periodogram(x, fs_hz, window=None, *, n_fft=None, onesided=None, shifted: bool = True,
                input_status=None) -> Spectrum:
    """PSD |FFT(x w, n_fft)|^2 / (f_s sum(w^2)) in V^2/Hz (modified periodogram when a window is given), one-sided doubled
    except DC / Nyquist. Sum of the two-sided values times f_s / n_fft = sum|x w|^2 / sum(w^2) exactly (Parseval). For white
    noise of variance s^2 the expected value is s^2 / f_s (two-sided), 2 s^2 / f_s (one-sided) per bin; each bin is
    exponentially distributed for the INTERIOR bins (MODEL, Gaussian white noise; bins independent only for a rectangular
    window and bin-spaced frequencies). The DC and Nyquist bins of a REAL record are chi-square with 1 degree of freedom
    (relative std sqrt(2), not 1; they are real Gaussian squared, not a circular complex one)."""
    return _spectrum("psd", x, fs_hz, window, n_fft, onesided, shifted, input_status)


def quantization_noise_psd_model(step_v: float, fs_hz: float, onesided: bool = True) -> float:
    """MODEL (7.1): white quantization error of variance Delta^2/12 spread over the Nyquist band: two-sided level
    Delta^2 / (12 f_s) V^2/Hz, one-sided Delta^2 / (6 f_s). HYPOTHESES (all required): rounding quantizer without
    saturation, input spanning many LSB, not synchronised with the sampling clock, error uniform / white / independent of
    the signal. Outside them the level is NOT predicted (constant or tiny or commensurate inputs); no value is certified."""
    d = _real_scalar(step_v, "step_v", positive=True)
    fs = _real_scalar(fs_hz, "fs_hz", positive=True)
    s2 = d * d / 12.0
    return s2 / fs * (2.0 if onesided else 1.0)


# ------------------------------------------------------------------------------------ 8.4 resolution and leakage
def dtft_direct(x, freqs_hz, fs_hz: float) -> np.ndarray:
    """NUMERICAL: DTFT X(f) = sum_n x[n] exp(-j 2 pi f n / f_s) of the (unpadded) record at ARBITRARY frequencies (Hz),
    start-referenced; the padded DFT equals this at f = k f_s / n_fft (EXACT). Accuracy ~ eps N (the cycle count f n / f_s is
    reduced mod 1 before the exponential). Cost O(N size(f))."""
    a = _sequence(x)
    fs = _real_scalar(fs_hz, "fs_hz", positive=True)
    f = np.asarray(freqs_hz)
    if np.iscomplexobj(f) or f.dtype == bool or not np.issubdtype(f.dtype, np.number) or not np.all(np.isfinite(f)):
        raise Stage8SpectrumRefusal("freqs_hz", "must be finite real frequencies")
    f = np.asarray(f, dtype=float)
    nn = np.arange(a.size, dtype=float)
    flat = f.reshape(-1)
    out = np.empty(flat.size, dtype=complex)
    rows = max(1, _CHUNK // a.size)
    for i in range(0, flat.size, rows):
        frac = np.mod(np.outer(flat[i:i + rows] / fs, nn), 1.0)
        out[i:i + rows] = np.sum(a[None, :] * np.exp(-2j * math.pi * frac), axis=1)
    return out.reshape(f.shape)


def _offset_array(v, name):
    a = np.asarray(v)
    if np.iscomplexobj(a) or a.dtype == bool or not np.issubdtype(a.dtype, np.number):
        raise Stage8SpectrumRefusal(name, "must be real numeric")
    a = np.asarray(a, dtype=float)
    if not np.all(np.isfinite(a)):
        raise Stage8SpectrumRefusal(name, "must be finite")
    return a


def dirichlet_kernel(offset_bins, n: int) -> np.ndarray:
    """EXACT real centred Dirichlet kernel K(y) = sin(pi y) / sin(pi y / N) (y in bins of f_s / N; K(0) = N, even in y,
    K = 0 at integer y not a multiple of N, K(j N) = N (-1)^{j (N - 1)} as the limit). |K(y)| is the magnitude of the DTFT of
    a rectangular-windowed unit complex tone at offset y bins; its phase factor exp(-j pi y (N-1)/N) is the
    start-reference (removed by referencing the tone phase to the record centre)."""
    n = _count(n, "n", 2)
    y = _offset_array(offset_bins, "offset_bins")
    out = np.empty(y.shape)
    yf, of = y.reshape(-1), out.reshape(-1)
    yi = np.rint(yf)
    is_int = yf == yi
    ii = yi[is_int].astype(np.int64)
    jmul = ii // n
    of[is_int] = np.where(ii % n == 0, n * np.where((jmul * (n - 1)) % 2 == 0, 1.0, -1.0), 0.0)
    ni = ~is_int
    yy = yf[ni]
    of[ni] = np.sin(math.pi * yy) / np.sin(math.pi * yy / n)
    return out


def rect_tone_dtft(freqs_hz, f0_hz: float, fs_hz: float, n: int, amplitude: complex = 1.0) -> np.ndarray:
    """EXACT closed form of the DTFT (start-referenced) of x[m] = amplitude exp(j 2 pi f0 m / f_s), m = 0..N-1 (rectangular
    window) at frequencies freqs_hz: amplitude exp(-j pi y (N-1)/N) K(y), y = (f - f0) N / f_s. The padded DFT of this
    record is this function at f = k f_s / n_fft."""
    fs = _real_scalar(fs_hz, "fs_hz", positive=True)
    f0 = _real_scalar(f0_hz, "f0_hz")
    n = _count(n, "n", 2)
    f = _offset_array(freqs_hz, "freqs_hz")
    y = (f - f0) * n / fs
    return amplitude * np.exp(-1j * math.pi * y * (n - 1) / n) * dirichlet_kernel(y, n)


def scalloping_loss_rect_db(offset_bins, n=None) -> np.ndarray:
    """EXACT scalloping (picket-fence) loss of the rectangular window, -20 log10 |K(delta)| / N (dB), for a tone delta bins
    (of 1 / T_obs) from the nearest DFT frequency. n = None: the N -> inf limit |sinc(delta)| (3.9224 dB at delta = 1/2,
    Richards p. 375: sinc(1/2) = 2/pi, -3.92 dB); finite n: the Dirichlet ratio (slightly different)."""
    d = _offset_array(offset_bins, "offset_bins")
    if n is None:
        with np.errstate(divide="ignore"):
            return -20.0 * np.log10(np.abs(np.sinc(d)))
    m = _count(n, "n", 2)
    with np.errstate(divide="ignore"):
        return -20.0 * np.log10(np.abs(dirichlet_kernel(d, m)) / m)


def _centred_window_kernel(window):
    a = _window(window, np.asarray(window).size)
    n = a.size
    nc = (n - 1) / 2.0
    k = np.arange(n, dtype=float) - nc

    def kern(y):
        y = np.asarray(y, dtype=float)
        flat = y.reshape(-1)
        out = np.empty(flat.size, dtype=complex)
        rows = max(1, _CHUNK // n)
        for i in range(0, flat.size, rows):
            out[i:i + rows] = np.sum(a[None, :] * np.exp(-2j * math.pi * np.outer(flat[i:i + rows], k) / n), axis=1)
        return out.reshape(y.shape)
    return kern


def two_tone_spectrum(x_bins, delta_bins: float, phase_rad: float, n: int, amp_ratio: float = 1.0,
                      window=None) -> np.ndarray:
    """DTFT magnitude-bearing response S(x) of two complex tones at -delta/2 (amplitude 1, phase 0) and +delta/2 (amplitude
    amp_ratio, phase phase_rad), phases referenced to the RECORD CENTRE, at offsets x (bins of 1 / T_obs, 0 = midpoint).
    window None: EXACT rectangular closed form K(x + delta/2) + a e^{j phi} K(x - delta/2) (real kernel). Otherwise the
    window ndarray (length n) is summed directly (NUMERICAL, O(n size(x)))."""
    x = _offset_array(x_bins, "x_bins")
    d = _real_scalar(delta_bins, "delta_bins")
    phi = _real_scalar(phase_rad, "phase_rad")
    a2 = _real_scalar(amp_ratio, "amp_ratio")
    if a2 < 0.0:
        raise Stage8SpectrumRefusal("amp_ratio", "must be >= 0")
    n = _count(n, "n", 4)
    if window is None:
        return dirichlet_kernel(x + d / 2.0, n) + a2 * np.exp(1j * phi) * dirichlet_kernel(x - d / 2.0, n)
    if np.asarray(window).size != n:
        raise Stage8SpectrumRefusal("window", f"must have length n = {n}")
    kern = _centred_window_kernel(window)
    return kern(x + d / 2.0) + a2 * np.exp(1j * phi) * kern(x - d / 2.0)


@dataclass(frozen=True)
class TwoToneResult:
    """Outcome of two_tone_analysis (NUMERICAL, grid step GRID_STEP_BINS, parabolic refinement of maxima). maxima_bins:
    positions of the counted maxima of |S| (relative to the midpoint, bins of 1/T_obs), ascending; n_maxima their number;
    valley_to_peak_db: 20 log10 of min|S| between the two outer counted maxima over the smaller of their heights (None if
    fewer than two); peak_bias_bins: largest distance of a counted maximum from the nearest true tone position (None if
    no maximum). Maxima below min_peak_ratio x the global maximum are NOT counted (they are sidelobes or a hidden weak tone)."""
    delta_bins: float
    phase_rad: float
    n: int
    amp_ratio: float
    maxima_bins: tuple
    n_maxima: int
    valley_to_peak_db: object
    peak_bias_bins: object
    min_peak_ratio: float
    window_used: bool

    @property
    def two_maxima(self) -> bool:
        return self.n_maxima == 2

    def resolved_by_dip(self, min_dip_db: float = 3.0) -> bool:
        """Two maxima AND a valley at least min_dip_db below the smaller peak (a conventional dip criterion; one of many)."""
        return self.n_maxima == 2 and self.valley_to_peak_db is not None and self.valley_to_peak_db <= -abs(min_dip_db)

    def unbiased(self, tol_bins: float = 0.1) -> bool:
        """Two maxima whose positions lie within tol_bins of the true tone positions (peak location usable as estimate)."""
        return self.n_maxima == 2 and self.peak_bias_bins is not None and self.peak_bias_bins <= tol_bins


def two_tone_analysis(delta_bins: float, phase_rad: float, n: int, amp_ratio: float = 1.0, window=None,
                      min_peak_ratio: float = 0.5, span_bins: float = 3.0) -> TwoToneResult:
    """Counts the maxima of |S(x)| of the two-tone response (see two_tone_spectrum) on x in [-delta/2 - span, delta/2 + span]
    sampled every GRID_STEP_BINS (grid symmetric about x = 0), refines each by a parabola, and reports their positions,
    valley depth and bias. The relative phase and the amplitude ratio change the outcome: see the module docstring
    (Rayleigh 1/T_obs is a reference, not an exact criterion)."""
    d = _real_scalar(delta_bins, "delta_bins")
    if d < 0.0:
        raise Stage8SpectrumRefusal("delta_bins", "must be >= 0")
    phi = _real_scalar(phase_rad, "phase_rad")
    a2 = _real_scalar(amp_ratio, "amp_ratio")
    pr = _real_scalar(min_peak_ratio, "min_peak_ratio", positive=True)
    sp = _real_scalar(span_bins, "span_bins", positive=True)
    half = d / 2.0 + sp
    k = int(math.ceil(half / GRID_STEP_BINS))
    x = np.arange(-k, k + 1) * GRID_STEP_BINS
    mag = np.abs(two_tone_spectrum(x, d, phi, n, a2, window))
    peak = float(np.max(mag))
    idx = np.nonzero((mag[1:-1] > mag[:-2]) & (mag[1:-1] >= mag[2:]) & (mag[1:-1] >= pr * peak))[0] + 1
    pos, hts = [], []
    for i in idx:
        y0, y1, y2 = mag[i - 1], mag[i], mag[i + 1]
        den = y0 - 2.0 * y1 + y2
        off = 0.0 if den == 0.0 else 0.5 * (y0 - y2) / den
        pos.append(float(x[i] + off * GRID_STEP_BINS))
        hts.append(float(y1 - 0.25 * (y0 - y2) * off))
    valley = None
    if len(pos) >= 2:
        lo, hi = int(idx[0]), int(idx[-1])
        valley = 20.0 * math.log10(max(float(np.min(mag[lo:hi + 1])), 1e-300) / min(hts[0], hts[-1]))
    bias = None
    if pos:
        truth = np.array([-d / 2.0, d / 2.0])
        bias = float(max(np.min(np.abs(truth - p)) for p in pos))
    return TwoToneResult(delta_bins=d, phase_rad=phi, n=int(n), amp_ratio=a2, maxima_bins=tuple(pos),
                         n_maxima=len(pos), valley_to_peak_db=valley, peak_bias_bins=bias, min_peak_ratio=pr,
                         window_used=window is not None)

