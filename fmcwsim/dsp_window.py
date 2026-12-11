"""Stage 8 - increment 8.5: data windows and their spectral-leakage metrics (rectangular, Hann, Hamming, Blackman).
SYNTHETIC / educational. Window arrays are plain float ndarrays; no cross-import with dsp_spectrum.

WHAT THIS MODULE IS. The four classical windows in PERIODIC (DFT-even) form, w[n] = sum_m (-1)^m a_m cos(2 pi m n / N),
n = 0..N-1, with the cosine-series coefficients a_m below (classical Blackman 0.42 / 0.50 / 0.08, classical Hamming
0.54 / 0.46; NOT the 'exact' Blackman or 0.53836 Hamming variants). The periodic form is symmetric about n = N/2, not
(N-1)/2, and its mean is EXACTLY a_0.

KINDS OF RESULT (labels follow the project vocabulary).
* EXACT algebraic relation (DERIVED in-project from the cosine series; valid for N > 2 M, M = highest harmonic, because
  then the cosines are orthogonal on the DFT grid): coherent gain CG = sum(w)/N = a_0 and equivalent noise bandwidth
  ENBW = N sum(w^2) / sum(w)^2 = (a_0^2 + (1/2) sum_{m>=1} a_m^2) / a_0^2 (in DFT bins of f_s/N). Hann a = (0.5, 0.5):
  CG 0.5, ENBW 1.5; Hamming (0.54, 0.46): CG 0.54, ENBW 1.36283
  (exact (0.54^2 + 0.46^2/2)/0.54^2 = 1.3628258); Blackman (0.42, 0.5, 0.08): CG 0.42, ENBW 1.72676.
  The measured numbers agree with these to rounding because the sums are exact; they are checked, not assumed.
* NUMERICAL (exact sums, no grid): window_dtft(w, x) = sum_n w[n] exp(-j 2 pi x n / N) at ANY real offset x in bins of
  f_s/N (direct evaluation, error ~ eps N). window_dtft_closed_form(name, n, x) is the same quantity from the exact
  geometric-series (complex Dirichlet) closed form, one term per cosine harmonic; the two agree to rounding.
  scalloping_loss_db = -20 log10 |W(delta)| / |W(0)| (default delta = 1/2 bin, the worst case of an n_fft = N grid).
* EMPIRICAL (grid-limited): mainlobe_edge_bins, peak_sidelobe_level_db and sidelobe_level_beyond_db are read from the
  DTFT magnitude sampled on a zero-padded grid of spacing 1/pad_factor bin; their resolution is that spacing (a sampled
  smooth maximum is under-read by at most ~ (1/2) |W''| (h/2)^2, relative ~ 1.2 pi^2 / pad^2 for sinc-like lobes).
  mainlobe_width_3db_bins is a linear interpolation of the sampled magnitude (refine=False, grid-limited) or a bisection
  on the exact DTFT (refine=True, NUMERICAL, no grid error).
EDUCATIONAL SIMPLIFICATION. Metrics describe the window alone (a bin-centred or offset complex tone in no noise). The
SNR processing loss of a window for a coherent tone in white noise is 10 log10(ENBW) dB (relative to rectangular);
this is consistent with Richards' statement that the Hamming loss tends to about 1.35 dB for long windows (p. 373 text,
VERIFIED in the text layer; 10 log10(1.36283) = 1.34 dB).
WINDOW BEFORE ZERO PADDING. A window of the record length N must be applied BEFORE zero padding; a longer window applied
to the padded record is a truncated asymmetric window with much higher sidelobes (Richards PDF pp. 374-375, text read).
Zero padding only samples the DTFT more densely; it never narrows the mainlobe (see mainlobe_width_3db_bins).

LITERATURE (read-only library, nothing copied). Richards, Fundamentals of Radar Signal Processing 2nd ed., Table 5.2,
PDF p. 374 (image, read visually 2026-11-27): rows for M = 100: rectangular peak sidelobe 13.3 dB, worst-case straddle
loss 3.9 dB; Hann 3-dB width 1.65 x rectangular, peak sidelobe 31.5 dB, processing loss 1.8 dB, straddle 1.4 dB; Hamming
width 1.49 x, peak sidelobe 42.6 dB, processing loss 1.4 dB, straddle 1.7 dB (Richards' Hann / Hamming may be the
symmetric form; his entries are rounded to 0.1 dB, so tests compare with a labelled EMPIRICAL margin). Blackman is not
in that table: its numbers here are DERIVED / measured only. Other literature values quoted in tests (Harris 1978 type
sidelobe numbers) are UNVERIFIED in this session unless stated.

UNITS. Offsets and widths in DFT bins of f_s/N (dimensionless) unless a function says Hz; losses and levels in dB (power
ratio 10 log10, amplitude 20 log10 of |W| ratio). Sidelobe levels are NEGATIVE dB relative to the mainlobe peak.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

LABEL = "SYNTHETIC"
SCOPE = ("Stage 8.5 data windows (rectangular, Hann, Hamming, Blackman; periodic form) and leakage metrics; "
         "no I/Q imbalance, no hardware window")
WINDOW_NAMES = ("rectangular", "hann", "hamming", "blackman")
# w[n] = sum_m (-1)^m a_m cos(2 pi m n / N)
COSINE_SERIES = MappingProxyType({
    "rectangular": (1.0,),
    "hann": (0.5, 0.5),
    "hamming": (0.54, 0.46),
    "blackman": (0.42, 0.5, 0.08),
})
MIN_WINDOW_LENGTH = 8         # numerical-domain bound: closed forms need N > 2 M (M <= 2); not a hardware statement
MAX_PAD_FACTOR = 1 << 12
KINDS = MappingProxyType({
    "coherent_gain": "EXACT (cosine-series identity, N > 2M); measured sum agrees to rounding",
    "enbw_bins": "EXACT (cosine-series identity, N > 2M); measured sum agrees to rounding",
    "scalloping_loss_db": "NUMERICAL (exact DTFT sum at the offset)",
    "mainlobe_width_3db_bins": "EMPIRICAL (padded-grid linear interpolation) or NUMERICAL (refine=True)",
    "mainlobe_edge_bins": "EMPIRICAL (first local minimum on the padded grid)",
    "peak_sidelobe_level_db": "EMPIRICAL (padded-grid maximum beyond the mainlobe edge)",
    "sidelobe_level_beyond_db": "EMPIRICAL (padded-grid maximum beyond a given offset)",
})
UNITS = MappingProxyType({"coherent_gain": "1", "enbw_bins": "bins of f_s/N", "scalloping_loss_db": "dB",
                          "mainlobe_width_3db_bins": "bins of f_s/N", "mainlobe_edge_bins": "bins of f_s/N",
                          "peak_sidelobe_level_db": "dB re mainlobe peak (negative)",
                          "sidelobe_level_beyond_db": "dB re mainlobe peak (negative)"})


class Stage8WindowRefusal(ValueError):
    """A window request Stage 8.5 does not support or an invalid parameter. `parameter` names the offending parameter."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


def _int(v, name, minimum):
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
        raise Stage8WindowRefusal(name, f"must be an integer, got {v!r}")
    v = int(v)
    if v < minimum:
        raise Stage8WindowRefusal(name, f"must be >= {minimum}, got {v}")
    return v


def _check_window(w, name="window"):
    if np.ma.isMaskedArray(w):
        raise Stage8WindowRefusal(name, "a masked array is refused (masked samples are never filled)")
    a = np.asarray(w)
    if a.ndim != 1 or a.size < 2:
        raise Stage8WindowRefusal(name, "must be a 1-D array of at least 2 samples")
    if np.iscomplexobj(a) or a.dtype == bool or not np.issubdtype(a.dtype, np.number):
        raise Stage8WindowRefusal(name, "must be a real numeric array")
    a = np.asarray(a, dtype=float)
    if not np.all(np.isfinite(a)):
        raise Stage8WindowRefusal(name, "must be finite")
    if not float(np.sum(a)) > 0.0:
        raise Stage8WindowRefusal(name, "sum(w) must be > 0 (coherent gain undefined)")
    return a


def cosine_series(name: str) -> tuple:
    """Cosine-series coefficients (a_0, a_1, ...) of a named window (EXACT definition)."""
    if name not in COSINE_SERIES:
        raise Stage8WindowRefusal("name", f"unknown window {name!r}; supported: {WINDOW_NAMES}")
    return COSINE_SERIES[name]


def make_window(name: str, n: int) -> np.ndarray:
    """Periodic (DFT-even) window of length n >= 8 as a plain float ndarray: w[n] = sum_m (-1)^m a_m cos(2 pi m n/N).
    Not clipped or renormalised (the periodic Blackman has w[0] = -1.4e-17, a rounding residue of 0.42 - 0.5 + 0.08)."""
    a = cosine_series(name)
    n = _int(n, "n", MIN_WINDOW_LENGTH)
    k = np.arange(n, dtype=float)
    w = np.zeros(n)
    for m, am in enumerate(a):
        w += ((-1.0) ** m) * am * np.cos(2.0 * math.pi * m * k / n)
    return w


def coherent_gain_closed_form(name: str) -> float:
    """EXACT: CG = a_0 (periodic window, N > 2M)."""
    return float(cosine_series(name)[0])


def enbw_bins_closed_form(name: str) -> float:
    """EXACT: ENBW = (a_0^2 + (1/2) sum_{m>=1} a_m^2) / a_0^2 in bins of f_s/N (periodic window, N > 2M)."""
    a = cosine_series(name)
    return float((a[0] ** 2 + 0.5 * sum(c * c for c in a[1:])) / (a[0] ** 2))


def coherent_gain(w) -> float:
    """sum(w) / N (EXACT sum)."""
    a = _check_window(w)
    return float(np.sum(a) / a.size)


def enbw_bins(w) -> float:
    """Equivalent noise bandwidth N sum(w^2) / sum(w)^2 in DFT bins of f_s/N (EXACT sum). Rectangular = 1."""
    a = _check_window(w)
    return float(a.size * np.sum(a * a) / np.sum(a) ** 2)


def enbw_hz(w, fs_hz: float) -> float:
    """ENBW in Hz = ENBW_bins * f_s / N."""
    fs = _positive(fs_hz, "fs_hz")
    a = _check_window(w)
    return enbw_bins(a) * fs / a.size


def snr_loss_db(w) -> float:
    """Processing (SNR) loss of the window for a coherent tone in white noise, relative to rectangular: 10 log10(ENBW)."""
    return 10.0 * math.log10(enbw_bins(w))


def _positive(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise Stage8WindowRefusal(name, f"must be a finite real number, got {v!r}")
    v = float(v)
    if not math.isfinite(v) or not v > 0.0:
        raise Stage8WindowRefusal(name, f"must be finite and > 0, got {v!r}")
    return v


def _offsets(x_bins):
    x = np.asarray(x_bins)
    if np.iscomplexobj(x) or x.dtype == bool or not np.issubdtype(x.dtype, np.number):
        raise Stage8WindowRefusal("x_bins", "must be real numeric offsets")
    x = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(x)):
        raise Stage8WindowRefusal("x_bins", "must be finite")
    return x


def window_dtft(w, x_bins) -> np.ndarray:
    """NUMERICAL (exact sum): W(x) = sum_n w[n] exp(-j 2 pi x n / N), x in bins of f_s/N (any real offsets, any shape).
    Start-referenced (n = 0 at the first sample). Cost O(N * size(x)), evaluated in chunks."""
    a = _check_window(w)
    x = _offsets(x_bins)
    n = a.size
    nn = np.arange(n, dtype=float)
    flat = x.reshape(-1)
    out = np.empty(flat.size, dtype=complex)
    rows = max(1, (1 << 20) // n)
    for i in range(0, flat.size, rows):
        xs = flat[i:i + rows]
        frac = np.mod(np.outer(xs, nn) / n, 1.0)           # cycles, reduced to [0, 1)
        out[i:i + rows] = np.sum(a[None, :] * np.exp(-2j * math.pi * frac), axis=1)
    return out.reshape(x.shape)


def dirichlet_complex(y_bins, n: int) -> np.ndarray:
    """EXACT closed form of D(y) = sum_{n=0}^{N-1} exp(-j 2 pi y n / N) = exp(-j pi y (N-1)/N) sin(pi y) / sin(pi y / N),
    with the removable singularities taken exactly: for integer y the sum of roots of unity is N if y is a multiple of N
    and 0 otherwise. y in bins of f_s/N."""
    n = _int(n, "n", 2)
    y = _offsets(y_bins)
    out = np.empty(y.shape, dtype=complex)
    yf = y.reshape(-1)
    of = out.reshape(-1)
    yi = np.rint(yf)
    is_int = yf == yi
    # integer y: exp(-j 2 pi y n/N) summed over n is N if y = 0 (mod N) else 0 (roots of unity)
    ii = yi[is_int].astype(np.int64)
    of[is_int] = np.where(ii % n == 0, float(n), 0.0)
    ni = ~is_int
    yy = yf[ni]
    of[ni] = np.exp(-1j * math.pi * yy * (n - 1) / n) * np.sin(math.pi * yy) / np.sin(math.pi * yy / n)
    return out


def window_dtft_closed_form(name: str, n: int, x_bins) -> np.ndarray:
    """EXACT closed form of the start-referenced DTFT of the periodic window (see window_dtft): the sum of
    (-1)^m (a_m / 2) [D(x - m) + D(x + m)] over the harmonics (each cosine is two complex exponentials of integer bin
    frequency +-m). Valid for any n >= 2 (the cos expansion is an identity); the CG / ENBW identities need n > 2M."""
    a = cosine_series(name)
    n = _int(n, "n", 2)
    x = _offsets(x_bins)
    out = a[0] * dirichlet_complex(x, n)
    for m in range(1, len(a)):
        out = out + ((-1.0) ** m) * (a[m] / 2.0) * (dirichlet_complex(x - m, n) + dirichlet_complex(x + m, n))
    return out


def scalloping_loss_db(w, offset_bins: float = 0.5) -> float:
    """-20 log10 |W(delta)| / |W(0)| (NUMERICAL, exact sum). delta = 1/2 bin is the worst case of an n_fft = N DFT grid;
    for a zero-padded grid of factor P the worst offset is 1/(2P) bin. Rectangular, N -> inf: 20 log10(pi/2) = 3.9224 dB."""
    a = _check_window(w)
    d = float(_offsets(offset_bins))
    v = np.abs(window_dtft(a, np.array([0.0, d])))
    return float(-20.0 * math.log10(v[1] / v[0]))


def _pad_check(pad_factor):
    p = _int(pad_factor, "pad_factor", 1)
    if p > MAX_PAD_FACTOR:
        raise Stage8WindowRefusal("pad_factor", f"must be <= {MAX_PAD_FACTOR}")
    return p


def _padded_magnitude(a, pad):
    """|W(k / pad)| for k = 0 .. N*pad/2 (one side; |W(-x)| = |W(x)| for a real window), normalised to |W(0)| = 1."""
    n = a.size
    m = n * pad
    spec = np.abs(np.fft.fft(a, m))
    half = m // 2
    return spec[:half + 1] / spec[0]


def mainlobe_width_3db_bins(w, pad_factor: int = 64, refine: bool = False) -> float:
    """-3 dB (half-power, |W| = 1/sqrt 2) mainlobe width in bins of f_s/N, i.e. times f_s/N in Hz.

    refine=False: linear interpolation of |W| sampled on the zero-padded grid of spacing 1/pad_factor (EMPIRICAL,
    error ~ h^2 |W''| / (8 |W'|) with h = 1/pad_factor). refine=True: the grid only brackets the crossing, which is then
    located by bisection on the exact DTFT (NUMERICAL, independent of pad_factor). ZERO PADDING NEVER NARROWS THIS WIDTH:
    all pad factors converge to the same value (N -> inf: 0.8859 bins for rectangular); the width is the property of the
    window and of T_obs = N / f_s. Refused when no crossing is found before N/2 bins."""
    a = _check_window(w)
    p = _pad_check(pad_factor)
    mag = _padded_magnitude(a, p)
    thr = 1.0 / math.sqrt(2.0)
    below = np.nonzero(mag < thr)[0]
    if below.size == 0 or below[0] == 0:
        raise Stage8WindowRefusal("window", "no -3 dB mainlobe crossing found within N/2 bins")
    k = int(below[0])
    x0, x1 = (k - 1) / p, k / p
    if not refine:
        m0, m1 = mag[k - 1], mag[k]
        return 2.0 * (x0 + (m0 - thr) / (m0 - m1) * (x1 - x0))
    ref = abs(complex(window_dtft(a, np.array([0.0]))[0]))
    lo, hi = x0, x1
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if abs(complex(window_dtft(a, np.array([mid]))[0])) / ref >= thr:
            lo = mid
        else:
            hi = mid
    return 2.0 * 0.5 * (lo + hi)


def mainlobe_edge_bins(w, pad_factor: int = 64) -> float:
    """EMPIRICAL: offset (bins) of the first local minimum of |W| beyond the mainlobe peak, on the padded grid (a null
    for the four classical windows up to rounding; grid-limited to 1/pad_factor). Half of the null-to-null width."""
    a = _check_window(w)
    p = _pad_check(pad_factor)
    mag = _padded_magnitude(a, p)
    d = np.diff(mag)
    idx = np.nonzero((d[:-1] < 0) & (d[1:] >= 0))[0]
    if idx.size == 0:
        raise Stage8WindowRefusal("window", "no mainlobe edge (local minimum) found within N/2 bins")
    return float((idx[0] + 1) / p)


def peak_sidelobe_level_db(w, pad_factor: int = 64) -> float:
    """EMPIRICAL: peak |W| beyond the mainlobe edge relative to |W(0)|, in dB (negative). Rectangular, N -> inf:
    -13.26 dB (first sidelobe of sinc at x = 1.4303). The sampled maximum under-reads the true one by < 0.005 dB at
    pad_factor = 64 (see the module note); use a larger pad_factor for more digits."""
    a = _check_window(w)
    p = _pad_check(pad_factor)
    mag = _padded_magnitude(a, p)
    edge = int(round(mainlobe_edge_bins(a, p) * p))
    return float(20.0 * math.log10(np.max(mag[edge:])))


def sidelobe_level_beyond_db(w, from_bins: float, pad_factor: int = 64) -> float:
    """EMPIRICAL: peak |W| at offsets >= from_bins relative to |W(0)|, dB (negative): a measure of the sidelobe DECAY
    (Hann falls off faster than Hamming, whose far sidelobes are higher)."""
    a = _check_window(w)
    p = _pad_check(pad_factor)
    fb = float(_offsets(from_bins))
    if not (0.0 <= fb < a.size / 2.0 - 1.0):
        raise Stage8WindowRefusal("from_bins", f"must be in [0, N/2 - 1) = [0, {a.size / 2.0 - 1.0}), got {fb}")
    mag = _padded_magnitude(a, p)
    return float(20.0 * math.log10(np.max(mag[int(math.ceil(fb * p)):])))


@dataclass(frozen=True)
class WindowMetrics:
    """Numerical metrics of one window (see the module docstring for the label of each). closed_form_* are None for a
    custom (unnamed) window. Levels are NEGATIVE dB re the mainlobe peak. SYNTHETIC."""
    label: str
    n: int
    coherent_gain: float
    enbw_bins: float
    snr_loss_db: float
    scalloping_loss_db: float
    mainlobe_width_3db_bins: float
    mainlobe_edge_bins: float
    peak_sidelobe_level_db: float
    sidelobe_beyond_10_bins_db: object
    pad_factor: int
    closed_form_coherent_gain: object = None
    closed_form_enbw_bins: object = None
    kinds: MappingProxyType = KINDS
    units: MappingProxyType = UNITS
    scope: str = SCOPE


def window_metrics(w, *, label: str = "custom", pad_factor: int = 64) -> WindowMetrics:
    """All metrics of the window array w (see WindowMetrics). A name among WINDOW_NAMES as label with w = make_window(...)
    also fills the exact closed-form CG / ENBW for comparison (it is NOT checked that w matches the label)."""
    a = _check_window(w)
    p = _pad_check(pad_factor)
    named = label in COSINE_SERIES and a.size > 2 * (len(COSINE_SERIES[label]) - 1)
    beyond = sidelobe_level_beyond_db(a, 10.0, p) if a.size > 24 else None
    return WindowMetrics(
        label=str(label), n=int(a.size), coherent_gain=coherent_gain(a), enbw_bins=enbw_bins(a),
        snr_loss_db=snr_loss_db(a), scalloping_loss_db=scalloping_loss_db(a),
        mainlobe_width_3db_bins=mainlobe_width_3db_bins(a, p), mainlobe_edge_bins=mainlobe_edge_bins(a, p),
        peak_sidelobe_level_db=peak_sidelobe_level_db(a, p), sidelobe_beyond_10_bins_db=beyond, pad_factor=p,
        closed_form_coherent_gain=coherent_gain_closed_form(label) if named else None,
        closed_form_enbw_bins=enbw_bins_closed_form(label) if named else None)


def window_tradeoff(n: int, names=WINDOW_NAMES, pad_factor: int = 64) -> tuple:
    """Quantitative resolution-versus-sidelobe trade-off: one WindowMetrics per named window of length n, in the order
    given. Lower sidelobes cost a wider mainlobe (3 dB width and mainlobe edge) and a larger ENBW (SNR loss)."""
    n = _int(n, "n", MIN_WINDOW_LENGTH)
    return tuple(window_metrics(make_window(nm, n), label=nm, pad_factor=pad_factor) for nm in names)


def tradeoff_table(metrics) -> str:
    """Plain-text table of window_tradeoff() output (columns: window, CG, ENBW bins, SNR loss dB, scalloping dB,
    -3 dB width bins, mainlobe edge bins, peak sidelobe dB [EMPIRICAL], sidelobe beyond 10 bins dB [EMPIRICAL])."""
    head = (f"{'window':<12}{'CG':>8}{'ENBW':>8}{'loss dB':>9}{'scallop':>9}{'w3dB':>8}{'edge':>7}{'PSL dB':>9}"
            f"{'>10 bins':>10}")
    rows = [head]
    for m in metrics:
        b = "n/a" if m.sidelobe_beyond_10_bins_db is None else f"{m.sidelobe_beyond_10_bins_db:.2f}"
        rows.append(f"{m.label:<12}{m.coherent_gain:8.4f}{m.enbw_bins:8.4f}{m.snr_loss_db:9.3f}"
                    f"{m.scalloping_loss_db:9.3f}{m.mainlobe_width_3db_bins:8.4f}{m.mainlobe_edge_bins:7.3f}"
                    f"{m.peak_sidelobe_level_db:9.2f}{b:>10}")
    return "\n".join(rows)

