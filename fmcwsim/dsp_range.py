"""Stage 8 - DSP, increments 8.6 (stationary range) and 8.9 (range-Doppler coupling, triangle pairing). SYNTHETIC.

Plan: docs/ROADMAP.md, Stage 8, items 8.6 and 8.9. Record: build_stage8/8.6_8.9/IMPLEMENTATION_NOTES.md.
Input: a `dsp_record.SampledRecord` (the sampled IF record of Stage 7). Imports: dsp_record, dsp_spectrum, dsp_window, dsp_radar only.
All signed conventions (beat sign, range, Doppler, triangle algebra, I/Q line sign) come from `dsp_radar` and are not re-derived.

8.6 STATIONARY RANGE (`estimate_range`). ONE ramp of a sawtooth (or one ramp of a triangle) -> a window of the record (caller-
supplied index range, or by default the whole SETTLED part of the ramp) -> window -> zero-padded FFT (`dsp_spectrum`) -> peak of ONE
target -> parabolic peak interpolation -> range through the stationary formula of `dsp_radar` -> amplitude readout.
  * Settled part. The beat of a stationary target is a pure tone only where t and t - tau lie on the same linear segment, i.e.
    t_start + tau_max <= t < t_start + T_c (tau_max = 2 R_max / c + tau_rx - tau_lo, the largest TOTAL differential delay, DECLARED
    by the caller in `RampSpec`). Samples outside it are Stage 5 TRANSITION samples (a different beat, not masked by Stage 6) and
    an analysis window containing one is REFUSED (`index_range`); so is a record that still contains Stage 6 warm-up samples
    (`warm_up`). Masked Stage 7 samples cannot be in a `SampledRecord` (dsp_record refuses them / needs an explicit valid run).
    T_obs, the bin spacing 1/T_obs and the range cell c/(2|S|T_obs) are RECOMPUTED from the analysis window (n/f_s), never taken
    from the whole record.
  * Signs. I/Q route: the spectral line of z = I + jQ sits at +f_b (dsp_radar.IQ_LINE_SIGN, measured on the Stage 5 output), f_b =
    -S tau, R = -c f_b / (2 S) (S signed, S > 0 up-ramp). A line at the 'wrong' sign gives R < 0: REFUSED (`allow_nonphysical`),
    never clipped. Real route: only |f_b| exists, the sign is NOT observable (`sign_observable = False`), R = c |f_b| / (2 |S|).
  * Moving targets are NOT handled here: the stationary formula returns R_apparent = R - c f_D / (2 S) (dsp_radar.
    range_doppler_coupling_bias; `RangeEstimate.coupling_bias_m`). That is the content of 8.9 below.
  * Single target. `n_targets > 1` is REFUSED (`n_targets`). The strongest spectral peak is used; the second local maximum is
    reported (level re the main peak) and compared with the peak side-lobe level of the window: above it the status is
    OTHER_COMPONENT_PRESENT (a second target, leakage, a spur or noise). This is a DESCRIPTION, not a detection (8.11 is the CFAR).
  * Peak search band. DC and Nyquist are excluded by a guard of (M + 1) analysis bins (M = highest cosine harmonic of the window: the
    null-to-null half width of the main lobe; custom windows: first null measured on the window), so the main lobe of the peak does
    not overlap the DC lobe or wrap at f_s/2; the image of a REAL tone at -f is inside the record, see the validity domain.
  * I/Q imbalance is NOT corrected (not in the roadmap list): `iq_image_db` is the level of the mirror frequency -f re the peak, a
    description only.

PEAK INTERPOLATION (`parabolic_*`). Three samples around the peak, magnitudes m-, m0, m+ at grid offsets -h, 0, +h (h = N / n_fft
analysis bins): the estimate is p = (1/2)(a - c) / (a - 2 b + c) grid steps with (a, b, c) = ln m (default, 'log') or m ('linear',
Richards 5.96-5.97 form). For a noise-free single complex tone at offset d bins from the peak grid point the three magnitudes are
the window kernel |W(x)| at x = -h - d, -d, h - d; the BIAS bias(d) = h p - d is therefore a DETERMINISTIC function of the window
and of h, evaluated here from the exact kernel (closed form for the named windows, exact sum otherwise) and tested against closed
forms. It is zero only at d = 0 (and even odd-symmetric); `parabolic_bias_bound_bins` is its supremum over |d| <= h/2. Hypotheses
(all of them): ONE complex exponential, no noise, no image, a window kernel that is unimodal over the three samples. The bound is
a METHOD bound for that ideal tone, NOT an accuracy bound of a noisy record (Stage 8 certifies none). On a REAL record the image line at -f is a
violation of "no image" and the bound can be exceeded (fix R-04): every RangeEstimate states `bound_applicability` and `image_leakage_db`.
  RAW PEAK. The largest grid sample lies within `raw_peak_bound_bins` of the true frequency: exactly h/2 for EVERY real window (|W(x)|
is even because W(-x) = conj W(x); this includes the periodic Hamming window: fix R-05 removed an earlier wrong statement); found by
bisection on the exact kernel, never assumed.
  DEGENERATE NEIGHBOURS. A bin-centred tone with the rectangular window has neighbour magnitudes of the order of the FFT rounding
  floor; the logarithm is then meaningless: the interpolation is NOT_EVALUATED (reason given) and the raw peak with its half-bin
  bound is reported - never a silent number.

AMPLITUDE READOUT. The spectrum is normalised by sum(w) = N CG (coherent gain), so the peak reading of a tone of amplitude A at
offset d is A |W(-d)| / |W(0)| (scalloping); with the interpolated offset d_hat the corrected amplitude is reading / (|W(-d_hat)| /
|W(0)|). Stage 5 amplitude = corrected amplitude / |H(f_b)| with `chain_gain` = |H(f_b)| STATED by the caller (the IF chain
magnitude at the beat frequency; 1 for the unity chain); without it the Stage 5 amplitude is NOT_EVALUATED. For an I/Q record the
amplitude is that of the complex line (= the branch amplitude for an ideal quadrature). The real route ignores the image line at
-f (an error of order |W(2f)| / |W(0)|, large for low f or the rectangular window).

CRAMER-RAO TYPE VALUE (MODEL). `range_crb_std_m` = c / (2 |S|) sqrt(CRB_f) for the tone model of dsp_tone (A, phi, f unknown, white
Gaussian noise, N analysis samples, T = 1 / f_s, T_obs = N T): complex EXACT 6 sigma_c^2 / ((2 pi)^2 A^2 T^2 N (N^2 - 1)); real
ASYMPTOTIC 4 x that (valid >= 3 bins away from 0 and f_s/2, else NOT_EVALUATED). The variance is the caller's declaration or the
Stage 7.3 value sigma^2 + Delta^2/12 per channel when the record carries validity VALID; otherwise NOT_EVALUATED. It bounds
unbiased estimators of the frequency of the observed samples, whatever the window; the interpolated-FFT estimator does not
attain it in general. Labelled MODEL, never an accuracy bound.

NO certified accuracy bound is produced. Uncertainty statements: (a) EXACT resolution cell c/(2|S|T_obs) and grid spacing,
(b) the METHOD bounds above (ideal tone), (c) the MODEL CRB. `input_certified` of the record (Nyquist, bound_over_half_lsb,
saturation, warm-up) is carried by every result; False is never promoted.

8.9 RANGE-DOPPLER COUPLING, TRIANGLE (`estimate_triangle`). One triangle repetition: the settled part of the up ramp (slope +S) and of
the down ramp (slope -S) -> two spectra (equal numbers of samples, each window placed at the same position in its ramp so that the
carrier-dependent part of f_D cancels in the sum) -> peak frequencies f_up, f_down -> dsp_radar algebra. I/Q route: R = c (f_down -
f_up)/(4 S), f_D = (f_up + f_down)/2, v = -lambda f_D / 2 (v > 0 receding). Real route (magnitudes): EVERY sign hypothesis H1/H2/H3 of
dsp_radar.triangle_magnitude_hypotheses (H1: 2SR/c > |f_D| is the usual regime but cannot be verified from two magnitudes).
`apparent_range_up_m` / `apparent_range_down_m` are the stationary-range readings of each ramp (R -/+ c f_D / (2S): the sawtooth
coupling bias, opposite on the two ramps, cancelling in the mean). Several targets (`n_targets = K >= 2`, DECLARED): K peaks per ramp;
EVERY candidate pairing (and hypothesis) is returned (`dsp_radar.triangle_pairings`), `pairing_status = AMBIGUOUS`: no amplitude or
other tie-break is applied. Only a DECLARED physical rule (`r_max_m`, `v_max_mps`) that leaves exactly one consistent assignment
gives UNIQUE_BY_DECLARED_RULE; a peak weaker than the window peak side-lobe level of the strongest is flagged `could_be_sidelobe`.
Quasi-stationary model: the beat of a moving target drifts inside the window (df_b/dt = -2 S v/(c + v)) and the two ramps see the target
at ranges v dt apart (dt = centre separation of the two windows, ~ T_c). First order, f_up = -S tau_u + f_D, f_down = +S tau_d + f_D with
tau_d - tau_u = 2 v dt / c, so the algebra returns (f_up + f_down)/2 = f_D + S v dt / c = f_D (1 - lambda S dt / (2 c)) (v = -lambda f_D/2): the
DOPPLER of the plain triangle algebra carries the systematic factor (1 - lambda S dt/(2c)) = 0.90 for the lab-like chirp with dt = T_c (B/(2 f_c)
effect; it equals the Doppler of the carrier f_0 instead of f_0 + B/2; for the scaled scene f_0 = 1 kHz, B = 4 kHz the factor is 0.333), so
`estimate.velocity_mps` is the UNCORRECTED value (fix R-02). The range refers to the instant range_time_s = mean of the window centres, up to two
first-order MODEL terms (fix R-03; DERIVED, checked against the exact Stage 5 beats in the tests): the carrier-dependent Doppler cancels in the sum
f_up + f_down but NOT in the difference f_down - f_up (it adds c (f_D,d - f_D,u)/(4 S) = -v (f_tx,d - f_tx,u)/(2 S)), which is zero only for windows
centred at T_c/2 of their ramps: R_est = R(range_time_s) (1 - 3 v/c) + v (range_time_s - (t_start + T_c)); the -3 v/c factor comes from kappa =
(c - v)/(c + v) and tau = 2 R/(c + v) of the exact beat. Both terms are reported (`range_carrier_term_m`, `range_speed_term_m`; lab-like windows
centred in the ramp: at most v tau ~ 1e-8 m; the scaled scene: millimetres). DERIVED here; reported as `migration_*` / `range_*_term_m` fields
(labelled MODEL corrections, never applied to `estimate`). The method bounds do NOT include these model terms nor the beat drift, and for the real
route not the image line (`bound_applicability`, fix R-04).

KINDS. exact relation: DFT normalisation, bin spacing, signed algebra (dsp_radar), kernel identities; model approximation: first
order in v/c, stationary target, one tone, CRB; numerical discretization: FFT rounding, grid scans of the bias supremum (step
h/(2 n_scan)), bisections; educational simplification: point targets, ideal I/Q, no clutter. Everything is SYNTHETIC; f_s, N, V_ref,
chirps are EXAMPLES; no hardware claim.

LITERATURE (read-only; nothing copied; build_stage8/lit/LITERATURE_STATUS.md). Richards 2nd ed. 5.96-5.97 parabolic interpolation of
|Y| (PDF p. 383, CONFIRMED there, worked example reproduced in the tests), 4.105-4.106 / 4.108-4.116 stretch processing and range-
Doppler coupling (PDF pp. 276-282, CONFIRMED), 7.63 complex-tone CRB (PDF pp. 573-575, CONFIRMED). Jankiraman 2.5 triangle pairing
(PDF p. 43; his printed (2.9) is inconsistent by a factor 2 and is NOT used) and the two-target ambiguity (PDF pp. 48-49, text).
The log-magnitude parabola, its bias function and every closed form of this module are DERIVED in-project (not a source claim).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import dsp_radar as _dr
from . import dsp_record as _rec
from . import dsp_spectrum as _sp
from . import dsp_window as _win

LABEL = "SYNTHETIC"
SCOPE = ("Stage 8.6 stationary range of one ramp and 8.9 range-Doppler coupling (triangle up/down pairing) of the sampled IF "
         "record; one target per estimate (8.6), K declared targets with every candidate pairing (8.9); no clutter, no CFAR, "
         "no I/Q imbalance correction, no certified accuracy bound")
_EPS = float(np.finfo(float).eps)

BOUNDARY_ULP_FACTOR = 16.0     # Stage 1 segment-coincidence tolerance 16 eps max(|t|, T): a sample that close to a boundary is ambiguous
MIN_SAMPLES = 16               # POLICY: an analysis window needs >= 16 samples (guards, interpolation and the closed forms need N > 2M + guard)
ROUND_FLOOR_FACTOR = 16.0      # POLICY x FFT error model: |fft error| <= 16 eps log2(n_fft) sqrt(N) ||x w||_2 per bin (conservative)
SIDELOBE_FLAG_MARGIN_DB = 0.5  # EMPIRICAL: read-off margin of the window peak side-lobe level (grid-limited, see dsp_window)
EDGE_GUARD_BINS_CRB = 3.0      # real-tone CRB closed form: >= 3 bins away from 0 and f_s/2 (dsp_tone.GUARD_BINS)
N_SCAN = 512                   # grid of the bias supremum: h/2 / N_SCAN
INTERPOLATIONS = ("log", "linear", "none")
STATUS_EVALUATED = "EVALUATED"

UNITS = MappingProxyType({"freq_hz": "Hz", "range_m": "m", "velocity_mps": "m/s (v > 0 receding)", "doppler_hz": "Hz (f_D > 0 approaching)",
                          "amplitude_v": "V (same unit as the record samples)", "bias_bins": "bins of f_s/N (analysis bins)",
                          "t_obs_s": "s", "slope_hz_per_s": "Hz/s", "level_db": "dB re the strongest peak (amplitude, 20 log10)"})
KINDS = MappingProxyType({
    "resolution_cell_m": "EXACT relation: DFT bin spacing 1/T_obs mapped through R = c|f|/(2|S|); a spacing, not an accuracy",
    "grid_cell_m": "EXACT: f_s / n_fft mapped to range; NOT a resolution (zero padding never improves resolution)",
    "raw_peak_bound_m": "METHOD bound (ideal noise-free single tone): largest grid sample lies within it of the true frequency",
    "interp_bias_bound_m": "METHOD bound (ideal noise-free single tone, no image): supremum of the deterministic parabolic bias",
    "range_m": "estimate of the apparent range of ONE stationary target (stationary formula, moving target: coupling bias)",
    "amplitude_v": "EXACT kernel correction at the interpolated offset (noise-free single tone, no image)",
    "range_crb_std_m": "MODEL (Cramer-Rao type, hypotheses in `crb_note`), never a certified accuracy bound",
    "pairing": "EXACT algebra (dsp_radar); the pairing itself is a combinatorial ambiguity, not resolved",
})
HYPOTHESES = MappingProxyType({
    "single_tone": "ONE constant-amplitude tone per ramp window (one target); the beat is stationary inside the window",
    "stationary": "8.6: the target does not move (declared); a moving one reads R - c f_D / (2 S)",
    "interpolation_bias": "noise-free single complex tone, no image line, unimodal kernel over the three samples; supremum over |d| <= h/2",
    "amplitude": "scalloping corrected at the interpolated offset; real route: the image line at -f is ignored",
    "crb": ("A, phi, f unknown deterministic; white Gaussian noise (real: sigma^2 per sample; I/Q: circular, sigma_c^2 = sum of the two "
            "channels), known variance, N contiguous unsaturated samples at T = 1/f_s; unbiased estimators; real closed form "
            ">= 3 bins away from 0 and f_s/2"),
    "triangle": ("quasi-stationary: the beat of each ramp window is one tone at -S tau + f_D evaluated at the window centre; no "
                 "range migration or beat drift inside the windows; the two windows sit at the same relative position in their ramps"),
    "pairing": "K targets declared; K peaks per ramp; every injective up/down matching is a candidate; no tie-break",
})
ACCURACY_STATEMENT = ("Stage 8 produces NO certified accuracy bound: resolution cell and grid spacing are exact spacings, the interpolation "
                      "and raw-peak bounds are METHOD bounds for an ideal noise-free single tone, the Cramer-Rao value is a MODEL")
STATIONARY_ASSUMPTION = ("DECLARED stationary target (v = 0): a moving target reads R_apparent = R - c f_D / (2 S) "
                         "(dsp_radar.range_doppler_coupling_bias); 8.9 removes it with a triangle")
VALIDITY_NOTE = ("SYNTHETIC. Result of a single-tone spectral analysis of a record that may be not input_certified; EXAMPLE parameters; "
                 + ACCURACY_STATEMENT)


class Stage8RangeRefusal(ValueError):
    """A case Stage 8.6 / 8.9 (range family) does not support or an invalid parameter. `parameter` names it."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


_LOWER = (_sp.Stage8SpectrumRefusal, _win.Stage8WindowRefusal, _dr.Stage8Refusal, _rec.Stage8Refusal)


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _num(v, name, *, positive=False, nonneg=False):
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise Stage8RangeRefusal(name, f"must be a finite real number, got {v!r}")
    x = float(v)
    if not math.isfinite(x):
        raise Stage8RangeRefusal(name, f"must be finite, got {v!r}")
    if positive and not x > 0.0:
        raise Stage8RangeRefusal(name, f"must be > 0, got {v!r}")
    if nonneg and x < 0.0:
        raise Stage8RangeRefusal(name, f"must be >= 0, got {v!r}")
    return x


def _int(v, name, minimum):
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
        raise Stage8RangeRefusal(name, f"must be an integer, got {v!r}")
    if int(v) < minimum:
        raise Stage8RangeRefusal(name, f"must be >= {minimum}, got {int(v)}")
    return int(v)


def _lift(exc, parameter=None):
    return Stage8RangeRefusal(parameter or getattr(exc, "parameter", "input"), str(exc))


# =========================================================================================== window kernel and the bias
def _resolve_window(window, n, name="window"):
    """(name or None, w) for a named window ('rectangular', 'hann', 'hamming', 'blackman': periodic form, dsp_window) or a custom
    1-D float ndarray of length n."""
    if isinstance(window, str):
        if window not in _win.WINDOW_NAMES:
            raise Stage8RangeRefusal(name, f"unknown window {window!r}; supported: {_win.WINDOW_NAMES} or an ndarray of length N")
        try:
            return window, _win.make_window(window, int(n))
        except _LOWER as e:
            raise _lift(e, name) from e
    if window is None or np.ma.isMaskedArray(window):
        raise Stage8RangeRefusal(name, "must be a window name or a 1-D ndarray")
    w = np.asarray(window)
    if w.ndim != 1 or w.dtype == bool or not np.issubdtype(w.dtype, np.floating) and not np.issubdtype(w.dtype, np.integer):
        raise Stage8RangeRefusal(name, "must be a window name or a real 1-D ndarray")
    w = np.asarray(w, dtype=float)
    if w.size != int(n):
        raise Stage8RangeRefusal(name, f"length {w.size} != the analysis window length N = {int(n)}")
    if not (np.all(np.isfinite(w)) and float(np.sum(w)) > 0.0 and float(np.sum(w * w)) > 0.0):
        raise Stage8RangeRefusal(name, "must be finite with sum(w) > 0")
    return None, w


def _kernel_mag(name, w, x):
    """|W(x)| of the window at offsets x (analysis bins of f_s/N): EXACT closed form for a named window, exact sum otherwise."""
    x = np.asarray(x, dtype=float)
    if name is not None:
        return np.abs(_win.window_dtft_closed_form(name, w.size, x))
    return np.abs(_win.window_dtft(w, x))


def _guard_bins(name, w):
    """Null-to-null half width of the main lobe (analysis bins): M + 1 (M = highest cosine harmonic) for a named window; for a
    custom window the first local minimum of |W| (EMPIRICAL, dsp_window.mainlobe_edge_bins, padded grid) rounded up."""
    if name is not None:
        return float(len(_win.cosine_series(name)))
    try:
        return float(math.ceil(_win.mainlobe_edge_bins(w, 16) - 1e-12))
    except _LOWER as e:
        raise _lift(e, "window") from e


def _check_mode(mode):
    if mode not in ("log", "linear"):
        raise Stage8RangeRefusal("interpolation", f"must be one of {INTERPOLATIONS}, got {mode!r}")


def _parabolic_p(a, b, c, mode):
    """p [grid steps] from the three magnitudes (m-, m0, m+); NaN when degenerate (zero magnitude in log mode, not a concave peak)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        if mode == "log":
            a, b, c = np.log(a), np.log(b), np.log(c)
        den = a - 2.0 * b + c
        p = 0.5 * (a - c) / den
    return np.where((den < 0.0) & np.isfinite(p), p, np.nan)


def _bias_window(window, n):
    if isinstance(window, str):
        if n is None:
            raise Stage8RangeRefusal("n", "a named window needs the length n")
        return _resolve_window(window, _int(n, "n", _win.MIN_WINDOW_LENGTH))
    nn = np.asarray(window).size if window is not None and not np.ma.isMaskedArray(window) else 0
    if n is not None and nn != int(n):
        raise Stage8RangeRefusal("n", f"n = {n} differs from the window length {nn}")
    return _resolve_window(window, nn)


def _step(grid_step_bins):
    h = _num(grid_step_bins, "grid_step_bins", positive=True)
    if h > 1.0:
        raise Stage8RangeRefusal("grid_step_bins", "must be <= 1 (n_fft >= N: the grid spacing f_s/n_fft never exceeds f_s/N)")
    return h


def parabolic_estimate_offset_bins(window, true_offset_bins, *, n=None, grid_step_bins=1.0, mode="log"):
    """Estimated offset [analysis bins of f_s/N] of the peak from the peak GRID point for a noise-free single complex tone whose true
    offset from that grid point is `true_offset_bins` (|d| <= h/2). The three magnitudes are |W(x)| at x = -h - d, -d, h - d (grid minus
    tone); the estimate is h p (p of the module docstring). `window` is a name (then n is needed) or an ndarray; h = grid_step_bins
    = N / n_fft. NaN where the interpolation is degenerate. EXACT given the kernel (NUMERICAL: closed-form evaluation)."""
    _check_mode(mode)
    h = _step(grid_step_bins)
    name, w = _bias_window(window, n)
    d = np.asarray(true_offset_bins, dtype=float)
    m = _kernel_mag(name, w, np.stack([-h - d, -d, h - d]))
    return h * _parabolic_p(m[0], m[1], m[2], mode)


def parabolic_bias_bins(window, true_offset_bins, *, n=None, grid_step_bins=1.0, mode="log"):
    """Deterministic bias h p - d [bins] of the parabolic interpolation (see `parabolic_estimate_offset_bins`)."""
    return parabolic_estimate_offset_bins(window, true_offset_bins, n=n, grid_step_bins=grid_step_bins, mode=mode) - np.asarray(
        true_offset_bins, dtype=float)


def parabolic_bias_bound_bins(window, *, n=None, grid_step_bins=1.0, mode="log", n_scan=N_SCAN):
    """Supremum of |bias| over the true offsets |d| <= h/2 [bins]: NUMERICAL (a scan of 2 n_scan + 1 offsets of the exact kernel; the
    bias is smooth so the supremum is under-read by less than the local second difference, tested against a 16x finer scan). The
    singular exact-zero points of the logarithm (rectangular window at d = 0) are skipped (the bias tends to 0 there). METHOD bound
    of the ideal noise-free single tone; NaN if no finite value exists."""
    h = _step(grid_step_bins)
    ns = _int(n_scan, "n_scan", 8)
    d = np.linspace(-0.5 * h, 0.5 * h, 2 * ns + 1)
    b = parabolic_bias_bins(window, d, n=n, grid_step_bins=h, mode=mode)
    b = np.abs(b[np.isfinite(b)])
    return float(np.max(b)) if b.size else math.nan


def raw_peak_bound_bins(window, *, n=None, grid_step_bins=1.0):
    """Largest distance [bins] between the largest grid sample and the true frequency of a noise-free single tone: the flip point of the arg-max
    between the peak grid sample and its neighbour, found by bisection on the exact kernel (|W(-t)| = |W(h - t)| for t in (0, h)); the mirror
    flip on the other side is its reflection because |W(x)| = |W(-x)| for EVERY real window (W(-x) = conj W(x)). The bound is therefore h/2
    for every real window of this module (rectangular, Hann, Hamming, Blackman; periodic forms included; fix R-05: the earlier statement that
    the periodic Hamming window exceeds h/2 was wrong). EXACT given the kernel; the bisection (NUMERICAL, < 1e-12) is kept so that a custom
    ndarray window with an unusual kernel is not assumed to flip at h/2."""
    h = _step(grid_step_bins)
    name, w = _bias_window(window, n)

    def mag(x):
        return float(_kernel_mag(name, w, np.array([x]))[0])

    def flip(lo, hi, f):
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if f(mid) >= 0.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    t1 = flip(0.0, h, lambda t: mag(-t) - mag(h - t))             # true offset t in (0, h) above the peak grid point; the mirror side is |W| even
    return float(max(t1, h - t1))


def scalloping_loss_db(window, offset_bins, *, n=None):
    """-20 log10 (|W(offset)| / |W(0)|) [dB] of the window kernel (EXACT given the kernel)."""
    name, w = _bias_window(window, n)
    k = _kernel_mag(name, w, np.array([0.0, float(offset_bins)]))
    return float(-20.0 * math.log10(k[1] / k[0]))


# ================================================================================================================ specs
@dataclass(frozen=True)
class RampSpec:
    """One ramp on the record time axis. slope_hz_per_s: SIGNED S (> 0 up-ramp, < 0 down-ramp); t_start_s: instant the ramp starts;
    t_c_s: ramp duration T_c; tau_max_s: the largest TOTAL differential delay of the targets of interest (2 R_max / c + tau_rx - tau_lo,
    DECLARED; the beat is stationary only from t_start + tau_max). Units: Hz/s, s."""
    slope_hz_per_s: float
    t_start_s: float
    t_c_s: float
    tau_max_s: float

    def __post_init__(self):
        s = _num(self.slope_hz_per_s, "slope_hz_per_s")
        if s == 0.0:
            raise Stage8RangeRefusal("slope_hz_per_s", "must be non-zero")
        _num(self.t_start_s, "t_start_s")
        tc = _num(self.t_c_s, "t_c_s", positive=True)
        tm = _num(self.tau_max_s, "tau_max_s", nonneg=True)
        if not tm < tc:
            raise Stage8RangeRefusal("tau_max_s", f"tau_max = {tm!r} s >= T_c = {tc!r} s: the beat is never stationary (tau < T_c needed)")


@dataclass(frozen=True)
class TriangleSpec:
    """One triangle repetition: slope_hz_per_s = S = |S| > 0 of the UP ramp (down ramp: -S); t_start_s: start of the up ramp; t_c_s: duration
    of EACH ramp; tau_max_s: as in RampSpec; wavelength_m: lambda used for v = -lambda f_D / 2 (a NOMINAL value, e.g. c / (f_0 + B/2): the
    exact Doppler of a chirp uses the instantaneous frequency, dsp_radar docstring). c_mps (fix R-07, optional): the propagation speed the
    wavelength was computed with; `estimate_triangle` REFUSES a spec whose c_mps differs from its own `c_mps` (a scaled educational scene
    with an SI-c wavelength would give silently wrong velocities). None (hand-built spec): the consistency cannot be checked and
    `estimate_triangle` says so in its flags whenever its c differs from the SI c."""
    slope_hz_per_s: float
    t_start_s: float
    t_c_s: float
    tau_max_s: float
    wavelength_m: float
    c_mps: object = None

    def __post_init__(self):
        if self.c_mps is not None:
            _num(self.c_mps, "c_mps", positive=True)
        if _num(self.slope_hz_per_s, "slope_hz_per_s") <= 0.0:
            raise Stage8RangeRefusal("slope_hz_per_s", "the triangle takes the POSITIVE slope S = |S| of the up ramp")
        _num(self.t_start_s, "t_start_s")
        _num(self.wavelength_m, "wavelength_m", positive=True)
        RampSpec(self.slope_hz_per_s, self.t_start_s, self.t_c_s, self.tau_max_s)      # validates t_c / tau_max

    def up(self) -> RampSpec:
        return RampSpec(self.slope_hz_per_s, self.t_start_s, self.t_c_s, self.tau_max_s)

    def down(self) -> RampSpec:
        return RampSpec(-self.slope_hz_per_s, self.t_start_s + self.t_c_s, self.t_c_s, self.tau_max_s)


def ramp_from_chirp(chirp, rep_index, *, tau_max_s, down=False) -> RampSpec:
    """RampSpec of repetition `rep_index` of a `waveform.ChirpConfig` (or a Waveform exposing .cfg): up ramp at rep_index T_rep, slope +B/T_c;
    down ramp (triangle only) at rep_index T_rep + T_c, slope -B/T_c. Stage 1 convention: t in [n T_rep, n T_rep + T_c) is the up ramp."""
    c = getattr(chirp, "cfg", chirp)
    try:
        b, tc, trep, kind = float(c.B), float(c.Tc), float(c.T_rep), str(c.waveform)
    except AttributeError as e:
        raise Stage8RangeRefusal("chirp", "must be a waveform.ChirpConfig (or a Waveform with .cfg)") from e
    n = _int(rep_index, "rep_index", 0)
    if down and kind != "triangle":
        raise Stage8RangeRefusal("down", f"a {kind} waveform has no down ramp")
    return RampSpec((-b if down else b) / tc, n * trep + (tc if down else 0.0), tc, tau_max_s)


def triangle_from_chirp(chirp, rep_index, *, tau_max_s, wavelength_m=None, c_mps=_dr.C0) -> TriangleSpec:
    """TriangleSpec of repetition `rep_index` of a triangle ChirpConfig; wavelength default c_mps / (f_0 + B/2) (NOMINAL centre carrier;
    c_mps default the SI c, an educationally scaled scene passes its own: fix R-07). The spec records c_mps (also when wavelength_m is
    given explicitly) so that `estimate_triangle` can refuse an inconsistent c."""
    c = getattr(chirp, "cfg", chirp)
    try:
        f0, b, tc, trep, kind = float(c.f0), float(c.B), float(c.Tc), float(c.T_rep), str(c.waveform)
    except AttributeError as e:
        raise Stage8RangeRefusal("chirp", "must be a waveform.ChirpConfig (or a Waveform with .cfg)") from e
    if kind != "triangle":
        raise Stage8RangeRefusal("chirp", f"needs a triangle waveform, got {kind!r}")
    n = _int(rep_index, "rep_index", 0)
    cc = _num(c_mps, "c_mps", positive=True)
    lam = _dr.wavelength(f0 + b / 2.0, cc) if wavelength_m is None else wavelength_m
    return TriangleSpec(b / tc, n * trep, tc, tau_max_s, lam, cc)


# ====================================================================================================== result records
@dataclass(frozen=True)
class AnalysisWindow:
    """The analysis window actually used (indices into the record; half-open [start, stop)) and the settled interval it was checked
    against. t_obs_s = n / f_s is RECOMPUTED for the window."""
    start: int
    stop: int
    n: int
    t_first_s: float
    t_last_s: float
    t_obs_s: float
    settled_from_s: float
    settled_until_s: float
    n_settled_available: int
    source: str


@dataclass(frozen=True)
class Peak:
    """One spectral peak. freq_hz: interpolated line frequency (signed for I/Q) or the raw grid frequency when the interpolation is not
    evaluated; raw_freq_hz: the grid frequency; offset_grid_steps: parabolic p; reading_v: spectrum reading at the peak bin; amplitude_v:
    scalloping-corrected amplitude (= reading_v and amplitude_corrected False when not evaluated); level_db: re the strongest peak;
    could_be_sidelobe: level_db <= peak side-lobe level of the window + margin (a side lobe of the strongest peak could look like this)."""
    index: int
    raw_freq_hz: float
    freq_hz: float
    offset_grid_steps: float
    interpolation_status: str
    reading_v: float
    amplitude_v: float
    amplitude_corrected: bool
    scalloping_loss_db: float
    level_db: float
    could_be_sidelobe: bool


@dataclass(frozen=True)
class RangeEstimate:
    """Result of `estimate_range` (8.6). SYNTHETIC. `range_m` is the apparent range of ONE stationary-declared target; `range_raw_m` uses the
    raw grid peak. Bounds: see the module docstring (METHOD bounds, MODEL CRB). input_certified / reasons_not_certified carry the record's
    Stage 7 flags (never promoted); `flags` list analysis conditions (not input flags). `raw_peak_bound_m` / `interp_bias_bound_m` are METHOD
    bounds of an ideal noise-free STATIONARY single complex tone WITHOUT image (fix R-04): `bound_applicability` states, per result, whether those
    hypotheses hold; for the REAL route the image line at -f is a violation, quantified by `image_leakage_db` = 20 log10 (|W(2 f_hat)| / |W(0)|)
    of the window kernel (the level at which the image reaches the peak, re the peak; NaN for I/Q): the bounds can then be EXCEEDED (measured:
    rectangular window, R = 0.8 m, +17 %). A moving target adds the beat drift, also outside the bounds."""
    route: str
    window_name: object
    coherent_gain: float
    enbw_bins: float
    analysis: AnalysisWindow
    fs_hz: float
    n_fft: int
    bin_spacing_hz: float
    grid_spacing_hz: float
    slope_hz_per_s: float
    delay_offset_s: float
    c_mps: float
    freq_hz: np.ndarray
    spectrum_v: np.ndarray
    range_axis_m: np.ndarray
    peak: Peak
    other_peak: object
    single_target_status: str
    f_hat_hz: float
    range_m: float
    range_raw_m: float
    resolution_cell_m: float
    grid_cell_m: float
    mainlobe_3db_m: float
    raw_peak_bound_m: float
    interp_bias_bound_m: float
    amplitude_v: float
    amplitude_stage5_v: float
    amplitude_status: str
    chain_gain: object
    range_crb_std_m: float
    crb_status: str
    crb_note: str
    sign_observable: bool
    sign_status: str
    unambiguous_range_m: float
    nyquist_margin_hz: float
    iq_image_db: object
    warm_up_status: str
    input_status: object
    input_certified: bool
    reasons_not_certified: tuple
    flags: tuple
    image_leakage_db: float = math.nan
    bound_applicability: str = ""
    stationary_assumption: str = STATIONARY_ASSUMPTION
    accuracy_statement: str = ACCURACY_STATEMENT
    hypotheses: MappingProxyType = HYPOTHESES
    kinds: MappingProxyType = KINDS
    units: MappingProxyType = UNITS
    validity_note: str = VALIDITY_NOTE
    label: str = LABEL
    scope: str = SCOPE

    def coupling_bias_m(self, doppler_hz) -> float:
        """R_apparent - R = -c f_D / (2 S) [m] of this ramp for a target of Doppler f_D (dsp_radar.range_doppler_coupling_bias)."""
        return float(_dr.range_doppler_coupling_bias(doppler_hz, self.slope_hz_per_s, self.c_mps))

    def summary(self) -> str:
        a = self.analysis
        out = [f"Stage 8.6 stationary range [{self.label}] route={self.route} window={self.window_name or 'custom'} "
               f"S = {self.slope_hz_per_s:.9g} Hz/s",
               f"window [{a.start}, {a.stop}) n = {a.n}, T_obs = {a.t_obs_s:.9g} s (settled {a.settled_from_s:.9g} .. {a.settled_until_s:.9g} s), "
               f"bin {self.bin_spacing_hz:.9g} Hz, grid {self.grid_spacing_hz:.9g} Hz (n_fft = {self.n_fft})",
               f"peak {self.f_hat_hz:.9g} Hz ({self.peak.interpolation_status}) -> range {self.range_m:.9g} m (raw {self.range_raw_m:.9g} m); "
               f"resolution cell {self.resolution_cell_m:.9g} m, raw-peak bound {self.raw_peak_bound_m:.6g} m, interpolation bias bound "
               f"{self.interp_bias_bound_m:.6g} m (METHOD bounds; applicability: {self.bound_applicability})",
               f"amplitude {self.amplitude_v:.9g} V ({self.amplitude_status}); Stage 5 amplitude {self.amplitude_stage5_v:.9g} V; "
               f"CRB std {self.range_crb_std_m:.6g} m [{self.crb_status}] (MODEL)",
               f"sign: {self.sign_status}; single target: {self.single_target_status}; input_certified = {self.input_certified}"]
        out.extend("  not certified: " + r for r in self.reasons_not_certified)
        out.extend("  flag: " + f for f in self.flags)
        out.append(self.stationary_assumption)
        out.append(self.accuracy_statement)
        return "\n".join(out)


# ===================================================================================================== record / ramp checks
def _check_record(record):
    if not isinstance(record, _rec.SampledRecord):
        raise Stage8RangeRefusal("record", "must be a dsp_record.SampledRecord")
    return record


def _warm_up_status(record):
    n = record.input_status.n_warm_up
    if n is None:
        return "UNKNOWN: the Stage 6 block gives no warm-up flag (or the record is plain arrays); nothing can be excluded or checked"
    if n:
        raise Stage8RangeRefusal("warm_up", f"the record includes {n} Stage 6 warm-up sample(s) (chain at rest): their positions are not "
                                 "kept by the record, so the analysis window cannot be shown clear of them; rebuild the record with "
                                 "dsp_record.from_stage7(..., exclude_warm_up=True)")
    sel = record.selection
    return "NONE in the record" + (" (excluded explicitly by from_stage7)" if sel is not None and sel.excluded_warm_up else "")


def _settled_interval(record, ramp):
    t = record.t_s
    lo = ramp.t_start_s + ramp.tau_max_s
    hi = ramp.t_start_s + ramp.t_c_s
    scale = max(abs(lo), abs(hi), ramp.t_c_s, float(np.max(np.abs(t))))
    tol = BOUNDARY_ULP_FACTOR * _EPS * scale
    i0 = int(np.searchsorted(t, lo - tol, side="left"))
    i1 = int(np.searchsorted(t, hi - tol, side="left"))        # samples with t < hi - tol
    return lo, hi, tol, i0, i1


def _analysis_range(record, ramp, index_range):
    lo, hi, tol, i0, i1 = _settled_interval(record, ramp)
    avail = max(0, i1 - i0)
    if index_range is None:
        if avail < MIN_SAMPLES:
            raise Stage8RangeRefusal("ramp", f"only {avail} record sample(s) lie in the settled part [{lo:.9g}, {hi:.9g}) s of the ramp "
                                     f"(need >= {MIN_SAMPLES}): the record does not cover it")
        return AnalysisWindow(i0, i1, avail, float(record.t_s[i0]), float(record.t_s[i1 - 1]), avail / record.fs, lo, hi, avail,
                              "default: the whole settled part of the ramp inside the record")
    if (not isinstance(index_range, (tuple, list)) or len(index_range) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in index_range)):
        raise Stage8RangeRefusal("index_range", f"must be a pair of integers (start, stop), got {index_range!r}")
    a, b = int(index_range[0]), int(index_range[1])
    if not 0 <= a < b <= record.N:
        raise Stage8RangeRefusal("index_range", f"need 0 <= start < stop <= N = {record.N}, got ({a}, {b})")
    if b - a < MIN_SAMPLES:
        raise Stage8RangeRefusal("index_range", f"{b - a} sample(s) < {MIN_SAMPLES}")
    t = record.t_s
    if t[a] < lo - tol:
        raise Stage8RangeRefusal("index_range", f"the window starts at t = {t[a]:.9g} s, before the beat is stationary ({lo:.9g} s = ramp start "
                                 f"+ tau_max): it contains Stage 5 transition samples")
    if not t[b - 1] < hi - tol:
        raise Stage8RangeRefusal("index_range", f"the window ends at t = {t[b - 1]:.9g} s, not before the end of the ramp ({hi:.9g} s): it "
                                 "contains samples of the next segment")
    return AnalysisWindow(a, b, b - a, float(t[a]), float(t[b - 1]), (b - a) / record.fs, lo, hi, avail, "caller index_range")


# ====================================================================================================== peak analysis
def _pick_peaks(mag, mask, n_peaks, excl_pts):
    """Indices of up to n_peaks local maxima inside `mask`, strongest first; two peaks must be farther apart than excl_pts grid points."""
    n = mag.size
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    left = np.ones(n, dtype=bool)
    left[1:] = mag[1:] >= mag[:-1]
    right = np.ones(n, dtype=bool)
    right[:-1] = mag[:-1] > mag[1:]
    cand = idx[(left & right)[idx]]
    cand = cand[np.argsort(-mag[cand], kind="stable")]
    chosen = []
    for i in cand:
        if all(abs(int(i) - j) > excl_pts for j in chosen):
            chosen.append(int(i))
            if len(chosen) == n_peaks:
                break
    return chosen


@dataclass(frozen=True)
class _Seg:
    spec: object
    peaks: tuple
    mag: np.ndarray
    freq: np.ndarray
    n: int
    h: float
    guard_bins: float
    name: object
    w: np.ndarray
    psl_db: float
    bias_bound_bins: float
    raw_bound_bins: float
    mode: str
    iq: bool
    band: tuple
    outside_max_v: float


def _band_mask(freq, fs, iq, guard_hz, search_band_hz):
    if search_band_hz is None:
        a = np.abs(freq) if iq else freq
        return (a >= guard_hz) & (a <= fs / 2.0 - guard_hz)
    if (not isinstance(search_band_hz, (tuple, list)) or len(search_band_hz) != 2):
        raise Stage8RangeRefusal("search_band_hz", f"must be (f_low, f_high) in Hz, got {search_band_hz!r}")
    lo, hi = _num(search_band_hz[0], "search_band_hz"), _num(search_band_hz[1], "search_band_hz")
    if not lo < hi:
        raise Stage8RangeRefusal("search_band_hz", "needs f_low < f_high")
    if not iq and lo < 0.0:
        raise Stage8RangeRefusal("search_band_hz", "a real record has no negative frequencies")
    if hi > fs / 2.0:
        raise Stage8RangeRefusal("search_band_hz", f"f_high {hi} Hz exceeds f_s/2 = {fs / 2.0} Hz")
    return (freq >= lo) & (freq <= hi)


def _analyse(record, i0, i1, window, n_fft, interpolation, n_peaks, search_band_hz):
    """Spectrum of record[i0:i1] and its `n_peaks` strongest peaks (interpolated, amplitude-corrected)."""
    if interpolation not in INTERPOLATIONS:
        raise Stage8RangeRefusal("interpolation", f"must be one of {INTERPOLATIONS}, got {interpolation!r}")
    n = i1 - i0
    name, w = _resolve_window(window, n)
    if n_fft is not None:
        n_fft = _int(n_fft, "n_fft", n)
    iq = record.is_iq
    x = record.samples[i0:i1]
    try:
        spec = _sp.amplitude_spectrum(x, record.fs, w, n_fft=n_fft, onesided=(False if iq else True), shifted=True)
    except _LOWER as e:
        raise _lift(e) from e
    mag = np.asarray(spec.values, dtype=float)
    freq = np.asarray(spec.freq_hz, dtype=float)
    h = n / spec.n_fft
    guard_bins = _guard_bins(name, w)
    guard_hz = guard_bins * record.fs / n
    mask = _band_mask(freq, record.fs, iq, guard_hz, search_band_hz)
    excl = int(math.ceil(guard_bins / h - 1e-9))
    picks = _pick_peaks(mag, mask, n_peaks, excl)
    if not picks:
        raise Stage8RangeRefusal("search_band_hz", "no local spectral maximum inside the search band (flat or empty band)")
    # peak side-lobe level of the window (dB re main lobe, negative) and the interpolation bounds
    try:
        psl = float(_win.peak_sidelobe_level_db(w, 32))
    except _LOWER:
        psl = math.nan
    if interpolation == "none":
        bias_bound = math.nan
    else:
        bias_bound = parabolic_bias_bound_bins(window if name else w, n=n, grid_step_bins=h, mode=interpolation)
    raw_bound = raw_peak_bound_bins(window if name else w, n=n, grid_step_bins=h)
    sw = float(np.sum(w))
    xw = float(np.linalg.norm(x * w))
    floor = ROUND_FLOOR_FACTOR * _EPS * math.log2(max(spec.n_fft, 2)) * math.sqrt(n) * xw / sw * (1.0 if iq else 2.0)
    top = float(mag[picks[0]])
    peaks = []
    for i in picks:
        status, p = "NOT_REQUESTED (interpolation='none')", 0.0
        if interpolation != "none":
            if i < 1 or i > mag.size - 2:
                status = "NOT_EVALUATED: the peak is at the edge of the spectrum (no neighbour)"
            elif interpolation == "log" and min(mag[i - 1], mag[i + 1]) <= floor:
                status = ("NOT_EVALUATED: a neighbour magnitude is below the FFT rounding floor "
                          f"({min(mag[i - 1], mag[i + 1]):.3g} <= {floor:.3g} V): the logarithm is meaningless (bin-centred tone, rectangular window)")
            else:
                pp = float(_parabolic_p(mag[i - 1], mag[i], mag[i + 1], interpolation))
                if not math.isfinite(pp) or abs(pp) > 1.0:
                    status = "NOT_EVALUATED: the three samples are not a concave peak (degenerate parabola)"
                else:
                    status, p = STATUS_EVALUATED, pp
        ok = status == STATUS_EVALUATED
        fq = float(freq[i]) + p * spec.grid_spacing_hz
        if ok:
            k = _kernel_mag(name, w, np.array([0.0, -p * h]))
            g = float(k[1] / k[0])
            scal = -20.0 * math.log10(g)
        else:
            g = 1.0
            scal = math.nan
        level = 20.0 * math.log10(mag[i] / top) if top > 0.0 and mag[i] > 0.0 else -math.inf
        peaks.append(Peak(int(i), float(freq[i]), fq, p, status, float(mag[i]), float(mag[i]) / g, ok, scal, level,
                          bool(math.isfinite(psl) and level <= psl + SIDELOBE_FLAG_MARGIN_DB and len(peaks) > 0)))
    outside = float(np.max(mag[~mask])) if not np.all(mask) else 0.0
    return _Seg(spec, tuple(peaks), _ro(mag), _ro(freq), n, h, guard_bins, name, w, psl, bias_bound, raw_bound, interpolation, iq,
                (float(freq[mask][0]), float(freq[mask][-1])), outside)


def _range_of_line(f_line_hz, slope, iq, delay_offset_s, c=_dr.C0):
    """Range [m] of a spectral line at f_line (stationary formula of dsp_radar, minus the declared delay offset)."""
    if iq:
        r = _dr.range_from_beat_signed(np.asarray(f_line_hz, dtype=float) / _dr.IQ_LINE_SIGN, slope, c)
    else:
        r = _dr.range_from_beat_magnitude(np.abs(np.asarray(f_line_hz, dtype=float)), slope, c)
    return r - c * delay_offset_s / 2.0


def _noise_total_variance(record, declared):
    """(status, total variance V^2, source) with the dsp_tone convention (I/Q: sum of the two channel variances)."""
    if declared is not None:
        return STATUS_EVALUATED, _num(declared, "noise_variance_v2", positive=True), "declared by the caller (total variance at the samples)"
    st = record.input_status
    if st.validity_7_3 != "VALID" or st.analog_noise_sigma_v is None:
        return ("NOT_EVALUATED", math.nan, f"Stage 7.3 validity is {st.validity_7_3} ({st.validity_7_3_reason}): sigma^2 + Delta^2/12 is "
                "not a valid noise model here; declare `noise_variance_v2` to get a MODEL value")
    tot = 0.0
    for c in record.channels:
        tot += float(st.analog_noise_sigma_v[c]) ** 2 + record.delta_v[c] ** 2 / 12.0
    return STATUS_EVALUATED, tot, "sigma^2 + Delta^2/12 per channel (Stage 7.3 validity VALID)"


def _crb_range_std(var_total, amplitude, fs, n, iq, slope, f_line, c):
    """c/(2|S|) sqrt(CRB_f) [m] (MODEL): complex exact 6 v / ((2 pi)^2 A^2 T^2 N (N^2 - 1)), real asymptotic 4 x that."""
    if not (math.isfinite(amplitude) and amplitude > 0.0):
        return math.nan, "NOT_EVALUATED", "no positive amplitude estimate"
    t = 1.0 / fs
    crb = 6.0 * var_total / ((2.0 * math.pi) ** 2 * amplitude ** 2 * t * t * n * (n * n - 1.0))
    if not iq:
        edge = min(abs(f_line), fs / 2.0 - abs(f_line))
        if edge < EDGE_GUARD_BINS_CRB * fs / n:
            return math.nan, "NOT_EVALUATED", (f"real tone within {EDGE_GUARD_BINS_CRB:g} bins of 0 or f_s/2: the +/-f lines interact and the "
                                              "closed form is not valid there")
        crb *= 4.0
    return c / (2.0 * abs(slope)) * math.sqrt(crb), STATUS_EVALUATED, "closed form"


# ============================================================================================================== 8.6
def estimate_range(record, ramp, *, window="hann", index_range=None, n_fft=None, interpolation="log", n_targets=1,
                   delay_offset_s=0.0, chain_gain=None, noise_variance_v2=None, allow_nonphysical=False,
                   search_band_hz=None, c_mps=_dr.C0) -> RangeEstimate:
    """Stationary range of ONE target from one ramp of a SampledRecord (module docstring). `ramp`: RampSpec (signed slope, start, T_c,
    tau_max). `window`: 'rectangular' | 'hann' | 'hamming' | 'blackman' (periodic) or an ndarray of the analysis length. `index_range`: (start,
    stop) into the record, inside the settled part, or None for the whole settled part. `n_fft` >= N zero padding (resolution does NOT change).
    `interpolation`: 'log' | 'linear' | 'none'. `n_targets` must be 1. `delay_offset_s` = tau_rx - tau_lo [s] (Stage 5.3: the beat measures the
    TOTAL delay 2R/c + delay_offset), default 0. `chain_gain` = |H(f_b)| [1] of the IF chain at the beat (amplitude back to Stage 5).
    `noise_variance_v2`: total noise variance at the samples [V^2] for the MODEL CRB. `allow_nonphysical`: accept R < 0 (otherwise refused).
    `c_mps`: propagation speed [m/s] of the scene (default the SI c; an educationally scaled scene states its own).
    Refusals (Stage8RangeRefusal.parameter): record, ramp, n_targets, warm_up, index_range, ramp (not covered), window, n_fft, interpolation,
    search_band_hz, delay_offset_s, chain_gain, noise_variance_v2, c_mps, allow_nonphysical (R < 0)."""
    rec = _check_record(record)
    if isinstance(n_targets, bool) or not isinstance(n_targets, (int, np.integer)) or n_targets != 1:
        raise Stage8RangeRefusal("n_targets", f"the 8.6 estimator is a SINGLE-target estimator (n_targets must be 1), got {n_targets!r}; "
                                 "several targets need a detection stage / 8.9 pairing")
    if not isinstance(ramp, RampSpec):
        raise Stage8RangeRefusal("ramp", "must be a RampSpec")
    if not isinstance(allow_nonphysical, (bool, np.bool_)):
        raise Stage8RangeRefusal("allow_nonphysical", "must be a bool")
    dly = _num(delay_offset_s, "delay_offset_s")
    cc = _num(c_mps, "c_mps", positive=True)
    gain = None if chain_gain is None else _num(chain_gain, "chain_gain", positive=True)
    wstat = _warm_up_status(rec)
    aw = _analysis_range(rec, ramp, index_range)
    seg = _analyse(rec, aw.start, aw.stop, window, n_fft, interpolation, 2, search_band_hz)
    sp = seg.spec
    pk = seg.peaks[0]
    other = seg.peaks[1] if len(seg.peaks) > 1 else None
    s = ramp.slope_hz_per_s
    iq = rec.is_iq
    kr = cc / (2.0 * abs(s))                             # m per Hz
    r_raw = float(_range_of_line(pk.raw_freq_hz, s, iq, dly, cc))
    r_hat = float(_range_of_line(pk.freq_hz, s, iq, dly, cc))
    flags = []
    if r_hat < 0.0 and not allow_nonphysical:
        raise Stage8RangeRefusal("allow_nonphysical", f"the peak at {pk.freq_hz:.9g} Hz gives R = {r_hat:.9g} m < 0 for S = {s:.9g} Hz/s"
                                 f"{' (I/Q: the line sits at the sign opposite to the ramp slope: wrong slope sign, conjugated record or a Doppler-dominated beat)' if iq else ''}"
                                 ": refused, never clipped")
    if r_hat < 0.0:
        flags.append("NONPHYSICAL range (R < 0) accepted by allow_nonphysical")
    if pk.interpolation_status != STATUS_EVALUATED:
        flags.append("peak interpolation " + pk.interpolation_status.split(":")[0].strip() + " (raw grid peak used)")
    if seg.outside_max_v > pk.reading_v:
        flags.append(f"a component {20.0 * math.log10(seg.outside_max_v / pk.reading_v):.1f} dB ABOVE the reported peak lies outside the search "
                     "band (the DC / Nyquist guard or `search_band_hz`): a DC offset, leakage or a beat inside the guard; it is not analysed")
    # other component
    if other is None:
        sts = "SINGLE_PEAK: no second local maximum inside the search band"
    elif math.isfinite(seg.psl_db) and other.level_db <= seg.psl_db + SIDELOBE_FLAG_MARGIN_DB:
        sts = (f"SINGLE_PEAK: the second maximum ({other.level_db:.1f} dB at {other.freq_hz:.6g} Hz) is not above the window peak side-lobe "
               f"level ({seg.psl_db:.1f} dB); consistent with one target (a description, not a detection)")
    else:
        sts = (f"OTHER_COMPONENT_PRESENT: a second maximum at {other.freq_hz:.6g} Hz is {other.level_db:.1f} dB re the main peak, above the "
               f"window peak side-lobe level ({seg.psl_db:.1f} dB): a second target, leakage, spur or noise; the strongest peak is reported")
        flags.append("OTHER_COMPONENT_PRESENT")
    # sign
    if iq:
        sgn = (f"I/Q: the sign of f_b is observable (line at IQ_LINE_SIGN * f_b, IQ_LINE_SIGN = {_dr.IQ_LINE_SIGN:+d}); "
               "no I/Q imbalance correction")
    else:
        sgn = ("REAL channel: only |f_b| exists; the sign (and so a negative apparent range, a Doppler larger than the beat, the "
               "image of an I/Q record) is NOT observable")
    # amplitude
    if pk.amplitude_corrected:
        a_stat = "EVALUATED: scalloping corrected at the interpolated offset" + ("" if iq else " (image line at -f ignored)")
        amp = pk.amplitude_v
    else:
        amp = pk.reading_v
        a_stat = ("UNCORRECTED: peak reading (the interpolated offset is unavailable); worst-case straddle loss of this window at h/2 = "
                  f"{scalloping_loss_db(seg.w, 0.5 * seg.h):.3g} dB")
    a5 = amp / gain if gain is not None else math.nan
    if gain is None:
        a_stat += "; Stage 5 amplitude NOT_EVALUATED (no `chain_gain` = |H(f_b)| stated)"
    # CRB
    vstat, var, vsrc = _noise_total_variance(rec, noise_variance_v2)
    if vstat == STATUS_EVALUATED:
        crb_std, cstat, why = _crb_range_std(var, amp, rec.fs, aw.n, iq, s, pk.freq_hz, cc)
        note = (f"MODEL: variance {var:.6g} V^2 ({vsrc}); {why}; hypotheses: {HYPOTHESES['crb']}" if cstat == STATUS_EVALUATED
                else f"{why}; variance source: {vsrc}")
    else:
        crb_std, cstat, note = math.nan, "NOT_EVALUATED", vsrc
    # limits
    try:
        rmax = float(_dr.max_range(rec.fs, s, iq=iq, c=cc).range_m)
    except _LOWER:
        rmax = math.nan
    margin = rec.fs / 2.0 - abs(pk.freq_hz)
    if margin < (seg.guard_bins + 1.0) * rec.fs / aw.n:
        flags.append(f"the peak is within {(seg.guard_bins + 1.0):g} bins of the Nyquist frequency: the beat may be aliased (Stage 7 Nyquist: "
                     f"{rec.input_status.nyquist_status})")
    image = None
    if iq:
        mirror = -pk.freq_hz
        i = int(np.argmin(np.abs(seg.freq - mirror)))
        lo, hi = max(0, i - 1), min(seg.mag.size, i + 2)
        image = 20.0 * math.log10(max(float(np.max(seg.mag[lo:hi])), 1e-300) / pk.reading_v)
    st = rec.input_status
    reasons = tuple(st.reasons_not_certified)
    mainlobe = _win.mainlobe_width_3db_bins(seg.w, 64, refine=True) * kr * rec.fs / aw.n
    if iq:
        img_db = math.nan
        applic = ("METHOD bounds apply to an ideal noise-free STATIONARY single complex tone: the I/Q route has no image line; "
                  "noise, a second component, I/Q imbalance and the beat drift of a moving target are outside them")
    else:
        x_img = 2.0 * pk.freq_hz / (rec.fs / aw.n)               # the image line at -f lies 2 f bins from the peak
        km = _kernel_mag(seg.name, seg.w, np.array([0.0, x_img]))
        img_db = 20.0 * math.log10(max(float(km[1]), 1e-300) / float(km[0]))
        applic = (f"NOT GUARANTEED for this REAL record: the METHOD bounds exclude the image line at -f, which reaches the peak at "
                  f"{img_db:.1f} dB (window kernel |W(2 f)|/|W(0)|); the interpolation error can exceed `interp_bias_bound_m` "
                  "(measured +17 % for a rectangular window); noise and the beat drift of a moving target are also outside them")
        flags.append("real route: METHOD bounds do not include the image line (bound_applicability, image_leakage_db)")
    return RangeEstimate(
        route="iq" if iq else "real", window_name=seg.name, coherent_gain=float(np.sum(seg.w)) / aw.n,
        enbw_bins=aw.n * float(np.sum(seg.w * seg.w)) / float(np.sum(seg.w)) ** 2, analysis=aw, fs_hz=rec.fs, n_fft=sp.n_fft, bin_spacing_hz=rec.fs / aw.n,
        grid_spacing_hz=sp.grid_spacing_hz, slope_hz_per_s=s, delay_offset_s=dly, c_mps=cc, freq_hz=seg.freq, spectrum_v=seg.mag,
        range_axis_m=_ro(_range_of_line(seg.freq, s, iq, dly, cc)), peak=pk, other_peak=other, single_target_status=sts,
        f_hat_hz=pk.freq_hz, range_m=r_hat, range_raw_m=r_raw,
        resolution_cell_m=float(_dr.range_resolution(s, aw.t_obs_s, cc)), grid_cell_m=kr * sp.grid_spacing_hz, mainlobe_3db_m=float(mainlobe),
        raw_peak_bound_m=kr * seg.raw_bound_bins * rec.fs / aw.n,
        interp_bias_bound_m=(kr * seg.bias_bound_bins * rec.fs / aw.n if math.isfinite(seg.bias_bound_bins) else math.nan),
        amplitude_v=float(amp), amplitude_stage5_v=float(a5), amplitude_status=a_stat, chain_gain=gain, range_crb_std_m=crb_std,
        crb_status=cstat, crb_note=note, sign_observable=bool(iq), sign_status=sgn, unambiguous_range_m=rmax, nyquist_margin_hz=float(margin),
        iq_image_db=image, warm_up_status=wstat, input_status=st, input_certified=bool(rec.input_certified), reasons_not_certified=reasons,
        flags=tuple(flags), image_leakage_db=float(img_db), bound_applicability=applic)


# ============================================================================================================== 8.9
@dataclass(frozen=True)
class RampAnalysis:
    """One ramp of the triangle: index range, spectrum arrays, the K peaks (strongest first) and their method bounds."""
    slope_hz_per_s: float
    analysis: AnalysisWindow
    freq_hz: np.ndarray
    spectrum_v: np.ndarray
    peaks: tuple
    window_name: object
    bin_spacing_hz: float
    grid_spacing_hz: float
    interp_bias_bound_hz: float
    raw_peak_bound_hz: float
    peak_sidelobe_level_db: float


@dataclass(frozen=True)
class TriangleResult:
    """Result of `estimate_triangle` (8.9). SYNTHETIC. `candidates` = EVERY pairing (and, for the real route, sign hypothesis) of
    dsp_radar.triangle_pairings; `assignments` = dsp_radar.consistent_assignments; `pairing_status` in UNIQUE_SINGLE_TARGET (one signed
    pair), SIGN_HYPOTHESES (one real pair: H1/H2/H3 listed), AMBIGUOUS, UNIQUE_BY_DECLARED_RULE, NO_CONSISTENT_ASSIGNMENT. `estimate` is the
    unique dsp_radar.TriangleEstimate only for UNIQUE_SINGLE_TARGET. The *_method_bound_* fields propagate the per-ramp METHOD bounds of the
    interpolation (ideal noise-free tones) to R, f_D, v; they do NOT include the model limits (beat drift, range migration) and, for the
    real route, the image line (`bound_applicability`, fix R-04). `estimate.velocity_mps` is the UNCORRECTED value of the plain algebra
    (it carries the factor `migration_factor`, fix R-02); the corrected value is `velocity_migration_corrected_mps`. `estimate.range_m` refers to the
    instant `range_time_s` only up to two first-order MODEL terms (fix R-03, DERIVED): range_carrier_term_m = v (range_time_s - (t_start + T_c))
    (the carrier-dependent Doppler does not cancel in f_down - f_up unless the windows are centred at T_c/2: zero then) and range_speed_term_m =
    -3 (v / c) R (the exact beats carry kappa = (c - v)/(c + v) and tau = 2R/(c + v)); R_est = R(range_time_s) (1 - 3 v / c) + v (range_time_s -
    (t_start + T_c)). v is the migration-corrected velocity; both terms are NaN (NOT_EVALUATED) without one signed pair. They are NOT part of the
    method bounds."""
    route: str
    form: str
    n_targets: int
    up: RampAnalysis
    down: RampAnalysis
    up_hz: tuple
    down_hz: tuple
    wavelength_m: float
    delay_offset_s: float
    c_mps: float
    candidates: tuple
    assignments: object
    pairing_status: str
    estimate: object
    apparent_range_up_m: tuple
    apparent_range_down_m: tuple
    range_time_s: float
    centre_separation_s: float
    migration_status: str
    migration_factor: float
    doppler_migration_corrected_hz: float
    velocity_migration_corrected_mps: float
    range_resolution_m: float
    range_method_bound_m: float
    doppler_method_bound_hz: float
    velocity_method_bound_mps: float
    declared_rule: object
    flags: tuple
    input_status: object
    input_certified: bool
    reasons_not_certified: tuple
    warm_up_status: str
    accuracy_statement: str = ACCURACY_STATEMENT
    hypotheses: MappingProxyType = HYPOTHESES
    kinds: MappingProxyType = KINDS
    units: MappingProxyType = UNITS
    label: str = LABEL
    scope: str = SCOPE
    range_carrier_term_m: float = math.nan
    range_speed_term_m: float = math.nan
    range_terms_status: str = "NOT_EVALUATED"
    bound_applicability: str = ""

    def assignment_candidates(self):
        """Per consistent assignment, the tuple of its PairingCandidate objects."""
        by = {c.index: c for c in self.candidates}
        return tuple(tuple(by[i] for i in a) for a in self.assignments.assignments)

    def summary(self) -> str:
        out = [f"Stage 8.9 triangle [{self.label}] route={self.route} form={self.form} K={self.n_targets} status={self.pairing_status}",
               f"f_up = {self.up_hz} Hz, f_down = {self.down_hz} Hz; {len(self.candidates)} candidate(s), "
               f"{self.assignments.n_assignments} consistent assignment(s)"]
        for c in self.candidates:
            out.append(f"  cand {c.index}: up#{c.i_up} down#{c.j_down} {c.hypothesis}: R = {c.range_m:.6g} m, f_D = {c.doppler_hz:.6g} Hz, "
                       f"v = {c.velocity_mps:.6g} m/s physical={c.physical} declared_ok={c.declared_ok}")
        out.extend("  flag: " + f for f in self.flags)
        out.append(self.accuracy_statement)
        return "\n".join(out)


def _ramp_analysis(seg, aw, slope):
    k = seg.spec
    return RampAnalysis(slope, aw, seg.freq, seg.mag, seg.peaks, seg.name, k.fs_hz / seg.n, k.grid_spacing_hz,
                        (seg.bias_bound_bins * k.fs_hz / seg.n if math.isfinite(seg.bias_bound_bins) else math.nan),
                        seg.raw_bound_bins * k.fs_hz / seg.n, seg.psl_db)


def estimate_triangle(record, spec, *, window="hann", n_targets=1, n_fft=None, interpolation="log", delay_offset_s=0.0,
                      r_max_m=None, v_max_mps=None, allow_nonphysical=False, search_band_hz=None, c_mps=_dr.C0) -> TriangleResult:
    """Range and velocity from one triangle repetition (module docstring, 8.9). I/Q record: signed algebra; real record: magnitude form with
    every sign hypothesis. `n_targets` = K DECLARED (>= 1). `r_max_m` / `v_max_mps`: optional DECLARED bounds; they mark candidates
    `declared_ok` and are the only way a pairing can be called unique. `allow_nonphysical`: for K = 1 accept R < 0.
    Refusals (parameter): record, spec, n_targets (also when fewer than K peaks are found per ramp or K is too large), warm_up, ramp (record
    does not cover a ramp), window, n_fft, interpolation, search_band_hz, delay_offset_s, c_mps (also: the spec was built with a different
    c_mps, fix R-07), r_max_m, v_max_mps, allow_nonphysical (R < 0). `estimate.velocity_mps` is the UNCORRECTED plain-algebra value (factor
    `migration_factor` = 1 - lambda S dt / (2 c), f_0 / f_c for dt = T_c); `velocity_migration_corrected_mps` is the labelled MODEL correction.
    `range_time_s` = mean of the window centres; `estimate.range_m` equals R(range_time_s) only up to range_carrier_term_m and range_speed_term_m
    (TriangleResult docstring): the carrier term is zero only for windows centred at T_c / 2 of their ramps."""
    rec = _check_record(record)
    if not isinstance(spec, TriangleSpec):
        raise Stage8RangeRefusal("spec", "must be a TriangleSpec")
    k = _int(n_targets, "n_targets", 1)
    if k > 8:
        raise Stage8RangeRefusal("n_targets", f"K = {k} > 8: the candidate list grows as K^2 (K! assignments); declare at most 8")
    if not isinstance(allow_nonphysical, (bool, np.bool_)):
        raise Stage8RangeRefusal("allow_nonphysical", "must be a bool")
    dly = _num(delay_offset_s, "delay_offset_s")
    cc = _num(c_mps, "c_mps", positive=True)
    flags = []
    if spec.c_mps is not None and abs(float(spec.c_mps) - cc) > 1e-12 * cc:
        raise Stage8RangeRefusal("c_mps", f"the spec's wavelength was built with c = {float(spec.c_mps)!r} m/s but estimate_triangle got c_mps = {cc!r}: "
                                 "ranges would use one speed and velocities another; build the spec with the same c_mps (triangle_from_chirp(..., c_mps=))")
    if spec.c_mps is None and cc != _dr.C0:
        flags.append(f"c_mps = {cc!r} differs from the SI c but the spec carries no c_mps: the consistency of spec.wavelength_m = {spec.wavelength_m!r} m "
                     "with this c is NOT_EVALUATED (a wavelength computed with the SI c would scale every velocity wrongly)")
    rmax = None if r_max_m is None else _num(r_max_m, "r_max_m", positive=True)
    vmax = None if v_max_mps is None else _num(v_max_mps, "v_max_mps", positive=True)
    wstat = _warm_up_status(rec)
    ru, rd = spec.up(), spec.down()
    awu = _analysis_range(rec, ru, None)
    awd = _analysis_range(rec, rd, None)
    n = min(awu.n, awd.n)
    if n < MIN_SAMPLES:
        raise Stage8RangeRefusal("ramp", f"the common settled length of the two ramps is {n} < {MIN_SAMPLES} samples")
    t = rec.t_s
    awu = AnalysisWindow(awu.start, awu.start + n, n, float(t[awu.start]), float(t[awu.start + n - 1]), n / rec.fs, awu.settled_from_s,
                         awu.settled_until_s, awu.n_settled_available, "default: settled part of the up ramp, first n samples")
    awd = AnalysisWindow(awd.start, awd.start + n, n, float(t[awd.start]), float(t[awd.start + n - 1]), n / rec.fs, awd.settled_from_s,
                         awd.settled_until_s, awd.n_settled_available, "default: settled part of the down ramp, first n samples")
    su = _analyse(rec, awu.start, awu.stop, window, n_fft, interpolation, k, search_band_hz)
    sd = _analyse(rec, awd.start, awd.stop, window, n_fft, interpolation, k, search_band_hz)
    if len(su.peaks) < k or len(sd.peaks) < k:
        raise Stage8RangeRefusal("n_targets", f"K = {k} targets declared but {len(su.peaks)} peak(s) on the up ramp and {len(sd.peaks)} on the "
                                 "down ramp were found: unresolved targets, or fewer targets than declared")
    iq = rec.is_iq
    form = "signed" if iq else "magnitude"
    up_hz = tuple(float(p.freq_hz) for p in su.peaks)
    dn_hz = tuple(float(p.freq_hz) for p in sd.peaks)
    if iq:
        up_in = [f / _dr.IQ_LINE_SIGN for f in up_hz]
        dn_in = [f / _dr.IQ_LINE_SIGN for f in dn_hz]
    else:
        up_in = [abs(f) for f in up_hz]
        dn_in = [abs(f) for f in dn_hz]
    try:
        cands = _dr.triangle_pairings(up_in, dn_in, spec.slope_hz_per_s, spec.wavelength_m, form=form, c=cc, r_max_m=rmax, v_max_mps=vmax)
    except _LOWER as e:
        raise _lift(e) from e
    # declared delay offset: R -> R - c delta / 2 for every candidate (the Doppler does not change)
    shift = cc * dly / 2.0
    if shift != 0.0:
        cands =[dataclasses.replace(c, range_m=c.range_m - shift, physical=bool(c.range_m - shift >= 0.0),
                                     declared_ok=bool(c.range_m - shift >= 0.0 and (rmax is None or c.range_m - shift <= rmax)
                                                      and (vmax is None or abs(c.velocity_mps) <= vmax))) for c in cands]
    rule = None
    if rmax is not None or vmax is not None:
        rule = f"r_max = {rmax} m, v_max = {vmax} m/s (declared by the caller)"
    rep = _dr.consistent_assignments(cands, k, k, declared_rule=rule)
    est = None
    if k == 1 and form == "signed":
        c0 = cands[0]
        if c0.range_m < 0.0 and not allow_nonphysical:
            raise Stage8RangeRefusal("allow_nonphysical", f"the up/down pair gives R = {c0.range_m:.9g} m < 0 (f_up = {up_hz[0]:.9g} Hz, f_down = "
                                     f"{dn_hz[0]:.9g} Hz): refused, never clipped (wrong slope sign, conjugated record or a Doppler larger than the beat)")
        est = _dr.TriangleEstimate(c0.range_m, c0.doppler_hz, c0.velocity_mps, "signed")
        status = "UNIQUE_SINGLE_TARGET"
        if c0.range_m < 0.0:
            flags.append("NONPHYSICAL range (R < 0) accepted by allow_nonphysical")
    elif k == 1:
        status = "SIGN_HYPOTHESES"
        flags.append("real channel: the sign of each beat is NOT observable; H1 (2SR/c > |f_D|) is the usual regime but cannot be verified from "
                     "two magnitudes: every hypothesis is listed")
    else:
        status = "AMBIGUOUS"
        if rep.n_assignments == 0:
            status = "NO_CONSISTENT_ASSIGNMENT"
        elif rep.unique:
            status = "UNIQUE_BY_DECLARED_RULE"
        elif rep.n_assignments == 1:
            flags.append("exactly one assignment survives the physical test R >= 0, but no rule was declared (r_max_m / v_max_mps): not called unique; "
                         "no amplitude or other tie-break is applied")
        else:
            flags.append(f"{rep.n_assignments} consistent assignment(s): up/down pairing is ambiguous (ghost candidates listed); no amplitude "
                         "or other tie-break is applied")
    for tag, sg in (("up", su), ("down", sd)):
        for j, p in enumerate(sg.peaks):
            if p.could_be_sidelobe:
                flags.append(f"{tag} peak #{j} ({p.freq_hz:.6g} Hz, {p.level_db:.1f} dB) is not above the window peak side-lobe level "
                             f"({sg.psl_db:.1f} dB): it could be a side lobe of the strongest peak, not a target")
            if p.interpolation_status != STATUS_EVALUATED:
                flags.append(f"{tag} peak #{j}: interpolation {p.interpolation_status.split(':')[0].strip()} (raw grid peak used)")
    s = spec.slope_hz_per_s
    app_up = tuple(float(_range_of_line(f, +s, iq, dly, cc)) for f in up_hz)
    app_dn = tuple(float(_range_of_line(f, -s, iq, dly, cc)) for f in dn_hz)
    use_interp = interpolation != "none"
    bu = (su.bias_bound_bins if use_interp else su.raw_bound_bins) * rec.fs / n
    bd = (sd.bias_bound_bins if use_interp else sd.raw_bound_bins) * rec.fs / n
    if not (math.isfinite(bu) and math.isfinite(bd)):
        bu, bd = su.raw_bound_bins * rec.fs / n, sd.raw_bound_bins * rec.fs / n
    tcu, tcd = float(np.mean(t[awu.start:awu.stop])), float(np.mean(t[awd.start:awd.stop]))
    dts = tcd - tcu
    fac, fd_c, v_c = math.nan, math.nan, math.nan
    if est is None:
        mstat = "NOT_EVALUATED: the migration correction needs ONE signed up/down pair (K = 1, I/Q record)"
    else:
        fac = 1.0 - spec.wavelength_m * s * dts / (2.0 * cc)
        if fac > 0.0:
            fd_c = est.doppler_hz / fac
            v_c = float(_dr.velocity_from_doppler(fd_c, spec.wavelength_m))
            mstat = ("EVALUATED (MODEL, first order): f_D,est = f_D (1 - lambda S dt / (2 c)) because the two ramps see the target at ranges "
                     "v dt apart; the range refers to the instant range_time_s")
        else:
            mstat = "NOT_EVALUATED: 1 - lambda S dt/(2c) <= 0 (the model is outside its domain)"
    rt_s = 0.5 * (tcu + tcd)
    if est is not None and math.isfinite(v_c):
        t_apex = spec.t_start_s + spec.t_c_s
        r_carrier = v_c * (rt_s - t_apex)
        r_speed = -3.0 * v_c / cc * est.range_m
        rstat = ("EVALUATED (MODEL, first order in v/c, DERIVED): R_est = R(range_time_s) (1 - 3 v/c) + v (range_time_s - (t_start + T_c)); v = the "
                 "migration-corrected velocity")
    else:
        r_carrier = r_speed = math.nan
        rstat = "NOT_EVALUATED: the range terms need ONE signed up/down pair and an evaluated migration correction"
    if iq:
        applic = ("METHOD bounds apply to ideal noise-free STATIONARY single tones without image: the beat drift of a moving target "
                  "(2 S v T / c over a window), the range terms of `range_carrier_term_m` / `range_speed_term_m` and the Doppler factor "
                  "`migration_factor` are outside them")
    else:
        applic = ("NOT GUARANTEED for the REAL route: the METHOD bounds exclude the image line at -f of each ramp (it can make the interpolation "
                  "error exceed `interp_bias_bound_m`), the beat drift of a moving target, the range terms and the Doppler factor `migration_factor`")
        flags.append("real route: METHOD bounds do not include the image line (bound_applicability)")
    st = rec.input_status
    return TriangleResult(
        route="iq" if iq else "real", form=form, n_targets=k, up=_ramp_analysis(su, awu, +s), down=_ramp_analysis(sd, awd, -s), up_hz=up_hz,
        down_hz=dn_hz, wavelength_m=spec.wavelength_m, delay_offset_s=dly, c_mps=cc, candidates=tuple(cands), assignments=rep, pairing_status=status,
        estimate=est, apparent_range_up_m=app_up, apparent_range_down_m=app_dn, range_time_s=0.5 * (tcu + tcd), centre_separation_s=dts,
        migration_status=mstat, migration_factor=fac, doppler_migration_corrected_hz=fd_c, velocity_migration_corrected_mps=v_c,
        range_resolution_m=float(_dr.range_resolution(s, n / rec.fs, cc)), range_method_bound_m=cc * (bu + bd) / (4.0 * s),
        doppler_method_bound_hz=0.5 * (bu + bd), velocity_method_bound_mps=spec.wavelength_m * 0.25 * (bu + bd), declared_rule=rule,
        flags=tuple(flags), input_status=st, input_certified=bool(rec.input_certified), reasons_not_certified=tuple(st.reasons_not_certified),
        warm_up_status=wstat, range_carrier_term_m=float(r_carrier), range_speed_term_m=float(r_speed), range_terms_status=rstat,
        bound_applicability=applic)
