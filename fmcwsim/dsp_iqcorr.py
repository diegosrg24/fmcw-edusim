"""Stage 8 extension E8b-2 - I/Q imbalance and DC-offset ESTIMATION and CORRECTION from the DIGITALIZED record. SYNTHETIC.

Notes: build_ext/E8b/IMPLEMENTATION_NOTES.md. Consumes ONLY a `dsp_record.SampledRecord` (an I/Q pair z = level_i + j level_q).
It never receives the configured `iq.IQConfig`, the true z0 or any ground truth (the tests compare AFTER the estimate).

MODEL (Stage 5.2, fmcwsim/iq.py, read-only reference). z = a z0 + b conj(z0) + c with
    a = [1 + (1 + eps) e^{-j phi}] / 2,  b = [1 - (1 + eps) e^{+j phi}] / 2,  c = gamma + j kappa,
i.e. I = x, Q = k Im(z0 e^{-j phi}) = k (y cos phi - x sin phi), k = 1 + eps, z0 = x + j y. The I branch is the gain and phase
reference. |a|^2 - |b|^2 = k cos(phi) > 0 for |phi| < pi/2. ISR = |b|^2/|a|^2 and IRR_dB = -ISR_dB are taken from
`iq.image_ratio` (pure function; not re-implemented).

TWO ESTIMATORS (both ESTIMATES, both conditional on a DECLARED hypothesis; the hypothesis is NOT verifiable from one record).
 (1) second-order statistics (circularity / improperness), `estimate_imbalance_sos`. For a PROPER true signal
     (E[z0^2] = 0: equal power in x and y, uncorrelated: e.g. any set of lines with no mirror pair at +f / -f, one tone
     included) the weighted central moments of I and Q give, EXACT relations (DERIVED in-project):
         Var(I) = P/2, Var(Q) = k^2 P/2, Cov(I, Q) = -k sin(phi) P/2
         =>  k = sqrt(Var Q / Var I),  rho = Cov / sqrt(Var I Var Q) = -sin(phi),  phi = -asin(rho).
     The improperness coefficient E[z^2]/E|z|^2 = 2 a b / (|a|^2 + |b|^2) (zero-mean z0 proper) is reported as an indicator.
 (2) single-tone image line, `estimate_imbalance_image_line`. For a dominant line z0 = A e^{j(2 pi f n / f_s + theta)} the
     windowed DTFT at +f and -f gives X(+f) = a A e^{j theta} W(0) and X(-f) = b A e^{-j theta} W(0) (W: window DTFT, real
     symmetric window), hence  rho_img = X(-f) / conj(X(+f)) = b / conj(a)  independent of A, theta AND of a common error
     of the frequency estimate (DERIVED), and  u = k e^{j phi} = (1 - rho_img) / (1 + rho_img). |a| > |b| <=> |rho_img| < 1.
 Both coincide for a single tone and are cross-checks of each other; they differ when the hypothesis fails.

IDENTIFIABILITY (reported in every result, `Identifiability`: yes / no / conditional + reason + condition + declared):
  * real record (no Q): NOT identifiable, REFUSED. A real tone / DC through the model gives Q proportional to I (|rho| = 1): a
    phase error of +-pi/2 is indistinguishable from it: REFUSED when |rho| >= sin(max_phase_error_rad) (declared threshold).
  * proper signal: gain and phase CONDITIONALLY identifiable, the condition being the declared hypothesis.
  * single complex tone at +f: the image at -f is indistinguishable from a REAL target at -f unless the spectrum is known to
    be one-sided; the estimators REFUSE unless that is declared (`assume_proper` / `assume_one_sided`). Two lines at +-f with a
    mirror pair are consistent with a perfect quadrature (improper z0): the estimate is then WRONG and no data test detects it.
  * short arc: the dominant line must sweep >= `min_phase_arc_rad` (default pi, DECLARED; build_ext/lit_b: the ellipse fit of a short arc
    is ill-conditioned) AND lie outside the DC main lobe of the weights (|f| T_obs >= the main-lobe edge of the window, 2 bins for Hann,
    which is the binding rule: arc >= 4 pi): otherwise 'no' (`short_arc`), REFUSED. The arc reported is that of the DETECTED line.
  * DC offset c: not separable from a zero-beat target (or any line within 1/T_obs of 0 Hz): evaluated only when
    `assume_no_zero_beat=True` is declared, otherwise NOT_EVALUATED (NaN).

UNCERTAINTY (kinds): each estimate carries `*_bound_quantization` (RIGOROUS given |e| <= Delta/2: the weighted std is a
seminorm, so the unquantized std lies within Delta/2 of the quantized one, and |Cov(I,Q) - Cov_q| <= s_I D_Q/2 + s_Q D_I/2 +
D_I D_Q/4; the interval of k and rho is evaluated on the corners of that box, exact for a function monotone in each variable) and
`*_bound_leakage` (finite-record leakage of ONE dominant line, from the exact window DTFT at 2 f_hat +- 0.5 bin; valid only for a
single dominant line: `leakage_status` NOT_EVALUATED otherwise). The OFFSET bound `offset_bound_v` = hypot(Delta_I, Delta_Q)/2 +
A|a|_ub (1 + |b/a|) wr1: the leakage of the line into the weighted mean uses an UPPER bound of the line amplitude A|a|, because the
amplitude measured on the mean-removed record under-estimates it (the mean takes a part of the line away, 1 - |W(f)/W(0)|^2; before
the fix pass the offset bound could be exceeded by lines within ~4 bins of DC with a rectangular window); the derivation is in
`_amplitude_upper_bound` and rests on the 0.25-bin line-frequency allowance and on the 21-point maxima of the window DTFT. The total is NaN (UNKNOWN) when a part is not evaluated,
when the record has saturated samples, or when Delta is unknown (plain arrays). No certified accuracy bound beyond these is
claimed; a statistical (MODEL) value is not used.

CORRECTION (`correct_imbalance`): z0_hat = [conj(a_hat) (z - c_hat) - b_hat conj(z - c_hat)] / (|a_hat|^2 - |b_hat|^2)
(widely linear, EXACT inverse of the model) or the equivalent Gram-Schmidt form x = I', y = (Q'/k_hat + x sin phi_hat)/cos phi_hat.
Exact relation: the residual image after correcting with (k_hat, phi_hat) a signal with true (k, phi) is a'= (1 + q + j p)/2, b' =
(1 - q + j p)/2 with p = tan(phi_hat) - k sin(phi) / (k_hat cos(phi_hat)), q = k cos(phi) / (k_hat cos(phi_hat))
(`residual_image_ratio`). The corrected record carries the input_status of the record; its levels are NOT codes * Delta any more.

CLASSIFICATION. exact relation: model algebra above; model approximation: constant, frequency-independent imbalance (as Stage
5.2), proper true signal; numerical discretization: weighted sums, golden-section refinement of the line frequency (error ~
eps-level, cancels in rho_img); educational simplification: no noise model, no ADC nonideality beyond the ideal Stage 7 quantizer.
Everything is SYNTHETIC; no hardware claim; laboratory imbalance is UNKNOWN.

LITERATURE. Richards (2nd ed.) Section 3 Fig. 3.18 and (3.34)-(3.52): the imbalance model of Stage 5.2 only (the correction
equations (3.43)-(3.52) are NOT used or copied: the correction here is DERIVED in-project and tested against the model).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import dsp_record as _rec
from . import dsp_spectrum as _sp
from . import dsp_window as _win
from . import iq as _iq

LABEL = "SYNTHETIC"
MIN_SAMPLES = 16
MIN_PHASE_ARC_RAD = math.pi             # DECLARED threshold: the dominant line must sweep >= pi of phase over the record (lit_b: arc < pi)
LEAK_BINS = 0.5                         # allowance on 2 f_hat (and f_hat): the line-frequency error is <= 0.25 bin
SINGLE_LINE_FRACTION = 0.90             # DECLARED threshold: power within +-3 bins of the dominant line / total AC power
LINE_HALF_WIDTH_BINS = 3.0
METHODS = ("second_order_statistics", "image_line")
CORRECTION_METHODS = ("widely_linear", "gram_schmidt")
WINDOWS = _win.WINDOW_NAMES

SCOPE = ("Stage 8 extension E8b-2: estimation of I/Q gain error, phase error and DC offsets from the digitalized I/Q record "
         "(second-order statistics, single-tone image line) and widely-linear / Gram-Schmidt correction; model of Stage 5.2; "
         "no noise model, no calibration against a reference signal, no frequency-dependent imbalance")
VALIDITY_NOTE = ("ESTIMATES conditional on the declared hypothesis (proper / one-sided true signal); the hypothesis cannot be "
                 "verified from the record. Bounds: quantization part rigorous for |e| <= Delta/2 (no saturation), leakage part "
                 "for ONE dominant line; NaN = UNKNOWN. Not a calibration of any laboratory device (imbalance UNKNOWN).")
UNITS = MappingProxyType({
    "gain_error": "1 (eps: Q-branch gain 1 + eps relative to I)", "gain_mismatch_db": "dB (20 log10(1+eps))",
    "phase_error_rad": "rad (phi_e)", "offset_i_v": "V (gamma)", "offset_q_v": "V (kappa)",
    "image_to_signal_ratio": "1 (|b|^2/|a|^2)", "image_to_signal_ratio_db": "dB", "image_rejection_ratio_db": "dB",
    "coefficient_a": "1 (complex)", "coefficient_b": "1 (complex)", "improperness_coefficient": "1 (complex, |.| <= 1)",
    "correlation_iq": "1 (rho = -sin(phi) for a proper signal)", "dominant_line_hz": "Hz (signed)",
    "single_line_fraction": "1", "gain_error_bound": "1", "phase_error_bound_rad": "rad", "offset_bound_v": "V",
    "residual_image_to_signal_ratio": "1", "residual_image_to_signal_ratio_db": "dB"})
KINDS = MappingProxyType({
    "gain_error": "estimate", "phase_error_rad": "estimate", "offset_i_v": "estimate", "offset_q_v": "estimate",
    "gain_mismatch_db": "estimate", "image_to_signal_ratio": "estimate", "image_to_signal_ratio_db": "estimate",
    "image_rejection_ratio_db": "estimate", "coefficient_a": "estimate", "coefficient_b": "estimate",
    "improperness_coefficient": "indicator", "correlation_iq": "estimate", "dominant_line_hz": "estimate",
    "single_line_fraction": "indicator", "gain_error_bound": "bound", "phase_error_bound_rad": "bound",
    "offset_bound_v": "bound", "residual_image_to_signal_ratio": "bound", "residual_image_to_signal_ratio_db": "bound",
    "identifiability": "indicator"})
CONVENTIONS = MappingProxyType({
    "model": "z = a z0 + b conj(z0) + c; I = x (reference), Q = k Im(z0 e^{-j phi}); iq.py (Stage 5.2)",
    "sos": "k = sqrt(Var Q / Var I), rho = Cov(I,Q)/sqrt(Var I Var Q) = -sin(phi), weighted central moments (window weights)",
    "image_line": "rho_img = X(-f)/conj(X(+f)) = b/conj(a); u = (1 - rho_img)/(1 + rho_img) = k e^{j phi}",
    "line_sign": "the dominant line is at f_hat (either sign); its image at -f_hat; |a| > |b| selects the stronger as the signal",
    "correction": "z0_hat = [conj(a_hat)(z - c_hat) - b_hat conj(z - c_hat)] / (|a_hat|^2 - |b_hat|^2); I is the reference",
    "bounds": "quantization: rigorous (|e| <= Delta/2, no saturation); leakage: single dominant line; NaN = UNKNOWN"})


class IqCorrRefusal(ValueError):
    """A case dsp_iqcorr does not support or an invalid parameter. `parameter` names the offending parameter."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


@dataclass(frozen=True)
class Identifiability:
    """status 'yes' / 'no' / 'conditional'; `condition` is what must hold for 'conditional'; `declared` says whether the caller
    declared that condition (then the estimate is identifiable UNDER the declared hypothesis, which is not verified)."""
    parameter: str
    status: str
    reason: str
    condition: str = ""
    declared: bool = False


@dataclass(frozen=True)
class IdentifiabilityReport:
    """Data-based identifiability summary of an I/Q record (no hypothesis declared yet). verdict: 'NOT_IDENTIFIABLE' or
    'CONDITIONAL'. correlation_iq / improperness_coefficient are weighted sample statistics (indicators)."""
    verdict: str
    items: tuple
    is_iq: bool
    n: int
    correlation_iq: float
    improperness_coefficient: complex
    dominant_line_hz: float
    single_line_fraction: float
    line_structure: str
    max_phase_error_rad: float
    phase_arc_rad: float = math.nan
    label: str = LABEL


@dataclass(frozen=True)
class IqImbalanceEstimate:
    """Estimate of (eps, phi_e, gamma, kappa) from a digitalized record. Offsets are NaN with offset_status NOT_EVALUATED unless
    `assume_no_zero_beat` was declared. *_bound_total is NaN when UNKNOWN (see `bound_status`). SYNTHETIC."""
    method: str
    window: str
    gain_error: float
    phase_error_rad: float
    gain_mismatch_db: float
    offset_i_v: float
    offset_q_v: float
    offset_status: str
    coefficient_a: complex
    coefficient_b: complex
    image_to_signal_ratio: float
    image_to_signal_ratio_db: float
    image_rejection_ratio_db: float
    correlation_iq: float
    improperness_coefficient: complex
    dominant_line_hz: float
    single_line_fraction: float
    line_structure: str
    gain_error_bound_quantization: float
    phase_error_bound_quantization_rad: float
    gain_error_bound_leakage: float
    phase_error_bound_leakage_rad: float
    gain_error_bound: float
    phase_error_bound_rad: float
    offset_bound_v: float
    bound_status: str
    leakage_status: str
    line_consistency: object
    identifiability: tuple
    hypotheses: tuple
    n_samples: int
    fs_hz: float
    input_status: object
    input_certified: bool
    reasons_not_certified: tuple
    kinds: MappingProxyType = KINDS
    units: MappingProxyType = UNITS
    conventions: MappingProxyType = CONVENTIONS
    validity_note: str = VALIDITY_NOTE
    scope: str = SCOPE
    label: str = LABEL


@dataclass(frozen=True)
class IqCorrectionResult:
    """Corrected record (a `SampledRecord` with the SAME input_status, t_s, fs and flags; its samples are NOT codes * Delta) and
    what was applied. residual_isr_bound / _db: worst case of `residual_image_ratio` on a 3 x 3 grid of the estimate's
    uncertainty box (NaN when the bounds are UNKNOWN). SYNTHETIC."""
    corrected: object
    method: str
    estimate: IqImbalanceEstimate
    applied_gain_phase: bool
    applied_offset: bool
    no_op: bool
    reason: str
    coefficient_a: complex
    coefficient_b: complex
    offset_removed_v: complex
    residual_isr_bound: float
    residual_isr_bound_db: float
    input_status: object
    input_certified: bool
    reasons_not_certified: tuple
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    validity_note: str = VALIDITY_NOTE
    scope: str = SCOPE
    label: str = LABEL


# ------------------------------------------------------------------------------------------------------------ helpers
def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _bool(x, name):
    if x is None:
        return None
    if not isinstance(x, (bool, np.bool_)):
        raise IqCorrRefusal(name, f"must be a bool or None, got {x!r}")
    return bool(x)


def _real(x, name, *, positive=False):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise IqCorrRefusal(name, f"must be a finite real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v) or (positive and not v > 0.0):
        raise IqCorrRefusal(name, f"must be finite{' and > 0' if positive else ''}, got {x!r}")
    return v


def _check_record(record):
    if not isinstance(record, _rec.SampledRecord):
        raise IqCorrRefusal("record", "must be a dsp_record.SampledRecord (a digitalized record; no ground truth is accepted)")
    return record


def _weights(window, n):
    if window not in WINDOWS:
        raise IqCorrRefusal("window", f"must be one of {WINDOWS}, got {window!r}")
    if n < _win.MIN_WINDOW_LENGTH:
        raise IqCorrRefusal("record", f"N = {n} < {_win.MIN_WINDOW_LENGTH}")
    return np.asarray(_win.make_window(window, n), dtype=float)


def _wstats(z, w):
    """Weighted mean (complex) and central second moments (Var I, Var Q, Cov) of z = I + jQ."""
    sw = float(np.sum(w))
    m = complex(np.sum(w * z) / sw)
    xi, xq = z.real - m.real, z.imag - m.imag
    vi = float(np.sum(w * xi * xi) / sw)
    vq = float(np.sum(w * xq * xq) / sw)
    cv = float(np.sum(w * xi * xq) / sw)
    zc = z - m
    s2 = complex(np.sum(w * zc * zc) / sw)
    p = float(np.sum(w * np.abs(zc) ** 2) / sw)
    return m, vi, vq, cv, s2, p, sw


def _wrel(w, y_bins, half_width):
    """max over |d| <= half_width of |W(y + d)| / W(0) (exact window DTFT, 21 points; W(0) = sum(w))."""
    ys = y_bins + np.linspace(-half_width, half_width, 21)
    return float(np.max(np.abs(_win.window_dtft(w, ys))) / float(np.sum(w)))


def _line_analysis(zc, w, fs):
    """Dominant spectral line of the weighted, mean-removed record: (f_hat [Hz], fraction of the AC power within +-3 bins of
    f_hat or of its image partner -f_hat: a single tone with imbalance is 'one line' in this sense)."""
    n = zc.size
    zw = zc * w
    m = 8 * n
    x = _sp.fft(zw, m)
    p = np.abs(x) ** 2
    k = int(np.argmax(p))
    ks = k if k <= m // 2 else k - m
    f_grid = ks * fs / m
    lo, hi = f_grid - fs / m, f_grid + fs / m
    g = (math.sqrt(5.0) - 1.0) / 2.0

    def mag(f):
        return float(abs(_sp.dtft_direct(zw, np.array([f]), fs)[0]))
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = mag(c), mag(d)
    for _ in range(40):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = mag(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = mag(d)
    f_hat = 0.5 * (a + b)
    # fraction of power within +-LINE_HALF_WIDTH_BINS bins of f_hat on the padded grid (circular distance)
    freqs = np.arange(m) * fs / m
    df = np.abs(((freqs - f_hat) + fs / 2.0) % fs - fs / 2.0)
    dfm = np.abs(((freqs + f_hat) + fs / 2.0) % fs - fs / 2.0)                 # the image partner at -f_hat belongs to the single-tone model
    frac = float(np.sum(p[(df <= LINE_HALF_WIDTH_BINS * fs / n) | (dfm <= LINE_HALF_WIDTH_BINS * fs / n)]) / np.sum(p))
    return f_hat, frac


def _delta(record):
    """(Delta_I, Delta_Q, status) of the quantizers; NaN and a reason when unknown or when saturation voids |e| <= Delta/2."""
    di, dq = record.delta_v.get("i"), record.delta_v.get("q")
    if di is None or dq is None:
        return math.nan, math.nan, "Delta UNKNOWN (plain arrays): the quantization bound is not evaluated"
    sat = False
    for c in ("i", "q"):
        s = record.saturated.get(c)
        if s is not None and np.any(s):
            sat = True
    if sat:
        return math.nan, math.nan, "saturated samples: |e| <= Delta/2 is not guaranteed; the quantization bound is not evaluated"
    return float(di), float(dq), "evaluated"


def _is_iq_report(record):
    return bool(record.is_iq) and np.iscomplexobj(record.samples)


# ------------------------------------------------------------------------------------------------ identifiability report
def assess_identifiability(record, *, max_phase_error_rad: float = 1.0, window: str = "hann",
                           min_phase_arc_rad: float = MIN_PHASE_ARC_RAD) -> IdentifiabilityReport:
    """Data-based identifiability of (eps, phi_e, gamma, kappa) for a record BEFORE any hypothesis is declared (DERIVED rules in
    the module docstring). Never raises for a real record or a degenerate record: it reports 'no'. `max_phase_error_rad`
    (DECLARED threshold, default 1 rad) is the largest |phi_e| the model is allowed to attribute to the data: |rho_IQ| >=
    sin(max) means I and Q are (anti)correlated to the point that a real tone / DC cannot be told from a phase error.
    `min_phase_arc_rad` (DECLARED threshold, default pi): the dominant line must sweep at least this phase, 2 pi |f| T_obs, over the
    record: a short arc of the (I, Q) ellipse does not determine gain, phase and offset (ellipse-fit conditioning, build_ext/lit_b)."""
    rec = _check_record(record)
    arc_min = _real(min_phase_arc_rad, "min_phase_arc_rad", positive=True)
    mp = _real(max_phase_error_rad, "max_phase_error_rad", positive=True)
    if not mp < math.pi / 2:
        raise IqCorrRefusal("max_phase_error_rad", "must be < pi/2 (the model domain)")
    n = int(rec.N)
    if not _is_iq_report(rec):
        why = ("real record: there is no Q channel; I = x only, so gain / phase imbalance (a z0 + b conj(z0) with a real z) "
               "and the image line are not observable (a real signal is its own mirror image)")
        items = tuple(Identifiability(p, "no", why) for p in ("gain_error", "phase_error", "dc_offset"))
        return IdentifiabilityReport("NOT_IDENTIFIABLE", items, False, n, math.nan, complex(math.nan), math.nan, math.nan,
                                     "real", mp)
    if n < MIN_SAMPLES:
        raise IqCorrRefusal("record", f"N = {n} < {MIN_SAMPLES}")
    w = _weights(window, n)
    z = np.asarray(rec.samples, dtype=complex)
    m, vi, vq, cv, s2, p, _ = _wstats(z, w)
    if not (vi > 0.0 and vq > 0.0):
        why = "no AC content in I or Q (constant channel): only a DC level is present; the imbalance is not observable"
        items = tuple(Identifiability(q, "no", why) for q in ("gain_error", "phase_error", "dc_offset"))
        return IdentifiabilityReport("NOT_IDENTIFIABLE", items, True, n, math.nan, complex(math.nan), math.nan, math.nan,
                                     "dc_only", mp)
    rho = cv / math.sqrt(vi * vq)
    imp = s2 / p
    f_hat, frac = _line_analysis(z - m, w, rec.fs)
    structure = "single_line" if frac >= SINGLE_LINE_FRACTION else "multi_line"
    arc = 2.0 * math.pi * abs(f_hat) * rec.T_obs
    guard = float(_win.mainlobe_edge_bins(w)) if window != "rectangular" else 1.0       # DC main lobe of the window, in bins of 1/T_obs
    if arc < arc_min or abs(f_hat) * rec.T_obs < guard:
        why = (f"phase arc of the dominant line 2 pi |f| T_obs = {arc:.4g} rad (|f| T_obs = {arc / (2 * math.pi):.3g} bins; need >= "
               f"{arc_min:.4g} rad AND >= {guard:g} bins, the DC main lobe of the {window} window): the (I, Q) trace covers a short arc of "
               "its ellipse, or the line cannot be separated from the offset by the weights; gain, phase and offset are not determined "
               "(declared threshold; DC and very slow lines included)")
        items = tuple(Identifiability(q, "no", why) for q in ("gain_error", "phase_error", "dc_offset"))
        return IdentifiabilityReport("NOT_IDENTIFIABLE", items, True, n, rho, imp, f_hat, frac, "short_arc", mp, arc)
    if abs(rho) >= math.sin(mp):
        why = (f"|rho_IQ| = {abs(rho):.6g} >= sin({mp:g} rad): I and Q are (anti)correlated to rounding, which is what a REAL "
               "tone or DC gives through the model; an extreme phase error cannot be told from it (declared threshold)")
        items = tuple(Identifiability(q, "no", why) for q in ("gain_error", "phase_error", "dc_offset"))
        return IdentifiabilityReport("NOT_IDENTIFIABLE", items, True, n, rho, imp, f_hat, frac, "degenerate_real_like", mp, arc)
    cond = ("the TRUE complex signal z0 is proper (equal power in x and y, uncorrelated): no mirror pair of lines at +f / -f, "
            "spectrum one-sided or circular")
    extra = (" Single dominant line: its image at -f_b is indistinguishable from a REAL target at -f_b unless the spectrum is "
             "known to be one-sided." if structure == "single_line" else
             " Several lines: a consistency check across lines can reveal some violations, not a mirror pair (+f, -f).")
    items = (Identifiability("gain_error", "conditional", "identifiable from the improper part of z for a proper z0." + extra,
                             cond),
             Identifiability("phase_error", "conditional", "identifiable from the improper part of z for a proper z0." + extra,
                             cond),
             Identifiability("dc_offset", "conditional", "the offset c is a line at 0 Hz: not separable from a target with "
                             "f_b = 0 (or |f_b| < 1/T_obs, same DFT bin)", "no zero-beat (|f_b| < 1/T_obs) target in the scene"))
    return IdentifiabilityReport("CONDITIONAL", items, True, n, rho, imp, f_hat, frac, structure, mp, arc)


# --------------------------------------------------------------------------------------------------- shared preparation
def _common(record, window, max_phase_error_rad, assume_no_zero_beat, min_phase_arc_rad):
    rec = _check_record(record)
    nz = _bool(assume_no_zero_beat, "assume_no_zero_beat")
    rep = assess_identifiability(rec, max_phase_error_rad=max_phase_error_rad, window=window, min_phase_arc_rad=min_phase_arc_rad)
    if rep.verdict == "NOT_IDENTIFIABLE":
        raise IqCorrRefusal("record", "imbalance NOT identifiable from this record: " + rep.items[0].reason)
    return rec, rep, bool(nz)


def _identifiability_items(rep, declared_hyp, nz):
    out = []
    for it in rep.items:
        if it.parameter in ("gain_error", "phase_error"):
            out.append(dataclasses.replace(it, declared=bool(declared_hyp)))
        else:
            out.append(dataclasses.replace(it, declared=bool(nz)))
    return tuple(out)


def _bounds_from_box(k_lo, k_hi, rho_lo, rho_hi, k_hat, phi_hat):
    """Half-widths of (eps, phi) from the interval of k and rho (phi = -asin(rho)); inf if the interval leaves (-1, 1)."""
    e_b = max(abs(k_lo - k_hat), abs(k_hi - k_hat))
    if rho_lo <= -1.0 or rho_hi >= 1.0:
        return e_b, math.inf
    p1, p2 = -math.asin(rho_lo), -math.asin(rho_hi)
    return e_b, max(abs(p1 - phi_hat), abs(p2 - phi_hat))


def _quant_box_sos(si, sq, cv, di, dq):
    """Corner evaluation of k = sQ/sI and rho = C/(sI sQ) over sI in [si - di/2, si + di/2], sQ likewise, C within the cross
    bound. Returns (k_lo, k_hi, rho_lo, rho_hi) or None when a std interval reaches 0."""
    if not (si - di / 2.0 > 0.0 and sq - dq / 2.0 > 0.0):
        return None
    dev = si * dq / 2.0 + sq * di / 2.0 + di * dq / 4.0
    ks, rs = [], []
    for s1 in (si - di / 2.0, si + di / 2.0):
        for s2 in (sq - dq / 2.0, sq + dq / 2.0):
            for c in (cv - dev, cv + dev):
                ks.append(s2 / s1)
                rs.append(c / (s1 * s2))
    return min(ks), max(ks), min(rs), max(rs)


def _leak_factor(eps_l):
    """r = sqrt((1+e)/(1-e)) and D = (r - 1) + e/(1-e): k_true in k_u [1/r, r], |rho_u - rho_true| <= D (DERIVED, |rho| <= 1)."""
    if not 0.0 <= eps_l < 1.0:
        return math.inf, math.inf
    r = math.sqrt((1.0 + eps_l) / (1.0 - eps_l))
    return r, (r - 1.0) + eps_l / (1.0 - eps_l)


def _wmain(w, half_width):
    """min over |d| <= half_width of |W(d)| / W(0) (exact window DTFT, 21 points; the main lobe is monotone, so the minimum is at the
    edge d = half_width)."""
    ds = np.linspace(-half_width, half_width, 21)
    return float(np.min(np.abs(_win.window_dtft(w, ds))) / float(np.sum(w)))


def _amplitude_upper_bound(kind, stat, rho_abs, wr1, wr2, mu, q_b):
    """Upper bound of A |a| (amplitude of the dominant line of the signal part of z) from what the MEAN-REMOVED record measures (DERIVED,
    the measured amplitude UNDER-estimates the true one because the weighted mean takes a part of the line away: 1 - |W(f)/W(0)|^2).
    With s = a z0 + b conj(z0) (the signal part), m_s = weighted mean of s, |m_s| <= A|a| (1 + rho) wr1, rho = |b/a|, wr1 =
    max |W/W(0)| over f_hat +- 0.5 bin, wr2 the same over 2 f_hat +- 0.5 bin, mu = min |W/W(0)| over +-0.25 bin (the line-frequency
    error), q_b = hypot(Delta_I, Delta_Q) / 2 (every error sample, hence every weighted mean or line value of the errors, is <= q_b):
      'image': x = |X(f_hat)| / W(0) of the mean-removed quantized record satisfies  x >= A|a| [mu - rho wr2 - (1 + rho) wr1^2]
               - q_b (1 + wr1)   =>  A|a| <= (x + q_b (1 + wr1)) / [...]
      'sos'  : stat = p (weighted power about the weighted mean; the offset cancels) satisfies, with the weighted std a seminorm,
               sqrt(p) + q_b >= sqrt(p_s) and p_s >= A^2 |a|^2 [1 + rho^2 - 2 rho wr2 - (1 + rho)^2 wr1^2]
               =>  A|a| <= (sqrt(p) + q_b) / sqrt([...]).
    NaN when the bracket is not positive (UNKNOWN). The rho of the estimate is used as is (second-order effect, covered by the scans of
    the tests); the 21-point maxima over the +-0.5 bin allowances are grid evaluations of a smooth function."""
    if kind == "image":
        d = mu - rho_abs * wr2 - (1.0 + rho_abs) * wr1 * wr1
        return (stat + q_b * (1.0 + wr1)) / d if d > 0.0 else math.nan
    d = 1.0 + rho_abs * rho_abs - 2.0 * rho_abs * wr2 - (1.0 + rho_abs) ** 2 * wr1 * wr1
    return (math.sqrt(max(stat, 0.0)) + q_b) / math.sqrt(d) if d > 0.0 else math.nan


def _offsets(rec, z, w, m, nz, f_hat, frac, kind, stat, rho_abs):
    """(gamma, kappa, bound, status). Offset = weighted mean of z (valid for a zero-mean true signal: a line at 0 Hz is
    not separable from c). bound = quantization (|mean error| <= hypot(Delta_I, Delta_Q) / 2: each error sample has |e_I| <= Delta_I / 2,
    |e_Q| <= Delta_Q / 2 and the weights sum to 1) + RIGOROUS leakage of the ONE dominant line, A |a| (1 + rho) wr1 with the amplitude
    A|a| bounded ABOVE by `_amplitude_upper_bound` (kind 'image' with stat = |X(f_hat)| / W(0), kind 'sos' with stat = p); NaN if
    UNKNOWN (Delta unknown, saturation, several lines, or a non-positive bracket)."""
    if not nz:
        return math.nan, math.nan, math.nan, ("NOT_EVALUATED: a DC offset is not separable from a zero-beat target; declare "
                                              "assume_no_zero_beat=True to evaluate it")
    di, dq, st = _delta(rec)
    if not math.isfinite(di):
        return m.real, m.imag, math.nan, "evaluated; bound UNKNOWN (" + st + ")"
    q_b = math.hypot(di, dq) / 2.0
    if frac < SINGLE_LINE_FRACTION:
        return m.real, m.imag, math.nan, "evaluated; leakage bound NOT_EVALUATED (several lines)"
    y = f_hat * z.size / rec.fs
    wr1 = _wrel(w, y, LEAK_BINS)
    wr2 = _wrel(w, 2.0 * y, LEAK_BINS)
    mu = _wmain(w, LEAK_BINS / 2.0)
    amp = _amplitude_upper_bound(kind, stat, rho_abs, wr1, wr2, mu, q_b)
    if not math.isfinite(amp):
        return m.real, m.imag, math.nan, "evaluated; bound UNKNOWN (the line is too close to DC for the window: leakage bracket not positive)"
    return m.real, m.imag, q_b + amp * (1.0 + rho_abs) * wr1, "evaluated"


def _isr(eps, phi):
    ir = _iq.image_ratio(eps, phi)
    return ir.a, ir.b, ir.image_to_signal_ratio, ir.image_to_signal_ratio_db, ir.image_rejection_ratio_db


# --------------------------------------------------------------------------------------- estimator 1: second-order statistics
def estimate_imbalance_sos(record, *, assume_proper=None, assume_no_zero_beat=None, window: str = "hann",
                           max_phase_error_rad: float = 1.0, min_phase_arc_rad: float = MIN_PHASE_ARC_RAD) -> IqImbalanceEstimate:
    """Second-order-statistics (circularity) estimate of (eps, phi_e) [and the offsets when assume_no_zero_beat=True] from a
    digitalized I/Q record. `assume_proper=True` is REQUIRED (declared hypothesis: the true z0 is proper; see the module
    docstring): None / False is REFUSED naming `assume_proper`, because a single complex tone's image at -f_b is
    indistinguishable from a real target at -f_b otherwise. A real record, a constant channel or |rho_IQ| >= sin(max_phase_error_rad)
    is REFUSED (`record`). ESTIMATE; bounds as in the module docstring."""
    ap = _bool(assume_proper, "assume_proper")
    if ap is not True:
        raise IqCorrRefusal("assume_proper", "the second-order-statistics estimator is identifiable only for a PROPER true signal "
                            "(no mirror pair of lines at +-f); this is a hypothesis about the scene that the record cannot verify: "
                            "declare assume_proper=True to proceed")
    rec, rep, nz = _common(record, window, max_phase_error_rad, assume_no_zero_beat, min_phase_arc_rad)
    n = int(rec.N)
    w = _weights(window, n)
    z = np.asarray(rec.samples, dtype=complex)
    m, vi, vq, cv, s2, p, sw = _wstats(z, w)
    si, sq = math.sqrt(vi), math.sqrt(vq)
    k = sq / si
    rho = cv / (si * sq)
    phi = -math.asin(rho)
    eps = k - 1.0
    a, b, isr, isr_db, irr_db = _isr(eps, phi)
    f_hat, frac = rep.dominant_line_hz, rep.single_line_fraction
    # ---- quantization bound (rigorous)
    di, dq, qstat = _delta(rec)
    box = _quant_box_sos(si, sq, cv, di, dq) if math.isfinite(di) else None
    if box is None:
        eq = pq = math.nan
        bound_status = qstat if not math.isfinite(di) else "quantization box reaches a zero std (Delta too large for the record)"
    else:
        eq, pq = _bounds_from_box(box[0], box[1], box[2], box[3], k, phi)
        bound_status = "evaluated"
    # ---- leakage (one dominant line); the offset bound takes the line amplitude from the AC power p with its derived leakage correction
    rho_abs = abs(b) / abs(a) if abs(a) > 0 else 0.0
    if frac >= SINGLE_LINE_FRACTION:
        y = f_hat * n / rec.fs
        e_l = _wrel(w, 2.0 * y, LEAK_BINS)
        mu = _wrel(w, y, LEAK_BINS)
        e_tot = (e_l + mu * mu) / (1.0 - mu * mu) if mu < 1.0 else math.inf
        r_k, d_rho = _leak_factor(e_tot)
        leak_status = "evaluated (single dominant line)"
        if box is not None and math.isfinite(r_k):
            kl, kh = box[0] / r_k, box[1] * r_k
            rl, rh = box[2] - d_rho, box[3] + d_rho
            et, pt = _bounds_from_box(kl, kh, rl, rh, k, phi)
            eqd, pqd = et, pt
        else:
            eqd = pqd = math.nan
        # leakage-only part: quantization box collapsed to the point estimate
        el, pl = _bounds_from_box(k / r_k, k * r_k, rho - d_rho, rho + d_rho, k, phi) if math.isfinite(r_k) else (math.nan, math.nan)
    else:
        eqd = pqd = math.nan
        el = pl = math.nan
        leak_status = "NOT_EVALUATED (several lines: the finite-record improperness of a line set is not bounded here)"
    gam, kap, ob, ost = _offsets(rec, z, w, m, nz, f_hat, frac, "sos", p, rho_abs)
    ids = _identifiability_items(rep, True, nz)
    return IqImbalanceEstimate(
        method="second_order_statistics", window=window, gain_error=eps, phase_error_rad=phi,
        gain_mismatch_db=20.0 * math.log10(k), offset_i_v=gam, offset_q_v=kap, offset_status=ost, coefficient_a=a,
        coefficient_b=b, image_to_signal_ratio=isr, image_to_signal_ratio_db=isr_db, image_rejection_ratio_db=irr_db,
        correlation_iq=rho, improperness_coefficient=complex(s2 / p), dominant_line_hz=f_hat, single_line_fraction=frac,
        line_structure=rep.line_structure, gain_error_bound_quantization=eq, phase_error_bound_quantization_rad=pq,
        gain_error_bound_leakage=el, phase_error_bound_leakage_rad=pl, gain_error_bound=eqd, phase_error_bound_rad=pqd,
        offset_bound_v=ob, bound_status=bound_status, leakage_status=leak_status, line_consistency=None, identifiability=ids,
        hypotheses=("true z0 proper (no mirror pair at +-f); I is the gain/phase reference",
                    "constant frequency-independent imbalance (Stage 5.2 model)"
                    + ("; no target at |f_b| < 1/T_obs (offsets)" if nz else "")),
        n_samples=n, fs_hz=rec.fs, input_status=rec.input_status, input_certified=rec.input_certified,
        reasons_not_certified=tuple(rec.input_status.reasons_not_certified))


# ----------------------------------------------------------------------------------------------- estimator 2: image line
def _line_ratio(zw_nomean, f, fs):
    x = _sp.dtft_direct(zw_nomean, np.array([f, -f]), fs)
    xp, xm = complex(x[0]), complex(x[1])
    return xp, xm, (xm / np.conj(xp) if abs(xp) > 0 else complex(math.inf))


def estimate_imbalance_image_line(record, *, assume_one_sided=None, assume_no_zero_beat=None, window: str = "hann",
                                  line_hz=None, max_phase_error_rad: float = 1.0, max_lines: int = 3,
                                  min_phase_arc_rad: float = MIN_PHASE_ARC_RAD) -> IqImbalanceEstimate:
    """Single-tone image-line estimate: rho_img = X(-f)/conj(X(+f)) = b/conj(a) at the dominant line f (or at `line_hz`, a
    DECLARED approximate line frequency, Hz, refined on the data); u = (1 - rho_img)/(1 + rho_img) = k e^{j phi}.
    `assume_one_sided=True` is REQUIRED (declared: no REAL target at -f of the signal line; otherwise the image cannot be told
    from it); None / False is REFUSED naming `assume_one_sided`. Refused when |rho_img| >= 1 (the stronger line must be the
    signal: |a| > |b|), for a real record and for |rho_IQ| >= sin(max_phase_error_rad). Further lines (up to max_lines, excluding the
    partner -f of an accepted line) give `line_consistency`: the spread of their rho_img from the first (an INDICATOR: under the
    hypothesis every line has the same rho_img = b/conj(a)). ESTIMATE; bounds: quantization rigorous, leakage first order."""
    ao = _bool(assume_one_sided, "assume_one_sided")
    if ao is not True:
        raise IqCorrRefusal("assume_one_sided", "a single complex tone at +f_b: its image at -f_b is indistinguishable from a REAL "
                            "target at -f_b unless the spectrum is known to be one-sided; declare assume_one_sided=True to proceed")
    if isinstance(max_lines, bool) or not isinstance(max_lines, (int, np.integer)) or not 1 <= int(max_lines) <= 8:
        raise IqCorrRefusal("max_lines", "must be an integer in [1, 8]")
    rec, rep, nz = _common(record, window, max_phase_error_rad, assume_no_zero_beat, min_phase_arc_rad)
    n = int(rec.N)
    fs = rec.fs
    w = _weights(window, n)
    z = np.asarray(rec.samples, dtype=complex)
    m, vi, vq, cv, s2, p, sw = _wstats(z, w)
    zc = z - m
    f_hat, frac = rep.dominant_line_hz, rep.single_line_fraction
    if line_hz is not None:
        fl = _real(line_hz, "line_hz")
        if abs(fl) >= fs / 2.0:
            raise IqCorrRefusal("line_hz", f"|line_hz| must be < f_s/2 = {fs / 2.0:g} Hz")
        f_hat = _refine_near(zc * w, fl, fs, 1.0 / (n / fs))
    zw = zc * w
    # line values of the weighted, MEAN-REMOVED record: the offset (and any zero-beat line) is taken out first, so it does not leak
    # into the lines through the off-bin evaluation; the residual DC (error of the mean) leaks through W(f_hat), added below
    xp, xm, rho_img = _line_ratio(zw, f_hat, fs)
    if not (abs(xp) > 0.0) or not abs(rho_img) < 1.0:
        raise IqCorrRefusal("record", f"|rho_img| = {abs(rho_img):.6g} >= 1: the image line is not weaker than the signal line, so "
                            "the line at the chosen frequency cannot be the signal of a model with |a| > |b| (real tone / DC / "
                            "mirror configuration: not identifiable)")
    u = (1.0 - rho_img) / (1.0 + rho_img)
    k = abs(u)
    phi = math.atan2(u.imag, u.real)
    eps = k - 1.0
    a, b, isr, isr_db, irr_db = _isr(eps, phi)
    rho_iq, imp = rep.correlation_iq, rep.improperness_coefficient
    # ---- uncertainty
    di, dq, qstat = _delta(rec)
    y = f_hat * n / fs
    wr2 = _wrel(w, 2.0 * y, LEAK_BINS)
    wr1 = _wrel(w, y, LEAK_BINS)
    sw1 = float(np.sum(w))
    q_dx = (float(np.sum(np.abs(w))) * math.hypot(di, dq) / 2.0) if math.isfinite(di) else math.nan
    dc_err = (math.hypot(di, dq) / 2.0 if math.isfinite(di) else 0.0) + abs(xp) / sw1 * (1.0 + abs(rho_img)) * wr1
    leak_dx = dc_err * wr1 * sw1 + abs(xp) * wr2 * max(1.0, abs(rho_img))
    if frac >= SINGLE_LINE_FRACTION:
        leak_status = "evaluated (single dominant line)"
    else:
        leak_status = "NOT_EVALUATED (several lines): other lines leak into the two line values; bound is the single-line part only"
    def box_for(dx):
        d = (dx + abs(rho_img) * dx) / (abs(xp) - dx) if abs(xp) > dx else math.inf      # |Delta rho| (exact algebra)
        if not (math.isfinite(d) and d < abs(1.0 + rho_img)):
            return math.inf, math.inf
        du = 2.0 * d / (abs(1.0 + rho_img) * (abs(1.0 + rho_img) - d))
        ek = du
        ep = math.asin(du / k) if du < k else math.inf
        return ek, ep
    el, pl = box_for(leak_dx) if leak_dx > 0.0 else (0.0, 0.0)
    if math.isfinite(q_dx):
        eq, pq = box_for(q_dx)
        bound_status = "evaluated"
        et, pt = box_for(q_dx + leak_dx)
    else:
        eq = pq = et = pt = math.nan
        bound_status = qstat
    if frac < SINGLE_LINE_FRACTION:                     # leakage of the other lines is not bounded: no total bound
        et = pt = math.nan
    # offsets
    gam, kap, ob, ost = _offsets(rec, z, w, m, nz, f_hat, frac, "image", abs(xp) / sw1, abs(rho_img))
    # ---- consistency across lines (indicator)
    cons = _consistency(zw, f_hat, fs, n, int(max_lines), rho_img)
    ids = _identifiability_items(rep, True, nz)
    return IqImbalanceEstimate(
        method="image_line", window=window, gain_error=eps, phase_error_rad=phi, gain_mismatch_db=20.0 * math.log10(k),
        offset_i_v=gam, offset_q_v=kap, offset_status=ost, coefficient_a=a, coefficient_b=b, image_to_signal_ratio=isr,
        image_to_signal_ratio_db=isr_db, image_rejection_ratio_db=irr_db, correlation_iq=rho_iq, improperness_coefficient=imp,
        dominant_line_hz=f_hat, single_line_fraction=frac, line_structure=rep.line_structure,
        gain_error_bound_quantization=eq, phase_error_bound_quantization_rad=pq, gain_error_bound_leakage=el,
        phase_error_bound_leakage_rad=pl, gain_error_bound=et, phase_error_bound_rad=pt, offset_bound_v=ob,
        bound_status=bound_status, leakage_status=leak_status, line_consistency=cons, identifiability=ids,
        hypotheses=("one-sided spectrum: no REAL target at -f of the signal line; |a| > |b|",
                    "constant frequency-independent imbalance (Stage 5.2 model)"
                    + ("; no target at |f_b| < 1/T_obs (offsets)" if nz else "")),
        n_samples=n, fs_hz=fs, input_status=rec.input_status, input_certified=rec.input_certified,
        reasons_not_certified=tuple(rec.input_status.reasons_not_certified))


def _refine_near(zw, f0, fs, span):
    g = (math.sqrt(5.0) - 1.0) / 2.0

    def mag(f):
        return float(abs(_sp.dtft_direct(zw, np.array([f]), fs)[0]))
    a, b = f0 - span, f0 + span
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = mag(c), mag(d)
    for _ in range(40):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = mag(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = mag(d)
    return 0.5 * (a + b)


def _consistency(zw, f1, fs, n, max_lines, rho1):
    """Indicator: rho_img of further lines. Lines are the local maxima of |FFT| (8x padded, after removing each accepted line
    and its partner -f by a +-3-bin exclusion), at least 10 % of the first line's magnitude. Returns a tuple of
    (f_hat, rho_img) pairs for the extra lines and the maximum |rho_i - rho_1|, or None when there is no extra line."""
    if max_lines < 2:
        return None
    m = 8 * n
    x = np.abs(_sp.fft(zw, m))
    freqs = np.arange(m) * fs / m

    def dist(f):
        return np.abs(((freqs - f) + fs / 2.0) % fs - fs / 2.0)
    excl = (dist(f1) <= LINE_HALF_WIDTH_BINS * fs / n) | (dist(-f1) <= LINE_HALF_WIDTH_BINS * fs / n)
    ref = float(abs(_sp.dtft_direct(zw, np.array([f1]), fs)[0]))
    found = []
    xe = np.where(excl, 0.0, x)
    for _ in range(max_lines - 1):
        k = int(np.argmax(xe))
        if xe[k] < 0.1 * ref:
            break
        fk = k * fs / m
        fk = fk - fs if fk > fs / 2.0 else fk
        fk = _refine_near(zw, fk, fs, fs / m)
        _, _, r = _line_ratio(zw, fk, fs)
        if abs(r) < 1.0:
            found.append((float(fk), complex(r)))
        xe = np.where((dist(fk) <= LINE_HALF_WIDTH_BINS * fs / n) | (dist(-fk) <= LINE_HALF_WIDTH_BINS * fs / n), 0.0, xe)
    if not found:
        return None
    return (tuple(found), float(max(abs(r - rho1) for _, r in found)))


# ----------------------------------------------------------------------------------------------------------- correction
def residual_image_ratio(true_gain_error, true_phase_error_rad, est_gain_error, est_phase_error_rad) -> dict:
    """EXACT relation: image-to-signal ratio left after correcting a signal with true (eps, phi) using the estimate (eps_hat,
    phi_hat) (offsets aside): a' = (1 + q + j p)/2, b' = (1 - q + j p)/2, p = tan(phi_hat) - k sin(phi)/(k_hat cos(phi_hat)),
    q = k cos(phi)/(k_hat cos(phi_hat)); ISR' = |b'|^2/|a'|^2. Returns {'a','b','isr','isr_db'}. Zero for equal parameters."""
    k = 1.0 + _real(true_gain_error, "true_gain_error")
    ph = _real(true_phase_error_rad, "true_phase_error_rad")
    kh = 1.0 + _real(est_gain_error, "est_gain_error")
    phh = _real(est_phase_error_rad, "est_phase_error_rad")
    if not (k > 0 and kh > 0 and abs(ph) < math.pi / 2 and abs(phh) < math.pi / 2):
        raise IqCorrRefusal("residual_image_ratio", "needs 1 + eps > 0 and |phi| < pi/2")
    pp = math.tan(phh) - k * math.sin(ph) / (kh * math.cos(phh))
    qq = k * math.cos(ph) / (kh * math.cos(phh))
    a = complex(1.0 + qq, pp) / 2.0
    b = complex(1.0 - qq, pp) / 2.0
    isr = (abs(b) / abs(a)) ** 2
    return {"a": a, "b": b, "isr": isr, "isr_db": (10.0 * math.log10(isr) if isr > 0 else -math.inf)}


def _apply(z, method, a, b, c, k, phi):
    zc = z - c
    if method == "widely_linear":
        det = (abs(a) ** 2 - abs(b) ** 2)
        return (np.conj(a) * zc - b * np.conj(zc)) / det
    x = zc.real
    y = (zc.imag / k + x * math.sin(phi)) / math.cos(phi)
    return x + 1j * y


def correct_imbalance(record, estimate, *, method: str = "widely_linear", remove_offset=None,
                      skip_if_consistent_with_ideal: bool = True) -> IqCorrectionResult:
    """Correct a record with an estimate (it may come from another record of the same hardware). method 'widely_linear'
    (z0_hat = [conj(a) (z-c) - b conj(z-c)]/(|a|^2-|b|^2)) or 'gram_schmidt' (x = I', y = (Q'/k + x sin phi)/cos phi); they are
    the same exact inverse (tested to rounding). remove_offset: None = remove the estimated offset when evaluated and not consistent
    with zero within its finite bound, True = remove it (REFUSED naming `remove_offset` if NOT_EVALUATED), False = never.
    skip_if_consistent_with_ideal: when |eps_hat| and |phi_hat| are within their finite total bounds the gain / phase correction is an
    identity (no-op on ideal data); NaN bounds never skip.
    The corrected record keeps the input_status, t_s, fs and flags of the record; its samples are not codes * Delta."""
    rec = _check_record(record)
    if not isinstance(estimate, IqImbalanceEstimate):
        raise IqCorrRefusal("estimate", "must be an IqImbalanceEstimate")
    if method not in CORRECTION_METHODS:
        raise IqCorrRefusal("method", f"must be one of {CORRECTION_METHODS}")
    if not rec.is_iq or not np.iscomplexobj(rec.samples):
        raise IqCorrRefusal("record", "a real record cannot be corrected: there is no Q channel")
    if remove_offset not in (None, True, False):
        raise IqCorrRefusal("remove_offset", "must be None, True or False")
    skip = _bool(skip_if_consistent_with_ideal, "skip_if_consistent_with_ideal")
    off_ok = estimate.offset_status.startswith("evaluated")
    if remove_offset is True and not off_ok:
        raise IqCorrRefusal("remove_offset", "the offset was NOT evaluated in this estimate (" + estimate.offset_status + ")")
    if remove_offset is None:
        # automatic: remove an evaluated offset unless it is consistent with zero within its finite bound (no-op on ideal data)
        c_est = complex(estimate.offset_i_v, estimate.offset_q_v) if off_ok else 0j
        zero_ok = bool(skip and off_ok and math.isfinite(estimate.offset_bound_v) and abs(c_est) <= estimate.offset_bound_v)
        do_off = off_ok and not zero_ok
    else:
        do_off = bool(remove_offset)
    c = complex(estimate.offset_i_v, estimate.offset_q_v) if do_off else 0j
    eps, phi = estimate.gain_error, estimate.phase_error_rad
    consistent = (skip and math.isfinite(estimate.gain_error_bound) and math.isfinite(estimate.phase_error_bound_rad)
                  and abs(eps) <= estimate.gain_error_bound and abs(phi) <= estimate.phase_error_bound_rad)
    z = np.asarray(rec.samples, dtype=complex)
    if consistent:
        a, b = complex(1.0), 0j
        reason = ("gain / phase estimate consistent with ideal quadrature within its total bound: identity applied (no-op)")
        phi_u, k_u = 0.0, 1.0
    else:
        k_u, phi_u = 1.0 + eps, phi
        a, b = estimate.coefficient_a, estimate.coefficient_b
        reason = "gain / phase corrected with the estimate"
    no_op = bool(consistent and c == 0j)
    out = z.copy() if no_op else _apply(z, method, a, b, c, k_u, phi_u)
    # residual image after the correction applied (est = identity when consistent, else the estimate) for true parameters on
    # a 3 x 3 grid of the estimate's total uncertainty box (corners, edge midpoints, centre); NaN when the bound is UNKNOWN
    if math.isfinite(estimate.gain_error_bound) and math.isfinite(estimate.phase_error_bound_rad):
        e_est, p_est = (0.0, 0.0) if consistent else (eps, phi)
        vals = []
        for de in (-estimate.gain_error_bound, 0.0, estimate.gain_error_bound):
            for dp in (-estimate.phase_error_bound_rad, 0.0, estimate.phase_error_bound_rad):
                te, tp = eps + de, phi + dp
                if 1.0 + te > 0 and abs(tp) < math.pi / 2:
                    vals.append(residual_image_ratio(te, tp, e_est, p_est)["isr"])
        resid = max(vals) if vals else math.nan
    else:
        resid = math.nan
    resid_db = (10.0 * math.log10(resid) if (math.isfinite(resid) and resid > 0) else (-math.inf if resid == 0 else math.nan))
    warns = tuple(rec.warnings) + ("dsp_iqcorr: samples are the CORRECTED z (not codes * Delta); codes / delta_v / x_ref_v dropped",)
    prov = dict(rec.provenance)
    prov["dsp_iqcorr"] = f"corrected ({method}); estimator {estimate.method}"
    corrected = dataclasses.replace(
        rec, samples=_ro(out), delta_v=MappingProxyType({}), codes=MappingProxyType({}), x_ref_v=MappingProxyType({}),
        warnings=warns, provenance=MappingProxyType(prov))
    return IqCorrectionResult(
        corrected=corrected, method=method, estimate=estimate, applied_gain_phase=not consistent,
        applied_offset=bool(do_off and c != 0j), no_op=no_op, reason=reason, coefficient_a=a, coefficient_b=b,
        offset_removed_v=c, residual_isr_bound=resid, residual_isr_bound_db=resid_db, input_status=rec.input_status,
        input_certified=rec.input_certified, reasons_not_certified=tuple(rec.input_status.reasons_not_certified))
