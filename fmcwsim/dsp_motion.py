"""Extension E8c - OSCILLATORY TARGET DISPLACEMENT RECOVERED FROM DIGITALIZED SIGNALS. SYNTHETIC / educational.

Record: build_ext/E8c/IMPLEMENTATION_NOTES.md. Imports (read-only): dsp_phase, dsp_tf, dsp_slowtime, dsp_radar, dsp_range, dsp_record,
dsp_spectrum, dsp_tone, dsp_window. Nothing here touches Stages 1-7 and no ground-truth module is imported.

CRITICAL ESTIMATOR RULE. Every function here takes ONLY digitalized data (a `dsp_record.SampledRecord`, i.e. ADC levels / Stage 7 levels, or a
displacement series recovered from it) and DECLARED radar parameters (wavelength, slope, T_rep, carrier at the window centre, beat sign, a noise
variance, a search bracket). It never receives the true displacement, position or velocity: an object of a simulation / ground-truth type
(motion_target, motion_scene) is REFUSED by name (`MotionRefusal.parameter`), every other unsupported object is refused by the type check. The only
function that sees a truth array is `compare_displacement` (EVALUATION ONLY, AFTER the estimate, as a separate argument; the estimate is frozen).

SIGNED CONVENTIONS (project). R(t) radar-target range, v = dR/dt > 0 RECEDING. Complex baseband z = I + jQ with z = a exp(j(-4 pi R / lambda + c))
(a, c constant): the phase of a receding target DECREASES (verified in the tests against the accepted Stage 5 I/Q mixer: slope of the unwrapped phase =
-4 pi v / lambda). Hence, EXACT given the model,
        x_hat(t) = -(lambda / (4 pi)) (phi_u(t) - mean(phi_u)),   phi_u = explicitly unwrapped phase (dsp_phase.unwrap_phase).
The reference of x_hat is the MEAN of the recovered series: the absolute range, and any constant offset, are NOT recoverable from a phase (phase is
defined modulo 2 pi and carries the unknown constant c). Oscillation: R(t) = R_mean + x_r sin(2 pi f_m (t - t_ref) + phi_m), x_r >= 0, v(t) =
2 pi f_m x_r cos(.); phase excursion beta = 4 pi x_r / lambda; the fitted phase phi_m refers to t_ref (default: the first sample).

WHAT EACH STATEMENT IS.
  exact relation            x_hat = -(lambda/4 pi) phi_u; beta = 4 pi x_r / lambda; the unwrap speed limit lambda / (4 T_s); the Jacobi-Anger expansion
                            exp(-j beta sin th) = sum_n J_n(beta) exp(-j n th); a single wrapped phase gives the displacement only modulo lambda / 2.
  model approximation       quasi-static echo (the delay between reflection and reception, R/c, is ignored: a time shift of the recovered motion
                            R/c, phase error 2 pi f_m R / c); stop-and-hop slow time for the FMCW route; white Gaussian noise for the CRB-type values;
                            first-order small-noise phase model (dsp_phase.phase_noise_model, SNR >= 10).
  numerical discretization  FFT grid, parabolic interpolation (deterministic bias bound dsp_range.parabolic_bias_bound_bins), NLS grid + Brent
                            (dsp_tone), harmonic least squares, rounding ~ N eps rad of the unwrap.
  educational simplification  one radial point target, ideal I/Q (or the DC offset removed by a circle fit), no clutter (clutter modelling is DEFERRED).

INFERENCE CONDITIONS (stated in every result; `observation_conditions` evaluates them). frequency resolution 1 / T_obs (zero padding never changes
it); T_obs >= PERIODS_MIN (3, POLICY = dsp_tone.GUARD_BINS) periods to fit f, A, phi and the DC of a real tone, >= PERIODS_RECOMMENDED (5; the 5-10
period rule of thumb of the CW vital-sign literature, CONFIRMED AS PRINTED in build_ext/lit_b) for a clean fit; f_s > 2 f_m; the phase increment per
sample below pi, i.e. |dR/dt|max T_s < lambda / 4 BEFORE unwrapping (for the sinusoid: 2 x_r sin(pi f_m T_s) < lambda / 4). The researcher's laboratory
case f_m = 0.2 Hz (period 5 s): T_obs >= 15 s (3 periods) / 25 s (5 periods), resolution 1/T_obs <= 0.067 / 0.04 Hz; unwrap needs
f_s > 8 pi f_m x_r / lambda (small angle), i.e. no constraint beyond f_s > 0.4 Hz when beta < pi / 2 (x_r = 3 mm at 2.4 GHz: beta = 0.30).

ROUTES AND APPLICABILITY (`applicability`).
  CW I/Q            `displacement_from_cw_iq`: SUPPORTED (DC offset by dsp_phase circle fit: identifiable only for an arc >= pi / 2; otherwise REFUSED
                    unless the caller declares dc='none' (no static component, a HYPOTHESIS) or a calibrated complex offset).
  CW real channel   the displacement is REFUSED (cos b = cos -b: the sign, hence the signed waveform, is lost). `sideband_fit` offers the |.|-based
                    amplitude estimate (Jacobi-Anger harmonic amplitudes of the real channel) ONLY where >= 2 harmonics of the same parity are significant.
  FMCW sawtooth / triangle   `displacement_from_fmcw`: phase of one range bin versus the chirp index (slow time) of the dsp_tf range-time map, up ramp /
                    down ramp separately (a triangle repetition gives one sample per repetition per ramp); Doppler-ambiguity and range-migration indicators.
  SFCW              NOT_EVALUATED here (generic route 'sfcw', unchanged): the per-sweep range-bin series comes from dsp_sfcw (E8b), which is not an import of this
                    module; the generic `displacement_from_slow_time` accepts such a series (declared effective wavelength) but makes no SFCW claim. The VERIFIED
                    route (PB3) is `fmcwsim.dsp_sfcw_motion.displacement_from_sfcw` (applicability('sfcw_iq') SUPPORTED, 'sfcw_real' REFUSED), which builds the series
                    and calls this module's chain with the DERIVED effective wavelength.

LITERATURE (read-only; nothing copied; build_ext/lit_b/LITERATURE_STATUS.md). Echo phase -4 pi R/lambda: Richards 2.98-2.104 PDF p.152-154 (CONFIRMED
AS PRINTED, image-verified by the project). I/Q arctangent demodulation phi = arctan(Q/I) = theta + 4 pi x / lambda and the DC-information requirement:
Park et al., IEEE T-MTT 2007 (6)-(7), PDF p.3 (CONFIRMED, image; sign differs by the project's conjugate convention), Pat p.15. Unwrap limit: step < pi
(lambda/4), the two lambda/2 statements of the library are inconsistent with it (DERIVED here, tested). Jacobi-Anger series and the optimum amplitude
x_r* = 0.1465 lambda: DERIVED / CONFIRMED AS PRINTED (lit_b). The FMCW slow-time phase chain (range-profile peak, slow-time phase 4 pi f_c R / c,
unwrap, R = c psi / (4 pi f_c)): Wang et al., PDF p.3-4 (images, CONFIRMED; sign: their s_b = s_TX s_RX^* is the conjugate of the project's beat). The
effective carrier of the FMCW range-bin phase, f_eff = f_TX(t_c - tau) = f(t_c) - S tau, and the CRB-type values are DERIVED here (oracles in the
tests); no equation was reconstructed from memory as a citation.

NO certified accuracy bound is produced. Uncertainty quantities are separate: physical resolution 1/T_obs, wrap ambiguity lambda/4 per step and
lambda/2 absolute, FFT bin spacing f_s/N, padded grid spacing and the parabolic-interpolation bias bound, and the ESTIMATOR uncertainty (CRB-type
MODEL, white Gaussian displacement noise of known variance, NOT_EVALUATED otherwise). Everything is SYNTHETIC; sampling rates, wavelengths and
amplitudes are EXAMPLES; no hardware claim.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from scipy import special as _sps
from scipy.optimize import minimize_scalar

from . import dsp_phase as _ph
from . import dsp_radar as _dr
from . import dsp_range as _rg
from . import dsp_record as _rec
from . import dsp_slowtime as _st
from . import dsp_spectrum as _sp
from . import dsp_tf as _tf
from . import dsp_tone as _tone
from . import dsp_window as _win

__all__ = ["MotionRefusal", "DisplacementResult", "FmcwIndicators", "ObservationConditions", "OscillationFit", "MotionSpectrum", "HarmonicLine",
           "SidebandFit", "MotionUncertainty", "DisplacementComparison", "Applicability", "displacement_from_cw_iq", "displacement_from_slow_time",
           "displacement_from_fmcw", "effective_wavelength_fmcw", "observation_conditions", "fit_oscillation", "motion_spectrum", "sideband_fit",
           "motion_uncertainty", "applicability", "compare_displacement"]

LABEL = "SYNTHETIC"
SCOPE = ("E8c oscillatory target displacement recovered from digitalized I/Q (CW) or range-bin slow-time (FMCW) signals: signed displacement, "
         "sinusoid fit, spectrum of the motion, Jacobi-Anger sidebands, separate uncertainty quantities; real CW refused; no clutter, no hardware claim")
_EPS = float(np.finfo(float).eps)
_TWO_PI = 2.0 * math.pi
PERIODS_REFUSE = 1.0              # POLICY: fewer than one period observed: the fit is REFUSED (frequency, amplitude and DC are not separable)
PERIODS_MIN = 3.0                 # POLICY (= dsp_tone.GUARD_BINS): below it the real-tone CRB is NOT_EVALUATED and the fit is flagged INSUFFICIENT
PERIODS_RECOMMENDED = 5.0         # 5-10 period rule of thumb (CW vital-sign literature, CONFIRMED AS PRINTED in lit_b): below it MARGINAL
HARMONIC_FLOOR_FACTOR = 4.0       # DERIVED: noise-only bins of an amplitude spectrum are Rayleigh: P(A > k median) = 2^-k^2 = 1.5e-5 for k = 4
LINE_SIGMAS = 4.0                 # DERIVED: a noise-only complex line is circular Gaussian: P(|c| > 4 sigma_line) = exp(-16) = 1.1e-7
AMBIGUITY_DELTA_CHI2 = 9.0        # POLICY: a second beta whose cost exceeds the best by < 9 sigma^2 (about 3 sigma) is statistically indistinguishable
MIN_SIDEBAND_ORDERS = 2           # POLICY: at least two significant orders (A and beta are two unknowns; the near-zero orders then remove aliases of beta)
DEFAULT_MAX_ORDER = 8             # POLICY: orders kept by default (beta up to about 5 needs n >= beta + 3)
DEFAULT_PAD = 8                   # n_fft = 8 N by default for the amplitude spectrum of the motion
MAX_COND = 1.0e8                  # numerical bound of the harmonic least squares (columns nearly dependent beyond it)
NUMERIC_TIME_TOL_EPS = 64.0       # uniformity of the map time axis: |dt - T_rep| <= 64 eps max|t| (rounding of t_first + c_w / f_s)

UNITS = MappingProxyType({
    "t_s": "s", "dt_s": "s", "fs_hz": "Hz", "t_obs_s": "s", "displacement_m": "m (R - mean R of the recovered series, > 0 receding)",
    "phase_unwrapped_rad": "rad", "wavelength_m": "m", "amplitude_m": "m", "f_hz": "Hz", "phase_rad": "rad (phi_m of R = R_mean + x_r sin(2 pi f_m (t - t_ref) + phi_m))",
    "beta_rad": "rad", "speed_mps": "m/s (> 0 receding)", "frequency_resolution_hz": "Hz", "bin_spacing_hz": "Hz", "magnitude_v": "V (record units)",
    "residual_m": "m", "range_m": "m", "variance": "units^2"})
KINDS = MappingProxyType({
    "displacement_m": "estimate", "phase_unwrapped_rad": "estimate", "magnitude_v": "deterministic_value", "t_s": "coordinate", "dt_s": "parameter",
    "fs_hz": "parameter", "wavelength_m": "parameter", "step_limit": "deterministic_value", "ambiguity_status": "indicator",
    "dc": "estimate", "noise_model": "model_prediction", "indicators": "indicator", "f_hz": "estimate", "amplitude_m": "estimate",
    "phase_rad": "estimate", "residual_m": "realization", "crb": "model_prediction", "resolution": "deterministic_value",
    "bin_spacing": "deterministic_value", "interpolation_bias_bound": "bound", "leakage_bias_bound": "bound", "peak_bias_bound": "bound", "spectrum": "representation", "sidebands": "estimate",
    "adequacy": "indicator", "applicability": "indicator", "comparison": "indicator"})
CONVENTIONS = MappingProxyType({
    "sign": "z = a exp(j(-4 pi R / lambda + c)); x_hat = -(lambda / 4 pi)(phi_u - mean phi_u); v > 0 receding; R increases when the phase decreases",
    "reference": "the mean of the recovered series: absolute range and constants are not recoverable from a phase",
    "oscillation": "R(t) = R_mean + x_r sin(2 pi f_m (t - t_ref) + phi_m), x_r >= 0; t_ref default = the first sample instant; phi_m wrapped to (-pi, pi]",
    "jacobi_anger": "z = a exp(-j beta sin th) = a sum_n J_n(beta) exp(-j n th), th = 2 pi f_m (t - t_ref) + phi_m; the line at +m f_m has amplitude a "
                    "J_-m(beta) exp(j m phi); beta = 4 pi x_r / lambda >= 0",
    "time": "CW: the record instants; FMCW: the centre of the kept fast-time window of each chirp (dsp_tf.range_time_map.time_s)",
    "fmcw_wavelength": "lambda_eff = c / (f(t_c) - S tau) = c / f_TX(t_c - tau): the phase of the window-centred range bin changes by -4 pi dR / lambda_eff",
    "spectrum": "one-sided amplitude spectrum of the displacement in metres: a bin-centred sinusoid of amplitude x_r reads x_r"})
HYPOTHESES = MappingProxyType({
    "unwrap": "every TRUE phase step satisfies |step| < pi (|dR/dt|max T_s < lambda / 4); the data cannot prove it, the observed margin is reported",
    "static_component": "z = a exp(j phi) + D with D constant: removed by a circle fit (arc >= pi / 2) or declared; it is NOT identifiable for a small arc "
                        "(the laboratory case beta = 0.3 rad has an arc of 0.6 rad)",
    "quasi_static": "echo delay R/c ignored: the recovered motion is the motion at the REFLECTION instant, shifted by about R / c (phase error 2 pi f_m R / c)",
    "noise": "white Gaussian I/Q noise of KNOWN variance, SNR >= 10 for the displacement noise std lambda / (4 pi) sqrt(1 / (2 SNR)); NOT_EVALUATED otherwise",
    "crb": "lower bound for UNBIASED estimators of a single real sinusoid + constant in white noise of the stated std; reached only above the NLS threshold "
           "(dsp_tone.NLS_THRESHOLD_NSNR, EMPIRICAL); no certified bound",
    "fmcw": "stop-and-hop slow time; the target stays in the selected range bin (indicator reported); one sample per chirp (per ramp)"})


class MotionRefusal(ValueError):
    """A case dsp_motion does not support or an invalid parameter. `parameter` names the offending parameter."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


_LOWER = tuple({_ph.PhaseRefusal, _tf.TimeFrequencyRefusal, _rec.Stage8Refusal, _dr.Stage8Refusal, _st.Stage8SlowTimeRefusal,
                _sp.Stage8SpectrumRefusal, _win.Stage8WindowRefusal, _rg.Stage8RangeRefusal})


def _lift(exc, parameter=None):
    return MotionRefusal(parameter or getattr(exc, "parameter", "input"), str(exc))


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _num(x, name, *, positive=False, nonneg=False):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise MotionRefusal(name, f"must be a finite real number, got {type(x).__name__}")
    v = float(x)
    if not math.isfinite(v):
        raise MotionRefusal(name, f"must be finite, got {x!r}")
    if positive and not v > 0.0:
        raise MotionRefusal(name, f"must be > 0, got {x!r}")
    if nonneg and v < 0.0:
        raise MotionRefusal(name, f"must be >= 0, got {x!r}")
    return v


_TRUTH_MODULES = ("fmcwsim.motion_target", "fmcwsim.motion_scene")


def _no_truth(obj, name):
    """Refuse a simulation-side / ground-truth object by name (the rest is refused by the type checks)."""
    t = type(obj)
    if t.__module__ in _TRUTH_MODULES or "GroundTruth" in t.__name__ or "Trajectory" in t.__name__:
        raise MotionRefusal(name, f"{t.__name__} is a simulation-side / ground-truth object and must never reach an estimator (digitalized signals only)")


def _record(obj, name="record", *, iq=None):
    _no_truth(obj, name)
    if not isinstance(obj, _rec.SampledRecord):
        raise MotionRefusal(name, f"must be a dsp_record.SampledRecord (ADC / Stage 7 levels or plain samples via dsp_record.from_arrays), got {type(obj).__name__}")
    if iq is True and not obj.is_iq:
        raise MotionRefusal(name, "a REAL channel has no unique phase (cos b = cos -b): the signed displacement is REFUSED; use sideband_fit for the "
                                  "|.|-based amplitude estimate (Jacobi-Anger harmonics, identifiability conditions apply)")
    if iq is False and obj.is_iq:
        raise MotionRefusal(name, "an I/Q record: use displacement_from_cw_iq (the real-channel route is for real records)")
    return obj


# ---------------------------------------------------------------------------------------------------------- conditions
@dataclass(frozen=True)
class ObservationConditions:
    """Observation-time and sampling conditions of the inference of an oscillation (f_m, x_r, phi_m) from a record of duration T_obs sampled every
    T_s. periods = f_m T_obs with periods_status REFUSED (< 1) / INSUFFICIENT (< 3) / MARGINAL (< 5) / ADEQUATE (POLICY, see the module constants);
    frequency_resolution_hz = 1 / T_obs (physical resolution; zero padding does not change it); samples_per_period; sampling_status ALIASED (f_s <= 2 f_m)
    / OK; speed_limit_mps = lambda / (4 T_s) and peak_speed_mps = 2 pi f_m x_r (None without x_r); max_phase_step_rad = (4 pi / lambda) 2 x_r sin(pi f_m T_s)
    (EXACT upper bound of the per-sample phase step of the sinusoid) with unwrap_status OK / NEAR_LIMIT (> 0.9 pi) / VIOLATED (>= pi) / NOT_EVALUATED
    (no x_r or lambda); fs_min_unwrap_hz = pi f_m / asin(lambda / (8 x_r)) (None when lambda / (8 x_r) >= 1: the unwrap needs no more than Nyquist);
    t_obs_min_s = (PERIODS_MIN, PERIODS_RECOMMENDED) / f_m. Inputs are DECLARED / ESTIMATED values, never ground truth."""
    t_obs_s: float
    dt_s: float
    f_hz: float
    period_s: float
    periods: float
    periods_status: str
    frequency_resolution_hz: float
    samples_per_period: float
    sampling_status: str
    wavelength_m: object
    amplitude_m: object
    beta_rad: object
    speed_limit_mps: object
    peak_speed_mps: object
    max_phase_step_rad: object
    unwrap_status: str
    fs_min_unwrap_hz: object
    t_obs_min_s: tuple
    statement: str
    label: str = LABEL
    kinds: MappingProxyType = KINDS
    units: MappingProxyType = UNITS


def observation_conditions(t_obs_s, dt_s, f_hz, *, wavelength_m=None, amplitude_m=None) -> ObservationConditions:
    """Evaluate the inference conditions (see `ObservationConditions`) for a record of duration t_obs_s sampled every dt_s, an oscillation at f_hz and,
    optionally, a wavelength and an amplitude (declared or estimated values). EXACT relations; the thresholds are POLICY."""
    t_obs, dt, f = _num(t_obs_s, "t_obs_s", positive=True), _num(dt_s, "dt_s", positive=True), _num(f_hz, "f_hz", positive=True)
    lam = None if wavelength_m is None else _num(wavelength_m, "wavelength_m", positive=True)
    xr = None if amplitude_m is None else _num(amplitude_m, "amplitude_m", nonneg=True)
    periods = f * t_obs
    pst = "REFUSED" if periods < PERIODS_REFUSE else "INSUFFICIENT" if periods < PERIODS_MIN else "MARGINAL" if periods < PERIODS_RECOMMENDED else "ADEQUATE"
    spp = 1.0 / (f * dt)
    sst = "ALIASED" if spp <= 2.0 else "OK"
    vlim = None if lam is None else float(_dr.doppler_nyquist_velocity(lam, dt))
    vpk = None if xr is None else _TWO_PI * f * xr
    beta = None if (lam is None or xr is None) else 4.0 * math.pi * xr / lam
    step, ust, fsmin = None, "NOT_EVALUATED", None
    if lam is not None and xr is not None:
        arg = math.sin(min(math.pi * f * dt, 0.5 * math.pi))
        step = (4.0 * math.pi / lam) * 2.0 * xr * arg
        ust = "VIOLATED" if step >= math.pi else "NEAR_LIMIT" if step > 0.9 * math.pi else "OK"
        r = lam / (8.0 * xr) if xr > 0.0 else math.inf
        fsmin = None if r >= 1.0 else math.pi * f / math.asin(r)
    stmt = (f"T_obs = {t_obs:.6g} s = {periods:.4g} periods of {1.0 / f:.6g} s (needs >= {PERIODS_MIN:g}, recommended >= {PERIODS_RECOMMENDED:g}); resolution "
            f"1/T_obs = {1.0 / t_obs:.6g} Hz; {spp:.4g} samples per period (needs f_s > 2 f_m)"
            + ("" if step is None else f"; max phase step {step:.4g} rad vs pi (|dR/dt|max T_s < lambda/4)"))
    return ObservationConditions(t_obs, dt, f, 1.0 / f, periods, pst, 1.0 / t_obs, spp, sst, lam, xr, beta, vlim, vpk, step, ust, fsmin,
                                 (PERIODS_MIN / f, PERIODS_RECOMMENDED / f), stmt)


# ------------------------------------------------------------------------------------------------ wavelength (FMCW)
def effective_wavelength_fmcw(carrier_hz_at_window_centre, slope_hz_per_s, range_m, *, c_mps=_dr.C0) -> float:
    """lambda_eff = c / (f_c - S tau), tau = 2 R / c: the wavelength to declare for the slow-time phase of a window-centred range bin. DERIVED here from
    the exact Stage 3.3 beat phase -2 pi [f(x) tau - S tau^2 / 2]: d(phase)/dR = -(4 pi / c)(f(x) - S tau) evaluated at the window centre x_c (the
    windowed-DFT bin phase of a symmetric window is the phase at its centre, including the off-bin term), i.e. f_eff = f_TX(t_c - tau), the transmit
    frequency at the instant the echo was emitted. `carrier_hz_at_window_centre` = f(x_c) of the ramp analysed (DECLARED, e.g. waveform.inst_frequency at
    the window-centre instant), `slope_hz_per_s` the signed slope S of that ramp (< 0 on a down ramp), `range_m` the (apparent) range of the bin.
    Neglecting S tau (using lambda(f_c)) mis-scales the displacement by the factor 1 - S tau / f_c."""
    fc, s, r, c = (_num(carrier_hz_at_window_centre, "carrier_hz_at_window_centre", positive=True), _num(slope_hz_per_s, "slope_hz_per_s"),
                   _num(range_m, "range_m", nonneg=True), _num(c_mps, "c_mps", positive=True))
    f_eff = fc - s * (2.0 * r / c)
    if not f_eff > 0.0:
        raise MotionRefusal("carrier_hz_at_window_centre", f"f_c - S tau = {f_eff:.6g} Hz is not positive: the declared carrier, slope and range are inconsistent")
    return c / f_eff


# ------------------------------------------------------------------------------------------------------ displacement
@dataclass(frozen=True)
class FmcwIndicators:
    """FMCW-route indicators (INDICATOR kind, never a correction). range bin: bin_index (map), bin_range_m, bin_freq_hz, selection, guard_flags. Doppler
    ambiguity: speed_limit_mps = lambda / (4 T_rep) (dsp_radar), peak_speed_estimate_mps (from the recovered series: ESTIMATE), declared bound check
    (UNAMBIGUOUS_UNDER_DECLARED_BOUND / AMBIGUOUS / UNKNOWN_BOUND). Range migration: range_cell_m = c / (2 |S| t_fast) (a SPACING), excursion_pp_m =
    max x_hat - min x_hat, excursion_over_cell, max_chirp_step_m, step_over_cell, migration_status MIGRATES (excursion > cell) / WITHIN_CELL,
    slowtime_migration = dsp_slowtime.range_migration of the ESTIMATED peak speed over the whole record (conservative: M |v| T_rep). magnitude_ratio =
    max / min |z - D| over the chirps (amplitude stability of the bin). ramp, slope, t_rep_s, wavelength_source. time_correction_s = S sigma_w^2 / f_eff (DERIVED,
    see displacement_from_fmcw): the shift added to the window-centre instants (0 when time_correction=False), window_variance_s2 = sigma_w^2 (the variance of
    the window weights about its centre, s^2), scale_variation_rel = 2 |S| x_pp / (c f_eff): the relative variation of the phase sensitivity
    |d phi / dR| = (4 pi / c)(f_c - 2 S R / c) over the recovered excursion (the quadratic range-video phase: a first-order scale / second-harmonic distortion of
    x_hat of relative size scale_variation_rel / 4)."""
    bin_index: int
    bin_range_m: float
    bin_freq_hz: float
    selection: str
    guard_flags: tuple
    range_cell_m: float
    excursion_pp_m: float
    excursion_over_cell: float
    max_chirp_step_m: float
    step_over_cell: float
    migration_status: str
    slowtime_migration: object
    speed_limit_mps: float
    peak_speed_estimate_mps: float
    doppler_status: str
    magnitude_ratio: float
    ramp: str
    slope_hz_per_s: float
    t_rep_s: float
    wavelength_source: str
    time_correction_s: float
    window_variance_s2: float
    scale_variation_rel: float
    note: str
    label: str = LABEL
    time_correction_offbin_loss_max: float = math.nan
    # PB3 (trailing, optional): amplitude TAPER of the beat across the kept window. taper_applied: the g = w a centroid / variance replaced the window ones (taper_correction=True);
    # taper_centroid_shift_s: (centroid of g - window centre) / f_s [s] (NaN for a real record: |x| is not the amplitude there); taper_carrier_shift_rel = S shift / f_eff: the relative
    # change of the effective carrier (hence of the displacement scale) the taper causes, REPORTED whether or not it is applied (first order, DERIVED, see displacement_from_fmcw);
    # taper_amplitude_ratio = max / min of the mean |beat| over the kept samples
    taper_applied: bool = False
    taper_centroid_shift_s: float = math.nan
    taper_carrier_shift_rel: float = math.nan
    taper_amplitude_ratio: float = math.nan


OFFBIN_LOSS_WARN = 0.02            # POLICY: warn when the grid-limited off-bin loss of the window time correction can exceed 2 % of S sigma_w^2 / f_eff
TAPER_WARN_REL = 5.0e-4            # POLICY (PB3): warn when ignoring the amplitude taper of the beat changes the effective carrier (the displacement scale) by more than 0.05 %


def _offbin_time_correction_loss(w, centre, n_fft):
    """1 - sigma_eff^2 / sigma_w^2 at the WORST line offset of the zero-padded grid (half a grid step, pi / n_fft rad per sample): the fraction of the window time
    correction lost when the beat line is off the selected bin. DERIVED (E8TM-03): the chirp-Doppler quadratic phase q u^2 of the beat (q = -2 pi S tau')
    enters the bin phase as q sigma_eff^2 with sigma_eff^2 = sum w cos(Delta u) u^2 / sum w cos(Delta u) (symmetric window, first order in q; Delta = line offset from
    the bin, rad per sample); oracle in the tests: the exact windowed DFT phase of a chirp line. A pure-chirp-line result: an amplitude slope of the beat across
    the window (range law) adds a separate, scene-dependent off-bin phase that is NOT modelled. NaN when sum w cos(Delta u) <= 0."""
    u = np.arange(w.size, dtype=float) - centre
    c = np.cos(math.pi * u / n_fft)
    den = float(np.sum(w * c))
    s0 = float(np.sum(w * u * u) / np.sum(w))
    if not den > 0.0 or not s0 > 0.0:
        return math.nan
    return float(1.0 - (np.sum(w * c * u * u) / den) / s0)


@dataclass(frozen=True, eq=False)
class DisplacementResult:
    """Signed displacement x_hat(t) [m] recovered from a digitalized I/Q record (CW) or a range-bin slow-time series (FMCW); sign and reference in
    CONVENTIONS. phase_unwrapped_rad (EXPLICIT, reported unwrap: `unwrap`), phase_mean_rad (the removed reference), magnitude_v = |z - D|. dc /
    dc_mode / dc_offset: the static complex component removed (FIT: circle fit, an ESTIMATE with `dc.status`; DECLARED; NONE = hypothesis of no static
    component) and dc_phase_error_model_rad = hypot(std_re, std_im) / radius (MODEL, first-order phase error of the offset uncertainty; NaN when not
    available). Unwrap bookkeeping: max_step_rad, step_margin_rad = pi - max|wrapped step| (OBSERVED; it does not prove the true steps were < pi),
    max_step_displacement_m = lambda max_step / (4 pi), step_limit_displacement_m = lambda / 4, absolute_ambiguity_m = lambda / 2 (a single wrapped phase
    fixes the displacement only modulo this), speed_limit_mps = lambda / (4 T_s), peak_speed_estimate_mps (ESTIMATE: max|dx_hat| / T_s) and
    speed_ratio = peak / limit, ambiguity_status OBSERVED_STEPS_BELOW_LIMIT / AMBIGUOUS_STEPS_FLAGGED. Noise: noise (dsp_phase.PhaseNoiseModel or None),
    noise_status EVALUATED / NOT_EVALUATED, displacement_noise_std_m (MODEL lambda / (4 pi) sqrt(1 / (2 SNR)); NaN when NOT_EVALUATED). indicators
    (FmcwIndicators or None for CW). `conditions` states the inference conditions; input_status / input_certified are the SOURCE record's, never
    promoted (the compensated samples are no longer ADC levels)."""
    t_s: np.ndarray
    displacement_m: np.ndarray
    phase_unwrapped_rad: np.ndarray
    phase_mean_rad: float
    magnitude_v: np.ndarray
    n: int
    dt_s: float
    fs_hz: float
    t_obs_s: float
    wavelength_m: float
    wavelength_source: str
    route: str
    reference: str
    unwrap: object
    dc: object
    dc_mode: str
    dc_offset: complex
    dc_phase_error_model_rad: float
    max_step_rad: float
    step_margin_rad: float
    max_step_displacement_m: float
    step_limit_displacement_m: float
    absolute_ambiguity_m: float
    speed_limit_mps: float
    peak_speed_estimate_mps: float
    speed_ratio: float
    ambiguity_status: str
    noise: object
    noise_status: str
    noise_reason: str
    displacement_noise_std_m: float
    indicators: object
    conditions: str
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

    @property
    def t0_s(self) -> float:
        return float(self.t_s[0])

    def displacement_record(self):
        """The recovered displacement as a real `dsp_record.SampledRecord` (plain-array record: never certified; amplitude_spectrum / dsp_tone input)."""
        return _rec.from_arrays(np.asarray(self.displacement_m), self.fs_hz, self.t0_s)


def _dc_arg(dc):
    if isinstance(dc, str):
        if dc not in ("fit", "none"):
            raise MotionRefusal("dc", f"must be 'fit', 'none' or a complex offset, got {dc!r}")
        return dc, None
    if isinstance(dc, bool) or not isinstance(dc, (int, float, complex, np.number)) or not np.isfinite(complex(dc)):
        raise MotionRefusal("dc", f"must be 'fit', 'none' or a finite complex offset, got {type(dc).__name__}")
    return "declared", complex(dc)


def _noise_for(src, zc, noise_variance_v2, lam, variance_map=None):
    """(PhaseNoiseModel or None, status, reason, displacement std). Variance: the DECLARED total complex variance, else the record's Stage 7.3 information
    (dsp_tone.effective_noise_variance: sigma^2 + Delta^2/12 per channel when VALID)."""
    if noise_variance_v2 is not None:
        v = _num(noise_variance_v2, "noise_variance_v2", positive=True)
        if variance_map is not None:
            v = variance_map(v)
        source = "declared"
    elif isinstance(src, _rec.SampledRecord):
        nv = _tone.effective_noise_variance(src)
        if nv.status != "EVALUATED":
            return None, "NOT_EVALUATED", f"noise variance unknown: {nv.reason}", math.nan
        v, source = nv.variance_v2, nv.source
    else:
        return None, "NOT_EVALUATED", "noise variance unknown: declare noise_variance_v2 (the slow-time series carries no noise information)", math.nan
    amp = float(np.median(np.abs(zc)))
    try:
        nm = _ph.phase_noise_model(amp, v, wavelength_m=lam)
    except _LOWER as exc:
        raise _lift(exc) from exc
    if nm.status != "EVALUATED":
        return nm, "NOT_EVALUATED", nm.reason, math.nan
    return nm, "EVALUATED", f"variance {v:.6g} V^2 ({source})", float(nm.displacement_std_m)


def _core(src, z, t, dt, *, lam, lam_src, route, dc, dc_method, min_arc_rad, min_radius_over_noise, strict_dc, on_ambiguous, min_margin_fraction,
          declared_max_speed_mps, noise_variance_v2, variance_map, indicators_fn, extra_warnings):
    """Phase -> unwrap -> displacement for an I/Q record (`src` SampledRecord) or a slow-time series (`src` SlowTimeSeries)."""
    mode, dval = _dc_arg(dc)
    iq_rec = isinstance(src, _rec.SampledRecord)
    est = None
    try:
        if mode == "fit":
            comp = _ph.compensate_dc_offset(src, method=dc_method, min_arc_rad=min_arc_rad, min_radius_over_noise=min_radius_over_noise, strict=strict_dc)
            est, offset = comp.estimate, comp.offset
        elif mode == "declared":
            comp = _ph.compensate_dc_offset(src, offset=dval)
            offset = dval
        else:
            comp, offset = None, 0j
    except _LOWER as exc:
        hint = ("the static complex component cannot be identified from this arc; declare dc='none' (no static component, a HYPOTHESIS), a calibrated "
                "complex offset, or pass strict_dc=False to accept the weakly identified circle fit" if getattr(exc, "parameter", "") == "identifiability" else "")
        raise MotionRefusal("dc" if getattr(exc, "parameter", "") == "identifiability" else getattr(exc, "parameter", "dc"),
                            str(exc) + (f" ({hint})" if hint else "")) from exc
    zc = z - offset
    if comp is None:
        usrc = src
    elif iq_rec:
        usrc = _rec.from_arrays(np.asarray(zc), float(src.fs), float(src.t_s[0]))
    else:
        usrc = _st.slow_time_series_from_array(np.asarray(zc), float(src.t_rep_s), source="DC-compensated range-bin series")
    nv_decl = None                                  # the declared variance AT THE SAMPLES THE PHASE IS TAKEN FROM (E8TM-01: one value for the unwrap and the noise model)
    if noise_variance_v2 is not None:
        nv_decl = _num(noise_variance_v2, "noise_variance_v2", positive=True)
        if variance_map is not None:                # FMCW: per-sample fast-time variance -> range-bin variance (dsp_slowtime.range_bin_noise_variance)
            nv_decl = float(variance_map(nv_decl))
    try:
        un = _ph.unwrap_phase(usrc, on_ambiguous=on_ambiguous, min_margin_fraction=min_margin_fraction, wavelength_m=lam,
                              declared_max_speed_mps=declared_max_speed_mps, noise_variance_v2=nv_decl)
    except _LOWER as exc:
        raise _lift(exc) from exc
    phi = np.asarray(un.phase_unwrapped, dtype=float)
    pm = float(np.mean(phi))
    x = -(lam / (4.0 * math.pi)) * (phi - pm)
    nm, nst, nrs, nstd = _noise_for(src, zc, nv_decl, lam, None)
    maxstep = float(un.max_abs_step_rad)
    vpk = float(np.max(np.abs(np.diff(x)))) / dt
    vlim = float(un.speed_limit_mps)
    dcerr = math.nan
    if est is not None and math.isfinite(est.std_offset_re) and est.radius > 0.0:
        dcerr = math.hypot(est.std_offset_re, est.std_offset_im) / est.radius
    warns = list(extra_warnings) + list(un.warnings)
    if mode == "none":
        warns.append("dc='none': NO static complex component is removed (HYPOTHESIS); a static return or hardware offset would bias the phase excursion "
                     "(an offset of relative size e adds up to e rad of phase error and a spurious second harmonic)")
    if est is not None:
        warns.extend(est.warnings)
        if route.startswith("FMCW") or route == "SLOW_TIME_SERIES":
            warns.append("circle-fit offset on a range-bin series: the fit assumes a CONSTANT |a|; an amplitude modulation of the bin (range law, migration, window "
                         "effects) is absorbed into the offset (E3b oscillation example, max/min |z| = 1.15: |D| = 8 % of the radius, amplitude error 3.4 % against 5e-4 "
                         "with dc='none'); the radial residual does not reveal it. Use dc='none' when no static return is expected, or a declared offset")
    certified = bool(getattr(src.input_status, "input_certified", False))
    if not certified:
        warns.append(_rec.NOT_CERTIFIED_NOTE)
    warns = tuple(dict.fromkeys(warns))
    n = int(z.size)
    t_obs = n * dt
    cond = (f"valid iff every TRUE phase step is < pi (|dR/dt|max T_s < lambda / 4 = {vlim:.6g} m/s); observed max step {maxstep:.6g} rad (margin "
            f"{un.step_margin_rad:.6g} rad); T_obs = {t_obs:.6g} s: the oscillation needs >= {PERIODS_MIN:g} periods ({PERIODS_RECOMMENDED:g} recommended), "
            f"frequency resolution 1/T_obs = {1.0 / t_obs:.6g} Hz, f_s = {1.0 / dt:.6g} Hz > 2 f_m")
    res = DisplacementResult(
        _ro(t), _ro(x), _ro(phi), pm, _ro(np.abs(zc)), n, float(dt), float(1.0 / dt), float(t_obs), float(lam), lam_src, route, "MEAN_OF_RECOVERED_SERIES", un,
        est, {"fit": "FIT", "declared": "DECLARED", "none": "NONE"}[mode], complex(offset), dcerr, maxstep, float(un.step_margin_rad),
        lam * maxstep / (4.0 * math.pi), lam / 4.0, lam / 2.0, vlim, vpk, vpk / vlim,
        "AMBIGUOUS_STEPS_FLAGGED" if un.status != "UNWRAPPED" else "OBSERVED_STEPS_BELOW_LIMIT", nm, nst, nrs, nstd, None, cond, src.input_status,
        certified, warns, "x_hat = -(lambda / 4 pi)(phi_u - mean); valid under the unwrap hypothesis and the quasi-static echo (see `hypotheses`); the "
        "reference is the mean of the series")
    if indicators_fn is not None:
        object.__setattr__(res, "indicators", indicators_fn(res))
    return res


def displacement_from_cw_iq(record, *, wavelength_m, dc="fit", dc_method="circle_geometric", min_arc_rad=_ph.MIN_ARC_RAD,
                            min_radius_over_noise=_ph.MIN_RADIUS_OVER_NOISE, strict_dc=True, on_ambiguous="refuse",
                            min_margin_fraction=_ph.EDGE_FRACTION, declared_max_speed_mps=None, noise_variance_v2=None) -> DisplacementResult:
    """CW I/Q route. x_hat = -(lambda / 4 pi)(phi_u - mean phi_u) after the static complex component is removed (dc = 'fit': dsp_phase circle fit, REFUSED
    ('dc') when the arc is < min_arc_rad or the radius / noise < min_radius_over_noise unless strict_dc=False; dc = 'none': a HYPOTHESIS of no static
    component; dc = a complex number: a calibrated offset). The unwrap is explicit and refuses wrapped steps within on_ambiguous / min_margin_fraction of
    pi (dsp_phase.unwrap_phase; on_ambiguous='flag' returns a flagged result). A REAL record is REFUSED ('record'). `wavelength_m` is the declared CW wavelength.
    noise_variance_v2 = total complex noise variance (I + Q, V^2) enables the MODEL displacement noise std; without it the record's Stage 7.3 information is
    used when VALID, else NOT_EVALUATED. Consumes only the digitalized record."""
    rec = _record(record, "record", iq=True)
    lam = _num(wavelength_m, "wavelength_m", positive=True)
    z = np.asarray(rec.samples, dtype=complex)
    return _core(rec, z, np.asarray(rec.t_s, dtype=float), 1.0 / float(rec.fs), lam=lam, lam_src="DECLARED", route="CW_IQ", dc=dc, dc_method=dc_method,
                 min_arc_rad=min_arc_rad, min_radius_over_noise=min_radius_over_noise, strict_dc=strict_dc, on_ambiguous=on_ambiguous,
                 min_margin_fraction=min_margin_fraction, declared_max_speed_mps=declared_max_speed_mps, noise_variance_v2=noise_variance_v2,
                 variance_map=None, indicators_fn=None, extra_warnings=())


def displacement_from_slow_time(series, *, wavelength_m, time_s=None, dc="fit", dc_method="circle_geometric", min_arc_rad=_ph.MIN_ARC_RAD,
                                min_radius_over_noise=_ph.MIN_RADIUS_OVER_NOISE, strict_dc=True, on_ambiguous="refuse",
                                min_margin_fraction=_ph.EDGE_FRACTION, declared_max_speed_mps=None, noise_variance_v2=None) -> DisplacementResult:
    """Displacement from a complex slow-time series (`dsp_slowtime.SlowTimeSeries`: one range bin versus the chirp / sweep index, uniform interval T_rep),
    same chain as the CW route with the DECLARED effective wavelength (FMCW: `effective_wavelength_fmcw`; SFCW: the per-sweep range-bin series of
    dsp_sfcw with its effective wavelength c / (f0 + k_g df): built and verified by fmcwsim.dsp_sfcw_motion.displacement_from_sfcw, PB3). time_s = the instants of the samples (default m T_rep, relative to the first chirp)."""
    _no_truth(series, "series")
    if not isinstance(series, _st.SlowTimeSeries):
        raise MotionRefusal("series", f"must be a dsp_slowtime.SlowTimeSeries, got {type(series).__name__}")
    lam = _num(wavelength_m, "wavelength_m", positive=True)
    z = np.asarray(series.values, dtype=complex)
    dt = float(series.t_rep_s)
    t = np.arange(z.size, dtype=float) * dt if time_s is None else _time_axis(time_s, z.size, dt)
    return _core(series, z, t, dt, lam=lam, lam_src="DECLARED", route="SLOW_TIME_SERIES", dc=dc, dc_method=dc_method, min_arc_rad=min_arc_rad,
                 min_radius_over_noise=min_radius_over_noise, strict_dc=strict_dc, on_ambiguous=on_ambiguous, min_margin_fraction=min_margin_fraction,
                 declared_max_speed_mps=declared_max_speed_mps, noise_variance_v2=noise_variance_v2, variance_map=None, indicators_fn=None,
                 extra_warnings=())


def _time_axis(time_s, n, dt):
    t = np.asarray(time_s, dtype=float)
    if t.shape != (n,) or not np.all(np.isfinite(t)):
        raise MotionRefusal("time_s", f"must be a finite float array of shape ({n},)")
    tol = NUMERIC_TIME_TOL_EPS * _EPS * float(np.max(np.abs(t)) + dt)
    if not np.all(np.abs(np.diff(t) - dt) <= tol):
        raise MotionRefusal("time_s", f"the instants are not uniform with interval T_rep = {dt!r} s (max deviation "
                                      f"{float(np.max(np.abs(np.diff(t) - dt))):.3g} s > {tol:.3g} s): the oscillation fits need a uniform grid, nothing is interpolated")
    return t


def displacement_from_fmcw(source, *, t_rep_s, t_keep_start_s, t_keep_stop_s, slope_hz_per_s, wavelength_m=None, carrier_hz_at_window_centre=None,
                           ramp="sawtooth", bin_index=None, range_m=None, beat_sign=None, window="hann", n_fft=None, t_anchor_s=0.0, tau_max_s=None,
                           exclude_warm_up=True, c_mps=_dr.C0, time_correction=True, dc="fit", dc_method="circle_geometric", min_arc_rad=_ph.MIN_ARC_RAD,
                           min_radius_over_noise=_ph.MIN_RADIUS_OVER_NOISE, strict_dc=True, on_ambiguous="refuse", min_margin_fraction=_ph.EDGE_FRACTION,
                           declared_max_speed_mps=None, noise_variance_v2=None, taper_correction=False) -> DisplacementResult:
    """FMCW repeated-chirp route: dsp_tf.range_time_map (the explicit keep / exclusion / masked / warm-up policy of dsp_slowtime) -> the complex value of
    ONE range bin versus the chirp index (dsp_tf.range_bin_phase_series; default bin = the strongest outside the DC / Nyquist guard, or `bin_index` /
    `range_m`) -> the same phase chain as CW. Declare EXACTLY ONE of `wavelength_m` (the effective wavelength, see `effective_wavelength_fmcw`) or
    `carrier_hz_at_window_centre` (then lambda_eff = c / (f_c - S tau) with tau from the bin range). ramp: 'sawtooth' / 'triangle_up' (S > 0) or
    'triangle_down' (S < 0) - for a triangle give the keep window inside the up (down) segment and the signed slope; each ramp is an independent
    sequence with interval T_rep (one repetition). A real record needs the declared `beat_sign` (HYPOTHESIS: a wrong sign reverses the displacement); a
    declaration that contradicts the slope (beat_sign != -sign(S), f_b = -S tau + f_D) is REFUSED ('beat_sign') unless the recovered Doppler exceeds the line
    frequency (|f_D|max >= |f_b|, the only case where f_b can have the sign of S); a CORRECT declaration cannot be proved from a real record.
    TIME AXIS (`time_correction`, default True): the windowed bin phase of a Hann-weighted window carries the chirp-Doppler quadratic phase of the beat, phi'' = -4 pi S tau'
    (tau' = 2 v / c), so the reading belongs to the instant t_c + dt with dt = S sigma_w^2 / f_eff (sigma_w^2 = the variance of the window weights about the window centre,
    f_eff = c / lambda_eff): x_hat(t_c) = R(t_c + dt) to first order in v (DERIVED here; oracle in the tests: the exact Stage 3.3 phase, residual 1e-4 m -> 7e-6 m for
    f_m = 2 Hz, x_r = 3 cm in the scaled scene). dt > 0 on an up ramp, < 0 on a down ramp; the corrected axis is still the uniform T_rep grid. NOT a hardware statement.
    CONDITION (E8TM-03): this is exact only when the beat line sits ON the selected bin; for a line off the bin by Delta the effective variance is
    sum w cos(Delta u) u^2 / sum w cos(Delta u) < sigma_w^2 (DERIVED, first order, pure chirp line), so with the default (unpadded) n_fft the shift can be reduced by up to
    ~24 % (Hann, half a native bin); `FmcwIndicators.time_correction_offbin_loss_max` gives the worst-case lost fraction for the n_fft used and a warning is added when it
    exceeds OFFBIN_LOSS_WARN (2 %): zero pad to n_fft >= 16 x the window length (line <= 0.03 bin off). The amplitude slope of the beat (range law) adds a further
    scene-dependent off-bin phase that is not modelled.
    AMPLITUDE TAPER (PB3, `taper_correction`, default False = the behaviour above; DEMONSTRATED DEFECT of the flat-amplitude assumption): the derivations above (lambda_eff at the
    window centre, dt = S sigma_w^2 / f_eff) hold for a beat of constant amplitude over the kept window. If |beat(x)| = a(x) varies (the radar equation gives a ~ 1 / f_TX for the
    laboratory-like sweep: -17 % over the window), the bin phase is the g-weighted average, g = w a, and, by the same first-order cumulant argument as the SFCW fixed-bin phase law
    (build_ext/PB3), the reading belongs to the instant of the CENTROID of g: the effective carrier becomes f_TX(t_g - tau), t_g = t_c + shift (shift = (centroid of g - c_w) / f_s; the
    carrier moves by S shift, the displacement scale by the relative amount S shift / f_eff) and the time axis is t_g + S sigma_g^2 / f_eff with sigma_g^2 the variance of g about its
    centroid. Observed on the E5 -> ADC lab-like sawtooth (a ~ 1 / f_TX): S shift / f_eff = -1.04e-3 and the uncorrected amplitude error -1.04e-3 x_r; with the correction 7e-6 x_r.
    a(x) is MEASURED from the digitalized record: the mean |sample| over the kept chirps at each kept fast-time index (I/Q only: for a real record |x| is not the amplitude and
    taper_correction=True is REFUSED; a second strong line, a DC offset or noise bias it; first order). The shift is ALWAYS reported in the indicators (taper_carrier_shift_rel) and a
    warning is added when it exceeds TAPER_WARN_REL (0.05 %) and is not applied. With a DECLARED `wavelength_m` only the time axis is corrected (the declared wavelength is the caller's).
    Indicators (`.indicators`): Doppler ambiguity (lambda / (4 T_rep)), range migration (excursion and chirp step against the range cell), amplitude
    stability. noise_variance_v2 = per-sample complex fast-time variance (converted to the range bin by dsp_slowtime.range_bin_noise_variance)."""
    _no_truth(source, "source")
    if ramp not in ("sawtooth", "triangle_up", "triangle_down"):
        raise MotionRefusal("ramp", f"must be 'sawtooth', 'triangle_up' or 'triangle_down', got {ramp!r}")
    slope = _num(slope_hz_per_s, "slope_hz_per_s")
    if slope == 0.0:
        raise MotionRefusal("slope_hz_per_s", "must be non-zero")
    if (ramp == "triangle_down") != (slope < 0.0):
        raise MotionRefusal("slope_hz_per_s", f"ramp {ramp!r} needs the signed slope of that ramp ({'< 0' if ramp == 'triangle_down' else '> 0'}), got {slope!r}")
    if (wavelength_m is None) == (carrier_hz_at_window_centre is None):
        raise MotionRefusal("wavelength_m", "declare exactly one of wavelength_m and carrier_hz_at_window_centre")
    c = _num(c_mps, "c_mps", positive=True)
    try:
        rt = _tf.range_time_map(source, t_rep_s=t_rep_s, t_keep_start_s=t_keep_start_s, t_keep_stop_s=t_keep_stop_s, slope_hz_per_s=slope, window=window,
                                n_fft=n_fft, t_anchor_s=t_anchor_s, tau_max_s=tau_max_s, exclude_warm_up=exclude_warm_up, c_mps=c)
        rbp = _tf.range_bin_phase_series(rt, bin_index=bin_index, range_m=range_m, beat_sign=beat_sign)
    except _LOWER as exc:
        raise _lift(exc) from exc
    if not np.array_equal(np.asarray(rt.repetition_index), np.arange(int(rt.repetition_index[0]), int(rt.repetition_index[0]) + rt.n_chirps)):
        raise MotionRefusal("source", "the kept chirps are not consecutive repetitions: the slow-time series is not uniform and is never interpolated")
    dt = float(rt.t_rep_s)
    t = _time_axis(np.asarray(rbp.time_s, dtype=float), rt.n_chirps, dt)
    extra = list(rbp.warnings)
    if not isinstance(taper_correction, bool):
        raise MotionRefusal("taper_correction", "must be a bool")
    if taper_correction and not rt.is_iq:
        raise MotionRefusal("taper_correction", "the amplitude a(x) of the beat is measured from |sample|, which is the amplitude only for an I/Q record (a real record has |a cos(phi)|): "
                                                "REFUSED for a real record")
    w_k = np.asarray(rt.window, dtype=float)
    n_k = np.arange(w_k.size, dtype=float)
    fs_k = float(rt.fs_hz)
    tp_shift, tp_sig2, tp_xi, tp_ratio, g_k = math.nan, None, None, math.nan, None
    if rt.is_iq:                                                   # g = w a, a(x) = mean over the kept chirps of |sample| (digitalized data only)
        a_x = np.mean(np.abs(np.asarray(rt.matrix.data)), axis=0)
        if a_x.shape == w_k.shape and np.all(a_x > 0.0):
            g_k = w_k * a_x
            tp_xi = float(np.sum(g_k * n_k) / np.sum(g_k))
            tp_shift = (tp_xi - float(rt.window_centre_samples)) / fs_k
            tp_sig2 = float(np.sum(g_k * (n_k - tp_xi) ** 2) / np.sum(g_k)) / fs_k ** 2
            tp_ratio = float(np.max(a_x) / np.min(a_x))
    if taper_correction and tp_sig2 is None:
        raise MotionRefusal("taper_correction", "the mean |beat| over the kept chirps is zero at some kept sample: the amplitude taper cannot be measured")
    if wavelength_m is not None:
        lam, lsrc = _num(wavelength_m, "wavelength_m", positive=True), "DECLARED"
    else:
        rbin, how = max(float(rbp.bin_range_m), 0.0), "the selected bin range (grid value)"
        try:       # the refined apparent range of the line inside +-1 cell of the bin (median over the chirps) is far better than the FFT grid value
            tr = _tf.range_peak_track(rt, method="dtft_root", r_band_m=(rbin - rt.range_resolution_m, rbin + rt.range_resolution_m))
            ok = np.asarray(tr.status) == "EVALUATED"
            if np.any(ok):
                rbin, how = max(float(np.median(np.asarray(tr.range_m)[ok])), 0.0), "the median refined apparent range of the line (dsp_tf.range_peak_track)"
        except _LOWER:
            pass
        carrier_used = float(carrier_hz_at_window_centre) + (slope * tp_shift if taper_correction else 0.0)       # taper: the centroid of g, not the window centre
        lam = effective_wavelength_fmcw(carrier_used, slope, rbin, c_mps=c)
        lsrc = f"DERIVED from carrier_hz_at_window_centre: c / (f_c - S tau), tau = 2 R / c with R = {rbin:.6g} m ({how})"
        if taper_correction:
            lsrc += f"; carrier moved by S x taper shift = {slope * tp_shift:.6g} Hz (centroid of w |beat|, PB3)"
    z = np.asarray(rbp.series.values, dtype=complex)
    if not isinstance(time_correction, bool):
        raise MotionRefusal("time_correction", "must be a bool")
    sig2 = float(np.sum(w_k * (n_k - rt.window_centre_samples) ** 2) / np.sum(w_k)) / float(rt.fs_hz) ** 2     # weighted variance of the window [s^2]
    sig2_use, shift_use = (tp_sig2, tp_shift) if taper_correction else (sig2, 0.0)
    dt_corr = (slope * sig2_use * lam / c if time_correction else 0.0) + shift_use                              # = S sigma^2 / f_eff (DERIVED) + the taper shift of the centroid
    n_fft_used = int(rt.profiles.n_fft)
    offbin_loss = (_offbin_time_correction_loss(g_k, tp_xi, n_fft_used) if taper_correction
                   else _offbin_time_correction_loss(w_k, float(rt.window_centre_samples), n_fft_used))
    tp_rel = slope * tp_shift / (c / lam) if math.isfinite(tp_shift) else math.nan
    if not taper_correction and math.isfinite(tp_rel) and abs(tp_rel) > TAPER_WARN_REL:
        extra.append(f"AMPLITUDE TAPER of the beat across the kept window (max/min |beat| = {tp_ratio:.4g}): the g = w a centroid is {tp_shift:+.6g} s from the window centre, "
                     f"so ignoring it changes the effective carrier (the displacement scale) by {tp_rel:+.3g} (first order, DERIVED) and the time axis by {tp_shift:+.3g} s; "
                     "pass taper_correction=True to apply it (I/Q only)")
    if time_correction:
        if not (offbin_loss <= OFFBIN_LOSS_WARN):          # also true for NaN
            extra.append(f"time correction EXACT ONLY WITH THE BEAT LINE ON THE SELECTED BIN: with n_fft = {n_fft_used} (window of {w_k.size} samples) the line may be up to "
                         f"{0.5 * w_k.size / n_fft_used:.3g} native bins off and the effective shift is then reduced by up to {offbin_loss:.3g} of "
                         f"{dt_corr:.6g} s (first order, pure chirp line); zero pad to n_fft >= {int(math.ceil(16 * w_k.size))} (line <= 0.03 bin off) or treat the correction as an upper bound")
    if time_correction or taper_correction:
        t = t + dt_corr
        extra.append(f"time axis = window centre + {dt_corr:.6g} s (= S sigma^2 / f_eff: the chirp-Doppler quadratic phase 4 pi S tau' of the beat shifts "
                     "the window-weighted bin phase to a later instant on an up ramp, earlier on a down ramp; DERIVED, first order in v"
                     + (f"; sigma^2 and the centre are those of g = w |beat| (taper_correction), shift {tp_shift:+.6g} s" if taper_correction else "") + ")")
    if not rt.is_iq:
        extra.append(f"real record: the sign of the displacement rests on the DECLARED beat_sign = {int(beat_sign):+d} (hypothesis)")
    vmap = None
    if noise_variance_v2 is not None:
        vmap = lambda v: float(_st.range_bin_noise_variance(v, rt.window, rt.matrix.n_fast))   # noqa: E731

    def indicators(res):
        x = np.asarray(res.displacement_m)
        cell = float(rt.range_resolution_m)
        exc = float(np.max(x) - np.min(x))
        step = float(np.max(np.abs(np.diff(x))))
        try:
            mig = _st.range_migration(max(res.peak_speed_estimate_mps, 0.0), rt.matrix, slope, c)
        except _LOWER:
            mig = None
        vlim = float(_dr.doppler_nyquist_velocity(lam, dt))
        if declared_max_speed_mps is not None:
            dec = "UNAMBIGUOUS_UNDER_DECLARED_BOUND" if float(declared_max_speed_mps) < vlim else "AMBIGUOUS"
        else:
            dec = "UNKNOWN_BOUND"
        mag = np.asarray(res.magnitude_v)
        mr = float(np.max(mag) / np.min(mag)) if float(np.min(mag)) > 0.0 else math.inf
        svr = 2.0 * abs(slope) * exc / (c * (c / lam))
        return FmcwIndicators(int(rbp.map_bin_index), float(rbp.bin_range_m), float(rbp.bin_freq_hz), rbp.selection, tuple(rbp.guard_flags), cell, exc,
                              exc / cell, step, step / cell, "MIGRATES" if exc > cell else "WITHIN_CELL", mig, vlim, res.peak_speed_estimate_mps, dec, mr,
                              ramp, slope, dt, lsrc, float(dt_corr), float(sig2), float(svr),
                              "stop-and-hop slow time; one sample per chirp; excursion is the peak-to-peak of the RECOVERED motion (an "
                              "estimate); the slow-time model no longer holds when the target leaves the range cell; scale_variation_rel = 2 |S| x_pp / (c f_eff) "
                              "is the relative variation of the phase sensitivity over the excursion (the quadratic range-video phase: a first-order scale / "
                              "second-harmonic distortion of x_hat); time_correction_offbin_loss_max = fraction of time_correction_s lost when the beat line is half a grid step off "
                              "the selected bin (first order, pure chirp line)", time_correction_offbin_loss_max=float(offbin_loss), taper_applied=bool(taper_correction),
                              taper_centroid_shift_s=float(tp_shift), taper_carrier_shift_rel=float(tp_rel), taper_amplitude_ratio=float(tp_ratio))

    out = _core(rbp.series, z, t, dt, lam=lam, lam_src=lsrc, route="FMCW_SLOW_TIME_" + ramp.upper(), dc=dc, dc_method=dc_method, min_arc_rad=min_arc_rad,
                min_radius_over_noise=min_radius_over_noise, strict_dc=strict_dc, on_ambiguous=on_ambiguous, min_margin_fraction=min_margin_fraction,
                declared_max_speed_mps=declared_max_speed_mps, noise_variance_v2=noise_variance_v2, variance_map=vmap, indicators_fn=indicators,
                extra_warnings=extra)
    if not rt.is_iq:
        _check_real_beat_sign(int(beat_sign), slope, float(rbp.bin_freq_hz), 2.0 * out.peak_speed_estimate_mps / lam)
    return out


def _check_real_beat_sign(beat_sign, slope, bin_freq_hz, f_doppler_max_hz):
    """E8TM-05. REFUSES ('beat_sign') a declared sign of a REAL FMCW record that contradicts the physics fixed by the declared slope. DERIVED: f_b = -S tau + f_D
    (tau > 0), so sign(f_b) = -sign(S) unless |f_D| > |S tau|; a declaration beat_sign = +sign(S) therefore needs |f_D| = |f_b| + |S tau| >= |f_b| = the bin
    frequency (the real record shows only |f_b|). The largest |f_D| is estimated from the recovered series itself (2 |v|max / lambda, sign independent, digitalized
    data only): when it is below the bin frequency the declaration is impossible and the displacement would silently change sign. First-order Doppler (lambda_eff
    for lambda); the check cannot prove a correct declaration, it refuses an impossible one."""
    if beat_sign == (-1 if slope > 0.0 else 1):
        return
    if not f_doppler_max_hz >= bin_freq_hz:
        raise MotionRefusal("beat_sign", f"declared beat_sign = {beat_sign:+d} contradicts the slope S = {slope:g} Hz/s: for a target at positive range f_b = -S tau + f_D has "
                                         f"the sign of -S unless |f_D| > S tau; the line is at |f_b| = {bin_freq_hz:.6g} Hz but the recovered motion has |f_D|max = "
                                         f"{f_doppler_max_hz:.6g} Hz < |f_b|, so the declaration is impossible and would reverse the sign of the whole displacement; "
                                         f"declare beat_sign = {-1 if slope > 0.0 else 1:+d}")


# --------------------------------------------------------------------------------------------------- motion input view
@dataclass(frozen=True, eq=False)
class _Motion:
    x: np.ndarray
    fs: float
    dt: float
    t0: float
    n: int
    t_obs: float
    lam: object
    noise_std: float
    noise_note: str
    status: object
    certified: bool
    warnings: tuple
    rec: object


def _motion(obj, name="displacement", noise_std_m=None):
    _no_truth(obj, name)
    if isinstance(obj, DisplacementResult):
        x = np.asarray(obj.displacement_m, dtype=float)
        std, note = obj.displacement_noise_std_m, obj.noise_reason if obj.noise_status == "EVALUATED" else "NOT_EVALUATED: " + obj.noise_reason
        if noise_std_m is not None:
            std, note = _num(noise_std_m, "noise_std_m", positive=True), "declared noise_std_m (hypothesis of the caller)"
        rec = _rec.from_arrays(x, obj.fs_hz, obj.t0_s)
        return _Motion(x, obj.fs_hz, obj.dt_s, obj.t0_s, obj.n, obj.t_obs_s, obj.wavelength_m, float(std), note, obj.input_status, obj.input_certified,
                       tuple(obj.warnings), rec)
    if isinstance(obj, _rec.SampledRecord):
        if obj.is_iq:
            raise MotionRefusal(name, "an I/Q record is not a displacement: recover it first (displacement_from_cw_iq / displacement_from_fmcw)")
        std = math.nan if noise_std_m is None else _num(noise_std_m, "noise_std_m", positive=True)
        note = "NOT_EVALUATED: displacement noise std not declared (noise_std_m)" if noise_std_m is None else "declared noise_std_m (hypothesis of the caller)"
        return _Motion(np.asarray(obj.samples, dtype=float), float(obj.fs), 1.0 / float(obj.fs), float(obj.t_s[0]), int(obj.N), float(obj.T_obs), None, std,
                       note, obj.input_status, obj.input_certified, tuple(obj.warnings), obj)
    raise MotionRefusal(name, f"must be a DisplacementResult or a real dsp_record.SampledRecord of displacements [m], got {type(obj).__name__}")


# ------------------------------------------------------------------------------------------------------ spectrum
@dataclass(frozen=True)
class HarmonicLine:
    """Harmonic k f_peak of the recovered motion: amplitude_m (windowed DTFT maximum within +-1 bin of k f_peak, read at the exact frequency, one-sided
    scaling), ratio_db to the fundamental, status ABOVE_FLOOR (> HARMONIC_FLOOR_FACTOR x the median amplitude outside the lines) / BELOW_FLOOR /
    NOT_EVALUATED (above Nyquist, reason). A harmonic of the RECOVERED motion is not necessarily a harmonic of the target: a residual DC offset, a wrong
    unwrap or a non-sinusoidal motion all create them."""
    order: int
    frequency_hz: float
    amplitude_m: float
    ratio_db: float
    status: str
    reason: str


@dataclass(frozen=True, eq=False)
class MotionSpectrum:
    """One-sided amplitude spectrum of the recovered motion in METRES (dsp_spectrum.amplitude_spectrum with `window_name`, zero padded to n_fft): freq_hz,
    amplitude_m. resolution_hz = f_s / N = 1 / T_obs (the physical frequency resolution of the record, independent of zero padding); bin_spacing_hz = f_s / N
    (the analysis bin of the unpadded DFT); grid_spacing_hz = f_s / n_fft (the interpolation grid, NOT a resolution); pad_factor = n_fft / N; enbw_bins.
    peak_*: the strongest line outside the DC guard (null-to-null half width of the window, guard_bins) on the grid; peak_hz / peak_amplitude_m the
    interpolated values (3-point parabola of log magnitude; the amplitude is the grid value corrected by the exact scalloping loss of the window at the
    interpolated offset); interpolation_bias_bound_hz = dsp_range.parabolic_bias_bound_bins x f_s / N: bounds ONLY the parabolic-interpolation error of
    the peak relative to the MAXIMUM of the windowed spectrum of a noise-free SINGLE COMPLEX line (the image at -f and the DC term are NOT in that
    derivation: it does not bound |peak_hz - f_true| of a real displacement record, E8TM-02). The real-record effects are added in
    leakage_bias_bound_hz (first-order shift of that maximum by the image at -f and by the DC term of the mean-removed record, DERIVED in
    `_leakage_bias_bound_hz`; NaN = NOT_EVALUATED, reason in peak_bias_note) and peak_bias_bound_hz = interpolation_bias_bound_hz + leakage_bias_bound_hz:
    the bound for |peak_hz - f_true| of one noise-free real sinusoid (+ constant), first order in the leakage, symmetric window; status COARSE_ONLY when
    a neighbour is not usable. harmonics: HarmonicLine for k = 2 ... n_harmonics. noise_floor_median_m: median amplitude
    outside the lines (descriptive). zero_padding_statement says what padding does and does not do. input flags carried."""
    freq_hz: np.ndarray
    amplitude_m: np.ndarray
    window_name: str
    n: int
    n_fft: int
    pad_factor: float
    fs_hz: float
    t_obs_s: float
    resolution_hz: float
    bin_spacing_hz: float
    grid_spacing_hz: float
    enbw_bins: float
    guard_bins: float
    peak_grid_hz: float
    peak_grid_amplitude_m: float
    peak_hz: float
    peak_amplitude_m: float
    peak_status: str
    interpolation: str
    interpolation_bias_bound_hz: float
    harmonics: tuple
    noise_floor_median_m: float
    zero_padding_statement: str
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
    leakage_bias_bound_hz: float = math.nan
    peak_bias_bound_hz: float = math.nan
    peak_bias_note: str = ""


def _leakage_bias_bound_hz(w, centre, kind, fs, f_hz, amp_m, mean_m, f_min_hz):
    """(bound [Hz], note): first-order bound of the shift of the MAXIMUM of the windowed amplitude spectrum of one real sinusoid (+ constant, sample mean removed
    or not) from its true frequency, caused by the two other spectral terms (DERIVED here; oracle: the exact scipy spectrum, tests). With the window symmetric about
    its centre c (u_k = (k - c)/f_s), the record y = A cos(2 pi f t + theta) + c0 has, after removing the common linear phase exp(-j 2 pi nu c / f_s), the transform
        X(nu) = (A/2) sum_k w_k [e^{j th} K(nu - f) + e^{-j th} K(nu + f) + q K(nu)],   K(nu) = sum_k w_k cos(2 pi nu u_k) / sum_k w_k  (REAL),
    q = 2 c0 / A (real, th the phase at the window centre), so |X|^2 is a function of three real kernels and the maximum near f sits at delta solving
    d|X|^2/d nu = 0. To first order in delta / (1/T)
    and keeping the products of the leakage terms:   |delta| <= (1 + e) d / (|K''(0)| (1 - e)),   e = |K(2f)| + |q| |K(f)|,   d = |K'(2f)| + |q| |K'(f)|.
    |q| <= 2 (|mean| + A_hat / (N |sin(pi f / f_s)|)) / A_hat: the unwindowed sample mean of one sinusoid is bounded by the Dirichlet kernel 1 / |sin(pi f / f_s)|
    (the constant c0 itself is unknown, only the observed mean is). NaN (NOT_EVALUATED) for an asymmetric window (the real-kernel form does not hold), when
    e >= 1 (the leakage is not small), without a positive amplitude, or when the line lies closer to DC than f_min_hz = (guard + 1) x 1 / T_obs (the DC main lobe
    overlaps the line: the first-order terms are not enough; observed: the bound is exceeded by up to 3x for a Blackman line at 1.5-3 bins). A_hat, f are the
    ESTIMATES of the interpolated peak. FIRST ORDER, not a certified bound: inside the validity domain the exact scipy spectrum gave |peak - f| / bound <= 0.98
    (tests, 3 windows x phases x constants x 2 - 6 periods)."""
    if "exact" not in kind or not (amp_m > 0.0 and f_hz > 0.0):
        return math.nan, ("leakage bound NOT_EVALUATED: " + ("the window is not symmetric about a sample centre (real-kernel derivation does not hold)"
                                                             if "exact" not in kind else "no positive peak amplitude / frequency"))
    if f_hz < f_min_hz:
        return math.nan, (f"leakage bound NOT_EVALUATED: f = {f_hz:.6g} Hz < {f_min_hz:.6g} Hz = (guard + 1) bins of this window: the DC lobe overlaps the line "
                          "(observe more periods)")
    n = w.size
    u = (np.arange(n, dtype=float) - centre) / fs
    s = float(np.sum(w))
    a = _TWO_PI * u
    k = lambda nu: float(np.sum(w * np.cos(a * nu)) / s)                    # noqa: E731
    dk = lambda nu: float(-np.sum(w * a * np.sin(a * nu)) / s)               # noqa: E731
    k2 = abs(float(-np.sum(w * a * a) / s))
    sn = abs(math.sin(math.pi * f_hz / fs))
    if not sn > 0.0 or not k2 > 0.0:
        return math.nan, "leakage bound NOT_EVALUATED: sin(pi f / f_s) = 0 or a degenerate window"
    q = 2.0 * (abs(mean_m) + amp_m / (n * sn)) / amp_m
    e = abs(k(2.0 * f_hz)) + q * abs(k(f_hz))
    d = abs(dk(2.0 * f_hz)) + q * abs(dk(f_hz))
    if not e < 1.0:
        return math.nan, f"leakage bound NOT_EVALUATED: the image + DC leakage e = {e:.3g} >= 1 (the line is too close to DC for this record length)"
    return float((1.0 + e) * d / (k2 * (1.0 - e))), (f"first-order image (-f) and DC leakage shift of the spectral maximum: e = {e:.3g}, |q| <= {q:.3g}; "
                                                    "single noise-free real sinusoid, symmetric window")


def motion_spectrum(displacement, *, window="hann", n_fft=None, interpolation="log", n_harmonics=4) -> MotionSpectrum:
    """Amplitude spectrum of the recovered motion and its peak with interpolation (see `MotionSpectrum`). window: a dsp_window name (periodic form).
    n_fft default 8 N; n_fft < N is refused (dsp_spectrum). interpolation 'log' (3-point parabola of the log magnitude; EXACT given the kernel, deterministic
    bias bounded by dsp_range) or 'none'. The mean of x_hat is zero by construction; a non-integer number of periods leaves leakage near DC, which the DC
    guard excludes from the peak search. Consumes only the recovered motion (digitalized data)."""
    m = _motion(displacement)
    if window not in _win.WINDOW_NAMES:
        raise MotionRefusal("window", f"must be one of {_win.WINDOW_NAMES}, got {window!r}")
    if interpolation not in ("log", "none"):
        raise MotionRefusal("interpolation", f"must be 'log' or 'none', got {interpolation!r}")
    if isinstance(n_harmonics, bool) or not isinstance(n_harmonics, (int, np.integer)) or n_harmonics < 1:
        raise MotionRefusal("n_harmonics", "must be an integer >= 1")
    n = m.n
    try:
        w = _win.make_window(window, n)
        nfft = DEFAULT_PAD * n if n_fft is None else int(n_fft)
        sp = _sp.amplitude_spectrum(m.x, m.fs, w, n_fft=nfft, onesided=True)
    except _LOWER as exc:
        raise _lift(exc) from exc
    f, a = np.asarray(sp.freq_hz), np.asarray(sp.values)
    res = m.fs / n
    guard = float(len(_win.cosine_series(window)))
    search = (f >= guard * res) & (f <= 0.5 * m.fs - guard * res)
    if not np.any(search):
        raise MotionRefusal("record", f"no frequency bin outside the DC / Nyquist guard of {guard:g} bins: the record is too short for window {window!r}")
    idx = np.flatnonzero(search)
    j = int(idx[int(np.argmax(a[idx]))])
    h = m.fs / nfft
    warns = list(m.warnings)
    p_hat, status = 0.0, "EVALUATED"
    if interpolation == "log" and 0 < j < a.size - 1 and min(a[j - 1], a[j], a[j + 1]) > 1.0e-6 * a[j]:
        l0, l1, l2 = np.log(a[j - 1]), np.log(a[j]), np.log(a[j + 1])
        den = l0 - 2.0 * l1 + l2
        if den < 0.0:
            p_hat = 0.5 * (l0 - l2) / den
        else:
            status = "COARSE_ONLY"
    elif interpolation == "log":
        status = "COARSE_ONLY"
    if interpolation == "none":
        status = "COARSE_ONLY"
    f_hat = float(f[j] + p_hat * h)
    off_bins = abs(p_hat * h) / res
    scal = _rg.scalloping_loss_db(window, off_bins, n=n)
    amp_hat = float(a[j] * 10.0 ** (scal / 20.0))
    bound_bins = _rg.parabolic_bias_bound_bins(window, n=n, grid_step_bins=n / nfft, mode="log")
    bias_hz = float(bound_bins * res) if math.isfinite(bound_bins) else math.nan
    try:
        cw, ckind = _tf.window_centre_index(w)
    except _LOWER:
        cw, ckind = 0.0, "no centre"
    leak_hz, leak_note = _leakage_bias_bound_hz(np.asarray(w, dtype=float), cw, ckind, m.fs, f_hat, amp_hat, float(np.mean(m.x)),
                                             (guard + 1.0) * res)
    if status != "EVALUATED":
        peak_bias_hz, peak_note = math.nan, "peak_bias_bound_hz NOT_EVALUATED: the peak is COARSE_ONLY (grid value or no usable parabola): the error is the grid step"
    elif math.isfinite(leak_hz) and math.isfinite(bias_hz):
        peak_bias_hz, peak_note = bias_hz + leak_hz, "peak_bias_bound_hz = interpolation_bias_bound_hz + leakage_bias_bound_hz; " + leak_note
    else:
        peak_bias_hz = math.nan
        peak_note = ("peak_bias_bound_hz NOT_EVALUATED: " + (leak_note if not math.isfinite(leak_hz) else "the interpolation bias bound is not finite"))
    xw = m.x * w
    sw = float(np.sum(w))
    harm = []
    # noise floor: median outside +-guard bins of the lines (and the DC guard)
    mask = search.copy()
    for k in range(1, n_harmonics + 1):
        mask &= np.abs(f - k * f_hat) > (guard + 1.0) * res
    floor = float(np.median(a[mask])) if np.count_nonzero(mask) >= 8 else math.nan
    for k in range(2, n_harmonics + 1):
        fk = k * f_hat
        if fk > 0.5 * m.fs - guard * res:
            harm.append(HarmonicLine(k, fk, math.nan, math.nan, "NOT_EVALUATED", f"k f_peak = {fk:.6g} Hz is within the Nyquist guard (f_s/2 = {0.5 * m.fs:.6g} Hz)"))
            continue
        grid = fk + np.linspace(-1.0, 1.0, 129) * res
        val = 2.0 * np.abs(_sp.dtft_direct(xw, grid, m.fs)) / sw
        ak = float(np.max(val))
        st = "NOT_EVALUATED" if not math.isfinite(floor) else ("ABOVE_FLOOR" if ak > HARMONIC_FLOOR_FACTOR * floor else "BELOW_FLOOR")
        why = "" if math.isfinite(floor) else "too few bins outside the lines to estimate a floor"
        harm.append(HarmonicLine(k, fk, ak, 20.0 * math.log10(ak / amp_hat) if ak > 0.0 else -math.inf, st, why))
    stmt = (f"zero padding to n_fft = {nfft} (x{nfft / n:.4g}) interpolates the DFT on a grid of {h:.6g} Hz; the frequency RESOLUTION stays 1/T_obs = "
            f"{res:.6g} Hz and two lines closer than that window's main lobe are not separated by padding")
    return MotionSpectrum(_ro(f), _ro(a), window, n, int(nfft), nfft / n, m.fs, m.t_obs, res, res, h, float(sp.enbw_bins), guard, float(f[j]), float(a[j]),
                          f_hat, amp_hat, status, interpolation, bias_hz, tuple(harm), floor, stmt, m.status, m.certified, tuple(warns),
                          "the amplitude spectrum of the RECOVERED motion (not of the raw signal); peak interpolation is exact only for one noise-free line; "
                          "harmonics may be artefacts of the recovery (DC offset, unwrap) as well as of the motion",
                          leakage_bias_bound_hz=float(leak_hz), peak_bias_bound_hz=float(peak_bias_hz), peak_bias_note=peak_note)


# ------------------------------------------------------------------------------------------------------ uncertainty
@dataclass(frozen=True)
class MotionUncertainty:
    """The uncertainty quantities of an oscillation estimate, as DIFFERENT quantities (never merged):
    PHYSICAL: frequency_resolution_hz = 1 / T_obs, period_s, periods; displacement ambiguity: step_limit_displacement_m = lambda / 4 per sample (phase
    step pi), absolute_ambiguity_m = lambda / 2 (one wrapped phase fixes the displacement only modulo lambda / 2).
    GRID: bin_spacing_hz = f_s / N; grid_spacing_hz = f_s / n_fft (None without a spectrum); pad_factor; zero padding does NOT improve the resolution.
    INTERPOLATION: interpolation_bias_bound_hz (deterministic bound of the parabolic peak interpolation of ONE complex line relative to the spectral maximum; None
    without a spectrum); peak_bias_bound_hz (that + the first-order image / DC leakage shift of the maximum of a real record: the bound of |peak_hz - f_true| of
    one noise-free sinusoid; None without a spectrum, NaN when NOT_EVALUATED, see MotionSpectrum.peak_bias_note).
    ESTIMATOR (CRB-type MODEL, status EVALUATED / NOT_EVALUATED with reason): displacement_noise_std_m (sigma_x per sample), crb_std_f_hz,
    crb_std_amplitude_m, crb_std_phase_rad (the phase of R = R_mean + x_r sin(2 pi f (t - t_ref) + phi), covariance with f included). Hypotheses: white
    Gaussian displacement noise of the stated std, one real sinusoid + constant, unbiased estimators, NLS threshold N SNR_line >= 50 (EMPIRICAL, dsp_tone);
    the std of the recovered displacement does NOT include unwrap errors or an unidentified DC offset."""
    frequency_resolution_hz: float
    period_s: float
    periods: float
    step_limit_displacement_m: object
    absolute_ambiguity_m: object
    bin_spacing_hz: float
    grid_spacing_hz: object
    pad_factor: object
    interpolation_bias_bound_hz: object
    estimator_status: str
    estimator_reason: str
    displacement_noise_std_m: float
    crb_std_f_hz: float
    crb_std_amplitude_m: float
    crb_std_phase_rad: float
    n_params: int
    hypotheses: str
    different_quantities: str = ("resolution, wrap ambiguity, grid spacing, interpolation bias bound and the CRB-type estimator uncertainty answer different "
                                 "questions and are reported separately; none is a certified accuracy bound")
    label: str = LABEL
    kinds: MappingProxyType = KINDS
    units: MappingProxyType = UNITS
    peak_bias_bound_hz: object = None


def _fisher_inverse(a, var, fs, n, f, th0, fit_dc):
    """Inverse Fisher matrix of (A, theta0, f[, c]) of x[k] = A cos(2 pi f k / fs + theta0) + c in white Gaussian noise of variance `var` (the same
    construction as dsp_tone.crb_frequency_exact, of which only the (f, f) element is public here; its (f, f) element is checked against dsp_tone in the
    tests)."""
    kk = np.arange(n, dtype=float)
    psi = _TWO_PI * f * kk / fs + th0
    g = [np.cos(psi), -a * np.sin(psi), -a * np.sin(psi) * (_TWO_PI * kk / fs)]
    if fit_dc:
        g.append(np.ones(n))
    gg = np.vstack(g)
    return np.linalg.inv(gg @ gg.T / var)


def motion_uncertainty(fit, spectrum=None) -> MotionUncertainty:
    """The separate uncertainty quantities (see `MotionUncertainty`) of an `OscillationFit`, with the grid / interpolation entries of a `MotionSpectrum`
    when given. Reads only the fit and the spectrum (estimates)."""
    if not isinstance(fit, OscillationFit):
        raise MotionRefusal("fit", f"must be an OscillationFit, got {type(fit).__name__}")
    if spectrum is not None and not isinstance(spectrum, MotionSpectrum):
        raise MotionRefusal("spectrum", "must be a MotionSpectrum or None")
    lam = fit.wavelength_m
    crb = fit.crb
    na = lambda why: MotionUncertainty(  # noqa: E731
        fit.frequency_resolution_hz, 1.0 / fit.f_hz, fit.periods, None if lam is None else lam / 4.0, None if lam is None else lam / 2.0,
        fit.bin_spacing_hz, None if spectrum is None else spectrum.grid_spacing_hz, None if spectrum is None else spectrum.pad_factor,
        None if spectrum is None else spectrum.interpolation_bias_bound_hz, "NOT_EVALUATED", why, fit.noise_std_m, math.nan, math.nan, math.nan,
        fit.n_params, HYPOTHESES["crb"], peak_bias_bound_hz=None if spectrum is None else spectrum.peak_bias_bound_hz)
    if crb is None or crb.status != "EVALUATED" or crb.comparison_status != "EVALUATED":
        return na(("no CRB result" if crb is None else (crb.reason or crb.comparison_reason)))
    var = fit.noise_std_m ** 2
    inv = _fisher_inverse(fit.amplitude_m, var, fit.fs_hz, fit.n, fit.f_hz, fit.theta0_rad, fit.n_params == 4)
    dt0 = fit.t_ref_s - fit.t0_s
    k = _TWO_PI * dt0
    var_phi = inv[1, 1] + k * k * inv[2, 2] + 2.0 * k * inv[1, 2]
    return MotionUncertainty(
        fit.frequency_resolution_hz, 1.0 / fit.f_hz, fit.periods, None if lam is None else lam / 4.0, None if lam is None else lam / 2.0, fit.bin_spacing_hz,
        None if spectrum is None else spectrum.grid_spacing_hz, None if spectrum is None else spectrum.pad_factor,
        None if spectrum is None else spectrum.interpolation_bias_bound_hz, "EVALUATED", "", fit.noise_std_m, float(crb.crb_std_hz), math.sqrt(float(inv[0, 0])),
        math.sqrt(float(var_phi)), fit.n_params, HYPOTHESES["crb"], peak_bias_bound_hz=None if spectrum is None else spectrum.peak_bias_bound_hz)


# ------------------------------------------------------------------------------------------------------ sinusoid fit
@dataclass(frozen=True, eq=False)
class OscillationFit:
    """Least-squares sinusoid fit to the recovered displacement: x_hat(t) ~ x_r sin(2 pi f (t - t_ref) + phi_m) + c (n_params = 4: x_r, f, phi_m and the
    constant c = dc_m; 3: no constant, only when the series is known to have zero mean, e.g. an integer number of periods). dsp_tone.fit_tone (global NLS
    in the `bracket_hz`, then Brent) - the frequency is searched, never assumed. f_hz, amplitude_m = x_r (>= 0), phase_rad = phi_m at t_ref_s (default the
    first sample), dc_m, theta0_rad (cos phase at the first sample, the dsp_tone parameter), beta_rad = 4 pi x_r / lambda, peak_speed_mps = 2 pi f x_r,
    peak_doppler_hz = 2 peak_speed / lambda (f_D max). The residual (realization) and its rms / sigma_hat (corrected for the fitted parameters) / peak and
    the explained fraction are recorded. `conditions` = ObservationConditions at the ESTIMATED f_hz and x_r; status EVALUATED / INSUFFICIENT_OBSERVATION
    (periods < 3) / SUSPECT (the optimizer or a bracket-edge warning). crb = dsp_tone.CRBResult of the frequency (None without a noise std);
    `uncertainty` = motion_uncertainty(self). The recovered motion is delayed by about R / c with respect to the reception instants (quasi-static)."""
    f_hz: float
    amplitude_m: float
    phase_rad: float
    theta0_rad: float
    dc_m: object
    t_ref_s: float
    t0_s: float
    n_params: int
    beta_rad: object
    peak_speed_mps: float
    peak_doppler_hz: object
    wavelength_m: object
    residual_m: np.ndarray
    residual_rms_m: float
    sigma_hat_m: float
    residual_peak_m: float
    explained_fraction: float
    n: int
    fs_hz: float
    dt_s: float
    t_obs_s: float
    periods: float
    frequency_resolution_hz: float
    bin_spacing_hz: float
    bracket_hz: tuple
    bracket_source: str
    conditions: ObservationConditions
    tone: object
    noise_std_m: float
    noise_note: str
    crb: object
    status: str
    uncertainty: object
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


def _wrap(a):
    return float(_dr.wrap_phase(a))


def fit_oscillation(displacement, *, n_params=4, f_bracket_hz=None, t_ref_s=None, noise_std_m=None) -> OscillationFit:
    """Fit f, x_r, phi_m (and the constant) of a sinusoid to the recovered motion (see `OscillationFit`). `displacement`: a DisplacementResult or a
    real SampledRecord of displacements [m]. f_bracket_hz = (lo, hi): the NLS search interval (a DECLARED prior, e.g. (0.1, 0.4) Hz for the 0.2 Hz
    laboratory case); None -> the interpolated spectral peak of `motion_spectrum` +- 1.5 bins (a data-derived coarse estimate; REFUSED when the peak is
    at the DC guard). n_params 4 (default, with the constant) or 3. REFUSED ('observation_time') when f T_obs < 1. noise_std_m = DECLARED displacement
    noise std (overrides the MODEL std of a DisplacementResult); without any noise std the CRB-type values are NOT_EVALUATED. Consumes only the
    recovered (digitalized) motion; never a true displacement."""
    m = _motion(displacement, noise_std_m=noise_std_m)
    if n_params not in (3, 4):
        raise MotionRefusal("n_params", f"must be 3 or 4, got {n_params!r}")
    if m.n < 8:
        raise MotionRefusal("record", f"N = {m.n} < 8 samples")
    t_ref = m.t0 if t_ref_s is None else _num(t_ref_s, "t_ref_s")
    res = m.fs / m.n
    warns = list(m.warnings)
    if f_bracket_hz is None:
        sp = motion_spectrum(displacement if isinstance(displacement, DisplacementResult) else m.rec, window="hann")
        lo, hi = sp.peak_hz - 1.5 * res, sp.peak_hz + 1.5 * res
        src = f"spectral peak {sp.peak_hz:.6g} Hz +- 1.5 bins (motion_spectrum, hann)"
    else:
        try:
            lo, hi = float(f_bracket_hz[0]), float(f_bracket_hz[1])
        except (TypeError, ValueError, IndexError):
            raise MotionRefusal("f_bracket_hz", f"must be a pair (lo, hi) in Hz, got {f_bracket_hz!r}") from None
        src = "DECLARED bracket"
    lo = max(lo, 1.0e-9)
    hi = min(hi, 0.5 * m.fs * (1.0 - 1.0e-9))
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise MotionRefusal("f_bracket_hz", f"need 0 <= lo < hi < f_s/2 = {0.5 * m.fs:.6g} Hz, got ({lo!r}, {hi!r})")
    try:
        te = _tone.fit_tone(m.rec, f_bracket_hz=(lo, hi), fit_dc=(n_params == 4))
    except _LOWER as exc:
        raise _lift(exc) from exc
    f = float(te.f_hz)
    periods = f * m.t_obs
    if periods < PERIODS_REFUSE:
        raise MotionRefusal("observation_time", f"f T_obs = {periods:.4g} < {PERIODS_REFUSE:g} period: frequency, amplitude and the constant are not separable; "
                                                f"observe at least {PERIODS_MIN:g} periods ({PERIODS_RECOMMENDED:g} recommended)")
    a, th0 = float(te.amplitude_v), float(te.phase_rad)
    dc = None if te.dc_v is None else float(te.dc_v)
    phi = _wrap(th0 + 0.5 * math.pi + _TWO_PI * f * (t_ref - m.t0))
    kk = np.arange(m.n, dtype=float)
    model = a * np.cos(_TWO_PI * f * kk / m.fs + th0) + (0.0 if dc is None else dc)
    resid = m.x - model
    det = te.details
    cond = observation_conditions(m.t_obs, m.dt, f, wavelength_m=m.lam, amplitude_m=a)
    status = "EVALUATED"
    if cond.periods_status in ("INSUFFICIENT", "REFUSED"):
        status = "INSUFFICIENT_OBSERVATION"
        warns.append(f"only {periods:.3g} periods observed (< {PERIODS_MIN:g}): the fit is returned but the CRB-type values are NOT_EVALUATED; observe >= "
                     f"{PERIODS_RECOMMENDED:g} periods")
    elif cond.periods_status == "MARGINAL":
        warns.append(f"{periods:.3g} periods observed (< {PERIODS_RECOMMENDED:g} recommended): MARGINAL observation")
    if cond.sampling_status == "ALIASED":
        status = "SUSPECT"
        warns.append("f_s <= 2 f: the oscillation is aliased")
    if cond.unwrap_status == "VIOLATED":
        warns.append("the sinusoid with this amplitude violates the per-sample phase step < pi at this sampling: the unwrapped input may be wrong")
    if te.status != "EVALUATED":
        status = "SUSPECT"
    warns.extend(te.warnings)
    if (f - lo) < 0.02 * (hi - lo) or (hi - f) < 0.02 * (hi - lo):
        status = "SUSPECT"
        warns.append(f"the estimate {f:.6g} Hz is within 2 % of the bracket edge ({lo:.6g}, {hi:.6g}) Hz: widen the bracket")
    crb = None
    if math.isfinite(m.noise_std) and m.noise_std > 0.0 and a > 0.0:
        nv = _tone.NoiseVariance("EVALUATED", float(m.noise_std) ** 2, "MODEL displacement noise: " + m.noise_note, "")
        crb = _tone.tone_crb(m.rec, f, a, nv, phi_rad=th0, fit_dc=(n_params == 4))
    beta = None if m.lam is None else 4.0 * math.pi * a / m.lam
    pdop = None if m.lam is None else 2.0 * (_TWO_PI * f * a) / m.lam
    fit = OscillationFit(f, a, phi, th0, dc, float(t_ref), m.t0, int(n_params), beta, _TWO_PI * f * a, pdop, m.lam, _ro(resid),
                         float(math.sqrt(np.mean(resid ** 2))), float(det["sigma_hat_v"]), float(np.max(np.abs(resid))), float(det["explained_fraction"]),
                         m.n, m.fs, m.dt, m.t_obs, periods, 1.0 / m.t_obs, res, (float(lo), float(hi)), src, cond, te, float(m.noise_std), m.noise_note, crb,
                         status, None, m.status, m.certified, tuple(dict.fromkeys(warns)),
                         "least-squares sinusoid of the RECOVERED motion; amplitude, phase and f are valid under the unwrap and quasi-static hypotheses; the CRB-type "
                         "values are MODEL (white Gaussian displacement noise); the recovered motion is delayed by about R / c")
    object.__setattr__(fit, "uncertainty", motion_uncertainty(fit))
    return fit


# ------------------------------------------------------------------------------------------------------ Jacobi-Anger
@dataclass(frozen=True, eq=False)
class SidebandFit:
    """Jacobi-Anger estimate of beta (hence x_r = beta lambda / (4 pi)) and f_m from the line amplitudes of the digitalized baseband, WITHOUT unwrapping and
    (for the I/Q model) without any DC compensation: the lines at m f_m, m != 0 are not touched by a static offset (it adds to the m = 0 line only).
    I/Q: |L_m| = a |J_m(beta)| (both signs of m). Real channel: x = A cos(psi0 - beta sin th) + D has harmonic k of amplitude 2 A |cos psi0| |J_k(beta)|
    (k even) or 2 A |sin psi0| |J_k(beta)| (k odd): beta follows from two harmonics of the SAME parity (psi0 and A are nuisance); the signed displacement is
    NOT recoverable (`phase_status` NOT_EVALUATED). orders / line_complex / line_magnitude_v / line_sigma_v / significant: the measured line table (I/Q: orders
    m = -N ... N, line_complex[m]; real: harmonics k = 1 ... N as hypot of the cos / sin coefficients). f_hz (comb frequency refined in `bracket_hz`),
    beta_rad, x_r_m, amplitude_v (a, or the model A per parity for a real channel), cost (sum of squared magnitude residuals, V^2), n_candidates and
    `alternatives` (other local minima of beta, (beta, cost)), ambiguity_status, truncated (the outermost order is still significant: raise max_order),
    significant_orders, status IDENTIFIED / FLAGGED with `reasons`, phase_status: 'MOD_PI' (I/Q without a carrier line: phi_m at t_ref_s known modulo pi, `phase_mod_pi_rad`
    in (-pi/2, pi/2], referred to t_ref_s exactly like `phase_rad`), 'FULL' (use_carrier=True: `phase_rad` in (-pi, pi], assumes the DC offset removed and the carrier line clean) or NOT_EVALUATED.
    noise: sigma_line_v (per complex line, V; declared or ESTIMATED from the residual: noise_source), condition number of the harmonic design matrix."""
    kind: str
    f_hz: float
    beta_rad: float
    x_r_m: float
    wavelength_m: float
    amplitude_v: object
    orders: np.ndarray
    line_complex: np.ndarray
    line_magnitude_v: np.ndarray
    line_sigma_v: np.ndarray
    significant: np.ndarray
    significant_orders: tuple
    cost_v2: float
    n_candidates: int
    alternatives: tuple
    ambiguity_status: str
    truncated: bool
    max_order: int
    phase_status: str
    phase_mod_pi_rad: object
    phase_rad: object
    t_ref_s: float
    sigma_line_v: float
    noise_source: str
    condition_number: float
    bracket_hz: tuple
    n: int
    t_obs_s: float
    status: str
    reasons: tuple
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


def _design(kind, tau, f, n_ord):
    if kind == "iq":
        orders = np.arange(-n_ord, n_ord + 1)
        return np.exp(1j * _TWO_PI * f * np.outer(tau, orders)), orders
    ks = np.arange(1, n_ord + 1)
    arg = _TWO_PI * f * np.outer(tau, ks)
    return np.hstack([np.cos(arg), np.sin(arg), np.ones((tau.size, 1))]), ks


def _ls(kind, tau, f, n_ord, y):
    e, orders = _design(kind, tau, f, n_ord)
    coef, *_ = np.linalg.lstsq(e, y, rcond=None)
    r = y - e @ coef
    return e, coef, r, orders


def _magnitude_fit(kind, mag, n_ord, var_m, use_carrier, carrier_mag):
    """beta (grid + local refinement) and the linear amplitude(s) minimising the magnitude residual of the Jacobi-Anger model; candidate list [(beta, cost, amplitudes)].
    The cost is the explicit sum of squared residuals (no cancellation: it must resolve costs of 1e-20 for noise-free data)."""
    ks = np.arange(1, n_ord + 1)
    odd = (ks % 2 == 1)
    betas = np.arange(0.01, n_ord + 2.0, 0.005)

    def costs(b):
        b = np.atleast_1d(np.asarray(b, dtype=float))
        j = np.abs(_sps.jv(ks[:, None], b[None, :]))                          # (n_ord, nb)
        if kind == "iq":
            jj, mm = j, mag[:, None]
            if use_carrier:
                j0 = np.abs(_sps.jv(0, b))[None, :]
                jj, mm = np.vstack([j, j0]), np.vstack([mag[:, None], np.full((1, 1), carrier_mag)])
            den = np.sum(jj * jj, axis=0)
            amp = np.where(den > 0.0, np.sum(mm * jj, axis=0) / np.where(den > 0.0, den, 1.0), 0.0)
            return np.sum((mm - amp[None, :] * jj) ** 2, axis=0), (amp,)
        tot, amps = np.zeros(b.size), []
        for sel in (odd, ~odd):
            jj, mm = j[sel], mag[sel][:, None]
            den = np.sum(jj * jj, axis=0)
            amp = np.where(den > 0.0, np.sum(mm * jj, axis=0) / np.where(den > 0.0, den, 1.0), 0.0)
            tot += np.sum((mm - amp[None, :] * jj) ** 2, axis=0)
            amps.append(amp)
        return tot, tuple(amps)

    def cost_at(beta):
        c, a = costs(beta)
        return float(c[0]), tuple(float(x[0]) for x in a)

    cg = costs(betas)[0]
    loc = [i for i in range(cg.size) if (i == 0 or cg[i] <= cg[i - 1]) and (i == cg.size - 1 or cg[i] <= cg[i + 1])]
    cands = []
    for i in loc:
        lo, hi = betas[max(i - 1, 0)], betas[min(i + 1, betas.size - 1)]
        r = minimize_scalar(lambda b: cost_at(b)[0], bounds=(lo, hi), method="bounded", options={"xatol": 1.0e-10})
        c, a = cost_at(float(r.x))
        cands.append((float(r.x), c, a))
    cands.sort(key=lambda t: t[1])
    uniq = []
    for b, c, a in cands:
        if all(abs(b - u[0]) > 1.0e-3 for u in uniq):
            uniq.append((b, c, a))
    return uniq


def sideband_fit(record, *, wavelength_m, f_bracket_hz, max_order=None, noise_variance_v2=None, use_carrier=False, t_ref_s=None) -> SidebandFit:
    """Jacobi-Anger estimate (see `SidebandFit`) of f_m, beta and x_r from a digitalized I/Q baseband or REAL channel record. The comb frequency is refined
    by profile least squares over the harmonic model in `f_bracket_hz` = (lo, hi) (a DECLARED prior; hi / lo must be < 2 so that a sub-harmonic comb is
    not an alias, and f_lo T_obs >= 2 so that the lines are separated). max_order N (default min(8, floor(0.45 f_s / hi))) orders are kept; beta is searched in
    (0, N + 2]. Orders with |L| < 4 sigma_line are not significant (DERIVED: exp(-16) = 1e-7 false-alarm per line); REFUSED ('sidebands') unless >= 2
    orders are significant (I/Q) or two harmonics of the same parity are significant (real). The lab case beta = 0.3 has |J_2/J_1| = 0.075: its second
    order needs a line SNR of about 40 dB. noise_variance_v2 = total complex (I/Q) or real noise variance of one sample (V^2), else ESTIMATED from the
    residual (noise_source). use_carrier=True also uses the m = 0 line (the DC offset must have been removed)."""
    rec = _record(record, "record")
    lam = _num(wavelength_m, "wavelength_m", positive=True)
    try:
        lo, hi = float(f_bracket_hz[0]), float(f_bracket_hz[1])
    except (TypeError, ValueError, IndexError):
        raise MotionRefusal("f_bracket_hz", f"must be a pair (lo, hi) in Hz, got {f_bracket_hz!r}") from None
    if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo < hi):
        raise MotionRefusal("f_bracket_hz", f"need 0 < lo < hi, got ({lo!r}, {hi!r})")
    if not hi < 2.0 * lo:
        raise MotionRefusal("f_bracket_hz", f"hi / lo = {hi / lo:.3g} >= 2: the comb of f / 2 explains the same lines (sub-harmonic alias); narrow the bracket")
    n = int(rec.N)
    t_obs = float(rec.T_obs)
    if lo * t_obs < 2.0:
        raise MotionRefusal("observation_time", f"f_lo T_obs = {lo * t_obs:.3g} < 2 periods: neighbouring lines are not separated (observe >= {PERIODS_MIN:g})")
    kind = "iq" if rec.is_iq else "real"
    if max_order is None:
        n_ord = int(min(DEFAULT_MAX_ORDER, math.floor(0.45 * rec.fs / hi)))
    else:
        if isinstance(max_order, bool) or not isinstance(max_order, (int, np.integer)) or max_order < 2:
            raise MotionRefusal("max_order", "must be an integer >= 2")
        n_ord = int(max_order)
    if n_ord < 2 or n_ord * hi >= 0.5 * rec.fs:
        raise MotionRefusal("max_order", f"order {n_ord} at f = {hi:.6g} Hz reaches the Nyquist frequency {0.5 * rec.fs:.6g} Hz (aliased lines): lower max_order or "
                                         "raise f_s")
    if not isinstance(use_carrier, bool):
        raise MotionRefusal("use_carrier", "must be a bool")
    if use_carrier and kind != "iq":
        raise MotionRefusal("use_carrier", "the carrier line of a real channel mixes cos(psi0) with the DC offset: not used")
    y = np.asarray(rec.samples, dtype=complex if kind == "iq" else float)
    t = np.asarray(rec.t_s, dtype=float)
    tau = t - t[0]
    t_ref = float(t[0]) if t_ref_s is None else _num(t_ref_s, "t_ref_s")
    ncols = (2 * n_ord + 1) if kind == "iq" else (2 * n_ord + 1)
    if n < 2 * ncols:
        raise MotionRefusal("record", f"N = {n} samples for {ncols} harmonic columns: need N >= {2 * ncols}")

    def prof(f):
        return float(np.sum(np.abs(_ls(kind, tau, f, n_ord, y)[2]) ** 2))

    step = 0.25 / (n_ord * t_obs)
    fg = np.arange(lo, hi + 0.5 * step, step)
    cg = np.array([prof(f) for f in fg])
    j = int(np.argmin(cg))
    r = minimize_scalar(prof, bounds=(fg[max(j - 1, 0)], fg[min(j + 1, fg.size - 1)]), method="bounded", options={"xatol": 1.0e-12 * hi})
    f = float(r.x)
    e, coef, resid, orders = _ls(kind, tau, f, n_ord, y)
    cond = float(np.linalg.cond(e))
    if not cond < MAX_COND:
        raise MotionRefusal("observation_time", f"the harmonic design matrix has condition number {cond:.3g} >= {MAX_COND:g}: the lines are not separable")
    warns = list(rec.warnings)
    gram_inv = np.linalg.inv(e.conj().T @ e) if kind == "iq" else np.linalg.inv(e.T @ e)
    dof = (n - ncols) if kind == "iq" else (n - ncols)
    if noise_variance_v2 is not None:
        s2, nsrc = _num(noise_variance_v2, "noise_variance_v2", positive=True), "declared (per-sample total variance, V^2)"
    else:
        s2 = float(np.sum(np.abs(resid) ** 2)) / max(dof, 1)
        nsrc = "ESTIMATED from the residual of the harmonic fit (includes truncation / model error: conservative)"
    if kind == "iq":
        lines = np.asarray(coef)
        sig = np.sqrt(s2 * np.real(np.diag(gram_inv)))                     # E|dL_m|^2 = s2 [(E^H E)^-1]_mm, s2 = total complex per-sample variance
        mags = np.abs(lines)
        pw = np.array([0.5 * (mags[n_ord + k] ** 2 + mags[n_ord - k] ** 2) for k in range(1, n_ord + 1)])        # mean power of the +-k lines
        sg2 = np.array([0.5 * (sig[n_ord + k] ** 2 + sig[n_ord - k] ** 2) for k in range(1, n_ord + 1)])
        mm = np.sqrt(np.maximum(pw - sg2, 0.0))                             # bias-corrected magnitude: E|L|^2 = |L_true|^2 + sigma_line^2
        var_m = float(np.mean(sg2)) / 4.0                                   # var of the mean of two independent radial components, each sigma_line^2 / 2
        sigline = float(np.mean(np.sqrt(sg2)))
        carrier_mag = float(math.sqrt(max(0.0, mags[n_ord] ** 2 - sig[n_ord] ** 2)))
        line_c, line_mag, line_sig, ord_out = lines, mags, sig, orders
        sig_k = np.sqrt(pw) >= LINE_SIGMAS * np.sqrt(sg2)                   # significant order k (combined +-k)
        sigf = np.zeros(orders.size, dtype=bool)                            # per-line flag (table), each line against its own sigma
        sigf[:] = mags >= LINE_SIGMAS * sig
        sigf[n_ord] = False                                                 # the carrier line is polluted by the DC offset: never counted
    else:
        cc, ss = coef[:n_ord], coef[n_ord:2 * n_ord]
        mags_k = np.hypot(cc, ss)
        dg = np.diag(gram_inv)
        sigk = np.sqrt(s2 * (dg[:n_ord] + dg[n_ord:2 * n_ord]))             # E[hypot^2 | no line] = s2 (dg_c + dg_s) = sigma_line^2 (per-component var s2 dg)
        mm = np.sqrt(np.maximum(mags_k ** 2 - sigk ** 2, 0.0))
        var_m = float(np.mean(sigk ** 2)) / 2.0                             # var of the radial component = sigma_line^2 / 2
        line_c, line_mag, line_sig, ord_out = cc + 1j * ss, mags_k, sigk, np.arange(1, n_ord + 1)
        sig_k = mags_k >= LINE_SIGMAS * sigk
        sigf = sig_k.copy()
        sigline = float(np.mean(sigk))
        carrier_mag = 0.0
    sig_orders = tuple(int(k) for k in range(1, n_ord + 1) if sig_k[k - 1])
    reasons = []
    if kind == "iq":
        if len(sig_orders) < MIN_SIDEBAND_ORDERS:
            raise MotionRefusal("sidebands", f"only {len(sig_orders)} sideband order(s) exceed {LINE_SIGMAS:g} sigma_line (orders {sig_orders}): a and beta are not "
                                             f"identifiable (need >= {MIN_SIDEBAND_ORDERS}); the line SNR is too low for this beta (|J_2/J_1| = beta/4 for small beta)")
    else:
        pairs = [(a_, b_) for a_ in sig_orders for b_ in sig_orders if a_ < b_ and (a_ - b_) % 2 == 0]
        if not pairs:
            raise MotionRefusal("sidebands", f"no two harmonics of the same parity exceed {LINE_SIGMAS:g} sigma_line (significant harmonics {sig_orders}): the |.|-based "
                                             "amplitude of a real channel is not identifiable (psi0 and beta are confounded)")
    cands = _magnitude_fit(kind, mm, n_ord, var_m, use_carrier, carrier_mag)
    beta, cbest, abest = cands[0]
    alts = tuple((b, c) for b, c, _ in cands[1:6])
    amb = "UNIQUE"
    if len(cands) > 1 and (cands[1][1] - cbest) <= AMBIGUITY_DELTA_CHI2 * var_m:
        amb = "AMBIGUOUS"
        reasons.append(f"a second beta = {cands[1][0]:.4g} rad fits within {AMBIGUITY_DELTA_CHI2:g} sigma^2 of the best ({beta:.4g} rad): the sideband magnitudes alone "
                       "do not select one (J_n oscillate)")
    trunc = bool(sig_k[n_ord - 1])
    if trunc:
        reasons.append(f"the outermost order {n_ord} is still significant: the Jacobi-Anger series is truncated, raise max_order")
        warns.append("TRUNCATED sideband series")
    if (f - lo) < 0.02 * (hi - lo) or (hi - f) < 0.02 * (hi - lo):
        reasons.append(f"f = {f:.6g} Hz within 2 % of the bracket edge ({lo:.6g}, {hi:.6g}) Hz")
    pstat, pmod, pfull = "NOT_EVALUATED", None, None
    if kind == "iq":
        l1, lm1, l0 = lines[n_ord + 1], lines[n_ord - 1], lines[n_ord]
        corr = _TWO_PI * f * (t_ref - t[0])
        if use_carrier:
            j0, j1 = float(_sps.jv(0, beta)), float(_sps.jv(1, beta))
            pfull = _wrap(float(np.angle(-l1 * j0 / (l0 * j1))) + corr)
            pstat = "FULL"
        else:
            pmod = float(0.5 * np.angle(-l1 / lm1))
            pmod = float(math.atan(math.tan(pmod))) if abs(math.cos(pmod)) > 1e-12 else math.pi / 2.0
            if corr != 0.0:             # E8TM-04: refer the phase to t_ref like the FULL phase (phi at t_ref = phi at t[0] + 2 pi f (t_ref - t[0])), modulo pi
                pmod = float((pmod + corr + math.pi / 2.0) % math.pi - math.pi / 2.0)
                pmod = math.pi / 2.0 if pmod == -math.pi / 2.0 else pmod
            pstat = "MOD_PI"
    else:
        warns.append("real channel: the sign of the motion and its phase are not identifiable; only |.|-based beta / x_r (and f)")
    if not rec.input_certified:
        warns.append(_rec.NOT_CERTIFIED_NOTE)
    amp_out = float(abest[0]) if kind == "iq" else float(max(abest))
    if kind == "real":
        amp_out = (float(abest[0]), float(abest[1]))
    return SidebandFit(kind, f, float(beta), float(beta * lam / (4.0 * math.pi)), lam, amp_out, _ro(ord_out), _ro(line_c), _ro(line_mag), _ro(line_sig), _ro(sigf),
                       sig_orders, float(cbest), len(cands), alts, amb, trunc, n_ord, pstat, pmod, pfull, t_ref, float(sigline), nsrc, cond, (lo, hi), n,
                       t_obs, "IDENTIFIED" if not reasons else "FLAGGED", tuple(reasons), rec.input_status, rec.input_certified, tuple(dict.fromkeys(warns)),
                       "Jacobi-Anger line amplitudes of the digitalized baseband (no unwrap); beta from the magnitudes (A linear); x_r = beta lambda / (4 pi) "
                       "(EXACT given the model); no CRB for this estimator is evaluated here")


# ---------------------------------------------------------------------------------------------- applicability, evaluation
@dataclass(frozen=True)
class Applicability:
    """What each route supports: displacement ('SUPPORTED' / 'REFUSED' / 'NOT_EVALUATED'), amplitude_only (the |.|-based amplitude of the Jacobi-Anger
    harmonics, `sideband_fit`), the functions and the reason / conditions."""
    route: str
    displacement: str
    amplitude_only: str
    functions: tuple
    reason: str
    label: str = LABEL


_APPLICABILITY = MappingProxyType({
    "cw_iq": Applicability("cw_iq", "SUPPORTED", "SUPPORTED_UNDER_JACOBI_ANGER_CONDITIONS", ("displacement_from_cw_iq", "sideband_fit"),
                           "signed phase of z = I + jQ; the static component needs a circle-fit arc >= pi / 2 or a declared offset (dc='none' / complex)"),
    "cw_real": Applicability("cw_real", "REFUSED", "SUPPORTED_UNDER_JACOBI_ANGER_CONDITIONS", ("sideband_fit",),
                             "a real channel has no unique phase (cos b = cos -b): the sign and the waveform are lost; only |.|-based amplitude from two harmonics of the "
                             "same parity (psi0 and the DC offset are nuisance), never a displacement waveform"),
    "fmcw_sawtooth": Applicability("fmcw_sawtooth", "SUPPORTED", "NOT_EVALUATED", ("displacement_from_fmcw", "displacement_from_slow_time"),
                                   "slow-time phase of one range bin (I/Q, or real with a DECLARED beat_sign); the target must stay in the bin (indicator) and the "
                                   "per-chirp step must stay below lambda / 4; AMPLITUDE TAPER of the beat (PB3, demonstrated on the E5 -> ADC lab-like chain, EXAMPLE numbers): with the default "
                                   "taper_correction=False the displacement scale is off by ~1e-3 (-1.2e-3 observed, = the reported indicator taper_carrier_shift_rel; 3.5 um on 3 mm); "
                                   "pass taper_correction=True (I/Q only) to remove it (-2.4e-5 observed)"),
    "fmcw_triangle": Applicability("fmcw_triangle", "SUPPORTED", "NOT_EVALUATED", ("displacement_from_fmcw",),
                                   "up ramp and down ramp analysed separately (ramp='triangle_up' / 'triangle_down', signed slope); one sample per repetition per ramp; AMPLITUDE TAPER "
                                   "of the beat (PB3): with the default taper_correction=False each ramp's displacement scale is off by ~1e-3 (up -1.16e-3, down -1.19e-3 observed, = the "
                                   "indicator taper_carrier_shift_rel); pass taper_correction=True (I/Q only) to remove it (up -1.35e-5, down +1.19e-5 observed)"),
    "sfcw": Applicability("sfcw", "NOT_EVALUATED", "NOT_EVALUATED", ("displacement_from_slow_time",),
                          "the per-sweep range-bin series comes from dsp_sfcw (E8b), which is not an allowed import of E8c; the generic slow-time function of THIS module "
                          "accepts such a series with its effective wavelength but makes no SFCW claim of its own (status of the generic route, kept for backward "
                          "compatibility); the VERIFIED SFCW route is 'sfcw_iq' (fmcwsim.dsp_sfcw_motion.displacement_from_sfcw, PB3)"),
    "sfcw_iq": Applicability("sfcw_iq", "SUPPORTED", "NOT_EVALUATED", ("dsp_sfcw_motion.displacement_from_sfcw", "dsp_sfcw_motion.analyze_sfcw_oscillation",
                                                                      "displacement_from_slow_time"),
                             "PB3: per-sweep dsp_sfcw range profile -> complex amplitude of ONE range bin -> slow-time phase -> explicit unwrap -> displacement with the DERIVED "
                             "effective wavelength c / (f0 + k_g df) (k_g = centroid of the profile weights: NOT the band centre, NOT f0) -> this module's fit / spectrum / "
                             "uncertainty; conditions: several periods, |v|max T_sweep < lambda_eff / 4, small intra-sweep motion (range-Doppler coupling), one bin, settled "
                             "dwells; dc='fit' is REFUSED for the small arc of the laboratory case (declare dc='none' or a calibrated offset)"),
    "sfcw_real": Applicability("sfcw_real", "REFUSED", "NOT_EVALUATED", ("dsp_sfcw_motion.displacement_from_sfcw",),
                               "a real SFCW record gives a conjugate-symmetric profile: the sign of the step-phase slope, hence of the signed displacement, is lost (REFUSED, "
                               "parameter 'record'); no amplitude-only route is evaluated")})


def applicability(route) -> Applicability:
    """The applicability entry of a route in {'cw_iq', 'cw_real', 'fmcw_sawtooth', 'fmcw_triangle', 'sfcw', 'sfcw_iq', 'sfcw_real'} (refuses another name). 'sfcw' is the
    generic slow-time route of THIS module (NOT_EVALUATED, unchanged for backward compatibility); 'sfcw_iq' / 'sfcw_real' are the PB3 routes of dsp_sfcw_motion."""
    if route not in _APPLICABILITY:
        raise MotionRefusal("route", f"must be one of {tuple(_APPLICABILITY)}, got {route!r}")
    return _APPLICABILITY[route]


@dataclass(frozen=True)
class DisplacementComparison:
    """EVALUATION ONLY: the recovered displacement against a separately supplied truth, both with their own mean removed (the reference of x_hat is its
    mean): error = x_hat - (truth - mean truth); max_abs_m, rms_m, n. The estimate is not modified (frozen)."""
    error_m: np.ndarray
    max_abs_m: float
    rms_m: float
    n: int
    note: str = "EVALUATION ONLY: the truth entered after the estimate, as a separate argument"
    label: str = LABEL


def compare_displacement(result, truth_displacement_m) -> DisplacementComparison:
    """EVALUATION ONLY (after the estimate): compare `result.displacement_m` with a truth array of the same length (m), each with its mean removed (the reference of x_hat is
    its own mean, so the comparison is on mean-removed series). The truth is a SEPARATE argument that no estimator ever receives; this function never modifies the estimate (frozen
    dataclass) and the estimators do not depend on it (tests show the estimates are bit-identical with the truth altered or deleted). Returns the error series, its maximum
    absolute value and its rms; refuses a shape mismatch or non-finite truth. The quasi-static delay of the echo (R / c) and the FMCW window time correction are part of the
    error against a truth sampled at the RECEPTION instants: compare against the motion at the reflection instants t - tau / 2 to isolate the estimator error."""
    if not isinstance(result, DisplacementResult):
        raise MotionRefusal("result", "must be a DisplacementResult")
    tr = np.asarray(truth_displacement_m, dtype=float)
    if tr.shape != result.displacement_m.shape or not np.all(np.isfinite(tr)):
        raise MotionRefusal("truth_displacement_m", f"must be a finite array of shape {result.displacement_m.shape}")
    err = np.asarray(result.displacement_m) - (tr - float(np.mean(tr)))
    return DisplacementComparison(_ro(err), float(np.max(np.abs(err))), float(math.sqrt(np.mean(err ** 2))), int(err.size))


