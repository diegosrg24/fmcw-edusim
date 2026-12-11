"""Stage 6, increment 6.2b: moving targets and waveform extensions of the deterministic REAL-channel IF filtering, and
the CW respiration equivalent input with its Jacobi-Anger prediction (oracle J of R6.0-04). SYNTHETIC.

Builds on the accepted 6.2a module `if_chain` (FROZEN; used through its PUBLIC API only: `propagate_samples`,
`constituents`, `transition_set`, `residual_bounds`, `modes`) and on the 6.1 designs (`if_filter`) and the Stage 6
chain description (`if_cascade`). Method P (exact first-order-hold propagation of the 6.2a specification) is NOT
re-implemented: every propagated output is a `if_chain.FilteredIF` returned by `propagate_samples`, whose declared
input bounds (input_sup_v, input_lipschitz_v_per_s, curvature_v_per_s2, input_error_bound_v) are DERIVED here from
configuration closed forms and recorded per term in `declared_bounds_basis`.

Public API
  respiration_if_input(t_s, *, amplitude_v, wavelength_m, displacement_m, rate_hz, phase0_rad=0.0, dc_v=0.0)
      -> RespirationIFInput. u(t) = dc + A cos(phi0 + (4 pi / lambda) x(t)), x(t) = x_r sin(2 pi f_r t): the
      EQUIVALENT IF-NODE INPUT of R6.1A-06 (a), not an end-to-end respiratory target simulation.
  cw_harmonic_prediction(chain_or_filter, params, n_max=None) -> CWHarmonicPrediction (Jacobi-Anger line spectrum
      through H; per-harmonic amplitude factor and delay; DERIVED truncation bound; Butterworth leading-order
      approximation of R6.0-21 reported separately as an approximation).
  filter_equivalent_input(filt, inp, *, initial_state="rest", ..., output_tolerance_v, n_max=None)
      -> EquivalentInputResult (method P through propagate_samples + the steady-state prediction at the instants).
  propagate_extended(filt, stage5_result, *, field="difference", initial_state="rest", transition_policy=None, ...,
      output_tolerance_v, residual_tolerance_v=math.inf, settling_tolerance_v=None, settling_ratio=0.1,
      settling_policy="refuse") -> ExtendedFilteredIF (constant-velocity moving targets, triangle FMCW, SFCW, and the
      6.2a stationary sawtooth / CW scenes as limiting cases; REAL channel only) with per-target, per-segment
      predictions (SegmentPrediction) and, for SFCW, per-dwell records (DwellRecord).

Conventions (project conventions of mixer_delay.py and moving_target.py, re-stated, not changed)
  * beat frequency f_b = f_echo,i(t) - f_LO(t) (signed, "complex convention" of Stage 5 `beat_frequency_hz`), with
    f_LO(t) = f(t - tau_lo), f_echo,i(t) = kappa_i f(t_tx,i(t)); Doppler f_D = f_echo - f(t_tx) = (kappa - 1) f(t_tx)
    (< 0 for a receding target, v > 0). Stationary target on the up-ramp: f_b = -S D_i, D_i = tau_e - tau_lo,
    tau_e = tau_rx + tau_i. Triangle (DERIVED): f_b,up = -S D + f_D, f_b,down = +S D + f_D; within one segment
    d f_b / dt = (kappa^2 - 1) s (s = segment slope).
  * kappa = (c - v)/(c + v) ('exact'), 1 - 2 v / c ('first_order'), 1 ('stop_and_hop', v = 0 only for predictions);
    t_tx(t) = kappa (t - tau_rx) - q, q = 2 (R_ref - v t_ref) / den, den = c + v ('exact') or c.
  * Jacobi-Anger: e^{j beta sin theta} = sum_n J_n(beta) e^{j n theta}; u(t) = sum_{n=-N..N} a_n e^{j n w_r t} with
    a_0 = dc + A J_0 cos phi0, a_n = A J_n cos phi0 (n even > 0), a_n = j A J_n sin phi0 (n odd), a_{-n} = conj(a_n).
    Steady state y_ss(t) = H(0) a_0 + sum_{n>=1} 2 Re[H(j n w_r) a_n e^{j n w_r t}].

Evidence status: every value is SYNTHETIC. Bounds handed to propagate_samples are DERIVED closed forms (ASSUMED
statements of the caller in the 6.2a vocabulary, here derived and recorded); a sample-based term is ESTIMATED and
makes the output bound conditional (`output_bound_conditional`). Nothing here is a measurement; laboratory values are
UNKNOWN. Implementation record: build_stage6/6.2b/IMPLEMENTATION_NOTES.md.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import if_cascade as _cas
from . import if_chain as _ic
from . import if_filter as _f
from . import waveform as _wf

LABEL = "SYNTHETIC"
TWO_PI = 2.0 * math.pi
_EPS = float(np.finfo(float).eps)

FIELDS = ("difference", "total")
INITIAL_STATES = ("rest", "explicit")
TRANSITION_POLICIES = ("gap", "filter")
UNDEFINED_POLICIES = ("mask_to_end", "refuse")
SETTLING_POLICIES = ("refuse", "flag")

REASON_INVALID_ARGUMENT = "invalid_argument"
REASON_OUT_OF_SCOPE = "out_of_scope"
REASON_SETTLING_NOT_SHORT = "settling_not_short"
REASON_RESIDUAL_TOLERANCE_EXCEEDED = "residual_tolerance_exceeded"
REASON_NO_USABLE_INSTANT = "no_usable_instant"
REASON_TRUNCATION = "truncation_not_resolved"

RESPIRATION_MODEL = ("equivalent IF-node input (R6.1A-06 (a)); not an end-to-end respiratory target simulation")

SCOPE = ("deterministic REAL-channel IF filtering through ONE 6.1 filter (method P of 6.2a via "
         "if_chain.propagate_samples): constant-radial-velocity moving targets, triangle FMCW, SFCW, and the 6.2a "
         "stationary sawtooth / CW scenes as limiting cases; CW respiration as an equivalent IF-node input with the "
         "Jacobi-Anger steady state. Out of scope: I/Q (6.3), HPF-LPF cascades and amplifier gains in propagation "
         "(6.3 / 6.6), periodic and dc_equilibrium starts (6.3), antenna memory (memory_s > 0), noise (6.4), "
         "sampling (6.5), accelerating targets")

CONVENTIONS = MappingProxyType({
    "beat_frequency": "f_b = f_echo,i(t) - f_LO(t), signed (Stage 5 beat_frequency_hz, complex convention)",
    "doppler": "f_D = f_echo - f(t_tx) = (kappa - 1) f(t_tx); f_D < 0 for v > 0 (receding)",
    "range_beat": "range-only beat -s D(t), s = segment slope (Hz/s), D = tau_e - tau_lo",
    "triangle": "f_b,up = -S D + f_D, f_b,down = +S D + f_D (DERIVED, same-segment closed form)",
    "transfer_sign": "H at a signed frequency (real filter: H(-f) = conj H(f)); phase continuous, odd in f",
    "phase_bias": "exact: arg H(f_b) - arg H(f_b,range); D2.5 linear: -2 pi tau_g(f_b,range) (f_b - f_b,range)",
    "jacobi_anger": "e^{j beta sin theta} = sum_n J_n(beta) e^{j n theta}; a_{-n} = conj(a_n); a_0 includes dc",
    "steady_state": "y_ss(t) = H(0) a_0 + sum_{n>=1} 2 Re[H(j n w_r) a_n e^{j n w_r t}]",
    "time_axis": "mixer instants (TX-referenced, Stage 5 t_s); generator time for segment boundaries",
    "windows": "steady window of a segment: [max(b + tau_lo, E(b)), min(b' + tau_lo, E(b'))) clipped to the record",
    "settling": "settling_time_s = inf{tau >= 0 : 2 U_in Theta_bar(tau) <= settling tolerance} (upper bisection end)",
    "noise_sides": "no noise quantity in this module",
})

_RESP_UNITS = MappingProxyType({
    "t_s": "s", "u_v": "V", "amplitude_v": "V", "wavelength_m": "m", "displacement_m": "m", "rate_hz": "Hz",
    "phase0_rad": "rad", "dc_v": "V", "beta_rad": "rad", "omega_r_rad_s": "rad/s", "sup_bound_v": "V",
    "lipschitz_bound_v_per_s": "V/s", "curvature_bound_v_per_s2": "V/s^2", "rounding_estimate_v": "V"})
_RESP_KINDS = MappingProxyType({
    "t_s": "coordinate", "u_v": "deterministic_value", "amplitude_v": "parameter", "wavelength_m": "parameter",
    "displacement_m": "parameter", "rate_hz": "parameter", "phase0_rad": "parameter", "dc_v": "parameter",
    "beta_rad": "parameter", "omega_r_rad_s": "parameter", "sup_bound_v": "bound", "lipschitz_bound_v_per_s": "bound",
    "curvature_bound_v_per_s2": "bound", "rounding_estimate_v": "estimate", "bounds_basis": "parameter",
    "model": "parameter"})

_PRED_UNITS = MappingProxyType({
    "harmonic_index": "1", "harmonic_frequencies_hz": "Hz", "bessel_j": "1", "input_coefficients_v": "V",
    "transfer_h": "1", "output_coefficients_v": "V", "amplitude_factor": "1", "phase_shift_rad": "rad",
    "phase_delay_s": "s", "group_delay_s": "s", "group_delay_dc_s": "s", "truncation_input_bound_v": "V",
    "truncation_output_bound_v": "V", "coefficient_error_bound_v": "V", "transfer_l1_bound": "1",
    "bessel_alias_bound": "1", "bessel_imag_residual": "1", "butterworth_leading_order": "1",
    "butterworth_exact_ratio": "1"})
_PRED_KINDS = MappingProxyType({
    "harmonic_index": "coordinate", "harmonic_frequencies_hz": "coordinate", "bessel_j": "deterministic_value",
    "input_coefficients_v": "representation", "transfer_h": "deterministic_transfer",
    "output_coefficients_v": "representation", "amplitude_factor": "deterministic_transfer",
    "phase_shift_rad": "deterministic_transfer", "phase_delay_s": "deterministic_transfer",
    "group_delay_s": "deterministic_transfer", "group_delay_dc_s": "deterministic_transfer",
    "truncation_input_bound_v": "bound", "truncation_output_bound_v": "bound", "coefficient_error_bound_v": "bound",
    "transfer_l1_bound": "bound", "bessel_alias_bound": "bound", "bessel_imag_residual": "estimate",
    "butterworth_leading_order": "estimate", "butterworth_exact_ratio": "deterministic_transfer",
    "n_max": "parameter", "dft_points": "parameter", "rate_hz": "parameter", "transfer_source": "parameter"})

_EQ_UNITS = MappingProxyType({"steady_state_v": "V", "transient_bound_v": "V", "steady_state_deviation_bound_v": "V",
                              "input_rounding_estimate_v": "V"})
_EQ_KINDS = MappingProxyType({"filtered": "deterministic_value (FilteredIF of if_chain)",
                              "input": "parameter (RespirationIFInput; its own kinds apply)",
                              "prediction": "deterministic_value (CWHarmonicPrediction; its own kinds apply)",
                              "steady_state_v": "deterministic_value", "transient_bound_v": "bound",
                              "steady_state_deviation_bound_v": "bound", "input_rounding_estimate_v": "estimate",
                              "declared_bounds_basis": "parameter", "output_bound_conditional": "indicator",
                              "provenance": "parameter"})

_SEG_UNITS = MappingProxyType({
    "generator_start_s": "s", "generator_end_s": "s", "slope_hz_per_s": "Hz/s", "window_start_s": "s",
    "window_end_s": "s", "window_midpoint_s": "s", "settled_from_s": "s", "beat_frequency_hz": "Hz",
    "doppler_frequency_hz": "Hz", "range_beat_hz": "Hz", "differential_delay_s": "s", "kappa": "1",
    "beat_rate_hz_per_s": "Hz/s", "phase_curvature_rad": "rad", "quasi_static_bound_v": "V", "transfer_h": "1",
    "midpoint_transfer_deviation_bound": "1",
    "amplitude_factor": "1", "phase_shift_rad": "rad", "group_delay_s": "s", "filter_phase_bias_rad": "rad",
    "filter_phase_bias_linear_rad": "rad", "input_amplitude_v": "V", "predicted_output_amplitude_v": "V",
    "amplitude_bound_v": "V", "check_instant_s": "s", "stage5_beat_frequency_hz": "Hz", "beat_check_difference_hz": "Hz"})
_SEG_KINDS = MappingProxyType({
    "target": "coordinate", "segment_label": "coordinate", "segment_index": "coordinate",
    "generator_start_s": "coordinate", "generator_end_s": "coordinate", "slope_hz_per_s": "parameter",
    "window_start_s": "coordinate", "window_end_s": "coordinate", "window_midpoint_s": "coordinate",
    "settled_from_s": "coordinate (window start + settling_time_s, an instant derived from a bound)",
    "beat_frequency_hz": "deterministic_value", "doppler_frequency_hz": "deterministic_value",
    "range_beat_hz": "deterministic_value", "differential_delay_s": "deterministic_value", "kappa": "parameter",
    "beat_rate_hz_per_s": "deterministic_value",
    "phase_curvature_rad": "deterministic_value (exact maximum of the beat-phase deviation from its midpoint tangent)",
    "quasi_static_bound_v": "bound", "midpoint_transfer_deviation_bound": "bound",
    "transfer_h": "deterministic_transfer", "amplitude_factor": "deterministic_transfer",
    "phase_shift_rad": "deterministic_transfer", "group_delay_s": "deterministic_transfer",
    "filter_phase_bias_rad": "deterministic_transfer", "filter_phase_bias_linear_rad": "estimate",
    "input_amplitude_v": "deterministic_value", "predicted_output_amplitude_v": "deterministic_value",
    "amplitude_bound_v": "bound", "check_instant_s": "coordinate", "stage5_beat_frequency_hz": "deterministic_value",
    "beat_check_difference_hz": "indicator", "beat_check": "indicator", "settled": "indicator"})

_DWELL_UNITS = MappingProxyType({
    "step_frequency_hz": "Hz", "window_start_s": "s", "window_end_s": "s", "settled_from_s": "s",
    "level_instant_s": "s", "level_v": "V", "transfer_dc": "1", "predicted_output_v": "V", "output_v": "V",
    "output_error_bound_v": "V", "settling_bound_v": "V"})
_DWELL_KINDS = MappingProxyType({
    "dwell_index": "coordinate", "step": "coordinate",
    "step_frequency_hz": "parameter", "window_start_s": "coordinate", "window_end_s": "coordinate",
    "settled_from_s": "coordinate (window start + settling_time_s, an instant derived from a bound)",
    "level_instant_s": "coordinate", "level_v": "deterministic_value",
    "transfer_dc": "deterministic_transfer", "predicted_output_v": "deterministic_value",
    "output_v": "deterministic_value", "output_error_bound_v": "bound", "settling_bound_v": "bound",
    "dc_level": "indicator", "settled": "indicator"})

_SEG_NOTE = ("SYNTHETIC configuration closed forms for one target in one Stage 1 segment (CONVENTIONS of this module). "
             "transfer_h / amplitude_factor / phase_shift_rad are H at the window-MIDPOINT beat frequency, a "
             "representative value; for a moving target the instantaneous H(f_b(t)) differs from it by at most "
             "midpoint_transfer_deviation_bound (DERIVED), and quasi_static_bound_v is relative to the instantaneous H. "
             "beat_check is a cross-module consistency indicator (Stage 5 shares the closed forms), not a physics "
             "validation. Not a measurement.")
_DWELL_NOTE = ("SYNTHETIC record of one SFCW dwell (CONVENTIONS of this module). predicted_output_v = H(0) x level is "
               "defined only when the dwell level is constant (dc_level: stationary target); a moving target gives a "
               "Doppler tone (NaN here; see the SegmentPrediction records). settling_bound_v is DERIVED for a constant "
               "level. Not a measurement.")

_EXT_UNITS = MappingProxyType({
    "residual_bound_v": "V", "total_deviation_bound_v": "V", "curvature_v_per_s2": "V/s^2", "settling_time_s": "s",
    "settling_tolerance_v": "V", "settling_ratio": "1", "zero_intervals": "s", "transition_intervals": "s"})
_EXT_KINDS = MappingProxyType({
    "filtered": "deterministic_value (FilteredIF of if_chain; its own kinds apply per field)",
    "field": "parameter", "waveform_kind": "parameter", "delay_model": "parameter", "transition_policy": "parameter",
    "residual_bound_v": "bound", "residual_basis": "parameter", "total_deviation_bound_v": "bound",
    "curvature_v_per_s2": "bound", "zero_intervals": "coordinate", "transition_intervals": "coordinate",
    "edge_reclassified": "coordinate (sample indices)", "derived_inputs": "parameter",
    "declared_bounds_basis": "parameter", "output_bound_conditional": "indicator",
    "settling_time_s": "bound", "settling_tolerance_v": "parameter", "settling_ratio": "parameter",
    "settling_short": "indicator", "settling_policy": "parameter",
    "predictions": "deterministic_value (SegmentPrediction records)", "dwells": "deterministic_value (DwellRecord)",
    "provenance": "parameter"})


# --------------------------------------------------------------------------------------------------- helpers
def _refusal(message, reason=None, **details):
    """ValueError with a read-only `details` mapping (6.2a refusal style); `reason` key when given."""
    exc = ValueError(message)
    d = dict(details)
    if reason is not None:
        d["reason"] = reason
    exc.details = MappingProxyType(d)
    return exc


def _real(x, name, *, positive=False, nonneg=False, allow_inf=False):
    """A real scalar (bool and complex refused); NaN refused; +-inf refused unless allow_inf (then only +inf)."""
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise _refusal(f"{name} must be a real number, got {type(x).__name__}", REASON_INVALID_ARGUMENT,
                       argument=name)
    v = float(x)
    if math.isnan(v):
        raise _refusal(f"{name} must not be NaN", REASON_INVALID_ARGUMENT, argument=name)
    if math.isinf(v) and not (allow_inf and v > 0.0):
        raise _refusal(f"{name} must be finite, got {v!r}", REASON_INVALID_ARGUMENT, argument=name)
    if positive and not v > 0.0:
        raise _refusal(f"{name} must be > 0, got {v!r}", REASON_INVALID_ARGUMENT, argument=name)
    if nonneg and not v >= 0.0:
        raise _refusal(f"{name} must be >= 0, got {v!r}", REASON_INVALID_ARGUMENT, argument=name)
    return v


def _choice(x, allowed, name):
    if not (isinstance(x, str) and x in allowed):
        raise _refusal(f"{name} must be one of {allowed}, got {x!r}", REASON_INVALID_ARGUMENT, argument=name)
    return x


def _ro(a, dtype=np.float64):
    c = np.array(a, dtype=dtype, copy=True)
    c.setflags(write=False)
    return c


def _delta_b(b, scale):
    """Guard half-width of if_chain (spec section 6): 16 eps max(|b|, scale) + 4 ulp(b) (s)."""
    return 16.0 * _EPS * max(abs(b), scale) + 4.0 * math.ulp(b)


def _single_filter(filt, who):
    """The ONE 6.1 filter propagated in 6.2b: an AnalogFilter, or an IFChain with exactly one mixer-plane section and
    gain_v == 1 (convenience wrapper of CONTRACTS section 2). Cascades and gains belong to 6.3 / 6.6."""
    if isinstance(filt, _f.AnalogFilter):
        return filt
    if isinstance(filt, _cas.IFChain):
        secs = _cas.sections(filt, "mixer")
        if len(secs) != 1 or float(filt.gain_v) != 1.0:
            raise _refusal(f"{who}: only ONE 6.1 filter section with gain_v = 1 is propagated in 6.2b; cascades and "
                           f"amplifier gains belong to 6.3 / 6.6 (got {len(secs)} section(s), gain_v = "
                           f"{float(filt.gain_v)!r})", REASON_OUT_OF_SCOPE, sections=len(secs),
                           gain_v=float(filt.gain_v))
        return secs[0][1]
    raise _refusal(f"{who}: filt must be a 6.1 AnalogFilter (if_filter.design) or a single-section IFChain, got "
                   f"{type(filt).__name__}", REASON_INVALID_ARGUMENT, argument="filt")


def _modal_moments(m):
    """M1 >= int_0^inf s |h_sp(s)| ds and M2 >= int_0^inf s^2 |h_sp(s)| ds from |h_sp(s)| <= sum_k |r_k| e^{sigma_k s}
    (closed forms of the 6.1 residues: M1 = sum |r_k| / sigma_k^2, M2 = sum 2 |r_k| / |sigma_k|^3). DERIVED."""
    r = np.abs(np.asarray(m.residues))
    s = np.abs(np.asarray(m.poles).real)
    return math.fsum((r / s ** 2).tolist()), math.fsum((2.0 * r / s ** 3).tolist())


def _settling_time(m, amp_v, tol_v):
    """inf{tau >= 0 : amp_v Theta_bar(tau) <= tol_v} (s): 0 when already satisfied at 0; +inf for amp_v = +inf;
    otherwise the UPPER end of a bisection run to adjacent floats on the non-increasing closed form (as if_chain
    _tau_mem), so the reported value satisfies the inequality in floating-point evaluation."""
    if amp_v == 0.0:
        return 0.0
    if not math.isfinite(amp_v):
        return math.inf
    th = m.theta_bar
    ok = lambda tau: amp_v * th(tau) <= tol_v
    if ok(0.0):
        return 0.0
    lo, hi = 0.0, 1.0 / abs(float(m.sigma))
    while not ok(hi):
        lo, hi = hi, 2.0 * hi
        if not math.isfinite(hi):
            return math.inf
    while True:
        mid = lo + 0.5 * (hi - lo)
        if not (lo < mid < hi):
            return hi
        if ok(mid):
            hi = mid
        else:
            lo = mid


def _exp_tail(x, N):
    """sum_{n > N} x^n / n! for 0 <= x (DERIVED bound): <= x^{N+1}/(N+1)! / (1 - x/(N+2)) when x < N + 2 (the ratio of
    consecutive terms is <= x/(N+2)); +inf otherwise. Evaluated in the log domain, times (1 + 1e-9)."""
    if x == 0.0:
        return 0.0
    if not x < N + 2:
        return math.inf
    lg = (N + 1) * math.log(x) - math.lgamma(N + 2)
    if lg < -745.0:
        return 0.0
    if lg > 700.0:
        return math.inf
    return math.exp(lg) / (1.0 - x / (N + 2)) * (1.0 + 1e-9)


# ------------------------------------------------------------------------------------------ respiration input
@dataclass(frozen=True, eq=False)
class RespirationIFInput:
    """CW respiration as an EQUIVALENT IF-NODE INPUT (R6.1A-06 (a)); not an end-to-end respiratory target simulation.
    SYNTHETIC. u(t) = dc + A cos(phi0 + beta sin(w_r t)), beta = 4 pi x_r / lambda, w_r = 2 pi f_r.

    DERIVED bounds (closed forms, every t): sup|u| <= |dc| + |A|; sup|u'| <= |A| |beta| w_r;
    sup|u''| <= |A| |beta| w_r^2 (|beta| + 1) (u'' = -A cos(psi) (beta w_r cos w_r t)^2 + A sin(psi) beta w_r^2 sin w_r t).
    rounding_estimate_v (ESTIMATED, never a bound): 4 eps (|dc| + |A| (1 + |phi0| + |beta|)), the floating-point
    evaluation of the samples."""
    t_s: np.ndarray
    u_v: np.ndarray
    amplitude_v: float
    wavelength_m: float
    displacement_m: float
    rate_hz: float
    phase0_rad: float
    dc_v: float
    beta_rad: float
    omega_r_rad_s: float
    sup_bound_v: float
    lipschitz_bound_v_per_s: float
    curvature_bound_v_per_s2: float
    rounding_estimate_v: float
    bounds_basis: MappingProxyType
    model: str = RESPIRATION_MODEL
    validity_note: str = ("SYNTHETIC equivalent IF-node input (R6.1A-06 (a)): a phase-modulated CW baseband with a "
                          "sinusoidal displacement; not an end-to-end respiratory target simulation, not a measurement")
    units: MappingProxyType = _RESP_UNITS
    kinds: MappingProxyType = _RESP_KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE


def respiration_if_input(t_s, *, amplitude_v, wavelength_m, displacement_m, rate_hz, phase0_rad=0.0,
                         dc_v=0.0) -> RespirationIFInput:
    """u(t) = dc + A cos(phi0 + (4 pi / lambda) x(t)), x(t) = x_r sin(2 pi f_r t) at the instants t_s (s). SYNTHETIC;
    equivalent IF-node input (R6.1A-06 (a)); not an end-to-end respiratory target simulation. Refuses (ValueError,
    reason "invalid_argument") non-real or non-finite parameters, wavelength_m <= 0, rate_hz <= 0, and instants
    that are not a finite one-dimensional real array."""
    A = _real(amplitude_v, "amplitude_v")
    lam = _real(wavelength_m, "wavelength_m", positive=True)
    xr = _real(displacement_m, "displacement_m")
    fr = _real(rate_hz, "rate_hz", positive=True)
    phi0 = _real(phase0_rad, "phase0_rad")
    dc = _real(dc_v, "dc_v")
    try:
        if np.iscomplexobj(np.asarray(t_s)):
            raise TypeError("complex instants")
        t = np.array(t_s, dtype=np.float64, copy=True)
    except (TypeError, ValueError):
        raise _refusal("t_s must be a one-dimensional array of real instants", REASON_INVALID_ARGUMENT,
                       argument="t_s") from None
    if t.ndim != 1 or t.shape[0] == 0 or not bool(np.isfinite(t).all()):
        raise _refusal("t_s must be a non-empty, finite, one-dimensional real array", REASON_INVALID_ARGUMENT,
                       argument="t_s")
    beta = 2.0 * TWO_PI * xr / lam
    w = TWO_PI * fr
    u = dc + A * np.cos(phi0 + beta * np.sin(w * t))
    ab = abs(beta)
    return RespirationIFInput(
        t_s=_ro(t), u_v=_ro(u), amplitude_v=A, wavelength_m=lam, displacement_m=xr, rate_hz=fr, phase0_rad=phi0,
        dc_v=dc, beta_rad=beta, omega_r_rad_s=w, sup_bound_v=abs(dc) + abs(A),
        lipschitz_bound_v_per_s=abs(A) * ab * w, curvature_bound_v_per_s2=abs(A) * ab * w * w * (ab + 1.0),
        rounding_estimate_v=4.0 * _EPS * (abs(dc) + abs(A) * (1.0 + abs(phi0) + ab)),
        bounds_basis=MappingProxyType({
            "sup_bound_v": "DERIVED: |dc| + |A| (closed form)",
            "lipschitz_bound_v_per_s": "DERIVED: |A| |beta| w_r (closed form of u')",
            "curvature_bound_v_per_s2": "DERIVED: |A| |beta| w_r^2 (|beta| + 1) (closed form of u'')",
            "rounding_estimate_v": "ESTIMATED: floating-point evaluation of the samples (not a bound)"}))


# ------------------------------------------------------------------------------------- Jacobi-Anger prediction
def _transfer(obj, f_hz):
    """(h, phase_rad, group_delay_s) of a 6.1 filter or an IFChain (mixer plane) at f_hz >= 0."""
    if isinstance(obj, _f.AnalogFilter):
        r = _f.response(obj, f_hz)
    else:
        r = _cas.chain_response(obj, f_hz, "mixer")
    return np.asarray(r.h, dtype=complex), np.asarray(r.phase_rad, float), np.asarray(r.group_delay_s, float)


def _l1_bound(obj):
    """sup_w |H(jw)| <= |D| + ||h_sp||_1 <= |D| + h1_upper (CERTIFIED h1_upper of if_chain.modes); for an IFChain
    |G_v| prod_k (|D_k| + h1_upper_k) (sub-multiplicativity of the L1 norm of the impulse-response measures)."""
    if isinstance(obj, _f.AnalogFilter):
        m = _ic.modes(obj)
        return abs(float(m.D)) + float(m.h1_upper)
    p = abs(float(obj.gain_v))
    for _name, sec in _cas.sections(obj, "mixer"):
        m = _ic.modes(sec)
        p *= abs(float(m.D)) + float(m.h1_upper)
    return p


def _butterworth_lp(obj):
    """(section, |G|) when the response is ONE Butterworth low-pass (possibly with an ideal gain); else (None, None)."""
    if isinstance(obj, _f.AnalogFilter):
        if obj.family == "butterworth" and obj.kind == "lowpass":
            return obj, 1.0
        return None, None
    secs = _cas.sections(obj, "mixer")
    if len(secs) == 1 and secs[0][0] == "lpf" and secs[0][1].family == "butterworth":
        return secs[0][1], abs(float(obj.gain_v))
    return None, None


def _bessel_dft(beta, N):
    """J_n(beta), n = 0..N, by the M-point DFT of e^{j beta sin tau} (Jacobi-Anger: the DFT coefficient n is
    sum_l J_{n + l M}(beta)). Aliasing bound (DERIVED): |J_n^DFT - J_n| <= 2 sum_{k >= M - N} (|beta|/2)^k / k!.
    Returns (J (N+1,), alias_bound, max |imag| (ESTIMATED roundoff), M)."""
    M = 64
    while M < 2 * N + 2 * abs(beta) + 64:
        M *= 2
    tau = TWO_PI * np.arange(M) / M
    c = np.fft.fft(np.exp(1j * beta * np.sin(tau))) / M
    J = c[:N + 1].real.copy()
    imag = float(np.max(np.abs(c[:N + 1].imag)))
    alias = 2.0 * _exp_tail(abs(beta) / 2.0, M - N - 1)
    return J, alias, imag, M


@dataclass(frozen=True, eq=False)
class CWHarmonicPrediction:
    """Jacobi-Anger line spectrum of a RespirationIFInput through a 6.1 filter or an IFChain (mixer plane).
    SYNTHETIC. Arrays are indexed by the harmonic n = 0..N (one-sided; a_{-n} = conj(a_n), H(-f) = conj H(f)).

    bessel_j: J_n(beta) by DFT (alias bound `bessel_alias_bound`, DERIVED; `bessel_imag_residual` ESTIMATED);
    input_coefficients_v a_n (a_0 includes dc); transfer_h H(j 2 pi n f_r); output_coefficients_v H a_n;
    amplitude_factor |H|; phase_shift_rad (continuous branch); phase_delay_s = -arg H / (n w_r) (NaN at n = 0);
    group_delay_s tau_g(n f_r); group_delay_dc_s tau_g(0) (R6.0-21).
    truncation_input_bound_v = 2 |A| sum_{n>N} (|beta|/2)^n / n! (DERIVED from |J_n(beta)| <= (|beta|/2)^n / n!);
    truncation_output_bound_v = transfer_l1_bound x that; coefficient_error_bound_v = transfer_l1_bound 2 |A| (N + 1)
    bessel_alias_bound. butterworth_leading_order (APPROXIMATION of R6.0-21, an estimate): the RATIO
    1 - (f_n/f_c)^{2n_o} / 2 of |H(f_n)| to |G| |H(0)| for a single Butterworth low-pass (possibly with an ideal gain
    G of an IFChain), else None; butterworth_exact_ratio |H(f_n)| / (|G| |H(0)|) beside it (the SAME ratio, exact;
    R6.2b-01: both are dimensionless ratios, comparable for any |G|)."""
    harmonic_index: np.ndarray
    harmonic_frequencies_hz: np.ndarray
    bessel_j: np.ndarray
    input_coefficients_v: np.ndarray
    transfer_h: np.ndarray
    output_coefficients_v: np.ndarray
    amplitude_factor: np.ndarray
    phase_shift_rad: np.ndarray
    phase_delay_s: np.ndarray
    group_delay_s: np.ndarray
    group_delay_dc_s: float
    truncation_input_bound_v: float
    truncation_output_bound_v: float
    coefficient_error_bound_v: float
    transfer_l1_bound: float
    bessel_alias_bound: float
    bessel_imag_residual: float
    butterworth_leading_order: object
    butterworth_exact_ratio: object
    n_max: int
    dft_points: int
    rate_hz: float
    transfer_source: str
    validity_note: str
    units: MappingProxyType = _PRED_UNITS
    kinds: MappingProxyType = _PRED_KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE

    def evaluate(self, t_s):
        """Truncated steady state y_ss,N(t) = Re[d_0] + sum_{n=1..N} 2 Re[d_n e^{j n w_r t}] (V) at t_s (s)."""
        t = np.asarray(t_s, dtype=np.float64)
        w = TWO_PI * self.rate_hz
        y = np.full(t.shape, float(self.output_coefficients_v[0].real))
        for n in range(1, self.n_max + 1):
            y = y + 2.0 * (self.output_coefficients_v[n] * np.exp(1j * n * w * t)).real
        return y

    def input_series(self, t_s):
        """Truncated input series u_N(t) (V) with the same coefficients a_n (a consistency check of the expansion)."""
        t = np.asarray(t_s, dtype=np.float64)
        w = TWO_PI * self.rate_hz
        u = np.full(t.shape, float(self.input_coefficients_v[0].real))
        for n in range(1, self.n_max + 1):
            u = u + 2.0 * (self.input_coefficients_v[n] * np.exp(1j * n * w * t)).real
        return u


def _auto_n_max(A, beta):
    """Smallest N >= 1 with 2 |A| sum_{n>N} (|beta|/2)^n / n! <= 1e-15 |A| (capped at 1024)."""
    x = abs(beta) / 2.0
    if A == 0.0 or x == 0.0:
        return 1
    N = max(1, int(math.ceil(x)))
    while N <= 1024:
        if 2.0 * _exp_tail(x, N) <= 1e-15:
            return N
        N += 1
    raise _refusal(f"cw_harmonic_prediction: |beta| = {abs(beta)!r} rad needs more than 1024 harmonics for a 1e-15 "
                   f"relative truncation", REASON_TRUNCATION, beta_rad=beta)


def cw_harmonic_prediction(chain_or_filter, params, n_max=None) -> CWHarmonicPrediction:
    """Jacobi-Anger steady-state prediction of a RespirationIFInput `params` through `chain_or_filter` (a 6.1
    AnalogFilter or an IFChain, mixer plane; negative harmonics by conjugate symmetry). SYNTHETIC; DERIVED.
    n_max: None (smallest N with an input truncation 2 |A| sum_{n>N} (|beta|/2)^n / n! <= 1e-15 |A|, i.e. relative to
    |A|, not to |A| + |dc|) or an integer >= 1. The truncation bound uses
    |J_n(beta)| <= (|beta|/2)^|n| / |n|!; sup|H| <= transfer_l1_bound (CERTIFIED h1_upper of if_chain.modes)."""
    if not isinstance(params, RespirationIFInput):
        raise _refusal("cw_harmonic_prediction: params must be a RespirationIFInput (respiration_if_input)",
                       REASON_INVALID_ARGUMENT, argument="params")
    if isinstance(chain_or_filter, _f.AnalogFilter):
        obj = chain_or_filter
        src = f"if_filter.response ({obj.family} {obj.kind}, order {obj.order}, f_c {obj.fc_hz!r} Hz)"
    elif isinstance(chain_or_filter, _cas.IFChain):
        obj = chain_or_filter
        src = "if_cascade.chain_response (plane 'mixer')"
    else:
        raise _refusal("cw_harmonic_prediction: chain_or_filter must be a 6.1 AnalogFilter or an IFChain",
                       REASON_INVALID_ARGUMENT, argument="chain_or_filter")
    A, beta, phi0, dc, fr = params.amplitude_v, params.beta_rad, params.phase0_rad, params.dc_v, params.rate_hz
    if n_max is None:
        N = _auto_n_max(A, beta)
    else:
        if isinstance(n_max, bool) or not isinstance(n_max, (int, np.integer)) or int(n_max) < 1:
            raise _refusal("n_max must be None or an integer >= 1", REASON_INVALID_ARGUMENT, argument="n_max")
        N = int(n_max)
    J, alias, imag, M = _bessel_dft(beta, N)
    n = np.arange(N + 1)
    a = np.where(n % 2 == 0, A * J * math.cos(phi0), 1j * A * J * math.sin(phi0)).astype(complex)
    a[0] = a[0] + dc
    f = n * fr
    h, ph, gd = _transfer(obj, f.astype(float))
    d = h * a
    with np.errstate(divide="ignore", invalid="ignore"):
        pdelay = np.where(n > 0, -ph / (TWO_PI * f), np.nan)
    _h0, _ph0, gd0 = _transfer(obj, np.array([0.0]))
    l1 = _l1_bound(obj)
    tin = 2.0 * abs(A) * _exp_tail(abs(beta) / 2.0, N)
    bw, g = _butterworth_lp(obj)
    hb0 = abs(complex(_f.response(bw, np.array([0.0])).h[0])) if bw is not None else 0.0
    if bw is not None and g * hb0 > 0.0:
        # R6.2b-01: BOTH members of the pair are ratios to |G| |H(0)| (dimensionless, comparable for any gain)
        approx = 1.0 - 0.5 * (f / bw.fc_hz) ** (2 * bw.order)
        exact = np.abs(h) / (g * hb0)
        approx, exact = _ro(approx), _ro(exact)
    else:
        approx = exact = None
    note = ("SYNTHETIC Jacobi-Anger prediction (oracle J of R6.0-04) of the equivalent IF-node input (R6.1A-06 (a)); "
            "not an end-to-end respiratory target simulation. Steady state only (no transient); truncation and DFT "
            "alias bounds DERIVED; butterworth_leading_order is the R6.0-21 leading-order APPROXIMATION, not a bound.")
    return CWHarmonicPrediction(
        harmonic_index=_ro(n, np.int64), harmonic_frequencies_hz=_ro(f), bessel_j=_ro(J), input_coefficients_v=_ro(a,
        complex), transfer_h=_ro(h, complex), output_coefficients_v=_ro(d, complex), amplitude_factor=_ro(np.abs(h)),
        phase_shift_rad=_ro(ph), phase_delay_s=_ro(pdelay), group_delay_s=_ro(gd), group_delay_dc_s=float(gd0[0]),
        truncation_input_bound_v=tin, truncation_output_bound_v=l1 * tin,
        coefficient_error_bound_v=l1 * 2.0 * abs(A) * (N + 1) * alias, transfer_l1_bound=l1, bessel_alias_bound=alias,
        bessel_imag_residual=imag, butterworth_leading_order=approx, butterworth_exact_ratio=exact, n_max=N,
        dft_points=M, rate_hz=fr, transfer_source=src, validity_note=note)


# ------------------------------------------------------------------------------------ equivalent-input propagation
@dataclass(frozen=True, eq=False)
class EquivalentInputResult:
    """Method P on the respiration equivalent input plus its Jacobi-Anger steady state. SYNTHETIC.

    filtered: the if_chain.FilteredIF of propagate_samples (declared bounds DERIVED from the closed forms of
    RespirationIFInput, see declared_bounds_basis); prediction: CWHarmonicPrediction; steady_state_v: y_ss,N at t_s;
    transient_bound_v (REST only, DERIVED): (|dc| + |A|) Theta_bar(t - t0) >= |y_true - y_ss|; None for an explicit
    start; steady_state_deviation_bound_v = transient_bound_v + truncation_output_bound_v + coefficient_error_bound_v
    (REST), so |output_v - steady_state_v| <= output_error_bound_v + steady_state_deviation_bound_v at unmasked
    instants. input_rounding_estimate_v: ESTIMATED floating-point error of the input samples (not in any bound;
    input_error_bound_v of the call is the caller's value, default 0: the samples are taken as the declared input)."""
    filtered: object
    input: RespirationIFInput
    prediction: CWHarmonicPrediction
    steady_state_v: np.ndarray
    transient_bound_v: object
    steady_state_deviation_bound_v: object
    input_rounding_estimate_v: float
    declared_bounds_basis: MappingProxyType
    output_bound_conditional: bool
    provenance: MappingProxyType
    validity_note: str
    units: MappingProxyType = _EQ_UNITS
    kinds: MappingProxyType = _EQ_KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE


def filter_equivalent_input(filt, inp, *, initial_state="rest", x0=None, provenance=None, x0_bound_v=None,
                            output_tolerance_v, n_max=None, input_error_bound_v=0.0) -> EquivalentInputResult:
    """Filter the respiration equivalent IF-node input (R6.1A-06 (a)) through ONE 6.1 filter by method P
    (if_chain.propagate_samples, unchanged) with the DERIVED declared bounds sup|u| <= |dc| + |A|, sup|u'| <= |A| |beta|
    w_r, sup|u''| <= |A| |beta| w_r^2 (|beta| + 1), no boundaries; and attach the Jacobi-Anger steady state at the
    record instants (valid after warm-up). initial_state 'rest' (D-9 default) or 'explicit' (x0, provenance,
    x0_bound_v passed through). SYNTHETIC. Refusals: those of propagate_samples (unchanged), and ValueError
    (reason invalid_argument / out_of_scope) for a non-RespirationIFInput or a cascade."""
    F = _single_filter(filt, "filter_equivalent_input")
    if not isinstance(inp, RespirationIFInput):
        raise _refusal("filter_equivalent_input: inp must be a RespirationIFInput (respiration_if_input)",
                       REASON_INVALID_ARGUMENT, argument="inp")
    _choice(initial_state, INITIAL_STATES, "initial_state")
    e_in = _real(input_error_bound_v, "input_error_bound_v", nonneg=True)
    fi = _ic.propagate_samples(
        F, np.array(inp.t_s, dtype=np.float64), np.array(inp.u_v, dtype=np.float64), initial_state=initial_state,
        x0=x0, provenance=provenance, x0_bound_v=x0_bound_v, input_sup_v=inp.sup_bound_v,
        input_lipschitz_v_per_s=inp.lipschitz_bound_v_per_s, curvature_v_per_s2=inp.curvature_bound_v_per_s2,
        input_error_bound_v=e_in, output_tolerance_v=output_tolerance_v)
    pred = cw_harmonic_prediction(F, inp, n_max)
    t = np.asarray(inp.t_s, dtype=np.float64)
    yss = pred.evaluate(t)
    if initial_state == "rest":
        m = _ic.modes(F)
        trans = (abs(inp.dc_v) + abs(inp.amplitude_v)) * np.asarray(m.theta_bar(t - t[0]), dtype=np.float64)
        dev = trans + pred.truncation_output_bound_v + pred.coefficient_error_bound_v
        trans, dev = _ro(trans), _ro(dev)
    else:
        trans = dev = None
    basis = MappingProxyType({
        "input_sup_v": "DERIVED: |dc| + |A| (RespirationIFInput closed form)",
        "input_lipschitz_v_per_s": "DERIVED: |A| |beta| w_r (closed form)",
        "curvature_v_per_s2": "DERIVED: |A| |beta| w_r^2 (|beta| + 1) (closed form)",
        "input_error_bound_v": f"caller value {e_in!r} V (default 0: the samples are the declared input); the "
                               "floating-point rounding of the samples is reported as input_rounding_estimate_v "
                               "(ESTIMATED) and is not in the bound",
        "boundaries": "none (the input is analytic on the whole record)"})
    note = ("SYNTHETIC. " + RESPIRATION_MODEL + ". Method P output (if_chain.propagate_samples) with DERIVED declared "
            "bounds; steady_state_v is the Jacobi-Anger steady state, valid after warm-up (REST: the deviation of the "
            "true response from it is <= steady_state_deviation_bound_v). Not a measurement.")
    prov = MappingProxyType({"entry_point": "filter_equivalent_input", "method": "if_chain.propagate_samples",
                             "prediction": "cw_harmonic_prediction (Jacobi-Anger, DFT Bessel coefficients)",
                             "filter": MappingProxyType({"family": F.family, "kind": F.kind, "order": F.order,
                                                         "fc_hz": F.fc_hz}),
                             "initial_state": initial_state, "n_max": pred.n_max})
    return EquivalentInputResult(filtered=fi, input=inp, prediction=pred, steady_state_v=_ro(yss),
                                 transient_bound_v=trans, steady_state_deviation_bound_v=dev,
                                 input_rounding_estimate_v=inp.rounding_estimate_v, declared_bounds_basis=basis,
                                 output_bound_conditional=False, provenance=prov, validity_note=note)


# ------------------------------------------------------------------------------------ Stage 5 extended propagation
@dataclass(frozen=True, eq=False)
class SegmentPrediction:
    """Closed-form prediction for one target in one Stage 1 segment (configuration closed forms; SYNTHETIC).

    Steady window [window_start_s, window_end_s) (LO and echo on the same segment, clipped to the record);
    beat_frequency_hz f_b = kappa f(t_tx) - f(t - tau_lo) at the window midpoint (signed); doppler_frequency_hz f_D;
    range_beat_hz -s D; differential_delay_s D = tau_e - tau_lo; beat_rate_hz_per_s (kappa^2 - 1) s;
    phase_curvature_rad pi |f_b'| (T_w/2)^2 (max deviation of the beat phase from its tangent at the midpoint);
    transfer_h H(f_b) (signed frequency), amplitude_factor, phase_shift_rad, group_delay_s tau_g(f_b);
    filter_phase_bias_rad arg H(f_b) - arg H(f_b,range) (exact) and filter_phase_bias_linear_rad -2 pi
    tau_g(f_b,range) (f_b - f_b,range) (D2.5 linearization, an estimate). quasi_static_bound_v (DERIVED): A_hat
    (r M1 + pi |f_b'| M2) >= |y_i - Re[a_i e^{j theta_i} H(j theta_i')]| on the window, apart from the memory term
    2 A_hat Theta_bar(t - window_start_s) (settled_from_s uses 2 U_in Theta_bar <= settling tolerance). The bound is an
    exact inequality under the stated hypotheses (constant f_b' on the segment, distinct poles), not only a first-order
    statement (R6.2b-10).
    MIDPOINT vs INSTANTANEOUS transfer (R6.2b-04): transfer_h, amplitude_factor, phase_shift_rad and
    predicted_output_amplitude_v use H at the MIDPOINT beat f_b(t_mid), a representative value of the window; the
    quasi-static bound is relative to H at the INSTANTANEOUS beat f_b(t) = f_b(t_mid) + f_b' (t - t_mid).
    midpoint_transfer_deviation_bound (DERIVED, dimensionless) = pi M1 |f_b'| T_w >= sup over the window of
    |H(f_b(t)) - H(f_b(t_mid))| (|dH/d omega| <= int s |h_sp(s)| ds <= M1, |f_b(t) - f_b(t_mid)| <= |f_b'| T_w / 2);
    0 for a stationary target. So |y_i - Re[a_i e^{j theta_i} transfer_h]| <= quasi_static_bound_v + A_hat
    midpoint_transfer_deviation_bound (+ the memory term) on the window.
    input_amplitude_v: |target_difference_envelope_v| of Stage 5 at check_instant_s; predicted_output_amplitude_v =
    amplitude_factor x input_amplitude_v; amplitude_bound_v = A_hat (catalogue). beat_check (an `indicator`): "CHECKED"
    when the closed form f_b at check_instant_s equals Stage 5 beat_frequency_hz there within 1e-9 f_max, "MISMATCH"
    otherwise, "NOT_CHECKED" without a valid sample in the window. It is a CROSS-MODULE CONSISTENCY check of the sign
    convention (6.2b and Stage 5 share the project closed forms), not an independent physics validation (R6.2b-09)."""
    target: int
    segment_label: str
    segment_index: int
    generator_start_s: float
    generator_end_s: float
    slope_hz_per_s: float
    window_start_s: float
    window_end_s: float
    window_midpoint_s: float
    settled_from_s: float
    settled: bool
    beat_frequency_hz: float
    doppler_frequency_hz: float
    range_beat_hz: float
    differential_delay_s: float
    kappa: float
    beat_rate_hz_per_s: float
    phase_curvature_rad: float
    quasi_static_bound_v: float
    midpoint_transfer_deviation_bound: float
    transfer_h: complex
    amplitude_factor: float
    phase_shift_rad: float
    group_delay_s: float
    filter_phase_bias_rad: float
    filter_phase_bias_linear_rad: float
    input_amplitude_v: float
    predicted_output_amplitude_v: float
    amplitude_bound_v: float
    check_instant_s: float
    stage5_beat_frequency_hz: float
    beat_check_difference_hz: float
    beat_check: str
    units: MappingProxyType = _SEG_UNITS
    kinds: MappingProxyType = _SEG_KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = _SEG_NOTE


@dataclass(frozen=True, eq=False)
class DwellRecord:
    """One SFCW dwell (field level, all filtered constituents together). SYNTHETIC.

    Steady window [window_start_s, window_end_s): the LO dwell span [b + tau_lo, b' + tau_lo) minus the merged
    transition sets of the filtered constituents (longest remaining piece), clipped to the record. level_instant_s:
    the last valid unmasked sample at or after settled_from_s in the window (NaN when none: settled False);
    level_v: the Stage 5 field there; transfer_dc H(0); predicted_output_v = H(0) level_v when dc_level (every
    filtered constituent has a zero outside ceiling, i.e. a constant level per dwell), else NaN (a Doppler tone: use
    the SegmentPrediction records); output_v and output_error_bound_v of method P at level_instant_s;
    settling_bound_v = 2 U_in Theta_bar(level_instant_s - window_start_s) (DERIVED), so |y_true - H(0) level_true| <=
    settling_bound_v there for a constant level."""
    dwell_index: int
    step: int
    step_frequency_hz: float
    window_start_s: float
    window_end_s: float
    settled_from_s: float
    settled: bool
    level_instant_s: float
    level_v: float
    transfer_dc: float
    predicted_output_v: float
    output_v: float
    output_error_bound_v: float
    settling_bound_v: float
    dc_level: bool
    units: MappingProxyType = _DWELL_UNITS
    kinds: MappingProxyType = _DWELL_KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = _DWELL_NOTE


@dataclass(frozen=True, eq=False)
class ExtendedFilteredIF:
    """Result of propagate_extended. SYNTHETIC.

    filtered: the if_chain.FilteredIF of propagate_samples (output_v, bound fields, masks, warm_up, ...; its own
    kinds / units / conventions apply); residual_bound_v: {region: (N,) array} REST Theorem U-C series of
    if_chain.residual_bounds for the difference field (u, s regions; +inf arrays for an explicit start, empty for the
    total field); total_deviation_bound_v = filtered.output_error_bound_v + sum of residual series;
    curvature_v_per_s2: the per-cell K_cell array (N - 1) handed to method P; zero_intervals: the zero-filled
    transition intervals (policy "gap"); edge_reclassified: sample indices reclassified uncertain because a zero
    interval is cut by the record edge there; settling_time_s, settling_short (SFCW: settling_time_s <=
    settling_ratio T_step; None otherwise); predictions (SegmentPrediction), dwells (DwellRecord, SFCW only);
    declared_bounds_basis per declared term; output_bound_conditional True when any declared term is ESTIMATED."""
    filtered: object
    field: str
    waveform_kind: str
    delay_model: str
    transition_policy: str
    residual_bound_v: MappingProxyType
    residual_basis: MappingProxyType
    total_deviation_bound_v: np.ndarray
    curvature_v_per_s2: np.ndarray
    zero_intervals: tuple
    transition_intervals: MappingProxyType
    edge_reclassified: tuple
    derived_inputs: MappingProxyType
    declared_bounds_basis: MappingProxyType
    output_bound_conditional: bool
    settling_time_s: float
    settling_tolerance_v: float
    settling_ratio: float
    settling_short: object
    settling_policy: str
    predictions: tuple
    dwells: tuple
    provenance: MappingProxyType
    validity_note: str
    units: MappingProxyType = _EXT_UNITS
    kinds: MappingProxyType = _EXT_KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE

    @property
    def output_v(self):
        return self.filtered.output_v

    @property
    def masked(self):
        return self.filtered.masked


def _waveform_kind(w):
    if isinstance(w, _wf.LinearFMWaveform):
        return "sawtooth" if w.cfg.waveform == "sawtooth" else "triangle"
    if isinstance(w, _wf.SteppedFrequencyWaveform):
        return "sfcw"
    if isinstance(w, _wf.CWWaveform):
        return "cw"
    raise _refusal("propagate_extended: waveform outside sawtooth, triangle, SFCW and CW", REASON_OUT_OF_SCOPE)


def _stage5_array(a, name, N, dtype):
    arr = np.asarray(a)
    if arr.ndim != 1 or arr.shape[0] != N:
        raise _refusal(f"propagate_extended: Stage 5 field {name!r} is not a one-dimensional array of the length of "
                       f"t_s", REASON_INVALID_ARGUMENT, argument=name)
    return np.array(arr, dtype=dtype, copy=True)


def _merge(intervals):
    """Merge half-open intervals that overlap or touch; ascending list of [a, z]."""
    out = []
    for a, z in sorted(intervals):
        if out and a <= out[-1][1]:
            if z > out[-1][1]:
                out[-1][1] = z
        else:
            out.append([a, z])
    return out


def _k_term(c, w):
    """|k| A_hat (w^2 + Omega_dot + 2 r w + r2) (V/s^2) of a catalogue row at the angular-frequency ceiling w."""
    return abs(c.k) * c.A_hat * (w * w + c.omega_dot + 2.0 * c.r * w + c.r2)


def _curvature_cells(t, rows, trans, inside_is_outside):
    """Per-cell K_cell (V/s^2, N - 1): the outside ceiling where the cell does not meet T_j, and max(inside, outside)
    where it does (as 6.2a); for the triangle (inside_is_outside) the outside ceiling everywhere (DERIVED 6.2b: f is
    continuous and S-Lipschitz, so |f(t - tau_lo) - kappa f(t_tx)| <= S |D|_max + |1 - kappa| f_max at EVERY instant,
    which is the catalogue's outside ceiling). Cell k meets [a, z) when t_k < z and t_{k+1} > a."""
    N1 = int(t.shape[0]) - 1
    if not rows:
        return np.zeros(N1)
    lo, hi = t[:-1], t[1:]
    meet = np.zeros((N1, len(rows)), dtype=bool)
    if not inside_is_outside:
        for j, ivs in enumerate(trans):
            for a, z in ivs:
                k0 = int(np.searchsorted(hi, a, side="right"))
                k1 = int(np.searchsorted(lo, z, side="left"))
                if k1 > k0:
                    meet[k0:k1, j] = True
    pats, inv = np.unique(meet, axis=0, return_inverse=True)
    vals = []
    for p in pats.tolist():
        terms = []
        for c, ins in zip(rows, p):
            w = max(c.omega_ceiling_in, c.omega_ceiling_out) if ins else c.omega_ceiling_out
            terms.append(_k_term(c, w))
        vals.append(math.fsum(terms))
    return np.asarray(vals, dtype=np.float64)[np.asarray(inv).reshape(-1)]


def _segments(wkind, w, lo, hi):
    """Stage 1 segments [b, b') meeting the generator-time span [lo, hi]: (label, index, b, b', slope)."""
    out = []
    if wkind in ("sawtooth", "triangle"):
        cfg = w.cfg
        T, Tc, S = float(cfg.T_rep), float(cfg.Tc), float(cfg.slope)
        for n in range(int(math.floor(lo / T)) - 1, int(math.floor(hi / T)) + 2):
            b = n * T
            if wkind == "sawtooth":
                if Tc < T:
                    out.append(("ramp", n, b, b + Tc, S))
                    out.append(("idle", n, b + Tc, (n + 1) * T, 0.0))
                else:
                    out.append(("ramp", n, b, (n + 1) * T, S))
            else:
                out.append(("up", n, b, b + Tc, S))
                out.append(("down", n, b + Tc, (n + 1) * T, -S))
    elif wkind == "sfcw":
        T = float(w.T_step)
        for j in range(int(math.floor(lo / T)) - 1, int(math.floor(hi / T)) + 2):
            out.append((f"step{j % w.N}", j, j * T, (j + 1) * T, 0.0))
    else:
        out.append(("cw", 0, -math.inf, math.inf, 0.0))
    return out


def _target_motion(spec, c, model):
    """(kappa, q) with t_tx(t) = kappa (t - tau_rx) - q (closed forms of moving_target.py); None for a moving target
    under 'stop_and_hop' (piecewise delay: no segment prediction)."""
    R, v, tr = float(spec.range_m), float(spec.velocity_mps), float(spec.t_ref_s)
    if model == "exact":
        kap, den = (c - v) / (c + v), c + v
    elif model == "first_order":
        kap, den = 1.0 - 2.0 * v / c, c
    else:
        if v != 0.0:
            return None
        kap, den = 1.0, c
    return kap, 2.0 * (R - v * tr) / den


def _freq(w, wkind, x):
    """Stage 1 instantaneous frequency f(x) (Hz) at generator instants x (array)."""
    return np.asarray(w.inst_frequency(np.asarray(x, dtype=np.float64)), dtype=np.float64)


def _segment_predictions(result, w, wkind, model, c_prop, tau_rx, tau_lo, F, m, d_rows, t, valid, t_set, f_max):
    cfg3 = result.config.stage4.stage3
    t0, t1 = float(t[0]), float(t[-1])
    M1, M2 = _modal_moments(m)
    tg = result.signal.targets
    beat5 = np.asarray(tg.beat_frequency_hz, dtype=np.float64)
    env5 = np.asarray(tg.target_difference_envelope_v)
    ntg = len(cfg3.targets)
    shapes_ok = beat5.shape == (ntg, t.shape[0]) and env5.shape == (ntg, t.shape[0])
    out = []
    for i, spec in enumerate(cfg3.targets, start=1):
        mot = _target_motion(spec, c_prop, model)
        row = d_rows.get(f"d:target{i}")
        if mot is None or row is None:
            continue
        kap, q = mot
        t_tx = lambda tt: kap * (tt - tau_rx) - q
        E = lambda b: tau_rx + (b + q) / kap
        lo = min(t0 - tau_lo, t_tx(t0))
        hi = max(t1 - tau_lo, t_tx(t1))
        for label, idx, b, b2, s in _segments(wkind, w, lo, hi):
            if wkind == "cw":
                ws, we = t0, t1
            else:
                ws = max(b + tau_lo, E(b), t0)
                we = min(b2 + tau_lo, E(b2), t1)
            if not we > ws:
                continue
            tm = 0.5 * (ws + we)
            Tw = we - ws

            def beat_at(tt):
                ftx = _freq(w, wkind, [t_tx(tt)])[0]
                flo = _freq(w, wkind, [tt - tau_lo])[0]
                return kap * ftx - flo, (kap - 1.0) * ftx

            fb, fD = beat_at(tm)
            D = (tm - t_tx(tm)) - tau_lo
            frange = -s * D
            fdot = (kap * kap - 1.0) * s
            r = _f.response(F, np.array([fb, frange], dtype=np.float64))
            h = complex(r.h[0])
            ph = float(r.phase_rad[0])
            gd = float(r.group_delay_s[0])
            bias = float(r.phase_rad[0] - r.phase_rad[1])
            bias_lin = -TWO_PI * float(r.group_delay_s[1]) * (fb - frange)
            ks = np.flatnonzero(valid & (t >= ws) & (t < we))
            if ks.size and shapes_ok:
                k = int(ks[np.argmin(np.abs(t[ks] - tm))])
                fbk, _ = beat_at(float(t[k]))
                b5 = float(beat5[i - 1, k])
                diff = fbk - b5
                check = "CHECKED" if abs(diff) <= 1e-9 * f_max else "MISMATCH"
                amp_in = float(abs(env5[i - 1, k]))
                tk = float(t[k])
            else:
                tk, b5, diff, check, amp_in = math.nan, math.nan, math.nan, "NOT_CHECKED", math.nan
            sf = ws + t_set
            out.append(SegmentPrediction(
                target=i, segment_label=label, segment_index=int(idx), generator_start_s=float(b),
                generator_end_s=float(b2), slope_hz_per_s=float(s), window_start_s=float(ws), window_end_s=float(we),
                window_midpoint_s=float(tm), settled_from_s=float(sf), settled=bool(sf < we),
                beat_frequency_hz=float(fb), doppler_frequency_hz=float(fD), range_beat_hz=float(frange),
                differential_delay_s=float(D), kappa=float(kap), beat_rate_hz_per_s=float(fdot),
                phase_curvature_rad=math.pi * abs(fdot) * (0.5 * Tw) ** 2,
                quasi_static_bound_v=row.A_hat * (row.r * M1 + math.pi * abs(fdot) * M2),
                midpoint_transfer_deviation_bound=math.pi * M1 * abs(fdot) * Tw, transfer_h=h,
                amplitude_factor=abs(h), phase_shift_rad=ph, group_delay_s=gd, filter_phase_bias_rad=bias,
                filter_phase_bias_linear_rad=bias_lin, input_amplitude_v=amp_in,
                predicted_output_amplitude_v=abs(h) * amp_in, amplitude_bound_v=float(row.A_hat), check_instant_s=tk,
                stage5_beat_frequency_hz=b5, beat_check_difference_hz=diff, beat_check=check))
    return tuple(out)


def _dwell_records(w, x, t, fi, merged, tau_lo, F, m, U_in, t_set, dc_level):
    t0, t1 = float(t[0]), float(t[-1])
    T = float(w.T_step)
    freqs = np.asarray(w.step_frequencies(), dtype=np.float64)
    h0 = float(np.real(_f.response(F, np.array([0.0])).h[0]))
    out_v = np.asarray(fi.output_v)
    ob = np.asarray(fi.output_error_bound_v)
    usable = ~np.asarray(fi.masked)
    out = []
    for j in range(int(math.floor((t0 - tau_lo) / T)) - 1, int(math.floor((t1 - tau_lo) / T)) + 2):
        s0, s1 = j * T + tau_lo, (j + 1) * T + tau_lo
        pieces = [[s0, s1]]
        for a, z in merged:
            nxt = []
            for p0, p1 in pieces:
                if z <= p0 or a >= p1:
                    nxt.append([p0, p1])
                    continue
                if a > p0:
                    nxt.append([p0, a])
                if z < p1:
                    nxt.append([z, p1])
            pieces = nxt
        pieces = [[max(p0, t0), min(p1, t1)] for p0, p1 in pieces]
        pieces = [p for p in pieces if p[1] > p[0]]
        if not pieces:
            continue
        ws, we = max(pieces, key=lambda p: p[1] - p[0])
        sf = ws + t_set
        ks = np.flatnonzero(usable & (t >= ws) & (t < we) & (t >= sf))
        k = int(ks[-1]) if ks.size else None
        if k is None:
            lt = lv = pv = ov = obv = sb = math.nan
        else:
            lt = float(t[k])
            lv = float(x[k])
            pv = h0 * lv if dc_level else math.nan
            ov = float(out_v[k])
            obv = float(ob[k])
            sb = 2.0 * U_in * float(m.theta_bar(lt - ws))
        out.append(DwellRecord(dwell_index=int(j), step=int(j % w.N), step_frequency_hz=float(freqs[j % w.N]),
                               window_start_s=float(ws), window_end_s=float(we), settled_from_s=float(sf),
                               settled=k is not None, level_instant_s=lt, level_v=lv, transfer_dc=h0,
                               predicted_output_v=pv, output_v=ov, output_error_bound_v=obv, settling_bound_v=sb,
                               dc_level=bool(dc_level)))
    return tuple(out)


def propagate_extended(filt, result, *, field="difference", initial_state="rest", x0=None, provenance=None,
                       x0_bound_v=None, transition_policy=None, undefined_input_policy="mask_to_end",
                       output_tolerance_v, residual_tolerance_v=math.inf, settling_tolerance_v=None,
                       settling_ratio=0.1, settling_policy="refuse") -> ExtendedFilteredIF:
    """Propagate the Stage 5 REAL-channel IF field through ONE 6.1 filter by method P (if_chain.propagate_samples,
    unchanged) for constant-velocity moving targets, triangle FMCW, SFCW, and the stationary sawtooth / CW scenes of
    6.2a as limiting cases. SYNTHETIC.

    Derived inputs (configuration closed forms of if_chain.constituents on the record padded by 4 delta_b; DERIVED):
    boundaries = every family instant (L, E_i, P_i, B+tau_L) of the filtered rows; U_in = sum |k| A_hat;
    U' = sum |k| A_hat (omega_bar + r) with omega_bar = max(inside, outside) (triangle: outside, DERIVED 6.2b);
    per-cell K_cell (6.2a rule; triangle: outside ceiling everywhere). Transitions T_i = if_chain.transition_set.
    transition_policy: None = "gap" for sawtooth and SFCW, "filter" for triangle and CW; "gap" zero-fills the merged
    transition intervals (zero_intervals of propagate_samples, dev = U_in, valid interior samples gap_masked, later
    instants memory_masked); a valid edge sample inside an interval cut by the record edge is reclassified uncertain
    (edge_reclassified; the 6.2a open_lo / open_hi rule has no propagate_samples argument). Masks: uncertain =
    result.uncertain; undefined = out_of_domain_any | (~uncertain & ~domain_defined_all) (the 6.2a classification).
    input_error_bound_v: difference field nanmax(difference_error_bound_v) (DERIVED, Stage 5 kind bound at the
    samples); total field nanmax(total_error_bound_v) (ESTIMATED, D-J): the output bound is then conditional.
    Residual (difference field): REST -> if_chain.residual_bounds (Theorem U-C, CERTIFIED full norms); explicit ->
    +inf (no public whole-past evaluator); residual_tolerance_v finite refuses when the residual sum exceeds it at an
    unmasked instant (reason residual_tolerance_exceeded); math.inf (default) reports only.
    SFCW settling: settling_time_s = inf{tau : 2 U_in Theta_bar(tau) <= settling_tolerance_v (default
    output_tolerance_v)}; when settling_time_s > settling_ratio T_step: settling_policy "refuse" -> ValueError reason
    settling_not_short (checked before propagation), "flag" -> settling_short False.
    Refusals (ValueError with details): invalid arguments; I/Q architecture (6.3); field "total" without
    total_output_evaluated; antenna memory evaluated with memory_s > 0; a cascade or gain; and every refusal of
    propagate_samples, constituents, transition_set and residual_bounds (unchanged)."""
    F = _single_filter(filt, "propagate_extended")
    _choice(field, FIELDS, "field")
    _choice(initial_state, INITIAL_STATES, "initial_state")
    if transition_policy is not None:
        _choice(transition_policy, TRANSITION_POLICIES, "transition_policy")
    _choice(undefined_input_policy, UNDEFINED_POLICIES, "undefined_input_policy")
    eps_y = _real(output_tolerance_v, "output_tolerance_v", positive=True)
    eps_u = _real(residual_tolerance_v, "residual_tolerance_v", positive=True, allow_inf=True)
    tol_s = eps_y if settling_tolerance_v is None else _real(settling_tolerance_v, "settling_tolerance_v",
                                                             positive=True)
    ratio = _real(settling_ratio, "settling_ratio", positive=True)
    _choice(settling_policy, SETTLING_POLICIES, "settling_policy")
    # ---- scope (configuration only)
    cfg5 = result.config
    if cfg5.iq is not None:
        raise _refusal("propagate_extended: the I/Q architecture is outside 6.2b (REAL channel only; I/Q is 6.3)",
                       REASON_OUT_OF_SCOPE, architecture="iq")
    if field == "total" and result.total_output_evaluated is not True:
        raise _refusal("propagate_extended: field='total' needs total_output_evaluated = True on the Stage 5 result",
                       REASON_OUT_OF_SCOPE, field=field)
    mem_s = cfg5.stage4.antenna.memory_s
    de = result.domain_evaluated
    if bool(de["antenna_memory"]) and mem_s is not None and float(mem_s) > 0.0:
        raise _refusal("propagate_extended: antenna memory (memory_s > 0) is outside 6.2b", REASON_OUT_OF_SCOPE,
                       memory_s=float(mem_s))
    cfg3 = cfg5.stage4.stage3
    w = cfg3.waveform
    wkind = _waveform_kind(w)
    model = cfg3.delay_model
    # ---- record
    t = result.t_s
    if not (isinstance(t, np.ndarray) and t.dtype == np.float64 and t.ndim == 1):
        raise _refusal("propagate_extended: result.t_s is not a float64 one-dimensional array", REASON_INVALID_ARGUMENT,
                       argument="t_s")
    t = np.array(t, dtype=np.float64, copy=True)
    N = int(t.shape[0])
    if N < 2:
        raise _refusal("propagate_extended: fewer than two instants", REASON_NO_USABLE_INSTANT)
    if not (bool(np.isfinite(t).all()) and bool((t[1:] > t[:-1]).all())):
        raise _refusal("propagate_extended: instants not finite and strictly increasing", REASON_INVALID_ARGUMENT,
                       argument="t_s")
    x = _stage5_array(result.total_v if field == "total" else result.difference_v, field + "_v", N, np.float64)
    e_diff = _stage5_array(result.difference_error_bound_v, "difference_error_bound_v", N, np.float64)
    e_tot = _stage5_array(result.total_error_bound_v, "total_error_bound_v", N, np.float64)
    unc = _stage5_array(result.uncertain, "uncertain", N, bool)
    dda = _stage5_array(result.domain_defined_all, "domain_defined_all", N, bool)
    ood = _stage5_array(result.out_of_domain_any, "out_of_domain_any", N, bool)
    undefined = ood | (~unc & ~dda)
    t0, t1 = float(t[0]), float(t[-1])
    scale = t1 - t0
    pad = 4.0 * _delta_b(max(abs(t0), abs(t1)), scale)
    # ---- catalogue (configuration closed forms, padded record)
    cons = _ic.constituents(result, t0 - pad, t1 + pad)
    regions = ("d",) if field == "difference" else ("d", "u", "s")
    rows = tuple(c for c in cons if c.branch == "real" and c.region in regions)
    bounded = tuple(c for c in cons if c.branch == "real" and c.region in ("u", "s"))
    bset = set()
    for c in rows:
        for inst in c.families.values():
            bset.update(float(b) for b in np.asarray(inst).tolist())
    boundaries = tuple(sorted(bset))
    trans = tuple(tuple((float(a), float(z)) for a, z in _ic.transition_set(result, c)) for c in rows)
    tri = wkind == "triangle"
    pol = transition_policy if transition_policy is not None else ("filter" if wkind in ("triangle", "cw") else "gap")
    U_in = math.fsum(abs(c.k) * c.A_hat for c in rows)
    U_p = math.fsum(abs(c.k) * c.A_hat * ((c.omega_ceiling_out if tri else max(c.omega_ceiling_out,
                                                                                  c.omega_ceiling_in)) + c.r)
                    for c in rows)
    curv = _curvature_cells(t, rows, trans, tri)
    merged = _merge([iv for tr in trans for iv in tr])
    # ---- settling (before the propagation; SFCW refusal)
    m = _ic.modes(F)
    t_set = _settling_time(m, 2.0 * U_in, tol_s)
    short = None
    if wkind == "sfcw":
        short = bool(t_set <= ratio * float(w.T_step))
        if not short and settling_policy == "refuse":
            raise _refusal(f"propagate_extended: SFCW settling time {t_set!r} s (2 U_in Theta_bar <= {tol_s!r} V) is "
                           f"not << T_step = {float(w.T_step)!r} s (ratio {ratio!r}); use a faster filter, a longer "
                           f"dwell, or settling_policy='flag'", REASON_SETTLING_NOT_SHORT, settling_time_s=t_set,
                           T_step_s=float(w.T_step), settling_ratio=ratio, settling_tolerance_v=tol_s)
    # ---- zero intervals (policy gap) and edge reclassification
    unc_eff = unc.copy()
    zivs = []
    edge = []
    if pol == "gap":
        for a, z in merged:
            g1 = a if a > t0 else t0
            g2 = z if z < t1 else t1
            if g2 > g1:
                zivs.append((float(g1), float(g2)))
                if g1 == t0 and not unc_eff[0] and not undefined[0]:
                    unc_eff[0] = True
                    edge.append(0)
                if g2 == t1 and not unc_eff[-1] and not undefined[-1]:
                    unc_eff[-1] = True
                    edge.append(N - 1)
    # ---- input error
    if field == "difference":
        ev = e_diff[~np.isnan(e_diff)]
        e_in = float(np.max(ev)) if ev.size else math.inf
        e_basis = "DERIVED: nanmax difference_error_bound_v (Stage 5 kind bound at the samples)"
    else:
        ev = e_tot[~np.isnan(e_tot)]
        e_in = float(np.max(ev)) if ev.size else math.inf
        e_basis = ("ESTIMATED: nanmax total_error_bound_v (Stage 5 total_error_bound_v treated as an estimate, D-J); "
                   "the output bound is CONDITIONAL on it")
    if not math.isfinite(e_in):
        raise _refusal("propagate_extended: no finite Stage 5 input error bound on the record", REASON_NO_USABLE_INSTANT)
    # ---- method P (if_chain, unchanged)
    fi = _ic.propagate_samples(
        F, t, x, initial_state=initial_state, x0=x0, provenance=provenance, x0_bound_v=x0_bound_v,
        boundaries=boundaries, uncertain=unc_eff, zero_intervals=tuple(zivs), undefined=undefined,
        input_sup_v=U_in, input_lipschitz_v_per_s=U_p, curvature_v_per_s2=curv, input_error_bound_v=e_in,
        undefined_input_policy=undefined_input_policy, output_tolerance_v=eps_y)
    # ---- residual (difference field)
    residual = {}
    res_basis = {}
    if field == "difference" and bounded:
        if initial_state == "rest":
            rb = _ic.residual_bounds(F, result)
            for k_, s_ in rb.series.items():
                residual[k_] = np.array(s_, dtype=np.float64)
                res_basis[k_] = str(rb.enclosure_basis[k_])
        else:
            for reg in sorted({c.region for c in bounded}, key=lambda q: ("u", "s").index(q)):
                residual[reg] = np.full(N, math.inf)
                res_basis[reg] = "NONE: explicit start, no public whole-past residual evaluator (+inf)"
    res_sum = np.zeros(N)
    for k_ in residual:
        res_sum = res_sum + residual[k_]
    unmasked = ~np.asarray(fi.masked)
    if math.isfinite(eps_u) and residual:
        bad = np.flatnonzero(unmasked & ~(res_sum <= eps_u))
        if bad.size:
            k = int(bad[0])
            raise _refusal(f"propagate_extended: residual bound {float(res_sum[k])!r} V exceeds residual_tolerance_v "
                           f"= {eps_u!r} V at the unmasked instant index {k}", REASON_RESIDUAL_TOLERANCE_EXCEEDED,
                           index=k, residual_v=float(res_sum[k]), residual_tolerance_v=eps_u)
    total_dev = np.asarray(fi.output_error_bound_v) + res_sum
    # ---- predictions
    d_rows = {c.name: c for c in rows if c.region == "d"}
    valid = (~unc_eff) & (~undefined) & np.isfinite(x)
    tau_rx = float(result.signal.targets.delays.rx_delay_s)
    tau_lo = float(result.signal.targets.delays.lo_delay_s)
    f_max = float(w.f_max)
    preds = _segment_predictions(result, w, wkind, model, float(cfg3.c), tau_rx, tau_lo, F, m, d_rows, t, valid,
                                 t_set, f_max)
    dwells = ()
    if wkind == "sfcw":
        dc = all(c.omega_ceiling_out == 0.0 for c in rows)
        dwells = _dwell_records(w, x, t, fi, merged, tau_lo, F, m, U_in, t_set, dc)
    basis = MappingProxyType({
        "input_sup_v": "DERIVED: U_in = sum |k| A_hat over the filtered catalogue rows (if_chain.constituents, "
                       "configuration closed forms on the record padded by 4 delta_b)",
        "input_lipschitz_v_per_s": "DERIVED: U' = sum |k| A_hat (omega_bar + r), omega_bar = max(inside, outside) "
                                   + ("(triangle: outside ceiling, DERIVED 6.2b)" if tri else "(6.2a rule)"),
        "curvature_v_per_s2": "DERIVED: per-cell K_cell, " + ("outside ceiling everywhere (triangle, DERIVED 6.2b)"
                                                             if tri else "max(inside, outside) on cells meeting T_i "
                                                                         "(6.2a rule)"),
        "input_error_bound_v": e_basis,
        "boundaries": "DERIVED: family instants of the filtered rows (closed forms)",
        "zero_intervals": ("DERIVED: merged transition sets T_i (if_chain.transition_set), clipped to the record"
                           if pol == "gap" else "none (transition policy filter)")})
    conditional = any(v.startswith("ESTIMATED") for v in basis.values())
    derived = MappingProxyType({
        "U_in_v": U_in, "U_prime_v_per_s": U_p, "e_in_v": e_in,
        "curvature_min_v_per_s2": float(np.min(curv)) if curv.size else None,
        "curvature_max_v_per_s2": float(np.max(curv)) if curv.size else None,
        "boundaries": len(boundaries), "rows": tuple(c.name for c in rows),
        "bounded_rows": tuple(c.name for c in bounded)})
    note = ("SYNTHETIC. Method P (if_chain.propagate_samples, unchanged) on the Stage 5 REAL-channel field "
            f"'{field}' ({wkind}, delay model {model!r}, transition policy {pol!r}); declared bounds DERIVED from "
            "configuration closed forms (declared_bounds_basis). ")
    if conditional:
        note += "The output bound is CONDITIONAL on an ESTIMATED declared term (field total, D-J). "
    if field == "difference":
        note += ("residual_bound_v bounds the response to the u and s regions omitted from difference_v (REST: "
                 "Theorem U-C of if_chain.residual_bounds; explicit start: +inf). ")
    if pol == "gap":
        note += (f"{len(zivs)} merged transition interval(s) zero-filled (dev = U_in); valid interior samples "
                 "gap_masked and later instants memory_masked until U_in Theta_bar <= eps_y/2. ")
    if edge:
        note += f"Edge samples {tuple(edge)} reclassified uncertain (zero interval cut by the record edge). "
    note += ("Segment predictions are configuration closed forms (steady state after settled_from_s; quasi-static "
             "for moving targets within quasi_static_bound_v). Not a measurement.")
    prov = MappingProxyType({
        "entry_point": "propagate_extended", "method": "if_chain.propagate_samples (6.2a method P)",
        "filter": MappingProxyType({"family": F.family, "kind": F.kind, "order": F.order, "fc_hz": F.fc_hz}),
        "waveform": wkind, "delay_model": model, "field": field, "initial_state": initial_state,
        "transition_policy": pol, "undefined_input_policy": undefined_input_policy,
        "residual_tolerance_v": eps_u, "delta_b_scale_s": scale, "pad_s": pad})
    return ExtendedFilteredIF(
        filtered=fi, field=field, waveform_kind=wkind, delay_model=model, transition_policy=pol,
        residual_bound_v=MappingProxyType({k_: _ro(v_) for k_, v_ in residual.items()}),
        residual_basis=MappingProxyType(res_basis), total_deviation_bound_v=_ro(total_dev),
        curvature_v_per_s2=_ro(curv), zero_intervals=tuple(zivs),
        transition_intervals=MappingProxyType({c.name: tr for c, tr in zip(rows, trans)}),
        edge_reclassified=tuple(edge), derived_inputs=derived, declared_bounds_basis=basis,
        output_bound_conditional=conditional, settling_time_s=t_set, settling_tolerance_v=tol_s,
        settling_ratio=ratio, settling_short=short, settling_policy=settling_policy, predictions=preds,
        dwells=dwells, provenance=prov, validity_note=note)
