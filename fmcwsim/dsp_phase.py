"""Extension E8a - PHASE PROCESSING of a complex (I/Q) digitalized record. SYNTHETIC / educational.

Record: build_ext/E8a/IMPLEMENTATION_NOTES.md. Imports (read-only): dsp_record, dsp_slowtime, dsp_radar. Nothing here touches Stages 1-7.

WHAT IT DOES. Consumes ONLY digitalized data: a `dsp_record.SampledRecord` with an I/Q pair (z = level_i + j level_q) or a
`dsp_slowtime.SlowTimeSeries` (the complex value of one range bin versus the chirp index). It NEVER receives a true displacement,
position or velocity (the optional `declared_max_speed_mps` is a DECLARED HYPOTHESIS about the scene, not ground truth; a test
shows that no result depends on any truth object). Functions:
  * `arctan_phase`      wrapped phase psi = atan2(Q, I) in (-pi, pi] and the magnitude; a zero sample REFUSES (phase undefined);
  * `unwrap_phase`      EXPLICIT unwrap: the wrapped steps are re-wrapped to (-pi, pi]; the NUMBER and the LOCATIONS of the 2 pi
                        corrections are reported (`correction_after_index`, `correction_cycles`, `cycle_offset`); the step margin
                        pi - max|step| is reported and a step closer to pi than the policy limit REFUSES (`on_ambiguous='refuse'`)
                        or is FLAGGED (`'flag'`); never a silent unwrap;
  * `estimate_dc_offset` / `compensate_dc_offset`  circle fit of the I/Q trajectory (algebraic Kasa fit, geometric Gauss-Newton /
                        Levenberg-Marquardt refinement, or the plain mean as a documented special case); identifiability is
                        reported, a weakly identified fit REFUSES unless `strict=False`;
  * `detrend_phase`     least-squares polynomial detrending of an EXPLICITLY unwrapped phase (a wrapped phase is refused);
  * `remove_polynomial_drift`  polynomial drift removal of the I and Q components (DC-drift variant, documented caveats);
  * `phase_noise_model` SNR-limited phase error (MODEL) and the Gaussian-model probability of a wrong unwrap step (MODEL);
  * `max_unwrap_speed_mps` the unwrap validity condition |v|max T_s < lambda / 4 expressed in speed.
A REAL record has no unique phase (cos(b) = cos(-b); the analytic signal needs the quadrature that a real channel lacks): every phase
function REFUSES it (`PhaseRefusal.parameter == 'record'`); no |.|-based substitute is offered here.

SIGNED CONVENTIONS (from dsp_radar, the single source). The echo phase is -4 pi R / lambda (R receding positive, v = dR/dt): a
displacement dR changes the phase by -4 pi dR / lambda; the line of z = I + jQ sits at +f_b (IQ_LINE_SIGN = +1). The unwrapped
phase of a CW record is therefore NEGATIVE-going for a receding target. The unwrapped phase is known only up to an additive
2 pi n (reference = the wrapped value of the FIRST sample).

UNWRAP VALIDITY (the condition is a HYPOTHESIS, never a result). The explicit unwrap is exact if and only if every TRUE step of the
phase between consecutive samples has |step| < pi. For a displacement phase that is |dR/dt|max T_s < lambda / 4
(`max_unwrap_speed_mps`; dsp_radar.doppler_nyquist_velocity). The DATA cannot prove it: a true step of 1.2 pi is observed as -0.8 pi
with a comfortable-looking margin. What is checked from the data is only the OBSERVED margin pi - max|wrapped step| (reported), the
declared speed bound when given (refused if it violates the condition) and, when a noise variance is declared, the margin in units
of the MODEL step-noise standard deviation. Statistical wrong-step probability: `phase_noise_model.unwrap_error_probability` (a GAUSSIAN-tail MODEL
that UNDERSTATES the exact Rician-phase probability: by about x4 at SNR 10 and x1.6 at SNR 30 for a true step pi - 4 sigma_step, E8TM-06; it is a lower
estimate, not a conservative bound).

DC OFFSET (CIRCLE FIT). z[k] = A exp(j phi_k) + D with D a constant complex number: the trajectory lies on a circle of centre D and
radius A. The fitted centre is the TOTAL STATIC COMPLEX COMPONENT of the series: receiver imperfections (self-mixing, LO leakage:
the hardware DC offset) PLUS every static reflector in the same series; from the digitalized series ALONE these are INDISTINGUISHABLE
(a static target adds a constant exactly like an offset). The distinction is possible only through another dimension: in a fast-
time (beat) record a hardware offset sits at beat frequency 0 (range bin 0) while a static target at R > 0 sits at f_b != 0; in a
single range-bin slow-time series both are the constant of that bin. Identifiable (derived): at least three non-collinear points
(algebraic); with noise, the arc must be long enough and the radius must exceed the noise (`min_arc_rad`, `min_radius_over_noise`,
POLICY); a record whose trajectory is a point (no AC part) has NO identifiable offset (refused): offset and signal are the same
number. Removing the circle centre PRESERVES the dc information of the motion phase (Park et al., see LITERATURE); removing the mean
does not (it also removes the static phasor of the signal) unless the signal part averages to zero.

KINDS (docstrings of each function say which applies).
  exact relation: atan2 / wrapping algebra, the correction bookkeeping identity phi = psi + 2 pi cycle_offset, the polynomial-LS
      closed form, Kasa normal equations;
  model approximation: phase error 1/(2 SNR) (small noise), Gaussian wrong-step probability, LS covariance of the circle fit
      (asymptotic, isotropic white Gaussian noise);
  numerical discretization: floating-point atan2 and cumulative sums (error ~ N eps rad), Levenberg-Marquardt tolerance;
  educational simplification: ideal I/Q (no imbalance correction), constant offset (no drift unless `remove_polynomial_drift`).

LITERATURE (read-only; nothing copied; build_ext/E8a/IMPLEMENTATION_NOTES.md). Park, Boric-Lubecke, Lubecke, "Arctangent demodulation
with DC offset compensation in quadrature Doppler radar receiver systems", IEEE T-MTT 2007, PDF pp. 1-7 (text layer read): the DC
offset has two sources, receiver hardware imperfections and reflections from stationary objects (PDF p. 3); the dc information
needed for arctangent demodulation must be preserved, i.e. the centre of the I/Q arc (PDF pp. 1-2, 4-5) [CONFIRMED AS PRINTED, text
layer]. Detrending technique for denoising in CW radar (Sensors, 17 PDF pages, text layer): polynomial fitting of the I/Q drift,
the order is chosen empirically (a fifth order is reported as adequate in THEIR conditions, PDF pp. 11-12; NOT adopted as a default
here) [CONFIRMED AS PRINTED, abstract and Sec. 2.2]. The circle-fit algebra, the phase-noise variance, the unwrap bookkeeping and the
Legendre-basis detrending below are DERIVED in-project with independent oracles in tests/test_ext_e8a_phase.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from scipy.optimize import least_squares

from . import dsp_radar as _dr
from . import dsp_record as _rec
from . import dsp_slowtime as _st

__all__ = ["PhaseRefusal", "PhaseResult", "UnwrapResult", "DCOffsetEstimate", "DCCompensation", "DetrendResult", "DriftRemoval",
           "PhaseNoiseModel", "arctan_phase", "unwrap_phase", "estimate_dc_offset", "compensate_dc_offset", "detrend_phase",
           "remove_polynomial_drift", "phase_noise_model", "max_unwrap_speed_mps"]

LABEL = "SYNTHETIC"
SCOPE = ("E8a phase processing of a complex (I/Q) digitalized record: arctangent phase, explicit unwrap, circle-fit DC offset, "
         "detrending, SNR-limited phase error (MODEL); real channels refused; no imbalance correction, no motion estimation")
_EPS = float(np.finfo(float).eps)
_TWO_PI = 2.0 * math.pi
EDGE_FRACTION = 0.1                 # POLICY: a wrapped step with |step| > pi (1 - 0.1) is flagged / refused as near the ambiguity limit
STEP_SIGMAS = 4.0                   # POLICY: with a declared noise variance the limit is pi - 4 sigma_step (Gaussian P(|N(0,1)| > 4) = 6e-5; the exact Rician-phase tail is up to ~4x heavier at SNR 10, see PhaseNoiseModel)
LOW_MAGNITUDE_FRACTION = 0.1        # POLICY: |z| < 0.1 median|z| marks a sample whose phase is dominated by noise
SNR_MIN_LINEAR = 10.0               # POLICY: the first-order phase-noise model is evaluated only for A^2 / sigma_c^2 >= 10 (10 dB)
MIN_ARC_RAD = math.pi / 2.0         # POLICY: circle-fit arc coverage below pi/2 is weakly identified
MIN_RADIUS_OVER_NOISE = 5.0         # POLICY: fitted radius / radial residual std below 5 is weakly identified
MIN_CIRCLE_POINTS = 5
MAX_POLY_ORDER = 9
FIT_METHODS = ("circle_geometric", "circle_algebraic", "mean")
UNITS = MappingProxyType({"phase_rad": "rad", "magnitude": "same unit as the record samples (V)", "t_s": "s", "dt_s": "s",
                          "offset": "same unit as the record samples (V), complex", "radius": "V",
                          "std_rad": "rad", "displacement_m": "m", "speed_mps": "m/s", "cycle_offset": "cycles of 2 pi (integer)",
                          "rate_rad_per_s": "rad/s", "arc_coverage_rad": "rad"})
KINDS = MappingProxyType({
    "arctan_phase": "EXACT definition (atan2 wrapped to (-pi, pi]); NUMERICAL rounding",
    "unwrap_phase": "EXACT bookkeeping (phi = psi + 2 pi cycle_offset); VALID only under the step hypothesis |true step| < pi",
    "dc_offset": "ESTIMATE (least-squares circle fit, NUMERICAL); covariance is a MODEL (asymptotic, white isotropic Gaussian noise)",
    "detrend_phase": "ESTIMATE (least-squares polynomial in a Legendre basis; EXACT closed form of the LS problem)",
    "phase_noise_model": "MODEL (first-order small-noise; Gaussian wrong-step probability)",
    "max_unwrap_speed": "EXACT relation given the model (lambda / (4 T_s))",
})
CONVENTIONS = MappingProxyType({
    "phase": "psi = atan2(Q, I) in (-pi, pi]; z = I + jQ; the echo phase of a receding target decreases (-4 pi R / lambda)",
    "unwrap": "phi_k = psi_k + 2 pi cycle_offset_k; reference = wrapped value of the first sample; defined up to 2 pi n",
    "correction": "correction_after_index[i] = k means the step between samples k and k+1 was re-wrapped; correction_cycles[i] = +1 "
                  "adds +2 pi to samples k+1 ... (the wrapped step was < -pi), -1 adds -2 pi",
    "offset": "D = fitted circle centre (I + jQ); compensated sample = z - D",
    "time": "SampledRecord: t_s grid of the record; SlowTimeSeries: t = m T_rep (relative to the first chirp)",
    "real_channel": "no unique phase: refused",
})
HYPOTHESES = MappingProxyType({
    "unwrap": "every true phase step between consecutive samples satisfies |step| < pi (|v|max T_s < lambda / 4 for a displacement)",
    "dc": "z = A exp(j phi) + D: constant D, constant |A|, white isotropic noise; the centre = hardware offset + all static returns",
    "phase_noise": "z = A exp(j phi) + w, w circular complex Gaussian white of KNOWN variance, A^2 / sigma_c^2 >= SNR_MIN",
    "detrend": "the removed polynomial includes any constant-velocity motion and slow drift of the true phase",
})


class PhaseRefusal(ValueError):
    """A case dsp_phase does not support or an invalid parameter. `parameter` names the offending parameter."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _num(x, name, *, positive=False, nonneg=False):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise PhaseRefusal(name, f"must be a finite real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise PhaseRefusal(name, f"must be finite, got {x!r}")
    if positive and not v > 0.0:
        raise PhaseRefusal(name, f"must be > 0, got {x!r}")
    if nonneg and v < 0.0:
        raise PhaseRefusal(name, f"must be >= 0, got {x!r}")
    return v


# ------------------------------------------------------------------------------------------------------------- source
@dataclass(frozen=True, eq=False)
class _Series:
    z: np.ndarray
    dt: float
    t_s: np.ndarray
    input_status: object
    kind: str
    warnings: tuple
    fs: object = None


def _series(source, name="record") -> _Series:
    """The complex samples, their interval and the carried Stage 7 flags of an I/Q record or a slow-time series (else refused)."""
    if isinstance(source, _rec.SampledRecord):
        if not source.is_iq:
            raise PhaseRefusal(name, "a REAL record has no unique phase (cos(b) = cos(-b): the sign of the phase slope is lost and "
                                     "the analytic signal needs a quadrature the channel does not have): refused; use an I/Q record")
        z = np.asarray(source.samples, dtype=complex)
        return _Series(z, 1.0 / float(source.fs), np.asarray(source.t_s, dtype=float), source.input_status, "SampledRecord",
                       tuple(source.warnings), float(source.fs))
    if isinstance(source, _st.SlowTimeSeries):
        z = np.asarray(source.values, dtype=complex)
        return _Series(z, float(source.t_rep_s), np.arange(z.size, dtype=float) * float(source.t_rep_s), source.input_status,
                       "SlowTimeSeries", tuple(source.warnings))
    raise PhaseRefusal(name, "must be a dsp_record.SampledRecord (I/Q) or a dsp_slowtime.SlowTimeSeries (plain arrays: build a "
                             "record with dsp_record.from_arrays first)")


def _check_samples(s: _Series, minimum=2):
    z = s.z
    if z.size < minimum:
        raise PhaseRefusal("record", f"N = {z.size} < {minimum} samples")
    if not np.all(np.isfinite(z)):
        raise PhaseRefusal("record", "non-finite samples")
    if np.any(np.abs(z) == 0.0):
        raise PhaseRefusal("record", f"{int(np.count_nonzero(np.abs(z) == 0.0))} sample(s) are exactly zero: the phase of a zero "
                                     "sample is undefined and it is never filled or interpolated")


def _certified(status) -> bool:
    return bool(getattr(status, "input_certified", False))


def _wrapped(z):
    """psi = atan2(Q, I) wrapped to (-pi, pi] (dsp_radar.wrap_phase maps the -pi that atan2 returns for Q = -0.0 to +pi)."""
    return np.asarray(_dr.wrap_phase(np.arctan2(z.imag, z.real)), dtype=float)


# ------------------------------------------------------------------------------------------------------ arctangent phase
@dataclass(frozen=True, eq=False)
class PhaseResult:
    """Wrapped phase psi[k] = atan2(Q, I) in (-pi, pi] and magnitude |z[k]| of an I/Q record. `low_magnitude` marks samples with |z| <
    LOW_MAGNITUDE_FRACTION median|z| (their phase is dominated by noise, POLICY); `n_low_magnitude` counts them. dt_s / t_s: sample
    interval and instants (a slow-time series: dt = T_rep, t = m T_rep). input_status / input_certified are carried, never promoted."""
    phase_rad: np.ndarray
    magnitude: np.ndarray
    low_magnitude: np.ndarray
    n_low_magnitude: int
    magnitude_median: float
    n: int
    dt_s: float
    t_s: np.ndarray
    source_kind: str
    input_status: object
    input_certified: bool
    warnings: tuple
    validity_note: str
    label: str = LABEL
    scope: str = SCOPE
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS


def arctan_phase(source) -> PhaseResult:
    """Wrapped arctangent phase of an I/Q record (EXACT definition atan2(Q, I), mapped to (-pi, pi]; NUMERICAL: rounding of the
    two-argument arctangent, ~eps rad). A real record, a zero sample or non-finite samples are REFUSED. The wrapped phase is the
    phase modulo 2 pi: use `unwrap_phase` (explicit, reported) to obtain a continuous phase."""
    s = _series(source)
    _check_samples(s)
    mag = np.abs(s.z)
    med = float(np.median(mag))
    low = mag < LOW_MAGNITUDE_FRACTION * med
    warns = list(s.warnings)
    if int(np.count_nonzero(low)):
        warns.append(f"{int(np.count_nonzero(low))} sample(s) have |z| < {LOW_MAGNITUDE_FRACTION} median|z|: their phase is dominated by "
                     "noise (POLICY flag)")
    if not _certified(s.input_status):
        warns.append(_rec.NOT_CERTIFIED_NOTE)
    return PhaseResult(_ro(_wrapped(s.z)), _ro(mag), _ro(low), int(np.count_nonzero(low)), med, int(s.z.size), s.dt, _ro(s.t_s),
                       s.kind, s.input_status, _certified(s.input_status), tuple(warns),
                       "wrapped phase = phase modulo 2 pi; the phase of a sample with |z| ~ noise is meaningless (low_magnitude)")


# ------------------------------------------------------------------------------------------------------------ phase noise
@dataclass(frozen=True)
class PhaseNoiseModel:
    """MODEL: phase error of z = A exp(j phi) + w, w circular complex Gaussian with E|w|^2 = sigma_c^2 (V^2, KNOWN). First order for
    A >> |w|: delta = Im(w exp(-j phi)) / A, var = sigma_c^2 / (2 A^2) = 1 / (2 SNR), SNR = A^2 / sigma_c^2 (DERIVED; the exact Rician-phase
    variance is the oracle). std_rad (per sample), step_std_rad = sqrt(2) std (the error of a difference of two independent samples),
    displacement_std_m = lambda std / (4 pi) (None without a wavelength; dsp_radar relation). status EVALUATED only for SNR >=
    SNR_MIN_LINEAR (POLICY), else NOT_EVALUATED with the reason (values NaN).
    LIMIT OF THE MODEL (E8TM-06; oracle in the tests: the exact Rician-phase density, numerical integration): the small-noise Gaussian std is exact only as
    SNR -> infinity; the exact Rice phase has a std larger by 2.9 % at SNR 10, 0.8 % at 30, 0.25 % at 100 and HEAVIER TAILS, so the Gaussian wrong-step probability
    `unwrap_error_probability` UNDERSTATES the exact one: for a true step pi - 4 sigma_step the model gives 3.17e-5 where the exact value is 1.40e-4 at SNR 10 (x4.4),
    5.0e-5 at SNR 30 (x1.6) and 3.6e-5 at SNR 100 (x1.14). Use it as an order-of-magnitude LOWER estimate in the supported range SNR >= 10, never as a conservative bound."""
    status: str
    reason: str
    amplitude_v: float
    noise_variance_v2: float
    snr_linear: float
    std_rad: float
    step_std_rad: float
    displacement_std_m: object
    snr_min_linear: float
    hypotheses: MappingProxyType = HYPOTHESES
    label: str = LABEL
    kinds: MappingProxyType = KINDS
    units: MappingProxyType = UNITS

    def unwrap_error_probability(self, true_step_rad: float) -> float:
        """MODEL: P(the observed step of two independent noisy samples leaves (-pi, pi]) for a TRUE step d with |d| < pi, Gaussian step
        error of std `step_std_rad`: Q((pi - |d|) / s) + Q((pi + |d|) / s), Q = Gaussian tail. NaN when the model is NOT_EVALUATED. Gaussian MODEL: a LOWER
        estimate of the exact Rician-phase probability (understated by ~1.6x - 4.4x for SNR 30 - 10 near the 4-sigma limit, see the class docstring)."""
        if self.status != "EVALUATED":
            return math.nan
        d = abs(_num(true_step_rad, "true_step_rad"))
        if d >= math.pi:
            raise PhaseRefusal("true_step_rad", "|step| >= pi: the unwrap is already invalid for the noise-free step")
        s = self.step_std_rad
        q = lambda x: 0.5 * math.erfc(x / (s * math.sqrt(2.0)))   # noqa: E731
        return q(math.pi - d) + q(math.pi + d)


def phase_noise_model(amplitude_v, noise_variance_v2, *, wavelength_m=None, snr_min_linear=SNR_MIN_LINEAR) -> PhaseNoiseModel:
    """The SNR-limited phase error statement (MODEL, see `PhaseNoiseModel`). amplitude_v = A (V), noise_variance_v2 = sigma_c^2 (V^2,
    I and Q variances added). wavelength_m (optional) gives the displacement-equivalent std lambda std / (4 pi)."""
    a = _num(amplitude_v, "amplitude_v", positive=True)
    v = _num(noise_variance_v2, "noise_variance_v2", positive=True)
    smin = _num(snr_min_linear, "snr_min_linear", positive=True)
    lam = None if wavelength_m is None else _num(wavelength_m, "wavelength_m", positive=True)
    snr = a * a / v
    if snr < smin:
        return PhaseNoiseModel("NOT_EVALUATED", f"SNR = {snr:.4g} < {smin:g}: the small-noise phase model does not hold (the phase "
                               "error distribution is the Rician one, not small and not Gaussian)", a, v, snr, math.nan, math.nan,
                               None if lam is None else math.nan, smin)
    std = math.sqrt(1.0 / (2.0 * snr))
    disp = None if lam is None else abs(float(_dr.velocity_from_phase_increment(std, 1.0, lam)))   # dT = 1 s: v numerically = dR
    return PhaseNoiseModel("EVALUATED", "", a, v, snr, std, math.sqrt(2.0) * std, disp, smin)


def max_unwrap_speed_mps(wavelength_m, dt_s) -> float:
    """lambda / (4 T_s) [m/s]: the largest |dR/dt| whose phase step 4 pi |dR/dt| T_s / lambda stays below pi per sample (EXACT given
    the model; dsp_radar.doppler_nyquist_velocity). The unwrap hypothesis requires |v|max < this value."""
    try:
        return float(_dr.doppler_nyquist_velocity(wavelength_m, dt_s))
    except _dr.Stage8Refusal as exc:
        raise PhaseRefusal(exc.parameter, str(exc)) from exc


# ---------------------------------------------------------------------------------------------------------------- unwrap
@dataclass(frozen=True, eq=False)
class UnwrapResult:
    """Explicitly unwrapped phase. phase_wrapped (psi), phase_unwrapped (phi = psi + 2 pi cycle_offset, reference = psi[0]), cycle_offset
    (integer array, cycles of 2 pi added to each sample), n_corrections (number of re-wrapped steps), correction_after_index[i] (step
    between samples k and k+1) and correction_cycles[i] (+1: +2 pi added from k+1 on; -1: -2 pi). step_rad = the wrapped steps (in
    (-pi, pi]), max_abs_step_rad, step_margin_rad = pi - max|step| (the OBSERVED margin: it does not prove the true steps were below pi),
    threshold_rad (the ambiguity limit used), flagged_steps (indices k with |step_k| > threshold), status UNWRAPPED /
    UNWRAPPED_WITH_AMBIGUOUS_STEPS. speed_limit_mps (lambda / (4 T_s), None without a wavelength), declared_speed_status (None /
    SATISFIED), noise (a PhaseNoiseModel or None) and margin_sigmas (margin / step_std, None without noise). `conditions` states the
    validity hypothesis. input_status / input_certified carried."""
    phase_wrapped: np.ndarray
    phase_unwrapped: np.ndarray
    cycle_offset: np.ndarray
    n_corrections: int
    correction_after_index: np.ndarray
    correction_cycles: np.ndarray
    step_rad: np.ndarray
    max_abs_step_rad: float
    step_margin_rad: float
    threshold_rad: float
    flagged_steps: np.ndarray
    status: str
    magnitude: np.ndarray
    n: int
    dt_s: float
    t_s: np.ndarray
    speed_limit_mps: object
    declared_speed_status: object
    noise: object
    margin_sigmas: object
    conditions: str
    source_kind: str
    input_status: object
    input_certified: bool
    warnings: tuple
    validity_note: str
    label: str = LABEL
    scope: str = SCOPE
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS


def unwrap_phase(source, *, on_ambiguous="refuse", min_margin_fraction=EDGE_FRACTION, wavelength_m=None,
                 declared_max_speed_mps=None, noise_variance_v2=None) -> UnwrapResult:
    """EXPLICIT phase unwrap of an I/Q record (see the module docstring for the validity hypothesis). The wrapped steps d_k = psi[k+1] -
    psi[k] are re-wrapped to (-pi, pi] (dsp_radar.wrap_phase), n_k = (d_k - wrapped d_k) / (2 pi) in {-1, 0, 1} are the 2 pi corrections
    (counted and located), phi = psi[0] + cumsum(wrapped d). EXACT bookkeeping; NUMERICAL rounding ~ N eps rad.
    on_ambiguous: 'refuse' (default: a step with |step| > threshold REFUSES, parameter 'step_margin') or 'flag' (status
    UNWRAPPED_WITH_AMBIGUOUS_STEPS and the indices). threshold = pi (1 - min_margin_fraction), or, when noise_variance_v2 is declared,
    pi - 4 sigma_step with sigma_step the MODEL step-noise std at the median magnitude (NOT_EVALUATED noise -> the policy threshold, said in
    the warnings). wavelength_m (+ the sample interval) gives the speed limit lambda / (4 T_s); declared_max_speed_mps (a HYPOTHESIS about the
    scene, never ground truth) >= that limit REFUSES ('declared_max_speed_mps'). Refuses a real record, a zero sample, < 3 samples."""
    if on_ambiguous not in ("refuse", "flag"):
        raise PhaseRefusal("on_ambiguous", f"must be 'refuse' or 'flag', got {on_ambiguous!r}")
    mf = _num(min_margin_fraction, "min_margin_fraction", positive=True)
    if not mf < 1.0:
        raise PhaseRefusal("min_margin_fraction", "must be < 1")
    s = _series(source)
    _check_samples(s, 3)
    psi = _wrapped(s.z)
    raw = np.diff(psi)
    step = np.asarray(_dr.wrap_phase(raw), dtype=float)
    n_k = np.rint((raw - step) / _TWO_PI).astype(np.int64)
    phi = psi[0] + np.concatenate([[0.0], np.cumsum(step)])
    cyc = np.concatenate([[0], -np.cumsum(n_k)]).astype(np.int64)
    idx = np.flatnonzero(n_k != 0).astype(np.int64)
    mag = np.abs(s.z)
    warns = list(s.warnings)
    lam = None if wavelength_m is None else _num(wavelength_m, "wavelength_m", positive=True)
    vlim = None if lam is None else max_unwrap_speed_mps(lam, s.dt)
    dstat = None
    if declared_max_speed_mps is not None:
        vd = _num(declared_max_speed_mps, "declared_max_speed_mps", positive=True)
        if vlim is None:
            raise PhaseRefusal("wavelength_m", "needed to compare the declared speed bound with the unwrap limit lambda / (4 T_s)")
        if vd >= vlim:
            raise PhaseRefusal("declared_max_speed_mps", f"the declared bound {vd:.6g} m/s >= the unwrap limit lambda / (4 T_s) = "
                               f"{vlim:.6g} m/s: a true step of pi or more cannot be excluded, the unwrap is invalid")
        dstat = "SATISFIED"
    noise, msig, thr = None, None, math.pi * (1.0 - mf)
    if noise_variance_v2 is not None:
        noise = phase_noise_model(float(np.median(mag)), noise_variance_v2, wavelength_m=lam)
        if noise.status == "EVALUATED":
            thr = math.pi - STEP_SIGMAS * noise.step_std_rad
        else:
            warns.append("noise declared but the phase-noise model is NOT_EVALUATED (" + noise.reason + "): policy threshold used")
    maxstep = float(np.max(np.abs(step)))
    margin = math.pi - maxstep
    if noise is not None and noise.status == "EVALUATED":
        msig = margin / noise.step_std_rad
    flagged = np.flatnonzero(np.abs(step) > thr).astype(np.int64)
    if flagged.size:
        if on_ambiguous == "refuse":
            raise PhaseRefusal("step_margin", f"{flagged.size} wrapped step(s) exceed the ambiguity limit {thr:.6g} rad (largest "
                               f"{maxstep:.6g} rad, margin {margin:.3g} rad; first at k = {int(flagged[0])}): the unwrap is not "
                               "trustworthy; oversample, or pass on_ambiguous='flag' to obtain the flagged result")
        warns.append(f"{flagged.size} wrapped step(s) exceed the ambiguity limit {thr:.6g} rad: the unwrap there is ambiguous (flagged)")
    if idx.size:
        warns.append(f"{idx.size} 2 pi correction(s) applied by the explicit unwrap (reported, never silent)")
    if not _certified(s.input_status):
        warns.append(_rec.NOT_CERTIFIED_NOTE)
    cond = ("valid iff every TRUE phase step |step| < pi (for a displacement: |v|max T_s < lambda / 4); the data cannot prove it; the observed "
            f"margin is pi - max|wrapped step| = {margin:.6g} rad")
    if vlim is not None:
        cond += f"; speed limit lambda / (4 T_s) = {vlim:.6g} m/s"
    return UnwrapResult(_ro(psi), _ro(phi), _ro(cyc), int(idx.size), _ro(idx), _ro(-n_k[idx]), _ro(step), maxstep, margin, float(thr),
                        _ro(flagged), "UNWRAPPED_WITH_AMBIGUOUS_STEPS" if flagged.size else "UNWRAPPED", _ro(mag), int(s.z.size),
                        s.dt, _ro(s.t_s), vlim, dstat, noise, msig, cond, s.kind, s.input_status, _certified(s.input_status),
                        tuple(warns), "phase known up to an additive 2 pi n (reference: the first wrapped value); validity is a "
                        "hypothesis on the TRUE step, see `conditions`")


# --------------------------------------------------------------------------------------------------------- DC offset fit
@dataclass(frozen=True, eq=False)
class DCOffsetEstimate:
    """Circle-fit estimate of the static complex component D of z = A exp(j phi) + D (ESTIMATE). offset = D (complex), radius = A_hat,
    method, converged, n, arc_coverage_rad (2 pi minus the largest angular gap of the samples about the fitted centre: needs no unwrap),
    residual_rms (radial residual std, V), radius_over_noise, std_offset_re / std_offset_im / std_radius (MODEL covariance of the geometric fit:
    sigma_hat^2 (J^T J)^-1, asymptotic; NaN for the algebraic / mean methods), status IDENTIFIED / WEAKLY_IDENTIFIED with `reasons`. `interpretation`
    states what the number IS (hardware offset + static returns, indistinguishable). input flags carried."""
    offset: complex
    radius: float
    method: str
    converged: bool
    n: int
    arc_coverage_rad: float
    residual_rms: float
    radius_over_noise: float
    std_offset_re: float
    std_offset_im: float
    std_radius: float
    status: str
    reasons: tuple
    interpretation: str
    source_kind: str
    input_status: object
    input_certified: bool
    warnings: tuple
    validity_note: str
    label: str = LABEL
    scope: str = SCOPE
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS


_INTERPRETATION = ("total STATIC complex component of this series = receiver hardware offset + all static returns in it; the digitalized "
                   "series alone cannot tell them apart (a static target adds a constant exactly like an offset); they separate only "
                   "through another dimension (beat frequency 0 vs f_b != 0 in a fast-time record)")


def _kasa(x, y):
    """Algebraic (Kasa) circle fit by linear least squares on centred / scaled coordinates: u^2 + v^2 + a u + b v + c = 0. EXACT closed form
    of the algebraic problem; biased with noise on short arcs (the geometric refinement removes the bias). Returns (a, b, R)."""
    xm, ym = float(np.mean(x)), float(np.mean(y))
    u, v = x - xm, y - ym
    sc = float(max(np.max(np.abs(u)), np.max(np.abs(v))))
    if not sc > 64.0 * _EPS * float(max(np.max(np.abs(x)), np.max(np.abs(y)), np.finfo(float).tiny)):   # point: spread at the rounding of the mean
        raise PhaseRefusal("record", "the I/Q trajectory is a single point: no AC part, so the offset and the signal are the same number "
                                     "(a DC offset is indistinguishable from a static target and from the record itself)")
    u, v = u / sc, v / sc
    mat = np.column_stack([u, v, np.ones_like(u)])
    if np.linalg.matrix_rank(mat, tol=1e-9 * np.linalg.norm(mat, 2)) < 3:
        raise PhaseRefusal("record", "the I/Q points are collinear (rank-deficient circle fit): the centre is not defined")
    sol, *_ = np.linalg.lstsq(mat, -(u * u + v * v), rcond=None)
    uc, vc = -0.5 * sol[0], -0.5 * sol[1]
    r2 = uc * uc + vc * vc - sol[2]
    if not r2 > 0.0:
        raise PhaseRefusal("record", "the algebraic circle fit has a non-positive squared radius")
    return xm + sc * uc, ym + sc * vc, sc * math.sqrt(r2)


def _geometric(x, y, a0, b0, r0):
    """Geometric (orthogonal-distance) circle fit: minimise sum (hypot(x - a, y - b) - R)^2 by Levenberg-Marquardt (analytic Jacobian) in
    coordinates centred at (a0, b0) and scaled by r0. Returns (a, b, R, J_scaled, residual_scaled, scale, converged)."""
    sc = r0
    u, v = (x - a0) / sc, (y - b0) / sc

    def fun(p):
        return np.hypot(u - p[0], v - p[1]) - p[2]

    def jac(p):
        d = np.hypot(u - p[0], v - p[1])
        return np.column_stack([-(u - p[0]) / d, -(v - p[1]) / d, -np.ones_like(d)])

    res = least_squares(fun, np.array([0.0, 0.0, 1.0]), jac=jac, method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=2000)
    p = res.x
    return a0 + sc * p[0], b0 + sc * p[1], sc * p[2], jac(p), fun(p), sc, bool(res.success and p[2] > 0.0)


def _arc_coverage(x, y, a, b):
    ang = np.sort(np.mod(np.arctan2(y - b, x - a), _TWO_PI))
    gaps = np.diff(np.concatenate([ang, [ang[0] + _TWO_PI]]))
    return float(_TWO_PI - np.max(gaps))


def estimate_dc_offset(source, *, method="circle_geometric", min_arc_rad=MIN_ARC_RAD, min_radius_over_noise=MIN_RADIUS_OVER_NOISE,
                       strict=True) -> DCOffsetEstimate:
    """Static complex component D of an I/Q record or slow-time series by a CIRCLE FIT of the trajectory (see the module docstring for
    what D is and when it is identifiable). method 'circle_algebraic' (Kasa), 'circle_geometric' (default: Levenberg-Marquardt from the
    Kasa start, MODEL covariance) or 'mean' (D = mean(z): correct ONLY when the signal part averages to zero, e.g. whole cycles of uniform
    phase; for a short arc it returns the signal's own static phasor: the result then says so). Identifiability: arc coverage >=
    min_arc_rad and radius / radial-residual-std >= min_radius_over_noise (POLICY); otherwise strict=True REFUSES ('identifiability'),
    strict=False returns status WEAKLY_IDENTIFIED with the reasons. Refuses a real record, N < 5, a point-like trajectory ('record'), collinear
    points. Never reads a truth object."""
    if method not in FIT_METHODS:
        raise PhaseRefusal("method", f"must be one of {FIT_METHODS}, got {method!r}")
    arc_min = _num(min_arc_rad, "min_arc_rad", positive=True)
    rn_min = _num(min_radius_over_noise, "min_radius_over_noise", positive=True)
    if not isinstance(strict, (bool, np.bool_)):
        raise PhaseRefusal("strict", "must be a bool")
    s = _series(source)
    if s.z.size < MIN_CIRCLE_POINTS:
        raise PhaseRefusal("record", f"N = {s.z.size} < {MIN_CIRCLE_POINTS}: a circle fit with a noise estimate needs at least "
                                     f"{MIN_CIRCLE_POINTS} points")
    if not np.all(np.isfinite(s.z)):
        raise PhaseRefusal("record", "non-finite samples")
    x, y = s.z.real, s.z.imag
    a, b, r = _kasa(x, y)
    sd = [math.nan, math.nan, math.nan]
    conv = True
    if method == "mean":
        a, b = float(np.mean(x)), float(np.mean(y))
        r = float(np.mean(np.hypot(x - a, y - b)))
    elif method == "circle_geometric":
        a, b, r, jm, rs, sc, conv = _geometric(x, y, a, b, r)
        sig2 = float(np.sum(rs ** 2)) / max(s.z.size - 3, 1)
        try:
            cov = sig2 * np.linalg.inv(jm.T @ jm) * sc * sc
            sd = [math.sqrt(max(cov[0, 0], 0.0)), math.sqrt(max(cov[1, 1], 0.0)), math.sqrt(max(cov[2, 2], 0.0))]
        except np.linalg.LinAlgError:
            conv = False
    rad_res = np.hypot(x - a, y - b) - r
    rms = float(math.sqrt(np.mean(rad_res ** 2)))
    sig_hat = float(math.sqrt(np.sum(rad_res ** 2) / max(s.z.size - 3, 1)))
    ron = r / sig_hat if sig_hat > 0.0 else math.inf
    cov_arc = _arc_coverage(x, y, a, b)
    reasons = []
    if cov_arc < arc_min:
        reasons.append(f"arc coverage {cov_arc:.4g} rad < {arc_min:.4g} rad: the curvature (hence the centre) is weakly determined")
    if ron < rn_min:
        reasons.append(f"radius / radial noise = {ron:.4g} < {rn_min:g}: the trajectory is not distinguishable from noise about a point")
    if not conv:
        reasons.append("the circle fit did not converge to a positive radius")
    if method == "mean":
        reasons.append("method 'mean': D = mean(z) is the circle centre only if the signal part averages to zero; for a partial arc it "
                       "includes the signal's own static phasor (and the dc information of the phase is lost)")
    if reasons and strict and method != "mean":
        raise PhaseRefusal("identifiability", "; ".join(reasons))
    status = "WEAKLY_IDENTIFIED" if reasons else "IDENTIFIED"
    warns = list(s.warnings)
    if reasons:
        warns.extend(reasons)
    if not _certified(s.input_status):
        warns.append(_rec.NOT_CERTIFIED_NOTE)
    return DCOffsetEstimate(complex(a, b), float(r), method, bool(conv), int(s.z.size), cov_arc, rms, float(ron), sd[0], sd[1], sd[2],
                            status, tuple(reasons), _INTERPRETATION, s.kind, s.input_status, _certified(s.input_status), tuple(warns),
                            "the covariance is an asymptotic LS model (white isotropic Gaussian noise, exact circle); no certified bound")


@dataclass(frozen=True, eq=False)
class DCCompensation:
    """z - D. samples (complex, NO LONGER quantized ADC levels: the ADC codes of the source do not describe them), offset D, `estimate`
    (the DCOffsetEstimate when D was fitted, None when D was given), dt_s / t_s, input flags carried. `to_record(fs)` builds a plain-array
    SampledRecord (never certified) for the Stage 8 modules (only for a SampledRecord source)."""
    samples: np.ndarray
    offset: complex
    estimate: object
    n: int
    dt_s: float
    t_s: np.ndarray
    source_kind: str
    input_status: object
    input_certified: bool
    warnings: tuple
    validity_note: str
    label: str = LABEL
    scope: str = SCOPE
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    fs_hz: object = None

    def to_record(self):
        if self.source_kind != "SampledRecord" or self.fs_hz is None:
            raise PhaseRefusal("source", "to_record() is defined for a SampledRecord source only")
        return _rec.from_arrays(np.asarray(self.samples), float(self.fs_hz), float(self.t_s[0]), t_s=np.asarray(self.t_s))


def compensate_dc_offset(source, offset=None, **fit_kwargs) -> DCCompensation:
    """Subtract a static complex offset: the given `offset` (complex, V) or, when None, the circle-fit estimate (`estimate_dc_offset`, whose
    keyword arguments are passed through). The result is z - D; the circle centre PRESERVES the dc information of the motion phase. The
    caller owns the interpretation (hardware offset + static returns, see the module docstring). Refuses what `estimate_dc_offset` refuses."""
    s = _series(source)
    if offset is None:
        est = estimate_dc_offset(source, **fit_kwargs)
        d = est.offset
    else:
        if fit_kwargs:
            raise PhaseRefusal("offset", "an explicit offset was given together with fit options")
        if isinstance(offset, bool) or not isinstance(offset, (int, float, complex, np.number)) or not np.isfinite(complex(offset)):
            raise PhaseRefusal("offset", f"must be a finite complex number, got {offset!r}")
        est, d = None, complex(offset)
    warns = list(s.warnings)
    if est is not None:
        warns.extend(est.warnings)
    warns.append("compensated samples are z - D (floating point), no longer quantized levels")
    return DCCompensation(_ro(s.z - d), d, est, int(s.z.size), s.dt, _ro(s.t_s), s.kind, s.input_status, _certified(s.input_status),
                          tuple(dict.fromkeys(warns)), "D is the total static component (hardware offset + static returns); removing it "
                          "also removes any static target of the series", fs_hz=s.fs)


# --------------------------------------------------------------------------------------------------------------- detrend
def _legendre_fit(t, y, order):
    """Least-squares polynomial of `order` in a Legendre basis on u = (2 t - (t0 + t1)) / (t1 - t0) in [-1, 1] (well conditioned).
    Returns (fit, coefficients). EXACT LS solution (numpy lstsq on the Vandermonde-Legendre matrix; condition number reported by the caller)."""
    t = np.asarray(t, dtype=float)
    u = (2.0 * t - (t[0] + t[-1])) / (t[-1] - t[0])
    v = np.polynomial.legendre.legvander(u, order)
    coef, *_ = np.linalg.lstsq(v, y, rcond=None)
    return v @ coef, coef


@dataclass(frozen=True, eq=False)
class DetrendResult:
    """Polynomial detrending (ESTIMATE) of an explicitly unwrapped phase: phase_rad (the input), trend (the fitted polynomial), detrended
    (= phase - trend), order, coefficients (Legendre basis on u in [-1, 1]), mean_rate_rad_per_s ((trend[-1] - trend[0]) / (t[-1] - t[0]);
    for order 1 the fitted slope), rms_removed_rad (rms of the trend about its mean), rms_residual_rad. `removed_note`: the trend contains
    any constant velocity and slow drift of the TRUE phase; what is detrended is gone."""
    phase_rad: np.ndarray
    trend: np.ndarray
    detrended: np.ndarray
    order: int
    coefficients: np.ndarray
    mean_rate_rad_per_s: float
    rms_removed_rad: float
    rms_residual_rad: float
    t_s: np.ndarray
    removed_note: str
    source_kind: str
    input_status: object
    input_certified: bool
    warnings: tuple
    validity_note: str
    label: str = LABEL
    scope: str = SCOPE
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS


def detrend_phase(unwrapped, *, order=1) -> DetrendResult:
    """Least-squares polynomial detrending (order 0 ... MAX_POLY_ORDER, N >= order + 2) of an `UnwrapResult` (a wrapped phase is REFUSED:
    'unwrapped'; the unwrap must have been done explicitly). The polynomial removes any constant velocity (order 1) and slow acceleration /
    drift of the true phase: the removed part is returned, never discarded silently. EXACT closed form of the LS problem; NUMERICAL
    rounding ~ cond * eps (Legendre basis)."""
    if not isinstance(unwrapped, UnwrapResult):
        raise PhaseRefusal("unwrapped", "must be an UnwrapResult: a wrapped phase cannot be detrended (unwrap it explicitly first)")
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or not 0 <= int(order) <= MAX_POLY_ORDER:
        raise PhaseRefusal("order", f"must be an integer in 0 ... {MAX_POLY_ORDER}, got {order!r}")
    order = int(order)
    n = unwrapped.n
    if n < order + 2:
        raise PhaseRefusal("order", f"N = {n} < order + 2 = {order + 2}")
    t = np.asarray(unwrapped.t_s, dtype=float)
    ph = np.asarray(unwrapped.phase_unwrapped, dtype=float)
    fit, coef = _legendre_fit(t, ph, order)
    res = ph - fit
    rate = float((fit[-1] - fit[0]) / (t[-1] - t[0]))
    warns = list(unwrapped.warnings)
    warns.append(f"a polynomial of order {order} was removed from the phase: it contains any constant velocity (order >= 1) and slow "
                 "drift of the true phase")
    return DetrendResult(_ro(ph), _ro(fit), _ro(res), order, _ro(coef), rate, float(np.std(fit)), float(math.sqrt(np.mean(res ** 2))),
                         _ro(t), "the fitted polynomial is part of the TRUE signal as much as of any drift: the data cannot tell them apart",
                         unwrapped.source_kind, unwrapped.input_status, unwrapped.input_certified, tuple(warns),
                         "least-squares detrending; the residual has zero mean (order >= 0) and zero correlation with the removed polynomials")


@dataclass(frozen=True, eq=False)
class DriftRemoval:
    """Polynomial drift removal of the I and Q components (DC drift variant): samples = z - (p_I + j p_Q) with p_I, p_Q least-squares
    polynomials of `order` in time; drift = the removed complex polynomial. CAVEAT: a slow motion phase whose I/Q projection lies in the
    polynomial subspace is removed together with the drift (a LARGE order or a short, slow arc destroys the signal); the order has NO
    default (it must be chosen and justified by the caller)."""
    samples: np.ndarray
    drift: np.ndarray
    order: int
    t_s: np.ndarray
    source_kind: str
    input_status: object
    input_certified: bool
    warnings: tuple
    validity_note: str
    label: str = LABEL
    scope: str = SCOPE
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS


def remove_polynomial_drift(source, *, order) -> DriftRemoval:
    """Remove a least-squares polynomial of `order` (0 ... MAX_POLY_ORDER, N >= order + 2) from the I and Q components separately (the
    I/Q detrending of the literature, see the module docstring, status CONFIRMED AS PRINTED; the order has NO default)."""
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or not 0 <= int(order) <= MAX_POLY_ORDER:
        raise PhaseRefusal("order", f"must be an integer in 0 ... {MAX_POLY_ORDER}, got {order!r}")
    order = int(order)
    s = _series(source)
    if s.z.size < order + 2:
        raise PhaseRefusal("order", f"N = {s.z.size} < order + 2 = {order + 2}")
    if not np.all(np.isfinite(s.z)):
        raise PhaseRefusal("record", "non-finite samples")
    fi, _ = _legendre_fit(s.t_s, s.z.real, order)
    fq, _ = _legendre_fit(s.t_s, s.z.imag, order)
    drift = fi + 1j * fq
    warns = list(s.warnings)
    warns.append(f"a polynomial drift of order {order} was removed from I and Q: slow motion phase inside that subspace is removed as well")
    return DriftRemoval(_ro(s.z - drift), _ro(drift), order, _ro(s.t_s), s.kind, s.input_status, _certified(s.input_status), tuple(warns),
                        "the removed polynomial is the LS fit of each component; DC offset (order 0) is a special case")
