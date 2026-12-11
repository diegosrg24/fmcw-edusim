"""Stage 8 (DSP, increments 8.x) - the SINGLE SOURCE of the radar conventions used by every Stage 8 module. SYNTHETIC.

Pure functions on numbers and arrays; no I/O, no radar objects. Other Stage 8 modules import their signed beat /
range / Doppler algebra from here and never re-derive it.

SIGNED CONVENTIONS (verified against fmcwsim/moving_target.py, fmcwsim/mixer.py and fmcwsim/iq.py, and re-measured on
the Stage 5 I/Q output by tests/test_stage8_radar.py::test_signed_*, see 'independent signed test' below)
    R(t) = R_ref + v (t - t_ref)    v = dR/dt:  v > 0 RECEDING, v < 0 APPROACHING        (Stage 3.3)
    tau  = 2 R / (c + v)  (exact)  ~ 2 R / c  (first order)                              (Stage 3.3)
    Doppler  f_D = f_echo - f_TX = -(2 v / (c + v)) f(t_tx)  ~  -2 v / lambda            (Stage 3.3)
             => f_D > 0 for an APPROACHING target, f_D < 0 for a receding one.
    Stage 5 complex beat f_b = -Delta_f = f_echo - f_TX, Delta_f = f_TX - f_echo         (Stage 5.1 / 5.2)
    Linear chirp of SIGNED slope S (S > 0 up-ramp, S < 0 down-ramp), delay tau = 2R/c:
        f_b = -S tau + f_D = -2 S R / c - 2 v / lambda                                   (first order in v/c)
    Exact within the Stage 3.3 model (while t and t - tau lie on the same linear segment):
        f_b = kappa f(t_tx) - f(t),  kappa = (c - v)/(c + v),  f(t_tx) = f(t) - S tau,  tau = 2 R(t)/(c + v)
    Signed I/Q: R = -c f_b / (2 S).  Real channel: observes |f_b| only, R = c |f_b| / (2 |S|) (stationary target).
    Sawtooth (S > 0) with motion: the stationary formula returns R_apparent = R - c f_D / (2 S), i.e.
        R_apparent - R = -c f_D / (2 S) = + c v / (lambda S)   (range-Doppler coupling bias; a RECEDING target looks farther).
    Triangle (up slope +S, down slope -S): f_up = -2 S R / c + f_D, f_down = +2 S R / c + f_D, hence
        R = c (f_down - f_up) / (4 S),  f_D = (f_up + f_down) / 2,  v = -lambda f_D / 2         (signed, I/Q)
        valid only while 2 S R / c > |f_D| for the real channel: |f_up| = 2SR/c - f_D, |f_down| = 2SR/c + f_D,
        R = c (|f_up| + |f_down|) / (4 S), f_D = (|f_down| - |f_up|) / 2.  The condition cannot be tested from the two
        magnitudes alone: `triangle_magnitude_hypotheses` lists every sign hypothesis, never a unique one.
    Slow time: the echo phase is -4 pi R / lambda, so the complex range-bin phase changes by
        2 pi f_D T_rep = -4 pi v T_rep / lambda per chirp; Doppler Nyquist |v| < lambda / (4 T_rep).
    The sign of the I/Q spectral line of z = I + jQ (Stage 5.2 quadrature convention) was DETERMINED BY EVALUATING THE
    STAGE 5 OUTPUT (unwrapped-phase slope of iq.mix_iq(...).complex_difference_v): the line sits at +f_b. It is the
    constant IQ_LINE_SIGN = +1, pinned by the test; if the Stage 5 convention ever changes, the test fails.

CLASSIFICATION (docstring discipline of the project)
    exact relation:           the signed algebra above given the stated model (f_b = -S tau + f_D identity, triangle and
                              sawtooth algebra, DFT bin spacing 1/T_obs, phase increment per chirp);
    model approximation:      f_D = -2 v / lambda and tau = 2 R / c (first order in v/c; relative error ~ |v|/c, and for a
                              chirp the wavelength of the INSTANTANEOUS frequency f(t_tx) must be used: with the nominal
                              carrier the Doppler differs by up to 2 |v| B / c, 1.7 Hz for v = 0.5 m/s, B = 505 MHz);
                              stop-and-hop of the slow-time model (no Doppler inside a chirp);
                              TRIANGLE WITH MOTION (fix R-02): f_D = (f_up + f_down)/2 is exact only for a target that does
                              not move between the two ramps. The two ramps see it at ranges v dt apart (dt = separation of
                              the window centres, about T_c), tau_d - tau_u = 2 v dt / c, so the plain algebra returns
                              f_D (1 - lambda S dt / (2 c)) (first order, DERIVED in-project, confirmed against the exact
                              Stage 5 beats in tests/test_stage8_range.py). With dt = T_c and lambda = c / f_c, f_c = f_0 +
                              B/2: the factor is f_0 / f_c, i.e. the returned f_D is the Doppler of the carrier f_0, NOT of f_c, and
                              v = -lambda f_D / 2 with lambda = c / f_c reads v f_0 / f_c (0.895 for the lab-like chirp, 0.333
                              for the scaled scene f_0 = 1 kHz, B = 4 kHz). The carrier-dependent part of f_D also does not cancel in the DIFFERENCE
                              f_down - f_up for windows that are not centred at T_c/2 (dsp_range documents the range term);
    numerical discretization: none here (the functions are closed forms); DFT-bin quantities are bin SPACINGS, not
                              estimator accuracies;
    educational simplification: a single constant velocity, a point target, no acceleration, no range curvature.
    range resolution c / (2 |S| T_obs) is the DFT bin spacing mapped to range (= c / (2 B) for T_obs = T_c). It is a
    SPACING, not a -3 dB width (that depends on the window) and not an estimator accuracy; zero padding does not change it.

LITERATURE STATUS. Richards, 2nd ed., (4.107)-(4.110), (4.114)-(4.116), PDF p. 277-282, were VISUALLY VERIFIED in
plan 5.0 (docs/THEORY_SOURCES.md); they were NOT re-read in this module's task. Richards takes v > 0 APPROACHING and
writes F_D = +2 v / ((1 - beta_v) lambda); this project takes v > 0 RECEDING, so f_D = -2 v / lambda: the same physics
with the sign of v reversed. The slope/delay/Doppler decomposition f_b = -S tau + f_D and the triangle / sawtooth algebra
above are DERIVED in-project and checked against the Stage 5 output, not quoted from a source.

NOT here: estimators, windows, FFTs, detection (other Stage 8 modules); I/Q imbalance correction (not in the ROADMAP
list 8.1-8.11): refused / NOT_EVALUATED elsewhere; acceleration; range-Doppler cell migration compensation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

C0 = 299_792_458.0                      # m/s, exact by the SI definition of the metre
TWO_PI = 2.0 * math.pi
IQ_LINE_SIGN = +1                       # spectral line of z = I + jQ sits at IQ_LINE_SIGN * f_b (measured on Stage 5 output)
MAX_ASSIGNMENTS = 1_000_000             # enumeration cap of `consistent_assignments`
TRIANGLE_FORMS = ("signed", "magnitude")

CONVENTIONS = {
    "velocity": "v = dR/dt [m/s]; v > 0 RECEDING, v < 0 APPROACHING (Stage 3.3); Richards' v is the opposite",
    "doppler": "f_D = f_echo - f_TX = -2 v / lambda (first order), exact -(2 v/(c+v)) f(t_tx); f_D > 0 approaching",
    "beat": "f_b = -Delta_f = f_echo - f_TX = -S tau + f_D = -2 S R / c - 2 v / lambda (complex / I-Q); real channel: |f_b|",
    "slope": "S signed [Hz/s]: S > 0 up-ramp, S < 0 down-ramp; triangle functions take S = |S| of the UP ramp",
    "range_signed_iq": "R = -c f_b / (2 S)  (stationary target)",
    "range_real": "R = c |f_b| / (2 |S|)  (stationary target; the sign of f_b is not observable)",
    "sawtooth_bias": "R_apparent - R = -c f_D / (2 S) = c v / (lambda S)",
    "triangle": "R = c (f_down - f_up) / (4 S), f_D = (f_up + f_down) / 2; magnitudes: R = c (|f_up| + |f_down|)/(4 S) "
                "while 2 S R / c > |f_D|",
    "slow_time": "phase per chirp = 2 pi f_D T_rep = -4 pi v T_rep / lambda; |v| < lambda / (4 T_rep)",
    "iq_line": "line of z = I + jQ at +f_b (IQ_LINE_SIGN = +1, measured on the Stage 5 output)",
    "resolution": "range bin spacing c / (2 |S| T_obs) = c / (2 B) for T_obs = T_c (spacing, not accuracy)",
}
UNITS = {
    "velocity": "m/s", "doppler": "Hz", "beat": "Hz", "slope": "Hz/s", "range": "m", "wavelength": "m",
    "t_obs": "s", "t_rep": "s", "phase": "rad", "f_s": "Hz",
}


class Stage8Refusal(ValueError):
    """A case the Stage 8 radar-convention functions do not support or an invalid parameter. `parameter` names it."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


# ----------------------------------------------------------------------------------------------- validation helpers
def _real(x, name, *, positive=False, nonzero=False, nonneg=False, scalar=False):
    """Finite real float or float ndarray. Bool, complex, strings and non-finite values are refused."""
    if isinstance(x, bool):
        raise Stage8Refusal(name, f"must be a finite real number, got {x!r}")
    try:
        arr = np.asarray(x)
    except Exception as exc:                                       # pragma: no cover - defensive
        raise Stage8Refusal(name, f"not convertible to an array ({exc})") from exc
    if arr.dtype == bool or not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)):
        # exact rationals (fractions.Fraction) have dtype object: accepted through float()
        if arr.dtype == object:
            try:
                arr = np.array([float(v) for v in arr.ravel()], dtype=float).reshape(arr.shape)
            except Exception:
                raise Stage8Refusal(name, f"must be a finite real number, got {x!r}") from None
        else:
            raise Stage8Refusal(name, f"must be a finite real number, got {x!r}")
    arr = arr.astype(float)
    if not np.all(np.isfinite(arr)):
        raise Stage8Refusal(name, "must be finite")
    if scalar and arr.ndim != 0:
        raise Stage8Refusal(name, "must be a scalar")
    if positive and not np.all(arr > 0.0):
        raise Stage8Refusal(name, "must be > 0")
    if nonzero and np.any(arr == 0.0):
        raise Stage8Refusal(name, "must be non-zero")
    if nonneg and np.any(arr < 0.0):
        raise Stage8Refusal(name, "must be >= 0")
    return float(arr) if arr.ndim == 0 else arr


def _c(c):
    return _real(c, "c_mps", positive=True, scalar=True)


def _slope(slope_hz_per_s, *, magnitude=False):
    s = _real(slope_hz_per_s, "slope_hz_per_s", nonzero=True, scalar=True)
    if magnitude and s < 0.0:
        raise Stage8Refusal("slope_hz_per_s", "the triangle functions take the POSITIVE slope S = |S| of the up ramp")
    return s


def _wavelength(wavelength_m):
    return _real(wavelength_m, "wavelength_m", positive=True, scalar=True)


# ----------------------------------------------------------------------------------------------- elementary relations
def wavelength(f_hz, c=C0):
    """lambda = c / f [m] (exact relation) of a frequency f > 0. For a chirp pass the INSTANTANEOUS frequency, or the
    centre f_0 + B/2 as a NOMINAL value (then the Doppler carries the error 2 |v| (f - f_nominal) / c)."""
    return _c(c) / _real(f_hz, "f_hz", positive=True)


def delay_from_range(range_m, c=C0):
    """tau = 2 R / c [s] (first order in v / c; exact for v = 0)."""
    return 2.0 * _real(range_m, "range_m", nonneg=True) / _c(c)


def range_from_delay(delay_s, c=C0):
    """R = c tau / 2 [m]."""
    return _c(c) * _real(delay_s, "delay_s", nonneg=True) / 2.0


def doppler_from_velocity(velocity_mps, wavelength_m):
    """f_D = -2 v / lambda [Hz]. v > 0 RECEDING gives f_D < 0 (Stage 3.3 sign). Model approximation: first order in v/c."""
    return -2.0 * _real(velocity_mps, "velocity_mps") / _wavelength(wavelength_m)


def velocity_from_doppler(doppler_hz, wavelength_m):
    """v = -lambda f_D / 2 [m/s]: inverse of `doppler_from_velocity`. v > 0 RECEDING."""
    return -_wavelength(wavelength_m) * _real(doppler_hz, "doppler_hz") / 2.0


def doppler_exact(velocity_mps, f_tx_hz, c=C0):
    """f_D = -(2 v / (c + v)) f(t_tx) [Hz] (exact within the Stage 3.3 round-trip model); f_tx_hz is the TRANSMIT
    frequency at the instant the received wave was transmitted. |v| < c is required."""
    v = _real(velocity_mps, "velocity_mps")
    cc = _c(c)
    if np.any(np.abs(v) >= cc):
        raise Stage8Refusal("velocity_mps", "|v| must be < c")
    return -(2.0 * v / (cc + v)) * _real(f_tx_hz, "f_tx_hz", positive=True)


def beat_frequency(range_m, velocity_mps, slope_hz_per_s, wavelength_m, c=C0):
    """Signed complex beat f_b = -S tau + f_D = -2 S R / c - 2 v / lambda [Hz] (first order in v/c; the range R is the
    range at the instant considered). The slope is SIGNED (S > 0 up-ramp). Model approximation (see module docstring)."""
    s = _slope(slope_hz_per_s)
    r = _real(range_m, "range_m", nonneg=True)
    return -2.0 * s * r / _c(c) + doppler_from_velocity(velocity_mps, wavelength_m)


def beat_frequency_exact(range_t_m, velocity_mps, f_tx_t_hz, slope_hz_per_s, c=C0):
    """Exact beat of the Stage 3.3 round-trip model: f_b = kappa f(t_tx) - f(t) [Hz], with tau = 2 R(t)/(c + v),
    f(t_tx) = f(t) - S tau, kappa = (c - v)/(c + v). `range_t_m` = R(t) at the RECEPTION instant, `f_tx_t_hz` = the
    transmit frequency f(t) at that instant. Valid while t and t - tau lie on the same linear segment of slope S
    (not at a ramp boundary). This is an exact relation GIVEN the Stage 3.3 model, not a statement about hardware."""
    s = _slope(slope_hz_per_s)
    cc = _c(c)
    v = _real(velocity_mps, "velocity_mps")
    if np.any(np.abs(v) >= cc):
        raise Stage8Refusal("velocity_mps", "|v| must be < c")
    r = _real(range_t_m, "range_t_m", nonneg=True)
    f_t = _real(f_tx_t_hz, "f_tx_t_hz", positive=True)
    tau = 2.0 * r / (cc + v)
    f_tx_old = f_t - s * tau
    return ((cc - v) / (cc + v)) * f_tx_old - f_t


def observed_real_frequency(f_b_hz):
    """|f_b| [Hz]: what ONE real channel observes (cos b = cos(-b)); the sign of the beat is not observable."""
    return np.abs(_real(f_b_hz, "f_b_hz"))


def iq_line_frequency(f_b_hz):
    """Frequency of the spectral line of z = I + jQ for a beat f_b: IQ_LINE_SIGN * f_b (= f_b for the Stage 5.2 output,
    measured, not assumed)."""
    return IQ_LINE_SIGN * _real(f_b_hz, "f_b_hz")


def range_from_beat_signed(f_b_hz, slope_hz_per_s, c=C0):
    """R = -c f_b / (2 S) [m] from the SIGNED beat of an I/Q record (stationary-target formula; a moving target gives
    R_apparent, see `apparent_range_sawtooth`). Negative results mean a beat of the 'wrong' sign for R >= 0 (not clipped)."""
    return -_c(c) * _real(f_b_hz, "f_b_hz") / (2.0 * _slope(slope_hz_per_s))


def range_from_beat_magnitude(f_b_abs_hz, slope_hz_per_s, c=C0):
    """R = c |f_b| / (2 |S|) [m] from the beat MAGNITUDE (real channel; stationary target). The input must be >= 0."""
    return _c(c) * _real(f_b_abs_hz, "f_b_abs_hz", nonneg=True) / (2.0 * abs(_slope(slope_hz_per_s)))


# ----------------------------------------------------------------------------------------------- resolution and limits
def range_resolution(slope_hz_per_s, t_obs_s, c=C0):
    """Range-bin SPACING c / (2 |S| T_obs) [m]: the DFT bin spacing 1/T_obs mapped through R = c |f_b| / (2 |S|). DERIVED.
    Equals c / (2 B) when T_obs = T_c (B = |S| T_c). A spacing, not an accuracy and not a -3 dB width."""
    return _c(c) / (2.0 * abs(_slope(slope_hz_per_s)) * _real(t_obs_s, "t_obs_s", positive=True, scalar=True))


def range_resolution_bandwidth(bandwidth_hz, c=C0):
    """c / (2 B) [m]: the full-sweep range resolution scale."""
    return _c(c) / (2.0 * _real(bandwidth_hz, "bandwidth_hz", positive=True, scalar=True))


def velocity_resolution(wavelength_m, n_chirps, t_rep_s):
    """Doppler-bin SPACING in velocity, lambda / (2 M T_rep) [m/s] (slow-time DFT spacing 1/(M T_rep) times lambda/2)."""
    m = _real(n_chirps, "n_chirps", positive=True, scalar=True)
    return _wavelength(wavelength_m) / (2.0 * m * _real(t_rep_s, "t_rep_s", positive=True, scalar=True))


class BeatBand(NamedTuple):
    """Representable beat band of a sampled record: low/high [Hz] and whether the sign of f_b is observable."""
    low_hz: float
    high_hz: float
    sign_observable: bool


def beat_band_hz(f_s_hz, *, iq):
    """Representable beat band. Real channel: [0, f_s/2] (only |f_b| exists; the sign is lost). I/Q: (-f_s/2, f_s/2]
    (the sign is kept). Nyquist is the closed edge convention of the DFT; a line AT f_s/2 is ambiguous in both cases."""
    fs = _real(f_s_hz, "f_s_hz", positive=True, scalar=True)
    if not isinstance(iq, (bool, np.bool_)):
        raise Stage8Refusal("iq", "must be a bool")
    return BeatBand(-fs / 2.0, fs / 2.0, True) if iq else BeatBand(0.0, fs / 2.0, False)


class RangeLimit(NamedTuple):
    """Largest range whose beat stays inside the representable band, and whether the record can resolve the sign."""
    range_m: float
    sign_observable: bool


def max_range(f_s_hz, slope_hz_per_s, *, iq, doppler_hz=0.0, c=C0):
    """Largest R >= 0 [m] whose beat f_b = -2 S R / c + f_D stays in the representable band of the record.
    For S > 0 the band edge reached with growing R is -f_s/2, for S < 0 it is +f_s/2:
        R_max = c (f_s/2 + sgn(S) f_D) / (2 |S|)           (equals c f_s / (4 |S|) for f_D = 0).
    The NUMBER is the same for a real channel and for I/Q; what differs is the sign: a real channel folds f_b and -f_b,
    so a target of R > 0 with f_D != 0 can be mistaken for another range/sign combination (`sign_observable` False),
    while I/Q keeps it. Refused if the result is not positive (the Doppler alone already leaves the band)."""
    fs = _real(f_s_hz, "f_s_hz", positive=True, scalar=True)
    s = _slope(slope_hz_per_s)
    fd = _real(doppler_hz, "doppler_hz", scalar=True)
    if not isinstance(iq, (bool, np.bool_)):
        raise Stage8Refusal("iq", "must be a bool")
    r = _c(c) * (fs / 2.0 + math.copysign(1.0, s) * fd) / (2.0 * abs(s))
    if not r > 0.0:
        raise Stage8Refusal("doppler_hz", "the Doppler shift alone leaves the representable beat band: no positive range")
    return RangeLimit(r, bool(iq))


def doppler_nyquist_velocity(wavelength_m, t_rep_s):
    """v_max = lambda / (4 T_rep) [m/s]: |v| < v_max keeps |2 pi f_D T_rep| < pi per chirp (unambiguous slow-time phase)."""
    return _wavelength(wavelength_m) / (4.0 * _real(t_rep_s, "t_rep_s", positive=True, scalar=True))


def max_unambiguous_doppler_hz(t_rep_s):
    """1 / (2 T_rep) [Hz]: slow-time Nyquist of the Doppler frequency (complex slow time, one sample per chirp)."""
    return 1.0 / (2.0 * _real(t_rep_s, "t_rep_s", positive=True, scalar=True))


def slow_time_phase_increment(velocity_mps, t_rep_s, wavelength_m):
    """Phase change of the complex range-bin value per chirp, 2 pi f_D T_rep = -4 pi v T_rep / lambda [rad] (NOT wrapped;
    stop-and-hop model: the range is frozen inside a chirp). v > 0 receding gives a negative increment."""
    return (-2.0 * TWO_PI * _real(velocity_mps, "velocity_mps") * _real(t_rep_s, "t_rep_s", positive=True, scalar=True)
            / _wavelength(wavelength_m))


def wrap_phase(phase_rad):
    """Wrap to (-pi, pi]. Explicit, never applied silently by the other functions."""
    p = _real(phase_rad, "phase_rad")
    w = np.mod(np.asarray(p, dtype=float) + math.pi, TWO_PI) - math.pi
    w = np.where(w == -math.pi, math.pi, w)
    return float(w) if np.ndim(w) == 0 else w


def velocity_from_phase_increment(dphi_rad, t_rep_s, wavelength_m):
    """v = -lambda dphi / (4 pi T_rep) [m/s] from a per-chirp phase increment in (-pi, pi]. A value outside that interval
    is REFUSED (the phase is ambiguous; use `velocity_aliases`)."""
    d = _real(dphi_rad, "dphi_rad")
    if np.any(np.abs(d) > math.pi):
        raise Stage8Refusal("dphi_rad", "|dphi| > pi: the slow-time phase is ambiguous; wrap it explicitly and list aliases")
    return -_wavelength(wavelength_m) * d / (4.0 * math.pi * _real(t_rep_s, "t_rep_s", positive=True, scalar=True))


def velocity_aliases(v_measured_mps, t_rep_s, wavelength_m, k_max=1):
    """All velocities v_measured + k * lambda / (2 T_rep), k = -k_max..k_max (the slow-time ambiguity interval is
    lambda / (2 T_rep) = 2 v_max). Returns an ndarray; no alias is preferred."""
    if isinstance(k_max, bool) or not isinstance(k_max, (int, np.integer)) or k_max < 0:
        raise Stage8Refusal("k_max", "must be an integer >= 0")
    v = _real(v_measured_mps, "v_measured_mps", scalar=True)
    step = _wavelength(wavelength_m) / (2.0 * _real(t_rep_s, "t_rep_s", positive=True, scalar=True))
    return v + step * np.arange(-int(k_max), int(k_max) + 1, dtype=float)


# ----------------------------------------------------------------------------------------------- sawtooth coupling
def range_doppler_coupling_bias(doppler_hz, slope_hz_per_s, c=C0):
    """R_apparent - R = -c f_D / (2 S) [m] of the stationary-range formula applied to a MOVING target of a sawtooth up-ramp
    (S > 0; for S < 0 the formula holds with the signed S). Equivalent to + c v / (lambda S) with f_D = -2 v / lambda."""
    return -_c(c) * _real(doppler_hz, "doppler_hz") / (2.0 * _slope(slope_hz_per_s))


def apparent_range_sawtooth(range_m, doppler_hz, slope_hz_per_s, c=C0):
    """R_apparent = R - c f_D / (2 S) [m]: range the stationary I/Q formula `range_from_beat_signed` returns for a target
    of true range R and Doppler f_D."""
    return _real(range_m, "range_m") + range_doppler_coupling_bias(doppler_hz, slope_hz_per_s, c)


# ----------------------------------------------------------------------------------------------- triangle algebra
class TriangleEstimate(NamedTuple):
    """Range [m], Doppler [Hz] and velocity [m/s] of one up/down pairing, and the sign hypothesis it rests on."""
    range_m: float
    doppler_hz: float
    velocity_mps: float
    hypothesis: str


def triangle_signed(f_up_hz, f_down_hz, slope_hz_per_s, wavelength_m, c=C0):
    """Signed I/Q triangle: R = c (f_down - f_up)/(4 S), f_D = (f_up + f_down)/2, v = -lambda f_D / 2. S = |S| > 0 of the
    UP ramp. Exact algebra of the quasi-stationary model (target at rest between the two ramps); no sign hypothesis is needed
    (hypothesis = 'signed'). For a MOVING target the returned f_D (and v) carry the systematic factor 1 - lambda S dt / (2 c) = f_0 / f_c
    for dt = T_c, lambda = c / f_c (module docstring, 'model approximation'): f_D is the Doppler at the carrier f_0, so v computed with
    lambda = c / f_c reads v f_0 / f_c; the range refers to the mean time of the two windows. The factor is NOT applied here
    (dsp_range reports it in its migration_* fields)."""
    s = _slope(slope_hz_per_s, magnitude=True)
    fu = _real(f_up_hz, "f_up_hz", scalar=True)
    fd_ = _real(f_down_hz, "f_down_hz", scalar=True)
    fdop = 0.5 * (fu + fd_)
    return TriangleEstimate(_c(c) * (fd_ - fu) / (4.0 * s), fdop, velocity_from_doppler(fdop, wavelength_m), "signed")


def triangle_magnitude_validity(range_m, doppler_hz, slope_hz_per_s, c=C0):
    """True iff 2 S R / c > |f_D| (the magnitudes obey |f_up| = 2SR/c - f_D, |f_down| = 2SR/c + f_D). A property of the
    TRUE target; it cannot be checked from the observed magnitudes."""
    s = _slope(slope_hz_per_s, magnitude=True)
    return bool(2.0 * s * _real(range_m, "range_m", scalar=True) / _c(c) > abs(_real(doppler_hz, "doppler_hz", scalar=True)))


def triangle_from_magnitudes(abs_up_hz, abs_down_hz, slope_hz_per_s, wavelength_m, c=C0):
    """Real-channel triangle under hypothesis H1 (2 S R / c > |f_D|): R = c (|f_up| + |f_down|) / (4 S),
    f_D = (|f_down| - |f_up|) / 2, v = -lambda f_D / 2. The hypothesis is NOT verifiable from the two magnitudes; use
    `triangle_magnitude_hypotheses` to list the alternatives."""
    s = _slope(slope_hz_per_s, magnitude=True)
    p = _real(abs_up_hz, "abs_up_hz", nonneg=True, scalar=True)
    q = _real(abs_down_hz, "abs_down_hz", nonneg=True, scalar=True)
    fdop = 0.5 * (q - p)
    return TriangleEstimate(_c(c) * (p + q) / (4.0 * s), fdop, velocity_from_doppler(fdop, wavelength_m), "H1")


def triangle_magnitude_hypotheses(abs_up_hz, abs_down_hz, slope_hz_per_s, wavelength_m, c=C0):
    """EVERY sign hypothesis consistent with a real-channel pair of magnitudes (p, q) = (|f_up|, |f_down|), a = 2 S R / c >= 0:
        H1  f_up <= 0, f_down >= 0 (a >= |f_D|)  : a = (p + q)/2, f_D = (q - p)/2
        H2  f_up >= 0, f_down >= 0 (f_D >= a)    : a = (q - p)/2, f_D = (q + p)/2      (needs q >= p)
        H3  f_up <= 0, f_down <= 0 (f_D <= -a)   : a = (p - q)/2, f_D = -(p + q)/2     (needs p >= q)
    (f_up > 0 together with f_down < 0 is impossible since f_down - f_up = 2a >= 0). Returns a list of TriangleEstimate,
    never a unique choice; H2/H3 are the regimes where the Doppler exceeds the beat (R small, v large)."""
    s = _slope(slope_hz_per_s, magnitude=True)
    p = _real(abs_up_hz, "abs_up_hz", nonneg=True, scalar=True)
    q = _real(abs_down_hz, "abs_down_hz", nonneg=True, scalar=True)
    cc = _c(c)
    out = []
    for name, a, fdop, ok in (("H1", 0.5 * (p + q), 0.5 * (q - p), True),
                              ("H2", 0.5 * (q - p), 0.5 * (q + p), q >= p),
                              ("H3", 0.5 * (p - q), -0.5 * (p + q), p >= q)):
        if ok:
            out.append(TriangleEstimate(cc * a / (2.0 * s), fdop, velocity_from_doppler(fdop, wavelength_m), name))
    return out


@dataclass(frozen=True)
class PairingCandidate:
    """One candidate (up peak i, down peak j, hypothesis). `physical`: R >= 0; `declared_ok`: also inside the declared
    r_max / v_max (True when none declared)."""
    index: int
    i_up: int
    j_down: int
    hypothesis: str
    range_m: float
    doppler_hz: float
    velocity_mps: float
    physical: bool
    declared_ok: bool


def triangle_pairings(up_hz, down_hz, slope_hz_per_s, wavelength_m, *, form="signed", c=C0, r_max_m=None, v_max_mps=None):
    """ALL candidate pairings of N_up up-ramp peaks with N_down down-ramp peaks (every (i, j); for form='magnitude' also
    every sign hypothesis). Nothing is chosen. `physical` = (R >= 0); `declared_ok` applies the optional declared
    r_max_m / v_max_mps bounds (|v| <= v_max). Use `consistent_assignments` for the consistent matchings."""
    if form not in TRIANGLE_FORMS:
        raise Stage8Refusal("form", f"must be one of {TRIANGLE_FORMS}")
    up = np.atleast_1d(_real(up_hz, "up_hz"))
    dn = np.atleast_1d(_real(down_hz, "down_hz"))
    if up.ndim != 1 or dn.ndim != 1 or up.size == 0 or dn.size == 0:
        raise Stage8Refusal("up_hz", "up_hz and down_hz must be non-empty 1-D sequences")
    if form == "magnitude" and (np.any(up < 0) or np.any(dn < 0)):
        raise Stage8Refusal("up_hz", "magnitude form requires non-negative frequencies")
    rmax = None if r_max_m is None else _real(r_max_m, "r_max_m", positive=True, scalar=True)
    vmax = None if v_max_mps is None else _real(v_max_mps, "v_max_mps", positive=True, scalar=True)
    out = []
    for i, fu in enumerate(up):
        for j, fd_ in enumerate(dn):
            ests = ([triangle_signed(fu, fd_, slope_hz_per_s, wavelength_m, c)] if form == "signed"
                    else triangle_magnitude_hypotheses(fu, fd_, slope_hz_per_s, wavelength_m, c))
            for e in ests:
                phys = bool(e.range_m >= 0.0)
                ok = phys and (rmax is None or e.range_m <= rmax) and (vmax is None or abs(e.velocity_mps) <= vmax)
                out.append(PairingCandidate(len(out), i, j, e.hypothesis, float(e.range_m), float(e.doppler_hz),
                                            float(e.velocity_mps), phys, bool(ok)))
    return out


@dataclass(frozen=True)
class AssignmentReport:
    """Consistent matchings of up peaks to down peaks. `assignments`: tuples of candidate indices (one per up peak when
    n_up <= n_down, else one per down peak). `unique` is True ONLY if a rule was declared (r_max / v_max) and exactly one
    assignment survives; without a declared rule it is always False, even when only one assignment exists."""
    n_candidates: int
    n_assignments: int
    assignments: tuple
    declared_rule: str | None
    unique: bool


def consistent_assignments(candidates, n_up, n_down, *, declared_rule=None):
    """Enumerate every injective matching that uses only `declared_ok` candidates and covers the smaller side completely.
    `declared_rule` is a free-text label of the bounds used to build `candidates` (None if none); it is the only way
    `unique` can become True. Enumeration beyond MAX_ASSIGNMENTS is refused (parameter 'n_targets')."""
    for name, n in (("n_up", n_up), ("n_down", n_down)):
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
            raise Stage8Refusal(name, "must be an integer >= 1")
    ok_rows = [c_ for c_ in candidates if c_.declared_ok]
    by_up = {}
    for c_ in ok_rows:
        by_up.setdefault(c_.i_up, []).append(c_)
    by_dn = {}
    for c_ in ok_rows:
        by_dn.setdefault(c_.j_down, []).append(c_)
    side, other = (by_up, "j_down") if n_up <= n_down else (by_dn, "i_up")
    n_side = min(n_up, n_down)
    if len(side) < n_side:
        return AssignmentReport(len(candidates), 0, (), declared_rule, False)
    out = []

    def rec(k, used, chosen):
        if len(out) > MAX_ASSIGNMENTS:
            raise Stage8Refusal("n_targets", f"more than {MAX_ASSIGNMENTS} consistent assignments")
        if k == n_side:
            out.append(tuple(chosen))
            return
        for c_ in side[k]:
            o = getattr(c_, other)
            if o not in used:
                rec(k + 1, used | {o}, chosen + [c_.index])

    rec(0, frozenset(), [])
    return AssignmentReport(len(candidates), len(out), tuple(out), declared_rule,
                            bool(declared_rule is not None and len(out) == 1))


# ----------------------------------------------------------------------------------------------- range migration
def range_migration_m(velocity_mps, n_chirps, t_rep_s):
    """|v| M T_rep [m]: radial distance covered during the M-chirp coherent interval (stop-and-hop slow-time model)."""
    return (np.abs(_real(velocity_mps, "velocity_mps"))
            * _real(n_chirps, "n_chirps", positive=True, scalar=True) * _real(t_rep_s, "t_rep_s", positive=True, scalar=True))


def range_migration_ratio(velocity_mps, n_chirps, t_rep_s, range_cell_m):
    """|v| M T_rep / range_cell [1]. Convention (DECLARED, educational): a ratio > 1 means the target leaves its range cell
    during the coherent interval; the slow-time model then no longer holds for that bin. The cell is the spacing
    `range_resolution`, a spacing and not a -3 dB width."""
    return range_migration_m(velocity_mps, n_chirps, t_rep_s) / _real(range_cell_m, "range_cell_m", positive=True, scalar=True)
