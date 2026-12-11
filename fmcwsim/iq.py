"""Stage 5 — Mixer, increment 5.2: ideal quadrature mixing, I/Q gain and phase imbalance, image components and DC
offsets (two real mixer branches, coherent TX-derived LO pair, no delays). SYNTHETIC.

Record (derivation, Richards mapping, conventions, predictions, tests): docs/reviews/5.2_iq_mixer_validation.md.

WHAT IT DOES. Two physical real branches, each an accepted 5.1 real mixer (`mixer.mix_real`, unchanged) applied to the
same Stage 4 result:
    LO_I(t) =  A_LO cos(phi_TX + theta_LO)                         I branch: mix_real(stage4, mixer)
    LO_Q(t) = -A_LO sin(phi_TX + theta_LO + phi_e)                 Q branch: (1 + eps) * mix_real(stage4, mixer with
            =  A_LO cos(phi_TX + theta_LO + pi/2 + phi_e)                    lo_phase theta_Q = theta_LO + pi/2 + phi_e)
    I = I_diff + I_sum + gamma,   Q = Q_diff + Q_sum + kappa        (complete, UNFILTERED branch voltages, record (3.4))
The phase error phi_e is placed in the physical Q LO (PROJECT ASSUMPTION, Richards Fig. 3.18); the gain error
(1 + eps) multiplies the whole Q branch (difference and sum); gamma, kappa are configured additive offsets at the IF
output plane (NOT LO leakage or self-mixing, which are increment 5.4). The difference components combine into the
widely-linear REPRESENTATION (record (3.5)-(3.6), Richards (3.34)-(3.36)):
    z = (I_diff + gamma) + j (Q_diff + kappa) = a z0 + b conj(z0) + c,   z0 = g e^{-j theta_LO} v~
    a = [1 + (1 + eps) e^{-j phi_e}] / 2,  b = [1 - (1 + eps) e^{+j phi_e}] / 2,  c = gamma + j kappa
For ideal quadrature z = z0 (the 5.1 difference envelope): the line of target i sits at f_b,i = -Delta f_i and its sign
is preserved; with imbalance an image b conj(z0) appears at -f_b,i = +Delta f_i.
Image-to-signal ratio ISR = |b|^2/|a|^2 (Richards' P_r, (3.37)); image-rejection ratio IRR = 1/ISR; IRR_dB = -ISR_dB.

WHAT IT IS NOT. No filter (both sum terms kept), no IF gain, no sampling, no FFT, no estimation or detection, no noise,
no SNR, no RX/LO delay (5.3), no leakage (5.4), no offset removal, imbalance correction or parameter estimation
(Stage 8; Richards (3.43)-(3.52) not implemented). z and its components are mathematical representations formed from
two real voltages, not a voltage across one load; they are not ADC outputs.

NUMERICS (record section 4). Both branches inherit the 5.1 masks, guards, sum-phase domain and transition labels.
Difference bounds (kind 'bound') derive from the 5.1 difference bound plus the formation of theta_Q
(delta_theta = 4 eps_m (|theta_LO| + |phi_e| + 2 pi)); total, sum and sum-phase values rest on the 5.1 e_phi ESTIMATE
(kind 'estimate', not a proof).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from . import mixer as mx
from . import provenance as pv
from . import stage4 as s4

_EPS = float(np.finfo(float).eps)
_SAFETY = 1.0 + 2.0 ** -40
TWO_PI = 2.0 * math.pi
GAIN_MISMATCH_DB_MAX = 40.0            # DECLARED THRESHOLD on |20 log10(1 + eps)|
DC_OFFSET_MAX_V = 1.0e3                # DECLARED THRESHOLD on |gamma|, |kappa|

UNITS = {
    "t_s": "s", "gain_error": "1 (eps: Q-branch gain 1 + eps relative to I)", "gain_mismatch_db": "dB (20 log10(1+eps))",
    "phase_error_rad": "rad (phi_e: Q LO leads I LO by pi/2 + phi_e)", "q_lo_phase_rad": "rad (theta_Q, wrapped)",
    "dc_offset_i_v": "V (gamma, at the I IF output plane)", "dc_offset_q_v": "V (kappa, at the Q IF output plane)",
    "voltage_conversion": "1 (g of each branch, referenced to the common RF input plane)", "if_impedance_ohm": "ohm",
    "coefficient_a": "1 (complex)", "coefficient_b": "1 (complex)", "coefficient_c_v": "V (complex, gamma + j kappa)",
    "image_to_signal_ratio": "1 (|b|^2/|a|^2, Richards P_r)", "image_to_signal_ratio_db": "dB (<= 0; -inf if image-free)",
    "image_rejection_ratio_db": "dB (= -ISR_dB; +inf if image-free)",
    "i_difference_v": "V (real, I-branch difference component, across R_IF, no offset)",
    "q_difference_v": "V (real, Q-branch difference component, across R_IF, no offset)",
    "i_sum_v": "V (real, I-branch sum component; guarded)", "q_sum_v": "V (real, Q-branch sum component; guarded)",
    "i_total_v": "V (real, complete unfiltered I-branch output incl. gamma; guarded)",
    "q_total_v": "V (real, complete unfiltered Q-branch output incl. kappa; guarded)",
    "i_difference_error_bound_v": "V (absolute, numerical)", "q_difference_error_bound_v": "V (absolute, numerical)",
    "i_sum_error_bound_v": "V (numerical ESTIMATE)", "q_sum_error_bound_v": "V (numerical ESTIMATE)",
    "i_total_error_bound_v": "V (numerical ESTIMATE)", "q_total_error_bound_v": "V (numerical ESTIMATE)",
    "complex_difference_v": "V (complex representation z = (I_diff+gamma) + j(Q_diff+kappa))",
    "complex_difference_error_bound_v": "V (absolute, numerical)",
    "ideal_complex_difference_v": "V (complex representation z0 = g e^{-j theta_LO} v~)",
    "desired_component_v": "V (complex representation a z0, line at f_b)",
    "image_component_v": "V (complex representation b conj(z0), line at -f_b)",
    "dc_component_v": "V (complex representation c = gamma + j kappa, line at 0 Hz)",
    "target_desired_component_v": "V (complex, per target)", "target_image_component_v": "V (complex, per target)",
    "desired_component_error_bound_v": "V (absolute, numerical)", "image_component_error_bound_v": "V (absolute, numerical)",
    "target_sum_frequency_hz": "Hz (f_TX + f_echo,i, both branches)",
    "i_sum_amplitude_v": "V (peak envelope, I-branch sum)", "q_sum_amplitude_v": "V (peak envelope, Q-branch sum)",
    "i_target_sum_phase_rad": "rad (cosine phase of the I-branch per-target sum term, wrapped)",
    "q_target_sum_phase_rad": "rad (cosine phase of the Q-branch per-target sum term, wrapped)",
    "i_sum_phase_error_estimate_rad": "rad (estimate)", "q_sum_phase_error_estimate_rad": "rad (estimate)",
    "i_sum_phase_defined": "bool", "q_sum_phase_defined": "bool",
    "frequency_difference_hz": "Hz (signed, Delta f = f_TX - f_echo,i)",
    "target_desired_frequency_hz": "Hz (signed, f_b = -Delta f: line of a z0)",
    "target_image_frequency_hz": "Hz (signed, -f_b = +Delta f: line of b conj(z0))",
    "observed_real_frequency_hz": "Hz (|Delta f|, what one real branch shows)",
    "target_image_separable": ("bool (finite and Delta f != 0): NECESSARY, not sufficient; separating the lines at "
                               "+/-f_b needs a constant-frequency segment with 2|f_b| T_obs >~ 1, no transition, and no "
                               "other line (other target, DC term c) at -f_b"),
    "target_i_tone_power_w": "W (tone-equivalent, I branch, per target)",
    "target_q_tone_power_w": "W (tone-equivalent, Q branch, per target)",
    "dc_offset_i_power_w": "W (gamma^2/R_IF, offset alone)", "dc_offset_q_power_w": "W (kappa^2/R_IF, offset alone)",
    "uncertain": "bool", "domain_defined_all": "bool", "out_of_domain_any": "bool", "in_transition": "bool",
    "difference_is_dc": "bool",
}
KINDS = {
    "i_difference_v": "physical_real", "q_difference_v": "physical_real", "i_sum_v": "physical_real",
    "q_sum_v": "physical_real", "i_total_v": "physical_real", "q_total_v": "physical_real",
    "complex_difference_v": "representation", "ideal_complex_difference_v": "representation",
    "desired_component_v": "representation", "image_component_v": "representation",
    "dc_component_v": "representation", "target_desired_component_v": "representation",
    "target_image_component_v": "representation",
    "i_difference_error_bound_v": "bound", "q_difference_error_bound_v": "bound",
    "complex_difference_error_bound_v": "bound", "desired_component_error_bound_v": "bound",
    "image_component_error_bound_v": "bound",
    "i_sum_error_bound_v": "estimate", "q_sum_error_bound_v": "estimate", "i_total_error_bound_v": "estimate",
    "q_total_error_bound_v": "estimate", "i_sum_phase_error_estimate_rad": "estimate",
    "q_sum_phase_error_estimate_rad": "estimate",
    "coefficient_a": "coefficient", "coefficient_b": "coefficient", "coefficient_c_v": "coefficient",
    "image_to_signal_ratio": "ratio", "image_to_signal_ratio_db": "ratio", "image_rejection_ratio_db": "ratio",
    "target_sum_frequency_hz": "descriptor", "i_sum_amplitude_v": "descriptor", "q_sum_amplitude_v": "descriptor",
    "i_target_sum_phase_rad": "descriptor", "q_target_sum_phase_rad": "descriptor",
    "frequency_difference_hz": "descriptor", "target_desired_frequency_hz": "descriptor",
    "target_image_frequency_hz": "descriptor", "observed_real_frequency_hz": "descriptor",
    "target_i_tone_power_w": "power_tone_equivalent", "target_q_tone_power_w": "power_tone_equivalent",
    "dc_offset_i_power_w": "power_physical_dc", "dc_offset_q_power_w": "power_physical_dc",
    "i_sum_phase_defined": "indicator", "q_sum_phase_defined": "indicator", "target_image_separable": "indicator",
    "uncertain": "indicator", "domain_defined_all": "indicator", "out_of_domain_any": "indicator",
    "in_transition": "indicator", "difference_is_dc": "indicator",
}
CONVENTIONS = {
    "lo_pair": ("LO_I = A_LO cos(phi_TX + theta_LO); LO_Q = -A_LO sin(phi_TX + theta_LO + phi_e): coherent, TX-derived, "
                "zero RX and LO delay; Q leads I by pi/2 + phi_e"),
    "branches": ("each branch is the accepted 5.1 real mixer (same MixerConfig, same g, G_c, rho, R_IF); g referenced "
                 "to the common RF input plane R_RF = R_M; RF/LO power split absorbed into g (PROJECT ASSUMPTION). "
                 "Consequence (R5.2-04): the Q branch converts with (1+eps) g, and the combined difference tone-power "
                 "gain of the pair is [1 + (1+eps)^2] G_c, i.e. +3.01 dB over one 5.1 mixer with the same MixerConfig "
                 "when eps = 0; an I/Q demodulator whose RF input is split passively (RF-only split) between two "
                 "of the same mixer cells corresponds to g/sqrt(2) per branch. Any noise or SNR stage must state which convention it uses"),
    "imbalance": ("I is the gain and phase reference; (1 + eps) multiplies the whole Q branch (equivalent on the RF "
                  "input or the branch output; for the multiplier model also on the LO amplitude, not for the "
                  "conversion-gain model, whose g does not depend on A_LO); phi_e in the physical Q LO (PROJECT "
                  "ASSUMPTION, Richards Fig. 3.18); constant, frequency-independent"),
    "offsets": "gamma, kappa: configured additive constants at the IF output plane; not LO leakage/self-mixing (5.4)",
    "representation": ("z = (I_diff + gamma) + j(Q_diff + kappa) = a z0 + b conj(z0) + c; z0 = g e^{-j theta_LO} v~; "
                       "a = (alpha+beta)/2, b = (alpha-beta)/2 with Richards (3.34) alpha, beta"),
    "richards_map": ("Richards Fig. 3.18 = this model with phi_TX -> Omega t - pi/2, theta_LO = 0, A_LO = 2, k_m = 1, "
                     "v~ = A e^{j theta}, phi_e = Richards phi; Richards P_r = image-to-signal ratio"),
    "image_ratio": ("ISR = |b|^2/|a|^2 = P_image/P_desired (single constant-frequency tone, f_b != 0, linear model); "
                    "IRR = 1/ISR; IRR_dB = -ISR_dB; offsets do not change it. For a phase-modulated near-zero beat "
                    "(CW respiration) the image of the line at +k f_r falls on the desired line at -k f_r: ISR is then "
                    "not an observable two-line ratio and the imbalance appears as ellipse distortion (Richards "
                    "(3.42))"),
    "beat_sign": ("Delta f = f_TX - f_echo; f_b = -Delta f is the line of a z0; the image line is at +Delta f; one real "
                  "branch shows |Delta f| only"),
    "power": ("branch tone powers (g V)^2/(2 R_IF) and (1+eps)^2 (g V)^2/(2 R_IF); P_I + P_Q = (|a|^2+|b|^2)(g V)^2/R_IF; "
              "with equal loads R_IF, |z|^2/R_IF is the summed instantaneous power of the difference-band parts of the "
              "two branch voltages (no single conductor carries z; the unfiltered loads also dissipate the sum "
              "terms); the per-line powers |a|^2 (g V)^2/R_IF and |b|^2 (g V)^2/R_IF are not branch powers"),
    "scope_exclusions": ("no filter, IF gain, sampling, FFT, estimation, detection, noise, SNR, delays, leakage, "
                         "correction or calibration"),
}
VALIDITY_NOTE = ("masks copied from the 5.1 I branch (identical to the Q reference); out_of_domain_any = False is not "
                 "a validity certificate; numerical bounds and estimates concern the selected models only; imbalance "
                 "and offsets are EXAMPLE/ASSUMED values, not laboratory characterizations")
SCOPE = ("ideal and imbalanced quadrature (two real branches), coherent TX-derived LO pair, zero receiver and LO delay: "
         "difference AND sum components of both branches, NOT filtered (no low-pass, no IF gain), configured DC "
         "offsets; no sampling, no FFT, no estimation or detection, no noise or SNR, no leakage, no correction or "
         "calibration of imbalance or offsets; complex fields are representations, not ADC outputs")
STATUS_IDEAL = "unambiguous: ideal quadrature, no image"
STATUS_IMBALANCED = ("desired exceeds image per tone (|a| > |b|); the image of a strong target can coincide with a "
                     "weaker target at the opposite frequency")
STATUS_DC_NOTE = "; DC offset line at 0 Hz (a false signal at zero frequency, Richards p. 210)"


def _real(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number (got {type(x).__name__})")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite (got {v})")
    return v


@dataclass(frozen=True)
class IQConfig:
    """Quadrature imbalance and offsets (increment 5.2). gain_error eps: 1 + eps > 0 and |20 log10(1 + eps)| <= 40 dB
    (declared threshold); phase_error_rad phi_e: |phi_e| < pi/2 (derived: keeps |a| > |b|); dc_offset_i_v gamma and
    dc_offset_q_v kappa [V]: |.| <= 1e3 V (declared threshold). Defaults: ideal quadrature, no offsets."""
    gain_error: float = 0.0
    phase_error_rad: float = 0.0
    dc_offset_i_v: float = 0.0
    dc_offset_q_v: float = 0.0

    def __post_init__(self):
        set_ = lambda k, v: object.__setattr__(self, k, v)
        e = _real(self.gain_error, "gain_error")
        if not 1.0 + e > 0.0:
            raise ValueError("gain_error must satisfy 1 + gain_error > 0")
        if abs(20.0 * math.log10(1.0 + e)) > GAIN_MISMATCH_DB_MAX:
            raise ValueError(f"|20 log10(1 + gain_error)| must be <= {GAIN_MISMATCH_DB_MAX} dB")
        set_("gain_error", e)
        p = _real(self.phase_error_rad, "phase_error_rad")
        if not abs(p) < math.pi / 2:
            raise ValueError("|phase_error_rad| must be < pi/2 (|a| > |b|, record (3.7))")
        set_("phase_error_rad", p)
        for k in ("dc_offset_i_v", "dc_offset_q_v"):
            v = _real(getattr(self, k), k)
            if abs(v) > DC_OFFSET_MAX_V:
                raise ValueError(f"|{k}| must be <= {DC_OFFSET_MAX_V} V")
            set_(k, v)

    @property
    def is_ideal_quadrature(self) -> bool:
        return self.gain_error == 0.0 and self.phase_error_rad == 0.0

    @property
    def gain_mismatch_db(self) -> float:
        """Richards' k: 20 log10(1 + eps) [dB]."""
        return 20.0 * math.log10(1.0 + self.gain_error)


def gain_error_from_db(mismatch_db) -> float:
    """eps such that 20 log10(1 + eps) = mismatch_db (Richards p. 211)."""
    k = _real(mismatch_db, "mismatch_db")
    return 10.0 ** (k / 20.0) - 1.0


def _coefficients(e, p):
    a = complex(1.0 + (1.0 + e) * math.cos(p), -(1.0 + e) * math.sin(p)) / 2.0
    s = math.sin(p / 2.0)
    b = complex(2.0 * s * s - e * math.cos(p), -(1.0 + e) * math.sin(p)) / 2.0         # record (3.8)
    return a, b


def iq_coefficients(gain_error, phase_error_rad, dc_offset_i_v=0.0, dc_offset_q_v=0.0):
    """(a, b, c) of z = a z0 + b conj(z0) + c (record (3.6), (3.8)); domain gain_error >= -1, |phase_error_rad| <= pi."""
    e = _real(gain_error, "gain_error")
    p = _real(phase_error_rad, "phase_error_rad")
    if e < -1.0:
        raise ValueError("gain_error must be >= -1")
    if abs(p) > math.pi:
        raise ValueError("|phase_error_rad| must be <= pi")
    a, b = _coefficients(e, p)
    return a, b, complex(_real(dc_offset_i_v, "dc_offset_i_v"), _real(dc_offset_q_v, "dc_offset_q_v"))


class ImageRatio(NamedTuple):
    a: complex
    b: complex
    image_to_signal_ratio: float
    image_to_signal_ratio_db: float
    image_rejection_ratio_db: float
    image_free: bool


def image_ratio(gain_error, phase_error_rad) -> ImageRatio:
    """ISR = |b|^2/|a|^2 (Richards P_r, (3.37)), ISR_dB = 10 log10 ISR, IRR_dB = -ISR_dB (record (3.9)).

    Underflow (R5.2-07, documented, physically irrelevant): for |phi_e| or |eps| below ~1e-162 the linear ISR
    underflows to 0.0 while ISR_dB stays finite (computed from |b|/|a|); b itself rounds to 0 only for the smallest
    subnormal errors (e.g. 5e-324), and then image_free is True although IQConfig.is_ideal_quadrature is False.
    image_free means "b == 0 in floating point" (thresholds corrected after re-review RR5.2)."""
    a, b, _ = iq_coefficients(gain_error, phase_error_rad)
    if b == 0:
        return ImageRatio(a, b, 0.0, -math.inf, math.inf, True)
    if a == 0 or abs(a) == 0.0:
        return ImageRatio(a, b, math.inf, math.inf, -math.inf, False)
    q = abs(b) / abs(a)
    isr = q * q
    db = 20.0 * math.log10(q)
    return ImageRatio(a, b, isr, db, -db, False)


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class IQResult:
    """Quadrature mixer output (increment 5.2) on the Stage 4 instants. Scene arrays shape(t); per-target arrays
    (N,) + shape(t). `kinds` labels each field. Every number is SYNTHETIC."""
    config: IQConfig
    mixer: mx.MixerConfig
    stage4: s4.Stage4Result
    i_branch: mx.MixerResult
    q_branch_reference: mx.MixerResult
    t_s: np.ndarray
    gain_error: float
    gain_mismatch_db: float
    phase_error_rad: float
    q_lo_phase_rad: float
    dc_offset_i_v: float
    dc_offset_q_v: float
    voltage_conversion: float
    if_impedance_ohm: float
    coefficient_a: complex
    coefficient_b: complex
    coefficient_c_v: complex
    image_to_signal_ratio: float
    image_to_signal_ratio_db: float
    image_rejection_ratio_db: float
    image_free: bool
    beat_sign_status: str
    i_difference_v: np.ndarray
    q_difference_v: np.ndarray
    i_sum_v: np.ndarray
    q_sum_v: np.ndarray
    i_total_v: np.ndarray
    q_total_v: np.ndarray
    i_difference_error_bound_v: np.ndarray
    q_difference_error_bound_v: np.ndarray
    i_sum_error_bound_v: np.ndarray
    q_sum_error_bound_v: np.ndarray
    i_total_error_bound_v: np.ndarray
    q_total_error_bound_v: np.ndarray
    total_output_evaluated: bool
    total_output_note: str
    complex_difference_v: np.ndarray
    complex_difference_error_bound_v: np.ndarray
    ideal_complex_difference_v: np.ndarray
    desired_component_v: np.ndarray
    image_component_v: np.ndarray
    dc_component_v: complex
    target_desired_component_v: np.ndarray
    target_image_component_v: np.ndarray
    desired_component_error_bound_v: np.ndarray
    image_component_error_bound_v: np.ndarray
    target_sum_frequency_hz: np.ndarray
    i_sum_amplitude_v: np.ndarray
    q_sum_amplitude_v: np.ndarray
    i_target_sum_phase_rad: np.ndarray
    q_target_sum_phase_rad: np.ndarray
    i_sum_phase_error_estimate_rad: np.ndarray
    q_sum_phase_error_estimate_rad: np.ndarray
    i_sum_phase_defined: np.ndarray
    q_sum_phase_defined: np.ndarray
    frequency_difference_hz: np.ndarray
    target_desired_frequency_hz: np.ndarray
    target_image_frequency_hz: np.ndarray
    observed_real_frequency_hz: np.ndarray
    target_image_separable: np.ndarray
    target_i_tone_power_w: np.ndarray
    target_q_tone_power_w: np.ndarray
    dc_offset_i_power_w: float
    dc_offset_q_power_w: float
    uncertain: np.ndarray
    domain_defined_all: np.ndarray
    out_of_domain_any: np.ndarray
    in_transition: np.ndarray
    difference_is_dc: np.ndarray
    domain_evaluated: dict
    kinds: dict = field(default_factory=lambda: dict(KINDS))
    units: dict = field(default_factory=lambda: dict(UNITS))
    conventions: dict = field(default_factory=lambda: dict(CONVENTIONS))
    validity_note: str = VALIDITY_NOTE
    provenance: dict = field(default_factory=dict)
    label: str = "SYNTHETIC"
    scope: str = SCOPE


def mix_iq(stage4_result, mixer, iq, *, total_output_strict: bool = True) -> IQResult:
    """Quadrature mixer applied to an accepted Stage 4 result (record 5.2, sections 2-5)."""
    if not isinstance(stage4_result, s4.Stage4Result):
        raise TypeError("stage4_result must be a stage4.Stage4Result")
    if not isinstance(mixer, mx.MixerConfig):
        raise TypeError("mixer must be a mixer.MixerConfig")
    if not isinstance(iq, IQConfig):
        raise TypeError("iq must be an IQConfig")
    e, p = iq.gain_error, iq.phase_error_rad
    gam, kap = iq.dc_offset_i_v, iq.dc_offset_q_v
    k = 1.0 + e

    # ---- the two physical branches (record section 2.2, 3.2, 4)
    ri = mx.mix_real(stage4_result, mixer, total_output_strict=total_output_strict)
    th_q = math.remainder(mixer.lo_phase_rad + math.pi / 2 + p, TWO_PI)
    rq = mx.mix_real(stage4_result, dataclasses.replace(mixer, lo_phase_rad=th_q),
                     total_output_strict=total_output_strict)
    g, rho, R_IF = ri.voltage_conversion, ri.sum_to_difference_ratio, ri.if_impedance_ohm
    dth = 4.0 * _EPS * (abs(mixer.lo_phase_rad) + abs(p) + TWO_PI)
    av = np.abs(np.asarray(stage4_result.chain_result.output_voltage_phasor_v, dtype=complex))
    unc = np.asarray(ri.uncertain, dtype=bool)

    i_d = np.asarray(ri.difference_v)
    q_d = k * np.asarray(rq.difference_v)
    e_id = np.asarray(ri.difference_error_bound_v)
    e_qd = _SAFETY * (k * (np.asarray(rq.difference_error_bound_v) + g * av * dth) + 2.0 * _EPS * np.abs(q_d))
    i_s = np.asarray(ri.sum_v)
    q_s = k * np.asarray(rq.sum_v)
    e_is = np.asarray(ri.sum_error_bound_v)
    e_qs = _SAFETY * (k * (np.asarray(rq.sum_error_bound_v) + rho * g * av * dth) + 2.0 * _EPS * np.abs(q_s))
    i_t = np.asarray(ri.total_v) + gam
    q_t = k * np.asarray(rq.total_v) + kap
    e_it = _SAFETY * (np.asarray(ri.total_error_bound_v) + _EPS * np.abs(i_t))
    e_qt = _SAFETY * (k * (np.asarray(rq.total_error_bound_v) + (1.0 + rho) * g * av * dth) + 2.0 * _EPS * np.abs(q_t))

    # ---- widely-linear representation (record (3.5)-(3.8), (4.2)-(4.3))
    a, b = _coefficients(e, p)
    c = complex(gam, kap)
    z = np.empty(i_d.shape, dtype=complex)
    z.real = i_d + gam
    z.imag = q_d + kap
    e_z = e_id + e_qd + 2.0 * _EPS * (np.abs(i_d) + abs(gam) + np.abs(q_d) + abs(kap))
    z0 = np.asarray(ri.difference_envelope_v)
    tz0 = np.asarray(ri.target_difference_envelope_v)
    des = a * z0
    img = b * np.conj(z0)
    # (4.3) with the R5.2-08 factor: |delta a| <= 2 eps_m |a| (measured <= 1.2 eps_m), product rounding <= sqrt(5) u,
    # cross term |delta a| e_id covered by (1 + 4 eps_m), final rounding by _SAFETY (record section 10.6)
    e_des = _SAFETY * (1.0 + 4.0 * _EPS) * abs(a) * (e_id + 4.0 * _EPS * np.abs(z0))
    e_img = _SAFETY * (1.0 + 4.0 * _EPS) * abs(b) * (e_id + 4.0 * _EPS * np.abs(z0))
    t_des = a * tz0
    t_img = b * np.conj(tz0)
    ir = image_ratio(e, p)

    # ---- sum descriptors (record (3.3), section 4)
    q_est = np.asarray(rq.sum_phase_error_estimate_rad) + dth
    with np.errstate(invalid="ignore"):
        q_def = np.asarray(rq.sum_phase_defined, dtype=bool) & (q_est <= mixer.sum_phase_tolerance_rad)
    q_ph = np.where(q_def, np.asarray(rq.target_sum_phase_rad), np.nan)
    q_s = np.where(q_def, q_s, np.nan)
    q_t = np.where(q_def, q_t, np.nan)

    # ---- frequencies (record section 2.4)
    df = np.asarray(ri.frequency_difference_hz)
    sep = np.isfinite(df) & (df != 0.0)

    out = dict(
        t_s=ri.t_s, i_difference_v=i_d, q_difference_v=q_d, i_sum_v=i_s, q_sum_v=q_s, i_total_v=i_t, q_total_v=q_t,
        i_difference_error_bound_v=e_id, q_difference_error_bound_v=e_qd, i_sum_error_bound_v=e_is,
        q_sum_error_bound_v=e_qs, i_total_error_bound_v=e_it, q_total_error_bound_v=e_qt,
        complex_difference_v=z, complex_difference_error_bound_v=e_z, ideal_complex_difference_v=z0,
        desired_component_v=des, image_component_v=img, target_desired_component_v=t_des,
        target_image_component_v=t_img, desired_component_error_bound_v=e_des, image_component_error_bound_v=e_img,
        target_sum_frequency_hz=ri.target_sum_frequency_hz, i_sum_amplitude_v=ri.sum_amplitude_v,
        q_sum_amplitude_v=k * np.asarray(rq.sum_amplitude_v), i_target_sum_phase_rad=ri.target_sum_phase_rad,
        q_target_sum_phase_rad=q_ph, i_sum_phase_error_estimate_rad=ri.sum_phase_error_estimate_rad,
        q_sum_phase_error_estimate_rad=q_est, i_sum_phase_defined=ri.sum_phase_defined, q_sum_phase_defined=q_def,
        frequency_difference_hz=df, target_desired_frequency_hz=ri.beat_frequency_hz,
        target_image_frequency_hz=np.where(np.isnan(df), np.nan, -np.asarray(ri.beat_frequency_hz)),
        observed_real_frequency_hz=ri.observed_frequency_hz, target_image_separable=sep,
        target_i_tone_power_w=ri.target_difference_tone_power_w,
        target_q_tone_power_w=k * k * np.asarray(ri.target_difference_tone_power_w),
        uncertain=ri.uncertain, domain_defined_all=ri.domain_defined_all, out_of_domain_any=ri.out_of_domain_any,
        in_transition=ri.in_transition, difference_is_dc=ri.difference_is_dc,
    )
    # Inherited R5.1-05: values depending on the Stage 4 phasor, amplitude or frequency are NaN (indicators False) at
    # uncertain instants; the 5.1 inputs are already masked there, offsets added to NaN stay NaN. Explicit here for the
    # fields formed in this module.
    if np.any(unc):
        keep = {"t_s", "uncertain", "domain_defined_all", "out_of_domain_any", "in_transition",
                "i_sum_phase_error_estimate_rad", "q_sum_phase_error_estimate_rad"}
        for key in out:
            if key in keep:
                continue
            x = np.asarray(out[key])
            out[key] = np.where(unc, False, x) if x.dtype == bool else np.where(unc, np.nan, x)
    out = {key: _ro(x) for key, x in out.items()}
    return IQResult(
        config=iq, mixer=mixer, stage4=stage4_result, i_branch=ri, q_branch_reference=rq, gain_error=e,
        gain_mismatch_db=iq.gain_mismatch_db, phase_error_rad=p, q_lo_phase_rad=th_q, dc_offset_i_v=gam,
        dc_offset_q_v=kap, voltage_conversion=g, if_impedance_ohm=R_IF, coefficient_a=a, coefficient_b=b,
        coefficient_c_v=c, image_to_signal_ratio=ir.image_to_signal_ratio,
        image_to_signal_ratio_db=ir.image_to_signal_ratio_db, image_rejection_ratio_db=ir.image_rejection_ratio_db,
        image_free=ir.image_free,
        beat_sign_status=(STATUS_IDEAL if ir.image_free else STATUS_IMBALANCED) + (STATUS_DC_NOTE if c != 0 else ""),
        total_output_evaluated=bool(ri.total_output_evaluated and rq.total_output_evaluated),
        total_output_note=ri.total_output_note, dc_component_v=c, dc_offset_i_power_w=gam * gam / R_IF,
        dc_offset_q_power_w=kap * kap / R_IF, domain_evaluated=dict(ri.domain_evaluated), provenance=pv.describe(),
        **out)
