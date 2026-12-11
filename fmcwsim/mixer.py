"""Stage 5 — Mixer, increment 5.1: ideal real mixer (single real channel, coherent TX-derived LO, no delays).
SYNTHETIC.

Record (derivation, powers, conventions, predictions, tests): docs/reviews/5.1_ideal_real_mixer_validation.md.

WHAT IT DOES. Takes an accepted Stage 4 result (`stage4.Stage4Result`, unchanged). The RF voltage at the receiver
output plane (across R_RF = R_M) is v_RF(t) = Re{v~(t) e^{j phi_TX(t)}}, and the LO is the coherent TX copy
v_LO(t) = A_LO cos(phi_TX(t) + theta_LO). The ideal multiplier delivers v_IF = k_m v_RF v_LO across R_IF:
    v_IF = v_diff + v_sum,  g = k_m A_LO / 2                                                       (record (2.3)-(2.6))
    v_diff(t) = g sum_i V_i cos(beta_i) = g Re{v~ e^{-j theta_LO}},   beta_i = L_i + Theta + theta_LO
    v_sum(t)  = g Re{v~ e^{j(2 phi_TX + theta_LO)}}                   (instantaneous frequency f_TX + f_echo,i;
                                                                        record (2.5) corrected in section 10, E1)
Two models (record section 2.3): 'multiplier' (k_m, A_LO; the sum amplitude EQUALS the difference amplitude by the
product identity) and 'conversion_gain' (G_c, R_IF; g = sqrt(G_c R_IF / R_RF); an optional sum/difference ratio
rho != 1 is a PHENOMENOLOGICAL transfer representation, not an instantaneous multiplier). Per-target RF phasors are
reconstructed from public Stage 4 fields: v~_i = V_i e^{-j(L_i + Theta)} (record section 4, checked against the
accepted coherent phasor).

WHAT IT IS NOT. No filter (the sum component is kept, never removed), no IF gain, no sampling, no FFT, no estimation,
no detection, no noise, no SNR, no receiver or LO delay (5.3), no I/Q (5.2), no leakage or feedthrough (5.4).
`difference_envelope_v` is a complex REPRESENTATION (complex difference envelope in the echo x conj(LO) convention,
frequency f_b = -Delta f; it is NOT the analytic signal of the real output, whose frequency is |Delta f|, and its
identity with an I + jQ pair depends on the 5.2 quadrature sign convention); a single real channel never outputs it
and cannot observe the sign of the beat (cos b = cos(-b)): only |Delta f| is observed (resolution R5.1-03).

POWER (record section 3). Tone-equivalent power (g V)^2 / (2 R_IF) = G_c P_RF is a time average ONLY for a non-zero
beat over a long window (or integer beat periods); a DC difference component (Delta f = 0) dissipates (g V cos beta)^2
/ R_IF, between 0 and twice the tone value. carrier_averaged_power_w = [v_diff^2 + (rho g |v~|)^2 / 2] / R_IF is the
total power averaged over 1/f_sum << W << 1/|Delta f|.

NUMERICS (record section 6). Difference terms use only the accepted stable lags (no absolute RF phase is subtracted).
The sum phase needs phi_TX(t): its error estimate 3 e_phi(t), e_phi = 8 eps [|phi_TX| + 2 pi f_hi (|t| + T_rep +
tau_max)], must not exceed `sum_phase_tolerance_rad`; elsewhere the sum phase, the sum voltage and the complete output
are NaN. The sum and total voltages are also refused (NaN) when the instants do not resolve the sum term (Stage 1
largest-gap rule with f_max = f_max + f_hi), unless total_output_strict=False (labelled UNGUARDED). Error bounds are
numerical, with respect to the selected models only, never model error. sum_error_bound_v, total_error_bound_v and
sum_phase_error_estimate_rad rest on the e_phi ESTIMATE (kind 'estimate', empirically conservative; resolution
R5.1-07); difference_error_bound_v and sum_amplitude_error_bound_v inherit the Stage 4 bound (kind 'bound'). Stage 3/4
masks are copied, never cleared, and every value that depends on the Stage 4 phasor, amplitude or frequency is NaN at
`uncertain` instants, also for a Stage 4 result computed with exclude_uncertain=False (resolution R5.1-05).
carrier_averaged_power_w is a model value; its finite-window departure is bounded by record (3.4'') on the scale
(g sum_i V_i)^2, not by a fraction of itself (resolution R5.1-01, re-review RR5.1-01; (3.4'') replaces (3.4') and
equals it for constant V_i).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import moving_target as mv
from . import provenance as pv
from . import stage4 as s4
from . import waveform as wf

_EPS = float(np.finfo(float).eps)
_SAFETY = 1.0 + 2.0 ** -40
TWO_PI = 2.0 * math.pi
MODELS = ("multiplier", "conversion_gain")
IMPEDANCE_RANGE_OHM = (1.0e-9, 1.0e12)
GAIN_DB_MAX = 300.0                    # |G_c,dB| cap for BOTH models (multiplier: checked in mix_real; RR5.1-05)
RHO_MAX = 1.0e3                        # cap of the phenomenological sum/difference ratio (re-review RR5.1-05)
_TINY = float(np.finfo(float).tiny)    # smallest normal float64: g^2 below it is a silent underflow
SUM_PHASE_TOLERANCE_MAX_RAD = 0.1      # a wrapped phase certified to >= pi carries no information (R5.1-06)

UNITS = {
    "t_s": "s", "rf_impedance_ohm": "ohm (R_RF = Stage 4 output impedance R_M)", "if_impedance_ohm": "ohm (IF load)",
    "lo_phase_rad": "rad", "lo_amplitude_v": "V (peak; multiplier model only)", "k_m_per_v": "1/V",
    "voltage_conversion": "1 (g: difference-term peak voltage / RF peak voltage)",
    "conversion_gain": "1 (power ratio, tone-equivalent: g^2 R_RF / R_IF)", "conversion_gain_db": "dB",
    "sum_to_difference_ratio": "1 (rho)",
    "target_rf_phasor_v": "V (complex peak, per target, relative to phi_TX(t); representation)",
    "reconstruction_residual_v": "V", "reconstruction_tolerance_v": "V",
    "difference_v": "V (real, across R_IF)", "difference_error_bound_v": "V (absolute, numerical)",
    "target_difference_v": "V (real, per target, across R_IF)",
    "difference_envelope_v": "V (complex difference envelope, echo x conj(LO) convention, frequency -Delta f; "
                             "representation, not the analytic signal)",
    "target_difference_envelope_v": "V (complex, per target; representation)",
    "sum_amplitude_v": "V (peak envelope of the sum component, coherent)",
    "sum_amplitude_error_bound_v": "V (absolute, numerical)", "target_sum_amplitude_v": "V (peak, per target)",
    "target_sum_frequency_hz": "Hz (f_TX + f_echo,i)", "target_sum_phase_rad": "rad (wrapped to [-pi, pi))",
    "sum_phase_error_estimate_rad": "rad (estimate, record (6.2))", "sum_phase_defined": "bool",
    "sum_v": "V (real, across R_IF; guarded)",
    "sum_error_bound_v": "V (absolute, numerical ESTIMATE: rests on e_phi, record (6.2)-(6.3), R5.1-07)",
    "total_v": "V (real, complete unfiltered output across R_IF; guarded)",
    "total_error_bound_v": "V (absolute, numerical ESTIMATE: e_diff + e_sum, R5.1-07)",
    "frequency_difference_hz": "Hz (signed, f_TX - f_echo,i)", "beat_frequency_hz": "Hz (signed, complex convention)",
    "doppler_frequency_hz": "Hz (signed, > 0 approaching)", "observed_frequency_hz": "Hz (|Delta f|, real channel)",
    "difference_is_dc": "bool (Delta f == 0)", "in_transition": "bool (t and t - tau in different segments)",
    "rf_power_w": "W (per target, P_RF = V^2 / (2 R_RF))",
    "target_difference_tone_power_w": "W (tone-equivalent, G_c P_RF)",
    "target_difference_dc_power_w": "W (DC component, physical; NaN where Delta f != 0)",
    "target_difference_average_power_w": "W (DC power where Delta f = 0, else the long-window tone value)",
    "target_sum_power_w": "W (carrier-averaged, per target alone)",
    "difference_instantaneous_power_w": "W (v_diff^2 / R_IF)",
    "carrier_averaged_power_w": ("W (total, averaged over 1/f_sum << W << 1/|Delta f|; finite-window departure "
                                 "bounded by record (3.4'') on the scale (g sum_i V_i)^2, R5.1-01, RR5.1-01)"),
    "uncertain": "bool", "domain_defined_all": "bool", "out_of_domain_any": "bool",
}
KINDS = {
    "target_rf_phasor_v": "representation", "difference_envelope_v": "representation",
    "target_difference_envelope_v": "representation",
    "difference_v": "physical_real", "target_difference_v": "physical_real", "sum_v": "physical_real",
    "total_v": "physical_real",
    "sum_amplitude_v": "descriptor", "target_sum_amplitude_v": "descriptor", "target_sum_frequency_hz": "descriptor",
    "target_sum_phase_rad": "descriptor", "frequency_difference_hz": "descriptor", "beat_frequency_hz": "descriptor",
    "doppler_frequency_hz": "descriptor", "observed_frequency_hz": "descriptor",
    "rf_power_w": "power_tone_equivalent", "target_difference_tone_power_w": "power_tone_equivalent",
    "target_difference_dc_power_w": "power_physical_dc", "target_difference_average_power_w": "power_time_average",
    "target_sum_power_w": "power_carrier_average", "difference_instantaneous_power_w": "power_instantaneous",
    "carrier_averaged_power_w": "power_carrier_average",
    "difference_error_bound_v": "bound", "sum_amplitude_error_bound_v": "bound", "sum_error_bound_v": "estimate",
    "total_error_bound_v": "estimate", "sum_phase_error_estimate_rad": "estimate", "reconstruction_residual_v": "bound",
    "reconstruction_tolerance_v": "bound",
    "sum_phase_defined": "indicator", "difference_is_dc": "indicator", "in_transition": "indicator",
    "uncertain": "indicator", "domain_defined_all": "indicator", "out_of_domain_any": "indicator",
}
CONVENTIONS = {
    "rf": "v_RF(t) = Re{v~ e^{j phi_TX(t)}} across R_RF = R_M (record 4.2 section 2); mixer RF input matched, no loading",
    "lo": "v_LO(t) = A_LO cos(phi_TX(t) + theta_LO): coherent, TX-derived (Q7); no LO delay, no receiver delay (Q6)",
    "product": ("v_IF = k_m v_RF v_LO across R_IF; cos a cos b = [cos(a - b) + cos(a + b)] / 2 (cf. Richards (1.18)-"
                "(1.19), PDF p. 53-54); g = k_m A_LO / 2"),
    "conversion_gain": ("G_c = g^2 R_RF / R_IF (tone-equivalent power ratio of the difference term); conversion_gain "
                        "model: g = sqrt(G_c R_IF / R_RF), independent of the LO amplitude; EXAMPLE -6 dB / 50 ohm "
                        "ASSUMED, not a laboratory specification"),
    "sum_level": ("multiplier: sum amplitude = difference amplitude (identity); conversion_gain with rho != 1: "
                  "PHENOMENOLOGICAL, not an instantaneous multiplier; no experimental characterization"),
    "beat_sign": ("Delta f = f_TX - f_echo (Stage 3 frequency offset); f_b = -Delta f is the frequency of "
                  "echo x conj(LO) (complex representation); a single real channel observes |Delta f| only"),
    "doppler": "f_D = -(d tau/dt) f(t - tau) > 0 for an approaching target (v < 0)",
    "power": ("tone-equivalent (g V)^2/(2 R_IF) is a time average only for Delta f != 0 over a long window; DC: "
              "(g V cos beta)^2 / R_IF; carrier-averaged total [v_diff^2 + (rho g |v~|)^2 / 2] / R_IF"),
    "reconstruction": "v~_i = V_i e^{-j(L_i + Theta)}; q_m, q_p zero phase (4.1 convention); tolerance record (4.2)",
    "numerics": ("difference from stable lags only; sum phase within the declared domain only; sum/total refused on "
                 "instants that do not resolve the sum term; bounds are numerical, never model error"),
    "scope_exclusions": "no filter, IF gain, sampling, FFT, estimation, detection, noise, SNR, delays, I/Q, leakage",
}
VALIDITY_NOTE = ("masks copied from Stage 4 (uncertain, domain_defined_all, out_of_domain_any, domain_evaluated); "
                 "out_of_domain_any = False is not a validity certificate; numerical bounds concern the selected "
                 "models only; EXAMPLE mixer parameters are ASSUMED")


def _real(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number (got {type(x).__name__})")
    return float(x)


def _finite(x, name):
    v = _real(x, name)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite (got {v})")
    return v


@dataclass(frozen=True)
class MixerConfig:
    """Ideal real mixer (increment 5.1). model: 'multiplier' (k_m_per_v > 0 [1/V] and lo_amplitude_v > 0 [V peak]
    required; the sum/difference ratio is 1 by the product identity, any other value is refused) or 'conversion_gain'
    (conversion_gain_db required, |G_c,dB| <= 300; optional sum_to_difference_ratio rho >= 0, default 1; rho != 1 is a
    phenomenological representation). if_impedance_ohm R_IF in [1e-9, 1e12]; lo_phase_rad |theta_LO| <= 2 pi;
    sum_phase_tolerance_rad in (0, 0.1] rad (certified domain of the sum phase, record section 6; cap R5.1-06). For the
    multiplier, (k_m A_LO / 2)^2 must be a finite normal float64 (R5.1-06, RR5.1-05); |G_c,dB| <= 300 for both models
    (multiplier: checked in mix_real); 0 <= rho <= 1000 (RR5.1-05)."""
    model: str
    k_m_per_v: float | None = None
    lo_amplitude_v: float | None = None
    conversion_gain_db: float | None = None
    if_impedance_ohm: float = 50.0
    lo_phase_rad: float = 0.0
    sum_to_difference_ratio: float | None = None
    sum_phase_tolerance_rad: float = 1.0e-3

    def __post_init__(self):
        if self.model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}")
        set_ = lambda k, v: object.__setattr__(self, k, v)
        if self.model == "multiplier":
            if self.k_m_per_v is None or self.lo_amplitude_v is None:
                raise ValueError("the multiplier model needs k_m_per_v and lo_amplitude_v")
            for k in ("k_m_per_v", "lo_amplitude_v"):
                v = _finite(getattr(self, k), k)
                if not v > 0.0:
                    raise ValueError(f"{k} must be > 0 (got {v})")
                set_(k, v)
            g = self.k_m_per_v * self.lo_amplitude_v / 2.0
            if not (math.isfinite(g * g) and g * g >= _TINY):
                raise ValueError(f"k_m_per_v * lo_amplitude_v / 2 = {g!r} gives a voltage conversion whose square "
                                 "overflows or underflows float64 (resolution R5.1-06)")
            if self.conversion_gain_db is not None:
                raise ValueError("conversion_gain_db is not an input of the multiplier model (G_c is derived)")
            if self.sum_to_difference_ratio is not None:
                r = _finite(self.sum_to_difference_ratio, "sum_to_difference_ratio")
                if r != 1.0:
                    raise ValueError("an ideal multiplier has sum/difference ratio 1 (product identity); use the "
                                     "conversion_gain model for a phenomenological ratio")
                set_("sum_to_difference_ratio", r)
        else:
            if self.conversion_gain_db is None:
                raise ValueError("the conversion_gain model needs conversion_gain_db")
            if self.k_m_per_v is not None or self.lo_amplitude_v is not None:
                raise ValueError("k_m_per_v / lo_amplitude_v are not inputs of the conversion_gain model")
            gdb = _finite(self.conversion_gain_db, "conversion_gain_db")
            if abs(gdb) > GAIN_DB_MAX:
                raise ValueError(f"|conversion_gain_db| must be <= {GAIN_DB_MAX} dB")
            set_("conversion_gain_db", gdb)
            if self.sum_to_difference_ratio is not None:
                r = _finite(self.sum_to_difference_ratio, "sum_to_difference_ratio")
                if not 0.0 <= r <= RHO_MAX:
                    raise ValueError(f"sum_to_difference_ratio must be in [0, {RHO_MAX}]")
                set_("sum_to_difference_ratio", r)
        R = _finite(self.if_impedance_ohm, "if_impedance_ohm")
        if not IMPEDANCE_RANGE_OHM[0] <= R <= IMPEDANCE_RANGE_OHM[1]:
            raise ValueError(f"if_impedance_ohm must be in {IMPEDANCE_RANGE_OHM} ohm")
        set_("if_impedance_ohm", R)
        th = _finite(self.lo_phase_rad, "lo_phase_rad")
        if abs(th) > TWO_PI:
            raise ValueError("|lo_phase_rad| must be <= 2 pi")
        set_("lo_phase_rad", th)
        tol = _finite(self.sum_phase_tolerance_rad, "sum_phase_tolerance_rad")
        if not 0.0 < tol <= SUM_PHASE_TOLERANCE_MAX_RAD:
            raise ValueError(f"sum_phase_tolerance_rad must be in (0, {SUM_PHASE_TOLERANCE_MAX_RAD}] rad")
        set_("sum_phase_tolerance_rad", tol)

    @property
    def rho(self) -> float:
        """Effective sum/difference amplitude ratio (1 for the multiplier)."""
        return 1.0 if self.sum_to_difference_ratio is None else self.sum_to_difference_ratio

    @property
    def model_kind(self) -> str:
        if self.model == "multiplier":
            return "ideal_multiplier"
        return "fixed_conversion" if self.rho == 1.0 else "phenomenological_sum_level"


def example_conversion_gain_mixer() -> MixerConfig:
    """EXAMPLE fixed-conversion mixer: G_c = -6 dB, R_IF = 50 ohm, theta_LO = 0. ASSUMED educational values (researcher
    decision Q2), NOT a laboratory specification and NOT a measured mixer."""
    return MixerConfig("conversion_gain", conversion_gain_db=-6.0, if_impedance_ohm=50.0, lo_phase_rad=0.0)


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _check_r4(r4):
    if not isinstance(r4, s4.Stage4Result):
        raise TypeError("stage4_result must be a stage4.Stage4Result")


def reconstruct_target_phasors(stage4_result):
    """(v~_i [V complex, (N,) + shape(t)], residual |sum_i v~_i - v~| [V], rounding tolerance [V]) (record (4.1)-(4.2))."""
    _check_r4(stage4_result)
    c = stage4_result.chain_result
    V = np.asarray(c.target_output_voltage_peak_v, dtype=float)
    L = np.asarray(stage4_result.stage3.phase_lags_rad, dtype=float)
    Th = float(c.total_insertion_phase_rad)
    ph = V * np.exp(-1j * (L + Th))
    v = np.asarray(c.output_voltage_phasor_v, dtype=complex)
    N, M = V.shape[0], len(c.chain.stages)
    tot = np.sum(ph, axis=0) if N else np.zeros(v.shape, dtype=complex)
    res = np.abs(tot - v)
    tol = 16.0 * _EPS * (np.sum(V * (N + M + 4 + np.abs(L) + abs(Th)), axis=0) if N else np.zeros(v.shape))
    return ph, res, tol


def _scene_parts(r4):
    cfg3 = r4.config.stage3
    chain = cfg3.build_chain()
    t = np.asarray(r4.t_s, dtype=float)
    w = cfg3.waveform
    c = float(cfg3.c)
    f_hi = float(w.f_max)
    for s in cfg3.targets:
        v = abs(float(s.velocity_mps))
        f_hi = max(f_hi, float(w.f_max) * ((c + v) / (c - v)))
    tau = np.asarray(r4.stage3.delays_s, dtype=float)
    tau_max = float(np.nanmax(tau)) if tau.size and np.any(np.isfinite(tau)) else 0.0
    T_rep = float(w.T_rep) if math.isfinite(float(w.T_rep)) else 0.0
    return cfg3, chain, t, w, c, f_hi, tau, tau_max, T_rep


def tx_phase_error_estimate(stage4_result):
    """e_phi(t) = 8 eps [|phi_TX(t)| + 2 pi f_hi (|t| + T_rep + tau_max)] [rad] (record (6.2); an estimate, checked
    against an exact rational oracle in the tests)."""
    _check_r4(stage4_result)
    cfg3, chain, t, w, c, f_hi, tau, tau_max, T_rep = _scene_parts(stage4_result)
    phi = np.asarray(chain.transmitter.phase(t, **cfg3.generator_kwargs()), dtype=float)
    with np.errstate(invalid="ignore"):
        return 8.0 * _EPS * (np.abs(phi) + TWO_PI * f_hi * (np.abs(t) + T_rep + tau_max))


def _transitions(w, t, tau):
    """True where t and t - tau_i lie in different segments (repetition-local labels, as MovingEcho.delay_phase)."""
    out = np.zeros(tau.shape, dtype=bool)
    if isinstance(w, wf.CWWaveform) or tau.shape[0] == 0:
        return out
    fin_t = np.isfinite(t)
    if isinstance(w, wf.SteppedFrequencyWaveform):
        n, u, k = w.segment(t)
        x = k * w.T_step + u
        for i in range(tau.shape[0]):
            ok = fin_t & np.isfinite(tau[i])
            xd = np.where(ok, x - np.where(ok, tau[i], 0.0), 0.0)
            nd, _, kd = w.segment(xd)
            out[i] = ok & ((nd != 0) | (kd != k))
        return out
    n, x, seg = w.segment(t)
    for i in range(tau.shape[0]):
        ok = fin_t & np.isfinite(tau[i])
        xd = np.where(ok, x - np.where(ok, tau[i], 0.0), 0.0)
        nd, _, sd = w.segment(xd)
        out[i] = ok & ((nd != 0) | (sd != seg))
    return out


@dataclass(frozen=True)
class MixerResult:
    """Ideal real mixer output (increment 5.1) on the Stage 4 instants. Scene arrays shape(t); per-target arrays
    (N,) + shape(t). `kinds` labels each field (physical_real, representation, descriptor, power_*, bound,
    indicator). Every number is SYNTHETIC."""
    config: MixerConfig
    stage4: s4.Stage4Result
    t_s: np.ndarray
    model: str
    model_kind: str
    rf_impedance_ohm: float
    if_impedance_ohm: float
    lo_phase_rad: float
    lo_amplitude_v: float | None
    k_m_per_v: float | None
    voltage_conversion: float
    conversion_gain: float
    conversion_gain_db: float
    sum_to_difference_ratio: float
    target_rf_phasor_v: np.ndarray
    reconstruction_residual_v: np.ndarray
    reconstruction_tolerance_v: np.ndarray
    reconstruction_ok: bool
    difference_v: np.ndarray
    difference_error_bound_v: np.ndarray
    target_difference_v: np.ndarray
    difference_envelope_v: np.ndarray
    target_difference_envelope_v: np.ndarray
    sum_amplitude_v: np.ndarray
    sum_amplitude_error_bound_v: np.ndarray
    target_sum_amplitude_v: np.ndarray
    target_sum_frequency_hz: np.ndarray
    target_sum_phase_rad: np.ndarray
    sum_phase_error_estimate_rad: np.ndarray
    sum_phase_defined: np.ndarray
    sum_v: np.ndarray
    sum_error_bound_v: np.ndarray
    total_v: np.ndarray
    total_error_bound_v: np.ndarray
    total_output_evaluated: bool
    total_output_note: str
    frequency_difference_hz: np.ndarray
    beat_frequency_hz: np.ndarray
    doppler_frequency_hz: np.ndarray
    observed_frequency_hz: np.ndarray
    beat_sign_observable: bool
    difference_is_dc: np.ndarray
    in_transition: np.ndarray
    rf_power_w: np.ndarray
    target_difference_tone_power_w: np.ndarray
    target_difference_dc_power_w: np.ndarray
    target_difference_average_power_w: np.ndarray
    target_sum_power_w: np.ndarray
    difference_instantaneous_power_w: np.ndarray
    carrier_averaged_power_w: np.ndarray
    uncertain: np.ndarray
    domain_defined_all: np.ndarray
    out_of_domain_any: np.ndarray
    domain_evaluated: dict
    kinds: dict = field(default_factory=lambda: dict(KINDS))
    units: dict = field(default_factory=lambda: dict(UNITS))
    conventions: dict = field(default_factory=lambda: dict(CONVENTIONS))
    validity_note: str = VALIDITY_NOTE
    provenance: dict = field(default_factory=dict)
    label: str = "SYNTHETIC"
    scope: str = ("ideal real mixer, single real channel, coherent TX-derived LO, zero receiver and LO delay: "
                  "difference AND sum components, NOT filtered (no low-pass, no IF gain), no sampling, no FFT, no "
                  "estimation or detection, no noise or SNR, no I/Q, no leakage; difference_envelope_v is a "
                  "representation, not the output of a single real channel")


def mix_real(stage4_result, mixer, *, total_output_strict: bool = True) -> MixerResult:
    """Ideal real mixer applied to an accepted Stage 4 result (record 5.1, section 7)."""
    _check_r4(stage4_result)
    if not isinstance(mixer, MixerConfig):
        raise TypeError("mixer must be a MixerConfig")
    r4, m = stage4_result, mixer
    cfg3, chain, t, w, c, f_hi, tau, tau_max, T_rep = _scene_parts(r4)
    cr = r4.chain_result
    R_RF, R_IF = float(cr.output_impedance_ohm), m.if_impedance_ohm
    th, rho = m.lo_phase_rad, m.rho

    # ---- conversion (record section 2.3)
    if m.model == "multiplier":
        g = m.k_m_per_v * m.lo_amplitude_v / 2.0
        Gc = g * g * R_RF / R_IF
    else:
        Gc = 10.0 ** (m.conversion_gain_db / 10.0)
        g = math.sqrt(Gc * R_IF / R_RF)
    if not (math.isfinite(Gc) and Gc > 0.0 and math.isfinite(g) and g * g >= _TINY):
        raise ValueError(f"conversion parameters overflow or underflow float64 with R_RF = {R_RF} ohm and R_IF = "
                         f"{R_IF} ohm (g = {g!r}, G_c = {Gc!r}; resolution R5.1-06)")
    Gc_db = 10.0 * math.log10(Gc)
    if abs(Gc_db) > GAIN_DB_MAX:
        raise ValueError(f"|G_c| = {abs(Gc_db):.6g} dB exceeds {GAIN_DB_MAX} dB (both models; re-review RR5.1-05)")

    # ---- per-target reconstruction (record section 4)
    ph, res, tol = reconstruct_target_phasors(r4)
    v = np.asarray(cr.output_voltage_phasor_v, dtype=complex)
    fin = np.isfinite(res)
    rec_ok = bool(np.all(res[fin] <= tol[fin]) and np.all(np.isnan(v[~fin])))
    V = np.asarray(cr.target_output_voltage_peak_v, dtype=float)
    L = np.asarray(r4.stage3.phase_lags_rad, dtype=float)
    Th = float(cr.total_insertion_phase_rad)
    e_v = np.asarray(cr.output_voltage_error_bound_v, dtype=float)
    av = np.abs(v)

    # ---- difference component (record (2.4), (2.7), (6.1))
    rot = complex(math.cos(th), -math.sin(th))
    d_env = g * rot * v
    d_v = d_env.real
    e_d = _SAFETY * g * ((1.0 + 8.0 * _EPS) * e_v + 16.0 * _EPS * av)
    beta = L + Th + th
    td_env = g * V * np.exp(-1j * beta)
    td_v = td_env.real

    # ---- sum component (record (2.5), (6.2), (6.3))
    sum_amp = rho * g * av
    e_A = _SAFETY * rho * g * ((1.0 + 8.0 * _EPS) * e_v + 16.0 * _EPS * av)
    t_sum_amp = rho * g * V
    f_tx = np.asarray(r4.stage3.tx_frequency_hz, dtype=float)
    f_echo = np.asarray(r4.echo_frequency_hz, dtype=float)
    t_sum_f = f_tx + f_echo
    phi = np.asarray(chain.transmitter.phase(t, **cfg3.generator_kwargs()), dtype=float)
    unc = np.asarray(r4.uncertain, dtype=bool)
    with np.errstate(invalid="ignore"):
        e_phi = 8.0 * _EPS * (np.abs(phi) + TWO_PI * f_hi * (np.abs(t) + T_rep + tau_max))
        est = 3.0 * e_phi
        defined = np.isfinite(t) & ~unc & (est <= m.sum_phase_tolerance_rad)
    psi = 2.0 * phi + th
    with np.errstate(invalid="ignore"):
        raw = psi - (L + Th)
        wrapped = np.remainder(raw + math.pi, TWO_PI) - math.pi
    t_sum_ph = np.where(defined, wrapped, np.nan)

    f_sum_max = float(w.f_max) + f_hi
    try:
        wf.sampling_guard(t, None, f_sum_max, total_output_strict)
        evaluated = True
        if total_output_strict:
            note = (f"evaluated: the instants resolve the sum term (Stage 1 largest-gap rule with f_max = "
                    f"{f_sum_max:.6g} Hz) or a single instant is evaluated analytically")
        else:
            note = ("UNGUARDED: total_output_strict=False; the instants may not resolve the sum term, values may "
                    "represent it as aliased samples")
    except ValueError as exc:
        evaluated = False
        note = (f"refused: the instants do not resolve the sum term (f_max = {f_sum_max:.6g} Hz; {exc}); sum_v and "
                f"total_v are NaN; the difference component and the sum amplitude/frequency remain available")
    with np.errstate(invalid="ignore"):
        s_val = rho * g * (v.real * np.cos(psi) - v.imag * np.sin(psi))          # Re{v~ e^{j psi}} (record 10, E1)
    ok_sum = defined & evaluated
    s_v = np.where(ok_sum, s_val, np.nan)
    e_s = _SAFETY * rho * g * ((1.0 + 8.0 * _EPS) * e_v + av * (2.0 * e_phi + 16.0 * _EPS))
    tot = np.where(ok_sum, d_v + s_v, np.nan)
    e_tot = e_d + e_s

    # ---- frequencies (record section 5)
    df = np.where(unc, np.nan, np.asarray(r4.stage3.frequency_offsets_hz, dtype=float))     # R5.1-05
    fD = np.zeros(df.shape, dtype=float)
    for i, sp in enumerate(cfg3.targets):
        echo = mv.MovingEcho(chain, sp.point_target(), c=c, delay_model=cfg3.delay_model)
        fD[i] = echo.doppler_shift(t)
    fD = np.where(np.isnan(df), np.nan, fD)
    dc = df == 0.0
    trans = _transitions(w, t, tau)

    # ---- powers (record section 3)
    tone = (g * V) ** 2 / (2.0 * R_IF)
    dc_p = np.where(dc, td_v * td_v / R_IF, np.nan)
    avg_p = np.where(dc, dc_p, np.where(np.isnan(df), np.nan, tone))
    sum_p = (rho * g * V) ** 2 / (2.0 * R_IF)
    inst = d_v * d_v / R_IF
    carrier = (d_v * d_v + 0.5 * sum_amp * sum_amp) / R_IF

    out = dict(
        t_s=t, target_rf_phasor_v=ph, reconstruction_residual_v=res, reconstruction_tolerance_v=tol,
        difference_v=d_v, difference_error_bound_v=e_d, target_difference_v=td_v, difference_envelope_v=d_env,
        target_difference_envelope_v=td_env, sum_amplitude_v=sum_amp, sum_amplitude_error_bound_v=e_A,
        target_sum_amplitude_v=t_sum_amp, target_sum_frequency_hz=t_sum_f, target_sum_phase_rad=t_sum_ph,
        sum_phase_error_estimate_rad=est, sum_phase_defined=defined, sum_v=s_v, sum_error_bound_v=e_s, total_v=tot,
        total_error_bound_v=e_tot, frequency_difference_hz=df, beat_frequency_hz=-df, doppler_frequency_hz=fD,
        observed_frequency_hz=np.abs(df), difference_is_dc=dc, in_transition=trans, rf_power_w=cr.target_output_power_w,
        target_difference_tone_power_w=tone, target_difference_dc_power_w=dc_p,
        target_difference_average_power_w=avg_p, target_sum_power_w=sum_p, difference_instantaneous_power_w=inst,
        carrier_averaged_power_w=carrier, uncertain=unc, domain_defined_all=r4.domain_defined_all,
        out_of_domain_any=r4.out_of_domain_any,
    )
    # R5.1-05: every value that depends on the Stage 4 phasor, amplitude or frequency is NaN (indicators False) at
    # `uncertain` instants, also when Stage 4 was run with exclude_uncertain=False (with the default, the Stage 4
    # inputs are already NaN there). Residual, tolerance, phase estimate, the copied masks and in_transition (a timing
    # label from t and tau only; uncertain instants lie at segment edges, re-review RR5.1-02) are kept as computed.
    if np.any(unc):
        keep = {"t_s", "reconstruction_residual_v", "reconstruction_tolerance_v", "sum_phase_error_estimate_rad",
                "uncertain", "domain_defined_all", "out_of_domain_any", "in_transition"}
        for k in out:
            if k in keep:
                continue
            x = np.asarray(out[k])
            out[k] = np.where(unc, False, x) if x.dtype == bool else np.where(unc, np.nan, x)
    out = {k: _ro(x) for k, x in out.items()}
    return MixerResult(
        config=m, stage4=r4, model=m.model, model_kind=m.model_kind, rf_impedance_ohm=R_RF, if_impedance_ohm=R_IF,
        lo_phase_rad=th, lo_amplitude_v=m.lo_amplitude_v, k_m_per_v=m.k_m_per_v, voltage_conversion=g,
        conversion_gain=Gc, conversion_gain_db=Gc_db, sum_to_difference_ratio=rho, reconstruction_ok=rec_ok,
        total_output_evaluated=evaluated, total_output_note=note, beat_sign_observable=False,
        domain_evaluated=dict(r4.domain_evaluated), provenance=pv.describe(), **out)
