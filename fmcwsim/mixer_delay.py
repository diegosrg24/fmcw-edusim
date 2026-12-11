"""Stage 5 — Mixer, increment 5.3: exact receiver-path and LO-path delays (constant, non-dispersive, lossless).
SYNTHETIC.

Record (derivation, numerics, API, predictions, tests): docs/reviews/5.3_delay_validation.md (sections 0-9
pre-registered, 9.1 amendments after the independent derivation review docs/reviews/5.3_derivation_review.md).

WHAT IT DOES. tau_rx delays the received wave from the antenna-port plane to the mixer RF input; tau_lo delays the
TX-derived LO from the TX phase reference to the mixer LO input. Both shift TIME ARGUMENTS (not only a phasor):
    v_RF,mix(t) = v_out,4(u),  u = t - tau_rx    (Stage 4 evaluated at u: retarded range, amplitude, aperture, masks)
    v_LO(t)     = A_LO cos(phi(t - tau_lo) + theta_LO)
With Delta(t) = psi_rx(t) - psi_lo(t) = phi(t - tau_lo) - phi(u)  (psi_D(t) = phi(t) - phi(t - D), record (2.4)):
    z_del(t) = z_0(u) e^{-j Delta(t)}           (difference envelope; z_0 = accepted 5.1 envelope at u, record (2.5))
    sum phase(t) = 5.1 sum phase(u) + Delta(t)  (record (2.6))
    Phi_i(t) = psi_rx(t) + psi_i(t - tau_rx) - psi_lo(t) - arg Gamma_i + Theta + theta_LO          (record (2.7))
    Delta f_del,i(t) = Delta f_3,i(u) + [off_rx(t) - off_lo(t)],  off_D = f(t) - f(t - D)          (record (2.15))
Stationary target in one linear segment: f_b = -S D_i, D_i = tau_i + tau_rx - tau_lo (record (2.9)-(2.10)). The
zero-delay formula f_TX(t) - f_echo(t) is NOT reused when delays are non-zero. tau_rx = tau_lo = delta: the output at
t is the zero-delay output at t - delta (record (3.1)); only D_i is observable from the beat (calibration ambiguity,
record 3.2).

NUMERICS (record section 4). psi_D is formed in repetition-local time (the arithmetic of the accepted Stage 3
MovingEcho.delay_phase with tau = D, including the SFCW 'coherent' term), never by subtracting absolute phases. The
RF-path lag uses the configured tau_rx, not t - fl(t - tau_rx): the rounded RF instant u_hat = fl(t - tau_rx) only
enters through slowly varying lags (record 4.2; the rejected alternative injects a carrier-scale error). Every value
is NaN at uncertain instants (Stage 4 mask at u_hat plus the delay boundary terms of record 4.3, present only for
non-zero delays); in_transition is kept as computed (5.1 RR5.1-02). Zero delays reproduce the accepted 5.1 / 5.2
outputs bit for bit.

WHAT IT IS NOT. No I/Q differential delay, no dispersive or lossy delay line, no delay estimation or calibration, no
leakage/feedthrough (5.4), no noise (5.5), no IF filter (the sum component is kept), no ADC, no DSP. Assumption M1:
the accepted receive chain is memoryless (constant gain and phase), so a delay commutes with it; a frequency-
selective chain is not covered.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np

from . import iq as iqm
from . import mixer as mx
from . import provenance as pv
from . import stage3 as s3
from . import stage4 as s4
from . import waveform as wf

_EPS = float(np.finfo(float).eps)
_SAFETY = mx._SAFETY
TWO_PI = 2.0 * math.pi
DELAY_MAX_S = 1.0                     # declared numerical threshold for tau_rx, tau_lo (record 4.5)

REFERENCE_PLANES = {
    "rx_delay": "antenna-port plane (Stage 4 receive antenna port) -> mixer RF input",
    "lo_delay": "TX phase reference (Stage 2 transmitter phase) -> mixer LO input",
    "t_s": "mixer instants (TX-referenced time axis)",
    "rf_instant_s": "antenna-port instant u_hat = fl(t - tau_rx) at which Stage 4 is evaluated",
}
NEW_UNITS = {
    "rf_instant_s": "s (u_hat = fl(t - tau_rx))", "rf_instant_rounding_s": "s (r = (t - tau_rx) - u_hat, exact)",
    "hardware_phase_rad": "rad (Delta = psi_rx - psi_lo, not wrapped)",
    "hardware_phase_error_bound_rad": "rad (absolute, numerical)",
    "differential_delay_s": "s (D_i = tau_i(u_hat) + tau_rx - tau_lo, per target)",
    "frequency_difference_hz": "Hz (signed, f_LO(t) - f_RF,i(t) = f(t - tau_lo) - f_echo,i(u))",
    "beat_frequency_hz": "Hz (signed, f_RF,i(t) - f_LO(t), complex convention)",
    "target_sum_frequency_hz": "Hz (f_echo,i(u) + f(t - tau_lo))",
    "in_transition": "bool (t - tau_lo and u - tau_i(u) in different segments)",
    "sum_phase_error_estimate_rad": "rad (estimate: 5.1 (6.2) at u_hat + e_psi,rx + e_psi,lo + 4 pi |r| f_hi, record 4.4)",
    "difference_error_bound_v": "V (5.1 bound at u_hat + e_r + g sum V (e_psi + 4 eps(|Delta| + 1)), record (4.5); 5.1 bound for zero delays)",
}
NEW_KINDS = {
    "rf_instant_s": "descriptor", "rf_instant_rounding_s": "descriptor", "hardware_phase_rad": "descriptor",
    "hardware_phase_error_bound_rad": "bound", "differential_delay_s": "descriptor",
}
_KINDS = {k: v for k, v in mx.KINDS.items() if k not in ("target_rf_phasor_v", "reconstruction_residual_v",
                                                           "reconstruction_tolerance_v")}
_KINDS.update(NEW_KINDS)
_UNITS = dict(mx.UNITS)
_UNITS.update(NEW_UNITS)
CONVENTIONS = dict(mx.CONVENTIONS)
CONVENTIONS.update({
    "rf": ("v_RF,mix(t) = v_out,4(t - tau_rx): Stage 4 at u_hat = fl(t - tau_rx) (retarded amplitude, range, "
           "aperture, masks); memoryless chain assumed (M1)"),
    "lo": "v_LO(t) = A_LO cos(phi_TX(t - tau_lo) + theta_LO): coherent TX-derived LO delayed by tau_lo",
    "delays": ("constant, non-negative, non-dispersive, lossless; tau_rx, tau_lo <= DELAY_MAX_S; zero default; "
               "no I/Q differential delay"),
    "observability": ("beat f_b = -S D_i (stationary, one linear segment), D_i = tau_i + tau_rx - tau_lo; a common "
                      "delay translates the record (output(t) = output_0(t - delta)) and is invisible in the beat; "
                      "target delay and hardware delay are not separable without calibration"),
    "beat_sign": ("Delta f_del = f(t - tau_lo) - f_echo(u); f_b = -Delta f_del is the frequency of echo x conj(LO); "
                  "a single real channel observes |Delta f_del| only"),
    "scope_exclusions": ("no filter, IF gain, sampling, FFT, estimation, detection, noise, SNR, leakage, I/Q "
                         "differential delay, dispersive delay, delay calibration"),
})
SCOPE = ("ideal real mixer with exact receiver-path and LO-path delays (constant, non-dispersive), single real channel, "
         "coherent TX-derived LO: difference AND sum components, NOT filtered (no low-pass, no IF gain), no sampling, no "
         "FFT, no estimation or detection, no noise or SNR, no leakage; difference_envelope_v is a representation")
VALIDITY_NOTE = ("masks: Stage 4 at u_hat plus the delay boundary terms (record 4.3); out_of_domain_any = False is not "
                 "a validity certificate; numerical bounds concern the selected models only; delays are EXAMPLE "
                 "values, the laboratory delays are UNKNOWN")


def _delay_value(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number (got {type(x).__name__})")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite (got {v})")
    if not 0.0 <= v <= DELAY_MAX_S:
        raise ValueError(f"{name} must be in [0, {DELAY_MAX_S}] s (got {v})")
    return v + 0.0                                                     # -0.0 -> 0.0


@dataclass(frozen=True)
class DelayConfig:
    """Constant receiver-path delay rx_delay_s (antenna port -> mixer RF input) and LO-path delay lo_delay_s (TX
    phase reference -> mixer LO input) [s], each in [0, DELAY_MAX_S]. Zero default (= increment 5.1)."""
    rx_delay_s: float = 0.0
    lo_delay_s: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "rx_delay_s", _delay_value(self.rx_delay_s, "rx_delay_s"))
        object.__setattr__(self, "lo_delay_s", _delay_value(self.lo_delay_s, "lo_delay_s"))

    @property
    def hardware_differential_delay_s(self) -> float:
        """tau_rx - tau_lo [s]: the hardware part of every D_i."""
        return self.rx_delay_s - self.lo_delay_s

    @property
    def common_delay_s(self) -> float:
        """min(tau_rx, tau_lo) [s]: the record-time translation (record 3.2)."""
        return min(self.rx_delay_s, self.lo_delay_s)


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


# ============================================================================ local-time helpers
def _labels(w, t):
    """(n, x, k) of the instants t: repetition index, repetition-local time, SFCW step (None otherwise); as
    MovingEcho._labels."""
    if isinstance(w, wf.CWWaveform):
        return np.zeros(t.shape, np.int64), np.where(np.isfinite(t), 0.0, np.nan), None
    if isinstance(w, wf.SteppedFrequencyWaveform):
        n, u, k = w.segment(t)
        return n, k * w.T_step + u, k
    n, x, _ = w.segment(t)
    return n, x, None


def _boundary_distance(w, y):
    """Distance of local times y to the nearest segment boundary (periodic), as moving_scene._boundary_distance."""
    if isinstance(w, wf.SteppedFrequencyWaveform):
        P = float(w.T_step)
        return np.abs(np.mod(y + 0.5 * P, P) - 0.5 * P)
    P, Tc = float(w.T_rep), float(w.cfg.Tc)
    d0 = np.abs(np.mod(y + 0.5 * P, P) - 0.5 * P)
    d1 = np.abs(np.mod(y - Tc + 0.5 * P, P) - 0.5 * P)
    return np.minimum(d0, d1)


def _slope(w, y, fin):
    """Chirp slope df/dt [Hz/s] at local times y (+S ramp, -S triangle down-ramp, 0 sawtooth idle)."""
    S = w.cfg.B / w.cfg.Tc
    other = -S if w.cfg.waveform == "triangle" else 0.0
    seg = w.segment(np.where(fin, y, 0.0))[2]
    return np.where(seg == 0, S, other)


@dataclass(frozen=True)
class FixedDelayPhase:
    """psi_D(t) = phi(t) - phi(t - D) [rad] for a constant delay D, formed in repetition-local time (record (4.1)), with
    its numerical bound (4.4), the frequency offset off_D = f(t) - f(t - D) [Hz] and the boundary mask of t and
    t - D. SYNTHETIC."""
    delay_s: float
    t_s: np.ndarray
    local_time_s: np.ndarray
    psi_rad: np.ndarray
    error_bound_rad: np.ndarray
    frequency_offset_hz: np.ndarray
    uncertain: np.ndarray
    label: str = "SYNTHETIC"


def _psi(cfg3, chain, D, t, n, x, k):
    """(psi_D, off_D, e_psi) at instants t with labels (n, x, k); exact zeros for D == 0 (record 4.1, 4.4)."""
    if D == 0.0:
        z = np.where(np.isfinite(t), 0.0, np.nan)
        return z, z.copy(), z.copy()                                    # bound NaN at non-finite t (R5.3C-03)
    w = cfg3.waveform
    T = chain.transmitter
    kw = cfg3.generator_kwargs()
    fin = np.isfinite(t)
    # phi0 and theta_TX cancel in the lag but each phase is rounded at their scale first (Stage 3 'off0',
    # moving_scene.py; record section 10.6 amendment of (4.4), R5.3C-01)
    off0 = 4.0 * _EPS * (abs(wf._phi0(kw.get("phi0", 0.0))) + abs(float(T.cfg.phase_rad)))
    with np.errstate(invalid="ignore"):
        xd = x - D
        psi = np.asarray(T.phase(x, **kw), dtype=float) - np.asarray(T.phase(xd, **kw), dtype=float)
        off = np.asarray(T.inst_frequency(x), dtype=float) - np.asarray(T.inst_frequency(xd), dtype=float)
        at = np.abs(t)
        fmax = float(w.f_max)
        if isinstance(w, wf.CWWaveform):
            e = 4.0 * _EPS * TWO_PI * fmax * D + TWO_PI * fmax * 2.0 * _EPS * D + off0
            return psi, off, np.where(fin, e, np.nan)
        T_rep = float(w.T_rep)
        e = (16.0 * _EPS * TWO_PI * fmax * (T_rep + D) + TWO_PI * np.abs(off) * 2.0 * _EPS * at
             + TWO_PI * fmax * 2.0 * _EPS * D + off0)
        if isinstance(w, wf.SteppedFrequencyWaveform):
            kd = w.segment(np.where(fin, xd, 0.0))[2]
            if kw.get("model") == "coherent":
                psi = psi + TWO_PI * ((k - kd) * w.df * (n * w.T_rep))
                e = e + np.where(k != kd, 8.0 * _EPS * TWO_PI * float(w.bandwidth) * at, 0.0)
        else:
            ds = np.abs(_slope(w, x, fin) - _slope(w, xd, fin))
            E = _EPS * np.maximum(at, T_rep)
            e = e + TWO_PI * ds * (E * 2.0 * _EPS * at + 0.5 * E * E)
    return psi, off, np.where(fin, e, np.nan)


def _margin(t, T_rep, Dmax):
    with np.errstate(invalid="ignore"):
        return 2.0 * (16.0 * _EPS * np.maximum(np.abs(t), T_rep + Dmax) + _EPS * np.abs(t))


def fixed_delay_phase(stage3_config, delay_s, t) -> FixedDelayPhase:
    """psi_D(t) of the Stage 3 configuration's transmitter for a constant delay D (record (4.1), bound (4.4))."""
    if not isinstance(stage3_config, s3.Stage3Config):
        raise TypeError("stage3_config must be a stage3.Stage3Config")
    D = _delay_value(delay_s, "delay_s")
    wf.sampling_guard(t, None, 1.0, False)                             # Stage 1 time rule T1
    t = np.asarray(t, dtype=float)
    w = stage3_config.waveform
    chain = stage3_config.build_chain()
    n, x, k = _labels(w, t)
    psi, off, e = _psi(stage3_config, chain, D, t, n, x, k)
    if isinstance(w, wf.CWWaveform):
        unc = np.zeros(t.shape, dtype=bool)
    else:
        m = _margin(t, float(w.T_rep), D)
        with np.errstate(invalid="ignore"):
            unc = ((_boundary_distance(w, x) <= m) | (_boundary_distance(w, x - D) <= m + 8.0 * _EPS * D)) \
                & np.isfinite(t)
    return FixedDelayPhase(delay_s=D, t_s=_ro(t), local_time_s=_ro(x), psi_rad=_ro(psi), error_bound_rad=_ro(e),
                           frequency_offset_hz=_ro(off), uncertain=_ro(unc))


def rf_instant(t, rx_delay_s):
    """(u_hat, r): u_hat = fl(t - tau_rx) and the exact residual r = (t - tau_rx) - u_hat (TwoSum, Knuth)."""
    tau = _delay_value(rx_delay_s, "rx_delay_s")
    wf.sampling_guard(t, None, 1.0, False)                             # Stage 1 time rule T1 (R5.3C-02)
    t = np.asarray(t, dtype=float)
    with np.errstate(invalid="ignore"):
        s = t - tau
        bb = s - t
        r = (t - (s - bb)) + (-tau - bb)
    return s, np.where(np.isfinite(t), r, np.nan)


# ============================================================================ delayed real mixer
@dataclass(frozen=True)
class DelayedMixerResult:
    """Ideal real mixer with receiver-path and LO-path delays (increment 5.3) at the mixer instants t_s. Scene arrays
    shape(t); per-target arrays (N,) + shape(t). Field names and meanings follow `mixer.MixerResult` except where
    `units` states the delayed definition. `zero_delay_reference` is the accepted 5.1 result at u_hat; `stage4` is the
    Stage 4 result at u_hat. Every number is SYNTHETIC."""
    config: mx.MixerConfig
    delays: DelayConfig
    stage4: s4.Stage4Result
    zero_delay_reference: mx.MixerResult
    t_s: np.ndarray
    rf_instant_s: np.ndarray
    rf_instant_rounding_s: np.ndarray
    rx_delay_s: float
    lo_delay_s: float
    record_time_shift_s: float
    hardware_differential_delay_s: float
    model: str
    model_kind: str
    rf_impedance_ohm: float
    if_impedance_ohm: float
    lo_phase_rad: float
    voltage_conversion: float
    conversion_gain: float
    conversion_gain_db: float
    sum_to_difference_ratio: float
    hardware_phase_rad: np.ndarray
    hardware_phase_error_bound_rad: np.ndarray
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
    differential_delay_s: np.ndarray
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
    kinds: dict = field(default_factory=lambda: dict(_KINDS))
    units: dict = field(default_factory=lambda: dict(_UNITS))
    conventions: dict = field(default_factory=lambda: dict(CONVENTIONS))
    reference_planes: dict = field(default_factory=lambda: dict(REFERENCE_PLANES))
    validity_note: str = VALIDITY_NOTE
    provenance: dict = field(default_factory=dict)
    label: str = "SYNTHETIC"
    scope: str = SCOPE


@dataclass(frozen=True)
class _Core:
    """Mixer-independent part: Stage 4 at u_hat, hardware lags at t, delayed masks and transition labels."""
    t: np.ndarray
    u: np.ndarray
    r: np.ndarray
    r4: s4.Stage4Result
    delta: np.ndarray
    e_hw: np.ndarray
    e_rx: np.ndarray
    e_lo: np.ndarray
    bracket: np.ndarray
    unc: np.ndarray
    trans: np.ndarray
    e_r_rel: np.ndarray
    f_hi: float


def _check(stage4_config, delays):
    if not isinstance(stage4_config, s4.Stage4Config):
        raise TypeError("stage4_config must be a stage4.Stage4Config")
    if not isinstance(delays, DelayConfig):
        raise TypeError("delays must be a DelayConfig")


def _core(stage4_config, t, delays, exclude_uncertain) -> _Core:
    wf.sampling_guard(t, None, 1.0, False)                             # Stage 1 time rule T1
    t = np.asarray(t, dtype=float)
    rx, lo = delays.rx_delay_s, delays.lo_delay_s
    u, r = rf_instant(t, rx)
    r4 = s4.simulate(stage4_config, u, exclude_uncertain=exclude_uncertain)
    cfg3 = stage4_config.stage3
    w = cfg3.waveform
    chain = cfg3.build_chain()
    fin = np.isfinite(t)
    n, x, k = _labels(w, t)
    psi_rx, off_rx, e_rx = _psi(cfg3, chain, rx, t, n, x, k)
    psi_lo, off_lo, e_lo = _psi(cfg3, chain, lo, t, n, x, k)
    with np.errstate(invalid="ignore"):
        delta = psi_rx - psi_lo
        bracket = off_rx - off_lo                                       # formed first (record A13)
    tau = np.asarray(r4.stage3.delays_s, dtype=float)
    N = tau.shape[0]
    c = float(cfg3.c)

    # ---- uncertainty mask (record 4.3; delay terms only for non-zero delays)
    unc = np.asarray(r4.uncertain, dtype=bool).copy()
    if not isinstance(w, wf.CWWaveform) and (rx > 0.0 or lo > 0.0):
        tau_max = float(np.nanmax(tau)) if N and np.any(np.isfinite(tau)) else 0.0
        m = _margin(t, float(w.T_rep), max(rx, lo) + tau_max)
        with np.errstate(invalid="ignore"):
            near = _boundary_distance(w, x) <= m
            if rx > 0.0:
                near |= _boundary_distance(w, x - rx) <= m + 8.0 * _EPS * rx
                for i in range(N):                                      # defensive redundancy (record A8)
                    near |= _boundary_distance(w, x - (rx + tau[i])) <= m + 8.0 * _EPS * (rx + tau[i])
            if lo > 0.0:
                near |= _boundary_distance(w, x - lo) <= m + 8.0 * _EPS * lo
        unc |= near & fin

    # ---- transition labels: segment(t - tau_lo) != segment(u - tau_i(u)) in local time (record 3.3)
    trans = np.zeros(tau.shape, dtype=bool)
    if not isinstance(w, wf.CWWaveform) and N:
        if lo == 0.0:                                                   # labels of t itself (as 5.1)
            na = np.zeros(t.shape, np.int64)
            sa = w.segment(t)[2]
        else:
            xa = np.where(fin, x - lo, 0.0)
            seg = w.segment(xa)
            na, sa = seg[0], seg[2]
        for i in range(N):
            ok = fin & np.isfinite(tau[i])
            xb = np.where(ok, x - np.where(ok, rx + tau[i], 0.0), 0.0)
            segb = w.segment(xb)
            trans[i] = ok & ((segb[0] != na) | (segb[2] != sa))

    # ---- relative amplitude-rate factor of the rounded RF instant (record (4.5a), A5)
    f_echo = np.asarray(r4.echo_frequency_hz, dtype=float)
    df3 = np.asarray(r4.stage3.frequency_offsets_hz, dtype=float)
    S_max = abs(float(w.cfg.B / w.cfg.Tc)) if isinstance(w, wf.LinearFMWaveform) else 0.0
    rel = np.zeros(tau.shape)
    for i, sp in enumerate(cfg3.targets):
        v = abs(float(sp.velocity_mps))
        dtau = 2.0 * v / (c - v)
        with np.errstate(invalid="ignore", divide="ignore"):
            R = 0.5 * c * tau[i]
            rate = TWO_PI * np.abs(df3[i]) + np.where(R > 0.0, 2.0 * v / R, 0.0) \
                + np.where(f_echo[i] > 0.0, S_max * (1.0 + dtau) / f_echo[i], 0.0)
        rel[i] = rate
    f_hi = float(w.f_max)
    for sp in cfg3.targets:
        v = abs(float(sp.velocity_mps))
        f_hi = max(f_hi, float(w.f_max) * ((c + v) / (c - v)))
    e_hw = e_rx + e_lo
    return _Core(t=t, u=u, r=r, r4=r4, delta=delta, e_hw=e_hw, e_rx=e_rx, e_lo=e_lo, bracket=bracket, unc=unc,
                 trans=trans, e_r_rel=rel, f_hi=f_hi)


def _wrap(x):
    return np.remainder(x + math.pi, TWO_PI) - math.pi


def _apply(core: _Core, m: mx.MixerConfig, delays: DelayConfig, total_output_strict: bool) -> DelayedMixerResult:
    r4 = core.r4
    r51 = mx.mix_real(r4, m, total_output_strict=total_output_strict)
    g, rho, R_IF = r51.voltage_conversion, r51.sum_to_difference_ratio, r51.if_impedance_ohm
    t, delta, unc = core.t, core.delta, core.unc
    zero = delta == 0.0
    with np.errstate(invalid="ignore"):
        rot = np.cos(delta) - 1j * np.sin(delta)                        # e^{-j Delta}

    # ---- difference component (record (2.5), (4.5))
    d_env51 = np.asarray(r51.difference_envelope_v)
    td_env51 = np.asarray(r51.target_difference_envelope_v)
    d_env = np.where(zero, d_env51, d_env51 * rot)
    td_env = np.where(zero, td_env51, td_env51 * rot)
    d_v = d_env.real
    td_v = td_env.real
    V = np.asarray(r4.chain_result.target_output_voltage_peak_v, dtype=float)
    sumV = np.sum(V, axis=0) if V.shape[0] else np.zeros(t.shape)
    absr = np.abs(core.r)
    e_r = g * (np.sum(V * core.e_r_rel, axis=0) if V.shape[0] else np.zeros(t.shape)) * absr
    if delays.rx_delay_s == 0.0 and delays.lo_delay_s == 0.0:
        e_d = np.asarray(r51.difference_error_bound_v)                  # no rotation, no rounding: 5.1 bound (R5.3C-03)
    else:
        with np.errstate(invalid="ignore"):
            e_d = _SAFETY * (np.asarray(r51.difference_error_bound_v) + e_r
                             + g * sumV * (core.e_hw + 4.0 * _EPS * (np.abs(delta) + 1.0)))

    # ---- sum component (record (2.6), 4.4 with A4)
    v = np.asarray(r4.chain_result.output_voltage_phasor_v, dtype=complex)
    av = np.abs(v)
    cfg3 = r4.config.stage3
    chain = cfg3.build_chain()
    with np.errstate(invalid="ignore"):
        est = np.asarray(r51.sum_phase_error_estimate_rad) + core.e_hw + 4.0 * math.pi * absr * core.f_hi
        defined = np.asarray(r51.sum_phase_defined, dtype=bool) & (est <= m.sum_phase_tolerance_rad) & ~unc
    tsp51 = np.asarray(r51.target_sum_phase_rad)
    with np.errstate(invalid="ignore"):
        tsp = np.where(zero, tsp51, _wrap(tsp51 + delta))
    tsp = np.where(defined, tsp, np.nan)
    ok_sum = defined & bool(r51.total_output_evaluated)
    if np.any(ok_sum & ~zero):
        phi = np.asarray(chain.transmitter.phase(core.u, **cfg3.generator_kwargs()), dtype=float)
        with np.errstate(invalid="ignore"):
            psi = 2.0 * phi + m.lo_phase_rad + delta
            s_new = rho * g * (v.real * np.cos(psi) - v.imag * np.sin(psi))
    else:
        s_new = np.full(t.shape, np.nan)
    s_v = np.where(ok_sum, np.where(zero, np.asarray(r51.sum_v), s_new), np.nan)
    with np.errstate(invalid="ignore"):
        e_s = np.asarray(r51.sum_error_bound_v) + _SAFETY * rho * g * av * (
            core.e_hw + 4.0 * math.pi * absr * core.f_hi)
    tot = np.where(ok_sum, d_v + s_v, np.nan)
    e_tot = e_d + e_s

    # ---- frequencies (record (2.12)-(2.16))
    with np.errstate(invalid="ignore"):
        df = np.asarray(r51.frequency_difference_hz) + core.bracket
        t_sum_f = np.asarray(r51.target_sum_frequency_hz) + core.bracket
        dd = np.asarray(r4.stage3.delays_s, dtype=float) + (delays.rx_delay_s - delays.lo_delay_s)
    fD = np.asarray(r51.doppler_frequency_hz)
    dc = df == 0.0

    # ---- powers (5.1 formulas with V(u_hat) and the delayed DC decision)
    tone = np.asarray(r51.target_difference_tone_power_w)
    dc_p = np.where(dc, td_v * td_v / R_IF, np.nan)
    avg_p = np.where(dc, dc_p, np.where(np.isnan(df), np.nan, tone))
    sum_amp = np.asarray(r51.sum_amplitude_v)
    sab = np.asarray(r51.sum_amplitude_error_bound_v)
    if delays.rx_delay_s != 0.0:                                        # rounded RF instant (R5.3C-05)
        with np.errstate(invalid="ignore"):
            sab = sab + _SAFETY * rho * e_r
    inst = d_v * d_v / R_IF
    carrier = (d_v * d_v + 0.5 * sum_amp * sum_amp) / R_IF

    out = dict(
        t_s=t, rf_instant_s=core.u, rf_instant_rounding_s=core.r, hardware_phase_rad=delta,
        hardware_phase_error_bound_rad=core.e_hw, difference_v=d_v, difference_error_bound_v=e_d,
        target_difference_v=td_v, difference_envelope_v=d_env, target_difference_envelope_v=td_env,
        sum_amplitude_v=sum_amp, sum_amplitude_error_bound_v=sab,
        target_sum_amplitude_v=r51.target_sum_amplitude_v, target_sum_frequency_hz=t_sum_f, target_sum_phase_rad=tsp,
        sum_phase_error_estimate_rad=est, sum_phase_defined=defined, sum_v=s_v, sum_error_bound_v=e_s, total_v=tot,
        total_error_bound_v=e_tot, frequency_difference_hz=df, beat_frequency_hz=-df, doppler_frequency_hz=fD,
        observed_frequency_hz=np.abs(df), difference_is_dc=dc, differential_delay_s=dd, in_transition=core.trans,
        rf_power_w=r51.rf_power_w, target_difference_tone_power_w=tone, target_difference_dc_power_w=dc_p,
        target_difference_average_power_w=avg_p, target_sum_power_w=r51.target_sum_power_w,
        difference_instantaneous_power_w=inst, carrier_averaged_power_w=carrier, uncertain=unc,
        domain_defined_all=r51.domain_defined_all, out_of_domain_any=r51.out_of_domain_any,
    )
    # R5.1-05 inherited (record 4.3, A7): NaN / False at uncertain instants; in_transition, masks and the instants kept
    if np.any(unc):
        keep = {"t_s", "rf_instant_s", "rf_instant_rounding_s", "sum_phase_error_estimate_rad", "uncertain",
                "domain_defined_all", "out_of_domain_any", "in_transition"}
        for key in out:
            if key in keep:
                continue
            a = np.asarray(out[key])
            out[key] = np.where(unc, False, a) if a.dtype == bool else np.where(unc, np.nan, a)
    out = {key: _ro(a) for key, a in out.items()}
    return DelayedMixerResult(
        config=m, delays=delays, stage4=r4, zero_delay_reference=r51, rx_delay_s=delays.rx_delay_s,
        lo_delay_s=delays.lo_delay_s, record_time_shift_s=delays.common_delay_s,
        hardware_differential_delay_s=delays.hardware_differential_delay_s, model=m.model, model_kind=m.model_kind,
        rf_impedance_ohm=r51.rf_impedance_ohm, if_impedance_ohm=R_IF, lo_phase_rad=m.lo_phase_rad,
        voltage_conversion=g, conversion_gain=r51.conversion_gain, conversion_gain_db=r51.conversion_gain_db,
        sum_to_difference_ratio=rho, total_output_evaluated=r51.total_output_evaluated,
        total_output_note=r51.total_output_note, beat_sign_observable=False,
        domain_evaluated=dict(r51.domain_evaluated), provenance=pv.describe(), **out)


def mix_real_delayed(stage4_config, t, mixer, delays, *, exclude_uncertain: bool = True,
                     total_output_strict: bool = True) -> DelayedMixerResult:
    """Ideal real mixer with receiver-path and LO-path delays (record 5.3, sections 2-5). Stage 4 is evaluated here at
    u_hat = fl(t - tau_rx) through its public API; t are the mixer instants."""
    _check(stage4_config, delays)
    if not isinstance(mixer, mx.MixerConfig):
        raise TypeError("mixer must be a mixer.MixerConfig")
    core = _core(stage4_config, t, delays, exclude_uncertain)
    return _apply(core, mixer, delays, total_output_strict)


# ============================================================================ delayed quadrature mixer
@dataclass(frozen=True)
class DelayedIQResult:
    """Quadrature mixer (increment 5.2 conventions) with receiver-path and LO-path delays (both LO branches share
    tau_lo). Field names follow `iq.IQResult`; the branches are `DelayedMixerResult` objects. SYNTHETIC."""
    config: iqm.IQConfig
    mixer: mx.MixerConfig
    delays: DelayConfig
    stage4: s4.Stage4Result
    i_branch: DelayedMixerResult
    q_branch_reference: DelayedMixerResult
    rx_delay_s: float
    lo_delay_s: float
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
    total_output_evaluated: bool
    total_output_note: str
    dc_component_v: complex
    dc_offset_i_power_w: float
    dc_offset_q_power_w: float
    t_s: np.ndarray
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
    complex_difference_v: np.ndarray
    complex_difference_error_bound_v: np.ndarray
    ideal_complex_difference_v: np.ndarray
    desired_component_v: np.ndarray
    image_component_v: np.ndarray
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
    uncertain: np.ndarray
    domain_defined_all: np.ndarray
    out_of_domain_any: np.ndarray
    in_transition: np.ndarray
    difference_is_dc: np.ndarray
    domain_evaluated: dict
    kinds: dict = field(default_factory=lambda: dict(iqm.KINDS))
    units: dict = field(default_factory=lambda: dict(iqm.UNITS))
    conventions: dict = field(default_factory=lambda: dict(iqm.CONVENTIONS))
    reference_planes: dict = field(default_factory=lambda: dict(REFERENCE_PLANES))
    validity_note: str = VALIDITY_NOTE
    provenance: dict = field(default_factory=dict)
    label: str = "SYNTHETIC"
    scope: str = ("ideal and imbalanced quadrature (two real branches, 5.2 conventions) with exact receiver-path and "
                  "LO-path delays (shared tau_lo, no I/Q differential delay): difference AND sum components of both "
                  "branches, NOT filtered, no sampling, no FFT, no estimation, no noise, no leakage")


def mix_iq_delayed(stage4_config, t, mixer, iq, delays, *, exclude_uncertain: bool = True,
                   total_output_strict: bool = True) -> DelayedIQResult:
    """The 5.2 quadrature combination (iq.mix_iq, record 5.2 sections 2-5, applied unchanged) of two delayed 5.3
    branches: I with theta_LO, Q with theta_LO + pi/2 + phi_e, both LO paths delayed by tau_lo."""
    _check(stage4_config, delays)
    if not isinstance(mixer, mx.MixerConfig):
        raise TypeError("mixer must be a mixer.MixerConfig")
    if not isinstance(iq, iqm.IQConfig):
        raise TypeError("iq must be an IQConfig")
    core = _core(stage4_config, t, delays, exclude_uncertain)
    e, p = iq.gain_error, iq.phase_error_rad
    gam, kap = iq.dc_offset_i_v, iq.dc_offset_q_v
    k = 1.0 + e
    ri = _apply(core, mixer, delays, total_output_strict)
    th_q = math.remainder(mixer.lo_phase_rad + math.pi / 2 + p, TWO_PI)
    rq = _apply(core, dataclasses.replace(mixer, lo_phase_rad=th_q), delays, total_output_strict)
    # ---- from here: the accepted 5.2 combination (iq.mix_iq), unchanged. This block is a COPY of iq.mix_iq and must
    # follow any future change of iq.py (R5.3C-08); T1 compares it with mix_iq at zero delays.
    g, rho, R_IF = ri.voltage_conversion, ri.sum_to_difference_ratio, ri.if_impedance_ohm
    dth = 4.0 * iqm._EPS * (abs(mixer.lo_phase_rad) + abs(p) + TWO_PI)
    av = np.abs(np.asarray(core.r4.chain_result.output_voltage_phasor_v, dtype=complex))
    unc = np.asarray(ri.uncertain, dtype=bool)
    S = iqm._SAFETY
    i_d = np.asarray(ri.difference_v)
    q_d = k * np.asarray(rq.difference_v)
    e_id = np.asarray(ri.difference_error_bound_v)
    e_qd = S * (k * (np.asarray(rq.difference_error_bound_v) + g * av * dth) + 2.0 * _EPS * np.abs(q_d))
    i_s = np.asarray(ri.sum_v)
    q_s = k * np.asarray(rq.sum_v)
    e_is = np.asarray(ri.sum_error_bound_v)
    e_qs = S * (k * (np.asarray(rq.sum_error_bound_v) + rho * g * av * dth) + 2.0 * _EPS * np.abs(q_s))
    i_t = np.asarray(ri.total_v) + gam
    q_t = k * np.asarray(rq.total_v) + kap
    e_it = S * (np.asarray(ri.total_error_bound_v) + _EPS * np.abs(i_t))
    e_qt = S * (k * (np.asarray(rq.total_error_bound_v) + (1.0 + rho) * g * av * dth) + 2.0 * _EPS * np.abs(q_t))
    a, b = iqm._coefficients(e, p)
    c = complex(gam, kap)
    z = np.empty(i_d.shape, dtype=complex)
    z.real = i_d + gam
    z.imag = q_d + kap
    e_z = e_id + e_qd + 2.0 * _EPS * (np.abs(i_d) + abs(gam) + np.abs(q_d) + abs(kap))
    z0 = np.asarray(ri.difference_envelope_v)
    tz0 = np.asarray(ri.target_difference_envelope_v)
    des = a * z0
    img = b * np.conj(z0)
    e_des = S * (1.0 + 4.0 * _EPS) * abs(a) * (e_id + 4.0 * _EPS * np.abs(z0))
    e_img = S * (1.0 + 4.0 * _EPS) * abs(b) * (e_id + 4.0 * _EPS * np.abs(z0))
    t_des = a * tz0
    t_img = b * np.conj(tz0)
    ir = iqm.image_ratio(e, p)
    q_est = np.asarray(rq.sum_phase_error_estimate_rad) + dth
    with np.errstate(invalid="ignore"):
        q_def = np.asarray(rq.sum_phase_defined, dtype=bool) & (q_est <= mixer.sum_phase_tolerance_rad)
    q_ph = np.where(q_def, np.asarray(rq.target_sum_phase_rad), np.nan)
    q_s = np.where(q_def, q_s, np.nan)
    q_t = np.where(q_def, q_t, np.nan)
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
    if np.any(unc):
        keep = {"t_s", "uncertain", "domain_defined_all", "out_of_domain_any", "in_transition",
                "i_sum_phase_error_estimate_rad", "q_sum_phase_error_estimate_rad"}
        for key in out:
            if key in keep:
                continue
            x = np.asarray(out[key])
            out[key] = np.where(unc, False, x) if x.dtype == bool else np.where(unc, np.nan, x)
    out = {key: _ro(x) for key, x in out.items()}
    return DelayedIQResult(
        config=iq, mixer=mixer, delays=delays, stage4=core.r4, i_branch=ri, q_branch_reference=rq,
        rx_delay_s=delays.rx_delay_s, lo_delay_s=delays.lo_delay_s, gain_error=e, gain_mismatch_db=iq.gain_mismatch_db,
        phase_error_rad=p, q_lo_phase_rad=th_q, dc_offset_i_v=gam, dc_offset_q_v=kap, voltage_conversion=g,
        if_impedance_ohm=R_IF, coefficient_a=a, coefficient_b=b, coefficient_c_v=c,
        image_to_signal_ratio=ir.image_to_signal_ratio, image_to_signal_ratio_db=ir.image_to_signal_ratio_db,
        image_rejection_ratio_db=ir.image_rejection_ratio_db, image_free=ir.image_free,
        beat_sign_status=(iqm.STATUS_IDEAL if ir.image_free else iqm.STATUS_IMBALANCED)
        + (iqm.STATUS_DC_NOTE if c != 0 else ""),
        total_output_evaluated=bool(ri.total_output_evaluated and rq.total_output_evaluated),
        total_output_note=ri.total_output_note, dc_component_v=c, dc_offset_i_power_w=gam * gam / R_IF,
        dc_offset_q_power_w=kap * kap / R_IF, domain_evaluated=dict(ri.domain_evaluated), provenance=pv.describe(),
        **out)
