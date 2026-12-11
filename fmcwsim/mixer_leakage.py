"""Stage 5 — Mixer, increment 5.4: coherent TX-RX coupling, LO self-mixing and post-mixer feedthrough. SYNTHETIC.

Record (derivation, planes, numerics, API, predictions, tests): docs/reviews/5.4_leakage_validation.md (sections 0-9
pre-registered; section 10 = pre-implementation amendments after docs/reviews/5.4_derivation_review.md).

MECHANISMS (record 2.2, 10.1, 10.2). Every amplitude, phase, delay and ratio is an ASSUMED educational value; the
laboratory coupling, isolation, leakage delays and feedthrough are UNKNOWN.
  C1 tx_rx_coupling : v_L = V_L cos(phi_TX(t - tau_L) + alpha) at the mixer RF input (P_RF, across R_RF = R_M);
                      tau_L = the configured TOTAL delay P_TX -> P_RF (the receiver delay tau_rx is NOT added again).
  C2 lo_self_mixing : a copy of a named LO port wave (lo_port 'i' or 'q') shifted by chi, at P_RF:
                      v_L = V_L cos(phi_TX(t - tau_L) + theta_port + chi), tau_L = fl(tau_lo + d).
  C3a feedthrough 'lo' at P_IF (multiplier model only, needs A_LO): a_F A_LO cos(phi_TX(t - tau_lo) + theta_k + chi).
  C3b feedthrough 'rf' at P_IF: a_F Re{E_RF(t) e^{j(phi_TX(t) + chi)}}, E_RF the analytic RF envelope at P_RF.
  None of them is a target: no range, no radar equation, no RCS, no Stage 3 amplitude law.

EXACT MIXING (record (2.4)-(2.9), (2.6')): for a branch with LO phase theta_k,
  difference  g V_L cos Phi_L,k,  Phi_L,k = (psi_L - psi_lo) + c_k   (c_k = theta_k - alpha, or (theta_k - theta_port) - chi)
  sum         rho g V_L cos(2 phi(t) - psi_L - psi_lo + theta_k + alpha_eff)
  z_L = g V_L e^{-j Phi_L,I} (echo x conj(LO)); Delta f_L = off_L - off_lo (f_LO - f_RF); f_b,L = -Delta f_L.
psi_D = phi(t) - phi(t - D) comes from the accepted 5.3 `mixer_delay.fixed_delay_phase` (local time, bound (4.4) as
amended in 5.3 section 10.6). No absolute RF phase is subtracted. Equal delays give Phi_L = c_k exactly.

COMPOSITION (record (2.11)-(2.16), (2.14')): voltages are added, never powers. The accepted 5.3 target result is kept
unchanged in `targets`; every leakage path and every feedthrough path stays accessible. I/Q: pre-mixer leakage passes
through the 5.2 branches (Q = (1 + eps) x the mixer at theta_Q = theta_LO + pi/2 + phi_e), hence z = a z0 + b conj(z0)
+ c with z0 = z0_targets + sum z_L. Feedthrough is added at P_IF downstream of eps and phi_e (PROJECT ASSUMPTION,
record 10.2; it breaks the 5.2 placement equivalence for feedthrough only). Self-mixing DC is derived and reported in
leakage_* fields; the configured offsets gamma, kappa stay in dc_component_v. Nothing converts one into the other.

WHAT IT IS NOT. No moving-reflector leakage (use a Stage 3 target), no nonlinear or dispersive coupling, no antenna-port
coupling model, no DC removal, calibration, image correction, noise, IF filter, ADC or DSP.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import iq as iqm
from . import mixer as mx
from . import mixer_delay as md
from . import provenance as pv
from . import stage4 as s4
from . import waveform as wf

_EPS = md._EPS
_SAFETY = md._SAFETY
TWO_PI = 2.0 * math.pi
MECHANISMS = ("tx_rx_coupling", "lo_self_mixing")
FEED_SOURCES = ("lo", "rf")
LO_PORTS = ("i", "q")
FEED_RATIO_MAX = 1.0e3

REFERENCE_PLANES = dict(md.REFERENCE_PLANES)
REFERENCE_PLANES.update({
    "P_TX": "TX phase reference (Stage 2 transmitter phase phi_TX = phi_gen + theta_TX)",
    "P_ANT": "receive antenna port (Stage 4): target echoes",
    "P_RF": "mixer RF input across R_RF = R_M: every C1/C2 leakage voltage is specified here (peak V)",
    "P_LO": "mixer LO input: A_LO cos(phi_TX(t - tau_lo) + theta_k); source of C2 and C3a",
    "P_IF": "mixer IF output across R_IF: mixer outputs; feedthrough C3 is injected here",
})
LEAKAGE_ASSUMED = ("ASSUMED educational leakage parameters (amplitudes, phases, delays, feedthrough ratios); the "
                   "laboratory values and mechanisms are UNKNOWN")

_NEW_UNITS = {
    "leakage_delay_s": "s (effective tau_L, P_TX -> P_RF; C2: fl(tau_lo + d))",
    "leakage_amplitude_v": "V (peak at P_RF)",
    "leakage_differential_delay_s": "s (tau_L - tau_lo)",
    "leakage_phase_rad": "rad (Phi_L,I = LO phase - leakage RF phase, not wrapped)",
    "leakage_phase_error_bound_rad": "rad (absolute, numerical)",
    "leakage_difference_v": "V (real, across R_IF)", "leakage_difference_error_bound_v": "V (absolute, numerical)",
    "leakage_difference_envelope_v": "V (complex representation g V_L e^{-j Phi_L})",
    "leakage_frequency_difference_hz": "Hz (signed, f(t - tau_lo) - f(t - tau_L))",
    "leakage_beat_frequency_hz": "Hz (signed, f(t - tau_L) - f(t - tau_lo))",
    "leakage_rf_frequency_hz": "Hz (f(t - tau_L))",
    "leakage_difference_is_dc": "bool (Delta f_L == 0)",
    "leakage_in_transition": "bool (t - tau_L and t - tau_lo in different segments)",
    "leakage_uncertain": "bool (boundary mask of tau_L or tau_lo)",
    "leakage_difference_tone_power_w": "W (tone-equivalent (g V_L)^2 / (2 R_IF))",
    "leakage_difference_dc_power_w": "W (physical DC (g V_L cos Phi_L)^2 / R_IF; NaN where Delta f_L != 0)",
    "leakage_sum_amplitude_v": "V (rho g V_L)", "leakage_sum_phase_rad": "rad (wrapped)",
    "leakage_sum_phase_error_estimate_rad": "rad (estimate)",
    "leakage_sum_frequency_hz": "Hz (f(t - tau_L) + f(t - tau_lo))",
    "leakage_sum_v": "V (real, across R_IF)", "leakage_sum_error_estimate_v": "V (absolute, numerical ESTIMATE)",
    "feedthrough_v": "V (real, across R_IF)", "feedthrough_amplitude_v": "V (peak; rf: a_F |E_RF(t)|)",
    "feedthrough_frequency_hz": "Hz (lo: f(t - tau_lo); rf: NaN, multi-tone)",
    "feedthrough_error_estimate_v": "V (absolute, numerical ESTIMATE)",
    "feedthrough_total_v": "V (sum of all feedthrough paths)",
    "feedthrough_uncertain": "bool (boundary mask of the feedthrough source: lo -> tau_lo; rf -> tau_rx, targets, C1 paths)",
    "t_s": "s (local time t)",
}
_NEW_KINDS = {
    "leakage_delay_s": "descriptor", "leakage_amplitude_v": "descriptor", "leakage_differential_delay_s": "descriptor",
    "leakage_phase_rad": "descriptor", "leakage_phase_error_bound_rad": "bound",
    "leakage_difference_v": "physical_voltage", "leakage_difference_error_bound_v": "bound",
    "leakage_difference_envelope_v": "representation", "leakage_frequency_difference_hz": "descriptor",
    "leakage_beat_frequency_hz": "descriptor", "leakage_rf_frequency_hz": "descriptor",
    "leakage_difference_is_dc": "indicator", "leakage_in_transition": "indicator", "leakage_uncertain": "indicator",
    "leakage_difference_tone_power_w": "power_tone_equivalent", "leakage_difference_dc_power_w": "power_physical_dc",
    "leakage_sum_amplitude_v": "descriptor", "leakage_sum_phase_rad": "descriptor",
    "leakage_sum_phase_error_estimate_rad": "estimate", "leakage_sum_frequency_hz": "descriptor",
    "leakage_sum_v": "physical_voltage", "leakage_sum_error_estimate_v": "estimate",
    "feedthrough_v": "physical_voltage", "feedthrough_amplitude_v": "descriptor",
    "feedthrough_frequency_hz": "descriptor", "feedthrough_error_estimate_v": "estimate",
    "feedthrough_total_v": "physical_voltage", "feedthrough_uncertain": "indicator",
    "t_s": "coordinate",
}
_KINDS = dict(md._KINDS)
_KINDS.update(_NEW_KINDS)
_UNITS = dict(md._UNITS)
_UNITS.update(_NEW_UNITS)
_UNITS["carrier_averaged_power_w"] = "W ([d^2 + |S_tot|^2/2 + |F_tot|^2/2] / R_IF, record (2.14'))"

_IQ_NEW_UNITS = {
    "leakage_i_difference_v": "V (I branch)", "leakage_q_difference_v": "V (Q branch, includes 1 + eps)",
    "leakage_ideal_complex_difference_v": "V (complex representation z_L = g V_L e^{-j Phi_L,I})",
    "leakage_complex_difference_v": "V (complex representation I_L + j Q_L; excludes c)",
    "leakage_desired_component_v": "V (complex, a z_L)", "leakage_image_component_v": "V (complex, b conj(z_L))",
    "leakage_desired_frequency_hz": "Hz (f_b,L)", "leakage_image_frequency_hz": "Hz (-f_b,L)",
    "leakage_i_sum_v": "V (I branch)", "leakage_q_sum_v": "V (Q branch, includes 1 + eps)",
    "feedthrough_i_v": "V (I branch, at P_IF, not scaled by 1 + eps)",
    "feedthrough_q_v": "V (Q branch, at P_IF, not scaled by 1 + eps)",
}
_IQ_NEW_KINDS = {
    "leakage_i_difference_v": "physical_voltage", "leakage_q_difference_v": "physical_voltage",
    "leakage_ideal_complex_difference_v": "representation", "leakage_complex_difference_v": "representation",
    "leakage_desired_component_v": "representation", "leakage_image_component_v": "representation",
    "leakage_desired_frequency_hz": "descriptor", "leakage_image_frequency_hz": "descriptor",
    "leakage_i_sum_v": "physical_voltage", "leakage_q_sum_v": "physical_voltage",
    "feedthrough_i_v": "physical_voltage", "feedthrough_q_v": "physical_voltage",
}
_IQ_KINDS = dict(iqm.KINDS)
_IQ_KINDS.update({k: v for k, v in _NEW_KINDS.items() if k in (
    "leakage_delay_s", "leakage_phase_rad", "leakage_phase_error_bound_rad", "leakage_beat_frequency_hz",
    "leakage_uncertain", "leakage_in_transition", "feedthrough_error_estimate_v", "feedthrough_uncertain",
    "t_s")})
_IQ_KINDS.update(_IQ_NEW_KINDS)
_IQ_UNITS = dict(iqm.UNITS)
_IQ_UNITS.update({k: v for k, v in _NEW_UNITS.items() if k in _IQ_KINDS})
_IQ_UNITS.update(_IQ_NEW_UNITS)
_IQ_UNITS["feedthrough_error_estimate_v"] = ("V (absolute, numerical ESTIMATE; max over the I and Q branches; "
                                             "per-path bounds such as leakage_difference_error_bound_v refer to the "
                                             "I branch)")
_IQ_UNITS["feedthrough_uncertain"] = "bool (OR over the I and Q branches of the feedthrough source mask)"

CONVENTIONS = dict(md.CONVENTIONS)
CONVENTIONS.update({
    "leakage": ("C1: V_L, alpha, total delay tau_L at P_RF; C2: V_L, chi relative to the named LO port wave, "
                "tau_L = fl(tau_lo + d); the receiver delay is not applied to C1/C2; no RCS, no range law"),
    "leakage_phase": "Phi_L,k = (psi_L - psi_lo) + c_k (bracket first); z_L = g V_L e^{-j Phi_L} (echo x conj(LO))",
    "feedthrough": ("PROJECT ASSUMPTION: injected at P_IF downstream of the I/Q imbalance; same a_F and chi per "
                    "branch; C3a source = the branch's own LO wave; C3b source = the full RF voltage at P_RF; breaks "
                    "the 5.2 placement equivalence for feedthrough only; RF-scale, never DC, never in the beat band"),
    "composition": "voltages added (2.12); powers from combined voltages; carrier power (2.14')",
    "offsets": "self-mixing DC (derived, leakage_*) and configured gamma/kappa (dc_component_v) are separate",
})
SCOPE = ("ideal real mixer with exact delays (5.3) plus coherent TX-RX coupling, LO self-mixing and post-mixer "
         "feedthrough (ASSUMED parameters); difference, sum and feedthrough components NOT filtered; no sampling, no "
         "FFT, no estimation or detection, no noise, no DC removal or calibration")
VALIDITY_NOTE = ("masks: 5.3 target masks plus the boundary masks of tau_L and tau_lo per path; out_of_domain_any = "
                 "False is not a validity certificate; bounds concern the selected models only; leakage parameters "
                 "are ASSUMED, the laboratory values are UNKNOWN")


# ============================================================================ configuration
def _real(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number (got {type(x).__name__})")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite (got {v})")
    return v + 0.0


def _phase(x, name):
    v = _real(x, name)
    if abs(v) > TWO_PI:
        raise ValueError(f"{name} must satisfy |{name}| <= 2 pi (got {v})")
    return v


@dataclass(frozen=True)
class LeakagePath:
    """One coherent RF leakage path specified at the mixer RF input (record 2.3, 10.1). ASSUMED parameters.
    mechanism 'tx_rx_coupling' (C1): phase_rad = alpha (absolute, relative to phi_TX), delay_s = total P_TX -> P_RF.
    mechanism 'lo_self_mixing' (C2): phase_rad = chi relative to the LO port wave `lo_port`, delay_s = extra delay d
    P_LO -> P_RF (tau_L = fl(tau_lo + d)). amplitude_v: peak voltage at P_RF [V]."""
    mechanism: str
    amplitude_v: float
    phase_rad: float = 0.0
    delay_s: float = 0.0
    name: str = ""
    lo_port: str = "i"

    def __post_init__(self):
        if not isinstance(self.mechanism, str) or self.mechanism not in MECHANISMS:
            raise ValueError(f"mechanism must be one of {MECHANISMS} (got {self.mechanism!r})")
        a = _real(self.amplitude_v, "amplitude_v")
        if a < 0.0:
            raise ValueError("amplitude_v must be >= 0")
        object.__setattr__(self, "amplitude_v", a)
        object.__setattr__(self, "phase_rad", _phase(self.phase_rad, "phase_rad"))
        object.__setattr__(self, "delay_s", md._delay_value(self.delay_s, "delay_s"))
        if not isinstance(self.name, str):
            raise TypeError("name must be a string")
        if not isinstance(self.lo_port, str) or self.lo_port not in LO_PORTS:
            raise ValueError(f"lo_port must be one of {LO_PORTS}")
        if self.mechanism == "tx_rx_coupling" and self.lo_port != "i":
            raise ValueError("lo_port applies to lo_self_mixing only")


@dataclass(frozen=True)
class FeedthroughPath:
    """Post-mixer feedthrough injected at P_IF (record 2.9, 10.2). ASSUMED parameters. source 'lo' (C3a, multiplier
    model only) or 'rf' (C3b); voltage_ratio a_F >= 0 (<= 1e3); phase_rad chi."""
    source: str
    voltage_ratio: float
    phase_rad: float = 0.0
    name: str = ""

    def __post_init__(self):
        if not isinstance(self.source, str) or self.source not in FEED_SOURCES:
            raise ValueError(f"source must be one of {FEED_SOURCES} (got {self.source!r})")
        a = _real(self.voltage_ratio, "voltage_ratio")
        if not 0.0 <= a <= FEED_RATIO_MAX:
            raise ValueError(f"voltage_ratio must be in [0, {FEED_RATIO_MAX}]")
        object.__setattr__(self, "voltage_ratio", a)
        object.__setattr__(self, "phase_rad", _phase(self.phase_rad, "phase_rad"))
        if not isinstance(self.name, str):
            raise TypeError("name must be a string")


def _names(items, prefix):
    out = tuple(it.name or f"{prefix}{j}" for j, it in enumerate(items))
    if len(set(out)) != len(out):
        raise ValueError(f"duplicate names: {out}")
    return out


@dataclass(frozen=True)
class LeakageConfig:
    """Leakage paths (C1, C2) and feedthrough paths (C3). Empty default = the accepted 5.3 result."""
    paths: tuple = ()
    feedthrough: tuple = ()

    def __post_init__(self):
        p, f = tuple(self.paths), tuple(self.feedthrough)
        if not all(isinstance(x, LeakagePath) for x in p):
            raise TypeError("paths must contain LeakagePath objects")
        if not all(isinstance(x, FeedthroughPath) for x in f):
            raise TypeError("feedthrough must contain FeedthroughPath objects")
        object.__setattr__(self, "paths", p)
        object.__setattr__(self, "feedthrough", f)
        _names(p, "leak")
        _names(f, "feed")

    @property
    def path_names(self):
        return _names(self.paths, "leak")

    @property
    def feedthrough_names(self):
        return _names(self.feedthrough, "feed")

    @property
    def empty(self):
        return not self.paths and not self.feedthrough


_ro = md._ro


# ============================================================================ mixer-independent part
@dataclass(frozen=True)
class _Parts:
    t: np.ndarray
    tauL: np.ndarray
    lo: float
    bracket: list                      # psi_L - psi_lo per path (formed first)
    psiL: list
    e_L: list
    psi_lo: np.ndarray
    e_lo: np.ndarray
    psi_rx: np.ndarray
    e_rx: np.ndarray
    unc: np.ndarray                    # (J, n)
    trans: np.ndarray                  # (J, n)
    dfL: np.ndarray                    # (J, n) f_LO - f_RF
    fL: np.ndarray                     # (J, n) f(t - tau_L)
    f_lo: np.ndarray                   # f(t - tau_lo)
    phi: np.ndarray                    # phi_TX(t)
    e_phi: np.ndarray
    v: np.ndarray                      # total target phasor at u_hat
    e_v: np.ndarray
    unc_lo: np.ndarray                 # boundary mask of tau_lo (C3a)
    unc_rx: np.ndarray                 # boundary mask of tau_rx (C3b target part)
    unc_t: np.ndarray                  # accepted 5.3 target mask (C3b target part)


def _parts(stage4_config, t, delays, leakage, targets_r4, targets_unc) -> _Parts:
    cfg3 = stage4_config.stage3
    w = cfg3.waveform
    chain = cfg3.build_chain()
    t = np.asarray(t, dtype=float)
    lo = delays.lo_delay_s
    J = len(leakage.paths)
    tauL = np.zeros(J)
    for j, p in enumerate(leakage.paths):
        d = p.delay_s if p.mechanism == "tx_rx_coupling" else float(lo + p.delay_s)
        if d > md.DELAY_MAX_S:
            raise ValueError(f"effective leakage delay of path {j} = {d} s exceeds DELAY_MAX_S = {md.DELAY_MAX_S} s")
        tauL[j] = d
    fo = md.fixed_delay_phase(cfg3, lo, t)
    frx = md.fixed_delay_phase(cfg3, delays.rx_delay_s, t)
    x = np.asarray(fo.local_time_s)
    fin = np.isfinite(t)
    shape = (J,) + t.shape
    unc = np.zeros(shape, dtype=bool)
    trans = np.zeros(shape, dtype=bool)
    dfL = np.zeros(shape)
    fL = np.zeros(shape)
    bracket, psiL, e_L = [], [], []
    T = chain.transmitter
    with np.errstate(invalid="ignore"):
        f_lo = np.asarray(T.inst_frequency(x - lo), dtype=float)
    is_cw = isinstance(w, wf.CWWaveform)
    if not is_cw:
        sa = w.segment(np.where(fin, x - lo, 0.0))
    for j in range(J):
        fl = fo if tauL[j] == lo else md.fixed_delay_phase(cfg3, float(tauL[j]), t)
        with np.errstate(invalid="ignore"):
            br = np.asarray(fl.psi_rad) - np.asarray(fo.psi_rad)          # exactly 0 for tau_L == tau_lo
            dfL[j] = np.asarray(fl.frequency_offset_hz) - np.asarray(fo.frequency_offset_hz)
            fL[j] = np.asarray(T.inst_frequency(x - tauL[j]), dtype=float)
        bracket.append(br)
        psiL.append(np.asarray(fl.psi_rad))
        e_L.append(np.asarray(fl.error_bound_rad))
        unc[j] = np.asarray(fl.uncertain) | np.asarray(fo.uncertain)
        if not is_cw and tauL[j] != lo:
            sb = w.segment(np.where(fin, x - tauL[j], 0.0))
            trans[j] = fin & ((sb[0] != sa[0]) | (sb[2] != sa[2]))
    kw = cfg3.generator_kwargs()
    with np.errstate(invalid="ignore"):
        phi = np.asarray(T.phase(t, **kw), dtype=float)
    _, _, _, _, c, f_hi, tau, tau_max, T_rep = mx._scene_parts(targets_r4)
    tmax = max([tau_max + delays.rx_delay_s, lo] + list(tauL))
    with np.errstate(invalid="ignore"):
        e_phi = 8.0 * _EPS * (np.abs(phi) + TWO_PI * f_hi * (np.abs(t) + T_rep + tmax))
    v = np.asarray(targets_r4.chain_result.output_voltage_phasor_v, dtype=complex)
    e_v = np.asarray(targets_r4.chain_result.output_voltage_error_bound_v, dtype=float)
    return _Parts(t=t, tauL=tauL, lo=lo, bracket=bracket, psiL=psiL, e_L=e_L, psi_lo=np.asarray(fo.psi_rad),
                  e_lo=np.asarray(fo.error_bound_rad), psi_rx=np.asarray(frx.psi_rad),
                  e_rx=np.asarray(frx.error_bound_rad), unc=unc, trans=trans, dfL=dfL, fL=fL, f_lo=f_lo, phi=phi,
                  e_phi=e_phi, v=v, e_v=e_v, unc_lo=np.asarray(fo.uncertain, dtype=bool),
                  unc_rx=np.asarray(frx.uncertain, dtype=bool), unc_t=np.asarray(targets_unc, dtype=bool))


def _wrap(x):
    with np.errstate(invalid="ignore"):
        return np.remainder(x + math.pi, TWO_PI) - math.pi


def _consts(p, theta_k, theta_port):
    """(c_k, alpha_eff, |phase terms|) of a path for the branch LO phase theta_k (record (2.6'))."""
    if p.mechanism == "tx_rx_coupling":
        return theta_k - p.phase_rad, p.phase_rad, abs(theta_k) + abs(p.phase_rad)
    return (theta_k - theta_port) - p.phase_rad, theta_port + p.phase_rad, \
        abs(theta_k) + abs(theta_port) + abs(p.phase_rad)


@dataclass(frozen=True)
class _Branch:
    phase: np.ndarray       # (J, n) Phi_L,k
    e_phase: np.ndarray
    d: np.ndarray           # (J, n) difference, NaN at leak_unc
    e_d: np.ndarray
    s_phase: np.ndarray     # (J, n) wrapped, NaN where undefined
    s_est: np.ndarray
    s: np.ndarray           # (J, n) sum voltage, NaN where undefined / not evaluated
    e_s: np.ndarray
    S_env: np.ndarray       # (J, n) complex sum envelope relative to e^{j 2 phi(t)}
    f: np.ndarray           # (F, n) feedthrough voltage
    e_f: np.ndarray
    f_amp: np.ndarray
    f_freq: np.ndarray
    F_env: np.ndarray       # (n,) complex feedthrough envelope relative to e^{j phi(t)}
    f_unc: np.ndarray       # (F, n) feedthrough boundary mask


def _branch(P: _Parts, leakage, g, rho, A_lo, theta_k, ports, gain, evaluated, tol) -> _Branch:
    """Leakage and feedthrough of one branch (LO phase theta_k, branch gain `gain` on the mixing path only)."""
    t, phi = P.t, P.phi
    J, Fn = len(leakage.paths), len(leakage.feedthrough)
    shape = (J,) + t.shape
    ph = np.full(shape, np.nan)
    eph = np.full(shape, np.nan)
    d = np.full(shape, np.nan)
    e_d = np.full(shape, np.nan)
    sph = np.full(shape, np.nan)
    sest = np.full(shape, np.nan)
    s = np.full(shape, np.nan)
    e_s = np.full(shape, np.nan)
    S_env = np.zeros(shape, dtype=complex)
    alpha_eff = []
    for j, p in enumerate(leakage.paths):
        ck, aeff, aterms = _consts(p, theta_k, ports[p.lo_port])
        alpha_eff.append(aeff)
        V = p.amplitude_v
        with np.errstate(invalid="ignore"):
            Phi = P.bracket[j] + ck
            e_P = P.e_L[j] + P.e_lo + 4.0 * _EPS * (np.abs(P.bracket[j]) + aterms)
            dj = gain * (g * V * np.cos(Phi))
            edj = _SAFETY * gain * g * V * (e_P + 8.0 * _EPS)
            sig = 2.0 * phi + ((theta_k + aeff) - (P.psiL[j] + P.psi_lo))
            est = 2.0 * P.e_phi + P.e_L[j] + P.e_lo + 8.0 * _EPS * (np.abs(sig) + 1.0)
            defined = (est <= tol) & ~P.unc[j] & np.isfinite(t)
            sj = gain * (rho * g * V * np.cos(sig))
            esj = _SAFETY * gain * rho * g * V * (est + 8.0 * _EPS)
            S_env[j] = rho * g * V * np.exp(1j * ((theta_k + aeff) - (P.psiL[j] + P.psi_lo)))
        ok = ~P.unc[j]
        ph[j] = np.where(ok & np.isfinite(t), Phi, np.nan)           # record 4.5: NaN at uncertain instants
        eph[j] = np.where(ok, e_P, np.nan)
        d[j] = np.where(ok, dj, np.nan)
        e_d[j] = np.where(ok, edj, np.nan)
        sph[j] = np.where(defined, _wrap(sig), np.nan)
        sest[j] = est
        s[j] = np.where(defined & evaluated, sj, np.nan)
        e_s[j] = np.where(defined, esj, np.nan)
        S_env[j] = np.where(ok, S_env[j], np.nan)
    fshape = (Fn,) + t.shape
    f = np.full(fshape, np.nan)
    e_f = np.full(fshape, np.nan)
    f_amp = np.full(fshape, np.nan)
    f_freq = np.full(fshape, np.nan)
    f_unc = np.zeros(fshape, dtype=bool)
    F_env = np.zeros(t.shape, dtype=complex)
    leak_unc = np.any(P.unc, axis=0) if J else np.zeros(t.shape, dtype=bool)
    for q, fp in enumerate(leakage.feedthrough):
        a, chi = fp.voltage_ratio, fp.phase_rad
        with np.errstate(invalid="ignore"):
            if fp.source == "lo":
                arg = phi - P.psi_lo + (theta_k + chi)
                val = a * A_lo * np.cos(arg)
                est = P.e_phi + P.e_lo + 8.0 * _EPS * (np.abs(phi) + abs(theta_k) + abs(chi) + 1.0)
                ef = _SAFETY * a * A_lo * (est + 8.0 * _EPS)
                amp = np.full(t.shape, a * A_lo)
                freq = P.f_lo
                env = a * A_lo * np.exp(1j * ((theta_k + chi) - P.psi_lo))
                unc_f = P.unc_lo.copy()                                 # R5.4C-01: psi_lo mask
            else:
                ph_t = phi - P.psi_rx + chi
                val = a * (P.v.real * np.cos(ph_t) - P.v.imag * np.sin(ph_t))
                av = np.abs(P.v)
                arg_v = np.abs(np.angle(P.v))
                est_t = P.e_phi + P.e_rx + 8.0 * _EPS * (np.abs(phi) + arg_v + abs(chi) + 1.0)
                ef = _SAFETY * a * (P.e_v + av * (est_t + 8.0 * _EPS))
                E = P.v * np.exp(-1j * P.psi_rx)
                est = est_t
                for j, p in enumerate(leakage.paths):
                    V = p.amplitude_v
                    argL = phi - P.psiL[j] + (alpha_eff[j] + chi)
                    val = val + a * V * np.cos(argL)
                    estL = P.e_phi + P.e_L[j] + 8.0 * _EPS * (np.abs(phi) + abs(alpha_eff[j]) + abs(chi) + 1.0)
                    ef = ef + _SAFETY * a * V * (estL + 8.0 * _EPS)
                    E = E + V * np.exp(1j * (alpha_eff[j] - P.psiL[j]))
                    est = np.maximum(est, estL)
                amp = a * np.abs(E)
                freq = np.full(t.shape, np.nan)
                env = a * np.exp(1j * chi) * E
                unc_f = leak_unc | P.unc_rx | P.unc_t                   # R5.4C-01: psi_rx and target masks
            defined = (est <= tol) & np.isfinite(t) & ~unc_f
        f[q] = np.where(defined & evaluated, val, np.nan)
        e_f[q] = np.where(defined, ef, np.nan)
        f_amp[q] = np.where(unc_f, np.nan, amp)
        f_freq[q] = np.where(unc_f, np.nan, freq)                         # R5.4C-02
        f_unc[q] = unc_f
        F_env = F_env + np.where(unc_f, np.nan, env)
    return _Branch(phase=ph, e_phase=eph, d=d, e_d=e_d, s_phase=sph, s_est=sest, s=s, e_s=e_s, S_env=S_env, f=f,
                   e_f=e_f, f_amp=f_amp, f_freq=f_freq, F_env=F_env, f_unc=f_unc)


def _check(stage4_config, mixer, delays, leakage):
    if not isinstance(stage4_config, s4.Stage4Config):
        raise TypeError("stage4_config must be a stage4.Stage4Config")
    if not isinstance(mixer, mx.MixerConfig):
        raise TypeError("mixer must be a mixer.MixerConfig")
    if not isinstance(delays, md.DelayConfig):
        raise TypeError("delays must be a DelayConfig")
    if not isinstance(leakage, LeakageConfig):
        raise TypeError("leakage must be a LeakageConfig")
    if any(f.source == "lo" for f in leakage.feedthrough) and mixer.model != "multiplier":
        raise ValueError("LO feedthrough needs the LO amplitude A_LO: defined for the multiplier model only")


def _sum_seq(base, rows):
    out = np.array(base, dtype=float, copy=True)
    for r in rows:
        out = out + r
    return out


def _abs_sum(rows, shape):
    acc = np.zeros(shape)
    for r in rows:
        acc = acc + np.abs(r)
    return acc


# ============================================================================ real mixer
@dataclass(frozen=True)
class LeakageMixerResult:
    """Real mixer output with coherent leakage and feedthrough (record 5.4). `targets` is the unchanged 5.3 result;
    leakage_* arrays have shape (J, n), feedthrough_* (F, n). SYNTHETIC."""
    targets: md.DelayedMixerResult
    config: mx.MixerConfig
    delays: md.DelayConfig
    leakage: LeakageConfig
    t_s: np.ndarray
    leakage_names: tuple
    leakage_mechanisms: tuple
    feedthrough_names: tuple
    feedthrough_sources: tuple
    leakage_delay_s: np.ndarray
    leakage_amplitude_v: np.ndarray
    leakage_differential_delay_s: np.ndarray
    leakage_phase_rad: np.ndarray
    leakage_phase_error_bound_rad: np.ndarray
    leakage_difference_v: np.ndarray
    leakage_difference_error_bound_v: np.ndarray
    leakage_difference_envelope_v: np.ndarray
    leakage_frequency_difference_hz: np.ndarray
    leakage_beat_frequency_hz: np.ndarray
    leakage_rf_frequency_hz: np.ndarray
    leakage_difference_is_dc: np.ndarray
    leakage_in_transition: np.ndarray
    leakage_uncertain: np.ndarray
    leakage_difference_tone_power_w: np.ndarray
    leakage_difference_dc_power_w: np.ndarray
    leakage_sum_amplitude_v: np.ndarray
    leakage_sum_phase_rad: np.ndarray
    leakage_sum_phase_error_estimate_rad: np.ndarray
    leakage_sum_frequency_hz: np.ndarray
    leakage_sum_v: np.ndarray
    leakage_sum_error_estimate_v: np.ndarray
    feedthrough_v: np.ndarray
    feedthrough_amplitude_v: np.ndarray
    feedthrough_frequency_hz: np.ndarray
    feedthrough_error_estimate_v: np.ndarray
    feedthrough_uncertain: np.ndarray
    feedthrough_total_v: np.ndarray
    difference_v: np.ndarray
    difference_error_bound_v: np.ndarray
    difference_envelope_v: np.ndarray
    sum_amplitude_v: np.ndarray
    sum_v: np.ndarray
    total_v: np.ndarray
    total_error_bound_v: np.ndarray
    total_output_evaluated: bool
    total_output_note: str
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


def _provenance():
    p = dict(pv.describe())
    p["leakage_parameters"] = LEAKAGE_ASSUMED
    return p


def _mask(a, unc):
    a = np.asarray(a)
    return np.where(unc, False, a) if a.dtype == bool else np.where(unc, np.nan, a)


def mix_real_leakage(stage4_config, t, mixer, delays=None, leakage=None, *, exclude_uncertain: bool = True,
                     total_output_strict: bool = True) -> LeakageMixerResult:
    """Ideal real mixer (5.1) with exact delays (5.3) plus coherent leakage and feedthrough (record 5.4)."""
    delays = md.DelayConfig() if delays is None else delays
    leakage = LeakageConfig() if leakage is None else leakage
    _check(stage4_config, mixer, delays, leakage)
    if any(p.lo_port == "q" for p in leakage.paths):
        raise ValueError("a real mixer has only the I-port LO: lo_port='q' needs mix_iq_leakage")
    T = md.mix_real_delayed(stage4_config, t, mixer, delays, exclude_uncertain=exclude_uncertain,
                            total_output_strict=total_output_strict)
    P = _parts(stage4_config, T.t_s, delays, leakage, T.stage4, T.uncertain)
    g, rho, R_IF = T.voltage_conversion, T.sum_to_difference_ratio, T.if_impedance_ohm
    A_lo = mixer.lo_amplitude_v if mixer.model == "multiplier" else float("nan")
    th = mixer.lo_phase_rad
    B = _branch(P, leakage, g, rho, A_lo, th, {"i": th}, 1.0, bool(T.total_output_evaluated),
                mixer.sum_phase_tolerance_rad)
    t_ = P.t
    J, Fn = len(leakage.paths), len(leakage.feedthrough)
    shape = (J,) + t_.shape
    V = np.array([p.amplitude_v for p in leakage.paths], dtype=float)
    Vb = V.reshape((J,) + (1,) * t_.ndim)
    with np.errstate(invalid="ignore"):
        env = (g * Vb) * (np.cos(B.phase) - 1j * np.sin(B.phase))
        dc = (P.dfL == 0.0) & ~P.unc
        tone = np.broadcast_to((g * Vb) ** 2 / (2.0 * R_IF), shape).copy()
        dcp = np.where(dc, B.d * B.d / R_IF, np.nan)
        sum_amp = np.broadcast_to(rho * (g * Vb), shape).copy()
        sum_f = P.fL + P.f_lo[None, ...] if J else np.zeros(shape)
    env = np.where(P.unc, np.nan, env)
    nanu = lambda a: np.where(P.unc, np.nan, a)                       # R5.4C-02: one mask for every per-path field
    leak = dict(
        leakage_phase_rad=B.phase, leakage_phase_error_bound_rad=B.e_phase, leakage_difference_v=B.d,
        leakage_difference_error_bound_v=B.e_d, leakage_difference_envelope_v=env,
        leakage_frequency_difference_hz=nanu(P.dfL), leakage_beat_frequency_hz=nanu(-P.dfL),
        leakage_rf_frequency_hz=nanu(P.fL), leakage_difference_is_dc=dc, leakage_in_transition=P.trans,
        leakage_uncertain=P.unc, leakage_difference_tone_power_w=nanu(tone), leakage_difference_dc_power_w=dcp,
        leakage_sum_amplitude_v=nanu(sum_amp), leakage_sum_phase_rad=B.s_phase,
        leakage_sum_phase_error_estimate_rad=B.s_est, leakage_sum_frequency_hz=nanu(sum_f), leakage_sum_v=B.s,
        leakage_sum_error_estimate_v=B.e_s, feedthrough_v=B.f, feedthrough_amplitude_v=B.f_amp,
        feedthrough_frequency_hz=B.f_freq, feedthrough_error_estimate_v=B.e_f, feedthrough_uncertain=B.f_unc,
        feedthrough_total_v=np.sum(B.f, axis=0) if Fn else np.zeros(t_.shape),
    )
    if J == 0 and Fn:                                                  # R5.4C-03: difference path = 5.3 bit for bit
        with np.errstate(invalid="ignore"):
            f_tot = np.sum(B.f, axis=0)
            tot = np.asarray(T.total_v) + f_tot
            e_tot = _SAFETY * (np.asarray(T.total_error_bound_v) + _sum_seq(np.zeros(t_.shape), list(B.e_f))
                               + (Fn + 2) * _EPS * (np.abs(T.total_v) + _abs_sum(B.f, t_.shape)))
            carrier = np.asarray(T.carrier_averaged_power_w) + 0.5 * np.abs(B.F_env) ** 2 / R_IF
        unc = np.asarray(T.uncertain, dtype=bool)
        comb = dict(difference_v=T.difference_v, difference_error_bound_v=T.difference_error_bound_v,
                    difference_envelope_v=T.difference_envelope_v, sum_amplitude_v=T.sum_amplitude_v,
                    sum_v=T.sum_v, total_v=_mask(tot, unc), total_error_bound_v=_mask(e_tot, unc),
                    difference_instantaneous_power_w=T.difference_instantaneous_power_w,
                    carrier_averaged_power_w=_mask(carrier, unc), uncertain=T.uncertain)
    elif leakage.empty:
        comb = dict(difference_v=T.difference_v, difference_error_bound_v=T.difference_error_bound_v,
                    difference_envelope_v=T.difference_envelope_v, sum_amplitude_v=T.sum_amplitude_v,
                    sum_v=T.sum_v, total_v=T.total_v, total_error_bound_v=T.total_error_bound_v,
                    difference_instantaneous_power_w=T.difference_instantaneous_power_w,
                    carrier_averaged_power_w=T.carrier_averaged_power_w, uncertain=T.uncertain)
    else:
        unc = np.asarray(T.uncertain, dtype=bool) | (np.any(P.unc, axis=0) if J else False)
        with np.errstate(invalid="ignore"):
            d_tot = _sum_seq(T.difference_v, list(B.d))
            e_dt = _SAFETY * (np.asarray(T.difference_error_bound_v) + _sum_seq(np.zeros(t_.shape), list(B.e_d))
                              + J * _EPS * (np.abs(T.difference_v) + _abs_sum(B.d, t_.shape)))
            z_tot = np.asarray(T.difference_envelope_v) + (np.sum(env, axis=0) if J else 0.0)
            S_T = rho * g * P.v * np.exp(1j * ((th + np.asarray(T.hardware_phase_rad)) - 2.0 * P.psi_rx))
            S_tot = S_T + (np.sum(B.S_env, axis=0) if J else 0.0)
            s_tot = _sum_seq(T.sum_v, list(B.s))
            f_tot = np.sum(B.f, axis=0) if Fn else np.zeros(t_.shape)
            tot = d_tot + s_tot + f_tot
            n_terms = J + Fn
            e_tot = _SAFETY * (np.asarray(T.total_error_bound_v) + _sum_seq(np.zeros(t_.shape), list(B.e_d))
                               + _sum_seq(np.zeros(t_.shape), list(B.e_s)) + _sum_seq(np.zeros(t_.shape), list(B.e_f))
                               + (n_terms + 2) * _EPS * (np.abs(T.total_v) + _abs_sum(B.d, t_.shape)
                                                        + _abs_sum(B.s, t_.shape) + _abs_sum(B.f, t_.shape)))
            inst = d_tot * d_tot / R_IF
            sum_amp_tot = np.abs(S_tot)
            carrier = (d_tot * d_tot + 0.5 * sum_amp_tot * sum_amp_tot + 0.5 * np.abs(B.F_env) ** 2) / R_IF
        comb = dict(difference_v=d_tot, difference_error_bound_v=e_dt, difference_envelope_v=z_tot,
                    sum_amplitude_v=sum_amp_tot, sum_v=s_tot, total_v=tot, total_error_bound_v=e_tot,
                    difference_instantaneous_power_w=inst, carrier_averaged_power_w=carrier, uncertain=unc)
        comb = {k: (v if k == "uncertain" else _mask(v, unc)) for k, v in comb.items()}
    out = {k: _ro(v) for k, v in {**leak, **comb}.items()}
    return LeakageMixerResult(
        targets=T, config=mixer, delays=delays, leakage=leakage, t_s=T.t_s, leakage_names=leakage.path_names,
        leakage_mechanisms=tuple(p.mechanism for p in leakage.paths), feedthrough_names=leakage.feedthrough_names,
        feedthrough_sources=tuple(f.source for f in leakage.feedthrough), leakage_delay_s=_ro(P.tauL),
        leakage_amplitude_v=_ro(V), leakage_differential_delay_s=_ro(P.tauL - P.lo),
        total_output_evaluated=bool(T.total_output_evaluated), total_output_note=T.total_output_note,
        domain_defined_all=T.domain_defined_all, out_of_domain_any=T.out_of_domain_any,
        domain_evaluated=dict(T.domain_evaluated), provenance=_provenance(), **out)


# ============================================================================ quadrature mixer
@dataclass(frozen=True)
class LeakageIQResult:
    """Quadrature mixer (5.2 conventions, 5.3 delays) with coherent leakage and feedthrough (record 5.4). `targets` is
    the unchanged 5.3 DelayedIQResult. Combined fields follow iq.IQResult names. SYNTHETIC."""
    targets: md.DelayedIQResult
    config: iqm.IQConfig
    mixer: mx.MixerConfig
    delays: md.DelayConfig
    leakage: LeakageConfig
    t_s: np.ndarray
    leakage_names: tuple
    feedthrough_names: tuple
    leakage_delay_s: np.ndarray
    leakage_phase_rad: np.ndarray
    leakage_phase_error_bound_rad: np.ndarray
    leakage_beat_frequency_hz: np.ndarray
    leakage_uncertain: np.ndarray
    leakage_in_transition: np.ndarray
    leakage_i_difference_v: np.ndarray
    leakage_q_difference_v: np.ndarray
    leakage_ideal_complex_difference_v: np.ndarray
    leakage_complex_difference_v: np.ndarray
    leakage_desired_component_v: np.ndarray
    leakage_image_component_v: np.ndarray
    leakage_desired_frequency_hz: np.ndarray
    leakage_image_frequency_hz: np.ndarray
    leakage_i_sum_v: np.ndarray
    leakage_q_sum_v: np.ndarray
    feedthrough_i_v: np.ndarray
    feedthrough_q_v: np.ndarray
    feedthrough_error_estimate_v: np.ndarray
    feedthrough_uncertain: np.ndarray
    i_difference_v: np.ndarray
    q_difference_v: np.ndarray
    i_difference_error_bound_v: np.ndarray
    q_difference_error_bound_v: np.ndarray
    complex_difference_v: np.ndarray
    ideal_complex_difference_v: np.ndarray
    desired_component_v: np.ndarray
    image_component_v: np.ndarray
    dc_component_v: complex
    i_sum_v: np.ndarray
    q_sum_v: np.ndarray
    i_total_v: np.ndarray
    q_total_v: np.ndarray
    i_total_error_bound_v: np.ndarray
    q_total_error_bound_v: np.ndarray
    total_output_evaluated: bool
    total_output_note: str
    uncertain: np.ndarray
    domain_defined_all: np.ndarray
    out_of_domain_any: np.ndarray
    domain_evaluated: dict
    kinds: dict = field(default_factory=lambda: dict(_IQ_KINDS))
    units: dict = field(default_factory=lambda: dict(_IQ_UNITS))
    conventions: dict = field(default_factory=lambda: dict(CONVENTIONS))
    reference_planes: dict = field(default_factory=lambda: dict(REFERENCE_PLANES))
    validity_note: str = VALIDITY_NOTE
    provenance: dict = field(default_factory=dict)
    label: str = "SYNTHETIC"
    scope: str = ("quadrature mixer (5.2 conventions, 5.3 delays) with coherent leakage through both branches and "
                  "post-mixer feedthrough per branch (PROJECT ASSUMPTION placement); NOT filtered, no sampling, no "
                  "FFT, no estimation, no noise, no DC removal, no image correction")


# R5.4C-04: the kinds/units maps describe exactly the fields that exist on each result.
_KINDS = {k: v for k, v in _KINDS.items() if k in LeakageMixerResult.__dataclass_fields__}
_UNITS = {k: v for k, v in _UNITS.items() if k in LeakageMixerResult.__dataclass_fields__}
_IQ_KINDS = {k: v for k, v in _IQ_KINDS.items() if k in LeakageIQResult.__dataclass_fields__}
_IQ_UNITS = {k: v for k, v in _IQ_UNITS.items() if k in LeakageIQResult.__dataclass_fields__}


def mix_iq_leakage(stage4_config, t, mixer, iq, delays=None, leakage=None, *, exclude_uncertain: bool = True,
                   total_output_strict: bool = True) -> LeakageIQResult:
    """The accepted 5.3 quadrature mixer plus coherent leakage (through both branches) and feedthrough (record 5.4)."""
    delays = md.DelayConfig() if delays is None else delays
    leakage = LeakageConfig() if leakage is None else leakage
    _check(stage4_config, mixer, delays, leakage)
    if not isinstance(iq, iqm.IQConfig):
        raise TypeError("iq must be an IQConfig")
    T = md.mix_iq_delayed(stage4_config, t, mixer, iq, delays, exclude_uncertain=exclude_uncertain,
                          total_output_strict=total_output_strict)
    ri = T.i_branch
    P = _parts(stage4_config, T.t_s, delays, leakage, T.stage4, T.uncertain)
    g, rho = ri.voltage_conversion, ri.sum_to_difference_ratio
    k = 1.0 + iq.gain_error
    A_lo = mixer.lo_amplitude_v if mixer.model == "multiplier" else float("nan")
    th_i, th_q = mixer.lo_phase_rad, T.q_lo_phase_rad
    ports = {"i": th_i, "q": th_q}
    ev = bool(T.total_output_evaluated)
    tol = mixer.sum_phase_tolerance_rad
    BI = _branch(P, leakage, g, rho, A_lo, th_i, ports, 1.0, ev, tol)
    BQ = _branch(P, leakage, g, rho, A_lo, th_q, ports, k, ev, tol)
    t_ = P.t
    J, Fn = len(leakage.paths), len(leakage.feedthrough)
    a, b = T.coefficient_a, T.coefficient_b
    V = np.array([p.amplitude_v for p in leakage.paths], dtype=float).reshape((J,) + (1,) * t_.ndim)
    with np.errstate(invalid="ignore"):
        zL = (g * V) * (np.cos(BI.phase) - 1j * np.sin(BI.phase))
        zL = np.where(P.unc, np.nan, zL)
        cL = BI.d + 1j * BQ.d
        des, img = a * zL, b * np.conj(zL)
        fb = np.where(P.unc, np.nan, -P.dfL)
    leak = dict(
        leakage_phase_rad=BI.phase, leakage_phase_error_bound_rad=BI.e_phase, leakage_beat_frequency_hz=fb,
        leakage_uncertain=P.unc, leakage_in_transition=P.trans, leakage_i_difference_v=BI.d,
        leakage_q_difference_v=BQ.d, leakage_ideal_complex_difference_v=zL, leakage_complex_difference_v=cL,
        leakage_desired_component_v=des, leakage_image_component_v=img, leakage_desired_frequency_hz=fb,
        leakage_image_frequency_hz=-fb, leakage_i_sum_v=BI.s, leakage_q_sum_v=BQ.s, feedthrough_i_v=BI.f,
        feedthrough_q_v=BQ.f, feedthrough_error_estimate_v=np.maximum(BI.e_f, BQ.e_f),
        feedthrough_uncertain=BI.f_unc | BQ.f_unc,
    )
    names = ("i_difference_v", "q_difference_v", "i_difference_error_bound_v", "q_difference_error_bound_v",
             "complex_difference_v", "ideal_complex_difference_v", "desired_component_v", "image_component_v",
             "i_sum_v", "q_sum_v", "i_total_v", "q_total_v", "i_total_error_bound_v", "q_total_error_bound_v",
             "uncertain")
    if J == 0 and Fn:                                                  # R5.4C-03: difference path = 5.3 bit for bit
        comb = {n: getattr(T, n) for n in names}
        unc = np.asarray(T.uncertain, dtype=bool)
        zero = np.zeros(t_.shape)
        with np.errstate(invalid="ignore"):
            for br, B_ in (("i", BI), ("q", BQ)):
                tv = np.asarray(getattr(T, f"{br}_total_v"))
                comb[f"{br}_total_v"] = _mask(tv + np.sum(B_.f, axis=0), unc)
                comb[f"{br}_total_error_bound_v"] = _mask(_SAFETY * (
                    np.asarray(getattr(T, f"{br}_total_error_bound_v")) + _sum_seq(zero, list(B_.e_f))
                    + (Fn + 2) * _EPS * (np.abs(tv) + _abs_sum(B_.f, t_.shape))), unc)
    elif leakage.empty:
        comb = {n: getattr(T, n) for n in names}
    else:
        unc = np.asarray(T.uncertain, dtype=bool) | (np.any(P.unc, axis=0) if J else False)
        zero = np.zeros(t_.shape)
        with np.errstate(invalid="ignore"):
            i_d = _sum_seq(T.i_difference_v, list(BI.d))
            q_d = _sum_seq(T.q_difference_v, list(BQ.d))
            e_id = _SAFETY * (np.asarray(T.i_difference_error_bound_v) + _sum_seq(zero, list(BI.e_d))
                              + J * _EPS * (np.abs(T.i_difference_v) + _abs_sum(BI.d, t_.shape)))
            e_qd = _SAFETY * (np.asarray(T.q_difference_error_bound_v) + _sum_seq(zero, list(BQ.e_d))
                              + J * _EPS * (np.abs(T.q_difference_v) + _abs_sum(BQ.d, t_.shape)))
            z = np.asarray(T.complex_difference_v) + (np.sum(cL, axis=0) if J else 0.0)
            z0 = np.asarray(T.ideal_complex_difference_v) + (np.sum(zL, axis=0) if J else 0.0)
            dsum = np.asarray(T.desired_component_v) + (np.sum(des, axis=0) if J else 0.0)
            isum = np.asarray(T.image_component_v) + (np.sum(img, axis=0) if J else 0.0)
            i_s = _sum_seq(T.i_sum_v, list(BI.s))
            q_s = _sum_seq(T.q_sum_v, list(BQ.s))
            fi = np.sum(BI.f, axis=0) if Fn else zero
            fq = np.sum(BQ.f, axis=0) if Fn else zero
            i_t = np.asarray(T.i_total_v) + (np.sum(BI.d, axis=0) if J else 0.0) \
                + (np.sum(BI.s, axis=0) if J else 0.0) + fi
            q_t = np.asarray(T.q_total_v) + (np.sum(BQ.d, axis=0) if J else 0.0) \
                + (np.sum(BQ.s, axis=0) if J else 0.0) + fq
            nt = J + Fn + 2
            e_it = _SAFETY * (np.asarray(T.i_total_error_bound_v) + _sum_seq(zero, list(BI.e_d))
                              + _sum_seq(zero, list(BI.e_s)) + _sum_seq(zero, list(BI.e_f))
                              + nt * _EPS * (np.abs(T.i_total_v) + _abs_sum(BI.d, t_.shape)
                                             + _abs_sum(BI.s, t_.shape) + _abs_sum(BI.f, t_.shape)))
            e_qt = _SAFETY * (np.asarray(T.q_total_error_bound_v) + _sum_seq(zero, list(BQ.e_d))
                              + _sum_seq(zero, list(BQ.e_s)) + _sum_seq(zero, list(BQ.e_f))
                              + nt * _EPS * (np.abs(T.q_total_v) + _abs_sum(BQ.d, t_.shape)
                                             + _abs_sum(BQ.s, t_.shape) + _abs_sum(BQ.f, t_.shape)))
        comb = dict(i_difference_v=i_d, q_difference_v=q_d, i_difference_error_bound_v=e_id,
                    q_difference_error_bound_v=e_qd, complex_difference_v=z, ideal_complex_difference_v=z0,
                    desired_component_v=dsum, image_component_v=isum, i_sum_v=i_s, q_sum_v=q_s, i_total_v=i_t,
                    q_total_v=q_t, i_total_error_bound_v=e_it, q_total_error_bound_v=e_qt, uncertain=unc)
        comb = {n: (v if n == "uncertain" else _mask(v, unc)) for n, v in comb.items()}
    out = {n: _ro(v) for n, v in {**leak, **comb}.items()}
    return LeakageIQResult(
        targets=T, config=iq, mixer=mixer, delays=delays, leakage=leakage, t_s=T.t_s,
        leakage_names=leakage.path_names, feedthrough_names=leakage.feedthrough_names,
        leakage_delay_s=_ro(P.tauL), dc_component_v=T.dc_component_v,
        total_output_evaluated=bool(T.total_output_evaluated), total_output_note=T.total_output_note,
        domain_defined_all=T.domain_defined_all, out_of_domain_any=T.out_of_domain_any,
        domain_evaluated=dict(T.domain_evaluated), provenance=_provenance(), **out)
