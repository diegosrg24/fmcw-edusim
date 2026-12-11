"""Stage 4 — Receiver (RX), increment 4.3: thermal noise, noise temperature, noise figure, cascade, RF SNR. SYNTHETIC.

Record (derivation, conventions, predictions, tests): docs/reviews/4.3_rx_noise_validation.md.

WHAT IT DOES. Defined noise QUANTITIES (no noise sample paths; plan P-04) for the ideal matched chain of 4.2:
    S+(f) = k T                     one-sided classical density [W/Hz] (Richards (2.77)); Planck (2.76) as a diagnostic
    T_e = (F - 1) T0, F = 10^(NF/10), T0 = 290 K               (Richards p. 146, Mahafza (3.18), Jankiraman (4.11))
    passive loss L = 1/G at T_p:  T_e = (L - 1) T_p             (DERIVED, thermal equilibrium; F = L at T_p = T0)
    T_e,total = T_e1 + T_e2/G1 + T_e3/(G1 G2) + ...            (DERIVED; equivalent to Friis, Jankiraman (4.12))
    T_sys = T_a + T_e,total  (referred to the antenna port)   (Mahafza (3.19))
    N_in = k T_sys B_n,  N_out = N_in G_total                  B_n: one-sided passband equivalent noise bandwidth
    SNR_RF = P_av,signal / (k T_sys B_n)                       (plan P-02: available powers; Richards (2.84) form)
Peak complex-envelope convention (as for the signal, P = E|x|^2 / 2): the noise envelope has E|n|^2 = 2 N and each
quadrature component the variance N (record section 3.3). A power-normalized envelope (E|n'|^2 = N) is NOT used.

WHAT IT IS NOT. SNR_RF is the RF SNR referred to the antenna port in the stated bandwidth B_n: NOT the SNR after a
mixer, after IF filtering or after processing, NOT a detection probability, NOT a range or Doppler performance. B_n is
an idealized RF front-end noise bandwidth, NOT the Stage 6 IF filter. No noise waveform, no noise spectrum estimate.

VALIDITY. Matched source only: for q_m != 1 every SNR value is NaN with a stated reason (a single matched-source noise
figure does not describe a mismatched source). B_n = 0: N = 0, SNR undefined. T_sys = 0: SNR = +inf where P > 0, NaN
where P = 0. The 4.2 flags are copied, never cleared; an optional band centre adds a band-containment indicator.
Thermal noise only; classical density for every power; one common B_n for all stages; T_a is an input.

NUMERICS. Relative error bounds of T_e, T_sys, N_in and N_out (record section 3.9) and an absolute bound of the
coherent SNR from the 4.1 phasor bound; numerical error with respect to the selected model only. Inputs are limited
to a domain in which every intermediate is a normal float or exactly zero.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import provenance as pv
from . import rx_chain as rc
from . import transmitter as tx

BOLTZMANN_J_PER_K = 1.380649e-23        # SI 2019, exact
PLANCK_J_S = 6.62607015e-34             # SI 2019, exact
T0_K = 290.0                            # reference temperature of the noise-figure definition
TEMPERATURE_RANGE_K = (1.0e-6, 1.0e9)   # input temperatures: 0 or inside this range
NF_RANGE_DB = (1.0e-9, 100.0)           # noise figures: 0 or inside this range
BANDWIDTH_RANGE_HZ = (1.0e-3, 1.0e13)   # B_n: 0 or inside this range
CENTER_MAX_HZ = 1.0e13
CENTER_MIN_HZ = 1.0e-3                  # resolution R4.3-03: f_c in [1e-3, 1e13] Hz
TE_CONVERSION_MAX_K = T0_K * 1.0e10     # noise_figure_db_from_temperature domain (NF <= 100 dB)
KINDS = ("active", "passive")

_EPS = float(np.finfo(float).eps)
_U = _EPS / 2.0
_SAFETY = 1.0 + 2.0 ** -40
_TINY = 2.0 ** -960
_LN10 = math.log(10.0)
_LN10_10 = _LN10 / 10.0
_G_MIN = 10.0 ** (-rc.STAGE_GAIN_DB_MAX / 10.0)

UNITS = {
    "noise_bandwidth_hz": "Hz (one-sided passband equivalent noise bandwidth)", "antenna_temperature_k": "K",
    "stage_gain": "1 (power ratio)", "stage_noise_temperature_k": "K (input-referred, of that stage)",
    "stage_noise_factor": "1", "stage_contribution_k": "K (referred to the antenna port)",
    "stage_output_noise_power_w": "W (in B_n)", "receiver_noise_temperature_k": "K", "noise_factor": "1",
    "noise_figure_db": "dB", "system_noise_temperature_k": "K", "input_noise_psd_w_hz": "W/Hz (one-sided)",
    "input_noise_power_w": "W", "total_gain": "1 (power ratio)", "output_noise_psd_w_hz": "W/Hz (one-sided)",
    "output_noise_power_w": "W", "input_envelope_mean_square_w": "W (E|n_b|^2, b in W^0.5, P = |b|^2 / 2)",
    "output_envelope_mean_square_w": "W (E|n_b|^2)", "output_envelope_mean_square_v2": "V^2 (E|n_v|^2 across R_M)",
    "output_quadrature_variance_w": "W", "output_quadrature_variance_v2": "V^2",
    "output_noise_voltage_rms_v": "V (RMS of the real waveform across R_M)",
    "signal_power_coherent_w": "W (available)", "snr_rf_coherent": "1", "snr_rf_coherent_db": "dB",
    "snr_rf_coherent_error_bound": "1 (absolute)", "snr_rf_target": "1", "snr_rf_target_db": "dB",
    "snr_rf_incoherent_sum": "1", "signal_outside_band": "bool", "snr_out_of_domain": "bool",
    "rel_bounds": "1 (relative)",
}
CONVENTIONS = {
    "psd": ("one-sided S+(f) = k T on f > 0 (equivalently two-sided k T / 2 on all f); classical density for every "
            "noise power; N = k T G B_n with B_n = int_0^inf |H|^2 df / max|H|^2 (record 3.2)"),
    "noise_bandwidth": ("B_n: idealized RF front-end equivalent noise bandwidth of the whole linear chain, an input; "
                        "one common B_n for all stages; NOT the Stage 6 IF filter bandwidth; Richards (2.78) "
                        "integrates the lowpass-equivalent response, a real passband over (-inf, inf) would double N"),
    "envelope": ("peak convention x = Re{x e^{j phi}}, P = E|x|^2 / 2 for signal AND noise: E|n|^2 = 2 k T_sys B_n G, "
                 "each quadrature variance k T_sys B_n G (circular envelope); Richards' k T / 2 per channel belongs to "
                 "a power-normalized envelope (3.01 dB different)"),
    "noise_figure": "F = 10^(NF/10) defined with a matched source at T0 = 290 K; T_e = (F - 1) T0; F - 1 via expm1",
    "passive": "matched passive loss L = 1/G at physical T_p: T_e = (L - 1) T_p; F = 1 + (L - 1) T_p / T0; G > 1 refused",
    "cascade": ("T_e = sum_k T_e,k / prod_{j<k} G_j (order matters); F = 1 + T_e / T0 = Friis; stage noises "
                "uncorrelated; matched interfaces; noise specs must match the 4.2 stages by number, name and order"),
    "temperatures": ("T_a antenna-port temperature (antenna losses included, input); T_e receiver equivalent input "
                     "temperature; T_sys = T_a + T_e at the antenna port; T_p physical temperature of passive parts; "
                     "T0 a reference, not a physical temperature; the defaults T_a = 290 K and T_p = 290 K are EXAMPLE "
                     "assumptions numerically equal to T0: state T_a explicitly"),
    "antenna_efficiency": ("antenna_port_temperature: T_a = e_r T_ext + (1 - e_r) T_p (DERIVED); e_r is NOT inferred "
                           "from G_r; G_r of 4.1 already contains e_r (G = e_r D): do not also add an antenna-loss stage"),
    "snr": ("SNR_RF = P_av / (k T_sys B_n) at the antenna port; coherent (|b_av|^2 / 2), per target and incoherent sum "
            "reported separately; equal for one target. Two components with constant amplitudes and a constant "
            "frequency difference: the coherent power beats at |f_echo,1 - f_echo,2| and the cross term averages to "
            "zero over an integer number of beat periods (then the time average equals the incoherent sum). Not in "
            "general: time-varying amplitudes (A_e0(f) along a chirp, motion), varying frequency differences (moving "
            "targets, chirp segments, jumps) or non-integer windows give an approximate or no equality (record 4.4 "
            "section 2.2); also equal in expectation under independent uniform phases"),
    "mismatch": ("q_m != 1: SNR undefined (NaN, reason); a matched-source F does not describe a mismatched source "
                 "(noise parameters not modelled); q_p reduces the signal only"),
    "limits": "B_n = 0: N = 0, SNR undefined; T_sys = 0: SNR +inf where P > 0, NaN where P = 0",
    "band": ("if passband_center_hz is given, an instant is flagged when any f_echo,i lies outside "
             "[f_c - B_n/2, f_c + B_n/2] (necessary, not sufficient, instant-wise: containing a whole sweep needs "
             "B_n >= its frequency excursion); not evaluated otherwise; an instant with undefined (NaN) f_echo is not "
             "flagged (its SNR is already NaN)"),
    "planck": ("classical k T used for every power; Planck ratio x/(e^x - 1) (Richards (2.76), no zero-point term) "
               "reported as a diagnostic at the highest relevant frequency and lowest positive INPUT temperature (T_a and "
               "passive T_p; equivalent temperatures of active stages excluded); never aborts the SNR computation"),
    "validity": "4.2 flags copied unchanged; snr_out_of_domain = out_of_domain_any OR band flag; not a validity certificate",
    "error_bound": ("numerical only (record 3.9): per stage eta = (4(1+y)+3)u from NF (y = NF ln10/10), 0 from T_e, "
                    "3u passive; term eta_k + k u; T_e 1.01 [max + (M-1)u]; T_sys +u; N_in +3u; N_out +(M+1)u; all x 1.01; "
                    "platform assumption: log, expm1, log1p within 1 ulp"),
}


# ----------------------------------------------------------------------------- validators
def _temperature(x, name):
    v = tx._real_scalar(x, name)
    if v == 0.0:
        return 0.0
    lo, hi = TEMPERATURE_RANGE_K
    if not (lo <= v <= hi):
        raise ValueError(f"{name} must be 0 or in [{lo:g}, {hi:g}] K (got {v}); numerical domain, record 3.9")
    return v + 0.0


def _nf(x, name="noise_figure_db"):
    v = tx._real_scalar(x, name)
    if v == 0.0:
        return 0.0
    lo, hi = NF_RANGE_DB
    if not (lo <= v <= hi):
        raise ValueError(f"{name} must be 0 or in [{lo:g}, {hi:g}] dB (got {v}); record 3.9")
    return v + 0.0


def _bandwidth(x, name="noise_bandwidth_hz"):
    v = tx._real_scalar(x, name)
    if v == 0.0:
        return 0.0
    lo, hi = BANDWIDTH_RANGE_HZ
    if not (lo <= v <= hi):
        raise ValueError(f"{name} must be 0 or in [{lo:g}, {hi:g}] Hz (got {v}); record 3.9")
    return v + 0.0


def _nonneg(x, name):
    v = tx._real_scalar(x, name)
    if v < 0.0:
        raise ValueError(f"{name} must be >= 0 (got {v})")
    return v + 0.0


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


# ----------------------------------------------------------------------------- thermal noise
def thermal_psd_classical(temperature_k):
    """k T [W/Hz]: one-sided classical (white) available noise density, Richards (2.77). T >= 0, finite."""
    return BOLTZMANN_J_PER_K * _nonneg(temperature_k, "temperature_k")


def _x(f, T):
    """x = h f / (k T) computed as (h f / k) / T, so that k T never underflows (resolution R4.3-03). x may underflow
    to 0 (then the classical limit holds) or overflow to +inf (then the Planck density is 0)."""
    return ((PLANCK_J_S * f) / BOLTZMANN_J_PER_K) / T


def planck_ratio(frequency_hz, temperature_k):
    """S_Planck / (k T) = x / (e^x - 1), x = h f / (k T) (Richards (2.76), no zero-point term). f = 0 -> 1; T = 0 -> 0;
    x underflowing to 0 -> 1 (classical limit); x = +inf -> 0; never raises for finite f, T >= 0."""
    f = _nonneg(frequency_hz, "frequency_hz")
    T = _nonneg(temperature_k, "temperature_k")
    if f == 0.0:
        return 1.0
    if T == 0.0:
        return 0.0
    x = _x(f, T)
    if x == 0.0:
        return 1.0
    if math.isinf(x):
        return 0.0
    if x > 700.0:
        return x * math.exp(-x)
    return x / math.expm1(x)


def thermal_psd_planck(temperature_k, frequency_hz):
    """h f / (e^{hf/kT} - 1) = k T * planck_ratio(f, T) [W/Hz], Richards (2.76): one-sided, available, no zero-point
    term. f = 0 -> k T. Computed through the ratio so that an underflowing h f never yields 0 in the classical limit
    (resolution R4.3-03)."""
    T = _nonneg(temperature_k, "temperature_k")
    return BOLTZMANN_J_PER_K * T * planck_ratio(frequency_hz, T)


# ----------------------------------------------------------------------------- noise figure and temperatures
def noise_factor_from_db(nf_db):
    """F = 10^(NF/10); NF in {0} U [1e-9, 100] dB."""
    return 10.0 ** (_nf(nf_db) / 10.0)


def noise_temperature_from_db(nf_db):
    """T_e = (F - 1) T0 = T0 expm1(NF ln10 / 10) [K] (no cancellation for small NF)."""
    return T0_K * math.expm1(_nf(nf_db) * _LN10_10)


def noise_figure_db_from_temperature(noise_temperature_k):
    """NF = 10 log10(1 + T_e / T0) [dB], computed with log1p; 0 <= T_e <= T0 1e10."""
    v = tx._real_scalar(noise_temperature_k, "noise_temperature_k")
    if not (0.0 <= v <= TE_CONVERSION_MAX_K):
        raise ValueError(f"noise_temperature_k must lie in [0, {TE_CONVERSION_MAX_K:g}] K (got {v})")
    return 10.0 * math.log1p(v / T0_K) / _LN10


def passive_noise_temperature(gain, physical_temperature_k):
    """T_e = (1/G - 1) T_p = ((1 - G)/G) T_p [K] for a matched passive loss with power gain 1e-30 <= G <= 1."""
    g = tx._real_scalar(gain, "gain")
    if not (_G_MIN <= g <= 1.0):
        raise ValueError(f"a passive gain must satisfy {_G_MIN:g} <= G <= 1 (got {g})")
    return ((1.0 - g) / g) * _temperature(physical_temperature_k, "physical_temperature_k")


def antenna_port_temperature(external_temperature_k, radiation_efficiency, physical_temperature_k):
    """T_a = e_r T_ext + (1 - e_r) T_p [K] (DERIVED, record 3.4): a lossless antenna seeing T_ext followed by its ohmic
    loss 1/e_r at T_p. e_r is an explicit input, never inferred from the gain. The 4.1 gain G_r = e_r D already
    contains e_r: with this T_a, do not also add an antenna-loss stage to the chain (double counting)."""
    Te = _temperature(external_temperature_k, "external_temperature_k")
    e = tx._real_scalar(radiation_efficiency, "radiation_efficiency")
    if not (0.0 <= e <= 1.0):
        raise ValueError(f"radiation_efficiency must lie in [0, 1] (got {e})")
    Tp = _temperature(physical_temperature_k, "physical_temperature_k")
    return e * Te + (1.0 - e) * Tp


def equivalent_noise_bandwidth(frequency_hz, power_response):
    """B_n = int_0^inf |H|^2 df / max|H|^2 [Hz] from positive-frequency samples of a real passband power response
    (trapezoidal rule; teaching helper; the quadrature error is NOT bounded). Frequencies >= 0, strictly increasing."""
    f = np.asarray(frequency_hz, dtype=float)
    h2 = np.asarray(power_response, dtype=float)
    if f.ndim != 1 or h2.shape != f.shape or f.size < 2:
        raise ValueError("frequency_hz and power_response must be 1-D arrays of the same length >= 2")
    if not (np.all(np.isfinite(f)) and np.all(np.isfinite(h2))):
        raise ValueError("non-finite samples")
    if np.any(f < 0.0) or np.any(np.diff(f) <= 0.0):
        raise ValueError("frequency_hz must be >= 0 and strictly increasing (one-sided passband)")
    if np.any(h2 < 0.0) or not np.max(h2) > 0.0:
        raise ValueError("power_response must be >= 0 with a positive maximum")
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trap(h2, f) / np.max(h2))


# ----------------------------------------------------------------------------- configuration
@dataclass(frozen=True)
class StageNoise:
    """Noise of one 4.2 stage, identified by the stage NAME (gains come only from the RxStage; no duplication).
    kind 'active': exactly one of noise_figure_db (matched source at T0) or noise_temperature_k (T_e);
    kind 'passive': physical_temperature_k (T_e = (1/G - 1) T_p with the stage's own G <= 1)."""
    name: str
    kind: str
    noise_figure_db: float | None = None
    noise_temperature_k: float | None = None
    physical_temperature_k: float | None = None

    def __post_init__(self):
        if not isinstance(self.name, str):
            raise TypeError("name must be a str")
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS} (got {self.kind!r})")
        nf, te, tp = self.noise_figure_db, self.noise_temperature_k, self.physical_temperature_k
        if self.kind == "active":
            if tp is not None:
                raise ValueError("an active stage takes noise_figure_db or noise_temperature_k, not a physical temperature")
            if (nf is None) == (te is None):
                raise ValueError("an active stage needs exactly one of noise_figure_db, noise_temperature_k")
            if nf is not None:
                object.__setattr__(self, "noise_figure_db", _nf(nf))
            else:
                object.__setattr__(self, "noise_temperature_k", _temperature(te, "noise_temperature_k"))
        else:
            if nf is not None or te is not None:
                raise ValueError("a passive stage takes only physical_temperature_k (its T_e follows from its gain)")
            if tp is None:
                raise ValueError("a passive stage needs physical_temperature_k")
            object.__setattr__(self, "physical_temperature_k", _temperature(tp, "physical_temperature_k"))

    @classmethod
    def active_nf(cls, name, nf_db) -> "StageNoise":
        return cls(name, "active", noise_figure_db=nf_db)

    @classmethod
    def active_te(cls, name, te_k) -> "StageNoise":
        return cls(name, "active", noise_temperature_k=te_k)

    @classmethod
    def passive(cls, name, t_p_k=290.0) -> "StageNoise":
        return cls(name, "passive", physical_temperature_k=t_p_k)


@dataclass(frozen=True)
class NoiseConfig:
    """B_n [Hz] (required), T_a [K] (antenna-port temperature), per-stage noise in chain order, optional band centre
    f_c [Hz] for the band-containment indicator (f_c >= B_n / 2)."""
    noise_bandwidth_hz: float
    antenna_temperature_k: float = 290.0
    stage_noise: tuple = ()
    passband_center_hz: float | None = None

    def __post_init__(self):
        B = _bandwidth(self.noise_bandwidth_hz)
        object.__setattr__(self, "noise_bandwidth_hz", B)
        object.__setattr__(self, "antenna_temperature_k", _temperature(self.antenna_temperature_k, "antenna_temperature_k"))
        items = tuple(self.stage_noise)
        for it in items:
            if not isinstance(it, StageNoise):
                raise TypeError("stage_noise must contain StageNoise items")
        object.__setattr__(self, "stage_noise", items)
        if self.passband_center_hz is not None:
            fc = tx._real_scalar(self.passband_center_hz, "passband_center_hz")
            if not (CENTER_MIN_HZ <= fc <= CENTER_MAX_HZ):
                raise ValueError(f"passband_center_hz must lie in [{CENTER_MIN_HZ:g}, {CENTER_MAX_HZ:g}] Hz (got {fc})")
            if fc < B / 2.0:
                raise ValueError("passband_center_hz must be >= B_n / 2 (the band cannot extend below 0 Hz)")
            object.__setattr__(self, "passband_center_hz", fc + 0.0)


# ----------------------------------------------------------------------------- budget
@dataclass(frozen=True)
class NoiseBudget:
    """Matched-source noise budget of a 4.2 chain (record 3.4-3.6). Per-stage arrays shape (M,). SYNTHETIC."""
    chain: rc.ReceiverChainConfig
    noise: NoiseConfig
    stage_names: tuple
    stage_gain: np.ndarray
    stage_noise_temperature_k: np.ndarray
    stage_noise_factor: np.ndarray
    stage_contribution_k: np.ndarray
    stage_output_noise_power_w: np.ndarray
    receiver_noise_temperature_k: float
    noise_factor: float
    noise_figure_db: float
    antenna_temperature_k: float
    system_noise_temperature_k: float
    noise_bandwidth_hz: float
    input_noise_psd_w_hz: float
    input_noise_power_w: float
    total_gain: float
    output_noise_psd_w_hz: float
    output_noise_power_w: float
    reference_impedance_ohm: float
    output_impedance_ohm: float
    input_envelope_mean_square_w: float
    output_envelope_mean_square_w: float
    output_envelope_mean_square_v2: float
    output_quadrature_variance_w: float
    output_quadrature_variance_v2: float
    output_noise_voltage_rms_v: float
    receiver_noise_temperature_rel_bound: float
    system_noise_temperature_rel_bound: float
    input_noise_rel_bound: float
    output_noise_rel_bound: float
    matched_source_assumed: bool = True
    units: dict = field(default_factory=lambda: dict(UNITS))
    conventions: dict = field(default_factory=lambda: dict(CONVENTIONS))
    provenance: dict = field(default_factory=dict)
    label: str = "SYNTHETIC"
    scope: str = ("matched-source receiver noise budget: temperatures, noise figure, cascade, noise power and PSD in "
                  "B_n, peak-envelope statistics; defined quantities only, no noise waveform")


def _stage_te(stage, item):
    """(T_e [K], relative bound) of one stage (record 3.4, 3.5, 3.9)."""
    if item.kind == "passive":
        g = stage.gain
        return ((1.0 - g) / g) * item.physical_temperature_k, 3.0 * _U
    if item.noise_figure_db is not None:
        y = item.noise_figure_db * _LN10_10
        return T0_K * math.expm1(y), (4.0 * (1.0 + y) + 3.0) * _U
    return item.noise_temperature_k, 0.0


def noise_budget(chain, noise) -> NoiseBudget:
    """Noise budget of a 4.2 ReceiverChainConfig for a NoiseConfig whose stage_noise matches the stages by number,
    name and order (record section 4). Assumes a matched source (q_m = 1)."""
    if not isinstance(chain, rc.ReceiverChainConfig):
        raise TypeError("chain must be a rx_chain.ReceiverChainConfig")
    if not isinstance(noise, NoiseConfig):
        raise TypeError("noise must be a NoiseConfig")
    stages, items = chain.stages, noise.stage_noise
    if len(items) != len(stages):
        raise ValueError(f"stage_noise has {len(items)} items but the chain has {len(stages)} stages")
    for k, (s, it) in enumerate(zip(stages, items)):
        if it.name != s.name:
            raise ValueError(f"stage_noise item {k} is {it.name!r} but chain stage {k} is {s.name!r} (identity and "
                             f"order must match the gain chain)")
        if it.kind == "passive" and s.gain > 1.0:
            raise ValueError(f"stage {s.name!r} is declared passive but has power gain {s.gain} > 1")
    M = len(stages)
    Ta, B = noise.antenna_temperature_k, noise.noise_bandwidth_hz
    te, eta, F, contrib, term_eta, n_stage = [], [], [], [], [], []
    P, tot = 1.0, 0.0
    kB = BOLTZMANN_J_PER_K * B
    for k, (s, it) in enumerate(zip(stages, items)):
        t_k, e_k = _stage_te(s, it)
        te.append(t_k)
        eta.append(e_k)
        F.append(1.0 + t_k / T0_K)
        c = t_k / P
        contrib.append(c)
        term_eta.append(e_k + (k + 1) * _U)
        tot += c
        P *= s.gain
        n_stage.append(kB * (Ta + tot) * P)
    eta_te = 1.01 * (max(term_eta, default=0.0) + max(M - 1, 0) * _U)
    Tsys = Ta + tot
    eta_sys = 1.01 * (eta_te + _U)
    psd_in = BOLTZMANN_J_PER_K * Tsys
    N_in = psd_in * B
    eta_in = 1.01 * (eta_sys + 3.0 * _U)
    G = chain.total_gain
    N_out = N_in * G
    eta_out = 1.01 * (eta_in + (M + 1) * _U)
    R0, RM = chain.reference_impedance_ohm, chain.output_impedance_ohm
    arr = lambda v: _ro(np.array(v, dtype=float))
    return NoiseBudget(
        chain=chain, noise=noise, stage_names=tuple(s.name for s in stages),
        stage_gain=arr([s.gain for s in stages]), stage_noise_temperature_k=arr(te), stage_noise_factor=arr(F),
        stage_contribution_k=arr(contrib), stage_output_noise_power_w=arr(n_stage),
        receiver_noise_temperature_k=tot, noise_factor=1.0 + tot / T0_K,
        noise_figure_db=10.0 * math.log1p(tot / T0_K) / _LN10, antenna_temperature_k=Ta,
        system_noise_temperature_k=Tsys, noise_bandwidth_hz=B, input_noise_psd_w_hz=psd_in, input_noise_power_w=N_in,
        total_gain=G, output_noise_psd_w_hz=psd_in * G, output_noise_power_w=N_out, reference_impedance_ohm=R0,
        output_impedance_ohm=RM, input_envelope_mean_square_w=2.0 * N_in, output_envelope_mean_square_w=2.0 * N_out,
        output_envelope_mean_square_v2=(2.0 * RM) * N_out, output_quadrature_variance_w=N_out,
        output_quadrature_variance_v2=RM * N_out, output_noise_voltage_rms_v=math.sqrt(RM * N_out),
        receiver_noise_temperature_rel_bound=eta_te, system_noise_temperature_rel_bound=eta_sys,
        input_noise_rel_bound=eta_in, output_noise_rel_bound=eta_out, provenance=pv.describe())


# ----------------------------------------------------------------------------- RF SNR
@dataclass(frozen=True)
class NoiseResult:
    """RF SNR referred to the antenna port for a 4.2 ChainResult (record 3.7, 3.8). Scene arrays shape(t); per-target
    arrays (N,) + shape(t). SYNTHETIC. For q_m != 1 the SNR values and the noise powers of this object are NaN, but
    `budget` still holds the MATCHED-SOURCE budget (matched_source_assumed = True): a signal power divided by
    budget.input_noise_power_w is NOT a valid SNR for a mismatched source."""
    budget: NoiseBudget
    t_s: np.ndarray
    matched_source: bool
    snr_defined: bool
    snr_undefined_reason: str
    input_noise_power_w: float
    output_noise_power_w: float
    signal_power_coherent_w: np.ndarray
    snr_rf_coherent: np.ndarray
    snr_rf_coherent_db: np.ndarray
    snr_rf_coherent_error_bound: np.ndarray
    snr_rf_target: np.ndarray
    snr_rf_target_db: np.ndarray
    snr_rf_incoherent_sum: np.ndarray
    band_evaluated: bool
    signal_outside_band: np.ndarray
    snr_out_of_domain: np.ndarray
    uncertain: np.ndarray
    domain_defined_all: np.ndarray
    out_of_domain_any: np.ndarray
    domain_evaluated: dict
    planck_check: dict | None
    units: dict = field(default_factory=lambda: dict(UNITS))
    conventions: dict = field(default_factory=lambda: dict(CONVENTIONS))
    provenance: dict = field(default_factory=dict)
    label: str = "SYNTHETIC"
    scope: str = ("RF SNR referred to the antenna port in the stated noise bandwidth B_n, from available powers; NOT the "
                  "SNR after a mixer, IF filter or processing, NOT detection performance, NOT a measured noise spectrum; "
                  "no noise waveform")


def _db(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(x)


def rf_snr(chain_result, noise) -> NoiseResult:
    """RF SNR of a 4.2 ChainResult with a NoiseConfig (record section 4)."""
    if not isinstance(chain_result, rc.ChainResult):
        raise TypeError("chain_result must be a rx_chain.ChainResult")
    b = noise_budget(chain_result.chain, noise)
    p = chain_result.port
    t = np.asarray(chain_result.t_s, dtype=float)
    qm = float(p.antenna.mismatch)
    matched = qm == 1.0
    B = noise.noise_bandwidth_hz
    if not matched:
        reason = (f"q_m = {qm} != 1: mismatch; a matched-source noise figure does not describe the noise of a "
                  "mismatched source (record 3.8)")
    elif B == 0.0:
        reason = "B_n = 0: no signal can lie inside a zero-width noise band; SNR_RF undefined (record 3.8)"
    else:
        reason = ""
    defined = reason == ""
    Nin = b.input_noise_power_w

    def ratio(P):
        P = np.asarray(P, dtype=float)
        if not defined:
            return np.full(P.shape, np.nan)
        if Nin > 0.0:
            return P / Nin
        return np.where(P > 0.0, np.inf, np.nan)

    Pc = np.asarray(p.coherent_available_power_w, dtype=float)
    snr_c, snr_i, snr_s = ratio(Pc), ratio(p.available_power_w), ratio(p.incoherent_available_power_w)

    # absolute bound of the coherent SNR (record 3.9)
    if defined and Nin > 0.0:
        bm = np.abs(np.asarray(p.available_phasor, dtype=complex))
        eb = np.asarray(p.available_phasor_error_bound, dtype=float)
        eN = b.input_noise_rel_bound
        with np.errstate(invalid="ignore", over="ignore"):
            eP = _SAFETY * (bm * eb + 0.5 * eb * eb + 2.01 * _EPS * Pc)
            e = _SAFETY * ((eP + (Pc + eP) * eN / (1.0 - eN)) / Nin + _U * snr_c)
            bad = ~np.isfinite(snr_c) | ~np.isfinite(e) | ((Pc != 0.0) & (np.abs(Pc) < _TINY))
        e = np.where(bad, np.nan, e)
    else:
        e = np.full(t.shape, np.nan)

    # band containment (necessary instant-wise condition)
    fe = np.asarray(p.echo_frequency_hz, dtype=float)
    fc = noise.passband_center_hz
    if fc is not None:
        lo, hi = fc - B / 2.0, fc + B / 2.0
        with np.errstate(invalid="ignore"):
            outside = (fe < lo) | (fe > hi)
    else:
        outside = np.zeros(fe.shape, dtype=bool)
    ood_any = np.asarray(chain_result.out_of_domain_any, dtype=bool)
    snr_ood = ood_any | np.any(outside, axis=0)

    # Planck diagnostic at the highest relevant frequency and lowest positive input temperature (T_a, passive T_p)
    phys = [noise.antenna_temperature_k] + [it.physical_temperature_k for it in noise.stage_noise if it.kind == "passive"]
    pos = [x for x in phys if x > 0.0]
    if fc is not None:
        f_chk = fc + B / 2.0
    else:
        fin = fe[np.isfinite(fe)]
        f_chk = float(fin.max()) if fin.size else None
    if pos and f_chk is not None:
        T_chk = min(pos)
        r_ = planck_ratio(f_chk, T_chk)
        pc = {"f_hz": f_chk, "temperature_k": T_chk, "x": _x(f_chk, T_chk), "ratio": r_,
              "classical_relative_overestimate": (1.0 / r_ - 1.0) if r_ > 0.0 else math.inf}
    else:
        pc = None

    de = dict(chain_result.domain_evaluated)
    de["noise_band"] = fc is not None
    out = dict(t_s=t, signal_power_coherent_w=Pc, snr_rf_coherent=snr_c, snr_rf_coherent_db=_db(snr_c),
               snr_rf_coherent_error_bound=e, snr_rf_target=snr_i, snr_rf_target_db=_db(snr_i),
               snr_rf_incoherent_sum=snr_s, signal_outside_band=outside, snr_out_of_domain=snr_ood,
               uncertain=chain_result.uncertain, domain_defined_all=chain_result.domain_defined_all,
               out_of_domain_any=ood_any)
    out = {k_: _ro(v_) for k_, v_ in out.items()}
    return NoiseResult(
        budget=b, matched_source=matched, snr_defined=defined, snr_undefined_reason=reason,
        input_noise_power_w=Nin if matched else math.nan,
        output_noise_power_w=b.output_noise_power_w if matched else math.nan,
        band_evaluated=fc is not None, domain_evaluated=de, planck_check=pc, provenance=pv.describe(), **out)
