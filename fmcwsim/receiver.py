"""Stage 4 — Receiver (RX), increment 4.1: receive antenna and power at the receiver port. SYNTHETIC.

Record (derivation, conventions, predictions, tests): docs/reviews/4.1_receive_antenna_validation.md.

WHAT IT DOES. Converts the Stage 3 aperture-plane wave (`stage3.Stage3Result`, unchanged) into quantities at the port
of a receive antenna that is INDEPENDENT of the transmit antenna:
    A_e0(f) = lambda(f)^2 G_r(f) / (4 pi)     matched, co-polarized effective aperture [m^2]
              (Richards eq. (1.12), PDF p. 49, visually verified; lambda = c / f with c of the Stage 3 config)
    P_av,i  = Q_i q_p A_e0(f_echo,i)          available power [W]       (Richards (1.11) A_e = P / W)
    P_del,i = q_m P_av,i                      delivered power [W]
    b_av    = sum_i k_i a_i exp(-j L_i)       port power-wave phasor [W^0.5], k_i = sqrt(q_p A_e0(f_echo,i))
    b_del   = sqrt(q_m) b_av;  P = |b|^2 / 2 (peak convention of Stages 2-3)
q_p (polarization loss factor) and q_m (mismatch factor 1 - |Gamma_a|^2, Gamma_a relative to the reference
impedance of 4.2, load = R_ref) are explicit inputs in [0, 1] with ZERO phase: a PROJECT CONVENTION. The general form
A_e = e_r (1 - |Gamma|^2) PLF lambda^2 D / (4 pi) is attributed to Balanis (not in the library): UNVERIFIED SOURCE,
not relied on.

FREQUENCY LAWS (modelling choices, neither universal): 'constant_gain' G_r(f) = G_ref (A_e0 ~ f^-2);
'constant_aperture' A_e0 = lambda_ref^2 G_ref / (4 pi), G_r(f) = G_ref (f / f_ref)^2. They agree at f_ref.
Every frequency-dependent factor of target i is evaluated at ITS echo frequency f_echo,i = f_tx - offset_i
(Doppler included), not at the transmitted frequency. Per-target scaling happens BEFORE the summation.

WHAT IT IS NOT. b is a bookkeeping complex amplitude relative to the transmitted phase phi_TX(t) (as Stage 3's z):
it is NOT an IF or beat signal, NOT a mixer output, NOT a voltage (4.2), and carries no noise (4.3). Its time
variation at the offset frequencies is Stage 5 material.

DOMAIN. Quasi-stationary evaluation (no antenna dispersion; laws (a)/(b) satisfy the sqrt(S) and group-delay criteria
by construction, which says nothing about a real antenna). Far field: R >= 2 d^2 / lambda with d the LARGEST
dimension of a DECLARED aperture (RX and TX separately; 'ASSUMED' or 'MEASURED'); never inferred from the gain; not
evaluated when not declared; plus a floor R >= 10 lambda (project convention, review R4.1-01). Conservative
frequency f_hi = f_max (c + |v|) / (c - |v|). Antenna memory: optional
tau_a; instants within tau_a after a jump of f_echo,i are flagged OUT OF DOMAIN (A_e0 switches instantly in the
model). These indicators are separate from the Stage 3 numerical mask, which is unchanged.

NUMERICS. Stage 3 NaNs propagate (no port value where Stage 3 refuses the echo frequency, phase or amplitude).
error bounds bound the NUMERICAL error with respect to the selected model only (record section 3), never model error.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import provenance as pv
from . import radar_equation as rq
from . import stage3 as s3
from . import target as tg
from . import transmitter as tx
from . import waveform as wf

FOUR_PI = 4.0 * math.pi
_EPS = float(np.finfo(float).eps)
LAWS = ("constant_gain", "constant_aperture")
SIZE_SOURCES = ("ASSUMED", "MEASURED")
N_LAMBDA = 10.0          # far-field wavelength floor R >= N_LAMBDA lambda: PROJECT CONVENTION (review R4.1-01)

UNITS = {
    "t_s": "s", "echo_frequency_hz": "Hz", "echo_frequency_error_hz": "Hz", "wavelength_m": "m",
    "gain": "1 (linear power gain G_r at f_echo)", "effective_aperture_m2": "m^2", "available_aperture_m2": "m^2",
    "incident_power_density_w_m2": "W/m^2", "available_power_w": "W", "delivered_power_w": "W",
    "available_phasor": "W^0.5 (complex, relative to phi_TX(t))", "delivered_phasor": "W^0.5 (complex, relative to phi_TX(t))",
    "coherent_available_power_w": "W", "coherent_delivered_power_w": "W", "incoherent_available_power_w": "W",
    "incoherent_delivered_power_w": "W", "interference_available_w": "W", "interference_delivered_w": "W",
    "available_phasor_error_bound": "W^0.5", "delivered_phasor_error_bound": "W^0.5",
    "far_field_threshold_rx_m": "m", "far_field_threshold_tx_m": "m", "far_field_rx": "bool", "far_field_tx": "bool",
    "antenna_memory_flag": "bool", "out_of_domain": "bool", "uncertain": "bool", "domain_defined": "bool",
    "far_field_min_range_m": "m",
}
CONVENTIONS = {
    "effective_aperture": "A_e0 = lambda^2 G_r / (4 pi): matched, co-polarized (Richards (1.12)); lambda = c / f_echo",
    "available_power": "P_av = Q q_p A_e0 (Richards (1.11) read as available power for a matched antenna)",
    "delivered_power": "P_del = q_m P_av; q_m = 1 - |Gamma_a|^2 relative to R_ref, load R_ref (project definition)",
    "q_phase": "q_m and q_p carry zero phase (modelling choice)",
    "general_form_source": "e_r (1 - |Gamma|^2) PLF lambda^2 D / (4 pi): Balanis, UNVERIFIED SOURCE, not used",
    "phasor": "b = sum_i sqrt(q_p A_e0,i) a_i exp(-j L_i) [W^0.5]; P = |b|^2 / 2 (peak convention)",
    "echo_frequency": "f_echo,i = f_tx - offset_i = (1 - d tau_i / dt) f(t - tau_i) (Stage 3.3 definition)",
    "frequency_law": "constant_gain: G_r(f) = G_ref; constant_aperture: A_e0 = lambda_ref^2 G_ref / (4 pi)",
    "far_field": ("R_refl >= max(2 d^2 / lambda(f_hi), N_LAMBDA lambda(f_hi)), d = largest DECLARED aperture dimension, "
                  "f_hi = f_max (c+|v|)/(c-|v|). 2 d^2/lambda: Richards PDF p. 45 (conventional start of the far field); "
                  "the N_LAMBDA = 10 wavelength floor is a PROJECT CONVENTION (R >> lambda; source UNVERIFIED, Balanis not "
                  "available), added after review 4.1 R4.1-01; for d >= lambda/2, 2 d^2/lambda already implies R >= d. "
                  "Meaningless where domain_defined is False (range refused by Stage 3 or instant non-finite)"),
    "out_of_domain": "OR of the EVALUATED indicators, only where domain_defined; False elsewhere and where nothing is evaluated",
    "antenna_memory": "flag t if |f(t_e) - f(t_e - tau_e)| > S tau_e + J/2, t_e = t - tau_i, tau_e = tau_a (c+|v|)/(c-|v|)",
}


def _unit_interval(x, name: str) -> float:
    v = tx._real_scalar(x, name)
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"{name} must be in [0, 1] (got {v})")
    return v + 0.0


def _size(x, name: str):
    if x is None:
        return None
    v = tx._real_scalar(x, name)
    if not v > 0.0:
        raise ValueError(f"{name} must be > 0 or None (got {v})")
    return v


def _source(x, name: str) -> str:
    if x not in SIZE_SOURCES:
        raise ValueError(f"{name} must be one of {SIZE_SOURCES} (got {x!r})")
    return x


def _freq(f) -> np.ndarray:
    f = np.asarray(f, dtype=float)
    with np.errstate(invalid="ignore"):
        if np.any(np.isfinite(f) & ~(f > 0.0)):
            raise ValueError("frequencies must be > 0 (or NaN for a refused instant)")
    return f


@dataclass(frozen=True)
class ReceiveAntennaConfig:
    """Ideal receive antenna (boresight, one polarization, passive, linear, no delay or phase). gain: G_ref (linear,
    >= 0, radiation efficiency included) at f_ref_hz [Hz]; law: 'constant_gain' | 'constant_aperture'; mismatch q_m
    and polarization q_p in [0, 1] (zero phase); aperture_size_m: LARGEST dimension d [m] of the aperture, declared
    ('ASSUMED' or 'MEASURED'), used only for the far-field indicator, None = not evaluated; memory_s: antenna memory
    tau_a [s] for the out-of-domain indicator, None = not evaluated (no default value exists)."""
    gain: float
    f_ref_hz: float
    law: str = "constant_gain"
    mismatch: float = 1.0
    polarization: float = 1.0
    aperture_size_m: float | None = None
    aperture_size_source: str = "ASSUMED"
    memory_s: float | None = None

    def __post_init__(self):
        g = tx._real_scalar(self.gain, "gain")
        if g < 0.0:
            raise ValueError(f"gain must be >= 0 (got {g})")
        f = tx._real_scalar(self.f_ref_hz, "f_ref_hz")
        if not f > 0.0:
            raise ValueError(f"f_ref_hz must be > 0 (got {f})")
        if self.law not in LAWS:
            raise ValueError(f"law must be one of {LAWS} (got {self.law!r})")
        object.__setattr__(self, "gain", g + 0.0)
        object.__setattr__(self, "f_ref_hz", f)
        object.__setattr__(self, "mismatch", _unit_interval(self.mismatch, "mismatch"))
        object.__setattr__(self, "polarization", _unit_interval(self.polarization, "polarization"))
        object.__setattr__(self, "aperture_size_m", _size(self.aperture_size_m, "aperture_size_m"))
        _source(self.aperture_size_source, "aperture_size_source")
        if self.memory_s is not None:
            m = tx._real_scalar(self.memory_s, "memory_s")
            if m < 0.0:
                raise ValueError(f"memory_s must be >= 0 or None (got {m})")
            object.__setattr__(self, "memory_s", m + 0.0)

    @classmethod
    def from_dbi(cls, gain_dbi, f_ref_hz, **kw) -> "ReceiveAntennaConfig":
        """G_ref given in dBi (linear = 10**(dBi / 10))."""
        return cls(tx.db_to_power_ratio(tx._real_scalar(gain_dbi, "gain_dbi")), f_ref_hz, **kw)

    @classmethod
    def same_as_tx(cls, antenna_config, f_ref_hz, **kw) -> "ReceiveAntennaConfig":
        """The Stage 2 transmit antenna used to receive (reciprocity): G_r(f) = G_t, i.e. law 'constant_gain'."""
        if kw.get("law", "constant_gain") != "constant_gain":
            raise ValueError("the Stage 2 antenna has a frequency-independent gain: reciprocity gives 'constant_gain'")
        kw["law"] = "constant_gain"
        return cls(float(antenna_config.gain), f_ref_hz, **kw)

    # ---- frequency laws (f [Hz] array or scalar; NaN stays NaN)
    def _kappa(self, q=1.0) -> float:
        return math.sqrt(q * self.gain / FOUR_PI)

    def gain_at(self, f, c=tg.C0) -> np.ndarray:
        """G_r(f) (linear)."""
        f = _freq(f)
        tg._speed(c)
        if self.law == "constant_gain":
            return np.where(np.isfinite(f), self.gain, np.nan)
        return self.gain * (f / self.f_ref_hz) ** 2

    def effective_aperture(self, f, c=tg.C0) -> np.ndarray:
        """A_e0(f) = lambda^2 G_r / (4 pi) [m^2], matched and co-polarized; lambda = c / f."""
        f = _freq(f)
        c = tg._speed(c)
        if self.law == "constant_gain":
            lam = c / f
            return lam * lam * self.gain / FOUR_PI
        lam = c / self.f_ref_hz
        return np.where(np.isfinite(f), lam * lam * self.gain / FOUR_PI, np.nan)

    def available_aperture(self, f, c=tg.C0) -> np.ndarray:
        """q_p A_e0(f) [m^2]."""
        return self.polarization * self.effective_aperture(f, c)

    def port_scale(self, f, c=tg.C0) -> np.ndarray:
        """k(f) = sqrt(q_p A_e0(f)) [m], computed as lambda sqrt(q_p G / (4 pi))."""
        f = _freq(f)
        c = tg._speed(c)
        kap = self._kappa(self.polarization)
        if self.law == "constant_gain":
            return (c / f) * kap
        return np.where(np.isfinite(f), (c / self.f_ref_hz) * kap, np.nan)


def scaled_phasor_bound(k, a, eb_z, dk, n_targets: int) -> np.ndarray:
    """Absolute bound [W^0.5] on |b_computed - b_exact| for b = sum_i k_i w_i (record section 3):
    (1 + 2^-40) [ max_i k_i (1 + 16 eps) eb_z + sum_i a_i (|dk_i| + 16 eps k_i) + (2N + 8) eps sum_i k_i a_i ].
    k, a, dk: shape (N,) + shape(eb_z); eb_z: the Stage 3 bound (sum of per-target errors) [W^0.5/m]."""
    eb_z = np.asarray(eb_z, dtype=float)
    N = int(n_targets)
    if N == 0:
        return np.where(np.isnan(eb_z), np.nan, 0.0)
    k, a, dk = (np.asarray(x, dtype=float) for x in (k, a, dk))
    s1 = np.max(k, axis=0) * (1.0 + 16.0 * _EPS) * eb_z
    s2 = np.sum(a * (np.abs(dk) + 16.0 * _EPS * k), axis=0)
    s3_ = (2 * N + 8) * _EPS * np.sum(k * a, axis=0)
    return (1.0 + 2.0 ** -40) * (s1 + s2 + s3_)


@dataclass(frozen=True)
class PortResult:
    """Port quantities of increment 4.1 on the Stage 3 instants. Per-target arrays (N,) + shape(t) in the input
    order of the Stage 3 targets; scene arrays shape(t). Every number is SYNTHETIC."""
    stage3: s3.Stage3Result
    antenna: ReceiveAntennaConfig
    t_s: np.ndarray
    echo_frequency_hz: np.ndarray
    echo_frequency_error_hz: np.ndarray
    wavelength_m: np.ndarray
    gain: np.ndarray
    effective_aperture_m2: np.ndarray
    available_aperture_m2: np.ndarray
    incident_power_density_w_m2: np.ndarray
    available_power_w: np.ndarray
    delivered_power_w: np.ndarray
    available_phasor: np.ndarray
    delivered_phasor: np.ndarray
    coherent_available_power_w: np.ndarray
    coherent_delivered_power_w: np.ndarray
    incoherent_available_power_w: np.ndarray
    incoherent_delivered_power_w: np.ndarray
    interference_available_w: np.ndarray
    interference_delivered_w: np.ndarray
    available_phasor_error_bound: np.ndarray
    delivered_phasor_error_bound: np.ndarray
    uncertain: np.ndarray
    far_field_rx: np.ndarray | None
    far_field_tx: np.ndarray | None
    far_field_threshold_rx_m: np.ndarray | None
    far_field_threshold_tx_m: np.ndarray | None
    far_field_min_range_m: np.ndarray | None
    domain_defined: np.ndarray
    antenna_memory_flag: np.ndarray | None
    out_of_domain: np.ndarray
    domain_evaluated: dict
    declared_sizes: dict
    quasi_stationary: dict
    units: dict = field(default_factory=lambda: dict(UNITS))
    conventions: dict = field(default_factory=lambda: dict(CONVENTIONS))
    provenance: dict = field(default_factory=dict)
    label: str = "SYNTHETIC"
    scope: str = ("power and power-wave phasor at the receive-antenna port, relative to the transmitted phase; NOT a "
                  "voltage, NOT an IF or beat signal, NOT a mixer output, no noise, no filter, no sampling")


def _ro(a):
    if a is None:
        return None
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _per_target(values, ndim):
    return np.asarray(values, dtype=float).reshape((-1,) + (1,) * ndim)


def _jump_structure(w):
    """(S_max [Hz/s], smallest jump J [Hz], shortest segment [s]) of the frequency law, or None if f never jumps."""
    if isinstance(w, wf.LinearFMWaveform):
        if w.cfg.waveform == "triangle":
            return None
        return w.cfg.slope, w.cfg.B, wf.shortest_segment(w.cfg)
    if isinstance(w, wf.SteppedFrequencyWaveform):
        return None if w.N == 1 else (0.0, w.df, w.T_step)
    return None


def _memory_flags(w, t, tau, speeds, c, tau_a):
    N = tau.shape[0]
    js = _jump_structure(w)
    if js is None or N == 0:
        return np.zeros(tau.shape, dtype=bool)
    S, J, L_min = js
    out = np.zeros(tau.shape, dtype=bool)
    for i in range(N):
        v = abs(float(speeds[i]))
        win = tau_a * ((c + v) / (c - v)) if v else tau_a
        if not win < 0.5 * L_min:
            raise ValueError(f"antenna memory window {win} s is not below half the shortest segment {L_min} s")
        if S > 0.0 and not win < J / (4.0 * S):
            raise ValueError(f"antenna memory window {win} s is not below J / (4 S) = {J / (4.0 * S)} s")
        te = t - tau[i]
        with np.errstate(invalid="ignore"):
            d = np.abs(w.inst_frequency(te) - w.inst_frequency(te - win))
            out[i] = d > S * win + 0.5 * J
    return out


def port_quantities(stage3_result, antenna, *, tx_aperture_size_m=None,
                    tx_aperture_size_source: str = "ASSUMED") -> PortResult:
    """Receive-antenna port quantities of a Stage 3 result (record 4.1, section 4). tx_aperture_size_m: LARGEST
    dimension [m] of the transmit aperture, declared ('ASSUMED' or 'MEASURED'), for the TX far-field indicator."""
    if not isinstance(stage3_result, s3.Stage3Result):
        raise TypeError("stage3_result must be a stage3.Stage3Result")
    if not isinstance(antenna, ReceiveAntennaConfig):
        raise TypeError("antenna must be a ReceiveAntennaConfig")
    d_tx = _size(tx_aperture_size_m, "tx_aperture_size_m")
    _source(tx_aperture_size_source, "tx_aperture_size_source")
    r, A = stage3_result, antenna
    cfg = r.config
    w, c = cfg.waveform, float(cfg.c)
    t = np.asarray(r.t_s, dtype=float)
    N = len(cfg.targets)
    nd = t.ndim
    T_rep = float(w.T_rep) if math.isfinite(float(w.T_rep)) else 0.0
    S_max = float(w.cfg.slope) if isinstance(w, wf.LinearFMWaveform) else 0.0
    f_max = float(w.f_max)

    # ---- echo frequency and its numerical error (record section 3)
    fe = r.tx_frequency_hz - r.frequency_offsets_hz                                   # (N,) + shape(t)
    tau = np.asarray(r.delays_s, dtype=float)
    R_ref = _per_target([s.range_m for s in cfg.targets], nd)
    v_abs = _per_target([abs(s.velocity_mps) for s in cfg.targets], nd)
    t_ref = _per_target([abs(s.t_ref_s) for s in cfg.targets], nd)
    at = np.abs(t)
    with np.errstate(invalid="ignore"):
        D = _EPS * np.maximum(at, T_rep + tau)
        dtau = 8.0 * _EPS * (tau + (R_ref + v_abs * (at + t_ref + T_rep)) / (c - v_abs))
        dfe = S_max * (64.0 * D + dtau) + 16.0 * _EPS * f_max
        dfe = np.where(np.isfinite(fe), dfe, np.nan)

    # ---- antenna quantities at f_echo
    with np.errstate(invalid="ignore", divide="ignore"):
        lam = c / fe
        G = A.gain_at(fe, c)
        Ae0 = A.effective_aperture(fe, c)
        Aav = A.polarization * Ae0
        k = A.port_scale(fe, c)
        if A.law == "constant_gain":
            dk = k * dfe / (fe - dfe)
        else:
            dk = np.where(np.isfinite(fe), 0.0, np.nan)
    Q = np.asarray(r.power_densities, dtype=float)
    P_av = Q * Aav
    P_del = A.mismatch * P_av

    # ---- port power-wave phasors (per-target scaling BEFORE the summation)
    a = np.asarray(r.amplitudes, dtype=float)
    L = np.asarray(r.phase_lags_rad, dtype=float)
    b = np.zeros(t.shape, dtype=complex)
    for i in range(N):
        b = b + k[i] * (a[i] * np.exp(-1j * L[i]))
    b = np.where(np.isfinite(t), b, np.nan + 0j)
    sm = math.sqrt(A.mismatch)
    b_del = sm * b

    def pw(z):
        return 0.5 * (z.real * z.real + z.imag * z.imag)

    coh_av, coh_del = pw(b), pw(b_del)
    inc_av, inc_del = np.sum(P_av, axis=0), np.sum(P_del, axis=0)
    eb_av = scaled_phasor_bound(k, a, r.error_bound, dk, N)
    eb_del = sm * (1.0 + 4.0 * _EPS) * eb_av + 4.0 * _EPS * sm * np.abs(b)
    eb_av = np.where(r.uncertain, np.nan, eb_av)
    eb_del = np.where(r.uncertain, np.nan, eb_del)

    # ---- physical-domain indicators
    def far_field(d):
        if d is None:
            return None, None
        thr = np.array([rq.far_field_distance(d, c / fh) for fh in f_hi], dtype=float)
        with np.errstate(invalid="ignore"):
            ok = R_refl >= np.maximum(thr, r_min).reshape((-1,) + (1,) * nd)
        return ok, thr

    f_hi = []
    for s in cfg.targets:
        v = abs(float(s.velocity_mps))
        f_hi.append(f_max * ((c + v) / (c - v)) if v else f_max)
    r_min = np.array([N_LAMBDA * c / fh for fh in f_hi], dtype=float)       # project convention (review R4.1-01)
    R_refl = np.asarray(r.reflection_ranges_m, dtype=float)
    defined = np.isfinite(R_refl) & np.isfinite(t) & ~np.asarray(r.uncertain, dtype=bool)   # review R4.1-02

    ff_rx, thr_rx = far_field(A.aperture_size_m)
    ff_tx, thr_tx = far_field(d_tx)
    mem = None if A.memory_s is None else _memory_flags(w, t, tau, [s.velocity_mps for s in cfg.targets], c,
                                                        A.memory_s)
    ood = np.zeros(fe.shape, dtype=bool)
    for flag in (None if ff_rx is None else ~ff_rx, None if ff_tx is None else ~ff_tx, mem):
        if flag is not None:
            ood = ood | flag
    ood = ood & defined

    lb = math.sqrt(S_max)
    law_a = A.law == "constant_gain"
    qs = {
        "local_bandwidth_hz": lb,
        "relative_aperture_change_f_min": 2.0 * lb / float(w.f_min) if law_a else 0.0,
        "relative_aperture_change_f_max": 2.0 * lb / f_max if law_a else 0.0,
        "group_delay_criterion": "satisfied by construction (laws have no phase, no dispersion); says nothing about "
                                 "a real antenna",
        "jumps": "A_e0 switches instantly at a jump of f_echo (no antenna transient); see antenna_memory_flag",
    }
    out = dict(
        t_s=t, echo_frequency_hz=fe, echo_frequency_error_hz=dfe, wavelength_m=lam, gain=G,
        effective_aperture_m2=Ae0, available_aperture_m2=Aav, incident_power_density_w_m2=Q,
        available_power_w=P_av, delivered_power_w=P_del, available_phasor=b, delivered_phasor=b_del,
        coherent_available_power_w=coh_av, coherent_delivered_power_w=coh_del,
        incoherent_available_power_w=inc_av, incoherent_delivered_power_w=inc_del,
        interference_available_w=coh_av - inc_av, interference_delivered_w=coh_del - inc_del,
        available_phasor_error_bound=eb_av, delivered_phasor_error_bound=eb_del,
        uncertain=np.asarray(r.uncertain, dtype=bool), far_field_rx=ff_rx, far_field_tx=ff_tx,
        far_field_threshold_rx_m=thr_rx, far_field_threshold_tx_m=thr_tx, antenna_memory_flag=mem, out_of_domain=ood,
        far_field_min_range_m=(r_min if (A.aperture_size_m is not None or d_tx is not None) else None),
        domain_defined=defined,
    )
    out = {k_: _ro(v_) for k_, v_ in out.items()}
    return PortResult(
        stage3=r, antenna=A,
        domain_evaluated={"far_field_rx": A.aperture_size_m is not None, "far_field_tx": d_tx is not None,
                          "antenna_memory": A.memory_s is not None},
        declared_sizes={"rx_aperture_size_m": A.aperture_size_m, "rx_source": A.aperture_size_source,
                        "tx_aperture_size_m": d_tx, "tx_source": tx_aperture_size_source},
        quasi_stationary=qs, provenance=pv.describe(), **out)
