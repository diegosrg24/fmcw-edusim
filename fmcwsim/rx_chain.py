"""Stage 4 — Receiver (RX), increment 4.2: receiver-port voltage and an ideal linear receive chain. SYNTHETIC.

Record (derivation, conventions, predictions, tests): docs/reviews/4.2_rx_chain_validation.md.

WHAT IT DOES. Takes a 4.1 `receiver.PortResult` (unchanged) and forms
    v_port = sqrt(R_ref) b_del                    [V] complex PEAK amplitude relative to phi_TX(t)
    |v_port|^2 / (2 R_ref) = P_del                (peak convention of Stage 2, P = A^2 / (2 R))
    V_rms = V_peak / sqrt(2),  P = V_rms^2 / R
The DELIVERED phasor is used: the load (= R_ref) dissipates P_del, not P_av (equal only when q_m = 1). q_m and q_p
keep the 4.1 zero-phase convention; the phase of a physical mismatch is NOT inferred from q_m.
Then an ideal linear chain of stages k = 1..M, each matched at real reference impedances R_{k-1} -> R_k:
    v_k = sqrt(G_k R_k / R_{k-1}) exp(-j theta_k) v_{k-1}      (from P_out = G P_in, P = |v|^2 / (2 R))
G_k is a POWER gain (> 0; a loss L_dB is G_dB = -L_dB); G_total = prod G_k, G_total,dB = sum G_k,dB.
theta_k is an optional constant insertion phase, a phase LAG (arg v_out = arg v_in - theta, the sense of the Stage 3
lags), |theta| <= 2 pi; it changes no power and is not added to any target lag L_i. A phase constant over the band is
an idealization; it is not a delay.

WHAT IT IS NOT. v is TX-referenced bookkeeping: the real port voltage is v(t) = Re{v e^{j phi_TX(t)}}, which is NOT
computed here (it needs the absolute phase phi_TX(t), Stage 3 limitation S-02). v is NOT an IF or beat signal and NOT
a mixer output (Stage 5). No noise (4.3), no filter (Stage 6), no sampling (Stage 7), no compression or saturation.
NO RECEIVER DELAY: a pure delay needs the Stage 3 result at t - tau_rx and a stable TX-phase difference (record 4.2
section 3.4); a shortcut exp(-j 2 pi f_echo tau_rx) is wrong by -pi S tau_rx^2 inside a ramp and by up to ~2 pi B tau_rx
inside the windows after frequency jumps. It is deferred to a separately approved follow-up.

VALIDITY. The 4.1 flags (uncertain, domain_defined, out_of_domain, domain_evaluated) are copied, never cleared; a gain
never turns an out-of-domain antenna result into a valid one; out_of_domain_any = False is not a validity certificate
(unevaluated indicators, undefined instants). Error bounds bound the NUMERICAL error with respect to the selected model
only (record section 3.5), never model error, and only for normal floats: stages with |G_dB| > 300, partial cascades
beyond +-600 dB and impedances outside [1e-9, 1e12] ohm are refused; the bound is NaN where a value is subnormal-small
or non-finite (review 4.2 R4.2-01/02).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import provenance as pv
from . import receiver as rx
from . import transmitter as tx

_EPS = float(np.finfo(float).eps)
_SAFETY = 1.0 + 2.0 ** -40
_PHASE_MAX = 2.0 * math.pi
# Numerical domain of the error bound (review 4.2 R4.2-01/02): every factor and intermediate is a NORMAL float.
STAGE_GAIN_DB_MAX = 300.0          # |G_k,dB| <= 300 dB per stage
CUMULATIVE_GAIN_DB_MAX = 600.0     # |sum_{j<=k} G_j,dB| <= 600 dB for every partial cascade
IMPEDANCE_RANGE_OHM = (1.0e-9, 1.0e12)
_TINY = 2.0 ** -960                # |v| or |x| below this (non-zero) -> bound refused (NaN): subnormal products possible

UNITS = {
    "t_s": "s", "reference_impedance_ohm": "ohm", "output_impedance_ohm": "ohm", "total_gain": "1 (power ratio)",
    "total_gain_db": "dB (power)", "total_insertion_phase_rad": "rad (phase lag)",
    "port_voltage_phasor_v": "V (complex peak amplitude, relative to phi_TX(t))", "port_voltage_peak_v": "V (peak)",
    "port_voltage_rms_v": "V (RMS)", "port_voltage_error_bound_v": "V", "port_power_w": "W",
    "target_port_voltage_peak_v": "V (peak, per target, no phase)",
    "stage_voltage_phasor_v": "V (complex peak amplitude at each stage output, relative to phi_TX(t))",
    "stage_voltage_error_bound_v": "V", "stage_power_w": "W",
    "output_voltage_phasor_v": "V (complex peak amplitude, relative to phi_TX(t))", "output_voltage_peak_v": "V (peak)",
    "output_voltage_rms_v": "V (RMS)", "output_voltage_error_bound_v": "V", "output_power_w": "W",
    "target_output_power_w": "W", "target_output_voltage_peak_v": "V (peak, per target, no phase)",
    "uncertain": "bool", "domain_defined": "bool", "out_of_domain": "bool", "out_of_domain_any": "bool",
    "domain_defined_all": "bool",
}
CONVENTIONS = {
    "port_voltage": "v_port = sqrt(R_ref) b_del [V], complex peak amplitude relative to phi_TX(t); |v|^2/(2 R_ref) = P_del",
    "rms": "V_rms = V_peak / sqrt(2); P = V_rms^2 / R = V_peak^2 / (2 R)",
    "delivered_not_available": ("the load R_ref dissipates P_del = q_m P_av; b_av would overstate |v| by 1/sqrt(q_m) "
                                "(and give a voltage at q_m = 0)"),
    "q_phase": "q_m and q_p carry zero phase (4.1 modelling choice); a physical mismatch phase is not inferred from q_m",
    "stage": ("v_out = sqrt(G R_out / R_in) exp(-j theta) v_in; G power gain > 0; matched interfaces at real reference "
              "impedances (R_in of stage k = R_out of stage k-1, R_0 = R_ref); linear, flat in the band, memoryless; "
              "a power factor is never applied as a voltage factor"),
    "cascade": "G_total = prod G_k; G_total,dB = sum G_k,dB; v_M = sqrt(G_total R_M / R_0) exp(-j sum theta_k) v_0",
    "insertion_phase": ("theta_k is a phase LAG (arg v_out = arg v_in - theta_k), |theta_k| <= 2 pi, constant over the "
                        "band (idealization, not a delay); not added to the target lags L_i; reported as "
                        "total_insertion_phase_rad"),
    "receiver_delay": "NOT MODELLED in 4.2 (record 4.2 section 3.4; deferred, needs separate approval)",
    "real_waveform": "v(t) = Re{v e^{j phi_TX(t)}} is NOT computed (absolute phase phi_TX(t) needed: S-02; Stage 5)",
    "validity": ("4.1 flags copied unchanged; out_of_domain_any = any target out of domain; domain_defined_all = finite "
                 "t, not uncertain, every target defined; no flag is cleared by a gain. out_of_domain_any = False means "
                 "only that no EVALUATED indicator failed: it is NOT a validity certificate (indicators may be "
                 "unevaluated, see domain_evaluated; undefined instants also give False). Use it together with "
                 "domain_defined_all and domain_evaluated (review 4.2 R4.2-04)"),
    "error_bound": ("numerical only: e_y = (1 + 2^-40) |F|/(1 - eta_F) [e_x + (eta_F + eta_m + eta_F eta_m) |x|]; "
                    "port eta_F = eta_m = eps; stage without phase eta_F = 2 eps, eta_m = eps; with phase eta_F = 8 eps, "
                    "eta_m = 2 eps. Assumes NORMAL floats throughout: enforced by refusing |G_k,dB| > 300, partial "
                    "cascades |sum G_dB| > 600 and impedances outside [1e-9, 1e12] ohm, and by a NaN bound wherever a "
                    "non-zero |x| or |y| is below 2^-960 or non-finite (review 4.2 R4.2-01). Platform assumption: "
                    "library cos/sin absolute error <= eps for |theta| <= 2 pi (measured <= 0.35 eps on the Windows "
                    "build; not verified on Colab/glibc)"),
}


def power_to_peak_voltage(power_w, resistance_ohm):
    """V_peak = sqrt(2 P R) [V] for a sinusoid of mean power P [W] in a real resistance R [ohm] (peak convention)."""
    R = tx._real_scalar(resistance_ohm, "resistance_ohm")
    if not (R > 0.0 and math.isfinite(R)):
        raise ValueError(f"resistance_ohm must be > 0 and finite (got {R})")
    P = np.asarray(power_w, dtype=float)
    with np.errstate(invalid="ignore"):
        if np.any(np.isfinite(P) & (P < 0.0)):
            raise ValueError("power_w must be >= 0 (or NaN)")
    out = np.sqrt(2.0 * P * R)
    return float(out) if out.ndim == 0 else out


def peak_to_rms(v):
    """V_rms = V_peak / sqrt(2); V_peak >= 0 (or NaN)."""
    a = np.asarray(v, dtype=float)
    with np.errstate(invalid="ignore"):
        if np.any(np.isfinite(a) & (a < 0.0)):
            raise ValueError("a peak voltage must be >= 0 (or NaN)")
    out = a / math.sqrt(2.0)
    return float(out) if out.ndim == 0 else out


def _impedance(x, name):
    v = tx._real_scalar(x, name)
    lo, hi = IMPEDANCE_RANGE_OHM
    if not (lo <= v <= hi):
        raise ValueError(f"{name} must lie in [{lo:g}, {hi:g}] ohm (got {v}); bound domain, review 4.2 R4.2-01")
    return v + 0.0


@dataclass(frozen=True)
class RxStage:
    """One ideal linear receive stage. gain: linear POWER gain G > 0 (finite); r_out_ohm: output reference impedance
    [ohm] (None = equal to its input impedance); insertion_phase_rad: constant phase LAG theta [rad], |theta| <= 2 pi."""
    name: str
    gain: float
    r_out_ohm: float | None = None
    insertion_phase_rad: float = 0.0

    def __post_init__(self):
        if not isinstance(self.name, str):
            raise TypeError("name must be a str")
        g = tx._real_scalar(self.gain, "gain")
        if not (g > 0.0 and math.isfinite(g)):
            raise ValueError(f"gain must be a power gain > 0 and finite (got {g})")
        if not abs(10.0 * math.log10(g)) <= STAGE_GAIN_DB_MAX:
            raise ValueError(f"|gain_db| must be <= {STAGE_GAIN_DB_MAX} dB (got G = {g}); bound domain, review 4.2 R4.2-01")
        object.__setattr__(self, "gain", g + 0.0)
        if self.r_out_ohm is not None:
            object.__setattr__(self, "r_out_ohm", _impedance(self.r_out_ohm, "r_out_ohm"))
        th = tx._real_scalar(self.insertion_phase_rad, "insertion_phase_rad")
        if not abs(th) <= _PHASE_MAX:
            raise ValueError(f"insertion_phase_rad must satisfy |theta| <= 2 pi (got {th})")
        object.__setattr__(self, "insertion_phase_rad", th + 0.0)

    @classmethod
    def from_db(cls, name, gain_db, **kw) -> "RxStage":
        """Power gain given in dB (linear = 10**(dB / 10)); a loss of L dB is gain_db = -L; |gain_db| <= 300."""
        gdb = tx._real_scalar(gain_db, "gain_db")
        if not abs(gdb) <= STAGE_GAIN_DB_MAX:
            raise ValueError(f"|gain_db| must be <= {STAGE_GAIN_DB_MAX} dB (got {gdb})")
        return cls(name, tx.db_to_power_ratio(gdb), **kw)

    @property
    def gain_db(self) -> float:
        return 10.0 * math.log10(self.gain)


@dataclass(frozen=True)
class ReceiverChainConfig:
    """Reference impedance R_ref [ohm] of the antenna port (the load of 4.1) and the ordered ideal stages. There is no
    delay parameter (record 4.2 section 3.4)."""
    reference_impedance_ohm: float = 50.0
    stages: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "reference_impedance_ohm",
                           _impedance(self.reference_impedance_ohm, "reference_impedance_ohm"))
        st = tuple(self.stages)
        cum = 0.0
        for s in st:
            if not isinstance(s, RxStage):
                raise TypeError("stages must be RxStage items")
            cum += s.gain_db
            if not abs(cum) <= CUMULATIVE_GAIN_DB_MAX:
                raise ValueError(f"partial cascade gain {cum} dB exceeds +-{CUMULATIVE_GAIN_DB_MAX} dB at stage "
                                 f"{s.name!r}; bound domain, review 4.2 R4.2-01/02")
        object.__setattr__(self, "stages", st)

    @property
    def impedances_ohm(self) -> tuple:
        """(R_0 = R_ref, R_1, ..., R_M): reference impedance after each stage."""
        out = [self.reference_impedance_ohm]
        for s in self.stages:
            out.append(out[-1] if s.r_out_ohm is None else s.r_out_ohm)
        return tuple(out)

    @property
    def output_impedance_ohm(self) -> float:
        return self.impedances_ohm[-1]

    @property
    def total_gain(self) -> float:
        g = 1.0
        for s in self.stages:
            g *= s.gain
        return g

    @property
    def total_gain_db(self) -> float:
        """sum_k G_k,dB (review 4.2 R4.2-02: a sum, never log10 of a product)."""
        g = 0.0
        for s in self.stages:
            g += s.gain_db
        return g

    @property
    def total_insertion_phase_rad(self) -> float:
        th = 0.0
        for s in self.stages:
            th += s.insertion_phase_rad
        return th


def _bound(F_abs, eta_F, eta_m, e_x, x, y):
    """(1 + 2^-40) |F|/(1 - eta_F) [e_x + (eta_F + eta_m + eta_F eta_m) |x|] (record 4.2 section 3.5); NaN where a
    non-zero |x| or |y| is below 2^-960 or y is non-finite (normal-float assumption, review 4.2 R4.2-01)."""
    xa, ya = np.abs(x), np.abs(y)
    e = _SAFETY * (F_abs / (1.0 - eta_F)) * (e_x + (eta_F + eta_m + eta_F * eta_m) * xa)
    with np.errstate(invalid="ignore"):
        bad = ((xa < _TINY) & (xa != 0.0)) | ((ya < _TINY) & (ya != 0.0)) | (np.isinf(ya))
    return np.where(bad, np.nan, e)


def _power(v, R):
    return 0.5 * (v.real * v.real + v.imag * v.imag) / R


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class ChainResult:
    """Port voltage and ideal linear receive chain (increment 4.2) on the Stage 3 instants. Scene arrays shape(t);
    per-target arrays (N,) + shape(t); per-stage arrays (M,) + shape(t). Every number is SYNTHETIC."""
    port: rx.PortResult
    chain: ReceiverChainConfig
    t_s: np.ndarray
    reference_impedance_ohm: float
    output_impedance_ohm: float
    total_gain: float
    total_gain_db: float
    total_insertion_phase_rad: float
    port_voltage_phasor_v: np.ndarray
    port_voltage_peak_v: np.ndarray
    port_voltage_rms_v: np.ndarray
    port_voltage_error_bound_v: np.ndarray
    port_power_w: np.ndarray
    target_port_voltage_peak_v: np.ndarray
    stage_voltage_phasor_v: np.ndarray
    stage_voltage_error_bound_v: np.ndarray
    stage_power_w: np.ndarray
    output_voltage_phasor_v: np.ndarray
    output_voltage_peak_v: np.ndarray
    output_voltage_rms_v: np.ndarray
    output_voltage_error_bound_v: np.ndarray
    output_power_w: np.ndarray
    target_output_power_w: np.ndarray
    target_output_voltage_peak_v: np.ndarray
    uncertain: np.ndarray
    domain_defined: np.ndarray
    out_of_domain: np.ndarray
    out_of_domain_any: np.ndarray
    domain_defined_all: np.ndarray
    domain_evaluated: dict
    receiver_delay: str = CONVENTIONS["receiver_delay"]
    units: dict = field(default_factory=lambda: dict(UNITS))
    conventions: dict = field(default_factory=lambda: dict(CONVENTIONS))
    provenance: dict = field(default_factory=dict)
    label: str = "SYNTHETIC"
    scope: str = ("receiver-port voltage and ideal linear receive chain, complex peak amplitudes relative to the "
                  "transmitted phase; NOT an IF or beat signal, NOT a mixer output, no noise, no filter, no sampling, "
                  "no receiver delay")


def receive_chain(port_result, chain) -> ChainResult:
    """Port voltage and ideal linear chain for a 4.1 PortResult (record 4.2, section 4)."""
    if not isinstance(port_result, rx.PortResult):
        raise TypeError("port_result must be a receiver.PortResult")
    if not isinstance(chain, ReceiverChainConfig):
        raise TypeError("chain must be a ReceiverChainConfig")
    p, R0 = port_result, chain.reference_impedance_ohm
    t = np.asarray(p.t_s, dtype=float)

    # ---- port voltage (delivered phasor)
    b = np.asarray(p.delivered_phasor, dtype=complex)
    e_b = np.asarray(p.delivered_phasor_error_bound, dtype=float)
    s0 = math.sqrt(R0)
    v = s0 * b
    e_v = _bound(s0, _EPS, _EPS, e_b, b, v)
    v_port, e_port = v, e_v
    P_del_i = np.asarray(p.delivered_power_w, dtype=float)
    Vt_port = np.sqrt(2.0 * R0 * P_del_i)

    # ---- stages in sequence
    vs, es, ps = [], [], []
    R_in = R0
    for st in chain.stages:
        R_out = R_in if st.r_out_ohm is None else st.r_out_ohm
        s = math.sqrt(st.gain * R_out / R_in)
        th = st.insertion_phase_rad
        if th == 0.0:
            v_new = s * v
            e_new = _bound(s, 2.0 * _EPS, _EPS, e_v, v, v_new)
        else:
            Fc = complex(s * math.cos(th), -s * math.sin(th))
            v_new = Fc * v
            e_new = _bound(s, 8.0 * _EPS, 2.0 * _EPS, e_v, v, v_new)
        v, e_v, R_in = v_new, e_new, R_out
        vs.append(v)
        es.append(e_v)
        ps.append(_power(v, R_out))
    R_M = R_in
    shape0 = (0,) + t.shape
    stage_v = np.array(vs, dtype=complex) if vs else np.zeros(shape0, dtype=complex)
    stage_e = np.array(es, dtype=float) if es else np.zeros(shape0, dtype=float)
    stage_p = np.array(ps, dtype=float) if ps else np.zeros(shape0, dtype=float)

    G = chain.total_gain
    P_out_i = G * P_del_i
    unc = np.asarray(p.uncertain, dtype=bool)
    ood = np.asarray(p.out_of_domain, dtype=bool)
    dd = np.asarray(p.domain_defined, dtype=bool)
    base = np.isfinite(t) & ~unc
    ood_any = np.any(ood, axis=0) if ood.shape[0] else np.zeros(t.shape, dtype=bool)
    dd_all = base & (np.all(dd, axis=0) if dd.shape[0] else True)

    out = dict(
        t_s=t, port_voltage_phasor_v=v_port, port_voltage_peak_v=np.abs(v_port),
        port_voltage_rms_v=np.abs(v_port) / math.sqrt(2.0), port_voltage_error_bound_v=e_port,
        port_power_w=_power(v_port, R0), target_port_voltage_peak_v=Vt_port,
        stage_voltage_phasor_v=stage_v, stage_voltage_error_bound_v=stage_e, stage_power_w=stage_p,
        output_voltage_phasor_v=v, output_voltage_peak_v=np.abs(v), output_voltage_rms_v=np.abs(v) / math.sqrt(2.0),
        output_voltage_error_bound_v=e_v, output_power_w=_power(v, R_M), target_output_power_w=P_out_i,
        target_output_voltage_peak_v=np.sqrt(2.0 * R_M * P_out_i),
        uncertain=unc, domain_defined=dd, out_of_domain=ood, out_of_domain_any=ood_any, domain_defined_all=dd_all,
    )
    out = {k: _ro(x) for k, x in out.items()}
    return ChainResult(
        port=p, chain=chain, reference_impedance_ohm=R0, output_impedance_ohm=R_M, total_gain=G,
        total_gain_db=chain.total_gain_db, total_insertion_phase_rad=chain.total_insertion_phase_rad,
        domain_evaluated=dict(p.domain_evaluated), provenance=pv.describe(), **out)
