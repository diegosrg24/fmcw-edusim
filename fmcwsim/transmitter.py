"""Stage 2 — Transmitter (NB-B1). Increment 2.1: ideal linear TX amplifier and the power convention. SYNTHETIC.

Model (plan: docs/reviews/2.0_stage2_plan.md; predictions: docs/reviews/2.1_tx_amplifier_validation.md):

    s_TX(t) = g A_in cos(phi_gen(t) + theta),     g = 10**(G_PA_dB / 20),   G_PA = g**2,
    f_TX(t) = f_gen(t)                            (the TX does not change the instantaneous frequency),
    phi_TX(t) = phi_gen(t) + theta                (known constant insertion phase theta [rad]),

where phi_gen and f_gen are the Stage 1 generator's phase and instantaneous frequency (any Waveform: sawtooth,
triangle, CW, SFCW, every phase model) and A_in [V] is the generator PEAK voltage amplitude (not RMS) at the TX
input.

Power convention (ROADMAP Stage 2: "P_t = A^2/2R_load convention stated"):
  * one real reference impedance R_load [ohm] at the TX input and output (a MATCHED system; 50 ohm default is an
    EXAMPLE value). Only then is the power gain the square of the voltage gain, G_PA = g**2; in general
    G = g**2 R_in / R_load (stated, not modelled);
  * P_t = A_out**2 / (2 R_load) [W], A_out = g A_in: the power of the constant-envelope carrier averaged over carrier
    cycles (Richards 2nd ed. section 1.4.1, PDF p. 59: the average power of a real cosine of amplitude A is A^2/2,
    unit resistance). The instantaneous power p(t) = s_TX(t)**2 / R_load oscillates between 0 and 2 P_t;
  * the time average of p over a finite window W is P_t (1 + eps_W), eps_W = (1/W) int_W cos(2 phi_TX) dt. For a
    window split into M intervals on which f is continuous, monotone and >= f_lo,k > 0,
    |eps_W| <= (1/W) sum_k 1 / (2 pi f_lo,k)   (DERIVED by integration by parts; see the validation record).
    It is negligible at RF (f W >> 1) but not at the educationally scaled kHz examples.
    Any window and any phase model (the phase may jump between intervals). Averaging over n whole repetitions: for
    the continuous-phase models the contributions form a geometric series of ratio exp(i 2 Phi_rep); under 'reset'
    every repetition contributes the same eps (review 2.1 S2).

Increment 2.2 — complex envelope (predictions: docs/reviews/2.2_complex_envelope_validation.md). For a reference
carrier frequency f_c >= 0 [Hz] CHOSEN BY THE USER (a convention, stated with every envelope):

    psi(t) = phi_TX(t) - 2 pi f_c t [rad],   s_hat(t) = A_out exp(j psi(t)) [V],   f_env(t) = f(t) - f_c [Hz],
    s_TX(t) = Re{ s_hat(t) exp(j 2 pi f_c t) }            (exact for every f_c: s_hat is defined from the phase).

  * Source: Richards 2nd ed. section 4.1, eqs. (4.1)-(4.3), PDF p. 226-227 (read visually 2026-11-11): the waveform
    a(t) sin[Omega t + theta(t)], its complex equivalent a(t) exp(j[Omega t + theta(t)]), and "the complex envelope"
    x(t) = a(t) exp(j theta(t)). Also (1.17), (1.21), PDF p. 53, 55. Richards writes the sine form; this project
    uses the cosine form (Stage 1: s = A cos phi), which Richards mentions as an alternative on p. 54. The
    relation s = Re{s_hat exp(j 2 pi f_c t)} is this project's algebra for the cosine form (DERIVED, review 2.2
    T1/T8), with Omega -> 2 pi f_c and theta -> psi.
  * Sampling: the guard of complex_envelope() is fs > 2 max|f - f_c| (every instantaneous envelope frequency inside
    (-fs/2, fs/2)); it is a threshold on the INSTANTANEOUS frequency, sufficient only for a band-limited envelope
    (CW). The swept envelopes are not band-limited to the span f_max - f_min. On a uniform grid the reference is
    defined only modulo fs: s_hat_{f_c + m fs}(k/fs) = s_hat_{f_c}(k/fs).
  * Precision: psi is formed by SUBTRACTION, so its absolute error is that of the RF phase plus the rounding of
    2 pi f_c t: <~ 4 eps (|phi| + P + 2 pi (f_max + f_c) |t|) (P = phase per repetition; the Stage 1 budget, which
    also holds the n P cancellation near t = 0- and, for the 'reset' models, the local-time rounding
    2 pi f_max eps |t|; review 2.2 T4). It is not smaller than the RF phase error although |psi| << |phi|
    (cancellation; relative error amplified by ~ (f + f_c)/|f - f_c|). The returned arrays do not carry f_c: the
    caller must keep the reference with the envelope (T13).

Not modelled (plan section 2.4): noise, nonlinearity/compression, phase noise, mismatch, time delay, antenna (2.3). The input-time domain is the generator's (increment 1.7): t_lim, non-finite instants and
the sampling guard behave exactly as in Stage 1.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import waveform as wf

DBM_REF_W = 1e-3  # 0 dBm = 1 mW
TWO_PI = 2.0 * math.pi


def _real_scalar(x, name: str) -> float:
    """A finite real scalar (Python int/float, NumPy integer/floating scalar or 0-d array); bool, complex, str,
    None and arrays refused, as for phi0 in Stage 1 (rule P1/P2)."""
    if isinstance(x, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real scalar, not bool")
    a = np.asarray(x)
    if a.ndim != 0 or a.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be a real scalar (got {type(x).__name__}, dtype {a.dtype})")
    v = float(a)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite (got {v})")
    return v


def db_to_power_ratio(g_db: float) -> float:
    return 10.0 ** (g_db / 10.0)


def db_to_amplitude_ratio(g_db: float) -> float:
    return 10.0 ** (g_db / 20.0)


def sine_power(A: float, R_load: float) -> float:
    """Power [W] of A cos(.) into R_load averaged over whole carrier cycles: A**2 / (2 R_load)."""
    return A * A / (2.0 * R_load)


def watts_to_dbm(P: float) -> float:
    return 10.0 * math.log10(P / DBM_REF_W)


@dataclass(frozen=True)
class TxConfig:
    """Ideal TX amplifier. gain_db: power gain G_PA [dB] (negative = loss); phase_rad: constant insertion phase
    theta [rad]; R_load: reference impedance [ohm] at input and output (matched; 50 ohm is an EXAMPLE)."""
    gain_db: float = 0.0
    phase_rad: float = 0.0
    R_load: float = 50.0

    def __post_init__(self):
        for name in ("gain_db", "phase_rad", "R_load"):
            object.__setattr__(self, name, _real_scalar(getattr(self, name), name))
        if not self.R_load > 0.0:
            raise ValueError(f"R_load must be > 0 ohm (got {self.R_load})")

    @property
    def amplitude_gain(self) -> float:
        """g = 10**(G_PA_dB/20) (voltage ratio, matched system)."""
        return db_to_amplitude_ratio(self.gain_db)

    @property
    def power_gain(self) -> float:
        """G_PA = 10**(G_PA_dB/10) = g**2 (to rounding)."""
        return db_to_power_ratio(self.gain_db)


class Transmitter:
    """Generator -> TX: wraps any Stage 1 Waveform. A_in [V] is the generator amplitude at the TX input."""

    def __init__(self, waveform: wf.Waveform, cfg: TxConfig | None = None, A_in: float = 1.0):
        if not isinstance(waveform, wf.Waveform):
            raise TypeError("waveform must be a Stage 1 Waveform (sawtooth, triangle, CW or SFCW)")
        self.waveform = waveform
        self.cfg = TxConfig() if cfg is None else cfg
        A = _real_scalar(A_in, "A_in")
        if A < 0.0:
            raise ValueError(f"A_in must be >= 0 V (got {A})")
        self.A_in = A

    # ---- amplitudes and powers (constants of the ideal TX) ----
    @property
    def A_out(self) -> float:
        return self.cfg.amplitude_gain * self.A_in

    @property
    def P_in(self) -> float:
        """Input carrier power A_in**2 / (2 R_load) [W]."""
        return sine_power(self.A_in, self.cfg.R_load)

    @property
    def P_t(self) -> float:
        """Transmitted carrier power A_out**2 / (2 R_load) [W] (convention: average over carrier cycles)."""
        return sine_power(self.A_out, self.cfg.R_load)

    @property
    def p_inst_max(self) -> float:
        """Maximum of the INSTANTANEOUS power p(t): A_out**2 / R_load = 2 P_t [W] (constant-envelope real carrier).
        Not the radar "peak power": in radar usage (Richards PDF p. 44, 93) the peak power of a pulsed radar is the
        carrier-cycle average while the pulse is on, i.e. P_t here (review 2.1 S7). A_in, A_out are PEAK voltage
        amplitudes (not RMS)."""
        return self.A_out * self.A_out / self.cfg.R_load

    # ---- signal quantities (Stage 1 domain rules apply unchanged) ----
    @property
    def t_lim(self) -> float:
        return self.waveform.t_lim

    def inst_frequency(self, t):
        """Unchanged by the TX: the generator's instantaneous frequency [Hz]."""
        return self.waveform.inst_frequency(t)

    def phase(self, t, **kw):
        """phi_gen(t) + theta [rad]; keyword arguments (model, phi0) go to the generator."""
        return self.waveform.phase(t, **kw) + self.cfg.phase_rad

    def signal(self, t, fs: float | None = None, strict: bool = True, **kw):
        """g A_in cos(phi_gen(t) + theta) [V], guarded by the generator's sampling rule (same f_max)."""
        wf.sampling_guard(t, fs, self.waveform.f_max, strict)
        return self.A_out * np.cos(self.phase(t, **kw))

    def instantaneous_power(self, t, fs: float | None = None, strict: bool = True, **kw):
        """p(t) = s_TX(t)**2 / R_load [W]."""
        s = self.signal(t, fs=fs, strict=strict, **kw)
        return s * s / self.cfg.R_load

    # ---- complex envelope (increment 2.2) ----
    def envelope_frequency(self, t, f_c):
        """f_env(t) = f(t) - f_c [Hz]: instantaneous frequency of the complex envelope (signed)."""
        return self.waveform.inst_frequency(t) - _reference(f_c)

    def envelope_fmax(self, f_c) -> float:
        """max |f - f_c| over the waveform's instantaneous-frequency range [Hz] (0 for CW with f_c = f0)."""
        fc = _reference(f_c)
        return max(abs(self.waveform.f_min - fc), abs(self.waveform.f_max - fc))

    def envelope_phase(self, t, f_c, **kw):
        """psi(t) = phi_TX(t) - 2 pi f_c t [rad] (by subtraction: see the precision note in the module docstring).
        Non-finite instants give NaN. Keyword arguments (model, phi0) go to the generator."""
        fc = _reference(f_c)
        ph = self.phase(t, **kw)                       # validates t (type, t_lim) by the Stage 1 rules
        tt = np.asarray(t, dtype=float)
        fin = np.isfinite(tt)
        carrier = np.where(fin, TWO_PI * (fc * np.where(fin, tt, 0.0)), np.nan)
        return ph - carrier

    def complex_envelope(self, t, f_c, fs: float | None = None, strict: bool = True, **kw):
        """s_hat(t) = A_out exp(j psi(t)) [V], complex. Guard (same rule as Stage 1, applied to the envelope):
        fs > 2 max|f - f_c| and the largest gap between instants < 1 / (2 max|f - f_c|). It is a threshold on the
        instantaneous envelope frequency, not a sufficient condition for the swept (non band-limited) envelopes."""
        fm = self.envelope_fmax(f_c)
        if fm > 0.0:
            try:
                wf.sampling_guard(t, fs, fm, strict)
            except ValueError as e:
                raise ValueError(f"complex envelope about f_c = {_reference(f_c):.6g} Hz, max|f - f_c| = {fm:.6g} Hz: {e}") from e
        else:
            wf.sampling_guard(t, fs, 1.0, False)       # constant envelope: only the type / fs > 0 checks apply
        psi = self.envelope_phase(t, f_c, **kw)
        return self.A_out * (np.cos(psi) + 1j * np.sin(psi))


def _reference(f_c) -> float:
    fc = _real_scalar(f_c, "f_c")
    if fc < 0.0:
        raise ValueError(f"reference frequency f_c must be >= 0 Hz (got {fc})")
    return fc


def reference_frequency(waveform: wf.Waveform, kind: str = "centre") -> float:
    """Named choices of the reference carrier f_c [Hz]: 'start' = f_min, 'centre' = (f_min + f_max) / 2.
    f_c is a convention of the representation, not a property of the signal."""
    if kind == "start":
        return float(waveform.f_min)
    if kind == "centre":
        return 0.5 * (float(waveform.f_min) + float(waveform.f_max))
    raise ValueError("kind must be 'start' or 'centre'")


def real_from_envelope(env, t, f_c):
    """Re{ env(t) exp(j 2 pi f_c t) } [V]: the real RF signal represented by a complex envelope about f_c.
    t follows the Stage 1 rule T1 (real instants only; complex, bool and string refused; review 2.2 T6);
    non-finite instants give NaN without warnings. No sampling guard: this is a pointwise identity.
    This helper knows no generator: there is no t_lim here, `env` is used as given (not validated; it broadcasts
    against t by the NumPy rules), and 2 pi f_c t overflows only for |f_c t| >~ 2.9e307 (re-verification U5)."""
    fc = _reference(f_c)
    env = np.asarray(env)
    wf.sampling_guard(t, None, 1.0, False)             # type rule only
    tt = np.asarray(t, dtype=float)
    fin = np.isfinite(tt)
    c = TWO_PI * (fc * np.where(fin, tt, 0.0))
    return np.where(fin, env.real * np.cos(c) - env.imag * np.sin(c), np.nan)


def cascade(*cfgs: TxConfig) -> TxConfig:
    """Equivalent single stage of ideal stages in series (same R_load): dB gains and phases add."""
    if not cfgs:
        raise ValueError("cascade needs at least one stage")
    R = cfgs[0].R_load
    if any(c.R_load != R for c in cfgs):
        raise ValueError("cascade of stages with different R_load is not modelled (matched system assumed)")
    return TxConfig(gain_db=sum(c.gain_db for c in cfgs), phase_rad=sum(c.phase_rad for c in cfgs), R_load=R)
