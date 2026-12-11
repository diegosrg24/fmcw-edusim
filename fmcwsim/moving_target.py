"""Stage 3 — Propagation and target (NB-B2). Increment 3.3: ONE point target moving at constant radial velocity.
SYNTHETIC.

Source check, derivation, precision analysis and predictions: docs/reviews/3.3_moving_target_validation.md.

Kinematics (all in the radar's frame; the radar is at rest at the origin; monostatic).
    R(t) = R_ref + v (t - t_ref)        [m]   target range; v = dR/dt [m/s]: v > 0 RECEDING, v < 0 APPROACHING
A wave received at the instant t was reflected at t_refl and transmitted at t_tx, with
    c (t - t_refl) = R(t_refl),   c (t_refl - t_tx) = R(t_refl)          (round trip, both legs to the SAME point)
For the constant velocity these two equations are solved in closed form (DERIVED here; it is Richards 2nd ed.
eq. (2.87), (2.89), (2.90), PDF p. 148-149, read visually 2026-11-11, with his v > 0 = approaching replaced by
-v):
    tau(t)    = t - t_tx = 2 R(t) / (c + v)       [s]   'exact' delay, referred to the RECEPTION instant t
    R(t_refl) = c tau(t) / 2 = R(t) c / (c + v)   [m]   range when the wave was reflected
    d t_tx / dt = kappa = (c - v) / (c + v)             time-scale factor of the echo (= Richards' alpha_v after v -> -v; review S-08)
Substituting R(t) into the stationary formula, tau_1(t) = 2 R(t) / c, is NOT exact: it is the first-order
("quasi-stationary") approximation of Richards eq. (2.88); tau_1 - tau = tau_1 v / (c + v).

Echo (lossless replica, as in increment 3.1, of the transmitted s_TX(t) = A_out cos(phi_TX(t))):
    phi_echo(t) = phi_TX(t - tau(t)) + arg(Gamma)                              [rad]
    f_echo(t)   = (1 / 2 pi) d phi_echo / dt = (1 - d tau / dt) f(t - tau(t))  [Hz]   = kappa f(t_tx) for 'exact'
    Doppler shift  f_D(t) = f_echo(t) - f(t_tx) = -(2 v / (c + v)) f(t_tx)     [Hz]   ~ -2 v / lambda
SIGN CONVENTION: f_D < 0 for a receding target (v > 0), f_D > 0 for an approaching one. Richards eq. (2.93)
writes F_D = +2 v / ((1 - beta_v) lambda) with v > 0 for an APPROACHING target: the same physics.
Richards derives these for a pulse; their use with this project's continuous waveforms is DERIVED here.

Delay models (argument delay_model):
  'exact'        tau = 2 R(t) / (c + v)       round-trip equations above
  'first_order'  tau = 2 R(t) / c             quasi-stationary, Richards eq. (2.88); 1 - d tau/dt = 1 - 2 v / c
  'stop_and_hop' tau = 2 R(n T_rep) / c       the target is frozen during each repetition n of the modulation
                                              and hops between repetitions (the "stop" of Richards section 2.6.2
                                              applied to a repetition of a continuous waveform: DERIVED use);
                                              no Doppler inside a repetition. Not defined for CW (no repetition).
                                              NOT Richards' approximation (review S-13): his eq. (2.98) delays the
                                              ENVELOPE by the frozen range of each PULSE and lets the carrier phase
                                              follow R(t); here the whole delay, carrier phase included, is frozen
                                              per repetition (per sweep for SFCW). The error shown for this model
                                              is the error of this project's variant, not of the textbook's.

NUMERICAL FORMULATION (the reason for this module's structure). Increment 3.1 forms t - tau from ABSOLUTE instants
and subtracts two absolute phases; both lose the delay at large |t| (measured for the 2.15-2.65 GHz EXAMPLE
chirp and tau = 10 ns: 2e-4 rad at 100 s, 3e-2 rad at 1e4 s, 0.25 rad at 1e5 s, while 1 mm of range is 0.09 rad).
Here the DELAY PHASE  psi(t) = phi_TX(t) - phi_TX(t - tau(t))  is computed in REPETITION-LOCAL time:
    t = n T_rep + x,  x in [0, T_rep)   (Stage 1 `segment`: the only place where the absolute instant is used)
    psi(t) = P(x) - P(x - tau(t))  (+ 2 pi (k - k') df n T_rep for the SFCW 'coherent' convention only)
where P is the Stage 1 phase evaluated at the small arguments x and x - tau. This is an identity for every phase
convention with phi(t + T_rep) - phi(t) = constant (chirp 'vco' and 'reset', SFCW 'continuous' and 'reset'; CW
uses x = 0). The SFCW 'coherent' convention references every step to absolute time; its extra term is formed
from integer step indices. Then phi_echo(t) = phi_TX(t) - psi(t) + arg(Gamma).
ONLY `delay_phase`, `phase_lag`, `doppler_shift` and `frequency_offset` keep this accuracy at large |t| (review
S-02). The float returned by `phase` is rounded again to the spacing of phi_TX(t) (about eps 2 pi f |t|), so the
lag formed from two RETURNED absolute phases, and the relative phase of `signal` / `echo_wave` against the
transmitted signal, lose the delay exactly as increment 3.1 does (measured: 1.5e-2 rad at 1e4 s, 0.15 rad at 1e5 s,
1.4 rad at 1e6 s). A later stage that needs the lag must take it from `delay_phase`, not from two phases.
`inst_frequency` carries the Stage 1 error S eps |t| of the frequency at a rounded local instant (S-16).
Accuracy inside the declared domain (derivation and measurements in the record, section 4):
    |error of psi| <= 16 eps 2 pi f_max (T_rep + tau)                 arithmetic (independent of |t|)
                    + 2 pi |f(t) - f_echo(t)| 2 eps |t|               the instant itself: float64 instants at |t| are
                                                                      eps |t| apart (not removable by any formula)
                    + 2 pi |f(x) - f(x - tau)| 2 eps |t|              CORRECTION 2026-11-12 (increment 3.6, review 3.5
                                         Q-01): the rounding of the local time x (<= eps |t| / 2) multiplies
                                         d psi / dx = 2 pi (f(x) - f(x - tau)), the DELAY part only; the term above
                                         (delay + Doppler part) is kept but is NOT sufficient: it vanishes when the
                                         two parts cancel (|v| ~ S R / f). Zero for CW and inside an SFCW step;
                                         equal to the term above for v = 0. Record 3.6 section 2.
                                         Review 3.6 R-09: the reason given for the term above is withdrawn (t is
                                         an exact input; it is the ROUNDED LOCAL time that carries the error).
                                         Review 3.6 R-01 (found OPEN 2026-11-12, CORRECTED the same day,
                                         increment 3.6c): where x and x - tau lie on segments of different
                                         slope (triangle apex/valley; sawtooth ramp/idle) the shared shift
                                         dx adds the exact second-order term pi (s1 - s2) dx^2:
                    + pi ds D^2,  ds = |s(x) - s(x - tau)|, D = eps max(|t|, T_rep)   (record 3.6c section 1;
                                         zero for equal slopes, CW, SFCW). Bounds built from the CODE
                                         frequencies (3.4, 3.5 scenes) also add 2 pi ds D 2 eps |t|.
                    + 8 eps 2 pi B |t|   only SFCW 'coherent', only while echo and transmission are in
                                         different steps (the convention itself is tied to absolute time)
                    + 2 pi f (2 / c) 2 eps max(R_ref, |v (t - t_ref)|)   rounding of R_ref + v (t - t_ref); it
                                         matters only when a far t_ref makes the two terms large and cancelling
                                         (review S-04; negligible for |t - t_ref| <~ |t| and slow targets)
                    + 2 pi f (2 / c) eps |v| |t|   'stop_and_hop' only: rounding of n T_rep (review 3.6 R-02,
                                         2026-11-12; the 3.5 scene bound already contains it)
    CW: |error| <= 4 eps 2 pi f0 tau (plus the R(t) term above).
Domain: finite instants inside the Stage 1 time limit, farther than the Stage 1 coincidence tolerance
16 eps max(|t|, T) from a segment boundary (an instant inside it is moved onto the boundary by Stage 1, for the
transmitted waveform as well; where the lag jumps or changes fast, the result is then the lag AT the boundary),
and with the delayed local instant farther than 16 eps max(|x - tau|, T) + eps |t| from a boundary (review
S-01: the local instant x carries the rounding of n T_rep, up to eps |t| / 2; as first written, without the eps |t|,
the bound was exceeded). Inside that zone, i.e. for an instant whose exact local time is within about eps |t| of
b + tau (b a segment or step boundary), the result may be the lag ON EITHER SIDE of the instant where the echo
crosses the boundary: continuous phase conventions ('vco', 'continuous') are then wrong by at most
2 pi B 2 eps |t|; the 'reset' and 'coherent' conventions, whose lag jumps there, return the value of the other
side. For SFCW the Stage 1 tolerance is applied to the local instant as well: 16 eps max(|t|, |x|, T) (S-05).
Non-finite instants give NaN. R(t) >= 0 is required at every finite instant (the target has not reached the radar); |v| < c.

NOT in this increment: acceleration or any other R(t) (vibration, breathing: the round-trip equations then need
an iterative solution); the Doppler factor of the echo AMPLITUDE (Richards: amplitude scaled by alpha_v; relative
size 2 |v| / c, below 1e-7 for |v| < 15 m/s: the power quantities below are the 3.2 formulas at the range of
reflection, nothing else. They are therefore valid to ZEROTH order in v / c only: using the range of reflection
instead of the range at reception changes Q_b by +4 beta and the omitted factor alpha_v^2 by -4 beta; the two
cancel to first order (review S-10)); several targets (3.4, 3.5); the receiver, the mixer, any beat or IF signal
(`delay_phase`, `phase_lag` = psi - arg(Gamma) as in 3.1, `frequency_offset` COMPARE the transmitted and the echo waveform at the same instant; nothing is
multiplied or filtered); noise, clutter, multipath; relativistic effects other than the exact timing in the
radar's frame.
Power with motion: the 3.2 quantities evaluated at the range of reflection R(t_refl) = c tau(t) / 2 (both legs
of the round trip end at that point); far field not checkable; R(t_refl) > 0 required.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import radar_equation as rq
from . import target as tg
from . import transmitter as tx
from . import tx_chain as ch
from . import waveform as wf

TWO_PI = 2.0 * math.pi
DELAY_MODELS = ("exact", "first_order", "stop_and_hop")


def doppler_first_order(velocity_mps, frequency_hz, c=tg.C0) -> float:
    """f_D ~ -2 v f / c = -2 v / lambda [Hz]: first-order Doppler shift of a carrier f for the range rate v
    (v > 0 receding gives a negative shift). Richards eq. (2.97) and Table 2.8 (PDF p. 151), with THIS PROJECT's sign of v (his is opposite)."""
    v = tx._real_scalar(velocity_mps, "velocity_mps")
    f = tx._real_scalar(frequency_hz, "frequency_hz")
    if not f > 0.0:
        raise ValueError(f"frequency must be > 0 Hz (got {f})")
    return -2.0 * v * f / tg._speed(c)


@dataclass(frozen=True)
class MovingPointTarget:
    """Point target at range R(t) = range_ref_m + velocity_mps (t - t_ref_s).
    range_ref_m: R_ref >= 0 [m], the range at t = t_ref. velocity_mps: v = dR/dt [m/s] (> 0 receding,
    < 0 approaching). reflection: Gamma as in increment 3.1. t_ref_s: reference instant [s] on the generator's
    time axis."""
    range_ref_m: float
    velocity_mps: float
    reflection: complex = 1.0
    t_ref_s: float = 0.0

    def __post_init__(self):
        p = tg.PointTarget(self.range_ref_m, self.reflection)          # validation of R_ref and Gamma as in 3.1
        object.__setattr__(self, "range_ref_m", p.range_m)
        object.__setattr__(self, "reflection", p.reflection)
        object.__setattr__(self, "velocity_mps", tx._real_scalar(self.velocity_mps, "velocity_mps") + 0.0)
        object.__setattr__(self, "t_ref_s", tx._real_scalar(self.t_ref_s, "t_ref_s") + 0.0)

    @property
    def reflection_phase(self) -> float:
        """arg(Gamma) [rad], in (-pi, pi]; 0 for Gamma = 0."""
        return tg.PointTarget(0.0, self.reflection).reflection_phase

    def range_at(self, t):
        """R(t) = R_ref + v (t - t_ref) [m] (not checked for sign; NaN for non-finite instants)."""
        wf.sampling_guard(t, None, 1.0, False)                         # Stage 1 time rule T1 (real instants only)
        t = np.asarray(t, dtype=float)
        with np.errstate(invalid="ignore"):
            R = self.range_ref_m + self.velocity_mps * (t - self.t_ref_s)
        return np.where(np.isfinite(t), R, np.nan)


class MovingEcho:
    """Echo of a Stage 2 `Transmitter` or `TransmitChain` from a `MovingPointTarget` (lossless delayed replica with
    a time-varying delay). `transmitter`, `target`, `c`, `delay_model` are read-only."""

    def __init__(self, source, target: MovingPointTarget, c=tg.C0, delay_model: str = "exact"):
        if isinstance(source, ch.TransmitChain):
            source = source.transmitter
        if not isinstance(source, tx.Transmitter):
            raise TypeError("source must be a Transmitter or a TransmitChain")
        if not isinstance(target, MovingPointTarget):
            raise TypeError("target must be a MovingPointTarget")
        if delay_model not in DELAY_MODELS:
            raise ValueError(f"delay_model must be one of {DELAY_MODELS}")
        w = source.waveform
        if not isinstance(w, (wf.CWWaveform, wf.SteppedFrequencyWaveform, wf.LinearFMWaveform)):
            raise TypeError("the repetition-local formulation is defined for the Stage 1 waveforms only "
                            "(CW, sawtooth, triangle, SFCW)")
        self._c = tg._speed(c)
        if not abs(target.velocity_mps) < self._c:
            raise ValueError(f"|v| must be < c (got v = {target.velocity_mps} m/s, c = {self._c} m/s)")
        if delay_model == "stop_and_hop" and not math.isfinite(float(w.T_rep)):
            raise ValueError("'stop_and_hop' freezes the target during each repetition; CW has no repetition")
        tg.round_trip_delay(target.range_ref_m, self._c)               # refuses a non-finite delay scale (as 3.1)
        self._transmitter, self._target, self._model = source, target, delay_model

    transmitter = property(lambda self: self._transmitter)
    target = property(lambda self: self._target)
    c = property(lambda self: self._c, doc="Propagation speed [m/s].")
    delay_model = property(lambda self: self._model)

    @property
    def beta(self) -> float:
        """v / c (> 0 receding)."""
        return self._target.velocity_mps / self._c

    @property
    def time_scale(self) -> float:
        """1 - d tau / dt = d t_tx / dt: 'exact' (c - v) / (c + v); 'first_order' 1 - 2 v / c; 'stop_and_hop' 1."""
        v, c = self._target.velocity_mps, self._c
        if self._model == "exact":
            return (c - v) / (c + v)
        return 1.0 - 2.0 * v / c if self._model == "first_order" else 1.0

    @property
    def doppler_factor(self) -> float:
        """d tau / dt = 1 - time_scale, formed without cancellation: 'exact' 2 v / (c + v); 'first_order' 2 v / c;
        'stop_and_hop' 0."""
        v, c = self._target.velocity_mps, self._c
        if self._model == "exact":
            return 2.0 * v / (c + v)
        return 2.0 * v / c if self._model == "first_order" else 0.0

    # ---- labels of the reception instant: the only use of the absolute instant ----
    def _labels(self, t):
        """(t as float64, repetition index n, repetition-local time x)."""
        wf.sampling_guard(t, None, 1.0, False)                         # Stage 1 time rule T1
        t = np.asarray(t, dtype=float)
        w = self._transmitter.waveform
        if isinstance(w, wf.CWWaveform):
            return t, np.zeros(t.shape, np.int64), np.where(np.isfinite(t), 0.0, np.nan)
        if isinstance(w, wf.SteppedFrequencyWaveform):
            n, u, k = w.segment(t)
            return t, n, k * w.T_step + u
        n, x, _ = w.segment(t)
        return t, n, x

    def _delay(self, t, n):
        tgt, c = self._target, self._c
        if self._model == "stop_and_hop":
            t_eval = np.where(np.isfinite(t), n * float(self._transmitter.waveform.T_rep), np.nan)
        else:
            t_eval = t
        with np.errstate(invalid="ignore"):
            R = tgt.range_ref_m + tgt.velocity_mps * (t_eval - tgt.t_ref_s)
        fin = np.isfinite(t)
        Rf = np.atleast_1d(R)[np.atleast_1d(fin)]
        if Rf.size and (not np.all(np.isfinite(Rf)) or float(np.min(Rf)) < 0.0):
            raise ValueError("the target range R(t) is negative or not finite at some instant: the constant-velocity "
                             "target has reached the radar (or the instants are out of scale)")
        denom = c + tgt.velocity_mps if self._model == "exact" else c
        with np.errstate(invalid="ignore"):
            return np.where(fin, 2.0 * R / denom, np.nan)

    def delay(self, t):
        """tau(t) [s] of the selected delay model, for the wave RECEIVED at t."""
        t, n, _ = self._labels(t)
        return self._delay(t, n)

    def range_at_reflection(self, t):
        """c tau(t) / 2 [m]: range of the target when the wave received at t was reflected."""
        return 0.5 * self._c * self.delay(t)

    # ---- the comparison of the transmitted and the echo waveform at the same instant (not a mixer) ----
    def delay_phase(self, t, **kw):
        """psi(t) = phi_TX(t) - phi_TX(t - tau(t)) [rad]: the phase the transmitter has advanced during the round
        trip; not wrapped; computed in repetition-local time (see the module docstring). Keyword arguments (model,
        phi0) go to the generator; phi0 cancels."""
        t, n, x = self._labels(t)
        xd = x - self._delay(t, n)
        T = self._transmitter
        lag = T.phase(x, **kw) - T.phase(xd, **kw)
        w = T.waveform
        if isinstance(w, wf.SteppedFrequencyWaveform) and kw.get("model") == "coherent":
            k, kd = w.segment(x)[2], w.segment(xd)[2]
            lag = lag + TWO_PI * ((k - kd) * w.df * (n * w.T_rep))
        return lag

    def phase_lag(self, t, **kw):
        """phi_TX(t) - phi_echo(t) = psi(t) - arg(Gamma) [rad] (not wrapped): the same quantity as `Echo.phase_lag`
        of increment 3.1, without forming either absolute phase."""
        return self.delay_phase(t, **kw) - self._target.reflection_phase

    def phase(self, t, **kw):
        """phi_echo(t) = phi_TX(t) - psi(t) + arg(Gamma) [rad]. The returned float is rounded to the spacing of
        phi_TX(t): at large |t| the difference of two returned phases does NOT keep the lag; use `delay_phase`."""
        return self._transmitter.phase(t, **kw) - self.delay_phase(t, **kw) + self._target.reflection_phase

    def signal(self, t, fs: float | None = None, strict: bool = True, **kw):
        """Lossless replica |Gamma| A_out cos(phi_echo(t)) [V] (not a received voltage), guarded by the generator's
        sampling rule. Built on `phase`: its phase relative to the transmitted signal degrades at large |t|."""
        wf.sampling_guard(t, fs, self._transmitter.waveform.f_max, strict)
        return abs(self._target.reflection) * self._transmitter.A_out * np.cos(self.phase(t, **kw))

    def _f_pair(self, t):
        t, n, x = self._labels(t)
        T = self._transmitter
        return T.inst_frequency(x), T.inst_frequency(x - self._delay(t, n))

    def inst_frequency(self, t):
        """f_echo(t) = (1 - d tau/dt) f(t - tau(t)) [Hz]. Carries the Stage 1 error S eps |t| of a swept frequency
        at a rounded local instant (0.05 Hz at 1e5 s for the EXAMPLE chirp); `doppler_shift` and `frequency_offset`
        do not, because that error is common to their two frequencies."""
        return self.time_scale * self._f_pair(t)[1]

    def doppler_shift(self, t):
        """f_D(t) = f_echo(t) - f(t - tau(t)) = -(d tau/dt) f(t - tau(t)) [Hz]: negative for a receding target."""
        return -self.doppler_factor * self._f_pair(t)[1]

    def frequency_offset(self, t):
        """f(t) - f_echo(t) = [f(t) - f(t - tau)] + (d tau/dt) f(t - tau) [Hz]: delay term plus Doppler term."""
        f_now, f_then = self._f_pair(t)
        return (f_now - f_then) + self.doppler_factor * f_then


class MovingRadarEquation:
    """The 3.2 power quantities for a moving target, as functions of the reception instant: the 3.2 formulas at the
    range of reflection R(t_refl) = c tau(t) / 2. chain: `TransmitChain`; rcs_ref_m2: sigma_ref >= 0 [m^2]."""

    def __init__(self, chain: ch.TransmitChain, target: MovingPointTarget, rcs_ref_m2, c=tg.C0,
                 delay_model: str = "exact"):
        if not isinstance(chain, ch.TransmitChain):
            raise TypeError("chain must be a TransmitChain (the power density needs the transmit-antenna gain)")
        self._chain = chain
        self._echo = MovingEcho(chain, target, c, delay_model)
        self._rcs_ref = rq._nonneg(rcs_ref_m2, "rcs_ref_m2")
        rq.rcs_from_reflection(self._rcs_ref, target.reflection)

    chain = property(lambda self: self._chain)
    target = property(lambda self: self._echo.target)
    rcs_ref = property(lambda self: self._rcs_ref, doc="sigma_ref [m^2]")
    echo = property(lambda self: self._echo, doc="the MovingEcho (delay and phase) of the same chain and target")

    @property
    def rcs(self) -> float:
        """sigma = |Gamma|^2 sigma_ref [m^2] (project definition, increment 3.2)."""
        return rq.rcs_from_reflection(self._rcs_ref, self.target.reflection)

    @property
    def eirp(self) -> float:
        """EIRP = G_t P_t [W] of the chain (Stage 2)."""
        return self._chain.budget().eirp

    def _sphere(self, t):
        R = np.asarray(self._echo.range_at_reflection(t))
        Rf = np.atleast_1d(R)[np.atleast_1d(np.isfinite(R))]
        if Rf.size and not float(np.min(Rf)) > 0.0:
            raise ValueError("range of reflection must be > 0 m at every instant: the range equation is singular "
                             "at R = 0 (far-field model)")
        return rq.FOUR_PI * R * R

    @staticmethod
    def _checked(q, factors, what: str):
        q = np.asarray(q)
        v = np.atleast_1d(q)[~np.isnan(np.atleast_1d(q))]
        if v.size and (np.any(np.isinf(v)) or (all(f != 0.0 for f in factors) and np.any(np.abs(v) < rq._TINY))):
            raise ValueError(f"{what} is not representable as a normal finite float64 at some instant")
        return q

    def power_density_at_target(self, t):
        """Q_t(t) = EIRP / (4 pi R(t_refl)^2) [W/m^2]: density that met the target when it reflected the wave
        received at t."""
        e = self.eirp
        with np.errstate(all="ignore"):
            return self._checked(e / self._sphere(t), (e,), "power density at the target")

    def power_density_at_radar(self, t):
        """Q_b(t) = sigma Q_t / (4 pi R(t_refl)^2) [W/m^2] at the radar's aperture plane at the instant t."""
        s, e = self.rcs, self.eirp
        sph = self._sphere(t)
        with np.errstate(all="ignore"):
            return self._checked(s * (e / sph) / sph, (s, e), "backscattered power density at the radar")

    def wave_amplitude_at_radar(self, t):
        """a_b(t) = sqrt(2 Q_b(t)) [W^0.5/m]."""
        return np.sqrt(2.0 * self.power_density_at_radar(t))

    def received_power(self, t, aperture_m2):
        """P_r(t) = Q_b(t) A_e [W] for an explicitly given effective aperture (as in 3.2: the caller's assumption;
        refused if it exceeds the radiated power at any instant; a necessary check only)."""
        A = rq._nonneg(aperture_m2, "aperture_m2")
        q = self.power_density_at_radar(t)
        p = self._checked(q * A, (self.rcs, self.eirp, A), "received power")
        pf = np.atleast_1d(p)[np.isfinite(np.atleast_1d(p))]
        if pf.size and float(np.max(pf)) > self._chain.budget().P_rad:
            raise ValueError("Q_b A_e exceeds the radiated power at some instant: this range and aperture are "
                             "outside the far-field model")
        return p

    def echo_wave(self, t, fs: float | None = None, strict: bool = True, **kw):
        """w_b(t) = a_b(t) cos(phi_echo(t)) [W^0.5/m] (not a voltage). Built on `MovingEcho.phase` (see there for
        large |t|)."""
        wf.sampling_guard(t, fs, self._chain.waveform.f_max, strict)
        return self.wave_amplitude_at_radar(t) * np.cos(self._echo.phase(t, **kw))

    def snapshot(self, t) -> rq.RadarEquation:
        """The 3.2 `RadarEquation` of a STATIONARY target standing at the range of reflection of the scalar
        instant t (for comparison)."""
        R = float(self._echo.range_at_reflection(tx._real_scalar(t, "t")))
        return rq.RadarEquation(self._chain, tg.PointTarget(R, self.target.reflection), self._rcs_ref, self._echo.c)

