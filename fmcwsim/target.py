"""Stage 3 — Propagation and target (NB-B2). Increment 3.1: one stationary point target, LOSSLESS. SYNTHETIC.

Predictions and source check: docs/reviews/3.1_stationary_target_validation.md. Plan: docs/reviews/3.0_stage3_plan.md.

Model. The transmitted signal at the antenna is s_TX(t) = A_out cos(phi_TX(t)) with instantaneous frequency f(t)
(Stages 1 and 2). A point target stands at a constant range R [m] from a monostatic radar; the wave travels at
speed c [m/s] both ways. The echo is the transmitted waveform delayed by the round-trip time:

    tau = 2 R / c                                      [s]
    phi_echo(t) = phi_TX(t - tau) + arg(Gamma)          [rad]
    f_echo(t)   = f(t - tau)                            [Hz]
    s_rep(t)    = |Gamma| A_out cos(phi_echo(t))        [V]   lossless delayed replica

Source: Richards 2nd ed. eq. (2.2), PDF p. 90, and eq. (2.98), PDF p. 152 (images read visually 2026-11-11): the
echo of a scatterer at R0 = c t0 / 2 is k a(t - t0) exp(j[2 pi F_t (t - t0) + theta(t - t0) + phi(t)]) + n(t); for a
constant range the carrier phase is -4 pi R / lambda. Richards writes this for a pulse; applying it to this
project's continuous waveforms, and everything derived from it (frequency offset S tau, step phases, range
ambiguities), is DERIVED here.

Gamma is a complex reflection factor of the target (|Gamma| <= 1): an amplitude factor and a constant phase added
at reflection (educational; frequency independent). Richards' echo phase phi(t) corresponds to arg(Gamma).

NOT in this increment:
  * the amplitude of the received echo. s_rep is the transmitted voltage delayed and multiplied by |Gamma| only:
    no spreading loss, no radar cross section, no antenna on receive (Richards' factor k: increment 3.2). It must
    not be read as a received voltage.
  * motion (3.3), several targets (3.4, 3.5), noise, clutter, multipath.
  * the receiver, the mixer and any beat or IF signal (Stages 4-7). `phase_lag` and `frequency_offset` below
    COMPARE the transmitted and the delayed waveform at the same instant; nothing is multiplied or filtered.

Assumptions: point target; constant range; one path; non-dispersive medium (constant c); monostatic; the
transmitter has been on for all t (no turn-on transient: the Stage 1 waveform is defined for every t).

Numerical limits: t - tau is formed in float64 (rounding <= eps max(|t|, |t - tau|) / 2, i.e. a relative error of
about eps |t| / (2 tau) of the delay for |t| >> tau); the echo phase carries the Stage 1 budget
eps (|phi| + P + 2 pi f_max |t|) at the delayed instant; phase_lag is a difference of two large phases (about twice
that budget, although the lag itself is small); a delayed instant within the Stage 1 snapping tolerance of a
segment boundary is moved onto it.
The delay is formed from ABSOLUTE instants, so a small delay is degraded and finally lost at large |t| without any
warning, far inside the generator's domain. For the delay of R = 1.5 m (tau = 10.0069 ns): the BOUND
eps |t| / (2 tau) is about 1e-8 at |t| = 1 s (the actual error there is about 1e-9); the actual relative error is
about 5e-4 at 1e5 s and 7 % at 1e7 s; at 1e8 s the delay is already wrong by about 50 %; above 2**27 s = 1.34e8 s,
t - tau == t (offset 0 Hz, CW lag 0 rad) (reviews 3.1 S-03 and V-04; tested). The ACTUAL error depends on the
particular delay and on the binade of t (anywhere between 0 and the bound: for tau = 10 ns exactly it is 5e-9 at
1 s and 2.8e-4 at 1e5 s; review 3.2 R-10). Use instants of the order of the observation time, not epochs.
Scale checks: an OVERFLOWING delay or range is refused; an UNDERFLOW is not (a range so small that 2 R / c rounds
to 0 gives tau = 0), and 2 R is formed first, so R above 9e307 m is refused whatever c is (V-06; none of these is
reachable with physical values).
Gamma = 0: the replica is identically zero; phase_lag and phase still return finite numbers (arg Gamma taken as 0).
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass

import numpy as np

from . import transmitter as tx
from . import tx_chain as ch
from . import waveform as wf

C0 = 299_792_458.0      # speed of light in vacuum [m/s] (exact, SI definition of the metre)


def _speed(c) -> float:
    v = tx._real_scalar(c, "c")
    if not v > 0.0:
        raise ValueError(f"propagation speed c must be > 0 m/s (got {v})")
    return v


def _finite_result(x: float, what: str) -> float:
    if not math.isfinite(x):
        raise ValueError(f"{what} is not representable as a finite float64 (got {x}); range and c are out of scale")
    return x


def round_trip_delay(range_m, c=C0) -> float:
    """tau = 2 R / c [s] for a monostatic radar and a target at range R [m] (R >= 0)."""
    R = tx._real_scalar(range_m, "range_m")
    if R < 0.0:
        raise ValueError(f"range must be >= 0 m (got {R})")
    tau = 2.0 * R / _speed(c)
    return _finite_result(tau, "round-trip delay 2 R / c")


def range_from_delay(tau_s, c=C0) -> float:
    """R = c tau / 2 [m] (tau >= 0)."""
    tau = tx._real_scalar(tau_s, "tau_s")
    if tau < 0.0:
        raise ValueError(f"delay must be >= 0 s (got {tau})")
    R = 0.5 * _speed(c) * tau
    return _finite_result(R, "range c tau / 2")


def repetition_range_period(waveform: wf.Waveform, c=C0) -> float:
    """c T_rep / 2 [m]: ranges that differ by this amount give the same echo FREQUENCY law for a periodic waveform
    (inf for CW, which has no repetition). The echo phase repeats too only under the conditions of prediction T9."""
    if not isinstance(waveform, wf.Waveform):
        raise TypeError("waveform must be a Stage 1 Waveform")
    T_rep = float(waveform.T_rep)
    v = _speed(c)
    if not math.isfinite(T_rep):
        return math.inf                                   # CW: no repetition, whatever c is (never 0 * inf; V-02)
    Rp = 0.5 * v * T_rep
    if math.isfinite(T_rep) and (not math.isfinite(Rp) or Rp == 0.0):
        raise ValueError(f"c T_rep / 2 is not representable as a positive finite float64 (got {Rp})")
    return Rp


@dataclass(frozen=True)
class PointTarget:
    """Stationary point target. range_m: R >= 0 [m]. reflection: complex reflection factor Gamma, |Gamma| <= 1
    (amplitude factor and constant phase added at reflection; 1 = lossless reflection without phase change)."""
    range_m: float
    reflection: complex = 1.0

    def __post_init__(self):
        R = tx._real_scalar(self.range_m, "range_m")
        if R < 0.0:
            raise ValueError(f"range must be >= 0 m (got {R})")
        object.__setattr__(self, "range_m", R + 0.0)      # -0.0 -> +0.0 (V-06)
        g = self.reflection
        if isinstance(g, (bool, np.bool_)) or not isinstance(g, (int, float, complex, np.integer, np.floating, np.complexfloating)):
            raise TypeError("reflection (Gamma) must be a real or complex scalar")
        g = complex(g)
        g = complex(g.real + 0.0, g.imag + 0.0)        # -0.0 -> +0.0: arg(-1 - 0j) must be +pi, not -pi (review 3.1 S-05)
        if not (math.isfinite(g.real) and math.isfinite(g.imag)):
            raise ValueError("reflection (Gamma) must be finite")
        if abs(g) > 1.0:
            raise ValueError(f"|Gamma| must be <= 1 (got {abs(g)})")
        object.__setattr__(self, "reflection", g)

    @property
    def reflection_phase(self) -> float:
        """arg(Gamma) [rad], in (-pi, pi]; 0 for Gamma = 0."""
        return cmath.phase(self.reflection) if self.reflection != 0 else 0.0


class Echo:
    """The transmitted waveform delayed by the round trip to a stationary point target (lossless replica).

    source: a Stage 2 `Transmitter` or `TransmitChain` (its terminal waveform is the transmitted one).
    `transmitter`, `target` and `c` are read-only; a delay that is not a finite float64 is refused.
    """

    def __init__(self, source, target: PointTarget, c=C0):
        if isinstance(source, ch.TransmitChain):
            source = source.transmitter
        if not isinstance(source, tx.Transmitter):
            raise TypeError("source must be a Transmitter or a TransmitChain")
        if not isinstance(target, PointTarget):
            raise TypeError("target must be a PointTarget")
        self._transmitter = source
        self._target = target
        self._c = _speed(c)
        round_trip_delay(target.range_m, self._c)          # refuses a non-finite delay (review 3.1 S-04)

    @property
    def transmitter(self) -> tx.Transmitter:
        return self._transmitter

    @property
    def target(self) -> PointTarget:
        return self._target

    @property
    def c(self) -> float:
        """Propagation speed [m/s]."""
        return self._c

    @property
    def tau(self) -> float:
        """Round-trip delay 2 R / c [s]."""
        return 2.0 * self.target.range_m / self.c

    @property
    def A_replica(self) -> float:
        """|Gamma| A_out [V]: amplitude of the LOSSLESS replica (not a received amplitude; see the module docstring)."""
        return abs(self.target.reflection) * self.transmitter.A_out

    def _delayed(self, t):
        wf.sampling_guard(t, None, 1.0, False)            # Stage 1 time rule T1 (real instants only)
        return np.asarray(t, dtype=float) - self.tau       # non-finite instants stay non-finite

    # ---- the delayed waveform ----
    def inst_frequency(self, t):
        """f_echo(t) = f(t - tau) [Hz]."""
        return self.transmitter.inst_frequency(self._delayed(t))

    def phase(self, t, **kw):
        """phi_echo(t) = phi_TX(t - tau) + arg(Gamma) [rad]; keyword arguments (model, phi0) go to the generator."""
        return self.transmitter.phase(self._delayed(t), **kw) + self.target.reflection_phase

    def signal(self, t, fs: float | None = None, strict: bool = True, **kw):
        """Lossless delayed replica |Gamma| A_out cos(phi_echo(t)) [V], guarded by the generator's sampling rule
        (the delay does not change the spacing of the instants)."""
        wf.sampling_guard(t, fs, self.transmitter.waveform.f_max, strict)
        return self.A_replica * np.cos(self.phase(t, **kw))

    # ---- comparisons of the transmitted and the delayed waveform at the same instant (not a mixer) ----
    def frequency_offset(self, t):
        """f(t) - f_echo(t) [Hz]."""
        return self.transmitter.inst_frequency(t) - self.inst_frequency(t)

    def phase_lag(self, t, **kw):
        """phi_TX(t) - phi_echo(t) [rad] (not wrapped). Finite also for Gamma = 0, where there is no echo."""
        return self.transmitter.phase(t, **kw) - self.phase(t, **kw)
