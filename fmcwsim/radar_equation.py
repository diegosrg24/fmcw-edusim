"""Stage 3 — Propagation and target (NB-B2). Increment 3.2: echo POWER of one stationary point target. SYNTHETIC.

Scope, source check, model and predictions: docs/reviews/3.2_echo_power_validation.md.

Radar range equation up to the radar's aperture plane (Richards 2nd ed. eq. (2.3)-(2.7), PDF p. 91-92, and
(2.33)-(2.36), p. 101-102; images read visually 2026-11-11):

    Q_t = EIRP / (4 pi R^2)            [W/m^2]  power density incident on the target        (2.4), EIRP = G_t P_t
    P_b = sigma Q_t                    [W]      power of the FICTIONAL isotropic radiator
                                                that would produce Q_b (not a flowing power)  (2.5)
    Q_b = P_b / (4 pi R^2)             [W/m^2]  backscattered power density at the radar     (2.6)
    P_r = Q_b A_e                      [W]      power collected by a GIVEN effective aperture (2.7), (1.11)

P_t is the Stage 2 power (average over carrier cycles of the constant-envelope carrier, already including the
amplifier gain G_PA); G_t = eta D is the Stage 2 transmit-antenna gain. Both enter ONCE, through the chain's EIRP.

Target. sigma = |Gamma|^2 sigma_ref  [m^2]: sigma_ref is the radar cross section of the target's shape for a unit
reflection factor (an input, EXAMPLE values; no RCS formula of any shape is used), Gamma is the dimensionless
complex reflection factor of increment 3.1. This link is a DEFINITION OF THIS PROJECT (educational): sigma is
quadratic in the backscattered field amplitude (Richards eq. (2.36)). |Gamma| enters only through sigma; arg(Gamma)
enters only the echo phase (3.1). Gamma (dimensionless) and sigma (an area) are different quantities.

Amplitudes. a = sqrt(2 Q) [W^0.5/m] is the peak amplitude of a sinusoidal wave quantity whose mean square is the
cycle-averaged power density Q: a_t = sqrt(2 Q_t) falls as 1/R, a_b = sqrt(2 Q_b) as 1/R^2 ("field 1/R each
way"). The electric field in V/m needs the wave impedance of the medium, which is not introduced.

NOT in this increment (see the record, section 3.4): a receive antenna as a block (Richards' (2.8) assumes the
transmit antenna also receives; this project has not defined its receive side: Stage 4), a received voltage (needs
a load impedance), losses L_s and L_a (taken as 1), noise, motion, several targets, anything after the antenna.

Assumptions: free space; target on boresight and in the far field of the antenna, radar in the far field of the
target; point target; stationary; monostatic geometry; one polarization; frequency-independent Gamma, sigma_ref,
G_t. THE CODE CANNOT CHECK THE FAR-FIELD CONDITION (the model has no antenna or target size): for small R the
formulas are computed but are not valid, and they diverge as R -> 0 (R = 0 is refused).

Numerical: every quantity is a short product (relative error of a few eps). A result that is not finite, or that
underflows to zero or a subnormal although its factors are non-zero, is refused. The refusals are CONSERVATIVE
(an intermediate product that overflows or underflows is refused although the final result might be
representable; only at scales far from any physical value; review 3.2 R-16), and they see only the factors of
this module: an EIRP that has already underflowed to 0 inside the chain (possible only by changing the chain
after its construction) is a legitimate zero here (R-06). The echo wave uses the delay and phase of increment 3.1
with all its limits (the delay is formed from absolute instants; unchanged here; non-finite instants give NaN,
also for Gamma = 0, R-15).
"""
from __future__ import annotations

import math
import sys

import numpy as np

from . import target as tg
from . import transmitter as tx
from . import tx_chain as ch
from . import waveform as wf

FOUR_PI = 4.0 * math.pi
_TINY = sys.float_info.min


def _nonneg(x, name: str) -> float:
    v = tx._real_scalar(x, name)
    if v < 0.0:
        raise ValueError(f"{name} must be >= 0 (got {v})")
    return v + 0.0                                          # -0.0 -> +0.0 (review 3.2 R-09)


def _pos(x, name: str) -> float:
    v = tx._real_scalar(x, name)
    if not v > 0.0:
        raise ValueError(f"{name} must be > 0 (got {v})")
    return v


def _product(value: float, factors, what: str) -> float:
    """value, checked: finite, and not zero/subnormal unless one of its factors is zero."""
    if not math.isfinite(value):
        raise ValueError(f"{what} is not finite in float64 (got {value})")
    if all(f != 0.0 for f in factors) and not abs(value) >= _TINY:
        raise ValueError(f"{what} underflows the float64 normal range (got {value})")
    return value


def rcs_from_reflection(rcs_ref_m2, reflection=1.0) -> float:
    """sigma = |Gamma|^2 sigma_ref [m^2] (project definition; see the module docstring)."""
    s_ref = _nonneg(rcs_ref_m2, "rcs_ref_m2")
    g = tg.PointTarget(1.0, reflection).reflection          # validation of Gamma as in 3.1 (|Gamma| <= 1)
    m = abs(g)
    return _product(m * m * s_ref, (m, s_ref), "radar cross section |Gamma|^2 sigma_ref")


def effective_aperture(gain, wavelength_m) -> float:
    """A_e = lambda^2 G / (4 pi) [m^2] (Richards eq. (1.12), PDF p. 49, stated for efficiency near unity)."""
    G = _nonneg(gain, "gain")
    lam = _pos(wavelength_m, "wavelength_m")
    return _product(lam * lam * G / FOUR_PI, (lam, G), "effective aperture")


def gain_from_aperture(aperture_m2, wavelength_m) -> float:
    """G = 4 pi A_e / lambda^2 (Richards eq. (1.12))."""
    A = _nonneg(aperture_m2, "aperture_m2")
    lam = _pos(wavelength_m, "wavelength_m")
    lam2 = _product(lam * lam, (lam,), "wavelength squared")   # refused before dividing (review 3.2 R-05)
    return _product(FOUR_PI * A / lam2, (A,), "gain")


def received_power_same_antenna(P_t, gain, wavelength_m, rcs_m2, range_m) -> float:
    """Richards eq. (2.8), PDF p. 92: P_r = P_t G^2 lambda^2 sigma / ((4 pi)^3 R^4) [W], for an ideal radar in free
    space whose transmit antenna also receives (A_e = lambda^2 G / (4 pi)). A stand-alone reference formula: this
    project has not defined its receive antenna (Stage 4). It is a far-field law evaluated as written: at short
    range it returns P_r > P_t (NB-B2 section 14 shows it deliberately); nothing is checked."""
    P = _nonneg(P_t, "P_t")
    G = _nonneg(gain, "gain")
    lam = _pos(wavelength_m, "wavelength_m")
    s = _nonneg(rcs_m2, "rcs_m2")
    R = _pos(range_m, "range_m")
    sphere = _product(FOUR_PI * R * R, (R,), "sphere area 4 pi R^2")   # refused before dividing (R-05)
    q_t = P * G / sphere
    q_b = q_t * s / sphere
    return _product(q_b * (lam * lam * G / FOUR_PI), (P, G, s), "received power")


def far_field_distance(aperture_size_m, wavelength_m, factor: float = 2.0) -> float:
    """factor * d^2 / lambda [m]: conventional start of the far field of an aperture of largest dimension d
    (Richards PDF p. 45 quotes D^2/lambda or 2 D^2/lambda with D the size; d is used here because D is the
    directivity in Stage 2; final verification 3.2 F-01). A reminder for the user: the model itself has no sizes."""
    D = _pos(aperture_size_m, "aperture_size_m")
    lam = _pos(wavelength_m, "wavelength_m")
    k = _pos(factor, "factor")
    return _product(k * D * D / lam, (k,), "far-field distance")


class RadarEquation:
    """Echo power of a stationary point target for a Stage 2 transmit chain.

    chain: `TransmitChain` (its EIRP = G_t P_t is used; a bare Transmitter has no antenna gain and is refused).
    target: `PointTarget` of increment 3.1 (range R > 0, reflection factor Gamma).
    rcs_ref_m2: sigma_ref >= 0 [m^2], the radar cross section for Gamma = 1.
    The chain is read live (as in Stage 2): changes made inside the chain after construction (A_in, the
    configurations) are followed at the next read and bypass the construction checks of Stage 2 and of this
    class; build a new chain and a new RadarEquation instead (review 3.2 R-06). `chain`, `target`, `rcs_ref`,
    `echo` are read-only (a convention against accidental assignment).
    """

    def __init__(self, chain: ch.TransmitChain, target: tg.PointTarget, rcs_ref_m2, c=tg.C0):
        if not isinstance(chain, ch.TransmitChain):
            raise TypeError("chain must be a TransmitChain (the power density needs the transmit-antenna gain)")
        if not isinstance(target, tg.PointTarget):
            raise TypeError("target must be a PointTarget")
        if not target.range_m > 0.0:
            raise ValueError("range must be > 0 m: the range equation is singular at R = 0 (far-field model)")
        self._chain = chain
        self._target = target
        self._rcs_ref = _nonneg(rcs_ref_m2, "rcs_ref_m2")
        self._echo = tg.Echo(chain, target, c)
        rcs_from_reflection(self._rcs_ref, target.reflection)
        self.power_density_at_radar                         # refuses non-representable results at construction

    chain = property(lambda self: self._chain)
    target = property(lambda self: self._target)
    rcs_ref = property(lambda self: self._rcs_ref, doc="sigma_ref [m^2]")
    echo = property(lambda self: self._echo, doc="the 3.1 Echo (delay and phase) of the same chain and target")

    @property
    def range_m(self) -> float:
        return self._target.range_m

    @property
    def rcs(self) -> float:
        """sigma = |Gamma|^2 sigma_ref [m^2]."""
        return rcs_from_reflection(self._rcs_ref, self._target.reflection)

    @property
    def eirp(self) -> float:
        """EIRP = G_t P_t [W] of the chain (Stage 2; contains G_PA and G_t once)."""
        return self._chain.budget().eirp

    @property
    def _sphere(self) -> float:
        R = self._target.range_m
        return _product(FOUR_PI * R * R, (R,), "sphere area 4 pi R^2")

    @property
    def power_density_at_target(self) -> float:
        """Q_t = EIRP / (4 pi R^2) [W/m^2] (Richards eq. (2.4))."""
        e = self.eirp
        return _product(e / self._sphere, (e,), "power density at the target")

    @property
    def backscattered_power(self) -> float:
        """P_b = sigma Q_t [W] (eq. (2.5)): power of the fictional isotropic radiator equivalent to the target."""
        s, q = self.rcs, self.power_density_at_target
        return _product(s * q, (s, q), "backscattered power")

    @property
    def power_density_at_radar(self) -> float:
        """Q_b = P_b / (4 pi R^2) [W/m^2] (eq. (2.6)): backscattered power density at the radar's aperture plane."""
        p = self.backscattered_power
        return _product(p / self._sphere, (p,), "backscattered power density at the radar")

    @property
    def wave_amplitude_at_target(self) -> float:
        """a_t = sqrt(2 Q_t) [W^0.5/m], proportional to 1/R."""
        return math.sqrt(2.0 * self.power_density_at_target)

    @property
    def wave_amplitude_at_radar(self) -> float:
        """a_b = sqrt(2 Q_b) [W^0.5/m], proportional to 1/R^2."""
        return math.sqrt(2.0 * self.power_density_at_radar)

    def received_power(self, aperture_m2) -> float:
        """P_r = Q_b A_e [W] for an EXPLICITLY GIVEN effective aperture A_e [m^2] (eq. (2.7), (1.11)): the power
        delivered to the load of that antenna, lossless and polarization matched. No receive antenna is defined by
        this project yet (Stage 4): A_e is the caller's assumption.
        Refused if Q_b A_e exceeds the power radiated by the chain (P_rad = eta P_t): no aperture can collect more
        than was radiated, so such a combination of range, cross section, transmit directivity and aperture is
        outside the far-field model (final verification F-03: the threshold is A_e = (4 pi)^2 R^4 / (D sigma); review 3.2
        R-04). This is a necessary check only; it does NOT establish that the far-field condition holds."""
        A = _nonneg(aperture_m2, "aperture_m2")
        q = self.power_density_at_radar
        p = _product(q * A, (q, A), "received power")
        if p > self._chain.budget().P_rad:
            raise ValueError(f"Q_b A_e = {p:.4g} W exceeds the radiated power {self._chain.budget().P_rad:.4g} W: "
                             "this range and aperture are outside the far-field model")
        return p

    def echo_wave(self, t, fs: float | None = None, strict: bool = True, **kw):
        """w_b(t) = a_b cos(phi_echo(t)) [W^0.5/m]: the echo at the radar's aperture plane as a wave quantity whose
        mean square is Q_b; phase and delay from increment 3.1 (keyword arguments model, phi0 go to the generator).
        Not a voltage."""
        wf.sampling_guard(t, fs, self._chain.waveform.f_max, strict)
        return self.wave_amplitude_at_radar * np.cos(self._echo.phase(t, **kw))
