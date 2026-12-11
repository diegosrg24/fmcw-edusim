"""Extension E2 - Polarization states, polarization loss factor (PLF) and a passive Jones scattering matrix. SYNTHETIC.

WHAT THIS MODULE IS. A stand-alone, scalar-engine-compatible polarization layer: it returns one number in [0, 1], the
polarization loss factor PLF of a monostatic or bistatic-collocated transmit / target / receive chain, which
`antenna_pattern.effective_target_reflection` folds into a valid `stage3.TargetSpec.reflection`. It changes no accepted
module. Stage 4.1 already carries a scalar q_p (`receiver.ReceiveAntennaConfig.polarization`, zero phase, an input);
this module is the model that can DERIVE such a number from explicit polarization states. Use one or the other, never
both (double counting).

CONVENTIONS (PROJECT; each is DERIVED in-project and tested against a time-domain oracle, none is quoted from a
source). Definitions of linear / circular / elliptical polarization, the axial ratio and the RCP / LCP decomposition are
in Mahafza, Radar Systems Analysis and Design Using MATLAB (library, PDF p. 96-98): status CONFIRMED AS PRINTED
(build_ext/lit_a/LITERATURE_STATUS.md; that note flags eq. (2.130) and (2.131) as printed identical, so they are not
used). The polarization LOSS FACTOR and the Jones / Stokes treatment are NOT FOUND in any book of the library: the
formulas here are DERIVED in-project. The handedness NAMING (which of the two Jones vectors is called RHC) depends on a
time convention and an observer convention and is declared here; lit_a derived independently that (1, +j)/sqrt(2) with
exp(+j w t) is left-handed by the IEEE rule, and that Mahafza's delta = +90 deg = LCP is consistent with it.
  * Time dependence exp(+j w t); field E(t) = Re{ J exp(+j w t) } with J = (J_x, J_y) the Jones vector in a transverse
    basis (x_t, y_t) of a plane wave that propagates along n = x_t cross y_t.
  * IEEE-style sense: RHC rotates CLOCKWISE seen by an observer looking ALONG the propagation direction. With the
    time convention above, RHC = (1, -j) / sqrt(2) and LHC = (1, +j) / sqrt(2) for propagation along +n.
  * OWN-PROPAGATION NAMING: every `PolarizationState` is expressed for the direction in which THAT wave (or the wave
    that THAT antenna radiates in transmit mode) travels. A wave and an antenna with the same name (RHC and RHC) are
    matched (PLF = 1); this is the usual textbook rule. Internally a reversal of the propagation direction conjugates
    the Jones vector (same physical rotation, opposite apparent rotation in a fixed basis).
  * PLF of a wave w arriving at an antenna a:   PLF = | w . conj(a) |^2 = |<a, w>|^2  (unit vectors; both in own
    naming). Exact relation (Hermitian overlap). DERIVED from reciprocity: the open-circuit voltage of a receive
    antenna is proportional to E_inc . h with h proportional to its transmit-mode field, and the incident wave
    travelling the opposite way has the conjugate components in a fixed basis.
  * REFLECTION: the target is a Jones scattering matrix S (2 x 2, common basis for the incident and the reflected
    wave, passive: spectral norm <= 1). The reflected components are S p_t; in own-propagation naming the returned
    wave is conj(S p_t). The scalar Gamma of Stage 3 carries the common amplitude and phase (Gamma = 1 means a
    reflection without amplitude loss or phase change); `ScatteringMatrix.identity()` is the odd-bounce reflector
    (flat mirror at normal incidence, sphere) with its sign absorbed in Gamma. Its consequence, derived here and tested:
    a reflection reverses the sense of a circular wave. Therefore ONE circularly polarized antenna used for transmit
    and receive (monostatic, shared aperture) gets PLF = 0 from an odd-bounce target, while a receive antenna of the
    OPPOSITE name gets PLF = 1. Real targets (UNKNOWN scattering matrices, depolarization, multiple bounces) are
    inputs of the user, not modelled here.
  * Power bookkeeping: PLF (returned) = |S p_t|^2 * |<a_rx, reflected_unit>|^2 in [0, 1]: the fraction of the reflected power (for the unit-amplitude Gamma
    convention) that a lossless receive antenna with state a_rx accepts. The loss of a non-unitary S is therefore INSIDE the PLF; do not also put it in Gamma.
    The PLF is a POWER factor with zero phase: the phase of the polarization coupling is not modelled.
NOT modelled: cross-polarization of the antenna patterns as functions of direction (a state is one Jones vector
independent of the direction), partial polarization, frequency dependence, Faraday rotation, propagation effects.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

LABEL = "SYNTHETIC"
SCOPE = ("polarization states and polarization loss factor of a collocated transmit / target / receive chain in one "
         "line-of-sight basis; one Jones vector per antenna (no direction dependence); NOT a validated antenna model")
_TOL = 1e-12                                   # unit-norm and [0, 1] tolerance of float64 arithmetic (a few eps)
SENSES = ("RHC", "LHC")


class PolarizationRefusal(ValueError):
    """An invalid parameter or an unsupported polarization case. `parameter` names the offending parameter."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _real(x, name):
    if isinstance(x, (bool, np.bool_)):
        raise PolarizationRefusal(name, "must be a real scalar, not bool")
    a = np.asarray(x)
    if a.ndim != 0 or a.dtype.kind not in "iuf":
        raise PolarizationRefusal(name, f"must be a real scalar (got {type(x).__name__})")
    v = float(a)
    if not math.isfinite(v):
        raise PolarizationRefusal(name, f"must be finite (got {v})")
    return v


def _jones(j, name="jones"):
    a = np.asarray(j)
    if a.shape != (2,) or a.dtype.kind not in "iufc":
        raise PolarizationRefusal(name, "must be a length-2 numeric vector")
    a = a.astype(complex)
    if not np.all(np.isfinite(a)):
        raise PolarizationRefusal(name, "must be finite")
    return a


@dataclass(frozen=True, eq=False)
class PolarizationState:
    """Fully polarized, unit-power state: Jones vector (J_x, J_y), |J| = 1, in the own-propagation naming of the module
    docstring (time convention exp(+j w t)). Build with `linear`, `circular`, `elliptical` or `from_jones`."""
    jones: np.ndarray
    label: str = "user"
    time_convention: str = "exp(+j w t)"
    sense_convention: str = "IEEE: RHC = clockwise looking along the propagation direction; RHC = (1,-j)/sqrt(2)"

    def __post_init__(self):
        j = _jones(self.jones)
        n = float(np.linalg.norm(j))
        if abs(n - 1.0) > 1e-9:
            raise PolarizationRefusal("jones", f"must have unit norm (|J| = {n!r}); a state carries no amplitude")
        object.__setattr__(self, "jones", _ro(j / n))

    # ---- constructors ----
    @classmethod
    def from_jones(cls, jones, label="user") -> "PolarizationState":
        """Normalizes a NON-ZERO Jones vector (refused when its norm is 0 or not finite)."""
        j = _jones(jones)
        n = float(np.linalg.norm(j))
        if not n > 0.0:
            raise PolarizationRefusal("jones", "the zero vector is not a polarization state")
        return cls(j / n, label)

    @classmethod
    def linear(cls, angle_rad) -> "PolarizationState":
        """Linear state at `angle_rad` from x_t toward y_t (a polarization angle; the state is the same at alpha + pi)."""
        a = _real(angle_rad, "angle_rad")
        return cls(np.array([math.cos(a), math.sin(a)], dtype=complex), f"linear({a:.6g} rad)")

    @classmethod
    def circular(cls, sense) -> "PolarizationState":
        if sense not in SENSES:
            raise PolarizationRefusal("sense", f"must be one of {SENSES} (got {sense!r})")
        s = -1.0 if sense == "RHC" else 1.0
        return cls(np.array([1.0, s * 1j]) / math.sqrt(2.0), sense)

    @classmethod
    def elliptical(cls, axial_ratio, tilt_rad, sense) -> "PolarizationState":
        """Ellipse with AXIAL RATIO AR = major / minor semi-axis >= 1 (linear amplitude ratio; 1 = circular), major axis at
        `tilt_rad` from x_t toward y_t, and sense 'RHC' / 'LHC'. In the principal frame J0 = (cos chi, -+ j sin chi) with
        tan chi = 1 / AR (RHC: minus), then rotated by the tilt. AR = inf is refused: use `linear`."""
        ar = _real(axial_ratio, "axial_ratio")
        tau = _real(tilt_rad, "tilt_rad")
        if not ar >= 1.0:
            raise PolarizationRefusal("axial_ratio", f"must be >= 1 (major / minor; got {ar})")
        if sense not in SENSES:
            raise PolarizationRefusal("sense", f"must be one of {SENSES} (got {sense!r})")
        chi = math.atan2(1.0, ar)
        s = -1.0 if sense == "RHC" else 1.0
        j0 = np.array([math.cos(chi), s * 1j * math.sin(chi)])
        c, sn = math.cos(tau), math.sin(tau)
        j = np.array([c * j0[0] - sn * j0[1], sn * j0[0] + c * j0[1]])
        return cls(j, f"elliptical(AR={ar:.6g}, tilt={tau:.6g} rad, {sense})")

    # ---- derived descriptors (independent route: Stokes parameters) ----
    @property
    def stokes(self) -> np.ndarray:
        """(I, Q, U, V) with I = 1; V = -2 Im(J_x* J_y) so that V = +1 is RHC in this module's convention."""
        x, y = self.jones
        return _ro([abs(x) ** 2 + abs(y) ** 2, abs(x) ** 2 - abs(y) ** 2, 2.0 * (np.conj(x) * y).real,
                    -2.0 * (np.conj(x) * y).imag])

    @property
    def axial_ratio(self) -> float:
        """major / minor semi-axis from the Stokes parameters (AR = 1 / tan chi, sin 2 chi = |V| / I); inf for linear."""
        v = abs(float(self.stokes[3]))
        chi = 0.5 * math.asin(min(1.0, v))
        return math.inf if chi == 0.0 else 1.0 / math.tan(chi)

    @property
    def tilt_rad(self) -> float:
        """Major-axis angle in (-pi/2, pi/2] from x_t toward y_t (tan 2 tau = U / Q); 0 for a circular state."""
        q, u = float(self.stokes[1]), float(self.stokes[2])
        if abs(q) < 1e-15 and abs(u) < 1e-15:
            return 0.0
        return 0.5 * math.atan2(u, q)

    @property
    def sense(self) -> str:
        """'RHC' / 'LHC' / 'LINEAR' from the sign of V (|V| below 1e-12 counts as linear)."""
        v = float(self.stokes[3])
        return "LINEAR" if abs(v) < 1e-12 else ("RHC" if v > 0 else "LHC")

    def orthogonal(self) -> "PolarizationState":
        """The state orthogonal under the Hermitian overlap: (-conj(J_y), conj(J_x)) (same ellipse, opposite sense)."""
        x, y = self.jones
        return PolarizationState(np.array([-np.conj(y), np.conj(x)]), f"orthogonal({self.label})")

    def conjugate(self) -> "PolarizationState":
        """conj(J): the SAME physical rotation described for the opposite propagation direction in a fixed basis."""
        return PolarizationState(np.conj(self.jones), f"conj({self.label})")


def _clip01(x: float, what: str) -> float:
    if x < -_TOL or x > 1.0 + _TOL:
        raise PolarizationRefusal(what, f"internal consistency: {x!r} outside [0, 1]")
    return min(1.0, max(0.0, x))


def polarization_loss_factor(wave: PolarizationState, antenna: PolarizationState) -> float:
    """PLF = |wave . conj(antenna)|^2 in [0, 1] (EXACT relation; both states in own-propagation naming: `antenna` is the
    state the receive antenna would radiate in transmit mode). 1 = matched, 0 = orthogonal. cos^2(delta) for two linear
    states delta apart, 1/2 between circular and linear, 0 between opposite circular senses."""
    for n, s in (("wave", wave), ("antenna", antenna)):
        if not isinstance(s, PolarizationState):
            raise PolarizationRefusal(n, "must be a PolarizationState")
    return _clip01(abs(complex(np.dot(wave.jones, np.conj(antenna.jones)))) ** 2, "plf")


@dataclass(frozen=True, eq=False)
class ScatteringMatrix:
    """Passive Jones scattering matrix S (2 x 2, common basis for the incident and the reflected wave; see the module
    docstring). Refused if not finite or if its spectral norm exceeds 1 (it would create power). UNKNOWN for any real
    target: the identity is the odd-bounce idealization (sign absorbed in Gamma), everything else is a user input."""
    matrix: np.ndarray
    label: str = "user"

    def __post_init__(self):
        m = np.asarray(self.matrix)
        if m.shape != (2, 2) or m.dtype.kind not in "iufc":
            raise PolarizationRefusal("matrix", "must be a 2 x 2 numeric matrix")
        m = m.astype(complex)
        if not np.all(np.isfinite(m)):
            raise PolarizationRefusal("matrix", "must be finite")
        if float(np.linalg.norm(m, 2)) > 1.0 + 1e-12:
            raise PolarizationRefusal("matrix", "spectral norm > 1: a passive target cannot return more power than it receives")
        object.__setattr__(self, "matrix", _ro(m))

    @classmethod
    def identity(cls) -> "ScatteringMatrix":
        return cls(np.eye(2), "identity (odd-bounce, sign in Gamma)")

    def reflect(self, tx: PolarizationState):
        """(returned state in own-propagation naming or None, power fraction |S p_t|^2 in [0, 1]); None when S p_t = 0."""
        if not isinstance(tx, PolarizationState):
            raise PolarizationRefusal("tx", "must be a PolarizationState")
        r = self.matrix @ tx.jones
        n2 = float(np.vdot(r, r).real)
        if n2 == 0.0:
            return None, 0.0
        st = PolarizationState(np.conj(r) / math.sqrt(n2), f"reflected({tx.label})")
        return st, _clip01(n2, "reflected_power_fraction")


UNITS = {"plf": "1 (power fraction)", "plf_cross_polar_antenna": "1 (power fraction)",
         "reflected_power_fraction": "1 (power fraction)", "energy_balance_residual": "1"}
KINDS = {"plf": "model_prediction", "plf_cross_polar_antenna": "model_prediction",
         "reflected_power_fraction": "model_prediction", "energy_balance_residual": "indicator",
         "tx": "parameter", "rx": "parameter", "reflected": "representation", "matched_receive": "representation"}
CONVENTIONS = {
    "time": "exp(+j w t); E(t) = Re{J exp(+j w t)}",
    "sense": "IEEE: RHC clockwise looking along propagation; RHC = (1,-j)/sqrt(2), LHC = (1,+j)/sqrt(2)",
    "naming": "own-propagation: a wave and an antenna with the same name are matched",
    "plf": "PLF = |S p_t|^2 |<a_rx, reflected_unit>|^2, reflected = conj(S p_t)/|S p_t| (zero phase; power only)",
    "reflection": "Jones S in a common basis; identity = odd-bounce with its sign in Gamma; circular sense reverses",
}
VALIDITY_NOTE = ("one Jones vector per antenna, independent of direction; fully polarized waves; passive scattering "
                 "matrix; zero-phase power factor; no depolarization model; the scattering matrix of a real target is "
                 "UNKNOWN")


@dataclass(frozen=True, eq=False)
class PolarizationLinkResult:
    """PLF of one transmit / target / receive chain. SYNTHETIC. `plf` is the number that feeds
    `antenna_pattern.effective_target_reflection` (pol_factor). `plf_cross_polar_antenna` is the PLF of the receive
    antenna whose state is orthogonal to `rx`: plf + plf_cross_polar_antenna = reflected_power_fraction (energy
    conservation over an orthonormal pair of receive states); the residual of that identity is reported."""
    plf: float
    plf_cross_polar_antenna: float
    reflected_power_fraction: float
    energy_balance_residual: float
    tx: PolarizationState
    rx: PolarizationState
    reflected: PolarizationState | None
    matched_receive: PolarizationState | None
    scattering: ScatteringMatrix
    units: dict = field(default_factory=lambda: dict(UNITS))
    kinds: dict = field(default_factory=lambda: dict(KINDS))
    conventions: dict = field(default_factory=lambda: dict(CONVENTIONS))
    validity_note: str = VALIDITY_NOTE
    label: str = LABEL
    scope: str = SCOPE


def monostatic_link(tx: PolarizationState, rx: PolarizationState | None = None,
                    scattering: ScatteringMatrix | None = None) -> PolarizationLinkResult:
    """PLF of the chain transmit state `tx` -> target `scattering` (default: identity, odd-bounce) -> receive antenna with
    transmit-mode state `rx` (default: the SAME state as `tx`, i.e. one antenna used both ways: a co-polarized
    monostatic antenna). `matched_receive` is the receive state that would give the largest PLF (= the reflected state)."""
    if not isinstance(tx, PolarizationState):
        raise PolarizationRefusal("tx", "must be a PolarizationState")
    rxs = tx if rx is None else rx
    if not isinstance(rxs, PolarizationState):
        raise PolarizationRefusal("rx", "must be a PolarizationState or None")
    S = ScatteringMatrix.identity() if scattering is None else scattering
    if not isinstance(S, ScatteringMatrix):
        raise PolarizationRefusal("scattering", "must be a ScatteringMatrix or None")
    refl, frac = S.reflect(tx)
    if refl is None:
        plf = plf_x = 0.0
    else:
        plf = frac * polarization_loss_factor(refl, rxs)
        plf_x = frac * polarization_loss_factor(refl, rxs.orthogonal())
    resid = abs(plf + plf_x - frac)
    return PolarizationLinkResult(plf=_clip01(plf, "plf"), plf_cross_polar_antenna=_clip01(plf_x, "plf_cross"),
                                  reflected_power_fraction=frac, energy_balance_residual=resid, tx=tx, rx=rxs,
                                  reflected=refl, matched_receive=refl, scattering=S)

